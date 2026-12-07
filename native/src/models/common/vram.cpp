#include "models/common/vram.h"

#include "core/check.h"

#include <cuda_runtime.h>

#include <cassert>
#include <limits>

namespace h3::vram {
namespace {

class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    if (device < 0) return;
    CUDA_CHECK(cudaGetDevice(&prev_));
    if (prev_ != device) {
      CUDA_CHECK(cudaSetDevice(device));
      switched_ = true;
    }
  }
  ~DeviceScope() noexcept {
    if (switched_) (void)cudaSetDevice(prev_);
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int prev_ = -1;
  bool switched_ = false;
};

std::size_t sum_span(std::span<const std::size_t> vals) noexcept {
  std::size_t total = 0;
  for (std::size_t v : vals) total += v;
  return total;
}

}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes,
                         std::size_t fixed_bytes) {
  DeviceScope scope(device);
  std::size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  const std::size_t hw_bytes = free_bytes + owned_bytes;
  const std::size_t raw_bytes =
      cap_bytes > 0 ? std::min(hw_bytes, sat_sub(cap_bytes, k_ctx_overhead_bytes)) : hw_bytes;
  return sat_sub(sat_sub(raw_bytes, safety_bytes(raw_bytes)), fixed_bytes);
}

int fit_resident(std::size_t avail_bytes,
                 std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes) noexcept {
  assert(extra_block_bytes.empty() || extra_block_bytes.size() == block_bytes.size());
  std::size_t acc = 0;
  int resident = 0;
  for (std::size_t i = 0; i < block_bytes.size(); ++i) {
    const std::size_t need = block_bytes[i] + (extra_block_bytes.empty() ? 0 : extra_block_bytes[i]);
    if (acc + need > avail_bytes) break;
    acc += need;
    resident = int(i) + 1;
  }
  return resident;
}

Pick pick(std::size_t budget_bytes,
          std::span<const std::size_t> block_bytes,
          std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept {
  if (options.empty()) return {};
  const double eff_pcie = std::max(pcie_gbps, 0.1);
  const int n_blocks = int(block_bytes.size());

  std::size_t total_blocks = 0, max_block = 0;
  for (std::size_t b : block_bytes) {
    total_blocks += b;
    max_block = std::max(max_block, b);
  }

  if (n_blocks > 0) {
    const Option& o0 = options[0];
    assert(o0.extra_block_bytes.empty() || o0.extra_block_bytes.size() == block_bytes.size());
    const std::size_t full_peak = o0.fixed_bytes + total_blocks + sum_span(o0.extra_block_bytes) + o0.workspace_bytes;
    if (full_peak <= budget_bytes) return {0, n_blocks, full_peak};
  }

  const double dma_blk_ms = double(max_block) / (eff_pcie * 1e6);
  const double stall_blk_ms = std::max(dma_blk_ms - block_compute_ms, 0.15 * dma_blk_ms);
  constexpr double k_graph_bonus_ms = 2.0;

  Pick best{};
  double best_score = std::numeric_limits<double>::infinity();
  std::size_t min_infeasible = std::numeric_limits<std::size_t>::max();

  for (int i = 0; i < int(options.size()); ++i) {
    const Option& o = options[i];
    assert(o.extra_block_bytes.empty() || o.extra_block_bytes.size() == block_bytes.size());
    if (n_blocks > 0) {
      const std::size_t full_peak = o.fixed_bytes + total_blocks + sum_span(o.extra_block_bytes) + o.workspace_bytes;
      if (full_peak <= budget_bytes) {
        const double score = o.extra_ms - (o.allow_graph ? k_graph_bonus_ms : 0.0);
        if (score < best_score) {
          best_score = score;
          best = {i, n_blocks, full_peak};
        }
        continue;
      }
    }
    const std::size_t base = o.fixed_bytes + o.workspace_bytes + o.ring_bytes;
    min_infeasible = std::min(min_infeasible, base);
    if (base > budget_bytes) continue;

    const int r = n_blocks > 0 ? fit_resident(budget_bytes - base, block_bytes, o.extra_block_bytes) : 0;
    std::size_t prefix = 0;
    for (int j = 0; j < r; ++j)
      prefix += block_bytes[j] + (o.extra_block_bytes.empty() ? 0 : o.extra_block_bytes[j]);
    const int streamed = n_blocks - r;
    const double score = o.extra_ms + double(streamed) * (stall_blk_ms + o.non_overlap_ms);
    if (score < best_score) {
      best_score = score;
      best = {i, r, base + prefix};
    }
  }

  if (best.index < 0)
    best.peak_bytes = (min_infeasible == std::numeric_limits<std::size_t>::max()) ? 0 : min_infeasible;
  return best;
}

}

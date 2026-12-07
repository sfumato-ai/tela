#include "models/common/vram.h"

#include "core/check.h"
#include "core/cuda_raii.h"

#include <cuda_runtime.h>

#include <cassert>
#include <limits>
#include <numeric>
#include <utility>

namespace h3::vram {
namespace {

std::pair<int, std::size_t> fit_prefix(std::size_t avail, std::span<const std::size_t> blocks,
                                       std::span<const std::size_t> extra) noexcept {
  assert(extra.empty() || extra.size() == blocks.size());
  std::size_t acc = 0;
  int r = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const std::size_t need = blocks[i] + (extra.empty() ? 0 : extra[i]);
    if (acc + need > avail) break;
    acc += need;
    r = int(i) + 1;
  }
  return {r, acc};
}

}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes) {
  gpu::DeviceGuard scope(device);
  std::size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  const std::size_t hw = free_bytes + owned_bytes;
  const std::size_t raw = cap_bytes > 0 ? std::min(hw, sat_sub(cap_bytes, k_ctx_overhead_bytes)) : hw;
  return sat_sub(budget_from_raw(raw), fixed_bytes);
}

int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes) noexcept {
  return fit_prefix(avail_bytes, block_bytes, extra_block_bytes).first;
}

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept {
  if (options.empty()) return {};
  const int n_blocks = int(block_bytes.size());
  std::size_t total_blocks = 0, max_block = 0;
  for (std::size_t b : block_bytes) { total_blocks += b; max_block = std::max(max_block, b); }

  const double dma_ms = double(max_block) / (std::max(pcie_gbps, 0.1) * 1e6);
  const double stall_ms = std::max(dma_ms - block_compute_ms, 0.15 * dma_ms);
  Pick best{};
  double best_score = std::numeric_limits<double>::infinity();
  std::size_t min_infeasible = std::numeric_limits<std::size_t>::max();

  for (int i = 0; i < int(options.size()); ++i) {
    const Option& o = options[i];
    assert(o.extra_block_bytes.empty() || o.extra_block_bytes.size() == block_bytes.size());
    if (n_blocks > 0) {
      const std::size_t extra_sum = std::accumulate(o.extra_block_bytes.begin(), o.extra_block_bytes.end(), std::size_t(0));
      const std::size_t full_peak = o.fixed_bytes + total_blocks + extra_sum + o.workspace_bytes;
      if (full_peak <= budget_bytes) {
        if (i == 0) return {0, n_blocks, full_peak};
        const double score = o.extra_ms - (o.allow_graph ? 2.0 : 0.0);
        if (score < best_score) { best_score = score; best = {i, n_blocks, full_peak}; }
        continue;
      }
    }
    const std::size_t base = o.fixed_bytes + o.workspace_bytes + o.ring_bytes;
    min_infeasible = std::min(min_infeasible, base);
    if (base > budget_bytes) continue;
    const auto [r, prefix] = n_blocks > 0 ? fit_prefix(budget_bytes - base, block_bytes, o.extra_block_bytes)
                                          : std::pair<int, std::size_t>{0, 0};
    const double score = o.extra_ms + double(n_blocks - r) * (stall_ms + o.non_overlap_ms);
    if (score < best_score) { best_score = score; best = {i, r, base + prefix}; }
  }
  if (best.index < 0 && min_infeasible != std::numeric_limits<std::size_t>::max()) best.peak_bytes = min_infeasible;
  return best;
}

}

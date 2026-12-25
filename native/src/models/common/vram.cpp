#include "models/common/vram.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/os.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tela::vram {
namespace {

std::pair<int, std::size_t> fit_prefix(std::size_t avail, std::span<const std::size_t> blocks,
                                       std::span<const std::size_t> extra) noexcept {
  assert(extra.empty() || extra.size() == blocks.size());
  std::size_t acc = 0;
  int r = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const std::size_t need = sat_add(blocks[i], extra.empty() ? 0 : extra[i]);
    const std::size_t next = sat_add(acc, need);
    if (next > avail) break;
    acc = next;
    r = int(i) + 1;
  }
  return {r, acc};
}

}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes) {
  if (!os::has_cuda_driver()) throw std::runtime_error("vram::usable_bytes: no CUDA driver");
  int dev = device;
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
  const cuda::DeviceVramInfo info = cuda::device_vram_info(dev);
  const std::size_t raw = sat_add(info.free_bytes, owned_bytes);
  const std::size_t floor_bytes = startup_floor_bytes(cuda::is_wddm_device(dev), raw, info.total_bytes);
  return cuda::available_vram_bytes(dev, floor_bytes, cap_bytes, owned_bytes, fixed_bytes);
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
  for (std::size_t b : block_bytes) { total_blocks = sat_add(total_blocks, b); max_block = std::max(max_block, b); }

  const double dma_ms = double(max_block) / (std::max(pcie_gbps, 0.1) * 1e6);
  const double stall_ms = std::max(dma_ms - block_compute_ms, 0.15 * dma_ms);
  Pick best{};
  double best_score = std::numeric_limits<double>::infinity();
  std::size_t min_infeasible = std::numeric_limits<std::size_t>::max();
  bool has_infeasible = false;

  for (int i = 0; i < int(options.size()); ++i) {
    const Option& o = options[i];
    assert(o.extra_block_bytes.empty() || o.extra_block_bytes.size() == block_bytes.size());
    if (n_blocks > 0) {
      std::size_t extra_sum = 0;
      for (std::size_t e : o.extra_block_bytes) extra_sum = sat_add(extra_sum, e);
      const std::size_t full_peak = sat_add(sat_add(o.fixed_bytes, total_blocks), sat_add(extra_sum, o.workspace_bytes));
      if (fits(budget_bytes, o.fixed_bytes, total_blocks, extra_sum, o.workspace_bytes)) {
        if (i == 0) return {0, n_blocks, full_peak};
        const double score = o.extra_ms - (o.allow_graph ? 2.0 : 0.0);
        if (score < best_score) { best_score = score; best = {i, n_blocks, full_peak}; }
        continue;
      }
    }
    const std::size_t base = sat_add(sat_add(o.fixed_bytes, o.workspace_bytes), o.ring_bytes);
    min_infeasible = std::min(min_infeasible, base);
    has_infeasible = true;
    if (base > budget_bytes) continue;
    const auto [r, prefix] = n_blocks > 0 ? fit_prefix(budget_bytes - base, block_bytes, o.extra_block_bytes)
                                          : std::pair<int, std::size_t>{0, 0};
    const double score = o.extra_ms + double(n_blocks - r) * (stall_ms + o.non_overlap_ms);
    if (score < best_score) { best_score = score; best = {i, r, sat_add(base, prefix)}; }
  }
  if (best.index < 0 && has_infeasible) best.peak_bytes = min_infeasible;
  return best;
}

RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept {
  const int n = static_cast<int>(layer_bytes.size());
  if (n <= 0) return {0, 0};
  const std::array<Option, 2> options = {{
      {.ring_bytes = sat_add(ring_slot_bytes, ring_slot_bytes), .extra_ms = 0.0},
      {.ring_bytes = ring_slot_bytes, .extra_ms = 50.0},
  }};
  const Pick chosen = pick(avail_bytes, layer_bytes, options, pcie_gbps, block_compute_ms);
  if (chosen.index >= 0 && chosen.resident_blocks >= n) return {n, 0};
  if (chosen.index >= 0) return {chosen.resident_blocks, chosen.index == 0 ? 2 : 1};
  return {0, 1};
}

}

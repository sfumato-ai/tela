#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

namespace h3::vram {

constexpr std::size_t k_ctx_overhead_bytes = std::size_t(450) << 20;
constexpr std::size_t k_min_safety_bytes = std::size_t(128) << 20;
constexpr std::size_t k_max_safety_bytes = std::size_t(512) << 20;

constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept {
  return a > b ? a - b : 0;
}

constexpr std::size_t safety_bytes(std::size_t raw_bytes) noexcept {
  return std::clamp(raw_bytes / 16, k_min_safety_bytes, k_max_safety_bytes);
}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes,
                         std::size_t fixed_bytes = 0);

int fit_resident(std::size_t avail_bytes,
                 std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes = {}) noexcept;

struct Option {
  std::size_t fixed_bytes = 0;
  std::size_t workspace_bytes = 0;
  std::size_t ring_bytes = 0;
  std::span<const std::size_t> extra_block_bytes{};
  double extra_ms = 0;
  double non_overlap_ms = 0;
  bool allow_graph = true;
};

struct Pick {
  int index = -1;
  int resident_blocks = 0;
  std::size_t peak_bytes = 0;
};

Pick pick(std::size_t budget_bytes,
          std::span<const std::size_t> block_bytes,
          std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept;

}

#pragma once

#include "core/checked.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>

namespace tela::vram {

constexpr std::size_t k_min_safety_bytes = std::size_t(128) << 20;
constexpr std::size_t k_max_safety_bytes = std::size_t(512) << 20;

constexpr std::size_t safety_bytes(std::size_t raw) noexcept {
  return std::clamp(raw / 16, k_min_safety_bytes, k_max_safety_bytes);
}
constexpr std::size_t wddm_steady_floor_bytes(std::size_t total_vram_bytes) noexcept {
  if (total_vram_bytes < (std::size_t(6) << 30)) return std::size_t(448) << 20;
  if (total_vram_bytes < (std::size_t(10) << 30)) return std::size_t(640) << 20;
  return total_vram_bytes < (std::size_t(15) << 30) ? (std::size_t(960) << 20) : (std::size_t(1280) << 20);
}
constexpr std::size_t steady_floor_bytes(bool is_wddm, std::size_t total_vram_bytes,
                                         std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
  return explicit_reserve_bytes.value_or(is_wddm ? wddm_steady_floor_bytes(total_vram_bytes) : k_min_safety_bytes);
}
constexpr std::size_t startup_floor_bytes(bool is_wddm, std::size_t usable_free_bytes, std::size_t total_vram_bytes,
                                          std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
  if (explicit_reserve_bytes) return *explicit_reserve_bytes;
  return std::max(safety_bytes(usable_free_bytes), steady_floor_bytes(is_wddm, total_vram_bytes));
}
constexpr std::size_t budget_from_raw(std::size_t raw) noexcept { return sat_sub(raw, safety_bytes(raw)); }

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes = 0);
int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes = {}) noexcept;

struct RingPlan {
  int resident_layers = 0;
  int ring_slots = 0;
};

struct Option {
  std::size_t fixed_bytes = 0, workspace_bytes = 0, ring_bytes = 0;
  std::span<const std::size_t> extra_block_bytes{};
  double extra_ms = 0, non_overlap_ms = 0;
  bool allow_graph = true;
};
struct Pick { int index = -1, resident_blocks = 0; std::size_t peak_bytes = 0; };

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept;
RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept;

}

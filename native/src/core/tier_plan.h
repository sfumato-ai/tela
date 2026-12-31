#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace tela::core {

enum class ResidencyTier : std::uint8_t { vram, host_pinned, disk };

enum class PlacementOrder : std::uint8_t { prefix, interleaved };

struct PieceSpec {
  std::size_t bytes = 0;
  int device = 0;
};
static_assert(std::is_trivially_copyable_v<PieceSpec>);

struct SlabSpec {
  std::size_t bytes = 0;
  int first_piece = 0;  // dead-wiring-ok: Wave M0 shared primitive
  int piece_count = 0;
};
static_assert(std::is_trivially_copyable_v<SlabSpec>);

struct PiecePlacement {
  ResidencyTier tier = ResidencyTier::disk;
  int slab_index = -1;               // dead-wiring-ok: Wave M0 shared primitive
  std::size_t slab_offset_bytes = 0; // dead-wiring-ok: Wave M0 shared primitive
  int device = 0;
};
static_assert(std::is_trivially_copyable_v<PiecePlacement>);

struct Tier1BudgetInput {
  std::size_t pin_free_bytes = 0;
  std::size_t ram_avail_bytes = 0;
  std::size_t pin_headroom_bytes = 0;
  std::size_t staging_reserve_bytes = 0;
  std::size_t runtime_reserve_bytes = 0;
  std::size_t total_stream_bytes = 0;
  bool allow_pin = true;
};
static_assert(std::is_trivially_copyable_v<Tier1BudgetInput>);

struct Tier1Budget {
  std::size_t host_pin_budget_bytes = 0;
  std::size_t runtime_reserve_bytes = 0;
  std::size_t staging_reserve_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<Tier1Budget>);

struct TierPlanInput {
  std::size_t vram_budget_bytes = 0;
  std::size_t host_pin_budget_bytes = 0;
  std::size_t staging_pin_reserve_bytes = 0;
  std::size_t slab_max_bytes = std::size_t(2) << 30;  // dead-wiring-ok: Wave M0 shared primitive
  std::size_t max_slabs = 256;                        // dead-wiring-ok: Wave M0 shared primitive
  std::size_t piece_align_bytes = 256;                // dead-wiring-ok: Wave M0 shared primitive
  PlacementOrder order = PlacementOrder::prefix;
};
static_assert(std::is_trivially_copyable_v<TierPlanInput>);

struct TierPlan {
  std::vector<PiecePlacement> pieces;
  std::vector<SlabSpec> slabs;       // dead-wiring-ok: Wave M0 shared primitive
  std::size_t vram_bytes = 0;
  std::size_t host_pinned_bytes = 0;
  std::size_t disk_bytes = 0;        // dead-wiring-ok: Wave M0 shared primitive
  int vram_count = 0;                // dead-wiring-ok: Wave M0 shared primitive
  int host_pinned_count = 0;         // dead-wiring-ok: Wave M0 shared primitive
  int disk_count = 0;                // dead-wiring-ok: Wave M0 shared primitive
};

Tier1Budget plan_tier1_budget(const Tier1BudgetInput& in) noexcept;

TierPlan plan_tiers(std::span<const PieceSpec> pieces, const TierPlanInput& input);

bool spill_tier1_from_slab(TierPlan& plan, std::size_t failed_slab_index);

}  // namespace tela::core

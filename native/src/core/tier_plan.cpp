#include "core/tier_plan.h"

#include "core/checked.h"
#include "core/math.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tela::core {
namespace {

std::size_t aligned_piece_bytes(std::size_t raw_bytes, std::size_t align_bytes) {  // dead-wiring-ok: Wave M0 shared primitive
  return raw_bytes == 0 ? 0 : checked::align_up(raw_bytes, align_bytes);
}

bool try_place_in_slab(TierPlan& plan, std::size_t index, std::size_t aligned, int device,
                       const TierPlanInput& input, bool allow_append) {
  if (aligned > input.slab_max_bytes || aligned > input.host_pin_budget_bytes - plan.host_pinned_bytes) {
    return false;
  }
  if (allow_append && !plan.slabs.empty() && aligned <= input.slab_max_bytes - plan.slabs.back().bytes) {
    const std::size_t offset = plan.slabs.back().bytes;
    plan.slabs.back().bytes = checked::add(offset, aligned);
    ++plan.slabs.back().piece_count;
    plan.pieces[index] = PiecePlacement{
        ResidencyTier::host_pinned,
        static_cast<int>(plan.slabs.size() - 1),
        offset,
        device,
    };
    plan.host_pinned_bytes = checked::add(plan.host_pinned_bytes, aligned);
    ++plan.host_pinned_count;
    return true;
  }
  if (plan.slabs.size() < input.max_slabs &&
      plan.slabs.size() < static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    const int slab_idx = static_cast<int>(plan.slabs.size());
    plan.slabs.push_back(SlabSpec{aligned, static_cast<int>(index), 1});
    plan.pieces[index] = PiecePlacement{ResidencyTier::host_pinned, slab_idx, 0, device};
    plan.host_pinned_bytes = checked::add(plan.host_pinned_bytes, aligned);
    ++plan.host_pinned_count;
    return true;
  }
  return false;
}

std::size_t mul_div_floor(std::size_t a, std::size_t b, std::size_t d) noexcept {
  if (a == 0 || b == 0 || d == 0) return 0;
  if (a >= d) return (a / d) * b + mul_div_floor(a % d, b, d);
  if (b <= std::numeric_limits<std::size_t>::max() / a) return (a * b) / d;
  std::size_t q = 0;
  std::size_t r = 0;
  for (int bit = std::numeric_limits<std::size_t>::digits - 1; bit >= 0; --bit) {
    q <<= 1;
    if (r >= d - r) {
      r -= (d - r);
      ++q;
    } else {
      r += r;
    }
    if (((b >> bit) & std::size_t{1}) != 0) {
      if (r >= d - a) {
        r -= (d - a);
        ++q;
      } else {
        r += a;
      }
    }
  }
  return q;
}

bool fits_in_slabs(const std::vector<std::uint8_t>& mask, std::span<const std::size_t> candidates,
                   const std::vector<std::size_t>& aligned, std::size_t slab_max_bytes,
                   std::size_t max_slabs) noexcept {
  const std::size_t slab_limit =
      std::min<std::size_t>(max_slabs, static_cast<std::size_t>(std::numeric_limits<int>::max()));
  std::size_t slabs = 0;
  std::size_t open = 0;
  for (std::size_t idx : candidates) {
    if (mask[idx] == 0) continue;
    const std::size_t b = aligned[idx];
    if (b > slab_max_bytes) return false;
    if (slabs > 0 && b <= slab_max_bytes - open) {
      open += b;
    } else {
      if (slabs >= slab_limit) return false;
      ++slabs;
      open = b;
    }
  }
  return true;
}

std::vector<std::uint8_t> plan_interleaved_mask(const std::vector<std::size_t>& candidates,
                                                const std::vector<std::size_t>& aligned, std::size_t budget_bytes,
                                                std::size_t max_count = std::numeric_limits<std::size_t>::max()) {
  std::vector<std::uint8_t> chosen(aligned.size(), 0);
  if (budget_bytes == 0 || candidates.empty() || max_count == 0) return chosen;

  std::size_t rem = budget_bytes;
  std::size_t total_chosen = 0;
  std::vector<std::size_t> pool;
  pool.reserve(candidates.size());

  while (total_chosen < max_count) {
    pool.clear();
    std::size_t pool_bytes = 0;
    bool overflow = false;
    for (std::size_t idx : candidates) {
      if (chosen[idx] != 0 || aligned[idx] > rem) continue;
      pool.push_back(idx);
      if (aligned[idx] > std::numeric_limits<std::size_t>::max() - pool_bytes) {
        overflow = true;
      } else {
        pool_bytes += aligned[idx];
      }
    }
    if (pool.empty()) break;

    const std::size_t m = pool.size();
    const std::size_t need_cap = max_count - total_chosen;
    if (!overflow && pool_bytes <= rem && m <= need_cap) {
      for (std::size_t idx : pool) {
        chosen[idx] = 1;
        rem -= aligned[idx];
        ++total_chosen;
      }
      break;
    }

    const std::size_t k_budget = overflow ? std::size_t{1} : mul_div_floor(rem, m, pool_bytes);
    const std::size_t k = std::clamp<std::size_t>(std::min(k_budget, need_cap), 1, m);

    std::size_t acc = m - 1;
    std::size_t placed = 0;
    for (std::size_t r = 0; r < m && total_chosen < max_count; ++r) {
      acc += k;
      if (acc < m) continue;
      acc -= m;
      const std::size_t idx = pool[r];
      if (aligned[idx] <= rem) {
        chosen[idx] = 1;
        rem -= aligned[idx];
        ++total_chosen;
        ++placed;
      }
    }
    if (placed == 0) break;
  }

  return chosen;
}

TierPlan plan_prefix(std::span<const PieceSpec> pieces, const TierPlanInput& input) {
  TierPlan plan;
  plan.pieces.resize(pieces.size());

  std::size_t index = 0;
  while (index < pieces.size()) {
    const std::size_t aligned = aligned_piece_bytes(pieces[index].bytes, input.piece_align_bytes);
    if (aligned > 0 && (input.vram_budget_bytes == 0 || aligned > input.vram_budget_bytes - plan.vram_bytes)) break;
    plan.pieces[index] = PiecePlacement{ResidencyTier::vram, -1, 0, pieces[index].device};
    plan.vram_bytes = checked::add(plan.vram_bytes, aligned);
    ++plan.vram_count;
    ++index;
  }

  const bool allow_tier1 = input.host_pin_budget_bytes > 0 && input.slab_max_bytes > 0 && input.max_slabs > 0;
  bool has_open_slab = false;

  for (; index < pieces.size(); ++index) {
    const std::size_t aligned = aligned_piece_bytes(pieces[index].bytes, input.piece_align_bytes);
    if (aligned == 0) {
      has_open_slab = false;
      plan.pieces[index] = PiecePlacement{ResidencyTier::vram, -1, 0, pieces[index].device};
      ++plan.vram_count;
      continue;
    }
    if (allow_tier1 && try_place_in_slab(plan, index, aligned, pieces[index].device, input, has_open_slab)) {
      has_open_slab = true;
      continue;
    }

    has_open_slab = false;
    plan.pieces[index] = PiecePlacement{ResidencyTier::disk, -1, 0, pieces[index].device};
    plan.disk_bytes = checked::add(plan.disk_bytes, aligned);
    ++plan.disk_count;
  }

  return plan;
}

TierPlan plan_interleaved(std::span<const PieceSpec> pieces, const TierPlanInput& input) {
  TierPlan plan;
  plan.pieces.resize(pieces.size());

  std::vector<std::size_t> aligned(pieces.size(), 0);
  std::vector<std::size_t> nonzero;
  nonzero.reserve(pieces.size());
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    aligned[i] = aligned_piece_bytes(pieces[i].bytes, input.piece_align_bytes);
    if (aligned[i] > 0) nonzero.push_back(i);
  }

  const std::vector<std::uint8_t> in_vram = plan_interleaved_mask(nonzero, aligned, input.vram_budget_bytes);

  const bool allow_tier1 = input.host_pin_budget_bytes > 0 && input.slab_max_bytes > 0 && input.max_slabs > 0;
  std::vector<std::uint8_t> want_tier1(pieces.size(), 0);
  if (allow_tier1) {
    std::vector<std::size_t> tier1_cands;
    tier1_cands.reserve(nonzero.size());
    for (std::size_t idx : nonzero) {
      if (in_vram[idx] == 0 && aligned[idx] <= input.slab_max_bytes) tier1_cands.push_back(idx);
    }
    const std::size_t max_slabs_cap =
        input.max_slabs <= std::numeric_limits<std::size_t>::max() / input.slab_max_bytes
            ? input.max_slabs * input.slab_max_bytes
            : std::numeric_limits<std::size_t>::max();
    const std::size_t eff_pin_budget = std::min(input.host_pin_budget_bytes, max_slabs_cap);
    want_tier1 = plan_interleaved_mask(tier1_cands, aligned, eff_pin_budget);
    if (!fits_in_slabs(want_tier1, tier1_cands, aligned, input.slab_max_bytes, input.max_slabs)) {
      std::size_t hi = 0;
      for (std::size_t idx : tier1_cands) hi += want_tier1[idx] != 0 ? 1u : 0u;
      std::size_t lo = 0;
      std::vector<std::uint8_t> best(pieces.size(), 0);
      while (lo + 1 < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        std::vector<std::uint8_t> trial = plan_interleaved_mask(tier1_cands, aligned, eff_pin_budget, mid);
        if (fits_in_slabs(trial, tier1_cands, aligned, input.slab_max_bytes, input.max_slabs)) {
          lo = mid;
          best = std::move(trial);
        } else {
          hi = mid;
        }
      }
      want_tier1 = std::move(best);
    }
  }

  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const std::size_t bytes = aligned[i];
    if (bytes == 0 || in_vram[i] != 0) {
      plan.pieces[i] = PiecePlacement{ResidencyTier::vram, -1, 0, pieces[i].device};
      plan.vram_bytes = checked::add(plan.vram_bytes, bytes);
      ++plan.vram_count;
      continue;
    }
    if (allow_tier1 && want_tier1[i] != 0 &&
        try_place_in_slab(plan, i, bytes, pieces[i].device, input, true)) {
      continue;
    }

    plan.pieces[i] = PiecePlacement{ResidencyTier::disk, -1, 0, pieces[i].device};
    plan.disk_bytes = checked::add(plan.disk_bytes, bytes);
    ++plan.disk_count;
  }

  return plan;
}

}  // namespace

Tier1Budget plan_tier1_budget(const os::HostBudget& host_budget, std::size_t runtime_reserve_bytes,
                              std::size_t pin_headroom_bytes) noexcept {
  if (!host_budget.allow_pin) return {};
  std::size_t ram_above_floor = 0;
  if (host_budget.total_bytes > 0) {
    const os::HostMemInfo mem{host_budget.total_bytes, host_budget.avail_bytes, host_budget.avail_bytes, 0};
    ram_above_floor = os::host_alloc_headroom_bytes(mem, host_budget.budget_cap_bytes);
    if (pin_headroom_bytes > 0) {
      ram_above_floor = std::min(ram_above_floor, vram::sat_sub(host_budget.avail_bytes, pin_headroom_bytes));
    }
  } else if (host_budget.avail_bytes == 0 && pin_headroom_bytes == 0) {
    ram_above_floor = host_budget.pin_free_bytes;
  } else {
    ram_above_floor = vram::sat_sub(host_budget.avail_bytes, pin_headroom_bytes);
  }
  const std::size_t raw_cap = std::min(host_budget.pin_free_bytes, ram_above_floor);
  const std::size_t runtime_res = std::min(runtime_reserve_bytes, raw_cap);
  return Tier1Budget{
      .host_pin_budget_bytes = raw_cap - runtime_res,
      .runtime_reserve_bytes = runtime_res,
  };
}

TierPlan plan_tiers(std::span<const PieceSpec> pieces, const TierPlanInput& input) {  // dead-wiring-ok: Wave M0 shared primitive
  if (!is_pow2(input.piece_align_bytes)) {
    throw std::invalid_argument("plan_tiers: piece_align_bytes must be a power of two");
  }
  (void)checked::narrow<int>(pieces.size());

  auto run = [&](const TierPlanInput& cfg) -> TierPlan {
    switch (cfg.order) {
      case PlacementOrder::prefix:
        return plan_prefix(pieces, cfg);
      case PlacementOrder::interleaved:
        return plan_interleaved(pieces, cfg);
    }
    throw std::invalid_argument("plan_tiers: invalid placement order");
  };

  TierPlan plan = run(input);
  if (plan.disk_count > 0 && input.staging_pin_reserve_bytes > 0 && input.host_pin_budget_bytes > 0) {
    const std::size_t capped_pin = input.host_pin_budget_bytes > input.staging_pin_reserve_bytes
                                       ? (input.host_pin_budget_bytes - input.staging_pin_reserve_bytes)
                                       : 0;
    if (plan.host_pinned_bytes > capped_pin) {
      TierPlanInput reserved = input;
      reserved.host_pin_budget_bytes = capped_pin;
      reserved.staging_pin_reserve_bytes = 0;
      plan = run(reserved);
    }
  }
  return plan;
}

bool spill_tier1_from_slab(TierPlan& plan, std::size_t failed_slab_index) {  // dead-wiring-ok: Wave M0 shared primitive
  if (failed_slab_index >= plan.slabs.size()) return false;

  std::size_t spilled_bytes = 0;
  for (std::size_t s = failed_slab_index; s < plan.slabs.size(); ++s) {
    spilled_bytes = checked::add(spilled_bytes, plan.slabs[s].bytes);
  }
  plan.slabs.resize(failed_slab_index);

  int spilled_pieces = 0;
  const int cutoff = checked::narrow<int>(failed_slab_index);
  for (PiecePlacement& placement : plan.pieces) {
    if (placement.tier != ResidencyTier::host_pinned || placement.slab_index < cutoff) continue;
    placement.tier = ResidencyTier::disk;
    placement.slab_index = -1;
    placement.slab_offset_bytes = 0;
    ++spilled_pieces;
  }

  plan.host_pinned_bytes = plan.host_pinned_bytes >= spilled_bytes ? (plan.host_pinned_bytes - spilled_bytes) : 0;
  plan.disk_bytes = checked::add(plan.disk_bytes, spilled_bytes);
  plan.host_pinned_count -= spilled_pieces;
  plan.disk_count += spilled_pieces;
  return spilled_pieces > 0;
}

}  // namespace tela::core

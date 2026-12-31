#include "common/test_support.h"
#include "core/blas.h"
#include "core/os.h"
#include "core/tier_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using check::require;
using namespace tela;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

std::size_t align_up_zero(std::size_t b, std::size_t align) {
  return b == 0 ? 0 : ((b + align - 1) / align) * align;
}

void verify_plan_invariants(std::span<const core::PieceSpec> pieces, const core::TierPlanInput& in,
                            const core::TierPlan& plan) {
  require(plan.pieces.size() == pieces.size(), "placement count equals piece count");
  require(plan.vram_count + plan.host_pinned_count + plan.disk_count == static_cast<int>(pieces.size()),
          "tier counts sum to piece count");

  std::size_t sum_vram = 0, sum_pin = 0, sum_disk = 0, sum_total = 0;
  int cnt_vram = 0, cnt_pin = 0, cnt_disk = 0;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> slab_ranges(plan.slabs.size());
  std::vector<int> slab_counts(plan.slabs.size(), 0);
  std::vector<std::size_t> slab_used(plan.slabs.size(), 0);

  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const std::size_t aligned = align_up_zero(pieces[i].bytes, in.piece_align_bytes);
    sum_total += aligned;
    const core::PiecePlacement& pl = plan.pieces[i];
    require(pl.device == pieces[i].device, "device preserved");
    if (pl.tier == core::ResidencyTier::vram) {
      require(pl.slab_index == -1 && pl.slab_offset_bytes == 0, "vram has no slab");
      sum_vram += aligned;
      ++cnt_vram;
    } else if (pl.tier == core::ResidencyTier::host_pinned) {
      require(aligned > 0, "0-byte piece never enters host_pinned");
      require(pl.slab_index >= 0 && static_cast<std::size_t>(pl.slab_index) < plan.slabs.size(),
              "valid slab_index");
      const std::size_t si = static_cast<std::size_t>(pl.slab_index);
      const core::SlabSpec& slab = plan.slabs[si];
      require(pl.slab_offset_bytes % in.piece_align_bytes == 0, "slab offset aligned");
      require(pl.slab_offset_bytes + aligned <= slab.bytes, "zero cross-slab straddling");
      require(slab.bytes <= in.slab_max_bytes, "slab respects slab_max_bytes");
      slab_ranges[si].emplace_back(pl.slab_offset_bytes, pl.slab_offset_bytes + aligned);
      ++slab_counts[si];
      slab_used[si] += aligned;
      sum_pin += aligned;
      ++cnt_pin;
    } else {
      require(pl.slab_index == -1 && pl.slab_offset_bytes == 0, "disk has no slab");
      sum_disk += aligned;
      ++cnt_disk;
    }
  }

  require(plan.vram_bytes == sum_vram && plan.vram_count == cnt_vram, "vram accounting exact");
  require(plan.host_pinned_bytes == sum_pin && plan.host_pinned_count == cnt_pin, "host_pinned accounting exact");
  require(plan.disk_bytes == sum_disk && plan.disk_count == cnt_disk, "disk accounting exact");
  require(plan.vram_bytes + plan.host_pinned_bytes + plan.disk_bytes == sum_total,
          "tier byte sum equals aligned total");
  require(plan.vram_bytes <= in.vram_budget_bytes || sum_vram == 0, "vram within budget");
  require(plan.host_pinned_bytes <= in.host_pin_budget_bytes || sum_pin == 0, "host_pinned within budget");
  require(plan.slabs.size() <= in.max_slabs, "slab count within max_slabs");

  for (std::size_t si = 0; si < plan.slabs.size(); ++si) {
    const core::SlabSpec& slab = plan.slabs[si];
    require(slab.bytes > 0 && slab.bytes <= in.slab_max_bytes, "non-empty bounded slab");
    require(slab.piece_count == slab_counts[si] && slab.piece_count > 0, "slab piece_count exact");
    require(slab.bytes == slab_used[si], "slab bytes match packed pieces");
    auto& ranges = slab_ranges[si];
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t k = 1; k < ranges.size(); ++k) {
      require(ranges[k - 1].second <= ranges[k].first, "non-overlapping ranges within slab");
    }
  }
}

void test_interleaved_edge_cases() {
  {
    const core::TierPlanInput in{.vram_budget_bytes = 4 * GiB,
                                 .host_pin_budget_bytes = 8 * GiB,
                                 .order = core::PlacementOrder::interleaved};
    const core::TierPlan plan = core::plan_tiers({}, in);
    verify_plan_invariants({}, in, plan);
    require(plan.slabs.empty() && plan.vram_bytes == 0 && plan.host_pinned_bytes == 0 && plan.disk_bytes == 0,
            "0 pieces produces empty plan");
  }

  {
    const std::vector<core::PieceSpec> one{{512 * MiB, 0}};
    const core::TierPlanInput in_vram{.vram_budget_bytes = 1 * GiB,
                                      .host_pin_budget_bytes = 1 * GiB,
                                      .order = core::PlacementOrder::interleaved};
    const core::TierPlan p_vram = core::plan_tiers(one, in_vram);
    verify_plan_invariants(one, in_vram, p_vram);
    require(p_vram.vram_count == 1 && p_vram.pieces[0].tier == core::ResidencyTier::vram, "1 piece -> vram");

    const core::TierPlanInput in_pin{.vram_budget_bytes = 256 * MiB,
                                     .host_pin_budget_bytes = 1 * GiB,
                                     .order = core::PlacementOrder::interleaved};
    const core::TierPlan p_pin = core::plan_tiers(one, in_pin);
    verify_plan_invariants(one, in_pin, p_pin);
    require(p_pin.host_pinned_count == 1 && p_pin.slabs.size() == 1, "1 piece -> host_pinned");

    const core::TierPlanInput in_disk{.vram_budget_bytes = 0,
                                      .host_pin_budget_bytes = 0,
                                      .order = core::PlacementOrder::interleaved};
    const core::TierPlan p_disk = core::plan_tiers(one, in_disk);
    verify_plan_invariants(one, in_disk, p_disk);
    require(p_disk.disk_count == 1 && p_disk.slabs.empty(), "1 piece -> disk");
  }

  {
    const std::vector<core::PieceSpec> pieces(16, core::PieceSpec{256 * MiB, 0});
    const core::TierPlanInput in_all{.vram_budget_bytes = 8 * GiB,
                                     .host_pin_budget_bytes = 8 * GiB,
                                     .order = core::PlacementOrder::interleaved};
    const core::TierPlan p_all = core::plan_tiers(pieces, in_all);
    verify_plan_invariants(pieces, in_all, p_all);
    require(p_all.vram_count == 16 && p_all.host_pinned_count == 0 && p_all.disk_count == 0, "all-resident");

    const core::TierPlanInput in_disk{.vram_budget_bytes = 0,
                                      .host_pin_budget_bytes = 0,
                                      .order = core::PlacementOrder::interleaved};
    const core::TierPlan p_disk = core::plan_tiers(pieces, in_disk);
    verify_plan_invariants(pieces, in_disk, p_disk);
    require(p_disk.disk_count == 16 && p_disk.vram_count == 0 && p_disk.host_pinned_count == 0, "all-disk");
  }
}

void test_interleaved_distribution_and_multi_slab() {
  const std::vector<core::PieceSpec> pieces(16, core::PieceSpec{500 * MiB, 0});
  const core::TierPlanInput in{
      .vram_budget_bytes = 2000 * MiB,
      .host_pin_budget_bytes = 3000 * MiB,
      .slab_max_bytes = 1200 * MiB,
      .max_slabs = 16,
      .piece_align_bytes = 256,
      .order = core::PlacementOrder::interleaved,
  };
  const core::TierPlan plan = core::plan_tiers(pieces, in);
  verify_plan_invariants(pieces, in, plan);
  require(plan.vram_count == 4 && plan.host_pinned_count == 6 && plan.disk_count == 6,
          "exact 4 vram + 6 host_pinned + 6 disk");
  require(plan.slabs.size() == 3, "6 x 500 MiB packs into 3 x 1000 MiB slabs under 1200 MiB cap");

  std::vector<int> vram_idx, pin_idx, disk_idx;
  for (int i = 0; i < 16; ++i) {
    const auto t = plan.pieces[static_cast<std::size_t>(i)].tier;
    if (t == core::ResidencyTier::vram) vram_idx.push_back(i);
    else if (t == core::ResidencyTier::host_pinned) pin_idx.push_back(i);
    else disk_idx.push_back(i);
  }
  require(vram_idx == (std::vector<int>{0, 4, 8, 12}), "vram pieces evenly stride-interleaved at 0,4,8,12");
  require(pin_idx.front() <= 2 && pin_idx.back() >= 13, "tier1 pieces span full range");
  require(disk_idx.front() <= 3 && disk_idx.back() >= 14, "disk pieces interleaved across full range");

  core::TierPlan spilled = plan;
  require(core::spill_tier1_from_slab(spilled, 1), "spill_tier1_from_slab succeeds on interleaved plan");
  require(spilled.slabs.size() == 1 && spilled.host_pinned_count == 2 && spilled.disk_count == 10,
          "interleaved spill retains slab 0 and moves slabs 1..2 to disk");
  verify_plan_invariants(pieces, in, spilled);
}

void test_interleaved_heterogeneous_and_max_slabs_cap() {
  const std::vector<core::PieceSpec> mixed = {
      {0, 0},
      {400 * MiB, 0},
      {3 * GiB, 0},
      {200 * MiB, 1},
      {400 * MiB, 0},
      {0, 0},
      {200 * MiB, 1},
      {400 * MiB, 0},
      {400 * MiB, 0},
      {400 * MiB, 0},
  };
  const core::TierPlanInput in{
      .vram_budget_bytes = 800 * MiB,
      .host_pin_budget_bytes = 16 * GiB,
      .slab_max_bytes = 600 * MiB,
      .max_slabs = 2,
      .piece_align_bytes = 256,
      .order = core::PlacementOrder::interleaved,
  };
  const core::TierPlan plan = core::plan_tiers(mixed, in);
  verify_plan_invariants(mixed, in, plan);
  require(plan.pieces[0].tier == core::ResidencyTier::vram && plan.pieces[5].tier == core::ResidencyTier::vram,
          "0-byte pieces placed in vram");
  require(plan.pieces[2].tier == core::ResidencyTier::disk, "piece > slab_max_bytes & > vram goes to disk");
  require(plan.slabs.size() <= 2, "max_slabs strictly enforced");
  require(plan.host_pinned_count >= 2, "max_slabs cap distributes Tier-1 pieces cleanly");

  const core::TierPlanInput def_in{.vram_budget_bytes = 800 * MiB, .host_pin_budget_bytes = 16 * GiB};
  require(def_in.order == core::PlacementOrder::prefix, "default PlacementOrder is prefix");
}

void test_interleaved_exact_ratio_and_tight_max_slabs() {
  {
    const std::vector<core::PieceSpec> p49(49, core::PieceSpec{100 * MiB, 0});
    const core::TierPlanInput in{
        .vram_budget_bytes = 700 * MiB,
        .host_pin_budget_bytes = 0,
        .order = core::PlacementOrder::interleaved,
    };
    const core::TierPlan plan = core::plan_tiers(p49, in);
    verify_plan_invariants(p49, in, plan);
    std::vector<int> vram_idx;
    for (int i = 0; i < 49; ++i) {
      if (plan.pieces[static_cast<std::size_t>(i)].tier == core::ResidencyTier::vram) vram_idx.push_back(i);
    }
    require(vram_idx == (std::vector<int>{0, 7, 14, 21, 28, 35, 42}),
            "49 uniform pieces with 7/49 budget yields exact {0,7,14,21,28,35,42}");
  }

  {
    const std::vector<core::PieceSpec> p12(12, core::PieceSpec{1228 * MiB, 0});
    const core::TierPlanInput in{
        .vram_budget_bytes = 0,
        .host_pin_budget_bytes = 64 * GiB,
        .slab_max_bytes = 2 * GiB,
        .max_slabs = 4,
        .piece_align_bytes = 256,
        .order = core::PlacementOrder::interleaved,
    };
    const core::TierPlan plan = core::plan_tiers(p12, in);
    verify_plan_invariants(p12, in, plan);
    require(plan.slabs.size() == 4 && plan.host_pinned_count == 4 && plan.disk_count == 8,
            "12 x 1.2 GiB with max_slabs=4 places exactly 4 Tier-1 pieces");
    std::vector<int> pin_idx;
    for (int i = 0; i < 12; ++i) {
      if (plan.pieces[static_cast<std::size_t>(i)].tier == core::ResidencyTier::host_pinned) pin_idx.push_back(i);
    }
    require(pin_idx == (std::vector<int>{0, 3, 6, 9}),
            "tight non-packing max_slabs evenly interleaves Tier-1 across [0..11] instead of prefix");
  }
}

void test_magi2_interleaved_vs_prefix_budgets() {
  std::vector<core::PieceSpec> pieces;
  pieces.reserve(1 + 4 * 3 + 36 * 9);
  pieces.push_back({140 * MiB, 0});
  for (int l = 0; l < 40; ++l) {
    const bool is_moe = (l >= 2 && l <= 37);
    if (!is_moe) {
      pieces.push_back({360 * MiB, 0});
      pieces.push_back({960 * MiB, 0});
      pieces.push_back({480 * MiB, 0});
    } else {
      pieces.push_back({320 * MiB, 0});
      for (int h = 0; h < 8; ++h) {
        pieces.push_back({920 * MiB, 0});
      }
    }
  }

  const std::size_t budgets[] = {8 * GiB, 12 * GiB, 16 * GiB, 24 * GiB};
  std::size_t prev_vram_bytes = 0;
  for (const std::size_t vram_budget : budgets) {
    const core::TierPlanInput in_inter{
        .vram_budget_bytes = vram_budget,
        .host_pin_budget_bytes = 48 * GiB,
        .slab_max_bytes = 2 * GiB,
        .max_slabs = 256,
        .piece_align_bytes = 256,
        .order = core::PlacementOrder::interleaved,
    };
    const core::TierPlanInput in_pref{
        .vram_budget_bytes = vram_budget,
        .host_pin_budget_bytes = 48 * GiB,
        .slab_max_bytes = 2 * GiB,
        .max_slabs = 256,
        .piece_align_bytes = 256,
        .order = core::PlacementOrder::prefix,
    };
    const core::TierPlan p_inter = core::plan_tiers(pieces, in_inter);
    const core::TierPlan p_pref = core::plan_tiers(pieces, in_pref);
    verify_plan_invariants(pieces, in_inter, p_inter);
    verify_plan_invariants(pieces, in_pref, p_pref);

    require(p_inter.pieces[0].tier == core::ResidencyTier::vram,
            "MAGI-2 interleaved keeps piece 0 (adapter) VRAM-resident when budget allows");
    require(p_inter.vram_bytes >= prev_vram_bytes, "MAGI-2 interleaved vram_bytes monotonic across 8/12/16/24 GiB");
    prev_vram_bytes = p_inter.vram_bytes;

    require(p_inter.vram_count > 0 && p_inter.host_pinned_count > 0 && p_inter.disk_count > 0,
            "MAGI-2 482B budget sweep populates all three tiers");

    std::size_t first_non_vram = pieces.size();
    std::size_t last_vram = 0;
    std::size_t first_disk = pieces.size();
    std::size_t last_pin = 0;
    int transitions = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      const auto t = p_inter.pieces[i].tier;
      if (t == core::ResidencyTier::vram) {
        last_vram = i;
      } else if (first_non_vram == pieces.size()) {
        first_non_vram = i;
      }
      if (t == core::ResidencyTier::host_pinned) {
        last_pin = i;
      } else if (t == core::ResidencyTier::disk && first_disk == pieces.size()) {
        first_disk = i;
      }
      if (i > 0 && p_inter.pieces[i - 1].tier != t) ++transitions;
    }
    require(last_vram > first_non_vram, "MAGI-2 interleaved spreads Tier-0 VRAM pieces past first streamed piece");
    require(last_pin > first_disk, "MAGI-2 interleaved alternates Tier-1 pinned and Tier-2 disk pieces");
    require(transitions >= 40, "MAGI-2 interleaved produces alternating tier transitions across layers");

    std::size_t pref_last_vram = 0;
    std::size_t pref_first_non_vram = pieces.size();
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (p_pref.pieces[i].tier == core::ResidencyTier::vram) {
        pref_last_vram = i;
      } else if (pref_first_non_vram == pieces.size()) {
        pref_first_non_vram = i;
      }
    }
    require(pref_last_vram < pref_first_non_vram, "MAGI-2 prefix packs all VRAM pieces strictly at front");

    if (p_inter.slabs.size() >= 3) {
      core::TierPlan spilled = p_inter;
      const std::size_t cut = p_inter.slabs.size() / 2;
      require(core::spill_tier1_from_slab(spilled, cut), "spill_tier1_from_slab succeeds on interleaved MAGI-2 plan");
      require(spilled.slabs.size() == cut, "interleaved spill truncates slab list at failed slab");
      require(spilled.host_pinned_count < p_inter.host_pinned_count && spilled.disk_count > p_inter.disk_count,
              "interleaved spill demotes tail slabs to Tier-2 disk");
      verify_plan_invariants(pieces, in_inter, spilled);
    }
  }
}

void test_plan_io_threads_hardware_and_memory_guards() {
  constexpr std::size_t k_staging = 128 * MiB + 16384;
  const os::HostBudget ample{
      .total_bytes = 64 * GiB,
      .avail_bytes = 48 * GiB,
      .pin_free_bytes = 32 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };

  require(os::plan_io_threads(1, ample, k_staging) == 2, "1 core -> 2");
  require(os::plan_io_threads(2, ample, k_staging) == 2, "2 cores -> 2");
  require(os::plan_io_threads(4, ample, k_staging) == 2, "4 cores -> 2");
  require(os::plan_io_threads(8, ample, k_staging) == 4, "8 cores -> 4");
  require(os::plan_io_threads(12, ample, k_staging) == 6, "12 cores -> 6");
  require(os::plan_io_threads(16, ample, k_staging) == 8, "16 cores -> 8");
  require(os::plan_io_threads(64, ample, k_staging) == 8, "64 cores capped at 8");

  const os::HostBudget zero_avail{
      .total_bytes = 64 * GiB,
      .avail_bytes = 0,
      .pin_free_bytes = 32 * GiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };
  require(os::plan_io_threads(32, zero_avail, k_staging) == 2,
          "total_bytes > 0 && avail_bytes == 0 caps to 2");

  const os::HostBudget unknown_host{
      .total_bytes = 0,
      .avail_bytes = 0,
      .pin_free_bytes = 0,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };
  require(os::plan_io_threads(32, unknown_host, k_staging) == 8,
          "total_bytes == 0 uses CPU-scaled worker count");

  const os::HostBudget no_pin{
      .total_bytes = 64 * GiB,
      .avail_bytes = 48 * GiB,
      .pin_free_bytes = 32 * GiB,
      .allow_pin = false,
      .budget_cap_bytes = 0,
  };
  require(os::plan_io_threads(32, no_pin, k_staging) == 2, "allow_pin == false caps to 2");

  const os::HostBudget low_pin{
      .total_bytes = 64 * GiB,
      .avail_bytes = 48 * GiB,
      .pin_free_bytes = 64 * MiB,
      .allow_pin = true,
      .budget_cap_bytes = 0,
  };
  require(os::plan_io_threads(32, low_pin, k_staging) == 2, "pin_free < staging_bytes caps to 2");

  require(os::effective_cpu_count() >= 1, "effective_cpu_count >= 1");
}

void test_tier1_pin_budget_and_staging_reserve() {
  constexpr std::size_t k_staging = 128 * MiB;
  constexpr std::size_t k_runtime = 2 * GiB;
  constexpr std::size_t k_headroom = 4 * GiB;

  {
    const core::Tier1Budget b = core::plan_tier1_budget(
        os::HostBudget{.avail_bytes = 46 * GiB, .pin_free_bytes = 48 * GiB, .allow_pin = true}, k_runtime, k_headroom);
    require(b.runtime_reserve_bytes == k_runtime, "64 GB host reserves caller runtime_reserve_bytes");
    require(b.host_pin_budget_bytes == (42 * GiB - k_runtime),
            "RAM-limited 64 GB host leaves 4 GiB OS floor + caller reserve");
  }

  {
    const core::Tier1Budget b = core::plan_tier1_budget(
        os::HostBudget{.avail_bytes = 56 * GiB, .pin_free_bytes = 48 * GiB, .allow_pin = true}, k_runtime, k_headroom);
    require(b.host_pin_budget_bytes == (48 * GiB - k_runtime),
            "pin-limited 64 GB host respects pin_free minus caller reserve");
  }

  {
    const core::Tier1Budget b = core::plan_tier1_budget(
        os::HostBudget{.avail_bytes = 5 * GiB, .pin_free_bytes = 1 * GiB, .allow_pin = true}, k_runtime, k_headroom);
    require(b.runtime_reserve_bytes == 1 * GiB && b.host_pin_budget_bytes == 0,
            "runtime_reserve >= raw_cap clamps cleanly without underflow");
  }

  {
    const core::Tier1Budget below_floor = core::plan_tier1_budget(
        os::HostBudget{.avail_bytes = 3 * GiB, .pin_free_bytes = 48 * GiB, .allow_pin = true}, k_runtime, k_headroom);
    require(below_floor.host_pin_budget_bytes == 0, "avail <= floor yields 0 Tier-1 pin budget");
    const core::Tier1Budget disallowed = core::plan_tier1_budget(
        os::HostBudget{.avail_bytes = 56 * GiB, .pin_free_bytes = 48 * GiB, .allow_pin = false}, k_runtime, k_headroom);
    require(disallowed.host_pin_budget_bytes == 0, "allow_pin == false yields 0 Tier-1 pin budget");
  }

  for (core::PlacementOrder order : {core::PlacementOrder::prefix, core::PlacementOrder::interleaved}) {
    const core::Tier1Budget near_floor = core::plan_tier1_budget(
        os::HostBudget{.avail_bytes = k_headroom + 1024 * MiB, .pin_free_bytes = 48 * GiB, .allow_pin = true}, 0,
        k_headroom);
    require(near_floor.host_pin_budget_bytes == 1024 * MiB, "near RAM floor keeps exact headroom above floor");

    const std::vector<core::PieceSpec> fits_near_floor(4, core::PieceSpec{256 * MiB, 0});
    const core::TierPlanInput in_near_fit{
        .vram_budget_bytes = 0,
        .host_pin_budget_bytes = near_floor.host_pin_budget_bytes,
        .staging_pin_reserve_bytes = k_staging,
        .slab_max_bytes = 1024 * MiB,
        .max_slabs = 16,
        .piece_align_bytes = 256,
        .order = order,
    };
    const core::TierPlan p_near_fit = core::plan_tiers(fits_near_floor, in_near_fit);
    verify_plan_invariants(fits_near_floor, in_near_fit, p_near_fit);
    require(p_near_fit.disk_count == 0 && p_near_fit.host_pinned_bytes == 1024 * MiB,
            "plan.disk_count == 0 near RAM floor pays zero Tier-2 staging tax");

    const std::vector<core::PieceSpec> overflow(10, core::PieceSpec{256 * MiB, 0});
    const core::TierPlanInput in_over{
        .vram_budget_bytes = 512 * MiB,
        .host_pin_budget_bytes = near_floor.host_pin_budget_bytes,
        .staging_pin_reserve_bytes = k_staging,
        .slab_max_bytes = 1024 * MiB,
        .max_slabs = 16,
        .piece_align_bytes = 256,
        .order = order,
    };
    const core::TierPlan p_over = core::plan_tiers(overflow, in_over);
    verify_plan_invariants(overflow, in_over, p_over);
    require(p_over.disk_count > 0, "overflow plan uses Tier-2 disk");
    require(p_over.host_pinned_bytes <= in_over.host_pin_budget_bytes - in_over.staging_pin_reserve_bytes,
            "Tier-2 overflow reserves staging_pin_reserve_bytes from host_pin_budget");
  }

  // HostBudget overload deduplicates avail - headroom via os::host_alloc_headroom_bytes and SSOT slab defaults.
  {
    static_assert(core::k_default_blas_workspace_bytes == (std::size_t(4) << 20));
    constexpr core::TierPlanInput defaults{};
    static_assert(defaults.slab_max_bytes == tela::cuda::k_pin_slice_bytes);
    static_assert(defaults.max_slabs == tela::cuda::k_pin_max_slices);

    const os::HostBudget hb_ram_limited{
        .total_bytes = 64 * GiB,
        .avail_bytes = 46 * GiB,
        .pin_free_bytes = 48 * GiB,
        .allow_pin = true,
        .budget_cap_bytes = 0,
    };
    const core::Tier1Budget t_ram = core::plan_tier1_budget(hb_ram_limited, k_runtime);
    require(t_ram.runtime_reserve_bytes == k_runtime && t_ram.host_pin_budget_bytes == (42 * GiB - k_runtime),
            "HostBudget overload derives 4 GiB floor via os::host_alloc_headroom_bytes");

    const core::Tier1Budget t_custom_floor = core::plan_tier1_budget(hb_ram_limited, k_runtime, 6 * GiB);
    require(t_custom_floor.host_pin_budget_bytes == (40 * GiB - k_runtime),
            "HostBudget overload respects stricter caller pin_headroom_bytes");

    const os::HostBudget hb_capped{
        .total_bytes = 64 * GiB,
        .avail_bytes = 12 * GiB,
        .pin_free_bytes = 12 * GiB,
        .allow_pin = true,
        .budget_cap_bytes = 16 * GiB,
    };
    // reserve = host_reserve_bytes(16 GiB) = 2 GiB -> headroom = 10 GiB -> 10 - 2 = 8 GiB.
    const core::Tier1Budget t_cap = core::plan_tier1_budget(hb_capped, k_runtime);
    require(t_cap.host_pin_budget_bytes == 8 * GiB,
            "HostBudget overload scales OS reserve to budget_cap_bytes");

    const os::HostBudget hb_unknown{
        .total_bytes = 0,
        .avail_bytes = 0,
        .pin_free_bytes = 16 * GiB,
        .allow_pin = true,
        .budget_cap_bytes = 0,
    };
    const core::Tier1Budget t_unk = core::plan_tier1_budget(hb_unknown, k_runtime);
    require(t_unk.host_pin_budget_bytes == 14 * GiB, "HostBudget unknown total falls back to pin_free - reserve");

    os::HostBudget hb_no_pin = hb_ram_limited;
    hb_no_pin.allow_pin = false;
    require(core::plan_tier1_budget(hb_no_pin, k_runtime).host_pin_budget_bytes == 0,
            "HostBudget allow_pin=false returns 0");
  }
}

}  // namespace

int main() {
  return check::run("core_tier_plan", [] {
    test_interleaved_edge_cases();
    test_interleaved_distribution_and_multi_slab();
    test_interleaved_heterogeneous_and_max_slabs_cap();
    test_interleaved_exact_ratio_and_tight_max_slabs();
    test_magi2_interleaved_vs_prefix_budgets();
    test_plan_io_threads_hardware_and_memory_guards();
    test_tier1_pin_budget_and_staging_reserve();
  });
}

#include "check.h"
#include "models/common/vram.h"

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

using check::require;
namespace vram = tela::vram;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

void check_safety_curve() {
  require(vram::safety_bytes(0) == vram::k_min_safety_bytes, "safety min clamp at 0");
  require(vram::safety_bytes(1 * GiB) == vram::k_min_safety_bytes, "safety min clamp at 1 GiB");
  require(vram::safety_bytes(3 * GiB) == 192 * MiB, "safety at 3 GiB must be 192 MiB");
  require(vram::safety_bytes(4 * GiB) == 256 * MiB, "safety at 4 GiB must be 256 MiB");
  require(vram::safety_bytes(8 * GiB) == 512 * MiB, "safety at 8 GiB must be 512 MiB");
  require(vram::safety_bytes(24 * GiB) == vram::k_max_safety_bytes, "safety max clamp at 24 GiB");
}

void check_roomy_32gb_fast_path() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 2900 * MiB, .ring_bytes = 740 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1700 * MiB, .ring_bytes = 740 * MiB, .extra_ms = 2.0},
  };
  const std::size_t budget = 32 * GiB - vram::k_ctx_overhead_bytes - vram::k_max_safety_bytes;
  const vram::Pick p = vram::pick(budget, blocks, opts, 24.0, 8.0);
  require(p.index == 0, "32 GB must pick baseline option 0");
  require(p.resident_blocks == 50, "32 GB must keep 50/50 resident");
  require(p.peak_bytes == 5 * MiB + 50 * 370 * MiB + 2900 * MiB, "32 GB peak excludes ring");
}

void check_24gb_snap_to_50_with_branch() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  std::vector<std::size_t> branch(50, 16 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB + 800 * MiB, .workspace_bytes = 2950 * MiB, .ring_bytes = 740 * MiB,
       .extra_ms = 0.0, .allow_graph = true},
      {.fixed_bytes = 5 * MiB + 800 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 740 * MiB,
       .extra_ms = 2.0, .allow_graph = true},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 772 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5, .allow_graph = false},
  };
  const std::size_t budget = 21500 * MiB;
  const vram::Pick p = vram::pick(budget, blocks, opts, 24.0, 8.0);
  require(p.index == 1, "24 GB int8+branch must pick qkv_chunk=2048 resident-branch option");
  require(p.resident_blocks == 50, "24 GB int8+branch must snap to 50/50 resident");
}

void check_mid_tier_residency_lift() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  std::vector<std::size_t> branch(50, 16 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB + 800 * MiB, .workspace_bytes = 2950 * MiB, .ring_bytes = 740 * MiB,
       .extra_ms = 0.0, .allow_graph = true},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 772 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5, .allow_graph = false},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 306 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5, .non_overlap_ms = 1.5, .allow_graph = false},
  };
  for (std::size_t tier_gb : {12, 8, 6}) {
    const std::size_t raw = tier_gb * GiB - vram::k_ctx_overhead_bytes;
    const std::size_t budget = raw - vram::safety_bytes(raw);
    const vram::Pick base = vram::pick(budget, blocks, std::span(opts).subspan(0, 1), 24.0, 8.0);
    const vram::Pick best = vram::pick(budget, blocks, opts, 24.0, 8.0);
    require(best.index > 0, "mid-tier must select levered option");
    require(best.resident_blocks > base.resident_blocks, "mid-tier must increase resident blocks");
  }
}

void check_sub3gb_ref2va_and_720p() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  std::vector<std::size_t> branch(50, 16 * MiB);
  const std::size_t raw = 3 * GiB - vram::k_ctx_overhead_bytes;
  const std::size_t budget = raw - vram::safety_bytes(raw);

  const std::vector<vram::Option> ref2va_opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1790 * MiB, .ring_bytes = 758 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1490 * MiB, .ring_bytes = 306 * MiB,
       .extra_block_bytes = branch, .extra_ms = 6.0, .non_overlap_ms = 1.5},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1200 * MiB, .ring_bytes = 306 * MiB,
       .extra_block_bytes = branch, .extra_ms = 16.0, .non_overlap_ms = 1.5},
  };
  const vram::Pick p1 = vram::pick(budget, blocks, ref2va_opts, 24.0, 8.0);
  require(p1.index == 1, "3 GB Ref2VA should pick G=2 linear_2slot");
  require(p1.resident_blocks < 50, "3 GB Ref2VA must stream non-resident blocks");
  require(p1.peak_bytes + vram::k_ctx_overhead_bytes <= 3 * GiB, "3 GB Ref2VA peak <= 3 GiB");

  const std::vector<vram::Option> hd_opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 2500 * MiB, .ring_bytes = 306 * MiB, .extra_ms = 6.0},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1800 * MiB, .ring_bytes = 306 * MiB, .extra_ms = 16.0},
  };
  const vram::Pick p2 = vram::pick(budget, blocks, hd_opts, 24.0, 12.0);
  require(p2.index == 1, "3 GB 720p 124f should pick G=4 linear_2slot");
  require(p2.peak_bytes + vram::k_ctx_overhead_bytes <= 3 * GiB, "3 GB 720p 124f peak <= 3 GiB");
}

void check_qwen3vl_and_vae_empty_blocks() {
  const std::vector<vram::Option> qwen_opts{
      {.fixed_bytes = 0, .workspace_bytes = 900 * MiB, .ring_bytes = 976 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 0, .workspace_bytes = 340 * MiB, .ring_bytes = 976 * MiB, .extra_ms = 1.0},
      {.fixed_bytes = 0, .workspace_bytes = 340 * MiB, .ring_bytes = 488 * MiB, .extra_ms = 50.0},
  };
  const vram::Pick q_mid = vram::pick(1500 * MiB, {}, qwen_opts, 24.0, 0.0);
  require(q_mid.index == 1, "Qwen mid budget must pick save_prefix=false 2-slot");
  const vram::Pick q_tight = vram::pick(1200 * MiB, {}, qwen_opts, 24.0, 0.0);
  require(q_tight.index == 2, "Qwen tight budget must pick 1-slot ring");

  const std::vector<vram::Option> vae_opts{
      {.fixed_bytes = 0, .workspace_bytes = 1100 * MiB, .ring_bytes = 0, .extra_ms = 0.0},
      {.fixed_bytes = 0, .workspace_bytes = 780 * MiB, .ring_bytes = 0, .extra_ms = 1.0},
  };
  const vram::Pick v = vram::pick(900 * MiB, {}, vae_opts, 24.0, 0.0);
  require(v.index == 1, "Video VAE must pick blend_per_batch when full buffer exceeds budget");
}

void check_boundaries_and_tiebreak() {
  std::vector<std::size_t> blocks(4, 256 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 100 * MiB, .workspace_bytes = 500 * MiB, .ring_bytes = 256 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 100 * MiB, .workspace_bytes = 500 * MiB, .ring_bytes = 256 * MiB, .extra_ms = 0.0},
  };
  const vram::Pick infeasible = vram::pick(0, blocks, opts, 0.0, 1.0);
  require(infeasible.index == -1, "budget=0 must return index=-1");
  require(infeasible.peak_bytes == 856 * MiB, "infeasible peak_bytes must equal min infeasible peak");

  const vram::Pick tie = vram::pick(1024 * MiB, blocks, opts, -5.0, 1.0);
  require(tie.index == 0, "equal cost must preserve simpler option 0 and clamp pcie_gbps");

  std::vector<std::size_t> extra(4, 64 * MiB);
  require(vram::fit_resident(640 * MiB, blocks, extra) == 2, "fit_resident with extra_block_bytes");
  require(vram::fit_resident(639 * MiB, blocks, extra) == 1, "fit_resident boundary");
  require(vram::fit_resident(0, blocks, extra) == 0, "fit_resident zero avail");
}

void check_sat_sub_and_budget_from_raw() {
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  require(vram::sat_add(10, 20) == 30, "sat_add normal");
  require(vram::sat_add(k_max - 10, 100) == k_max, "sat_add saturates on overflow");
  require(vram::sat_add(k_max, 1) == k_max, "sat_add saturates at SIZE_MAX");

  const std::vector<std::size_t> wrap_blocks{k_max - 10, 100};
  const std::vector<vram::Option> wrap_opts{{.fixed_bytes = 0, .workspace_bytes = 0, .ring_bytes = 0}};
  const vram::Pick p_wrap = vram::pick(1 * GiB, wrap_blocks, wrap_opts, 25.0, 1.0);
  require(p_wrap.index == 0 && p_wrap.resident_blocks == 0 && p_wrap.peak_bytes == 0,
          "vram::pick must saturate instead of wrapping infeasible blocks into 100% resident");
  require(vram::fit_resident(1 * GiB, wrap_blocks) == 0, "fit_resident saturates on huge block sizes");

  const std::vector<vram::Option> base_wrap_opts{{.fixed_bytes = k_max - 10, .workspace_bytes = 100, .ring_bytes = 0}};
  const vram::Pick p_base_wrap = vram::pick(1 * GiB, {}, base_wrap_opts, 25.0, 1.0);
  require(p_base_wrap.index == -1 && p_base_wrap.peak_bytes == k_max,
          "vram::pick base overflow must remain infeasible");

  require(vram::sat_sub(10, 3) == 7, "sat_sub normal");
  require(vram::sat_sub(3, 10) == 0, "sat_sub underflow clamp");
  require(vram::sat_sub(0, 0) == 0, "sat_sub zero");
  require(vram::budget_from_raw(0) == 0, "budget_from_raw 0");
  require(vram::budget_from_raw(64 * MiB) == 0, "budget_from_raw below min safety clamps to 0");
  require(vram::budget_from_raw(3 * GiB) == 3 * GiB - 192 * MiB, "budget_from_raw 3 GiB");
  require(vram::budget_from_raw(24 * GiB) == 24 * GiB - 512 * MiB, "budget_from_raw 24 GiB");
  require(!check::error_of([] { (void)vram::usable_bytes(999, 0, 0, 0); }).empty(), "usable_bytes throws on invalid device");
}

void check_usable_from_free_wddm_clamp() {
  const std::size_t cuda_free = 14950 * MiB;
  const std::size_t nvml_free = 4400 * MiB;
  require(vram::usable_from_free(cuda_free, nvml_free, true, 0, 0, 0) == vram::budget_from_raw(nvml_free),
          "WDDM over-report must clamp to physical NVML free bytes");
  require(vram::usable_from_free(cuda_free, nvml_free, false, 0, 0, 0) == vram::budget_from_raw(cuda_free),
          "fallback without NVML keeps cudaMemGetInfo free bytes");
  require(vram::usable_from_free(4000 * MiB, 8000 * MiB, true, 0, 0, 0) == vram::budget_from_raw(4000 * MiB),
          "min(cuda_free, nvml_free) never inflates above cuda_free");
  require(vram::usable_from_free(cuda_free, 800 * MiB, true, 3600 * MiB, 0, 0) == vram::budget_from_raw(4400 * MiB),
          "owned_bytes adds back to clamped physical free");
  require(vram::usable_from_free(cuda_free, 12 * GiB, true, 0, 8 * GiB, 512 * MiB) ==
              vram::sat_sub(vram::budget_from_raw(8 * GiB - vram::k_ctx_overhead_bytes), 512 * MiB),
          "explicit cap_bytes and fixed_bytes still apply after NVML clamp");

  const std::vector<std::size_t> blocks(50, 370 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 2900 * MiB, .ring_bytes = 740 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1700 * MiB, .ring_bytes = 306 * MiB, .extra_ms = 2.0},
  };
  for (const auto& [tier_gb, nvml_free_gb] : std::array<std::pair<std::size_t, std::size_t>, 3>{
           {{16, 14}, {12, 10}, {8, 6}}}) {
    const std::size_t wddm_inflated = (tier_gb + 14) * GiB;
    const std::size_t clamped_budget = vram::usable_from_free(wddm_inflated, nvml_free_gb * GiB, true, 0, 0, 0);
    const std::size_t unclamped_budget = vram::usable_from_free(wddm_inflated, nvml_free_gb * GiB, false, 0, 0, 0);
    const vram::Pick p_clamped = vram::pick(clamped_budget, blocks, opts, 24.0, 8.0);
    const vram::Pick p_unclamped = vram::pick(unclamped_budget, blocks, opts, 24.0, 8.0);
    require(p_clamped.index >= 0 && p_clamped.resident_blocks < 50 && p_clamped.peak_bytes <= nvml_free_gb * GiB,
            "WDDM-clamped consumer GPU must stream blocks within physical NVML free VRAM");
    require(p_clamped.resident_blocks < p_unclamped.resident_blocks,
            "WDDM clamp must prevent inflated shared-RAM cuda_free from over-allocating resident blocks");
  }
}

void check_usable_from_uma_free() {
  constexpr std::size_t k_spark_total = (std::size_t(1196) * GiB) / 10;
  constexpr std::size_t k_spark_headroom = vram::uma_os_headroom_bytes(k_spark_total);
  static_assert(k_spark_headroom == k_spark_total / 16);

  std::size_t prev_headroom = 0;
  for (std::size_t total : {std::size_t(0), 4 * GiB, 8 * GiB, 16 * GiB, 32 * GiB, 64 * GiB, k_spark_total, 256 * GiB}) {
    const std::size_t h = vram::uma_os_headroom_bytes(total);
    require(h <= total / 4, "UMA headroom must never exceed total / 4");
    require(h >= prev_headroom, "UMA headroom must be monotonic non-decreasing");
    prev_headroom = h;
  }

  const tela::os::HostMemInfo warm_spark{k_spark_total, 100 * GiB, 100 * GiB, 0};
  const std::size_t warm_budget = vram::usable_from_uma_free(20 * GiB, k_spark_total, warm_spark, 0, 0, 0);
  const std::size_t naive_budget = vram::usable_from_free(20 * GiB, 0, false, 0, 0, 0);
  require(warm_budget == vram::budget_from_raw(100 * GiB - k_spark_headroom),
          "warm Spark UMA must count reclaimable page cache minus OS headroom");
  require(warm_budget > 90 * GiB && warm_budget > naive_budget * 4,
          "warm Spark UMA sees >90 GiB while MemFree-only cudaMemGetInfo drops to 20 GiB");

  const std::vector<std::size_t> dit_blocks(50, 390 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 26 * GiB, .workspace_bytes = 3 * GiB, .ring_bytes = 780 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 26 * GiB, .workspace_bytes = 1700 * MiB, .ring_bytes = 390 * MiB, .extra_ms = 2.0},
  };
  const vram::Pick warm_pick = vram::pick(warm_budget, dit_blocks, opts, 58.0, 8.0);
  const vram::Pick naive_pick = vram::pick(naive_budget, dit_blocks, opts, 58.0, 8.0);
  require(warm_pick.index == 0 && warm_pick.resident_blocks == 50,
          "warm Spark UMA keeps text encoder + 50/50 DiT resident with zero evictions");
  require(naive_pick.index < 0, "MemFree-only 20 GiB budget falsely forces text eviction / parking");

  const tela::os::HostMemInfo tight_spark{k_spark_total, 12 * GiB, 12 * GiB, 0};
  const std::size_t tight_budget = vram::usable_from_uma_free(4 * GiB, k_spark_total, tight_spark, 0, 0, 0);
  require(tight_budget == vram::budget_from_raw(12 * GiB - k_spark_headroom),
          "tight UMA host must reserve full OS headroom to prevent GB10 kernel freeze");
  require(tight_budget < 5 * GiB && tight_budget > 3 * GiB, "tight 12 GiB UMA leaves >7 GiB OS headroom");

  const tela::os::HostMemInfo cold_16g{16 * GiB, 13 * GiB, 13 * GiB, 0};
  require(vram::usable_from_uma_free(13 * GiB, 16 * GiB, cold_16g, 0, 0, 0) ==
              vram::budget_from_raw(13 * GiB - vram::uma_os_headroom_bytes(16 * GiB)),
          "cold-boot tight UMA must still reserve full OS headroom even when cuda_free equals avail");

  const tela::os::HostMemInfo critical_spark{k_spark_total, 6 * GiB, 6 * GiB, 0};
  require(vram::usable_from_uma_free(0, k_spark_total, critical_spark, 0, 0, 0) == 0,
          "critically tight UMA saturates cleanly to 0 below OS headroom when cuda_free is 0");
  require(vram::usable_from_uma_free(2 * GiB, k_spark_total, critical_spark, 0, 0, 0) == 0,
          "critically tight UMA reserves OS headroom even when cuda_free is non-zero");

  const tela::os::HostMemInfo commit_clamped{k_spark_total, 90 * GiB, 40 * GiB, 0};
  require(vram::usable_from_uma_free(20 * GiB, k_spark_total, commit_clamped, 0, 0, 0) ==
              vram::budget_from_raw(40 * GiB - k_spark_headroom),
          "UMA clamps to min(available_bytes, commit_available_bytes)");

  const tela::os::HostMemInfo cgroup_capped{24 * GiB, 20 * GiB, 20 * GiB, 0};
  require(vram::usable_from_uma_free(38 * GiB, k_spark_total, cgroup_capped, 0, 0, 0) ==
              vram::budget_from_raw(20 * GiB - vram::uma_os_headroom_bytes(24 * GiB)),
          "UMA clamps to Linux cgroup memory.max even when host-wide cuda_free exceeds cgroup limit");

  const tela::os::HostMemInfo host_budget_1b{1, 0, 0, 0};
  require(vram::usable_from_uma_free(38 * GiB, k_spark_total, host_budget_1b, 0, 3 * GiB, 0) == 0,
          "UMA respects 1-byte unified host/cgroup budget rather than bypassing via host-wide cuda_free");

  const std::size_t max_hw = k_spark_total - k_spark_headroom;
  require(vram::usable_from_uma_free(20 * GiB, k_spark_total, warm_spark, 20 * GiB, 0, 0) ==
              vram::budget_from_raw(max_hw),
          "UMA owned_bytes add-back never exceeds total_bytes - OS headroom");
  require(vram::usable_from_uma_free(20 * GiB, k_spark_total, warm_spark, 0, 24 * GiB, 512 * MiB) ==
              vram::sat_sub(vram::budget_from_raw(24 * GiB - vram::k_ctx_overhead_bytes), 512 * MiB),
          "UMA honors explicit cap_bytes and fixed_bytes");

  const tela::os::HostMemInfo unknown_host{};
  require(vram::usable_from_uma_free(30 * GiB, k_spark_total, unknown_host, 0, 0, 0) ==
              vram::budget_from_raw(30 * GiB),
          "UMA falls back to cuda_free when host_mem_info is unavailable");
}

}

int main() {
  return check::run("vram_pick", [] {
    check_safety_curve();
    check_roomy_32gb_fast_path();
    check_24gb_snap_to_50_with_branch();
    check_mid_tier_residency_lift();
    check_sub3gb_ref2va_and_720p();
    check_qwen3vl_and_vae_empty_blocks();
    check_boundaries_and_tiebreak();
    check_sat_sub_and_budget_from_raw();
    check_usable_from_free_wddm_clamp();
    check_usable_from_uma_free();
  });
}

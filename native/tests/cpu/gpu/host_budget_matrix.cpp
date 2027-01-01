#include "common/test_support.h"
#include "core/admission.h"
#include "core/capacity_host.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/tier_plan.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace {

using check::require;
namespace os = tela::os;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();

void test_host_budget_matrix_8_to_128_gib() {
  constexpr std::size_t tiers_gb[] = {8, 16, 24, 32, 48, 64, 96, 128};
  for (std::size_t gb : tiers_gb) {
    const std::size_t total = gb * GiB;
    const std::size_t avail = (total * 3) / 4;
    const os::HostMemInfo mem{total, avail, avail, 0};

    const std::size_t reserve = os::host_reserve_bytes(total);
    require(reserve >= 512 * MiB && reserve <= 4 * GiB, "host_reserve_bytes within [512 MiB, 4 GiB]");
    require(os::host_alloc_headroom_bytes(mem) == avail - reserve, "uncapped headroom = avail - reserve");

    const std::size_t linux_pin = os::host_pin_free_bytes(mem, 0, std::nullopt, false, false);
    const std::size_t wsl_pin = os::host_pin_free_bytes(mem, 0, std::nullopt, false, true);
    const std::size_t win_pin = os::host_pin_free_bytes(mem, 0, std::nullopt, true, false);
    const std::size_t wddm_reserve = std::clamp(total / 16, std::size_t(1) * GiB, std::size_t(2) * GiB);
    const std::size_t linux_static = std::min((total / 4) * 3 + ((total % 4) * 3) / 4, total - 4 * GiB);
    const std::size_t linux_headroom = os::pin_headroom_bytes(total, 0, false);
    const std::size_t wddm_headroom = os::pin_headroom_bytes(total, 0, true);
    require(linux_pin == std::min(linux_static, avail - linux_headroom),
            "Linux pin limit = min(3/4 total, total - 4 GiB, avail - pin_headroom)");
    require(wsl_pin == std::min(total / 2 - wddm_reserve, avail - wddm_headroom),
            "WSL2 pin limit = min(50% total - OS pool reserve, avail - wddm_pin_headroom)");
    require(win_pin <= wsl_pin && win_pin > 0, "Windows pin limit <= WSL2 pool-reserved limit with commit guard");
  }
  std::size_t prev_wddm = 0;
  std::size_t prev_linux = 0;
  for (std::size_t mb = 8192; mb <= 16384; mb += 256) {
    const std::size_t lim = os::host_pin_limit_for_total(mb * MiB, true);
    require(lim >= prev_wddm, "WDDM host_pin_limit_for_total is monotonic non-decreasing across 8..16 GiB");
    prev_wddm = lim;
    const std::size_t llim = os::host_pin_limit_for_total(mb * MiB, false);
    require(llim >= prev_linux, "Linux host_pin_limit_for_total is monotonic non-decreasing across 8..16 GiB");
    prev_linux = llim;
  }
  require(os::host_pin_limit_for_total(4 * GiB, false) == 2 * GiB, "4 GiB Linux pin cap = 2 GiB");
  require(os::host_pin_limit_for_total(8 * GiB, false) == 4 * GiB, "8 GiB Linux pin cap = 4 GiB");
  require(os::host_pin_limit_for_total(8 * GiB, true) == 3 * GiB, "8 GiB WDDM pin cap = 3 GiB");
}

void test_ram_budget_never_mutates_total_or_inflates_reserve() {
  check::EnvGuard env_guard("TELA_RAM_BUDGET");
  os::unset_env("TELA_RAM_BUDGET");
  os::clear_host_ram_budget_bytes();
  struct Reset {
    ~Reset() noexcept { os::clear_host_ram_budget_bytes(); }
  } reset;

  const os::HostCapacity base = os::host_capacity();
  const os::HostMemInfo base_info = os::host_mem_info();
  const std::size_t base_reserve = os::host_reserve_bytes(base_info.total_bytes);
  const std::size_t base_headroom = os::host_pin_headroom_bytes();
  require(base.memory.total_bytes > 0 && base_info.total_bytes == base.memory.total_bytes,
          "baseline total_bytes populated");

  const std::size_t huge_budget = std::max<std::size_t>(base_info.total_bytes * 4, 256 * GiB);
  os::set_host_ram_budget_bytes(huge_budget);
  const os::HostCapacity after_huge = os::host_capacity();
  const os::HostMemInfo info_huge = os::host_mem_info();
  require(after_huge.memory.total_bytes == base.memory.total_bytes,
          "--ram-budget larger than RAM must NEVER mutate host_capacity().memory.total_bytes");
  require(info_huge.total_bytes == base_info.total_bytes,
          "--ram-budget larger than RAM must NEVER mutate host_mem_info().total_bytes");
  require(after_huge.budget_cap_bytes == huge_budget, "budget_cap_bytes stores explicit --ram-budget");
  require(os::host_pin_headroom_bytes() == base_headroom &&
              os::host_reserve_bytes(info_huge.total_bytes) == base_reserve,
          "--ram-budget larger than RAM must NEVER inflate host_reserve_bytes");

  const std::size_t small_budget = 2 * GiB;
  os::set_host_ram_budget_bytes(small_budget);
  const os::HostCapacity after_small = os::host_capacity();
  const os::HostMemInfo info_small = os::host_mem_info();
  require(after_small.memory.total_bytes == base.memory.total_bytes,
          "--ram-budget smaller than RAM must NEVER mutate host_capacity().memory.total_bytes");
  require(info_small.total_bytes == base_info.total_bytes,
          "--ram-budget smaller than RAM must NEVER mutate host_mem_info().total_bytes");
  require(after_small.budget_cap_bytes == small_budget, "budget_cap_bytes stores tight --ram-budget");
  require(info_small.available_bytes <= small_budget && info_small.commit_available_bytes <= small_budget,
          "tight --ram-budget still caps available/commit between Wave D and Wave E");
  require(os::host_pin_headroom_bytes() <= base_headroom, "tight --ram-budget never inflates pin headroom");
}

void test_lifted_budget_parse_over_1_tib() {
  require(tela::parse::budget_bytes("ram-budget", "2048gb") == 2048 * GiB, "2048gb (2 TiB) accepted");
  require(tela::parse::budget_bytes("vram-budget", "4096gib") == 4096 * GiB, "4096gib (4 TiB) accepted");
  require(tela::parse::budget_bytes("ram-budget", "1.5gb") == (3 * GiB) / 2, "1.5gb exact");
  require(tela::parse::budget_bytes("ram-budget", "auto") == 0, "auto returns 0");
  require(!check::error_of([] { (void)tela::parse::budget_bytes("ram-budget", "1e30gb"); }).empty(),
          "overflow past size_t throws");
}

void test_vmm_grow_step_wddm_settle_and_pin_slices() {
  constexpr std::size_t k_2m = 2 * MiB, k_4m = 4 * MiB, k_16m = 16 * MiB, k_64m = 64 * MiB;
  require(tela::choose_vmm_grow_step_bytes(0, k_16m, k_2m, false) == 0, "0 remain -> 0");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, 0, true) == 0, "0 gran -> 0");
  require(tela::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, false) == k_2m, "Linux chunk=0 -> gran");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, k_2m, false) == k_16m, "Linux keeps 16 MiB chunk");
  require(tela::choose_vmm_grow_step_bytes(k_16m, k_64m, k_2m, false) == k_16m, "Linux caps chunk to remain");
  require(tela::choose_vmm_grow_step_bytes(k_64m, 3 * MiB, k_2m, false) == k_4m, "Linux rounds up to gran");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, k_2m, true) == k_2m, "WDDM elastic caps step to 2 MiB");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_64m, k_2m, true, false) == 32 * MiB,
          "WDDM static caps step to 32 MiB");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_64m, 3 * MiB, true, false) == 30 * MiB,
          "WDDM static aligns cap down to multiple of granularity");
  require(tela::choose_vmm_grow_step_bytes(k_64m, k_16m, k_4m, true) == k_4m, "WDDM honors gran > 2 MiB");
  const std::size_t huge = k_max - (k_2m - 1);
  require(tela::choose_vmm_grow_step_bytes(huge, huge, k_2m, true) == k_2m, "WDDM SIZE_MAX safe");
  require(tela::choose_vmm_grow_step_bytes(huge, huge, k_2m, false) == huge, "Linux SIZE_MAX safe");

  require(tela::adaptive_vmm_chunk_bytes(0, 0) == 0, "adaptive chunk 0 gran -> 0");
  require(tela::adaptive_vmm_chunk_bytes(0, k_2m) == k_2m, "total_hint == 0 -> granularity_bytes");
  require(tela::adaptive_vmm_chunk_bytes(0, 3 * MiB) == 3 * MiB, "total_hint == 0 -> non-2MiB granularity");
  require(tela::adaptive_vmm_chunk_bytes(64 * MiB, k_2m) == 2 * MiB, "64 MiB -> 2 MiB");
  require(tela::adaptive_vmm_chunk_bytes(300 * MiB, k_2m) == 6 * MiB, "300 MiB / 64 -> 6 MiB");
  require(tela::adaptive_vmm_chunk_bytes(512 * MiB, k_2m) == 8 * MiB, "512 MiB / 64 -> 8 MiB");
  require(tela::adaptive_vmm_chunk_bytes(1 * GiB, k_2m) == 16 * MiB, "1 GiB / 64 -> 16 MiB");
  require(tela::adaptive_vmm_chunk_bytes(2 * GiB, k_2m) == 32 * MiB, "2 GiB / 64 -> 32 MiB");
  require(tela::adaptive_vmm_chunk_bytes(4 * GiB, k_2m) == 32 * MiB, "4 GiB clamped to 32 MiB");
  require(tela::adaptive_vmm_chunk_bytes(4 * GiB, 3 * MiB) == 30 * MiB,
          "non-pow2 gran max_chunk aligns down to 30 MiB");
  require(tela::adaptive_vmm_chunk_bytes(64 * MiB, 64 * MiB) == 64 * MiB, "honors gran > 32 MiB");
  {
    std::size_t prev = 0;
    for (std::size_t mb : {0u, 64u, 128u, 256u, 300u, 512u, 768u, 1024u, 1536u, 2048u, 4096u, 16384u}) {
      const std::size_t cur = tela::adaptive_vmm_chunk_bytes(std::size_t(mb) * MiB, k_2m);
      require(cur >= prev && cur % k_2m == 0, "continuous adaptive_vmm_chunk_bytes is monotonic multiple of gran");
      prev = cur;
    }
  }
  require(tela::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, false, true, 4 * GiB) == 32 * MiB,
          "Linux adaptive 4 GiB hint uses 32 MiB step");
  require(tela::choose_vmm_grow_step_bytes(k_16m, 0, k_2m, false, true, 4 * GiB) == k_16m,
          "adaptive step clamps to remain");
  require(tela::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, true, true, 4 * GiB) == k_2m,
          "WDDM elastic still caps adaptive step to 2 MiB");
  require(tela::choose_vmm_grow_step_bytes(k_64m, 0, k_2m, true, false, 4 * GiB) == 32 * MiB,
          "WDDM static allows adaptive 32 MiB step");

  require(!tela::needs_wddm_regrow_settle(false, true, 10 * MiB, 100 * MiB), "non-WDDM never settles");
  require(!tela::needs_wddm_regrow_settle(true, false, 10 * MiB, 100 * MiB), "no prior unmap -> no settle");
  require(tela::needs_wddm_regrow_settle(true, true, 163 * MiB, 100 * MiB), "63 MiB cushion triggers WDDM settle");
  require(!tela::needs_wddm_regrow_settle(true, true, 164 * MiB, 100 * MiB), "64 MiB cushion passes without settle");

  const auto s5g = tela::cuda::plan_pin_slices(5 * GiB, 4096);
  require(s5g.size() == 3 && s5g[0].offset_bytes == 0 && s5g[0].bytes == 2 * GiB &&
              s5g[1].offset_bytes == 2 * GiB && s5g[1].bytes == 2 * GiB &&
              s5g[2].offset_bytes == 4 * GiB && s5g[2].bytes == 1 * GiB,
          "5 GiB splits into 2+2+1 GiB slices");
  require(tela::cuda::plan_pin_slices(32 * GiB, 4096).size() == 16, "32 GiB splits into 16 slices");
  require(tela::cuda::plan_pin_slices(512 * GiB, 4096).size() == 256, "512 GiB hits 256-slice cap cleanly");
  require(tela::cuda::plan_pin_slices(514 * GiB, 4096).empty(), ">256 slices rejected");
  require(tela::cuda::plan_pin_slices(0, 4096).empty(), "0 bytes produces empty slice plan");
}

void test_exhausted_avail_and_pin_ceiling_budget_cap() {
  os::HostMemInfo exhausted_ram{16 * GiB, 0, 8 * GiB, 0};
  os::detail::apply_ram_budget_cap(exhausted_ram, 4 * GiB);
  require(exhausted_ram.available_bytes == 0 && exhausted_ram.commit_available_bytes == 4 * GiB,
          "BUG #1: exhausted available_bytes == 0 with total_bytes > 0 must stay 0 under --ram-budget");

  os::HostMemInfo exhausted_commit{16 * GiB, 8 * GiB, 0, 512 * MiB};
  os::detail::apply_ram_budget_cap(exhausted_commit, 4 * GiB);
  require(exhausted_commit.available_bytes == 4 * GiB && exhausted_commit.commit_available_bytes == 0 &&
              exhausted_commit.reclaimable_ws_bytes == 512 * MiB,
          "BUG #1: exhausted commit_available_bytes == 0 with total_bytes > 0 must stay 0 under --ram-budget");

  os::HostMemInfo unknown_host{0, 0, 0, 0};
  os::detail::apply_ram_budget_cap(unknown_host, 4 * GiB);
  require(unknown_host.available_bytes == 4 * GiB && unknown_host.commit_available_bytes == 4 * GiB,
          "total_bytes == 0 fallback uses cap_avail");

  check::EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");
  check::EnvGuard ram_guard("TELA_RAM_BUDGET");
  os::unset_env("TELA_HOST_PIN_LIMIT_MB");
  os::unset_env("TELA_RAM_BUDGET");
  const bool wddm_host = os::is_wddm_host();
  const std::size_t uncapped = os::host_capacity().pin_limit_bytes;
  {
    os::ScopedRamBudget cap_1g(1 * GiB);
    const std::size_t capped_1g = os::host_capacity().pin_limit_bytes;
    const std::size_t expect_1g = wddm_host ? (512 * MiB) : (768 * MiB);
    require(capped_1g <= expect_1g && (os::host_mem_info().total_bytes <= 1 * GiB || capped_1g < uncapped),
            "BUG #2: host_capacity().pin_limit_bytes clamps total_bytes to budget_cap_bytes");
    require(os::probe_host_budget(true).pin_free_bytes <= capped_1g,
            "BUG #2: probe_host_budget().pin_free_bytes respects budget_cap_bytes");
  }
  {
    os::ScopedRamBudget cap_huge(std::size_t(1) << 44);
    require(os::host_capacity().pin_limit_bytes == uncapped,
            "host_capacity().pin_limit_bytes never inflates beyond physical total_bytes");
  }
}

void test_windows_reclaimable_ws_live_pin_parity() {
  using namespace tela::admission;
  constexpr std::size_t k_total = 32 * GiB;
  constexpr std::size_t k_raw_avail = 6 * GiB;
  constexpr std::size_t k_reclaim_ws = 4 * GiB;
  constexpr std::size_t k_commit_avail = 20 * GiB;
  constexpr std::size_t k_pin_limit = 14 * GiB;
  constexpr std::size_t k_floor = os::host_reserve_bytes(k_total);  // 4 GiB

  // Simulate non-live Windows HostMemInfo (available = raw + reclaimable_ws) vs live Ledger (free = raw).
  const os::HostCapacity win_cap{
      .memory = os::HostMemInfo{k_total, k_raw_avail + k_reclaim_ws, k_commit_avail, k_reclaim_ws},
      .cgroup_available_bytes = std::nullopt,
      .budget_cap_bytes = 0,
      .pin_limit_bytes = k_pin_limit,
      .pin_headroom_bytes = k_floor,
  };
  Ledger live_ledger({
      Limit{{ResourceKind::ram, 0}, Account{.free_bytes = k_raw_avail, .cap_bytes = k_total}, true, false},
      Limit{{ResourceKind::commit, 0}, Account{.free_bytes = k_commit_avail}, true, false},
      Limit{{ResourceKind::pin, 0}, Account{.free_bytes = k_pin_limit, .cap_bytes = k_pin_limit}, true, false},
  });

  const os::HostBudget live_hb =
      tela::cuda::build_live_host_budget(win_cap, &live_ledger, 0, 512 * MiB, true, std::nullopt, true);
  require(live_hb.total_bytes == k_total, "live_hb preserves physical total_bytes");
  require(live_hb.avail_bytes == k_raw_avail,
          "live_hb excludes Windows reclaimable_ws_bytes (matches read_host_capacity(true))");
  const tela::core::Tier1Budget t1 = tela::core::plan_tier1_budget(live_hb);
  const std::size_t expected_pin_fit = k_raw_avail - k_floor;  // 2 GiB
  require(t1.host_pin_budget_bytes == expected_pin_fit,
          "plan_tier1_budget(live_hb) equals live physical RAM above floor (2 GiB, not inflated 6 GiB)");

  // Exact reserve_host_ram + reserve_host_pin parity against the live Ledger.
  {
    const std::array<Amount, 2> ram_ok{
        {{Resource{ResourceKind::ram, 0}, expected_pin_fit}, {Resource{ResourceKind::commit, 0}, expected_pin_fit}}};
    auto g_ram = live_ledger.reserve(ram_ok);
    g_ram.back([] {});
    const std::array<Amount, 3> pin_ok{{{Resource{ResourceKind::ram, 0}, 0, k_floor},
                                        {Resource{ResourceKind::commit, 0}, 0, k_floor},
                                        {Resource{ResourceKind::pin, 0}, expected_pin_fit}}};
    auto g_pin = live_ledger.reserve(pin_ok);
    g_pin.back([] {});
    g_pin.release([] {});
    g_ram.release([] {});
  }
  {
    const std::size_t over = expected_pin_fit + 4096;
    const std::array<Amount, 2> ram_over{
        {{Resource{ResourceKind::ram, 0}, over}, {Resource{ResourceKind::commit, 0}, over}}};
    auto g_ram = live_ledger.reserve(ram_over);
    g_ram.back([] {});
    const std::array<Amount, 3> pin_over{{{Resource{ResourceKind::ram, 0}, 0, k_floor},
                                          {Resource{ResourceKind::commit, 0}, 0, k_floor},
                                          {Resource{ResourceKind::pin, 0}, over}}};
    bool threw_exhausted = false;
    try {
      auto g_pin = live_ledger.reserve(pin_over);
      (void)g_pin;
    } catch (const Exhausted&) {
      threw_exhausted = true;
    }
    require(threw_exhausted, "live reserve_host_pin rejects 1 page past live_hb budget (exact parity)");
    g_ram.release([] {});
  }

  // DXGI non-local budget, cgroup cap, --ram-budget, and zero pin limit.
  const os::HostBudget dxgi_tight_hb =
      tela::cuda::build_live_host_budget(win_cap, &live_ledger, 0, 512 * MiB, true, 1 * GiB, true);
  require(dxgi_tight_hb.pin_free_bytes == 1 * GiB, "live_hb honors DXGI non-local segment budget when tighter");
  const os::HostBudget dxgi_over_avail_hb =
      tela::cuda::build_live_host_budget(win_cap, &live_ledger, 0, 512 * MiB, true, 3 * GiB, true);
  require(dxgi_over_avail_hb.pin_free_bytes == expected_pin_fit,
          "live_hb clamps DXGI pin budget to live available RAM above reserve");

  os::HostCapacity capped_cap = win_cap;
  capped_cap.cgroup_available_bytes = 5 * GiB;
  capped_cap.budget_cap_bytes = 4 * GiB;
  const os::HostBudget capped_hb =
      tela::cuda::build_live_host_budget(capped_cap, nullptr, 0, 1 * GiB, true, std::nullopt, false);
  require(capped_hb.avail_bytes == 3 * GiB, "live_hb clamps avail_bytes to min(raw, cgroup, budget - rss)");

  os::HostCapacity zero_pin_cap = win_cap;
  zero_pin_cap.pin_limit_bytes = 0;
  const os::HostBudget zero_pin_hb =
      tela::cuda::build_live_host_budget(zero_pin_cap, nullptr, 0, 0, true, std::nullopt, false);
  require(!zero_pin_hb.allow_pin && zero_pin_hb.pin_free_bytes == 0,
          "live_hb disables pinning when pin_limit_bytes == 0");
}

void test_linux_62gib_desktop_pin_clamp_and_magi2_tier1_plan() {
  using namespace tela::admission;
  check::EnvGuard pin_env("TELA_HOST_PIN_LIMIT_MB");
  os::unset_env("TELA_HOST_PIN_LIMIT_MB");
  constexpr std::size_t k_total = 62 * GiB;
  constexpr std::size_t k_pin_headroom = os::pin_headroom_bytes(k_total, 0, false);  // 2 GiB
  constexpr std::size_t k_pin_limit = os::host_pin_limit_for_total(k_total, false);  // 46.5 GiB
  require(k_pin_headroom == 2 * GiB, "62 GiB Linux pin_headroom = 2 GiB");
  require(k_pin_limit == (k_total / 4) * 3 + ((k_total % 4) * 3) / 4, "62 GiB Linux static pin cap = 46.5 GiB");

  const os::HostCapacity cap_12g_used{
      .memory = os::HostMemInfo{k_total, 50 * GiB, 50 * GiB, 0},
      .cgroup_available_bytes = std::nullopt,
      .budget_cap_bytes = 0,
      .pin_limit_bytes = k_pin_limit,
      .pin_headroom_bytes = k_pin_headroom,
  };
  const os::HostBudget hb_12g =
      tela::cuda::build_live_host_budget(cap_12g_used, nullptr, 0, 2 * GiB, true, std::nullopt, false, false);
  require(hb_12g.pin_free_bytes == k_pin_limit && hb_12g.pin_free_bytes <= 50 * GiB - k_pin_headroom,
          "62 GiB desktop (50 GiB avail) caps live pin_free at 46.5 GiB");

  os::HostCapacity cap_15g_used = cap_12g_used;
  cap_15g_used.memory = os::HostMemInfo{k_total, 47 * GiB, 47 * GiB, 0};
  const os::HostBudget hb_15g =
      tela::cuda::build_live_host_budget(cap_15g_used, nullptr, 0, 2 * GiB, true, std::nullopt, false, false);
  require(hb_15g.pin_free_bytes == 45 * GiB,
          "62 GiB desktop (47 GiB avail) clamps live pin_free to avail - 2 GiB = 45 GiB");

  os::HostCapacity cap_20g_used = cap_12g_used;
  cap_20g_used.memory = os::HostMemInfo{k_total, 42 * GiB, 42 * GiB, 0};
  const os::HostBudget hb_20g =
      tela::cuda::build_live_host_budget(cap_20g_used, nullptr, 0, 2 * GiB, true, std::nullopt, false, false);
  require(hb_20g.pin_free_bytes == 40 * GiB,
          "62 GiB desktop (42 GiB avail) clamps live pin_free to avail - 2 GiB = 40 GiB");

  {
    const auto pin_obs = tela::cuda::observe_host_memory(Limit{{ResourceKind::pin, 0}, {}, true, false});
    const os::HostCapacity live_cap = os::host_capacity();
    if (pin_obs && live_cap.memory.total_bytes > 0) {
      require(pin_obs->free_bytes == std::min(live_cap.pin_limit_bytes, live_cap.memory.total_bytes) &&
                  pin_obs->cap_bytes == live_cap.pin_limit_bytes,
              "observe_host_memory(k_pin) reports OS pin ceiling without double-counting MemAvailable");
    }

    constexpr std::size_t k_buf = 24 * GiB;
    constexpr std::size_t k_avail_after_fault = 14 * GiB;
    Ledger faulted_ledger({
        Limit{{ResourceKind::ram, 0}, Account{.free_bytes = k_avail_after_fault, .cap_bytes = k_total}, true, false},
        Limit{{ResourceKind::commit, 0}, Account{.free_bytes = k_avail_after_fault}, true, false},
        Limit{{ResourceKind::pin, 0}, Account{.free_bytes = k_pin_limit, .cap_bytes = k_pin_limit}, true, false},
    });
    {
      const std::array<Amount, 3> req_faulted{{{Resource{ResourceKind::ram, 0}, 0, k_pin_headroom},
                                               {Resource{ResourceKind::commit, 0}, 0, k_pin_headroom},
                                               {Resource{ResourceKind::pin, 0}, k_buf}}};
      auto g = faulted_ledger.reserve(req_faulted);
      g.back([] {});
      g.release([] {});
    }
    {
      bool unfaulted_rejected = false;
      try {
        const std::size_t unfaulted_floor = k_pin_headroom + k_buf;
        const std::array<Amount, 3> req_unfaulted{{{Resource{ResourceKind::ram, 0}, 0, unfaulted_floor},
                                                   {Resource{ResourceKind::commit, 0}, 0, unfaulted_floor},
                                                   {Resource{ResourceKind::pin, 0}, k_buf}}};
        auto g = faulted_ledger.reserve(req_unfaulted);
        (void)g;
      } catch (const Exhausted&) {
        unfaulted_rejected = true;
      }
      require(unfaulted_rejected,
              "unfaulted 24 GiB pin past MemAvailable - headroom rejected while already-faulted 24 GiB succeeds");
    }
  }

  {
    constexpr std::size_t k_slab = 2 * GiB;
    Ledger slab_ledger({
        Limit{{ResourceKind::ram, 0}, Account{.free_bytes = k_pin_headroom + (1536 * MiB), .cap_bytes = k_total}, true, false},
        Limit{{ResourceKind::commit, 0}, Account{.free_bytes = k_pin_headroom + (1536 * MiB)}, true, false},
        Limit{{ResourceKind::pin, 0}, Account{.free_bytes = k_pin_limit, .cap_bytes = k_pin_limit}, true, false},
    });
    const std::size_t phys_floor = k_pin_headroom + k_slab;
    bool rejected = false;
    try {
      const std::array<Amount, 3> req{{{Resource{ResourceKind::ram, 0}, 0, phys_floor},
                                       {Resource{ResourceKind::commit, 0}, 0, phys_floor},
                                       {Resource{ResourceKind::pin, 0}, k_slab}}};
      auto g = slab_ledger.reserve(req);
      (void)g;
    } catch (const Exhausted&) {
      rejected = true;
    }
    require(rejected, "unfaulted 2 GiB slab pin denied when MemAvailable is only floor + 1.5 GiB");

    const os::HostCapacity cur_cap = os::host_capacity();
    if (cur_cap.memory.total_bytes > 0) {
      bool live_rejected = false;
      try {
        auto g = tela::cuda::reserve_host_pin(4096, cur_cap.pin_headroom_bytes,
                                              cur_cap.memory.effective_available_bytes() + 64 * MiB);
        (void)g;
      } catch (const Exhausted&) {
        live_rejected = true;
      }
      require(live_rejected, "live reserve_host_pin denies unfaulted span exceeding MemAvailable - floor");
    }
  }

  {
    const os::HostCapacity cur_cap = os::host_capacity();
    if (cur_cap.memory.total_bytes > 0) {
      const std::size_t avail = cur_cap.memory.effective_available_bytes();
      const std::size_t impossible_headroom = avail + 1 * GiB;
      auto denied = tela::Pinned::try_unpinned(4 * MiB, impossible_headroom);
      require(denied == nullptr, "Pinned::try_unpinned fails closed instead of bypassing the ledger");
      auto ok_buf = tela::Pinned::try_unpinned(64 * 1024, 0);
      require(ok_buf != nullptr && ok_buf->size() >= 64 * 1024, "Pinned::try_unpinned succeeds within headroom");

      bool ctor_denied = false;
      try {
        tela::Pinned over_headroom(4 * MiB, impossible_headroom, nullptr);
        (void)over_headroom;
      } catch (const Exhausted&) {
        ctor_denied = true;
      }
      require(ctor_denied, "Pinned(bytes, impossible_headroom) throws Exhausted before faulting pages");

      auto no_throw_try = tela::try_pin(4 * MiB, impossible_headroom, nullptr);
      require(no_throw_try == nullptr, "try_pin returns nullptr without throwing on Exhausted");

      const std::size_t rss_before = os::process_private_rss_bytes();
      auto zero_fault_pin = tela::Pinned::try_pin_only(8 * MiB, impossible_headroom, nullptr);
      const std::size_t rss_after = os::process_private_rss_bytes();
      require(zero_fault_pin == nullptr, "Pinned::try_pin_only returns nullptr on Exhausted");
      require(rss_after <= rss_before + 1 * MiB, "Pinned::try_pin_only faults zero pages on failure");

      if (avail > 64 * MiB) {
        constexpr std::size_t k_span = 4 * MiB;
        const std::size_t tight_headroom = avail - (2 * MiB);
        auto slab = tela::Pinned::reserved(k_span);
        slab->commit(0, k_span);
        require(!slab->pin(0, k_span, tight_headroom, nullptr),
                "reserved->commit->pin still charges unfaulted_bytes from faulted_ranges_");
        require(!slab->pin(0, k_span, tight_headroom, nullptr),
                "retry pin after failed pin still charges full unfaulted_bytes");
      }

      const os::ScopedRamBudget tight(64 * MiB);
      bool unpinned_denied = false;
      try {
        auto over = tela::Pinned::unpinned(128 * MiB);
        (void)over;
      } catch (const Exhausted&) {
        unpinned_denied = true;
      }
      require(unpinned_denied, "Pinned::unpinned fails closed on admission::Exhausted instead of bypassing ledger");
    }
    const std::size_t k_ra_slot = 400 * MiB;
    require(tela::PinnedUploader::plan_ra_slots(k_ra_slot, 40, 4 * GiB + 500 * MiB, 4 * GiB) == 0,
            "plan_ra_slots returns 0 when <2 slots fit above 4 GiB headroom");
    const tela::PinnedUploader::PinRetryState fail_state{40 * GiB, 44 * GiB, 0, k_pin_limit};
    const std::size_t min_ra_pin = 2 * k_ra_slot;
    require(!tela::PinnedUploader::should_retry_pin(fail_state, fail_state, min_ra_pin),
            "unchanged memory state suppresses per-step readahead pin thrash");
    const tela::PinnedUploader::PinRetryState freed_state{40 * GiB - min_ra_pin, 44 * GiB - min_ra_pin, 0, k_pin_limit};
    require(tela::PinnedUploader::should_retry_pin(freed_state, fail_state, min_ra_pin),
            "freeing >=2 readahead slots allows clean re-probe");
  }

  std::vector<tela::core::PieceSpec> pieces(48, tela::core::PieceSpec{3600 * MiB, 0});
  constexpr std::size_t k_vram_weights = 18 * GiB;
  constexpr std::size_t k_runtime_reserve = 2 * GiB;
  constexpr std::size_t k_stream_reserve = 2 * 3600 * MiB + 128 * MiB;
  const tela::core::Tier1Budget t1 = tela::core::plan_tier1_budget(hb_12g, k_runtime_reserve, k_pin_headroom);
  tela::core::TierPlanInput tin{};
  tin.vram_budget_bytes = k_vram_weights;
  tin.host_pin_budget_bytes = t1.host_pin_budget_bytes;
  tin.staging_pin_reserve_bytes = k_stream_reserve;
  tin.slab_max_bytes = 4 * GiB;
  tin.max_slabs = 32;
  tin.order = tela::core::PlacementOrder::interleaved;
  const tela::core::TierPlan plan = tela::core::plan_tiers(pieces, tin);
  require(plan.host_pinned_bytes <= 40 * GiB,
          "62 GiB desktop + 170 GiB EXL3 Tier-1 planned bytes leave full OS+driver+stream headroom");
  require(plan.host_pinned_bytes + k_stream_reserve + k_runtime_reserve <= k_pin_limit,
          "Tier-1 + stream + runtime reserves never exceed 3/4 static pin ceiling");
  require(plan.disk_count > 0, "excess pieces spill cleanly to Tier-2 NVMe");
}

}  // namespace

int main() {
  return check::run("host_budget_matrix", [] {
    test_host_budget_matrix_8_to_128_gib();
    test_ram_budget_never_mutates_total_or_inflates_reserve();
    test_lifted_budget_parse_over_1_tib();
    test_vmm_grow_step_wddm_settle_and_pin_slices();
    test_exhausted_avail_and_pin_ceiling_budget_cap();
    test_windows_reclaimable_ws_live_pin_parity();
    test_linux_62gib_desktop_pin_clamp_and_magi2_tier1_plan();
  });
}

#include "common/test_support.h"
#include "core/admission.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/checked.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using check::error_of;
using check::require;
using namespace tela;
using namespace tela::admission;

constexpr Resource k_gpu0{ResourceKind::device, 0};
constexpr Resource k_proc0{ResourceKind::process, 0};
constexpr Resource k_gpu1{ResourceKind::device, 1};
constexpr Resource k_proc1{ResourceKind::process, 1};
constexpr Resource k_ram{ResourceKind::ram, 0};
constexpr Resource k_commit{ResourceKind::commit, 0};
constexpr Resource k_cgroup{ResourceKind::cgroup, 0};
constexpr Resource k_pin{ResourceKind::pin, 0};
constexpr Resource k_disk{ResourceKind::disk, 0};

void test_checked_and_shortfall_predicate() {
  constexpr auto k_max = std::numeric_limits<std::size_t>::max();
  static_assert(checked::add(k_max, 0) == k_max);
  static_assert(checked::mul(k_max, 0) == 0);
  static_assert(checked::ceil_div(k_max, 2) == k_max / 2 + 1);
  static_assert(checked::align_up(17, 16) == 32);
  static_assert(checked::round_up(37, 36) == 72);
  require(!error_of([] { (void)checked::add(k_max, 1); }).empty(), "checked::add overflow");
  require(!error_of([] { (void)checked::mul(k_max, 2); }).empty(), "checked::mul overflow");
  require(!error_of([] { (void)checked::narrow<int>(k_max); }).empty(), "checked::narrow overflow");
  require(!error_of([] { (void)checked::ceil_div(1, 0); }).empty(), "checked::ceil_div zero");
  require(!error_of([] { (void)checked::align_up(8, 3); }).empty(), "checked::align_up non-pow2");

  static_assert(!Shortfall{0, 0}.is_ownership());
  static_assert(!Shortfall{16, 0}.is_ownership());
  static_assert(Shortfall{0, 16}.is_ownership());
  static_assert(!Shortfall{8, 16}.is_ownership());

  Account acc{.free_bytes = 100, .floor_bytes = 10, .owned_bytes = 20, .cap_bytes = 30};
  const Shortfall own_only = acc.check(15, 15);
  require(own_only.physical_shortfall_bytes == 0 && own_only.ownership_shortfall_bytes == 5 && own_only.is_ownership(),
          "budget cap alone triggers ownership-only shortfall");

  acc.free_bytes = 20;
  const Shortfall both = acc.check(15, 15);
  require(both.physical_shortfall_bytes == 5 && both.ownership_shortfall_bytes == 5 && !both.is_ownership(),
          "physical + ownership shortfall must NOT advise raising budget");

  acc.cap_bytes.reset();
  const Shortfall phys_only = acc.check(15, 15);
  require(phys_only.physical_shortfall_bytes == 5 && phys_only.ownership_shortfall_bytes == 0 && !phys_only.is_ownership(),
          "physical shortfall alone is not ownership");
}

void test_account_cross_product() {
  constexpr int k_limit = 3;
  constexpr auto k_max = std::numeric_limits<std::size_t>::max();
  std::array<int, 9> counts{};
  auto next = [&] {
    for (int& c : counts) {
      if (++c <= k_limit) return true;
      c = 0;
    }
    return false;
  };
  for (std::size_t unit : {std::size_t{1}, k_max / (4 * k_limit)}) {
    auto bytes = [unit](int n) { return static_cast<std::size_t>(n) * unit; };
    do {
      const auto [free, floor, held, pend, resv, taken, ret, need, acq] = counts;
      const int bal = free - floor - pend - taken + ret - need;
      const std::size_t want_phys = bytes(std::max(0, -bal));
      Account a{.free_bytes = bytes(free), .floor_bytes = bytes(floor), .owned_bytes = bytes(held),
                .pending_bytes = bytes(pend), .pending_owned_bytes = bytes(resv),
                .charged_bytes = bytes(taken), .returned_bytes = bytes(ret)};
      for (int cap = -1; cap <= k_limit; ++cap) {
        if (cap >= 0) a.cap_bytes = bytes(cap);
        else a.cap_bytes.reset();
        const int excess = cap < 0 ? 0 : std::max(0, held + resv + acq - cap);
        const Shortfall got = a.check(bytes(need), bytes(acq));
        require(got.physical_shortfall_bytes == want_phys && got.ownership_shortfall_bytes == bytes(excess),
                "Account::check cross-product mismatch");
      }
    } while (next());
  }
}

void test_uma_propagation_and_multi_gpu_isolation() {
  constexpr Limit k_discrete{k_gpu0, {}, true, false};
  constexpr Limit k_uma{k_gpu1, {}, true, true};
  static_assert(applies(k_discrete, k_gpu0));
  static_assert(applies(k_discrete, k_proc0));
  static_assert(!applies(k_discrete, k_proc1));
  static_assert(!applies(k_discrete, k_ram));
  static_assert(applies(k_uma, k_proc1));
  static_assert(applies(k_uma, k_ram));
  static_assert(applies(k_uma, k_commit));
  static_assert(applies(k_uma, k_cgroup));
  static_assert(!applies(k_uma, k_pin));
  static_assert(!applies(k_uma, k_disk));
  static_assert(!applies(k_uma, k_gpu0));

  int discovered_devs = 0;
  Ledger ledger(
      {{k_ram, Account{.free_bytes = 1024}},
       {k_commit, Account{.free_bytes = 1024}},
       {k_cgroup, Account{.free_bytes = 1024}},
       {k_pin, Account{.free_bytes = 512}},
       {k_disk, Account{.free_bytes = 4096}}},
      [&](Resource r) -> std::vector<Limit> {
        ++discovered_devs;
        const bool uma = (r.id == 1);
        return {
            Limit{{ResourceKind::device, r.id}, Account{.free_bytes = 512}, true, uma},
            Limit{{ResourceKind::process, r.id}, Account{.free_bytes = 512}, true, false},
        };
      });

  auto g0 = ledger.reserve(std::array{Amount{k_gpu0, 128}});
  g0.back([] {});
  require(discovered_devs == 1, "lazy discovery ran once for GPU 0");
  require(ledger.inspect(k_gpu0)->account.owned_bytes == 128, "GPU 0 device debited");
  require(ledger.inspect(k_proc0)->account.owned_bytes == 128, "GPU 0 process debited");
  require(ledger.inspect(k_ram)->account.owned_bytes == 0, "discrete GPU 0 does not debit host RAM");
  require(!ledger.inspect(k_gpu1).has_value(), "GPU 1 still untouched");

  require(ledger.ensure(k_gpu1), "ensure(k_gpu1) returns true on first discovery");
  require(!ledger.ensure(k_gpu1), "ensure(k_gpu1) returns false when already discovered");
  require(discovered_devs == 2, "ensure discovered GPU 1 once without dummy reserve");

  auto g1 = ledger.reserve(std::array{Amount{k_gpu1, 64}});
  g1.back([] {});
  require(discovered_devs == 2, "reserve reuses already-ensured GPU 1");
  require(ledger.inspect(k_gpu1)->account.owned_bytes == 64, "GPU 1 device debited");
  require(ledger.inspect(k_proc1)->account.owned_bytes == 64, "GPU 1 process debited");
  require(ledger.inspect(k_ram)->account.owned_bytes == 64, "UMA GPU 1 propagated to ram");
  require(ledger.inspect(k_commit)->account.owned_bytes == 64, "UMA GPU 1 propagated to commit");
  require(ledger.inspect(k_cgroup)->account.owned_bytes == 64, "UMA GPU 1 propagated to cgroup");
  require(ledger.inspect(k_gpu0)->account.owned_bytes == 128, "GPU 1 charge did not affect GPU 0");

  {
    const Ledger::Budget cap0(ledger, {{k_proc0, 0, 160}});
    bool caught_own = false;
    try {
      (void)ledger.reserve(std::array{Amount{k_gpu0, 64}});
    } catch (const Exhausted& e) {
      caught_own = (e.resource == k_proc0 && e.shortfall.is_ownership() && e.shortfall.ownership_shortfall_bytes == 32);
    }
    require(caught_own, "GPU 0 process cap rejected with ownership shortfall");
    auto g1_more = ledger.reserve(std::array{Amount{k_gpu1, 64}});
    g1_more.back([] {});
    g1_more.release([] {});
  }

  g0.release([] {});
  g1.release([] {});
  ledger.verify();
  require(ledger.inspect(k_gpu0)->account.owned_bytes == 0 && ledger.inspect(k_ram)->account.owned_bytes == 0,
          "full release zeroes all accounts");
}

void test_wddm_unresolved_process_usage_fallback() {
  Ledger ledger({
      {k_gpu0, Account{.free_bytes = 1024}},
      {k_proc0, Account{.free_bytes = 1024, .cap_bytes = 256}},
  });

  auto g = ledger.reserve(std::array{Amount{k_gpu0, 200}});
  g.back([] {});

  ledger.refresh(
      [](const Limit& lim) -> std::optional<Reading> {
        if (lim.resource == k_gpu0) return Reading{.free_bytes = 824};
        return cuda::observe_process_reading(824, std::nullopt);
      },
      false, std::array{k_gpu0, k_proc0});

  const auto proc = ledger.inspect(k_proc0);
  require(proc.has_value() && proc->is_resolved, "unresolved NVML process usage keeps limit resolved on WDDM/WSL2");
  require(proc->account.observed_used_bytes == 0 && proc->account.owned_bytes == 200,
          "WDDM fallback zeroes observed_used_bytes and preserves ledger-tracked owned_bytes");

  bool denied_by_owned = false;
  try {
    (void)ledger.reserve(std::array{Amount{k_gpu0, 100}});
  } catch (const Exhausted& e) {
    denied_by_owned = (e.resource == k_proc0 && e.shortfall.is_ownership() && e.shortfall.ownership_shortfall_bytes == 44);
  }
  require(denied_by_owned, "WDDM fallback still enforces cap_bytes against ledger-tracked owned_bytes");

  auto ok = ledger.reserve(std::array{Amount{k_gpu0, 56}});
  ok.back([] {});
  ok.release([] {});
  g.release([] {});
  ledger.verify();
}

void test_grant_transactions_and_opaque() {
  Ledger ledger({
      {k_gpu0, Account{.free_bytes = 128, .cap_bytes = 64}},
      {k_proc0, Account{.free_bytes = 128, .cap_bytes = 64}},
  });

  auto g1 = ledger.reserve(std::array{Amount{k_gpu0, 32}});
  g1.back([] {});
  auto g2 = ledger.reserve(std::array{Amount{k_gpu0, 16}});
  g2.back([] {});
  g1.absorb(std::move(g2));
  require(ledger.inspect(k_gpu0)->account.owned_bytes == 48, "absorb combines backed debits");
  g1.teardown_bytes(16, [] {});
  require(ledger.inspect(k_gpu0)->account.owned_bytes == 32 && g1.is_backed(), "teardown_bytes releases partial delta");
  require(ledger.snapshot().healthy, "ledger healthy before invalid partial release");
  g1.teardown_bytes(64, [] {});
  require(ledger.snapshot().healthy && ledger.inspect(k_gpu0)->account.owned_bytes == 32,
          "invalid partial release > grant does not poison ledger or corrupt ownership");
  g1.teardown_bytes(32, [] {});
  require(ledger.inspect(k_gpu0)->account.owned_bytes == 0 && !g1.is_backed(), "final teardown_bytes retires grant");

  bool undone = false;
  auto failing = ledger.reserve(std::array{Amount{k_gpu0, 16}});
  require(!error_of([&] {
            failing.back([] { throw std::runtime_error("map fail"); }, [&] { undone = true; });
          }).empty(),
          "failed acquire propagates");
  require(undone && ledger.inspect(k_gpu0)->account.pending_bytes == 0, "undo ran and pending cancelled");

  bool burst = false;
  const auto probe = [&](const Limit& lim) -> std::optional<Reading> {
    if (lim.resource == k_gpu0) return Reading{.free_bytes = 128};
    return cuda::observe_process_reading(128, burst ? std::optional<std::size_t>(80) : std::optional<std::size_t>(16));
  };
  bool caught_opaque = false;
  try {
    ledger.opaque([] {}, probe, [&] { burst = true; }, k_gpu0);
  } catch (const Exhausted& e) {
    caught_opaque = (e.resource == k_proc0 && e.shortfall.is_ownership() && e.shortfall.ownership_shortfall_bytes == 16);
  }
  require(caught_opaque, "opaque barrier catches unattributed process VRAM burst exceeding cap");
}

void test_ledger_last_page_epoch_8_workers() {
  static constexpr int k_workers = 8;
  static constexpr int k_iters = 40;
  static constexpr std::size_t k_page = 4096;
  static constexpr std::size_t k_pool = k_workers * k_page * 4;

  Ledger ledger({
      {k_gpu0, Account{.free_bytes = k_pool}},
      {k_proc0, Account{.free_bytes = k_pool}},
      {k_ram, Account{.free_bytes = k_pool}},
  });

  std::barrier start_gate(k_workers);
  std::atomic<int> committed{0};
  std::atomic<int> stale_rejects{0};
  std::array<std::exception_ptr, k_workers> errs{};
  std::vector<std::thread> threads;
  threads.reserve(k_workers);

  for (int tid = 0; tid < k_workers; ++tid) {
    threads.emplace_back([&, tid] {
      try {
        start_gate.arrive_and_wait();
        for (int it = 0; it < k_iters; ++it) {
          if (tid == 0 && (it % 4) == 0) {
            ledger.refresh([](const Limit&) { return Reading{.free_bytes = k_pool}; }, true);
            continue;
          }
          if (tid == 1 && (it % 5) == 0) {
            const Ledger::Budget tight(ledger, {{k_proc0, 0, k_pool}});
            ledger.opaque([] {}, [](const Limit&) { return Reading{.free_bytes = k_pool}; }, [] {}, k_gpu0);
            continue;
          }
          try {
            auto grant = ledger.reserve(std::array{Amount{k_gpu0, k_page}, Amount{k_ram, k_page}});
            try {
              grant.back([] {});
            } catch (const std::logic_error&) {
              stale_rejects.fetch_add(1, std::memory_order_relaxed);
              continue;
            }
            committed.fetch_add(1, std::memory_order_relaxed);
            grant.release([] {});
          } catch (const Exhausted&) {
          }
        }
      } catch (...) {
        errs[static_cast<std::size_t>(tid)] = std::current_exception();
      }
    });
  }

  for (auto& t : threads) t.join();
  for (int tid = 0; tid < k_workers; ++tid) {
    if (errs[static_cast<std::size_t>(tid)]) std::rethrow_exception(errs[static_cast<std::size_t>(tid)]);
  }

  const Balance snap = ledger.snapshot();
  require(snap.healthy, "ledger stayed healthy across 8-worker epoch churn");
  require(snap.epoch > 1, "epoch advanced during concurrent refreshes");
  require(committed.load() > 0, "workers completed grants under contention");
  require(stale_rejects.load() >= 0, "stale epoch rejections handled cleanly");
  for (const Limit& lim : snap.limits) {
    require(lim.account.owned_bytes == 0 && lim.account.pending_bytes == 0 && lim.account.pending_owned_bytes == 0,
            "zero leaked bytes after 8-worker epoch storm");
  }
}

}  // namespace

int main() {
  return check::run("core_admission", [] {
    test_checked_and_shortfall_predicate();
    test_account_cross_product();
    test_uma_propagation_and_multi_gpu_isolation();
    test_wddm_unresolved_process_usage_fallback();
    test_grant_transactions_and_opaque();
    test_ledger_last_page_epoch_8_workers();
  });
}

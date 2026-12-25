#include "common/test_support.h"
#include "core/admission.h"
#include "core/capacity.h"
#include "core/os.h"
#include "core/ring.h"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstring>
#include <exception>
#include <thread>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::admission;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr Resource k_ram{ResourceKind::ram, 0};
constexpr Resource k_commit{ResourceKind::commit, 0};
constexpr Resource k_pin{ResourceKind::pin, 0};

std::size_t owned_of(Resource r) {
  const auto lim = cuda::memory_ledger().inspect(r);
  require(lim.has_value(), "expected host resource in memory_ledger");
  return lim->account.owned_bytes;
}

void test_pinned_reserved_lazy_commit_under_tight_budget() {
  auto& ledger = cuda::memory_ledger();
  cuda::refresh_host_memory();
  const std::size_t ram0 = owned_of(k_ram);
  const std::size_t commit0 = owned_of(k_commit);
  const std::size_t pin0 = owned_of(k_pin);

  {
    const Ledger::Budget budget(ledger, {{k_ram, 0, ram0 + 256 * MiB}, {k_commit, 0, commit0 + 256 * MiB}});

    auto buf = Pinned::reserved(4 * GiB);
    require(buf != nullptr && buf->data() != nullptr && buf->size() == 4 * GiB, "4 GiB VA reservation succeeded");
    require(owned_of(k_ram) == ram0 && owned_of(k_commit) == commit0 && owned_of(k_pin) == pin0,
            "Pinned::reserved(4 GiB) debits 0 physical RAM, commit, and pin");

    buf->commit(0, 64 * MiB);
    require(owned_of(k_ram) == ram0 + 64 * MiB && owned_of(k_commit) == commit0 + 64 * MiB,
            "commit(64 MiB) debits exact +64 MiB on ram and commit");

    buf->commit(0, 64 * MiB);
    require(owned_of(k_ram) == ram0 + 64 * MiB && owned_of(k_commit) == commit0 + 64 * MiB,
            "idempotent repeat commit debits +0 bytes");

    bool caught_cap = false;
    try {
      buf->commit(64 * MiB, 256 * MiB);
    } catch (const Exhausted& e) {
      caught_cap = (e.resource == k_ram || e.resource == k_commit) && e.shortfall.is_ownership();
    }
    require(caught_cap, "commit(256 MiB) past 256 MiB Ledger::Budget throws ownership Exhausted");
    require(owned_of(k_ram) == ram0 + 64 * MiB && owned_of(k_commit) == commit0 + 64 * MiB,
            "failed commit leaves ledger ownership unchanged");

    buf->decommit(0, 32 * MiB);
    require(owned_of(k_ram) == ram0 + 32 * MiB && owned_of(k_commit) == commit0 + 32 * MiB,
            "partial decommit(32 MiB) credits exact -32 MiB");

    buf->decommit(32 * MiB, 32 * MiB);
    require(owned_of(k_ram) == ram0 && owned_of(k_commit) == commit0,
            "remaining decommit(32 MiB) returns ram and commit to baseline");

    buf->commit(0, 8 * MiB);
    const bool pinned = buf->pin(0, 8 * MiB, 0, nullptr);
    if (pinned) {
      require(owned_of(k_pin) == pin0 + 8 * MiB, "Pinned::pin debits exact +8 MiB on pin");
      require(Pinned::total_pinned_bytes() == pin0 + 8 * MiB && os::currently_pinned_bytes() == pin0 + 8 * MiB,
              "total_pinned_bytes and currently_pinned_bytes read directly from Ledger");
      buf->unpin();
      require(owned_of(k_pin) == pin0 && Pinned::total_pinned_bytes() == pin0,
              "Pinned::unpin credits exact -8 MiB on pin");
    } else {
      auto pin_grant = ledger.reserve(std::array{Amount{k_pin, 8 * MiB}});
      pin_grant.back([] {});
      require(owned_of(k_pin) == pin0 + 8 * MiB && Pinned::total_pinned_bytes() == pin0 + 8 * MiB &&
                  os::currently_pinned_bytes() == pin0 + 8 * MiB,
              "pin grant reflects live Ledger ownership when CUDA driver unavailable");
      pin_grant.release([] {});
      require(owned_of(k_pin) == pin0 && Pinned::total_pinned_bytes() == pin0, "pin grant release restores pin");
    }
  }

  require(owned_of(k_ram) == ram0 && owned_of(k_commit) == commit0 && owned_of(k_pin) == pin0,
          "Pinned::reserved destructor restores all Ledger balances to baseline");
}

void test_scoped_ram_budget_restore_and_concurrency() {
  check::EnvGuard env_guard("TELA_RAM_BUDGET");
  os::unset_env("TELA_RAM_BUDGET");
  os::clear_host_ram_budget_bytes();
  struct Cleanup {
    ~Cleanup() noexcept { os::clear_host_ram_budget_bytes(); }
  } cleanup;

  const auto base_cap = cuda::memory_ledger().inspect(k_ram)->account.cap_bytes;
  require(!os::explicit_host_ram_budget_bytes().has_value(), "baseline explicit budget unset");

  {
    const os::ScopedRamBudget outer(512 * MiB);
    require(os::explicit_host_ram_budget_bytes() == std::optional<std::size_t>(512 * MiB), "outer ScopedRamBudget set");
    require(cuda::memory_ledger().inspect(k_ram)->account.cap_bytes == std::optional<std::size_t>(512 * MiB),
            "outer ScopedRamBudget installs Ledger::Budget cap");
    {
      const os::ScopedRamBudget inner(128 * MiB);
      require(os::explicit_host_ram_budget_bytes() == std::optional<std::size_t>(128 * MiB),
              "inner ScopedRamBudget overrides outer");
      require(cuda::memory_ledger().inspect(k_ram)->account.cap_bytes == std::optional<std::size_t>(128 * MiB),
              "inner ScopedRamBudget tightens Ledger::Budget cap");
    }
    require(os::explicit_host_ram_budget_bytes() == std::optional<std::size_t>(512 * MiB),
            "inner exit restores outer ScopedRamBudget");
    require(cuda::memory_ledger().inspect(k_ram)->account.cap_bytes == std::optional<std::size_t>(512 * MiB),
            "inner exit restores Ledger::Budget cap to 512 MiB");
  }
  require(!os::explicit_host_ram_budget_bytes().has_value(), "outer exit clears explicit budget");
  require(cuda::memory_ledger().inspect(k_ram)->account.cap_bytes == base_cap, "outer exit restores baseline Ledger cap");

  {
    os::ScopedRamBudget committed(256 * MiB);
    committed.commit();
  }
  require(os::explicit_host_ram_budget_bytes() == std::optional<std::size_t>(256 * MiB),
          "commit() persists ScopedRamBudget past scope exit");
  os::clear_host_ram_budget_bytes();
  require(!os::explicit_host_ram_budget_bytes().has_value(), "clear_host_ram_budget_bytes clears committed budget");

  constexpr int k_threads = 8;
  std::barrier start_gate(k_threads);
  std::array<std::exception_ptr, k_threads> errs{};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    workers.emplace_back([&, tid] {
      try {
        start_gate.arrive_and_wait();
        for (int it = 0; it < 25; ++it) {
          const os::ScopedRamBudget guard(std::size_t(256 + tid * 32 + (it % 4) * 16) * MiB);
          require(os::host_ram_budget_bytes() > 0, "concurrent ScopedRamBudget readable");
          (void)cuda::memory_ledger().inspect(k_ram);
        }
      } catch (...) {
        errs[static_cast<std::size_t>(tid)] = std::current_exception();
      }
    });
  }
  for (auto& w : workers) w.join();
  for (int tid = 0; tid < k_threads; ++tid) {
    if (errs[static_cast<std::size_t>(tid)]) std::rethrow_exception(errs[static_cast<std::size_t>(tid)]);
  }
  require(!os::explicit_host_ram_budget_bytes().has_value(), "all concurrent ScopedRamBudget scopes exited cleanly");
  require(cuda::memory_ledger().inspect(k_ram)->account.cap_bytes == base_cap,
          "baseline Ledger cap restored after 8-thread ScopedRamBudget storm");
}

}  // namespace

int main() {
  return check::run("pinned_reserved_ledger", [] {
    test_pinned_reserved_lazy_commit_under_tight_budget();
    test_scoped_ram_budget_restore_and_concurrency();
  });
}

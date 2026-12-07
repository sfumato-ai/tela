#include "check.h"
#include "core/os.h"
#include "core/ring.h"

#include <cstddef>
#include <cstring>
#include <limits>

using check::require;

namespace {

constexpr std::size_t k_mib = std::size_t(1) << 20;
constexpr std::size_t k_gib = std::size_t(1) << 30;

void test_16gb_host_prefaulted_and_unfaulted() {
  const h3::os::HostMemInfo linux_16g{
      .total_bytes = 16 * k_gib,
      .available_bytes = 5 * k_gib,
      .commit_available_bytes = 5 * k_gib,
      .reclaimable_ws_bytes = 0,
  };

  {
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 9 * k_gib,
        .headroom_bytes = 1 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 12 * k_gib,
        .mem = linux_16g,
        .residency = {.resident_bytes = 9 * k_gib, .committed_bytes = 9 * k_gib},
        .is_reserved = true,
    });
    require(d.allowed() && d.need_phys_bytes == 0 && d.need_commit_bytes == 0 && !d.trim_working_set,
            "16 GiB Linux pre-faulted 9 GiB shadow must not double-count against 5 GiB avail");
  }

  {
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 9 * k_gib,
        .headroom_bytes = 1 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 12 * k_gib,
        .mem = linux_16g,
        .residency = {.resident_bytes = 0, .committed_bytes = 0},
        .is_reserved = true,
    });
    require(d.reject == h3::PinReject::low_host_ram && d.need_phys_bytes == 9 * k_gib &&
                d.need_commit_bytes == 9 * k_gib,
            "16 GiB Linux unfaulted 9 GiB span must reject with low_host_ram when only 5 GiB avail");
  }

  {
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 9 * k_gib,
        .headroom_bytes = 1 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 12 * k_gib,
        .mem = linux_16g,
        .residency = {.resident_bytes = 6 * k_gib, .committed_bytes = 6 * k_gib},
        .is_reserved = true,
    });
    require(d.allowed() && d.need_phys_bytes == 3 * k_gib && d.need_commit_bytes == 3 * k_gib,
            "16 GiB Linux partially faulted span charges only uncommitted delta");
  }

  {
    h3::os::HostMemInfo tight = linux_16g;
    tight.available_bytes = 512 * k_mib;
    tight.commit_available_bytes = 512 * k_mib;
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 9 * k_gib,
        .headroom_bytes = 1 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 12 * k_gib,
        .mem = tight,
        .residency = {.resident_bytes = 9 * k_gib, .committed_bytes = 9 * k_gib},
        .is_reserved = true,
    });
    require(d.reject == h3::PinReject::low_host_ram,
            "pre-faulted shadow still enforces headroom when remaining avail < headroom");
  }
}

void test_32gb_host_and_pin_limit_cap() {
  const h3::os::HostMemInfo linux_32g{
      .total_bytes = 32 * k_gib,
      .available_bytes = 12 * k_gib,
      .commit_available_bytes = 12 * k_gib,
      .reclaimable_ws_bytes = 0,
  };

  {
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 14 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 24 * k_gib,
        .mem = linux_32g,
        .residency = {.resident_bytes = 14 * k_gib, .committed_bytes = 14 * k_gib},
        .is_reserved = true,
    });
    require(d.allowed() && d.need_phys_bytes == 0 && d.need_commit_bytes == 0,
            "32 GiB Linux pre-faulted 14 GiB shadow allowed with 12 GiB avail");
  }

  {
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 14 * k_gib,
        .headroom_bytes = 4 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 16 * k_gib,
        .mem = linux_32g,
        .residency = {.resident_bytes = 14 * k_gib, .committed_bytes = 14 * k_gib},
        .is_reserved = true,
    });
    require(d.allowed(), "32 GiB Windows pre-faulted 14 GiB shadow allowed under 16 GiB WDDM cap");
  }

  {
    const h3::PinBudgetDecision at_cap = h3::evaluate_pin_budget({
        .span_bytes = 12 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 12 * k_gib,
        .pin_limit_bytes = 24 * k_gib,
        .mem = linux_32g,
        .residency = {.resident_bytes = 12 * k_gib, .committed_bytes = 12 * k_gib},
        .is_reserved = true,
    });
    require(at_cap.allowed(), "aggregate pins exactly at host_pin_limit_bytes are allowed");

    const h3::PinBudgetDecision over_cap = h3::evaluate_pin_budget({
        .span_bytes = 12 * k_gib + 4096,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 12 * k_gib,
        .pin_limit_bytes = 24 * k_gib,
        .mem = linux_32g,
        .residency = {.resident_bytes = 12 * k_gib + 4096, .committed_bytes = 12 * k_gib + 4096},
        .is_reserved = true,
    });
    require(over_cap.reject == h3::PinReject::pin_limit,
            "pre-faulted pages must never bypass aggregate host_pin_limit_bytes cap");
  }
}

void test_windows_commit_wddm_and_ws_trim() {
  const h3::os::HostMemInfo win_16g{
      .total_bytes = 16 * k_gib,
      .available_bytes = 5 * k_gib,
      .commit_available_bytes = 10 * k_gib,
      .reclaimable_ws_bytes = 3 * k_gib,
  };

  {
    const h3::PinBudgetDecision ok = h3::evaluate_pin_budget({
        .span_bytes = 7 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_gib,
        .mem = win_16g,
        .residency = {.resident_bytes = 7 * k_gib, .committed_bytes = 7 * k_gib},
        .is_reserved = true,
    });
    require(ok.allowed() && !ok.trim_working_set,
            "16 GiB Windows 7 GiB pre-faulted shadow fits raw_phys=2 GiB headroom without trimming WS");
  }

  {
    const h3::PinBudgetDecision over_wddm = h3::evaluate_pin_budget({
        .span_bytes = 9 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_gib,
        .mem = win_16g,
        .residency = {.resident_bytes = 9 * k_gib, .committed_bytes = 9 * k_gib},
        .is_reserved = true,
    });
    require(over_wddm.reject == h3::PinReject::pin_limit,
            "16 GiB Windows 9 GiB pre-faulted shadow still rejected by 8 GiB WDDM pin limit");
  }

  {
    const h3::PinBudgetDecision trim = h3::evaluate_pin_budget({
        .span_bytes = 7 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_gib,
        .mem = win_16g,
        .residency = {.resident_bytes = 6 * k_gib, .committed_bytes = 7 * k_gib},
        .is_reserved = true,
    });
    require(trim.allowed() && trim.need_phys_bytes == 1 * k_gib && trim.need_commit_bytes == 0 && trim.trim_working_set,
            "Windows triggers WS trim when need_phys + headroom exceeds raw_phys but fits available_bytes");
  }

  {
    const h3::PinBudgetDecision paged_out = h3::evaluate_pin_budget({
        .span_bytes = 7 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_gib,
        .mem = win_16g,
        .residency = {.resident_bytes = 2 * k_gib, .committed_bytes = 7 * k_gib},
        .is_reserved = true,
    });
    require(paged_out.reject == h3::PinReject::low_host_ram && paged_out.need_phys_bytes == 5 * k_gib,
            "committed-but-paged-out shadow still charges missing physical bytes");
  }

  {
    h3::os::HostMemInfo low_commit = win_16g;
    low_commit.available_bytes = 8 * k_gib;
    low_commit.commit_available_bytes = 5 * k_gib;
    low_commit.reclaimable_ws_bytes = 0;
    const h3::PinBudgetDecision commit_fail = h3::evaluate_pin_budget({
        .span_bytes = 6 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_gib,
        .mem = low_commit,
        .residency = {.resident_bytes = 2 * k_gib, .committed_bytes = 2 * k_gib},
        .is_reserved = true,
    });
    require(commit_fail.reject == h3::PinReject::low_host_ram && commit_fail.need_commit_bytes == 4 * k_gib,
            "reserved pin rejects when uncommitted bytes + headroom exceed commit_available_bytes");
  }

  {
    const h3::os::HostMemInfo low_commit_unreserved{
        .total_bytes = 16 * k_gib,
        .available_bytes = 4 * k_gib,
        .commit_available_bytes = 512 * k_mib,
        .reclaimable_ws_bytes = 0,
    };
    const h3::PinBudgetDecision d = h3::evaluate_pin_budget({
        .span_bytes = 4 * k_gib,
        .headroom_bytes = 2 * k_gib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_gib,
        .mem = low_commit_unreserved,
        .residency = {.resident_bytes = 4 * k_gib, .committed_bytes = 4 * k_gib},
        .is_reserved = false,
    });
    require(d.allowed() && d.need_phys_bytes == 0 && d.need_commit_bytes == 0,
            "already-allocated non-reserved pre-faulted buffer checks physical headroom without charging commit");
  }
}

void test_edge_cases_and_live_residency() {
  {
    const h3::PinBudgetDecision clamped = h3::evaluate_pin_budget({
        .span_bytes = 4 * k_mib,
        .headroom_bytes = 1 * k_mib,
        .pinned_bytes = 0,
        .pin_limit_bytes = 8 * k_mib,
        .mem = {.total_bytes = 16 * k_mib, .available_bytes = 2 * k_mib, .commit_available_bytes = 2 * k_mib},
        .residency = {.resident_bytes = 8 * k_mib, .committed_bytes = 8 * k_mib},
        .is_reserved = true,
    });
    require(clamped.allowed() && clamped.need_phys_bytes == 0 && clamped.need_commit_bytes == 0,
            "residency larger than span clamps without underflow");
  }

  {
    const h3::PinBudgetDecision unknown_ram = h3::evaluate_pin_budget({
        .span_bytes = 4 * k_gib,
        .headroom_bytes = 1 * k_gib,
        .pinned_bytes = 6 * k_gib,
        .pin_limit_bytes = 8 * k_gib,
        .mem = {},
        .residency = {},
        .is_reserved = true,
    });
    require(unknown_ram.reject == h3::PinReject::pin_limit,
            "unknown host RAM still enforces pin_limit_bytes");
  }

  {
    const h3::PinBudgetDecision overflow_guard = h3::evaluate_pin_budget({
        .span_bytes = 4 * k_mib,
        .headroom_bytes = 1 * k_mib,
        .pinned_bytes = std::numeric_limits<std::size_t>::max() - 1 * k_mib,
        .pin_limit_bytes = std::numeric_limits<std::size_t>::max(),
        .mem = {},
        .residency = {},
        .is_reserved = false,
    });
    require(overflow_guard.reject == h3::PinReject::pin_limit, "pinned_bytes addition cannot wrap past pin_limit_bytes");
  }

#if defined(__linux__) || defined(_WIN32)
  auto buf = h3::Pinned::reserved(4 * k_mib);
  const h3::os::HostRangeResidency before = h3::os::host_range_residency(buf->data(), buf->size());
  require(before.resident_bytes == 0 && before.committed_bytes == 0, "fresh Pinned::reserved has zero residency");

  buf->commit(2 * k_mib, 2 * k_mib);
  std::memset(buf->data() + 2 * k_mib, 0x5a, 2 * k_mib);
  const h3::os::HostRangeResidency tail = h3::os::host_range_residency(buf->data() + 2 * k_mib, 2 * k_mib);
  require(tail.resident_bytes == 2 * k_mib && tail.committed_bytes == 2 * k_mib,
          "touched Pinned::reserved tail reports exact resident bytes");

  buf->decommit(2 * k_mib, 2 * k_mib);
  const h3::os::HostRangeResidency after = h3::os::host_range_residency(buf->data() + 2 * k_mib, 2 * k_mib);
  require(after.resident_bytes == 0 && after.committed_bytes == 0, "decommitted Pinned::reserved tail clears residency");
#endif
}

}

int main() {
  return check::run("core_ring_pin", [] {
    test_16gb_host_prefaulted_and_unfaulted();
    test_32gb_host_and_pin_limit_cap();
    test_windows_commit_wddm_and_ws_trim();
    test_edge_cases_and_live_residency();
  });
}

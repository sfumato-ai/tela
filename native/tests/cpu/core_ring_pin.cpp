#include "check.h"
#include "core/os.h"
#include "core/ring.h"

#include <cstddef>
#include <cstring>
#include <limits>

using check::require;

int main() {
  return check::run("core_ring_pin", [] {
    constexpr std::size_t k_m = std::size_t(1) << 20;
    constexpr std::size_t k_g = std::size_t(1) << 30;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    constexpr h3::os::HostMemInfo k_l16{16 * k_g, 5 * k_g, 5 * k_g, 0};
    constexpr h3::os::HostMemInfo k_l32{32 * k_g, 12 * k_g, 12 * k_g, 0};
    constexpr h3::os::HostMemInfo k_w16{16 * k_g, 5 * k_g, 10 * k_g, 3 * k_g};

    struct Case {
      const char* name;
      h3::PinBudget in;
      h3::PinPlan expect;
    };
    const Case cases[] = {
        {"16g_prefaulted", {9 * k_g, 1 * k_g, 0, 12 * k_g, k_l16, {9 * k_g, 9 * k_g}, true}, h3::PinPlan::ok},
        {"16g_unfaulted", {9 * k_g, 1 * k_g, 0, 12 * k_g, k_l16, {0, 0}, true}, h3::PinPlan::low_host_ram},
        {"16g_partial", {9 * k_g, 1 * k_g, 0, 12 * k_g, k_l16, {6 * k_g, 6 * k_g}, true}, h3::PinPlan::ok},
        {"16g_tight_headroom", {9 * k_g, 1 * k_g, 0, 12 * k_g, {16 * k_g, 512 * k_m, 512 * k_m, 0}, {9 * k_g, 9 * k_g}, true}, h3::PinPlan::low_host_ram},
        {"32g_prefaulted", {14 * k_g, 2 * k_g, 0, 24 * k_g, k_l32, {14 * k_g, 14 * k_g}, true}, h3::PinPlan::ok},
        {"32g_wddm_cap", {14 * k_g, 4 * k_g, 0, 16 * k_g, k_l32, {14 * k_g, 14 * k_g}, true}, h3::PinPlan::ok},
        {"32g_at_pin_limit", {12 * k_g, 2 * k_g, 12 * k_g, 24 * k_g, k_l32, {12 * k_g, 12 * k_g}, true}, h3::PinPlan::ok},
        {"32g_over_pin_limit", {12 * k_g + 4096, 2 * k_g, 12 * k_g, 24 * k_g, k_l32, {12 * k_g + 4096, 12 * k_g + 4096}, true}, h3::PinPlan::pin_limit},
        {"win16g_no_trim", {7 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {7 * k_g, 7 * k_g}, true}, h3::PinPlan::ok},
        {"win16g_over_wddm", {9 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {9 * k_g, 9 * k_g}, true}, h3::PinPlan::pin_limit},
        {"win16g_ws_trim", {7 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {6 * k_g, 7 * k_g}, true}, h3::PinPlan::trim_ws},
        {"win16g_paged_out", {7 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {2 * k_g, 7 * k_g}, true}, h3::PinPlan::low_host_ram},
        {"win16g_tight_commit", {6 * k_g, 2 * k_g, 0, 8 * k_g, {16 * k_g, 8 * k_g, 5 * k_g, 0}, {2 * k_g, 2 * k_g}, true}, h3::PinPlan::low_host_ram},
        {"unreserved_commit", {4 * k_g, 2 * k_g, 0, 8 * k_g, {16 * k_g, 4 * k_g, 512 * k_m, 0}, {4 * k_g, 4 * k_g}, false}, h3::PinPlan::ok},
        {"residency_clamp", {4 * k_m, 1 * k_m, 0, 8 * k_m, {16 * k_m, 2 * k_m, 2 * k_m, 0}, {8 * k_m, 8 * k_m}, true}, h3::PinPlan::ok},
        {"unknown_ram_limit", {4 * k_g, 1 * k_g, 6 * k_g, 8 * k_g, {}, {}, true}, h3::PinPlan::pin_limit},
        {"pinned_overflow", {4 * k_m, 1 * k_m, k_max - k_m, k_max, {}, {}, false}, h3::PinPlan::pin_limit},
    };
    for (const Case& c : cases) {
      require(h3::check_pin_budget(c.in) == c.expect, c.name);
    }

#if defined(__linux__) || defined(_WIN32)
    auto buf = h3::Pinned::reserved(4 * k_m);
    const auto zero = h3::os::host_range_residency(buf->data(), buf->size());
    require(zero.resident_bytes == 0 && zero.committed_bytes == 0, "fresh Pinned::reserved zero residency");

    buf->commit(2 * k_m, 2 * k_m);
    std::memset(buf->data() + 2 * k_m, 0x5a, 2 * k_m);
    const auto touched = h3::os::host_range_residency(buf->data() + 2 * k_m, 2 * k_m);
    require(touched.resident_bytes == 2 * k_m && touched.committed_bytes == 2 * k_m, "touched tail exact residency");

    buf->decommit(2 * k_m, 2 * k_m);
    const auto cleared = h3::os::host_range_residency(buf->data() + 2 * k_m, 2 * k_m);
    require(cleared.resident_bytes == 0 && cleared.committed_bytes == 0, "decommitted tail clears residency");
#endif
  });
}

#include "check.h"
#include "samples.h"

#include <optional>
#include <string>

using namespace h3;

int main() {
  return check::run("bench_samples", [] {
    const bench::Sample no_memory{0.0, 1500, 60.0, 45, {}};
    const bench::Sample small{0.5, 1900, 70.5, 50, 4096u};
    const bench::Sample large{1.0, 2400, 80.0, 58, 12288u};

    const bench::Stats stats = bench::stats_of({{no_memory, small, large, no_memory}, 0.0});
    check::require(stats.peak_mib == 12288u, "peak_mib is the largest sample that has one, got " + bench::json_number(stats.peak_mib));
    check::require(stats.max_watts == 80.0 && stats.min_mhz == 1500u && stats.max_celsius == 58u && stats.mean_mhz == 1825.0,
                   "the counters every sample has are still reduced over all samples");

    const bench::Stats none = bench::stats_of({{no_memory, no_memory}, 0.0});
    check::require(!none.peak_mib, "a device without memory info reports no peak, got " + bench::json_number(none.peak_mib));

    check::require(bench::json_number(none.peak_mib) == "null" && bench::json_number(stats.peak_mib) == "12288",
                   "an absent counter prints as null and a present one as a whole number");
    check::require(bench::json_number(std::optional<double>(149.999)) == "150" && bench::json_number(std::optional<double>()) == "null",
                   "json_number rounds to a whole number and prints an empty optional as null");
  });
}

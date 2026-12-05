#include "check.h"
#include "gpu/profile.h"

#include <cmath>
#include <string>

using namespace h3;

int main() {
  return check::run("gpu_dram_peak", [] {
    struct Bus {
      const char* gpu;
      int mem_clock_khz;
      int bus_bits;
      bool is_integrated;
      double peak_gbps;
    };
    // Data rate times bus width: twice the reported clock for GDDR and HBM, the reported clock for LPDDR5X.
    const Bus buses[] = {
        {"RTX 3090", 9751000, 384, false, 936.096},    // GDDR6X, published at 936 GB/s
        {"RTX 4090", 10501000, 384, false, 1008.096},  // GDDR6X, published at 1008 GB/s
        {"A100 40GB", 1215000, 5120, false, 1555.2},   // HBM2, published at 1555 GB/s
        {"GB10", 8533000, 256, true, 273.056},         // LPDDR5X-8533, published at 273 GB/s
    };
    for (const Bus& bus : buses) {
      const double peak = gpu::dram_peak_gbps(bus.mem_clock_khz, bus.bus_bits, bus.is_integrated);
      check::require(std::fabs(peak - bus.peak_gbps) <= 1e-9 * bus.peak_gbps,
                     std::string(bus.gpu) + " DRAM peak, expected " + std::to_string(bus.peak_gbps) + " GB/s, got " +
                         std::to_string(peak));
    }
    check::require(std::fabs(gpu::dram_peak_gbps(8533000, 256, false) - 546.112) <= 1e-9 * 546.112,
                   "the discrete rule would count the GB10 bus twice");
    check::require(gpu::dram_peak_gbps(0, 256, true) == 0.0 && gpu::dram_peak_gbps(8533000, 0, true) == 0.0,
                   "a missing clock or bus width peaks at zero");
  });
}

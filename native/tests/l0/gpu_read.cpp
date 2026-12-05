// gpu::read on the real card against nvidia-smi.
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "gpu/profile.h"

#include <cstdio>
#include <iostream>
#include <string>

using namespace h3;

int main() {
  return check::run("gpu_read", [] {
    const gpu::Facts facts = gpu::read(0);

    std::string line;
#ifdef _WIN32
    FILE* pipe = _popen("nvidia-smi -i 0 --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits", "r");
#else
    FILE* pipe = popen("nvidia-smi -i 0 --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits", "r");
#endif
    if (!pipe) throw check::Skip{"cannot run nvidia-smi"};
    for (int c; (c = std::fgetc(pipe)) != EOF && c != '\n';) line += static_cast<char>(c);
#ifdef _WIN32
    _pclose(pipe);
#else
    pclose(pipe);
#endif

    int major = 0, minor = 0, integrated = 0;
    unsigned long long mib = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
    const int fields = std::sscanf(line.c_str(), "%d.%d, %llu", &major, &minor, &mib);
    if (fields != 2 || !integrated) check::require(fields == 3, "cannot parse nvidia-smi output: " + line);
    const unsigned long long total = fields == 2 ? os::host_mem_total_bytes() : mib << 20;

    const gpu::Profile profile = gpu::pick(facts, {});
    std::cerr << "read cc=" << facts.cc << " sms=" << facts.sms << " l2=" << facts.l2 << " smem_per_sm=" << facts.smem_per_sm
              << " smem=" << facts.smem << " vram=" << facts.vram << " mem_bw_gbps=" << facts.mem_bw_gbps
              << " sm_clock_khz=" << facts.sm_clock_khz << " has_fp8=" << facts.has_fp8 << " has_pdl=" << facts.has_pdl
              << " has_l2_evict_first=" << facts.has_l2_evict_first << " precision=" << gpu::name(profile.precision)
              << "  nvidia-smi: " << line << "\n";

    check::require(facts.cc == major * 10 + minor, "cc matches compute_cap");
    check::require(facts.has_fp8 == (facts.cc >= 89), "has_fp8 is cc >= 8.9");
    check::require(facts.has_pdl == (facts.cc >= 90), "has_pdl is cc >= 9.0");
    check::require(facts.sm_clock_khz > 0 && facts.mem_bw_gbps > 0.0, "clock and DRAM bandwidth are populated");
    check::require(facts.vram <= total && facts.vram > total / 100 * 95, "vram matches memory.total within the driver reserve");
    check::require(facts.sms > 0 && facts.l2 > 0 && facts.smem_per_sm > 0 && facts.smem > 0, "every size is filled");
  });
}

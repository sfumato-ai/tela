#include "models/common/vram.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/os/nvml.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tela::vram {
namespace {

os::NvmlDevice nvml_handle_for_device(const os::NvmlClient& nvml, int device) noexcept {
  if (!nvml.has_device_by_pci()) return nullptr;
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  char pci_bus_id[64] = {};
  if (cudaDeviceGetPCIBusId(pci_bus_id, int(sizeof(pci_bus_id)), dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  os::NvmlDevice handle = nullptr;
  if (nvml.device_by_pci(pci_bus_id, &handle) != os::k_nvml_success) return nullptr;
  return handle;
}

bool query_nvml_free_bytes(int device, std::size_t& out_free_bytes) noexcept {
  const os::NvmlClient& nvml = os::NvmlClient::instance();
  if (!nvml.has_memory_info()) return false;
  os::NvmlDevice handle = nvml_handle_for_device(nvml, device);
  if (!handle) return false;
  os::NvmlMemory mem{};
  if (nvml.memory_info(handle, &mem) != os::k_nvml_success || mem.total == 0) return false;
  out_free_bytes = static_cast<std::size_t>(mem.free);
  return true;
}

bool query_nvml_self_used_bytes(int device, std::size_t total_vram, std::size_t& out_used_bytes) noexcept {
  const os::NvmlClient& nvml = os::NvmlClient::instance();
  os::NvmlDevice handle = nvml_handle_for_device(nvml, device);
  if (!handle) return false;
  try {
    const auto used = nvml.process_usage_bytes(handle, os::process_id());
    if (!used || *used == 0 || (total_vram > 0 && *used > total_vram)) return false;
    out_used_bytes = *used;
    return true;
  } catch (...) {
    return false;
  }
}

std::pair<int, std::size_t> fit_prefix(std::size_t avail, std::span<const std::size_t> blocks,
                                       std::span<const std::size_t> extra) noexcept {
  assert(extra.empty() || extra.size() == blocks.size());
  std::size_t acc = 0;
  int r = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const std::size_t need = sat_add(blocks[i], extra.empty() ? 0 : extra[i]);
    const std::size_t next = sat_add(acc, need);
    if (next > avail) break;
    acc = next;
    r = int(i) + 1;
  }
  return {r, acc};
}

}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes) {
  if (!os::has_cuda_driver()) throw std::runtime_error("vram::usable_bytes: no CUDA driver");
  gpu::DeviceGuard scope(device);
  std::size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  std::size_t nvml_free_bytes = 0;
  const bool has_nvml_free = query_nvml_free_bytes(device, nvml_free_bytes);
  if (cap_bytes > 0) return usable_from_free(free_bytes, nvml_free_bytes, has_nvml_free, owned_bytes, cap_bytes, fixed_bytes);
  int integrated = 0, tcc = 0;
  if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess) (void)cudaGetLastError();
  if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device) != cudaSuccess) (void)cudaGetLastError();
  const bool is_wddm = os::resolve_is_wddm(os::k_is_windows, os::is_wsl(), integrated != 0, tcc);
  const std::size_t clamped_free = has_nvml_free ? std::min(free_bytes, nvml_free_bytes) : free_bytes;
  const std::size_t raw = sat_add(clamped_free, owned_bytes);
  return usable_with_floor(raw, startup_floor_bytes(is_wddm, raw, total_bytes), 0, fixed_bytes, 0);
}

std::size_t usable_bytes_or_fallback(int device, std::size_t owned_bytes, std::size_t cap_bytes,
                                     std::size_t fixed_bytes) {
  try {
    return usable_bytes(device, owned_bytes, cap_bytes, fixed_bytes);
  } catch (...) {
    const std::size_t raw = cap_bytes > 0 ? sat_sub(cap_bytes, k_ctx_overhead_bytes) : (std::size_t(24) << 30);
    perf::state().note("vram_estimate_fallback",
                       cap_bytes > 0 ? "cudaMemGetInfo_failed; using vram_budget" : "cudaMemGetInfo_failed; assuming 24 GiB");
    return sat_sub(budget_from_raw(raw), fixed_bytes);
  }
}

std::size_t self_used_bytes(int device) noexcept {
  if (!os::has_cuda_driver()) return 0;
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev < 0) return 0;
  gpu::NothrowDeviceGuard scope(dev);
  std::size_t free_bytes = 0, total_bytes = 0;
  const bool has_mem = (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
  if (!has_mem) (void)cudaGetLastError();
  std::size_t nvml_used = 0;
  if (query_nvml_self_used_bytes(dev, total_bytes, nvml_used)) return nvml_used;
  return (has_mem && total_bytes >= free_bytes) ? (total_bytes - free_bytes) : 0;
}

bool is_unified_memory(int device) noexcept {
  if (!os::has_cuda_driver()) return false;
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    dev = 0;
  }
  if (dev < 0) return false;
  static std::array<std::atomic<std::int8_t>, 64> cache{};
  if (dev < static_cast<int>(cache.size())) {
    const std::int8_t cached = cache[static_cast<std::size_t>(dev)].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
  }
  int integrated = 0;
  if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool result = (integrated != 0);
  if (dev < static_cast<int>(cache.size())) {
    cache[static_cast<std::size_t>(dev)].store(result ? 2 : 1, std::memory_order_release);
  }
  return result;
}

os::HostBudget probe_host_budget(int device) noexcept {
  std::optional<std::size_t> dxgi_budget;
  if (os::k_is_windows && os::has_cuda_driver()) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
      (void)cudaGetLastError();
      dev = 0;
    }
    cudaDeviceProp prop{};
    if (dev >= 0 && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.luidDeviceNodeMask != 0) {
      std::array<char, 8> luid{};
      std::memcpy(luid.data(), prop.luid, luid.size());
      dxgi_budget = os::windows_dxgi_non_local_budget_bytes(luid, prop.luidDeviceNodeMask);
    } else if (dev >= 0) {
      (void)cudaGetLastError();
    }
  }
  return os::probe_host_budget(!is_unified_memory(device), dxgi_budget);
}

int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes) noexcept {
  return fit_prefix(avail_bytes, block_bytes, extra_block_bytes).first;
}

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept {
  if (options.empty()) return {};
  const int n_blocks = int(block_bytes.size());
  std::size_t total_blocks = 0, max_block = 0;
  for (std::size_t b : block_bytes) { total_blocks = sat_add(total_blocks, b); max_block = std::max(max_block, b); }

  const double dma_ms = double(max_block) / (std::max(pcie_gbps, 0.1) * 1e6);
  const double stall_ms = std::max(dma_ms - block_compute_ms, 0.15 * dma_ms);
  Pick best{};
  double best_score = std::numeric_limits<double>::infinity();
  std::size_t min_infeasible = std::numeric_limits<std::size_t>::max();
  bool has_infeasible = false;

  for (int i = 0; i < int(options.size()); ++i) {
    const Option& o = options[i];
    assert(o.extra_block_bytes.empty() || o.extra_block_bytes.size() == block_bytes.size());
    if (n_blocks > 0) {
      std::size_t extra_sum = 0;
      for (std::size_t e : o.extra_block_bytes) extra_sum = sat_add(extra_sum, e);
      const std::size_t full_peak = sat_add(sat_add(o.fixed_bytes, total_blocks), sat_add(extra_sum, o.workspace_bytes));
      if (fits(budget_bytes, o.fixed_bytes, total_blocks, extra_sum, o.workspace_bytes)) {
        if (i == 0) return {0, n_blocks, full_peak};
        const double score = o.extra_ms - (o.allow_graph ? 2.0 : 0.0);
        if (score < best_score) { best_score = score; best = {i, n_blocks, full_peak}; }
        continue;
      }
    }
    const std::size_t base = sat_add(sat_add(o.fixed_bytes, o.workspace_bytes), o.ring_bytes);
    min_infeasible = std::min(min_infeasible, base);
    has_infeasible = true;
    if (base > budget_bytes) continue;
    const auto [r, prefix] = n_blocks > 0 ? fit_prefix(budget_bytes - base, block_bytes, o.extra_block_bytes)
                                          : std::pair<int, std::size_t>{0, 0};
    const double score = o.extra_ms + double(n_blocks - r) * (stall_ms + o.non_overlap_ms);
    if (score < best_score) { best_score = score; best = {i, r, sat_add(base, prefix)}; }
  }
  if (best.index < 0 && has_infeasible) best.peak_bytes = min_infeasible;
  return best;
}

RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept {
  const int n = static_cast<int>(layer_bytes.size());
  if (n <= 0) return {0, 0};
  const std::array<Option, 2> options = {{
      {.ring_bytes = sat_add(ring_slot_bytes, ring_slot_bytes), .extra_ms = 0.0},
      {.ring_bytes = ring_slot_bytes, .extra_ms = 50.0},
  }};
  const Pick chosen = pick(avail_bytes, layer_bytes, options, pcie_gbps, block_compute_ms);
  if (chosen.index >= 0 && chosen.resident_blocks >= n) return {n, 0};
  if (chosen.index >= 0) return {chosen.resident_blocks, chosen.index == 0 ? 2 : 1};
  return {0, 1};
}

}

#include "core/os/nvml.h"
#include "core/checked.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace tela::os {
namespace {

#if defined(_MSC_VER)
int seh_filter(unsigned long code) noexcept {
  return (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR) ? EXCEPTION_EXECUTE_HANDLER
                                                                                 : EXCEPTION_CONTINUE_SEARCH;
}
template <class Fn, class... Args>
__declspec(noinline) NvmlReturn invoke_nvml_seh(Fn fn, bool* faulted_out, Args... args) noexcept {
  static_assert(std::is_trivially_copyable_v<Fn> && (std::is_trivially_copyable_v<Args> && ...));
  __try { return fn(args...); } __except (seh_filter(GetExceptionCode())) { *faulted_out = true; return k_nvml_err_gpu_is_lost; }
}
#else
template <class Fn, class... Args>
NvmlReturn invoke_nvml_seh(Fn fn, bool* faulted_out, Args... args) noexcept {
  static_assert(std::is_trivially_copyable_v<Fn> && (std::is_trivially_copyable_v<Args> && ...));
  (void)faulted_out;
  return fn(args...);
}
#endif

template <class Fn>
bool load_sym(void* lib, Fn& fn, const char* sym) noexcept {
  return (fn = reinterpret_cast<Fn>(load_symbol(lib, sym))) != nullptr;
}

}  // namespace

NvmlOps NvmlClient::load_system_ops() noexcept {
  NvmlOps ops{};
  void* lib = load_nvml_library();
  if (!lib) return ops;
  if (!load_sym(lib, ops.init, "nvmlInit_v2")) (void)load_sym(lib, ops.init, "nvmlInit");
  if (!ops.init) return {};
  if (!load_sym(lib, ops.device_by_pci, "nvmlDeviceGetHandleByPciBusId_v2"))
    (void)load_sym(lib, ops.device_by_pci, "nvmlDeviceGetHandleByPciBusId");
  (void)load_sym(lib, ops.memory_info, "nvmlDeviceGetMemoryInfo");
  if (!load_sym(lib, ops.compute_running_processes, "nvmlDeviceGetComputeRunningProcesses_v3"))
    (void)load_sym(lib, ops.compute_running_processes, "nvmlDeviceGetComputeRunningProcesses_v2");
  if (!load_sym(lib, ops.graphics_running_processes, "nvmlDeviceGetGraphicsRunningProcesses_v3"))
    (void)load_sym(lib, ops.graphics_running_processes, "nvmlDeviceGetGraphicsRunningProcesses_v2");
  return ops;
}

NvmlClient::NvmlClient(NvmlOps ops, bool notify_telemetry) noexcept : ops_(ops), notify_telemetry_(notify_telemetry) {
  if (!ops_.init) return;
  bool seh = false;
  const NvmlReturn rc = invoke_nvml_seh(ops_.init, &seh);
  if (seh || is_nvml_tdr_fault(rc)) { trip_fault_latch(rc, seh); return; }
  init_ok_ = (rc == k_nvml_success);
}

void NvmlClient::trip_fault_latch(NvmlReturn status, bool seh) const noexcept {
  fault_status_.store(status, std::memory_order_release);
  if (faulted_.exchange(true, std::memory_order_acq_rel) || !notify_telemetry_) return;
  try {
    const std::string msg = seh ? "access violation in nvml.dll (TDR); NVML disabled"
                                : ("NVML GPU lost/reset (status " + std::to_string(status) + "); NVML disabled");
    warn("nvml", msg);
    perf::state().note("nvml_tdr_fault", msg.c_str());
  } catch (...) {}
}

template <class Fn, class... Args>
NvmlReturn NvmlClient::guard_call(Fn fn, Args... args) const noexcept {
  if (faulted_.load(std::memory_order_acquire)) return k_nvml_err_gpu_is_lost;
  if (!init_ok_ || !fn) return k_nvml_err_not_supported;
  bool seh = false;
  const NvmlReturn rc = invoke_nvml_seh(fn, &seh, args...);
  if (seh || is_nvml_tdr_fault(rc)) { trip_fault_latch(rc, seh); return k_nvml_err_gpu_is_lost; }
  return rc;
}

NvmlReturn NvmlClient::device_by_pci(const char* pci, NvmlDevice* out) const noexcept { return guard_call(ops_.device_by_pci, pci, out); }
NvmlReturn NvmlClient::memory_info(NvmlDevice dev, NvmlMemory* out) const noexcept { return guard_call(ops_.memory_info, dev, out); }
NvmlReturn NvmlClient::compute_running_processes(NvmlDevice dev, unsigned int* n, NvmlProcessInfo* out) const noexcept { return guard_call(ops_.compute_running_processes, dev, n, out); }
NvmlReturn NvmlClient::graphics_running_processes(NvmlDevice dev, unsigned int* n, NvmlProcessInfo* out) const noexcept { return guard_call(ops_.graphics_running_processes, dev, n, out); }

std::optional<std::size_t> NvmlClient::process_usage_bytes(NvmlDevice dev, std::uint64_t pid) const {
  if (!has_compute_running_processes() && !has_graphics_running_processes()) return std::nullopt;
  constexpr unsigned long long k_na = std::numeric_limits<unsigned long long>::max();
  std::optional<std::size_t> max_usage;
  auto scan = [&](auto query_fn) {
    std::vector<NvmlProcessInfo> entries;
    for (;;) {
      unsigned int n = checked::narrow<unsigned int>(entries.size());
      const NvmlReturn st = query_fn(&n, entries.empty() ? nullptr : entries.data());
      if (st == k_nvml_err_insufficient_size) {
        if (n <= entries.size()) throw std::runtime_error("invalid NVML process count");
        entries.resize(n);
        continue;
      }
      if (st == k_nvml_err_not_supported || st == k_nvml_err_no_permission || is_nvml_tdr_fault(st)) return;
      if (st != k_nvml_success) throw std::runtime_error("NVML query failed with status " + std::to_string(int(st)));
      if (n > entries.size()) throw std::runtime_error("incomplete NVML process list");
      entries.resize(n);
      break;
    }
    for (const NvmlProcessInfo& e : entries) {
      if (static_cast<std::uint64_t>(e.pid) != pid || e.used_gpu_memory == k_na) continue;
      const auto bytes = checked::narrow<std::size_t>(e.used_gpu_memory);
      max_usage = max_usage ? std::max(*max_usage, bytes) : bytes;
    }
  };
  if (has_compute_running_processes()) scan([&](unsigned int* n, NvmlProcessInfo* out) noexcept { return compute_running_processes(dev, n, out); });
  if (has_graphics_running_processes()) scan([&](unsigned int* n, NvmlProcessInfo* out) noexcept { return graphics_running_processes(dev, n, out); });
  return is_faulted() ? std::nullopt : max_usage;
}

const NvmlClient& NvmlClient::instance() noexcept { static const NvmlClient c(load_system_ops(), true); return c; }

}  // namespace tela::os

#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <mutex>

namespace h3::kernels {

template <auto Kernel, bool MaxCarveout = false>
inline int configure_smem(int dyn_bytes) {
  static std::array<std::atomic<int>, 64> configured_bytes{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int target = dyn_bytes > 0 ? dyn_bytes : 1;
  const bool cached = dev >= 0 && dev < 64;
  if (cached && configured_bytes[dev].load(std::memory_order_acquire) >= target) return dev;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!cached || configured_bytes[dev].load(std::memory_order_relaxed) < target) {
    if constexpr (MaxCarveout) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
    }
    if (dyn_bytes > 0) {
      if (!cached) {
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, Kernel));
        if (attr.maxDynamicSharedSizeBytes >= dyn_bytes) return dev;
      }
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes));
    }
    if (cached) configured_bytes[dev].store(target, std::memory_order_release);
  }
  return dev;
}

template <cudaDeviceAttr Attr>
inline int device_attr(int dev = -1) {
  static std::array<std::atomic<int>, 64> cache{};
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 64) {
    if (const int hit = cache[dev].load(std::memory_order_acquire)) return hit - 1;
  }
  int val = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&val, Attr, dev));
  if (dev >= 0 && dev < 64) cache[dev].store(val + 1, std::memory_order_release);
  return val;
}

inline int device_sm_count(int dev = -1) { return device_attr<cudaDevAttrMultiProcessorCount>(dev); }

inline int device_smem_per_sm(int dev = -1) { return device_attr<cudaDevAttrMaxSharedMemoryPerMultiprocessor>(dev); }

inline int device_smem_optin(int dev = -1) { return device_attr<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev); }

inline int try_device() {
  int dev = 0;
  const cudaError_t err = cudaGetDevice(&dev);
  if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
    (void)cudaGetLastError();
    return -1;
  }
  CUDA_CHECK(err);
  return dev;
}

inline int try_device_smem_optin(int fallback_bytes) {
  const int dev = try_device();
  return dev < 0 ? fallback_bytes : device_smem_optin(dev);
}

inline int device_cc(int dev = -1) {
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
  return device_attr<cudaDevAttrComputeCapabilityMajor>(dev) * 10 + device_attr<cudaDevAttrComputeCapabilityMinor>(dev);
}

inline bool device_has_fp8(int dev = -1) { return device_cc(dev) >= 89; }

inline bool device_has_fp4(int dev = -1) {
  const int cc = device_cc(dev);
  return cc == 120 || cc == 121;
}

inline bool device_supports_pdl(int dev = -1) { return device_attr<cudaDevAttrComputeCapabilityMajor>(dev) >= 9; }

}

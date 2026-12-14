#include "kernels/common/l2.h"
#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "tela_cuda_archs.h"

#ifndef TELA_CUDA_ARCHITECTURES_STR
#define TELA_CUDA_ARCHITECTURES_STR ""
#endif

namespace tela::l2 {
namespace {

__global__ void kernel_image_probe() {}

}

bool hints_enabled() {
  return TELA_L2_HINTS != 0;
}

int cuda_toolkit_version() {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
  return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
  return CUDART_VERSION;
#endif
}

std::string_view compiled_cuda_architectures() noexcept {
  return TELA_CUDA_ARCHITECTURES_STR;
}

KernelProbe probe_kernel_image(int device) noexcept {
  if (device < 0) {
    return {.ok = false,
            .error_code = int(cudaErrorInvalidDevice),
            .error_name = cudaGetErrorName(cudaErrorInvalidDevice),
            .missing_image = false};
  }
  int prev = -1;
  const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
  if (!have_prev) (void)cudaGetLastError();
  const ScopeGuard restore([&] {
    if (have_prev && cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
  });

  const cudaError_t set_err = cudaSetDevice(device);
  if (set_err != cudaSuccess) {
    (void)cudaGetLastError();
    return {.ok = false, .error_code = int(set_err), .error_name = cudaGetErrorName(set_err), .missing_image = false};
  }

  cudaFuncAttributes attr{};
  const cudaError_t err = cudaFuncGetAttributes(&attr, kernel_image_probe);
  if (err == cudaSuccess) return {.ok = true};
  (void)cudaGetLastError();
  const bool missing = err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidPtx ||
                       err == cudaErrorUnsupportedPtxVersion;
  return {.ok = false, .error_code = int(err), .error_name = cudaGetErrorName(err), .missing_image = missing};
}

}

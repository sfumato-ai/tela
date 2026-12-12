#include "core/check.h"
#include "models/qwenimage/kernels/cast.h"

namespace tela::cast {

namespace {

constexpr int k_threads = 256;

__global__ void narrow_kernel(const float* __restrict__ x, std::size_t count,
                              __nv_bfloat16* __restrict__ out) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count) out[i] = __float2bfloat16_rn(x[i]);
}

__global__ void widen_kernel(const __nv_bfloat16* __restrict__ x, std::size_t count,
                             float* __restrict__ out) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count) out[i] = __bfloat162float(x[i]);
}

}

void narrow(const float* x, std::size_t count, __nv_bfloat16* out, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + k_threads - 1) / k_threads;
  narrow_kernel<<<unsigned(blocks), k_threads, 0, stream>>>(x, count, out);
  CUDA_CHECK(cudaGetLastError());
}

void widen(const __nv_bfloat16* x, std::size_t count, float* out, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + k_threads - 1) / k_threads;
  widen_kernel<<<unsigned(blocks), k_threads, 0, stream>>>(x, count, out);
  CUDA_CHECK(cudaGetLastError());
}

}

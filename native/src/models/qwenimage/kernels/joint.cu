#include "core/check.h"
#include "models/qwenimage/kernels/joint.h"

namespace tela::qwenimage::joint {

namespace {

constexpr int k_threads = 256;

__global__ void gather_kernel(const __nv_bfloat16* __restrict__ text,
                              const __nv_bfloat16* __restrict__ latents,
                              const std::int32_t* __restrict__ source, int cols,
                              __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  const std::int32_t from = source[row];
  const __nv_bfloat16* src = from >= 0 ? text + std::size_t(from) * cols : latents + std::size_t(~from) * cols;
  __nv_bfloat16* dst = out + std::size_t(row) * cols;
  for (int col = threadIdx.x; col < cols; col += k_threads) dst[col] = src[col];
}

}

void gather(const __nv_bfloat16* text, const __nv_bfloat16* latents, const std::int32_t* source, int rows,
            int cols, __nv_bfloat16* out, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  gather_kernel<<<unsigned(rows), k_threads, 0, stream>>>(text, latents, source, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

}

#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::lora::detail {

inline constexpr std::size_t kBlasWsBytes = std::size_t(4) << 20;

__device__ __forceinline__ uint4 pack8_bf16(const float (&v)[8]) {
  uint4 raw;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return raw;
}

void gate_slice(const linear::Gate& gate, const __nv_bfloat16* delta, int row_begin, int row_count, int width,
                cudaStream_t stream);

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               cudaStream_t stream);

}

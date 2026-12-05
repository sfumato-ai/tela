#pragma once

#include "core/math.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace h3::lora::detail {

inline constexpr std::size_t kAlign = 256;
inline constexpr std::size_t kBlasWsBytes = std::size_t(4) << 20;

inline std::size_t mid_bytes_for(std::span<const Factors> factors, int rows) {
  std::size_t mid_bytes = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    mid_bytes += round_up(std::size_t(rows) * std::size_t(f.rank) * sizeof(__nv_bfloat16), kAlign);
  }
  return mid_bytes;
}

__device__ __forceinline__ uint4 pack8_bf16(const float (&v)[8]) {
  uint4 raw;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return raw;
}

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               cudaStream_t stream);

}

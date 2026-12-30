#pragma once

#include "kernels/linear/asym_w4a8.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace tela::linear::asym_w4a8 {

__device__ __forceinline__ std::uint32_t pack_asym_byte2_i8(std::uint32_t b0, std::uint32_t b1,
                                                            const float* __restrict__ cb, float sr) {
  auto q = [&](std::uint32_t nib) -> std::uint32_t {
    const int v = max(-127, min(127, __float2int_rn(cb[nib] * sr)));
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
  };
  return q(b0 & 0x0Fu) | (q((b0 >> 4) & 0x0Fu) << 8) | (q(b1 & 0x0Fu) << 16) | (q((b1 >> 4) & 0x0Fu) << 24);
}

__device__ __forceinline__ uint4 unpack_group16_to_i8x16(uint2 packed, const float* __restrict__ codebook,
                                                         float s_rel) {
  const std::uint32_t w0 = packed.x;
  const std::uint32_t w1 = packed.y;
  return make_uint4(pack_asym_byte2_i8(w0 & 0xFFu, (w0 >> 8) & 0xFFu, codebook, s_rel),
                    pack_asym_byte2_i8((w0 >> 16) & 0xFFu, (w0 >> 24) & 0xFFu, codebook, s_rel),
                    pack_asym_byte2_i8(w1 & 0xFFu, (w1 >> 8) & 0xFFu, codebook, s_rel),
                    pack_asym_byte2_i8((w1 >> 16) & 0xFFu, (w1 >> 24) & 0xFFu, codebook, s_rel));
}

__device__ __forceinline__ std::uint32_t pack_w3_quad_i8(std::uint32_t lo2_4, std::uint32_t hi1_4,
                                                         const float* __restrict__ cb, float sr) {
  auto q = [&](int b) -> std::uint32_t {
    const std::uint32_t code = ((lo2_4 >> (2 * b)) & 3u) | (((hi1_4 >> b) & 1u) << 2);
    const int v = max(-127, min(127, __float2int_rn(cb[code] * sr)));
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
  };
  return q(0) | (q(1) << 8) | (q(2) << 16) | (q(3) << 24);
}

__device__ __forceinline__ uint4 unpack_w3_group16_to_i8x16(std::uint32_t lo2_16, std::uint16_t hi1_16,
                                                            const float* __restrict__ codebook, float s_rel) {
  const std::uint32_t hi = static_cast<std::uint32_t>(hi1_16);
  return make_uint4(pack_w3_quad_i8(lo2_16 & 0xFFu, hi & 0x0Fu, codebook, s_rel),
                    pack_w3_quad_i8((lo2_16 >> 8) & 0xFFu, (hi >> 4) & 0x0Fu, codebook, s_rel),
                    pack_w3_quad_i8((lo2_16 >> 16) & 0xFFu, (hi >> 8) & 0x0Fu, codebook, s_rel),
                    pack_w3_quad_i8((lo2_16 >> 24) & 0xFFu, (hi >> 12) & 0x0Fu, codebook, s_rel));
}

// 0-bank-conflict XOR swizzle for 64-byte rows: 4 chunks of 16 bytes/row.
__device__ __forceinline__ std::uint32_t swizzle64_chunk(int r, int c) {
  return static_cast<std::uint32_t>((r << 2) | (c ^ ((r >> 1) & 3)));
}

__device__ __forceinline__ void store_bf16_pair_aligned(__nv_bfloat16* dst, float v0, float v1) {
  *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
}

__device__ __forceinline__ void store_bf16_pair(__nv_bfloat16* dst, float v0, float v1, bool has_second,
                                                bool aligned4) {
  if (has_second && aligned4) {
    store_bf16_pair_aligned(dst, v0, v1);
  } else {
    dst[0] = __float2bfloat16_rn(v0);
    if (has_second) dst[1] = __float2bfloat16_rn(v1);
  }
}

}  // namespace tela::linear::asym_w4a8

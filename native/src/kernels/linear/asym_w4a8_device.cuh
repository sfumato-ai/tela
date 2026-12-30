#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/linear/asym_w4a8.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::linear::asym_w4a8 {

__device__ __forceinline__ uint4 pack_f16x8_sat(const float (&v)[8]) {
  auto clamp_f16 = [](float f) -> float { return fminf(fmaxf(f, -65504.0f), 65504.0f); };
  const __half2 h0 = __floats2half2_rn(clamp_f16(v[0]), clamp_f16(v[1]));
  const __half2 h1 = __floats2half2_rn(clamp_f16(v[2]), clamp_f16(v[3]));
  const __half2 h2 = __floats2half2_rn(clamp_f16(v[4]), clamp_f16(v[5]));
  const __half2 h3 = __floats2half2_rn(clamp_f16(v[6]), clamp_f16(v[7]));
  return make_uint4(*reinterpret_cast<const std::uint32_t*>(&h0), *reinterpret_cast<const std::uint32_t*>(&h1),
                    *reinterpret_cast<const std::uint32_t*>(&h2), *reinterpret_cast<const std::uint32_t*>(&h3));
}

__device__ __forceinline__ float decode_asym_elem(float cb, float s_rel) {
  return fminf(fmaxf(rintf(cb * s_rel), -127.0f), 127.0f);
}

__device__ __forceinline__ void unpack_group16(uint2 packed, const float* __restrict__ codebook, float s_rel,
                                               float (&out)[16]) {
  const std::uint32_t w0 = packed.x;
  const std::uint32_t w1 = packed.y;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t b0 = (w0 >> (8 * i)) & 0xFFu;
    out[2 * i + 0] = decode_asym_elem(codebook[b0 & 0x0Fu], s_rel);
    out[2 * i + 1] = decode_asym_elem(codebook[(b0 >> 4) & 0x0Fu], s_rel);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t b1 = (w1 >> (8 * i)) & 0xFFu;
    out[8 + 2 * i + 0] = decode_asym_elem(codebook[b1 & 0x0Fu], s_rel);
    out[8 + 2 * i + 1] = decode_asym_elem(codebook[(b1 >> 4) & 0x0Fu], s_rel);
  }
}

template <bool kOutF16, bool kApplyChannel = false>
__device__ __forceinline__ void unpack_group16_pack(uint2 packed, const float* __restrict__ codebook, float s_rel,
                                                    uint4& q0, uint4& q1, float s_channel = 1.0f) {
  float vals[16];
  unpack_group16(packed, codebook, s_rel, vals);
  float lo[8];
  float hi[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if constexpr (kApplyChannel) {
      lo[i] = vals[i] * s_channel;
      hi[i] = vals[i + 8] * s_channel;
    } else {
      lo[i] = vals[i];
      hi[i] = vals[i + 8];
    }
  }
  if constexpr (kOutF16) {
    q0 = pack_f16x8_sat(lo);
    q1 = pack_f16x8_sat(hi);
  } else {
    q0 = kernels::pack_bf16x8(lo);
    q1 = kernels::pack_bf16x8(hi);
  }
}

// 0-bank-conflict XOR swizzle for 64-byte (32-BF16) rows: 4 chunks of 16 bytes/row.
__device__ __forceinline__ std::uint32_t swizzle64_chunk(int r, int c) {
  return static_cast<std::uint32_t>((r << 2) | (c ^ ((r >> 1) & 3)));
}

}  // namespace tela::linear::asym_w4a8

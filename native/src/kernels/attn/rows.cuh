#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>

namespace h3::attn {

__host__ __device__ constexpr int key_of(int slot) {
  return 16 * (slot >> 4) + 4 * ((slot & 7) >> 1) + 2 * ((slot >> 3) & 1) + (slot & 1);
}
__host__ __device__ constexpr int slot_of(int key) {
  return 16 * (key >> 4) + 8 * ((key >> 1) & 1) + 4 * ((key >> 3) & 1) + 2 * ((key >> 2) & 1) + (key & 1);
}
// Involution mapping key [0..63] <-> QK^T m16n8k64 output slot so P registers pack directly into PV m16n8k64 A fragments.
__host__ __device__ constexpr int slot_of_fp4(int key) {
  return (key & 32) | ((key & 6) << 2) | ((key & 24) >> 2) | (key & 1);
}
__host__ __device__ constexpr int key_of_fp4(int slot) { return slot_of_fp4(slot); }

__device__ __forceinline__ void pack_nvfp4_warp_sf(std::uint32_t sf, std::uint32_t& sf0, std::uint32_t& sf1) {
  sf0 = __shfl_sync(0xffffffffu, sf, 0) | (__shfl_sync(0xffffffffu, sf, 4) << 8) |
        (__shfl_sync(0xffffffffu, sf, 8) << 16) | (__shfl_sync(0xffffffffu, sf, 12) << 24);
  sf1 = __shfl_sync(0xffffffffu, sf, 16) | (__shfl_sync(0xffffffffu, sf, 20) << 8) |
        (__shfl_sync(0xffffffffu, sf, 24) << 16) | (__shfl_sync(0xffffffffu, sf, 28) << 24);
}

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&x)[4]) {
  x[0] = __uint_as_float(u.x << 16);
  x[1] = __uint_as_float(u.x & 0xffff0000u);
  x[2] = __uint_as_float(u.y << 16);
  x[3] = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&x)[4]) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]), hi = __floats2bfloat162_rn(x[2], x[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d) {
  const uint32_t lo = __byte_perm(__float2int_rn(a), __float2int_rn(b), 0x0040);
  const uint32_t hi = __byte_perm(__float2int_rn(c), __float2int_rn(d), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ void apply_norm_rope(float (&x)[4], const __nv_bfloat16* norm, const __nv_bfloat16* rope,
                                                float eps, int e, int lane) {
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / head_dim) + eps);
  float w[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(norm + 4 * lane), w);
  float n[4], m[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) n[i] = x[i] * r * w[i];
  const int partner = lane < 12 ? lane + 12 : lane < 24 ? lane - 12 : lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) m[i] = __shfl_sync(0xffffffffu, n[i], partner);
  if (lane >= 24) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = n[i];
    return;
  }

  const uint4* t = reinterpret_cast<const uint4*>(rope + e * 192LL + 16 * (lane % 12));
  const uint4 t0 = t[0], t1 = t[1];
  const uint32_t words[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
  const bool is_low = lane < 12;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t row = is_low ? words[2 * i] : words[2 * i + 1];
    const float a = __uint_as_float(row << 16), b = __uint_as_float(row & 0xffff0000u);
    x[i] = is_low ? a * n[i] + b * m[i] : a * m[i] + b * n[i];
  }
}

__device__ __forceinline__ void load_head_row(const __nv_bfloat16* base, const __nv_bfloat16* norm, const Source& src,
                                              int e, int h, int lane, float (&x)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(base + e * src.row_stride + h * src.head_stride + 4 * lane), x);
  if (src.input != Input::qkv || (src.reuse_tail && e >= src.queries)) return;
  apply_norm_rope(x, norm, src.rope, src.eps, e, lane);
}

__device__ __forceinline__ void rotate(float (&x)[4], int lane) {
  constexpr std::uint64_t lo = 0x9E3779B97F4A7C15ull, hi = 0xBF58476D1CE4E5B9ull;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 4 * lane + i;
    if ((c < 64 ? lo >> c : hi >> (c - 64)) & 1) x[i] = -x[i];
  }
  float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c, x[1] = b + d, x[2] = a - c, x[3] = b - d;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= 0.08838834764831845f;
}

}

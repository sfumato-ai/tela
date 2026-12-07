#pragma once

#include "kernels/common/l2.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/find_mod.cuh"

#include <cstddef>
#include <cstdint>

namespace h3::linear::nvfp4::detail {

inline constexpr int k_quant_threads = 256;
inline constexpr int k_quant_warps = k_quant_threads / 32;
inline constexpr int k_fast_threads = 512;
inline constexpr int k_fast_warps = k_fast_threads / 32;
inline constexpr unsigned k_all_lanes = 0xffffffffu;

struct MaxOp { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
struct SumOp { template <class T> __device__ __forceinline__ T operator()(T a, T b) const { return a + b; } };

template <int kThreads = k_quant_threads, bool kSecondSync = true, class T, class Op>
__device__ __forceinline__ T block_reduce(T val, T* smem, Op op) {
  constexpr int kWarps = kThreads / 32;
  constexpr int kRed =
      kWarps <= 1 ? 1 : (kWarps <= 2 ? 2 : (kWarps <= 4 ? 4 : (kWarps <= 8 ? 8 : (kWarps <= 16 ? 16 : 32))));
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = op(val, __shfl_xor_sync(k_all_lanes, val, off));
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  T out = (lane < kWarps) ? smem[lane] : T(0);
  if constexpr (kSecondSync) __syncthreads();
#pragma unroll
  for (int off = kRed >> 1; off > 0; off >>= 1) out = op(out, __shfl_xor_sync(k_all_lanes, out, off));
  return __shfl_sync(k_all_lanes, out, 0);
}

__device__ __forceinline__ float block16_amax(const float (&v)[16], float acc = 0.0f) {
#pragma unroll
  for (int j = 0; j < 16; ++j) acc = fmaxf(acc, fabsf(v[j]));
  return acc;
}

template <class PackFn, class MseFn>
__device__ __forceinline__ std::uint8_t quantize_block16_4over6_with(const float (&v)[16], float s2,
                                                                     std::uint8_t* codes_dst, PackFn pack_fn,
                                                                     MseFn mse_fn) {
  const float blk_max = block16_amax(v);
  const std::uint8_t sf6 = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  const std::uint8_t sf4 = encode_ue4m3(blk_max / (4.0f * s2));
  if (sf4 == sf6) {
    pack_fn(v, sf6, s2, codes_dst);
    return sf6;
  }
  float mse6 = 0.0f, mse4 = 0.0f;
  const uint2 pk6 = mse_fn(v, sf6, s2, mse6);
  const uint2 pk4 = mse_fn(v, sf4, s2, mse4);
  const bool use4 = mse4 < mse6;
  l2::store_u32x2_cs(codes_dst, use4 ? pk4 : pk6);
  return use4 ? sf4 : sf6;
}

__device__ __forceinline__ std::uint16_t pack_e4m3_pair(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return out;
#else
  return static_cast<std::uint16_t>(encode_e4m3(a)) | (static_cast<std::uint16_t>(encode_e4m3(b)) << 8);
#endif
}

__device__ __forceinline__ uint4 pack_e4m3_16(const float (&v)[16], float inv) {
  auto pack4 = [&](int o) {
    return std::uint32_t(pack_e4m3_pair(v[o] * inv, v[o + 1] * inv)) |
           (std::uint32_t(pack_e4m3_pair(v[o + 2] * inv, v[o + 3] * inv)) << 16);
  };
  return make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
}

__device__ __forceinline__ std::uint8_t quantize_block32_mxfp8(const float (&v0)[16], const float (&v1)[16],
                                                               std::uint8_t* codes_dst) {
  const float blk_max = block16_amax(v1, block16_amax(v0));
  if (!(blk_max > 0.0f)) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst), z);
    l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst + 16), z);
    return 127u;
  }
  const std::uint8_t sf = encode_ue8m0_ceil(fmaxf(blk_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
  const float inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
  const uint4 p0 = pack_e4m3_16(v0, inv);
  const uint4 p1 = pack_e4m3_16(v1, inv);
  l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst), *reinterpret_cast<const float4*>(&p0));
  l2::store_f32x4_cs(reinterpret_cast<float*>(codes_dst + 16), *reinterpret_cast<const float4*>(&p1));
  return sf;
}

__device__ __forceinline__ void store_packed_sf2_u16(std::uint8_t sf_code, int b, int k64_blocks2, int row, int rows,
                                                     int s_stride, std::uint16_t* packed_sfs) {
  const auto sf1 = static_cast<std::uint8_t>(__shfl_down_sync(k_all_lanes, static_cast<unsigned>(sf_code), 1));
  if ((threadIdx.x & 1) == 0 && b < k64_blocks2) {
    const int k64 = b >> 1;
    packed_sfs[std::size_t(k64) * s_stride + row] =
        static_cast<std::uint16_t>(sf_code) | (static_cast<std::uint16_t>(sf1) << 8);
    if (row == rows - 1) {
      for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0x7F7Fu;
    }
  }
}

__device__ __forceinline__ void store_packed_sf4(std::uint8_t sf_code, int b, int k64_blocks, int row, int rows,
                                                 int s_stride, std::uint32_t* packed_sfs) {
  const int lane = threadIdx.x & 31, base = lane & ~3;
  const auto s0 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 0));
  const auto s1 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 1));
  const auto s2 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 2));
  const auto s3 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, static_cast<unsigned>(sf_code), base + 3));
  if ((lane & 3) == 0 && b < k64_blocks) {
    const int k64 = b >> 2;
    packed_sfs[std::size_t(k64) * s_stride + row] = pack_sf4(s0, s1, s2, s3);
    if (row == rows - 1) {
      for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0u;
    }
  }
}

struct NormRow {
  __nv_bfloat16* x;
  const __nv_bfloat16* y;
  const float *shift, *scale, *gate;
};

template <bool HasResidual>
__device__ __forceinline__ NormRow make_norm_row(const NormArgs& a, __nv_bfloat16* x, int row, int cols) {
  int mod = 0;
  if ((threadIdx.x & 31) == 0) mod = norm::find_mod(a.ranges, a.count, a.row_mod, row);
  mod = __shfl_sync(k_all_lanes, mod, 0);
  const std::size_t base = std::size_t(row) * cols, m_off = std::size_t(mod) * a.stride;
  return {x + base, HasResidual ? (a.y + base) : nullptr, a.shift + m_off, a.scale + m_off,
          HasResidual ? (a.gate + m_off) : nullptr};
}

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
  if (flag) fn.template operator()<true>();
  else fn.template operator()<false>();
}

template <class Fn>
inline void dispatch_bool(bool a, bool b, Fn&& fn) {
  dispatch_bool(a, [&]<bool A>() { dispatch_bool(b, [&]<bool B>() { fn.template operator()<A, B>(); }); });
}

template <class Fn>
inline void dispatch_bool(bool a, bool b, bool c, Fn&& fn) {
  dispatch_bool(a, b, [&]<bool A, bool B>() { dispatch_bool(c, [&]<bool C>() { fn.template operator()<A, B, C>(); }); });
}

}

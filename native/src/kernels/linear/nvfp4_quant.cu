#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/calib_common.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::linear::nvfp4 {
namespace {

using detail::is_aligned_16;

constexpr int k_quant_threads = 256;
constexpr int k_quant_warps = k_quant_threads / 32;
constexpr int k_fast_threads = 512;
constexpr int k_fast_warps = k_fast_threads / 32;
constexpr unsigned k_all_lanes = 0xffffffffu;
constexpr std::size_t k_blas_ws_bytes = 4ull << 20;
using int4::detail::device_supports_pdl;

struct MaxOp { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
struct SumOp { template <class T> __device__ __forceinline__ T operator()(T a, T b) const { return a + b; } };

template <int kThreads = k_quant_threads, class T, class Op>
__device__ __forceinline__ T block_reduce(T val, T* smem, Op op) {
  constexpr int kWarps = kThreads / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = op(val, __shfl_xor_sync(k_all_lanes, val, off));
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  T out = (lane < kWarps) ? smem[lane] : T(0);
  __syncthreads();
#pragma unroll
  for (int off = kWarps >> 1; off > 0; off >>= 1) out = op(out, __shfl_xor_sync(k_all_lanes, out, off));
  return __shfl_sync(k_all_lanes, out, 0);
}

__device__ __forceinline__ float block16_amax(const float (&v)[16], float acc = 0.0f) {
#pragma unroll
  for (int j = 0; j < 16; ++j) acc = fmaxf(acc, fabsf(v[j]));
  return acc;
}

template <bool kSmoothed>
__device__ __forceinline__ void load_f32_16(const float* src, const float* sm, float (&v)[16]) {
  const auto* src4 = reinterpret_cast<const float4*>(src);
  const auto* sm4 = kSmoothed ? reinterpret_cast<const float4*>(sm) : nullptr;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = src4[i];
    if constexpr (kSmoothed) {
      const float4 s = sm4[i];
      v[4 * i] = f.x * s.x; v[4 * i + 1] = f.y * s.y; v[4 * i + 2] = f.z * s.z; v[4 * i + 3] = f.w * s.w;
    } else {
      v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
  }
}

__device__ __forceinline__ void pack_block16_e2m1(const float (&v)[16], std::uint8_t sf_code, float s2,
                                                  std::uint8_t* codes_dst) {
  const float eff = decode_ue4m3(sf_code) * s2;
  const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
  std::uint32_t w0 = 0, w1 = 0;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  w0 = pack_e2m1x8_sm120(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                         v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
  w1 = pack_e2m1x8_sm120(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                         v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
#else
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w0 |= std::uint32_t(pack_e2m1_pair(encode_e2m1(v[2 * j] * inv), encode_e2m1(v[2 * j + 1] * inv))) << (8 * j);
    w1 |= std::uint32_t(pack_e2m1_pair(encode_e2m1(v[8 + 2 * j] * inv), encode_e2m1(v[8 + 2 * j + 1] * inv))) << (8 * j);
  }
#endif
  l2::store_u32x2_cs(codes_dst, make_uint2(w0, w1));
}

__device__ __forceinline__ uint2 encode_block16_e2m1_mse(const float (&v)[16], std::uint8_t sf_code, float s2,
                                                         float& mse_out) {
  const float eff = decode_ue4m3(sf_code) * s2;
  const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
  std::uint32_t w0 = 0, w1 = 0;
  float mse = 0.0f;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  w0 = pack_e2m1x8_sm120(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                         v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
  w1 = pack_e2m1x8_sm120(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                         v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
  float q0[8], q1[8];
  decode_e2m1x8_f32_sm120(w0, q0);
  decode_e2m1x8_f32_sm120(w1, q1);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float d0 = fmaf(q0[j], eff, -v[j]);
    const float d1 = fmaf(q1[j], eff, -v[8 + j]);
    mse = fmaf(d0, d0, fmaf(d1, d1, mse));
  }
#else
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint8_t c0 = encode_e2m1(v[2 * j] * inv);
    const std::uint8_t c1 = encode_e2m1(v[2 * j + 1] * inv);
    const std::uint8_t c2 = encode_e2m1(v[8 + 2 * j] * inv);
    const std::uint8_t c3 = encode_e2m1(v[8 + 2 * j + 1] * inv);
    w0 |= std::uint32_t(pack_e2m1_pair(c0, c1)) << (8 * j);
    w1 |= std::uint32_t(pack_e2m1_pair(c2, c3)) << (8 * j);
    const float d0 = decode_e2m1(c0) * eff - v[2 * j];
    const float d1 = decode_e2m1(c1) * eff - v[2 * j + 1];
    const float d2 = decode_e2m1(c2) * eff - v[8 + 2 * j];
    const float d3 = decode_e2m1(c3) * eff - v[8 + 2 * j + 1];
    mse += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
#endif
  mse_out = mse;
  return make_uint2(w0, w1);
}

template <bool kSearch4Over6>
__device__ __forceinline__ std::uint8_t quantize_block16(const float (&v)[16], float s2, std::uint8_t* codes_dst) {
  const float blk_max = block16_amax(v);
  const float inv_s2 = __frcp_rn(s2);
  if constexpr (kSearch4Over6) {
    const std::uint8_t sf6 = encode_ue4m3(blk_max * ((1.0f / k_e2m1_max) * inv_s2));
    const std::uint8_t sf4 = encode_ue4m3(blk_max * (0.25f * inv_s2));
    if (sf4 == sf6) {
      pack_block16_e2m1(v, sf6, s2, codes_dst);
      return sf6;
    }
    float mse6 = 0.0f, mse4 = 0.0f;
    const uint2 pk6 = encode_block16_e2m1_mse(v, sf6, s2, mse6);
    const uint2 pk4 = encode_block16_e2m1_mse(v, sf4, s2, mse4);
    const bool use4 = mse4 < mse6;
    l2::store_u32x2_cs(codes_dst, use4 ? pk4 : pk6);
    return use4 ? sf4 : sf6;
  } else {
    const std::uint8_t sf_code = encode_ue4m3(blk_max * ((1.0f / k_e2m1_max) * inv_s2));
    pack_block16_e2m1(v, sf_code, s2, codes_dst);
    return sf_code;
  }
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

template <bool kHadamard16>
__device__ __forceinline__ void apply_smooth_hadamard16(float (&a)[8], float (&c)[8],
                                                        const __nv_bfloat16* smooth_scale, int col, float (&v)[16]) {
  if (smooth_scale) {
    float s0[8], s1[8];
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col)), s0);
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col + 8)), s1);
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] /= s0[j]; c[j] /= s1[j]; }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) { v[j] = a[j]; v[j + 8] = c[j]; }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool kHadamard16, bool kWriteSwiglu = false>
__device__ __forceinline__ void load_block16(Input input, const __nv_bfloat16* x,
                                             const __nv_bfloat16* smooth_scale, __nv_bfloat16* swiglu_out, int row,
                                             int col, int cols, float (&v)[16]) {
  float a[8], c[8];
  read_input8(input, x, row, col, cols, a);
  read_input8(input, x, row, col + 8, cols, c);
  if constexpr (kWriteSwiglu) {
    uint4 r0, r1;
    pack_bf16_8(a, r0);
    pack_bf16_8(c, r1);
    *reinterpret_cast<uint4*>(swiglu_out + std::size_t(row) * cols + col) = r0;
    *reinterpret_cast<uint4*>(swiglu_out + std::size_t(row) * cols + col + 8) = r1;
  }
  apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
}

template <bool kHadamard16, int kThreads, int kBlocksPerThread, bool kWriteSwiglu>
__global__ void __launch_bounds__(kThreads, kBlocksPerThread == 1 ? (kThreads <= 256 ? 4 : 2) : 1)
    quantize_activations_fast_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ smooth_scale,
                                     __nv_bfloat16* __restrict__ swiglu_out, std::uint8_t* __restrict__ codes,
                                     std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2, int rows,
                                     int cols, int s_stride) {
  __shared__ float smem[kThreads / 32];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  if constexpr (kBlocksPerThread == 1) {
    float v[16];
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      const int col = tid * 16;
      float a[8], c[8];
      if (input == Input::plain) {
        unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col, pf), a);
        unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col + 8, pf), c);
      } else {
        read_input8(input, x, row, col, cols, a);
        read_input8(input, x, row, col + 8, cols, c);
        if constexpr (kWriteSwiglu) {
          uint4 r0, r1;
          pack_bf16_8(a, r0);
          pack_bf16_8(c, r1);
          l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col),
                             *reinterpret_cast<const float4*>(&r0));
          l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col + 8),
                             *reinterpret_cast<const float4*>(&r1));
        }
      }
      apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
      row_max = block16_amax(v, row_max);
    }
    const float s2 = global_scale_from_amax(block_reduce<kThreads>(row_max, smem, MaxOp{}));
    kernels::pdl_launch_dependents();
    if (tid == 0) row_scale_2[row] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16<true>(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
      store_packed_sf4(sf, tid, k64_blocks, row, rows, s_stride, packed_sfs);
    }
    return;
  }

  uint4 cached[kBlocksPerThread][2];
  float row_max = 0.0f;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
      const int col = b * 16;
      float v[16], a[8], c[8];
      if (input == Input::plain) {
        const uint4 r0 = l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col, pf);
        const uint4 r1 = l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col + 8, pf);
        cached[p][0] = r0;
        cached[p][1] = r1;
        unpack_bf16(r0, a);
        unpack_bf16(r1, c);
      } else {
        read_input8(input, x, row, col, cols, a);
        read_input8(input, x, row, col + 8, cols, c);
        uint4 r0, r1;
        pack_bf16_8(a, r0);
        pack_bf16_8(c, r1);
        cached[p][0] = r0;
        cached[p][1] = r1;
        if constexpr (kWriteSwiglu) {
          l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col),
                             *reinterpret_cast<const float4*>(&r0));
          l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col + 8),
                             *reinterpret_cast<const float4*>(&r1));
        }
      }
      apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
      row_max = block16_amax(v, row_max);
    }
  }
  const float s2 = global_scale_from_amax(block_reduce<kThreads>(row_max, smem, MaxOp{}));
  kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[row] = s2;

#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < b_loop) {
      std::uint8_t sf = 0u;
      if (b < blocks_per_row) {
        const int col = b * 16;
        float v[16], a[8], c[8];
        unpack_bf16(cached[p][0], a);
        unpack_bf16(cached[p][1], c);
        apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
        sf = quantize_block16<true>(v, s2, row_codes + b * 8);
      }
      store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
    }
  }
}

template <bool kHadamard16, bool kIsSwiglu, bool kWriteSwiglu>
__global__ void __launch_bounds__(k_quant_threads, 1)
    quantize_activations_slow_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ smooth_scale,
                                     __nv_bfloat16* __restrict__ swiglu_out, std::uint8_t* __restrict__ codes,
                                     std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2, int rows,
                                     int cols, int s_stride) {
  constexpr Input kInput = kIsSwiglu ? Input::swiglu : Input::plain;
  __shared__ float smem[k_quant_warps];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    load_block16<kHadamard16, kWriteSwiglu>(kInput, x, smooth_scale, swiglu_out, row, b * 16, cols, v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(block_reduce<k_quant_threads>(row_max, smem, MaxOp{}));
  if (tid == 0) row_scale_2[row] = s2;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
      load_block16<kHadamard16, false>(kInput, x, smooth_scale, nullptr, row, b * 16, cols, v);
      sf = quantize_block16<true>(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
  const std::int32_t* row_mod;
};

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

template <bool HasResidual>
__device__ __forceinline__ void load_x_residual_8(const NormRow& nr, int col, float (&hv)[8]) {
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  uint4 raw = l2::ld_stream_256b<l2::Evict::first>(nr.x + col, pf);
  unpack_bf16(raw, hv);
  if constexpr (HasResidual) {
    float yv[8], gv[8];
    unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(nr.y + col, pf), yv);
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(nr.gate + col));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(nr.gate + col + 4));
    gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
    gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
#pragma unroll
    for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
    pack_bf16_8(hv, raw);
    l2::store_f32x4_cs(reinterpret_cast<float*>(nr.x + col), *reinterpret_cast<const float4*>(&raw));
    unpack_bf16(raw, hv);
  }
}

template <bool HasResidual>
__device__ __forceinline__ float load_x_residual_16(const NormRow& nr, int col, float (&v)[16]) {
  float sum_sq = 0.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float hv[8];
    load_x_residual_8<HasResidual>(nr, col + h * 8, hv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[h * 8 + k] = hv[k];
      sum_sq = fmaf(hv[k], hv[k], sum_sq);
    }
  }
  return sum_sq;
}

template <bool kHadamard16, bool kLoadX = false, bool kWriteNormOut = false>
__device__ __forceinline__ void norm_block16(const NormArgs& a, const NormRow& nr, const __nv_bfloat16* smooth_scale,
                                             __nv_bfloat16* norm_out_row, int col, float inv_rms, float (&v)[16]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c = col + h * 8;
    float hv[8], wv[8], sh[8], sc[8];
    if constexpr (kLoadX) {
      unpack_bf16(*reinterpret_cast<const uint4*>(nr.x + c), hv);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = v[h * 8 + k];
    }
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(a.weight + c)), wv);
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(nr.shift + c));
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(nr.shift + c + 4));
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(nr.scale + c));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(nr.scale + c + 4));
    sh[0] = sh0.x; sh[1] = sh0.y; sh[2] = sh0.z; sh[3] = sh0.w;
    sh[4] = sh1.x; sh[5] = sh1.y; sh[6] = sh1.z; sh[7] = sh1.w;
    sc[0] = sc0.x; sc[1] = sc0.y; sc[2] = sc0.z; sc[3] = sc0.w;
    sc[4] = sc1.x; sc[5] = sc1.y; sc[6] = sc1.z; sc[7] = sc1.w;
#pragma unroll
    for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
    uint4 rounded;
    pack_bf16_8(hv, rounded);
    if constexpr (kWriteNormOut)
      l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out_row + c), *reinterpret_cast<const float4*>(&rounded));
    unpack_bf16(rounded, hv);
    if (smooth_scale) {
      float sv[8];
      unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + c)), sv);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] /= sv[k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
  }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool HasResidual, bool kHadamard16, int kThreads, int kBlocksPerThread, bool kWriteNormOut>
__global__ void __launch_bounds__(kThreads)
    quantize_norm_fast_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                              __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                              std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                              float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem[kThreads / 32];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  if constexpr (kBlocksPerThread == 1) {
    float v[16];
    float sum_sq = (tid < blocks_per_row) ? load_x_residual_16<HasResidual>(nr, tid * 16, v) : 0.0f;
    const float inv_rms = rsqrtf(block_reduce<kThreads>(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      norm_block16<kHadamard16, false, kWriteNormOut>(a, nr, smooth_scale, norm_row, tid * 16, inv_rms, v);
      row_max = block16_amax(v);
    }
    const float s2 = global_scale_from_amax(block_reduce<kThreads>(row_max, smem, MaxOp{}));
    kernels::pdl_launch_dependents();
    if (tid == 0) row_scale_2[index] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16<true>(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
      store_packed_sf4(sf, tid, k64_blocks, index, rows, s_stride, packed_sfs);
    }
    return;
  }

  uint4 cached[kBlocksPerThread][2];
  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = b * 16 + h * 8;
        uint4 raw = l2::ld_stream_256b<l2::Evict::first>(nr.x + col, pf);
        float hv[8];
        unpack_bf16(raw, hv);
        if constexpr (HasResidual) {
          float yv[8], gv[8];
          unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(nr.y + col, pf), yv);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(nr.gate + col));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(nr.gate + col + 4));
          gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
          gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
          pack_bf16_8(hv, raw);
          l2::store_f32x4_cs(reinterpret_cast<float*>(nr.x + col), *reinterpret_cast<const float4*>(&raw));
          unpack_bf16(raw, hv);
        }
        cached[p][h] = raw;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum_sq = fmaf(hv[k], hv[k], sum_sq);
      }
    }
  }
  const float inv_rms = rsqrtf(block_reduce<kThreads>(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
      float v[16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = b * 16 + h * 8;
        float hv[8], wv[8], sh[8], sc[8];
        unpack_bf16(cached[p][h], hv);
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(a.weight + c)), wv);
        const float4 sh0 = __ldg(reinterpret_cast<const float4*>(nr.shift + c));
        const float4 sh1 = __ldg(reinterpret_cast<const float4*>(nr.shift + c + 4));
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(nr.scale + c));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(nr.scale + c + 4));
        sh[0] = sh0.x; sh[1] = sh0.y; sh[2] = sh0.z; sh[3] = sh0.w;
        sh[4] = sh1.x; sh[5] = sh1.y; sh[6] = sh1.z; sh[7] = sh1.w;
        sc[0] = sc0.x; sc[1] = sc0.y; sc[2] = sc0.z; sc[3] = sc0.w;
        sc[4] = sc1.x; sc[5] = sc1.y; sc[6] = sc1.z; sc[7] = sc1.w;
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
        uint4 rounded;
        pack_bf16_8(hv, rounded);
        if constexpr (kWriteNormOut)
          l2::store_f32x4_cs(reinterpret_cast<float*>(norm_row + c), *reinterpret_cast<const float4*>(&rounded));
        cached[p][h] = rounded;
        unpack_bf16(rounded, hv);
        if (smooth_scale) {
          float sv[8];
          unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + c)), sv);
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] /= sv[k];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
      }
      if constexpr (kHadamard16) hadamard16(v);
      row_max = block16_amax(v, row_max);
    }
  }
  const float s2 = global_scale_from_amax(block_reduce<kThreads>(row_max, smem, MaxOp{}));
  kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[index] = s2;

#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < b_loop) {
      std::uint8_t sf = 0u;
      if (b < blocks_per_row) {
        float v[16];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float hv[8];
          unpack_bf16(cached[p][h], hv);
          if (smooth_scale) {
            float sv[8];
            unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + b * 16 + h * 8)), sv);
#pragma unroll
            for (int k = 0; k < 8; ++k) hv[k] /= sv[k];
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
        }
        if constexpr (kHadamard16) hadamard16(v);
        sf = quantize_block16<true>(v, s2, row_codes + b * 8);
      }
      store_packed_sf4(sf, b, k64_blocks, index, rows, s_stride, packed_sfs);
    }
  }
}

template <bool kHadamard16, bool HasNorm, bool HasResidual, bool EmitNorm>
__global__ void __launch_bounds__(256, 1)
    fused_nvfp4_lora_down_r32_smem_kernel(__nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ smooth_scale,
                                          const __nv_bfloat16* __restrict__ l_down,
                                          std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                                          float* __restrict__ row_scale_2, __nv_bfloat16* __restrict__ t_out,
                                          NormArgs norm_a, int begin, int rows, int cols, int s_stride,
                                          __nv_bfloat16* __restrict__ norm_out) {
  using namespace int4::detail;
  constexpr int kRows = 8, kR = 32, kBKQ = 256;
  const int bm = int(blockIdx.x) * kRows;
  if (bm >= rows) return;

  const int tid = int(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int wk = wid >> 2, wn = wid & 3;
  const int num_g = cols / kBKQ;

  extern __shared__ std::uint8_t smem_raw[];
  auto* sRow = reinterpret_cast<uint4*>(smem_raw);
  auto* sX = reinterpret_cast<__nv_bfloat16*>(sRow + kRows * num_g * 32);
  auto* sL = sX + 4 * kRows * 64;

  const int lrow = bm + wid;
  const bool valid = lrow < rows;
  const int grow = HasNorm ? (begin + (valid ? lrow : 0)) : (valid ? lrow : 0);
  const std::size_t roff = std::size_t(grow) * cols;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  std::size_t mod_off = 0;
  float inv_rms = 0.f;
  if constexpr (HasNorm) {
    int mod = 0;
    if (valid && lane == 0) mod = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, grow);
    mod = __shfl_sync(k_all_lanes, mod, 0);
    mod_off = std::size_t(mod) * norm_a.stride;
    float sum = 0.f;
    for (int g = 0; g < num_g; ++g) {
      const int col = g * kBKQ + lane * 8;
      uint4 raw = valid ? l2::ld_stream_256b<l2::Evict::first>(x + roff + col, pf) : make_uint4(0, 0, 0, 0);
      if (valid) {
        float vf[8];
        unpack_bf16(raw, vf);
        if constexpr (HasResidual) {
          float yv[8];
          unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(norm_a.y + roff + col, pf), yv);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm_a.gate + mod_off + col));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm_a.gate + mod_off + col + 4));
          vf[0] = fmaf(yv[0], g0.x, vf[0]); vf[1] = fmaf(yv[1], g0.y, vf[1]);
          vf[2] = fmaf(yv[2], g0.z, vf[2]); vf[3] = fmaf(yv[3], g0.w, vf[3]);
          vf[4] = fmaf(yv[4], g1.x, vf[4]); vf[5] = fmaf(yv[5], g1.y, vf[5]);
          vf[6] = fmaf(yv[6], g1.z, vf[6]); vf[7] = fmaf(yv[7], g1.w, vf[7]);
          pack_bf16_8(vf, raw);
          l2::store_f32x4_cs(reinterpret_cast<float*>(x + roff + col), *reinterpret_cast<const float4*>(&raw));
          unpack_bf16(raw, vf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum = fmaf(vf[j], vf[j], sum);
      }
      sRow[(wid * num_g + g) * 32 + lane] = raw;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(k_all_lanes, sum, mask);
    inv_rms = valid ? rsqrtf(sum / float(cols) + norm_a.eps) : 0.f;
  }

  float row_max = 0.f;
  for (int g = 0; g < num_g; ++g) {
    const int col = g * kBKQ + lane * 8;
    uint4 raw = make_uint4(0, 0, 0, 0);
    if constexpr (HasNorm) {
      raw = sRow[(wid * num_g + g) * 32 + lane];
      if (valid) {
        float vf[8], wv[8];
        unpack_bf16(raw, vf);
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(norm_a.weight + col)), wv);
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(norm_a.scale + mod_off + col));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(norm_a.scale + mod_off + col + 4));
        const float4 sh0 = __ldg(reinterpret_cast<const float4*>(norm_a.shift + mod_off + col));
        const float4 sh1 = __ldg(reinterpret_cast<const float4*>(norm_a.shift + mod_off + col + 4));
        vf[0] = fmaf(vf[0] * inv_rms * wv[0], 1.f + sc0.x, sh0.x);
        vf[1] = fmaf(vf[1] * inv_rms * wv[1], 1.f + sc0.y, sh0.y);
        vf[2] = fmaf(vf[2] * inv_rms * wv[2], 1.f + sc0.z, sh0.z);
        vf[3] = fmaf(vf[3] * inv_rms * wv[3], 1.f + sc0.w, sh0.w);
        vf[4] = fmaf(vf[4] * inv_rms * wv[4], 1.f + sc1.x, sh1.x);
        vf[5] = fmaf(vf[5] * inv_rms * wv[5], 1.f + sc1.y, sh1.y);
        vf[6] = fmaf(vf[6] * inv_rms * wv[6], 1.f + sc1.z, sh1.z);
        vf[7] = fmaf(vf[7] * inv_rms * wv[7], 1.f + sc1.w, sh1.w);
        pack_bf16_8(vf, raw);
        if constexpr (EmitNorm)
          l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(lrow) * cols + col),
                             *reinterpret_cast<const float4*>(&raw));
      }
      sRow[(wid * num_g + g) * 32 + lane] = raw;
    } else {
      raw = valid ? l2::ld_stream_256b<l2::Evict::first>(x + roff + col, pf) : make_uint4(0, 0, 0, 0);
      sRow[(wid * num_g + g) * 32 + lane] = raw;
    }
    if constexpr (!kHadamard16) {
      if (valid) {
        float vf[8];
        unpack_bf16(raw, vf);
        if (smooth_scale) {
          float sm[8];
          unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col)), sm);
#pragma unroll
          for (int j = 0; j < 8; ++j) vf[j] /= sm[j];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) row_max = fmaxf(row_max, fabsf(vf[j]));
      }
    } else {
      if (valid && lane < 16) {
        const int bc = g * kBKQ + lane * 16;
        float a0[8], a1[8], v[16];
        unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2], a0);
        unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2 + 1], a1);
        apply_smooth_hadamard16<true>(a0, a1, smooth_scale, bc, v);
        row_max = block16_amax(v, row_max);
      }
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(k_all_lanes, row_max, mask));
  const float s2 = global_scale_from_amax(row_max);
  if (valid && lane == 0) row_scale_2[lrow] = s2;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  const int a_r = lane & 7, a_c = (lane >> 4) << 3;
  const int b_r = wn * 8 + (lane & 7), b_c = ((lane >> 3) & 1) << 3;
  const int h_x = lane >> 3, c_x = (lane & 7) << 3;
  const int l_r = tid >> 3, l_c = (tid & 7) << 3;
  std::uint8_t* row_codes = valid ? (codes + std::size_t(lrow) * (cols >> 1)) : nullptr;

  for (int g = 0; g < num_g; ++g) {
    const int k0 = g * kBKQ;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      l2::cp_async16<l2::Evict::last>(&sL[q * kR * 64 + swz_bf16_64(l_r, l_c)],
                                      l_down + std::size_t(l_r) * cols + k0 + q * 64 + l_c, pl);
    cp_async_commit();

    const uint4 raw_x = sRow[(wid * num_g + g) * 32 + lane];
    *reinterpret_cast<uint4*>(&sX[h_x * kRows * 64 + swz_bf16_64(wid, c_x)]) = raw_x;

    std::uint8_t sf = 0u;
    if (valid && lane < 16) {
      const int b = g * 16 + lane;
      float a0[8], a1[8], v[16];
      unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2], a0);
      unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2 + 1], a1);
      apply_smooth_hadamard16<kHadamard16>(a0, a1, smooth_scale, b * 16, v);
      sf = quantize_block16<true>(v, s2, row_codes + b * 8);
    }
    const int base4 = lane & ~3;
    const auto s0 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 0));
    const auto s1 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 1));
    const auto s2b = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 2));
    const auto s3 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 3));
    if (valid && lane < 16 && (lane & 3) == 0) {
      const int k64 = g * 4 + (lane >> 2);
      packed_sfs[std::size_t(k64) * s_stride + lrow] = pack_sf4(s0, s1, s2b, s3);
      if (lrow == rows - 1) {
        for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0u;
      }
    }

    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3, b0, b1;
      ldmatrix_x2(b0, b1, &sL[wk * kR * 64 + swz_bf16_64(b_r, ks * 16 + b_c)]);
      ldmatrix_x4(a0, a1, a2, a3, &sX[wk * kRows * 64 + swz_bf16_64(a_r, ks * 16 + a_c)]);
      mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q)
      l2::cp_async16<l2::Evict::last>(&sL[q * kR * 64 + swz_bf16_64(l_r, l_c)],
                                      l_down + std::size_t(l_r) * cols + k0 + (2 + q) * 64 + l_c, pl);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3, b0, b1;
      ldmatrix_x2(b0, b1, &sL[wk * kR * 64 + swz_bf16_64(b_r, ks * 16 + b_c)]);
      ldmatrix_x4(a0, a1, a2, a3, &sX[(2 + wk) * kRows * 64 + swz_bf16_64(a_r, ks * 16 + a_c)]);
      mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  kernels::pdl_launch_dependents();

  float* sRed = reinterpret_cast<float*>(sX);
  const int gid = lane >> 2, t4 = lane & 3;
  const int c0 = wn * 8 + t4 * 2;
  if (wk == 1) {
    sRed[gid * kR + c0] = acc0;
    sRed[gid * kR + c0 + 1] = acc1;
  }
  __syncthreads();
  if (wk == 0) {
    const int r0 = bm + gid;
    if (r0 < rows)
      *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0) * kR + c0) =
          __floats2bfloat162_rn(acc0 + sRed[gid * kR + c0], acc1 + sRed[gid * kR + c0 + 1]);
  }
}

template <bool HasResidual, bool kHadamard16, bool kWriteNormOut>
__global__ void __launch_bounds__(k_fast_threads, 1)
    quantize_norm_slow_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                              __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                              std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                              float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem[k_fast_warps];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * (cols >> 1);

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_fast_threads) {
    float v[16];
    sum_sq += load_x_residual_16<HasResidual>(nr, b * 16, v);
  }
  const float inv_rms = rsqrtf(block_reduce<k_fast_threads>(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_fast_threads) {
    float v[16];
    norm_block16<kHadamard16, true, kWriteNormOut>(a, nr, smooth_scale, norm_row, b * 16, inv_rms, v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(block_reduce<k_fast_threads>(row_max, smem, MaxOp{}));
  if (tid == 0) row_scale_2[index] = s2;

  for (int b = tid; b < b_loop; b += k_fast_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
      norm_block16<kHadamard16, true, false>(a, nr, smooth_scale, nullptr, b * 16, inv_rms, v);
      sf = quantize_block16<true>(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, index, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16, bool kWriteSwiglu>
__global__ void __launch_bounds__(k_fast_threads, 1)
    quantize_mxfp8_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ smooth_scale, __nv_bfloat16* __restrict__ swiglu_out,
                          std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ packed_sfs, int rows, int cols,
                          int s_stride) {
  const int row = blockIdx.x, blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * cols;

  for (int b = threadIdx.x; b < b_loop; b += k_fast_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      float v0[16], v1[16];
      load_block16<kHadamard16, kWriteSwiglu>(input, x, smooth_scale, swiglu_out, row, b * 32, cols, v0);
      load_block16<kHadamard16, kWriteSwiglu>(input, x, smooth_scale, swiglu_out, row, b * 32 + 16, cols, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, row, rows, s_stride, packed_sfs);
  }
}

template <bool HasResidual, bool kHadamard16, bool kWriteNormOut>
__global__ void __launch_bounds__(k_fast_threads, 1)
    quantize_norm_mxfp8_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ smooth_scale, __nv_bfloat16* __restrict__ norm_out,
                               int begin, int rows, std::uint8_t* __restrict__ codes,
                               std::uint16_t* __restrict__ packed_sfs, int cols, int s_stride) {
  __shared__ float smem[k_fast_warps];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * cols;

  if (blocks32 <= k_fast_threads) {
    float v0[16], v1[16], sum_sq = 0.0f;
    if (tid < blocks32) {
      sum_sq = load_x_residual_16<HasResidual>(nr, tid * 32, v0) +
               load_x_residual_16<HasResidual>(nr, tid * 32 + 16, v1);
    }
    const float inv_rms = rsqrtf(block_reduce<k_fast_threads>(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);
    if (tid < b_loop) {
      std::uint8_t sf = 127u;
      if (tid < blocks32) {
        norm_block16<kHadamard16, false, kWriteNormOut>(a, nr, smooth_scale, norm_row, tid * 32, inv_rms, v0);
        norm_block16<kHadamard16, false, kWriteNormOut>(a, nr, smooth_scale, norm_row, tid * 32 + 16, inv_rms, v1);
        sf = quantize_block32_mxfp8(v0, v1, row_codes + tid * 32);
      }
      store_packed_sf2_u16(sf, tid, k64_blocks2, index, rows, s_stride, packed_sfs);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks32; b += k_fast_threads) {
    float v[16];
    sum_sq += load_x_residual_16<HasResidual>(nr, b * 32, v) + load_x_residual_16<HasResidual>(nr, b * 32 + 16, v);
  }
  const float inv_rms = rsqrtf(block_reduce<k_fast_threads>(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);

  for (int b = tid; b < b_loop; b += k_fast_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      float v0[16], v1[16];
      norm_block16<kHadamard16, true, kWriteNormOut>(a, nr, smooth_scale, norm_row, b * 32, inv_rms, v0);
      norm_block16<kHadamard16, true, kWriteNormOut>(a, nr, smooth_scale, norm_row, b * 32 + 16, inv_rms, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, index, rows, s_stride, packed_sfs);
  }
}

__global__ void __launch_bounds__(k_quant_threads)
    fold_smooth_lora_down_nvfp4_kernel(const __nv_bfloat16* __restrict__ lora_down_raw,
                                       const __nv_bfloat16* __restrict__ smooth_scale,
                                       __nv_bfloat16* __restrict__ lora_down_eff, int rank, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  const std::size_t total = std::size_t(rank) * cols;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % std::size_t(cols));
  const float v = __bfloat162float(lora_down_raw[idx]) / __bfloat162float(smooth_scale[col]);
  lora_down_eff[idx] = __float2bfloat16_rn(v);
}

template <bool kHadamard16, bool kSmoothed>
__global__ void __launch_bounds__(k_quant_threads)
    weight_amax_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32, int rows, int cols,
                       unsigned* __restrict__ amax_bits) {
  __shared__ float smem[k_quant_warps];
  const int blocks_per_row = cols / k_block_elems;
  const std::size_t total_blocks = std::size_t(rows) * blocks_per_row;
  const std::size_t stride = std::size_t(gridDim.x) * k_quant_threads;
  float local_max = 0.0f;
  for (std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x; idx < total_blocks; idx += stride) {
    const float* sm = kSmoothed ? (sm_f32 + static_cast<int>(idx % std::size_t(blocks_per_row)) * k_block_elems) : nullptr;
    float v[16];
    load_f32_16<kSmoothed>(w + idx * k_block_elems, sm, v);
    if constexpr (kHadamard16) hadamard16(v);
    local_max = block16_amax(v, local_max);
  }
  const float blk_max = block_reduce(local_max, smem, MaxOp{});
  if (threadIdx.x == 0 && blk_max > 0.0f) atomicMax(amax_bits, __float_as_uint(blk_max));
}

__device__ __forceinline__ uint4 philox4x32_7(std::uint32_t c0, std::uint32_t c1, std::uint32_t k0, std::uint32_t k1) {
  std::uint32_t c2 = 0u, c3 = 0u;
  constexpr std::uint32_t kM0 = 0xD2511F53u, kM1 = 0xCD9E8D57u;
  constexpr std::uint32_t kW0 = 0x9E3779B9u, kW1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 7; ++r) {
    const std::uint64_t p0 = std::uint64_t(kM0) * c0;
    const std::uint64_t p1 = std::uint64_t(kM1) * c2;
    c0 = static_cast<std::uint32_t>(p1 >> 32) ^ c1 ^ k0;
    c1 = static_cast<std::uint32_t>(p1);
    c2 = static_cast<std::uint32_t>(p0 >> 32) ^ c3 ^ k1;
    c3 = static_cast<std::uint32_t>(p0);
    k0 += kW0;
    k1 += kW1;
  }
  return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float u32_to_unit_open(std::uint32_t r) {
  return fmaxf((float(r >> 8) + 0.5f) * 0x1.0p-24f, 1e-7f);
}

__global__ void __launch_bounds__(k_quant_threads)
    fill_gaussian_philox_kernel(float* __restrict__ out, std::size_t count, std::uint32_t k0, std::uint32_t k1) {
  const std::size_t q = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  const std::size_t i0 = q * 4;
  if (i0 >= count) return;
  const uint4 r = philox4x32_7(static_cast<std::uint32_t>(q), static_cast<std::uint32_t>(q >> 32), k0, k1);
  const float u1 = u32_to_unit_open(r.x), u2 = u32_to_unit_open(r.y);
  const float u3 = u32_to_unit_open(r.z), u4 = u32_to_unit_open(r.w);
  const float rad0 = sqrtf(-2.0f * logf(u1)), ang0 = 6.283185307179586f * u2;
  const float rad1 = sqrtf(-2.0f * logf(u3)), ang1 = 6.283185307179586f * u4;
  out[i0] = rad0 * cosf(ang0);
  if (i0 + 1 < count) out[i0 + 1] = rad0 * sinf(ang0);
  if (i0 + 2 < count) out[i0 + 2] = rad1 * cosf(ang1);
  if (i0 + 3 < count) out[i0 + 3] = rad1 * sinf(ang1);
}

__global__ void __launch_bounds__(k_quant_threads)
    compute_inv_gmeans_kernel(const __nv_bfloat16* __restrict__ x_rms, const float* __restrict__ w_rms, int cols,
                              float* __restrict__ inv_gmeans) {
  __shared__ double dsmem[k_quant_warps];
  double sum_lx = 0.0, sum_lw = 0.0;
  for (int c = threadIdx.x; c < cols; c += k_quant_threads) {
    sum_lx += log(double(fmaxf(__bfloat162float(x_rms[c]), 1e-5f)));
    sum_lw += log(double(fmaxf(w_rms[c], 1e-5f)));
  }
  const double lx = block_reduce(sum_lx, dsmem, SumOp{});
  const double lw = block_reduce(sum_lw, dsmem, SumOp{});
  if (threadIdx.x == 0) {
    inv_gmeans[0] = float(exp(-lx / double(cols)));
    inv_gmeans[1] = float(exp(-lw / double(cols)));
  }
}

__global__ void __launch_bounds__(k_quant_threads)
    build_smooth_cand_kernel(const __nv_bfloat16* __restrict__ x_rms, const float* __restrict__ w_rms,
                             const float* __restrict__ inv_gmeans, float alpha, float beta,
                             __nv_bfloat16* __restrict__ sm_bf16, float* __restrict__ sm_f32, float* __restrict__ a_eff,
                             int cols) {
  const int col = blockIdx.x * k_quant_threads + threadIdx.x;
  if (col >= cols) return;
  const float xr = fmaxf(__bfloat162float(x_rms[col]), 1e-5f);
  const float wr = fmaxf(w_rms[col], 1e-5f);
  const float raw =
      (alpha <= 0.0f && beta <= 0.0f)
          ? 1.0f
          : fminf(fmaxf(powf(xr * inv_gmeans[0], alpha) / powf(wr * inv_gmeans[1], beta), k_smooth_min), k_smooth_max);
  const __nv_bfloat16 b = __float2bfloat16_rn(raw);
  const float sm = __bfloat162float(b);
  if (sm_bf16) sm_bf16[col] = b;
  sm_f32[col] = sm;
  a_eff[col] = xr / sm;
}

__global__ void __launch_bounds__(k_quant_threads)
    compute_hweight_kernel(const float* __restrict__ a_eff, float* __restrict__ h_wt, int cols, float lambda) {
  __shared__ double dsmem[k_quant_warps];
  double sum_h = 0.0;
  for (int c = threadIdx.x; c < cols; c += k_quant_threads) {
    const double a = double(a_eff[c]);
    sum_h += a * a;
  }
  const double mean_h = block_reduce(sum_h, dsmem, SumOp{}) / double(cols);
  const double floor_h = fmax(double(lambda) * mean_h, 1e-10);
  for (int c = threadIdx.x; c < cols; c += k_quant_threads) {
    const double a = double(a_eff[c]);
    h_wt[c] = static_cast<float>(sqrt(a * a + floor_h));
  }
}

__global__ void __launch_bounds__(k_quant_threads)
    apply_smooth_copy_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32, float* __restrict__ dst,
                             int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % std::size_t(cols));
  dst[idx] = w[idx] * sm_f32[col];
}

__global__ void __launch_bounds__(k_quant_threads)
    reduce_f64_kernel(const double* __restrict__ src, int count, double scale, double* __restrict__ dst) {
  __shared__ double dsmem[k_quant_warps];
  double acc = 0.0;
  for (int i = threadIdx.x; i < count; i += k_quant_threads) acc += src[i];
  const double total = block_reduce(acc, dsmem, SumOp{});
  if (threadIdx.x == 0) *dst = total * scale;
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads, 1)
    eval_act_mse_kernel(const float* __restrict__ a_eff, const float* __restrict__ w_rms,
                        const float* __restrict__ sm_f32, int rows_n, int cols, double* __restrict__ row_err) {
  __shared__ float smem[k_quant_warps];
  __shared__ double dsmem[k_quant_warps];
  const int r = blockIdx.x, tid = threadIdx.x, blocks_per_row = cols / k_block_elems;
  // Pad to warp width (32) so __shfl_xor_sync(k_all_lanes, ...) never diverges on partial warps.
  const int b_loop = (blocks_per_row + 31) & ~31;

  auto gen_block = [&](int b, float (&x0)[16]) {
    const int col = b * k_block_elems;
    const std::uint32_t k0 = static_cast<std::uint32_t>(r) * 0x9E3779B9u + 0x13579BDFu;
    const std::uint32_t k1 = static_cast<std::uint32_t>(blocks_per_row) ^ 0xA5A55A5Au;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
      const std::uint32_t c0 = static_cast<std::uint32_t>(b * 8 + (j >> 1));
      const uint4 p0 = philox4x32_7(c0, 0u, k0, k1);
      const uint4 p1 = philox4x32_7(c0, 1u, k0, k1);
      const float rad = sqrtf(-2.0f * logf(u32_to_unit_open(p0.x)));
      const float ang = 6.283185307179586f * u32_to_unit_open(p0.y);
      const float g0 = fmaxf(-logf(u32_to_unit_open(p0.z)) - logf(u32_to_unit_open(p0.w)), 1e-3f);
      const float g1 = fmaxf(-logf(u32_to_unit_open(p1.x)) - logf(u32_to_unit_open(p1.y)), 1e-3f);
      x0[j] = rad * cosf(ang) * rsqrtf(g0) * a_eff[col + j];
      x0[j + 1] = rad * sinf(ang) * rsqrtf(g1) * a_eff[col + j + 1];
    }
  };

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    gen_block(b, v);
    if constexpr (kHadamard16) hadamard16(v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(block_reduce(row_max, smem, MaxOp{}));

  double local_err = 0.0;
  for (int b = tid; b < b_loop; b += k_quant_threads) {
    const bool valid = (b < blocks_per_row);
    float orig[16], v[16], q4[16], q8[16];
    float b16_max = 0.0f;
    if (valid) {
      gen_block(b, orig);
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = orig[j];
      if constexpr (kHadamard16) hadamard16(v);
      b16_max = block16_amax(v);
    }
    const float b32_max = fmaxf(b16_max, __shfl_xor_sync(k_all_lanes, b16_max, 1));
    if (!valid) continue;

    const std::uint8_t sf4 = choose_sf_4over6(v, b16_max, s2);
    const float eff4 = decode_ue4m3(sf4) * s2;
    const float inv4 = eff4 > 0.0f ? (1.0f / eff4) : 0.0f;

    float eff8 = 0.0f, inv8 = 0.0f;
    if (b32_max > 0.0f) {
      const std::uint8_t sf8 = encode_ue8m0_ceil(fmaxf(b32_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
      eff8 = decode_ue8m0(sf8);
      inv8 = decode_ue8m0(static_cast<std::uint8_t>(254u - sf8));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      q4[j] = decode_e2m1(encode_e2m1(v[j] * inv4)) * eff4;
      q8[j] = decode_e4m3(encode_e4m3(v[j] * inv8)) * eff8;
    }
    if constexpr (kHadamard16) {
      hadamard16(q4);
      hadamard16(q8);
    }
    const int col = b * k_block_elems;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const double d4 = double(q4[j] - orig[j]);
      const double d8 = double(q8[j] - orig[j]);
      const double ws = double(w_rms[col + j]) * double(sm_f32[col + j]);
      local_err += double(rows_n) * ws * ws * (0.75 * d4 * d4 + 0.25 * d8 * d8);
    }
  }
  const double out = block_reduce(local_err, dsmem, SumOp{});
  if (tid == 0) row_err[r] = out;
}

template <bool kHadamard16, bool kSmoothed>
__device__ __forceinline__ std::uint8_t load_calibrated_block16(const float* row_src, const float* sm_f32,
                                                                const float* a_eff, int col, float s2, float (&orig)[16],
                                                                float (&v)[16], float (&a_sq)[16]) {
  load_f32_16<kSmoothed>(row_src + col, sm_f32 ? (sm_f32 + col) : nullptr, orig);
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = orig[j];
  const auto* a4 = reinterpret_cast<const float4*>(a_eff + col);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 a = a4[i];
    a_sq[4 * i] = a.x * a.x; a_sq[4 * i + 1] = a.y * a.y; a_sq[4 * i + 2] = a.z * a.z; a_sq[4 * i + 3] = a.w * a.w;
  }
  if constexpr (kHadamard16) {
    hadamard16(v);
    float mean_a = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mean_a += a_sq[j];
    mean_a *= (1.0f / 16.0f);
#pragma unroll
    for (int j = 0; j < 16; ++j) a_sq[j] = mean_a;
  }
  return choose_sf_weighted(v, a_sq, block16_amax(v), s2);
}

template <bool kHadamard16, bool kSmoothed>
__global__ void __launch_bounds__(k_quant_threads, 1)
    eval_weight_mse_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32,
                           const float* __restrict__ a_eff, const unsigned* __restrict__ amax_bits, float s2_clip,
                           int cols, double* __restrict__ row_err) {
  __shared__ double dsmem[k_quant_warps];
  const int blocks_per_row = cols / k_block_elems;
  const float* row_src = w + std::size_t(blockIdx.x) * cols;
  const float s2 = global_scale_from_amax(__uint_as_float(*amax_bits) * s2_clip);
  double local_err = 0.0;

  for (int b = threadIdx.x; b < blocks_per_row; b += k_quant_threads) {
    float orig[16], v[16], a_sq[16];
    const std::uint8_t sf =
        load_calibrated_block16<kHadamard16, kSmoothed>(row_src, sm_f32, a_eff, b * k_block_elems, s2, orig, v, a_sq);
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const double d = double(decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j]);
      local_err += double(a_sq[j]) * d * d;
    }
  }
  const double out = block_reduce(local_err, dsmem, SumOp{});
  if (threadIdx.x == 0) row_err[blockIdx.x] = out;
}

template <bool kHadamard16, bool kSmoothed>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_weight_calibrated_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32,
                                      const float* __restrict__ a_eff, float s2, std::uint8_t* __restrict__ codes,
                                      std::uint32_t* __restrict__ packed_sfs, int rows, int cols, int s_stride) {
  const int row = blockIdx.x, blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4, b_loop = (k64_blocks + 31) & ~31;
  const float* row_src = w + std::size_t(row) * cols;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);

  for (int b = threadIdx.x; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float orig[16], v[16], a_sq[16];
      sf = load_calibrated_block16<kHadamard16, kSmoothed>(row_src, sm_f32, a_eff, b * k_block_elems, s2, orig, v, a_sq);
      pack_block16_e2m1(v, sf, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_res_err_kernel(float* __restrict__ res, const float* __restrict__ a_eff, float s2,
                            std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs, int rows,
                            int cols, int s_stride) {
  const int row = blockIdx.x, blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4, b_loop = (k64_blocks + 31) & ~31;
  float* row_res = res + std::size_t(row) * cols;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);

  for (int b = threadIdx.x; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float orig[16], v[16], a_sq[16], dq[16];
      const int col = b * k_block_elems;
      sf = load_calibrated_block16<kHadamard16, false>(row_res, nullptr, a_eff, col, s2, orig, v, a_sq);
      const float eff = decode_ue4m3(sf) * s2;
      const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
      std::uint32_t w0 = 0, w1 = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint8_t c0 = encode_e2m1(v[2 * j] * inv);
        const std::uint8_t c1 = encode_e2m1(v[2 * j + 1] * inv);
        const std::uint8_t c2 = encode_e2m1(v[8 + 2 * j] * inv);
        const std::uint8_t c3 = encode_e2m1(v[8 + 2 * j + 1] * inv);
        w0 |= std::uint32_t(pack_e2m1_pair(c0, c1)) << (8 * j);
        w1 |= std::uint32_t(pack_e2m1_pair(c2, c3)) << (8 * j);
        dq[2 * j] = decode_e2m1(c0) * eff;
        dq[2 * j + 1] = decode_e2m1(c1) * eff;
        dq[8 + 2 * j] = decode_e2m1(c2) * eff;
        dq[8 + 2 * j + 1] = decode_e2m1(c3) * eff;
      }
      *reinterpret_cast<uint2*>(row_codes + b * 8) = make_uint2(w0, w1);
      if constexpr (kHadamard16) hadamard16(dq);
      auto* dst4 = reinterpret_cast<float4*>(row_res + col);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst4[i] = make_float4(orig[4 * i] - dq[4 * i], orig[4 * i + 1] - dq[4 * i + 1],
                              orig[4 * i + 2] - dq[4 * i + 2], orig[4 * i + 3] - dq[4 * i + 3]);
      }
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    add_dequant_res_kernel(float* __restrict__ res, const std::uint8_t* __restrict__ codes,
                           const std::uint32_t* __restrict__ packed_sfs, float s2, int cols, int s_stride) {
  const int row = blockIdx.x, blocks_per_row = cols / k_block_elems;
  const std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  float* row_res = res + std::size_t(row) * cols;

  for (int b = threadIdx.x; b < blocks_per_row; b += k_quant_threads) {
    const std::uint32_t sf_word = packed_sfs[std::size_t(b >> 2) * s_stride + row];
    const float eff = decode_ue4m3(static_cast<std::uint8_t>((sf_word >> (8 * (b & 3))) & 0xFFu)) * s2;
    const uint2 raw = *reinterpret_cast<const uint2*>(row_codes + b * 8);
    float dq[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto b0 = static_cast<std::uint8_t>((raw.x >> (8 * j)) & 0xFFu);
      const auto b1 = static_cast<std::uint8_t>((raw.y >> (8 * j)) & 0xFFu);
      dq[2 * j] = decode_e2m1(unpack_e2m1_lo(b0)) * eff;
      dq[2 * j + 1] = decode_e2m1(unpack_e2m1_hi(b0)) * eff;
      dq[8 + 2 * j] = decode_e2m1(unpack_e2m1_lo(b1)) * eff;
      dq[8 + 2 * j + 1] = decode_e2m1(unpack_e2m1_hi(b1)) * eff;
    }
    if constexpr (kHadamard16) hadamard16(dq);
    auto* dst4 = reinterpret_cast<float4*>(row_res + std::size_t(b) * k_block_elems);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 cur = dst4[i];
      dst4[i] = make_float4(cur.x + dq[4 * i], cur.y + dq[4 * i + 1], cur.z + dq[4 * i + 2], cur.w + dq[4 * i + 3]);
    }
  }
}

__global__ void finalize_weight_scale_kernel(float* __restrict__ scale_2) {
  *scale_2 = global_scale_from_amax(*scale_2);
}

template <bool kHadamard16, bool kSearch4Over6>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_weight_kernel(const float* __restrict__ w, std::uint8_t* __restrict__ codes,
                           std::uint32_t* __restrict__ packed_sfs, const float* __restrict__ scale_2, int rows,
                           int cols, int s_stride) {
  const int row = blockIdx.x, blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4, b_loop = (k64_blocks + 31) & ~31;
  const float s2 = *scale_2;
  const float* row_src = w + std::size_t(row) * cols;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);

  for (int b = threadIdx.x; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
      load_f32_16<false>(row_src + std::size_t(b) * k_block_elems, nullptr, v);
      if constexpr (kHadamard16) hadamard16(v);
      sf = quantize_block16<kSearch4Over6>(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    dequantize_weight_kernel(const std::uint8_t* __restrict__ codes, const std::uint32_t* __restrict__ packed_sfs,
                             const float* __restrict__ scale_2, float* __restrict__ out, int cols, int s_stride) {
  const int row = blockIdx.x, blocks_per_row = cols / k_block_elems;
  const float s2 = *scale_2;
  const std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  float* row_out = out + std::size_t(row) * cols;

  for (int b = threadIdx.x; b < blocks_per_row; b += k_quant_threads) {
    const std::uint32_t sf_word = packed_sfs[std::size_t(b >> 2) * s_stride + row];
    const float eff = decode_ue4m3(static_cast<std::uint8_t>((sf_word >> (8 * (b & 3))) & 0xFFu)) * s2;
    const uint2 raw = *reinterpret_cast<const uint2*>(row_codes + b * 8);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto b0 = static_cast<std::uint8_t>((raw.x >> (8 * j)) & 0xFFu);
      const auto b1 = static_cast<std::uint8_t>((raw.y >> (8 * j)) & 0xFFu);
      v[2 * j] = decode_e2m1(unpack_e2m1_lo(b0)) * eff;
      v[2 * j + 1] = decode_e2m1(unpack_e2m1_hi(b0)) * eff;
      v[8 + 2 * j] = decode_e2m1(unpack_e2m1_lo(b1)) * eff;
      v[8 + 2 * j + 1] = decode_e2m1(unpack_e2m1_hi(b1)) * eff;
    }
    if constexpr (kHadamard16) hadamard16(v);
    auto* dst4 = reinterpret_cast<float4*>(row_out + std::size_t(b) * k_block_elems);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst4[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
  }
}

__global__ void __launch_bounds__(256)
    transpose_u32_kernel(const std::uint32_t* __restrict__ src, std::uint32_t* __restrict__ dst, int src_rows,
                         int src_cols, int src_stride, int dst_rows, int dst_cols) {
  __shared__ std::uint32_t tile[32][33];
  const int y0 = blockIdx.y * 32, x0 = blockIdx.x * 32, tx = threadIdx.x, ty = threadIdx.y;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int y = y0 + ty + i, x = x0 + tx;
    tile[ty + i][tx] = (y < src_rows && x < src_cols) ? src[std::size_t(y) * src_stride + x] : 0u;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int x = x0 + ty + i, y = y0 + tx;
    if (x < dst_rows && y < dst_cols) dst[std::size_t(x) * dst_cols + y] = tile[tx][ty + i];
  }
}

__global__ void __launch_bounds__(k_quant_threads)
    pack_scales_byte_kernel(const std::uint8_t* __restrict__ linear, std::uint32_t* __restrict__ packed, int rows,
                            int blocks, int k64, int s_stride) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  if (idx >= std::size_t(k64) * s_stride) return;
  const int k = static_cast<int>(idx / s_stride), r = static_cast<int>(idx % s_stride);
  if (r >= rows) { packed[idx] = 0u; return; }
  const std::uint8_t* row_src = linear + std::size_t(r) * blocks;
  const int b0 = k * 4;
  packed[idx] = pack_sf4(b0 + 0 < blocks ? row_src[b0 + 0] : 0u, b0 + 1 < blocks ? row_src[b0 + 1] : 0u,
                         b0 + 2 < blocks ? row_src[b0 + 2] : 0u, b0 + 3 < blocks ? row_src[b0 + 3] : 0u);
}

__global__ void __launch_bounds__(k_quant_threads)
    unpack_scales_byte_kernel(const std::uint32_t* __restrict__ packed, std::uint8_t* __restrict__ linear, int rows,
                              int blocks, int s_stride) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  if (idx >= std::size_t(rows) * blocks) return;
  const int r = static_cast<int>(idx / blocks), b = static_cast<int>(idx % blocks);
  const std::uint32_t w = packed[std::size_t(b >> 2) * s_stride + r];
  linear[idx] = static_cast<std::uint8_t>((w >> (8 * (b & 3))) & 0xFFu);
}

void run_hsvd_f32(float* w_res, const float* d_hwt, __nv_bfloat16* up_bf16, __nv_bfloat16* dn_raw_bf16, int n, int k,
                  int rank, int q, int niter, std::uint32_t salt, float* d_up_f32, float* d_dn_f32, float* d_rnorm,
                  calib::SvdBuffers& s, cudaStream_t stream) {
  const int nk_blks = static_cast<int>(div_up(std::size_t(n) * k, std::size_t(k_quant_threads)));
  calib::scale_cols_f32_kernel<<<nk_blks, k_quant_threads, 0, stream>>>(w_res, d_hwt, n, k, false);
  const std::size_t rq_count = std::size_t(k) * q;
  const int rq_blks = static_cast<int>(div_up(div_up(rq_count, std::size_t(4)), std::size_t(k_quant_threads)));
  fill_gaussian_philox_kernel<<<rq_blks, k_quant_threads, 0, stream>>>(
      s.d_r, rq_count, static_cast<std::uint32_t>(n) * 2654435761u ^ salt, static_cast<std::uint32_t>(k) ^ 0x517CC1B7u);
  CUDA_CHECK(cudaGetLastError());

  constexpr calib::SvdOptions k_opt{.try_cholesky = false, .chol_rel_cutoff = 1e-12, .jacobi_sweeps = 20};
  calib::randomized_svd_f32(w_res, n, k, rank, q, niter, s, k_opt, d_up_f32, d_dn_f32, stream);

  const int rk_blks = static_cast<int>(div_up(std::size_t(rank) * k, std::size_t(k_quant_threads)));
  calib::scale_cols_f32_kernel<<<nk_blks, k_quant_threads, 0, stream>>>(w_res, d_hwt, n, k, true);
  calib::scale_cols_f32_kernel<<<rk_blks, k_quant_threads, 0, stream>>>(d_dn_f32, d_hwt, rank, k, true);
  calib::balance_bf16_factors<false>(d_up_f32, d_dn_f32, d_rnorm, up_bf16, dn_raw_bf16, n, k, rank, true, stream);
}

void check_sm120_device() {
  static std::array<std::atomic<int>, 32> cc_cache{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  int cc = (dev >= 0 && dev < 32) ? cc_cache[dev].load(std::memory_order_relaxed) : 0;
  if (cc == 0) {
    int major = 0, minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    cc = major * 10 + minor;
    if (dev >= 0 && dev < 32) cc_cache[dev].store(cc, std::memory_order_relaxed);
  }
  if (cc != 120 && cc != 121) {
    throw std::runtime_error("nvfp4 GEMM requires Blackwell sm_120 (RTX 5090 / RTX PRO 6000) or sm_121 (DGX Spark GB10), got sm_" +
                             std::to_string(cc));
  }
}

bool is_aligned_4(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0; }

void validate_hadamard(int hadamard, const char* fn) {
  if (hadamard != 0 && hadamard != k_block_elems)
    throw std::invalid_argument(std::string(fn) + ": hadamard must be 0 or 16, got " + std::to_string(hadamard));
}

void validate_rank(int rank, const char* fn) {
  if (rank != 0 && rank != k_default_rank)
    throw std::invalid_argument(std::string(fn) + ": rank must be 0 or 32, got " + std::to_string(rank));
}

void validate_weight(const Weight& w, const void* f32_ptr, const char* fn) {
  if (!f32_ptr || !w.codes || !w.block_scale || !w.scale || !is_aligned_16(f32_ptr) || !is_aligned_16(w.codes) ||
      !is_aligned_16(w.block_scale) || w.rows <= 0 || w.cols <= 0 || (w.cols % k_block_elems) != 0)
    throw std::invalid_argument(std::string(fn) + ": invalid weight view or alignment");
  validate_hadamard(w.hadamard, fn);
  validate_rank(w.rank, fn);
}

template <class Fn>
void dispatch_bool(bool flag, Fn&& fn) {
  if (flag) fn.template operator()<true>();
  else fn.template operator()<false>();
}

template <class Fn>
void dispatch_bool(bool a, bool b, Fn&& fn) {
  dispatch_bool(a, [&]<bool A>() { dispatch_bool(b, [&]<bool B>() { fn.template operator()<A, B>(); }); });
}

template <class Fn>
void dispatch_bool(bool a, bool b, bool c, Fn&& fn) {
  dispatch_bool(a, b, [&]<bool A, bool B>() { dispatch_bool(c, [&]<bool C>() { fn.template operator()<A, B, C>(); }); });
}

struct WeightLayout { std::size_t codes, scales, smooth, lora_up, lora_down; };
WeightLayout plan_weight(int rows, int cols, bool has_smooth, int rank) {
  return {
      round_up(std::size_t(rows) * (cols / 2), std::size_t(256)),
      round_up(std::size_t(scale_k64_count(cols)) * scale_row_stride(rows) * sizeof(std::uint32_t), std::size_t(256)),
      has_smooth ? round_up(std::size_t(cols) * sizeof(__nv_bfloat16), std::size_t(256)) : 0,
      rank > 0 ? round_up(std::size_t(rows) * rank * sizeof(__nv_bfloat16), std::size_t(256)) : 0,
      rank > 0 ? round_up(std::size_t(rank) * cols * sizeof(__nv_bfloat16), std::size_t(256)) : 0,
  };
}

struct CodedLayout { int s_stride; std::size_t codes, scales, row_s2, lora_t, swiglu; };
CodedLayout plan_coded(Input input, int rows, int cols, Path path, int rank) {
  const bool is_a8 = (path == Path::w4a8);
  const int s_stride = is_a8 ? mxfp8_scale_stride(rows) : scale_row_stride(rows);
  const std::size_t codes = round_up(std::size_t(rows) * (is_a8 ? cols : cols / 2), std::size_t(256));
  const std::size_t scales = round_up(
      std::size_t(scale_k64_count(cols)) * s_stride * (is_a8 ? sizeof(std::uint16_t) : sizeof(std::uint32_t)),
      std::size_t(256));
  const std::size_t row_s2 = is_a8 ? 0 : round_up(std::size_t(rows) * sizeof(float), std::size_t(256));
  const std::size_t lora_t = rank > 0 ? round_up(std::size_t(rows) * rank * sizeof(__nv_bfloat16), std::size_t(256)) : 0;
  const std::size_t swiglu =
      (input == Input::swiglu) ? round_up(std::size_t(rows) * cols * sizeof(__nv_bfloat16), std::size_t(256)) : 0;
  return {s_stride, codes, scales, row_s2, lora_t, swiglu};
}

Coded layout_coded(void* memory, Input input, int rows, int cols, int hadamard, Path path, int rank,
                   __nv_bfloat16** swiglu_buf_out = nullptr) {
  const bool is_a8 = (path == Path::w4a8);
  const CodedLayout l = plan_coded(input, rows, cols, path, rank);
  auto* base = static_cast<std::uint8_t*>(memory);
  Coded out{};
  out.codes = base;
  out.block_scale = base ? (base + l.codes) : nullptr;
  out.scale = (!is_a8 && base) ? reinterpret_cast<float*>(base + l.codes + l.scales) : nullptr;
  out.lora_t = (rank > 0 && base) ? reinterpret_cast<const __nv_bfloat16*>(base + l.codes + l.scales + l.row_s2) : nullptr;
  if (swiglu_buf_out) {
    *swiglu_buf_out = (input == Input::swiglu && base)
                          ? reinterpret_cast<__nv_bfloat16*>(base + l.codes + l.scales + l.row_s2 + l.lora_t)
                          : nullptr;
  }
  out.rows = rows; out.cols = cols; out.scale_stride = l.s_stride;
  out.rank = rank;
  out.group_size = is_a8 ? k_mxfp8_block : k_block_elems;
  out.hadamard = hadamard;
  return out;
}

void launch_quantize_activations_nvfp4(Input input, const __nv_bfloat16* x, const __nv_bfloat16* smooth_scale,
                                       __nv_bfloat16* swiglu_out, std::uint8_t* codes, std::uint32_t* packed_sfs,
                                       float* row_s2, int rows, int cols, int s_stride, bool h16, bool write_swiglu,
                                       cudaStream_t stream) {
  const int blocks_per_row = cols / k_block_elems;
  const bool pdl_on = device_supports_pdl();
  dispatch_bool(h16, write_swiglu, [&]<bool H16, bool WS>() {
    if (blocks_per_row <= 256) {
      CUDA_CHECK(kernels::pdl_launch(quantize_activations_fast_kernel<H16, 256, 1, WS>, dim3(rows), dim3(256), 0,
                                     stream, pdl_on, input, x, smooth_scale, swiglu_out, codes, packed_sfs, row_s2,
                                     rows, cols, s_stride));
    } else if (blocks_per_row <= 384) {
      CUDA_CHECK(kernels::pdl_launch(quantize_activations_fast_kernel<H16, 384, 1, WS>, dim3(rows), dim3(384), 0,
                                     stream, pdl_on, input, x, smooth_scale, swiglu_out, codes, packed_sfs, row_s2,
                                     rows, cols, s_stride));
    } else if (blocks_per_row <= k_fast_threads) {
      CUDA_CHECK(kernels::pdl_launch(quantize_activations_fast_kernel<H16, k_fast_threads, 1, WS>, dim3(rows),
                                     dim3(k_fast_threads), 0, stream, pdl_on, input, x, smooth_scale, swiglu_out, codes,
                                     packed_sfs, row_s2, rows, cols, s_stride));
    } else if (blocks_per_row <= 2 * k_fast_threads) {
      CUDA_CHECK(kernels::pdl_launch(quantize_activations_fast_kernel<H16, k_fast_threads, 2, WS>, dim3(rows),
                                     dim3(k_fast_threads), 0, stream, pdl_on, input, x, smooth_scale, swiglu_out, codes,
                                     packed_sfs, row_s2, rows, cols, s_stride));
    } else {
      dispatch_bool(input == Input::swiglu, [&]<bool Swiglu>() {
        quantize_activations_slow_kernel<H16, Swiglu, WS><<<rows, k_quant_threads, 0, stream>>>(
            x, smooth_scale, swiglu_out, codes, packed_sfs, row_s2, rows, cols, s_stride);
      });
    }
  });
}

void launch_quantize_norm_nvfp4(const NormArgs& args, __nv_bfloat16* x, const __nv_bfloat16* smooth_scale,
                                __nv_bfloat16* norm_out, int begin, int rows, std::uint8_t* codes,
                                std::uint32_t* packed_sfs, float* row_s2, int cols, int s_stride, bool has_res,
                                bool h16, bool write_norm, cudaStream_t stream) {
  const int blocks_per_row = cols / k_block_elems;
  const bool pdl_on = device_supports_pdl();
  dispatch_bool(has_res, h16, write_norm, [&]<bool Res, bool H16, bool WN>() {
    if (blocks_per_row <= 256) {
      CUDA_CHECK(kernels::pdl_launch(quantize_norm_fast_kernel<Res, H16, 256, 1, WN>, dim3(rows), dim3(256), 0, stream,
                                     pdl_on, args, x, smooth_scale, norm_out, begin, rows, codes, packed_sfs, row_s2,
                                     cols, s_stride));
    } else if (blocks_per_row <= 384) {
      CUDA_CHECK(kernels::pdl_launch(quantize_norm_fast_kernel<Res, H16, 384, 1, WN>, dim3(rows), dim3(384), 0, stream,
                                     pdl_on, args, x, smooth_scale, norm_out, begin, rows, codes, packed_sfs, row_s2,
                                     cols, s_stride));
    } else if (blocks_per_row <= k_fast_threads) {
      CUDA_CHECK(kernels::pdl_launch(quantize_norm_fast_kernel<Res, H16, k_fast_threads, 1, WN>, dim3(rows),
                                     dim3(k_fast_threads), 0, stream, pdl_on, args, x, smooth_scale, norm_out, begin,
                                     rows, codes, packed_sfs, row_s2, cols, s_stride));
    } else if (blocks_per_row <= 2 * k_fast_threads) {
      CUDA_CHECK(kernels::pdl_launch(quantize_norm_fast_kernel<Res, H16, k_fast_threads, 2, WN>, dim3(rows),
                                     dim3(k_fast_threads), 0, stream, pdl_on, args, x, smooth_scale, norm_out, begin,
                                     rows, codes, packed_sfs, row_s2, cols, s_stride));
    } else {
      quantize_norm_slow_kernel<Res, H16, WN><<<rows, k_fast_threads, 0, stream>>>(
          args, x, smooth_scale, norm_out, begin, rows, codes, packed_sfs, row_s2, cols, s_stride);
    }
  });
}

void dispatch_gemm(detail::EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                   cudaStream_t stream, Path path, const SwiGLUBranch* branches = nullptr, int branch_count = 0) {
  check_sm120_device();
#if defined(H3_HAVE_SM120_ARCH)
  detail::launch_gemm_120a(epilogue, x, w, y, gate, stream, path, branches, branch_count);
#else
  (void)epilogue; (void)x; (void)w; (void)y; (void)gate; (void)stream; (void)path;
  (void)branches; (void)branch_count;
  throw std::runtime_error("nvfp4 GEMM was built without sm_120/sm_121 CUDA architecture support");
#endif
}

}

std::size_t weight_bytes(int rows, int cols, bool has_smooth, int rank) {
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 weight_bytes: cols must be non-negative multiple of 16");
  validate_rank(rank, "nvfp4 weight_bytes");
  const WeightLayout l = plan_weight(rows, cols, has_smooth, rank);
  return l.codes + l.scales + 256 + l.smooth + l.lora_up + l.lora_down;
}

std::size_t weight_bytes(int rows, int cols, bool has_smooth) { return weight_bytes(rows, cols, has_smooth, 0); }

Weight place_weight(void* memory, int rows, int cols, int hadamard, bool has_smooth, int rank) {
  if (!memory || !is_aligned_16(memory) || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 place_weight: invalid pointer, alignment, or shape");
  validate_hadamard(hadamard, "nvfp4 place_weight");
  validate_rank(rank, "nvfp4 place_weight");
  auto* base = static_cast<std::uint8_t*>(memory);
  const WeightLayout l = plan_weight(rows, cols, has_smooth, rank);
  Weight w{};
  std::size_t off = 0;
  w.codes = base + off; off += l.codes;
  w.block_scale = base + off; off += l.scales;
  w.scale = reinterpret_cast<float*>(base + off); off += 256;
  if (has_smooth) { w.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(base + off); off += l.smooth; }
  if (rank > 0) {
    w.lora_up = reinterpret_cast<const __nv_bfloat16*>(base + off); off += l.lora_up;
    w.lora_down = reinterpret_cast<const __nv_bfloat16*>(base + off);
  }
  w.rows = rows; w.cols = cols; w.rank = rank; w.group_size = k_block_elems; w.hadamard = hadamard;
  return w;
}

Weight place_weight(void* memory, int rows, int cols, int hadamard, bool has_smooth) {
  return place_weight(memory, rows, cols, hadamard, has_smooth, 0);
}

std::size_t coded_bytes(Input input, int rows, int cols, Path path, int rank) {
  const bool is_a8 = (path == Path::w4a8);
  if (rows < 0 || cols < 0 || (cols % (is_a8 ? k_mxfp8_block : k_block_elems)) != 0)
    throw std::invalid_argument(is_a8 ? "nvfp4a8 coded_bytes: cols must be non-negative multiple of 32"
                                      : "nvfp4 coded_bytes: cols must be non-negative multiple of 16");
  validate_rank(rank, "nvfp4 coded_bytes");
  const CodedLayout l = plan_coded(input, rows, cols, path, rank);
  return l.codes + l.scales + l.row_s2 + l.lora_t + l.swiglu;
}

std::size_t coded_bytes(Input input, int rows, int cols, Path path) { return coded_bytes(input, rows, cols, path, 0); }

void project_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t,
                       cudaStream_t stream) {
  int4::detail::run_lora_down(x_bf16, w, rows, lora_t, stream);
}

void fold_smooth_lora_down(const __nv_bfloat16* lora_down_raw, const __nv_bfloat16* smooth_scale,
                           __nv_bfloat16* lora_down_eff, int rank, int cols, cudaStream_t stream) {
  if (rank <= 0 || cols <= 0) return;
  if (!lora_down_raw || !lora_down_eff)
    throw std::invalid_argument("nvfp4 fold_smooth_lora_down: null pointer");
  if (!smooth_scale) {
    if (lora_down_eff != lora_down_raw) {
      CUDA_CHECK(cudaMemcpyAsync(lora_down_eff, lora_down_raw, std::size_t(rank) * cols * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    return;
  }
  const int blks = static_cast<int>(div_up(std::size_t(rank) * cols, std::size_t(k_quant_threads)));
  fold_smooth_lora_down_nvfp4_kernel<<<blks, k_quant_threads, 0, stream>>>(lora_down_raw, smooth_scale, lora_down_eff,
                                                                           rank, cols);
  CUDA_CHECK(cudaGetLastError());
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
               cudaStream_t stream, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const int blk_align = is_a8 ? k_mxfp8_block : k_block_elems;
  if (rows < 0 || cols <= 0 || (cols % blk_align) != 0)
    throw std::invalid_argument("nvfp4 quantize: rows must be >= 0 and cols must be a positive multiple of block size");
  validate_hadamard(w.hadamard, "nvfp4 quantize");
  validate_rank(w.rank, "nvfp4 quantize");
  const bool has_lora = (w.rank > 0 && w.lora_down != nullptr);
  if (w.rank > 0 && !w.lora_down)
    throw std::invalid_argument("nvfp4 quantize: rank-32 weight requires non-null lora_down");
  if (rows > 0) {
    if (!x || !memory) throw std::invalid_argument("nvfp4 quantize: null input or memory pointer");
    if (!is_aligned_16(x) || !is_aligned_16(memory) || (w.smooth_scale && !is_aligned_16(w.smooth_scale)) ||
        (has_lora && !is_aligned_16(w.lora_down)))
      throw std::invalid_argument("nvfp4 quantize: x, memory, smooth_scale, and lora_down must be 16-byte aligned");
  }
  __nv_bfloat16* swiglu_buf = nullptr;
  const Coded out = layout_coded(memory, input, rows, cols, w.hadamard, path, w.rank, &swiglu_buf);
  if (rows > 0) {
    auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
    auto* bs = const_cast<std::uint8_t*>(out.block_scale);
    const bool write_swiglu = (input == Input::swiglu && has_lora);
    const bool fused_r32 = !is_a8 && input == Input::plain && has_lora && w.rank == k_default_rank &&
                           (cols % 256) == 0 && cols <= 5376;
    if (fused_r32) {
      const int num_g = cols / 256;
      const std::size_t smem_bytes =
          std::size_t(8) * num_g * 32 * sizeof(uint4) + (4 * 8 * 64 + 2 * 32 * 64) * sizeof(__nv_bfloat16);
      const bool pdl_on = device_supports_pdl();
      NormArgs dummy{};
      dispatch_bool(w.hadamard == k_block_elems, [&]<bool H16>() {
        kernels::configure_smem<fused_nvfp4_lora_down_r32_smem_kernel<H16, false, false, false>>(int(smem_bytes));
        CUDA_CHECK(kernels::pdl_launch(
            fused_nvfp4_lora_down_r32_smem_kernel<H16, false, false, false>, dim3((rows + 7) / 8), dim3(256),
            smem_bytes, stream, pdl_on, const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes,
            reinterpret_cast<std::uint32_t*>(bs), const_cast<float*>(out.scale),
            const_cast<__nv_bfloat16*>(out.lora_t), dummy, 0, rows, cols, out.scale_stride,
            static_cast<__nv_bfloat16*>(nullptr)));
      });
    } else if (is_a8) {
      dispatch_bool(w.hadamard == k_block_elems, write_swiglu, [&]<bool H16, bool WS>() {
        quantize_mxfp8_kernel<H16, WS><<<rows, k_fast_threads, 0, stream>>>(
            input, x, w.smooth_scale, swiglu_buf, codes, reinterpret_cast<std::uint16_t*>(bs), rows, cols,
            out.scale_stride);
      });
      CUDA_CHECK(cudaGetLastError());
      if (has_lora) {
        project_lora_down(input == Input::swiglu ? swiglu_buf : x, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
      }
    } else {
      launch_quantize_activations_nvfp4(input, x, w.smooth_scale, swiglu_buf, codes, reinterpret_cast<std::uint32_t*>(bs),
                                        const_cast<float*>(out.scale), rows, cols, out.scale_stride,
                                        w.hadamard == k_block_elems, write_swiglu, stream);
      CUDA_CHECK(cudaGetLastError());
      if (has_lora) {
        project_lora_down(input == Input::swiglu ? swiglu_buf : x, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
      }
    }
  }
  return out;
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream,
               int hadamard, const __nv_bfloat16* smooth_scale, Path path) {
  Weight w{};
  w.cols = cols;
  w.hadamard = hadamard;
  w.smooth_scale = smooth_scale;
  return quantize(input, x, rows, cols, w, memory, stream, path);
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* norm_out, cudaStream_t stream, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const int blk_align = is_a8 ? k_mxfp8_block : k_block_elems;
  if (rows < 0 || begin < 0 || cols <= 0 || (cols % blk_align) != 0)
    throw std::invalid_argument("nvfp4 quantize_norm: invalid shape or begin");
  validate_hadamard(w.hadamard, "nvfp4 quantize_norm");
  validate_rank(w.rank, "nvfp4 quantize_norm");
  if ((norm.stride % 8) != 0)
    throw std::invalid_argument("nvfp4 quantize_norm: norm.stride must be a multiple of 8");
  const bool has_lora = (w.rank > 0 && w.lora_down != nullptr);
  const bool fused_r32 = !is_a8 && has_lora && w.rank == k_default_rank && (cols % 256) == 0 && cols <= 5376;
  if (w.rank > 0 && (!w.lora_down || (rows > 0 && !norm_out && !fused_r32)))
    throw std::invalid_argument("nvfp4 quantize_norm: rank-32 weight requires non-null lora_down and norm_out");
  if (rows > 0) {
    if (!x || !memory || !norm.weight || !norm.shift || !norm.scale || norm.count < 0 ||
        (!norm.row_mod && norm.count > 0 && !norm.ranges))
      throw std::invalid_argument("nvfp4 quantize_norm: null pointer or invalid range count");
    for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(memory),
                          static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                          static_cast<const void*>(norm.scale)}) {
      if (!is_aligned_16(p))
        throw std::invalid_argument("nvfp4 quantize_norm: rows, memory, and tables must be 16-byte aligned");
    }
    if ((w.smooth_scale && !is_aligned_16(w.smooth_scale)) || (norm_out && !is_aligned_16(norm_out)) ||
        (has_lora && !is_aligned_16(w.lora_down)))
      throw std::invalid_argument("nvfp4 quantize_norm: smooth_scale, norm_out, and lora_down must be 16-byte aligned");
    if (norm.residual) {
      if (!norm.residual->y || !norm.residual->gate)
        throw std::invalid_argument("nvfp4 quantize_norm: null residual pointer");
      if (!is_aligned_16(norm.residual->y) || !is_aligned_16(norm.residual->gate))
        throw std::invalid_argument("nvfp4 quantize_norm: residual y and gate must be 16-byte aligned");
    }
  }
  const Coded out = layout_coded(memory, Input::plain, rows, cols, w.hadamard, path, w.rank);
  if (rows > 0) {
    NormArgs args{norm.weight, norm.eps, norm.shift, norm.scale, norm.residual ? norm.residual->gate : nullptr,
                  norm.residual ? norm.residual->y : nullptr, norm.stride, norm.count, norm.ranges, norm.row_mod};
    auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
    auto* bs = const_cast<std::uint8_t*>(out.block_scale);
    const bool write_norm = (norm_out != nullptr);
    if (fused_r32) {
      const int num_g = cols / 256;
      const std::size_t smem_bytes =
          std::size_t(8) * num_g * 32 * sizeof(uint4) + (4 * 8 * 64 + 2 * 32 * 64) * sizeof(__nv_bfloat16);
      const bool pdl_on = device_supports_pdl();
      dispatch_bool(w.hadamard == k_block_elems, norm.residual.has_value(), write_norm, [&]<bool H16, bool Res, bool WN>() {
        kernels::configure_smem<fused_nvfp4_lora_down_r32_smem_kernel<H16, true, Res, WN>>(int(smem_bytes));
        CUDA_CHECK(kernels::pdl_launch(
            fused_nvfp4_lora_down_r32_smem_kernel<H16, true, Res, WN>, dim3((rows + 7) / 8), dim3(256), smem_bytes,
            stream, pdl_on, x, w.smooth_scale, w.lora_down, codes, reinterpret_cast<std::uint32_t*>(bs),
            const_cast<float*>(out.scale), const_cast<__nv_bfloat16*>(out.lora_t), args, begin, rows, cols,
            out.scale_stride, WN ? norm_out : static_cast<__nv_bfloat16*>(nullptr)));
      });
    } else if (is_a8) {
      dispatch_bool(norm.residual.has_value(), w.hadamard == k_block_elems, write_norm, [&]<bool Res, bool H16, bool WN>() {
        quantize_norm_mxfp8_kernel<Res, H16, WN><<<rows, k_fast_threads, 0, stream>>>(
            args, x, w.smooth_scale, norm_out, begin, rows, codes, reinterpret_cast<std::uint16_t*>(bs), cols,
            out.scale_stride);
      });
      CUDA_CHECK(cudaGetLastError());
      if (has_lora) project_lora_down(norm_out, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
    } else {
      launch_quantize_norm_nvfp4(args, x, w.smooth_scale, norm_out, begin, rows, codes,
                                 reinterpret_cast<std::uint32_t*>(bs), const_cast<float*>(out.scale), cols,
                                 out.scale_stride, norm.residual.has_value(), w.hadamard == k_block_elems, write_norm,
                                 stream);
      CUDA_CHECK(cudaGetLastError());
      if (has_lora) project_lora_down(norm_out, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
    }
  }
  return out;
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream, int hadamard, const __nv_bfloat16* smooth_scale, Path path) {
  Weight w{};
  w.cols = cols;
  w.hadamard = hadamard;
  w.smooth_scale = smooth_scale;
  return quantize_norm(norm, x, begin, rows, cols, w, memory, nullptr, stream, path);
}

void quantize_weight(const float* w, const Weight& out, cudaStream_t stream, bool search_4over6) {
  validate_weight(out, w, "nvfp4 quantize_weight");
  const bool h16 = (out.hadamard == k_block_elems);
  const std::size_t total_blocks = std::size_t(out.rows) * (out.cols / k_block_elems);
  const int amax_blocks = static_cast<int>(std::min<std::size_t>(256, div_up(total_blocks, std::size_t(k_quant_threads))));
  CUDA_CHECK(cudaMemsetAsync(out.scale, 0, sizeof(float), stream));
  dispatch_bool(h16, [&]<bool H16>() {
    weight_amax_kernel<H16, false><<<amax_blocks, k_quant_threads, 0, stream>>>(
        w, nullptr, out.rows, out.cols, reinterpret_cast<unsigned*>(out.scale));
  });
  CUDA_CHECK(cudaGetLastError());
  finalize_weight_scale_kernel<<<1, 1, 0, stream>>>(out.scale);
  CUDA_CHECK(cudaGetLastError());

  auto* codes = static_cast<std::uint8_t*>(out.codes);
  auto* bs_u32 = reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(out.block_scale));
  dispatch_bool(h16, search_4over6, [&]<bool H16, bool S46>() {
    quantize_weight_kernel<H16, S46><<<out.rows, k_quant_threads, 0, stream>>>(
        w, codes, bs_u32, out.scale, out.rows, out.cols, scale_row_stride(out.rows));
  });
  CUDA_CHECK(cudaGetLastError());
}

void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream,
                      __nv_bfloat16* lora_down_raw_out) {
  validate_weight(out, w, "nvfp4 calibrate_weight");
  if (!x_rms || !out.smooth_scale || !is_aligned_16(out.smooth_scale))
    throw std::invalid_argument("nvfp4 calibrate_weight: invalid pointer or alignment");
  const bool use_hsvd = (out.rank > 0);
  if (use_hsvd) {
    if (!out.lora_up || !out.lora_down || !is_aligned_16(out.lora_up) || !is_aligned_16(out.lora_down))
      throw std::invalid_argument("nvfp4 calibrate_weight: rank-32 weight requires 16-byte-aligned lora_up and lora_down");
    if (out.rows < out.rank || out.cols < out.rank)
      throw std::invalid_argument("nvfp4 calibrate_weight: rows and cols must be >= rank");
  }

  const int rows = out.rows, cols = out.cols, s_stride = scale_row_stride(rows);
  const std::size_t total_blocks = std::size_t(rows) * (cols / k_block_elems);
  const int col_blocks = static_cast<int>(div_up(std::size_t(cols), std::size_t(k_quant_threads)));
  const int amax_blocks = static_cast<int>(std::min<std::size_t>(256, div_up(total_blocks, std::size_t(k_quant_threads))));

  struct SmoothCand { float alpha, beta; };
  constexpr std::array<SmoothCand, 8> k_cands = {{
      {0.0f, 0.0f}, {0.15f, 0.0f}, {0.30f, 0.0f}, {0.50f, 0.0f},
      {0.15f, 0.15f}, {0.30f, 0.30f}, {0.50f, 0.50f}, {0.65f, 0.35f},
  }};
  constexpr std::array<float, 4> k_clips = {1.00f, 0.96f, 0.92f, 0.88f};
  constexpr int k_num_cands = int(k_cands.size());
  constexpr int k_num_clips = int(k_clips.size());
  constexpr int k_sim_rows = 64;
  const int grid_clips = use_hsvd ? 1 : k_num_clips;
  const int q = use_hsvd ? std::min(out.rank + 16, std::min(rows, cols)) : 0;

  float *d_wrms = nullptr, *d_sm = nullptr, *d_aeff = nullptr, *d_inv_gm = nullptr;
  unsigned* d_amax = nullptr;
  double *d_row_err = nullptr, *d_act_err = nullptr, *d_w_err = nullptr;
  float *d_res = nullptr, *d_hwt = nullptr;
  float *d_r = nullptr, *d_y = nullptr, *d_q = nullptr, *d_z = nullptr, *d_b = nullptr;
  float *d_up_f32 = nullptr, *d_dn_f32 = nullptr, *d_rnorm = nullptr, *d_gram = nullptr, *d_u_sc = nullptr, *d_v_sc = nullptr;
  __nv_bfloat16* d_dn_raw = nullptr;
  void* d_blas_ws = nullptr;

  auto layout = [&](Bump& b) {
    d_wrms = b.alloc<float>(cols);
    d_sm = b.alloc<float>(cols);
    d_aeff = b.alloc<float>(cols);
    d_inv_gm = b.alloc<float>(2);
    d_amax = b.alloc<unsigned>(k_num_cands);
    d_row_err = b.alloc<double>(std::max(rows, k_sim_rows));
    d_act_err = b.alloc<double>(k_num_cands);
    d_w_err = b.alloc<double>(k_num_cands * k_num_clips);
    if (use_hsvd) {
      const int max_nk = std::max(rows, cols);
      d_res = b.alloc<float>(std::size_t(rows) * cols);
      d_hwt = b.alloc<float>(cols);
      d_r = b.alloc<float>(std::size_t(max_nk) * q);
      d_y = b.alloc<float>(std::size_t(rows) * q);
      d_q = b.alloc<float>(std::size_t(rows) * q);
      d_z = b.alloc<float>(std::size_t(cols) * q);
      d_b = b.alloc<float>(std::size_t(q) * cols);
      d_up_f32 = b.alloc<float>(std::size_t(rows) * out.rank);
      d_dn_f32 = b.alloc<float>(std::size_t(out.rank) * cols);
      d_rnorm = b.alloc<float>(out.rank);
      d_gram = b.alloc<float>(std::size_t(q) * q);
      d_u_sc = b.alloc<float>(std::size_t(q) * out.rank);
      d_v_sc = b.alloc<float>(std::size_t(out.rank) * q);
      d_dn_raw = b.alloc<__nv_bfloat16>(std::size_t(out.rank) * cols);
      d_blas_ws = b.alloc<std::uint8_t>(k_blas_ws_bytes);
    }
  };
  Bump measure = Bump::measure();
  layout(measure);
  Arena scratch;
  scratch.resize(measure.bytes());
  Bump bump = Bump::over(scratch.at(0), scratch.capacity());
  layout(bump);

  calib::col_rms_f32_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(w, d_wrms, rows, cols);
  compute_inv_gmeans_kernel<<<1, k_quant_threads, 0, stream>>>(x_rms, d_wrms, cols, d_inv_gm);
  CUDA_CHECK(cudaMemsetAsync(d_amax, 0, std::size_t(k_num_cands) * sizeof(unsigned), stream));
  CUDA_CHECK(cudaGetLastError());

  dispatch_bool(out.hadamard == k_block_elems, [&]<bool H16>() {
    for (int ci = 0; ci < k_num_cands; ++ci) {
      const SmoothCand cand = k_cands[ci];
      build_smooth_cand_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(
          x_rms, d_wrms, d_inv_gm, cand.alpha, cand.beta, nullptr, d_sm, d_aeff, cols);
      eval_act_mse_kernel<H16><<<k_sim_rows, k_quant_threads, 0, stream>>>(d_aeff, d_wrms, d_sm, rows, cols, d_row_err);
      reduce_f64_kernel<<<1, k_quant_threads, 0, stream>>>(d_row_err, k_sim_rows, 1.0 / double(k_sim_rows), d_act_err + ci);
      weight_amax_kernel<H16, true><<<amax_blocks, k_quant_threads, 0, stream>>>(w, d_sm, rows, cols, d_amax + ci);
      for (int cl = 0; cl < grid_clips; ++cl) {
        eval_weight_mse_kernel<H16, true><<<rows, k_quant_threads, 0, stream>>>(
            w, d_sm, d_aeff, d_amax + ci, k_clips[cl], cols, d_row_err);
        reduce_f64_kernel<<<1, k_quant_threads, 0, stream>>>(d_row_err, rows, 1.0, d_w_err + ci * k_num_clips + cl);
      }
    }
    CUDA_CHECK(cudaGetLastError());

    std::array<double, k_num_cands> h_act{};
    std::array<double, k_num_cands * k_num_clips> h_w{};
    std::array<float, k_num_cands> h_amax{};
    CUDA_CHECK(cudaMemcpyAsync(h_act.data(), d_act_err, h_act.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_w.data(), d_w_err, h_w.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_amax.data(), d_amax, h_amax.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    int best_ci = 0, best_cl = 0;
    double best_total = 1e300;
    for (int ci = 0; ci < k_num_cands; ++ci) {
      for (int cl = 0; cl < grid_clips; ++cl) {
        const double total = h_act[ci] + h_w[ci * k_num_clips + cl];
        if (total < best_total) {
          best_total = total;
          best_ci = ci;
          best_cl = cl;
        }
      }
    }

    const SmoothCand best_cand = k_cands[best_ci];
    build_smooth_cand_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(
        x_rms, d_wrms, d_inv_gm, best_cand.alpha, best_cand.beta, const_cast<__nv_bfloat16*>(out.smooth_scale), d_sm,
        d_aeff, cols);
    auto* codes = static_cast<std::uint8_t*>(out.codes);
    auto* bs_u32 = reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(out.block_scale));

    if (!use_hsvd) {
      const float best_s2 = global_scale_from_amax(h_amax[best_ci] * k_clips[best_cl]);
      CUDA_CHECK(cudaMemcpyAsync(out.scale, &best_s2, sizeof(float), cudaMemcpyHostToDevice, stream));
      quantize_weight_calibrated_kernel<H16, true><<<rows, k_quant_threads, 0, stream>>>(
          w, d_sm, d_aeff, best_s2, codes, bs_u32, rows, cols, s_stride);
      CUDA_CHECK(cudaGetLastError());
      return;
    }

    compute_hweight_kernel<<<1, k_quant_threads, 0, stream>>>(d_aeff, d_hwt, cols, k_hsvd_tikhonov_lambda);
    const int nk_blks = static_cast<int>(div_up(std::size_t(rows) * cols, std::size_t(k_quant_threads)));
    apply_smooth_copy_kernel<<<nk_blks, k_quant_threads, 0, stream>>>(w, d_sm, d_res, rows, cols);
    CUDA_CHECK(cudaGetLastError());

    calib::SvdBuffers svd{.d_r = d_r,
                          .d_y = d_y,
                          .d_q = d_q,
                          .d_z = d_z,
                          .d_b = d_b,
                          .d_gram = d_gram,
                          .d_u_sc = d_u_sc,
                          .d_v_sc = d_v_sc,
                          .d_blas_ws = d_blas_ws,
                          .blas_ws_bytes = k_blas_ws_bytes};
    auto* up_dev = const_cast<__nv_bfloat16*>(out.lora_up);

    run_hsvd_f32(d_res, d_hwt, up_dev, d_dn_raw, rows, cols, out.rank, q, 4, 0u, d_up_f32, d_dn_f32, d_rnorm, svd,
                 stream);
    sgemm_rm(false, false, rows, cols, out.rank, -1.0f, d_up_f32, out.rank, d_dn_f32, cols, 1.0f, d_res, cols, false,
             d_blas_ws, k_blas_ws_bytes, stream);

    float final_s2 = 1.0f;
    for (int iter = 0; iter < k_hsvd_iters; ++iter) {
      CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(unsigned), stream));
      weight_amax_kernel<H16, false><<<amax_blocks, k_quant_threads, 0, stream>>>(d_res, nullptr, rows, cols, d_amax);
      for (int cl = 0; cl < k_num_clips; ++cl) {
        eval_weight_mse_kernel<H16, false><<<rows, k_quant_threads, 0, stream>>>(
            d_res, nullptr, d_aeff, d_amax, k_clips[cl], cols, d_row_err);
        reduce_f64_kernel<<<1, k_quant_threads, 0, stream>>>(d_row_err, rows, 1.0, d_w_err + cl);
      }
      CUDA_CHECK(cudaGetLastError());

      std::array<double, k_num_clips> h_clip_err{};
      float res_amax = 0.0f;
      CUDA_CHECK(cudaMemcpyAsync(h_clip_err.data(), d_w_err, h_clip_err.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(&res_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);

      int best_res_cl = 0;
      for (int cl = 1; cl < k_num_clips; ++cl) {
        if (h_clip_err[cl] < h_clip_err[best_res_cl]) best_res_cl = cl;
      }
      final_s2 = global_scale_from_amax(res_amax * k_clips[best_res_cl]);

      quantize_res_err_kernel<H16><<<rows, k_quant_threads, 0, stream>>>(
          d_res, d_aeff, final_s2, codes, bs_u32, rows, cols, s_stride);
      CUDA_CHECK(cudaGetLastError());

      sgemm_rm(false, false, rows, cols, out.rank, 1.0f, d_up_f32, out.rank, d_dn_f32, cols, 1.0f, d_res, cols, false,
               d_blas_ws, k_blas_ws_bytes, stream);
      run_hsvd_f32(d_res, d_hwt, up_dev, d_dn_raw, rows, cols, out.rank, q, 3,
                   static_cast<std::uint32_t>(iter + 1) * 0x9E3779B9u, d_up_f32, d_dn_f32, d_rnorm, svd, stream);

      if (iter + 1 < k_hsvd_iters) {
        add_dequant_res_kernel<H16><<<rows, k_quant_threads, 0, stream>>>(d_res, codes, bs_u32, final_s2, cols, s_stride);
        CUDA_CHECK(cudaGetLastError());
        sgemm_rm(false, false, rows, cols, out.rank, -1.0f, d_up_f32, out.rank, d_dn_f32, cols, 1.0f, d_res, cols, false,
                 d_blas_ws, k_blas_ws_bytes, stream);
      }
    }

    CUDA_CHECK(cudaMemcpyAsync(out.scale, &final_s2, sizeof(float), cudaMemcpyHostToDevice, stream));
    if (lora_down_raw_out) {
      CUDA_CHECK(cudaMemcpyAsync(lora_down_raw_out, d_dn_raw, std::size_t(out.rank) * cols * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    fold_smooth_lora_down(d_dn_raw, out.smooth_scale, const_cast<__nv_bfloat16*>(out.lora_down), out.rank, cols, stream);
  });
}

void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream) {
  calibrate_weight(w, x_rms, out, stream, nullptr);
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  validate_weight(w, out, "nvfp4 dequantize_weight");
  const auto* codes = static_cast<const std::uint8_t*>(w.codes);
  const auto* bs_u32 = reinterpret_cast<const std::uint32_t*>(w.block_scale);
  dispatch_bool(w.hadamard == k_block_elems, [&]<bool H16>() {
    dequantize_weight_kernel<H16><<<w.rows, k_quant_threads, 0, stream>>>(
        codes, bs_u32, w.scale, out, w.cols, scale_row_stride(w.rows));
  });
  CUDA_CHECK(cudaGetLastError());
}

void pack_weight_scales(const std::uint8_t* linear_nk16, std::uint8_t* packed_k64n4, int rows, int cols,
                        cudaStream_t stream) {
  if (!linear_nk16 || !packed_k64n4 || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0 || !is_aligned_4(packed_k64n4))
    throw std::invalid_argument("nvfp4 pack_weight_scales: invalid pointer, alignment, or shape");
  const int s_stride = scale_row_stride(rows), k64 = scale_k64_count(cols);
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(packed_k64n4);
  if ((cols % k_mma_k) == 0 && is_aligned_4(linear_nk16)) {
    transpose_u32_kernel<<<dim3(div_up(k64, 32), div_up(s_stride, 32)), dim3(32, 8), 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(linear_nk16), dst_u32, rows, k64, k64, k64, s_stride);
  } else {
    const int grid = static_cast<int>(div_up(std::size_t(k64) * s_stride, std::size_t(k_quant_threads)));
    pack_scales_byte_kernel<<<grid, k_quant_threads, 0, stream>>>(linear_nk16, dst_u32, rows, cols / k_block_elems, k64, s_stride);
  }
  CUDA_CHECK(cudaGetLastError());
}

void unpack_weight_scales(const std::uint8_t* packed_k64n4, std::uint8_t* linear_nk16, int rows, int cols,
                          cudaStream_t stream) {
  if (!packed_k64n4 || !linear_nk16 || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0 || !is_aligned_4(packed_k64n4))
    throw std::invalid_argument("nvfp4 unpack_weight_scales: invalid pointer, alignment, or shape");
  const int s_stride = scale_row_stride(rows), k64 = scale_k64_count(cols);
  const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(packed_k64n4);
  if ((cols % k_mma_k) == 0 && is_aligned_4(linear_nk16)) {
    transpose_u32_kernel<<<dim3(div_up(rows, 32), div_up(k64, 32)), dim3(32, 8), 0, stream>>>(
        src_u32, reinterpret_cast<std::uint32_t*>(linear_nk16), k64, rows, s_stride, rows, k64);
  } else {
    const int blocks = cols / k_block_elems;
    const int grid = static_cast<int>(div_up(std::size_t(rows) * blocks, std::size_t(k_quant_threads)));
    unpack_scales_byte_kernel<<<grid, k_quant_threads, 0, stream>>>(src_u32, linear_nk16, rows, blocks, s_stride);
  }
  CUDA_CHECK(cudaGetLastError());
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path) {
  dispatch_gemm(detail::EpilogueKind::plain, x, w, y, {}, stream, path);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream, Path path) {
  dispatch_gemm(detail::EpilogueKind::gate, x, w, nullptr, gate, stream, path);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path,
                     const SwiGLUBranch* branches, int branch_count) {
  dispatch_gemm(detail::EpilogueKind::dual_swiglu, x, w, y, {}, stream, path, branches, branch_count);
}

}

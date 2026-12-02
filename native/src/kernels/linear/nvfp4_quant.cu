#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::linear::nvfp4 {
namespace {

using detail::is_aligned_16;

constexpr int k_quant_threads = 256;
constexpr int k_quant_warps = k_quant_threads / 32;
constexpr unsigned k_all_lanes = 0xffffffffu;

struct MaxOp { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
struct SumOp { template <class T> __device__ __forceinline__ T operator()(T a, T b) const { return a + b; } };

template <class T, class Op>
__device__ __forceinline__ T block_reduce(T val, T* smem, Op op) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = op(val, __shfl_xor_sync(k_all_lanes, val, off));
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  T out = (lane < k_quant_warps) ? smem[lane] : T(0);
  __syncthreads();
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out = op(out, __shfl_xor_sync(k_all_lanes, out, off));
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
  const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
  std::uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w0 |= std::uint32_t(pack_e2m1_pair(encode_e2m1(v[2 * j] * inv), encode_e2m1(v[2 * j + 1] * inv))) << (8 * j);
    w1 |= std::uint32_t(pack_e2m1_pair(encode_e2m1(v[8 + 2 * j] * inv), encode_e2m1(v[8 + 2 * j + 1] * inv))) << (8 * j);
  }
  *reinterpret_cast<uint2*>(codes_dst) = make_uint2(w0, w1);
}

template <bool kSearch4Over6>
__device__ __forceinline__ std::uint8_t quantize_block16(const float (&v)[16], float s2, std::uint8_t* codes_dst) {
  const float blk_max = block16_amax(v);
  const std::uint8_t sf_code =
      kSearch4Over6 ? choose_sf_4over6(v, blk_max, s2) : encode_ue4m3(blk_max / (k_e2m1_max * s2));
  pack_block16_e2m1(v, sf_code, s2, codes_dst);
  return sf_code;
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
    *reinterpret_cast<uint4*>(codes_dst) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(codes_dst + 16) = make_uint4(0u, 0u, 0u, 0u);
    return 127u;
  }
  const std::uint8_t sf = encode_ue8m0_ceil(fmaxf(blk_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
  const float inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
  *reinterpret_cast<uint4*>(codes_dst) = pack_e4m3_16(v0, inv);
  *reinterpret_cast<uint4*>(codes_dst + 16) = pack_e4m3_16(v1, inv);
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
__device__ __forceinline__ void load_block16(Input input, const __nv_bfloat16* x,
                                             const __nv_bfloat16* smooth_scale, int row, int col, int cols,
                                             float (&v)[16]) {
  float a[8], c[8];
  read_input8(input, x, row, col, cols, a);
  read_input8(input, x, row, col + 8, cols, c);
  if (smooth_scale) {
    float s0[8], s1[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), s0);
    unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col + 8), s1);
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] /= s0[j]; c[j] /= s1[j]; }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) { v[j] = a[j]; v[j + 8] = c[j]; }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_activations_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ smooth_scale, std::uint8_t* __restrict__ codes,
                                std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2, int rows,
                                int cols, int s_stride) {
  __shared__ float smem[k_quant_warps];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);

  if (blocks_per_row <= k_quant_threads) {
    float v[16], row_max = 0.0f;
    if (tid < blocks_per_row) {
      load_block16<kHadamard16>(input, x, smooth_scale, row, tid * 16, cols, v);
      row_max = block16_amax(v);
    }
    const float s2 = global_scale_from_amax(block_reduce(row_max, smem, MaxOp{}));
    if (tid == 0) row_scale_2[row] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16<true>(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
      store_packed_sf4(sf, tid, k64_blocks, row, rows, s_stride, packed_sfs);
    }
    return;
  }

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    load_block16<kHadamard16>(input, x, smooth_scale, row, b * 16, cols, v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(block_reduce(row_max, smem, MaxOp{}));
  if (tid == 0) row_scale_2[row] = s2;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
      load_block16<kHadamard16>(input, x, smooth_scale, row, b * 16, cols, v);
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
};

struct NormRow {
  __nv_bfloat16* x;
  const __nv_bfloat16* y;
  const float *shift, *scale, *gate;
};

template <bool HasResidual>
__device__ __forceinline__ NormRow make_norm_row(const NormArgs& a, __nv_bfloat16* x, int row, int cols) {
  const int mod = int4::detail::find_mod(a.ranges, a.count, row);
  const std::size_t base = std::size_t(row) * cols, m_off = std::size_t(mod) * a.stride;
  return {x + base, HasResidual ? (a.y + base) : nullptr, a.shift + m_off, a.scale + m_off,
          HasResidual ? (a.gate + m_off) : nullptr};
}

template <bool HasResidual>
__device__ __forceinline__ void load_x_residual_8(const NormRow& nr, int col, float (&hv)[8]) {
  uint4 raw = *reinterpret_cast<const uint4*>(nr.x + col);
  unpack_bf16(raw, hv);
  if constexpr (HasResidual) {
    float yv[8], gv[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(nr.y + col), yv);
    load_floats8(nr.gate + col, gv);
#pragma unroll
    for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
    pack_bf16_8(hv, raw);
    *reinterpret_cast<uint4*>(nr.x + col) = raw;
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

template <bool kHadamard16, bool kLoadX = false>
__device__ __forceinline__ void norm_block16(const NormArgs& a, const NormRow& nr, const __nv_bfloat16* smooth_scale,
                                             int col, float inv_rms, float (&v)[16]) {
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
    unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + c), wv);
    load_floats8(nr.shift + c, sh);
    load_floats8(nr.scale + c, sc);
#pragma unroll
    for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
    uint4 rounded;
    pack_bf16_8(hv, rounded);
    unpack_bf16(rounded, hv);
    if (smooth_scale) {
      float sv[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + c), sv);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] /= sv[k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
  }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool HasResidual, bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_norm_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                         int begin, int rows, std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                         float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem[k_quant_warps];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  std::uint8_t* row_codes = codes + std::size_t(index) * (cols >> 1);

  if (blocks_per_row <= k_quant_threads) {
    float v[16];
    const float sum_sq = (tid < blocks_per_row) ? load_x_residual_16<HasResidual>(nr, tid * 16, v) : 0.0f;
    const float inv_rms = rsqrtf(block_reduce(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      norm_block16<kHadamard16>(a, nr, smooth_scale, tid * 16, inv_rms, v);
      row_max = block16_amax(v);
    }
    const float s2 = global_scale_from_amax(block_reduce(row_max, smem, MaxOp{}));
    if (tid == 0) row_scale_2[index] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16<true>(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
      store_packed_sf4(sf, tid, k64_blocks, index, rows, s_stride, packed_sfs);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    sum_sq += load_x_residual_16<HasResidual>(nr, b * 16, v);
  }
  const float inv_rms = rsqrtf(block_reduce(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    norm_block16<kHadamard16, true>(a, nr, smooth_scale, b * 16, inv_rms, v);
    row_max = block16_amax(v, row_max);
  }
  const float s2 = global_scale_from_amax(block_reduce(row_max, smem, MaxOp{}));
  if (tid == 0) row_scale_2[index] = s2;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
      norm_block16<kHadamard16, true>(a, nr, smooth_scale, b * 16, inv_rms, v);
      sf = quantize_block16<true>(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, index, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_mxfp8_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ smooth_scale, std::uint8_t* __restrict__ codes,
                          std::uint16_t* __restrict__ packed_sfs, int rows, int cols, int s_stride) {
  const int row = blockIdx.x, blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * cols;

  for (int b = threadIdx.x; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      float v0[16], v1[16];
      load_block16<kHadamard16>(input, x, smooth_scale, row, b * 32, cols, v0);
      load_block16<kHadamard16>(input, x, smooth_scale, row, b * 32 + 16, cols, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, row, rows, s_stride, packed_sfs);
  }
}

template <bool HasResidual, bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_norm_mxfp8_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ smooth_scale, int begin, int rows,
                               std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ packed_sfs, int cols,
                               int s_stride) {
  __shared__ float smem[k_quant_warps];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  std::uint8_t* row_codes = codes + std::size_t(index) * cols;

  if (blocks32 <= k_quant_threads) {
    float v0[16], v1[16], sum_sq = 0.0f;
    if (tid < blocks32) {
      sum_sq = load_x_residual_16<HasResidual>(nr, tid * 32, v0) +
               load_x_residual_16<HasResidual>(nr, tid * 32 + 16, v1);
    }
    const float inv_rms = rsqrtf(block_reduce(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);
    if (tid < b_loop) {
      std::uint8_t sf = 127u;
      if (tid < blocks32) {
        norm_block16<kHadamard16>(a, nr, smooth_scale, tid * 32, inv_rms, v0);
        norm_block16<kHadamard16>(a, nr, smooth_scale, tid * 32 + 16, inv_rms, v1);
        sf = quantize_block32_mxfp8(v0, v1, row_codes + tid * 32);
      }
      store_packed_sf2_u16(sf, tid, k64_blocks2, index, rows, s_stride, packed_sfs);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks32; b += k_quant_threads) {
    float v[16];
    sum_sq += load_x_residual_16<HasResidual>(nr, b * 32, v) +
              load_x_residual_16<HasResidual>(nr, b * 32 + 16, v);
  }
  const float inv_rms = rsqrtf(block_reduce(sum_sq, smem, SumOp{}) / static_cast<float>(cols) + a.eps);

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      float v0[16], v1[16];
      norm_block16<kHadamard16, true>(a, nr, smooth_scale, b * 32, inv_rms, v0);
      norm_block16<kHadamard16, true>(a, nr, smooth_scale, b * 32 + 16, inv_rms, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, index, rows, s_stride, packed_sfs);
  }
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

__device__ __forceinline__ std::uint32_t cal_pcg32(std::uint64_t key) {
  std::uint32_t state = static_cast<std::uint32_t>(key ^ (key >> 32)) * 747796405u + 2891336453u;
  std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

__global__ void __launch_bounds__(k_quant_threads)
    weight_col_rms_kernel(const float* __restrict__ w, float* __restrict__ w_rms, int rows, int cols) {
  const int col = blockIdx.x * k_quant_threads + threadIdx.x;
  if (col >= cols) return;
  double sum_sq = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double v = double(w[std::size_t(r) * cols + col]);
    sum_sq += v * v;
  }
  w_rms[col] = fmaxf(static_cast<float>(sqrt(sum_sq / double(rows))), 1e-5f);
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
  const float raw = (alpha <= 0.0f && beta <= 0.0f)
                        ? 1.0f
                        : fminf(fmaxf(powf(xr * inv_gmeans[0], alpha) / powf(wr * inv_gmeans[1], beta), 0.25f), 6.0f);
  const __nv_bfloat16 b = __float2bfloat16_rn(raw);
  const float sm = __bfloat162float(b);
  if (sm_bf16) sm_bf16[col] = b;
  sm_f32[col] = sm;
  a_eff[col] = xr / sm;
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    eval_act_mse_kernel(const float* __restrict__ a_eff, const float* __restrict__ w_rms,
                        const float* __restrict__ sm_f32, int rows_n, int cols, int sim_rows, double* __restrict__ err_out) {
  __shared__ float smem[k_quant_warps];
  __shared__ double dsmem[k_quant_warps];
  const int r = blockIdx.x, tid = threadIdx.x, blocks_per_row = cols / k_block_elems;

  auto gen_block = [&](int b, float (&x0)[16]) {
    const int col = b * k_block_elems;
    const std::uint64_t seed_base = (std::uint64_t(r) * std::uint64_t(blocks_per_row) + std::uint64_t(b)) * 16ull;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
      const float u1 = fmaxf((float(cal_pcg32(seed_base + j + 1) >> 8) + 0.5f) * 0x1.0p-24f, 1e-7f);
      const float u2 = (float(cal_pcg32(seed_base + j + 2) >> 8) + 0.5f) * 0x1.0p-24f;
      const float rad = sqrtf(-2.0f * logf(u1)), ang = 6.283185307179586f * u2;
      x0[j] = rad * cosf(ang) * a_eff[col + j];
      x0[j + 1] = rad * sinf(ang) * a_eff[col + j + 1];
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
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    const int col = b * k_block_elems;
    float orig[16], v[16], q[16];
    gen_block(b, orig);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = orig[j];
    if constexpr (kHadamard16) hadamard16(v);
    const std::uint8_t sf = choose_sf_4over6(v, block16_amax(v), s2);
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) q[j] = decode_e2m1(encode_e2m1(v[j] * inv)) * eff;
    if constexpr (kHadamard16) hadamard16(q);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const double d = double(q[j] - orig[j]);
      const double ws = double(w_rms[col + j]) * double(sm_f32[col + j]);
      local_err += double(rows_n) * ws * ws * d * d;
    }
  }
  const double out = block_reduce(local_err, dsmem, SumOp{});
  if (tid == 0) atomicAdd(err_out, out / double(sim_rows));
}

template <bool kHadamard16>
__device__ __forceinline__ std::uint8_t load_calibrated_block16(const float* row_src, const float* sm_f32,
                                                                const float* a_eff, int col, float s2,
                                                                float (&v)[16], float (&a_sq)[16]) {
  load_f32_16<true>(row_src + col, sm_f32 + col, v);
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

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    eval_weight_mse_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32,
                           const float* __restrict__ a_eff, float s2, int cols, double* __restrict__ err_out) {
  __shared__ double dsmem[k_quant_warps];
  const int blocks_per_row = cols / k_block_elems;
  const float* row_src = w + std::size_t(blockIdx.x) * cols;
  double local_err = 0.0;

  for (int b = threadIdx.x; b < blocks_per_row; b += k_quant_threads) {
    float v[16], a_sq[16];
    const std::uint8_t sf = load_calibrated_block16<kHadamard16>(row_src, sm_f32, a_eff, b * k_block_elems, s2, v, a_sq);
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const double d = double(decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j]);
      local_err += double(a_sq[j]) * d * d;
    }
  }
  const double out = block_reduce(local_err, dsmem, SumOp{});
  if (threadIdx.x == 0) atomicAdd(err_out, out);
}

template <bool kHadamard16>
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
      float v[16], a_sq[16];
      sf = load_calibrated_block16<kHadamard16>(row_src, sm_f32, a_eff, b * k_block_elems, s2, v, a_sq);
      pack_block16_e2m1(v, sf, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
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

void validate_weight(const Weight& w, const void* f32_ptr, const char* fn) {
  if (!f32_ptr || !w.codes || !w.block_scale || !w.scale || !is_aligned_16(f32_ptr) || !is_aligned_16(w.codes) ||
      !is_aligned_16(w.block_scale) || w.rows <= 0 || w.cols <= 0 || (w.cols % k_block_elems) != 0)
    throw std::invalid_argument(std::string(fn) + ": invalid weight view or alignment");
  validate_hadamard(w.hadamard, fn);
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

struct WeightLayout { std::size_t codes, scales; };
WeightLayout plan_weight(int rows, int cols) {
  return {round_up(std::size_t(rows) * (cols / 2), std::size_t(256)),
          round_up(std::size_t(scale_k64_count(cols)) * scale_row_stride(rows) * sizeof(std::uint32_t), std::size_t(256))};
}

struct CodedLayout { int s_stride; std::size_t codes, scales, row_s2; };
CodedLayout plan_coded(int rows, int cols, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const int s_stride = is_a8 ? mxfp8_scale_stride(rows) : scale_row_stride(rows);
  const std::size_t codes = round_up(std::size_t(rows) * (is_a8 ? cols : cols / 2), std::size_t(256));
  const std::size_t scales = round_up(
      std::size_t(scale_k64_count(cols)) * s_stride * (is_a8 ? sizeof(std::uint16_t) : sizeof(std::uint32_t)),
      std::size_t(256));
  return {s_stride, codes, scales, is_a8 ? 0 : round_up(std::size_t(rows) * sizeof(float), std::size_t(256))};
}

Coded layout_coded(void* memory, int rows, int cols, int hadamard, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const CodedLayout l = plan_coded(rows, cols, path);
  auto* base = static_cast<std::uint8_t*>(memory);
  Coded out{};
  out.codes = base;
  out.block_scale = base ? (base + l.codes) : nullptr;
  out.scale = (!is_a8 && base) ? reinterpret_cast<float*>(base + l.codes + l.scales) : nullptr;
  out.rows = rows; out.cols = cols; out.scale_stride = l.s_stride;
  out.group_size = is_a8 ? k_mxfp8_block : k_block_elems;
  out.hadamard = hadamard;
  return out;
}

void dispatch_gemm(detail::EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                   cudaStream_t stream, Path path) {
  check_sm120_device();
#if defined(H3_HAVE_SM120_ARCH)
  detail::launch_gemm_120a(epilogue, x, w, y, gate, stream, path);
#else
  (void)epilogue; (void)x; (void)w; (void)y; (void)gate; (void)stream; (void)path;
  throw std::runtime_error("nvfp4 GEMM was built without sm_120/sm_121 CUDA architecture support");
#endif
}

}

std::size_t weight_bytes(int rows, int cols, bool has_smooth) {
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 weight_bytes: cols must be non-negative multiple of 16");
  const WeightLayout l = plan_weight(rows, cols);
  return l.codes + l.scales + 256 + (has_smooth ? round_up(std::size_t(cols) * sizeof(__nv_bfloat16), std::size_t(256)) : 0);
}

Weight place_weight(void* memory, int rows, int cols, int hadamard, bool has_smooth) {
  if (!memory || !is_aligned_16(memory) || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 place_weight: invalid pointer, alignment, or shape");
  validate_hadamard(hadamard, "nvfp4 place_weight");
  auto* base = static_cast<std::uint8_t*>(memory);
  const WeightLayout l = plan_weight(rows, cols);
  Weight w{};
  w.codes = base;
  w.block_scale = base + l.codes;
  w.scale = reinterpret_cast<float*>(base + l.codes + l.scales);
  if (has_smooth) w.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(base + l.codes + l.scales + 256);
  w.rows = rows; w.cols = cols; w.group_size = k_block_elems; w.hadamard = hadamard;
  return w;
}

std::size_t coded_bytes(Input input, int rows, int cols, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  if (rows < 0 || cols < 0 || (cols % (is_a8 ? k_mxfp8_block : k_block_elems)) != 0)
    throw std::invalid_argument(is_a8 ? "nvfp4a8 coded_bytes: cols must be non-negative multiple of 32"
                                      : "nvfp4 coded_bytes: cols must be non-negative multiple of 16");
  const CodedLayout l = plan_coded(rows, cols, path);
  const std::size_t swiglu =
      (input == Input::swiglu) ? round_up(std::size_t(rows) * cols * sizeof(__nv_bfloat16), std::size_t(256)) : 0;
  return l.codes + l.scales + l.row_s2 + swiglu;
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream,
               int hadamard, const __nv_bfloat16* smooth_scale, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const int blk_align = is_a8 ? k_mxfp8_block : k_block_elems;
  if (rows < 0 || cols <= 0 || (cols % blk_align) != 0)
    throw std::invalid_argument("nvfp4 quantize: rows must be >= 0 and cols must be a positive multiple of block size");
  validate_hadamard(hadamard, "nvfp4 quantize");
  if (rows > 0) {
    if (!x || !memory) throw std::invalid_argument("nvfp4 quantize: null input or memory pointer");
    if (!is_aligned_16(x) || !is_aligned_16(memory) || (smooth_scale && !is_aligned_16(smooth_scale)))
      throw std::invalid_argument("nvfp4 quantize: x, memory, and smooth_scale must be 16-byte aligned");
  }
  const Coded out = layout_coded(memory, rows, cols, hadamard, path);
  if (rows > 0) {
    auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
    auto* bs = const_cast<std::uint8_t*>(out.block_scale);
    dispatch_bool(hadamard == k_block_elems, [&]<bool H16>() {
      if (is_a8) {
        quantize_mxfp8_kernel<H16><<<rows, k_quant_threads, 0, stream>>>(
            input, x, smooth_scale, codes, reinterpret_cast<std::uint16_t*>(bs), rows, cols, out.scale_stride);
      } else {
        quantize_activations_kernel<H16><<<rows, k_quant_threads, 0, stream>>>(
            input, x, smooth_scale, codes, reinterpret_cast<std::uint32_t*>(bs), const_cast<float*>(out.scale), rows,
            cols, out.scale_stride);
      }
    });
    CUDA_CHECK(cudaGetLastError());
  }
  return out;
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream, int hadamard, const __nv_bfloat16* smooth_scale, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const int blk_align = is_a8 ? k_mxfp8_block : k_block_elems;
  if (rows < 0 || begin < 0 || cols <= 0 || (cols % blk_align) != 0)
    throw std::invalid_argument("nvfp4 quantize_norm: invalid shape or begin");
  validate_hadamard(hadamard, "nvfp4 quantize_norm");
  if ((norm.stride % 8) != 0)
    throw std::invalid_argument("nvfp4 quantize_norm: norm.stride must be a multiple of 8");
  if (rows > 0) {
    if (!x || !memory || !norm.weight || !norm.shift || !norm.scale || norm.count < 0 ||
        (norm.count > 0 && !norm.ranges))
      throw std::invalid_argument("nvfp4 quantize_norm: null pointer or invalid range count");
    for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(memory),
                          static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                          static_cast<const void*>(norm.scale)}) {
      if (!is_aligned_16(p))
        throw std::invalid_argument("nvfp4 quantize_norm: rows, memory, and tables must be 16-byte aligned");
    }
    if (smooth_scale && !is_aligned_16(smooth_scale))
      throw std::invalid_argument("nvfp4 quantize_norm: smooth_scale must be 16-byte aligned");
    if (norm.residual) {
      if (!norm.residual->y || !norm.residual->gate)
        throw std::invalid_argument("nvfp4 quantize_norm: null residual pointer");
      if (!is_aligned_16(norm.residual->y) || !is_aligned_16(norm.residual->gate))
        throw std::invalid_argument("nvfp4 quantize_norm: residual y and gate must be 16-byte aligned");
    }
  }
  const Coded out = layout_coded(memory, rows, cols, hadamard, path);
  if (rows > 0) {
    NormArgs args{norm.weight, norm.eps, norm.shift, norm.scale, norm.residual ? norm.residual->gate : nullptr,
                  norm.residual ? norm.residual->y : nullptr, norm.stride, norm.count, norm.ranges};
    auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
    auto* bs = const_cast<std::uint8_t*>(out.block_scale);
    dispatch_bool(norm.residual.has_value(), hadamard == k_block_elems, [&]<bool Res, bool H16>() {
      if (is_a8) {
        quantize_norm_mxfp8_kernel<Res, H16><<<rows, k_quant_threads, 0, stream>>>(
            args, x, smooth_scale, begin, rows, codes, reinterpret_cast<std::uint16_t*>(bs), cols, out.scale_stride);
      } else {
        quantize_norm_kernel<Res, H16><<<rows, k_quant_threads, 0, stream>>>(
            args, x, smooth_scale, begin, rows, codes, reinterpret_cast<std::uint32_t*>(bs),
            const_cast<float*>(out.scale), cols, out.scale_stride);
      }
    });
    CUDA_CHECK(cudaGetLastError());
  }
  return out;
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

void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream) {
  validate_weight(out, w, "nvfp4 calibrate_weight");
  if (!x_rms || !out.smooth_scale || !is_aligned_16(out.smooth_scale))
    throw std::invalid_argument("nvfp4 calibrate_weight: invalid pointer or alignment");
  const int rows = out.rows, cols = out.cols, s_stride = scale_row_stride(rows);
  const std::size_t total_blocks = std::size_t(rows) * (cols / k_block_elems);
  const int col_blocks = static_cast<int>(div_up(std::size_t(cols), std::size_t(k_quant_threads)));
  const int amax_blocks = static_cast<int>(std::min<std::size_t>(256, div_up(total_blocks, std::size_t(k_quant_threads))));

  float *d_wrms = nullptr, *d_sm = nullptr, *d_aeff = nullptr, *d_inv_gm = nullptr;
  unsigned* d_amax = nullptr;
  double* d_err = nullptr;
  auto layout = [&](Bump& b) {
    d_wrms = b.alloc<float>(cols); d_sm = b.alloc<float>(cols); d_aeff = b.alloc<float>(cols);
    d_inv_gm = b.alloc<float>(2); d_amax = b.alloc<unsigned>(1); d_err = b.alloc<double>(1);
  };
  Bump measure = Bump::measure();
  layout(measure);
  Arena scratch;
  scratch.resize(measure.bytes());
  Bump bump = Bump::over(scratch.at(0), scratch.capacity());
  layout(bump);

  weight_col_rms_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(w, d_wrms, rows, cols);
  compute_inv_gmeans_kernel<<<1, k_quant_threads, 0, stream>>>(x_rms, d_wrms, cols, d_inv_gm);
  CUDA_CHECK(cudaGetLastError());

  struct SmoothCand { float alpha, beta; };
  constexpr std::array<SmoothCand, 7> k_cands = {{
      {0.0f, 0.0f}, {0.15f, 0.0f}, {0.30f, 0.0f}, {0.50f, 0.0f}, {0.15f, 0.15f}, {0.30f, 0.30f}, {0.50f, 0.50f},
  }};
  constexpr int k_sim_rows = 64;
  SmoothCand best_cand{0.0f, 0.0f};
  float best_s2 = 1.0f;
  double best_total = 1e300;

  dispatch_bool(out.hadamard == k_block_elems, [&]<bool H16>() {
    for (const SmoothCand cand : k_cands) {
      build_smooth_cand_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(
          x_rms, d_wrms, d_inv_gm, cand.alpha, cand.beta, nullptr, d_sm, d_aeff, cols);
      CUDA_CHECK(cudaMemsetAsync(d_err, 0, sizeof(double), stream));
      eval_act_mse_kernel<H16><<<k_sim_rows, k_quant_threads, 0, stream>>>(d_aeff, d_wrms, d_sm, rows, cols, k_sim_rows, d_err);
      CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(unsigned), stream));
      weight_amax_kernel<H16, true><<<amax_blocks, k_quant_threads, 0, stream>>>(w, d_sm, rows, cols, d_amax);
      CUDA_CHECK(cudaGetLastError());
      double act_err = 0.0;
      float amax = 0.0f;
      CUDA_CHECK(cudaMemcpyAsync(&act_err, d_err, sizeof(double), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(&amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      const float s2 = global_scale_from_amax(amax);

      CUDA_CHECK(cudaMemsetAsync(d_err, 0, sizeof(double), stream));
      eval_weight_mse_kernel<H16><<<rows, k_quant_threads, 0, stream>>>(w, d_sm, d_aeff, s2, cols, d_err);
      CUDA_CHECK(cudaGetLastError());
      double w_err = 0.0;
      CUDA_CHECK(cudaMemcpyAsync(&w_err, d_err, sizeof(double), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      if (act_err + w_err < best_total) {
        best_total = act_err + w_err;
        best_cand = cand;
        best_s2 = s2;
      }
    }

    build_smooth_cand_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(
        x_rms, d_wrms, d_inv_gm, best_cand.alpha, best_cand.beta, const_cast<__nv_bfloat16*>(out.smooth_scale), d_sm,
        d_aeff, cols);
    CUDA_CHECK(cudaMemcpyAsync(out.scale, &best_s2, sizeof(float), cudaMemcpyHostToDevice, stream));
    auto* codes = static_cast<std::uint8_t*>(out.codes);
    auto* bs_u32 = reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(out.block_scale));
    quantize_weight_calibrated_kernel<H16><<<rows, k_quant_threads, 0, stream>>>(
        w, d_sm, d_aeff, best_s2, codes, bs_u32, rows, cols, s_stride);
    CUDA_CHECK(cudaGetLastError());
  });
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

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path) {
  dispatch_gemm(detail::EpilogueKind::dual_swiglu, x, w, y, {}, stream, path);
}

}

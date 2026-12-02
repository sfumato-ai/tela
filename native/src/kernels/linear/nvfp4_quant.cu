#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::linear::nvfp4 {
namespace {

constexpr int k_quant_threads = 256;
constexpr int k_quant_warps = k_quant_threads / 32;
constexpr unsigned k_all_lanes = 0xffffffffu;

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_xor_sync(k_all_lanes, val, off));
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float out = (lane < k_quant_warps) ? smem[lane] : 0.0f;
  __syncthreads();
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out = fmaxf(out, __shfl_xor_sync(k_all_lanes, out, off));
  return __shfl_sync(k_all_lanes, out, 0);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(k_all_lanes, val, off);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float out = (lane < k_quant_warps) ? smem[lane] : 0.0f;
  __syncthreads();
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out += __shfl_xor_sync(k_all_lanes, out, off);
  return __shfl_sync(k_all_lanes, out, 0);
}

template <bool kSearch4Over6>
__device__ __forceinline__ std::uint8_t quantize_block16(const float (&v)[16], float s2, std::uint8_t* codes_dst) {
  float blk_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) blk_max = fmaxf(blk_max, fabsf(v[j]));
  const std::uint8_t sf_code =
      kSearch4Over6 ? choose_sf_4over6(v, blk_max, s2) : encode_ue4m3(blk_max / (k_e2m1_max * s2));
  const float eff = decode_ue4m3(sf_code) * s2;
  const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
  std::uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t b0 = pack_e2m1_pair(encode_e2m1(v[2 * j] * inv), encode_e2m1(v[2 * j + 1] * inv));
    const std::uint32_t b1 = pack_e2m1_pair(encode_e2m1(v[8 + 2 * j] * inv), encode_e2m1(v[8 + 2 * j + 1] * inv));
    w0 |= (b0 << (8 * j));
    w1 |= (b1 << (8 * j));
  }
  *reinterpret_cast<uint2*>(codes_dst) = make_uint2(w0, w1);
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
  uint4 u;
  u.x = std::uint32_t(pack_e4m3_pair(v[0] * inv, v[1] * inv)) | (std::uint32_t(pack_e4m3_pair(v[2] * inv, v[3] * inv)) << 16);
  u.y = std::uint32_t(pack_e4m3_pair(v[4] * inv, v[5] * inv)) | (std::uint32_t(pack_e4m3_pair(v[6] * inv, v[7] * inv)) << 16);
  u.z = std::uint32_t(pack_e4m3_pair(v[8] * inv, v[9] * inv)) | (std::uint32_t(pack_e4m3_pair(v[10] * inv, v[11] * inv)) << 16);
  u.w = std::uint32_t(pack_e4m3_pair(v[12] * inv, v[13] * inv)) | (std::uint32_t(pack_e4m3_pair(v[14] * inv, v[15] * inv)) << 16);
  return u;
}

__device__ __forceinline__ std::uint8_t quantize_block32_mxfp8(const float (&v0)[16], const float (&v1)[16],
                                                               std::uint8_t* codes_dst) {
  float blk_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    blk_max = fmaxf(blk_max, fabsf(v0[j]));
    blk_max = fmaxf(blk_max, fabsf(v1[j]));
  }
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
  const int lane = threadIdx.x & 31;
  const auto sf1 = static_cast<std::uint8_t>(__shfl_down_sync(k_all_lanes, static_cast<unsigned>(sf_code), 1));
  if ((lane & 1) == 0 && b < k64_blocks2) {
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
  const int lane = threadIdx.x & 31;
  const int base = lane & ~3;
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
    for (int j = 0; j < 8; ++j) {
      a[j] /= s0[j];
      c[j] /= s1[j];
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = a[j];
    v[j + 8] = c[j];
  }
  if constexpr (kHadamard16) hadamard16(v);
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_activations_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ smooth_scale, std::uint8_t* __restrict__ codes,
                                std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2, int rows,
                                int cols, int s_stride) {
  __shared__ float smem[k_quant_warps];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = ((cols + k_mma_k - 1) / k_mma_k) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const int k_bytes = cols >> 1;
  std::uint8_t* row_codes = codes + std::size_t(row) * k_bytes;

  if (blocks_per_row <= k_quant_threads) {
    float v[16];
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      load_block16<kHadamard16>(input, x, smooth_scale, row, tid * 16, cols, v);
#pragma unroll
      for (int j = 0; j < 16; ++j) row_max = fmaxf(row_max, fabsf(v[j]));
    }
    const float amax = block_reduce_max(row_max, smem);
    const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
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
#pragma unroll
    for (int j = 0; j < 16; ++j) row_max = fmaxf(row_max, fabsf(v[j]));
  }
  const float amax = block_reduce_max(row_max, smem);
  const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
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

template <bool HasResidual, bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_norm_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                         int begin, int rows, std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                         float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem[k_quant_warps];
  const int index = blockIdx.x;
  const int row = begin + index;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = ((cols + k_mma_k - 1) / k_mma_k) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const int k_bytes = cols >> 1;

  int mod = 0;
  for (int r = 0; r < a.count; ++r) {
    if (row >= a.ranges[r].begin && row < a.ranges[r].end) mod = a.ranges[r].mod;
  }
  const std::size_t base = std::size_t(row) * cols;
  const float* row_shift = a.shift + std::size_t(mod) * a.stride;
  const float* row_scale = a.scale + std::size_t(mod) * a.stride;
  const float* row_gate = HasResidual ? (a.gate + std::size_t(mod) * a.stride) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * k_bytes;

  if (blocks_per_row <= k_quant_threads) {
    float v[16];
    float sum_sq = 0.0f;
    if (tid < blocks_per_row) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = tid * 16 + h * 8;
        uint4 raw = *reinterpret_cast<const uint4*>(x + base + col);
        float hv[8];
        unpack_bf16(raw, hv);
        if constexpr (HasResidual) {
          float yv[8], gv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(a.y + base + col), yv);
          load_floats8(row_gate + col, gv);
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
          pack_bf16_8(hv, raw);
          *reinterpret_cast<uint4*>(x + base + col) = raw;
          unpack_bf16(raw, hv);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          v[h * 8 + k] = hv[k];
          sum_sq = fmaf(hv[k], hv[k], sum_sq);
        }
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + a.eps);

    float row_max = 0.0f;
    if (tid < blocks_per_row) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = tid * 16 + h * 8;
        float wv[8], sh[8], sc[8], hv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
        load_floats8(row_shift + col, sh);
        load_floats8(row_scale + col, sc);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(v[h * 8 + k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
        uint4 rounded;
        pack_bf16_8(hv, rounded);
        unpack_bf16(rounded, hv);
        if (smooth_scale) {
          float sv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sv);
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] /= sv[k];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
      }
      if constexpr (kHadamard16) hadamard16(v);
#pragma unroll
      for (int k = 0; k < 16; ++k) row_max = fmaxf(row_max, fabsf(v[k]));
    }
    const float amax = block_reduce_max(row_max, smem);
    const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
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
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = b * 16 + h * 8;
      uint4 raw = *reinterpret_cast<const uint4*>(x + base + col);
      float hv[8];
      unpack_bf16(raw, hv);
      if constexpr (HasResidual) {
        float yv[8], gv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(a.y + base + col), yv);
        load_floats8(row_gate + col, gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
        pack_bf16_8(hv, raw);
        *reinterpret_cast<uint4*>(x + base + col) = raw;
        unpack_bf16(raw, hv);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) sum_sq = fmaf(hv[k], hv[k], sum_sq);
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = b * 16 + h * 8;
      float hv[8], wv[8], sh[8], sc[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + col), hv);
      unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
      load_floats8(row_shift + col, sh);
      load_floats8(row_scale + col, sc);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
      uint4 rounded;
      pack_bf16_8(hv, rounded);
      unpack_bf16(rounded, hv);
      if (smooth_scale) {
        float sv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sv);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] /= sv[k];
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
    }
    if constexpr (kHadamard16) hadamard16(v);
#pragma unroll
    for (int k = 0; k < 16; ++k) row_max = fmaxf(row_max, fabsf(v[k]));
  }
  const float amax = block_reduce_max(row_max, smem);
  const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
  if (tid == 0) row_scale_2[index] = s2;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float v[16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = b * 16 + h * 8;
        float hv[8], wv[8], sh[8], sc[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(x + base + col), hv);
        unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
        load_floats8(row_shift + col, sh);
        load_floats8(row_scale + col, sc);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
        uint4 rounded;
        pack_bf16_8(hv, rounded);
        unpack_bf16(rounded, hv);
        if (smooth_scale) {
          float sv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sv);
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

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_mxfp8_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ smooth_scale, std::uint8_t* __restrict__ codes,
                          std::uint16_t* __restrict__ packed_sfs, int rows, int cols, int s_stride) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * cols;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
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
  const int index = blockIdx.x;
  const int row = begin + index;
  const int tid = threadIdx.x;
  const int blocks32 = cols / k_mxfp8_block;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b_loop = (k64_blocks2 + 31) & ~31;

  int mod = 0;
  for (int r = 0; r < a.count; ++r) {
    if (row >= a.ranges[r].begin && row < a.ranges[r].end) mod = a.ranges[r].mod;
  }
  const std::size_t base = std::size_t(row) * cols;
  const float* row_shift = a.shift + std::size_t(mod) * a.stride;
  const float* row_scale = a.scale + std::size_t(mod) * a.stride;
  const float* row_gate = HasResidual ? (a.gate + std::size_t(mod) * a.stride) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * cols;

  auto norm_block16 = [&](int col, float inv_rms, float (&v)[16]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = col + h * 8;
      float wv[8], sh[8], sc[8], hv[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + c), wv);
      load_floats8(row_shift + c, sh);
      load_floats8(row_scale + c, sc);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = fmaf(v[h * 8 + k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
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
  };

  if (blocks32 <= k_quant_threads) {
    float v0[16], v1[16];
    float sum_sq = 0.0f;
    if (tid < blocks32) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float (&vp)[16] = (p == 0) ? v0 : v1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = tid * 32 + p * 16 + h * 8;
          uint4 raw = *reinterpret_cast<const uint4*>(x + base + col);
          float hv[8];
          unpack_bf16(raw, hv);
          if constexpr (HasResidual) {
            float yv[8], gv[8];
            unpack_bf16(*reinterpret_cast<const uint4*>(a.y + base + col), yv);
            load_floats8(row_gate + col, gv);
#pragma unroll
            for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
            pack_bf16_8(hv, raw);
            *reinterpret_cast<uint4*>(x + base + col) = raw;
            unpack_bf16(raw, hv);
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            vp[h * 8 + k] = hv[k];
            sum_sq = fmaf(hv[k], hv[k], sum_sq);
          }
        }
      }
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + a.eps);
    if (tid < b_loop) {
      std::uint8_t sf = 127u;
      if (tid < blocks32) {
        norm_block16(tid * 32, inv_rms, v0);
        norm_block16(tid * 32 + 16, inv_rms, v1);
        sf = quantize_block32_mxfp8(v0, v1, row_codes + tid * 32);
      }
      store_packed_sf2_u16(sf, tid, k64_blocks2, index, rows, s_stride, packed_sfs);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks32; b += k_quant_threads) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int col = b * 32 + h * 8;
      uint4 raw = *reinterpret_cast<const uint4*>(x + base + col);
      float hv[8];
      unpack_bf16(raw, hv);
      if constexpr (HasResidual) {
        float yv[8], gv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(a.y + base + col), yv);
        load_floats8(row_gate + col, gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
        pack_bf16_8(hv, raw);
        *reinterpret_cast<uint4*>(x + base + col) = raw;
        unpack_bf16(raw, hv);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) sum_sq = fmaf(hv[k], hv[k], sum_sq);
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + a.eps);

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 127u;
    if (b < blocks32) {
      float v0[16], v1[16], tmp[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + b * 32), tmp);
#pragma unroll
      for (int k = 0; k < 8; ++k) v0[k] = tmp[k];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + b * 32 + 8), tmp);
#pragma unroll
      for (int k = 0; k < 8; ++k) v0[8 + k] = tmp[k];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + b * 32 + 16), tmp);
#pragma unroll
      for (int k = 0; k < 8; ++k) v1[k] = tmp[k];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + b * 32 + 24), tmp);
#pragma unroll
      for (int k = 0; k < 8; ++k) v1[8 + k] = tmp[k];
      norm_block16(b * 32, inv_rms, v0);
      norm_block16(b * 32 + 16, inv_rms, v1);
      sf = quantize_block32_mxfp8(v0, v1, row_codes + b * 32);
    }
    store_packed_sf2_u16(sf, b, k64_blocks2, index, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    weight_amax_kernel(const float* __restrict__ w, std::size_t total_blocks, unsigned* __restrict__ amax_bits) {
  __shared__ float smem[k_quant_warps];
  float local_max = 0.0f;
  const std::size_t stride = std::size_t(gridDim.x) * k_quant_threads;
  for (std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x; idx < total_blocks; idx += stride) {
    const auto* src4 = reinterpret_cast<const float4*>(w + idx * k_block_elems);
    float v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = src4[i];
      v[4 * i] = f.x;
      v[4 * i + 1] = f.y;
      v[4 * i + 2] = f.z;
      v[4 * i + 3] = f.w;
    }
    if constexpr (kHadamard16) hadamard16(v);
#pragma unroll
    for (int j = 0; j < 16; ++j) local_max = fmaxf(local_max, fabsf(v[j]));
  }
  const float blk_max = block_reduce_max(local_max, smem);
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
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  auto reduce = [&](double val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(k_all_lanes, val, off);
    if (lane == 0) dsmem[warp] = val;
    __syncthreads();
    double out = (lane < k_quant_warps) ? dsmem[lane] : 0.0;
    __syncthreads();
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) out += __shfl_xor_sync(k_all_lanes, out, off);
    return out;
  };
  const double lx = reduce(sum_lx);
  const double lw = reduce(sum_lw);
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
  const float xn = xr * inv_gmeans[0];
  const float wn = wr * inv_gmeans[1];
  const float raw = (alpha <= 0.0f && beta <= 0.0f)
                        ? 1.0f
                        : fminf(fmaxf(powf(xn, alpha) / powf(wn, beta), 0.25f), 6.0f);
  const __nv_bfloat16 b = __float2bfloat16_rn(raw);
  const float sm = __bfloat162float(b);
  if (sm_bf16) sm_bf16[col] = b;
  sm_f32[col] = sm;
  a_eff[col] = xr / sm;
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    smoothed_weight_amax_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32, int rows, int cols,
                                unsigned* __restrict__ amax_bits) {
  __shared__ float smem[k_quant_warps];
  const int blocks_per_row = cols / k_block_elems;
  const std::size_t total_blocks = std::size_t(rows) * blocks_per_row;
  float local_max = 0.0f;
  const std::size_t stride = std::size_t(gridDim.x) * k_quant_threads;
  for (std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x; idx < total_blocks; idx += stride) {
    const int b = static_cast<int>(idx % std::size_t(blocks_per_row));
    const int col = b * k_block_elems;
    const auto* src4 = reinterpret_cast<const float4*>(w + idx * k_block_elems);
    const auto* sm4 = reinterpret_cast<const float4*>(sm_f32 + col);
    float v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = src4[i];
      const float4 s = sm4[i];
      v[4 * i] = f.x * s.x;
      v[4 * i + 1] = f.y * s.y;
      v[4 * i + 2] = f.z * s.z;
      v[4 * i + 3] = f.w * s.w;
    }
    if constexpr (kHadamard16) hadamard16(v);
#pragma unroll
    for (int j = 0; j < 16; ++j) local_max = fmaxf(local_max, fabsf(v[j]));
  }
  const float blk_max = block_reduce_max(local_max, smem);
  if (threadIdx.x == 0 && blk_max > 0.0f) atomicMax(amax_bits, __float_as_uint(blk_max));
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    eval_act_mse_kernel(const float* __restrict__ a_eff, const float* __restrict__ w_rms,
                        const float* __restrict__ sm_f32, int rows_n, int cols, int sim_rows, double* __restrict__ err_out) {
  __shared__ float smem[k_quant_warps];
  __shared__ double dsmem[k_quant_warps];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;

  auto gen_block = [&](int b, float (&x0)[16]) {
    const int col = b * k_block_elems;
    const std::uint64_t seed_base = (std::uint64_t(r) * std::uint64_t(blocks_per_row) + std::uint64_t(b)) * 16ull;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
      const std::uint32_t r0 = cal_pcg32(seed_base + j + 1);
      const std::uint32_t r1 = cal_pcg32(seed_base + j + 2);
      const float u1 = fmaxf((float(r0 >> 8) + 0.5f) * 0x1.0p-24f, 1e-7f);
      const float u2 = (float(r1 >> 8) + 0.5f) * 0x1.0p-24f;
      const float rad = sqrtf(-2.0f * logf(u1));
      const float ang = 6.283185307179586f * u2;
      x0[j] = rad * cosf(ang) * a_eff[col + j];
      x0[j + 1] = rad * sinf(ang) * a_eff[col + j + 1];
    }
  };

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
    gen_block(b, v);
    if constexpr (kHadamard16) hadamard16(v);
#pragma unroll
    for (int j = 0; j < 16; ++j) row_max = fmaxf(row_max, fabsf(v[j]));
  }
  const float amax = block_reduce_max(row_max, smem);
  const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;

  double local_err = 0.0;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    const int col = b * k_block_elems;
    float orig[16], v[16];
    gen_block(b, orig);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = orig[j];
    if constexpr (kHadamard16) hadamard16(v);
    float blk_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) blk_max = fmaxf(blk_max, fabsf(v[j]));
    const std::uint8_t sf = choose_sf_4over6(v, blk_max, s2);
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    float q[16];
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
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_err += __shfl_xor_sync(k_all_lanes, local_err, off);
  if (lane == 0) dsmem[warp] = local_err;
  __syncthreads();
  double out = (lane < k_quant_warps) ? dsmem[lane] : 0.0;
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out += __shfl_xor_sync(k_all_lanes, out, off);
  if (tid == 0) atomicAdd(err_out, out / double(sim_rows));
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    eval_weight_mse_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32,
                           const float* __restrict__ a_eff, float s2, int rows, int cols, double* __restrict__ err_out) {
  __shared__ double dsmem[k_quant_warps];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const float* row_src = w + std::size_t(row) * cols;
  double local_err = 0.0;

  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    const int col = b * k_block_elems;
    const auto* src4 = reinterpret_cast<const float4*>(row_src + col);
    const auto* sm4 = reinterpret_cast<const float4*>(sm_f32 + col);
    const auto* a4 = reinterpret_cast<const float4*>(a_eff + col);
    float v[16], a_sq[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = src4[i];
      const float4 s = sm4[i];
      const float4 a = a4[i];
      v[4 * i] = f.x * s.x;
      v[4 * i + 1] = f.y * s.y;
      v[4 * i + 2] = f.z * s.z;
      v[4 * i + 3] = f.w * s.w;
      a_sq[4 * i] = a.x * a.x;
      a_sq[4 * i + 1] = a.y * a.y;
      a_sq[4 * i + 2] = a.z * a.z;
      a_sq[4 * i + 3] = a.w * a.w;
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
    float blk_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) blk_max = fmaxf(blk_max, fabsf(v[j]));
    const std::uint8_t sf = choose_sf_weighted(v, a_sq, blk_max, s2);
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const double d = double(decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j]);
      local_err += double(a_sq[j]) * d * d;
    }
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_err += __shfl_xor_sync(k_all_lanes, local_err, off);
  if (lane == 0) dsmem[warp] = local_err;
  __syncthreads();
  double out = (lane < k_quant_warps) ? dsmem[lane] : 0.0;
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out += __shfl_xor_sync(k_all_lanes, out, off);
  if (tid == 0) atomicAdd(err_out, out);
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_weight_calibrated_kernel(const float* __restrict__ w, const float* __restrict__ sm_f32,
                                      const float* __restrict__ a_eff, float s2, std::uint8_t* __restrict__ codes,
                                      std::uint32_t* __restrict__ packed_sfs, int rows, int cols, int s_stride) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = ((cols + k_mma_k - 1) / k_mma_k) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const int k_bytes = cols >> 1;
  const float* row_src = w + std::size_t(row) * cols;
  std::uint8_t* row_codes = codes + std::size_t(row) * k_bytes;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      const int col = b * k_block_elems;
      const auto* src4 = reinterpret_cast<const float4*>(row_src + col);
      const auto* sm4 = reinterpret_cast<const float4*>(sm_f32 + col);
      const auto* a4 = reinterpret_cast<const float4*>(a_eff + col);
      float v[16], a_sq[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 f = src4[i];
        const float4 s = sm4[i];
        const float4 a = a4[i];
        v[4 * i] = f.x * s.x;
        v[4 * i + 1] = f.y * s.y;
        v[4 * i + 2] = f.z * s.z;
        v[4 * i + 3] = f.w * s.w;
        a_sq[4 * i] = a.x * a.x;
        a_sq[4 * i + 1] = a.y * a.y;
        a_sq[4 * i + 2] = a.z * a.z;
        a_sq[4 * i + 3] = a.w * a.w;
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
      float blk_max = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) blk_max = fmaxf(blk_max, fabsf(v[j]));
      sf = choose_sf_weighted(v, a_sq, blk_max, s2);
      const float eff = decode_ue4m3(sf) * s2;
      const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
      std::uint32_t w0 = 0, w1 = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t b0 = pack_e2m1_pair(encode_e2m1(v[2 * j] * inv), encode_e2m1(v[2 * j + 1] * inv));
        const std::uint32_t b1 = pack_e2m1_pair(encode_e2m1(v[8 + 2 * j] * inv), encode_e2m1(v[8 + 2 * j + 1] * inv));
        w0 |= (b0 << (8 * j));
        w1 |= (b1 << (8 * j));
      }
      *reinterpret_cast<uint2*>(row_codes + b * 8) = make_uint2(w0, w1);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

__global__ void finalize_weight_scale_kernel(float* __restrict__ scale_2) {
  const float amax = *scale_2;
  *scale_2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
}

template <bool kHadamard16, bool kSearch4Over6>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_weight_kernel(const float* __restrict__ w, std::uint8_t* __restrict__ codes,
                           std::uint32_t* __restrict__ packed_sfs, const float* __restrict__ scale_2, int rows,
                           int cols, int s_stride) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = ((cols + k_mma_k - 1) / k_mma_k) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const int k_bytes = cols >> 1;
  const float s2 = *scale_2;
  const float* row_src = w + std::size_t(row) * cols;
  std::uint8_t* row_codes = codes + std::size_t(row) * k_bytes;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      const auto* src4 = reinterpret_cast<const float4*>(row_src + std::size_t(b) * k_block_elems);
      float v[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 f = src4[i];
        v[4 * i] = f.x;
        v[4 * i + 1] = f.y;
        v[4 * i + 2] = f.z;
        v[4 * i + 3] = f.w;
      }
      if constexpr (kHadamard16) hadamard16(v);
      sf = quantize_block16<kSearch4Over6>(v, s2, row_codes + b * 8);
    }
    store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_quant_threads)
    dequantize_weight_kernel(const std::uint8_t* __restrict__ codes, const std::uint32_t* __restrict__ packed_sfs,
                             const float* __restrict__ scale_2, float* __restrict__ out, int rows, int cols,
                             int s_stride) {
  const int row = blockIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols >> 1;
  const float s2 = *scale_2;
  const std::uint8_t* row_codes = codes + std::size_t(row) * k_bytes;
  float* row_out = out + std::size_t(row) * cols;

  for (int b = threadIdx.x; b < blocks_per_row; b += k_quant_threads) {
    const std::uint32_t sf_word = packed_sfs[std::size_t(b >> 2) * s_stride + row];
    const auto sf_byte = static_cast<std::uint8_t>((sf_word >> (8 * (b & 3))) & 0xFFu);
    const float eff = decode_ue4m3(sf_byte) * s2;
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
    pack_scales_u32_kernel(const std::uint32_t* __restrict__ src_nk64, std::uint32_t* __restrict__ dst_k64n,
                           int rows, int k64, int s_stride) {
  __shared__ std::uint32_t tile[32][33];
  const int r0 = blockIdx.y * 32;
  const int k0 = blockIdx.x * 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int r = r0 + ty + i;
    const int k = k0 + tx;
    tile[ty + i][tx] = (r < rows && k < k64) ? src_nk64[std::size_t(r) * k64 + k] : 0u;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int k = k0 + ty + i;
    const int r = r0 + tx;
    if (k < k64 && r < s_stride) dst_k64n[std::size_t(k) * s_stride + r] = tile[tx][ty + i];
  }
}

__global__ void __launch_bounds__(256)
    unpack_scales_u32_kernel(const std::uint32_t* __restrict__ src_k64n, std::uint32_t* __restrict__ dst_nk64,
                             int rows, int k64, int s_stride) {
  __shared__ std::uint32_t tile[32][33];
  const int k0 = blockIdx.y * 32;
  const int r0 = blockIdx.x * 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int k = k0 + ty + i;
    const int r = r0 + tx;
    tile[ty + i][tx] = (k < k64 && r < rows) ? src_k64n[std::size_t(k) * s_stride + r] : 0u;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int r = r0 + ty + i;
    const int k = k0 + tx;
    if (r < rows && k < k64) dst_nk64[std::size_t(r) * k64 + k] = tile[tx][ty + i];
  }
}

__global__ void __launch_bounds__(k_quant_threads)
    pack_scales_byte_kernel(const std::uint8_t* __restrict__ linear, std::uint32_t* __restrict__ packed, int rows,
                            int blocks, int k64, int s_stride) {
  const std::size_t total = std::size_t(k64) * s_stride;
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  if (idx >= total) return;
  const int k = static_cast<int>(idx / s_stride);
  const int r = static_cast<int>(idx % s_stride);
  if (r >= rows) {
    packed[idx] = 0u;
    return;
  }
  const std::uint8_t* row_src = linear + std::size_t(r) * blocks;
  const int b0 = k * 4;
  packed[idx] = pack_sf4(b0 + 0 < blocks ? row_src[b0 + 0] : 0u, b0 + 1 < blocks ? row_src[b0 + 1] : 0u,
                         b0 + 2 < blocks ? row_src[b0 + 2] : 0u, b0 + 3 < blocks ? row_src[b0 + 3] : 0u);
}

__global__ void __launch_bounds__(k_quant_threads)
    unpack_scales_byte_kernel(const std::uint32_t* __restrict__ packed, std::uint8_t* __restrict__ linear, int rows,
                              int blocks, int s_stride) {
  const std::size_t total = std::size_t(rows) * blocks;
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / blocks);
  const int b = static_cast<int>(idx % blocks);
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

bool is_aligned_16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }
bool is_aligned_4(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0; }

void validate_hadamard(int hadamard, const char* fn) {
  if (hadamard != 0 && hadamard != k_block_elems)
    throw std::invalid_argument(std::string(fn) + ": hadamard must be 0 or 16, got " + std::to_string(hadamard));
}

void dispatch_gemm(detail::EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                   cudaStream_t stream, Path path) {
  check_sm120_device();
#if defined(H3_HAVE_SM120_ARCH)
  detail::launch_gemm_120a(epilogue, x, w, y, gate, stream, path);
#else
  (void)epilogue;
  (void)x;
  (void)w;
  (void)y;
  (void)gate;
  (void)stream;
  (void)path;
  throw std::runtime_error("nvfp4 GEMM was built without sm_120/sm_121 CUDA architecture support");
#endif
}

}

std::size_t weight_bytes(int rows, int cols, bool has_smooth) {
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 weight_bytes: cols must be non-negative multiple of 16");
  const std::size_t codes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales =
      round_up(std::size_t(scale_k64_count(cols)) * scale_row_stride(rows) * sizeof(std::uint32_t), std::size_t(256));
  const std::size_t smooth = has_smooth ? round_up(std::size_t(cols) * sizeof(__nv_bfloat16), std::size_t(256)) : 0;
  return codes + scales + 256 + smooth;
}

Weight place_weight(void* memory, int rows, int cols, int hadamard, bool has_smooth) {
  if (!memory || !is_aligned_16(memory) || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 place_weight: invalid pointer, alignment, or shape");
  validate_hadamard(hadamard, "nvfp4 place_weight");
  auto* base = static_cast<std::uint8_t*>(memory);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes =
      round_up(std::size_t(scale_k64_count(cols)) * scale_row_stride(rows) * sizeof(std::uint32_t), std::size_t(256));
  Weight w{};
  w.codes = base;
  w.block_scale = base + codes_bytes;
  w.scale = reinterpret_cast<float*>(base + codes_bytes + scales_bytes);
  if (has_smooth) w.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(base + codes_bytes + scales_bytes + 256);
  w.rows = rows;
  w.cols = cols;
  w.group_size = k_block_elems;
  w.hadamard = hadamard;
  return w;
}

std::size_t coded_bytes(Input input, int rows, int cols, Path path) {
  if (path == Path::w4a8) {
    if (rows < 0 || cols < 0 || (cols % k_mxfp8_block) != 0)
      throw std::invalid_argument("nvfp4a8 coded_bytes: cols must be non-negative multiple of 32");
    const std::size_t codes = round_up(std::size_t(rows) * cols, std::size_t(256));
    const std::size_t scales =
        round_up(std::size_t(scale_k64_count(cols)) * mxfp8_scale_stride(rows) * sizeof(std::uint16_t), std::size_t(256));
    const std::size_t swiglu_scratch =
        (input == Input::swiglu) ? round_up(std::size_t(rows) * cols * sizeof(__nv_bfloat16), std::size_t(256)) : 0;
    return codes + scales + swiglu_scratch;
  }
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 coded_bytes: cols must be non-negative multiple of 16");
  const std::size_t codes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales =
      round_up(std::size_t(scale_k64_count(cols)) * scale_row_stride(rows) * sizeof(std::uint32_t), std::size_t(256));
  const std::size_t row_s2 = round_up(std::size_t(rows) * sizeof(float), std::size_t(256));
  const std::size_t swiglu_scratch =
      (input == Input::swiglu) ? round_up(std::size_t(rows) * cols * sizeof(__nv_bfloat16), std::size_t(256)) : 0;
  return codes + scales + row_s2 + swiglu_scratch;
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream,
               int hadamard, const __nv_bfloat16* smooth_scale, Path path) {
  const int blk_align = (path == Path::w4a8) ? k_mxfp8_block : k_block_elems;
  if (rows < 0 || cols <= 0 || (cols % blk_align) != 0)
    throw std::invalid_argument("nvfp4 quantize: rows must be >= 0 and cols must be a positive multiple of block size");
  validate_hadamard(hadamard, "nvfp4 quantize");
  if (rows > 0) {
    if (!x || !memory) throw std::invalid_argument("nvfp4 quantize: null input or memory pointer");
    if (!is_aligned_16(x) || !is_aligned_16(memory) || (smooth_scale && !is_aligned_16(smooth_scale)))
      throw std::invalid_argument("nvfp4 quantize: x, memory, and smooth_scale must be 16-byte aligned");
  }
  auto* base = static_cast<std::uint8_t*>(memory);
  if (path == Path::w4a8) {
    const int s_stride = mxfp8_scale_stride(rows);
    const std::size_t codes_bytes = round_up(std::size_t(rows) * cols, std::size_t(256));
    auto* codes = base;
    auto* bs = base ? (base + codes_bytes) : nullptr;
    if (rows > 0) {
      auto* bs_u16 = reinterpret_cast<std::uint16_t*>(bs);
      if (hadamard == k_block_elems)
        quantize_mxfp8_kernel<true><<<rows, k_quant_threads, 0, stream>>>(input, x, smooth_scale, codes, bs_u16, rows,
                                                                          cols, s_stride);
      else
        quantize_mxfp8_kernel<false><<<rows, k_quant_threads, 0, stream>>>(input, x, smooth_scale, codes, bs_u16, rows,
                                                                           cols, s_stride);
      CUDA_CHECK(cudaGetLastError());
    }
    Coded out{};
    out.codes = codes;
    out.block_scale = bs;
    out.rows = rows;
    out.cols = cols;
    out.scale_stride = s_stride;
    out.group_size = k_mxfp8_block;
    out.hadamard = hadamard;
    return out;
  }
  const int s_stride = scale_row_stride(rows);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes =
      round_up(std::size_t(scale_k64_count(cols)) * s_stride * sizeof(std::uint32_t), std::size_t(256));
  auto* codes = base;
  auto* bs = base ? (base + codes_bytes) : nullptr;
  auto* s2 = base ? reinterpret_cast<float*>(base + codes_bytes + scales_bytes) : nullptr;
  if (rows > 0) {
    auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
    if (hadamard == k_block_elems)
      quantize_activations_kernel<true><<<rows, k_quant_threads, 0, stream>>>(input, x, smooth_scale, codes, bs_u32, s2,
                                                                              rows, cols, s_stride);
    else
      quantize_activations_kernel<false><<<rows, k_quant_threads, 0, stream>>>(input, x, smooth_scale, codes, bs_u32,
                                                                               s2, rows, cols, s_stride);
    CUDA_CHECK(cudaGetLastError());
  }
  Coded out{};
  out.codes = codes;
  out.scale = s2;
  out.block_scale = bs;
  out.rows = rows;
  out.cols = cols;
  out.scale_stride = s_stride;
  out.group_size = k_block_elems;
  out.hadamard = hadamard;
  return out;
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream, int hadamard, const __nv_bfloat16* smooth_scale, Path path) {
  const int blk_align = (path == Path::w4a8) ? k_mxfp8_block : k_block_elems;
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
  auto* base = static_cast<std::uint8_t*>(memory);
  if (path == Path::w4a8) {
    const int s_stride = mxfp8_scale_stride(rows);
    const std::size_t codes_bytes = round_up(std::size_t(rows) * cols, std::size_t(256));
    auto* codes = base;
    auto* bs = base ? (base + codes_bytes) : nullptr;
    if (rows > 0) {
      NormArgs args{norm.weight, norm.eps, norm.shift, norm.scale, norm.residual ? norm.residual->gate : nullptr,
                    norm.residual ? norm.residual->y : nullptr, norm.stride, norm.count, norm.ranges};
      auto* bs_u16 = reinterpret_cast<std::uint16_t*>(bs);
      if (norm.residual) {
        if (hadamard == k_block_elems)
          quantize_norm_mxfp8_kernel<true, true><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin,
                                                                                       rows, codes, bs_u16, cols,
                                                                                       s_stride);
        else
          quantize_norm_mxfp8_kernel<true, false><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin,
                                                                                        rows, codes, bs_u16, cols,
                                                                                        s_stride);
      } else {
        if (hadamard == k_block_elems)
          quantize_norm_mxfp8_kernel<false, true><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin,
                                                                                        rows, codes, bs_u16, cols,
                                                                                        s_stride);
        else
          quantize_norm_mxfp8_kernel<false, false><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin,
                                                                                         rows, codes, bs_u16, cols,
                                                                                         s_stride);
      }
      CUDA_CHECK(cudaGetLastError());
    }
    Coded out{};
    out.codes = codes;
    out.block_scale = bs;
    out.rows = rows;
    out.cols = cols;
    out.scale_stride = s_stride;
    out.group_size = k_mxfp8_block;
    out.hadamard = hadamard;
    return out;
  }
  const int s_stride = scale_row_stride(rows);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes =
      round_up(std::size_t(scale_k64_count(cols)) * s_stride * sizeof(std::uint32_t), std::size_t(256));
  auto* codes = base;
  auto* bs = base ? (base + codes_bytes) : nullptr;
  auto* s2 = base ? reinterpret_cast<float*>(base + codes_bytes + scales_bytes) : nullptr;
  if (rows > 0) {
    NormArgs args{norm.weight, norm.eps, norm.shift, norm.scale, norm.residual ? norm.residual->gate : nullptr,
                  norm.residual ? norm.residual->y : nullptr, norm.stride, norm.count, norm.ranges};
    auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
    if (norm.residual) {
      if (hadamard == k_block_elems)
        quantize_norm_kernel<true, true><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin, rows,
                                                                               codes, bs_u32, s2, cols, s_stride);
      else
        quantize_norm_kernel<true, false><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin, rows,
                                                                                codes, bs_u32, s2, cols, s_stride);
    } else {
      if (hadamard == k_block_elems)
        quantize_norm_kernel<false, true><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin, rows,
                                                                                codes, bs_u32, s2, cols, s_stride);
      else
        quantize_norm_kernel<false, false><<<rows, k_quant_threads, 0, stream>>>(args, x, smooth_scale, begin, rows,
                                                                                 codes, bs_u32, s2, cols, s_stride);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  Coded out{};
  out.codes = codes;
  out.scale = s2;
  out.block_scale = bs;
  out.rows = rows;
  out.cols = cols;
  out.scale_stride = s_stride;
  out.group_size = k_block_elems;
  out.hadamard = hadamard;
  return out;
}

void quantize_weight(const float* w, const Weight& out, cudaStream_t stream, bool search_4over6) {
  if (!w || !out.codes || !out.block_scale || !out.scale || !is_aligned_16(w) || !is_aligned_16(out.codes) ||
      !is_aligned_16(out.block_scale) || out.rows <= 0 || out.cols <= 0 || (out.cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 quantize_weight: invalid weight view or alignment");
  validate_hadamard(out.hadamard, "nvfp4 quantize_weight");
  const bool h16 = (out.hadamard == k_block_elems);
  const std::size_t total_blocks = std::size_t(out.rows) * (out.cols / k_block_elems);
  const int s_stride = scale_row_stride(out.rows);
  CUDA_CHECK(cudaMemsetAsync(out.scale, 0, sizeof(float), stream));
  const int amax_blocks = static_cast<int>(std::min<std::size_t>(256, div_up(total_blocks, std::size_t(k_quant_threads))));
  if (h16)
    weight_amax_kernel<true><<<amax_blocks, k_quant_threads, 0, stream>>>(w, total_blocks,
                                                                          reinterpret_cast<unsigned*>(out.scale));
  else
    weight_amax_kernel<false><<<amax_blocks, k_quant_threads, 0, stream>>>(w, total_blocks,
                                                                           reinterpret_cast<unsigned*>(out.scale));
  CUDA_CHECK(cudaGetLastError());
  finalize_weight_scale_kernel<<<1, 1, 0, stream>>>(out.scale);
  CUDA_CHECK(cudaGetLastError());

  auto* codes = static_cast<std::uint8_t*>(out.codes);
  auto* bs_u32 = reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(out.block_scale));
  if (h16) {
    if (search_4over6)
      quantize_weight_kernel<true, true><<<out.rows, k_quant_threads, 0, stream>>>(w, codes, bs_u32, out.scale,
                                                                                   out.rows, out.cols, s_stride);
    else
      quantize_weight_kernel<true, false><<<out.rows, k_quant_threads, 0, stream>>>(w, codes, bs_u32, out.scale,
                                                                                    out.rows, out.cols, s_stride);
  } else {
    if (search_4over6)
      quantize_weight_kernel<false, true><<<out.rows, k_quant_threads, 0, stream>>>(w, codes, bs_u32, out.scale,
                                                                                    out.rows, out.cols, s_stride);
    else
      quantize_weight_kernel<false, false><<<out.rows, k_quant_threads, 0, stream>>>(w, codes, bs_u32, out.scale,
                                                                                     out.rows, out.cols, s_stride);
  }
  CUDA_CHECK(cudaGetLastError());
}

void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream) {
  if (!w || !x_rms || !out.codes || !out.block_scale || !out.scale || !out.smooth_scale || !is_aligned_16(w) ||
      !is_aligned_16(out.codes) || !is_aligned_16(out.block_scale) || !is_aligned_16(out.smooth_scale) ||
      out.rows <= 0 || out.cols <= 0 || (out.cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 calibrate_weight: invalid pointer, alignment, or shape");
  validate_hadamard(out.hadamard, "nvfp4 calibrate_weight");
  const bool h16 = (out.hadamard == k_block_elems);
  const int rows = out.rows;
  const int cols = out.cols;
  const int s_stride = scale_row_stride(rows);
  const std::size_t total_blocks = std::size_t(rows) * (cols / k_block_elems);
  const int col_blocks = static_cast<int>(div_up(std::size_t(cols), std::size_t(k_quant_threads)));
  const int amax_blocks = static_cast<int>(std::min<std::size_t>(256, div_up(total_blocks, std::size_t(k_quant_threads))));

  float *d_wrms = nullptr, *d_sm = nullptr, *d_aeff = nullptr, *d_inv_gm = nullptr;
  unsigned* d_amax = nullptr;
  double* d_err = nullptr;
  auto layout = [&](Bump& b) {
    d_wrms = b.alloc<float>(cols);
    d_sm = b.alloc<float>(cols);
    d_aeff = b.alloc<float>(cols);
    d_inv_gm = b.alloc<float>(2);
    d_amax = b.alloc<unsigned>(1);
    d_err = b.alloc<double>(1);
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

  struct SmoothCand {
    float alpha;
    float beta;
  };
  constexpr std::array<SmoothCand, 7> k_cands = {{
      {0.0f, 0.0f},
      {0.15f, 0.0f},
      {0.30f, 0.0f},
      {0.50f, 0.0f},
      {0.15f, 0.15f},
      {0.30f, 0.30f},
      {0.50f, 0.50f},
  }};
  constexpr int k_sim_rows = 64;

  SmoothCand best_cand{0.0f, 0.0f};
  float best_s2 = 1.0f;
  double best_total = 1e300;

  for (const SmoothCand cand : k_cands) {
    build_smooth_cand_kernel<<<col_blocks, k_quant_threads, 0, stream>>>(x_rms, d_wrms, d_inv_gm, cand.alpha, cand.beta,
                                                                         nullptr, d_sm, d_aeff, cols);
    CUDA_CHECK(cudaMemsetAsync(d_err, 0, sizeof(double), stream));
    if (h16)
      eval_act_mse_kernel<true><<<k_sim_rows, k_quant_threads, 0, stream>>>(d_aeff, d_wrms, d_sm, rows, cols,
                                                                            k_sim_rows, d_err);
    else
      eval_act_mse_kernel<false><<<k_sim_rows, k_quant_threads, 0, stream>>>(d_aeff, d_wrms, d_sm, rows, cols,
                                                                             k_sim_rows, d_err);
    CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(unsigned), stream));
    if (h16)
      smoothed_weight_amax_kernel<true><<<amax_blocks, k_quant_threads, 0, stream>>>(w, d_sm, rows, cols, d_amax);
    else
      smoothed_weight_amax_kernel<false><<<amax_blocks, k_quant_threads, 0, stream>>>(w, d_sm, rows, cols, d_amax);
    double act_err = 0.0;
    float amax = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&act_err, d_err, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;

    CUDA_CHECK(cudaMemsetAsync(d_err, 0, sizeof(double), stream));
    if (h16)
      eval_weight_mse_kernel<true><<<rows, k_quant_threads, 0, stream>>>(w, d_sm, d_aeff, s2, rows, cols, d_err);
    else
      eval_weight_mse_kernel<false><<<rows, k_quant_threads, 0, stream>>>(w, d_sm, d_aeff, s2, rows, cols, d_err);
    double w_err = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&w_err, d_err, sizeof(double), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    const double total = act_err + w_err;
    if (total < best_total) {
      best_total = total;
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
  if (h16)
    quantize_weight_calibrated_kernel<true><<<rows, k_quant_threads, 0, stream>>>(w, d_sm, d_aeff, best_s2, codes,
                                                                                  bs_u32, rows, cols, s_stride);
  else
    quantize_weight_calibrated_kernel<false><<<rows, k_quant_threads, 0, stream>>>(w, d_sm, d_aeff, best_s2, codes,
                                                                                   bs_u32, rows, cols, s_stride);
  CUDA_CHECK(cudaGetLastError());
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  if (!out || !w.codes || !w.block_scale || !w.scale || !is_aligned_16(out) || !is_aligned_16(w.codes) ||
      !is_aligned_16(w.block_scale) || w.rows <= 0 || w.cols <= 0 || (w.cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 dequantize_weight: invalid weight view or alignment");
  validate_hadamard(w.hadamard, "nvfp4 dequantize_weight");
  const int s_stride = scale_row_stride(w.rows);
  const auto* codes = static_cast<const std::uint8_t*>(w.codes);
  const auto* bs_u32 = reinterpret_cast<const std::uint32_t*>(w.block_scale);
  if (w.hadamard == k_block_elems)
    dequantize_weight_kernel<true><<<w.rows, k_quant_threads, 0, stream>>>(codes, bs_u32, w.scale, out, w.rows, w.cols,
                                                                           s_stride);
  else
    dequantize_weight_kernel<false><<<w.rows, k_quant_threads, 0, stream>>>(codes, bs_u32, w.scale, out, w.rows, w.cols,
                                                                            s_stride);
  CUDA_CHECK(cudaGetLastError());
}

void pack_weight_scales(const std::uint8_t* linear_nk16, std::uint8_t* packed_k64n4, int rows, int cols,
                        cudaStream_t stream) {
  if (!linear_nk16 || !packed_k64n4 || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0 ||
      !is_aligned_4(packed_k64n4))
    throw std::invalid_argument("nvfp4 pack_weight_scales: invalid pointer, alignment, or shape");
  const int s_stride = scale_row_stride(rows);
  const int k64 = scale_k64_count(cols);
  auto* dst_u32 = reinterpret_cast<std::uint32_t*>(packed_k64n4);
  if ((cols % k_mma_k) == 0 && is_aligned_4(linear_nk16)) {
    const dim3 block(32, 8);
    const dim3 grid(div_up(k64, 32), div_up(s_stride, 32));
    pack_scales_u32_kernel<<<grid, block, 0, stream>>>(reinterpret_cast<const std::uint32_t*>(linear_nk16), dst_u32,
                                                       rows, k64, s_stride);
  } else {
    const std::size_t total = std::size_t(k64) * s_stride;
    const int grid = static_cast<int>(div_up(total, std::size_t(k_quant_threads)));
    pack_scales_byte_kernel<<<grid, k_quant_threads, 0, stream>>>(linear_nk16, dst_u32, rows, cols / k_block_elems, k64,
                                                                  s_stride);
  }
  CUDA_CHECK(cudaGetLastError());
}

void unpack_weight_scales(const std::uint8_t* packed_k64n4, std::uint8_t* linear_nk16, int rows, int cols,
                          cudaStream_t stream) {
  if (!packed_k64n4 || !linear_nk16 || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0 ||
      !is_aligned_4(packed_k64n4))
    throw std::invalid_argument("nvfp4 unpack_weight_scales: invalid pointer, alignment, or shape");
  const int s_stride = scale_row_stride(rows);
  const int k64 = scale_k64_count(cols);
  const auto* src_u32 = reinterpret_cast<const std::uint32_t*>(packed_k64n4);
  if ((cols % k_mma_k) == 0 && is_aligned_4(linear_nk16)) {
    const dim3 block(32, 8);
    const dim3 grid(div_up(rows, 32), div_up(k64, 32));
    unpack_scales_u32_kernel<<<grid, block, 0, stream>>>(src_u32, reinterpret_cast<std::uint32_t*>(linear_nk16), rows,
                                                         k64, s_stride);
  } else {
    const int blocks = cols / k_block_elems;
    const std::size_t total = std::size_t(rows) * blocks;
    const int grid = static_cast<int>(div_up(total, std::size_t(k_quant_threads)));
    unpack_scales_byte_kernel<<<grid, k_quant_threads, 0, stream>>>(src_u32, linear_nk16, rows, blocks, s_stride);
  }
  CUDA_CHECK(cudaGetLastError());
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path) {
  dispatch_gemm(detail::EpilogueKind::Plain, x, w, y, {}, stream, path);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream, Path path) {
  dispatch_gemm(detail::EpilogueKind::Gate, x, w, nullptr, gate, stream, path);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path) {
  dispatch_gemm(detail::EpilogueKind::DualSwiGLU, x, w, y, {}, stream, path);
}

}

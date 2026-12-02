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
__global__ void __launch_bounds__(k_quant_threads)
    quantize_activations_kernel(Input input, const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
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
      float a[8], c[8];
      read_input8(input, x, row, tid * 16, cols, a);
      read_input8(input, x, row, tid * 16 + 8, cols, c);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = a[j];
        v[j + 8] = c[j];
      }
      if constexpr (kHadamard16) hadamard16(v);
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
    float a[8], c[8], v[16];
    read_input8(input, x, row, b * 16, cols, a);
    read_input8(input, x, row, b * 16 + 8, cols, c);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = a[j];
      v[j + 8] = c[j];
    }
    if constexpr (kHadamard16) hadamard16(v);
#pragma unroll
    for (int j = 0; j < 16; ++j) row_max = fmaxf(row_max, fabsf(v[j]));
  }
  const float amax = block_reduce_max(row_max, smem);
  const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
  if (tid == 0) row_scale_2[row] = s2;

  for (int b = tid; b < b_loop; b += k_quant_threads) {
    std::uint8_t sf = 0u;
    if (b < blocks_per_row) {
      float a[8], c[8], v[16];
      read_input8(input, x, row, b * 16, cols, a);
      read_input8(input, x, row, b * 16 + 8, cols, c);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = a[j];
        v[j + 8] = c[j];
      }
      if constexpr (kHadamard16) hadamard16(v);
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
    quantize_norm_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, int begin, int rows,
                         std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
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
                   cudaStream_t stream) {
  check_sm120_device();
#if defined(H3_HAVE_SM120_ARCH)
  detail::launch_gemm_120a(epilogue, x, w, y, gate, stream);
#else
  (void)epilogue;
  (void)x;
  (void)w;
  (void)y;
  (void)gate;
  (void)stream;
  throw std::runtime_error("nvfp4 GEMM was built without sm_120/sm_121 CUDA architecture support");
#endif
}

}

std::size_t weight_bytes(int rows, int cols) {
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 weight_bytes: cols must be non-negative multiple of 16");
  const std::size_t codes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales =
      round_up(std::size_t(scale_k64_count(cols)) * scale_row_stride(rows) * sizeof(std::uint32_t), std::size_t(256));
  return codes + scales + 256;
}

Weight place_weight(void* memory, int rows, int cols, int hadamard) {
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
  w.rows = rows;
  w.cols = cols;
  w.group_size = k_block_elems;
  w.hadamard = hadamard;
  return w;
}

std::size_t coded_bytes(Input input, int rows, int cols) {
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
               int hadamard) {
  if (rows < 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 quantize: rows must be >= 0 and cols must be a positive multiple of 16");
  validate_hadamard(hadamard, "nvfp4 quantize");
  if (rows > 0) {
    if (!x || !memory) throw std::invalid_argument("nvfp4 quantize: null input or memory pointer");
    if (!is_aligned_16(x) || !is_aligned_16(memory))
      throw std::invalid_argument("nvfp4 quantize: x and memory must be 16-byte aligned");
  }
  const int s_stride = scale_row_stride(rows);
  auto* base = static_cast<std::uint8_t*>(memory);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes =
      round_up(std::size_t(scale_k64_count(cols)) * s_stride * sizeof(std::uint32_t), std::size_t(256));
  auto* codes = base;
  auto* bs = base ? (base + codes_bytes) : nullptr;
  auto* s2 = base ? reinterpret_cast<float*>(base + codes_bytes + scales_bytes) : nullptr;
  if (rows > 0) {
    auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
    if (hadamard == k_block_elems)
      quantize_activations_kernel<true><<<rows, k_quant_threads, 0, stream>>>(input, x, codes, bs_u32, s2, rows, cols,
                                                                              s_stride);
    else
      quantize_activations_kernel<false><<<rows, k_quant_threads, 0, stream>>>(input, x, codes, bs_u32, s2, rows, cols,
                                                                               s_stride);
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
                    cudaStream_t stream, int hadamard) {
  if (rows < 0 || begin < 0 || cols <= 0 || (cols % k_block_elems) != 0)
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
    if (norm.residual) {
      if (!norm.residual->y || !norm.residual->gate)
        throw std::invalid_argument("nvfp4 quantize_norm: null residual pointer");
      if (!is_aligned_16(norm.residual->y) || !is_aligned_16(norm.residual->gate))
        throw std::invalid_argument("nvfp4 quantize_norm: residual y and gate must be 16-byte aligned");
    }
  }
  const int s_stride = scale_row_stride(rows);
  auto* base = static_cast<std::uint8_t*>(memory);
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
        quantize_norm_kernel<true, true><<<rows, k_quant_threads, 0, stream>>>(args, x, begin, rows, codes, bs_u32, s2,
                                                                               cols, s_stride);
      else
        quantize_norm_kernel<true, false><<<rows, k_quant_threads, 0, stream>>>(args, x, begin, rows, codes, bs_u32, s2,
                                                                                cols, s_stride);
    } else {
      if (hadamard == k_block_elems)
        quantize_norm_kernel<false, true><<<rows, k_quant_threads, 0, stream>>>(args, x, begin, rows, codes, bs_u32, s2,
                                                                                cols, s_stride);
      else
        quantize_norm_kernel<false, false><<<rows, k_quant_threads, 0, stream>>>(args, x, begin, rows, codes, bs_u32,
                                                                                 s2, cols, s_stride);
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

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  dispatch_gemm(detail::EpilogueKind::Plain, x, w, y, {}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  dispatch_gemm(detail::EpilogueKind::Gate, x, w, nullptr, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  dispatch_gemm(detail::EpilogueKind::DualSwiGLU, x, w, y, {}, stream);
}

}

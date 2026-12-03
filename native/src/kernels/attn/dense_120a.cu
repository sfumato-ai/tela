#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"

#include <cute/arch/mma_sm120.hpp>

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace h3::attn {
namespace {

using namespace h3::attn::ptx;

static_assert(tile == 64 && head_dim == 128, "sm_120a FP4 dense attention assumes tile=64, head_dim=128");

constexpr int k_prep_warps = 8;
constexpr int k_prep_rows_per_warp = tile / k_prep_warps;
constexpr int k_sample_target = 31;
constexpr int k_fp4_row_bytes = head_dim / 2;   // 64 B per 128-dim E2M1 row
constexpr int k_fp4_k_bytes = tile * k_fp4_row_bytes;  // 4096 B per 64x128 K tile
constexpr int k_fp4_v_bytes = head_dim * (tile / 2);   // 4096 B per 128x64 V^T tile
constexpr int k_fp8_v_bytes = head_dim * tile;         // 8192 B per 128x64 E4M3 V^T tile
constexpr int k_sf_k_bytes = 2 * tile * 4;             // 512 B (2 k64 chunks x 64 rows x u32)
constexpr int k_kscale_bytes = tile * 8;               // 512 B (64 rows x float2)
constexpr int k_sf_v_bytes = head_dim * 4;             // 512 B (128 ch x u32)
constexpr int k_fp8_vt_stride = tile / 4 + 1;          // 17 u32/ch bank-conflict-free V^T transpose
constexpr int k_fp4_vt_stride = tile / 8 + 1;          // 9 u32/ch bank-conflict-free V^T transpose
constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
constexpr float k_fp8_v_max = 0.98f;
constexpr float k_nvfp4_s2_div = 6.0f * 256.0f;
constexpr float k_nvfp4_s2_min = 1e-12f;

// XOR swizzle of 16-byte chunks for 32-byte rows (2 chunks/row; 4 rows span 128B -> flip chunk every 4 rows).
__device__ __forceinline__ std::uint32_t swizzle32(int r, int c) {
  return static_cast<std::uint32_t>(r * 32 + ((c ^ ((r >> 2) & 1)) << 4));
}

__device__ __forceinline__ void cp_async16_l2(std::uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void mma_nvfp4(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                          std::uint32_t b1, std::uint32_t sfa, std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // SM120/SM121 block-scaled E2M1xE2M1 UE4M3 4X MMA (m16n8k64, tidA=0, tidB=0).
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3], sfa, sfb);
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ std::uint16_t pack_e2m1x4_hw(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint16_t out;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "mov.b16 %0, {b0, b1};\n"
      "}\n"
      : "=h"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
  return out;
#else
  (void)f0; (void)f1; (void)f2; (void)f3;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e2m1x8_hw(float f0, float f1, float f2, float f3, float f4, float f5,
                                                        float f6, float f7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t out;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
#else
  (void)f0; (void)f1; (void)f2; (void)f3; (void)f4; (void)f5; (void)f6; (void)f7;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint16_t encode_ue4m3x2_hw(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return static_cast<std::uint16_t>(out & 0x7F7Fu);
#else
  (void)a; (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ float2 decode_ue4m3x2_hw(std::uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint32_t h2_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(pair));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
#else
  (void)pair;
  __trap();
  return make_float2(0.f, 0.f);
#endif
}

__device__ __forceinline__ float4 decode_e2m1x4_hw(std::uint16_t q4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h01, h23;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "mov.b16 {b0, b1}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "}\n"
      : "=r"(h01), "=r"(h23)
      : "h"(q4));
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  return make_float4(f01.x, f01.y, f23.x, f23.y);
#else
  (void)q4;
  __trap();
  return make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}

// Quantize a 128-dim rotated row across a 32-lane warp (4 elems/lane -> 4 lanes/block-16) with optional 4/6 MSE search.
template <bool kSearch4Over6>
__device__ __forceinline__ void quantize_warp_row_nvfp4(const float (&x)[4], int lane, std::uint32_t& packed_even_out,
                                                        std::uint32_t& sf0_out, std::uint32_t& sf1_out,
                                                        float& s2_out) {
  float bmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
  float rmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 4));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 16));

  const float s2 = fmaxf(rmax * (1.f / k_nvfp4_s2_div), k_nvfp4_s2_min);
  s2_out = s2;
  const float inv_s2 = __frcp_rn(s2);
  const std::uint16_t sf64 = encode_ue4m3x2_hw(bmax * inv_s2 * (1.f / 6.f), bmax * inv_s2 * (1.f / 4.f));
  const float2 dec64 = decode_ue4m3x2_hw(sf64);
  const float eff6 = dec64.x * s2;
  const float inv6 = eff6 > 0.f ? __frcp_rn(eff6) : 0.f;
  std::uint16_t q_best = pack_e2m1x4_hw(x[0] * inv6, x[1] * inv6, x[2] * inv6, x[3] * inv6);
  std::uint32_t sf_best = static_cast<std::uint32_t>(sf64 & 0xFFu);

  if constexpr (kSearch4Over6) {
    // Keep all 32 lanes convergent across the block-16 xor shuffles (no per-block branch).
    const std::uint32_t sf4 = static_cast<std::uint32_t>(sf64 >> 8);
    const float eff4 = dec64.y * s2;
    const float inv4 = eff4 > 0.f ? __frcp_rn(eff4) : 0.f;
    const std::uint16_t q4 = pack_e2m1x4_hw(x[0] * inv4, x[1] * inv4, x[2] * inv4, x[3] * inv4);
    const float4 d6 = decode_e2m1x4_hw(q_best);
    const float4 d4 = decode_e2m1x4_hw(q4);
    const float e6_0 = d6.x * eff6 - x[0], e6_1 = d6.y * eff6 - x[1], e6_2 = d6.z * eff6 - x[2], e6_3 = d6.w * eff6 - x[3];
    const float e4_0 = d4.x * eff4 - x[0], e4_1 = d4.y * eff4 - x[1], e4_2 = d4.z * eff4 - x[2], e4_3 = d4.w * eff4 - x[3];
    float mse6 = e6_0 * e6_0 + e6_1 * e6_1 + e6_2 * e6_2 + e6_3 * e6_3;
    float mse4 = e4_0 * e4_0 + e4_1 * e4_1 + e4_2 * e4_2 + e4_3 * e4_3;
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 1);
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 2);
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 1);
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 2);
    if (sf4 != sf_best && mse4 < mse6) {
      q_best = q4;
      sf_best = sf4;
    }
  }

  const std::uint32_t lo16 = static_cast<std::uint32_t>(q_best);
  const std::uint32_t hi16 = __shfl_xor_sync(0xffffffffu, lo16, 1);
  packed_even_out = lo16 | (hi16 << 16);
  pack_nvfp4_warp_sf(sf_best, sf0_out, sf1_out);
}

template <bool FullPv>
__global__ void __launch_bounds__(k_prep_warps * 32, 4)
    sum_kv_fp4(const Source src, const std::int32_t* order, int rows, int tiles, int k_stride, DenseOperands ops) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool do_k = (src.input != Input::centred) && (k_stride <= 1 || (t % k_stride == 0));
  __shared__ float part_k[k_prep_warps][head_dim];
  __shared__ float peak_v[k_prep_warps][head_dim];
  __shared__ float part_v[FullPv ? k_prep_warps : 1][head_dim];

  float kacc[4] = {0.f, 0.f, 0.f, 0.f};
  float vtop[4] = {0.f, 0.f, 0.f, 0.f};
  float vacc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < k_prep_rows_per_warp; ++i) {
    const int r = t * tile + warp * k_prep_rows_per_warp + i;
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      if (do_k) {
        float x[4];
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
#pragma unroll
        for (int c = 0; c < 4; ++c) kacc[c] += x[c];
      }
      float v[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane), v);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        vtop[c] = fmaxf(vtop[c], fabsf(v[c]));
        if constexpr (FullPv) vacc[c] += v[c];
      }
    }
  }
  if (do_k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) part_k[warp][4 * lane + c] = kacc[c];
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    peak_v[warp][4 * lane + c] = vtop[c];
    if constexpr (FullPv) part_v[warp][4 * lane + c] = vacc[c];
  }
  __syncthreads();
  if (threadIdx.x < head_dim) {
    const std::size_t out_idx = (std::size_t(h) * tiles + t) * head_dim + threadIdx.x;
    if (do_k) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < k_prep_warps; ++w) sum += part_k[w][threadIdx.x];
      ops.k_sum[out_idx] = sum;
    }
    float most = 0.f, vsum = 0.f;
#pragma unroll
    for (int w = 0; w < k_prep_warps; ++w) {
      most = fmaxf(most, peak_v[w][threadIdx.x]);
      if constexpr (FullPv) vsum += part_v[w][threadIdx.x];
    }
    ops.v_peak[out_idx] = most;
    if constexpr (FullPv) ops.v_sum[out_idx] = vsum;
  }
}

template <bool FullPv>
__global__ void reduce_tiles_fp4(int rows, int tiles, int k_stride, bool is_centred, DenseOperands ops) {
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f, most = 0.f, vsum = 0.f;
  int sampled_rows = 0;
  if (!is_centred) {
    const int step = k_stride > 1 ? k_stride : 1;
    for (int t = 0; t < tiles; t += step) {
      ksum += ops.k_sum[(std::size_t(h) * tiles + t) * head_dim + d];
      sampled_rows += min(tile, rows - t * tile);
    }
  }
  for (int t = 0; t < tiles; ++t) {
    const std::size_t idx = (std::size_t(h) * tiles + t) * head_dim + d;
    most = fmaxf(most, ops.v_peak[idx]);
    if constexpr (FullPv) vsum += ops.v_sum[idx];
  }
  ops.k_mean[h * head_dim + d] = (is_centred || sampled_rows == 0) ? 0.f : ksum / float(sampled_rows);
  if constexpr (FullPv) {
    const float vm = rows > 0 ? vsum / float(rows) : 0.f;
    ops.v_mean[h * head_dim + d] = vm;
    ops.v_scale[h * head_dim + d] = fmaxf((most + fabsf(vm)) * (1.f / k_nvfp4_s2_div), k_nvfp4_s2_min);
  } else {
    ops.v_mean[h * head_dim + d] = 0.f;
    ops.v_scale[h * head_dim + d] = most > 0.f ? most / k_fp8_v_max : 1.f;
  }
}

template <bool FullPv>
__global__ void __launch_bounds__(k_prep_warps * 32)
    quantize_kv_fp4(const Source src, const std::int32_t* order, int rows, int tiles, DenseOperands ops) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[tile * head_dim];
    std::uint32_t vt[head_dim * k_fp8_vt_stride];
  } smem;

  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);
  const std::size_t tile_base = std::size_t(h) * tiles + t;
  const std::size_t sf_base = tile_base * (2 * tile);

  for (int i = 0; i < k_prep_rows_per_warp; ++i) {
    const int key = warp * k_prep_rows_per_warp + i;
    const int r = t * tile + key;
    const int slot = FullPv ? slot_of_fp4(key) : slot_of(key);
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      vraw = *reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane);
    }
    *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;

    rotate(x, lane);
    std::uint32_t word = 0u, sf0 = 0u, sf1 = 0u;
    float s2 = 0.f;
    quantize_warp_row_nvfp4<true>(x, lane, word, sf0, sf1, s2);
    const std::size_t at = tile_base * tile + slot;
    if ((lane & 1) == 0) *reinterpret_cast<std::uint32_t*>(ops.k + at * k_fp4_row_bytes + 2 * lane) = word;
    if (lane == 0) {
      ops.k_sf[sf_base + slot] = r < rows ? sf0 : 0u;
      ops.k_sf[sf_base + tile + slot] = r < rows ? sf1 : 0u;
      ops.k_scale[at] = r < rows ? make_float2(s2, 0.f) : make_float2(0.f, -3e38f);
    }
  }
  __syncthreads();

  const int len = min(tile, rows - t * tile);
  if constexpr (FullPv) {
    std::uint32_t vq[8];
    if (tid < head_dim) {
      const float vm = ops.v_mean[h * head_dim + tid];
      const float vs2 = ops.v_scale[h * head_dim + tid];
      const float inv_vs2 = __frcp_rn(vs2);
      std::uint32_t sf_word = 0u;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        float v[16];
        float bmax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int key = b * 16 + j;
          const float vf = key < len ? (__bfloat162float(smem.sv[key * head_dim + tid]) - vm) : 0.f;
          v[j] = vf;
          bmax = fmaxf(bmax, fabsf(vf));
        }
        const std::uint16_t sf64 = encode_ue4m3x2_hw(bmax * inv_vs2 * (1.f / 6.f), bmax * inv_vs2 * (1.f / 4.f));
        const float2 dec64 = decode_ue4m3x2_hw(sf64);
        const float eff6 = dec64.x * vs2;
        const float inv6 = eff6 > 0.f ? __frcp_rn(eff6) : 0.f;
        std::uint32_t w0 = pack_e2m1x8_hw(v[0] * inv6, v[1] * inv6, v[2] * inv6, v[3] * inv6,
                                          v[4] * inv6, v[5] * inv6, v[6] * inv6, v[7] * inv6);
        std::uint32_t w1 = pack_e2m1x8_hw(v[8] * inv6, v[9] * inv6, v[10] * inv6, v[11] * inv6,
                                          v[12] * inv6, v[13] * inv6, v[14] * inv6, v[15] * inv6);
        std::uint32_t sf_best = static_cast<std::uint32_t>(sf64 & 0xFFu);
        const std::uint32_t sf4 = static_cast<std::uint32_t>(sf64 >> 8);
        if (sf4 != sf_best) {
          const float eff4 = dec64.y * vs2;
          const float inv4 = eff4 > 0.f ? __frcp_rn(eff4) : 0.f;
          const std::uint32_t w0_4 = pack_e2m1x8_hw(v[0] * inv4, v[1] * inv4, v[2] * inv4, v[3] * inv4,
                                                    v[4] * inv4, v[5] * inv4, v[6] * inv4, v[7] * inv4);
          const std::uint32_t w1_4 = pack_e2m1x8_hw(v[8] * inv4, v[9] * inv4, v[10] * inv4, v[11] * inv4,
                                                    v[12] * inv4, v[13] * inv4, v[14] * inv4, v[15] * inv4);
          auto err_u32 = [&](std::uint32_t w, float eff, int off) {
            const float4 lo = decode_e2m1x4_hw(static_cast<std::uint16_t>(w & 0xFFFFu));
            const float4 hi = decode_e2m1x4_hw(static_cast<std::uint16_t>(w >> 16));
            const float d0 = lo.x * eff - v[off + 0], d1 = lo.y * eff - v[off + 1];
            const float d2 = lo.z * eff - v[off + 2], d3 = lo.w * eff - v[off + 3];
            const float d4 = hi.x * eff - v[off + 4], d5 = hi.y * eff - v[off + 5];
            const float d6 = hi.z * eff - v[off + 6], d7 = hi.w * eff - v[off + 7];
            return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
          };
          const float mse6 = err_u32(w0, eff6, 0) + err_u32(w1, eff6, 8);
          const float mse4 = err_u32(w0_4, eff4, 0) + err_u32(w1_4, eff4, 8);
          if (mse4 < mse6) {
            w0 = w0_4;
            w1 = w1_4;
            sf_best = sf4;
          }
        }
        vq[b * 2 + 0] = w0;
        vq[b * 2 + 1] = w1;
        sf_word |= sf_best << (8 * b);
      }
      ops.v_sf[tile_base * head_dim + tid] = sf_word;
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int g = 0; g < 8; ++g) smem.vt[tid * k_fp4_vt_stride + g] = vq[g];
    }
    __syncthreads();
    unsigned char* v_dst = static_cast<unsigned char*>(ops.v) + tile_base * k_fp4_v_bytes;
    const int ch = tid >> 1, half = tid & 1;
    const std::uint32_t* p = smem.vt + ch * k_fp4_vt_stride + half * 4;
    *reinterpret_cast<uint4*>(v_dst + ch * (tile / 2) + half * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  } else {
    std::uint32_t vq[tile / 4];
    if (tid < head_dim) {
      const float inv_s = 1.f / ops.v_scale[h * head_dim + tid];
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) {
        const int k0 = g * 4;
        const float v0 = (k0 + 0 < len ? __bfloat162float(smem.sv[(k0 + 0) * head_dim + tid]) : 0.f) * inv_s;
        const float v1 = (k0 + 1 < len ? __bfloat162float(smem.sv[(k0 + 1) * head_dim + tid]) : 0.f) * inv_s;
        const float v2 = (k0 + 2 < len ? __bfloat162float(smem.sv[(k0 + 2) * head_dim + tid]) : 0.f) * inv_s;
        const float v3 = (k0 + 3 < len ? __bfloat162float(smem.sv[(k0 + 3) * head_dim + tid]) : 0.f) * inv_s;
        vq[g] = pack_e4m3(v0, v1, v2, v3);
      }
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) smem.vt[tid * k_fp8_vt_stride + g] = vq[g];
    }
    __syncthreads();
    unsigned char* v_dst = static_cast<unsigned char*>(ops.v) + tile_base * k_fp8_v_bytes;
    const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int ch = rep * 64 + c_sub;
      const std::uint32_t* p = smem.vt + ch * k_fp8_vt_stride + q4 * 4;
      *reinterpret_cast<uint4*>(v_dst + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  }
}

template <bool FullPv, int stages>
struct SmemFp4 {
  static constexpr int v_bytes = FullPv ? k_fp4_v_bytes : k_fp8_v_bytes;
  static constexpr int stage = k_fp4_k_bytes + v_bytes;  // 8192 B (FullPv) or 12288 B (Hybrid)
  static constexpr int meta = stages * stage;
  static constexpr int per_stage = k_sf_k_bytes + k_kscale_bytes + (FullPv ? k_sf_v_bytes : 0);
  static constexpr int bytes = meta + stages * per_stage;
};

template <bool FullPv, int warps, int stages>
constexpr int min_ctas_fp4 =
    (FullPv && warps == 4 && 3 * (SmemFp4<FullPv, stages>::bytes + 1024) <= 100 * 1024)
        ? 3
        : ((2 * (SmemFp4<FullPv, stages>::bytes + 1024) <= 100 * 1024 && 2 * warps <= 8) ? 2 : 1);

struct ParamsFp4 {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads;
  __nv_bfloat16* out;
  float pv_tau;
  bool reverse_kv;
};

__device__ __forceinline__ void scores_and_scale_fp4(std::uint32_t kt, const std::uint32_t* ksf, const float2* ks,
                                                     const std::uint32_t (&qa)[2][4], const std::uint32_t (&qsfa)[2],
                                                     int lane, float (&t)[8][4], float (&top)[2]) {
  const int gid = lane >> 2;
  const int c = 2 * (lane & 3);
  const std::uint32_t b_off0 = swizzle64((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t b[2][4];
  ldsm4(b[0], kt + b_off0);
  top[0] = -3e38f;
  top[1] = -3e38f;
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int n0 = ni2 * 2, n1 = n0 + 1;
    // swizzle64(r, c ^ 2) == swizzle64(r, c) ^ 32 switches k64=0 [0..31B] <-> k64=1 [32..63B].
    ldsm4(b[1], kt + (b_off0 ^ 32u) + static_cast<std::uint32_t>(ni2 * 1024));
    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    mma_nvfp4(s0, qa[0], b[0][0], b[0][1], qsfa[0], ksf[ni2 * 16 + gid]);
    mma_nvfp4(s1, qa[0], b[0][2], b[0][3], qsfa[0], ksf[ni2 * 16 + 8 + gid]);
    if (ni2 + 1 < 4) ldsm4(b[0], kt + b_off0 + static_cast<std::uint32_t>((ni2 + 1) * 1024));
    mma_nvfp4(s0, qa[1], b[1][0], b[1][1], qsfa[1], ksf[64 + ni2 * 16 + gid]);
    mma_nvfp4(s1, qa[1], b[1][2], b[1][3], qsfa[1], ksf[64 + ni2 * 16 + 8 + gid]);

    const float4 kq0 = *reinterpret_cast<const float4*>(ks + n0 * 8 + c);
    const float v00 = fmaf(s0[0], kq0.x, kq0.y), v01 = fmaf(s0[1], kq0.z, kq0.w);
    const float v02 = fmaf(s0[2], kq0.x, kq0.y), v03 = fmaf(s0[3], kq0.z, kq0.w);
    t[n0][0] = v00; t[n0][1] = v01; t[n0][2] = v02; t[n0][3] = v03;

    const float4 kq1 = *reinterpret_cast<const float4*>(ks + n1 * 8 + c);
    const float v10 = fmaf(s1[0], kq1.x, kq1.y), v11 = fmaf(s1[1], kq1.z, kq1.w);
    const float v12 = fmaf(s1[2], kq1.x, kq1.y), v13 = fmaf(s1[3], kq1.z, kq1.w);
    t[n1][0] = v10; t[n1][1] = v11; t[n1][2] = v12; t[n1][3] = v13;

    top[0] = fmaxf(top[0], fmaxf(fmaxf(v00, v01), fmaxf(v10, v11)));
    top[1] = fmaxf(top[1], fmaxf(fmaxf(v02, v03), fmaxf(v12, v13)));
  }
}

__device__ __forceinline__ void apply_max_rescale_fp4(const float (&top)[2], const bool (&up)[2], float (&m)[2],
                                                      float (&l)[2], float (&o)[16][4]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
    m[r] = up[r] ? top[r] : m[r];
    l[r] *= alpha;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o[nt][2 * r] *= alpha;
      o[nt][2 * r + 1] *= alpha;
    }
  }
}

template <bool FullPv>
__device__ __forceinline__ bool track_max_or_skip_fp4(float (&top)[2], const float (&qs)[2], unsigned live_q,
                                                      float pv_tau, float (&m)[2], float (&l)[2], float (&o)[16][4],
                                                      [[maybe_unused]] std::uint32_t (&o16)[16][2],
                                                      [[maybe_unused]] int& acc_n) {
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    up[r] = ((live_q >> r) & 1u) && top[r] > m[r];
  }
  if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + pv_tau) ||
                               ((live_q & 2u) && top[1] > m[1] + pv_tau)))
    return false;
  if (!__any_sync(0xffffffffu, up[0] || up[1])) return true;
  if constexpr (!FullPv) {
    if (acc_n > 0) flush_f16(o16, o), acc_n = 0;
  }
  apply_max_rescale_fp4(top, up, m, l, o);
  return true;
}

template <bool FullPv>
__device__ __forceinline__ void exponentiate_fp4(float (&t)[8][4], const float (&qs)[2], const float (&m)[2],
                                                 float (&sum)[2], float (&bmax)[4]) {
  // FullPv shifts P by 2^11 = 2048 so max UE4M3 block scale is 2048/6 = 341.3 < 448, preserving P down to 2^-17.
  constexpr float k_shift = FullPv ? 11.f : 8.f;
  const float ref[2] = {k_shift - m[0], k_shift - m[1]};
  sum[0] = sum[1] = 0.f;
  bmax[0] = bmax[1] = bmax[2] = bmax[3] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int hi = nt >> 2;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = ex2(fmaf(t[nt][e], qs[e >> 1], ref[e >> 1]));
      t[nt][e] = v;
      sum[e >> 1] += v;
      if constexpr (FullPv) {
        const int bm = hi * 2 + (e >> 1);
        bmax[bm] = fmaxf(bmax[bm], v);
      }
    }
  }
}

__device__ __forceinline__ void accumulate_pv_nvfp4(const float (&p)[8][4], const float (&bmax_in)[4],
                                                    std::uint32_t sv, const std::uint32_t* vsf, int lane,
                                                    float (&o)[16][4]) {
  // Overlap first V^T ldsm4 with P block-scale reduction and E2M1 packing.
  const int gid = lane >> 2;
  const std::uint32_t v_off0 = swizzle32((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t b[2][4];
  ldsm4(b[0], sv + v_off0);

  // slot_of_fp4 places keys 8*t4+{0..7} in p[0..3] and 32+8*t4+{0..7} in p[4..7]; xor-1 pairs form 16-key blocks.
  const float m0_lo = fmaxf(bmax_in[0], __shfl_xor_sync(0xffffffffu, bmax_in[0], 1));
  const float m1_lo = fmaxf(bmax_in[1], __shfl_xor_sync(0xffffffffu, bmax_in[1], 1));
  const float m0_hi = fmaxf(bmax_in[2], __shfl_xor_sync(0xffffffffu, bmax_in[2], 1));
  const float m1_hi = fmaxf(bmax_in[3], __shfl_xor_sync(0xffffffffu, bmax_in[3], 1));

  constexpr float k_inv6 = 1.f / 6.f;
  const std::uint16_t sf_lo_pair = encode_ue4m3x2_hw(m0_lo * k_inv6, m1_lo * k_inv6);
  const std::uint16_t sf_hi_pair = encode_ue4m3x2_hw(m0_hi * k_inv6, m1_hi * k_inv6);
  const float2 dec_lo = decode_ue4m3x2_hw(sf_lo_pair);
  const float2 dec_hi = decode_ue4m3x2_hw(sf_hi_pair);
  const float inv0_lo = dec_lo.x > 0.f ? rcp_approx(dec_lo.x) : 0.f;
  const float inv1_lo = dec_lo.y > 0.f ? rcp_approx(dec_lo.y) : 0.f;
  const float inv0_hi = dec_hi.x > 0.f ? rcp_approx(dec_hi.x) : 0.f;
  const float inv1_hi = dec_hi.y > 0.f ? rcp_approx(dec_hi.y) : 0.f;

  std::uint32_t a[4];
  a[0] = pack_e2m1x8_hw(p[0][0] * inv0_lo, p[0][1] * inv0_lo, p[1][0] * inv0_lo, p[1][1] * inv0_lo,
                        p[2][0] * inv0_lo, p[2][1] * inv0_lo, p[3][0] * inv0_lo, p[3][1] * inv0_lo);
  a[1] = pack_e2m1x8_hw(p[0][2] * inv1_lo, p[0][3] * inv1_lo, p[1][2] * inv1_lo, p[1][3] * inv1_lo,
                        p[2][2] * inv1_lo, p[2][3] * inv1_lo, p[3][2] * inv1_lo, p[3][3] * inv1_lo);
  a[2] = pack_e2m1x8_hw(p[4][0] * inv0_hi, p[4][1] * inv0_hi, p[5][0] * inv0_hi, p[5][1] * inv0_hi,
                        p[6][0] * inv0_hi, p[6][1] * inv0_hi, p[7][0] * inv0_hi, p[7][1] * inv0_hi);
  a[3] = pack_e2m1x8_hw(p[4][2] * inv1_hi, p[4][3] * inv1_hi, p[5][2] * inv1_hi, p[5][3] * inv1_hi,
                        p[6][2] * inv1_hi, p[6][3] * inv1_hi, p[7][2] * inv1_hi, p[7][3] * inv1_hi);

  // Assemble sfa for sf_a_row(lane) = (lane>>2) + (lane&1)*8 via one xor-2 swap between {blk0,blk2} and {blk1,blk3}.
  const std::uint32_t my_lo = (lane & 1) ? static_cast<std::uint32_t>(sf_lo_pair >> 8)
                                         : static_cast<std::uint32_t>(sf_lo_pair & 0xFFu);
  const std::uint32_t my_hi = (lane & 1) ? static_cast<std::uint32_t>(sf_hi_pair >> 8)
                                         : static_cast<std::uint32_t>(sf_hi_pair & 0xFFu);
  const std::uint32_t peer_lo = __shfl_xor_sync(0xffffffffu, my_lo, 2);
  const std::uint32_t peer_hi = __shfl_xor_sync(0xffffffffu, my_hi, 2);
  const std::uint32_t b0 = (lane & 2) ? peer_lo : my_lo;
  const std::uint32_t b1 = (lane & 2) ? my_lo : peer_lo;
  const std::uint32_t b2 = (lane & 2) ? peer_hi : my_hi;
  const std::uint32_t b3 = (lane & 2) ? my_hi : peer_hi;
  const std::uint32_t sfa = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

#pragma unroll
  for (int nt2 = 0; nt2 < 8; ++nt2) {
    const int cur = nt2 & 1;
    if (nt2 + 1 < 8) ldsm4(b[cur ^ 1], sv + v_off0 + static_cast<std::uint32_t>((nt2 + 1) * 512));
    mma_nvfp4(o[nt2 * 2], a, b[cur][0], b[cur][1], sfa, vsf[nt2 * 16 + gid]);
    mma_nvfp4(o[nt2 * 2 + 1], a, b[cur][2], b[cur][3], sfa, vsf[nt2 * 16 + 8 + gid]);
  }
}

__device__ __forceinline__ void accumulate_pv_fp8(const float (&p)[8][4], std::uint32_t sv, int lane,
                                                  std::uint32_t (&o16)[16][2]) {
  std::uint32_t a[2][4];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int n = 4 * kk;
    a[kk][0] = pack_e4m3(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
    a[kk][1] = pack_e4m3(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
    a[kk][2] = pack_e4m3(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
    a[kk][3] = pack_e4m3(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
  }
  std::uint32_t b[2][4];
  ldsm4(b[0], sv + swizzle64(lane & 7, lane >> 3));
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < 16) ldsm4(b[cur ^ 1], sv + swizzle64((nt + 1) * 8 + (lane & 7), lane >> 3));
    mma_e4m3_f16(o16[nt], a[0], b[cur][0], b[cur][1]);
    mma_e4m3_f16(o16[nt], a[1], b[cur][2], b[cur][3]);
  }
}

template <bool FullPv, int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas_fp4<FullPv, warps, stages>))
    attend_dense_fp4(const ParamsFp4 p) {
  using S = SmemFp4<FullPv, stages>;
  constexpr int threads = warps * 32;
  constexpr int block_rows = warps * 16;
  constexpr int k_q_warp_bytes = 16 * k_fp4_row_bytes + 2 * 16 * 4 + 16 * 4;  // 1216 B/warp
  static_assert(S::bytes >= warps * k_q_warp_bytes, "Q prologue smem must fit inside K/V stage smem");
  static_assert(S::bytes <= 99 * 1024, "SMEM exceeds RTX 5080 99 KB opt-in limit");

  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
  const std::uint32_t base = to_smem(smem);

  std::uint32_t qa[2][4];
  std::uint32_t qsfa[2];
  float qs[2];
  bool any_query = false;
  {
    unsigned char* q4 = smem + warp * k_q_warp_bytes;
    auto* qsfa_s = reinterpret_cast<std::uint32_t*>(q4 + 16 * k_fp4_row_bytes);
    auto* qscale = reinterpret_cast<float*>(qsfa_s + 32);

    if (p.ops.q) {
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i;
        std::uint32_t word = 0u, sf0 = 0u, sf1 = 0u;
        float qs_i = -1.f;
        if (r < p.rows) {
          const std::size_t q_row = std::size_t(h) * p.rows + r;
          qs_i = p.ops.q_scale[q_row];
          if (qs_i >= 0.f) {
            any_query = true;
            if ((lane & 1) == 0) word = *reinterpret_cast<const std::uint32_t*>(p.ops.q + q_row * k_fp4_row_bytes + 2 * lane);
            if (lane == 0) {
              sf0 = p.ops.q_sf[q_row * 2 + 0];
              sf1 = p.ops.q_sf[q_row * 2 + 1];
            }
          }
        }
        if ((lane & 1) == 0)
          *reinterpret_cast<std::uint32_t*>(q4 + swizzle64(i, lane >> 3) + 4 * ((lane >> 1) & 3)) = word;
        if (lane == 0) {
          qsfa_s[i] = sf0;
          qsfa_s[16 + i] = sf1;
          qscale[i] = qs_i;
        }
      }
    } else {
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i, e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        const bool active = (e >= 0 && e < p.src.queries);
        if (active) {
          any_query = true;
          load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
        }
        rotate(x, lane);
        std::uint32_t word = 0u, sf0 = 0u, sf1 = 0u;
        float s2 = 0.f;
        quantize_warp_row_nvfp4<false>(x, lane, word, sf0, sf1, s2);
        if ((lane & 1) == 0)
          *reinterpret_cast<std::uint32_t*>(q4 + swizzle64(i, lane >> 3) + 4 * ((lane >> 1) & 3)) = word;
        if (lane == 0) {
          qsfa_s[i] = active ? sf0 : 0u;
          qsfa_s[16 + i] = active ? sf1 : 0u;
          qscale[i] = active ? s2 * k_scale_log2 : -1.f;
        }
      }
    }
    __syncwarp();
    const std::uint32_t a_off0 = swizzle64(lane & 15, lane >> 4);
    ldsm4(qa[0], to_smem(q4) + a_off0);
    ldsm4(qa[1], to_smem(q4) + (a_off0 ^ 32u));
    const int sfa_row = gid + (lane & 1) * 8;
    qsfa[0] = qsfa_s[sfa_row];
    qsfa[1] = qsfa_s[16 + sfa_row];
    qs[0] = qscale[gid];
    qs[1] = qscale[gid + 8];
  }
  const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
  qs[0] = fmaxf(qs[0], 0.f);
  qs[1] = fmaxf(qs[1], 0.f);
  if (!__syncthreads_or(any_query)) return;

  const char* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * k_fp4_k_bytes;
  const char* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * S::v_bytes;
  const std::uint32_t* ksfg = p.ops.k_sf + std::size_t(h) * p.tiles * (2 * tile);
  const float2* ksg = p.ops.k_scale + std::size_t(h) * p.tiles * tile;
  const std::uint32_t* vsfg = FullPv ? (p.ops.v_sf + std::size_t(h) * p.tiles * head_dim) : nullptr;

  const std::ptrdiff_t start_tile = p.reverse_kv ? (p.tiles - 1) : 0;
  const std::ptrdiff_t step_dir = p.reverse_kv ? -1 : 1;
  const char* ksrc = kg + start_tile * k_fp4_k_bytes + 16 * tid;
  const char* vsrc = vg + start_tile * S::v_bytes + 16 * tid;
  ksfg += start_tile * (2 * tile);
  ksg += start_tile * tile;
  if constexpr (FullPv) vsfg += start_tile * head_dim;

  const std::uint32_t kdst = swizzle64(tid >> 2, tid & 3);
  const std::uint32_t vdst =
      k_fp4_k_bytes + (FullPv ? swizzle32(tid >> 1, tid & 1) : swizzle64(tid >> 2, tid & 3));

  auto issue = [&](int slot) {
    const std::uint32_t st = base + static_cast<std::uint32_t>(slot * S::stage);
    const std::uint32_t meta = base + static_cast<std::uint32_t>(S::meta + slot * S::per_stage);

    if constexpr (threads == 384 && FullPv) {
      // 12-warp CTA: threads 0..255 load K then V; threads 256..351 load k_sf/k_scale/v_sf in parallel (2 cp.async/thread).
      if (tid < 256) {
        cp_async16_l2(st + kdst, ksrc);
        cp_async16_l2(st + vdst, vsrc);
      } else if (tid < 288) {
        const int idx = tid - 256;
        cp_async16_l2(meta + static_cast<std::uint32_t>(idx * 16), ksfg + idx * 4);
      } else if (tid < 320) {
        const int idx = tid - 288;
        cp_async16_l2(meta + static_cast<std::uint32_t>(k_sf_k_bytes + idx * 16), ksg + idx * 2);
      } else if (tid < 352) {
        const int idx = tid - 320;
        cp_async16_l2(meta + static_cast<std::uint32_t>(k_sf_k_bytes + k_kscale_bytes + idx * 16), vsfg + idx * 4);
      }
    } else {
      constexpr int kc = k_fp4_k_bytes / 16;  // 256
      constexpr int vc = S::v_bytes / 16;     // 256 (FullPv) or 512 (Hybrid)
      static_assert(threads == 128 || threads == 256, "4-warp or 8-warp copy loop assumes 128 or 256 threads");
#pragma unroll
      for (int n = 0; n < kc / threads; ++n)
        cp_async16_l2(st + kdst + static_cast<std::uint32_t>(16 * threads * n), ksrc + 16 * threads * n);
#pragma unroll
      for (int n = 0; n < vc / threads; ++n)
        cp_async16_l2(st + vdst + static_cast<std::uint32_t>(16 * threads * n), vsrc + 16 * threads * n);
      if (tid < 32) {
        cp_async16_l2(meta + static_cast<std::uint32_t>(tid * 16), ksfg + tid * 4);
      } else if (tid < 64) {
        const int idx = tid - 32;
        cp_async16_l2(meta + static_cast<std::uint32_t>(k_sf_k_bytes + idx * 16), ksg + idx * 2);
      } else if constexpr (FullPv) {
        if (tid < 96) {
          const int idx = tid - 64;
          cp_async16_l2(meta + static_cast<std::uint32_t>(k_sf_k_bytes + k_kscale_bytes + idx * 16), vsfg + idx * 4);
        }
      }
    }
    ksrc += step_dir * k_fp4_k_bytes;
    vsrc += step_dir * S::v_bytes;
    ksfg += step_dir * (2 * tile);
    ksg += step_dir * tile;
    if constexpr (FullPv) vsfg += step_dir * head_dim;
  };

  float o[16][4];
  std::uint32_t o16[16][2];
  int acc_n = 0;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    if constexpr (!FullPv) o16[nt][0] = o16[nt][1] = 0u;
  }
  const float neg_inf = __uint_as_float(0xff800000u);
  float m[2] = {neg_inf, neg_inf}, l[2] = {0.f, 0.f};

#pragma unroll
  for (int j = 0; j < stages - 1; ++j) {
    if (j < p.tiles) issue(j);
    cp_commit();
  }
  int slot = 0, next = stages - 1;
  for (int j = 0; j < p.tiles; ++j) {
    cp_wait<stages - 2>();
    __syncthreads();
    if (j + stages - 1 < p.tiles) issue(next);
    cp_commit();
    next = (next + 1 == stages) ? 0 : (next + 1);

    const std::uint32_t kt = base + static_cast<std::uint32_t>(slot * S::stage);
    const unsigned char* meta = smem + S::meta + slot * S::per_stage;
    const auto* ksf = reinterpret_cast<const std::uint32_t*>(meta);
    const auto* ks = reinterpret_cast<const float2*>(meta + k_sf_k_bytes);
    const auto* vsf = reinterpret_cast<const std::uint32_t*>(meta + k_sf_k_bytes + k_kscale_bytes);

    float t[8][4], top[2], sum[2], bmax[4];
    scores_and_scale_fp4(kt, ksf, ks, qa, qsfa, lane, t, top);
    if (track_max_or_skip_fp4<FullPv>(top, qs, live_q, p.pv_tau, m, l, o, o16, acc_n)) {
      exponentiate_fp4<FullPv>(t, qs, m, sum, bmax);
      l[0] += sum[0];
      l[1] += sum[1];
      if constexpr (FullPv) {
        accumulate_pv_nvfp4(t, bmax, kt + k_fp4_k_bytes, vsf, lane, o);
      } else {
        accumulate_pv_fp8(t, kt + k_fp4_k_bytes, lane, o16);
        if (++acc_n == 4) {
          flush_f16(o16, o);
          acc_n = 0;
        }
      }
    }
    slot = (slot + 1 == stages) ? 0 : (slot + 1);
  }
  cp_wait<0>();
  if constexpr (!FullPv) {
    if (acc_n > 0) flush_f16(o16, o);
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = row0 + gid + 8 * rr;
    const int e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
    if (e < 0 || e >= p.src.queries) continue;
    const float inv = 1.f / l[rr];
    __nv_bfloat16* dst = p.out + std::size_t(e) * (p.heads * head_dim) + h * head_dim + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = nt * 8 + 2 * t4;
      const float2 vs = *reinterpret_cast<const float2*>(p.ops.v_scale + h * head_dim + d);
      float o0 = o[nt][2 * rr] * inv * vs.x;
      float o1 = o[nt][2 * rr + 1] * inv * vs.y;
      if constexpr (FullPv) {
        if (p.ops.v_mean) {
          const float2 vm = *reinterpret_cast<const float2*>(p.ops.v_mean + h * head_dim + d);
          o0 += vm.x;
          o1 += vm.y;
        }
      }
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) = __floats2bfloat162_rn(o0, o1);
    }
  }
}

void check_sm120_attn_device() {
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
    throw std::runtime_error("dense attention mma_fp4 requires Blackwell sm_120 or sm_121, got sm_" +
                             std::to_string(cc));
  }
}

template <bool FullPv, int warps, int stages>
void launch_fp4(const ParamsFp4& p, cudaStream_t stream) {
  constexpr int bytes = SmemFp4<FullPv, stages>::bytes;
  configure_smem<attend_dense_fp4<FullPv, warps, stages>>(bytes);
  const dim3 grid((p.rows + warps * 16 - 1) / (warps * 16), p.heads);
  attend_dense_fp4<FullPv, warps, stages><<<grid, warps * 32, bytes, stream>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

template <bool FullPv>
void dispatch_fp4(const ParamsFp4& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 42: return launch_fp4<FullPv, 4, 2>(p, stream);
    case 43: return launch_fp4<FullPv, 4, 3>(p, stream);
    case 83: return launch_fp4<FullPv, 8, 3>(p, stream);
    case 123:
      if constexpr (FullPv) return launch_fp4<FullPv, 12, 3>(p, stream);
      return launch_fp4<FullPv, 8, 3>(p, stream);
    case 122:
      if constexpr (FullPv) return launch_fp4<FullPv, 12, 2>(p, stream);
      return launch_fp4<FullPv, 8, 3>(p, stream);
  }
  throw std::runtime_error("dense FP4 attention: no kernel for " + std::to_string(shape.warps) + " warps x " +
                           std::to_string(shape.stages) + " stages");
}

}  // namespace

Shape pick_shape_fp4(const Device& device, bool full_pv) {
  if (full_pv) {
    // 4x3 runs 3 independent CTAs/SM (12 warps/SM, 87.6 KB SMEM <= 99 KB, <=168 regs, 0 spills), beating 12x3 on RTX 5080.
    return device.smem_per_sm >= SmemFp4<true, 3>::bytes + 1024 ? Shape{4, 3} : Shape{4, 2};
  }
  return device.smem_per_sm >= SmemFp4<false, 3>::bytes + 1024 ? Shape{8, 3} : Shape{4, 3};
}

void prepare_dense_fp4(bool full_pv, const Source& src, const std::int32_t* order, int rows, int heads,
                       const DenseOperands& ops, cudaStream_t stream) {
  check_sm120_attn_device();
  if (rows <= 0 || heads <= 0) throw std::invalid_argument("prepare_dense_fp4: invalid rows or heads");
  if (!order || !ops.k || !ops.v || !ops.k_scale || !ops.k_sf || !ops.k_mean || !ops.v_scale || !ops.v_peak ||
      !ops.k_sum || (full_pv && (!ops.v_sf || !ops.v_sum || !ops.v_mean)))
    throw std::invalid_argument("prepare_dense_fp4: null operand pointer");

  const int tiles = div_up(rows, tile);
  const int k_stride = tiles > k_sample_target ? std::max(1, tiles / k_sample_target) : 1;
  const dim3 grid(heads, tiles);
  auto launch = [&]<bool FullPv>() {
    sum_kv_fp4<FullPv><<<grid, k_prep_warps * 32, 0, stream>>>(src, order, rows, tiles, k_stride, ops);
    CUDA_CHECK(cudaGetLastError());
    reduce_tiles_fp4<FullPv><<<heads, head_dim, 0, stream>>>(rows, tiles, k_stride, src.input == Input::centred, ops);
    CUDA_CHECK(cudaGetLastError());
    quantize_kv_fp4<FullPv><<<grid, k_prep_warps * 32, 0, stream>>>(src, order, rows, tiles, ops);
    CUDA_CHECK(cudaGetLastError());
  };
  if (full_pv) launch.template operator()<true>();
  else launch.template operator()<false>();
}

void run_dense_fp4(bool full_pv, const Source& src, const std::int32_t* order, int rows, int heads,
                   const DenseOperands& ops, Shape shape, __nv_bfloat16* out, cudaStream_t stream) {
  check_sm120_attn_device();
  if (rows <= 0 || heads <= 0) throw std::invalid_argument("run_dense_fp4: invalid rows or heads");
  if (!order || !out || !ops.k || !ops.v || !ops.k_scale || !ops.k_sf || !ops.v_scale || (full_pv && !ops.v_sf))
    throw std::invalid_argument("run_dense_fp4: null operand pointer");

  static const std::optional<float> env_pv_tau = env::floating("H3_ATTN_PV_TAU");
  const float pv_tau = env_pv_tau.value_or(-11.0f);
  const ParamsFp4 params{src, order, ops, rows, div_up(rows, tile), heads, out, pv_tau, true};
  if (full_pv) dispatch_fp4<true>(params, shape, stream);
  else dispatch_fp4<false>(params, shape, stream);
}

}  // namespace h3::attn

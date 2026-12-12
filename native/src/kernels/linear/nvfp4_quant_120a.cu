#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL) && \
    !(defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
#error "nvfp4_quant_120a.cu must be compiled with sm_120a or sm_120f"
#endif

#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/linear/nvfp4_quant_common.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tela::linear::nvfp4::detail {
namespace {

using int4::detail::rcp_approx;

template <bool kHadamard16, int kThreads, int kBlocksPerThread, bool kWriteSwiglu>
__global__ void __launch_bounds__(kThreads,
                                  kBlocksPerThread == 1 ? (kThreads <= 256 ? 4 : (kThreads <= 352 ? 3 : 2))
                                                        : (kThreads <= 448 ? 2 : 1))
    quantize_activations_fast_120a_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ smooth_scale,
                                          __nv_bfloat16* __restrict__ swiglu_out, std::uint8_t* __restrict__ codes,
                                          std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2,
                                          int rows, int cols, int s_stride) {
  __shared__ float smem[kThreads / 32];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  kernels::pdl_wait();

  if constexpr (kBlocksPerThread == 1) {
    float v[16];
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      load_block16<kHadamard16, kWriteSwiglu>(input, x, smooth_scale, swiglu_out, row, tid * 16, cols, pf, v);
      row_max = block16_amax(v, row_max);
    }
    const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem));
    kernels::pdl_launch_dependents();
    if (tid == 0) row_scale_2[row] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16_4over6(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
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
  const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem));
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
        sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
      }
      store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
    }
  }
}

template <bool HasResidual, bool kHadamard16, int kThreads, int kBlocksPerThread, bool kWriteNormOut>
__global__ void __launch_bounds__(kThreads,
                                  kBlocksPerThread == 1 ? (kThreads <= 256 ? 3 : (kThreads <= 352 ? 2 : 1))
                                                        : (kThreads <= 448 ? 2 : 1))
    quantize_norm_fast_120a_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ smooth_scale,
                                   __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                                   std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                                   float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem0[kThreads / 32], smem1[kThreads / 32];
  __shared__ int s_mod;
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

  if (tid == 0) s_mod = norm::find_mod(a.ranges, a.count, a.row_mod, begin + index);
  if constexpr (HasResidual) __syncthreads();
  kernels::pdl_wait();

  auto make_nr = [&]() {
    const std::size_t base = std::size_t(begin + index) * cols;
    const std::size_t m_off = std::size_t(s_mod) * a.stride;
    return NormRow{x + base, HasResidual ? (a.y + base) : nullptr, a.shift + m_off, a.scale + m_off,
                   HasResidual ? (a.gate + m_off) : nullptr};
  };

  if constexpr (kBlocksPerThread == 1) {
    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;
    if (tid < blocks_per_row) {
      if constexpr (HasResidual) {
        sum_sq = load_x_residual_raw16<true>(make_nr(), tid * 16, pf, r0, r1);
      } else {
        const NormRow nr_x{x + std::size_t(begin + index) * cols, nullptr, nullptr, nullptr, nullptr};
        sum_sq = load_x_residual_raw16<false>(nr_x, tid * 16, pf, r0, r1);
      }
    }
    const float inv_rms =
        rsqrtf(kernels::block_reduce_sum<kThreads, false>(sum_sq, smem0) / static_cast<float>(cols) + a.eps);
    float v[16];
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
      norm_raw16<kHadamard16, kWriteNormOut>(a, make_nr(), smooth_scale, norm_row, tid * 16, inv_rms, r0, r1, v);
      row_max = block16_amax(v);
    }
    const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem1));
    kernels::pdl_launch_dependents();
    if (tid == 0) row_scale_2[index] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row)
              ? quantize_block16_4over6(v, s2, codes + std::size_t(index) * (cols >> 1) + tid * 8)
              : std::uint8_t(0u);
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
      if constexpr (HasResidual) {
        sum_sq += load_x_residual_raw16<true>(make_nr(), b * 16, pf, cached[p][0], cached[p][1]);
      } else {
        const NormRow nr_x{x + std::size_t(begin + index) * cols, nullptr, nullptr, nullptr, nullptr};
        sum_sq += load_x_residual_raw16<false>(nr_x, b * 16, pf, cached[p][0], cached[p][1]);
      }
    }
  }
  const float inv_rms =
      rsqrtf(kernels::block_reduce_sum<kThreads, false>(sum_sq, smem0) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
  const NormRow nr = make_nr();
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
      float v[16];
      norm_raw16<kHadamard16, kWriteNormOut, true>(a, nr, smooth_scale, norm_row, b * 16, inv_rms, cached[p][0],
                                                   cached[p][1], v);
      row_max = block16_amax(v, row_max);
    }
  }
  const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem1));
  kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[index] = s2;

  std::uint8_t* row_codes = codes + std::size_t(index) * (cols >> 1);
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < b_loop) {
      std::uint8_t sf = 0u;
      if (b < blocks_per_row) {
        float v[16], a0[8], c0[8];
        unpack_bf16(cached[p][0], a0);
        unpack_bf16(cached[p][1], c0);
        apply_smooth_hadamard16<kHadamard16>(a0, c0, smooth_scale, b * 16, v);
        sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
      }
      store_packed_sf4(sf, b, k64_blocks, index, rows, s_stride, packed_sfs);
    }
  }
}

template <bool HasResidual, bool kHadamard16, int kThreads, bool kWriteNormOut>
__global__ void __launch_bounds__(kThreads, kThreads <= 256 ? 3 : 2)
    quantize_norm_mxfp8_fast_120a_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ smooth_scale,
                                         __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                                         std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ packed_sfs,
                                         int cols, int s_stride) {
  __shared__ float smem[kThreads / 32];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks16 = cols / k_block_elems;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b16_loop = (k64_blocks2 * 2 + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * cols;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  kernels::pdl_wait();

  uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
  const float sum_sq = (tid < blocks16) ? load_x_residual_raw16<HasResidual>(nr, tid * 16, pf, r0, r1) : 0.0f;
  const float inv_rms =
      rsqrtf(kernels::block_reduce_sum<kThreads, false>(sum_sq, smem) / static_cast<float>(cols) + a.eps);
  kernels::pdl_launch_dependents();

  if (tid < b16_loop) {
    float v[16];
    float b16_max = 0.0f;
    if (tid < blocks16) {
      norm_raw16<kHadamard16, kWriteNormOut>(a, nr, smooth_scale, norm_row, tid * 16, inv_rms, r0, r1, v);
      b16_max = block16_amax(v);
    }
    const float b32_max = fmaxf(b16_max, __shfl_xor_sync(k_all_lanes, b16_max, 1));
    std::uint8_t sf = 127u;
    if (tid < blocks16) {
      if (b32_max > 0.0f) {
        sf = encode_ue8m0_ceil(fmaxf(b32_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
        const float inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
        const uint4 p = pack_e4m3_16(v, inv);
        l2::store_f32x4_cs(reinterpret_cast<float*>(row_codes + tid * 16), *reinterpret_cast<const float4*>(&p));
      } else {
        l2::store_f32x4_cs(reinterpret_cast<float*>(row_codes + tid * 16), make_float4(0.f, 0.f, 0.f, 0.f));
      }
    }
    store_packed_sf2_from16(sf, tid, k64_blocks2, index, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16, bool HasNorm, bool HasResidual, bool EmitNorm>
__global__ void __launch_bounds__(256, 3)
    fused_nvfp4_lora_down_r32_120a_kernel(__nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ smooth_scale,
                                          const __nv_bfloat16* __restrict__ l_down,
                                          std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                                          float* __restrict__ row_scale_2, __nv_bfloat16* __restrict__ t_out,
                                          NormArgs norm_a, int begin, int rows, int cols, int s_stride,
                                          __nv_bfloat16* __restrict__ norm_out) {
  using namespace int4::detail;
  constexpr int kRows = 16, kR = 32, kBKQ = 256;
  const int num_tiles = (rows + kRows - 1) / kRows;
  if (int(blockIdx.x) >= num_tiles) return;

  __shared__ __nv_bfloat16 sX[4][kRows * 64];
  __shared__ __nv_bfloat16 sL[4][kR * 64];

  const int tid = int(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int wk = wid >> 2, wn = wid & 3;
  const int num_g = cols / kBKQ;

  const int h_x = lane >> 3, c_x = (lane & 7) << 3;
  const int b_half = lane >> 4, b16 = lane & 15;
  const int q_row = wid + b_half * 8;
  const int q_b = b16 >> 2, c_b = (b16 & 3) * 16;
  const int a_r = lane & 15, a_c = (lane >> 4) << 3;
  const int b_r = wn * 8 + (lane & 7), b_c = ((lane >> 3) & 1) << 3;
  const int l_r = tid >> 3, l_c = (tid & 7) << 3;
  const int gid = lane >> 2, t4 = lane & 3, c0 = wn * 8 + t4 * 2;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  auto apply_norm8 = [&](uint4 raw, int col, std::size_t moff, float inv_rms, const float (&wv)[8]) -> uint4 {
    float vf[8];
    unpack_bf16(raw, vf);
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(norm_a.scale + moff + col));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(norm_a.scale + moff + col + 4));
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(norm_a.shift + moff + col));
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(norm_a.shift + moff + col + 4));
    vf[0] = fmaf(vf[0] * inv_rms * wv[0], 1.f + sc0.x, sh0.x);
    vf[1] = fmaf(vf[1] * inv_rms * wv[1], 1.f + sc0.y, sh0.y);
    vf[2] = fmaf(vf[2] * inv_rms * wv[2], 1.f + sc0.z, sh0.z);
    vf[3] = fmaf(vf[3] * inv_rms * wv[3], 1.f + sc0.w, sh0.w);
    vf[4] = fmaf(vf[4] * inv_rms * wv[4], 1.f + sc1.x, sh1.x);
    vf[5] = fmaf(vf[5] * inv_rms * wv[5], 1.f + sc1.y, sh1.y);
    vf[6] = fmaf(vf[6] * inv_rms * wv[6], 1.f + sc1.z, sh1.z);
    vf[7] = fmaf(vf[7] * inv_rms * wv[7], 1.f + sc1.w, sh1.w);
    uint4 out_u;
    pack_bf16_8(vf, out_u);
    return out_u;
  };

  kernels::pdl_wait();

  for (int tile = int(blockIdx.x); tile < num_tiles; tile += int(gridDim.x)) {
    const int bm = tile * kRows;
    const int lrow0 = bm + wid, lrow1 = bm + wid + 8;
    const bool valid0 = lrow0 < rows, valid1 = lrow1 < rows;
    const int grow0 = HasNorm ? (begin + (valid0 ? lrow0 : 0)) : (valid0 ? lrow0 : 0);
    const int grow1 = HasNorm ? (begin + (valid1 ? lrow1 : 0)) : (valid1 ? lrow1 : 0);
    const std::size_t roff0 = std::size_t(grow0) * cols;
    const std::size_t roff1 = std::size_t(grow1) * cols;

    std::size_t mod_off0 = 0, mod_off1 = 0;
    float inv_rms0 = 0.f, inv_rms1 = 0.f;
    if constexpr (HasNorm) {
      int m0 = 0, m1 = 0;
      if (lane == 0) {
        if (valid0) m0 = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, grow0);
        if (valid1) m1 = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, grow1);
      }
      mod_off0 = std::size_t(__shfl_sync(k_all_lanes, m0, 0)) * norm_a.stride;
      mod_off1 = std::size_t(__shfl_sync(k_all_lanes, m1, 0)) * norm_a.stride;
      float sum0 = 0.f, sum1 = 0.f;
      for (int g = 0; g < num_g; ++g) {
        const int col = g * kBKQ + lane * 8;
        uint4 raw0 = valid0 ? l2::ld_kv<l2::Evict::last>(x + roff0 + col, pl) : make_uint4(0, 0, 0, 0);
        uint4 raw1 = valid1 ? l2::ld_kv<l2::Evict::last>(x + roff1 + col, pl) : make_uint4(0, 0, 0, 0);
        auto accum_row = [&](bool valid, std::size_t roff, std::size_t moff, uint4 raw, float& sum) {
          if (!valid) return;
          float vf[8];
          unpack_bf16(raw, vf);
          if constexpr (HasResidual) {
            float yv[8];
            unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(norm_a.y + roff + col, pf), yv);
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm_a.gate + moff + col));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm_a.gate + moff + col + 4));
            vf[0] = fmaf(yv[0], g0.x, vf[0]); vf[1] = fmaf(yv[1], g0.y, vf[1]);
            vf[2] = fmaf(yv[2], g0.z, vf[2]); vf[3] = fmaf(yv[3], g0.w, vf[3]);
            vf[4] = fmaf(yv[4], g1.x, vf[4]); vf[5] = fmaf(yv[5], g1.y, vf[5]);
            vf[6] = fmaf(yv[6], g1.z, vf[6]); vf[7] = fmaf(yv[7], g1.w, vf[7]);
            pack_bf16_8(vf, raw);
            l2::st16<l2::Evict::last>(x + roff + col, raw, pl);
            unpack_bf16(raw, vf);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) sum = fmaf(vf[j], vf[j], sum);
        };
        accum_row(valid0, roff0, mod_off0, raw0, sum0);
        accum_row(valid1, roff1, mod_off1, raw1, sum1);
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum0 += __shfl_xor_sync(k_all_lanes, sum0, mask);
        sum1 += __shfl_xor_sync(k_all_lanes, sum1, mask);
      }
      inv_rms0 = valid0 ? rsqrtf(sum0 / float(cols) + norm_a.eps) : 0.f;
      inv_rms1 = valid1 ? rsqrtf(sum1 / float(cols) + norm_a.eps) : 0.f;
    }

    const int q_lrow = (b_half == 0) ? lrow0 : lrow1;
    const bool q_valid = (b_half == 0) ? valid0 : valid1;
    float row_max0 = 0.f, row_max1 = 0.f, row_max_q = 0.f;
    for (int g = 0; g < num_g; ++g) {
      const int k0 = g * kBKQ;
      const int col = k0 + lane * 8;
      uint4 raw0 = valid0 ? l2::ld_kv<l2::Evict::last>(x + roff0 + col, pl) : make_uint4(0, 0, 0, 0);
      uint4 raw1 = valid1 ? l2::ld_kv<l2::Evict::last>(x + roff1 + col, pl) : make_uint4(0, 0, 0, 0);
      if constexpr (HasNorm) {
        float wv[8];
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(norm_a.weight + col)), wv);
        if (valid0) {
          raw0 = apply_norm8(raw0, col, mod_off0, inv_rms0, wv);
          if constexpr (EmitNorm) l2::st16<l2::Evict::last>(norm_out + std::size_t(lrow0) * cols + col, raw0, pl);
        }
        if (valid1) {
          raw1 = apply_norm8(raw1, col, mod_off1, inv_rms1, wv);
          if constexpr (EmitNorm) l2::st16<l2::Evict::last>(norm_out + std::size_t(lrow1) * cols + col, raw1, pl);
        }
      }
      if constexpr (!kHadamard16) {
        float inv_sm[8];
        if (smooth_scale) {
          float sm[8];
          unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col)), sm);
#pragma unroll
          for (int j = 0; j < 8; ++j) inv_sm[j] = rcp_approx(sm[j]);
        }
        if (valid0) {
          float vf[8];
          unpack_bf16(raw0, vf);
#pragma unroll
          for (int j = 0; j < 8; ++j) row_max0 = fmaxf(row_max0, fabsf(smooth_scale ? (vf[j] * inv_sm[j]) : vf[j]));
        }
        if (valid1) {
          float vf[8];
          unpack_bf16(raw1, vf);
#pragma unroll
          for (int j = 0; j < 8; ++j) row_max1 = fmaxf(row_max1, fabsf(smooth_scale ? (vf[j] * inv_sm[j]) : vf[j]));
        }
      } else {
        *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(wid, c_x)]) = raw0;
        *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(wid + 8, c_x)]) = raw1;
        __syncwarp();
        if (q_valid) {
          float a0[8], a1[8], v[16];
          unpack_bf16(*reinterpret_cast<const uint4*>(&sX[q_b][swz_bf16_64(q_row, c_b)]), a0);
          unpack_bf16(*reinterpret_cast<const uint4*>(&sX[q_b][swz_bf16_64(q_row, c_b + 8)]), a1);
          apply_smooth_hadamard16<true>(a0, a1, smooth_scale, k0 + b16 * 16, v);
          row_max_q = block16_amax(v, row_max_q);
        }
        __syncwarp();
      }
    }

    float s2_q = 0.f;
    if constexpr (!kHadamard16) {
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(k_all_lanes, row_max0, mask));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(k_all_lanes, row_max1, mask));
      }
      s2_q = global_scale_from_amax((b_half == 0) ? row_max0 : row_max1);
    } else {
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1)
        row_max_q = fmaxf(row_max_q, __shfl_xor_sync(k_all_lanes, row_max_q, mask));
      s2_q = global_scale_from_amax(row_max_q);
    }
    if (lane == 0 && valid0) row_scale_2[lrow0] = s2_q;
    if (lane == 16 && valid1) row_scale_2[lrow1] = s2_q;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    std::uint8_t* row_codes_q = q_valid ? (codes + std::size_t(q_lrow) * (cols >> 1)) : nullptr;

    for (int g = 0; g < num_g; ++g) {
      const int k0 = g * kBKQ;
      const int col = k0 + lane * 8;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        l2::cp_async16<l2::Evict::last>(&sL[q][swz_bf16_64(l_r, l_c)],
                                        l_down + std::size_t(l_r) * cols + k0 + q * 64 + l_c, pl);
      cp_async_commit();

      uint4 raw0 = make_uint4(0, 0, 0, 0), raw1 = make_uint4(0, 0, 0, 0);
      if constexpr (HasNorm && EmitNorm) {
        if (valid0) raw0 = l2::ld_kv<l2::Evict::first>(norm_out + std::size_t(lrow0) * cols + col, pf);
        if (valid1) raw1 = l2::ld_kv<l2::Evict::first>(norm_out + std::size_t(lrow1) * cols + col, pf);
      } else {
        if (valid0) raw0 = l2::ld_kv<l2::Evict::first>(x + roff0 + col, pf);
        if (valid1) raw1 = l2::ld_kv<l2::Evict::first>(x + roff1 + col, pf);
        if constexpr (HasNorm) {
          float wv[8];
          unpack_bf16(__ldg(reinterpret_cast<const uint4*>(norm_a.weight + col)), wv);
          if (valid0) raw0 = apply_norm8(raw0, col, mod_off0, inv_rms0, wv);
          if (valid1) raw1 = apply_norm8(raw1, col, mod_off1, inv_rms1, wv);
        }
      }
      *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(wid, c_x)]) = raw0;
      *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(wid + 8, c_x)]) = raw1;
      __syncwarp();

      std::uint8_t sf = 0u;
      if (q_valid) {
        float a0[8], a1[8], v[16];
        unpack_bf16(*reinterpret_cast<const uint4*>(&sX[q_b][swz_bf16_64(q_row, c_b)]), a0);
        unpack_bf16(*reinterpret_cast<const uint4*>(&sX[q_b][swz_bf16_64(q_row, c_b + 8)]), a1);
        apply_smooth_hadamard16<kHadamard16>(a0, a1, smooth_scale, k0 + b16 * 16, v);
        sf = quantize_block16_4over6(v, s2_q, row_codes_q + (g * 16 + b16) * 8);
      }
      const int base4 = lane & ~3;
      const auto s0 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 0));
      const auto s1 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 1));
      const auto s2b = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 2));
      const auto s3 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 3));
      if (q_valid && (lane & 3) == 0) {
        const int k64 = g * 4 + q_b;
        packed_sfs[std::size_t(k64) * s_stride + q_lrow] = pack_sf4(s0, s1, s2b, s3);
        if (q_lrow == rows - 1) {
          for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0u;
        }
      }

      cp_async_wait<0>();
      __syncthreads();
      const int q_base = wk * 2;
#pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int hq = q_base + qi;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          std::uint32_t a0, a1, a2, a3, b0, b1;
          ldmatrix_x2(b0, b1, &sL[hq][swz_bf16_64(b_r, ks * 16 + b_c)]);
          ldmatrix_x4(a0, a1, a2, a3, &sX[hq][swz_bf16_64(a_r, ks * 16 + a_c)]);
          mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
        }
      }
      __syncthreads();
    }

    if (tile + int(gridDim.x) >= num_tiles) kernels::pdl_launch_dependents();

    float* sRed = reinterpret_cast<float*>(&sX[0][0]);
    const int lr0 = gid, lr1 = gid + 8;
    if (wk == 1) {
      sRed[lr0 * kR + c0] = acc0;
      sRed[lr0 * kR + c0 + 1] = acc1;
      sRed[lr1 * kR + c0] = acc2;
      sRed[lr1 * kR + c0 + 1] = acc3;
    }
    __syncthreads();
    if (wk == 0) {
      const int r0 = bm + lr0, r1 = bm + lr1;
      if (r0 < rows)
        *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0) * kR + c0) =
            __floats2bfloat162_rn(acc0 + sRed[lr0 * kR + c0], acc1 + sRed[lr0 * kR + c0 + 1]);
      if (r1 < rows)
        *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r1) * kR + c0) =
            __floats2bfloat162_rn(acc2 + sRed[lr1 * kR + c0], acc3 + sRed[lr1 * kR + c0 + 1]);
    }
    if (tile + int(gridDim.x) < num_tiles) __syncthreads();
  }
}

int choose_fused_r32_grid(int rows, int cols) {
  const int num_tiles = (rows + 15) / 16;
  const int sm_count = kernels::device_sm_count();
  const std::size_t wave_x_bytes = std::size_t(sm_count) * 16 * std::size_t(cols) * sizeof(__nv_bfloat16);
  const std::size_t l2_budget = (device_l2_bytes() * 3) / 4;
  const int ctas_per_sm = std::clamp(int(l2_budget / std::max<std::size_t>(wave_x_bytes, 1)), 1, 3);
  return std::min(num_tiles, sm_count * ctas_per_sm);
}

template <class FastFn, class SlowFn>
void dispatch_bpr_fast_120a(int bpr, FastFn&& fast_fn, SlowFn&& slow_fn) {
  if (bpr <= 256) fast_fn.template operator()<256, 1>();
  else if (bpr <= 352) fast_fn.template operator()<352, 1>();
  else if (bpr <= k_fast_threads) fast_fn.template operator()<k_fast_threads, 1>();
  else if (bpr <= 896) fast_fn.template operator()<448, 2>();
  else if (bpr <= 2 * k_fast_threads) fast_fn.template operator()<k_fast_threads, 2>();
  else slow_fn();
}

}

void launch_quantize_120a(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, const Coded& out,
                          __nv_bfloat16* swiglu_buf, cudaStream_t stream, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const bool has_lora = (w.rank > 0 && w.lora_down != nullptr);
  const bool h16 = (w.hadamard == k_block_elems);
  const bool write_swiglu = (input == Input::swiglu && has_lora);
  const bool pdl = kernels::device_supports_pdl();
  auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
  auto* bs = const_cast<std::uint8_t*>(out.block_scale);
  const bool fused_r32 = !is_a8 && input == Input::plain && has_lora && w.rank == k_default_rank && (cols % 256) == 0;

  if (fused_r32) {
    const int grid = choose_fused_r32_grid(rows, cols);
    NormArgs dummy{};
    dispatch_bool(h16, [&]<bool H16>() {
      CUDA_CHECK(kernels::pdl_launch(
          fused_nvfp4_lora_down_r32_120a_kernel<H16, false, false, false>, dim3(grid), dim3(256), 0, stream, pdl,
          const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes, reinterpret_cast<std::uint32_t*>(bs),
          const_cast<float*>(out.scale), const_cast<__nv_bfloat16*>(out.lora_t), dummy, 0, rows, cols, out.scale_stride,
          static_cast<__nv_bfloat16*>(nullptr)));
    });
    return;
  }

  if (is_a8) {
    dispatch_bool(h16, write_swiglu, [&]<bool H16, bool WS>() {
      CUDA_CHECK(kernels::pdl_launch(quantize_mxfp8_kernel<H16, WS, true>, dim3(rows), dim3(k_fast_threads), 0, stream,
                                     false, input, x, w.smooth_scale, swiglu_buf, codes,
                                     reinterpret_cast<std::uint16_t*>(bs), rows, cols, out.scale_stride));
    });
    if (has_lora)
      project_lora_down(input == Input::swiglu ? swiglu_buf : x, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
    return;
  }

  const int blocks_per_row = cols / k_block_elems;
  auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
  auto* row_s2 = const_cast<float*>(out.scale);
  dispatch_bool(h16, write_swiglu, [&]<bool H16, bool WS>() {
    dispatch_bpr_fast_120a(
        blocks_per_row,
        [&]<int T, int B>() {
          CUDA_CHECK(kernels::pdl_launch(quantize_activations_fast_120a_kernel<H16, T, B, WS>, dim3(rows), dim3(T), 0,
                                         stream, pdl, input, x, w.smooth_scale, swiglu_buf, codes, bs_u32, row_s2,
                                         rows, cols, out.scale_stride));
        },
        [&]() {
          dispatch_bool(input == Input::swiglu, [&]<bool Swiglu>() {
            CUDA_CHECK(kernels::pdl_launch(quantize_activations_slow_kernel<H16, Swiglu, WS, true>, dim3(rows),
                                           dim3(k_quant_threads), 0, stream, false, x, w.smooth_scale, swiglu_buf,
                                           codes, bs_u32, row_s2, rows, cols, out.scale_stride));
          });
        });
  });
  if (has_lora)
    project_lora_down(input == Input::swiglu ? swiglu_buf : x, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
}

void launch_quantize_norm_120a(const NormArgs& args, bool has_res, __nv_bfloat16* x, int begin, int rows, int cols,
                               const Weight& w, const Coded& out, __nv_bfloat16* norm_out, cudaStream_t stream,
                               Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const bool has_lora = (w.rank > 0 && w.lora_down != nullptr);
  const bool h16 = (w.hadamard == k_block_elems);
  const bool write_norm = (norm_out != nullptr);
  const bool pdl = kernels::device_supports_pdl();
  auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
  auto* bs = const_cast<std::uint8_t*>(out.block_scale);
  const bool fused_r32 = !is_a8 && has_lora && w.rank == k_default_rank && (cols % 256) == 0;

  if (fused_r32) {
    const int grid = choose_fused_r32_grid(rows, cols);
    dispatch_bool(h16, has_res, write_norm, [&]<bool H16, bool Res, bool WN>() {
      CUDA_CHECK(kernels::pdl_launch(
          fused_nvfp4_lora_down_r32_120a_kernel<H16, true, Res, WN>, dim3(grid), dim3(256), 0, stream, pdl, x,
          w.smooth_scale, w.lora_down, codes, reinterpret_cast<std::uint32_t*>(bs), const_cast<float*>(out.scale),
          const_cast<__nv_bfloat16*>(out.lora_t), args, begin, rows, cols, out.scale_stride,
          WN ? norm_out : static_cast<__nv_bfloat16*>(nullptr)));
    });
    return;
  }

  const int blocks_per_row = cols / k_block_elems;
  if (is_a8) {
    auto* bs_u16 = reinterpret_cast<std::uint16_t*>(bs);
    dispatch_bool(has_res, h16, write_norm, [&]<bool Res, bool H16, bool WN>() {
      auto launch_fast = [&]<int T>() {
        CUDA_CHECK(kernels::pdl_launch(quantize_norm_mxfp8_fast_120a_kernel<Res, H16, T, WN>, dim3(rows), dim3(T), 0,
                                       stream, pdl, args, x, w.smooth_scale, norm_out, begin, rows, codes, bs_u16,
                                       cols, out.scale_stride));
      };
      if (blocks_per_row <= 256) launch_fast.template operator()<256>();
      else if (blocks_per_row <= 352) launch_fast.template operator()<352>();
      else if (blocks_per_row <= k_fast_threads) launch_fast.template operator()<k_fast_threads>();
      else
        CUDA_CHECK(kernels::pdl_launch(quantize_norm_mxfp8_slow_kernel<Res, H16, WN, true>, dim3(rows),
                                       dim3(k_fast_threads), 0, stream, false, args, x, w.smooth_scale, norm_out, begin,
                                       rows, codes, bs_u16, cols, out.scale_stride));
    });
    if (has_lora) project_lora_down(norm_out, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
    return;
  }

  auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
  auto* row_s2 = const_cast<float*>(out.scale);
  dispatch_bool(has_res, h16, write_norm, [&]<bool Res, bool H16, bool WN>() {
    dispatch_bpr_fast_120a(
        blocks_per_row,
        [&]<int T, int B>() {
          CUDA_CHECK(kernels::pdl_launch(quantize_norm_fast_120a_kernel<Res, H16, T, B, WN>, dim3(rows), dim3(T), 0,
                                         stream, pdl, args, x, w.smooth_scale, norm_out, begin, rows, codes, bs_u32,
                                         row_s2, cols, out.scale_stride));
        },
        [&]() {
          CUDA_CHECK(kernels::pdl_launch(quantize_norm_slow_kernel<Res, H16, WN, true>, dim3(rows), dim3(k_fast_threads),
                                         0, stream, false, args, x, w.smooth_scale, norm_out, begin, rows, codes,
                                         bs_u32, row_s2, cols, out.scale_stride));
        });
  });
  if (has_lora) project_lora_down(norm_out, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
}

}

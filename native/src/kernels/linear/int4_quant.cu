#include "kernels/common/pdl.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/int4_common.cuh"
#ifndef TELA_W4A4_BUILDING_SHARED
#include "core/perf.h"
#endif

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::linear {
namespace {

using namespace int4::detail;

constexpr int kWarpsQuant = 7;
constexpr int kQWarpsPerBlock = kWarpsQuant * 4;
constexpr int kHWarpsPerBlock = kWarpsQuant * 2;
constexpr int kFWarpsPerBlock = kWarpsQuant;
constexpr int kMaxNormPasses = 8;

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
  const std::int32_t* row_mod;
};

template <bool ActS8, int GroupSize, bool ApplyNorm = false>
__device__ __forceinline__ __half quantize_store_lane(
    const float (&v)[8], std::conditional_t<ActS8, std::int8_t, std::uint8_t>* q_codes,
    int row, int col, int cols, bool valid = true) {
  __half s_h;
  if constexpr (ActS8) {
    const uint2 pk = quantize_group_s8_pack<GroupSize, ApplyNorm>(v, s_h);
    if (valid) {
      l2::store_u32x2_cs(q_codes + std::size_t(row) * cols + col, pk);
    }
  } else {
    float vn[8];
    if constexpr (ApplyNorm) {
      constexpr float kNorm = hadamard_norm<GroupSize>();
#pragma unroll
      for (int j = 0; j < 8; ++j) vn[j] = v[j] * kNorm;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) vn[j] = v[j];
    }
    const std::uint32_t pk = quantize_group_pack<GroupSize>(vn, 1.f, s_h);
    if (valid) *reinterpret_cast<std::uint32_t*>(q_codes + std::size_t(row) * (cols >> 1) + (col >> 1)) = pk;
  }
  return s_h;
}

__device__ __forceinline__ void write_scale_with_tail(__half* s_x_gn, int g, int row, int rows,
                                                      int scale_stride, __half s_h) {
  s_x_gn[std::size_t(g) * scale_stride + row] = s_h;
  if (row == rows - 1) {
    for (int pad = rows; pad < scale_stride; ++pad)
      s_x_gn[std::size_t(g) * scale_stride + pad] = __float2half(0.f);
  }
}

__global__ void transpose_scale_kernel(const __half* __restrict__ src_nk, __half* __restrict__ dst_gn, int rows,
                                       int groups) {
  const int n = blockIdx.x * 32 + threadIdx.x;
  const int g = blockIdx.y * 8 + threadIdx.y;
  if (n < rows && g < groups) dst_gn[std::size_t(g) * rows + n] = src_nk[std::size_t(n) * groups + g];
}

__global__ void fold_smooth_lora_down_kernel(const __nv_bfloat16* __restrict__ lora_down_raw,
                                             const __nv_bfloat16* __restrict__ smooth_scale,
                                             __nv_bfloat16* __restrict__ lora_down_eff, int rank, int cols) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rank * cols;
  if (idx >= total) return;
  const int c = idx % cols;
  const float v = __bfloat162float(lora_down_raw[idx]) / __bfloat162float(smooth_scale[c]);
  lora_down_eff[idx] = __float2bfloat16_rn(v);
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
    add_dequant_residual_weight_kernel(float* __restrict__ residual, int rows, int cols,
                                       const std::uint8_t* __restrict__ q_weight,
                                       const __half* __restrict__ w_scale_nk) {
  constexpr int kLanesPerGrp = GroupSize / 8;
  constexpr int kGrpsPerBlock = 256 / kLanesPerGrp;
  const int groups = cols / GroupSize;
  const int grp_global = blockIdx.x * kGrpsPerBlock + (threadIdx.x / kLanesPerGrp);
  if (grp_global >= rows * groups) return;
  const int row = grp_global / groups;
  const int g = grp_global % groups;
  const int tg = threadIdx.x & (kLanesPerGrp - 1);
  const int col = g * GroupSize + tg * 8;

  const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + col / 2);
  const float s_f = __half2float(w_scale_nk[std::size_t(row) * groups + g]);
  float dq[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int nib = static_cast<int>((packed >> (4 * j)) & 0xFu);
    dq[j] = float(nib >= 8 ? (nib - 16) : nib) * s_f;
  }
  walsh_hadamard<GroupSize>(dq, tg);
  float cur[8];
  float* dst = residual + std::size_t(row) * cols + col;
  load_floats8(dst, cur);
  reinterpret_cast<float4*>(dst)[0] = make_float4(cur[0] + dq[0], cur[1] + dq[1], cur[2] + dq[2], cur[3] + dq[3]);
  reinterpret_cast<float4*>(dst)[1] = make_float4(cur[4] + dq[4], cur[5] + dq[5], cur[6] + dq[6], cur[7] + dq[7]);
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
    quantize_residual_weight_kernel(const float* __restrict__ residual, int rows, int cols, float clip_ratio,
                                    std::uint8_t* __restrict__ q_weight, __half* __restrict__ w_scale_nk) {
  constexpr int kLanesPerGrp = GroupSize / 8;
  constexpr int kGrpsPerBlock = 256 / kLanesPerGrp;
  const int groups = cols / GroupSize;
  const int grp_global = blockIdx.x * kGrpsPerBlock + (threadIdx.x / kLanesPerGrp);
  if (grp_global >= rows * groups) return;
  const int row = grp_global / groups;
  const int g = grp_global % groups;
  const int tg = threadIdx.x & (kLanesPerGrp - 1);
  const int col = g * GroupSize + tg * 8;

  float v[8];
  load_floats8(residual + std::size_t(row) * cols + col, v);
  walsh_hadamard<GroupSize>(v, tg);
  __half s_h;
  const std::uint32_t packed = quantize_group_pack<GroupSize>(v, clip_ratio, s_h);
  *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (tg == 0) w_scale_nk[std::size_t(row) * groups + g] = s_h;
}

// 32 rows/CTA, 16.4 KB SMEM (sX[2][32x64] + sL[64x64]), 3 CTAs/SM, 0 spills on sm_86/sm_89.
template <bool HasNorm, bool HasResidual, bool EmitNorm = false>
__global__ void __launch_bounds__(256, 3)
    fused_q128_lora_down_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                                const __nv_bfloat16* __restrict__ l_down, std::uint8_t* __restrict__ q_x,
                                __half* __restrict__ s_x, __nv_bfloat16* __restrict__ t_out, NormArgs norm_a, int begin,
                                int rows, int cols, int scale_stride, __nv_bfloat16* __restrict__ norm_out = nullptr) {
  constexpr int kBMQ = 32, kR = 64, kBKQ = 128;
  const int bm = blockIdx.x * kBMQ;
  if (bm >= rows) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int hw = tid >> 4;
  const int t16 = tid & 15;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int num_g = cols / kBKQ;

  __shared__ __nv_bfloat16 sX[2][kBMQ * 64];
  __shared__ __nv_bfloat16 sL[kR * 64];
  __shared__ __half sSc[kBMQ];

  float inv_rms_row[2];
  std::size_t mod_off_row[2];
  if constexpr (HasNorm) {
    const unsigned grp_mask = subgroup_mask<128>();
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int lr = hw + ri * 16;
      const int local_row = bm + lr;
      if (local_row < rows) {
        const int row = begin + local_row;
        const int mod = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, row);
        const std::size_t row_off = std::size_t(row) * cols;
        const std::size_t mod_off = std::size_t(mod) * norm_a.stride;
        mod_off_row[ri] = mod_off;

        float sum_sq = 0.f;
        for (int g = 0; g < num_g; ++g) {
          const int col = g * kBKQ + t16 * 8;
          uint4 raw = *reinterpret_cast<const uint4*>(x + row_off + col);
          float v[8];
          unpack_bf16(raw, v);
          if constexpr (HasResidual) {
            float yv[8], gv[8];
            unpack_bf16(*reinterpret_cast<const uint4*>(norm_a.y + row_off + col), yv);
            load_floats8(norm_a.gate + mod_off + col, gv);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] += yv[j] * gv[j];
            pack_bf16_8(v, raw);
            *reinterpret_cast<uint4*>(x + row_off + col) = raw;
            unpack_bf16(raw, v);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) sum_sq += v[j] * v[j];
        }
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) sum_sq += __shfl_xor_sync(grp_mask, sum_sq, mask);
        inv_rms_row[ri] = rsqrtf(sum_sq / float(cols) + norm_a.eps);
      } else {
        inv_rms_row[ri] = 0.f;
        mod_off_row[ri] = 0;
      }
    }
  }

  float acc[2][4] = {{0.f}};
  const int a_r = wm * 16 + (lane & 15), a_c = (lane >> 4) << 3;
  const int b_r = wn * 16 + (lane & 7) + ((lane & 16) >> 1), b_c = ((lane >> 3) & 1) << 3;
  const int h_x = t16 >> 3, c_x = (t16 & 7) << 3;

  for (int g = 0; g < num_g; ++g) {
    const int k0 = g * kBKQ;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 3, c = (idx & 7) << 3;
      cp_async_cg_16(&sL[swz_bf16_64(r, c)], l_down + std::size_t(r) * cols + k0 + c, true);
    }
    cp_async_commit();

    float inv_sm[8];
    load_inv_smooth(smooth_scale, k0 + t16 * 8, inv_sm);

    float wv[8];
    if constexpr (HasNorm) unpack_bf16(*reinterpret_cast<const uint4*>(norm_a.weight + k0 + t16 * 8), wv);

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int lr = hw + ri * 16;
      const int local_row = bm + lr;
      uint4 raw = {0, 0, 0, 0};
      float v[8];
      if (local_row < rows) {
        const std::size_t src_row = HasNorm ? std::size_t(begin + local_row) : std::size_t(local_row);
        raw = *reinterpret_cast<const uint4*>(x + src_row * cols + k0 + t16 * 8);
        unpack_bf16(raw, v);
        if constexpr (HasNorm) {
          float sc[8], sh[8];
          load_floats8(norm_a.scale + mod_off_row[ri] + k0 + t16 * 8, sc);
          load_floats8(norm_a.shift + mod_off_row[ri] + k0 + t16 * 8, sh);
          const float ir = inv_rms_row[ri];
#pragma unroll
          for (int j = 0; j < 8; ++j) v[j] = v[j] * ir * wv[j] * (1.f + sc[j]) + sh[j];
          pack_bf16_8(v, raw);
          unpack_bf16(raw, v);
          if constexpr (EmitNorm)
            l2::st16<l2::Evict::first>(norm_out + std::size_t(local_row) * cols + k0 + t16 * 8, raw,
                                       l2::policy<l2::Evict::first>());
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.f;
      }

      *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(lr, c_x)]) = raw;

#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
      walsh_hadamard<128>(v, t16);
      __half s_h;
      const std::uint32_t pk = quantize_group_pack<128>(v, 1.f, s_h);
      if (local_row < rows) {
        *reinterpret_cast<std::uint32_t*>(q_x + std::size_t(local_row) * (cols >> 1) + (k0 >> 1) + t16 * 4) = pk;
        if (t16 == 0) sSc[lr] = s_h;
      }
    }

    cp_async_wait<0>();
    __syncthreads();

    if (tid < kBMQ && bm + tid < scale_stride)
      s_x[std::size_t(g) * scale_stride + bm + tid] = (bm + tid < rows) ? sSc[tid] : __float2half(0.f);

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
      ldmatrix_x4(a0, a1, a2, a3, &sX[0][swz_bf16_64(a_r, ks * 16 + a_c)]);
      ldmatrix_x4(b00, b10, b01, b11, &sL[swz_bf16_64(b_r, ks * 16 + b_c)]);
      mma_bf16_m16n8k16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
      mma_bf16_m16n8k16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 3, c = (idx & 7) << 3;
      cp_async_cg_16(&sL[swz_bf16_64(r, c)], l_down + std::size_t(r) * cols + k0 + 64 + c, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
      ldmatrix_x4(a0, a1, a2, a3, &sX[1][swz_bf16_64(a_r, ks * 16 + a_c)]);
      ldmatrix_x4(b00, b10, b01, b11, &sL[swz_bf16_64(b_r, ks * 16 + b_c)]);
      mma_bf16_m16n8k16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
      mma_bf16_m16n8k16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
    }
    __syncthreads();
  }

  const int gid = lane >> 2, t4 = lane & 3;
  const int r0 = bm + wm * 16 + gid, r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int c0 = wn * 16 + ni * 8 + t4 * 2;
    if (r0 < rows)
      *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0) * kR + c0) =
          __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
    if (r1 < rows)
      *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r1) * kR + c0) =
          __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
  }
}

template <bool ActS8, bool HasNorm, bool HasResidual, bool EmitNorm = false, int kInnerCfg = 2>
__global__ void __launch_bounds__(256, kInnerCfg == 1 ? 4 : 3)
    fused_q256_lora_down_r32_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                                    const __nv_bfloat16* __restrict__ l_down,
                                    std::conditional_t<ActS8, std::int8_t, std::uint8_t>* __restrict__ q_x,
                                    __half* __restrict__ s_x, __nv_bfloat16* __restrict__ t_out, NormArgs norm_a,
                                    int begin, int rows, int cols, int scale_stride,
                                    __nv_bfloat16* __restrict__ norm_out = nullptr) {
  constexpr int kInner = kInnerCfg;
  constexpr int kOuter = 1;
  constexpr int kTileM = 16, kStepM = kTileM * kInner, kBMQ = kStepM * kOuter, kR = 32, kBKQ = 256;
  const int bm = int(blockIdx.x) * kBMQ;
  if (bm >= rows) return;

  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wk = wid >> 2;
  const int wn = wid & 3;
  const int num_g = cols / kBKQ;

  __shared__ __nv_bfloat16 sX[4][kStepM * 64];
  __shared__ __nv_bfloat16 sL[4][kR * 64];
  __shared__ __half sSc[kStepM];

  kernels::pdl_wait();

  float inv_rms_row[kInner][2];
  int mod_idx_row[kInner][2];
  if constexpr (HasNorm) {
    const std::uint64_t pf = l2::policy<l2::Evict::first>();
    const std::uint64_t pl = l2::policy<l2::Evict::last>();
#pragma unroll
    for (int it = 0; it < kInner; ++it) {
      const int lr0 = it * kTileM + wid, lr1 = lr0 + 8;
      const bool v0 = (bm + lr0 < rows), v1 = (bm + lr1 < rows);
      const int row0 = begin + (v0 ? (bm + lr0) : 0);
      const int row1 = begin + (v1 ? (bm + lr1) : 0);
      int m0 = 0, m1 = 0;
      if (lane == 0) {
        if (v0) m0 = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, row0);
        if (v1) m1 = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, row1);
      }
      mod_idx_row[it][0] = __shfl_sync(kAllLanes, m0, 0);
      mod_idx_row[it][1] = __shfl_sync(kAllLanes, m1, 0);
      const std::size_t roff0 = std::size_t(row0) * cols;
      const std::size_t roff1 = std::size_t(row1) * cols;
      const std::size_t moff0 = std::size_t(mod_idx_row[it][0]) * norm_a.stride;
      const std::size_t moff1 = std::size_t(mod_idx_row[it][1]) * norm_a.stride;
      float sum0 = 0.f, sum1 = 0.f;
      for (int g = 0; g < num_g; ++g) {
        const int col = g * kBKQ + lane * 8;
        uint4 raw0 = v0 ? l2::ld_kv<l2::Evict::last>(x + roff0 + col, pl) : make_uint4(0, 0, 0, 0);
        uint4 raw1 = v1 ? l2::ld_kv<l2::Evict::last>(x + roff1 + col, pl) : make_uint4(0, 0, 0, 0);
        if (v0) {
          float vf[8];
          unpack_bf16(raw0, vf);
          if constexpr (HasResidual) {
            float yv[8], gv[8];
            unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(norm_a.y + roff0 + col, pf), yv);
            load_floats8(norm_a.gate + moff0 + col, gv);
#pragma unroll
            for (int j = 0; j < 8; ++j) vf[j] = fmaf(yv[j], gv[j], vf[j]);
            pack_bf16_8(vf, raw0);
            l2::st16<l2::Evict::last>(x + roff0 + col, raw0, pl);
            unpack_bf16(raw0, vf);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) sum0 = fmaf(vf[j], vf[j], sum0);
        }
        if (v1) {
          float vf[8];
          unpack_bf16(raw1, vf);
          if constexpr (HasResidual) {
            float yv[8], gv[8];
            unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(norm_a.y + roff1 + col, pf), yv);
            load_floats8(norm_a.gate + moff1 + col, gv);
#pragma unroll
            for (int j = 0; j < 8; ++j) vf[j] = fmaf(yv[j], gv[j], vf[j]);
            pack_bf16_8(vf, raw1);
            l2::st16<l2::Evict::last>(x + roff1 + col, raw1, pl);
            unpack_bf16(raw1, vf);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) sum1 = fmaf(vf[j], vf[j], sum1);
        }
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum0 += __shfl_xor_sync(kAllLanes, sum0, mask);
        sum1 += __shfl_xor_sync(kAllLanes, sum1, mask);
      }
      inv_rms_row[it][0] = v0 ? rsqrtf(sum0 / float(cols) + norm_a.eps) : 0.f;
      inv_rms_row[it][1] = v1 ? rsqrtf(sum1 / float(cols) + norm_a.eps) : 0.f;
    }
  }

  float acc[kOuter][kInner][4];
#pragma unroll
  for (int ot = 0; ot < kOuter; ++ot)
#pragma unroll
    for (int it = 0; it < kInner; ++it) acc[ot][it][0] = acc[ot][it][1] = acc[ot][it][2] = acc[ot][it][3] = 0.f;

  const int a_r = lane & 15, a_c = (lane >> 4) << 3;
  const int b_r = wn * 8 + (lane & 7), b_c = ((lane >> 3) & 1) << 3;
  const int h_x = lane >> 3, c_x = (lane & 7) << 3;
  const int l_r = tid >> 3, l_c = (tid & 7) << 3;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  for (int g = 0; g < num_g; ++g) {
    const int k0 = g * kBKQ;

#pragma unroll
    for (int q = 0; q < 4; ++q)
      stage_bf16_for_mma<l2::Evict::last>(&sL[q][swz_bf16_64(l_r, l_c)],
                                          l_down + std::size_t(l_r) * cols + k0 + q * 64 + l_c, pl);
    cp_async_commit();

    float inv_sm[8];
    load_inv_smooth(smooth_scale, k0 + lane * 8, inv_sm);

    float wv[8];
    if constexpr (HasNorm) unpack_bf16(__ldg(reinterpret_cast<const uint4*>(norm_a.weight + k0 + lane * 8)), wv);

#pragma unroll
    for (int ot = 0; ot < kOuter; ++ot) {
      const int bm_ot = bm + ot * kStepM;
#pragma unroll
      for (int it = 0; it < kInner; ++it) {
        const int lr_base = it * kTileM;
        const int bm_it = bm_ot + lr_base;
        const int lrow0 = bm_it + wid, lrow1 = bm_it + wid + 8;
        uint4 raw0 = {0, 0, 0, 0}, raw1 = {0, 0, 0, 0};
        if (lrow0 < rows) {
          const std::size_t sr = HasNorm ? std::size_t(begin + lrow0) : std::size_t(lrow0);
          raw0 = HasNorm ? l2::ld_kv<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf)
                         : l2::ld_stream<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf);
        }
        if (lrow1 < rows) {
          const std::size_t sr = HasNorm ? std::size_t(begin + lrow1) : std::size_t(lrow1);
          raw1 = HasNorm ? l2::ld_kv<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf)
                         : l2::ld_stream<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf);
        }
        if constexpr (!HasNorm) {
          store_bf16_for_mma(&sX[h_x][swz_bf16_64(lr_base + wid, c_x)], raw0);
          store_bf16_for_mma(&sX[h_x][swz_bf16_64(lr_base + wid + 8, c_x)], raw1);
        }

#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int lr = lr_base + wid + ri * 8;
          const int local_row = bm_ot + lr;
          uint4 raw = (ri == 0) ? raw0 : raw1;
          float v[8];
          if (local_row < rows) {
            unpack_bf16(raw, v);
            if constexpr (HasNorm) {
              const std::size_t moff = std::size_t(mod_idx_row[it][ri]) * norm_a.stride;
              float sc[8], sh[8];
              load_floats8(norm_a.scale + moff + k0 + lane * 8, sc);
              load_floats8(norm_a.shift + moff + k0 + lane * 8, sh);
              const float ir = inv_rms_row[it][ri];
#pragma unroll
              for (int j = 0; j < 8; ++j) v[j] = v[j] * ir * wv[j] * (1.f + sc[j]) + sh[j];
              pack_bf16_8(v, raw);
              unpack_bf16(raw, v);
              store_bf16_for_mma(&sX[h_x][swz_bf16_64(lr, c_x)], raw);
              if constexpr (EmitNorm)
                l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(local_row) * cols + k0 + lane * 8),
                                   *reinterpret_cast<const float4*>(&raw));
            }
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = 0.f;
            if constexpr (HasNorm) *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(lr, c_x)]) = raw;
          }

#pragma unroll
          for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
          walsh_hadamard_unscaled<256>(v, lane);
          const __half s_h = quantize_store_lane<ActS8, 256, true>(v, q_x, local_row, k0 + lane * 8, cols, local_row < rows);
          if (local_row < rows && lane == 0) sSc[lr] = s_h;
        }
      }

      if (ot == 0) cp_async_wait<0>();
      __syncthreads();

      if (tid < kStepM && bm_ot + tid < scale_stride)
        s_x[std::size_t(g) * scale_stride + bm_ot + tid] = (bm_ot + tid < rows) ? sSc[tid] : __float2half(0.f);

      const int q_base = wk * 2;
#pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int hq = q_base + qi;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          std::uint32_t b0, b1;
          ldmatrix_x2(b0, b1, &sL[hq][swz_bf16_64(b_r, ks * 16 + b_c)]);
#pragma unroll
          for (int it = 0; it < kInner; ++it) {
            std::uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sX[hq][swz_bf16_64(it * kTileM + a_r, ks * 16 + a_c)]);
            mma_bf16_staged_m16n8k16(acc[ot][it][0], acc[ot][it][1], acc[ot][it][2], acc[ot][it][3],
                                     a0, a1, a2, a3, b0, b1);
          }
        }
      }
      __syncthreads();
    }
  }

  kernels::pdl_launch_dependents();

  float* sRed = reinterpret_cast<float*>(&sX[0][0]);
  const int gid = lane >> 2, t4 = lane & 3;
  const int lr0 = gid, lr1 = gid + 8;
  const int c0 = wn * 8 + t4 * 2;
#pragma unroll
  for (int ot = 0; ot < kOuter; ++ot) {
#pragma unroll
    for (int it = 0; it < kInner; ++it) {
      const int bm_st = bm + (ot * kInner + it) * kTileM;
      if (wk == 1) {
        sRed[lr0 * kR + c0] = acc[ot][it][0];
        sRed[lr0 * kR + c0 + 1] = acc[ot][it][1];
        sRed[lr1 * kR + c0] = acc[ot][it][2];
        sRed[lr1 * kR + c0 + 1] = acc[ot][it][3];
      }
      __syncthreads();
      if (wk == 0) {
        const int r0 = bm_st + lr0, r1 = bm_st + lr1;
        if (r0 < rows)
          *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0) * kR + c0) =
              __floats2bfloat162_rn(acc[ot][it][0] + sRed[lr0 * kR + c0], acc[ot][it][1] + sRed[lr0 * kR + c0 + 1]);
        if (r1 < rows)
          *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r1) * kR + c0) =
              __floats2bfloat162_rn(acc[ot][it][2] + sRed[lr1 * kR + c0], acc[ot][it][3] + sRed[lr1 * kR + c0 + 1]);
      }
      if constexpr (kOuter * kInner > 1) __syncthreads();
    }
  }
}

__device__ __forceinline__ float4 load_f4_evict_last(const float* p, std::uint64_t pol) {
  const uint4 raw = l2::ld_cached<l2::Evict::last>(p, pol);
  return *reinterpret_cast<const float4*>(&raw);
}

struct NormParam {
  float4 inv_sm[2][32];
  float4 w_sc[2][32];
  float4 sh[2][32];
};

// 16 rows/CTA across 512 threads (16 warps, 1 row/warp): 2x occupancy + bit-exact 2-way K-split MMA in 95 KiB SMEM, 0 spills.
struct SmemNormG21 {
  alignas(128) uint4 sH[8][512];
  alignas(128) uint2 sH8[512];
  alignas(128) __nv_bfloat16 sX[4][16 * 64];
  alignas(128) __nv_bfloat16 sL[4][32 * 64];
  alignas(128) NormParam sP;
  int s_mod0, s_all_same;
  __half sSc[16];
};
constexpr int kNormG21MaxGroups = 21;
constexpr std::size_t kNormG21Smem = sizeof(SmemNormG21);
static_assert(kNormG21Smem <= 98304);

template <bool ActS8, bool HasResidual, bool EmitNorm>
__global__ void __launch_bounds__(512, 1)
    fused_q256_norm_lora_down_r32_g21_kernel(__nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ smooth_scale,
                                             const __nv_bfloat16* __restrict__ l_down,
                                             std::conditional_t<ActS8, std::int8_t, std::uint8_t>* __restrict__ q_x,
                                             __half* __restrict__ s_x, __nv_bfloat16* __restrict__ t_out,
                                             NormArgs norm_a, int begin, int rows, int cols, int scale_stride,
                                             __nv_bfloat16* __restrict__ norm_out) {
  constexpr int kBMQ = 16, kR = 32, kBKQ = 256, kSmemGroups = 8;
  extern __shared__ std::uint8_t smem_raw[];
  auto& sm = *reinterpret_cast<SmemNormG21*>(smem_raw);

  const int num_tiles = (rows + kBMQ - 1) / kBMQ;
  const int t_begin = int((std::int64_t(blockIdx.x) * num_tiles) / gridDim.x);
  const int t_end = int((std::int64_t(blockIdx.x + 1) * num_tiles) / gridDim.x);
  if (t_begin >= t_end) return;

  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int num_g = cols / kBKQ;

  auto resolve_mod = [&](bool valid_row, int r) -> int {
    int m = 0;
    if (lane == 0 && valid_row) m = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, r);
    return __shfl_sync(kAllLanes, m, 0);
  };

  auto sync_same_mod = [&](bool v0, int m0, int& mod0_out) -> bool {
    if (tid == 0) {
      sm.s_mod0 = m0;
      sm.s_all_same = 1;
    }
    __syncthreads();
    if (lane == 0 && v0 && m0 != sm.s_mod0) sm.s_all_same = 0;
    __syncthreads();
    mod0_out = sm.s_mod0;
    return sm.s_all_same != 0;
  };

  auto fill_param = [&](int g, bool same_mod, int mod0) {
    const int col = g * kBKQ + lane * 8;
    const std::uint64_t pl = l2::policy<l2::Evict::last>();
    if (wid == 0) {
      float inv_sm[8];
      load_inv_smooth(smooth_scale, col, inv_sm);
      sm.sP.inv_sm[0][lane] = make_float4(inv_sm[0], inv_sm[1], inv_sm[2], inv_sm[3]);
      sm.sP.inv_sm[1][lane] = make_float4(inv_sm[4], inv_sm[5], inv_sm[6], inv_sm[7]);
    } else if (wid == 1 && same_mod) {
      const std::size_t m0 = std::size_t(mod0) * norm_a.stride + col;
      const uint4 wraw = l2::ld_cached<l2::Evict::last>(norm_a.weight + col, pl);
      const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.x));
      const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.y));
      const float4 sc0 = load_f4_evict_last(norm_a.scale + m0, pl);
      sm.sP.w_sc[0][lane] =
          make_float4(w0.x * (1.f + sc0.x), w0.y * (1.f + sc0.y), w1.x * (1.f + sc0.z), w1.y * (1.f + sc0.w));
      const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.z));
      const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.w));
      const float4 sc1 = load_f4_evict_last(norm_a.scale + m0 + 4, pl);
      sm.sP.w_sc[1][lane] =
          make_float4(w2.x * (1.f + sc1.x), w2.y * (1.f + sc1.y), w3.x * (1.f + sc1.z), w3.y * (1.f + sc1.w));
    } else if (wid == 2 && same_mod) {
      const std::size_t m0 = std::size_t(mod0) * norm_a.stride + col;
      sm.sP.sh[0][lane] = load_f4_evict_last(norm_a.shift + m0, pl);
      sm.sP.sh[1][lane] = load_f4_evict_last(norm_a.shift + m0 + 4, pl);
    }
  };

  uint2 r8_hi = {};
  uint4 r9 = {}, r10 = {}, r11 = {}, r12 = {}, r13 = {}, r14 = {};
  uint4 r15 = {}, r16 = {}, r17 = {}, r18 = {}, r19 = {}, r20 = {};

  auto get_slot = [&](int g) -> uint4 {
    if (g < kSmemGroups) return sm.sH[g][tid];
    if (g == 8) {
      const uint2 lo = sm.sH8[tid];
      return make_uint4(lo.x, lo.y, r8_hi.x, r8_hi.y);
    }
    switch (g) {
      case 9: return r9; case 10: return r10; case 11: return r11; case 12: return r12;
      case 13: return r13; case 14: return r14; case 15: return r15; case 16: return r16;
      case 17: return r17; case 18: return r18; case 19: return r19; default: return r20;
    }
  };
  auto set_slot = [&](int g, uint4 v) {
    if (g < kSmemGroups) {
      sm.sH[g][tid] = v;
      return;
    }
    if (g == 8) {
      sm.sH8[tid] = make_uint2(v.x, v.y);
      r8_hi = make_uint2(v.z, v.w);
      return;
    }
    switch (g) {
      case 9: r9 = v; break; case 10: r10 = v; break; case 11: r11 = v; break; case 12: r12 = v; break;
      case 13: r13 = v; break; case 14: r14 = v; break; case 15: r15 = v; break; case 16: r16 = v; break;
      case 17: r17 = v; break; case 18: r18 = v; break; case 19: r19 = v; break; default: r20 = v; break;
    }
  };

  auto apply_res_accum = [&](int g, std::size_t roff, int mod_i, uint4& raw, uint4 raw_y, float& sq) {
    auto step_pair = [&](std::uint32_t& xw, std::uint32_t yw, float g0, float g1) {
      float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw));
      if constexpr (HasResidual) {
        const float2 yv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yw));
        const __nv_bfloat162 p = __floats2bfloat162_rn(fmaf(yv.x, g0, xv.x), fmaf(yv.y, g1, xv.y));
        xw = *reinterpret_cast<const std::uint32_t*>(&p);
        xv = __bfloat1622float2(p);
      }
      sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, sq));
    };
    if constexpr (HasResidual) {
      const int col = g * kBKQ + lane * 8;
      const std::size_t moff = std::size_t(mod_i) * norm_a.stride + col;
      const std::uint64_t pl = l2::policy<l2::Evict::last>();
      const float4 g0 = load_f4_evict_last(norm_a.gate + moff, pl);
      step_pair(raw.x, raw_y.x, g0.x, g0.y);
      step_pair(raw.y, raw_y.y, g0.z, g0.w);
      const float4 g1 = load_f4_evict_last(norm_a.gate + moff + 4, pl);
      step_pair(raw.z, raw_y.z, g1.x, g1.y);
      step_pair(raw.w, raw_y.w, g1.z, g1.w);
      l2::store_f32x4_cs(reinterpret_cast<float*>(x + roff + col), *reinterpret_cast<const float4*>(&raw));
    } else {
      step_pair(raw.x, 0u, 0.f, 0.f);
      step_pair(raw.y, 0u, 0.f, 0.f);
      step_pair(raw.z, 0u, 0.f, 0.f);
      step_pair(raw.w, 0u, 0.f, 0.f);
    }
  };

  const int lr0_init = t_begin * kBMQ + wid;
  const bool v0_init = (lr0_init < rows);
  const int r0_init = begin + (v0_init ? lr0_init : 0);
  int mod_idx0 = resolve_mod(v0_init, r0_init);
  int mod0 = 0;
  bool same_mod = sync_same_mod(v0_init, mod_idx0, mod0);
  if (num_g > 0) fill_param(0, same_mod, mod0);
  kernels::pdl_wait();

  float sum0 = 0.f;
  const std::size_t roff0_init = std::size_t(r0_init) * cols;
#pragma unroll 1
  for (int g = 0; g < num_g; ++g) {
    const int col = g * kBKQ + lane * 8;
    const std::uint64_t pf = l2::policy<l2::Evict::first>();
    uint4 a0 = {}, y0 = {};
    if (v0_init) {
      a0 = HasResidual ? l2::ld_kv<l2::Evict::first>(x + roff0_init + col, pf)
                       : l2::ld_stream_256b<l2::Evict::first>(x + roff0_init + col, pf);
      if constexpr (HasResidual) y0 = l2::ld_stream_256b<l2::Evict::first>(norm_a.y + roff0_init + col, pf);
      apply_res_accum(g, roff0_init, mod_idx0, a0, y0, sum0);
      set_slot(g, a0);
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sum0 += __shfl_xor_sync(kAllLanes, sum0, mask);
  float inv_rms0 = v0_init ? rsqrtf(sum0 * rcp_fast(float(cols)) + norm_a.eps) : 0.f;
  __syncthreads();

#pragma unroll 1
  for (int t = t_begin; t < t_end; ++t) {
    const int bm = t * kBMQ;
    const int lrow0 = bm + wid;
    const bool valid0 = (lrow0 < rows);
    const bool has_next = (t + 1 < t_end);
    const bool nvalid0 = has_next && (lrow0 + kBMQ < rows);
    const int nmod0 = has_next ? resolve_mod(nvalid0, begin + (nvalid0 ? (lrow0 + kBMQ) : 0)) : 0;

    float nsum0 = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int g = 0; g < num_g; ++g) {
      const int k0 = g * kBKQ;
      const int col = k0 + lane * 8;

      uint4 nx0 = {};
      if constexpr (!HasResidual) {
        if (nvalid0)
          nx0 = l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(begin + lrow0 + kBMQ) * cols + col,
                                                     l2::policy<l2::Evict::first>());
      }

      {
        const int l_q0 = (tid >> 8) * 2, t256 = tid & 255;
        const int l_r = t256 >> 3, l_c = (t256 & 7) << 3;
        const std::uint64_t pl = l2::policy<l2::Evict::last>();
#pragma unroll
        for (int q = 0; q < 2; ++q)
          l2::cp_async16<l2::Evict::last>(&sm.sL[l_q0 + q][swz_bf16_64(l_r, l_c)],
                                          l_down + std::size_t(l_r) * cols + k0 + (l_q0 + q) * 64 + l_c, pl);
      }
      cp_async_commit();

      float v0[8];
      if (valid0) {
        uint4 raw = get_slot(g);
        unpack_bf16(raw, v0);
        if (same_mod) {
          const float4 ws0 = sm.sP.w_sc[0][lane];
          const float4 sh0 = sm.sP.sh[0][lane];
          v0[0] = fmaf(v0[0] * inv_rms0, ws0.x, sh0.x);
          v0[1] = fmaf(v0[1] * inv_rms0, ws0.y, sh0.y);
          v0[2] = fmaf(v0[2] * inv_rms0, ws0.z, sh0.z);
          v0[3] = fmaf(v0[3] * inv_rms0, ws0.w, sh0.w);
          const float4 ws1 = sm.sP.w_sc[1][lane];
          const float4 sh1 = sm.sP.sh[1][lane];
          v0[4] = fmaf(v0[4] * inv_rms0, ws1.x, sh1.x);
          v0[5] = fmaf(v0[5] * inv_rms0, ws1.y, sh1.y);
          v0[6] = fmaf(v0[6] * inv_rms0, ws1.z, sh1.z);
          v0[7] = fmaf(v0[7] * inv_rms0, ws1.w, sh1.w);
        } else {
          const std::uint64_t pl = l2::policy<l2::Evict::last>();
          const uint4 wraw = l2::ld_cached<l2::Evict::last>(norm_a.weight + col, pl);
          const std::size_t moff = std::size_t(mod_idx0) * norm_a.stride + col;
          const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.x));
          const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.y));
          const float4 sc0 = load_f4_evict_last(norm_a.scale + moff, pl);
          const float4 sh0 = load_f4_evict_last(norm_a.shift + moff, pl);
          v0[0] = fmaf(v0[0] * inv_rms0 * w0.x, 1.f + sc0.x, sh0.x);
          v0[1] = fmaf(v0[1] * inv_rms0 * w0.y, 1.f + sc0.y, sh0.y);
          v0[2] = fmaf(v0[2] * inv_rms0 * w1.x, 1.f + sc0.z, sh0.z);
          v0[3] = fmaf(v0[3] * inv_rms0 * w1.y, 1.f + sc0.w, sh0.w);
          const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.z));
          const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.w));
          const float4 sc1 = load_f4_evict_last(norm_a.scale + moff + 4, pl);
          const float4 sh1 = load_f4_evict_last(norm_a.shift + moff + 4, pl);
          v0[4] = fmaf(v0[4] * inv_rms0 * w2.x, 1.f + sc1.x, sh1.x);
          v0[5] = fmaf(v0[5] * inv_rms0 * w2.y, 1.f + sc1.y, sh1.y);
          v0[6] = fmaf(v0[6] * inv_rms0 * w3.x, 1.f + sc1.z, sh1.z);
          v0[7] = fmaf(v0[7] * inv_rms0 * w3.y, 1.f + sc1.w, sh1.w);
        }
        pack_bf16_8(v0, raw);
        unpack_bf16(raw, v0);
        *reinterpret_cast<uint4*>(&sm.sX[lane >> 3][swz_bf16_64(wid, (lane & 7) << 3)]) = raw;
        if constexpr (EmitNorm)
          l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(lrow0) * cols + col),
                             *reinterpret_cast<const float4*>(&raw));
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v0[j] = 0.f;
        *reinterpret_cast<uint4*>(&sm.sX[lane >> 3][swz_bf16_64(wid, (lane & 7) << 3)]) = make_uint4(0, 0, 0, 0);
      }
      const float4 is0 = sm.sP.inv_sm[0][lane];
      const float4 is1 = sm.sP.inv_sm[1][lane];
      v0[0] *= is0.x; v0[1] *= is0.y; v0[2] *= is0.z; v0[3] *= is0.w;
      v0[4] *= is1.x; v0[5] *= is1.y; v0[6] *= is1.z; v0[7] *= is1.w;

      walsh_hadamard_unscaled<256>(v0, lane);
      const __half s_h0 = quantize_store_lane<ActS8, 256, true>(v0, q_x, lrow0, col, cols, valid0);
      if (valid0 && lane == 0) sm.sSc[wid] = s_h0;

      cp_async_wait<0>();
      __syncthreads();

      if (g + 1 < num_g) fill_param(g + 1, same_mod, mod0);
      if (tid < kBMQ && bm + tid < scale_stride)
        s_x[std::size_t(g) * scale_stride + bm + tid] = (bm + tid < rows) ? sm.sSc[tid] : __float2half(0.f);

      uint4 ny0 = {};
      if constexpr (HasResidual) {
        if (nvalid0) {
          const std::uint64_t pf = l2::policy<l2::Evict::first>();
          const std::size_t nroff0 = std::size_t(begin + lrow0 + kBMQ) * cols;
          nx0 = l2::ld_kv<l2::Evict::first>(x + nroff0 + col, pf);
          ny0 = l2::ld_stream_256b<l2::Evict::first>(norm_a.y + nroff0 + col, pf);
        }
      }

      if (wid < 8) {
        const int wk = wid >> 2, wn = wid & 3;
        const int a_r = lane & 15, a_c = (lane >> 4) << 3;
        const int b_r = wn * 8 + (lane & 7), b_c = ((lane >> 3) & 1) << 3;
#pragma unroll
        for (int q_off = 0; q_off < 2; ++q_off) {
          const int q = wk * 2 + q_off;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            std::uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &sm.sX[q][swz_bf16_64(a_r, ks * 16 + a_c)]);
            ldmatrix_x2(b0, b1, &sm.sL[q][swz_bf16_64(b_r, ks * 16 + b_c)]);
            mma_bf16_m16n8k16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
          }
        }
      }

      if (nvalid0) {
        apply_res_accum(g, std::size_t(begin + lrow0 + kBMQ) * cols, nmod0, nx0, ny0, nsum0);
        set_slot(g, nx0);
      }
      __syncthreads();
    }

    if (!has_next) kernels::pdl_launch_dependents();
    float* sRed = reinterpret_cast<float*>(&sm.sX[0][0]);
    if (wid >= 4 && wid < 8) {
      const int wn = wid & 3, gid = lane >> 2, t4 = lane & 3, c0 = wn * 8 + t4 * 2;
      sRed[gid * kR + c0] = acc[0];
      sRed[gid * kR + c0 + 1] = acc[1];
      sRed[(gid + 8) * kR + c0] = acc[2];
      sRed[(gid + 8) * kR + c0 + 1] = acc[3];
    }
    __syncthreads();
    if (wid < 4) {
      const int wn = wid & 3, gid = lane >> 2, t4 = lane & 3, c0 = wn * 8 + t4 * 2;
      const int o0 = gid * kR + c0;
      const int o1 = (gid + 8) * kR + c0;
      const int r0_g = bm + gid, r1_g = r0_g + 8;
      if (r0_g < rows)
        *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0_g) * kR + c0) =
            __floats2bfloat162_rn(acc[0] + sRed[o0], acc[1] + sRed[o0 + 1]);
      if (r1_g < rows)
        *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r1_g) * kR + c0) =
            __floats2bfloat162_rn(acc[2] + sRed[o1], acc[3] + sRed[o1 + 1]);
    }

    if (has_next) {
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) nsum0 += __shfl_xor_sync(kAllLanes, nsum0, mask);
      inv_rms0 = nvalid0 ? rsqrtf(nsum0 * rcp_fast(float(cols)) + norm_a.eps) : 0.f;
      mod_idx0 = nmod0;
      same_mod = sync_same_mod(nvalid0, mod_idx0, mod0);
      if (num_g > 0) fill_param(0, same_mod, mod0);
      __syncthreads();
    }
  }
}

template <bool ActS8, bool IsSwiGLU, int GroupSize>
__global__ void __launch_bounds__(kWarpsQuant * 32)
    quantize_act_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                        std::conditional_t<ActS8, std::int8_t, std::uint8_t>* __restrict__ q_codes,
                        __half* __restrict__ s_x_gn, __nv_bfloat16* __restrict__ swiglu_out, int rows, int cols,
                        int scale_stride) {
  constexpr int kLanesPerGrp = GroupSize / 8;
  constexpr int kGrpsPerBlock = (kWarpsQuant * 32) / kLanesPerGrp;
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int groups = cols / GroupSize;
  const int gw = threadIdx.x / kLanesPerGrp;
  const int tg = threadIdx.x & (kLanesPerGrp - 1);

  for (int g = gw; g < groups; g += kGrpsPerBlock) {
    const int col = g * GroupSize + tg * 8;
    float v[8];
    read_input8(IsSwiGLU ? Input::swiglu : Input::plain, x, row, col, cols, v);
    if constexpr (IsSwiGLU) {
      uint4 raw;
      pack_bf16_8(v, raw);
      *reinterpret_cast<uint4*>(swiglu_out + std::size_t(row) * cols + col) = raw;
      unpack_bf16(raw, v);
    }
    if (smooth_scale) {
      float sm[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sm);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] /= sm[j];
    }
    walsh_hadamard<GroupSize>(v, tg);
    const __half s_h = quantize_store_lane<ActS8, GroupSize>(v, q_codes, row, col, cols);
    if (tg == 0) write_scale_with_tail(s_x_gn, g, row, rows, scale_stride, s_h);
  }
}

template <bool ActS8, int Passes, bool HasResidual, int GroupSize>
__global__ void __launch_bounds__(kWarpsQuant * 32, 2)
    quantize_norm_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                         int begin, int rows,
                         std::conditional_t<ActS8, std::int8_t, std::uint8_t>* __restrict__ q_codes,
                         __half* __restrict__ s_x_gn, __nv_bfloat16* __restrict__ norm_out, int cols,
                         int scale_stride) {
  constexpr int kLanesPerGrp = GroupSize / 8;
  constexpr int kGrpsPerBlock = (kWarpsQuant * 32) / kLanesPerGrp;
  __shared__ float warp_sum[kWarpsQuant];
  const int local_row = blockIdx.x;
  const int row = begin + local_row;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gw = threadIdx.x / kLanesPerGrp;
  const int tg = threadIdx.x & (kLanesPerGrp - 1);
  const int groups = cols / GroupSize;

  const int mod = norm::find_mod(a.ranges, a.count, a.row_mod, row);
  const std::size_t row_off = std::size_t(row) * cols;
  const std::size_t mod_off = std::size_t(mod) * a.stride;

  uint4 held[Passes];
  float sum_sq = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = gw + p * kGrpsPerBlock;
    if (g >= groups) continue;
    const int col = g * GroupSize + tg * 8;
    held[p] = *reinterpret_cast<const uint4*>(x + row_off + col);
    float v[8];
    unpack_bf16(held[p], v);
    if constexpr (HasResidual) {
      float yv[8], gv[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(a.y + row_off + col), yv);
      load_floats8(a.gate + mod_off + col, gv);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] += yv[j] * gv[j];
      pack_bf16_8(v, held[p]);
      *reinterpret_cast<uint4*>(x + row_off + col) = held[p];
      unpack_bf16(held[p], v);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sum_sq += v[j] * v[j];
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sum_sq += __shfl_xor_sync(kAllLanes, sum_sq, mask);
  if (lane == 0) warp_sum[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float s = lane < kWarpsQuant ? warp_sum[lane] : 0.f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) s += __shfl_xor_sync(kAllLanes, s, mask);
    if (lane == 0) warp_sum[0] = rsqrtf(s / float(cols) + a.eps);
  }
  __syncthreads();
  const float inv_rms = warp_sum[0];

#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = gw + p * kGrpsPerBlock;
    if (g >= groups) continue;
    const int col = g * GroupSize + tg * 8;
    float v[8], wv[8], sc[8], sh[8];
    unpack_bf16(held[p], v);
    unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
    load_floats8(a.scale + mod_off + col, sc);
    load_floats8(a.shift + mod_off + col, sh);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = v[j] * inv_rms * wv[j] * (1.f + sc[j]) + sh[j];
    uint4 rounded;
    pack_bf16_8(v, rounded);
    *reinterpret_cast<uint4*>(norm_out + std::size_t(local_row) * cols + col) = rounded;
    unpack_bf16(rounded, v);

    if (smooth_scale) {
      float sm[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sm);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] /= sm[j];
    }
    walsh_hadamard<GroupSize>(v, tg);
    const __half s_h = quantize_store_lane<ActS8, GroupSize>(v, q_codes, local_row, col, cols);
    if (tg == 0) write_scale_with_tail(s_x_gn, g, local_row, rows, scale_stride, s_h);
  }
}

template <bool ActS8, int Passes, int GroupSize>
void launch_quantize_norm_generic(int passes, NormArgs a, bool has_residual, __nv_bfloat16* x,
                                  const __nv_bfloat16* smooth_scale, int begin, int rows,
                                  std::conditional_t<ActS8, std::int8_t, std::uint8_t>* codes, __half* s_x,
                                  __nv_bfloat16* norm_out, int cols, int scale_stride, cudaStream_t stream) {
  if (passes == Passes) {
    if (has_residual)
      quantize_norm_kernel<ActS8, Passes, true, GroupSize><<<rows, kWarpsQuant * 32, 0, stream>>>(
          a, x, smooth_scale, begin, rows, codes, s_x, norm_out, cols, scale_stride);
    else
      quantize_norm_kernel<ActS8, Passes, false, GroupSize><<<rows, kWarpsQuant * 32, 0, stream>>>(
          a, x, smooth_scale, begin, rows, codes, s_x, norm_out, cols, scale_stride);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < kMaxNormPasses) {
    launch_quantize_norm_generic<ActS8, Passes + 1, GroupSize>(passes, a, has_residual, x, smooth_scale, begin, rows,
                                                               codes, s_x, norm_out, cols, scale_stride, stream);
  } else {
    throw std::runtime_error(std::string(ActS8 ? "w4a8" : "int4") + " quantize_norm: " + std::to_string(cols) +
                             " cols exceed limit");
  }
}

template <bool ActS8>
std::size_t coded_bytes_impl(Input input, int rows, int cols, int rank, int group) {
  const int stride = align_stride(rows);
  const int grp = (group == 256) ? 256 : ((group == 128) ? 128 : 64);
  const std::size_t code_bytes = ActS8 ? (std::size_t(rows) * cols) : (std::size_t(rows) * (cols / 2));
  std::size_t off = 0;
  off = round_up(off + code_bytes, std::size_t(128));
  off = round_up(off + std::size_t(cols / grp) * stride * sizeof(__half), std::size_t(128));
  off = round_up(off + std::size_t(rows) * rank * sizeof(__nv_bfloat16), std::size_t(128));
  if (input == Input::swiglu) off = round_up(off + std::size_t(rows) * cols * sizeof(__nv_bfloat16), std::size_t(128));
  return off;
}

template <bool ActS8>
Coded quantize_impl(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
                    cudaStream_t stream) {
  using CodeT = std::conditional_t<ActS8, std::int8_t, std::uint8_t>;
  constexpr const char* kTag = ActS8 ? "w4a8" : "int4";
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (cols % grp != 0) throw std::runtime_error(std::string(kTag) + " quantize: cols must be divisible by group_size");
  const int stride = align_stride(rows);
  int4::detail::Bump bump{static_cast<std::uint8_t*>(memory)};
  auto* codes = bump.take<CodeT>(ActS8 ? (std::size_t(rows) * cols) : (std::size_t(rows) * (cols / 2)));
  auto* s_x = bump.take<__half>(std::size_t(cols / grp) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * w.rank);
  __nv_bfloat16* swiglu_buf =
      (input == Input::swiglu) ? bump.take<__nv_bfloat16>(std::size_t(rows) * cols) : nullptr;

  if (rows > 0) {
    const bool fused_128 = !ActS8 && input == Input::plain && grp == 128 && w.rank == 64 && w.lora_down != nullptr;
    if (input == Input::plain && grp == 256 && w.rank == 32 && w.lora_down != nullptr) {
      NormArgs dummy{};
      const int grid = (rows + 31) / 32;
      const bool pdl = kernels::device_supports_pdl();
      configure_smem<fused_q256_lora_down_r32_kernel<ActS8, false, false, false>, true>(0);
      CUDA_CHECK(kernels::pdl_launch(
          fused_q256_lora_down_r32_kernel<ActS8, false, false, false>, dim3(grid), dim3(256), 0, stream, pdl,
          const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes, s_x, lora_t, dummy, 0, rows, cols, stride,
          static_cast<__nv_bfloat16*>(nullptr)));
    } else if (fused_128) {
      if constexpr (!ActS8) {
        const int grid = (rows + 31) / 32;
        NormArgs dummy{};
        fused_q128_lora_down_kernel<false, false><<<grid, 256, 0, stream>>>(
            const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes, s_x, lora_t, dummy, 0, rows, cols, stride);
        CUDA_CHECK(cudaGetLastError());
      }
    } else {
#ifndef TELA_W4A4_BUILDING_SHARED
      if (input == Input::plain && w.lora_down != nullptr)
        perf::state().note(ActS8 ? "w4a8_unfused_quant" : "int4_unfused_quant",
                           "group/rank mismatch; unfused quant + cublasLt lora_down");
#endif
      auto launch_act = [&]<int G>() {
        if (input == Input::swiglu)
          quantize_act_kernel<ActS8, true, G><<<rows, kWarpsQuant * 32, 0, stream>>>(
              x, w.smooth_scale, codes, s_x, swiglu_buf, rows, cols, stride);
        else
          quantize_act_kernel<ActS8, false, G><<<rows, kWarpsQuant * 32, 0, stream>>>(
              x, w.smooth_scale, codes, s_x, nullptr, rows, cols, stride);
      };
      if (grp == 256) launch_act.template operator()<256>();
      else if (grp == 128) launch_act.template operator()<128>();
      else launch_act.template operator()<64>();
      CUDA_CHECK(cudaGetLastError());
      run_lora_down(input == Input::swiglu ? swiglu_buf : x, w, rows, lora_t, stream);
    }
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, w.rank, grp};
}

template <bool ActS8>
Coded quantize_norm_impl(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w,
                         void* memory, __nv_bfloat16* smooth_out, cudaStream_t stream) {
  using CodeT = std::conditional_t<ActS8, std::int8_t, std::uint8_t>;
  constexpr const char* kTag = ActS8 ? "w4a8" : "int4";
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (cols % grp != 0)
    throw std::runtime_error(std::string(kTag) + " quantize_norm: cols must be divisible by group_size");
  const int stride = align_stride(rows);
  int4::detail::Bump bump{static_cast<std::uint8_t*>(memory)};
  auto* codes = bump.take<CodeT>(ActS8 ? (std::size_t(rows) * cols) : (std::size_t(rows) * (cols / 2)));
  auto* s_x = bump.take<__half>(std::size_t(cols / grp) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * w.rank);

  if (rows > 0) {
    const NormArgs args{norm.weight,
                        norm.eps,
                        norm.shift,
                        norm.scale,
                        norm.residual ? norm.residual->gate : nullptr,
                        norm.residual ? norm.residual->y : nullptr,
                        norm.stride,
                        norm.count,
                        norm.ranges,
                        norm.row_mod};
    const bool has_res = norm.residual.has_value();
    const bool fused_128 = !ActS8 && grp == 128 && w.rank == 64 && w.lora_down != nullptr;
    if (grp == 256 && w.rank == 32 && w.lora_down != nullptr) {
      const int sm_count = kernels::device_sm_count();
      const bool pdl = kernels::device_supports_pdl();
      const bool use_g21 =
          (cols <= kNormG21MaxGroups * 256) && kernels::device_smem_per_block_optin() >= int(kNormG21Smem);
      auto launch_q256 = [&]<bool Res, bool Emit>() {
        if (use_g21) {
          configure_smem<fused_q256_norm_lora_down_r32_g21_kernel<ActS8, Res, Emit>, true>(int(kNormG21Smem));
          const int num_tiles = (rows + 15) / 16;
          const int grid = std::min(num_tiles, sm_count);
          CUDA_CHECK(kernels::pdl_launch(fused_q256_norm_lora_down_r32_g21_kernel<ActS8, Res, Emit>, dim3(grid),
                                         dim3(512), kNormG21Smem, stream, pdl, x, w.smooth_scale, w.lora_down, codes,
                                         s_x, lora_t, args, begin, rows, cols, stride, Emit ? smooth_out : nullptr));
        } else {
          const int grid = (rows + 31) / 32;
          configure_smem<fused_q256_lora_down_r32_kernel<ActS8, true, Res, Emit>, true>(0);
          CUDA_CHECK(kernels::pdl_launch(fused_q256_lora_down_r32_kernel<ActS8, true, Res, Emit>, dim3(grid), dim3(256),
                                         0, stream, pdl, x, w.smooth_scale, w.lora_down, codes, s_x, lora_t, args,
                                         begin, rows, cols, stride, Emit ? smooth_out : nullptr));
        }
      };
      if (has_res) {
        if (smooth_out) launch_q256.template operator()<true, true>();
        else launch_q256.template operator()<true, false>();
      } else {
        if (smooth_out) launch_q256.template operator()<false, true>();
        else launch_q256.template operator()<false, false>();
      }
    } else if (fused_128) {
      if constexpr (!ActS8) {
        const int grid = (rows + 31) / 32;
        auto launch_q128 = [&]<bool Res, bool Emit>() {
          fused_q128_lora_down_kernel<true, Res, Emit><<<grid, 256, 0, stream>>>(
              x, w.smooth_scale, w.lora_down, codes, s_x, lora_t, args, begin, rows, cols, stride,
              Emit ? smooth_out : nullptr);
        };
        if (has_res) {
          if (smooth_out) launch_q128.template operator()<true, true>();
          else launch_q128.template operator()<true, false>();
        } else {
          if (smooth_out) launch_q128.template operator()<false, true>();
          else launch_q128.template operator()<false, false>();
        }
        CUDA_CHECK(cudaGetLastError());
      }
    } else {
#ifndef TELA_W4A4_BUILDING_SHARED
      if (w.lora_down != nullptr)
        perf::state().note(ActS8 ? "w4a8_unfused_quant_norm" : "int4_unfused_quant_norm",
                           "group/rank mismatch; unfused quant_norm + cublasLt lora_down");
#endif
      const int groups = cols / grp;
      const int grps_per_blk = (grp == 256) ? kFWarpsPerBlock : ((grp == 128) ? kHWarpsPerBlock : kQWarpsPerBlock);
      const int passes = (groups + grps_per_blk - 1) / grps_per_blk;
      auto launch_norm = [&]<int G>() {
        launch_quantize_norm_generic<ActS8, 1, G>(passes, args, has_res, x, w.smooth_scale, begin, rows, codes, s_x,
                                                  smooth_out, cols, stride, stream);
      };
      if (grp == 256) launch_norm.template operator()<256>();
      else if (grp == 128) launch_norm.template operator()<128>();
      else launch_norm.template operator()<64>();
      run_lora_down(smooth_out, w, rows, lora_t, stream);
    }
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, w.rank, grp};
}

template <class Launch>
void dispatch_residual_groups(int rows, int cols, int group, const char* op, Launch&& launch) {
  if (group != 64 && group != 128 && group != 256)
    throw std::runtime_error("int4: unsupported group_size " + std::to_string(group));
  if (cols % group != 0) throw std::runtime_error(std::string("int4 ") + op + ": cols must be divisible by group");
  const int total = rows * (cols / group);
  if (group == 256) launch.template operator()<256>((total + 7) / 8);
  else if (group == 128) launch.template operator()<128>((total + 15) / 16);
  else launch.template operator()<64>((total + 31) / 32);
  CUDA_CHECK(cudaGetLastError());
}

Weight layout_weight(int4::detail::Bump& bump, int rows, int cols, int rank, int group) {
  if (group != 64 && group != 128 && group != 256)
    throw std::runtime_error("int4: unsupported group_size " + std::to_string(group));
  if (cols % group != 0)
    throw std::runtime_error("int4: cols (" + std::to_string(cols) + ") must be divisible by " + std::to_string(group));
  Weight w;
  w.codes = bump.take<std::uint8_t>(std::size_t(rows) * (cols / 2));
  w.w_scale = bump.take<__half>(std::size_t(cols / group) * rows);
  w.lora_up = rank > 0 ? bump.take<__nv_bfloat16>(std::size_t(rows) * rank) : nullptr;
  w.lora_down = rank > 0 ? bump.take<__nv_bfloat16>(std::size_t(rank) * cols) : nullptr;
  w.smooth_scale = bump.take<__nv_bfloat16>(std::size_t(cols));
  w.rows = rows;
  w.cols = cols;
  w.rank = rank;
  w.group_size = group;
  return w;
}

}

namespace int4 {

namespace detail {

void launch_quantize_act(const __nv_bfloat16* x, const __nv_bfloat16* smooth_scale, std::uint8_t* codes, __half* s_x,
                         int rows, int cols, int scale_stride, int group_size, cudaStream_t stream) {
  auto launch = [&]<int G>() {
    quantize_act_kernel<false, false, G><<<rows, kWarpsQuant * 32, 0, stream>>>(
        x, smooth_scale, codes, s_x, nullptr, rows, cols, scale_stride);
  };
  if (group_size == 256) launch.template operator()<256>();
  else if (group_size == 128) launch.template operator()<128>();
  else launch.template operator()<64>();
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t weight_bytes(int rows, int cols, int rank, int group) {
  int4::detail::Bump bump{nullptr};
  layout_weight(bump, rows, cols, rank, group);
  return bump.off;
}

Weight place_weight(void* memory, int rows, int cols, int rank, int group) {
  int4::detail::Bump bump{static_cast<std::uint8_t*>(memory)};
  return layout_weight(bump, rows, cols, rank, group);
}

void prepare_weight(const __half* w_scale_nk, const __nv_bfloat16* lora_down_raw, const __nv_bfloat16* smooth_scale,
                    const Weight& out, cudaStream_t stream) {
  const int grp = (out.group_size == 256) ? 256 : ((out.group_size == 128) ? 128 : 64);
  const int groups = out.cols / grp;
  {
    const dim3 block(32, 8);
    const dim3 grid((out.rows + 31) / 32, (groups + 7) / 8);
    transpose_scale_kernel<<<grid, block, 0, stream>>>(w_scale_nk, const_cast<__half*>(out.w_scale), out.rows, groups);
    CUDA_CHECK(cudaGetLastError());
  }
  if (smooth_scale != nullptr) {
    if (out.smooth_scale != nullptr && out.smooth_scale != smooth_scale) {
      CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(out.smooth_scale), smooth_scale,
                                 std::size_t(out.cols) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    if (out.rank > 0 && lora_down_raw != nullptr) {
      const int total = out.rank * out.cols;
      fold_smooth_lora_down_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          lora_down_raw, smooth_scale, const_cast<__nv_bfloat16*>(out.lora_down), out.rank, out.cols);
      CUDA_CHECK(cudaGetLastError());
    }
  } else if (out.rank > 0 && lora_down_raw != nullptr && out.lora_down != lora_down_raw) {
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(out.lora_down), lora_down_raw,
                               std::size_t(out.rank) * out.cols * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  }
}

std::size_t coded_bytes(Input input, int rows, int cols, int rank, int group) {
  return coded_bytes_impl<false>(input, rows, cols, rank, group);
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
               cudaStream_t stream) {
  return quantize_impl<false>(input, x, rows, cols, w, memory, stream);
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream) {
  return quantize_norm_impl<false>(norm, x, begin, rows, cols, w, memory, smooth_out, stream);
}

void quantize_residual_weight(const float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                              __half* w_scale_nk, cudaStream_t stream, int group) {
  dispatch_residual_groups(rows, cols, group, "quantize_residual_weight", [&]<int G>(int blocks) {
    quantize_residual_weight_kernel<G><<<blocks, 256, 0, stream>>>(residual, rows, cols, clip_ratio, q_weight, w_scale_nk);
  });
}

void add_dequant_residual_weight(float* residual, int rows, int cols, const std::uint8_t* q_weight,
                                 const __half* w_scale_nk, cudaStream_t stream, int group) {
  dispatch_residual_groups(rows, cols, group, "add_dequant_residual_weight", [&]<int G>(int blocks) {
    add_dequant_residual_weight_kernel<G><<<blocks, 256, 0, stream>>>(residual, rows, cols, q_weight, w_scale_nk);
  });
}

}

namespace w4a8 {

std::size_t coded_bytes(Input input, int rows, int cols, int rank, int group) {
  return coded_bytes_impl<true>(input, rows, cols, rank, group);
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
               cudaStream_t stream) {
  return quantize_impl<true>(input, x, rows, cols, w, memory, stream);
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream) {
  return quantize_norm_impl<true>(norm, x, begin, rows, cols, w, memory, smooth_out, stream);
}

}

}

#include "kernels/linear/int4_common.cuh"
#ifndef TELA_W4A4_BUILDING_SHARED
#include "core/perf.h"
#endif

#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3::linear {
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
};

template <bool ActS8, int GroupSize, bool ApplyNorm = false>
__device__ __forceinline__ __half quantize_store_lane(
    const float (&v)[8], std::conditional_t<ActS8, std::int8_t, std::uint8_t>* q_codes,
    int row, int col, int cols, bool valid = true) {
  __half s_h;
  if constexpr (ActS8) {
    const uint2 pk = quantize_group_s8_pack<GroupSize, ApplyNorm>(v, s_h);
    if (valid) {
      l2::st8<l2::Evict::first>(q_codes + std::size_t(row) * cols + col, pk, l2::policy<l2::Evict::first>());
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
    quantize_residual_weight_err_kernel(float* __restrict__ residual, int rows, int cols, float clip_ratio,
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

  float orig[8], v[8];
  load_floats8(residual + std::size_t(row) * cols + col, orig);
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = orig[j];
  walsh_hadamard<GroupSize>(v, tg);
  __half s_h;
  const std::uint32_t packed = quantize_group_pack<GroupSize>(v, clip_ratio, s_h);
  *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (tg == 0) w_scale_nk[std::size_t(row) * groups + g] = s_h;

  const float s_f = __half2float(s_h);
  float dq[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int nib = static_cast<int>((packed >> (4 * j)) & 0xFu);
    dq[j] = float(nib >= 8 ? (nib - 16) : nib) * s_f;
  }
  walsh_hadamard<GroupSize>(dq, tg);
  float* dst = residual + std::size_t(row) * cols + col;
  reinterpret_cast<float4*>(dst)[0] = make_float4(orig[0] - dq[0], orig[1] - dq[1], orig[2] - dq[2], orig[3] - dq[3]);
  reinterpret_cast<float4*>(dst)[1] = make_float4(orig[4] - dq[4], orig[5] - dq[5], orig[6] - dq[6], orig[7] - dq[7]);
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
        const int mod = find_mod(norm_a.ranges, norm_a.count, row);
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

// Reuses one 32x256 L_down SMEM stage across 2x16-row tiles (24.6 KB SMEM, 4 CTAs/SM, 0 spills).
template <bool ActS8, bool HasNorm, bool HasResidual, bool EmitNorm = false>
__global__ void __launch_bounds__(256, 4)
    fused_q256_lora_down_r32_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                                    const __nv_bfloat16* __restrict__ l_down,
                                    std::conditional_t<ActS8, std::int8_t, std::uint8_t>* __restrict__ q_x,
                                    __half* __restrict__ s_x, __nv_bfloat16* __restrict__ t_out, NormArgs norm_a,
                                    int begin, int rows, int cols, int scale_stride,
                                    __nv_bfloat16* __restrict__ norm_out = nullptr) {
  constexpr int kInner = 1;
  constexpr int kOuter = HasNorm ? 1 : 2;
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

  float inv_rms_row[2] = {0.f, 0.f};
  std::size_t mod_off_row[2] = {0, 0};
  if constexpr (HasNorm) {
    const int lr0 = wid, lr1 = wid + 8;
    const bool v0 = (bm + lr0 < rows);
    const bool v1 = (bm + lr1 < rows);
    const int row0 = begin + (v0 ? (bm + lr0) : 0);
    const int row1 = begin + (v1 ? (bm + lr1) : 0);
    const std::size_t roff0 = std::size_t(row0) * cols;
    const std::size_t roff1 = std::size_t(row1) * cols;
    if (v0) mod_off_row[0] = std::size_t(find_mod(norm_a.ranges, norm_a.count, row0)) * norm_a.stride;
    if (v1) mod_off_row[1] = std::size_t(find_mod(norm_a.ranges, norm_a.count, row1)) * norm_a.stride;

    float sum0 = 0.f, sum1 = 0.f;
    for (int g = 0; g < num_g; ++g) {
      const int col = g * kBKQ + lane * 8;
      const std::uint64_t pf = l2::policy<l2::Evict::first>();
      uint4 raw0 = v0 ? l2::ld_rw<l2::Evict::first>(x + roff0 + col, pf) : make_uint4(0, 0, 0, 0);
      uint4 raw1 = v1 ? l2::ld_rw<l2::Evict::first>(x + roff1 + col, pf) : make_uint4(0, 0, 0, 0);
      if (v0) {
        float vf[8];
        unpack_bf16(raw0, vf);
        if constexpr (HasResidual) {
          float yv[8], gv[8];
          unpack_bf16(l2::ld_stream<l2::Evict::first>(norm_a.y + roff0 + col, pf), yv);
          load_floats8(norm_a.gate + mod_off_row[0] + col, gv);
#pragma unroll
          for (int j = 0; j < 8; ++j) vf[j] += yv[j] * gv[j];
          pack_bf16_8(vf, raw0);
          l2::st16<l2::Evict::first>(x + roff0 + col, raw0, pf);
          unpack_bf16(raw0, vf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum0 += vf[j] * vf[j];
      }
      if (v1) {
        float vf[8];
        unpack_bf16(raw1, vf);
        if constexpr (HasResidual) {
          float yv[8], gv[8];
          unpack_bf16(l2::ld_stream<l2::Evict::first>(norm_a.y + roff1 + col, pf), yv);
          load_floats8(norm_a.gate + mod_off_row[1] + col, gv);
#pragma unroll
          for (int j = 0; j < 8; ++j) vf[j] += yv[j] * gv[j];
          pack_bf16_8(vf, raw1);
          l2::st16<l2::Evict::first>(x + roff1 + col, raw1, pf);
          unpack_bf16(raw1, vf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum1 += vf[j] * vf[j];
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum0 += __shfl_xor_sync(kAllLanes, sum0, mask);
      sum1 += __shfl_xor_sync(kAllLanes, sum1, mask);
    }
    if (v0) inv_rms_row[0] = rsqrtf(sum0 / float(cols) + norm_a.eps);
    if (v1) inv_rms_row[1] = rsqrtf(sum1 / float(cols) + norm_a.eps);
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

  for (int g = 0; g < num_g; ++g) {
    const int k0 = g * kBKQ;

    const std::uint64_t pl = l2::policy<l2::Evict::last>();
#pragma unroll
    for (int q = 0; q < 4; ++q)
      l2::cp_async16<l2::Evict::last>(&sL[q][swz_bf16_64(l_r, l_c)],
                                      l_down + std::size_t(l_r) * cols + k0 + q * 64 + l_c, pl);
    cp_async_commit();

    float inv_sm[8];
    load_inv_smooth(smooth_scale, k0 + lane * 8, inv_sm);

    float wv[8];
    if constexpr (HasNorm) unpack_bf16(*reinterpret_cast<const uint4*>(norm_a.weight + k0 + lane * 8), wv);

#pragma unroll
    for (int ot = 0; ot < kOuter; ++ot) {
      const int bm_ot = bm + ot * kStepM;
      const std::uint64_t pf = l2::policy<l2::Evict::first>();
#pragma unroll
      for (int it = 0; it < kInner; ++it) {
        const int lr_base = it * kTileM;
        const int bm_it = bm_ot + lr_base;
        const int lrow0 = bm_it + wid, lrow1 = bm_it + wid + 8;
        uint4 raw0 = {0, 0, 0, 0}, raw1 = {0, 0, 0, 0};
        if (lrow0 < rows) {
          const std::size_t sr = HasNorm ? std::size_t(begin + lrow0) : std::size_t(lrow0);
          raw0 = HasNorm ? l2::ld_rw<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf)
                         : l2::ld_stream<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf);
        }
        if (lrow1 < rows) {
          const std::size_t sr = HasNorm ? std::size_t(begin + lrow1) : std::size_t(lrow1);
          raw1 = HasNorm ? l2::ld_rw<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf)
                         : l2::ld_stream<l2::Evict::first>(x + sr * cols + k0 + lane * 8, pf);
        }
        if constexpr (!HasNorm) {
          *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(lr_base + wid, c_x)]) = raw0;
          *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(lr_base + wid + 8, c_x)]) = raw1;
        }

#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int lr = lr_base + wid + ri * 8;
          const int local_row = bm_ot + lr;
          uint4 raw;
          if constexpr (!HasNorm) {
            raw = (ri == 0) ? raw0 : *reinterpret_cast<const uint4*>(&sX[h_x][swz_bf16_64(lr, c_x)]);
          } else {
            raw = (ri == 0) ? raw0 : raw1;
          }
          float v[8];
          if (local_row < rows) {
            unpack_bf16(raw, v);
            if constexpr (HasNorm) {
              float sc[8], sh[8];
              load_floats8(norm_a.scale + mod_off_row[ri] + k0 + lane * 8, sc);
              load_floats8(norm_a.shift + mod_off_row[ri] + k0 + lane * 8, sh);
              const float ir = inv_rms_row[ri];
#pragma unroll
              for (int j = 0; j < 8; ++j) v[j] = v[j] * ir * wv[j] * (1.f + sc[j]) + sh[j];
              pack_bf16_8(v, raw);
              unpack_bf16(raw, v);
              *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(lr, c_x)]) = raw;
              if constexpr (EmitNorm)
                l2::st16<l2::Evict::first>(norm_out + std::size_t(local_row) * cols + k0 + lane * 8, raw, pf);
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
            mma_bf16_m16n8k16(acc[ot][it][0], acc[ot][it][1], acc[ot][it][2], acc[ot][it][3], a0, a1, a2, a3, b0, b1);
          }
        }
      }
      __syncthreads();
    }
  }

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

  const int mod = find_mod(a.ranges, a.count, row);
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
      const int grid = (rows + 31) / 32;
      NormArgs dummy{};
      fused_q256_lora_down_r32_kernel<ActS8, false, false><<<grid, 256, 0, stream>>>(
          const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes, s_x, lora_t, dummy, 0, rows, cols, stride);
      CUDA_CHECK(cudaGetLastError());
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
                        norm.ranges};
    const bool has_res = norm.residual.has_value();
    const bool fused_128 = !ActS8 && grp == 128 && w.rank == 64 && w.lora_down != nullptr;
    if (grp == 256 && w.rank == 32 && w.lora_down != nullptr) {
      const int grid = (rows + 15) / 16;
      auto launch_q256 = [&]<bool Res, bool Emit>() {
        fused_q256_lora_down_r32_kernel<ActS8, true, Res, Emit><<<grid, 256, 0, stream>>>(
            x, w.smooth_scale, w.lora_down, codes, s_x, lora_t, args, begin, rows, cols, stride,
            Emit ? smooth_out : nullptr);
      };
      if (has_res) {
        if (smooth_out) launch_q256.template operator()<true, true>();
        else launch_q256.template operator()<true, false>();
      } else {
        if (smooth_out) launch_q256.template operator()<false, true>();
        else launch_q256.template operator()<false, false>();
      }
      CUDA_CHECK(cudaGetLastError());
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
  if (group != 64 && group != 128 && group != 256) throw std::runtime_error("int4: unsupported group_size " + std::to_string(group));
  if (cols % group != 0)
    throw std::runtime_error("int4: cols (" + std::to_string(cols) + ") must be divisible by " + std::to_string(group));
  std::size_t off = 0;
  off = round_up(off + std::size_t(rows) * (cols / 2), std::size_t(128));
  off = round_up(off + std::size_t(cols / group) * rows * sizeof(__half), std::size_t(128));
  off = round_up(off + std::size_t(rows) * rank * sizeof(__nv_bfloat16), std::size_t(128));
  off = round_up(off + std::size_t(rank) * cols * sizeof(__nv_bfloat16), std::size_t(128));
  off = round_up(off + std::size_t(cols) * sizeof(__nv_bfloat16), std::size_t(128));
  return off;
}

Weight place_weight(void* memory, int rows, int cols, int rank, int group) {
  if (group != 64 && group != 128 && group != 256) throw std::runtime_error("int4: unsupported group_size " + std::to_string(group));
  int4::detail::Bump bump{static_cast<std::uint8_t*>(memory)};
  Weight w;
  w.codes = bump.take<std::uint8_t>(std::size_t(rows) * (cols / 2));
  w.w_scale = bump.take<__half>(std::size_t(cols / group) * rows);
  w.lora_up = bump.take<__nv_bfloat16>(std::size_t(rows) * rank);
  w.lora_down = bump.take<__nv_bfloat16>(std::size_t(rank) * cols);
  w.smooth_scale = bump.take<__nv_bfloat16>(std::size_t(cols));
  w.rows = rows;
  w.cols = cols;
  w.rank = rank;
  w.group_size = group;
  return w;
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

void quantize_residual_weight_err(float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                                  __half* w_scale_nk, cudaStream_t stream, int group) {
  dispatch_residual_groups(rows, cols, group, "quantize_residual_weight_err", [&]<int G>(int blocks) {
    quantize_residual_weight_err_kernel<G><<<blocks, 256, 0, stream>>>(residual, rows, cols, clip_ratio, q_weight, w_scale_nk);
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

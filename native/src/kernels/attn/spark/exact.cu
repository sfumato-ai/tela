#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>

namespace tela::attn::spark {
namespace {

constexpr int warps = tile / 16, threads = warps * 32;
constexpr int out_tiles = head_dim / 8;
constexpr int pv_chunks = tile / 32;
constexpr int tile_bytes = tile * head_dim;

namespace ptx = tela::attn::ptx;
using ptx::k_i2f_bias;
using ptx::s32_to_f32_biased;

struct ExactParams {
  const std::int8_t* q;
  const float* q_scale;
  const float* q_sink;
  const std::int8_t* k;
  const float2* k_scale;
  const std::int8_t* v_t;
  const float* v_scale;
  const std::uint16_t* keys;
  const std::int32_t* key_count;
  const std::int8_t* summary_k;
  const float2* summary_scale;
  const std::int8_t* summary_v;
  const std::uint32_t* unrouted;
  const std::int32_t* query_permutation;
  const std::int32_t* order;
  __nv_bfloat16* out;
  __half* split_o;
  float2* split_ml;
  int video_tokens, queries, rows, active_rows, heads, kv_heads, group, out_heads, tiles, padded, sink_first, dense_rows, splits;
  float pv_tau;
};

__global__ void __launch_bounds__(256) convert_v_to_e4m3(std::int8_t* __restrict__ data, std::size_t n_uint4) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  uint4* ptr = reinterpret_cast<uint4*>(data);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_uint4; i += stride) {
    uint4 v = l2::ld_rw<l2::Evict::first>(ptr + i, pol);
    v.x = s8x4_to_e4m3x4(v.x);
    v.y = s8x4_to_e4m3x4(v.y);
    v.z = s8x4_to_e4m3x4(v.z);
    v.w = s8x4_to_e4m3x4(v.w);
    l2::st16<l2::Evict::first>(ptr + i, v, pol);
  }
}

constexpr float k_fp8_shift = 8.0f;

__device__ __forceinline__ float4 ld_shared_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void tile_qk_scores_fp8_spec(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                                        uint32_t ss_base, const float (&q_scale)[2],
                                                        const float (&m_r)[2], int lane, float (&p)[k_score_tiles][4],
                                                        float (&bmax)[2], uint32_t (&pa0)[4], float (&sum0)[2]) {
  const int qd = lane & 3, r = lane & 7, col = lane >> 3;
  const uint32_t ss_lane = ss_base + uint32_t(qd * 16);
  const float ref0 = k_fp8_shift - m_r[0], ref1 = k_fp8_shift - m_r[1];
  uint32_t b[2][4];
  ptx::ldsm4(b[0], sk_base + ptx::swizzle_xor8(r, col, k_row));
  float e00 = 0.f, e01 = 0.f, e10 = 0.f, e11 = 0.f;
  float e02 = 0.f, e03 = 0.f, e12 = 0.f, e13 = 0.f;
  float s0_acc = 0.f, s1_acc = 0.f;
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int base_n = grp * 4;
    std::int32_t s[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], sk_base + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, col, k_row));
      else ptx::ldsm4(b[cur ^ 1], sk_base + ptx::swizzle_xor8(base_n * 8 + r, 4 + col, k_row));
      ptx::mma_s8_sat(s[n], qa[0], b[cur][0], b[cur][1]);
      if (grp == 1) {
        if (n == 0) e00 = ptx::ex2_pinned(p[0][0] + ref0);
        else if (n == 1) e10 = ptx::ex2_pinned(p[1][0] + ref0);
        else if (n == 2) e02 = ptx::ex2_pinned(p[0][2] + ref1);
        else e12 = ptx::ex2_pinned(p[1][2] + ref1);
      }
      ptx::mma_s8_sat(s[n], qa[1], b[cur][2], b[cur][3]);
      if (grp == 1) {
        if (n == 0) e01 = ptx::ex2_pinned(p[0][1] + ref0);
        else if (n == 1) {
          e11 = ptx::ex2_pinned(p[1][1] + ref0);
          pa0[0] = ptx::pack_e4m3(e00, e01, e10, e11);
          s0_acc = (e00 + e01) + (e10 + e11);
        } else if (n == 2) e03 = ptx::ex2_pinned(p[0][3] + ref1);
        else {
          e13 = ptx::ex2_pinned(p[1][3] + ref1);
          pa0[1] = ptx::pack_e4m3(e02, e03, e12, e13);
          s1_acc = (e02 + e03) + (e12 + e13);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], sk_base + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, 4 + col, k_row));
      else if (grp == 0) ptx::ldsm4(b[cur ^ 1], sk_base + ptx::swizzle_xor8(4 * 8 + r, col, k_row));
      ptx::mma_s8_sat(s[n], qa[2], b[cur][0], b[cur][1]);
      if (grp == 1) {
        if (n == 0) e00 = ptx::ex2_pinned(p[2][0] + ref0);
        else if (n == 1) e10 = ptx::ex2_pinned(p[3][0] + ref0);
        else if (n == 2) e02 = ptx::ex2_pinned(p[2][2] + ref1);
        else e12 = ptx::ex2_pinned(p[3][2] + ref1);
      }
      ptx::mma_s8_sat(s[n], qa[3], b[cur][2], b[cur][3]);
      if (grp == 1) {
        if (n == 0) e01 = ptx::ex2_pinned(p[2][1] + ref0);
        else if (n == 1) {
          e11 = ptx::ex2_pinned(p[3][1] + ref0);
          pa0[2] = ptx::pack_e4m3(e00, e01, e10, e11);
          s0_acc += (e00 + e01) + (e10 + e11);
          sum0[0] = s0_acc;
        } else if (n == 2) e03 = ptx::ex2_pinned(p[2][3] + ref1);
        else {
          e13 = ptx::ex2_pinned(p[3][3] + ref1);
          pa0[3] = ptx::pack_e4m3(e02, e03, e12, e13);
          s1_acc += (e02 + e03) + (e12 + e13);
          sum0[1] = s1_acc;
        }
      }
      const int nt = base_n + n;
      const float4 kb = ld_shared_f4(ss_lane + uint32_t(nt * 64));
      const float s0x = q_scale[0] * kb.x, s0z = q_scale[0] * kb.z;
      const float s1x = q_scale[1] * kb.x, s1z = q_scale[1] * kb.z;
      p[nt][0] = fmaf(s32_to_f32_biased(s[n][0]), s0x, fmaf(-k_i2f_bias, s0x, kb.y));
      p[nt][1] = fmaf(s32_to_f32_biased(s[n][1]), s0z, fmaf(-k_i2f_bias, s0z, kb.w));
      p[nt][2] = fmaf(s32_to_f32_biased(s[n][2]), s1x, fmaf(-k_i2f_bias, s1x, kb.y));
      p[nt][3] = fmaf(s32_to_f32_biased(s[n][3]), s1z, fmaf(-k_i2f_bias, s1z, kb.w));
      bmax[0] = fmaxf(bmax[0], fmaxf(p[nt][0], p[nt][1]));
      bmax[1] = fmaxf(bmax[1], fmaxf(p[nt][2], p[nt][3]));
    }
  }
}

__device__ __forceinline__ void tile_qk_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                               uint32_t ss_base, const float (&q_scale)[2], int lane,
                                               float (&p)[k_score_tiles][4], float (&bmax)[2]) {
  const int qd = lane & 3, r = lane & 7, col = lane >> 3;
  const uint32_t ss_lane = ss_base + uint32_t(qd * 16);
  uint32_t b[2][4];
  ptx::ldsm4(b[0], sk_base + ptx::swizzle_xor8(r, col, k_row));
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s[4] = {0, 0, 0, 0};
    ptx::ldsm4(b[1], sk_base + ptx::swizzle_xor8(nt * 8 + r, 4 + col, k_row));
    ptx::mma_s8_sat(s, qa[0], b[0][0], b[0][1]);
    ptx::mma_s8_sat(s, qa[1], b[0][2], b[0][3]);
    if (nt + 1 < k_score_tiles) ptx::ldsm4(b[0], sk_base + ptx::swizzle_xor8((nt + 1) * 8 + r, col, k_row));
    ptx::mma_s8_sat(s, qa[2], b[1][0], b[1][1]);
    ptx::mma_s8_sat(s, qa[3], b[1][2], b[1][3]);
    const float4 kb = ld_shared_f4(ss_lane + uint32_t(nt * 64));
    const float s0x = q_scale[0] * kb.x, s0z = q_scale[0] * kb.z;
    const float s1x = q_scale[1] * kb.x, s1z = q_scale[1] * kb.z;
    p[nt][0] = fmaf(s32_to_f32_biased(s[0]), s0x, fmaf(-k_i2f_bias, s0x, kb.y));
    p[nt][1] = fmaf(s32_to_f32_biased(s[1]), s0z, fmaf(-k_i2f_bias, s0z, kb.w));
    p[nt][2] = fmaf(s32_to_f32_biased(s[2]), s1x, fmaf(-k_i2f_bias, s1x, kb.y));
    p[nt][3] = fmaf(s32_to_f32_biased(s[3]), s1z, fmaf(-k_i2f_bias, s1z, kb.w));
    bmax[0] = fmaxf(bmax[0], fmaxf(p[nt][0], p[nt][1]));
    bmax[1] = fmaxf(bmax[1], fmaxf(p[nt][2], p[nt][3]));
  }
}

__device__ __forceinline__ void tile_qk_summary_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                                       uint32_t ss_base, const float (&q_scale)[2], int lane,
                                                       int base, int tiles, std::uint32_t bits0, std::uint32_t bits1,
                                                       float (&p)[k_score_tiles][4], float (&bmax)[2], bool (&has)[2]) {
  const int qd = lane & 3, r = lane & 7, col = lane >> 3;
  const uint32_t ss_lane = ss_base + uint32_t(qd * 16);
  const uint32_t k_lo = sk_base + ptx::swizzle_xor8(r, col, k_row);
  const uint32_t k_hi = k_lo ^ 64u;
  uint32_t b[4];
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s_acc[4] = {0, 0, 0, 0};
    ptx::ldsm4(b, k_lo + uint32_t(nt * 1024));
    ptx::mma_s8_sat(s_acc, qa[0], b[0], b[1]);
    ptx::mma_s8_sat(s_acc, qa[1], b[2], b[3]);
    ptx::ldsm4(b, k_hi + uint32_t(nt * 1024));
    ptx::mma_s8_sat(s_acc, qa[2], b[0], b[1]);
    ptx::mma_s8_sat(s_acc, qa[3], b[2], b[3]);
    const int c0 = nt * 8 + qd * 2;
    const float4 kb4 = ld_shared_f4(ss_lane + uint32_t(nt * 64));
    const int local0 = key_of(c0), local1 = key_of(c0 + 1);
    const bool is_live0 = (base + local0) < tiles && ((local0 < 32 ? bits0 : bits1) & (1u << (local0 & 31)));
    const bool is_live1 = (base + local1) < tiles && ((local1 < 32 ? bits0 : bits1) & (1u << (local1 & 31)));
    const float k0s = is_live0 ? kb4.x : 0.f, m0 = is_live0 ? kb4.y : k_neg;
    const float k1s = is_live1 ? kb4.z : 0.f, m1 = is_live1 ? kb4.w : k_neg;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = e >> 1;
      const float sc = q_scale[row] * ((e & 1) ? k1s : k0s);
      const float m_off = (e & 1) ? m1 : m0;
      const float s = fmaf(s32_to_f32_biased(s_acc[e]), sc, fmaf(-k_i2f_bias, sc, m_off));
      p[nt][e] = s;
      if (s > k_masked) {
        has[row] = true;
        bmax[row] = fmaxf(bmax[row], s);
      }
    }
  }
}

template <bool is_guarded, bool prepacked_pa0>
__device__ __forceinline__ void tile_softmax_pv_fp8(const float (&p)[k_score_tiles][4], float (&bmax)[2],
                                                    bool (&has)[2], uint32_t sv_base, int lane, float pv_tau,
                                                    float (&m_r)[2], float (&l_r)[2], float (&o_acc)[out_tiles][4],
                                                    uint32_t (&pa0)[4], float (&sum0)[2]) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (is_guarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }
  const bool need0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  const bool up0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0]);
  const bool up1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1]);
  const bool any_up = __any_sync(0xffffffffu, up0 || up1);
  if (any_up) {
    const float a0 = up0 ? ptx::ex2(m_r[0] - bmax[0]) : 1.f;
    const float a1 = up1 ? ptx::ex2(m_r[1] - bmax[1]) : 1.f;
    if (up0) m_r[0] = bmax[0];
    if (up1) m_r[1] = bmax[1];
    l_r[0] *= a0;
    l_r[1] *= a1;
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      o_acc[nt][0] *= a0, o_acc[nt][1] *= a0;
      o_acc[nt][2] *= a1, o_acc[nt][3] *= a1;
    }
  }

  const float ref0 = (is_guarded && !has[0]) ? -3.0e38f : (k_fp8_shift - m_r[0]);
  const float ref1 = (is_guarded && !has[1]) ? -3.0e38f : (k_fp8_shift - m_r[1]);
  auto pack_half = [&](int base_n, uint32_t (&pa)[4], float (&sum)[2]) {
    const float e00 = ptx::ex2(p[base_n + 0][0] + ref0), e01 = ptx::ex2(p[base_n + 0][1] + ref0);
    const float e10 = ptx::ex2(p[base_n + 1][0] + ref0), e11 = ptx::ex2(p[base_n + 1][1] + ref0);
    const float e20 = ptx::ex2(p[base_n + 2][0] + ref0), e21 = ptx::ex2(p[base_n + 2][1] + ref0);
    const float e30 = ptx::ex2(p[base_n + 3][0] + ref0), e31 = ptx::ex2(p[base_n + 3][1] + ref0);
    sum[0] = (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
    pa[0] = ptx::pack_e4m3(e00, e01, e10, e11);
    pa[2] = ptx::pack_e4m3(e20, e21, e30, e31);
    const float f02 = ptx::ex2(p[base_n + 0][2] + ref1), f03 = ptx::ex2(p[base_n + 0][3] + ref1);
    const float f12 = ptx::ex2(p[base_n + 1][2] + ref1), f13 = ptx::ex2(p[base_n + 1][3] + ref1);
    const float f22 = ptx::ex2(p[base_n + 2][2] + ref1), f23 = ptx::ex2(p[base_n + 2][3] + ref1);
    const float f32 = ptx::ex2(p[base_n + 3][2] + ref1), f33 = ptx::ex2(p[base_n + 3][3] + ref1);
    sum[1] = (f02 + f03) + (f12 + f13) + (f22 + f23) + (f32 + f33);
    pa[1] = ptx::pack_e4m3(f02, f03, f12, f13);
    pa[3] = ptx::pack_e4m3(f22, f23, f32, f33);
  };
  if constexpr (prepacked_pa0) {
    if (any_up) pack_half(0, pa0, sum0);
  } else {
    pack_half(0, pa0, sum0);
  }

  const uint32_t v0 = sv_base + ptx::swizzle64(lane & 7, lane >> 3);
  uint32_t b0[4];
  ptx::ldsm4(b0, v0);

  uint32_t pa1[4];
  float sum1[2];
  pack_half(4, pa1, sum1);
  l_r[0] += sum0[0] + sum1[0];
  l_r[1] += sum0[1] + sum1[1];

  // 1-tile FP16 partial (max 64 * 2^8 * 0.98 = 16,056 < 65,504) flushed directly into FP32 o_acc:
  // frees the 32-register o_chunk[16][2] array so full FP32 o_acc fits at 3 CTAs/SM with 0 spills.
  if constexpr (is_guarded) {
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      if (nt > 0) ptx::ldsm4(b0, v0 + uint32_t(nt * 8 * tile));
      uint32_t c[2] = {0u, 0u};
      ptx::mma_e4m3_f16(c, pa0, b0[0], b0[1]);
      ptx::mma_e4m3_f16(c, pa1, b0[2], b0[3]);
      const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&c[0]));
      const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&c[1]));
      o_acc[nt][0] += h0.x, o_acc[nt][1] += h0.y;
      o_acc[nt][2] += h1.x, o_acc[nt][3] += h1.y;
    }
  } else {
    uint32_t b1[4];
#pragma unroll
    for (int np = 0; np < out_tiles / 2; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      ptx::ldsm4(b1, v0 + uint32_t(nt1 * 8 * tile));
      uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
      ptx::mma_e4m3_f16(c0, pa0, b0[0], b0[1]);
      ptx::mma_e4m3_f16(c1, pa0, b1[0], b1[1]);
      ptx::mma_e4m3_f16(c0, pa1, b0[2], b0[3]);
      if (np + 1 < out_tiles / 2) ptx::ldsm4(b0, v0 + uint32_t((nt0 + 2) * 8 * tile));
      ptx::mma_e4m3_f16(c1, pa1, b1[2], b1[3]);
      const float2 h00 = __half22float2(*reinterpret_cast<const __half2*>(&c0[0]));
      const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&c0[1]));
      o_acc[nt0][0] += h00.x, o_acc[nt0][1] += h00.y;
      o_acc[nt0][2] += h01.x, o_acc[nt0][3] += h01.y;
      const float2 h10 = __half22float2(*reinterpret_cast<const __half2*>(&c1[0]));
      const float2 h11 = __half22float2(*reinterpret_cast<const __half2*>(&c1[1]));
      o_acc[nt1][0] += h10.x, o_acc[nt1][1] += h10.y;
      o_acc[nt1][2] += h11.x, o_acc[nt1][3] += h11.y;
    }
  }
}

template <bool is_guarded, bool use_ldsm4 = true>
__device__ __forceinline__ void tile_softmax_pv_int8(const float (&p)[k_score_tiles][4], float (&bmax)[2],
                                                     bool (&has)[2], uint32_t sv_base, int lane, float pv_tau,
                                                     float (&m_r)[2], float (&l_r)[2], float (&c_r)[2],
                                                     float (&o_acc)[out_tiles][4]) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (is_guarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }
  const bool need0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  if constexpr (is_guarded) {
    if (!has[0]) bmax[0] = c_r[0];
    if (!has[1]) bmax[1] = c_r[1];
  }
  const float alpha0 = ptx::ex2(c_r[0] - bmax[0]);
  const float alpha1 = ptx::ex2(c_r[1] - bmax[1]);
  c_r[0] = bmax[0], c_r[1] = bmax[1];
  m_r[0] = fmaxf(m_r[0], bmax[0]);
  m_r[1] = fmaxf(m_r[1], bmax[1]);
  const float ref0 = (is_guarded && !has[0]) ? -3.0e38f : (7.99435344f - bmax[0]);
  const float ref1 = (is_guarded && !has[1]) ? -3.0e38f : (7.99435344f - bmax[1]);

  uint32_t pa[pv_chunks][4];
  uint32_t li[2] = {0, 0};
#pragma unroll
  for (int kk = 0; kk < pv_chunks; ++kk) {
    const int n = 4 * kk;
    pa[kk][0] = ptx::pack_u8(ptx::ex2(p[n][0] + ref0), ptx::ex2(p[n][1] + ref0),
                             ptx::ex2(p[n + 1][0] + ref0), ptx::ex2(p[n + 1][1] + ref0));
    pa[kk][1] = ptx::pack_u8(ptx::ex2(p[n][2] + ref1), ptx::ex2(p[n][3] + ref1),
                             ptx::ex2(p[n + 1][2] + ref1), ptx::ex2(p[n + 1][3] + ref1));
    pa[kk][2] = ptx::pack_u8(ptx::ex2(p[n + 2][0] + ref0), ptx::ex2(p[n + 2][1] + ref0),
                             ptx::ex2(p[n + 3][0] + ref0), ptx::ex2(p[n + 3][1] + ref0));
    pa[kk][3] = ptx::pack_u8(ptx::ex2(p[n + 2][2] + ref1), ptx::ex2(p[n + 2][3] + ref1),
                             ptx::ex2(p[n + 3][2] + ref1), ptx::ex2(p[n + 3][3] + ref1));
    li[0] = __dp4a(pa[kk][0], 0x01010101u, __dp4a(pa[kk][2], 0x01010101u, li[0]));
    li[1] = __dp4a(pa[kk][1], 0x01010101u, __dp4a(pa[kk][3], 0x01010101u, li[1]));
  }
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    li[0] += __shfl_xor_sync(0xffffffffu, li[0], off);
    li[1] += __shfl_xor_sync(0xffffffffu, li[1], off);
  }
  l_r[0] = fmaf(l_r[0], alpha0, float(std::int32_t(li[0])));
  l_r[1] = fmaf(l_r[1], alpha1, float(std::int32_t(li[1])));

  if constexpr (use_ldsm4) {
    const uint32_t v0 = sv_base + ptx::swizzle64(lane & 7, lane >> 3);
    uint32_t b0[4], b1[4];
    ptx::ldsm4(b0, v0);
#pragma unroll
    for (int np = 0; np < out_tiles / 2; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      ptx::ldsm4(b1, v0 + uint32_t(nt1 * 8 * tile));
      {
        std::int32_t d[4] = {0, 0, 0, 0};
        ptx::mma_u8s8_sat(d, pa[0], b0[0], b0[1]);
        ptx::mma_u8s8_sat(d, pa[1], b0[2], b0[3]);
        if (np + 1 < out_tiles / 2) ptx::ldsm4(b0, v0 + uint32_t((nt0 + 2) * 8 * tile));
        o_acc[nt0][0] = fmaf(o_acc[nt0][0], alpha0, s32_to_f32_biased(d[0]) - k_i2f_bias);
        o_acc[nt0][1] = fmaf(o_acc[nt0][1], alpha0, s32_to_f32_biased(d[1]) - k_i2f_bias);
        o_acc[nt0][2] = fmaf(o_acc[nt0][2], alpha1, s32_to_f32_biased(d[2]) - k_i2f_bias);
        o_acc[nt0][3] = fmaf(o_acc[nt0][3], alpha1, s32_to_f32_biased(d[3]) - k_i2f_bias);
      }
      {
        std::int32_t d[4] = {0, 0, 0, 0};
        ptx::mma_u8s8_sat(d, pa[0], b1[0], b1[1]);
        ptx::mma_u8s8_sat(d, pa[1], b1[2], b1[3]);
        o_acc[nt1][0] = fmaf(o_acc[nt1][0], alpha0, s32_to_f32_biased(d[0]) - k_i2f_bias);
        o_acc[nt1][1] = fmaf(o_acc[nt1][1], alpha0, s32_to_f32_biased(d[1]) - k_i2f_bias);
        o_acc[nt1][2] = fmaf(o_acc[nt1][2], alpha1, s32_to_f32_biased(d[2]) - k_i2f_bias);
        o_acc[nt1][3] = fmaf(o_acc[nt1][3], alpha1, s32_to_f32_biased(d[3]) - k_i2f_bias);
      }
    }
  } else {
    const uint32_t v_lo = sv_base + ptx::swizzle64(lane & 7, (lane >> 3) & 1);
    const uint32_t v_hi = v_lo ^ 32u;
    uint32_t b0[2], b1[2];
    ptx::ldsm2(b0, v_lo);
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      std::int32_t d[4] = {0, 0, 0, 0};
      ptx::ldsm2(b1, v_hi + uint32_t(nt * 8 * tile));
      ptx::mma_u8s8_sat(d, pa[0], b0[0], b0[1]);
      if (nt + 1 < out_tiles) ptx::ldsm2(b0, v_lo + uint32_t((nt + 1) * 8 * tile));
      ptx::mma_u8s8_sat(d, pa[1], b1[0], b1[1]);
      o_acc[nt][0] = fmaf(o_acc[nt][0], alpha0, s32_to_f32_biased(d[0]) - k_i2f_bias);
      o_acc[nt][1] = fmaf(o_acc[nt][1], alpha0, s32_to_f32_biased(d[1]) - k_i2f_bias);
      o_acc[nt][2] = fmaf(o_acc[nt][2], alpha1, s32_to_f32_biased(d[2]) - k_i2f_bias);
      o_acc[nt][3] = fmaf(o_acc[nt][3], alpha1, s32_to_f32_biased(d[3]) - k_i2f_bias);
    }
  }
}

__device__ __forceinline__ void load_q_frags(const ExactParams& pm, int h, int q_row0, int lane,
                                             uint32_t (&qa)[k_chunks][4], float (&qsc)[2]) {
  const int qd = lane & 3;
  const int r0 = min(q_row0, pm.active_rows - 1), r1 = min(q_row0 + 8, pm.active_rows - 1);
  const std::int8_t* p0 = pm.q + (std::size_t(h) * pm.rows + r0) * head_dim + qd * 4;
  const std::int8_t* p1 = pm.q + (std::size_t(h) * pm.rows + r1) * head_dim + qd * 4;
#pragma unroll
  for (int kc = 0; kc < k_chunks; ++kc) {
    qa[kc][0] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32);
    qa[kc][2] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32 + 16);
    qa[kc][1] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32);
    qa[kc][3] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32 + 16);
  }
  qsc[0] = fmaxf(pm.q_scale[std::size_t(h) * pm.rows + r0] * k_scale_log2, 1e-30f);
  qsc[1] = fmaxf(pm.q_scale[std::size_t(h) * pm.rows + r1] * k_scale_log2, 1e-30f);
}

__device__ __forceinline__ float sink_sigmoid_log2(float lse_log2, float eff_sink_log2) {
  const float diff = lse_log2 - eff_sink_log2;
  if (diff >= 0.f) return 1.0f / (1.0f + exp2f(-diff));
  const float e = exp2f(diff);
  return e / (1.0f + e);
}

template <bool use_fp8>
__device__ __forceinline__ void store_epilogue(const ExactParams& pm, int h, int kv_h, int q_row0, int lane,
                                               const float (&ref_m)[2], float (&l_r)[2],
                                               const float (&o_acc)[out_tiles][4]) {
  if constexpr (use_fp8) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
      l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
    }
  }
  const int qd = lane & 3;
  constexpr float v_rescale = use_fp8 ? (127.0f / k_fp8_v_max) : 1.0f;
  float inv0 = v_rescale / fmaxf(l_r[0], 1e-30f);
  float inv1 = v_rescale / fmaxf(l_r[1], 1e-30f);
  if (pm.q_sink != nullptr) {
    constexpr float lse_bias = use_fp8 ? k_fp8_shift : 7.99435344f;
    if (q_row0 < pm.active_rows) {
      const float lse0 = ref_m[0] + log2f(fmaxf(l_r[0], 1e-30f)) - lse_bias;
      inv0 *= sink_sigmoid_log2(lse0, pm.q_sink[std::size_t(h) * pm.rows + q_row0]);
    }
    if (q_row0 + 8 < pm.active_rows) {
      const float lse1 = ref_m[1] + log2f(fmaxf(l_r[1], 1e-30f)) - lse_bias;
      inv1 *= sink_sigmoid_log2(lse1, pm.q_sink[std::size_t(h) * pm.rows + (q_row0 + 8)]);
    }
  }
  const int r0_e =
      q_row0 < pm.active_rows ? map_row(q_row0, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  const int r1_e = q_row0 + 8 < pm.active_rows
                       ? map_row(q_row0 + 8, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h)
                       : pm.queries;
  __nv_bfloat16* orow0 = r0_e < pm.queries ? pm.out + (std::size_t(r0_e) * pm.out_heads + h) * head_dim : nullptr;
  __nv_bfloat16* orow1 = r1_e < pm.queries ? pm.out + (std::size_t(r1_e) * pm.out_heads + h) * head_dim : nullptr;
  const float* vs_h = pm.v_scale + kv_h * head_dim;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    const float2 vs = *reinterpret_cast<const float2*>(vs_h + c);
    if (orow0)
      *reinterpret_cast<__nv_bfloat162*>(orow0 + c) =
          __floats2bfloat162_rn(o_acc[nt][0] * inv0 * vs.x, o_acc[nt][1] * inv0 * vs.y);
    if (orow1)
      *reinterpret_cast<__nv_bfloat162*>(orow1 + c) =
          __floats2bfloat162_rn(o_acc[nt][2] * inv1 * vs.x, o_acc[nt][3] * inv1 * vs.y);
  }
}

template <bool reduce_l = false>
__device__ __forceinline__ void store_split_part_f32(const ExactParams& pm, int sp, int h, int local_row0, int lane,
                                                     const float (&c_r)[2], float (&l_r)[2],
                                                     const float (&o_acc)[out_tiles][4]) {
  if constexpr (reduce_l) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
      l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
    }
  }
  const int qd = lane & 3;
  const std::size_t sh_base = (std::size_t(sp) * pm.heads + h) * pm.dense_rows;
  const float inv0 = l_r[0] > 0.f ? (1.f / l_r[0]) : 0.f;
  const float inv1 = l_r[1] > 0.f ? (1.f / l_r[1]) : 0.f;
  if (qd == 0) {
    if (local_row0 < pm.dense_rows) pm.split_ml[sh_base + local_row0] = make_float2(c_r[0], l_r[0]);
    if (local_row0 + 8 < pm.dense_rows) pm.split_ml[sh_base + local_row0 + 8] = make_float2(c_r[1], l_r[1]);
  }
  __half* dst0 = local_row0 < pm.dense_rows ? (pm.split_o + (sh_base + local_row0) * head_dim) : nullptr;
  __half* dst1 = local_row0 + 8 < pm.dense_rows ? (pm.split_o + (sh_base + local_row0 + 8) * head_dim) : nullptr;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    if (dst0) *reinterpret_cast<__half2*>(dst0 + c) = __floats2half2_rn(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
    if (dst1) *reinterpret_cast<__half2*>(dst1 + c) = __floats2half2_rn(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
  }
}

template <bool use_fp8>
__global__ void __launch_bounds__(128) split_kv_reduce_kernel(const ExactParams pm) {
  const int h = int(blockIdx.y);
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int local_row = int(blockIdx.x) * 4 + warp;
  if (local_row >= pm.dense_rows) return;
  const int q_row = pm.sink_first * tile + local_row;
  const int r_e = map_row(q_row, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h);
  if (r_e >= pm.queries) return;

  float m_max = k_neg;
  for (int sp = 0; sp < pm.splits; ++sp) {
    const float2 ml = pm.split_ml[(std::size_t(sp) * pm.heads + h) * pm.dense_rows + local_row];
    if (ml.y > 0.f) m_max = fmaxf(m_max, ml.x);
  }

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float w_sum = 0.f;
  for (int sp = 0; sp < pm.splits; ++sp) {
    const std::size_t idx = (std::size_t(sp) * pm.heads + h) * pm.dense_rows + local_row;
    const float2 ml = pm.split_ml[idx];
    if (ml.y <= 0.f) continue;
    const float w = ml.y * ptx::ex2(ml.x - m_max);
    w_sum += w;
    const uint2 raw = *reinterpret_cast<const uint2*>(pm.split_o + idx * head_dim + 4 * lane);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    acc[0] = fmaf(w, lo.x, acc[0]);
    acc[1] = fmaf(w, lo.y, acc[1]);
    acc[2] = fmaf(w, hi.x, acc[2]);
    acc[3] = fmaf(w, hi.y, acc[3]);
  }
  constexpr float v_rescale = use_fp8 ? (127.0f / k_fp8_v_max) : 1.0f;
  float inv = v_rescale / fmaxf(w_sum, 1e-30f);
  if (pm.q_sink != nullptr) {
    constexpr float lse_bias = use_fp8 ? k_fp8_shift : 7.99435344f;
    const float lse = m_max + log2f(fmaxf(w_sum, 1e-30f)) - lse_bias;
    inv *= sink_sigmoid_log2(lse, pm.q_sink[std::size_t(h) * pm.rows + q_row]);
  }
  const int kv_h = pm.group > 1 ? (h / pm.group) : h;
  const float4 vs = *reinterpret_cast<const float4*>(pm.v_scale + kv_h * head_dim + 4 * lane);
  __nv_bfloat16* dst = pm.out + (std::size_t(r_e) * pm.out_heads + h) * head_dim + 4 * lane;
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0] * inv * vs.x, acc[1] * inv * vs.y);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2] * inv * vs.z, acc[3] * inv * vs.w);
  *reinterpret_cast<uint2*>(dst) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

template <int d_warps, int min_blocks, bool IsSplit>
__global__ void __launch_bounds__(d_warps * 32, min_blocks) exact_dense_fp8_kernel(const ExactParams pm) {
  constexpr int d_threads = d_warps * 32;
  constexpr int chunks = tile_bytes / 16;
  const int tid = int(threadIdx.x), lane = tid & 31;
  tela::kernels::pdl_wait();

  __shared__ int meta[5];
  if (tid == 0) {
    const int bx = int(blockIdx.x), by = int(blockIdx.y);
    meta[0] = pm.group > 1 ? (bx / pm.group) : bx;
    meta[1] = pm.group > 1 ? (by * pm.group + (bx % pm.group)) : by;
    meta[2] = pm.group > 1 ? by : by;
    meta[3] = IsSplit ? (int(blockIdx.z) * pm.tiles) / pm.splits : 0;
    meta[4] = IsSplit ? ((int(blockIdx.z) + 1) * pm.tiles) / pm.splits : pm.tiles;
  }
  __syncthreads();
  const int qb_idx = meta[0], h = meta[1], kv_h = meta[2];
  const int local_block_row0 = qb_idx * (d_warps * 16);
  const int block_row0 = pm.sink_first * tile + local_block_row0;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < d_warps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.active_rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) {
      tela::kernels::pdl_launch_dependents();
      return;
    }
  }

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t base = ptx::to_smem(smem);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, block_row0 + (tid >> 5) * 16 + (lane >> 2), lane, qa, qsc);

  float o_acc[out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f};

  constexpr int v_off_smem = 2 * tile_bytes;
  constexpr int ss_off = 3 * tile_bytes;
  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = v_off_smem + ptx::swizzle64(tid >> 2, tid & 3);
  auto copy_k = [&](int kb, int buf) {
    const std::size_t b = std::size_t(kv_h) * pm.tiles + kb;
    const uint32_t kbase = base + (buf << 13);
    const std::int8_t* ks = pm.k + b * tile_bytes + tid * 16;
#pragma unroll
    for (int i = 0; i < (chunks + d_threads - 1) / d_threads; ++i)
      if (chunks % d_threads == 0 || tid + i * d_threads < chunks)
        ptx::cp_async16(kbase + k_off + i * d_threads * 16, ks + i * d_threads * 16);
    if (tid < 32) ptx::cp_async16(base + ss_off + (buf << 9) + tid * 16, pm.k_scale + b * tile + tid * 2);
  };
  auto copy_v = [&](int kb) {
    const std::size_t b = std::size_t(kv_h) * pm.tiles + kb;
    const std::int8_t* vs = pm.v_t + b * tile_bytes + tid * 16;
#pragma unroll
    for (int i = 0; i < (chunks + d_threads - 1) / d_threads; ++i)
      if (chunks % d_threads == 0 || tid + i * d_threads < chunks)
        ptx::cp_async16(base + v_off + i * d_threads * 16, vs + i * d_threads * 16);
  };
  if (meta[4] > meta[3]) copy_k(meta[4] - 1, 0);
  commit_copies();
  int cur = 0;
#pragma unroll 1
  for (int kb = meta[4] - 1; kb >= meta[3]; --kb) {
    wait_copies<0>();
    __syncthreads();
    copy_v(kb);
    commit_copies();
    if (kb > meta[3]) copy_k(kb - 1, cur ^ 1);
    commit_copies();
    const uint32_t sk_base = base + (cur << 13);
    const uint32_t ss_base = base + ss_off + (cur << 9);
    float p[k_score_tiles][4];
    float bmax[2] = {k_neg, k_neg}, sum0[2];
    uint32_t pa0[4];
    bool has[2] = {true, true};
    tile_qk_scores_fp8_spec(sk_base, qa, ss_base, qsc, m_r, lane, p, bmax, pa0, sum0);
    wait_copies<1>();
    __syncthreads();
    tile_softmax_pv_fp8<false, true>(p, bmax, has, base + v_off_smem, lane, pm.pv_tau, m_r, l_r, o_acc, pa0, sum0);
    cur ^= 1;
  }
  wait_copies<0>();

  tela::kernels::pdl_launch_dependents();
  const int local_row0 = meta[0] * (d_warps * 16) + (tid >> 5) * 16 + (lane >> 2);
  if constexpr (IsSplit)
    store_split_part_f32<true>(pm, int(blockIdx.z), meta[1], local_row0, lane, m_r, l_r, o_acc);
  else
    store_epilogue<true>(pm, meta[1], meta[2], pm.sink_first * tile + local_row0, lane, m_r, l_r, o_acc);
}

template <int d_warps, bool IsSplit>
__global__ void __launch_bounds__(d_warps * 32, 1) exact_dense_int8_kernel(const ExactParams pm) {
  constexpr int d_threads = d_warps * 32;
  constexpr int chunks = tile_bytes / 16;
  const int tid = int(threadIdx.x), lane = tid & 31;
  tela::kernels::pdl_wait();

  __shared__ int meta[5];
  if (tid == 0) {
    const int bx = int(blockIdx.x), by = int(blockIdx.y);
    meta[0] = pm.group > 1 ? (bx / pm.group) : bx;
    meta[1] = pm.group > 1 ? (by * pm.group + (bx % pm.group)) : by;
    meta[2] = pm.group > 1 ? by : by;
    meta[3] = IsSplit ? (int(blockIdx.z) * pm.tiles) / pm.splits : 0;
    meta[4] = IsSplit ? ((int(blockIdx.z) + 1) * pm.tiles) / pm.splits : pm.tiles;
  }
  __syncthreads();
  const int qb_idx = meta[0], h = meta[1];
  const int local_block_row0 = qb_idx * (d_warps * 16);
  const int block_row0 = pm.sink_first * tile + local_block_row0;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < d_warps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.active_rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) {
      tela::kernels::pdl_launch_dependents();
      return;
    }
  }

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t base = ptx::to_smem(smem);
  constexpr int stage_kv = 2 * tile_bytes;
  constexpr int ss_off = 2 * stage_kv;
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, block_row0 + (tid >> 5) * 16 + (lane >> 2), lane, qa, qsc);

  float o_acc[out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};

  auto stage_tile = [&](int kb, int buf) {
    const std::size_t b = std::size_t(meta[2]) * pm.tiles + kb;
    const uint32_t sbase = base + (buf << 14);
    const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
    const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
    const std::int8_t* ks = pm.k + b * tile_bytes + tid * 16;
    const std::int8_t* vs = pm.v_t + b * tile_bytes + tid * 16;
#pragma unroll
    for (int i = 0; i < (chunks + d_threads - 1) / d_threads; ++i) {
      if (chunks % d_threads == 0 || tid + i * d_threads < chunks) {
        ptx::cp_async16(sbase + k_off + i * d_threads * 16, ks + i * d_threads * 16);
        ptx::cp_async16(sbase + v_off + i * d_threads * 16, vs + i * d_threads * 16);
      }
    }
    if (tid < 32) ptx::cp_async16(base + ss_off + (buf << 9) + tid * 16, pm.k_scale + b * tile + tid * 2);
  };

  if (meta[4] > meta[3]) stage_tile(meta[4] - 1, 0);
  commit_copies();
#pragma unroll 1
  for (int kb = meta[4] - 1; kb >= meta[3]; --kb) {
    const int cur = (meta[4] - 1 - kb) & 1;
    wait_copies<0>();
    __syncthreads();
    if (kb > meta[3]) stage_tile(kb - 1, cur ^ 1);
    commit_copies();

    const uint32_t ss_base = base + ss_off + (cur << 9);
    const uint32_t sbase = base + (cur << 14);
    float p[k_score_tiles][4];
    float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
    bool has[2] = {true, true};
    tile_qk_scores(sbase, qa, ss_base, qsc, lane, p, bmax);
    tile_softmax_pv_int8<false, (d_warps <= 8)>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r,
                                                o_acc);
  }
  wait_copies<0>();
  tela::kernels::pdl_launch_dependents();
  const int local_row0 = meta[0] * (d_warps * 16) + (tid >> 5) * 16 + (lane >> 2);
  if constexpr (IsSplit)
    store_split_part_f32(pm, int(blockIdx.z), meta[1], local_row0, lane, c_r, l_r, o_acc);
  else
    store_epilogue<false>(pm, meta[1], meta[2], pm.sink_first * tile + local_row0, lane, c_r, l_r, o_acc);
}

__global__ void __launch_bounds__(threads, 3) exact_sparse_fp8_kernel(const ExactParams pm) {
  const int tid = int(threadIdx.x), lane = tid & 31;
  tela::kernels::pdl_wait();

  __shared__ int meta[4];
  __shared__ std::size_t s_ptrs[2];
  if (tid == 0) {
    const int bx = int(blockIdx.x), by = int(blockIdx.y);
    const int qb0 = pm.group > 1 ? (bx / pm.group) : bx;
    const int h0 = pm.group > 1 ? (by * pm.group + (bx % pm.group)) : by;
    meta[0] = qb0;
    meta[1] = h0;
    meta[2] = by;
    const std::size_t toh = std::size_t(h0) * pm.tiles + qb0;
    meta[3] = pm.key_count[toh];
    s_ptrs[0] = toh;
    s_ptrs[1] = std::size_t(by) * pm.tiles;
  }
  __syncthreads();
  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += threads) {
      const int r = meta[0] * tile + t;
      if (r < pm.active_rows &&
          map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, meta[1]) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) {
      tela::kernels::pdl_launch_dependents();
      return;
    }
  }

  constexpr int v_off_smem = 2 * tile_bytes;
  constexpr int ss_off = 3 * tile_bytes;
  __shared__ __align__(128) unsigned char smem[ss_off + 2 * tile * 8];
  uint32_t base = ptx::to_smem(smem);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, meta[1], meta[0] * tile + (tid >> 5) * 16 + (lane >> 2), lane, qa, qsc);

  float o_acc[out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f};

  auto copy_k = [&](const std::int8_t* k_src, const float2* pair_src, int buf) {
    const uint32_t kbase = base + (buf << 13) + ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
    const std::int8_t* ks = k_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) ptx::cp_async16(kbase + i * 2048, ks + i * 2048);
    if (tid < 32) ptx::cp_async16(base + ss_off + (buf << 9) + tid * 16, pair_src + tid * 2);
  };
  auto copy_v = [&](const std::int8_t* v_src) {
    const uint32_t vbase = base + v_off_smem + ptx::swizzle64(tid >> 2, tid & 3);
    const std::int8_t* vs = v_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) ptx::cp_async16(vbase + i * 2048, vs + i * 2048);
  };

  {
    int cur_key = meta[3] > 0 ? int(pm.keys[s_ptrs[0] * pm.tiles]) : 0;
    if (meta[3] > 0) {
      const std::size_t bk = s_ptrs[1] + cur_key;
      copy_k(pm.k + bk * tile_bytes, pm.k_scale + bk * tile, 0);
    }
    commit_copies();
#pragma unroll 1
    for (int kb = 0; kb < meta[3]; ++kb) {
      const int cur = kb & 1;
      const int nxt_t = (kb + 1 < meta[3]) ? int(pm.keys[s_ptrs[0] * pm.tiles + kb + 1]) : 0;
      wait_copies<0>();
      __syncthreads();
      copy_v(pm.v_t + (s_ptrs[1] + cur_key) * tile_bytes);
      commit_copies();
      if (kb + 1 < meta[3]) {
        const std::size_t bk = s_ptrs[1] + nxt_t;
        copy_k(pm.k + bk * tile_bytes, pm.k_scale + bk * tile, cur ^ 1);
      }
      commit_copies();
      cur_key = nxt_t;
      const uint32_t sk_base = base + (cur << 13);
      const uint32_t ss_base = base + ss_off + (cur << 9);
      float p[k_score_tiles][4];
      float bmax[2] = {k_neg, k_neg}, sum0[2];
      uint32_t pa0[4];
      bool has[2] = {true, true};
      tile_qk_scores_fp8_spec(sk_base, qa, ss_base, qsc, m_r, lane, p, bmax, pa0, sum0);
      wait_copies<1>();
      __syncthreads();
      tile_softmax_pv_fp8<false, true>(p, bmax, has, base + v_off_smem, lane, pm.pv_tau, m_r, l_r, o_acc, pa0, sum0);
    }
    wait_copies<0>();
    __syncthreads();
  }

  // Prevent LICM from hoisting summary-loop SMEM addresses across the routed loop.
  asm volatile("" : "+r"(base));

  {
    __shared__ int s_g;
    auto sum_bits = [&]() { return pm.unrouted + s_ptrs[0] * ((pm.tiles + 31) >> 5); };
    auto sum_groups = [&]() { return (pm.tiles + tile - 1) / tile; };
    auto next_group_scalar = [&](int start) {
      const std::uint32_t* mb = sum_bits();
      const int ng = sum_groups();
      for (int g = start; g < ng; ++g) {
        const int sb = g * tile, w = g * 2;
        if ((mb[w] | (sb + 32 < pm.tiles ? mb[w + 1] : 0u)) != 0u) return g;
      }
      return ng;
    };
    if (tid == 0) s_g = next_group_scalar(0);
    __syncthreads();
#pragma unroll 1
    while (s_g < sum_groups()) {
      {
        const int g_cur = s_g;
        const std::size_t g_off = std::size_t(meta[2]) * pm.padded + std::size_t(g_cur) * tile;
        const std::size_t sv_off = (std::size_t(meta[2]) * (pm.padded / tile) + g_cur) * tile_bytes;
        copy_k(pm.summary_k + g_off * head_dim, pm.summary_scale + g_off, 0);
        copy_v(pm.summary_v + sv_off);
        commit_copies();
      }
      wait_copies<0>();
      __syncthreads();
      float p[k_score_tiles][4];
      float bmax[2] = {k_neg, k_neg};
      bool has[2] = {false, false};
      {
        const int g_cur = s_g;
        const std::uint32_t* mb = sum_bits();
        const int sum_base = g_cur * tile, word = g_cur * 2;
        const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? mb[word] : 0u, 0);
        const std::uint32_t bits1 =
            __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? mb[word + 1] : 0u, 0);
        tile_qk_summary_scores(base, qa, base + ss_off, qsc, lane, sum_base, pm.tiles, bits0, bits1, p, bmax, has);
      }
      float sum0[2];
      uint32_t pa0[4];
      tile_softmax_pv_fp8<true, false>(p, bmax, has, base + v_off_smem, lane, pm.pv_tau, m_r, l_r, o_acc, pa0, sum0);
      // Barrier before tid 0 advances s_g so peer warps finish reading the current group and SMEM.
      __syncthreads();
      if (tid == 0) s_g = next_group_scalar(s_g + 1);
      __syncthreads();
    }
  }
  tela::kernels::pdl_launch_dependents();
  store_epilogue<true>(pm, meta[1], meta[2], meta[0] * tile + (tid >> 5) * 16 + (lane >> 2), lane, m_r, l_r, o_acc);
}

__global__ void __launch_bounds__(threads, 2) exact_sparse_int8_kernel(const ExactParams pm) {
  const int tid = int(threadIdx.x), lane = tid & 31;
  tela::kernels::pdl_wait();

  const int q_block = int(blockIdx.x), h = int(blockIdx.y);
  const int kv_h = pm.group > 1 ? (h / pm.group) : h;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += threads) {
      const int r = q_block * tile + t;
      if (r < pm.active_rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) {
      tela::kernels::pdl_launch_dependents();
      return;
    }
  }

  constexpr int stage_bytes = 2 * tile_bytes + tile * 8;
  __shared__ __align__(128) unsigned char smem[2 * stage_bytes];
  const uint32_t base = ptx::to_smem(smem);
  const int q_row0 = q_block * tile + (tid >> 5) * 16 + (lane >> 2);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, q_row0, lane, qa, qsc);

  float o_acc[out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};

  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
  auto copy_tile = [&](const std::int8_t* k_src, const std::int8_t* v_src, const float2* pair_src, int buf) {
    const uint32_t sbase = base + buf * stage_bytes;
    const std::int8_t* ks = k_src + tid * 16;
    const std::int8_t* vs = v_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ptx::cp_async16(sbase + k_off + i * 2048, ks + i * 2048);
      ptx::cp_async16(sbase + v_off + i * 2048, vs + i * 2048);
    }
    if (tid < 32) ptx::cp_async16(sbase + 2 * tile_bytes + tid * 16, pair_src + tid * 2);
  };

  const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
  const int n_blocks = pm.key_count[tile_of_head];
  const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;
  const std::size_t h_tiles = std::size_t(kv_h) * pm.tiles;

  if (n_blocks > 0) {
    const std::size_t b0 = h_tiles + my_keys[0];
    copy_tile(pm.k + b0 * tile_bytes, pm.v_t + b0 * tile_bytes, pm.k_scale + b0 * tile, 0);
  }
  commit_copies();
#pragma unroll 1
  for (int kb = 0; kb < n_blocks; ++kb) {
    const int cur = kb & 1;
    wait_copies<0>();
    __syncthreads();
    if (kb + 1 < n_blocks) {
      const std::size_t b_next = h_tiles + my_keys[kb + 1];
      copy_tile(pm.k + b_next * tile_bytes, pm.v_t + b_next * tile_bytes, pm.k_scale + b_next * tile, cur ^ 1);
    }
    commit_copies();
    const uint32_t sbase = base + cur * stage_bytes;
    const uint32_t ss_base = sbase + 2 * tile_bytes;
    float p[k_score_tiles][4];
    float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
    bool has[2] = {true, true};
    tile_qk_scores(sbase, qa, ss_base, qsc, lane, p, bmax);
    tile_softmax_pv_int8<false, true>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc);
  }
  wait_copies<0>();
  __syncthreads();

  const int words = (pm.tiles + 31) >> 5;
  const std::uint32_t* my_bits = pm.unrouted + tile_of_head * words;
  const int groups = (pm.tiles + tile - 1) / tile;
  const std::size_t h_groups = std::size_t(kv_h) * (pm.padded / tile);
  int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
  if (group < groups) {
    const std::size_t g_off = std::size_t(kv_h) * pm.padded + group * tile;
    copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + group) * tile_bytes,
              pm.summary_scale + g_off, 0);
  }
  commit_copies();
  int cur = 0;
#pragma unroll 1
  while (group < groups) {
    wait_copies<0>();
    __syncthreads();
    const int n_group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
    if (n_group < groups) {
      const std::size_t g_off = std::size_t(kv_h) * pm.padded + n_group * tile;
      copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + n_group) * tile_bytes,
                pm.summary_scale + g_off, cur ^ 1);
    }
    commit_copies();
    const int sum_base = group * tile, word = group * 2;
    const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
    const std::uint32_t bits1 =
        __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);
    const uint32_t sbase = base + cur * stage_bytes;
    const uint32_t ss_base = sbase + 2 * tile_bytes;
    float p[k_score_tiles][4];
    float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
    bool has[2] = {false, false};
    tile_qk_summary_scores(sbase, qa, ss_base, qsc, lane, sum_base, pm.tiles, bits0, bits1, p, bmax, has);
    tile_softmax_pv_int8<true>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc);
    group = n_group;
    cur ^= 1;
  }
  wait_copies<0>();
  tela::kernels::pdl_launch_dependents();
  store_epilogue<false>(pm, h, kv_h, q_row0, lane, c_r, l_r, o_acc);
}

template <bool use_fp8>
void dispatch(const Dims& dims, const Buffers& b, const ExactParams& pm, bool v_already_fp8, cudaStream_t stream) {
  if constexpr (use_fp8) {
    if (!v_already_fp8) {
      const int kv_heads = dims.eff_kv_heads();
      const std::size_t v_u4 = std::size_t(kv_heads) * dims.tiles * tile_bytes / 16;
      const std::size_t sv_u4 = std::size_t(kv_heads) * (dims.padded / tile) * tile_bytes / 16;
      const int grid_v = int(std::min<std::size_t>((v_u4 + 255) / 256, 65535));
      const int grid_sv = int(std::min<std::size_t>((sv_u4 + 255) / 256, 65535));
      if (v_u4 > 0) {
        convert_v_to_e4m3<<<grid_v, 256, 0, stream>>>(b.v_t, v_u4);
        CUDA_CHECK(cudaGetLastError());
      }
      if (sv_u4 > 0) {
        convert_v_to_e4m3<<<grid_sv, 256, 0, stream>>>(b.summary_v, sv_u4);
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }
  const int dense_rows = std::max(0, pm.active_rows - dims.sink_first * tile);
  if (dense_rows > 0) {
    const int sms = ptx::device_sm_count();
    const std::size_t per_split_o = std::size_t(dims.heads) * dense_rows * head_dim * sizeof(__half);
    const std::size_t per_split_ml = std::size_t(dims.heads) * dense_rows * sizeof(float2);
    const std::size_t per_split_bytes = round_up(per_split_o, 256) + round_up(per_split_ml, 256);
    const int max_splits =
        (b.split_scratch != nullptr && per_split_bytes > 0)
            ? std::min(4, int(b.split_scratch_bytes / per_split_bytes))
            : 1;
    ExactParams dpm = pm;
    dpm.dense_rows = dense_rows;
    auto bind_split = [&](int splits) {
      dpm.splits = splits;
      if (splits > 1) {
        const std::size_t o_bytes = round_up(std::size_t(splits) * per_split_o, 256);
        dpm.split_o = reinterpret_cast<__half*>(b.split_scratch);
        dpm.split_ml = reinterpret_cast<float2*>(b.split_scratch + o_bytes);
      }
    };
    const bool use_pdl = tela::kernels::device_supports_pdl();
    if constexpr (use_fp8) {
      constexpr int smem4 = 3 * tile_bytes + 2 * tile * 8;
      const int qb4 = div_up(dense_rows, 64);
      const int ctas4 = qb4 * dims.heads;
      const int sp4 = ptx::wave_split(ctas4, dims.tiles, sms, 3, max_splits, 64);
      auto wave_eff = [&](int ctas, int mb) {
        const int cap = sms * mb;
        return float(ctas) / float(div_up(ctas, cap) * cap);
      };
      const int gx4 = pm.group > 1 ? (qb4 * pm.group) : qb4;
      const int gy = pm.group > 1 ? pm.kv_heads : dims.heads;
      if (sp4 > 1 && wave_eff(ctas4, 3) < 0.85f) {
        bind_split(sp4);
        ptx::configure_smem<exact_dense_fp8_kernel<4, 3, true>, true>(smem4);
        CUDA_CHECK(tela::kernels::pdl_launch(exact_dense_fp8_kernel<4, 3, true>, dim3(gx4, gy, sp4), dim3(128), smem4,
                                             stream, use_pdl, dpm));
        split_kv_reduce_kernel<true><<<dim3(div_up(dense_rows, 4), dims.heads), 128, 0, stream>>>(dpm);
      } else {
        ptx::configure_smem<exact_dense_fp8_kernel<4, 3, false>, true>(smem4);
        CUDA_CHECK(tela::kernels::pdl_launch(exact_dense_fp8_kernel<4, 3, false>, dim3(gx4, gy), dim3(128), smem4,
                                             stream, use_pdl, dpm));
      }
    } else {
      constexpr int smem_i8 = 2 * (2 * tile_bytes + tile * 8);
      const int qb12 = div_up(dense_rows, 192), qb8 = div_up(dense_rows, 128);
      const int ctas12 = qb12 * dims.heads;
      const int ctas8 = qb8 * dims.heads;
      const int sp8 = ptx::wave_split(ctas8, dims.tiles, sms, 1, max_splits, 64);
      const int cap12 = sms;
      const float eff12 = float(ctas12) / float(div_up(ctas12, cap12) * cap12);
      const int gx12 = pm.group > 1 ? (qb12 * pm.group) : qb12;
      const int gx8 = pm.group > 1 ? (qb8 * pm.group) : qb8;
      const int gy = pm.group > 1 ? pm.kv_heads : dims.heads;
      if (sp8 > 1 && eff12 < 0.85f) {
        bind_split(sp8);
        CUDA_CHECK(tela::kernels::pdl_launch(exact_dense_int8_kernel<8, true>, dim3(gx8, gy, sp8), dim3(256), smem_i8,
                                             stream, use_pdl, dpm));
        split_kv_reduce_kernel<false><<<dim3(div_up(dense_rows, 4), dims.heads), 128, 0, stream>>>(dpm);
      } else {
        CUDA_CHECK(tela::kernels::pdl_launch(exact_dense_int8_kernel<12, false>, dim3(gx12, gy), dim3(384), smem_i8,
                                             stream, use_pdl, dpm));
      }
    }
    CUDA_CHECK(cudaGetLastError());
  }
  if (dims.sink_first > 0) {
    const bool use_pdl = tela::kernels::device_supports_pdl();
    const int gx_sp = pm.group > 1 ? (dims.sink_first * pm.group) : dims.sink_first;
    const int gy_sp = pm.group > 1 ? pm.kv_heads : dims.heads;
    if constexpr (use_fp8) {
      ptx::configure_smem<exact_sparse_fp8_kernel, true>(0);
      CUDA_CHECK(
          tela::kernels::pdl_launch(exact_sparse_fp8_kernel, dim3(gx_sp, gy_sp), dim3(threads), 0, stream, use_pdl, pm));
    } else {
      ptx::configure_smem<exact_sparse_int8_kernel, true>(0);
      CUDA_CHECK(tela::kernels::pdl_launch(exact_sparse_int8_kernel, dim3(dims.sink_first, dims.heads), dim3(threads),
                                           0, stream, use_pdl, pm));
    }
  }
}

}

#if !defined(TELA_HAVE_SM120_ARCH)
void run_spark_fp4_120a(const Source&, const Dims&, const std::int32_t*, const std::int32_t*, const std::int32_t*,
                        const Buffers&, __nv_bfloat16*, Fp4PvMode, cudaStream_t, int) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
void run_exact_fp4_from_int8_120a(const Dims&, const std::int32_t*, const std::int32_t*, const Buffers&, __nv_bfloat16*,
                                  Fp4PvMode, cudaStream_t, bool, int) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
#endif

void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& b,
               __nv_bfloat16* out, Path path, cudaStream_t stream, bool v_already_fp8, int out_heads, bool has_sinks) {
  const int eff_out_heads = out_heads > 0 ? out_heads : dims.heads;
  const int kv_heads = dims.eff_kv_heads();
  TELA_CHECK(dims.heads > 0 && kv_heads > 0 && (dims.heads % kv_heads == 0),
             "spark::run_exact: heads must be divisible by kv_heads");
  if (path == Path::mma_fp4) {
    TELA_CHECK(kv_heads == dims.heads && !has_sinks, "spark::run_exact: mma_fp4 does not support GQA or sinks");
    run_exact_fp4_from_int8_120a(dims, query_permutation, order, b, out, k_default_fp4_pv_mode, stream, v_already_fp8,
                                 eff_out_heads);
    return;
  }
  const bool use_fp8 = (path == Path::mma_fp8) && ptx::device_has_fp8();
  const int active_end = active_row_limit(dims, order);
  const ExactParams pm{b.q, b.q_scale, has_sinks ? b.q_sink : nullptr, b.k, b.k_scale, b.v_t, b.v_scale, b.keys,
                       b.key_count, b.summary_k, b.summary_scale, b.summary_v, b.unrouted, query_permutation, order,
                       out, nullptr, nullptr, dims.video_tokens, dims.queries, dims.rows, active_end, dims.heads,
                       kv_heads, dims.heads / kv_heads, eff_out_heads, dims.tiles, dims.padded, dims.sink_first, 0, 1,
                       k_pv_tau};
  if (use_fp8) dispatch<true>(dims, b, pm, v_already_fp8, stream);
  else dispatch<false>(dims, b, pm, false, stream);
}

}

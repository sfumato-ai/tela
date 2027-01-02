#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/linear/nvfp4_format.h"

#include <cute/arch/mma_sm120.hpp>

#include <cstdint>

namespace tela::attn::fp4 {

inline constexpr float k_e2m1_max = 6.0f;
inline constexpr float k_ue4m3_max = 448.0f;
inline constexpr float k_s2_denom = 4.0f * k_ue4m3_max;
inline constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
inline constexpr int k_row_bytes = 64;
inline constexpr int k_vt_row_bytes = 32;

// Self-inverse 6-bit permutation matching Q*K^T m16n8 output slots to P*V m16n8k64 A registers without shuffles.
__host__ __device__ constexpr int slot_fp4(int k) {
  return (((k >> 5) << 2) | ((k >> 1) & 3)) * 8 + (((k >> 3) & 3) << 1) + (k & 1);
}

// XOR swizzle of 16-byte chunks for 32-byte rows (2 chunks/row; 4 rows span 128B).
__device__ __forceinline__ std::uint32_t swizzle32(int r, int c) {
  return static_cast<std::uint32_t>(r * 32 + ((c ^ ((r >> 2) & 1)) << 4));
}

// SM120 m16n8k64 scale_vec::4X (tidA=0, tidB=0): A row = (lane>>2) + (lane&1)*8, B row = lane>>2.
__device__ __forceinline__ int sf_a_row(int lane) { return (lane >> 2) + (lane & 1) * 8; }
__device__ __forceinline__ int sf_b_row(int lane) { return lane >> 2; }

__device__ __forceinline__ void mma_nvfp4(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                          std::uint32_t b1, std::uint32_t sfa, std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3], sfa, sfb);
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  (void)sfa;
  (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ std::uint16_t pack_e2m1x4(float f0, float f1, float f2, float f3) {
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
  (void)f0;
  (void)f1;
  (void)f2;
  (void)f3;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e2m1x8(float f0, float f1, float f2, float f3, float f4, float f5,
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
  (void)f0;
  (void)f1;
  (void)f2;
  (void)f3;
  (void)f4;
  (void)f5;
  (void)f6;
  (void)f7;
  __trap();
  return 0u;
#endif
}

using linear::nvfp4::decode_ue4m3;
using linear::nvfp4::encode_ue4m3;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ std::uint16_t encode_ue4m3x2_nonneg(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const float clo = lo > 0.f ? lo : 0.f;
  const float chi = hi > 0.f ? hi : 0.f;
  std::uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(chi), "f"(clo));
  return static_cast<std::uint16_t>(out & 0x7F7Fu);
#else
  return static_cast<std::uint16_t>(encode_ue4m3(lo)) | (static_cast<std::uint16_t>(encode_ue4m3(hi)) << 8);
#endif
}

__device__ __forceinline__ float2 decode_ue4m3x2(std::uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const std::uint16_t masked = static_cast<std::uint16_t>(packed & 0x7F7Fu);
  std::uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(masked));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return make_float2(decode_ue4m3(static_cast<std::uint8_t>(packed & 0xFFu)),
                     decode_ue4m3(static_cast<std::uint8_t>(packed >> 8)));
#endif
}

__device__ __forceinline__ void decode_e2m1x4(std::uint16_t w, float (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h0, h1;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "mov.b16 {b0, b1}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "}\n"
      : "=r"(h0), "=r"(h1)
      : "h"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
#else
  out[0] = linear::nvfp4::decode_e2m1(w & 0xFu);
  out[1] = linear::nvfp4::decode_e2m1((w >> 4) & 0xFu);
  out[2] = linear::nvfp4::decode_e2m1((w >> 8) & 0xFu);
  out[3] = linear::nvfp4::decode_e2m1((w >> 12) & 0xFu);
#endif
}

__device__ __forceinline__ std::uint16_t quantize_row_128(const float (&x)[4], float s2, std::uint32_t& sf0_out,
                                                          std::uint32_t& sf1_out) {
  float bmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
  const float inv_s2 = s2 > 0.f ? rcp_approx(s2) : 0.f;
  const std::uint16_t sf64 = encode_ue4m3x2_nonneg(bmax * (inv_s2 * (1.f / 6.0f)), bmax * (inv_s2 * (1.f / 4.0f)));
  const std::uint8_t sf6 = static_cast<std::uint8_t>(sf64 & 0xFFu);
  const std::uint8_t sf4 = static_cast<std::uint8_t>(sf64 >> 8);
  const float2 dec64 = decode_ue4m3x2(sf64);
  const float eff6 = dec64.x * s2;
  const float inv6 = eff6 > 0.f ? rcp_approx(eff6) : 0.f;
  std::uint16_t q_best = pack_e2m1x4(x[0] * inv6, x[1] * inv6, x[2] * inv6, x[3] * inv6);
  std::uint8_t sf_best = sf6;
  if (sf4 != sf6) {
    const float eff4 = dec64.y * s2;
    const float inv4 = eff4 > 0.f ? rcp_approx(eff4) : 0.f;
    const std::uint16_t q4 = pack_e2m1x4(x[0] * inv4, x[1] * inv4, x[2] * inv4, x[3] * inv4);
    float d6[4], d4[4];
    decode_e2m1x4(q_best, d6);
    decode_e2m1x4(q4, d4);
    float e6 = 0.f, e4 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float r6 = fmaf(d6[i], eff6, -x[i]);
      const float r4 = fmaf(d4[i], eff4, -x[i]);
      e6 = fmaf(r6, r6, e6);
      e4 = fmaf(r4, r4, e4);
    }
    e6 += __shfl_xor_sync(0xffffffffu, e6, 1);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 2);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 1);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 2);
    if (e4 < e6) {
      q_best = q4;
      sf_best = sf4;
    }
  }
  const std::uint32_t s0 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 0);
  const std::uint32_t s1 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 4);
  const std::uint32_t s2b = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 8);
  const std::uint32_t s3 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 12);
  const std::uint32_t s4 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 16);
  const std::uint32_t s5 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 20);
  const std::uint32_t s6 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 24);
  const std::uint32_t s7 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 28);
  sf0_out = s0 | (s1 << 8) | (s2b << 16) | (s3 << 24);
  sf1_out = s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
  return q_best;
}

__device__ __forceinline__ void store_row_64(std::uint8_t* dst, std::uint16_t q4, int lane) {
  const std::uint32_t w0 =
      std::uint32_t(q4) | (std::uint32_t(__shfl_xor_sync(0xffffffffu, std::uint32_t(q4), 1)) << 16);
  const std::uint32_t w1 = __shfl_xor_sync(0xffffffffu, w0, 2);
  const std::uint32_t w2 = __shfl_xor_sync(0xffffffffu, w0, 4);
  const std::uint32_t w3 = __shfl_xor_sync(0xffffffffu, w1, 4);
  if ((lane & 7) == 0) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    l2::st16<l2::Evict::first>(dst + 2 * lane, make_uint4(w0, w1, w2, w3), pol);
  }
}

// Pack 4 per-lane UE4M3 scale bytes (sf0_lo, sf0_hi, sf1_lo, sf1_hi) into SM120 scale_vec::4X SFA layout.
__device__ __forceinline__ std::uint32_t pack_sfa_p(std::uint32_t sf_pk, int lane) {
  const std::uint32_t peer = __shfl_xor_sync(0xffffffffu, sf_pk, 2);
  const std::uint32_t sel = 0x5140u ^ (static_cast<std::uint32_t>(lane & 3) * 0x2222u);
  return __byte_perm(sf_pk, peer, sel);
}

// Sol-Attn2 Sol-Exp (arXiv:2612.45446 Sec. 4.2, Apache-2.0, modified from NVlabs/Sana sm120/fragments.cuh):
// Encodes probabilities directly via FP8 E4M3 subnormal rounding (zero SFU ex2 in probability packing).
// At an integer group peak p = 10, the effective weight is 6 * 48 = 288 = 1024 * (9/32) (nominal factor 9/32).
inline constexpr float k_sol_exp_c0 = 6.95f;
inline constexpr float k_sol_exp_slope = 1.5f;
inline constexpr float k_sol_exp_phase = 52.320300f;
inline constexpr float k_sol_exp_grid_anchor = 49152.0f;  // 1.5 * 2^15: binary32 spacing is exactly 2^-8.
inline constexpr int k_sol_exp_c_min = 0x47400010;        // min UE4M3 scale bin (2^-9)
inline constexpr int k_sol_exp_c_max = 0x4740009e;        // max safe scale bin (NVlabs/Sana PR #654)
inline constexpr std::uint32_t k_sol_exp_bias_off = 928u; // 116 * 8
inline constexpr float k_sol_exp_alpha_s = k_sol_exp_slope / 512.0f;
inline constexpr float k_sol_exp_bias_base = (k_sol_exp_c0 + (k_sol_exp_slope * k_sol_exp_phase) / 8.0f) / 512.0f;
inline constexpr float k_sol_exp_shift_step = -48.0f / 512.0f;
inline constexpr float k_sol_exp_code_max = 7.0f / 512.0f;  // caps E4M3 subnormal code at E2M1 0x7 (prevents 0x8 = -0)
inline constexpr float k_sol_exp_log2_ratio = -1.8300749985576874f;  // log2(9/32)
inline constexpr float k_sol_exp_sink_l_quarter = 72.0f;             // 288 / 4 (matches tela quad-reduced l init)
inline constexpr std::uint32_t k_sol_exp_rowsum_b = 0x22222222u;     // E2M1 1.0 across all 64 lanes
inline constexpr std::uint32_t k_sol_exp_rowsum_sfb_q = 0x28282828u; // UE4M3 0.25 -> rowsum/4 per lane

__device__ __forceinline__ float sol_exp_bias(float peak_minus_base, float offset_minus_base, float& unit_out) {
  const float t = fmaf(peak_minus_base, 0.03125f, k_sol_exp_phase / 256.0f);
  const float grid = __fadd_rd(t, k_sol_exp_grid_anchor);
  const int c = min(k_sol_exp_c_max, max(k_sol_exp_c_min, __float_as_int(grid)));
  unit_out = __uint_as_float((std::uint32_t(c) + k_sol_exp_bias_off) << 20);
  const float shift = __int_as_float(c) - k_sol_exp_grid_anchor;
  return fmaf(k_sol_exp_shift_step, shift, fmaf(offset_minus_base, k_sol_exp_alpha_s, k_sol_exp_bias_base));
}

__device__ __forceinline__ std::uint32_t sol_exp_scales4(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t u;
  asm("{ .reg .b16 x, y;\n"
      "  cvt.rn.satfinite.relu.e4m3x2.f32 x, %2, %1;\n"
      "  cvt.rn.satfinite.relu.e4m3x2.f32 y, %4, %3;\n"
      "  mov.b32 %0, {x, y}; }\n"
      : "=r"(u)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return u;
#else
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t sol_exp_pack_word(float s0, float s1, float s2, float s3,
                                                           float s4, float s5, float s6, float s7,
                                                           float alpha_q, float bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const float a0 = fminf(fmaf(s0, alpha_q, bias), k_sol_exp_code_max);
  const float a1 = fminf(fmaf(s1, alpha_q, bias), k_sol_exp_code_max);
  const float a2 = fminf(fmaf(s2, alpha_q, bias), k_sol_exp_code_max);
  const float a3 = fminf(fmaf(s3, alpha_q, bias), k_sol_exp_code_max);
  const float a4 = fminf(fmaf(s4, alpha_q, bias), k_sol_exp_code_max);
  const float a5 = fminf(fmaf(s5, alpha_q, bias), k_sol_exp_code_max);
  const float a6 = fminf(fmaf(s6, alpha_q, bias), k_sol_exp_code_max);
  const float a7 = fminf(fmaf(s7, alpha_q, bias), k_sol_exp_code_max);
  std::uint32_t code;
  asm("{ .reg .b16 le, lo, he, ho; .reg .b32 even, odd;\n"
      "  cvt.rn.satfinite.relu.e4m3x2.f32 le, %3, %1;\n"
      "  cvt.rn.satfinite.relu.e4m3x2.f32 lo, %4, %2;\n"
      "  cvt.rn.satfinite.relu.e4m3x2.f32 he, %7, %5;\n"
      "  cvt.rn.satfinite.relu.e4m3x2.f32 ho, %8, %6;\n"
      "  mov.b32 even, {le, he};\n"
      "  mov.b32 odd,  {lo, ho};\n"
      "  mad.lo.u32 %0, odd, 16, even; }\n"
      : "=r"(code)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7));
  return code;
#else
  (void)s0;
  (void)s1;
  (void)s2;
  (void)s3;
  (void)s4;
  (void)s5;
  (void)s6;
  (void)s7;
  (void)alpha_q;
  (void)bias;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ void encode_sol_exp_tile_and_rowsum(const float (&t)[8][4], const float (&q_eff)[2],
                                                               float b0_lo, float b0_hi, float b1_lo, float b1_hi,
                                                               float off0, float off1, int lane,
                                                               std::uint32_t (&a)[4], std::uint32_t& sfa_p,
                                                               float (&l)[2]) {
  float u0_lo, u0_hi, u1_lo, u1_hi;
  const float bias0_lo = sol_exp_bias(fmaf(b0_lo, q_eff[0], off0), off0, u0_lo);
  const float bias0_hi = sol_exp_bias(fmaf(b0_hi, q_eff[0], off0), off0, u0_hi);
  const float bias1_lo = sol_exp_bias(fmaf(b1_lo, q_eff[1], off1), off1, u1_lo);
  const float bias1_hi = sol_exp_bias(fmaf(b1_hi, q_eff[1], off1), off1, u1_hi);
  const std::uint32_t sf_pk = sol_exp_scales4(u0_lo, u0_hi, u1_lo, u1_hi);
  const float aq0 = q_eff[0] * k_sol_exp_alpha_s;
  const float aq1 = q_eff[1] * k_sol_exp_alpha_s;
  a[0] = sol_exp_pack_word(t[0][0], t[0][1], t[1][0], t[1][1], t[2][0], t[2][1], t[3][0], t[3][1], aq0, bias0_lo);
  a[1] = sol_exp_pack_word(t[0][2], t[0][3], t[1][2], t[1][3], t[2][2], t[2][3], t[3][2], t[3][3], aq1, bias1_lo);
  a[2] = sol_exp_pack_word(t[4][0], t[4][1], t[5][0], t[5][1], t[6][0], t[6][1], t[7][0], t[7][1], aq0, bias0_hi);
  a[3] = sol_exp_pack_word(t[4][2], t[4][3], t[5][2], t[5][3], t[6][2], t[6][3], t[7][2], t[7][3], aq1, bias1_hi);
  sfa_p = pack_sfa_p(sf_pk, lane);
  float l_mma[4] = {0.f, 0.f, 0.f, 0.f};
  mma_nvfp4(l_mma, a, k_sol_exp_rowsum_b, k_sol_exp_rowsum_b, sfa_p, k_sol_exp_rowsum_sfb_q);
  l[0] += l_mma[0];
  l[1] += l_mma[2];
}

__device__ __forceinline__ void accumulate_pv_fp4(const std::uint32_t (&a)[4], std::uint32_t (&vb)[2][4],
                                                  std::uint32_t v_base, std::uint32_t v_off0, const uint4* vsf4,
                                                  std::uint32_t sfa_p, int lane, float (&o)[16][4]) {
  const int sfb_l = sf_b_row(lane);
#pragma unroll
  for (int pp = 0; pp < 4; ++pp) {
    const uint4 sfb = vsf4[pp * 8 + sfb_l];
    const int ni0 = 2 * pp, ni1 = ni0 + 1;
    ptx::ldsm4(vb[1], v_base + v_off0 + std::uint32_t(ni1 * 16 * k_vt_row_bytes));
    mma_nvfp4(o[2 * ni0], a, vb[0][0], vb[0][1], sfa_p, sfb.x);
    mma_nvfp4(o[2 * ni0 + 1], a, vb[0][2], vb[0][3], sfa_p, sfb.y);
    if (pp + 1 < 4) ptx::ldsm4(vb[0], v_base + v_off0 + std::uint32_t((ni1 + 1) * 16 * k_vt_row_bytes));
    mma_nvfp4(o[2 * ni1], a, vb[1][0], vb[1][1], sfa_p, sfb.z);
    mma_nvfp4(o[2 * ni1 + 1], a, vb[1][2], vb[1][3], sfa_p, sfb.w);
  }
}

}

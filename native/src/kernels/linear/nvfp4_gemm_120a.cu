#include "core/check.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <cute/arch/mma_sm120.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::linear::nvfp4::detail {
namespace {

constexpr int k_bm = 128;
constexpr int k_bn = 256;
constexpr int k_bk = 128;
constexpr int k_bk_bytes = k_bk / 2;
constexpr int k_stages = 3;
constexpr int k_threads = 256;

struct SmemMain {
  alignas(128) std::uint8_t A[k_stages][k_bm * k_bk_bytes];
  alignas(128) std::uint8_t B[k_stages][k_bn * k_bk_bytes];
  alignas(128) std::uint32_t sA[k_stages][2][k_bm];
  alignas(128) std::uint32_t sB[k_stages][2][k_bn];
};

struct SmemA8Main {
  alignas(128) std::uint8_t A[k_stages][k_bm * 64];
  alignas(128) std::uint8_t B_e4m3[2][k_bn * 64];
  alignas(128) std::uint16_t sA[k_stages][k_bm];
  alignas(128) std::uint8_t sB[2][2][k_bn];
};

struct SmemEpilogue {
  alignas(128) __nv_bfloat16 buf[k_bm * 136];
};

union SmemUnion {
  SmemMain main;
  SmemEpilogue epi;
};

union SmemA8Union {
  SmemA8Main main;
  SmemEpilogue epi;
};

constexpr std::size_t k_smem_bytes = sizeof(SmemUnion);
constexpr std::size_t k_smem_a8_bytes = sizeof(SmemA8Union);
static_assert(k_smem_bytes == 82944 && k_smem_bytes >= 24576 && k_smem_bytes <= 101376);
static_assert(k_smem_a8_bytes == 59136 && k_smem_a8_bytes >= 40960 && k_smem_a8_bytes <= 101376);

struct GemmArgs {
  const std::uint8_t* q_x;
  const std::uint32_t* s_x_u32;
  const float* x_scale_2;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, s_w_stride, rank;
  bool small_l2;
};

struct GemmA8Args {
  const std::uint8_t* q_x;
  const std::uint16_t* s_x_u16;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, s_w_stride, rank;
  bool small_l2;
};

struct SwiGLUQuantA8Args {
  const std::uint8_t* q_x;
  const std::uint16_t* s_x_u16;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* fc2_smooth;
  const __nv_bfloat16* fc2_lora_down;
  std::uint8_t* fc2_codes;
  std::uint16_t* fc2_s_x;
  float* fc2_lora_t_f32;
  int M, N, K, s_x_stride, s_w_stride, fc2_s_stride, fc1_rank;
  bool small_l2;
};

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float& d0, float& d1, float& d2, float& d3, std::uint32_t a0,
                                                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                                   std::uint32_t b0, std::uint32_t b1, std::uint32_t sfa,
                                                   std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // SM120/SM121 block-scaled E2M1xE2M1 UE4M3 4X MMA (m16n8k64, tidA=0, tidB=0).
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(float& d0, float& d1, float& d2, float& d3, std::uint32_t a0,
                                                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                                   std::uint32_t b0, std::uint32_t b1, std::uint8_t sfa,
                                                   std::uint8_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // SM120/SM121 block-scaled E4M3xE4M3 UE8M0 1X MMA (m16n8k32, tidA=0, bidA=0, tidB=0, bidB=0).
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<cute::float_e4m3_t, cute::float_e4m3_t, float,
                                                                cute::float_ue8m0_t, 32>;
  MmaAtom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ std::uint32_t e2m1x8_to_e4m3x8(std::uint32_t w, std::uint32_t hsc_u32,
                                                          std::uint32_t& out_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h01, h23, h45, h67;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
      : "r"(w));
  const __half2 hsc = *reinterpret_cast<const __half2*>(&hsc_u32);
  const __half2 m01 = __hmul2(*reinterpret_cast<const __half2*>(&h01), hsc);
  const __half2 m23 = __hmul2(*reinterpret_cast<const __half2*>(&h23), hsc);
  const __half2 m45 = __hmul2(*reinterpret_cast<const __half2*>(&h45), hsc);
  const __half2 m67 = __hmul2(*reinterpret_cast<const __half2*>(&h67), hsc);
  std::uint16_t e01, e23, e45, e67;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e01) : "r"(*reinterpret_cast<const std::uint32_t*>(&m01)));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e23) : "r"(*reinterpret_cast<const std::uint32_t*>(&m23)));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e45) : "r"(*reinterpret_cast<const std::uint32_t*>(&m45)));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e67) : "r"(*reinterpret_cast<const std::uint32_t*>(&m67)));
  out_hi = std::uint32_t(e45) | (std::uint32_t(e67) << 16);
  return std::uint32_t(e01) | (std::uint32_t(e23) << 16);
#else
  (void)w; (void)hsc_u32;
  out_hi = 0u;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ void unpack_nvfp4_32_to_mxfp8(uint4 bp, std::uint16_t sf_pair, std::uint8_t* dst0,
                                                         std::uint8_t* dst1, std::uint8_t& sb_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t sf_h2_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sf_h2_u32) : "h"(sf_pair));
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sf_h2_u32));
  const float fmax = fmaxf(f01.x, f01.y);
  if (!(fmax > 0.0f)) {
    *reinterpret_cast<uint4*>(dst0) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst1) = make_uint4(0u, 0u, 0u, 0u);
    sb_out = 127u;
    return;
  }
  const std::uint8_t e_sh = encode_ue8m0_ceil(fmaxf(fmax * (k_e2m1_max / k_ue4m3_max), bits_to_float(0x00400000u)));
  const float inv_sh = decode_ue8m0(static_cast<std::uint8_t>(254u - e_sh));
  sb_out = e_sh;
  const __half2 hsc0 = __float2half2_rn(f01.x * inv_sh);
  const __half2 hsc1 = __float2half2_rn(f01.y * inv_sh);
  const std::uint32_t hsc0_u = *reinterpret_cast<const std::uint32_t*>(&hsc0);
  const std::uint32_t hsc1_u = *reinterpret_cast<const std::uint32_t*>(&hsc1);
  uint4 u0, u1;
  u0.x = e2m1x8_to_e4m3x8(bp.x, hsc0_u, u0.y);
  u0.z = e2m1x8_to_e4m3x8(bp.y, hsc0_u, u0.w);
  u1.x = e2m1x8_to_e4m3x8(bp.z, hsc1_u, u1.y);
  u1.z = e2m1x8_to_e4m3x8(bp.w, hsc1_u, u1.w);
  *reinterpret_cast<uint4*>(dst0) = u0;
  *reinterpret_cast<uint4*>(dst1) = u1;
#else
  (void)bp; (void)sf_pair; (void)dst0; (void)dst1;
  sb_out = 127u;
  __trap();
#endif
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

template <EpilogueKind Epilogue, bool HasBias>
__device__ __forceinline__ void store_epilogue(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                               const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                               int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                               int t4) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  const int n_half = N >> 1;
  if constexpr (k_dual) {
    constexpr int k_ld = 136;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid;
      const int r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
        const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
        const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
        const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
        const int c = wn * 32 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * k_ld + c) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * k_ld + c) = __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * k_threads;
      const int r = idx >> 4;
      const int c = (idx & 15) * 8;
      const int g_row = bm + r;
      const int g_col = bn + c;
      if (g_row < M && g_col < n_half) {
        *reinterpret_cast<uint4*>(y + std::size_t(g_row) * n_half + g_col) =
            *reinterpret_cast<const uint4*>(sC + r * k_ld + c);
      }
    }
  } else {
    constexpr int k_ld = k_bn + 8;
    const int warp_n = bn + wn * 64;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if (wm == half_m) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = mi * 16 + gid;
          const int r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            float v0 = acc[mi][ni][0];
            float v1 = acc[mi][ni][1];
            float v2 = acc[mi][ni][2];
            float v3 = acc[mi][ni][3];
            if constexpr (HasBias) {
              const int c0 = warp_n + ni * 8 + t4 * 2;
              if (c0 + 1 < N) {
                const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c0));
                v0 += b01.x; v1 += b01.y; v2 += b01.x; v3 += b01.y;
              }
            }
            const int c = wn * 64 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * k_ld + c) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * k_ld + c) = __floats2bfloat162_rn(v2, v3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * k_threads;
        const int r = idx >> 5;
        const int c = (idx & 31) * 8;
        const int g_row = bm + half_m * 64 + r;
        const int g_col = bn + c;
        if (g_row >= M || g_col >= N) continue;
        if constexpr (Epilogue == EpilogueKind::plain) {
          *reinterpret_cast<uint4*>(y + std::size_t(g_row) * N + g_col) =
              *reinterpret_cast<const uint4*>(sC + r * k_ld + c);
        } else {
          const int h_row = gate.begin + g_row;
          const int mod = int4::detail::find_mod(gate.ranges, gate.count, h_row);
          const float* g_ptr = gate.table + std::size_t(mod) * gate.stride + g_col;
          __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * N + g_col;
          float yv[8], hv[8], gv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(sC + r * k_ld + c), yv);
          unpack_bf16(*reinterpret_cast<const uint4*>(h_ptr), hv);
          load_floats8(g_ptr, gv);
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] += yv[k] * gv[k];
          uint4 out_u;
          pack_bf16_8(hv, out_u);
          *reinterpret_cast<uint4*>(h_ptr) = out_u;
        }
      }
      if (half_m == 0) __syncthreads();
    }
  }
}

template <bool k_dual>
__device__ __forceinline__ void run_a8_mainloop(SmemA8Main& main, const std::uint8_t* q_x,
                                                const std::uint16_t* s_x_u16, const std::uint8_t* q_w,
                                                const std::uint32_t* s_w_u32, int M, int N, int K, int s_x_stride,
                                                int s_w_stride, int bm, int bn, float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n_half = N >> 1;
  const int k_bytes = K >> 1;
  const int num_k_tiles = K >> 6;

  const int a_r0 = tid >> 2;
  const int a_c = tid & 3;
  const int a_sm0 = int4::detail::swizzle64_offset(a_r0, a_c);
  const int b_r0 = tid >> 1;
  const int b_h = tid & 1;
  const int bs8_0a = int4::detail::swizzle64_offset(b_r0, b_h * 2);

  const bool a_v0 = (bm + a_r0) < M;
  const bool a_v1 = (bm + a_r0 + 64) < M;
  const int a_gr0 = min(bm + a_r0, M - 1);
  const int a_gr1 = min(bm + a_r0 + 64, M - 1);
  const bool b_v0 = w4a8::detail::valid_n_row<k_dual>(bn, N, n_half, b_r0);
  const bool b_v1 = w4a8::detail::valid_n_row<k_dual>(bn, N, n_half, b_r0 + 128);
  const int b_gr0 = min(w4a8::detail::map_n_row<k_dual>(bn, n_half, b_r0), N - 1);
  const int b_gr1 = min(w4a8::detail::map_n_row<k_dual>(bn, n_half, b_r0 + 128), N - 1);

  auto issue_a = [&](int kt, int st) {
    const int k_col = kt * 64 + a_c * 16;
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0, q_x + w4a8::detail::wide_off(a_gr0, K, k_col), a_v0);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 4096, q_x + w4a8::detail::wide_off(a_gr1, K, k_col), a_v1);
    if (tid < 16) {
      const int r = tid * 8;
      const bool pred = (bm + r) < M;
      w4a8::detail::cp_async_l2(&main.sA[st][r],
                                s_x_u16 + w4a8::detail::wide_off(kt, s_x_stride, pred ? (bm + r) : 0), pred);
    }
    int4::detail::cp_async_commit();
  };

  auto load_b = [&](int kt, uint4& p0, uint4& p1, std::uint16_t& sw0, std::uint16_t& sw1) {
    const int k_col = kt * 32 + b_h * 16;
    p0 = b_v0 ? __ldg(reinterpret_cast<const uint4*>(q_w + w4a8::detail::wide_off(b_gr0, k_bytes, k_col)))
              : make_uint4(0u, 0u, 0u, 0u);
    p1 = b_v1 ? __ldg(reinterpret_cast<const uint4*>(q_w + w4a8::detail::wide_off(b_gr1, k_bytes, k_col)))
              : make_uint4(0u, 0u, 0u, 0u);
    const std::uint32_t w0 = b_v0 ? __ldg(s_w_u32 + w4a8::detail::wide_off(kt, s_w_stride, b_gr0)) : 0u;
    const std::uint32_t w1 = b_v1 ? __ldg(s_w_u32 + w4a8::detail::wide_off(kt, s_w_stride, b_gr1)) : 0u;
    sw0 = static_cast<std::uint16_t>(b_h == 0 ? (w0 & 0xFFFFu) : (w0 >> 16));
    sw1 = static_cast<std::uint16_t>(b_h == 0 ? (w1 & 0xFFFFu) : (w1 >> 16));
  };

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  issue_a(0, 0);
  uint4 bp0, bp1;
  std::uint16_t sw0 = 0u, sw1 = 0u;
  load_b(0, bp0, bp1, sw0, sw1);
  if (num_k_tiles > 1) issue_a(1, 1);
  else int4::detail::cp_async_commit();
  unpack_nvfp4_32_to_mxfp8(bp0, sw0, main.B_e4m3[0] + bs8_0a, main.B_e4m3[0] + (bs8_0a ^ 16), main.sB[0][b_h][b_r0]);
  unpack_nvfp4_32_to_mxfp8(bp1, sw1, main.B_e4m3[0] + bs8_0a + 8192, main.B_e4m3[0] + ((bs8_0a + 8192) ^ 16),
                           main.sB[0][b_h][b_r0 + 128]);
  if (num_k_tiles > 1) load_b(1, bp0, bp1, sw0, sw1);
  int4::detail::cp_async_wait<1>();
  __syncthreads();

  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      w4a8::detail::warp_n_base<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  std::uint32_t fa[4][4], fb[4][4];
  std::uint16_t sfa_pair[4];
  std::uint8_t sfb[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], main.A[0] + a_off0 + mi * 1024);
    sfa_pair[mi] = main.sA[0][wm * 64 + mi * 16 + sfa_lane];
  }
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
    int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                              main.B_e4m3[0] + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
    sfb[ni2][0] = main.sB[0][0][b_base + sfb_lane];
    sfb[ni2][1] = main.sB[0][0][b_base + 8 + sfb_lane];
  }

  int st_a = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_b = kt & 1;
    const int st_b_nxt = st_b ^ 1;
    const int st_a_nxt = (st_a == 2) ? 0 : (st_a + 1);
    const int st_a_iss = (st_a_nxt == 2) ? 0 : (st_a_nxt + 1);
    const std::uint8_t* sA = main.A[st_a];
    const std::uint8_t* sB = main.B_e4m3[st_b];
    std::uint8_t* dstB = main.B_e4m3[st_b_nxt];

    if (kt + 2 < num_k_tiles) issue_a(kt + 2, st_a_iss);
    else int4::detail::cp_async_commit();

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        const auto sfa0 = static_cast<std::uint8_t>(sfa_pair[m] & 0xFFu);
        mma_mxfp8_m16n8k32(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa0, sfb[ni2][0]);
        mma_mxfp8_m16n8k32(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa0, sfb[ni2][1]);
        if (ni2 == 3) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA + (a_off0 ^ 32) + m * 1024);
        }
      }
      const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sB + (b_off0 ^ 32) + w4a8::detail::b_ni2_delta<k_dual>(ni2));
      sfb[ni2][0] = main.sB[st_b][1][b_base + sfb_lane];
      sfb[ni2][1] = main.sB[st_b][1][b_base + 8 + sfb_lane];
      if (kt + 1 < num_k_tiles) {
        if (ni2 == 0) {
          unpack_nvfp4_32_to_mxfp8(bp0, sw0, dstB + bs8_0a, dstB + (bs8_0a ^ 16), main.sB[st_b_nxt][b_h][b_r0]);
        } else if (ni2 == 2) {
          unpack_nvfp4_32_to_mxfp8(bp1, sw1, dstB + bs8_0a + 8192, dstB + ((bs8_0a + 8192) ^ 16),
                                   main.sB[st_b_nxt][b_h][b_r0 + 128]);
        }
      }
    }

    if (kt + 2 < num_k_tiles) load_b(kt + 2, bp0, bp1, sw0, sw1);
    int4::detail::cp_async_wait<1>();
    __syncthreads();

    const std::uint8_t* sA_n = main.A[st_a_nxt];
    const std::uint8_t* sB_n = main.B_e4m3[st_b_nxt];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        const auto sfa1 = static_cast<std::uint8_t>(sfa_pair[m] >> 8);
        mma_mxfp8_m16n8k32(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa1, sfb[ni2][0]);
        mma_mxfp8_m16n8k32(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa1, sfb[ni2][1]);
        if (ni2 == 3 && kt + 1 < num_k_tiles) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
          sfa_pair[m] = main.sA[st_a_nxt][wm * 64 + m * 16 + sfa_lane];
        }
      }
      if (kt + 1 < num_k_tiles) {
        const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_n + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
        sfb[ni2][0] = main.sB[st_b_nxt][0][b_base + sfb_lane];
        sfb[ni2][1] = main.sB[st_b_nxt][0][b_base + 8 + sfb_lane];
      }
    }
    st_a = st_a_nxt;
  }
  int4::detail::cp_async_wait<0>();
  __syncthreads();
}

template <EpilogueKind Epilogue, bool HasBias>
__global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_kernel(GemmArgs a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 127) / 128) : ((a.N + k_bn - 1) / k_bn);
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  int tile_m = 0, tile_n = 0;
  w4a8::detail::map_cta(blockIdx.x, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

  const int bm = tile_m * k_bm;
  const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;

  const int ab_r0 = tid >> 2;
  const int ab_c = tid & 3;
  const int ab_sm0 = int4::detail::swizzle64_offset(ab_r0, ab_c);
  const bool a_v0 = (bm + ab_r0) < a.M;
  const bool a_v1 = (bm + ab_r0 + 64) < a.M;
  const int a_gr0 = min(bm + ab_r0, a.M - 1);
  const int a_gr1 = min(bm + ab_r0 + 64, a.M - 1);

  int b_gr[4];
  std::uint32_t b_vmask = 0u;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int r = ab_r0 + q * 64;
    if (w4a8::detail::valid_n_row<k_dual>(bn, a.N, n_half, r)) b_vmask |= (1u << q);
    b_gr[q] = min(w4a8::detail::map_n_row<k_dual>(bn, n_half, r), a.N - 1);
  }

  const bool is_sf_a = tid < 64;
  const bool is_sf_b = (tid >= 64) && (tid < 192);
  const int sa_sub = tid >> 5;
  const int sa_r = (tid & 31) * 4;
  const bool sa_row_v = (bm + sa_r) < a.M;
  const int sa_gr = sa_row_v ? (bm + sa_r) : 0;

  const int t_sb = tid - 64;
  const int sb_sub = t_sb >> 6;
  const int sb_r = (t_sb & 63) * 4;
  const bool sb_row_v = is_sf_b && w4a8::detail::valid_n_row<k_dual>(bn, a.N, n_half, sb_r);
  const int sb_gr = sb_row_v ? w4a8::detail::map_n_row<k_dual>(bn, n_half, sb_r) : 0;

  auto issue_tile = [&](int kt, int st) {
    const int k64_0 = kt * 2;
    const bool has_k64_1 = (k64_0 + 1) < num_k64;
    const bool c_valid = (ab_c < 2) || has_k64_1;
    const int k_off = c_valid ? (kt * k_bk_bytes + ab_c * 16) : 0;

    w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0, a.q_x + w4a8::detail::wide_off(a_gr0, k_bytes, k_off),
                              a_v0 && c_valid);
    w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0 + 4096, a.q_x + w4a8::detail::wide_off(a_gr1, k_bytes, k_off),
                              a_v1 && c_valid);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + q * 4096,
                                a.q_w + w4a8::detail::wide_off(b_gr[q], k_bytes, k_off),
                                ((b_vmask & (1u << q)) != 0u) && c_valid);
    }
    if (is_sf_a) {
      const bool pred = sa_row_v && (sa_sub == 0 || has_k64_1);
      const int k64 = pred ? (k64_0 + sa_sub) : 0;
      w4a8::detail::cp_async_l2(&sm.main.sA[st][sa_sub][sa_r],
                                a.s_x_u32 + w4a8::detail::wide_off(k64, a.s_x_stride, pred ? sa_gr : 0), pred);
    } else if (is_sf_b) {
      const bool pred = sb_row_v && (sb_sub == 0 || has_k64_1);
      const int k64 = pred ? (k64_0 + sb_sub) : 0;
      w4a8::detail::cp_async_l2(&sm.main.sB[st][sb_sub][sb_r],
                                a.s_w_u32 + w4a8::detail::wide_off(k64, a.s_w_stride, pred ? sb_gr : 0), pred);
    }
    int4::detail::cp_async_commit();
  };

  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  issue_tile(0, 0);
  if (num_k_tiles > 1) issue_tile(1, 1);
  else int4::detail::cp_async_commit();
  int4::detail::cp_async_wait<1>();
  __syncthreads();

  // swizzle64_offset XOR bit 5 (32 B) switches between k_sub=0 [0..31] and k_sub=1 [32..63].
  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      w4a8::detail::warp_n_base<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  int st = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_nxt = (st == 2) ? 0 : (st + 1);
    const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
    if (kt + 2 < num_k_tiles) issue_tile(kt + 2, st_iss);
    else int4::detail::cp_async_commit();

    const std::uint8_t* sA_ptr = sm.main.A[st];
    const std::uint8_t* sB_ptr = sm.main.B[st];

    std::uint32_t fa[4][4];
    std::uint32_t sfa[4];
    std::uint32_t fb[2][4];
    std::uint32_t sfb[2][2];

    {
      const int b_base0 = w4a8::detail::warp_n_base<k_dual>(wn, 0);
      int4::detail::ldmatrix_x4(fb[0][0], fb[0][1], fb[0][2], fb[0][3], sB_ptr + b_off0);
      sfb[0][0] = sm.main.sB[st][0][b_base0 + sfb_lane];
      sfb[0][1] = sm.main.sB[st][0][b_base0 + 8 + sfb_lane];
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sA_ptr + a_off0 + mi * 1024);
      sfa[mi] = sm.main.sA[st][0][wm * 64 + mi * 16 + sfa_lane];
    }

#pragma unroll
    for (int k_sub = 0; k_sub < 2; ++k_sub) {
      const int k_xor = k_sub * 32;
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int cur = ni2 & 1;
        const int nxt = cur ^ 1;
        if (ni2 < 3) {
          const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, (ni2 + 1) * 2);
          int4::detail::ldmatrix_x4(fb[nxt][0], fb[nxt][1], fb[nxt][2], fb[nxt][3],
                                    sB_ptr + (b_off0 ^ k_xor) + w4a8::detail::b_ni2_delta<k_dual>(ni2 + 1));
          sfb[nxt][0] = sm.main.sB[st][k_sub][b_base + sfb_lane];
          sfb[nxt][1] = sm.main.sB[st][k_sub][b_base + 8 + sfb_lane];
        } else if (k_sub == 0) {
          const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, 0);
          int4::detail::ldmatrix_x4(fb[nxt][0], fb[nxt][1], fb[nxt][2], fb[nxt][3], sB_ptr + (b_off0 ^ 32));
          sfb[nxt][0] = sm.main.sB[st][1][b_base + sfb_lane];
          sfb[nxt][1] = sm.main.sB[st][1][b_base + 8 + sfb_lane];
        }
        const int n0 = ni2 * 2;
        const int n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m = (ni2 & 1) ? (3 - mi) : mi;
          mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[cur][0], fb[cur][1], sfa[m], sfb[cur][0]);
          mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[cur][2], fb[cur][3], sfa[m], sfb[cur][1]);
          if (k_sub == 0 && ni2 == 3) {
            int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_ptr + (a_off0 ^ 32) + m * 1024);
            sfa[m] = sm.main.sA[st][1][wm * 64 + m * 16 + sfa_lane];
          }
        }
      }
    }

    int4::detail::cp_async_wait<1>();
    __syncthreads();
    st = st_nxt;
  }
  int4::detail::cp_async_wait<0>();
  __syncthreads();

  const float w_s2 = *a.w_scale_2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int gr0 = bm + wm * 64 + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    const float sc0 = (gr0 < a.M ? a.x_scale_2[gr0] : 0.0f) * w_s2;
    const float sc1 = (gr1 < a.M ? a.x_scale_2[gr1] : 0.0f) * w_s2;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] *= sc0;
      acc[mi][ni][1] *= sc0;
      acc[mi][ni][2] *= sc1;
      acc[mi][ni][3] *= sc1;
    }
  }
  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    w4a8::detail::add_svd_r32<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);

  store_epilogue<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
}

template <EpilogueKind Epilogue, bool HasBias>
__global__ void __launch_bounds__(k_threads, 1) nvfp4a8_gemm_kernel(GemmA8Args a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemA8Union& sm = *reinterpret_cast<SmemA8Union*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 127) / 128) : ((a.N + k_bn - 1) / k_bn);
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  int tile_m = 0, tile_n = 0;
  w4a8::detail::map_cta(blockIdx.x, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

  const int bm = tile_m * k_bm;
  const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int gid = lane >> 2, t4 = lane & 3;

  float acc[4][8][4];
  run_a8_mainloop<k_dual>(sm.main, a.q_x, a.s_x_u16, a.q_w, a.s_w_u32, a.M, a.N, a.K, a.s_x_stride, a.s_w_stride, bm,
                          bn, acc);

  const float w_s2 = *a.w_scale_2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= w_s2;

  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    w4a8::detail::add_svd_r32<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);

  store_epilogue<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
}

// __noinline__ isolates epilogue register lifetime from the MXFP8 MMA mainloop (0 spills).
template <bool kHadamard16>
__device__ __noinline__ void epilogue_mxfp8_and_lora_down(std::uint8_t* smem_raw, const __nv_bfloat16* fc2_smooth,
                                                          const __nv_bfloat16* fc2_lora_down, std::uint8_t* fc2_codes,
                                                          std::uint16_t* fc2_s_x, float* fc2_lora_t_f32, int M,
                                                          int N_half, int fc2_s_stride, int bm, int bn, int tile_n) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  auto* sX = reinterpret_cast<const __nv_bfloat16*>(smem_raw);
  auto* sL = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
  const bool has_lora = (fc2_lora_down != nullptr && fc2_lora_t_f32 != nullptr);

  if (has_lora) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * k_threads;
      const int r = idx >> 4;
      const int c = (idx & 15) << 3;
      int4::detail::cp_async_cg_16(&sL[int4::detail::swz_bf16_128(r, c)],
                                   fc2_lora_down + std::size_t(r) * N_half + bn + c, true);
    }
    int4::detail::cp_async_commit();
  }

  const int r_in = tid >> 2;
  const int b32 = tid & 3;
  const int col0 = b32 * 32;
  const int k64 = (bn >> 6) + (b32 >> 1);

#pragma unroll 1
  for (int it = 0; it < 2; ++it) {
    const int r = r_in + it * 64;
    const int g_row = bm + r;
    float v0[16], v1[16];
    {
      float t0[8], t1[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(sX + int4::detail::swz_bf16_128(r, col0 + 0)), t0);
      unpack_bf16(*reinterpret_cast<const uint4*>(sX + int4::detail::swz_bf16_128(r, col0 + 8)), t1);
      if (fc2_smooth) {
        float s0[8], s1[8];
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(fc2_smooth + bn + col0 + 0)), s0);
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(fc2_smooth + bn + col0 + 8)), s1);
#pragma unroll
        for (int j = 0; j < 8; ++j) { t0[j] /= s0[j]; t1[j] /= s1[j]; }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) { v0[j] = t0[j]; v0[j + 8] = t1[j]; }
    }
    {
      float t0[8], t1[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(sX + int4::detail::swz_bf16_128(r, col0 + 16)), t0);
      unpack_bf16(*reinterpret_cast<const uint4*>(sX + int4::detail::swz_bf16_128(r, col0 + 24)), t1);
      if (fc2_smooth) {
        float s0[8], s1[8];
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(fc2_smooth + bn + col0 + 16)), s0);
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(fc2_smooth + bn + col0 + 24)), s1);
#pragma unroll
        for (int j = 0; j < 8; ++j) { t0[j] /= s0[j]; t1[j] /= s1[j]; }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) { v1[j] = t0[j]; v1[j + 8] = t1[j]; }
    }
    if constexpr (kHadamard16) {
      hadamard16(v0);
      hadamard16(v1);
    }

    float blk_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) blk_max = fmaxf(blk_max, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
    std::uint8_t sf = 127u;
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = make_uint4(0u, 0u, 0u, 0u);
    if (blk_max > 0.0f) {
      sf = encode_ue8m0_ceil(fmaxf(blk_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
      const float inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
      u0 = pack_e4m3_16(v0, inv);
      u1 = pack_e4m3_16(v1, inv);
    }
    const auto sf1 = static_cast<std::uint8_t>(__shfl_down_sync(0xffffffffu, static_cast<unsigned>(sf), 1));
    if (g_row < M) {
      std::uint8_t* dst = fc2_codes + std::size_t(g_row) * N_half + bn + col0;
      *reinterpret_cast<uint4*>(dst) = u0;
      *reinterpret_cast<uint4*>(dst + 16) = u1;
      if ((b32 & 1) == 0) {
        fc2_s_x[std::size_t(k64) * fc2_s_stride + g_row] =
            static_cast<std::uint16_t>(sf) | (static_cast<std::uint16_t>(sf1) << 8);
        if (g_row == M - 1) {
          for (int p = M; p < fc2_s_stride; ++p) fc2_s_x[std::size_t(k64) * fc2_s_stride + p] = 0x7F7Fu;
        }
      }
    }
  }

  if (!has_lora) return;
  int4::detail::cp_async_wait<0>();
  __syncthreads();

  constexpr int k_r32 = k_default_rank;
  const int lwm = warp >> 1, lwn = warp & 1, gid = lane >> 2, t4 = lane & 3;
  const int b_r = lwn * 16 + (lane & 7) + ((lane & 16) >> 1);
  const int b_c = ((lane >> 3) & 1) << 3;
  float lacc[2][2][4] = {{{0.0f}}};
#pragma unroll 1
  for (int ks = 0; ks < 8; ++ks) {
    std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ar = lwm * 32 + mi * 16 + (lane & 15);
      const int ac = ks * 16 + ((lane >> 4) << 3);
      int4::detail::ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sX[int4::detail::swz_bf16_128(ar, ac)]);
    }
    std::uint32_t b00, b10, b01, b11;
    int4::detail::ldmatrix_x4(b00, b10, b01, b11, &sL[int4::detail::swz_bf16_128(b_r, ks * 16 + b_c)]);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int4::detail::mma_bf16_m16n8k16(lacc[mi][0][0], lacc[mi][0][1], lacc[mi][0][2], lacc[mi][0][3], a0[mi], a1[mi],
                                      a2[mi], a3[mi], b00, b10);
      int4::detail::mma_bf16_m16n8k16(lacc[mi][1][0], lacc[mi][1][1], lacc[mi][1][2], lacc[mi][1][3], a0[mi], a1[mi],
                                      a2[mi], a3[mi], b01, b11);
    }
  }
  float* part_base = fc2_lora_t_f32 + std::size_t(tile_n) * std::size_t(M) * k_r32;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + lwm * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = lwn * 16 + ni * 8 + t4 * 2;
      if (r0 < M)
        *reinterpret_cast<float2*>(part_base + std::size_t(r0) * k_r32 + c0) =
            make_float2(lacc[mi][ni][0], lacc[mi][ni][1]);
      if (r1 < M)
        *reinterpret_cast<float2*>(part_base + std::size_t(r1) * k_r32 + c0) =
            make_float2(lacc[mi][ni][2], lacc[mi][ni][3]);
    }
  }
}

template <bool kFc2Hadamard16>
__global__ void __launch_bounds__(k_threads, 1) nvfp4a8_swiglu_quant_kernel(SwiGLUQuantA8Args a) {
  extern __shared__ std::uint8_t smem_raw[];
  SmemA8Union& sm = *reinterpret_cast<SmemA8Union*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = n_half >> 7;
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  int tile_m = 0, tile_n = 0;
  w4a8::detail::map_cta(blockIdx.x, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

  const int bm = tile_m * k_bm;
  const int bn = tile_n * 128;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int gid = lane >> 2, t4 = lane & 3;

  float acc[4][8][4];
  run_a8_mainloop<true>(sm.main, a.q_x, a.s_x_u16, a.q_w, a.s_w_u32, a.M, a.N, a.K, a.s_x_stride, a.s_w_stride, bm, bn,
                        acc);

  const float w_s2 = *a.w_scale_2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= w_s2;

  if (a.fc1_rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    w4a8::detail::add_svd_r32<true>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);

  auto* sX = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = wm * 64 + mi * 16 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
      const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
      const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
      const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
      const int col = wn * 32 + ni * 8 + t4 * 2;
      const int c_blk = col >> 3, c_in = col & 7;
      *reinterpret_cast<__nv_bfloat162*>(sX + r0 * 128 + ((c_blk ^ (r0 & 7)) << 3) + c_in) =
          __floats2bfloat162_rn(o0, o1);
      *reinterpret_cast<__nv_bfloat162*>(sX + r1 * 128 + ((c_blk ^ (r1 & 7)) << 3) + c_in) =
          __floats2bfloat162_rn(o2, o3);
    }
  }
  __syncthreads();

  epilogue_mxfp8_and_lora_down<kFc2Hadamard16>(smem_raw, a.fc2_smooth, a.fc2_lora_down, a.fc2_codes, a.fc2_s_x,
                                               a.fc2_lora_t_f32, a.M, n_half, a.fc2_s_stride, bm, bn, tile_n);
}

template <EpilogueKind Epilogue, bool HasBias>
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, int s_x_stride, cudaStream_t stream,
                  Path path) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int m_tiles = (x.rows + k_bm - 1) / k_bm;
  const int n_tiles =
      (Epilogue == EpilogueKind::dual_swiglu) ? (((w.rows / 2) + 127) / 128) : ((w.rows + k_bn - 1) / k_bn);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  if (path == Path::w4a8) {
    h3::attn::ptx::configure_smem<nvfp4a8_gemm_kernel<Epilogue, HasBias>, true>(int(k_smem_a8_bytes));
    GemmA8Args args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint16_t*>(x.block_scale),
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, x.rows, w.rows, w.cols, s_x_stride, scale_row_stride(w.rows), w.rank,
        int4::detail::use_n_serpentine_swizzle(dev),
    };
    nvfp4a8_gemm_kernel<Epilogue, HasBias><<<grid, k_threads, k_smem_a8_bytes, stream>>>(args);
  } else {
    h3::attn::ptx::configure_smem<nvfp4_gemm_kernel<Epilogue, HasBias>, true>(int(k_smem_bytes));
    GemmArgs args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint32_t*>(x.block_scale), x.scale,
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, x.rows, w.rows, w.cols, s_x_stride, scale_row_stride(w.rows), w.rank,
        int4::detail::use_n_serpentine_swizzle(dev),
    };
    nvfp4_gemm_kernel<Epilogue, HasBias><<<grid, k_threads, k_smem_bytes, stream>>>(args);
  }
  CUDA_CHECK(cudaGetLastError());
}

void validate_rank_pair(const Coded& x, const Weight& w, const char* fn) {
  if (w.rank == 0) return;
  if (w.rank != k_default_rank)
    throw std::invalid_argument(std::string(fn) + ": unsupported rank " + std::to_string(w.rank) + " (expected 0 or 32)");
  if (x.rank != w.rank || !x.lora_t || !w.lora_up || !is_aligned_16(x.lora_t) || !is_aligned_16(w.lora_up))
    throw std::invalid_argument(std::string(fn) + ": rank-32 weight requires matching 16-byte-aligned x.lora_t and w.lora_up");
}

}

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path) {
  if (x.rows < 0 || w.rows < 0 || w.cols <= 0)
    throw std::invalid_argument("nvfp4 gemm: invalid dimensions");
  if (x.cols != w.cols)
    throw std::runtime_error("nvfp4 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.hadamard != w.hadamard)
    throw std::invalid_argument("nvfp4 gemm: activation hadamard (" + std::to_string(x.hadamard) +
                                ") disagrees with weight hadamard (" + std::to_string(w.hadamard) + ")");
  if (epilogue == EpilogueKind::dual_swiglu && w.bias)
    throw std::invalid_argument("nvfp4 gemm: DualSwiGLU does not support bias");
  if (x.rows == 0 || w.rows == 0) return;
  if (w.cols % k_mma_k != 0)
    throw std::runtime_error("nvfp4 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by 64");
  if (w.rows % 8 != 0)
    throw std::runtime_error("nvfp4 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by 8");
  const bool is_a8 = (path == Path::w4a8);
  if (!x.codes || !x.block_scale || (!is_a8 && !x.scale) || !w.codes || !w.block_scale || !w.scale)
    throw std::invalid_argument("nvfp4 gemm: null operand or scale pointer");
  if (is_a8 && x.group_size != k_mxfp8_block)
    throw std::invalid_argument("nvfp4a8 gemm: expected MXFP8 coded activations (group_size=32)");
  if (!is_a8 && x.group_size != 0 && x.group_size != k_block_elems)
    throw std::invalid_argument("nvfp4 gemm: expected NVFP4 coded activations (group_size=16)");
  if (!is_aligned_16(x.codes) || !is_aligned_16(w.codes) || !is_aligned_16(x.block_scale) ||
      !is_aligned_16(w.block_scale))
    throw std::invalid_argument("nvfp4 gemm: operand codes and block_scale must be 16-byte aligned");
  validate_rank_pair(x, w, "nvfp4 gemm");
  const int stride_align = is_a8 ? 8 : 4;
  const int s_x_stride = (x.scale_stride > 0) ? x.scale_stride : (is_a8 ? mxfp8_scale_stride(x.rows) : scale_row_stride(x.rows));
  if (s_x_stride < x.rows || (s_x_stride % stride_align) != 0)
    throw std::invalid_argument("nvfp4 gemm: invalid activation scale_stride");
  if (epilogue == EpilogueKind::gate) {
    if (!gate.h || !gate.table || !gate.ranges || gate.count < 0 || gate.begin < 0 || (gate.stride % 8) != 0)
      throw std::invalid_argument("nvfp4 gemm: invalid gate epilogue arguments");
    if (!is_aligned_16(gate.h) || !is_aligned_16(gate.table))
      throw std::invalid_argument("nvfp4 gemm: gate h and table must be 16-byte aligned");
    if (w.bias) launch_typed<EpilogueKind::gate, true>(x, w, y, gate, s_x_stride, stream, path);
    else launch_typed<EpilogueKind::gate, false>(x, w, y, gate, s_x_stride, stream, path);
  } else {
    if (!y) throw std::invalid_argument("nvfp4 gemm: null output pointer");
    if (!is_aligned_16(y)) throw std::invalid_argument("nvfp4 gemm: output y must be 16-byte aligned");
    if (epilogue == EpilogueKind::dual_swiglu) {
      if ((w.rows % 16) != 0)
        throw std::runtime_error("nvfp4 gemm: DualSwiGLU rows (" + std::to_string(w.rows) + ") must be divisible by 16");
      launch_typed<EpilogueKind::dual_swiglu, false>(x, w, y, gate, s_x_stride, stream, path);
    } else {
      if (w.bias) launch_typed<EpilogueKind::plain, true>(x, w, y, gate, s_x_stride, stream, path);
      else launch_typed<EpilogueKind::plain, false>(x, w, y, gate, s_x_stride, stream, path);
    }
  }
}

void launch_swiglu_quantize_a8_120a(const Coded& x, const Weight& fc1, const Weight& fc2, std::uint8_t* fc2_codes,
                                    std::uint16_t* fc2_s_x, int fc2_s_stride, float* fc2_lora_t_f32,
                                    __nv_bfloat16* fc2_lora_t, cudaStream_t stream) {
  if (x.rows < 0 || fc1.rows <= 0 || fc1.cols <= 0 || fc2.cols <= 0)
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: invalid dimensions");
  if (x.cols != fc1.cols || fc1.rows != 2 * fc2.cols || (fc1.cols % k_mma_k) != 0 || (fc2.cols % 128) != 0)
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: requires fc1.rows == 2*fc2.cols, K%64==0, fc2.cols%128==0");
  if (fc1.bias != nullptr)
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: fc1 bias is not supported");
  if (x.group_size != k_mxfp8_block || x.hadamard != fc1.hadamard ||
      (fc2.hadamard != 0 && fc2.hadamard != k_block_elems))
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: invalid MXFP8 input or hadamard flag");
  validate_rank_pair(x, fc1, "nvfp4a8 multiply_swiglu_quantize_a8");
  if (fc2.rank != 0 && fc2.rank != k_default_rank)
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: unsupported fc2 rank " + std::to_string(fc2.rank));
  if (x.rows == 0) return;

  if (!x.codes || !x.block_scale || !fc1.codes || !fc1.block_scale || !fc1.scale || !fc2_codes || !fc2_s_x ||
      !is_aligned_16(x.codes) || !is_aligned_16(x.block_scale) || !is_aligned_16(fc1.codes) ||
      !is_aligned_16(fc1.block_scale) || !is_aligned_16(fc2_codes) || !is_aligned_16(fc2_s_x) ||
      (fc2.smooth_scale && !is_aligned_16(fc2.smooth_scale)))
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: null or misaligned pointer");

  const bool has_fc2_lora = (fc2.rank == k_default_rank && fc2.lora_down != nullptr);
  if (fc2.rank == k_default_rank && (!fc2.lora_down || !fc2_lora_t_f32 || !fc2_lora_t ||
                                     !is_aligned_16(fc2.lora_down) || !is_aligned_16(fc2_lora_t)))
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: rank-32 fc2 requires aligned lora_down, scratch_f32, and lora_t");

  const int s_x_stride = (x.scale_stride > 0) ? x.scale_stride : mxfp8_scale_stride(x.rows);
  if (s_x_stride < x.rows || (s_x_stride % 8) != 0 || fc2_s_stride < x.rows || (fc2_s_stride % 8) != 0)
    throw std::invalid_argument("nvfp4a8 multiply_swiglu_quantize_a8: invalid scale stride");

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int m_tiles = (x.rows + k_bm - 1) / k_bm;
  const int n_tiles = fc2.cols / 128;
  SwiGLUQuantA8Args args{
      static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint16_t*>(x.block_scale), x.lora_t,
      static_cast<const std::uint8_t*>(fc1.codes), reinterpret_cast<const std::uint32_t*>(fc1.block_scale), fc1.scale,
      fc1.lora_up, fc2.smooth_scale, has_fc2_lora ? fc2.lora_down : nullptr, fc2_codes, fc2_s_x,
      has_fc2_lora ? fc2_lora_t_f32 : nullptr, x.rows, fc1.rows, fc1.cols, s_x_stride, scale_row_stride(fc1.rows),
      fc2_s_stride, fc1.rank, int4::detail::use_n_serpentine_swizzle(dev),
  };
  if (fc2.hadamard == k_block_elems) {
    h3::attn::ptx::configure_smem<nvfp4a8_swiglu_quant_kernel<true>, true>(int(k_smem_a8_bytes));
    nvfp4a8_swiglu_quant_kernel<true><<<m_tiles * n_tiles, k_threads, k_smem_a8_bytes, stream>>>(args);
  } else {
    h3::attn::ptx::configure_smem<nvfp4a8_swiglu_quant_kernel<false>, true>(int(k_smem_a8_bytes));
    nvfp4a8_swiglu_quant_kernel<false><<<m_tiles * n_tiles, k_threads, k_smem_a8_bytes, stream>>>(args);
  }
  CUDA_CHECK(cudaGetLastError());
  if (has_fc2_lora) int4::detail::launch_reduce_lora_t_r32(fc2_lora_t_f32, fc2_lora_t, x.rows, n_tiles, stream);
}

}

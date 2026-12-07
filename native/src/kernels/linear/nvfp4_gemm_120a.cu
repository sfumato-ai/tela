#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/find_mod.cuh"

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
constexpr int k_max_branches = 4;

constexpr int k_a8_bn = 128;
constexpr int k_a8_b_stride = 48;

struct SmemMain {
  alignas(128) std::uint8_t A[k_stages][k_bm * k_bk_bytes];
  alignas(128) std::uint8_t B[k_stages][k_bn * k_bk_bytes];
  alignas(128) std::uint32_t sA[k_stages][2][k_bm];
  alignas(128) std::uint32_t sB[k_stages][2][k_bn];
};

struct SmemA8Main {
  alignas(128) std::uint8_t A[k_stages][k_bm * 64];
  alignas(128) std::uint8_t B_raw[k_stages][k_a8_bn * k_a8_b_stride];
  alignas(128) std::uint16_t sA[k_stages][k_bm];
  alignas(128) std::uint32_t sB_raw[k_stages][k_a8_bn];
};

struct SmemEpilogue {
  alignas(128) __nv_bfloat16 buf[k_bm * 136];
};

struct SmemA8Epilogue {
  alignas(128) __nv_bfloat16 buf[k_bm * 72];
};

union SmemUnion {
  SmemMain main;
  SmemEpilogue epi;
};

union SmemA8Union {
  SmemA8Main main;
  SmemA8Epilogue epi;
};

constexpr std::size_t k_smem_bytes = sizeof(SmemUnion);
constexpr std::size_t k_smem_a8_bytes = sizeof(SmemA8Union);
static_assert(k_smem_bytes == 82944 && k_smem_bytes >= 24576 && k_smem_bytes <= 101376);
static_assert(k_smem_a8_bytes == 45312 && k_smem_a8_bytes * 2 <= 101376);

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
  SwiGLUBranch branches[k_max_branches];
  int branch_count;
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
  SwiGLUBranch branches[k_max_branches];
  int branch_count;
  int M, N, K, s_x_stride, s_w_stride, rank;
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

__device__ __forceinline__ std::uint32_t e2m1x4_to_e4m3x4(std::uint16_t raw2, std::uint32_t hsc_u32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h01, h23;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "mov.b16 {b0, b1}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "}\n"
      : "=r"(h01), "=r"(h23)
      : "h"(raw2));
  const __half2 hsc = *reinterpret_cast<const __half2*>(&hsc_u32);
  const __half2 m01 = __hmul2(*reinterpret_cast<const __half2*>(&h01), hsc);
  const __half2 m23 = __hmul2(*reinterpret_cast<const __half2*>(&h23), hsc);
  std::uint16_t e01, e23;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e01) : "r"(*reinterpret_cast<const std::uint32_t*>(&m01)));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e23) : "r"(*reinterpret_cast<const std::uint32_t*>(&m23)));
  return std::uint32_t(e01) | (std::uint32_t(e23) << 16);
#else
  (void)raw2; (void)hsc_u32;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ void unpack_b_reg_k32(const std::uint8_t* sB_raw, const std::uint32_t* sS_raw, int row,
                                                 int k_sub, int k_grp4, std::uint32_t& b0, std::uint32_t& b1,
                                                 std::uint8_t& sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t sf_u32 = sS_raw[row];
  const std::uint16_t sf_pair = static_cast<std::uint16_t>(k_sub == 0 ? (sf_u32 & 0xFFFFu) : (sf_u32 >> 16));
  std::uint32_t sf_h2_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sf_h2_u32) : "h"(sf_pair));
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sf_h2_u32));
  const float fmax = fmaxf(f01.x, f01.y);
  if (!(fmax > 0.0f)) {
    b0 = 0u; b1 = 0u; sfb = 127u;
    return;
  }
  const std::uint8_t e_sh = encode_ue8m0_ceil(fmaxf(fmax * (k_e2m1_max / k_ue4m3_max), bits_to_float(0x00400000u)));
  const float inv_sh = decode_ue8m0(static_cast<std::uint8_t>(254u - e_sh));
  sfb = e_sh;
  const __half2 hsc0 = __float2half2_rn(f01.x * inv_sh);
  const __half2 hsc1 = __float2half2_rn(f01.y * inv_sh);
  const std::uint8_t* rp = sB_raw + row * k_a8_b_stride + k_sub * 16 + k_grp4 * 2;
  const std::uint16_t raw0 = *reinterpret_cast<const std::uint16_t*>(rp);
  const std::uint16_t raw1 = *reinterpret_cast<const std::uint16_t*>(rp + 8);
  b0 = e2m1x4_to_e4m3x4(raw0, *reinterpret_cast<const std::uint32_t*>(&hsc0));
  b1 = e2m1x4_to_e4m3x4(raw1, *reinterpret_cast<const std::uint32_t*>(&hsc1));
#else
  (void)sB_raw; (void)sS_raw; (void)row; (void)k_sub; (void)k_grp4;
  b0 = 0u; b1 = 0u; sfb = 127u;
  __trap();
#endif
}

template <bool k_dual>
__device__ __forceinline__ int map_n_row_128(int bn, int n_half, int r) {
  if constexpr (k_dual) return (r < 64) ? (bn + r) : (n_half + bn + (r - 64));
  else return bn + r;
}

template <bool k_dual>
__device__ __forceinline__ bool valid_n_row_128(int bn, int N, int n_half, int r) {
  if constexpr (k_dual) return (r < 64) ? (bn + r < n_half) : (bn + (r - 64) < n_half);
  else return (bn + r) < N;
}

template <bool k_dual>
__device__ __forceinline__ int warp_n_base_128(int wn, int ni) {
  if constexpr (k_dual) return (ni < 4) ? (wn * 32 + ni * 8) : (64 + wn * 32 + (ni - 4) * 8);
  else return wn * 64 + ni * 8;
}

template <bool k_dual>
__device__ __forceinline__ void run_a8_mainloop_128(SmemA8Main& main, const std::uint8_t* q_x,
                                                    const std::uint16_t* s_x_u16, const std::uint8_t* q_w,
                                                    const std::uint32_t* s_w_u32, int M, int N, int K, int s_x_stride,
                                                    int s_w_stride, int bm, int bn, float (&acc)[2][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int n_half = N >> 1, k_bytes = K >> 1, num_k_tiles = K >> 6;

  const std::uint32_t vmask = ((bm + (tid >> 2) < M) ? 1u : 0u) | ((bm + (tid >> 2) + 64 < M) ? 2u : 0u) |
                              (valid_n_row_128<k_dual>(bn, N, n_half, tid >> 1) ? 4u : 0u);

  auto issue_tile = [&](int kt, int st) {
    const int a_r0 = tid >> 2, a_c = tid & 3;
    const int a_sm0 = int4::detail::swizzle64_offset(a_r0, a_c);
    const int k_col = kt * 64 + a_c * 16;
    const int ar0 = min(bm + a_r0, M - 1), ar1 = min(bm + a_r0 + 64, M - 1);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0, q_x + w4a8::detail::wide_off(ar0, K, k_col), (vmask & 1u) != 0);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 4096, q_x + w4a8::detail::wide_off(ar1, K, k_col),
                              (vmask & 2u) != 0);

    const int b_r = tid >> 1, b_c = tid & 1;
    const int br = min(map_n_row_128<k_dual>(bn, n_half, b_r), N - 1);
    w4a8::detail::cp_async_l2(main.B_raw[st] + b_r * k_a8_b_stride + b_c * 16,
                              q_w + w4a8::detail::wide_off(br, k_bytes, kt * 32 + b_c * 16), (vmask & 4u) != 0);

    if (tid < 16) {
      const int r = tid * 8;
      const bool pred = (bm + r) < M;
      w4a8::detail::cp_async_l2(&main.sA[st][r],
                                s_x_u16 + w4a8::detail::wide_off(kt, s_x_stride, pred ? (bm + r) : 0), pred);
    } else if (tid < 48) {
      const int r = (tid - 16) * 4;
      const bool pred = valid_n_row_128<k_dual>(bn, N, n_half, r);
      const int gr = pred ? map_n_row_128<k_dual>(bn, n_half, r) : 0;
      w4a8::detail::cp_async_l2(&main.sB_raw[st][r], s_w_u32 + w4a8::detail::wide_off(kt, s_w_stride, gr), pred);
    }
    int4::detail::cp_async_commit();
  };

#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  issue_tile(0, 0);
  if (num_k_tiles > 1) issue_tile(1, 1);
  else int4::detail::cp_async_commit();
  int4::detail::cp_async_wait<1>();
  __syncthreads();

  const int a_off0 = int4::detail::swizzle64_offset(wm * 32 + (lane & 15), lane >> 4);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);
  const int k_grp4 = lane & 3;

  int st = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_nxt = (st == 2) ? 0 : (st + 1);
    const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
    if (kt + 2 < num_k_tiles) issue_tile(kt + 2, st_iss);
    else int4::detail::cp_async_commit();

    const std::uint8_t* sA = main.A[st];
    const std::uint8_t* sB = main.B_raw[st];
    const std::uint32_t* sS = main.sB_raw[st];
    const std::uint16_t sfa0_pair = main.sA[st][wm * 32 + sfa_lane];
    const std::uint16_t sfa1_pair = main.sA[st][wm * 32 + 16 + sfa_lane];

#pragma unroll
    for (int k_sub = 0; k_sub < 2; ++k_sub) {
      std::uint32_t fa[2][4];
      const int a_off = k_sub == 0 ? a_off0 : (a_off0 ^ 32);
      int4::detail::ldmatrix_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], sA + a_off);
      int4::detail::ldmatrix_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], sA + a_off + 1024);
      const auto sfa0 = static_cast<std::uint8_t>(k_sub == 0 ? (sfa0_pair & 0xFFu) : (sfa0_pair >> 8));
      const auto sfa1 = static_cast<std::uint8_t>(k_sub == 0 ? (sfa1_pair & 0xFFu) : (sfa1_pair >> 8));
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int b_row = warp_n_base_128<k_dual>(wn, ni) + sfb_lane;
        std::uint32_t b0, b1;
        std::uint8_t sfb;
        unpack_b_reg_k32(sB, sS, b_row, k_sub, k_grp4, b0, b1, sfb);
        mma_mxfp8_m16n8k32(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3],
                           fa[0][0], fa[0][1], fa[0][2], fa[0][3], b0, b1, sfa0, sfb);
        mma_mxfp8_m16n8k32(acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3],
                           fa[1][0], fa[1][1], fa[1][2], fa[1][3], b0, b1, sfa1, sfb);
      }
    }
    int4::detail::cp_async_wait<1>();
    __syncthreads();
    st = st_nxt;
  }
  int4::detail::cp_async_wait<0>();
  __syncthreads();
}

template <bool k_dual>
__device__ __forceinline__ void add_lowrank_128(std::uint8_t* smem_raw, const __nv_bfloat16* mid,
                                                const __nv_bfloat16* up, int M, int N, int R, int bm, int bn,
                                                float (&acc)[2][8][4]) {
  using namespace int4::detail;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int n_half = N >> 1;
  constexpr int kStageBytes = 16384;
  if (R <= 0) return;

  auto issue_rk = [&](int rk, int st) {
    std::uint8_t* sT = smem_raw + st * kStageBytes;
    std::uint8_t* sL = sT + 8192;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * k_threads, row = idx >> 2, chunk = idx & 3;
      const int g_row = bm + row, col = rk + chunk * 8;
      const bool pred = (g_row < M) && (col < R);
      cp_async_cg_16(sT + swizzle64_offset(row, chunk),
                     mid + std::size_t(min(g_row, M - 1)) * R + (pred ? col : 0), pred);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * k_threads, row = idx >> 2, chunk = idx & 3;
      const int g_row = map_n_row_128<k_dual>(bn, n_half, row), col = rk + chunk * 8;
      const bool pred = valid_n_row_128<k_dual>(bn, N, n_half, row) && (col < R);
      cp_async_cg_16(sL + swizzle64_offset(row, chunk),
                     up + std::size_t(min(g_row, N - 1)) * R + (pred ? col : 0), pred);
    }
    cp_async_commit();
  };

  issue_rk(0, 0);
  int st = 0;
#pragma unroll 1
  for (int rk = 0; rk < R; rk += 32) {
    if (rk + 32 < R) {
      issue_rk(rk + 32, st ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const std::uint8_t* sT = smem_raw + st * kStageBytes;
    const std::uint8_t* sL = sT + 8192;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi],
                    sT + swizzle64_offset(wm * 32 + mi * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int b_base = warp_n_base_128<k_dual>(wn, ni2 * 2);
        const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t lb00, lb10, lb01, lb11;
        ldmatrix_x4(lb00, lb10, lb01, lb11, sL + swizzle64_offset(br, ks * 2 + ((lane >> 3) & 1)));
        const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], lb00, lb10);
          mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], lb01, lb11);
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }
}

template <EpilogueKind Epilogue, bool HasBias>
__device__ __forceinline__ void store_epilogue_128(__nv_bfloat16* sC, const float (&acc)[2][8][4],
                                                   const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                                   int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                                   int t4) {
  const int n_half = N >> 1;
  const int warp = tid >> 5, lane = tid & 31;
  if constexpr (Epilogue == EpilogueKind::dual_swiglu) {
    constexpr int kLD = 72;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = wn * 32 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + col) =
            __floats2bfloat162_rn(swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]),
                                  swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]));
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + col) =
            __floats2bfloat162_rn(swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]),
                                  swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]));
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * k_threads, r = idx >> 3, c = (idx & 7) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row < M && g_col < n_half) {
        const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
        l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * n_half + g_col), vo);
      }
    }
  } else {
    constexpr int kLD = k_a8_bn + 8;
    const int warp_n = bn + wn * 64;
    const int sub = lane >> 4, t16 = lane & 15;
    const unsigned hmask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((wm >> 1) == half_m) {
        const int row_base = (wm & 1) * 32;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
            if constexpr (HasBias) {
              const int c0 = warp_n + ni * 8 + t4 * 2;
              if (c0 + 1 < N) {
                const float2 b01 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(bias + c0)));
                v0 += b01.x; v1 += b01.y; v2 += b01.x; v3 += b01.y;
              }
            }
            const int c = wn * 64 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(v2, v3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = warp * 2 + sub + it * 16, c = t16 * 8;
        const int g_row = bm + half_m * 64 + r, g_col = bn + c;
        if constexpr (Epilogue == EpilogueKind::gate) {
          int mod = 0;
          if (t16 == 0 && g_row < M)
            mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + g_row);
          mod = __shfl_sync(hmask, mod, sub * 16);
          if (g_row < M && g_col < N) int4::detail::apply_gate_epilogue8(sC + r * kLD + c, gate, g_row, g_col, N, mod);
        } else {
          if (g_row < M && g_col < N) {
            const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
            l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * N + g_col), vo);
          }
        }
      }
      if (half_m == 0) __syncthreads();
    }
  }
}

template <EpilogueKind Epilogue, bool HasBias>
__device__ __forceinline__ void store_epilogue(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                               const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                               int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                               int t4) {
  w4a8::detail::store_epilogue_256<Epilogue == EpilogueKind::dual_swiglu, Epilogue == EpilogueKind::gate, HasBias>(
      sC, acc, bias, y, gate, M, N, bm, bn, tid, wm, wn, gid, t4);
}

template <bool IsDualSwiGLU, bool HasBranch, bool DoubleBuf = true>
__device__ __forceinline__ void add_branches(std::uint8_t* smem_raw, const SwiGLUBranch (&branches)[k_max_branches],
                                             int branch_count, int M, int N, int bm, int bn, float (&acc)[4][8][4]) {
  if constexpr (HasBranch)
    w4a8::detail::add_branches_bf16<IsDualSwiGLU, DoubleBuf>(smem_raw, branches, branch_count, M, N, bm, bn, acc);
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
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

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();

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

  if constexpr (!HasBranch) kernels::pdl_wait();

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

  std::uint32_t fa[4][4];
  std::uint32_t sfa[4];
  std::uint32_t fb[4][4];
  std::uint32_t sfb[4][2];

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sm.main.A[0] + a_off0 + mi * 1024);
    sfa[mi] = sm.main.sA[0][0][wm * 64 + mi * 16 + sfa_lane];
  }
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
    int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                              sm.main.B[0] + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
    sfb[ni2][0] = sm.main.sB[0][0][b_base + sfb_lane];
    sfb[ni2][1] = sm.main.sB[0][0][b_base + 8 + sfb_lane];
  }

  int st = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_nxt = (st == 2) ? 0 : (st + 1);
    const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
    if (kt + 2 < num_k_tiles) issue_tile(kt + 2, st_iss);
    else int4::detail::cp_async_commit();

    const std::uint8_t* sA_ptr = sm.main.A[st];
    const std::uint8_t* sB_ptr = sm.main.B[st];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 3) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_ptr + (a_off0 ^ 32) + m * 1024);
          sfa[m] = sm.main.sA[st][1][wm * 64 + m * 16 + sfa_lane];
        }
      }
      const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sB_ptr + (b_off0 ^ 32) + w4a8::detail::b_ni2_delta<k_dual>(ni2));
      sfb[ni2][0] = sm.main.sB[st][1][b_base + sfb_lane];
      sfb[ni2][1] = sm.main.sB[st][1][b_base + 8 + sfb_lane];
    }

    int4::detail::cp_async_wait<1>();
    __syncthreads();
    const std::uint8_t* sA_n = sm.main.A[st_nxt];
    const std::uint8_t* sB_n = sm.main.B[st_nxt];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                           fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 3 && kt + 1 < num_k_tiles) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
          sfa[m] = sm.main.sA[st_nxt][0][wm * 64 + m * 16 + sfa_lane];
        }
      }
      if (kt + 1 < num_k_tiles) {
        const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_n + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
        sfb[ni2][0] = sm.main.sB[st_nxt][0][b_base + sfb_lane];
        sfb[ni2][1] = sm.main.sB[st_nxt][0][b_base + 8 + sfb_lane];
      }
    }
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
  if constexpr (HasBranch) kernels::pdl_wait();
  add_branches<k_dual, HasBranch>(smem_raw, a.branches, a.branch_count, a.M, a.N, bm, bn, acc);

  store_epilogue<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_threads, 2) nvfp4a8_gemm_kernel(GemmA8Args a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemA8Union& sm = *reinterpret_cast<SmemA8Union*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 63) / 64) : ((a.N + k_a8_bn - 1) / k_a8_bn);
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  int tile_m = 0, tile_n = 0;
  w4a8::detail::map_cta(blockIdx.x, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

  const int bm = tile_m * k_bm;
  const int bn = k_dual ? (tile_n * 64) : (tile_n * k_a8_bn);
  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<1>();

  if constexpr (!HasBranch) kernels::pdl_wait();

  float acc[2][8][4];
  run_a8_mainloop_128<k_dual>(sm.main, a.q_x, a.s_x_u16, a.q_w, a.s_w_u32, a.M, a.N, a.K, a.s_x_stride, a.s_w_stride,
                              bm, bn, acc);

  const float w_s2 = *a.w_scale_2;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= w_s2;

  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    add_lowrank_128<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, k_default_rank, bm, bn, acc);
  if constexpr (HasBranch) {
    kernels::pdl_wait();
#pragma unroll 1
    for (int bi = 0; bi < a.branch_count; ++bi) {
      const __nv_bfloat16* mid = (bi == 0) ? a.branches[0].mid
                               : (bi == 1) ? a.branches[1].mid
                               : (bi == 2) ? a.branches[2].mid
                                           : a.branches[3].mid;
      const __nv_bfloat16* up = (bi == 0) ? a.branches[0].up
                              : (bi == 1) ? a.branches[1].up
                              : (bi == 2) ? a.branches[2].up
                                          : a.branches[3].up;
      const int rank = (bi == 0) ? a.branches[0].rank
                     : (bi == 1) ? a.branches[1].rank
                     : (bi == 2) ? a.branches[2].rank
                                 : a.branches[3].rank;
      add_lowrank_128<k_dual>(smem_raw, mid, up, a.M, a.N, rank, bm, bn, acc);
    }
  }

  store_epilogue_128<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, int s_x_stride, cudaStream_t stream,
                  Path path, const SwiGLUBranch* branches = nullptr, int branch_count = 0) {
  const int m_tiles = (x.rows + k_bm - 1) / k_bm;

  if (path == Path::w4a8) {
    const int n_tiles =
        (Epilogue == EpilogueKind::dual_swiglu) ? (((w.rows / 2) + 63) / 64) : ((w.rows + k_a8_bn - 1) / k_a8_bn);
    const int grid = m_tiles * n_tiles;
    if (grid <= 0) return;
    const int dev = kernels::configure_smem<nvfp4a8_gemm_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_a8_bytes));
    GemmA8Args args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint16_t*>(x.block_scale),
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, {}, branch_count, x.rows, w.rows, w.cols, s_x_stride,
        scale_row_stride(w.rows), w.rank, int4::detail::use_n_serpentine_swizzle(dev),
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
    CUDA_CHECK(kernels::pdl_launch(nvfp4a8_gemm_kernel<Epilogue, HasBias, HasBranch>, dim3(grid), dim3(k_threads),
                                   k_smem_a8_bytes, stream, true, args));
  } else {
    const int n_tiles =
        (Epilogue == EpilogueKind::dual_swiglu) ? (((w.rows / 2) + 127) / 128) : ((w.rows + k_bn - 1) / k_bn);
    const int grid = m_tiles * n_tiles;
    if (grid <= 0) return;
    const int dev = kernels::configure_smem<nvfp4_gemm_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_bytes));
    GemmArgs args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint32_t*>(x.block_scale), x.scale,
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, {}, branch_count, x.rows, w.rows, w.cols, s_x_stride,
        scale_row_stride(w.rows), w.rank, int4::detail::use_n_serpentine_swizzle(dev),
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
    CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_kernel<Epilogue, HasBias, HasBranch>, dim3(grid), dim3(k_threads),
                                   k_smem_bytes, stream, true, args));
  }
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
                      cudaStream_t stream, Path path, const SwiGLUBranch* branches, int branch_count) {
  if (x.rows < 0 || w.rows < 0 || w.cols <= 0)
    throw std::invalid_argument("nvfp4 gemm: invalid dimensions");
  if (branch_count < 0 || branch_count > k_max_branches || (branch_count > 0 && !branches))
    throw std::invalid_argument("nvfp4 gemm: invalid branch count");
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
    if (!gate.h || !gate.table || (!gate.ranges && !gate.row_mod) || gate.count < 0 || gate.begin < 0 ||
        (gate.stride % 8) != 0)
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
      if (branch_count > 0)
        launch_typed<EpilogueKind::dual_swiglu, false, true>(x, w, y, gate, s_x_stride, stream, path, branches, branch_count);
      else
        launch_typed<EpilogueKind::dual_swiglu, false, false>(x, w, y, gate, s_x_stride, stream, path);
    } else {
      if (w.bias) launch_typed<EpilogueKind::plain, true>(x, w, y, gate, s_x_stride, stream, path);
      else launch_typed<EpilogueKind::plain, false>(x, w, y, gate, s_x_stride, stream, path);
    }
  }
}

}

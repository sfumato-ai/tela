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

constexpr int kBM = 128;
constexpr int kBN = 256;
constexpr int kBK = 128;
constexpr int kBKBytes = kBK / 2;
constexpr int kStages = 3;
constexpr int kThreads = 256;

struct SmemMain {
  alignas(128) std::uint8_t A[kStages][kBM * kBKBytes];
  alignas(128) std::uint8_t B[kStages][kBN * kBKBytes];
  alignas(128) std::uint32_t sA[kStages][2][kBM];
  alignas(128) std::uint32_t sB[kStages][2][kBN];
};

struct SmemEpilogue {
  alignas(128) __nv_bfloat16 buf[kBM * 136];
};

union SmemUnion {
  SmemMain main;
  SmemEpilogue epi;
};

constexpr std::size_t kSmemBytes = sizeof(SmemUnion);
static_assert(kSmemBytes == 82944 && kSmemBytes <= 101376);

struct GemmArgs {
  const std::uint8_t* q_x;
  const std::uint32_t* s_x_u32;
  const float* x_scale_2;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, s_w_stride;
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

template <EpilogueKind Epilogue, bool HasBias>
__global__ void __launch_bounds__(kThreads, 1) nvfp4_gemm_kernel(GemmArgs a) {
  constexpr bool kDual = (Epilogue == EpilogueKind::DualSwiGLU);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = kDual ? ((n_half + 127) / 128) : ((a.N + kBN - 1) / kBN);
  const int m_tiles = (a.M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  w4a8::detail::map_cta(blockIdx.x, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

  const int bm = tile_m * kBM;
  const int bn = kDual ? (tile_n * 128) : (tile_n * kBN);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + kBK - 1) / kBK;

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
    if (w4a8::detail::valid_n_row<kDual>(bn, a.N, n_half, r)) b_vmask |= (1u << q);
    b_gr[q] = min(w4a8::detail::map_n_row<kDual>(bn, n_half, r), a.N - 1);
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
  const bool sb_row_v = is_sf_b && w4a8::detail::valid_n_row<kDual>(bn, a.N, n_half, sb_r);
  const int sb_gr = sb_row_v ? w4a8::detail::map_n_row<kDual>(bn, n_half, sb_r) : 0;

  auto issue_tile = [&](int kt, int st) {
    const int k64_0 = kt * 2;
    const bool has_k64_1 = (k64_0 + 1) < num_k64;
    const bool c_valid = (ab_c < 2) || has_k64_1;
    const int k_off = c_valid ? (kt * kBKBytes + ab_c * 16) : 0;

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
      w4a8::detail::warp_n_base<kDual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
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
      const int b_base0 = w4a8::detail::warp_n_base<kDual>(wn, 0);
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
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int cur = ni2 & 1;
      const int nxt = cur ^ 1;
      if (ni2 < 3) {
        const int b_base = w4a8::detail::warp_n_base<kDual>(wn, (ni2 + 1) * 2);
        int4::detail::ldmatrix_x4(fb[nxt][0], fb[nxt][1], fb[nxt][2], fb[nxt][3],
                                  sB_ptr + b_off0 + w4a8::detail::b_ni2_delta<kDual>(ni2 + 1));
        sfb[nxt][0] = sm.main.sB[st][0][b_base + sfb_lane];
        sfb[nxt][1] = sm.main.sB[st][0][b_base + 8 + sfb_lane];
      } else {
        const int b_base = w4a8::detail::warp_n_base<kDual>(wn, 0);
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
        if (ni2 == 3) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_ptr + (a_off0 ^ 32) + m * 1024);
          sfa[m] = sm.main.sA[st][1][wm * 64 + m * 16 + sfa_lane];
        }
      }
    }

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int cur = ni2 & 1;
      const int nxt = cur ^ 1;
      if (ni2 < 3) {
        const int b_base = w4a8::detail::warp_n_base<kDual>(wn, (ni2 + 1) * 2);
        int4::detail::ldmatrix_x4(fb[nxt][0], fb[nxt][1], fb[nxt][2], fb[nxt][3],
                                  sB_ptr + (b_off0 ^ 32) + w4a8::detail::b_ni2_delta<kDual>(ni2 + 1));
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
      }
    }

    int4::detail::cp_async_wait<1>();
    __syncthreads();
    st = st_nxt;
  }
  int4::detail::cp_async_wait<0>();
  __syncthreads();

  const float w_s2 = *a.w_scale_2;
  float sc0[4], sc1[4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int gr0 = bm + wm * 64 + mi * 16 + gid;
    const int gr1 = gr0 + 8;
    sc0[mi] = (gr0 < a.M ? a.x_scale_2[gr0] : 0.0f) * w_s2;
    sc1[mi] = (gr1 < a.M ? a.x_scale_2[gr1] : 0.0f) * w_s2;
  }

  __nv_bfloat16* sC = sm.epi.buf;
  if constexpr (kDual) {
    constexpr int kLD = 136;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid;
      const int r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0] * sc0[mi], acc[mi][ni + 4][0] * sc0[mi]);
        const float o1 = swiglu(acc[mi][ni][1] * sc0[mi], acc[mi][ni + 4][1] * sc0[mi]);
        const float o2 = swiglu(acc[mi][ni][2] * sc1[mi], acc[mi][ni + 4][2] * sc1[mi]);
        const float o3 = swiglu(acc[mi][ni][3] * sc1[mi], acc[mi][ni + 4][3] * sc1[mi]);
        const int c = wn * 32 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 4;
      const int c = (idx & 15) * 8;
      const int g_row = bm + r;
      const int g_col = bn + c;
      if (g_row < a.M && g_col < n_half) {
        *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * n_half + g_col) =
            *reinterpret_cast<const uint4*>(sC + r * kLD + c);
      }
    }
  } else {
    constexpr int kLD = kBN + 8;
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
            float v0 = acc[mi][ni][0] * sc0[mi];
            float v1 = acc[mi][ni][1] * sc0[mi];
            float v2 = acc[mi][ni][2] * sc1[mi];
            float v3 = acc[mi][ni][3] * sc1[mi];
            if constexpr (HasBias) {
              const int c0 = warp_n + ni * 8 + t4 * 2;
              if (c0 + 1 < a.N) {
                const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a.bias + c0));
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
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * kThreads;
        const int r = idx >> 5;
        const int c = (idx & 31) * 8;
        const int g_row = bm + half_m * 64 + r;
        const int g_col = bn + c;
        if (g_row >= a.M || g_col >= a.N) continue;
        if constexpr (Epilogue == EpilogueKind::Plain) {
          *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * a.N + g_col) =
              *reinterpret_cast<const uint4*>(sC + r * kLD + c);
        } else {
          const int h_row = a.gate.begin + g_row;
          const int mod = int4::detail::find_mod(a.gate.ranges, a.gate.count, h_row);
          const float* g_ptr = a.gate.table + std::size_t(mod) * a.gate.stride + g_col;
          __nv_bfloat16* h_ptr = a.gate.h + std::size_t(h_row) * a.N + g_col;
          float yv[8], hv[8], gv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(sC + r * kLD + c), yv);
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

bool is_aligned_16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

template <EpilogueKind Epilogue, bool HasBias>
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, int s_x_stride, cudaStream_t stream) {
  h3::attn::ptx::configure_smem<nvfp4_gemm_kernel<Epilogue, HasBias>, true>(int(kSmemBytes));
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int m_tiles = (x.rows + kBM - 1) / kBM;
  const int n_tiles =
      (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 127) / 128) : ((w.rows + kBN - 1) / kBN);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  GemmArgs args{
      static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint32_t*>(x.block_scale), x.scale,
      static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
      w.bias, y, gate, x.rows, w.rows, w.cols, s_x_stride, scale_row_stride(w.rows),
      int4::detail::use_n_serpentine_swizzle(dev),
  };
  nvfp4_gemm_kernel<Epilogue, HasBias><<<grid, kThreads, kSmemBytes, stream>>>(args);
  CUDA_CHECK(cudaGetLastError());
}

}

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream) {
  if (x.rows < 0 || w.rows < 0 || w.cols <= 0)
    throw std::invalid_argument("nvfp4 gemm: invalid dimensions");
  if (x.cols != w.cols)
    throw std::runtime_error("nvfp4 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.hadamard != w.hadamard)
    throw std::invalid_argument("nvfp4 gemm: activation hadamard (" + std::to_string(x.hadamard) +
                                ") disagrees with weight hadamard (" + std::to_string(w.hadamard) + ")");
  if (epilogue == EpilogueKind::DualSwiGLU && w.bias)
    throw std::invalid_argument("nvfp4 gemm: DualSwiGLU does not support bias");
  if (x.rows == 0 || w.rows == 0) return;
  if (w.cols % k_mma_k != 0)
    throw std::runtime_error("nvfp4 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by 64");
  if (w.rows % 8 != 0)
    throw std::runtime_error("nvfp4 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by 8");
  if (!x.codes || !x.block_scale || !x.scale || !w.codes || !w.block_scale || !w.scale)
    throw std::invalid_argument("nvfp4 gemm: null operand or scale pointer");
  if (!is_aligned_16(x.codes) || !is_aligned_16(w.codes) || !is_aligned_16(x.block_scale) ||
      !is_aligned_16(w.block_scale))
    throw std::invalid_argument("nvfp4 gemm: operand codes and block_scale must be 16-byte aligned");
  const int s_x_stride = (x.scale_stride > 0) ? x.scale_stride : scale_row_stride(x.rows);
  if (s_x_stride < x.rows || (s_x_stride % 4) != 0)
    throw std::invalid_argument("nvfp4 gemm: invalid activation scale_stride");
  if (epilogue == EpilogueKind::Gate) {
    if (!gate.h || !gate.table || !gate.ranges || gate.count < 0 || gate.begin < 0 || (gate.stride % 8) != 0)
      throw std::invalid_argument("nvfp4 gemm: invalid gate epilogue arguments");
    if (!is_aligned_16(gate.h) || !is_aligned_16(gate.table))
      throw std::invalid_argument("nvfp4 gemm: gate h and table must be 16-byte aligned");
    if (w.bias) launch_typed<EpilogueKind::Gate, true>(x, w, y, gate, s_x_stride, stream);
    else launch_typed<EpilogueKind::Gate, false>(x, w, y, gate, s_x_stride, stream);
  } else {
    if (!y) throw std::invalid_argument("nvfp4 gemm: null output pointer");
    if (!is_aligned_16(y)) throw std::invalid_argument("nvfp4 gemm: output y must be 16-byte aligned");
    if (epilogue == EpilogueKind::DualSwiGLU) {
      if ((w.rows % 16) != 0)
        throw std::runtime_error("nvfp4 gemm: DualSwiGLU rows (" + std::to_string(w.rows) + ") must be divisible by 16");
      launch_typed<EpilogueKind::DualSwiGLU, false>(x, w, y, gate, s_x_stride, stream);
    } else {
      if (w.bias) launch_typed<EpilogueKind::Plain, true>(x, w, y, gate, s_x_stride, stream);
      else launch_typed<EpilogueKind::Plain, false>(x, w, y, gate, s_x_stride, stream);
    }
  }
}

}

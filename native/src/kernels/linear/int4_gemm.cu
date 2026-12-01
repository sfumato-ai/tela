// Native PTX s4xs4 m16n8k64 W4A4 GEMM with fused BF16 SVD branch, Plain/Bias/Gate/DualSwiGLU epilogues,
// runtime L2 swizzle selection, cuBLASLt lora_down fallback, and multiply / multiply_gate dispatch.
#include "kernels/linear/blas.h"
#include "kernels/linear/int4_common.cuh"

#include <atomic>
#include <stdexcept>
#include <string>

namespace h3::linear::int4 {
namespace {

using namespace detail;

struct StageBuf {
  alignas(128) std::uint8_t A[kBM * (kBK / 2)];
  alignas(128) std::uint8_t B[kBN * (kBK / 2)];
  alignas(128) __half sA[2][kBM];
  alignas(128) __half sB[2][kBN];
};

struct SmemMainloop {
  StageBuf st[kStages];
};

struct SmemSvd {
  alignas(128) __nv_bfloat16 T[kBM * kRankTile];
  alignas(128) __nv_bfloat16 Lup[kBN * kRankTile];
};

struct SmemEpilogue {
  // +8 BF16 row padding eliminates 4-way SMEM bank conflicts on both m16n8 bf162 stores and uint4 loads.
  alignas(128) __nv_bfloat16 plain[kBM * (kBN + 8)];
};

union SmemUnion {
  SmemMainloop main;
  SmemSvd svd;
  SmemEpilogue epi;
};

constexpr std::size_t kSmemBytes = sizeof(SmemUnion);

template <EpilogueKind Epilogue, int GroupSize, bool HasBias = false>
__global__ void __launch_bounds__(kThreads, 2)
    gemm_int4_kernel(const std::uint8_t* __restrict__ q_x, const __half* __restrict__ s_x,
                     const __nv_bfloat16* __restrict__ lora_t, const std::uint8_t* __restrict__ q_w,
                     const __half* __restrict__ w_scale, const __nv_bfloat16* __restrict__ lora_up,
                     const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y, Gate gate, int M, int N,
                     int K, int s_x_stride, int rank, bool n_serpentine) {
  static_assert(GroupSize == 64 || GroupSize == 128);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);

  const int N_half = N >> 1;
  const int n_tiles_total = (Epilogue == EpilogueKind::DualSwiGLU) ? ((N_half + 63) / 64) : ((N + kBN - 1) / kBN);
  const int m_tiles_total = (M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  map_cta_swizzle(blockIdx.x, m_tiles_total, n_tiles_total, n_serpentine, tile_m, tile_n);

  const int bm = tile_m * kBM;
  const int bn = (Epilogue == EpilogueKind::DualSwiGLU) ? (tile_n * 64) : (tile_n * kBN);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int k_bytes = K >> 1;
  const int n_groups = (GroupSize == 128) ? (K >> 7) : (K >> 6);
  const int num_k_tiles = (K + kBK - 1) / kBK;

  auto global_n_row = [&](int r) -> int {
    if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
      return (r < 64) ? (bn + r) : (N_half + bn + (r - 64));
    else
      return bn + r;
  };
  auto valid_n_row = [&](int r) -> bool {
    if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
      return (r < 64) ? (bn + r < N_half) : (bn + (r - 64) < N_half);
    else
      return bn + r < N;
  };

  auto issue_stage = [&](int kt, int st) {
    const int k_byte_off = kt * 64;
    StageBuf& buf = sm.main.st[st];

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 2, c = idx & 3;
      const int g_row = bm + r;
      const int byte_col = k_byte_off + c * 16;
      const bool pred = (GroupSize == 128) ? (g_row < M) : ((g_row < M) && (byte_col < k_bytes));
      const int col_off = (GroupSize == 128) ? byte_col : (pred ? byte_col : 0);
      cp_async_cg_16(buf.A + swizzle64_offset(r, c), q_x + std::size_t(min(g_row, M - 1)) * k_bytes + col_off, pred);
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 2, c = idx & 3;
      const int g_row = global_n_row(r);
      const int byte_col = k_byte_off + c * 16;
      const bool pred = (GroupSize == 128) ? valid_n_row(r) : (valid_n_row(r) && (byte_col < k_bytes));
      const int col_off = (GroupSize == 128) ? byte_col : (pred ? byte_col : 0);
      cp_async_cg_16(buf.B + swizzle64_offset(r, c), q_w + std::size_t(min(g_row, N - 1)) * k_bytes + col_off, pred);
    }

    if constexpr (GroupSize == 128) {
      if (tid < 16) {
        const int r = tid * 8;
        const int m_row = bm + r;
        const bool pred = (kt < n_groups) && (m_row < M);
        cp_async_cg_16(&buf.sA[0][r], &s_x[std::size_t(min(kt, n_groups - 1)) * s_x_stride + (pred ? m_row : 0)], pred);
      } else if (tid < 32) {
        const int r = (tid - 16) * 8;
        const int n_row = global_n_row(r);
        const bool pred = (kt < n_groups) && valid_n_row(r);
        cp_async_cg_16(&buf.sB[0][r], &w_scale[std::size_t(min(kt, n_groups - 1)) * N + (pred ? n_row : 0)], pred);
      }
    } else {
      const int g0 = kt * 2;
      if (tid < 32) {
        const int gs = tid >> 4;
        const int r = (tid & 15) * 8;
        const int g = g0 + gs;
        const int m_row = bm + r;
        const bool pred = (g < n_groups) && (m_row < M);
        cp_async_cg_16(&buf.sA[gs][r], &s_x[std::size_t(min(g, n_groups - 1)) * s_x_stride + (pred ? m_row : 0)], pred);
      } else if (tid < 64) {
        const int idx = tid - 32;
        const int gs = idx >> 4;
        const int r = (idx & 15) * 8;
        const int g = g0 + gs;
        const int n_row = global_n_row(r);
        const bool pred = (g < n_groups) && valid_n_row(r);
        cp_async_cg_16(&buf.sB[gs][r], &w_scale[std::size_t(min(g, n_groups - 1)) * N + (pred ? n_row : 0)], pred);
      }
    }
    cp_async_commit();
  };

  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  if (num_k_tiles > 0) {
    issue_stage(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st = kt & 1;
    if (kt + 1 < num_k_tiles) issue_stage(kt + 1, st ^ 1);

    const StageBuf& buf = sm.main.st[st];

    if constexpr (GroupSize == 128) {
      float sx[4][2];
      std::uint32_t fa0[4][4], fa1[4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + gid;
        sx[mi][0] = __half2float(buf.sA[0][r0]);
        sx[mi][1] = __half2float(buf.sA[0][r0 + 8]);
        const int ra = wm * 64 + mi * 16 + (lane & 15);
        const int ca = lane >> 4;
        ldmatrix_x4(fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], buf.A + swizzle64_offset(ra, ca));
        ldmatrix_x4(fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], buf.A + swizzle64_offset(ra, 2 + ca));
      }

#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        int b_base;
        if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
          b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
        else
          b_base = wn * 64 + ni2 * 16;

        const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
        const int bc = (lane >> 3) & 1;
        std::uint32_t b00, b10, b01, b11, c00, c10, c01, c11;
        ldmatrix_x4(b00, b10, b01, b11, buf.B + swizzle64_offset(br, bc));
        ldmatrix_x4(c00, c10, c01, c11, buf.B + swizzle64_offset(br, 2 + bc));

        const float2 sw0 = __half22float2(*reinterpret_cast<const __half2*>(&buf.sB[0][b_base + t4 * 2]));
        const float2 sw1 = __half22float2(*reinterpret_cast<const __half2*>(&buf.sB[0][b_base + 8 + t4 * 2]));
        const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          std::int32_t d0, d1, d2, d3, e0, e1, e2, e3;
          mma_s4_m16n8k64_zero(d0, d1, d2, d3, fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], b00, b10);
          mma_s4_m16n8k64_zero(e0, e1, e2, e3, fa0[mi][0], fa0[mi][1], fa0[mi][2], fa0[mi][3], b01, b11);
          mma_s4_m16n8k64_acc(d0, d1, d2, d3, fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], c00, c10);
          mma_s4_m16n8k64_acc(e0, e1, e2, e3, fa1[mi][0], fa1[mi][1], fa1[mi][2], fa1[mi][3], c01, c11);
          const float s0 = sx[mi][0], s1 = sx[mi][1];
          acc[mi][n0][0] = fmaf(float(d0), s0 * sw0.x, acc[mi][n0][0]);
          acc[mi][n0][1] = fmaf(float(d1), s0 * sw0.y, acc[mi][n0][1]);
          acc[mi][n0][2] = fmaf(float(d2), s1 * sw0.x, acc[mi][n0][2]);
          acc[mi][n0][3] = fmaf(float(d3), s1 * sw0.y, acc[mi][n0][3]);
          acc[mi][n1][0] = fmaf(float(e0), s0 * sw1.x, acc[mi][n1][0]);
          acc[mi][n1][1] = fmaf(float(e1), s0 * sw1.y, acc[mi][n1][1]);
          acc[mi][n1][2] = fmaf(float(e2), s1 * sw1.x, acc[mi][n1][2]);
          acc[mi][n1][3] = fmaf(float(e3), s1 * sw1.y, acc[mi][n1][3]);
        }
      }
    } else {
      const int g_base = kt * 2;
#pragma unroll
      for (int gs = 0; gs < 2; ++gs) {
        if (g_base + gs >= n_groups) break;

        float sx[4][2];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = wm * 64 + mi * 16 + gid;
          sx[mi][0] = __half2float(buf.sA[gs][r0]);
          sx[mi][1] = __half2float(buf.sA[gs][r0 + 8]);
        }

        std::uint32_t fa[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r = wm * 64 + mi * 16 + (lane & 15);
          const int c = gs * 2 + (lane >> 4);
          ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], buf.A + swizzle64_offset(r, c));
        }

#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          int b_base;
          if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
            b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
          else
            b_base = wn * 64 + ni2 * 16;

          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          const int bc = gs * 2 + ((lane >> 3) & 1);
          std::uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, buf.B + swizzle64_offset(br, bc));

          const float2 sw0 = __half22float2(*reinterpret_cast<const __half2*>(&buf.sB[gs][b_base + t4 * 2]));
          const float2 sw1 = __half22float2(*reinterpret_cast<const __half2*>(&buf.sB[gs][b_base + 8 + t4 * 2]));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;

#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            std::int32_t d0, d1, d2, d3, e0, e1, e2, e3;
            mma_s4_m16n8k64_zero(d0, d1, d2, d3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0_0, b1_0);
            mma_s4_m16n8k64_zero(e0, e1, e2, e3, fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], b0_1, b1_1);
            const float s0 = sx[mi][0], s1 = sx[mi][1];
            acc[mi][n0][0] = fmaf(float(d0), s0 * sw0.x, acc[mi][n0][0]);
            acc[mi][n0][1] = fmaf(float(d1), s0 * sw0.y, acc[mi][n0][1]);
            acc[mi][n0][2] = fmaf(float(d2), s1 * sw0.x, acc[mi][n0][2]);
            acc[mi][n0][3] = fmaf(float(d3), s1 * sw0.y, acc[mi][n0][3]);
            acc[mi][n1][0] = fmaf(float(e0), s0 * sw1.x, acc[mi][n1][0]);
            acc[mi][n1][1] = fmaf(float(e1), s0 * sw1.y, acc[mi][n1][1]);
            acc[mi][n1][2] = fmaf(float(e2), s1 * sw1.x, acc[mi][n1][2]);
            acc[mi][n1][3] = fmaf(float(e3), s1 * sw1.y, acc[mi][n1][3]);
          }
        }
      }
    }

    if (kt + 1 < num_k_tiles) cp_async_wait<0>();
    __syncthreads();
  }

  if (rank > 0 && lora_t != nullptr && lora_up != nullptr) {
    std::uint8_t* sT_ptr = reinterpret_cast<std::uint8_t*>(sm.svd.T);
    std::uint8_t* sL_ptr = reinterpret_cast<std::uint8_t*>(sm.svd.Lup);
    for (int r0 = 0; r0 < rank; r0 += kRankTile) {
      const int r_rem = min(kRankTile, rank - r0);
      const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * kThreads;
        const int row = idx >> 3, chunk = idx & 7;
        const int g_row = bm + row;
        const bool pred = (g_row < M) && (chunk < r_chunks);
        cp_async_cg_16(sT_ptr + swizzle128_offset(row, chunk),
                       lora_t + std::size_t(min(g_row, M - 1)) * rank + (pred ? r0 + chunk * 8 : 0), pred);
      }
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * kThreads;
        const int row = idx >> 3, chunk = idx & 7;
        const int g_row = global_n_row(row);
        const bool pred = valid_n_row(row) && (chunk < r_chunks);
        cp_async_cg_16(sL_ptr + swizzle128_offset(row, chunk),
                       lora_up + std::size_t(min(g_row, N - 1)) * rank + (pred ? r0 + chunk * 8 : 0), pred);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      const int k_steps = (r_rem + 15) >> 4;
      for (int ks = 0; ks < k_steps; ++ks) {
        std::uint32_t fa[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r = wm * 64 + mi * 16 + (lane & 15);
          const int c = ks * 2 + (lane >> 4);
          ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sT_ptr + swizzle128_offset(r, c));
        }
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          int b_base;
          if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
            b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
          else
            b_base = wn * 64 + ni2 * 16;
          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          const int bc = ks * 2 + ((lane >> 3) & 1);
          std::uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, sL_ptr + swizzle128_offset(br, bc));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3], fa[mi][0], fa[mi][1],
                              fa[mi][2], fa[mi][3], b0_0, b1_0);
            mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3], fa[mi][0], fa[mi][1],
                              fa[mi][2], fa[mi][3], b0_1, b1_1);
          }
        }
      }
      __syncthreads();
    }
  }

  if constexpr (Epilogue == EpilogueKind::DualSwiGLU) {
    constexpr int kLD = 72;
    __nv_bfloat16* sC = sm.epi.plain;
    const int n_out = N_half;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
        const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
        const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
        const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
        const int c = wn * 32 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 3, c = (idx & 7) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row < M && g_col < n_out)
        *reinterpret_cast<uint4*>(y + std::size_t(g_row) * n_out + g_col) = *reinterpret_cast<const uint4*>(sC + r * kLD + c);
    }
  } else {
    constexpr int kLD = kBN + 8;
    __nv_bfloat16* sC = sm.epi.plain;
    const int warp_n = bn + wn * 64;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
        if constexpr (HasBias) {
          const int c0 = warp_n + ni * 8 + t4 * 2;
          if (c0 + 1 < N) {
            const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c0));
            v0 += b01.x; v1 += b01.y; v2 += b01.x; v3 += b01.y;
          }
        }
        const int c = wn * 64 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(v2, v3);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 4, c = (idx & 15) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row >= M || g_col >= N) continue;
      if constexpr (Epilogue == EpilogueKind::Plain) {
        *reinterpret_cast<uint4*>(y + std::size_t(g_row) * N + g_col) = *reinterpret_cast<const uint4*>(sC + r * kLD + c);
      } else {
        const int h_row = gate.begin + g_row;
        const int mod = find_mod(gate.ranges, gate.count, h_row);
        const float* g_ptr = gate.table + std::size_t(mod) * gate.stride + g_col;
        __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * N + g_col;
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
  }
}

// (<= 101,376 B on sm_86/sm_89). Accumulates 4x mma.m16n8k64 per group-256 scale (keeping
// live registers <= 255 with 0 spills on both sm_86 and sm_89) while cutting L2 traffic by 25% and halving barriers.
__device__ __forceinline__ __half2 i32x2_to_h2(std::int32_t a, std::int32_t b) {
  return __halves2half2(__int2half_rn(a), __int2half_rn(b));
}

// 64-bit row*stride+col without hoisting 64-bit strides across the 255-reg IMMA K-loop (0 spills on sm_86/sm_89).
__device__ __forceinline__ std::size_t wide_offset(int row, int stride, std::size_t col) {
  std::size_t out;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(out) : "r"(static_cast<std::uint32_t>(row)), "r"(static_cast<std::uint32_t>(stride)), "l"(col));
  return out;
}

constexpr int kBM256 = 256;
constexpr int kBN256 = 128;

struct StageBuf256 {
  alignas(128) std::uint8_t A[kBM256 * 128];
  alignas(128) std::uint8_t B[kBN256 * 128];
  alignas(128) __half sA[kBM256];
  alignas(128) __half sB[kBN256];
};

struct SmemSvd256 {
  alignas(128) __nv_bfloat16 T[kBM256 * kRankTile];
  alignas(128) __nv_bfloat16 Lup[kBN256 * kRankTile];
};

struct SmemEpi256 {
  alignas(128) __nv_bfloat16 plain[kBM256 * (kBN256 + 8)];
};

union SmemUnion256 {
  StageBuf256 st[2];
  SmemSvd256 svd;
  SmemEpi256 epi;
};
constexpr std::size_t kSmemBytes256 = sizeof(SmemUnion256);
static_assert(kSmemBytes256 == 99840 && kSmemBytes256 <= 101376);

// in <= 255 regs with 0 spills on both sm_86 and sm_89 (lifting 4090 QKV to ~1,000 TOPS / 69% IMMA).
struct Gemm256Args {
  const std::uint8_t* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, rank;
  bool n_serpentine;
};

template <EpilogueKind Epilogue, bool HasBias = false>
__global__ void __launch_bounds__(256, 1)
    gemm_int4_g256_kernel(Gemm256Args a) {
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion256& sm = *reinterpret_cast<SmemUnion256*>(smem_raw);

  const int N_half = a.N >> 1;
  const int n_tiles_total =
      (Epilogue == EpilogueKind::DualSwiGLU) ? ((N_half + 63) / 64) : ((a.N + kBN256 - 1) / kBN256);
  const int m_tiles_total = (a.M + kBM256 - 1) / kBM256;
  int tile_m = 0, tile_n = 0;
  map_cta_swizzle(blockIdx.x, m_tiles_total, n_tiles_total, a.n_serpentine, tile_m, tile_n);

  const int bm = tile_m * kBM256;
  const int bn = (Epilogue == EpilogueKind::DualSwiGLU) ? (tile_n * 64) : (tile_n * kBN256);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int k_bytes = a.K >> 1;
  const int num_k_tiles = a.K >> 8;

  auto global_n_row = [&](int r) -> int {
    if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
      return ((r & 64) ? (a.N >> 1) : 0) + bn + (r & 63);
    else
      return bn + r;
  };
  auto valid_n_row = [&](int r) -> bool {
    if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
      return (bn + (r & 63)) < (a.N >> 1);
    else
      return (bn + r) < a.N;
  };

  auto issue_stage = [&](int kt, int st) {
    const std::size_t k_byte_off = std::size_t(kt) * 128;
    StageBuf256& buf = sm.st[st];
    const int r0 = tid >> 3, c = tid & 7;
    const std::size_t col_off = k_byte_off + std::size_t(c * 16);
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
      const int r = r0 + it * 32;
      const int g_row = bm + r;
      cp_async_cg_16(buf.A + swizzle128_offset(r, c), a.q_x + wide_offset(min(g_row, a.M - 1), k_bytes, col_off), g_row < a.M);
    }
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
      const int r = r0 + it * 32;
      const int g_row = global_n_row(r);
      cp_async_cg_16(buf.B + swizzle128_offset(r, c), a.q_w + wide_offset(min(g_row, a.N - 1), k_bytes, col_off), valid_n_row(r));
    }
    if (tid < 32) {
      const int r = tid * 8, m_row = bm + r;
      const bool pred = (m_row < a.M);
      cp_async_cg_16(&buf.sA[r], a.s_x + wide_offset(kt, a.s_x_stride, std::size_t(pred ? m_row : 0)), pred);
    } else if (tid < 48) {
      const int r = (tid - 32) * 8, n_row = global_n_row(r);
      const bool pred = valid_n_row(r);
      cp_async_cg_16(&buf.sB[r], a.w_scale + wide_offset(kt, a.N, std::size_t(pred ? n_row : 0)), pred);
    }
    cp_async_commit();
  };

  // across all 4 ni2 tiles and full fb[4][4] (16 regs) across all 4 mi tiles with 0 spills on sm_86 and sm_89.
  __half2 acc_h2[4][8][2];
  const __half2 h2_zero = __floats2half2_rn(0.f, 0.f);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc_h2[mi][ni][0] = acc_h2[mi][ni][1] = h2_zero;

  if (num_k_tiles > 0) {
    issue_stage(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st = kt & 1;
    if (kt + 1 < num_k_tiles) issue_stage(kt + 1, st ^ 1);
    const StageBuf256& buf = sm.st[st];

    std::uint32_t fa[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int ra = wm * 64 + mi * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        ldmatrix_x4(fa[mi][ks][0], fa[mi][ks][1], fa[mi][ks][2], fa[mi][ks][3],
                    buf.A + swizzle128_offset(ra, ks * 2 + (lane >> 4)));
    }

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      int b_base;
      if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
        b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
      else
        b_base = wn * 64 + ni2 * 16;
      int br = b_base + (lane & 7) + ((lane & 16) >> 1);
      // Zero-instruction dependency prevents ptxas from hoisting all 4 ni2 fb[4][4] sets simultaneously (0 spills).
      if (ni2 > 0) {
        std::uint32_t dep;
        memcpy(&dep, &acc_h2[3][ni2 * 2 - 1][1], sizeof(dep));
        asm volatile("" : "+r"(br) : "r"(dep));
      }
      const int bc0 = (lane >> 3) & 1;
      const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;

      std::uint32_t fb[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        ldmatrix_x4(fb[ks][0], fb[ks][1], fb[ks][2], fb[ks][3], buf.B + swizzle128_offset(br, ks * 2 + bc0));

      const __half2 sw0 = *reinterpret_cast<const __half2*>(&buf.sB[b_base + t4 * 2]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        std::int32_t d0, d1, d2, d3;
        mma_s4_m16n8k64_zero(d0, d1, d2, d3, fa[mi][0][0], fa[mi][0][1], fa[mi][0][2], fa[mi][0][3], fb[0][0], fb[0][1]);
#pragma unroll
        for (int ks = 1; ks < 4; ++ks)
          mma_s4_m16n8k64_acc(d0, d1, d2, d3, fa[mi][ks][0], fa[mi][ks][1], fa[mi][ks][2], fa[mi][ks][3], fb[ks][0], fb[ks][1]);
        const int r0 = wm * 64 + mi * 16 + gid;
        const __half2 h2_inv64 = __float2half2_rn(1.f / 64.f);
        const __half2 s01 = __hmul2(__hmul2(i32x2_to_h2(d0, d1), h2_inv64), sw0);
        const __half2 s23 = __hmul2(__hmul2(i32x2_to_h2(d2, d3), h2_inv64), sw0);
        acc_h2[mi][n0][0] = __hfma2(s01, __half2half2(buf.sA[r0]), acc_h2[mi][n0][0]);
        acc_h2[mi][n0][1] = __hfma2(s23, __half2half2(buf.sA[r0 + 8]), acc_h2[mi][n0][1]);
      }
      const __half2 sw1 = *reinterpret_cast<const __half2*>(&buf.sB[b_base + 8 + t4 * 2]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        std::int32_t d0, d1, d2, d3;
        mma_s4_m16n8k64_zero(d0, d1, d2, d3, fa[mi][0][0], fa[mi][0][1], fa[mi][0][2], fa[mi][0][3], fb[0][2], fb[0][3]);
#pragma unroll
        for (int ks = 1; ks < 4; ++ks)
          mma_s4_m16n8k64_acc(d0, d1, d2, d3, fa[mi][ks][0], fa[mi][ks][1], fa[mi][ks][2], fa[mi][ks][3], fb[ks][2], fb[ks][3]);
        const int r0 = wm * 64 + mi * 16 + gid;
        const __half2 h2_inv64 = __float2half2_rn(1.f / 64.f);
        const __half2 s01 = __hmul2(__hmul2(i32x2_to_h2(d0, d1), h2_inv64), sw1);
        const __half2 s23 = __hmul2(__hmul2(i32x2_to_h2(d2, d3), h2_inv64), sw1);
        acc_h2[mi][n1][0] = __hfma2(s01, __half2half2(buf.sA[r0]), acc_h2[mi][n1][0]);
        acc_h2[mi][n1][1] = __hfma2(s23, __half2half2(buf.sA[r0 + 8]), acc_h2[mi][n1][1]);
      }
    }
    if (kt + 1 < num_k_tiles) cp_async_wait<0>();
    __syncthreads();
  }

  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float2 f01 = __half22float2(acc_h2[mi][ni][0]);
      const float2 f23 = __half22float2(acc_h2[mi][ni][1]);
      acc[mi][ni][0] = f01.x * 64.f; acc[mi][ni][1] = f01.y * 64.f;
      acc[mi][ni][2] = f23.x * 64.f; acc[mi][ni][3] = f23.y * 64.f;
    }
  }

  // Fused BF16 SVD epilogue (T[256, r] @ Lup[128, r]^T). Fast path for r=32 halves cp.async traffic.
  if (a.rank > 0 && a.lora_t != nullptr && a.lora_up != nullptr) {
    std::uint8_t* sT_ptr = reinterpret_cast<std::uint8_t*>(sm.svd.T);
    std::uint8_t* sL_ptr = reinterpret_cast<std::uint8_t*>(sm.svd.Lup);
    auto run_svd_mma = [&](int k_steps) {
#pragma unroll 1
      for (int ks = 0; ks < k_steps; ++ks) {
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          int b_base;
          if constexpr (Epilogue == EpilogueKind::DualSwiGLU)
            b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
          else
            b_base = wn * 64 + ni2 * 16;
          const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          const int bc = ks * 2 + ((lane >> 3) & 1);
          std::uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, sL_ptr + swizzle128_offset(br, bc));
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            std::uint32_t a0, a1, a2, a3;
            const int r = wm * 64 + mi * 16 + (lane & 15);
            const int c = ks * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, sT_ptr + swizzle128_offset(r, c));
            mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3], a0, a1, a2, a3, b0_1, b1_1);
          }
        }
      }
    };

    if (a.rank == 32) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int row = idx >> 2, chunk = idx & 3;
        const int g_row = bm + row;
        cp_async_cg_16(sT_ptr + swizzle128_offset(row, chunk),
                       a.lora_t + std::size_t(min(g_row, a.M - 1)) * 32 + chunk * 8, g_row < a.M);
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int row = idx >> 2, chunk = idx & 3;
        const int g_row = global_n_row(row);
        cp_async_cg_16(sL_ptr + swizzle128_offset(row, chunk),
                       a.lora_up + std::size_t(min(g_row, a.N - 1)) * 32 + chunk * 8, valid_n_row(row));
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      run_svd_mma(2);
      __syncthreads();
    } else {
      for (int r0 = 0; r0 < a.rank; r0 += kRankTile) {
        const int r_rem = min(kRankTile, a.rank - r0);
        const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll 1
        for (int it = 0; it < 8; ++it) {
          const int idx = tid + it * 256;
          const int row = idx >> 3, chunk = idx & 7;
          const int g_row = bm + row;
          const bool pred = (g_row < a.M) && (chunk < r_chunks);
          cp_async_cg_16(sT_ptr + swizzle128_offset(row, chunk),
                         a.lora_t + std::size_t(min(g_row, a.M - 1)) * a.rank + (pred ? r0 + chunk * 8 : 0), pred);
        }
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
          const int idx = tid + it * 256;
          const int row = idx >> 3, chunk = idx & 7;
          const int g_row = global_n_row(row);
          const bool pred = valid_n_row(row) && (chunk < r_chunks);
          cp_async_cg_16(sL_ptr + swizzle128_offset(row, chunk),
                         a.lora_up + std::size_t(min(g_row, a.N - 1)) * a.rank + (pred ? r0 + chunk * 8 : 0), pred);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        run_svd_mma((r_rem + 15) >> 4);
        __syncthreads();
      }
    }
  }

  if constexpr (Epilogue == EpilogueKind::DualSwiGLU) {
    constexpr int kLD = 72;
    __nv_bfloat16* sC = sm.epi.plain;
    const int n_out = N_half;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
        const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
        const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
        const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
        const int c = wn * 32 + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 3, c = (idx & 7) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row < a.M && g_col < n_out)
        *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * n_out + g_col) = *reinterpret_cast<const uint4*>(sC + r * kLD + c);
    }
  } else {
    constexpr int kLD = kBN256 + 8;
    __nv_bfloat16* sC = sm.epi.plain;
    const int warp_n = bn + wn * 64;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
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
    __syncthreads();
#pragma unroll 1
    for (int it = 0; it < 16; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 4, c = (idx & 15) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row >= a.M || g_col >= a.N) continue;
      if constexpr (Epilogue == EpilogueKind::Plain) {
        *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * a.N + g_col) = *reinterpret_cast<const uint4*>(sC + r * kLD + c);
      } else {
        const int h_row = a.gate.begin + g_row;
        const int mod = find_mod(a.gate.ranges, a.gate.count, h_row);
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
  }
}

template <EpilogueKind Epilogue, bool HasBias>
void dispatch_gemm_256(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  static std::atomic<std::uint64_t> smem_configured_mask{0};
  const int dev = configure_smem(gemm_int4_g256_kernel<Epilogue, HasBias>, kSmemBytes256, smem_configured_mask);
  const int m_tiles = (x.rows + kBM256 - 1) / kBM256;
  const int n_tiles = (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 63) / 64) : ((w.rows + kBN256 - 1) / kBN256);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;
  Gemm256Args args{static_cast<const std::uint8_t*>(x.codes), x.group_scale, x.lora_t,
                   static_cast<const std::uint8_t*>(w.codes), w.w_scale, w.lora_up, w.bias, y, gate,
                   x.rows, w.rows, w.cols, x.scale_stride, w.rank, use_n_serpentine_swizzle(dev)};
  gemm_int4_g256_kernel<Epilogue, HasBias><<<grid, 256, kSmemBytes256, stream>>>(args);
  CUDA_CHECK(cudaGetLastError());
}

template <EpilogueKind Epilogue, int GroupSize, bool HasBias>
void dispatch_gemm_impl(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  static std::atomic<std::uint64_t> smem_configured_mask{0};
  const int dev = configure_smem(gemm_int4_kernel<Epilogue, GroupSize, HasBias>, kSmemBytes, smem_configured_mask);
  const int m_tiles = (x.rows + kBM - 1) / kBM;
  const int n_tiles = (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 63) / 64) : ((w.rows + kBN - 1) / kBN);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  gemm_int4_kernel<Epilogue, GroupSize, HasBias><<<grid, kThreads, kSmemBytes, stream>>>(
      static_cast<const std::uint8_t*>(x.codes), x.group_scale, x.lora_t,
      static_cast<const std::uint8_t*>(w.codes), w.w_scale, w.lora_up, w.bias, y, gate, x.rows, w.rows, w.cols,
      x.scale_stride, w.rank, use_n_serpentine_swizzle(dev));
  CUDA_CHECK(cudaGetLastError());
}

template <EpilogueKind Epilogue, int GroupSize>
void dispatch_gemm_group(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if constexpr (Epilogue != EpilogueKind::DualSwiGLU) {
    if (w.bias != nullptr) {
      dispatch_gemm_impl<Epilogue, GroupSize, true>(x, w, y, gate, stream);
      return;
    }
  }
  dispatch_gemm_impl<Epilogue, GroupSize, false>(x, w, y, gate, stream);
}

}

namespace detail {

bool use_n_serpentine_swizzle(int dev) {
  static std::atomic<std::uint64_t> queried_mask{0};
  static std::atomic<std::uint64_t> small_l2_mask{0};
  if (dev < 0 || dev >= 64) return false;
  const std::uint64_t bit = 1ull << dev;
  if ((queried_mask.load(std::memory_order_acquire) & bit) == 0) {
    int l2 = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    if (l2 < (32 << 20)) small_l2_mask.fetch_or(bit, std::memory_order_relaxed);
    queried_mask.fetch_or(bit, std::memory_order_release);
  }
  return (small_l2_mask.load(std::memory_order_acquire) & bit) != 0;
}

void run_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t, cudaStream_t stream) {
  if (w.rank <= 0 || w.lora_down == nullptr || rows <= 0) return;
  dense_gemm(DenseGemm{.w = w.lora_down, .x = x_bf16, .y = lora_t, .m = rows, .n = w.rank, .k = w.cols,
                       .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F}, stream);
}

template <EpilogueKind Epilogue>
void launch_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::runtime_error("int4 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.rows == 0 || w.rows == 0) return;
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (w.cols % grp != 0)
    throw std::runtime_error("int4 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by " + std::to_string(grp));
  const int n_align = (Epilogue == EpilogueKind::DualSwiGLU) ? 16 : 8;
  if (w.rows % n_align != 0)
    throw std::runtime_error("int4 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by " + std::to_string(n_align));
  if (w.rank % 8 != 0)
    throw std::runtime_error("int4 gemm: rank (" + std::to_string(w.rank) + ") must be divisible by 8");
  if (grp == 256) {
    if constexpr (Epilogue != EpilogueKind::DualSwiGLU) { if (w.bias != nullptr) { dispatch_gemm_256<Epilogue, true>(x, w, y, gate, stream); return; } }
    dispatch_gemm_256<Epilogue, false>(x, w, y, gate, stream);
  } else if (grp == 128)
    dispatch_gemm_group<Epilogue, 128>(x, w, y, gate, stream);
  else
    dispatch_gemm_group<Epilogue, 64>(x, w, y, gate, stream);
}

template void launch_gemm<EpilogueKind::Plain>(const Coded&, const Weight&, __nv_bfloat16*, Gate, cudaStream_t);
template void launch_gemm<EpilogueKind::Gate>(const Coded&, const Weight&, __nv_bfloat16*, Gate, cudaStream_t);
template void launch_gemm<EpilogueKind::DualSwiGLU>(const Coded&, const Weight&, __nv_bfloat16*, Gate, cudaStream_t);

}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  detail::launch_gemm<detail::EpilogueKind::Plain>(x, w, y, Gate{}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  detail::launch_gemm<detail::EpilogueKind::Gate>(x, w, nullptr, gate, stream);
}

}

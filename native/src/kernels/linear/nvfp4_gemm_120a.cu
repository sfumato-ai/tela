#include "core/check.h"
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
constexpr int kBN = 128;
constexpr int kBK = 64;
constexpr int kBKBytes = kBK / 2;
constexpr int kBKSfs = kBK / k_block_elems;
constexpr int kStages = 3;
constexpr int kThreads = 256;

struct SmemMain {
  alignas(128) std::uint8_t A[kStages][kBM * kBKBytes];
  alignas(128) std::uint8_t B[kStages][kBN * kBKBytes];
  alignas(128) std::uint32_t sA[kStages][kBM];
  alignas(128) std::uint32_t sB[kStages][kBN];
};

struct SmemEpilogue {
  alignas(128) __nv_bfloat16 buf[64 * (kBN + 8)];
};

union SmemUnion {
  SmemMain main;
  SmemEpilogue epi;
};

constexpr std::size_t kSmemBytes = sizeof(SmemUnion);
static_assert(kSmemBytes == 27648 && kSmemBytes <= 49152);

struct GemmArgs {
  const std::uint8_t* q_x;
  const std::uint8_t* s_x;
  const float* x_scale_2;
  const std::uint8_t* q_w;
  const std::uint8_t* s_w;
  const float* w_scale_2;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K;
};

__device__ __forceinline__ int swizzle32_offset(int row, int chunk) {
  return (row * 2 + (chunk ^ ((row >> 2) & 1))) * 16;
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_cg_16_l2(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ std::size_t wide_off(int row, int stride, int col) {
  std::size_t out;
  asm("mad.wide.u32 %0, %1, %2, %3;"
      : "=l"(out)
      : "r"(std::uint32_t(row)), "r"(std::uint32_t(stride)), "l"(std::size_t(col)));
  return out;
}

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

template <bool IsDualSwiGLU>
__device__ __forceinline__ int map_n_row(int bn, int n_half, int r) {
  if constexpr (IsDualSwiGLU) return (r < 64) ? (bn + r) : (n_half + bn + (r - 64));
  else return bn + r;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ bool valid_n_row(int bn, int N, int n_half, int r) {
  if constexpr (IsDualSwiGLU) return (r < 64) ? (bn + r < n_half) : (bn + (r - 64) < n_half);
  else return (bn + r) < N;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ int warp_n_base(int wn, int ni) {
  if constexpr (IsDualSwiGLU) return (ni < 2) ? (wn * 16 + ni * 8) : (64 + wn * 16 + (ni - 2) * 8);
  else return wn * 32 + ni * 8;
}

template <EpilogueKind Epilogue, bool HasBias>
__global__ void __launch_bounds__(kThreads, 2) nvfp4_gemm_kernel(GemmArgs a) {
  constexpr bool kDual = (Epilogue == EpilogueKind::DualSwiGLU);
  __shared__ SmemUnion sm;

  const int n_half = a.N >> 1;
  const int n_tiles = kDual ? ((n_half + 63) / 64) : ((a.N + kBN - 1) / kBN);
  const int m_tiles = (a.M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  int4::detail::map_cta_swizzle(blockIdx.x, m_tiles, n_tiles, true, tile_m, tile_n);

  const int bm = tile_m * kBM;
  const int bn = kDual ? (tile_n * 64) : (tile_n * kBN);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int k_bytes = a.K >> 1;
  const int k_blocks = a.K / k_block_elems;
  const int num_k_tiles = a.K / kBK;

  const int ld_row = tid >> 1;
  const int ld_chunk = tid & 1;
  const int ld_sm_off = swizzle32_offset(ld_row, ld_chunk);
  const bool a_valid = (bm + ld_row) < a.M;
  const int a_grow = min(bm + ld_row, a.M - 1);
  const bool b_valid = valid_n_row<kDual>(bn, a.N, n_half, ld_row);
  const int b_grow = min(map_n_row<kDual>(bn, n_half, ld_row), a.N - 1);

  const bool is_sf_a = tid < kBM;
  const int sf_row = is_sf_a ? tid : (tid - kBM);
  const bool sf_valid = is_sf_a ? ((bm + sf_row) < a.M) : valid_n_row<kDual>(bn, a.N, n_half, sf_row);
  const int sf_grow = is_sf_a ? min(bm + sf_row, a.M - 1) : min(map_n_row<kDual>(bn, n_half, sf_row), a.N - 1);

  auto issue_tile = [&](int kt, int st) {
    const int k_byte_off = kt * kBKBytes + ld_chunk * 16;
    cp_async_cg_16_l2(sm.main.A[st] + ld_sm_off, a.q_x + wide_off(a_grow, k_bytes, k_byte_off), a_valid);
    cp_async_cg_16_l2(sm.main.B[st] + ld_sm_off, a.q_w + wide_off(b_grow, k_bytes, k_byte_off), b_valid);
    const int sf_col = kt * kBKSfs;
    if (is_sf_a)
      cp_async_ca_4(&sm.main.sA[st][sf_row], a.s_x + wide_off(sf_grow, k_blocks, sf_col), sf_valid);
    else
      cp_async_ca_4(&sm.main.sB[st][sf_row], a.s_w + wide_off(sf_grow, k_blocks, sf_col), sf_valid);
    int4::detail::cp_async_commit();
  };

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  issue_tile(0, 0);
  if (num_k_tiles > 1) issue_tile(1, 1);
  else int4::detail::cp_async_commit();
  int4::detail::cp_async_wait<1>();
  __syncthreads();

  const int a_off0 = swizzle32_offset(wm * 64 + (lane & 15), lane >> 4);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);
  const int b_row_in_16 = (lane & 7) + ((lane & 16) >> 1);
  const int b_chunk = (lane >> 3) & 1;

  int st = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_nxt = (st == 2) ? 0 : (st + 1);
    const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
    if (kt + 2 < num_k_tiles) issue_tile(kt + 2, st_iss);
    else int4::detail::cp_async_commit();

    std::uint32_t fa[4][4];
    std::uint32_t sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sm.main.A[st] + a_off0 + mi * 512);
      sfa[mi] = sm.main.sA[st][wm * 64 + mi * 16 + sfa_lane];
    }

#pragma unroll
    for (int ni2 = 0; ni2 < 2; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
      const int b_base = warp_n_base<kDual>(wn, n0);
      std::uint32_t fb00, fb10, fb01, fb11;
      int4::detail::ldmatrix_x4(fb00, fb10, fb01, fb11,
                                sm.main.B[st] + swizzle32_offset(b_base + b_row_in_16, b_chunk));
      const std::uint32_t sfb0 = sm.main.sB[st][b_base + sfb_lane];
      const std::uint32_t sfb1 = sm.main.sB[st][b_base + 8 + sfb_lane];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_nvfp4_m16n8k64(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb00, fb10, sfa[mi], sfb0);
        mma_nvfp4_m16n8k64(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                           fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb01, fb11, sfa[mi], sfb1);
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
    constexpr int kLD = 72;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if (wm == half_m) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = mi * 16 + gid;
          const int r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
            const float o0 = swiglu(acc[mi][ni][0] * sc0[mi], acc[mi][ni + 2][0] * sc0[mi]);
            const float o1 = swiglu(acc[mi][ni][1] * sc0[mi], acc[mi][ni + 2][1] * sc0[mi]);
            const float o2 = swiglu(acc[mi][ni][2] * sc1[mi], acc[mi][ni + 2][2] * sc1[mi]);
            const float o3 = swiglu(acc[mi][ni][3] * sc1[mi], acc[mi][ni + 2][3] * sc1[mi]);
            const int c = wn * 16 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(o0, o1);
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(o2, o3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * kThreads;
        const int r = idx >> 3;
        const int c = (idx & 7) * 8;
        const int g_row = bm + half_m * 64 + r;
        const int g_col = bn + c;
        if (g_row < a.M && g_col < n_half) {
          *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * n_half + g_col) =
              *reinterpret_cast<const uint4*>(sC + r * kLD + c);
        }
      }
      if (half_m == 0) __syncthreads();
    }
  } else {
    constexpr int kLD = kBN + 8;
    const int warp_n = bn + wn * 32;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if (wm == half_m) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = mi * 16 + gid;
          const int r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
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
            const int c = wn * 32 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(v2, v3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * kThreads;
        const int r = idx >> 4;
        const int c = (idx & 15) * 8;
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
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  const int m_tiles = (x.rows + kBM - 1) / kBM;
  const int n_tiles =
      (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 63) / 64) : ((w.rows + kBN - 1) / kBN);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  GemmArgs args{
      static_cast<const std::uint8_t*>(x.codes), x.block_scale, x.scale,
      static_cast<const std::uint8_t*>(w.codes), w.block_scale, w.scale,
      w.bias, y, gate, x.rows, w.rows, w.cols,
  };
  nvfp4_gemm_kernel<Epilogue, HasBias><<<grid, kThreads, 0, stream>>>(args);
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
  if (epilogue == EpilogueKind::DualSwiGLU && w.bias)
    throw std::invalid_argument("nvfp4 gemm: DualSwiGLU does not support bias");
  if (x.rows == 0 || w.rows == 0) return;
  if (w.cols % kBK != 0)
    throw std::runtime_error("nvfp4 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by 64");
  if (w.rows % 8 != 0)
    throw std::runtime_error("nvfp4 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by 8");
  if (!x.codes || !x.block_scale || !x.scale || !w.codes || !w.block_scale || !w.scale)
    throw std::invalid_argument("nvfp4 gemm: null operand or scale pointer");
  if (!is_aligned_16(x.codes) || !is_aligned_16(w.codes))
    throw std::invalid_argument("nvfp4 gemm: operand codes must be 16-byte aligned");
  if (epilogue == EpilogueKind::Gate) {
    if (!gate.h || !gate.table || !gate.ranges || gate.count < 0 || gate.begin < 0 || (gate.stride % 8) != 0)
      throw std::invalid_argument("nvfp4 gemm: invalid gate epilogue arguments");
    if (!is_aligned_16(gate.h) || !is_aligned_16(gate.table))
      throw std::invalid_argument("nvfp4 gemm: gate h and table must be 16-byte aligned");
    if (w.bias) launch_typed<EpilogueKind::Gate, true>(x, w, y, gate, stream);
    else launch_typed<EpilogueKind::Gate, false>(x, w, y, gate, stream);
  } else {
    if (!y) throw std::invalid_argument("nvfp4 gemm: null output pointer");
    if (!is_aligned_16(y)) throw std::invalid_argument("nvfp4 gemm: output y must be 16-byte aligned");
    if (epilogue == EpilogueKind::DualSwiGLU) {
      if ((w.rows % 16) != 0)
        throw std::runtime_error("nvfp4 gemm: DualSwiGLU rows (" + std::to_string(w.rows) + ") must be divisible by 16");
      launch_typed<EpilogueKind::DualSwiGLU, false>(x, w, y, gate, stream);
    } else {
      if (w.bias) launch_typed<EpilogueKind::Plain, true>(x, w, y, gate, stream);
      else launch_typed<EpilogueKind::Plain, false>(x, w, y, gate, stream);
    }
  }
}

}

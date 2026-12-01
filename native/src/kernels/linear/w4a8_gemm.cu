// Native PTX s8xs4 W4A8 GEMM (128x256x64 CTA, 59.6 KB SMEM <= 64 KB carveout, interleaved unpack, overlapped HFMA2 rescale).
#include "kernels/linear/int4_common.cuh"

#include <atomic>
#include <stdexcept>
#include <string>

namespace h3::linear::w4a8 {
namespace {

using namespace detail;

struct SmemSvd {
  alignas(128) __nv_bfloat16 T[kBM * kRankTile];    // 16,384 B
  alignas(128) __nv_bfloat16 Lup[kBN * kRankTile];  // 32,768 B
};

struct SmemEpilogue {
  // 2-pass 64-row plain/gate staging (33,792 B) and 1-pass DualSwiGLU (34,816 B) keep SmemUnion <= 64 KB.
  alignas(128) __nv_bfloat16 buf[kBM * 136];  // 34,816 B
};

union SmemUnion {
  SmemMain main;
  SmemSvd svd;
  SmemEpilogue epi;
};

constexpr std::size_t kSmemBytes = sizeof(SmemUnion);
static_assert(kSmemBytes == 59648 && kSmemBytes <= 65536);

struct GemmArgs {
  const std::int8_t* q_x;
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

template <bool IsDualSwiGLU>
__device__ __forceinline__ void add_svd_generic(SmemSvd& svd, const __nv_bfloat16* lora_t, const __nv_bfloat16* lora_up,
                                                int M, int N, int bm, int bn, int rank, float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int n_half = N >> 1;
  auto* sT = reinterpret_cast<std::uint8_t*>(svd.T);
  auto* sL = reinterpret_cast<std::uint8_t*>(svd.Lup);

  for (int r0 = 0; r0 < rank; r0 += kRankTile) {
    const int r_rem = min(kRankTile, rank - r0);
    const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads, row = idx >> 3, chunk = idx & 7;
      const int g_row = bm + row;
      const bool pred = (g_row < M) && (chunk < r_chunks);
      cp_async_cg_16(sT + swizzle128_offset(row, chunk),
                     lora_t + std::size_t(min(g_row, M - 1)) * rank + (pred ? r0 + chunk * 8 : 0), pred);
    }
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads, row = idx >> 3, chunk = idx & 7;
      const int g_row = map_n_row<IsDualSwiGLU>(bn, n_half, row);
      const bool pred = valid_n_row<IsDualSwiGLU>(bn, N, n_half, row) && (chunk < r_chunks);
      cp_async_cg_16(sL + swizzle128_offset(row, chunk),
                     lora_up + std::size_t(min(g_row, N - 1)) * rank + (pred ? r0 + chunk * 8 : 0), pred);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int k_steps = (r_rem + 15) >> 4;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      std::uint32_t ta[4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int ra = wm * 64 + mi * 16 + (lane & 15);
        ldmatrix_x4(ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], sT + swizzle128_offset(ra, ks * 2 + (lane >> 4)));
      }
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int b_base = warp_n_base<IsDualSwiGLU>(wn, ni2 * 2);
        const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t lb00, lb10, lb01, lb11;
        ldmatrix_x4(lb00, lb10, lb01, lb11, sL + swizzle128_offset(br, ks * 2 + ((lane >> 3) & 1)));
        const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                            ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb00, lb10);
          mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                            ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb01, lb11);
        }
      }
    }
    __syncthreads();
  }
}

template <EpilogueKind Epilogue, int GroupSize, bool HasBias = false>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(GemmArgs a) {
  constexpr bool kDual = (Epilogue == EpilogueKind::DualSwiGLU);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = kDual ? ((n_half + 127) / 128) : ((a.N + kBN - 1) / kBN);
  const int m_tiles = (a.M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  map_cta(blockIdx.x, m_tiles, n_tiles, a.n_serpentine, tile_m, tile_n);

  const int bm = tile_m * kBM;
  const int bn = kDual ? (tile_n * 128) : (tile_n * kBN);

  float acc[4][8][4];
  run_mainloop<kDual, GroupSize>(sm.main, a.q_x, a.s_x, a.q_w, a.w_scale, a.M, a.N, a.K, a.s_x_stride, bm, bn, acc);

  if (a.rank > 0 && a.lora_t != nullptr && a.lora_up != nullptr) {
    if (a.rank == 32) add_svd_r32<kDual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);
    else add_svd_generic<kDual>(sm.svd, a.lora_t, a.lora_up, a.M, a.N, bm, bn, a.rank, acc);
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int gid = lane >> 2, t4 = lane & 3;
  __nv_bfloat16* sC = sm.epi.buf;

  if constexpr (kDual) {
    constexpr int kLD = 136;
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
      const int idx = tid + it * kThreads, r = idx >> 4, c = (idx & 15) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row < a.M && g_col < n_half)
        *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * n_half + g_col) =
            *reinterpret_cast<const uint4*>(sC + r * kLD + c);
    }
  } else {
    constexpr int kLD = kBN + 8;
    const int warp_n = bn + wn * 64;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if (wm == half_m) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = mi * 16 + gid, r1 = r0 + 8;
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
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * kThreads, r = idx >> 5, c = (idx & 31) * 8;
        const int g_row = bm + half_m * 64 + r, g_col = bn + c;
        if (g_row >= a.M || g_col >= a.N) continue;
        if constexpr (Epilogue == EpilogueKind::Plain) {
          *reinterpret_cast<uint4*>(a.y + std::size_t(g_row) * a.N + g_col) =
              *reinterpret_cast<const uint4*>(sC + r * kLD + c);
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
      if (half_m == 0) __syncthreads();
    }
  }
}

template <EpilogueKind Epilogue, int GroupSize, bool HasBias>
void dispatch_impl(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  static std::atomic<std::uint64_t> smem_mask{0};
  const int dev = configure_smem(gemm_kernel<Epilogue, GroupSize, HasBias>, kSmemBytes, smem_mask);
  const int m_tiles = (x.rows + kBM - 1) / kBM;
  const int n_tiles =
      (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 127) / 128) : ((w.rows + kBN - 1) / kBN);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  GemmArgs args{static_cast<const std::int8_t*>(x.codes), x.group_scale, x.lora_t,
                static_cast<const std::uint8_t*>(w.codes), w.w_scale, w.lora_up, w.bias, y, gate,
                x.rows, w.rows, w.cols, x.scale_stride, w.rank, use_n_serpentine_swizzle(dev)};
  gemm_kernel<Epilogue, GroupSize, HasBias><<<grid, kThreads, kSmemBytes, stream>>>(args);
  CUDA_CHECK(cudaGetLastError());
}

template <EpilogueKind Epilogue, int GroupSize>
void dispatch_group(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if constexpr (Epilogue != EpilogueKind::DualSwiGLU) {
    if (w.bias != nullptr) {
      dispatch_impl<Epilogue, GroupSize, true>(x, w, y, gate, stream);
      return;
    }
  }
  dispatch_impl<Epilogue, GroupSize, false>(x, w, y, gate, stream);
}

template <EpilogueKind Epilogue>
void launch_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::runtime_error("w4a8 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.rows == 0 || w.rows == 0) return;
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (w.cols % grp != 0)
    throw std::runtime_error("w4a8 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by " +
                             std::to_string(grp));
  const int n_align = (Epilogue == EpilogueKind::DualSwiGLU) ? 16 : 8;
  if (w.rows % n_align != 0)
    throw std::runtime_error("w4a8 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by " +
                             std::to_string(n_align));
  if (w.rank % 8 != 0)
    throw std::runtime_error("w4a8 gemm: rank (" + std::to_string(w.rank) + ") must be divisible by 8");

  if (grp == 256) dispatch_group<Epilogue, 256>(x, w, y, gate, stream);
  else if (grp == 128) dispatch_group<Epilogue, 128>(x, w, y, gate, stream);
  else dispatch_group<Epilogue, 64>(x, w, y, gate, stream);
}

}  // namespace

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_gemm<EpilogueKind::Plain>(x, w, y, Gate{}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  launch_gemm<EpilogueKind::Gate>(x, w, nullptr, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_gemm<EpilogueKind::DualSwiGLU>(x, w, y, Gate{}, stream);
}

}  // namespace h3::linear::w4a8

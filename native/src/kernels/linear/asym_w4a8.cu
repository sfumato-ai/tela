#include "kernels/linear/asym_w4a8.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/asym_w4a8_device.cuh"
#include "kernels/linear/convrot.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::linear::asym_w4a8 {
namespace {

constexpr int k_tn = 64;
constexpr int k_bk = 32;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;

__global__ void __launch_bounds__(256)
dequant_bf16_kernel(const std::uint8_t* __restrict__ codes, const float* __restrict__ codebook,
                    const float* __restrict__ s_channel, const std::uint8_t* __restrict__ s_rel,
                    __nv_bfloat16* __restrict__ out, int rows, int cols, int group_size) {
  __shared__ float sh_cb[k_codebook_size];
  if (threadIdx.x < k_codebook_size) sh_cb[threadIdx.x] = codebook[threadIdx.x];
  __syncthreads();

  const std::int64_t g16 = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int g16_per_row = cols >> 4;
  const std::int64_t total_g16 = static_cast<std::int64_t>(rows) * g16_per_row;
  if (g16 >= total_g16) return;

  const int r = static_cast<int>(g16 / g16_per_row);
  const int c16 = static_cast<int>(g16 - static_cast<std::int64_t>(r) * g16_per_row);
  const int k0 = c16 << 4;
  const int s_rel_cols = cols / group_size;
  const float sr = decode_e4m3fn_f32(s_rel[static_cast<std::size_t>(r) * s_rel_cols + k0 / group_size]);
  const uint2 raw = *reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(r) * (cols >> 1) + (k0 >> 1));
  auto* dst = reinterpret_cast<uint4*>(out + static_cast<std::size_t>(r) * cols + k0);
  unpack_group16_pack<false, true>(raw, sh_cb, sr, dst[0], dst[1], s_channel[r]);
}

template <int kTm>
__global__ void __launch_bounds__(k_threads, 2)
asym_w4a8_gemm_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
                      const float* __restrict__ codebook, const float* __restrict__ s_channel,
                      const std::uint8_t* __restrict__ s_rel, __nv_bfloat16* __restrict__ y, int m, int n, int k,
                      int group_size) {
  static_assert(kTm == 16 || kTm == 64);
  constexpr int k_warps_m = (kTm == 16) ? 1 : 2;
  constexpr int k_warps_n = k_warps / k_warps_m;
  constexpr int k_mt = (kTm / k_warps_m) / 16;
  constexpr int k_nt = (k_tn / k_warps_n) / 8;

  __shared__ __align__(128) uint4 sA[2][kTm * 4];
  __shared__ __align__(128) uint4 sB[2][k_tn * 4];
  __shared__ float sh_cb[k_codebook_size];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < k_codebook_size) sh_cb[tid] = codebook[tid];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / k_warps_n;
  const int wn = warp % k_warps_n;
  const int m0 = static_cast<int>(blockIdx.y) * kTm;
  const int n0 = static_cast<int>(blockIdx.x) * k_tn;
  if (m0 >= m || n0 >= n) return;

  const int k_steps = k / k_bk;
  const int half_k = k >> 1;
  const int s_rel_cols = k / group_size;

  const int a_chunks = kTm * 4;
  const int b_row = tid >> 1;
  const int b_half = tid & 1;
  const int gn_load = n0 + b_row;
  const bool b_valid = gn_load < n;
  const std::uint8_t* w_row_ptr = b_valid ? (codes + static_cast<std::size_t>(gn_load) * half_k) : nullptr;
  const std::uint8_t* s_row_ptr = b_valid ? (s_rel + static_cast<std::size_t>(gn_load) * s_rel_cols) : nullptr;

  auto load_stage = [&](int stage, int ks) {
    const int k0 = ks * k_bk;
#pragma unroll
    for (int idx = tid; idx < a_chunks; idx += k_threads) {
      const int ar = idx >> 2;
      const int ac = idx & 3;
      const int gm = m0 + ar;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < m) {
        v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(gm) * k + k0 + (ac << 3));
      }
      sA[stage][swizzle64_chunk(ar, ac)] = v;
    }

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
    if (b_valid) {
      const int kb = k0 + (b_half << 4);
      const float sr = decode_e4m3fn_f32(s_row_ptr[kb / group_size]);
      const uint2 raw = *reinterpret_cast<const uint2*>(w_row_ptr + (kb >> 1));
      unpack_group16_pack<false>(raw, sh_cb, sr, q0, q1);
    }
    sB[stage][swizzle64_chunk(b_row, b_half * 2 + 0)] = q0;
    sB[stage][swizzle64_chunk(b_row, b_half * 2 + 1)] = q1;
  };

  float acc[k_mt][k_nt][4];
#pragma unroll
  for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
    for (int nt = 0; nt < k_nt; ++nt) {
      acc[mt][nt][0] = 0.0f;
      acc[mt][nt][1] = 0.0f;
      acc[mt][nt][2] = 0.0f;
      acc[mt][nt][3] = 0.0f;
    }
  }

  load_stage(0, 0);
  __syncthreads();

#pragma unroll 1
  for (int ks = 0; ks < k_steps; ++ks) {
    const int cur = ks & 1;
    const std::uint32_t a_base = kernels::smem_addr(&sA[cur][0]);
    const std::uint32_t b_base = kernels::smem_addr(&sB[cur][0]);

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k_chunk = kk * 2;
      std::uint32_t a_frag[k_mt][4];
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r = wm * (k_mt * 16) + mt * 16 + (lane & 15);
        const int c = k_chunk + (lane >> 4);
        kernels::ldmatrix_x4(a_frag[mt], a_base + swizzle64_chunk(r, c) * 16u);
      }
#pragma unroll
      for (int np = 0; np < k_nt / 2; ++np) {
        const int br = wn * (k_nt * 8) + np * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int bc = k_chunk + ((lane >> 3) & 1);
        std::uint32_t b_frag[4];
        kernels::ldmatrix_x4(b_frag, b_base + swizzle64_chunk(br, bc) * 16u);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          kernels::mma_m16n8k16_bf16(acc[mt][2 * np + 0], a_frag[mt], b_frag[0], b_frag[1]);
          kernels::mma_m16n8k16_bf16(acc[mt][2 * np + 1], a_frag[mt], b_frag[2], b_frag[3]);
        }
      }
    }

    if (ks + 1 < k_steps) {
      load_stage(cur ^ 1, ks + 1);
      __syncthreads();
    }
  }

  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;
#pragma unroll
  for (int nt = 0; nt < k_nt; ++nt) {
    const int gn0 = n0 + wn * (k_nt * 8) + nt * 8 + c2;
    if (gn0 >= n) continue;
    const float sc0 = s_channel[gn0];
    const float sc1 = (gn0 + 1 < n) ? s_channel[gn0 + 1] : 0.0f;
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
      const int gm0 = m0 + wm * (k_mt * 16) + mt * 16 + grp;
      const int gm1 = gm0 + 8;
      if (gm0 < m) {
        y[static_cast<std::size_t>(gm0) * n + gn0] = __float2bfloat16_rn(acc[mt][nt][0] * sc0);
        if (gn0 + 1 < n) {
          y[static_cast<std::size_t>(gm0) * n + gn0 + 1] = __float2bfloat16_rn(acc[mt][nt][1] * sc1);
        }
      }
      if (gm1 < m) {
        y[static_cast<std::size_t>(gm1) * n + gn0] = __float2bfloat16_rn(acc[mt][nt][2] * sc0);
        if (gn0 + 1 < n) {
          y[static_cast<std::size_t>(gm1) * n + gn0 + 1] = __float2bfloat16_rn(acc[mt][nt][3] * sc1);
        }
      }
    }
  }
}

void validate_weight(const Weight& w, const char* tag) {
  TELA_CHECK(w.rows > 0 && w.cols > 0 && (w.cols % 32) == 0,
             std::string(tag) + ": rows must be > 0 and cols a positive multiple of 32");
  TELA_CHECK(w.group_size > 0 && (w.group_size % 16) == 0 && (w.cols % w.group_size) == 0,
             std::string(tag) + ": group_size must be a positive multiple of 16 dividing cols");
  TELA_CHECK(w.convrot_groupsize == 0 ||
                 (w.convrot_groupsize == convrot::k_group_size && (w.cols % convrot::k_group_size) == 0),
             std::string(tag) + ": convrot_groupsize must be 0 or 256 (dividing cols)");
  TELA_CHECK(w.codes != nullptr && w.codebook != nullptr && w.s_channel != nullptr && w.s_rel != nullptr,
             std::string(tag) + ": null weight pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(w.codes) & 7u) == 0u,
             std::string(tag) + ": codes must be 8-byte aligned");
}

}  // namespace

std::size_t workspace_bytes(int m, const Weight& w) noexcept {
  if (m <= 0 || w.cols <= 0 || w.convrot_groupsize == 0) return 0;
  return tela::round_up(static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16),
                        std::size_t{256});
}

void dequantize_bf16(const Weight& w, __nv_bfloat16* out, cudaStream_t stream) {
  validate_weight(w, "asym_w4a8::dequantize_bf16");
  TELA_CHECK(out != nullptr && kernels::is_aligned16(out),
             "asym_w4a8::dequantize_bf16: out must be non-null and 16-byte aligned");
  const std::int64_t total_g16 = static_cast<std::int64_t>(w.rows) * (w.cols >> 4);
  const unsigned grid = static_cast<unsigned>(tela::div_up(total_g16, std::int64_t{256}));
  dequant_bf16_kernel<<<grid, 256, 0, stream>>>(w.codes, w.codebook, w.s_channel, w.s_rel, out, w.rows, w.cols,
                                                w.group_size);
  CUDA_CHECK(cudaGetLastError());
}

void multiply(const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y, void* workspace,
              std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(m >= 0, "asym_w4a8::multiply: negative m");
  validate_weight(w, "asym_w4a8::multiply");
  if (m == 0) return;
  TELA_CHECK(x != nullptr && y != nullptr, "asym_w4a8::multiply: null x or y");
  TELA_CHECK(kernels::is_aligned16(x), "asym_w4a8::multiply: x must be 16-byte aligned");
  const std::size_t x_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16);
  const std::size_t y_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(w.rows) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(x, x_bytes, y, y_bytes), "asym_w4a8::multiply: x overlaps y");

  const __nv_bfloat16* x_in = x;
  if (w.convrot_groupsize == convrot::k_group_size) {
    const std::size_t need = workspace_bytes(m, w);
    TELA_CHECK(workspace != nullptr && ws_bytes >= need, "asym_w4a8::multiply: insufficient workspace");
    TELA_CHECK(kernels::is_aligned16(workspace), "asym_w4a8::multiply: workspace must be 16-byte aligned");
    TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes) && !tela::overlaps(workspace, need, y, y_bytes),
               "asym_w4a8::multiply: workspace overlaps x or y");
    auto* x_rot = static_cast<__nv_bfloat16*>(workspace);
    convrot::apply_256(x, x_rot, m, w.cols, stream);
    x_in = x_rot;
  }

  const int grid_x = tela::div_up(w.rows, k_tn);
  if (m <= 16) {
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(tela::div_up(m, 16)));
    asym_w4a8_gemm_kernel<16><<<grid, k_threads, 0, stream>>>(x_in, w.codes, w.codebook, w.s_channel, w.s_rel, y, m,
                                                              w.rows, w.cols, w.group_size);
  } else {
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(tela::div_up(m, 64)));
    asym_w4a8_gemm_kernel<64><<<grid, k_threads, 0, stream>>>(x_in, w.codes, w.codebook, w.s_channel, w.s_rel, y, m,
                                                              w.rows, w.cols, w.group_size);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear::asym_w4a8

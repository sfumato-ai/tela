#include "kernels/linear/asym_w4a8.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/seppia_caps.h"
#include "kernels/linear/asym_w4a8_device.cuh"
#include "kernels/linear/convrot.h"
#include "kernels/linear/linear.h"

#include <seppia_shim/moe.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::linear::asym_w4a8 {
namespace {

constexpr int k_unpack_threads = 256;
constexpr int k_s8_tm = 32;
constexpr int k_s8_tn = 64;
constexpr int k_s8_bk = 64;
constexpr int k_s8_threads = 128;

__global__ void __launch_bounds__(k_s8_threads, 2)
int8_s8_gemm_kernel(const std::int8_t* __restrict__ a, const float* __restrict__ a_scale,
                    const std::int8_t* __restrict__ w, const float* __restrict__ w_scale, int m, int n, int k,
                    __nv_bfloat16* __restrict__ y) {
  __shared__ __align__(128) uint4 sA[2][k_s8_tm * 4];
  __shared__ __align__(128) uint4 sB[2][k_s8_tn * 4];

  const int m0 = static_cast<int>(blockIdx.y) * k_s8_tm;
  const int n0 = static_cast<int>(blockIdx.x) * k_s8_tn;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_ld = tid >> 2;
  const int c_ld = tid & 3;
  const int k_steps = (k + k_s8_bk - 1) / k_s8_bk;

  auto load_stage = [&](int stage, int ks) {
    const int k0 = ks * k_s8_bk + c_ld * 16;
    const bool k_ok = k0 < k;
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (k_ok && m0 + r_ld < m) {
      av = *reinterpret_cast<const uint4*>(a + static_cast<std::size_t>(m0 + r_ld) * k + k0);
    }
    sA[stage][swizzle64_chunk(r_ld, c_ld)] = av;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int br = r_ld + i * 32;
      uint4 bv = make_uint4(0u, 0u, 0u, 0u);
      if (k_ok && n0 + br < n) {
        bv = *reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(n0 + br) * k + k0);
      }
      sB[stage][swizzle64_chunk(br, c_ld)] = bv;
    }
  };

  std::int32_t acc[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;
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
      std::uint32_t a0[4];
      std::uint32_t a1[4];
      kernels::ldmatrix_x4(a0, a_base + swizzle64_chunk(lane & 15, k_chunk + (lane >> 4)) * 16u);
      kernels::ldmatrix_x4(a1, a_base + swizzle64_chunk(16 + (lane & 15), k_chunk + (lane >> 4)) * 16u);

      const int br = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
      const int bc = k_chunk + ((lane >> 3) & 1);
      std::uint32_t b_frag[4];
      kernels::ldmatrix_x4(b_frag, b_base + swizzle64_chunk(br, bc) * 16u);

      kernels::mma_m16n8k32_s8(acc[0][0], a0, b_frag[0], b_frag[1]);
      kernels::mma_m16n8k32_s8(acc[0][1], a0, b_frag[2], b_frag[3]);
      kernels::mma_m16n8k32_s8(acc[1][0], a1, b_frag[0], b_frag[1]);
      kernels::mma_m16n8k32_s8(acc[1][1], a1, b_frag[2], b_frag[3]);
    }

    if (ks + 1 < k_steps) {
      load_stage(cur ^ 1, ks + 1);
      __syncthreads();
    }
  }

  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;
  const bool y_aligned4 = ((n & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(y) & 3u) == 0u);
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int gn0 = n0 + warp * 16 + nt * 8 + c2;
    if (gn0 >= n) continue;
    const bool has_second = (gn0 + 1 < n);
    const float ws0 = w_scale[gn0];
    const float ws1 = has_second ? w_scale[gn0 + 1] : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = m0 + mt * 16 + grp;
      const int r1 = r0 + 8;
      if (r0 < m) {
        const float xs = a_scale[r0];
        __nv_bfloat16* dst = y + static_cast<std::size_t>(r0) * n + gn0;
        store_bf16_pair(dst, static_cast<float>(acc[mt][nt][0]) * xs * ws0,
                        static_cast<float>(acc[mt][nt][1]) * xs * ws1, has_second, y_aligned4);
      }
      if (r1 < m) {
        const float xs = a_scale[r1];
        __nv_bfloat16* dst = y + static_cast<std::size_t>(r1) * n + gn0;
        store_bf16_pair(dst, static_cast<float>(acc[mt][nt][2]) * xs * ws0,
                        static_cast<float>(acc[mt][nt][3]) * xs * ws1, has_second, y_aligned4);
      }
    }
  }
}

template <bool kPerExpert>
__global__ void __launch_bounds__(k_unpack_threads, 4)
unpack_asym_w4a8_to_i8_kernel(const std::uint8_t* __restrict__ codes, const float* __restrict__ codebook,
                              const std::uint8_t* __restrict__ s_rel, std::int8_t* __restrict__ out_i8,
                              std::int64_t total_groups, int g16_per_row, int half_k, int s_rel_cols, int group_size,
                              int rows_per_expert) {
  __shared__ float sh_cb[k_codebook_size];
  if constexpr (!kPerExpert) {
    if (threadIdx.x < k_codebook_size) sh_cb[threadIdx.x] = codebook[threadIdx.x];
    __syncthreads();
  }

  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * k_unpack_threads + threadIdx.x;
  if (idx >= total_groups) return;

  const std::int64_t row = idx / g16_per_row;
  const int g16 = static_cast<int>(idx - row * g16_per_row);
  const float* cb =
      kPerExpert ? (codebook + static_cast<std::size_t>(row / rows_per_expert) * k_codebook_size) : sh_cb;

  const int sr_idx = (group_size == 16) ? g16 : ((g16 << 4) / group_size);
  const float sr = decode_e4m3fn_f32(s_rel[static_cast<std::size_t>(row) * s_rel_cols + sr_idx]);
  const uint2 raw = *reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * half_k + (g16 << 3));
  *reinterpret_cast<uint4*>(out_i8 + static_cast<std::size_t>(row) * (g16_per_row << 4) + (g16 << 4)) =
      unpack_group16_to_i8x16(raw, cb, sr);
}

__device__ __forceinline__ std::uint32_t unpack_sym_i4_byte2_to_u32(std::uint32_t two_bytes) noexcept {
  const std::uint32_t n0 = ((two_bytes & 0x0Fu) ^ 0x08u) - 8u;
  const std::uint32_t n1 = (((two_bytes >> 4) & 0x0Fu) ^ 0x08u) - 8u;
  const std::uint32_t n2 = (((two_bytes >> 8) & 0x0Fu) ^ 0x08u) - 8u;
  const std::uint32_t n3 = (((two_bytes >> 12) & 0x0Fu) ^ 0x08u) - 8u;
  return (n0 & 0xFFu) | ((n1 & 0xFFu) << 8) | ((n2 & 0xFFu) << 16) | ((n3 & 0xFFu) << 24);
}

__global__ void __launch_bounds__(k_unpack_threads, 4)
unpack_convrot_w4a4_to_i8_kernel(const std::uint8_t* __restrict__ codes, std::int8_t* __restrict__ out_i8,
                                 std::int64_t total_groups, int g16_per_row, int half_k) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * k_unpack_threads + threadIdx.x;
  if (idx >= total_groups) return;
  const std::int64_t row = idx / g16_per_row;
  const int g16 = static_cast<int>(idx - row * g16_per_row);
  const uint2 raw = *reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * half_k + (g16 << 3));
  uint4 out{};
  out.x = unpack_sym_i4_byte2_to_u32(raw.x & 0xFFFFu);
  out.y = unpack_sym_i4_byte2_to_u32(raw.x >> 16);
  out.z = unpack_sym_i4_byte2_to_u32(raw.y & 0xFFFFu);
  out.w = unpack_sym_i4_byte2_to_u32(raw.y >> 16);
  *reinterpret_cast<uint4*>(out_i8 + static_cast<std::size_t>(row) * (g16_per_row << 4) + (g16 << 4)) = out;
}

template <bool kPerExpert>
__global__ void __launch_bounds__(k_unpack_threads, 4)
unpack_asym_w3a8_to_i8_kernel(const std::uint8_t* __restrict__ codes, const float* __restrict__ codebook,
                              const std::uint8_t* __restrict__ s_rel, std::int8_t* __restrict__ out_i8,
                              std::int64_t total_groups, int g16_per_row, int row_bytes, int hi_plane_off,
                              int s_rel_cols, int group_size, int rows_per_expert) {
  __shared__ float sh_cb[k_w3_codebook_size];
  if constexpr (!kPerExpert) {
    if (threadIdx.x < k_w3_codebook_size) sh_cb[threadIdx.x] = codebook[threadIdx.x];
    __syncthreads();
  }

  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * k_unpack_threads + threadIdx.x;
  if (idx >= total_groups) return;

  const std::int64_t row = idx / g16_per_row;
  const int g16 = static_cast<int>(idx - row * g16_per_row);
  const float* cb =
      kPerExpert ? (codebook + static_cast<std::size_t>(row / rows_per_expert) * k_w3_codebook_size) : sh_cb;

  const int sr_idx = (group_size == 16) ? g16 : ((g16 << 4) / group_size);
  const float sr = decode_e4m3fn_f32(s_rel[static_cast<std::size_t>(row) * s_rel_cols + sr_idx]);
  const std::uint8_t* row_ptr = codes + static_cast<std::size_t>(row) * row_bytes;
  const std::uint32_t lo2 = *reinterpret_cast<const std::uint32_t*>(row_ptr + (g16 << 2));
  const std::uint16_t hi1 = *reinterpret_cast<const std::uint16_t*>(row_ptr + hi_plane_off + (g16 << 1));
  *reinterpret_cast<uint4*>(out_i8 + static_cast<std::size_t>(row) * (g16_per_row << 4) + (g16 << 4)) =
      unpack_w3_group16_to_i8x16(lo2, hi1, cb, sr);
}

void validate_weight(const Weight& w, const char* tag) {
  TELA_CHECK(w.rows > 0 && valid_bits_cols(w.is_sym_int4 ? 4 : w.bits, w.cols),
             std::string(tag) + ": rows must be positive and cols aligned for bits (32 for 4-bit, 64 for 3-bit)");
  if (!w.is_sym_int4) {
    TELA_CHECK(w.group_size > 0 && (w.group_size % 16) == 0 && (w.cols % w.group_size) == 0,
               std::string(tag) + ": group_size must be a positive multiple of 16 dividing cols");
  }
  TELA_CHECK(w.convrot_groupsize == 0 ||
                 (w.convrot_groupsize == convrot::k_group_size && (w.cols % convrot::k_group_size) == 0),
             std::string(tag) + ": convrot_groupsize must be 0 or 256 (dividing cols)");
  TELA_CHECK(w.codes != nullptr && w.s_channel != nullptr &&
                 (w.is_sym_int4 || (w.codebook != nullptr && w.s_rel != nullptr)),
             std::string(tag) + ": null weight pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(w.codes) & 7u) == 0u,
             std::string(tag) + ": codes must be 8-byte aligned");
}

}  // namespace

std::size_t workspace_bytes(int m, const Weight& w) noexcept {
  if (m <= 0 || w.rows <= 0 || w.cols <= 0) return 0;
  const std::size_t act_b = tela::round_up(int8::coded_bytes(Input::plain, m, w.cols), std::size_t{256});
  const std::size_t w_b =
      tela::round_up(static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols), std::size_t{256});
  return act_b + w_b;
}

void unpack_to_i8(const std::uint8_t* codes, const float* codebook, const std::uint8_t* s_rel, std::int8_t* out_i8,
                  int total_rows, int cols, int group_size, int rows_per_expert, cudaStream_t stream, int bits) {
  TELA_CHECK(total_rows >= 0 && valid_bits_cols(bits, cols), "asym_w4a8::unpack_to_i8: invalid shape or bits");
  TELA_CHECK(group_size > 0 && (group_size % 16) == 0 && (cols % group_size) == 0,
             "asym_w4a8::unpack_to_i8: invalid group_size");
  if (total_rows == 0) return;
  TELA_CHECK(codes != nullptr && codebook != nullptr && s_rel != nullptr && out_i8 != nullptr,
             "asym_w4a8::unpack_to_i8: null pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(codes) & 7u) == 0u && kernels::is_aligned16(out_i8),
             "asym_w4a8::unpack_to_i8: codes must be 8B aligned and out_i8 16B aligned");
  const std::size_t in_bytes = static_cast<std::size_t>(total_rows) * packed_row_bytes(cols, bits);
  const std::size_t out_bytes = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
  TELA_CHECK(!tela::overlaps(out_i8, out_bytes, codes, in_bytes), "asym_w4a8::unpack_to_i8: out_i8 overlaps codes");
  const int g16_per_row = cols >> 4;
  const std::int64_t total_groups = static_cast<std::int64_t>(total_rows) * g16_per_row;
  const unsigned grid = static_cast<unsigned>(tela::div_up(total_groups, static_cast<std::int64_t>(k_unpack_threads)));
  const int s_rel_cols = cols / group_size;
  if (bits == 3) {
    const int row_bytes = static_cast<int>(packed_row_bytes(cols, 3));
    const int hi_plane_off = cols >> 2;
    if (rows_per_expert > 0) {
      unpack_asym_w3a8_to_i8_kernel<true><<<grid, k_unpack_threads, 0, stream>>>(
          codes, codebook, s_rel, out_i8, total_groups, g16_per_row, row_bytes, hi_plane_off, s_rel_cols, group_size,
          rows_per_expert);
    } else {
      unpack_asym_w3a8_to_i8_kernel<false><<<grid, k_unpack_threads, 0, stream>>>(
          codes, codebook, s_rel, out_i8, total_groups, g16_per_row, row_bytes, hi_plane_off, s_rel_cols, group_size,
          0);
    }
  } else {
    const int half_k = cols >> 1;
    if (rows_per_expert > 0) {
      unpack_asym_w4a8_to_i8_kernel<true><<<grid, k_unpack_threads, 0, stream>>>(
          codes, codebook, s_rel, out_i8, total_groups, g16_per_row, half_k, s_rel_cols, group_size, rows_per_expert);
    } else {
      unpack_asym_w4a8_to_i8_kernel<false><<<grid, k_unpack_threads, 0, stream>>>(
          codes, codebook, s_rel, out_i8, total_groups, g16_per_row, half_k, s_rel_cols, group_size, 0);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void unpack_sym_i4_to_i8(const std::uint8_t* codes, std::int8_t* out_i8, int total_rows, int cols,
                         cudaStream_t stream) {
  TELA_CHECK(total_rows >= 0 && cols > 0 && (cols % 32) == 0, "asym_w4a8::unpack_sym_i4_to_i8: invalid shape");
  if (total_rows == 0) return;
  TELA_CHECK(codes != nullptr && out_i8 != nullptr, "asym_w4a8::unpack_sym_i4_to_i8: null pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(codes) & 7u) == 0u && kernels::is_aligned16(out_i8),
             "asym_w4a8::unpack_sym_i4_to_i8: codes must be 8B aligned and out_i8 16B aligned");
  const std::size_t in_bytes = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols >> 1);
  const std::size_t out_bytes = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
  TELA_CHECK(!tela::overlaps(out_i8, out_bytes, codes, in_bytes),
             "asym_w4a8::unpack_sym_i4_to_i8: out_i8 overlaps codes");
  const int g16_per_row = cols >> 4;
  const std::int64_t total_groups = static_cast<std::int64_t>(total_rows) * g16_per_row;
  const unsigned grid = static_cast<unsigned>(tela::div_up(total_groups, static_cast<std::int64_t>(k_unpack_threads)));
  unpack_convrot_w4a4_to_i8_kernel<<<grid, k_unpack_threads, 0, stream>>>(codes, out_i8, total_groups, g16_per_row,
                                                                          cols >> 1);
  CUDA_CHECK(cudaGetLastError());
}

void multiply_i8_bf16(const Coded& x, const std::int8_t* w_i8, const float* w_scale, int rows, __nv_bfloat16* y,
                      cudaStream_t stream) {
  if (x.rows == 0) return;
  TELA_CHECK(x.codes != nullptr && x.scale != nullptr && w_i8 != nullptr && w_scale != nullptr && y != nullptr,
             "asym_w4a8::multiply_i8_bf16: null pointer");
  TELA_CHECK(kernels::is_aligned16(x.codes) && kernels::is_aligned16(w_i8),
             "asym_w4a8::multiply_i8_bf16: activation and weight buffers must be 16-byte aligned");
  if (x.rows >= 128 && rows >= 1024 && (rows % 256) == 0 && (x.cols % 16) == 0 && kernels::is_aligned16(y)) {
    linear::Weight lw{};
    lw.codes = const_cast<std::int8_t*>(w_i8);
    lw.scale = const_cast<float*>(w_scale);
    lw.rows = rows;
    lw.cols = x.cols;
    int8::multiply(x, lw, y, stream);
    return;
  }
  const dim3 grid(static_cast<unsigned>(tela::div_up(rows, k_s8_tn)),
                  static_cast<unsigned>(tela::div_up(x.rows, k_s8_tm)));
  int8_s8_gemm_kernel<<<grid, k_s8_threads, 0, stream>>>(
      static_cast<const std::int8_t*>(x.codes), x.scale, w_i8, w_scale, x.rows, rows, x.cols, y);
  CUDA_CHECK(cudaGetLastError());
}

void multiply(const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y, void* workspace,
              std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(m >= 0, "asym_w4a8::multiply: negative m");
  validate_weight(w, "asym_w4a8::multiply");
  if (m == 0) return;
  TELA_CHECK(x != nullptr && y != nullptr, "asym_w4a8::multiply: null x or y");
  TELA_CHECK(kernels::is_aligned16(x), "asym_w4a8::multiply: x must be 16B aligned");
  const std::size_t x_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16);
  const std::size_t y_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(w.rows) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(x, x_bytes, y, y_bytes), "asym_w4a8::multiply: x overlaps y");

  const std::size_t act_bytes = tela::round_up(int8::coded_bytes(Input::plain, m, w.cols), std::size_t{256});
  const std::size_t need = workspace_bytes(m, w);
  TELA_CHECK(workspace != nullptr && ws_bytes >= need, "asym_w4a8::multiply: insufficient workspace");
  TELA_CHECK(kernels::is_aligned16(workspace), "asym_w4a8::multiply: workspace must be 16-byte aligned");
  TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes) && !tela::overlaps(workspace, need, y, y_bytes),
             "asym_w4a8::multiply: workspace overlaps x or y");

  Coded x_coded{};
  if (w.convrot_groupsize == convrot::k_group_size) {
    x_coded = int8::quantize(Input::plain, x, m, w.cols, workspace, stream);
  } else {
    kernels::require_seppia_kernels(kernels::device_cc(), "asym_w4a8 non-convrot quantize_int8");
    const int8::CodedBuf cb = int8::coded_at(workspace, m, w.cols);
    seppia::kernels::moe::quantize_int8(reinterpret_cast<const std::uint16_t*>(x), m, w.cols, cb.codes, cb.scale,
                                        stream);
    x_coded = cb.view();
  }

  auto* w_i8 = reinterpret_cast<std::int8_t*>(static_cast<std::uint8_t*>(workspace) + act_bytes);
  if (w.is_sym_int4) {
    unpack_sym_i4_to_i8(w.codes, w_i8, w.rows, w.cols, stream);
  } else {
    unpack_to_i8(w.codes, w.codebook, w.s_rel, w_i8, w.rows, w.cols, w.group_size, 0, stream, w.bits);
  }
  multiply_i8_bf16(x_coded, w_i8, w.s_channel, w.rows, y, stream);
}

}  // namespace tela::linear::asym_w4a8

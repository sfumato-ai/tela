#include "kernels/linear/ext.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/asym_w4a8_device.cuh"
#include "kernels/linear/convrot.h"
#include "kernels/linear/linear.h"

#include <seppia_shim/dense.h>
#include <seppia_shim/moe.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tela::linear::ext {
namespace {

constexpr std::size_t k_ws_align = 256;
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
    sA[stage][asym_w4a8::swizzle64_chunk(r_ld, c_ld)] = av;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int br = r_ld + i * 32;
      uint4 bv = make_uint4(0u, 0u, 0u, 0u);
      if (k_ok && n0 + br < n) {
        bv = *reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(n0 + br) * k + k0);
      }
      sB[stage][asym_w4a8::swizzle64_chunk(br, c_ld)] = bv;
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
      kernels::ldmatrix_x4(a0, a_base + asym_w4a8::swizzle64_chunk(lane & 15, k_chunk + (lane >> 4)) * 16u);
      kernels::ldmatrix_x4(a1, a_base + asym_w4a8::swizzle64_chunk(16 + (lane & 15), k_chunk + (lane >> 4)) * 16u);

      const int br = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
      const int bc = k_chunk + ((lane >> 3) & 1);
      std::uint32_t b_frag[4];
      kernels::ldmatrix_x4(b_frag, b_base + asym_w4a8::swizzle64_chunk(br, bc) * 16u);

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
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int gn0 = n0 + warp * 16 + nt * 8 + c2;
    if (gn0 >= n) continue;
    const float ws0 = w_scale[gn0];
    const float ws1 = (gn0 + 1 < n) ? w_scale[gn0 + 1] : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = m0 + mt * 16 + grp;
      const int r1 = r0 + 8;
      if (r0 < m) {
        const float xs = a_scale[r0];
        __nv_bfloat16* dst = y + static_cast<std::size_t>(r0) * n + gn0;
        dst[0] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][0]) * xs * ws0);
        if (gn0 + 1 < n) dst[1] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][1]) * xs * ws1);
      }
      if (r1 < m) {
        const float xs = a_scale[r1];
        __nv_bfloat16* dst = y + static_cast<std::size_t>(r1) * n + gn0;
        dst[0] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][2]) * xs * ws0);
        if (gn0 + 1 < n) dst[1] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][3]) * xs * ws1);
      }
    }
  }
}

void launch_int8_s8_gemm(const Coded& cx, const seppia::weights::Dense& d, __nv_bfloat16* y, cudaStream_t stream) {
  TELA_CHECK(kernels::is_aligned16(cx.codes) && kernels::is_aligned16(d.data),
             "linear::ext::int8: activation and weight buffers must be 16-byte aligned");
  const dim3 grid(static_cast<unsigned>(tela::div_up(d.rows, k_s8_tn)),
                  static_cast<unsigned>(tela::div_up(cx.rows, k_s8_tm)));
  int8_s8_gemm_kernel<<<grid, k_s8_threads, 0, stream>>>(
      static_cast<const std::int8_t*>(cx.codes), cx.scale, static_cast<const std::int8_t*>(d.data),
      static_cast<const float*>(d.scales), cx.rows, d.rows, d.cols, y);
  CUDA_CHECK(cudaGetLastError());
}

bool valid_asym(const asym_w4a8::Weight& a) noexcept {
  if (a.rows <= 0 || a.cols <= 0 || (a.cols % 32) != 0) return false;
  if (a.group_size <= 0 || (a.group_size % 16) != 0 || (a.cols % a.group_size) != 0) return false;
  if (a.convrot_groupsize != 0 &&
      (a.convrot_groupsize != convrot::k_group_size || (a.cols % convrot::k_group_size) != 0)) {
    return false;
  }
  return true;
}

}  // namespace

DensePath pick_dense_path(const seppia::gpu::Facts& facts, const Weight& w, int m) noexcept {
  if (m < 0) return DensePath::none;
  if (w.is_asym_w4a8) {
    return valid_asym(w.asym) ? DensePath::asym_w4a8 : DensePath::none;
  }
  const seppia::weights::Dense& d = w.dense;
  if (d.rows <= 0 || d.cols <= 0) return DensePath::none;
  if (d.layout != seppia::weights::DenseLayout::row_major) return DensePath::none;
  if (!seppia::weights::has_role(d.format, seppia::weights::Role::dense)) return DensePath::none;
  if (!std::isfinite(d.global_scale) || d.global_scale <= 0.0f) return DensePath::none;
  if (d.format != seppia::weights::QuantFormat::nvfp4 && d.global_scale != 1.0f) return DensePath::none;

  if (d.format == seppia::weights::QuantFormat::bf16) {
    if (w.convrot_groupsize != 0 || d.scales != nullptr || (d.cols % 8) != 0) return DensePath::none;
    return DensePath::bf16;
  }
  if (d.format == seppia::weights::QuantFormat::int8) {
    if ((d.cols % 16) != 0 || d.scales == nullptr) return DensePath::none;
    if (w.convrot_groupsize == convrot::k_group_size) {
      return (d.cols % convrot::k_group_size) == 0 ? DensePath::int8_convrot : DensePath::none;
    }
    if (w.convrot_groupsize == 0) return DensePath::int8_plain;
    return DensePath::none;
  }
  if (w.convrot_groupsize != 0) return DensePath::none;

  if (d.format == seppia::weights::QuantFormat::exl3) {
    return seppia::kernels::dense::exl3_supports_gemv(d, 1) ? DensePath::exl3_native : DensePath::none;
  }
  if (d.format == seppia::weights::QuantFormat::q8_0 && m > 0 &&
      seppia::kernels::dense::supports_q8_tc_gemm(d, m, facts)) {
    return DensePath::q8_tc;
  }
  if (d.format == seppia::weights::QuantFormat::fp8) {
    if ((d.cols % 16) != 0 || d.scales == nullptr) return DensePath::none;
    return DensePath::dequant_bf16;
  }
  if (d.format == seppia::weights::QuantFormat::int4) {
    if (d.group_elems != 128 || (d.cols % 128) != 0 || d.scales == nullptr) return DensePath::none;
    return DensePath::dequant_bf16;
  }
  const seppia::weights::FormatSpec spec = seppia::weights::format_spec(d.format);
  if (seppia::weights::has_cap(spec.caps, seppia::weights::QuantCap::dense_tail_cols)) {
    const int col_align = (d.format == seppia::weights::QuantFormat::mxfp8 ||
                           d.format == seppia::weights::QuantFormat::mxfp8_block32)
                              ? 32
                              : 16;
    if ((d.cols % col_align) != 0 || d.scales == nullptr) return DensePath::none;
    return DensePath::dequant_bf16;
  }
  if ((d.cols % 8) != 0 || (d.cols % spec.qk) != 0) return DensePath::none;
  if (spec.needs_scales && d.scales == nullptr) return DensePath::none;
  return DensePath::dequant_bf16;
}

std::size_t workspace_bytes(const seppia::gpu::Facts& facts, const Weight& w, int m) noexcept {
  const DensePath path = pick_dense_path(facts, w, m);
  if (m <= 0) return 0;
  switch (path) {
    case DensePath::none:
    case DensePath::bf16:
      return 0;
    case DensePath::int8_convrot:
    case DensePath::int8_plain:
      return int8::coded_bytes(Input::plain, m, w.dense.cols);
    case DensePath::asym_w4a8:
      return asym_w4a8::workspace_bytes(m, w.asym);
    case DensePath::exl3_native:
      return seppia::kernels::dense::exl3_gemv_scratch_bytes(m, w.dense, facts.sms);
    case DensePath::q8_tc: {
      const std::size_t q_b =
          tela::round_up(static_cast<std::size_t>(m) * static_cast<std::size_t>(w.dense.cols), k_ws_align);
      const std::size_t d_b = tela::round_up(
          static_cast<std::size_t>(m) * static_cast<std::size_t>(w.dense.cols / 32) * sizeof(float), k_ws_align);
      return q_b + d_b;
    }
    case DensePath::dequant_bf16:
      return tela::round_up(static_cast<std::size_t>(w.dense.rows) * static_cast<std::size_t>(w.dense.cols) *
                                sizeof(__nv_bfloat16),
                            k_ws_align);
  }
  return 0;
}

void multiply(const seppia::gpu::Facts& facts, const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y,
              void* workspace, std::size_t ws_bytes, cudaStream_t stream) {
  const DensePath path = pick_dense_path(facts, w, m);
  TELA_CHECK(path != DensePath::none, "linear::ext::multiply: unsupported weight/device/shape");
  if (m == 0) return;

  const int rows = w.is_asym_w4a8 ? w.asym.rows : w.dense.rows;
  const int cols = w.is_asym_w4a8 ? w.asym.cols : w.dense.cols;
  TELA_CHECK(x != nullptr && y != nullptr, "linear::ext::multiply: null x or y");
  const std::size_t x_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
  const std::size_t y_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(rows) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(x, x_bytes, y, y_bytes), "linear::ext::multiply: x overlaps y");

  const std::size_t need = workspace_bytes(facts, w, m);
  if (need > 0) {
    TELA_CHECK(workspace != nullptr && ws_bytes >= need, "linear::ext::multiply: insufficient workspace");
    TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes) && !tela::overlaps(workspace, need, y, y_bytes),
               "linear::ext::multiply: workspace overlaps x or y");
  }

  switch (path) {
    case DensePath::none:
      throw std::runtime_error("linear::ext::multiply: unreachable none path");

    case DensePath::bf16: {
      TELA_CHECK(w.dense.data != nullptr, "linear::ext::multiply(bf16): null weight data");
      const Coded cx{x, nullptr, m, cols};
      const linear::Weight lw{.codes = const_cast<void*>(w.dense.data), .rows = rows, .cols = cols};
      bf16::multiply(cx, lw, y, stream);
      return;
    }

    case DensePath::int8_convrot: {
      TELA_CHECK(w.dense.data != nullptr && w.dense.scales != nullptr,
                 "linear::ext::multiply(int8_convrot): null weight or scale");
      TELA_CHECK(kernels::is_aligned16(x) && kernels::is_aligned16(workspace),
                 "linear::ext::multiply(int8_convrot): x and workspace must be 16-byte aligned");
      const Coded cx = int8::quantize(Input::plain, x, m, cols, workspace, stream);
      launch_int8_s8_gemm(cx, w.dense, y, stream);
      return;
    }

    case DensePath::int8_plain: {
      TELA_CHECK(w.dense.data != nullptr && w.dense.scales != nullptr,
                 "linear::ext::multiply(int8_plain): null weight or scale");
      const int8::CodedBuf buf = int8::coded_at(workspace, m, cols);
      seppia::kernels::moe::quantize_int8(reinterpret_cast<const std::uint16_t*>(x), m, cols, buf.codes, buf.scale,
                                          stream);
      launch_int8_s8_gemm(buf.view(), w.dense, y, stream);
      return;
    }

    case DensePath::asym_w4a8:
      asym_w4a8::multiply(x, m, w.asym, y, workspace, ws_bytes, stream);
      return;

    case DensePath::exl3_native:
      seppia::kernels::dense::exl3_gemv(x, m, w.dense, nullptr, y, workspace, ws_bytes, facts.sms, stream);
      return;

    case DensePath::q8_tc: {
      const std::size_t q_b =
          tela::round_up(static_cast<std::size_t>(m) * static_cast<std::size_t>(cols), k_ws_align);
      auto* x_i8 = static_cast<std::int8_t*>(workspace);
      auto* x_d = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_b);
      seppia::kernels::dense::quantize_act_q8_tc(x, m, cols, x_i8, x_d, stream);
      const seppia::kernels::dense::Q8TcGemm args{
          .x_i8 = x_i8, .x_d = x_d, .w = &w.dense, .y_bf16 = y, .ldy = rows, .m = m};
      seppia::kernels::dense::q8_tc_gemm(args, facts, stream);
      return;
    }

    case DensePath::dequant_bf16: {
      TELA_CHECK(w.dense.data != nullptr, "linear::ext::multiply(dequant_bf16): null weight data");
      seppia::kernels::dense::dequant_rows(w.dense, workspace, stream);
      const Coded cx{x, nullptr, m, cols};
      const linear::Weight lw{.codes = workspace, .rows = rows, .cols = cols};
      bf16::multiply(cx, lw, y, stream);
      return;
    }
  }
}

}  // namespace tela::linear::ext

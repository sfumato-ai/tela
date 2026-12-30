#include "kernels/linear/ext.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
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

bool valid_asym(const asym_w4a8::Weight& a) noexcept {
  if (a.rows <= 0 || !asym_w4a8::valid_bits_cols(a.is_sym_int4 ? 4 : a.bits, a.cols)) return false;
  if (!a.is_sym_int4 && (a.group_size <= 0 || (a.group_size % 16) != 0 || (a.cols % a.group_size) != 0)) return false;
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

Coded quantize_i8(const __nv_bfloat16* x, int m, int cols, int convrot_groupsize, void* workspace,
                  std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(m >= 0 && cols > 0 && (cols % 16) == 0, "linear::ext::quantize_i8: invalid shape");
  if (m == 0) return Coded{nullptr, nullptr, 0, cols};
  const std::size_t need = int8::coded_bytes(Input::plain, m, cols);
  TELA_CHECK(x != nullptr && workspace != nullptr && ws_bytes >= need,
             "linear::ext::quantize_i8: null or undersized workspace");
  TELA_CHECK(kernels::is_aligned16(x) && kernels::is_aligned16(workspace),
             "linear::ext::quantize_i8: x and workspace must be 16-byte aligned");
  const std::size_t x_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes), "linear::ext::quantize_i8: workspace overlaps x");
  if (convrot_groupsize == convrot::k_group_size) {
    TELA_CHECK((cols % convrot::k_group_size) == 0, "linear::ext::quantize_i8: cols must divide 256");
    return int8::quantize(Input::plain, x, m, cols, workspace, stream);
  }
  TELA_CHECK(convrot_groupsize == 0, "linear::ext::quantize_i8: convrot_groupsize must be 0 or 256");
  const int8::CodedBuf buf = int8::coded_at(workspace, m, cols);
  seppia::kernels::moe::quantize_int8(reinterpret_cast<const std::uint16_t*>(x), m, cols, buf.codes, buf.scale, stream);
  return buf.view();
}

void multiply_i8(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  TELA_CHECK(x.rows >= 0, "linear::ext::multiply_i8: negative x.rows");
  TELA_CHECK(!w.is_asym_w4a8 && w.dense.format == seppia::weights::QuantFormat::int8,
             "linear::ext::multiply_i8: requires int8 dense weight");
  TELA_CHECK(w.dense.rows > 0 && w.dense.cols > 0 && (w.dense.cols % 16) == 0,
             "linear::ext::multiply_i8: invalid dense weight shape");
  TELA_CHECK(w.dense.layout == seppia::weights::DenseLayout::row_major && w.dense.global_scale == 1.0f,
             "linear::ext::multiply_i8: requires row_major int8 weight with global_scale == 1");
  TELA_CHECK(w.dense.data != nullptr && w.dense.scales != nullptr,
             "linear::ext::multiply_i8: null weight or scale");
  TELA_CHECK(x.cols == w.dense.cols, "linear::ext::multiply_i8: cols mismatch");
  if (x.rows == 0) return;
  TELA_CHECK(x.codes != nullptr && x.scale != nullptr && y != nullptr,
             "linear::ext::multiply_i8: null activation or output pointer");
  const std::size_t y_bytes =
      static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(w.dense.rows) * sizeof(__nv_bfloat16);
  const std::size_t x_codes_bytes = static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(x.cols);
  const std::size_t x_scale_bytes = static_cast<std::size_t>(x.rows) * sizeof(float);
  TELA_CHECK(!tela::overlaps(y, y_bytes, x.codes, x_codes_bytes) &&
                 !tela::overlaps(y, y_bytes, x.scale, x_scale_bytes),
             "linear::ext::multiply_i8: y overlaps coded activation");
  asym_w4a8::multiply_i8_bf16(x, static_cast<const std::int8_t*>(w.dense.data),
                              static_cast<const float*>(w.dense.scales), w.dense.rows, y, stream);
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

    case DensePath::int8_convrot:
    case DensePath::int8_plain: {
      const Coded cx = quantize_i8(x, m, cols, w.convrot_groupsize, workspace, ws_bytes, stream);
      multiply_i8(cx, w, y, stream);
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

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/seppia_caps.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/convrot.h"
#include "kernels/moe/moe.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tela::kernels::moe {
namespace {

namespace smoe = seppia::kernels::moe;
namespace sw = seppia::weights;

constexpr std::size_t k_align = 256;

bool valid_shape(const sw::MoeShape& s) noexcept {
  return s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0 && s.top_k <= s.experts;
}

bool valid_asym_dim(const AsymW4A8Expert& a, int k_dim, int bits, bool is_sym_int4) noexcept {
  if (!linear::asym_w4a8::valid_bits_cols(is_sym_int4 ? 4 : bits, k_dim)) return false;
  if (!is_sym_int4 && (a.group_size <= 0 || (a.group_size % 16) != 0 || (k_dim % a.group_size) != 0)) return false;
  if (a.convrot_groupsize != 0 &&
      (a.convrot_groupsize != linear::convrot::k_group_size || (k_dim % linear::convrot::k_group_size) != 0)) {
    return false;
  }
  return true;
}

bool exl3_pairing_valid(const AllQuantExpert& expert) noexcept {
  const bool w13_exl3 = !expert.w13_is_asym_w4a8 && expert.seppia.w13_format == sw::QuantFormat::exl3;
  const bool w2_exl3 = !expert.w2_is_asym_w4a8 && expert.seppia.w2_format == sw::QuantFormat::exl3;
  return w13_exl3 == w2_exl3;
}

bool bf16_tc_format_supported(sw::QuantFormat fmt, sw::GateUpLayout layout, bool is_up, const sw::MoeShape& s) noexcept {
  if (fmt == sw::QuantFormat::exl3 || !sw::has_cap(fmt, sw::QuantCap::expert)) return false;
  if (is_up && !sw::is_supported_moe_act_layout(layout, s.act)) return false;
  const int k_val = is_up ? s.hidden : s.inter;
  const int qk = sw::format_spec(fmt).qk;
  if (k_val <= 0 || (k_val % 64) != 0 || (k_val % qk) != 0) return false;
  if (fmt == sw::QuantFormat::mxfp8_block32 &&
      ((s.hidden % 32) != 0 || (s.inter % 32) != 0 || (is_up && layout == sw::GateUpLayout::interleaved))) {
    return false;
  }
  if (fmt == sw::QuantFormat::fp8_block &&
      ((s.hidden % 128) != 0 || (s.inter % 128) != 0 || (is_up && layout == sw::GateUpLayout::interleaved))) {
    return false;
  }
  return true;
}

std::size_t quant_act_bytes(MoePath path, int rows, int cols, bool shared_exl3_suh) noexcept {
  if (rows <= 0 || cols <= 0) return 0;
  const std::size_t r = static_cast<std::size_t>(rows);
  const std::size_t c = static_cast<std::size_t>(cols);
  switch (path) {
    case MoePath::none:
    case MoePath::bf16_tc:
    case MoePath::asym_w4a8:
      return 0;
    case MoePath::exl3_v2:
      return shared_exl3_suh ? tela::round_up(r * c * sizeof(std::uint16_t), k_align) : 0;
    case MoePath::nvfp4_120a:
      return tela::round_up(r * (c / 2u), k_align) + tela::round_up(r * (c / 16u), k_align) +
             tela::round_up(r * sizeof(float), k_align);
    case MoePath::mxfp4_120a:
      return tela::round_up(r * (c / 2u), k_align) + tela::round_up(r * (c / 32u), k_align);
    case MoePath::mxfp8_120a:
      return tela::round_up(r * c, k_align) + tela::round_up(r * (c / 32u), k_align);
    case MoePath::fp8:
    case MoePath::int8:
      return tela::round_up(r * c, k_align) + tela::round_up(r * sizeof(float), k_align);
    case MoePath::q8:
      return tela::round_up(r * c, k_align) + tela::round_up(r * (c / 32u) * 2u * sizeof(float), k_align);
  }
  return 0;
}

MoePath pick_path(const smoe::LaunchConfig& config, const AllQuantExpert& expert, const sw::MoeShape& shape,
                  bool is_up) noexcept {
  if (!valid_shape(shape) || !exl3_pairing_valid(expert)) return MoePath::none;
  const bool is_asym = is_up ? expert.w13_is_asym_w4a8 : expert.w2_is_asym_w4a8;
  if (is_asym) {
    const int k_dim = is_up ? shape.hidden : shape.inter;
    const bool is_sym = is_up ? expert.asym.w13_is_sym_int4 : expert.asym.w2_is_sym_int4;
    const int bits = is_up ? expert.asym.w13_bits : expert.asym.w2_bits;
    if (!valid_asym_dim(expert.asym, k_dim, bits, is_sym)) return MoePath::none;
    if (is_up && (expert.asym.gate_up == sw::GateUpLayout::nongated || !sw::is_gated_moe_act(shape.act))) {
      return MoePath::none;
    }
    if (expert.asym.convrot_groupsize != linear::convrot::k_group_size &&
        !kernels::has_seppia_kernels(config.cc)) {
      return MoePath::none;
    }
    return MoePath::asym_w4a8;
  }
  if (!kernels::has_seppia_kernels(config.cc)) return MoePath::none;
  const sw::Expert& e = expert.seppia;
  const sw::QuantFormat fmt = is_up ? e.w13_format : e.w2_format;
  const sw::ExpertLayout layout = is_up ? e.w13_layout : e.w2_layout;
  const sw::GateUpLayout gu = is_up ? e.gate_up : sw::GateUpLayout::interleaved;
  if (fmt == sw::QuantFormat::exl3) {
    return smoe::exl3_prefill_v2_supported(e, shape) ? MoePath::exl3_v2 : MoePath::none;
  }
  if (layout == sw::ExpertLayout::row_major) {
    if (smoe::wgemm_nvfp4_supported(fmt, gu, is_up, config, shape)) return MoePath::nvfp4_120a;
    if (smoe::wgemm_mxfp4_supported(fmt, gu, is_up, config, shape)) return MoePath::mxfp4_120a;
    if (smoe::wgemm_mxfp8_120a_supported(fmt, gu, is_up, config, shape)) return MoePath::mxfp8_120a;
    if (fmt != sw::QuantFormat::nvfp4) {
      if (smoe::wgemm_fp8_supported(fmt, gu, is_up, config, shape)) return MoePath::fp8;
      if (smoe::wgemm_int8_supported(fmt, gu, is_up, config, shape)) return MoePath::int8;
    }
    if (smoe::wgemm_q8_supported(fmt, gu, is_up, config, shape)) return MoePath::q8;
  }
  if (bf16_tc_format_supported(fmt, gu, is_up, shape)) return MoePath::bf16_tc;
  return MoePath::none;
}

struct QuantAct {
  std::uint8_t* codes = nullptr;
  std::uint8_t* scales = nullptr;
  float* factors = nullptr;
};

QuantAct quantize_act(MoePath path, const std::uint16_t* src, int rows, int cols, std::uint8_t* ws,
                      cudaStream_t stream) {
  QuantAct q{};
  const std::size_t r = static_cast<std::size_t>(rows);
  const std::size_t c = static_cast<std::size_t>(cols);
  switch (path) {
    case MoePath::nvfp4_120a: {
      const std::size_t c_b = tela::round_up(r * (c / 2u), k_align);
      const std::size_t s_b = tela::round_up(r * (c / 16u), k_align);
      q = {ws, ws + c_b, reinterpret_cast<float*>(ws + c_b + s_b)};
      smoe::quantize_nvfp4(src, rows, cols, q.codes, q.scales, q.factors, stream);
      break;
    }
    case MoePath::mxfp4_120a: {
      const std::size_t c_b = tela::round_up(r * (c / 2u), k_align);
      q = {ws, ws + c_b, nullptr};
      smoe::quantize_mxfp4(src, rows, cols, q.codes, q.scales, stream);
      break;
    }
    case MoePath::mxfp8_120a: {
      const std::size_t c_b = tela::round_up(r * c, k_align);
      q = {ws, ws + c_b, nullptr};
      smoe::quantize_mxfp8(src, rows, cols, q.codes, q.scales, stream);
      break;
    }
    case MoePath::fp8: {
      const std::size_t c_b = tela::round_up(r * c, k_align);
      q = {ws, nullptr, reinterpret_cast<float*>(ws + c_b)};
      smoe::quantize_fp8(src, rows, cols, q.codes, q.factors, stream);
      break;
    }
    case MoePath::int8: {
      const std::size_t c_b = tela::round_up(r * c, k_align);
      q = {ws, nullptr, reinterpret_cast<float*>(ws + c_b)};
      smoe::quantize_int8(src, rows, cols, reinterpret_cast<std::int8_t*>(q.codes), q.factors, stream);
      break;
    }
    case MoePath::q8: {
      const std::size_t c_b = tela::round_up(r * c, k_align);
      q = {ws, nullptr, reinterpret_cast<float*>(ws + c_b)};
      smoe::quantize_q8(src, rows, cols, reinterpret_cast<std::int8_t*>(q.codes), q.factors, stream);
      break;
    }
    case MoePath::none:
    case MoePath::exl3_v2:
    case MoePath::bf16_tc:
    case MoePath::asym_w4a8:
      break;
  }
  return q;
}

}  // namespace

MoePath pick_up_path(const smoe::LaunchConfig& config, const AllQuantExpert& expert,
                     const sw::MoeShape& shape) noexcept {
  return pick_path(config, expert, shape, true);
}

MoePath pick_down_path(const smoe::LaunchConfig& config, const AllQuantExpert& expert,
                       const sw::MoeShape& shape) noexcept {
  return pick_path(config, expert, shape, false);
}

void validate(const smoe::LaunchConfig& config, const AllQuantExpert& expert, const sw::MoeShape& shape) {
  TELA_CHECK(valid_shape(shape), "moe::validate: invalid MoeShape dimensions");
  TELA_CHECK(exl3_pairing_valid(expert), "moe::validate: EXL3 requires both w13 and w2 to use EXL3");
  TELA_CHECK(pick_up_path(config, expert, shape) != MoePath::none,
             kernels::has_seppia_kernels(config.cc)
                 ? "moe::validate: unsupported w13 format/layout/device configuration"
                 : "moe::validate: unsupported w13 format/layout/device configuration (seppia MoE paths require Ampere sm_80+)");
  TELA_CHECK(pick_down_path(config, expert, shape) != MoePath::none,
             kernels::has_seppia_kernels(config.cc)
                 ? "moe::validate: unsupported w2 format/layout/device configuration"
                 : "moe::validate: unsupported w2 format/layout/device configuration (seppia MoE paths require Ampere sm_80+)");
}

std::size_t all_quant_up_workspace_bytes(const smoe::LaunchConfig& config, const AllQuantExpert& expert,
                                         const sw::MoeShape& shape, int tokens) noexcept {
  const MoePath path = pick_up_path(config, expert, shape);
  if (path == MoePath::asym_w4a8) {
    return (tokens > 0) ? (asym_w4a8_up_act_workspace_bytes(shape, tokens) + asym_w4a8_up_unpacked_bytes(shape)) : 0u;
  }
  if (path == MoePath::exl3_v2) {
    if (tokens <= 0) return 0u;
    const bool shared_suh = (expert.seppia.exl3_flags & sw::k_exl3_flag_shared_w13_suh) != 0u;
    if (shared_suh) return quant_act_bytes(path, tokens, shape.hidden, true);
    const bool nongated = (expert.seppia.gate_up == sw::GateUpLayout::nongated);
    const bool split_gu_suh = !nongated && ((expert.seppia.exl3_flags & sw::k_exl3_flag_shared_gu_suh) == 0u);
    return smoe::exl3_prefill_rot_pairs_bytes(tokens, shape, split_gu_suh);
  }
  return quant_act_bytes(path, tokens, shape.hidden, false);
}

std::size_t all_quant_down_workspace_bytes(const smoe::LaunchConfig& config, const AllQuantExpert& expert,
                                           const sw::MoeShape& shape, int tokens) noexcept {
  const MoePath path = pick_down_path(config, expert, shape);
  if (path == MoePath::asym_w4a8) {
    return (tokens > 0 && shape.top_k > 0)
               ? (asym_w4a8_down_act_workspace_bytes(shape, tokens) + asym_w4a8_down_unpacked_bytes(shape))
               : 0u;
  }
  const int pairs = (tokens > 0 && shape.top_k > 0) ? (tokens * shape.top_k) : 0;
  return quant_act_bytes(path, pairs, shape.inter, false);
}

void wgemm_up_all_quant(const smoe::LaunchConfig& config, const AllQuantExpert& expert, const __nv_bfloat16* x,
                        int tokens, const smoe::RouteWork& work, __nv_bfloat16* act, void* workspace,
                        std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_up_all_quant: negative tokens");
  const MoePath path = pick_up_path(config, expert, work.shape);
  TELA_CHECK(path != MoePath::none,
             kernels::has_seppia_kernels(config.cc)
                 ? "moe::wgemm_up_all_quant: unsupported w13 configuration"
                 : "moe::wgemm_up_all_quant: unsupported w13 configuration (seppia MoE paths require Ampere sm_80+)");
  if (tokens == 0) return;

  TELA_CHECK(x != nullptr && act != nullptr, "moe::wgemm_up_all_quant: null x or act");
  const std::size_t need = all_quant_up_workspace_bytes(config, expert, work.shape, tokens);
  if (need > 0) {
    TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_up_all_quant: insufficient workspace");
  }

  if (path != MoePath::asym_w4a8) {
    kernels::require_seppia_kernels(kernels::device_cc(), "moe::wgemm_up_all_quant");
  }

  const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x);
  auto* act_u16 = reinterpret_cast<std::uint16_t*>(act);
  auto* ws_u8 = static_cast<std::uint8_t*>(workspace);
  const int cols = work.shape.hidden;
  const QuantAct qa = quantize_act(path, x_u16, tokens, cols, ws_u8, stream);

  switch (path) {
    case MoePath::none:
      throw std::runtime_error("moe::wgemm_up_all_quant: unreachable none path");
    case MoePath::exl3_v2: {
      const bool shared_suh = (expert.seppia.exl3_flags & sw::k_exl3_flag_shared_w13_suh) != 0u;
      auto* xh = reinterpret_cast<std::uint16_t*>(ws_u8);
      if (shared_suh) {
        smoe::exl3_prefill_rot_x(x_u16, tokens, expert.seppia.w13_scale, xh, cols, stream);
        smoe::exl3_wgemm_gate_up_v2(expert.seppia, xh, tokens, work, act_u16, stream);
      } else {
        const bool nongated = (expert.seppia.gate_up == sw::GateUpLayout::nongated);
        const bool split_gu_suh = !nongated && ((expert.seppia.exl3_flags & sw::k_exl3_flag_shared_gu_suh) == 0u);
        smoe::exl3_prefill_rot_pairs(x_u16, tokens, expert.seppia.w13_scale, work, xh, split_gu_suh, stream);
        smoe::exl3_wgemm_gate_up_v2_pairs(expert.seppia, xh, tokens, work, act_u16, stream);
      }
      return;
    }
    case MoePath::nvfp4_120a:
      smoe::wgemm_gate_up_nvfp4(expert.seppia, qa.codes, qa.scales, qa.factors, tokens, work, act_u16, config, stream);
      return;
    case MoePath::mxfp4_120a:
      smoe::wgemm_gate_up_mxfp4(expert.seppia, qa.codes, qa.scales, tokens, work, act_u16, config, stream);
      return;
    case MoePath::mxfp8_120a:
      smoe::wgemm_gate_up_mxfp8_120a(expert.seppia, qa.codes, qa.scales, tokens, work, act_u16, config, stream);
      return;
    case MoePath::fp8:
      smoe::wgemm_gate_up_fp8(expert.seppia, qa.codes, qa.factors, tokens, work, act_u16, config, stream);
      return;
    case MoePath::int8:
      smoe::wgemm_gate_up_int8(expert.seppia, reinterpret_cast<const std::int8_t*>(qa.codes), qa.factors, tokens, work,
                               act_u16, config, stream);
      return;
    case MoePath::q8:
      smoe::wgemm_gate_up_q8(expert.seppia, reinterpret_cast<const std::int8_t*>(qa.codes), qa.factors, tokens, work,
                             act_u16, config, stream);
      return;
    case MoePath::bf16_tc:
      smoe::wgemm_gate_up(expert.seppia, x_u16, tokens, work, act_u16, config, stream);
      return;
    case MoePath::asym_w4a8: {
      const std::size_t smem_optin =
          config.smem_block_optin_bytes > 0 ? static_cast<std::size_t>(config.smem_block_optin_bytes) : 0u;
      const int tr = work.tile_rows > 0 ? work.tile_rows : smoe::tile_rows(tokens);
      const W4A8TilePath tile_path =
          pick_w4a8_tile_path(tokens, work.shape.top_k, work.shape.experts, work.shape.hidden, config.cc, smem_optin, tr);
      wgemm_up_asym_w4a8(expert.asym, x, tokens, work, act, workspace, ws_bytes, stream, tile_path);
      return;
    }
  }
}

void wgemm_down_all_quant(const smoe::LaunchConfig& config, const AllQuantExpert& expert, const __nv_bfloat16* act,
                          int tokens, const smoe::RouteWork& work, __nv_bfloat16* down, void* workspace,
                          std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_down_all_quant: negative tokens");
  const MoePath path = pick_down_path(config, expert, work.shape);
  TELA_CHECK(path != MoePath::none,
             kernels::has_seppia_kernels(config.cc)
                 ? "moe::wgemm_down_all_quant: unsupported w2 configuration"
                 : "moe::wgemm_down_all_quant: unsupported w2 configuration (seppia MoE paths require Ampere sm_80+)");
  if (tokens == 0) return;

  TELA_CHECK(act != nullptr && down != nullptr, "moe::wgemm_down_all_quant: null act or down");
  const std::size_t need = all_quant_down_workspace_bytes(config, expert, work.shape, tokens);
  if (need > 0) {
    TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_down_all_quant: insufficient workspace");
  }

  if (path != MoePath::asym_w4a8) {
    kernels::require_seppia_kernels(kernels::device_cc(), "moe::wgemm_down_all_quant");
  }

  const int pairs = tokens * work.shape.top_k;
  const int cols = work.shape.inter;
  const auto* act_u16 = reinterpret_cast<const std::uint16_t*>(act);
  auto* down_u16 = reinterpret_cast<std::uint16_t*>(down);
  auto* ws_u8 = static_cast<std::uint8_t*>(workspace);
  const QuantAct qa = quantize_act(path, act_u16, pairs, cols, ws_u8, stream);

  switch (path) {
    case MoePath::none:
      throw std::runtime_error("moe::wgemm_down_all_quant: unreachable none path");
    case MoePath::exl3_v2:
      smoe::exl3_wgemm_down_v2(expert.seppia, act_u16, tokens, work, down_u16, stream);
      return;
    case MoePath::nvfp4_120a:
      smoe::wgemm_down_nvfp4(expert.seppia, qa.codes, qa.scales, qa.factors, tokens, work, down_u16, config, stream);
      return;
    case MoePath::mxfp4_120a:
      smoe::wgemm_down_mxfp4(expert.seppia, qa.codes, qa.scales, tokens, work, down_u16, config, stream);
      return;
    case MoePath::mxfp8_120a:
      smoe::wgemm_down_mxfp8_120a(expert.seppia, qa.codes, qa.scales, tokens, work, down_u16, config, stream);
      return;
    case MoePath::fp8:
      smoe::wgemm_down_fp8(expert.seppia, qa.codes, qa.factors, tokens, work, down_u16, config, stream);
      return;
    case MoePath::int8:
      smoe::wgemm_down_int8(expert.seppia, reinterpret_cast<const std::int8_t*>(qa.codes), qa.factors, tokens, work,
                            down_u16, config, stream);
      return;
    case MoePath::q8:
      smoe::wgemm_down_q8(expert.seppia, reinterpret_cast<const std::int8_t*>(qa.codes), qa.factors, tokens, work,
                          down_u16, config, stream);
      return;
    case MoePath::bf16_tc:
      smoe::wgemm_down(expert.seppia, act_u16, tokens, work, down_u16, config, stream);
      return;
    case MoePath::asym_w4a8: {
      const std::size_t smem_optin =
          config.smem_block_optin_bytes > 0 ? static_cast<std::size_t>(config.smem_block_optin_bytes) : 0u;
      const int tr = work.tile_rows > 0 ? work.tile_rows : smoe::tile_rows(tokens);
      const W4A8TilePath tile_path =
          pick_w4a8_tile_path(tokens, work.shape.top_k, work.shape.experts, work.shape.inter, config.cc, smem_optin, tr);
      wgemm_down_asym_w4a8(expert.asym, act, tokens, work, down, workspace, ws_bytes, stream, tile_path);
      return;
    }
  }
}

}  // namespace tela::kernels::moe

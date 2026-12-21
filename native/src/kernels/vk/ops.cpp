#include "kernels/vk/ops.h"

#include "vk_attn_bf16_spv.h"
#include "vk_gelu_tanh_bf16_spv.h"
#include "vk_gemm_bf16_spv.h"
#include "vk_gemm_int8_spv.h"
#include "vk_rmsnorm_bf16_spv.h"
#include "vk_rope_bf16_spv.h"
#include "vk_swiglu_bf16_spv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace tela::vk_ops {
namespace {

constexpr std::uint32_t div_up_u32(std::uint32_t n, std::uint32_t d) noexcept {
  return n == 0 ? 0u : (n - 1u) / d + 1u;
}

void require_bytes(const vk::Buffer& buf, std::size_t need, const char* op, const char* name) {
  if (!buf.valid() || buf.size_bytes() < need) {
    throw std::invalid_argument(std::string(op) + ": buffer " + name + " too small");
  }
}

struct GemmPush {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t has_bias;
};

struct RmsNormPush {
  std::uint32_t rows;
  std::uint32_t cols;
  float eps;
  std::uint32_t flags;
};

struct SwiGLUPush {
  std::uint32_t rows;
  std::uint32_t cols;
};

struct CountPush {
  std::uint32_t count;
};

struct RopePush {
  std::uint32_t tokens;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t rotary_dim;
  std::uint32_t q_row_stride_words;
  std::uint32_t k_row_stride_words;
  std::int32_t pos_offset;
  float neg_2_log_theta_over_d;
  float inv_scale;
  float yarn_low;
  float yarn_inv_span;
  float attn_scale;
};

struct AttnPush {
  std::uint32_t q_len;
  std::uint32_t kv_len;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  float scale;
  std::uint32_t causal;
};

}

std::uint16_t pack_bf16(float value) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
  }
  const std::uint32_t lsb = (u >> 16u) & 1u;
  return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

float unpack_bf16(std::uint16_t bits) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

Kernels::Kernels(vk::Context& ctx)
    : gemm_bf16_(ctx, vk_shaders::k_gemm_bf16_spv, 4, sizeof(GemmPush)),
      gemm_int8_(ctx, vk_shaders::k_gemm_int8_spv, 5, sizeof(GemmPush)),
      rmsnorm_bf16_(ctx, vk_shaders::k_rmsnorm_bf16_spv, 7, sizeof(RmsNormPush)),
      swiglu_bf16_(ctx, vk_shaders::k_swiglu_bf16_spv, 2, sizeof(SwiGLUPush)),
      gelu_tanh_bf16_(ctx, vk_shaders::k_gelu_tanh_bf16_spv, 1, sizeof(CountPush)),
      rope_bf16_(ctx, vk_shaders::k_rope_bf16_spv, 2, sizeof(RopePush)),
      attn_bf16_(ctx, vk_shaders::k_attn_bf16_spv, 4, sizeof(AttnPush)),
      dummy_(ctx, 16, vk::MemoryUsage::device_local) {
  dummy_.fill_zero(ctx);
}

void Kernels::gemm_bf16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                        vk::Buffer& c, int m, int n, int k) {
  if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("vk_ops::gemm_bf16: negative dimension");
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_bf16: n must be even for packed BF16 output");

  const std::size_t a_need = std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t);
  const std::size_t b_need = std::size_t(n) * std::size_t(k) * sizeof(std::uint16_t);
  const std::size_t c_need = std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t);
  require_bytes(a, a_need, "gemm_bf16", "a");
  require_bytes(b, b_need, "gemm_bf16", "b");
  require_bytes(c, c_need, "gemm_bf16", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_bf16", "bias");

  const GemmPush pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 4> bindings = {{
      {&a, 0, VK_WHOLE_SIZE},
      {&b, 0, VK_WHOLE_SIZE},
      {bias ? bias : &dummy_, 0, VK_WHOLE_SIZE},
      {&c, 0, VK_WHOLE_SIZE},
  }};
  gemm_bf16_.dispatch(ctx, bindings, div_up_u32(std::uint32_t(n / 2), 16u), div_up_u32(std::uint32_t(m), 16u), 1u, &pc,
                      sizeof(pc));
}

void Kernels::gemm_int8(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i8, const vk::Buffer& scale,
                        const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k) {
  if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("vk_ops::gemm_int8: negative dimension");
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_int8: n must be even for packed BF16 output");

  require_bytes(a, std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t), "gemm_int8", "a");
  require_bytes(b_i8, std::size_t(n) * std::size_t(k), "gemm_int8", "b_i8");
  require_bytes(scale, std::size_t(n) * sizeof(float), "gemm_int8", "scale");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_int8", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_int8", "bias");

  const GemmPush pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 5> bindings = {{
      {&a, 0, VK_WHOLE_SIZE},
      {&b_i8, 0, VK_WHOLE_SIZE},
      {&scale, 0, VK_WHOLE_SIZE},
      {bias ? bias : &dummy_, 0, VK_WHOLE_SIZE},
      {&c, 0, VK_WHOLE_SIZE},
  }};
  gemm_int8_.dispatch(ctx, bindings, div_up_u32(std::uint32_t(n / 2), 16u), div_up_u32(std::uint32_t(m), 16u), 1u, &pc,
                      sizeof(pc));
}

void Kernels::rmsnorm_bf16(vk::Context& ctx, const vk::Buffer& x, const vk::Buffer* weight, const vk::Buffer* shift,
                           const vk::Buffer* scale, const vk::Buffer* residual, const vk::Buffer* gate,
                           vk::Buffer& out, int rows, int cols, float eps) {
  if (rows < 0 || cols < 0) throw std::invalid_argument("vk_ops::rmsnorm_bf16: negative dimension");
  if (rows == 0 || cols == 0) return;
  if ((cols % 2) != 0) throw std::invalid_argument("vk_ops::rmsnorm_bf16: cols must be even");
  if ((shift == nullptr) != (scale == nullptr)) {
    throw std::invalid_argument("vk_ops::rmsnorm_bf16: shift and scale must both be set or both null");
  }
  if ((residual == nullptr) != (gate == nullptr)) {
    throw std::invalid_argument("vk_ops::rmsnorm_bf16: residual and gate must both be set or both null");
  }

  const std::size_t mat_bytes = std::size_t(rows) * std::size_t(cols) * sizeof(std::uint16_t);
  require_bytes(x, mat_bytes, "rmsnorm_bf16", "x");
  require_bytes(out, mat_bytes, "rmsnorm_bf16", "out");
  if (weight) require_bytes(*weight, std::size_t(cols) * sizeof(std::uint16_t), "rmsnorm_bf16", "weight");
  if (shift) {
    require_bytes(*shift, std::size_t(cols) * sizeof(float), "rmsnorm_bf16", "shift");
    require_bytes(*scale, std::size_t(cols) * sizeof(float), "rmsnorm_bf16", "scale");
  }
  if (residual) {
    require_bytes(*residual, mat_bytes, "rmsnorm_bf16", "residual");
    require_bytes(*gate, std::size_t(cols) * sizeof(float), "rmsnorm_bf16", "gate");
  }

  std::uint32_t flags = 0;
  if (weight) flags |= 1u;
  if (shift) flags |= 2u;
  if (residual) flags |= 4u;

  const RmsNormPush pc{std::uint32_t(rows), std::uint32_t(cols), eps, flags};
  const std::array<vk::BufferBinding, 7> bindings = {{
      {&x, 0, VK_WHOLE_SIZE},
      {weight ? weight : &dummy_, 0, VK_WHOLE_SIZE},
      {shift ? shift : &dummy_, 0, VK_WHOLE_SIZE},
      {scale ? scale : &dummy_, 0, VK_WHOLE_SIZE},
      {residual ? residual : &dummy_, 0, VK_WHOLE_SIZE},
      {gate ? gate : &dummy_, 0, VK_WHOLE_SIZE},
      {&out, 0, VK_WHOLE_SIZE},
  }};
  rmsnorm_bf16_.dispatch(ctx, bindings, std::uint32_t(rows), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::swiglu_bf16(vk::Context& ctx, const vk::Buffer& gate_up, vk::Buffer& out, int rows, int cols) {
  if (rows < 0 || cols < 0) throw std::invalid_argument("vk_ops::swiglu_bf16: negative dimension");
  if (rows == 0 || cols == 0) return;
  if ((cols % 2) != 0) throw std::invalid_argument("vk_ops::swiglu_bf16: cols must be even");

  require_bytes(gate_up, std::size_t(rows) * std::size_t(cols) * 2u * sizeof(std::uint16_t), "swiglu_bf16", "gate_up");
  require_bytes(out, std::size_t(rows) * std::size_t(cols) * sizeof(std::uint16_t), "swiglu_bf16", "out");

  const SwiGLUPush pc{std::uint32_t(rows), std::uint32_t(cols)};
  const std::array<vk::BufferBinding, 2> bindings = {{
      {&gate_up, 0, VK_WHOLE_SIZE},
      {&out, 0, VK_WHOLE_SIZE},
  }};
  const std::uint32_t total_pairs = std::uint32_t(std::size_t(rows) * std::size_t(cols / 2));
  swiglu_bf16_.dispatch(ctx, bindings, div_up_u32(total_pairs, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::gelu_tanh_bf16(vk::Context& ctx, vk::Buffer& x, std::size_t count) {
  if (count == 0) return;
  const std::size_t need = ((count + 1u) / 2u) * sizeof(std::uint32_t);
  require_bytes(x, need, "gelu_tanh_bf16", "x");
  const CountPush pc{static_cast<std::uint32_t>(count)};
  const std::array<vk::BufferBinding, 1> bindings = {{{&x, 0, VK_WHOLE_SIZE}}};
  gelu_tanh_bf16_.dispatch(ctx, bindings, div_up_u32(static_cast<std::uint32_t>((count + 1u) / 2u), 256u), 1u, 1u,
                           &pc, sizeof(pc));
}

void Kernels::rope_neox_bf16(vk::Context& ctx, vk::Buffer& q, vk::Buffer* k, int tokens, int q_heads, int kv_heads,
                             const RopeParams& params, int q_row_stride, int k_row_stride) {
  if (tokens < 0 || q_heads <= 0) throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid tokens or q_heads");
  if (tokens == 0) return;
  const int head_dim = params.head_dim;
  const int rotary_dim = params.rotary_dim > 0 ? params.rotary_dim : head_dim;
  if (head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim || (head_dim % 2) != 0 || (rotary_dim % 4) != 0) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: head_dim must be even and rotary_dim a multiple of 4");
  }
  if (!(params.theta > 1.0f) || !std::isfinite(params.theta) || !(params.scale > 0.0f) || !std::isfinite(params.scale)) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid theta or scale");
  }
  const int active_kv_heads = k ? kv_heads : 0;
  if (k && active_kv_heads <= 0) throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid kv_heads");

  const int min_q_stride = q_heads * head_dim;
  const int min_k_stride = active_kv_heads * head_dim;
  const int q_stride = q_row_stride > 0 ? q_row_stride : min_q_stride;
  const int k_stride = k_row_stride > 0 ? k_row_stride : min_k_stride;
  if (q_stride < min_q_stride || (q_stride % 2) != 0) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid q_row_stride");
  }
  if (k && (k_stride < min_k_stride || (k_stride % 2) != 0)) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid k_row_stride");
  }

  require_bytes(q, std::size_t(tokens) * std::size_t(q_stride) * sizeof(std::uint16_t), "rope_neox_bf16", "q");
  if (k) require_bytes(*k, std::size_t(tokens) * std::size_t(k_stride) * sizeof(std::uint16_t), "rope_neox_bf16", "k");

  const double log_theta = std::log(static_cast<double>(params.theta));
  const float neg_2_log_theta_over_d = static_cast<float>(-2.0 * log_theta / static_cast<double>(rotary_dim));
  const float inv_scale = 1.0f / params.scale;

  float yarn_low = 0.0f;
  float yarn_inv_span = 0.0f;
  if (params.orig_max_pos > 0 && params.scale > 1.0f) {
    constexpr double k_two_pi = 6.28318530717958647692;
    auto find_dim = [&](float beta) {
      return (double(rotary_dim) * std::log(double(params.orig_max_pos) / (double(beta) * k_two_pi))) / (2.0 * log_theta);
    };
    const double low = std::max(0.0, std::floor(find_dim(params.yarn_beta_fast)));
    const double high = std::min(double(rotary_dim / 2 - 1), std::ceil(find_dim(params.yarn_beta_slow)));
    yarn_low = static_cast<float>(low);
    const double span = std::max(high - low, 1e-3);
    yarn_inv_span = static_cast<float>(1.0 / span);
  }

  const RopePush pc{
      std::uint32_t(tokens),
      std::uint32_t(q_heads),
      std::uint32_t(active_kv_heads),
      std::uint32_t(head_dim),
      std::uint32_t(rotary_dim),
      std::uint32_t(q_stride / 2),
      std::uint32_t(k_stride / 2),
      std::int32_t(params.pos_offset),
      neg_2_log_theta_over_d,
      inv_scale,
      yarn_low,
      yarn_inv_span,
      params.yarn_attn_scale,
  };
  const std::array<vk::BufferBinding, 2> bindings = {{
      {&q, 0, VK_WHOLE_SIZE},
      {k ? k : &q, 0, VK_WHOLE_SIZE},
  }};
  const std::uint32_t total_work = std::uint32_t((q_heads + active_kv_heads) * (rotary_dim / 4));
  rope_bf16_.dispatch(ctx, bindings, div_up_u32(total_work, 256u), std::uint32_t(tokens), 1u, &pc, sizeof(pc));
}

void Kernels::attn_bf16(vk::Context& ctx, const vk::Buffer& q, const vk::Buffer& k, const vk::Buffer& v,
                        vk::Buffer& out, const AttnParams& params) {
  if (params.q_len < 0 || params.kv_len < 0) throw std::invalid_argument("vk_ops::attn_bf16: negative sequence length");
  if (params.q_len == 0 || params.kv_len == 0) return;
  if (params.q_heads <= 0 || params.kv_heads <= 0 || (params.q_heads % params.kv_heads) != 0) {
    throw std::invalid_argument("vk_ops::attn_bf16: q_heads must be a positive multiple of kv_heads");
  }
  if (params.head_dim <= 0 || params.head_dim > 256 || (params.head_dim % 2) != 0) {
    throw std::invalid_argument("vk_ops::attn_bf16: head_dim must be even and in [2, 256]");
  }

  const std::size_t q_bytes = std::size_t(params.q_len) * std::size_t(params.q_heads) * std::size_t(params.head_dim) *
                              sizeof(std::uint16_t);
  const std::size_t kv_bytes = std::size_t(params.kv_len) * std::size_t(params.kv_heads) *
                               std::size_t(params.head_dim) * sizeof(std::uint16_t);
  require_bytes(q, q_bytes, "attn_bf16", "q");
  require_bytes(k, kv_bytes, "attn_bf16", "k");
  require_bytes(v, kv_bytes, "attn_bf16", "v");
  require_bytes(out, q_bytes, "attn_bf16", "out");

  const float scale = params.scale > 0.0f ? params.scale : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));
  const AttnPush pc{
      std::uint32_t(params.q_len),
      std::uint32_t(params.kv_len),
      std::uint32_t(params.q_heads),
      std::uint32_t(params.kv_heads),
      std::uint32_t(params.head_dim),
      scale,
      params.causal ? 1u : 0u,
  };
  const std::array<vk::BufferBinding, 4> bindings = {{
      {&q, 0, VK_WHOLE_SIZE},
      {&k, 0, VK_WHOLE_SIZE},
      {&v, 0, VK_WHOLE_SIZE},
      {&out, 0, VK_WHOLE_SIZE},
  }};
  attn_bf16_.dispatch(ctx, bindings, std::uint32_t(params.q_len), std::uint32_t(params.q_heads), 1u, &pc, sizeof(pc));
}

}

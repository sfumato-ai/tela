#pragma once

#include "core/vk.h"

#include <cstddef>
#include <cstdint>

namespace tela::vk_ops {

std::uint16_t pack_bf16(float value) noexcept;
float unpack_bf16(std::uint16_t bits) noexcept;

struct RopeParams {
  float theta = 10000.0f;
  int head_dim = 0;
  int rotary_dim = 0;
  float scale = 1.0f;
  float yarn_attn_scale = 1.0f;
  float yarn_beta_fast = 32.0f;
  float yarn_beta_slow = 1.0f;
  int orig_max_pos = 0;
  int pos_offset = 0;
};

struct AttnParams {
  int q_len = 0;
  int kv_len = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  float scale = 0.0f;
  bool causal = false;
};

class Kernels {
 public:
  explicit Kernels(vk::Context& ctx);
  ~Kernels() noexcept = default;
  Kernels(const Kernels&) = delete;
  Kernels& operator=(const Kernels&) = delete;
  Kernels(Kernels&&) noexcept = default;
  Kernels& operator=(Kernels&&) noexcept = default;

  void gemm_bf16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                 vk::Buffer& c, int m, int n, int k);

  void gemm_int8(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i8, const vk::Buffer& scale,
                 const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void rmsnorm_bf16(vk::Context& ctx, const vk::Buffer& x, const vk::Buffer* weight, const vk::Buffer* shift,
                    const vk::Buffer* scale, const vk::Buffer* residual, const vk::Buffer* gate, vk::Buffer& out,
                    int rows, int cols, float eps = 1e-6f);

  void swiglu_bf16(vk::Context& ctx, const vk::Buffer& gate_up, vk::Buffer& out, int rows, int cols);

  void gelu_tanh_bf16(vk::Context& ctx, vk::Buffer& x, std::size_t count);

  void rope_neox_bf16(vk::Context& ctx, vk::Buffer& q, vk::Buffer* k, int tokens, int q_heads, int kv_heads,
                      const RopeParams& params, int q_row_stride = 0, int k_row_stride = 0);

  void attn_bf16(vk::Context& ctx, const vk::Buffer& q, const vk::Buffer& k, const vk::Buffer& v, vk::Buffer& out,
                 const AttnParams& params);

 private:
  vk::ComputePipeline gemm_bf16_;
  vk::ComputePipeline gemm_int8_;
  vk::ComputePipeline rmsnorm_bf16_;
  vk::ComputePipeline swiglu_bf16_;
  vk::ComputePipeline gelu_tanh_bf16_;
  vk::ComputePipeline rope_bf16_;
  vk::ComputePipeline attn_bf16_;
  vk::Buffer dummy_;
};

}

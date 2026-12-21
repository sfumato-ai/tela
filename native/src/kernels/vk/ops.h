#pragma once

#include "core/vk.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace tela::vk_ops {

std::uint16_t pack_bf16(float value) noexcept;
float unpack_bf16(std::uint16_t bits) noexcept;
std::uint16_t pack_fp16(float value) noexcept;
float unpack_fp16(std::uint16_t bits) noexcept;

inline vk::BufferBinding whole(const vk::Buffer& buf) noexcept { return {&buf, 0, buf.size_bytes()}; }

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

  bool has_coop_mat_fp16() const noexcept { return has_coop_mat_fp16_; }
  bool has_coop_mat_int8() const noexcept { return has_coop_mat_int8_; }

  void record_gemm_bf16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k);

  void record_gemm_int8(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_i8, vk::BufferBinding scale,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k);

  void record_gemm_int8_coop(vk::Batch& batch, vk::BufferBinding a_i8, vk::BufferBinding b_i8,
                             vk::BufferBinding act_scale, vk::BufferBinding w_scale, const vk::BufferBinding* bias,
                             vk::BufferBinding c, int m, int n, int k);

  void record_gemm_int4(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_i4, vk::BufferBinding scale,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k, int group_size);

  void record_gemm_nvfp4(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_fp4,
                         vk::BufferBinding block_scale, float global_scale, const vk::BufferBinding* bias,
                         vk::BufferBinding c, int m, int n, int k);

  void record_gemm_fp16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k,
                        bool allow_coop_mat = true);

  void record_rmsnorm_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                           const vk::BufferBinding* shift, const vk::BufferBinding* scale,
                           const vk::BufferBinding* residual, const vk::BufferBinding* gate, vk::BufferBinding out,
                           int rows, int cols, float eps = 1e-6f);

  void record_rmsnorm_heads_bf16(vk::Batch& batch, vk::BufferBinding x, vk::BufferBinding weight, int rows,
                                 int head_dim, float eps = 1e-6f);

  void record_embed_bf16(vk::Batch& batch, vk::BufferBinding ids, vk::BufferBinding table, vk::BufferBinding out,
                         int tokens, int hidden, int vocab);

  void record_swiglu_bf16(vk::Batch& batch, vk::BufferBinding gate_up, vk::BufferBinding out, int rows, int cols);

  void record_gelu_tanh_bf16(vk::Batch& batch, vk::BufferBinding x, std::size_t count);

  void record_add_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src, std::size_t count);

  void record_rope_neox_bf16(vk::Batch& batch, vk::BufferBinding q, const vk::BufferBinding* k, int tokens,
                             int q_heads, int kv_heads, const RopeParams& params, int q_row_stride = 0,
                             int k_row_stride = 0);

  void record_attn_bf16(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                        vk::BufferBinding out, const AttnParams& params);

  void gemm_bf16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                 vk::Buffer& c, int m, int n, int k);

  void gemm_int8(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i8, const vk::Buffer& scale,
                 const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void gemm_int8_coop(vk::Context& ctx, const vk::Buffer& a_i8, const vk::Buffer& b_i8, const vk::Buffer& act_scale,
                      const vk::Buffer& w_scale, const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void gemm_int4(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i4, const vk::Buffer& scale,
                 const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k, int group_size);

  void gemm_nvfp4(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_fp4, const vk::Buffer& block_scale,
                  float global_scale, const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void gemm_fp16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                 vk::Buffer& c, int m, int n, int k, bool allow_coop_mat = true);

  void rmsnorm_bf16(vk::Context& ctx, const vk::Buffer& x, const vk::Buffer* weight, const vk::Buffer* shift,
                    const vk::Buffer* scale, const vk::Buffer* residual, const vk::Buffer* gate, vk::Buffer& out,
                    int rows, int cols, float eps = 1e-6f);

  void swiglu_bf16(vk::Context& ctx, const vk::Buffer& gate_up, vk::Buffer& out, int rows, int cols);

  void gelu_tanh_bf16(vk::Context& ctx, vk::Buffer& x, std::size_t count);

  void add_bf16(vk::Context& ctx, vk::Buffer& dst, const vk::Buffer& src, std::size_t count);

  void rope_neox_bf16(vk::Context& ctx, vk::Buffer& q, vk::Buffer* k, int tokens, int q_heads, int kv_heads,
                      const RopeParams& params, int q_row_stride = 0, int k_row_stride = 0);

  void attn_bf16(vk::Context& ctx, const vk::Buffer& q, const vk::Buffer& k, const vk::Buffer& v, vk::Buffer& out,
                 const AttnParams& params);

 private:
  vk::BufferBinding dummy_binding() const noexcept { return whole(dummy_); }

  vk::ComputePipeline gemm_bf16_;
  vk::ComputePipeline gemm_int8_;
  vk::ComputePipeline gemm_int8_coop_;
  vk::ComputePipeline gemm_int4_;
  vk::ComputePipeline gemm_nvfp4_;
  vk::ComputePipeline gemm_fp16_;
  vk::ComputePipeline gemm_fp16_coop_;
  vk::ComputePipeline rmsnorm_bf16_;
  vk::ComputePipeline rmsnorm_heads_bf16_;
  vk::ComputePipeline embed_bf16_;
  vk::ComputePipeline swiglu_bf16_;
  vk::ComputePipeline gelu_tanh_bf16_;
  vk::ComputePipeline add_bf16_;
  vk::ComputePipeline rope_bf16_;
  vk::ComputePipeline attn_bf16_;
  vk::Buffer dummy_;
  bool has_coop_mat_fp16_ = false;
  bool has_coop_mat_int8_ = false;
};

}

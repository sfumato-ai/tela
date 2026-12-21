#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace tela::vk_nn {

enum class WeightFormat : std::uint8_t { bf16, int8, int4, nvfp4 };

struct Linear {
  WeightFormat format = WeightFormat::bf16;
  int out_features = 0;
  int in_features = 0;
  int group_size = 0;
  float global_scale = 1.0f;
  vk::Buffer weight{};
  vk::Buffer scale{};
  vk::Buffer bias{};

  bool has_bias() const noexcept { return bias.valid(); }

  static Linear load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view bias_key = {});
  static Linear load_int8(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view scale_key, std::string_view bias_key = {});
  static Linear load_int4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view scale_key, int group_size, std::string_view bias_key = {});
  static Linear load_nvfp4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                           std::string_view block_scale_key, float global_scale, std::string_view bias_key = {});

  void record(vk::Batch& batch, vk_ops::Kernels& ops, vk::BufferBinding x, vk::BufferBinding y, int rows) const;
};

struct BlockConfig {
  int hidden = 0;
  int intermediate = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  float rms_eps = 1e-6f;
  float rope_theta = 10000.0f;
  bool causal = true;
};

struct TransformerBlock {
  BlockConfig cfg{};
  vk::Buffer norm1_w{};
  Linear q_proj{};
  Linear k_proj{};
  Linear v_proj{};
  Linear o_proj{};
  vk::Buffer norm2_w{};
  Linear gate_up_proj{};
  Linear down_proj{};

  static TransformerBlock load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view prefix,
                                    const BlockConfig& cfg);

  std::size_t scratch_bytes(int seq_len, std::size_t align_bytes = 256) const noexcept;
  void record(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, vk::BufferBinding hidden, int seq_len,
              int pos_offset = 0) const;
};

}

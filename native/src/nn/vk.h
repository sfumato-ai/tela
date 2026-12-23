#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "lora/vk.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tela::vk_nn {

enum class WeightFormat : std::uint8_t { bf16, int8, int4, nvfp4, w4a4 };

vk::Buffer upload_bf16(vk::Context& ctx, const Safetensors& st, std::string_view key);
vk::Buffer maybe_upload_bf16(vk::Context& ctx, const Safetensors& st, std::string_view key);
vk::Buffer upload_f32(vk::Context& ctx, const Safetensors& st, std::string_view key);
vk::Buffer upload_f32_vec(vk::Context& ctx, const std::vector<float>& vals);
vk::Buffer upload_bf16_vec(vk::Context& ctx, const std::vector<float>& vals);

inline int pick_groups(int channels) noexcept {
  for (int g : {32, 16, 8, 4, 2, 1}) {
    if (channels % g == 0) return g;
  }
  return 1;
}

inline std::size_t align_up_bytes(std::size_t bytes, std::size_t align) noexcept {
  if (align <= 1) return bytes;
  return (bytes + align - 1u) & ~(align - 1u);
}

struct LinearW4A4 {
  int out_features = 0;
  int in_features = 0;
  int group_size = 256;
  int rank = 0;
  vk::Buffer q_weight{};
  vk::Buffer w_scale{};
  vk::Buffer smooth_scale{};
  vk::Buffer lora_down{};
  vk::Buffer lora_up{};
  vk::Buffer bias{};
  std::vector<vk_lora::GpuBranch> lora_branches;

  bool valid() const noexcept { return q_weight.valid() && w_scale.valid(); }
  static bool exists(const Safetensors& st, std::string_view stem) noexcept;
  static LinearW4A4 load(vk::Context& ctx, const Safetensors& st, std::string_view stem, int group_size = 256,
                         std::string_view bias_key = {}, const vk_lora::Stack* lora = nullptr);
  std::size_t scratch_bytes(int rows, std::size_t align_bytes = 256) const noexcept;
  void record(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, vk::BufferBinding x, vk::BufferBinding y,
              int rows) const;
};

struct Linear {
  WeightFormat format = WeightFormat::bf16;
  int out_features = 0;
  int in_features = 0;
  int group_size = 0;
  float global_scale = 1.0f;
  vk::Buffer weight{};
  vk::Buffer scale{};
  vk::Buffer bias{};
  std::vector<vk_lora::GpuBranch> lora_branches;

  bool valid() const noexcept { return weight.valid(); }
  bool has_bias() const noexcept { return bias.valid(); }
  void attach_lora(vk::Context& ctx, const vk_lora::Stack* lora, std::string_view key, bool include_fold);

  static Linear load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view bias_key = {}, const vk_lora::Stack* lora = nullptr);
  static Linear load_int8(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view scale_key, std::string_view bias_key = {},
                          const vk_lora::Stack* lora = nullptr);
  static Linear load_int4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view scale_key, int group_size, std::string_view bias_key = {},
                          const vk_lora::Stack* lora = nullptr);
  static Linear load_nvfp4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                           std::string_view block_scale_key, float global_scale, std::string_view bias_key = {},
                           const vk_lora::Stack* lora = nullptr);
  static Linear load_auto(vk::Context& ctx, const Safetensors& st, std::string_view prefix, WeightFormat fmt,
                          int group_size = 32, float global_scale = 1.0f, const vk_lora::Stack* lora = nullptr);

  std::size_t lora_scratch_bytes(int rows, std::size_t align_bytes = 256) const noexcept;
  void record(vk::Batch& batch, vk_ops::Kernels& ops, vk::BufferBinding x, vk::BufferBinding y, int rows,
              vk::Arena* arena = nullptr) const;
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
  bool has_qk_norm = false;
  WeightFormat format = WeightFormat::bf16;
  int int4_group_size = 32;
};

class KVCache {
 public:
  KVCache() noexcept = default;
  KVCache(vk::Context& ctx, int layers, int max_seq_len, int kv_heads, int head_dim);
  KVCache(const KVCache&) = delete;
  KVCache& operator=(const KVCache&) = delete;
  KVCache(KVCache&&) noexcept = default;
  KVCache& operator=(KVCache&&) noexcept = default;

  void reset() noexcept { cursor_ = 0; }
  void advance(int tokens);
  int cursor() const noexcept { return cursor_; }
  int max_seq_len() const noexcept { return max_seq_len_; }
  int layers() const noexcept { return layers_; }
  std::size_t row_bytes() const noexcept { return row_bytes_; }

  vk::Buffer& k_buffer(int layer) { return k_[std::size_t(layer)]; }
  vk::Buffer& v_buffer(int layer) { return v_[std::size_t(layer)]; }
  const vk::Buffer& k_buffer(int layer) const { return k_[std::size_t(layer)]; }
  const vk::Buffer& v_buffer(int layer) const { return v_[std::size_t(layer)]; }

 private:
  int layers_ = 0;
  int max_seq_len_ = 0;
  int cursor_ = 0;
  std::size_t row_bytes_ = 0;
  std::vector<vk::Buffer> k_;
  std::vector<vk::Buffer> v_;
};

struct TransformerBlock {
  BlockConfig cfg{};
  vk::Buffer norm1_w{};
  vk::Buffer q_norm_w{};
  vk::Buffer k_norm_w{};
  Linear q_proj{};
  Linear k_proj{};
  Linear v_proj{};
  Linear o_proj{};
  vk::Buffer norm2_w{};
  Linear gate_up_proj{};
  Linear down_proj{};

  static TransformerBlock load(vk::Context& ctx, const Safetensors& st, std::string_view prefix,
                               const BlockConfig& cfg, const vk_lora::Stack* lora = nullptr);
  static TransformerBlock load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view prefix,
                                    const BlockConfig& cfg) {
    BlockConfig c = cfg;
    c.format = WeightFormat::bf16;
    return load(ctx, st, prefix, c);
  }

  std::size_t scratch_bytes(int seq_len, std::size_t align_bytes = 256) const noexcept;
  void record(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, vk::BufferBinding hidden, int seq_len,
              int pos_offset = 0, KVCache* kv_cache = nullptr, int layer_idx = 0,
              const vk_ops::SparkParams* spark = nullptr, const vk::BufferBinding* rope_cs_f32 = nullptr) const;
};

}

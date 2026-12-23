#pragma once

#include "core/dtype.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/common/tokenizer.h"
#include "nn/vk.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::qwen3vl_vk {

struct Config {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 128;
  int intermediate = 0;
  int vocab = 0;
  float rms_eps = 1e-6f;
  float rope_theta = 5e6f;
  std::array<int, 3> mrope_section = {24, 20, 20};
  bool mrope_interleaved = true;
  bool has_qk_norm = true;
  bool has_final_norm = false;
  bool is_w4a4 = false;
  bool fused_qkv = false;
  bool embed_i8 = false;
  bool embed_convrot = false;
  std::string lm_root;
  std::string visual_root;
  int vision_hidden = 0;
  int vision_blocks = 0;
  int vision_heads = 0;
  int vision_head_dim = 0;
  int vision_ffn = 0;
  int patch_size = 16;
  int temporal_patch = 2;
  int spatial_merge = 2;
  int pos_grid = 48;
  std::array<int, 4> deepstack_blocks = {};
  int deepstack_count = 0;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;
  int int4_group_size = 32;
  int w4a4_group_size = 256;

  bool has_vision() const noexcept { return vision_blocks > 0; }
  int patch_cols() const noexcept { return 3 * temporal_patch * patch_size * patch_size; }
  int merged_cols() const noexcept { return vision_hidden * spatial_merge * spatial_merge; }

  static Config probe(const Safetensors& st, int head_dim_hint = 0, float rms_eps = 1e-6f, float rope_theta = 5e6f);
};

struct Picture {
  const std::uint8_t* rgb = nullptr;
  int height = 0;
  int width = 0;
  int label_index = 0;
};

struct MultimodalOutput {
  std::vector<BF16> states;
  std::vector<std::uint8_t> tags;
};

class Encoder {
 public:
  Encoder() noexcept = default;
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  Encoder(Encoder&&) noexcept = default;
  Encoder& operator=(Encoder&&) noexcept = default;

  static Encoder load(vk::Context& ctx, const std::filesystem::path& path,
                      vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16, int int4_group_size = 32,
                      int head_dim_hint = 0);

  const Config& config() const noexcept { return cfg_; }

  std::vector<BF16> encode(vk::Context& ctx, vk_ops::Kernels& ops, std::span<const std::int32_t> token_ids,
                           vk_nn::KVCache* kv_cache = nullptr) const;

  MultimodalOutput encode_multimodal(vk::Context& ctx, vk_ops::Kernels& ops,
                                     const text_encoder::Tokenizer& tokenizer, std::span<const Picture> sheets,
                                     std::string_view prompt,
                                     std::string_view picture_label = "<Picture %d>: ") const;

 private:
  Config cfg_{};
  std::unique_ptr<Safetensors> file_;
  std::vector<float> embed_scales_;
  vk::Buffer embed_tokens_{};
  vk::Buffer final_norm_{};
  std::vector<vk_nn::TransformerBlock> blocks_;
};

}

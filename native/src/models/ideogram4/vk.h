#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tela::ideogram4_vk {

struct Config {
  std::string prefix;
  int emb_dim = 0;
  int num_layers = 0;
  int num_heads = 0;
  int head_dim = 256;
  int intermediate_size = 0;
  int adaln_dim = 0;
  int in_channels = 0;
  int llm_features_dim = 0;
  float rms_eps = 1e-5f;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer norm1_w{}, norm2_w{};
  vk::Buffer q_norm_w{}, k_norm_w{};
  vk_nn::Linear adaln_modulation{};
  vk_nn::Linear qkv{};
  vk_nn::Linear o{};
  vk_nn::Linear w13{};
  vk_nn::Linear w2{};
};

class Dit {
 public:
  Dit() noexcept = default;
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&&) noexcept = default;
  Dit& operator=(Dit&&) noexcept = default;

  static Dit load(vk::Context& ctx, const std::filesystem::path& path, const vk_lora::Stack* lora = nullptr);
  static Dit load(vk::Context& ctx, const Safetensors& st, const vk_lora::Stack* lora = nullptr);

  const Config& config() const noexcept { return cfg_; }
  struct RefImageTokens {
    std::vector<float> tokens;
    int grid_h = 0;
    int grid_w = 0;
  };
  std::vector<float> forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& z_tokens,
                                    const std::vector<float>& llm_cond, int grid_h, int grid_w,
                                    float timestep = 0.5f, const vk_ops::SparkParams* spark = nullptr,
                                    std::span<const RefImageTokens> refs = {}) const;

 private:
  Config cfg_{};
  vk::Buffer embed_image_ind_{}, ref_latent_ind_{}, llm_cond_norm_{};
  vk_nn::Linear input_proj_{}, llm_cond_proj_{};
  vk_nn::Linear t_mlp_in_{}, t_mlp_out_{}, adaln_proj_{};
  vk_nn::Linear final_adaln_{}, final_linear_{};
  vk::Buffer final_norm_w_{};
  std::vector<Block> blocks_;

  struct StepWorkspace {
    vk::Arena arena{};
    std::size_t arena_cap = 0;
    vk::Buffer d_z{};
    vk::Buffer d_tsin{};
    vk::Buffer d_out{};
    vk::Buffer d_rope{};
    std::vector<int> rope_key;
    vk::Buffer d_text_proj{};
    int cached_l_text = 0;
    std::vector<float> cached_llm_cond;
  };
  mutable std::unique_ptr<StepWorkspace> ws_{};
};

}

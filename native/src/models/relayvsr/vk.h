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

namespace tela::relayvsr_vk {

struct Config {
  std::string prefix;
  int upscale_factor = 2;
  int latent_stride = 8;
  int dim = 0;
  int heads = 0;
  int head_dim = 128;
  int ffn_dim = 0;
  int depth = 0;
  int in_channels = 48;
  int out_channels = 48;
  int freq_dim = 256;
  int text_len = 0;
  int text_dim = 0;
  int lq_hidden1 = 0;
  int lq_hidden2 = 0;
  float norm_eps = 1e-6f;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer modulation{};
  vk::Buffer sa_norm_q{};
  vk::Buffer sa_norm_k{};
  vk::Buffer ca_norm_q{};
  vk::Buffer ca_norm_k{};
  vk::Buffer norm3_w{};
  vk::Buffer norm3_b{};
  vk_nn::Linear sa_q{}, sa_k{}, sa_v{}, sa_o{};
  vk_nn::Linear ca_q{}, ca_k{}, ca_v{}, ca_o{};
  vk_nn::Linear ffn0{}, ffn2{};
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
  std::vector<float> forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& x1_cthw,
                                    const std::vector<float>& lq_tokens, int frames, int h_lat, int w_lat,
                                    float timestep = 1000.0f, const vk_ops::SparkParams* spark = nullptr) const;

 private:
  Config cfg_{};
  vk::Buffer pos_cond_{};
  vk_nn::Linear lq_linear_{};
  vk_nn::Linear patch_embed_{};
  vk_nn::Linear text_emb0_{}, text_emb2_{};
  vk_nn::Linear time_emb0_{}, time_emb2_{}, time_proj_{};
  vk::Buffer head_mod_{};
  vk_nn::Linear head_proj_{};
  std::vector<Block> blocks_;

  struct StepWorkspace {
    vk::Arena arena{};
    std::size_t arena_cap = 0;
    vk::Buffer d_tsin{};
    vk::Buffer d_x1{};
    vk::Buffer d_lq{};
    vk::Buffer d_out{};
    vk::Buffer d_rope{};
    int rope_f = 0;
    int rope_hp = 0;
    int rope_wp = 0;
    vk::Buffer d_ctx_tok{};
  };
  mutable std::unique_ptr<StepWorkspace> ws_{};
};

}

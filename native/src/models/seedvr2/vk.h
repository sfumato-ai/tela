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

namespace tela::seedvr2_vk {

enum class MlpKind : std::uint8_t { swiglu, gelu_tanh };

struct Config {
  std::string prefix;
  int depth = 0;
  int dim = 0;
  int heads = 0;
  int head_dim = 0;
  int mm_layers = 0;
  int mlp_hidden = 0;
  int pos_txt_len = 0;
  int neg_txt_len = 0;
  int txt_in_dim = 0;
  int vid_in_cols = 0;
  int vid_out_rows = 0;
  int sinusoidal_dim = 256;
  int rope_freqs_per_axis = 0;
  float norm_eps = 1e-5f;
  MlpKind mlp_kind = MlpKind::swiglu;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Branch {
  vk::Buffer ada6{};
  vk::Buffer norm_q{}, norm_k{};
  vk_nn::Linear qkv{};
  vk_nn::Linear out{};
  vk_nn::Linear fc1_gate{};
  vk_nn::Linear fc1{};
  vk_nn::Linear fc2{};
};

struct Block {
  bool shared = false;
  bool last_vid_only = false;
  Branch vid{};
  Branch txt{};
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
  std::vector<float> forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& vid_patch_in,
                                    int t_lat, int h_lat, int w_lat, float timestep = 1000.0f,
                                    bool negative = false, const vk_ops::SparkParams* spark = nullptr) const;

 private:
  Config cfg_{};
  vk::Buffer pos_cond_{}, neg_cond_{};
  vk_nn::Linear vid_in_{}, txt_in_{};
  vk_nn::Linear emb_in_{}, emb_hid_{}, emb_out_{};
  vk_nn::Linear vid_out_{};
  vk::Buffer vid_out_norm_{}, vid_out_ada2_{};
  vk::Buffer ones_bf16_{};
  std::vector<float> rope_freqs_;
  std::vector<Block> blocks_;

  struct StepWorkspace {
    vk::Arena arena{};
    std::size_t arena_cap = 0;
    vk::Buffer d_vid_in{};
    vk::Buffer d_tsin{};
    vk::Buffer d_out{};
    vk::Buffer d_rope{};
    int rope_t = 0;
    int rope_hp = 0;
    int rope_wp = 0;
    int rope_txt = 0;
    vk::Buffer d_txt_pos{};
    vk::Buffer d_txt_neg{};
  };
  mutable std::unique_ptr<StepWorkspace> ws_{};
};

}

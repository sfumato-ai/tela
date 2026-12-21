#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::relayvsr_flash_vae_vk {

struct Config {
  int dim = 0;
  int latent_channels = 0;
  int num_heads = 0;
  int kv_groups = 0;
  int head_dim = 64;
  int hidden_dim = 0;
  int spatial_head_dim = 0;
  int depth = 0;
  int residual_channels = 0;
  int upscale_factor = 2;
  float eps = 1e-5f;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer attn_norm{}, ffn_norm{};
  vk_nn::Linear q{}, k{}, v{}, o{};
  vk::Buffer key_norm{}, value_norm{};
  vk_nn::Linear gate_up{}, down{};
};

class Decoder {
 public:
  Decoder() noexcept = default;
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  Decoder(Decoder&&) noexcept = default;
  Decoder& operator=(Decoder&&) noexcept = default;

  static Decoder load(vk::Context& ctx, const std::filesystem::path& path);
  static Decoder load(vk::Context& ctx, const Safetensors& st);

  const Config& config() const noexcept { return cfg_; }
  std::vector<float> decode_residual(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& cond_chw,
                                     int lat_h, int lat_w) const;

 private:
  Config cfg_{};
  vk_nn::Linear cond_proj_{};
  vk::Buffer cond_norm_{}, cond_type_embed_{};
  vk_nn::Linear spatial_head_{}, residual_proj_{};
  std::vector<Block> blocks_;
};

}

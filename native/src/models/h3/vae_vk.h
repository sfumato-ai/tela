#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::h3_vae_vk {

struct Config {
  int latent_channels = 0;
  int dim = 0;
  int ff_dim = 0;
  int heads = 0;
  int head_dim = 64;
  int layers = 0;
  int reg_tokens = 0;
  int proj_dim = 0;
  int patch_size = 16;
  float eps = 1e-6f;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer norm1_w{}, scale1{};
  vk::Buffer norm2_w{}, scale2{};
  vk_nn::Linear qkv{}, out{}, w1{}, w2{};
};

class ImageDecoder {
 public:
  ImageDecoder() noexcept = default;
  ImageDecoder(const ImageDecoder&) = delete;
  ImageDecoder& operator=(const ImageDecoder&) = delete;
  ImageDecoder(ImageDecoder&&) noexcept = default;
  ImageDecoder& operator=(ImageDecoder&&) noexcept = default;

  static ImageDecoder load(vk::Context& ctx, const std::filesystem::path& path);
  static ImageDecoder load(vk::Context& ctx, const Safetensors& st);

  const Config& config() const noexcept { return cfg_; }
  std::vector<std::uint8_t> decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& lat_chw,
                                         int lat_h, int lat_w) const;

 private:
  Config cfg_{};
  std::vector<float> mean_;
  std::vector<float> std_;
  vk::Buffer post_q_w_{}, post_q_b_{};
  vk_nn::Linear x_emb_{};
  vk::Buffer reg_tokens_{};
  vk::Buffer norm_out_w_{}, norm_out_b_{};
  vk_nn::Linear proj_out_{};
  std::vector<Block> blocks_;
};

}

#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::diffusion_vk {

struct Config {
  int hidden = 0;
  int intermediate = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int latent_channels = 0;
  int patch_size = 2;
  int vae_mid = 0;
  int vae_groups = 1;
  float rms_eps = 1e-6f;
  float rope_theta = 10000.0f;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;
  int int4_group_size = 32;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct RenderRequest {
  int width = 64;
  int height = 64;
  int frames = 1;
  int steps = 4;
  std::uint64_t seed = 0;
  float shift = 1.0f;
  float cfg_scale = 1.0f;
  std::vector<float> cond_bias{};
  std::vector<float> uncond_bias{};
  vk_ops::SparkParams spark{};
};

struct RenderOutput {
  std::vector<std::uint8_t> rgb24;
  std::vector<float> latent;
  int frames = 0;
  int width = 0;
  int height = 0;
  int latent_c = 0;
  int latent_h = 0;
  int latent_w = 0;
  double dit_ms = 0.0;
  double vae_ms = 0.0;
  double total_ms = 0.0;
};

class Pipeline {
 public:
  Pipeline() noexcept = default;
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&&) noexcept = default;
  Pipeline& operator=(Pipeline&&) noexcept = default;

  static Pipeline load(vk::Context& ctx, const std::filesystem::path& path,
                       vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16, int int4_group_size = 32,
                       const vk_lora::Stack* lora = nullptr);

  const Config& config() const noexcept { return cfg_; }
  RenderOutput render(vk::Context& ctx, vk_ops::Kernels& ops, const RenderRequest& req) const;

 private:
  void run_dit_pass(vk::Context& ctx, vk_ops::Kernels& ops, vk::Arena& arena, const vk::Buffer& x_lat,
                    vk::Buffer& v_out, const std::vector<float>& t_embed, const std::vector<float>& cond_add,
                    int frames, int lat_h, int lat_w, const vk_ops::SparkParams* spark) const;

  Config cfg_{};
  vk_nn::Linear proj_in_{};
  vk_nn::Linear time_proj_{};
  std::vector<vk_nn::TransformerBlock> blocks_;
  vk::Buffer final_norm_{};
  vk_nn::Linear proj_out_{};

  vk::Buffer vae_conv_in_w_{}, vae_conv_in_b_{};
  vk::Buffer vae_norm1_w_{}, vae_norm1_b_{};
  vk::Buffer vae_conv_mid_w_{}, vae_conv_mid_b_{};
  vk::Buffer vae_norm2_w_{}, vae_norm2_b_{};
  vk::Buffer vae_conv_out_w_{}, vae_conv_out_b_{};
};

}

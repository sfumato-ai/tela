#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace tela::h3_vk {

struct Config {
  int hidden = 0;
  int inner = 0;
  int heads = 0;
  int head_dim = 128;
  int ffn = 0;
  int layers = 0;
  int video_in = 0;
  int audio_in = 32;
  int audio_streams = 2;
  int text_dim = 0;
  int curve_rows = 0;
  int curve_dim = 0;
  int rope_freqs = 16;
  int pdd_steps = 1;
  bool has_audio = false;
  int group_size = 256;
  float rms_eps = 1e-6f;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;
  std::vector<float> pdd_sigmas;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer norm1_w{}, norm2_w{};
  vk::Buffer q_norm_w{}, k_norm_w{};
  vk_nn::Linear adaln_proj{};
  vk_nn::Linear qkv_bf16{}, out_bf16{}, fc1_bf16{}, fc2_bf16{};
  vk_nn::LinearW4A4 qkv_w4{}, out_w4{}, fc1_w4{}, fc2_w4{};
  bool is_w4a4 = false;
};

struct AvOutput {
  std::vector<float> video;
  std::vector<float> audio;
};

class Dit {
 public:
  Dit() noexcept = default;
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&&) noexcept = default;
  Dit& operator=(Dit&&) noexcept = default;

  static Dit load(vk::Context& ctx, const std::filesystem::path& path, int max_blocks = -1,
                  const vk_lora::Stack* lora = nullptr);
  static Dit load(vk::Context& ctx, const Safetensors& st, int max_blocks = -1,
                  const vk_lora::Stack* lora = nullptr);

  const Config& config() const noexcept { return cfg_; }
  int loaded_blocks() const noexcept { return static_cast<int>(blocks_.size()); }

  std::vector<float> forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                                    const std::vector<float>& text_cond, int frames, int h_lat, int w_lat,
                                    float sigma = 1.0f, int pdd_step = 0,
                                    const vk_ops::SparkParams* spark = nullptr) const;

  AvOutput forward_av(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                      const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                      int h_lat, int w_lat, int audio_t, float sigma = 1.0f, int pdd_step = 0,
                      const vk_ops::SparkParams* spark = nullptr) const;

 private:
  Config cfg_{};
  std::vector<float> curve_table_;
  std::vector<float> inv_freq_;
  vk_nn::Linear video_patch_proj_{};
  vk_nn::Linear audio_patch_proj_{};
  vk_nn::Linear condition_proj_{};
  vk::Buffer final_norm_{};
  vk_nn::Linear final_adaln_proj_{};
  vk_nn::Linear final_video_out_{};
  vk_nn::Linear final_audio_out_{};
  std::vector<Block> blocks_;
};

}

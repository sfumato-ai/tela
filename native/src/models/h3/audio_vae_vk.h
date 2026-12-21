#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::h3_audio_vae_vk {

struct Conv1dLayer {
  int in_c = 0;
  int out_c = 0;
  int taps = 0;
  vk::Buffer weight{};
  vk::Buffer bias{};
};

struct AntiAliasAct {
  vk::Buffer alpha{};
  vk::Buffer inv_beta{};
  vk::Buffer up_filter{};
  vk::Buffer down_filter{};
};

struct AmpBlock {
  int kernel = 0;
  AntiAliasAct acts[6]{};
  Conv1dLayer convs1[3]{};
  Conv1dLayer convs2[3]{};
};

struct UpStage {
  int stride = 1;
  Conv1dLayer up{};
  AmpBlock resblocks[3]{};
};

struct Config {
  int channels = 32;
  int streams = 2;
  int sample_rate = 32000;
  int step_samples = 800;
  int pre_hidden = 0;
  int base_channels = 0;
  int num_stages = 0;

  static bool matches(const Safetensors& st) noexcept;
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

  std::vector<float> decode_pcm(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& latent_cst,
                                int steps) const;

 private:
  Config cfg_{};
  vk::Buffer latents_mean_{};
  vk::Buffer latents_std_{};
  Conv1dLayer dec_in_proj_{};
  Conv1dLayer conv_pre_{};
  std::vector<UpStage> stages_;
  AntiAliasAct act_post_{};
  Conv1dLayer conv_post_{};
};

void write_wav_i16(const std::filesystem::path& path, const float* pcm_interleaved, int samples, int channels,
                   int sample_rate);

}

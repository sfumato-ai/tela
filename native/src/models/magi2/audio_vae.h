#pragma once

#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>

namespace tela::magi2 {

struct AudioVaeConfig {
  static constexpr int k_sample_rate = 44100;
  static constexpr int k_out_channels = 2;
  static constexpr int k_head_dim = 32;
  static constexpr int k_num_blocks = 5;

  int latent_dim = 64;
  int transformer_layers = 2;
  int ff_dim = 256;
  std::array<int, k_num_blocks + 1> widths = {128, 128, 256, 512, 1024, 2048};
  std::array<int, k_num_blocks> strides = {8, 4, 4, 4, 2};
  int hop_length = 1024;

  constexpr int output_samples(int steps) const noexcept { return steps > 0 ? steps * hop_length : 0; }
  constexpr int encode_steps(int sample_frames) const noexcept {
    return (sample_frames > 0 && hop_length > 0) ? (sample_frames / hop_length) : 0;
  }
};

class AudioVae {
 public:
  static constexpr int k_sample_rate = AudioVaeConfig::k_sample_rate;

  static std::unique_ptr<AudioVae> load(const std::filesystem::path& weights_path,
                                        const std::filesystem::path& stats_path, cudaStream_t stream);
  static std::unique_ptr<AudioVae> load_encoder(const std::filesystem::path& weights_path,
                                                const std::filesystem::path& stats_path, cudaStream_t stream);
  ~AudioVae() noexcept;
  AudioVae(const AudioVae&) = delete;
  AudioVae& operator=(const AudioVae&) = delete;

  void free_vram(cudaStream_t stream);
  bool is_loaded() const noexcept;
  bool has_encoder() const noexcept;
  std::size_t vram_bytes() const noexcept;
  const AudioVaeConfig& config() const noexcept;

  static std::size_t estimate_decode_vram_bytes(const std::filesystem::path& weights_path,
                                                const std::filesystem::path& stats_path, int steps);
  std::size_t scratch_bytes(int steps) const;
  std::size_t encode_scratch_bytes(int sample_frames) const;

  void decode(nn::Ctx& c, const float* latents_a64, int steps, float* stereo_2s_out, cudaStream_t stream) const;
  void encode(nn::Ctx& c, const float* stereo_s2, int sample_frames, float* latents_a64_out, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit AudioVae(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::magi2

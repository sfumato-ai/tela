#pragma once

#include "core/ring.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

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
};

class AudioVaeHostWeights {
 public:
  AudioVaeHostWeights() = default;
  ~AudioVaeHostWeights() = default;
  AudioVaeHostWeights(const AudioVaeHostWeights&) = delete;
  AudioVaeHostWeights& operator=(const AudioVaeHostWeights&) = delete;
  AudioVaeHostWeights(AudioVaeHostWeights&&) noexcept = default;
  AudioVaeHostWeights& operator=(AudioVaeHostWeights&&) noexcept = default;

  static AudioVaeHostWeights prepare(const std::filesystem::path& weights_path,
                                     const std::filesystem::path& stats_path);
  const AudioVaeConfig& config() const noexcept { return cfg_; }

 private:
  friend class AudioVae;
  AudioVaeConfig cfg_{};
  std::vector<float> mean_;
  std::vector<float> std_;
  std::size_t total_bytes_ = 0;
  std::unique_ptr<Pinned> staging_;
};

class AudioVae {
 public:
  static constexpr int k_sample_rate = AudioVaeConfig::k_sample_rate;

  static std::unique_ptr<AudioVae> load(const std::filesystem::path& weights_path,
                                        const std::filesystem::path& stats_path, cudaStream_t stream);
  static std::unique_ptr<AudioVae> load(const AudioVaeHostWeights& host, cudaStream_t stream);
  ~AudioVae() noexcept;
  AudioVae(const AudioVae&) = delete;
  AudioVae& operator=(const AudioVae&) = delete;

  void free_vram(cudaStream_t stream);
  bool is_loaded() const noexcept;
  std::size_t vram_bytes() const noexcept;
  const AudioVaeConfig& config() const noexcept;

  std::size_t scratch_bytes(int steps) const;

  void decode(nn::Ctx& c, const float* latents_a64, int steps, float* stereo_2s_out, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit AudioVae(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::magi2

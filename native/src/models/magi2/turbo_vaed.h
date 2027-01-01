#pragma once

#include "core/ring.h"
#include "core/safetensors.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace tela::magi2 {

struct TurboVAEDConfig {
  int latent_channels = 48;
  int out_channels = 3;
  int patch_size = 2;
  int spatial_compression_ratio = 16;
  int temporal_compression_ratio = 4;
  int first_chunk_size = 7;
  int step_size = 7;
  float resnet_norm_eps = 1e-6f;
  int mid_layers = 3;
  int num_up_blocks = 4;
  std::array<int, 4> up_out_channels = {512, 256, 128, 64};
  std::array<int, 4> up_layers = {3, 2, 2, 2};
  std::array<bool, 4> up_has_conv_in = {false, true, true, true};
  std::array<bool, 4> up_has_upsampler = {true, true, true, false};
  std::array<bool, 4> up_temporal = {true, true, false, false};

  static TurboVAEDConfig load(const Safetensors& st, const std::filesystem::path& ckpt_path = {});
};

bool is_turbo_vaed_checkpoint(const Safetensors& st) noexcept;

struct TurboVAEDChunk {
  int out_frame_off = 0;
  int keep_frames = 0;
};

class TurboVAEDHostWeights {
 public:
  TurboVAEDHostWeights() = default;
  ~TurboVAEDHostWeights() = default;
  TurboVAEDHostWeights(const TurboVAEDHostWeights&) = delete;
  TurboVAEDHostWeights& operator=(const TurboVAEDHostWeights&) = delete;
  TurboVAEDHostWeights(TurboVAEDHostWeights&&) noexcept = default;
  TurboVAEDHostWeights& operator=(TurboVAEDHostWeights&&) noexcept = default;

  static TurboVAEDHostWeights prepare(const std::filesystem::path& path);
  const TurboVAEDConfig& config() const noexcept { return cfg_; }

 private:
  friend class TurboVAED;
  TurboVAEDConfig cfg_{};
  std::size_t total_bytes_ = 0;
  std::unique_ptr<Pinned> staging_;
};

class TurboVAED {
 public:
  static TurboVAEDConfig probe(const std::filesystem::path& path);
  static std::unique_ptr<TurboVAED> load(const std::filesystem::path& path, cudaStream_t stream);
  static std::unique_ptr<TurboVAED> load(const TurboVAEDHostWeights& host, cudaStream_t stream);
  static std::vector<std::unique_ptr<TurboVAED>> load_replicas(const std::filesystem::path& path,
                                                               std::span<const int> devices);
  static std::vector<std::unique_ptr<TurboVAED>> load_replicas(const TurboVAEDHostWeights& host,
                                                               std::span<const int> devices);
  ~TurboVAED() noexcept;
  TurboVAED(const TurboVAED&) = delete;
  TurboVAED& operator=(const TurboVAED&) = delete;

  void free_vram(cudaStream_t stream);
  bool is_loaded() const noexcept;
  std::size_t vram_bytes() const noexcept;
  const TurboVAEDConfig& config() const noexcept;

  static int output_frames(int lat_t) noexcept;
  static std::vector<TurboVAEDChunk> chunk_layout(const TurboVAEDConfig& cfg, int lat_t);
  std::size_t scratch_bytes(int lat_t, int lat_h, int lat_w, int tile_px = 0) const;

  void decode(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w, float* rgb_tchw,
              cudaStream_t stream, int tile_px = 0) const;
  void decode_chunk(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w, float* rgb_tchw,
                    int chunk_index, cudaStream_t stream) const;

 private:
  struct Impl;
  explicit TurboVAED(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::magi2

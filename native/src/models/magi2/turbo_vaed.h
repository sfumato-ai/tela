#pragma once

#include "core/function_ref.h"
#include "core/safetensors.h"
#include "models/magi2/turbo_vaed_plan.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>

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

class TurboVAED {
 public:
  static std::unique_ptr<TurboVAED> load(const std::filesystem::path& path, cudaStream_t stream);
  ~TurboVAED() noexcept;
  TurboVAED(const TurboVAED&) = delete;
  TurboVAED& operator=(const TurboVAED&) = delete;

  void free_vram(cudaStream_t stream);
  bool is_loaded() const noexcept;
  std::size_t vram_bytes() const noexcept;
  const TurboVAEDConfig& config() const noexcept;

  static int output_frames(int lat_t) noexcept;
  static std::size_t estimate_streaming_vram_bytes(const std::filesystem::path& path, int lat_h, int lat_w,
                                                   int tile_px = 0);
  std::size_t scratch_bytes(int lat_t, int lat_h, int lat_w, int tile_px = 0) const;
  std::size_t streaming_scratch_bytes(int lat_h, int lat_w, int tile_px = 0) const;

  void decode_streaming(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w,
                        FunctionRef<void(const DecodeChunk&)> on_chunk, cudaStream_t stream, int tile_px = 0) const;

  void decode(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w, float* rgb_tchw,
              cudaStream_t stream, int tile_px = 0) const;

 private:
  struct Impl;
  explicit TurboVAED(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::magi2

#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "engine/pipeline.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/turbo_vaed.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace tela::models::magi2::decode {

struct VideoFrames {
  std::vector<std::uint8_t> frames;
  int frame_count = 0;
  int width = 0;
  int height = 0;
};

enum class OutputKind : std::uint8_t { latent, image, video };

struct VaeCleanup {
  cudaStream_t stream = nullptr;
  std::unique_ptr<tela::magi2::TurboVAED>* turbo_vae = nullptr;
  std::unique_ptr<tela::magi2::AudioVae>* audio_vae = nullptr;
  Arena* codec_arena = nullptr;
  Arena* lat_arena = nullptr;
  bool active = true;

  void dismiss() noexcept { active = false; }

  ~VaeCleanup() noexcept;
};

VideoFrames video_latent(tela::magi2::TurboVAED& vae, const float* d_vid_lat, int lat_t, int lat_h, int lat_w,
                         int tail, Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream,
                         const std::atomic<bool>* cancel_flag = nullptr, int tile_px = 0,
                         std::size_t vram_cap_bytes = 0);

std::vector<float> audio_latent(tela::magi2::AudioVae& vae, const float* d_aud_lat, int n_audio,
                                Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream,
                                const std::atomic<bool>* cancel_flag = nullptr, std::size_t vram_cap_bytes = 0);

OutputKind classify_output(const std::filesystem::path& output);

engine::DecodeSummary latents(const engine::DecodeBuild& req);

}  // namespace tela::models::magi2::decode

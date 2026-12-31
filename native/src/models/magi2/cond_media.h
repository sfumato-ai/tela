#pragma once

#include "core/arena.h"
#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "engine/media.h"
#include "gpu/memory_plan.h"
#include "models/magi2/config.h"
#include "models/magi2/options.h"
#include "models/magi2/schedule.h"
#include "models/qwen35/qwen35.h"
#include "tela/engine.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::models::magi2 {

template <class MeasureFn>
inline int pick_wan_encode_tile(int h, int w, std::size_t arena_cap, std::size_t fixed_io_bytes,
                                MeasureFn&& measure_ws, std::size_t vram_cap_bytes = 0) {
  constexpr std::array<int, 4> k_tiles = {512, 384, 256, 128};
  const int max_dim = std::max(h, w);
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const std::size_t avail = vram::usable_bytes(dev, arena_cap, vram_cap_bytes, fixed_io_bytes);
  const int picked =
      vram::pick_spatial_tile(h, w, avail, k_tiles, [&](int t) { return measure_ws(t > 0 ? t : max_dim); });
  return picked > 0 ? picked : max_dim;
}

template <class Codec>
struct CodecCleanup {
  Codec* codec = nullptr;
  Arena* arena = nullptr;
  cudaStream_t stream = nullptr;
  ~CodecCleanup() noexcept {
    if (stream != nullptr) gpu::drain_teardown(stream);
    if (codec != nullptr) {
      try { codec->free_vram(stream); } catch (...) {}
    }
    if (arena != nullptr) arena->release();
  }
};

struct TextEvictGuard {
  qwen35::Encoder* enc = nullptr;
  ~TextEvictGuard() noexcept {
    if (enc != nullptr) {
      try { enc->evict(); } catch (...) {}
    }
  }
};

struct CondVideoRequest {
  const FamilyExtras* extras = nullptr;
  const Config* cfg = nullptr;
  int width = 0;
  int height = 0;
  float fps = 25.0f;
  int lat_t = 0;
  int lat_h = 0;
  int lat_w = 0;
  const std::uint8_t* i2v_rgb = nullptr;
  int i2v_w = 0;
  int i2v_h = 0;
  const engine::Picture* last_frame_pic = nullptr;
  std::span<const tela_picture> ref_pics{};
  std::span<const tela_video> ref_vids{};
  std::span<const std::uint8_t> pinned_lat_frames{};
  bool has_dub = false;
  bool has_canvas = false;
  std::size_t vram_cap_bytes = 0;
};

struct CondVideoResult {
  std::vector<float> clean_vid;
  std::vector<float> mask_vid;
  std::vector<float> init_clean_vid;
  std::vector<float> ref_vid_rows;
  RefCoordSpecs ref_specs{};
};

struct ForcedAudioResult {
  std::vector<float> clean_aud;
  std::vector<float> mask_aud;
  std::vector<float> passthrough_pcm;
  int passthrough_rate = 0;
};

CondVideoResult encode_conditioning_video(const CondVideoRequest& req, Arena& codec_arena, cudaStream_t stream);

ForcedAudioResult encode_forced_audio(const FamilyExtras& extras, const tela_inputs& in, int n_audio,
                                      int audio_channels_dim, Arena& codec_arena, cudaStream_t stream);

}  // namespace tela::models::magi2

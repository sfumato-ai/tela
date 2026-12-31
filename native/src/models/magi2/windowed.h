#pragma once

#include "core/arena.h"
#include "core/function_ref.h"
#include "core/pinned_uploader.h"
#include "models/common/guidance.h"
#include "models/common/sampler.h"
#include "models/common/window.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/schedule.h"
#include "plan/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::models::magi2 {

struct WindowRefSlice {
  std::vector<std::size_t> pic_indices;
  std::vector<std::size_t> vid_indices;
  std::vector<float> ref_vid_rows;
  std::vector<float> ref_aud_rows;
  RefCoordSpecs ref_specs;
};

std::vector<WindowRefSlice> slice_window_refs(std::size_t num_windows, std::span<const std::uint64_t> pic_masks,
                                              std::span<const std::uint64_t> vid_masks, const RefCoordSpecs& ref_specs,
                                              std::span<const float> ref_vid_rows, std::span<const float> ref_aud_rows,
                                              int video_channels, int audio_channels);

struct WindowInputs {
  std::vector<__nv_bfloat16> text_feats;
  int l_text = 0;
  std::vector<float> ref_vid_rows;
  std::vector<float> ref_aud_rows;
  RefCoordSpecs ref_specs;
  std::vector<__nv_bfloat16> uncond_text_feats;
  int l_text_uncond = 0;
};

struct WindowedSamplingRequest {
  Dit* dit = nullptr;
  const Config* cfg = nullptr;
  const window::Plan* plan = nullptr;
  const window::Quantum* quantum = nullptr;
  window::Schedule win_sched{};
  Schedule sched{};
  int lat_t = 0;
  int lat_h = 0;
  int lat_w = 0;
  int n_audio = 0;
  float fps = 25.0f;
  float shift = 7.0f;
  float audio_shift = 3.0f;
  float denoise = 1.0f;
  float cfg_scale = 1.0f;
  float prefix_noise_aug = 0.0f;
  bool is_window_rope_global = false;
  plan::Settings attention{};
  bool has_dub = false;
  bool has_forced_audio = false;
  model::Sampler sampler = model::Sampler::euler;
  model::GuidanceConfig guidance{};
  std::span<const float> init_vid_noise;
  std::span<const float> init_aud_noise;
  std::span<const float> clean_vid;
  std::span<const float> mask_vid;
  std::span<const float> init_clean_vid;
  std::span<const float> clean_aud;
  std::span<const float> mask_aud;
  std::span<const std::uint8_t> pinned_lat_frames;
  std::span<const WindowInputs> windows;
  int planned_moe_chunk = 0;
  int planned_ring_slots = 0;
  const std::atomic<bool>* cancel_flag = nullptr;
};

struct WindowedSamplingResult {
  std::vector<float> video;
  std::vector<float> audio;
  std::vector<double> step_ms;
  std::vector<double> overlap_rel_l1;
};

WindowedSamplingResult run_windowed_sampling(
    const WindowedSamplingRequest& req, Arena& step_arena, Arena& sampler_arena, PinnedUploader& stage,
    FunctionRef<void(int step, int steps, double step_ms)> on_step, cudaStream_t stream);

}  // namespace tela::models::magi2

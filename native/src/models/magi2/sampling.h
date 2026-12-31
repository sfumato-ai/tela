#pragma once

#include "core/arena.h"
#include "core/function_ref.h"
#include "models/common/guidance.h"
#include "models/common/observer.h"
#include "models/common/sampler.h"
#include "models/magi2/schedule.h"
#include "plan/types.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tela::models::magi2 {

enum class EvalBranch : std::uint8_t {
  cond,
  uncond,
  slg,
};

struct VelocityEval {
  const float* x_vid = nullptr;
  const float* x_aud = nullptr;
  float* v_vid_out = nullptr;
  float* v_aud_out = nullptr;
  float sigma_v = 0.0f;
  float sigma_a = 0.0f;
  int step = 0;
  int steps = 1;
  bool is_substep = false;
  EvalBranch branch = EvalBranch::cond;
  std::uint64_t skip_layer_mask = 0;
};

struct SamplingRequest {
  float* d_vid = nullptr;
  float* d_aud = nullptr;
  const float* d_clean_vid = nullptr;
  const float* d_mask_vid = nullptr;
  const float* d_clean_aud = nullptr;
  const float* d_mask_aud = nullptr;
  const float* d_init_vid = nullptr;
  const float* d_init_aud = nullptr;
  const float* d_init_prev_vid = nullptr;
  const float* d_init_prev_aud = nullptr;
  int vid_channels = 48;
  std::size_t vid_spatial = 0;
  int video_t = 0;
  int video_h = 0;
  int video_w = 0;
  int aud_channels = 64;
  std::size_t aud_spatial = 0;
  int start_step = 0;
  bool video_all_locked = false;
  bool audio_all_locked = false;
  bool mix_initial_latent = false;
  Schedule sched{};
  model::Sampler sampler = model::Sampler::euler;
  float cfg_scale = 1.0f;
  model::GuidanceConfig guidance{};
  float video_shift = 7.0f;
  float audio_shift = 3.0f;
  plan::Settings step_cache{};
  const std::atomic<bool>* cancel_flag = nullptr;
  model::StepObserver* observer = nullptr;
};

void run_sampling_loop(const SamplingRequest& req, Arena& scratch_arena,
                       FunctionRef<void(const VelocityEval&)> eval_velocity,
                       FunctionRef<void(int step, int steps, double step_ms)> on_step, cudaStream_t stream);

}  // namespace tela::models::magi2

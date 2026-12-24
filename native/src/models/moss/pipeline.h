#pragma once

#include "engine/pipeline.h"
#include "models/moss/dit.h"
#include "models/moss/scheduler.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace tela {
class Safetensors;
namespace nn {
struct Ctx;
}
}

// MOSS-Image sampling loop. Line references cite the reference MOSS pipeline
// source __call__ (:339-440): fp32 noise leg (:401-402),
// per-step double-forward CFG (:411-418), scheduler.step Euler update (:425), and the
// negative-prompt full-block skipping default uncond_skip_layers=(22,) (:344-363). SLG
// (:419-424) and batched multi-image generation are out of scope -- the
// loop below carries batch=1 semantics, which is what the released pipeline path exercises
// for single prompts (the reference forward itself loops per-sample at :243).
namespace tela::models::moss {

struct SampleRequest {
  int height = 1024;                             // multiples of 16 (:369-370)
  int width = 1024;
  int steps = k_default_steps;                   // >= 1 (:272-273 via scheduler)
  float guidance_scale = k_guidance_scale;       // finite, >= 0 (:373-374); ==1 disables CFG (:391)
  std::uint64_t seed = 0x5eed'abcd'0000ull;      // philox offset 0 keeps it deterministic
  FlowMatchScheduleConfig schedule{};            // defaults match the released scheduler config
  std::vector<int> uncond_skip_layers{int(k_uncond_skip_layer)};  // zero-based neg-path skips (:344)
  int max_sequence_length = 4096;                // per-row text length cap (:345, :375-376)
};

// Caller-owned prompt features: [text_len, text_dim] bf16 on device (Qwen hidden states,
// unpadded per :321 note). Both branches always run when guidance != 1 (:415-417).
struct PromptFeatures {
  const __nv_bfloat16* ctx_dev = nullptr;
  int text_len = 0;
};

struct SampleResult {
  std::vector<float> latents_chw_f32;  // host copy of the final fp32 latents [C*H/16*W/16], CHW
  int executed_steps = 0;              // == scheduler.step_count() (may be < requested after snap dedup)
  std::vector<double> sigmas_used;     // pre-append sigma grid actually walked (step_count()+1 entries)
  std::vector<double> timesteps_used;  // scheduler.timesteps walked in order
};

// Per-step observation hook (debug/probe face; never changes numerics). Fired right after
// both head legs land but BEFORE cfg combine + euler update. v_pos/v_neg are device pointers
// valid on `stream`; consumers must synchronize before reading. v_neg is null when CFG is off.
using StepTrace = std::function<void(int step_index, double timestep, const float* z_dev, const float* v_pos_dev,
                                     const float* v_neg_dev, std::size_t latent_elems)>;

// Runs the full sampling loop against an already-loaded MossDit. Validation mirrors the
// reference guards (:369-378); violations throw std::invalid_argument. Scratch is taken from
// the caller-provided Ctx (same convention as the S1 differential probe); prompt context
// buffers stay caller-owned; the result carries host copies. stream must be a non-default
// stream created by the caller.
SampleResult sample_moss(nn::Ctx& c, MossDit& dit, const SampleRequest& req, const PromptFeatures& pos,
                         const PromptFeatures& neg, cudaStream_t stream, const StepTrace& trace = {});

// ---- Family registration face ------------------------------------------------------------------
// Mounts MOSS-Image on the engine registry (engine/registry.cpp builtin_families). Claims ONLY the dense MOSSImage DiT
// fingerprint; foreign/subset inputs yield nullopt (same posture as qwenimage::probe_model_spec).
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

engine::Family family();

}
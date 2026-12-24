#pragma once

#include "core/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// MOSS-Image family constants and architecture probe.
// Math truth source: .scratch/T2A/moss/pipeline_moss_image.py (read-only vendored reference).
// Line pointers cite that file; all defaults match the released dense MOSSImage checkpoint
// (transformer/config.json + diffusion_pytorch_model.safetensors.index.json, 463 keys, BF16).
namespace tela::models::moss {

// ---- Released-default geometry (MOSSImageTransformer __init__, pipeline :196-198) ----
inline constexpr int k_default_dim = 3072;
inline constexpr int k_default_ffn_dim = 8192;
inline constexpr int k_default_heads = 24;
inline constexpr int k_default_layers = 42;
inline constexpr int k_default_text_dim = 4096;  // Qwen3.5 text tower hidden
inline constexpr int k_default_freq_dim = 256;
inline constexpr int k_default_latent_channels = 128;  // VAE latent 32ch x patch[2,2]
inline constexpr double k_default_rope_base = 10000.0;

// ---- Sampling defaults (scheduler_config.json + pipeline __call__ :339-344) ----
inline constexpr int k_num_train_timesteps = 1000;
inline constexpr float k_flow_shift = 5.0f;
inline constexpr float k_training_shift = 1.0f;
inline constexpr int k_default_steps = 50;
inline constexpr float k_guidance_scale = 3.0f;
inline constexpr int k_uncond_skip_layer = 22;  // zero-based main DiT index, negative branch only

// ---- Numerics ----
inline constexpr float k_rms_eps = 1e-6f;         // _RMSNorm (:62)
inline constexpr int k_spatial_multiple = 16;     // height/width multiples of 16 (:369)

struct MossArch {
  int dim = k_default_dim;
  int ffn_dim = k_default_ffn_dim;
  int heads = k_default_heads;
  int head_dim = k_default_dim / k_default_heads;  // 128
  int layers = k_default_layers;
  int text_blocks = 2;                             // _TextProjection blocks (:117)
  int text_dim = k_default_text_dim;
  int freq_dim = k_default_freq_dim;
  int latent_channels = k_default_latent_channels;
  double rope_base = k_default_rope_base;

  constexpr int num_bands() const noexcept { return head_dim / 8; }   // _RoPE (:154)
  constexpr bool valid() const noexcept {
    return dim > 0 && heads > 0 && dim % heads == 0 && head_dim % 8 == 0 && freq_dim % 2 == 0 && ffn_dim > 0 &&
           layers > 0 && text_dim > 0 && latent_channels > 0;
  }
};

// Derive the architecture from tensor shapes alone (no config.json dependency):
// video_embedder.weight [dim, latent], text_embedder.proj.weight [dim, text_dim],
// time_embedding.0.weight [dim, freq_dim], layers.N.proj.ffn_up_gate.weight [2*ffn, dim].
// Returns nullopt when any anchor is missing or the divisibility contract (:197-198) fails.
std::optional<MossArch> probe_arch(const Safetensors& st);

}
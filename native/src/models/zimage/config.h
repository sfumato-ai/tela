#pragma once

#include "kernels/linear/linear.h"

#include <array>
#include <string>

namespace tela::models::zimage {

inline constexpr int k_dim = 3840;
inline constexpr int k_heads = 30;
inline constexpr int k_head_dim = k_dim / k_heads;
inline constexpr int k_depth = 30;
inline constexpr int k_refiner_layers = 2;
inline constexpr int k_ffn_dim = 10240;
inline constexpr int k_latent_channels = 16;
inline constexpr int k_patch_size = 2;
inline constexpr int k_f_patch_size = 1;
inline constexpr int k_patch_cols = k_f_patch_size * k_patch_size * k_patch_size * k_latent_channels;
inline constexpr int k_cap_feat_dim = 2560;
inline constexpr int k_adaln_embed_dim = 256;
inline constexpr int k_t_mid_dim = 1024;
inline constexpr int k_t_freq_dim = k_adaln_embed_dim;
inline constexpr float k_t_scale = 1000.0f;
inline constexpr float k_norm_eps = 1e-5f;
inline constexpr float k_qk_norm_eps = 1e-5f;
inline constexpr float k_final_ln_eps = 1e-6f;
inline constexpr double k_rope_theta = 256.0;
inline constexpr std::array<int, 3> k_rope_axes_dims = {32, 48, 48};
inline constexpr std::array<int, 3> k_rope_axes_lens = {1024, 512, 512};
inline constexpr int k_seq_multi_of = 32;
inline constexpr float k_vae_scaling_factor = 0.3611f;
inline constexpr float k_vae_shift_factor = 0.1159f;
// Static flow shift for the base Z-Image schedule (Tongyi-MAI/Z-Image scheduler_config.json
// declares shift=6.0; the Turbo variant uses 3.0 — see options.cpp flow_sigmas rationale).
inline constexpr float k_flow_shift = 6.0f;
inline constexpr int k_flow_num_train_timesteps = 1000;
inline constexpr int k_latent_stride = 8;

struct ArchConfig {
  std::string prefix;
  int dim = k_dim;
  int heads = k_heads;
  int head_dim = k_head_dim;
  int depth = k_depth;
  int refiner_layers = k_refiner_layers;
  int ffn_dim = k_ffn_dim;
  int in_channels = k_latent_channels;
  int out_channels = k_latent_channels;
  int cap_feat_dim = k_cap_feat_dim;
  linear::Format weight_format = linear::Format::bf16;

  bool operator==(const ArchConfig&) const = default;
};

}
#pragma once

#include "core/safetensors.h"

#include <array>

namespace tela::qwenimage {

inline constexpr int k_head_dim = 128;
inline constexpr int k_timestep_dim = 256;
enum class Part : int { attn_scale = 0, attn_gate = 1, mlp_scale = 2, mlp_gate = 3 };
inline constexpr int k_mod_parts = 4;

struct Config {
  int blocks = 0;
  int hidden = 0;
  int heads = 0;
  int head_dim = k_head_dim;
  int ffn = 0;
  int latent_channels = 0;
  int context_dim = 0;
  int patch_size = 1;
  std::array<int, 3> rope_axes = {16, 56, 56};
  float rope_theta = 10000.f;
  float eps = 1e-6f;

  constexpr int q_dim() const noexcept { return heads * head_dim; }
  constexpr int patch_elems() const noexcept { return latent_channels * patch_size * patch_size; }

  constexpr int mod_rows() const noexcept { return k_mod_parts * hidden; }

  static Config load(const Safetensors& st);
};

bool is_qwenimage_checkpoint(const Safetensors& st);

}

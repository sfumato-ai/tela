#pragma once

#include "engine/options.h"
#include "models/krea2/layout.h"

#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace tela::models::krea2 {

inline constexpr std::string_view k_dit_turbo_file = "krea2_turbo_bf16.safetensors";
inline constexpr std::string_view k_text_bf16_file = "qwen3vl_4b_bf16.safetensors";
inline constexpr std::string_view k_vae_file = "qwen_image_vae.safetensors";

inline constexpr double k_default_megapixels = 1.0;
inline constexpr double k_default_ref_megapixels = 1.0;
inline constexpr int k_default_steps = 8;
inline constexpr float k_default_cfg = 1.0f;

struct Options : engine::Options {
  Options() {
    text_encoder = k_text_bf16_file;
    sampler_name = "euler";
  }

  std::filesystem::path vae = k_vae_file;
  // Krea 2 ships a base model and a distilled one, identical in architecture, and they warp the
  // sigma ramp differently: the distilled one fixes its shift where the base reads it off the token
  // count. Nothing in the checkpoint says which it is, so it is an option, defaulted to the turbo
  // weights tela resolves by default.
  bool distilled = true;
  std::vector<float> knots;
  double ref_megapixels = k_default_ref_megapixels;
  bool ref_kv_cache = false;
  float ref_boost = 1.0f;
  float ref_boost_a = 1.0f;
  tela::krea2::Place ref_place = tela::krea2::Place::aligned;
  tela::krea2::Place ref_place_a = tela::krea2::Place::aligned;
};

std::span<const engine::OptionDef> option_defs() noexcept;

Options resolve(const engine::Options& base);

}

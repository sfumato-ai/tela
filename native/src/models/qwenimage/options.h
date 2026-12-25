#pragma once

#include "engine/options.h"

#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace tela::models::qwenimage {

inline constexpr std::string_view k_dit_bf16_file = "qwen_image_2.1_bf16.safetensors";
inline constexpr std::string_view k_text_bf16_file = "qwen3vl_8b_bf16.safetensors";
inline constexpr std::string_view k_vae_file = "qwen_image_2.1_vae_bf16.safetensors";

inline constexpr double k_default_megapixels = 1024.0 * 1024.0 / 1e6;
inline constexpr int k_default_steps = 40;
inline constexpr float k_default_cfg = 1.0f;

struct Options : engine::Options {
  Options() {
    text_encoder = k_text_bf16_file;
    sampler_name = "euler";
  }

  std::filesystem::path vae = k_vae_file;
  std::vector<float> knots;
};

Options resolve(const engine::Options& base);

std::span<const engine::OptionDef> option_defs() noexcept;

}

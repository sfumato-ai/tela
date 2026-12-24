#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/zimage/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::zimage {

struct Options {
  std::filesystem::path vae;
  std::optional<std::uint64_t> seed;
  int steps = 0;
};

inline constexpr int k_default_steps = 8;

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);
std::size_t estimate_weight_bytes(const ArchConfig& arch) noexcept;
std::string format_prompt(std::string_view prompt);
std::vector<float> flow_sigmas(int num_steps, float shift);
Options parse(const engine::Options& base);
void validate(const engine::Options& base);
std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base, const Options& opts,
                                                bool emit_log = true);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

}
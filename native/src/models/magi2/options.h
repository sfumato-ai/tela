#pragma once

#include "models/magi2/schedule.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela {
class Safetensors;
namespace engine {
struct Options;
}
}  // namespace tela

namespace tela::models::magi2 {

enum class EvalPassKind : std::uint8_t {
  cond_only,
  cond_and_uncond,
  cond_and_slg,
  cond_uncond_slg,
};
inline constexpr std::size_t k_eval_pass_kind_count = 4;
static_assert(static_cast<std::size_t>(EvalPassKind::cond_uncond_slg) + 1u == k_eval_pass_kind_count);

constexpr EvalPassKind pick_eval_pass(float cfg_scale, bool slg_active) noexcept {
  const bool has_cfg = cfg_scale > 1.0f;
  if (has_cfg && slg_active) return EvalPassKind::cond_uncond_slg;
  if (has_cfg) return EvalPassKind::cond_and_uncond;
  if (slg_active) return EvalPassKind::cond_and_slg;
  return EvalPassKind::cond_only;
}

enum class SamplerKind : std::uint8_t {
  euler,
  res_2s,
  dpmpp_2m,
};
inline constexpr std::size_t k_sampler_kind_count = 3;

enum class GuidanceMode : std::uint8_t {
  linear,
  zero_star,
  apg,
};

enum class AudioInputMode : std::uint8_t {
  generate,
  none,
  forced,
};

enum class RefFitMode : std::uint8_t {
  none,
  match,
  max,
  mp,
};

struct GuidanceSpec {
  GuidanceMode mode = GuidanceMode::linear;
  bool zero_star_init_zero = false;
  float apg_eta = 1.0f;
  float apg_norm_threshold = 5.0f;
  float apg_momentum = 0.0f;
  bool tcfg = false;
  float cfg_norm_strength = 0.0f;
  bool cfg_norm_pre = false;
  std::uint64_t slg_block_mask = 0;
  float slg_scale = 0.0f;
  float slg_start = 0.01f;
  float slg_end = 0.15f;
  float slg_rescale = 0.0f;

  constexpr bool needs_cfg() const noexcept {
    return mode != GuidanceMode::linear || tcfg || cfg_norm_strength > 0.0f;
  }
  constexpr bool has_slg() const noexcept { return slg_scale > 0.0f && slg_block_mask != 0u; }
  constexpr bool is_default() const noexcept { return !needs_cfg() && !has_slg(); }

  bool slg_active(float sigma, float shift_v) const noexcept {
    if (!has_slg()) return false;
    const float sigma_start = shift_sigma(1.0f - slg_start, shift_v);
    const float sigma_end = shift_sigma(1.0f - slg_end, shift_v);
    return sigma >= sigma_end && sigma <= sigma_start;
  }

  bool operator==(const GuidanceSpec&) const = default;
};
static_assert(std::is_trivially_copyable_v<GuidanceSpec>);

struct RefSpec {
  std::filesystem::path path;
  RefFitMode fit_mode = RefFitMode::none;
  double megapixels = 0.0;
};

struct FamilyExtras {
  std::filesystem::path video_vae;
  std::filesystem::path turbo_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path audio_latent_stats;
  std::filesystem::path dit_config;
  std::filesystem::path first_frame;
  std::filesystem::path last_frame;
  std::filesystem::path dub_video;
  std::filesystem::path canvas;
  std::filesystem::path extend;
  std::filesystem::path audio_path;
  AudioInputMode audio_mode = AudioInputMode::generate;
  SamplerKind sampler = SamplerKind::euler;
  std::vector<float> knots;
  std::vector<int> pins;
  std::vector<RefSpec> refs;
  float denoise = 1.0f;
  float cfg_scale = 1.0f;
  std::string prompt_neg;
  GuidanceSpec guidance{};
  float shift = 7.0f;
  float audio_shift = 3.0f;
  float fps = 25.0f;
  float seconds = 5.0f;
  std::string resolution;
  std::string aspect_ratio;
  bool has_explicit_fps = false;
  bool has_explicit_seconds = false;
  bool enable_tier1 = true;
  bool spark = false;
  float spark_topk = 0.25f;
};

struct RequestOptions {
  int width = 1280;
  int height = 720;
  float seconds = 5.0f;
  float fps = 25.0f;
  int steps = 16;
  float shift = 7.0f;
  float audio_shift = 3.0f;
  std::int64_t seed = 42;
};

struct AudioLatentStats {
  std::array<float, 64> mean{};
  std::array<float, 64> std{};
};

inline std::optional<std::size_t> resolve_optional_budget(std::size_t budget_bytes) noexcept {
  return budget_bytes > 0u ? std::optional<std::size_t>(budget_bytes) : std::nullopt;
}

FamilyExtras parse_extras(const engine::Options& opts);
float resolve_decode_fps(std::optional<float> explicit_fps, const Safetensors& st, int lat_t, int n_audio);

SamplerKind parse_sampler_kind(std::string_view key, std::string_view value);
RefSpec parse_ref_spec(std::string_view raw);
std::pair<int, int> fit_ref_size(int src_w, int src_h, RefFitMode mode, double megapixels, int default_w,
                                 int default_h);
std::vector<std::uint8_t> resolve_pin_mask(std::span<const int> pins, int total_frames, int lat_t,
                                           bool has_first_frame, bool has_last_frame);
void validate_conditioning(const FamilyExtras& ex, bool has_input_latent, int num_layers = 0);

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept;
void validate_request(const RequestOptions& opts);
void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst);
void reject_pickle_or_zip(const std::filesystem::path& path, const char* label);
AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path);

}  // namespace tela::models::magi2

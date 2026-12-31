#pragma once

#include "models/common/guidance.h"
#include "models/common/refmod.h"
#include "models/common/sampler.h"
#include "models/common/window.h"
#include "models/magi2/config.h"
#include "models/magi2/prompt.h"
#include "models/magi2/schedule.h"
#include "plan/layout.h"
#include "plan/types.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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

inline constexpr std::string_view k_magi2_vision_encoder_id = "qwen35_27b_vit_v1";

inline constexpr refmod::Schema k_magi2_refmod_schema{
    .family = "magi2",
    .visual_channels = 48,
    .spatial_patch = 1,
    .audio_channels = 64,
    .audio_streams = 1,
    .default_sample_rate = 44100,
    .requires_vision_tokens = true,
    .vision_dim = k_qwen35_feature_dim,
    .vision_encoder_id = k_magi2_vision_encoder_id,
};

struct RefSpec {
  std::filesystem::path path;
  RefFitMode fit_mode = RefFitMode::none;
  double megapixels = 0.0;
  std::uint64_t window_mask = 0;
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
  std::filesystem::path resume_path;
  std::filesystem::path resume_dir;
  int stop_after_step = 0;
  bool stop_preview = false;
  AudioInputMode audio_mode = AudioInputMode::generate;
  model::Sampler sampler = model::Sampler::euler;
  std::vector<float> knots;
  std::vector<int> pins;
  std::vector<RefSpec> refs;
  std::vector<refmod::Spec> refmods;
  float denoise = 1.0f;
  float cfg_scale = 1.0f;
  std::string prompt_neg;
  model::GuidanceConfig guidance{};
  float shift = 7.0f;
  float audio_shift = 3.0f;
  float fps = 25.0f;
  float seconds = 5.0f;
  std::string resolution;
  std::string aspect_ratio;
  bool has_explicit_fps = false;
  bool has_explicit_seconds = false;
  bool enable_tier1 = true;
  plan::Settings attention{};
  int window_frames = 0;
  int window_overlap = 0;
  bool is_window_rope_global = false;
  window::Blend window_blend{};
  float prefix_noise_aug = 0.0f;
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

window::Quantum window_quantum(double fps);
void validate_window_compat(const FamilyExtras& ex, float eff_cfg_scale, const window::Plan& plan,
                            const window::Schedule& sched, int steps);

inline plan::Settings reuse_only_settings(const plan::Settings& s) noexcept {
  plan::Settings out = s;
  out.variant = plan::Variant::dense;
  return out;
}

inline bool spark_active_for_step(const plan::Settings& s, int step, int steps, int valid_rows) noexcept {
  if (s.variant != plan::Variant::spark || !(s.topk > 0.0f && s.topk < 1.0f)) return false;
  if (valid_rows < s.min_rows) return false;
  const int warmup = static_cast<int>(std::ceil(static_cast<float>(steps) * s.warmup));
  return step >= warmup;
}

inline int resolve_qkv_chunk_rows(const plan::Settings& s, int default_chunk) noexcept {
  if (s.qkv_chunk > 0) return s.qkv_chunk;
  if (s.qkv_chunk == 0) return k_qkv_chunk_off;
  return default_chunk;
}

constexpr int pin_frame_to_latent(int frame, int lat_t) noexcept {
  return std::min(lat_t - 1, (frame + k_vae_temporal_stride - 1) / k_vae_temporal_stride);
}

struct EffectiveAttention {
  plan::Settings settings{};
  bool disabled_reuse_for_sigma_lora = false;
  bool disabled_step_cache_for_multistage = false;
};

inline EffectiveAttention resolve_effective_attention(const plan::Settings& attention, model::Sampler sampler,
                                                      bool has_sigma_lora) noexcept {
  EffectiveAttention out{};
  out.settings = attention;
  if (has_sigma_lora) {
    const bool drop_step_cache = (out.settings.step_cache == plan::StepCache::reuse);
    const bool had_reuse =
        out.settings.ref_cache != plan::RefCache::off || out.settings.reuse_blocks != 0 || drop_step_cache;
    out.settings.ref_cache = plan::RefCache::off;
    out.settings.ref_cache_mask = 0;
    out.settings.reuse_blocks = 0;
    out.settings.reuse_adaptive = false;
    if (drop_step_cache) out.settings.step_cache = plan::StepCache::off;
    out.disabled_reuse_for_sigma_lora = had_reuse;
  }
  if (model::stage_count(sampler) > 1 &&
      (out.settings.step_cache == plan::StepCache::tea || out.settings.step_cache == plan::StepCache::taylor)) {
    out.settings.step_cache = plan::StepCache::off;
    out.disabled_step_cache_for_multistage = true;
  }
  return out;
}

plan::Layout make_plan_layout(int total_rows, int active_rows);

FamilyExtras parse_extras(const engine::Options& opts, int max_blocks = 0, bool validate_files = true);
std::optional<float> read_metadata_fps(const Safetensors& st);
float resolve_decode_fps(std::optional<float> explicit_fps, const Safetensors& st, int lat_t, int n_audio);

model::Sampler parse_sampler_kind(std::string_view key, std::string_view value);
float resolve_effective_cfg(float req_cfg, float extras_cfg, const model::GuidanceConfig& guidance);
RefSpec parse_ref_spec(std::string_view raw);
std::pair<int, int> fit_ref_size(int src_w, int src_h, RefFitMode mode, double megapixels, int default_w,
                                 int default_h);
std::vector<std::uint8_t> resolve_pin_mask(std::span<const int> pins, int total_frames, int lat_t,
                                           bool has_first_frame, bool has_last_frame);
void validate_pin_sources(std::span<const int> pins, std::size_t ref_count, bool has_first_frame);
void validate_conditioning(const FamilyExtras& ex, bool has_input_latent, int num_layers = 0);

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept;
void validate_request(const RequestOptions& opts);
void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst);
void reject_pickle_or_zip(const std::filesystem::path& path, const char* label);
AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path);

}  // namespace tela::models::magi2

#pragma once

#include "plan/layout.h"
#include "plan/types.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace tela {
class Safetensors;
namespace engine {
struct Options;
}
}  // namespace tela

namespace tela::models::magi2 {

struct FamilyExtras {
  std::filesystem::path video_vae;
  std::filesystem::path turbo_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path audio_latent_stats;
  std::filesystem::path dit_config;
  std::filesystem::path first_frame;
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
  return default_chunk;
}

inline plan::Layout make_plan_layout(int total_rows, int active_rows) {
  plan::Layout lay{};
  if (total_rows <= 0) return lay;
  const int clamped_active = std::clamp(active_rows, 0, total_rows);
  lay.rows = total_rows;
  lay.reusable_begin = clamped_active;
  if (clamped_active > 0) lay.segments.push_back({0, clamped_active, false});
  if (clamped_active < total_rows) lay.segments.push_back({clamped_active, total_rows, false});
  lay.engine_row.resize(static_cast<std::size_t>(total_rows));
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);
  return lay;
}

FamilyExtras parse_extras(const engine::Options& opts, int max_blocks = 0, bool validate_files = true);
float resolve_decode_fps(std::optional<float> explicit_fps, const Safetensors& st, int lat_t, int n_audio);

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept;
void validate_request(const RequestOptions& opts);
void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst);
void reject_pickle_or_zip(const std::filesystem::path& path, const char* label);
AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path);

}  // namespace tela::models::magi2

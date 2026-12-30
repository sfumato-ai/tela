#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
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

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept;
void validate_request(const RequestOptions& opts);
void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst);
void reject_pickle_or_zip(const std::filesystem::path& path, const char* label);
AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path);

}  // namespace tela::models::magi2

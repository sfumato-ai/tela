#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>

namespace tela::models::magi2 {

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

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept;
void validate_request(const RequestOptions& opts);
void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst);
void reject_pickle_or_zip(const std::filesystem::path& path, const char* label);
AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path);

}  // namespace tela::models::magi2

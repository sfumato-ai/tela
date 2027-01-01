#include "models/magi2/options.h"

#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tela::models::magi2 {
namespace {

struct SizeEntry {
  std::string_view res;
  std::string_view aspect;
  int w;
  int h;
};

constexpr std::array<SizeEntry, 12> k_preset_sizes = {{
    {"540p", "16:9", 896, 512},
    {"540p", "9:16", 512, 896},
    {"540p", "4:3", 832, 624},
    {"540p", "3:4", 624, 832},
    {"540p", "1:1", 720, 720},
    {"540p", "21:9", 1120, 480},
    {"720p", "16:9", 1280, 720},
    {"720p", "9:16", 720, 1280},
    {"720p", "4:3", 1120, 832},
    {"720p", "3:4", 832, 1120},
    {"720p", "1:1", 960, 960},
    {"720p", "21:9", 1472, 640},
}};

}  // namespace

HostWeights parse_host_weights(std::string_view value) {
  if (value == "shared") return HostWeights::shared;
  return parse::toggle("tier1", value) ? HostWeights::pinned : HostWeights::streamed;
}

void reject_pickle_or_zip(const std::filesystem::path& path, const char* label) {
  os::FileReader reader(path);
  const std::size_t file_size = reader.size_bytes();
  if (file_size < 2u) return;
  std::array<std::byte, 4> hdr{};
  const std::size_t n = reader.read_some(hdr);
  const bool is_zip = (n >= 4 && hdr[0] == std::byte{'P'} && hdr[1] == std::byte{'K'} &&
                       hdr[2] == std::byte{0x03} && hdr[3] == std::byte{0x04});
  const bool is_pickle = (n >= 2 && hdr[0] == std::byte{0x80} &&
                          (hdr[1] == std::byte{0x02} || hdr[1] == std::byte{0x03} || hdr[1] == std::byte{0x04} ||
                           hdr[1] == std::byte{0x05}));
  if (is_zip || is_pickle) {
    throw std::runtime_error(std::string(label) + ": pickle/.pyt archive rejected at runtime (convert to safetensors): " +
                             parse::utf8_from_path(path));
  }
}

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept {
  for (const SizeEntry& e : k_preset_sizes) {
    if (e.res == resolution && e.aspect == aspect_ratio) {
      return std::pair<int, int>{e.w, e.h};
    }
  }
  return std::nullopt;
}

void validate_request(const RequestOptions& opts) {
  if (opts.width < 32 || opts.height < 32 || (opts.width % 16) != 0 || (opts.height % 16) != 0) {
    throw parse::ValidationError("magi2: width and height must be >= 32 and multiples of 16", "size");
  }
  if (!std::isfinite(opts.seconds) || opts.seconds <= 0.0f) {
    throw parse::ValidationError("magi2: duration seconds must be positive and finite", "seconds");
  }
  if (opts.fps != 12.5f && opts.fps != 25.0f) {
    throw parse::ValidationError("magi2: fps must be 12.5 or 25.0", "fps");
  }
  if (opts.steps < 1) {
    throw parse::ValidationError("magi2: steps must be >= 1", "steps");
  }
  if (!std::isfinite(opts.shift) || opts.shift <= 0.0f) {
    throw parse::ValidationError("magi2: shift must be positive and finite", "shift");
  }
  if (!std::isfinite(opts.audio_shift) || opts.audio_shift <= 0.0f) {
    throw parse::ValidationError("magi2: audio_shift must be positive and finite", "audio-shift");
  }
}

void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst) {
  const std::string_view trimmed = parse::trim(value);
  const std::string low = parse::ascii_lower(trimmed);
  if (low.empty()) {
    parse::fail(key, value, "wanted a file path, 'off', or 'none'");
  }
  if (low == "off" || low == "none") {
    dst.clear();
  } else {
    dst = parse::path_from_utf8(trimmed);
  }
}

AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path) {
  if (path.empty()) {
    throw std::runtime_error("ear_vae stats: path is empty");
  }
  reject_pickle_or_zip(path, "ear_vae stats");
  const Safetensors st(path);
  if (!st.has("mean") || !st.has("std")) {
    throw std::runtime_error("ear_vae stats: missing required 'mean' and/or 'std' tensors in " +
                             parse::utf8_from_path(path));
  }
  const TensorView& mean_v = expect_tensor(st, "mean", Dtype::f32, {64});
  const TensorView& std_v = expect_tensor(st, "std", Dtype::f32, {64});
  AudioLatentStats out{};
  std::memcpy(out.mean.data(), mean_v.data, sizeof(out.mean));
  std::memcpy(out.std.data(), std_v.data, sizeof(out.std));
  for (std::size_t i = 0; i < 64; ++i) {
    if (!std::isfinite(out.mean[i])) {
      throw std::runtime_error("ear_vae stats: non-finite mean[" + std::to_string(i) + "]");
    }
    if (!std::isfinite(out.std[i]) || out.std[i] <= 0.0f) {
      throw std::runtime_error("ear_vae stats: invalid std[" + std::to_string(i) + "] (must be finite and > 0)");
    }
  }
  return out;
}

}  // namespace tela::models::magi2

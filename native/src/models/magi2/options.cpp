#include "models/magi2/options.h"

#include "core/json.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/magi2/schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

FamilyExtras parse_extras(const engine::Options& opts, int max_blocks, bool validate_files) {
  FamilyExtras ex{};
  for (const std::string& raw : opts.extra) {
    const parse::OptionPair pair = parse::split_pair(raw, true);
    const std::string_view key = parse::trim(pair.key);
    const std::string_view val = parse::trim(pair.value);
    if (key == "video-vae" || key == "vae") {
      ex.video_vae = parse::path_from_utf8(val);
    } else if (key == "turbo-vae" || key == "turbo-vaed") {
      ex.turbo_vae = parse::path_from_utf8(val);
    } else if (key == "audio-vae" || key == "ear-vae") {
      ex.audio_vae = parse::path_from_utf8(val);
    } else if (key == "audio-latent-stats" || key == "audio-stats") {
      ex.audio_latent_stats = parse::path_from_utf8(val);
    } else if (key == "dit-config") {
      ex.dit_config = parse::path_from_utf8(val);
    } else if (key == "first-frame") {
      parse_optional_media_path(key, val, ex.first_frame);
    } else if (key == "shift") {
      ex.shift = parse::number<float>("shift", val, val);
    } else if (key == "audio-shift") {
      ex.audio_shift = parse::number<float>("audio-shift", val, val);
    } else if (key == "fps") {
      ex.fps = parse::number<float>("fps", val, val);
      ex.has_explicit_fps = true;
    } else if (key == "seconds" || key == "duration") {
      ex.seconds = parse::number<float>("seconds", val, val);
      ex.has_explicit_seconds = true;
    } else if (key == "resolution") {
      ex.resolution = std::string(val);
    } else if (key == "aspect-ratio") {
      ex.aspect_ratio = std::string(val);
    } else if (key == "tier1") {
      ex.enable_tier1 = parse::toggle("tier1", val);
    } else if (key == "spark-tau" || key == "spark-reblock-reuse" || key == "swiglu-quant") {
      throw parse::ValidationError("magi2: --" + std::string(key) + " is not supported on MAGI-2", std::string(key));
    } else if (plan::set(ex.attention, key, val, max_blocks)) {
      continue;
    } else {
      throw parse::ValidationError("magi2: unknown option '" + std::string(key) + "'", std::string(key));
    }
  }
  if (ex.attention.step_cache == plan::StepCache::liteca) {
    throw parse::ValidationError(
        "magi2: --step-cache liteca is not supported on MAGI-2 (uses 4-stream mHC, not AdaLN); "
        "use off, reuse, tea, taylor, reuse+tea, or reuse+taylor",
        "step-cache");
  }
  if (!std::isfinite(ex.shift) || ex.shift <= 0.0f) {
    throw parse::ValidationError("magi2: shift must be positive and finite", "shift");
  }
  if (!std::isfinite(ex.audio_shift) || ex.audio_shift <= 0.0f) {
    throw parse::ValidationError("magi2: audio-shift must be positive and finite", "audio-shift");
  }
  if (ex.fps != 12.5f && ex.fps != 25.0f) {
    throw parse::ValidationError("magi2: fps must be 12.5 or 25.0", "fps");
  }
  if (!std::isfinite(ex.seconds) || ex.seconds <= 0.0f) {
    throw parse::ValidationError("magi2: seconds must be positive and finite", "seconds");
  }
  if (!ex.resolution.empty() || !ex.aspect_ratio.empty()) {
    const std::string res = ex.resolution.empty() ? "540p" : ex.resolution;
    const std::string asp = ex.aspect_ratio.empty() ? "16:9" : ex.aspect_ratio;
    if (!lookup_preset_size(res, asp).has_value()) {
      throw parse::ValidationError("magi2: unsupported resolution/aspect-ratio preset (" + res + ", " + asp + ")",
                                   "resolution");
    }
  }
  if (validate_files && !ex.audio_latent_stats.empty()) {
    (void)validate_audio_latent_stats(ex.audio_latent_stats);
  }
  if (ex.audio_vae.empty() != ex.audio_latent_stats.empty()) {
    throw parse::ValidationError(
        "magi2: --audio-vae and --audio-latent-stats must be provided together",
        ex.audio_vae.empty() ? "audio-vae" : "audio-latent-stats");
  }
  return ex;
}

plan::Layout make_plan_layout(int total_rows, int active_rows) {
  plan::Layout lay{};
  if (total_rows <= 0) return lay;
  const int clamped_active = std::clamp(active_rows, 0, total_rows);
  lay.rows = total_rows;
  lay.reusable_begin = clamped_active;
  if (clamped_active > 0 && clamped_active < total_rows) {
    lay.segments.resize(2);
    lay.segments[0] = {0, clamped_active, false};
    lay.segments[1] = {clamped_active, total_rows, false};
  } else {
    lay.segments.resize(1);
    lay.segments[0] = {0, total_rows, false};
  }
  lay.engine_row.resize(static_cast<std::size_t>(total_rows));
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);
  return lay;
}

float resolve_decode_fps(std::optional<float> explicit_fps, const Safetensors& st, int lat_t, int n_audio) {
  if (explicit_fps.has_value()) return *explicit_fps;
  if (const auto it = st.metadata().find("tela"); it != st.metadata().end() && !it->second.empty()) {
    try {
      const nlohmann::json j = parse::json_checked(it->second, std::size_t(4) << 20);
      if (j.is_object() && j.contains("options") && j["options"].is_array()) {
        std::optional<float> meta_fps;
        for (const auto& item : j["options"]) {
          if (!item.is_string()) continue;
          try {
            const std::string raw_opt = item.get<std::string>();
            const parse::OptionPair p = parse::split_pair(raw_opt, true);
            if (parse::trim(p.key) != "fps") continue;
            const float v = parse::number<float>("fps", p.value, parse::trim(p.value));
            if (v == 12.5f || v == 25.0f) meta_fps = v;
          } catch (...) {
          }
        }
        if (meta_fps.has_value()) return *meta_fps;
      }
    } catch (...) {
    }
  }
  if (n_audio > 0) {
    const int exp_12 = expected_audio_tokens(lat_t, 12.5);
    const int exp_25 = expected_audio_tokens(lat_t, 25.0);
    return (std::abs(n_audio - exp_12) < std::abs(n_audio - exp_25)) ? 12.5f : 25.0f;
  }
  return 25.0f;
}

}  // namespace tela::models::magi2

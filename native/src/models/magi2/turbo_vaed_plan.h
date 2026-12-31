#pragma once

#include "core/parse.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace tela::magi2 {

inline std::filesystem::path find_turbo_sidecar_json(const std::filesystem::path& ckpt_path) {
  if (ckpt_path.empty()) return {};
  std::error_code ec;
  const std::filesystem::path dir =
      std::filesystem::is_directory(ckpt_path, ec) ? ckpt_path : ckpt_path.parent_path();
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return {};
  std::vector<std::filesystem::path> turbo_jsons;
  std::filesystem::path fallback;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    std::error_code file_ec;
    if (!entry.is_regular_file(file_ec)) continue;
    const std::string name = parse::utf8_from_path(entry.path().filename());
    if (name.starts_with("TurboV3") && name.ends_with(".json")) {
      turbo_jsons.push_back(entry.path());
    } else if (name == "config.json") {
      fallback = entry.path();
    }
  }
  if (!turbo_jsons.empty()) {
    std::sort(turbo_jsons.begin(), turbo_jsons.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
      return parse::utf8_from_path(a.filename()) < parse::utf8_from_path(b.filename());
    });
    return turbo_jsons.front();
  }
  return fallback;
}

struct DecodeChunk {
  int frame_begin = 0;
  int frame_count = 0;
  const float* rgb_tchw_dev = nullptr;
};
static_assert(std::is_trivially_copyable_v<DecodeChunk>);

struct TurboVAEDChunkPlan {
  int z_start = 0;
  int z_len = 0;
  bool is_first = false;
  int trim_front = 0;
  int keep_frames = 0;
  int out_frame_off = 0;
};

inline constexpr int k_turbo_vaed_temporal_ratio = 4;

constexpr int turbo_vaed_output_frames(int lat_t, int temporal_ratio = k_turbo_vaed_temporal_ratio) noexcept {
  if (lat_t <= 0 || temporal_ratio <= 0) return 0;
  return 1 + (lat_t - 1) * temporal_ratio;
}

constexpr int turbo_vaed_max_keep_frames(int first_chunk_size, int step_size,
                                         int temporal_ratio = k_turbo_vaed_temporal_ratio) noexcept {
  if (first_chunk_size <= 0 || step_size <= 0 || temporal_ratio <= 0) return 0;
  return std::max(1 + (first_chunk_size - 1) * temporal_ratio, step_size * temporal_ratio);
}

inline std::vector<TurboVAEDChunkPlan> plan_turbo_vaed_chunks(int lat_t, int first_chunk_size, int step_size,
                                                              int temporal_ratio = k_turbo_vaed_temporal_ratio) {
  if (lat_t <= 0 || first_chunk_size <= 0 || step_size <= 0 || temporal_ratio <= 0) {
    throw std::invalid_argument("TurboVAED: invalid chunk plan arguments");
  }
  int pad = 0;
  if (lat_t < first_chunk_size) {
    pad = first_chunk_size - lat_t;
  } else if ((lat_t - first_chunk_size) % step_size != 0) {
    pad = step_size - ((lat_t - first_chunk_size) % step_size);
  }
  const int t_pad = lat_t + pad;
  const int total_out = turbo_vaed_output_frames(lat_t, temporal_ratio);

  std::vector<TurboVAEDChunkPlan> chunks;
  if (t_pad == first_chunk_size) {
    chunks.push_back({0, first_chunk_size, true, 0, total_out, 0});
    return chunks;
  }

  int out_off = 0;
  const int c0_keep = 1 + (first_chunk_size - 1) * temporal_ratio;
  chunks.push_back({0, first_chunk_size + 1, true, 0, c0_keep, out_off});
  out_off += c0_keep;

  for (int i = first_chunk_size; i < t_pad; i += step_size) {
    const bool is_last = (i + step_size == t_pad);
    const int left = i - 1;
    const int right = is_last ? (i + step_size) : (i + step_size + 1);
    const int z_len = right - left;
    const int raw_out = z_len * temporal_ratio;
    const int trim_back = is_last ? (pad * temporal_ratio) : temporal_ratio;
    const int keep = raw_out - temporal_ratio - trim_back;
    chunks.push_back({left, z_len, false, temporal_ratio, keep, out_off});
    out_off += keep;
  }
  if (out_off != total_out) {
    throw std::logic_error("TurboVAED: chunk output frame count mismatch");
  }
  return chunks;
}

}  // namespace tela::magi2

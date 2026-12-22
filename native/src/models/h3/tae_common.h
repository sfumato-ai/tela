#pragma once

#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tela::tae_detail {

inline constexpr int k_latent_c = 24;
inline constexpr int k_stages = 3;
inline constexpr int k_blocks_per_stage = 3;
inline constexpr std::array<int, k_stages> k_stage_c = {256, 128, 64};
inline constexpr std::array<int, k_stages> k_stage_out_c = {128, 64, 64};
inline constexpr std::array<int, k_stages> k_tgrow_stride = {1, 2, 2};
inline constexpr int k_head_raw_c = 12;

struct TemporalPlan {
  int s1_stride = 1;
  int s2_stride = 1;
  int t_upscale = 1;
  int total_in_t = 0;
  std::vector<int> kept_raw;
  float out_fps = 0.f;
};

inline int h3_full_frames(int video_t) noexcept {
  if (video_t <= 1) return std::max(0, video_t);
  return ((video_t - 1) / 5) * 17 + ((video_t - 1) % 5) * 4 + 1;
}

inline TemporalPlan plan_temporal(int video_t, float target_fps) {
  TemporalPlan p;
  p.total_in_t = video_t;
  if (video_t <= 1) {
    p.kept_raw = {0};
    p.out_fps = 0.f;
    return p;
  }
  const float want_fps = (target_fps <= 0.f || target_fps >= 24.f) ? 24.f : std::max(1.f, target_fps);
  if (want_fps <= 7.5f) p.s1_stride = 1, p.s2_stride = 1, p.t_upscale = 1;
  else if (want_fps <= 13.5f) p.s1_stride = 2, p.s2_stride = 1, p.t_upscale = 2;
  else p.s1_stride = 2, p.s2_stride = 2, p.t_upscale = 4;

  const int raw_n = video_t * p.t_upscale;
  const int chunk_frames = 5 * p.t_upscale;
  const int trim = p.t_upscale - 1;
  std::vector<int> kept_h3;
  kept_h3.reserve(std::size_t(raw_n));
  for (int i = 0; i < raw_n; ++i)
    if ((i % chunk_frames) >= trim) kept_h3.push_back(i);
  if (kept_h3.empty()) kept_h3.push_back(raw_n - 1);

  const int full_f = h3_full_frames(video_t);
  const float clip_s = float(full_f) / 24.f;
  const float native_fps = clip_s > 0.f ? float(kept_h3.size()) / clip_s : 24.f;
  if (want_fps >= native_fps - 0.5f || kept_h3.size() <= 1) {
    p.kept_raw = std::move(kept_h3);
    p.out_fps = (p.t_upscale == 4) ? 24.f : native_fps;
  } else {
    const int n_out = std::clamp(int(std::lround(clip_s * want_fps)), 1, int(kept_h3.size()));
    p.kept_raw.reserve(std::size_t(n_out));
    for (int k = 0; k < n_out; ++k) {
      const int idx = (n_out == 1) ? 0 : int(std::lround(double(k) * double(kept_h3.size() - 1) / double(n_out - 1)));
      p.kept_raw.push_back(kept_h3[std::size_t(std::clamp(idx, 0, int(kept_h3.size()) - 1))]);
    }
    p.out_fps = (n_out <= 1 || clip_s <= 0.f) ? 0.f : float(n_out) / clip_s;
  }
  return p;
}

inline bool is_valid_tae_weight(const Safetensors& st, std::string_view name, std::int64_t k, std::int64_t c) {
  if (!st.has(name)) return false;
  const TensorView& v = st.at(name);
  if (v.shape.size() != 4 || v.shape[0] != k || v.shape[1] != c) return false;
  if (is_float_dtype(v.dtype)) return true;
  if (v.dtype != Dtype::i8) return false;
  const std::string scale_name = std::string(name) + "_scale";
  if (!st.has(scale_name)) return false;
  const TensorView& sv = st.at(scale_name);
  return sv.dtype == Dtype::f32 && sv.shape.size() == 1 && sv.shape[0] == k;
}

}

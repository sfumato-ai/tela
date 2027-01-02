#pragma once

#include "core/checked.h"
#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {

inline constexpr double k_audio_sample_rate = 44100.0;
inline constexpr double k_audio_hop = 1024.0;
inline constexpr double k_audio_latent_fps_rope = 43.066;
inline constexpr double k_time_pos_fps = 5.0;
inline constexpr double k_ref_video_fps = 12.5;
inline constexpr int k_vae_temporal_stride = 4;
inline constexpr int k_vae_spatial_stride = 16;

struct LatentLengths {
  int video_t = 0;
  int audio_a = 0;
  int tail = 0;
  double clip_seconds = 0.0;  // dead-wiring-ok: exact snapped clip duration verified by host spec tests
};

struct Schedule {
  std::vector<float> video_ts;
  std::vector<float> audio_ts;
};

struct RopeCoord {
  float text_pos = 0.0f;
  float t = 0.0f;
  float h = 0.0f;
  float w = 0.0f;
  float grid_t = 0.0f;
  float grid_h = 0.0f;
  float grid_w = 0.0f;
  float ref_t = 0.0f;
  float ref_h = 0.0f;
  float ref_w = 0.0f;
};

struct RefCoordSpecs {
  std::vector<int> audio_lengths;
  std::vector<int> audio_parents;
  std::vector<std::array<int, 2>> image_hw;
  std::vector<std::array<int, 3>> video_thw;
};

struct ModalityPerm {
  std::vector<std::int32_t> perm;      // modality-sorted index -> sequence index
  std::vector<std::int32_t> inv_perm;  // sequence index -> modality-sorted index
  std::array<int, 3> sizes{};
  int total_rows = 0;
};

inline ModalityPerm build_modality_perm(int n_video, int n_audio, int n_text, int n_ref_audio = 0,
                                        int n_ref_visual = 0) {
  if (n_video < 0 || n_audio < 0 || n_text < 0 || n_ref_audio < 0 || n_ref_visual < 0) {
    throw std::invalid_argument("magi2 perm: negative modality token counts");
  }
  const int total = n_video + n_audio + n_text + n_ref_audio + n_ref_visual;
  ModalityPerm out{};
  out.total_rows = total;
  out.sizes = {n_video + n_ref_visual, n_audio + n_ref_audio, n_text};
  out.perm.resize(static_cast<std::size_t>(total));
  out.inv_perm.resize(static_cast<std::size_t>(total));

  const int seq_audio = n_video;
  const int seq_text = seq_audio + n_audio;
  const int seq_ref_audio = seq_text + n_text;
  const int seq_ref_visual = seq_ref_audio + n_ref_audio;

  int m = 0;
  for (int i = 0; i < n_video; ++i) out.perm[static_cast<std::size_t>(m++)] = i;
  for (int i = 0; i < n_ref_visual; ++i) out.perm[static_cast<std::size_t>(m++)] = seq_ref_visual + i;
  for (int i = 0; i < n_audio; ++i) out.perm[static_cast<std::size_t>(m++)] = seq_audio + i;
  for (int i = 0; i < n_ref_audio; ++i) out.perm[static_cast<std::size_t>(m++)] = seq_ref_audio + i;
  for (int i = 0; i < n_text; ++i) out.perm[static_cast<std::size_t>(m++)] = seq_text + i;

  for (int i = 0; i < total; ++i) {
    out.inv_perm[static_cast<std::size_t>(out.perm[static_cast<std::size_t>(i)])] = i;
  }
  return out;
}

inline double snap_frames(double frames) noexcept {
  const double rounded = std::round(frames);
  return std::abs(frames - rounded) <= 1e-6 ? rounded : frames;
}

inline constexpr int tail_frames(double fps) noexcept { return (fps == 25.0) ? 1 : 0; }

inline int expected_audio_tokens(int video_t, double fps, int stride = k_vae_temporal_stride) noexcept {
  const int tail = tail_frames(fps);
  const double clip_sec = (1.0 + double(stride) * double(video_t - 1) + double(tail)) / fps;
  return std::max(1, static_cast<int>(std::ceil(clip_sec * k_audio_sample_rate / k_audio_hop)));
}

inline LatentLengths latent_lengths(double seconds, double fps, int stride = k_vae_temporal_stride) {
  if (!std::isfinite(seconds) || seconds <= 0.0) {
    throw std::invalid_argument("magi2 schedule: duration must be positive and finite");
  }
  if (fps != 12.5 && fps != 16.0 && fps != 20.0 && fps != 25.0) {
    throw std::invalid_argument("magi2 schedule: fps must be 12.5, 16.0, 20.0, or 25.0");
  }
  if (stride <= 0) {
    throw std::invalid_argument("magi2 schedule: stride must be positive");
  }
  const int tail = tail_frames(fps);
  const double snapped = snap_frames(seconds * fps);
  const int video_t = std::max(1, static_cast<int>(std::ceil((snapped - 1.0 - double(tail)) / double(stride))) + 1);
  const double clip_sec = (1.0 + double(stride) * double(video_t - 1) + double(tail)) / fps;
  const int audio_a = expected_audio_tokens(video_t, fps, stride);
  return {video_t, audio_a, tail, clip_sec};
}

inline float shift_sigma(float u, float shift) noexcept {
  return (shift * u) / (1.0f + (shift - 1.0f) * u);
}

inline Schedule build_schedule(int steps, std::span<const float> knots, float video_shift = 7.0f,
                               float audio_shift = 3.0f, float denoise = 1.0f) {
  if (!std::isfinite(video_shift) || video_shift <= 0.0f || !std::isfinite(audio_shift) || audio_shift <= 0.0f) {
    throw std::invalid_argument("magi2 schedule: shifts must be positive and finite");
  }
  if (!std::isfinite(denoise) || denoise <= 0.0f || denoise > 1.0f) {
    throw std::invalid_argument("magi2 schedule: denoise must be finite and in (0, 1]");
  }
  std::vector<float> base_u;
  if (!knots.empty()) {
    if (knots.size() < 2u) throw std::invalid_argument("magi2 schedule: knots needs at least 2 entries");
    base_u.assign(knots.begin(), knots.end());
    for (float u : base_u) {
      if (!std::isfinite(u) || u < 0.0f || u > 1.0f) {
        throw std::invalid_argument("magi2 schedule: knots must be finite and in [0, 1]");
      }
    }
    for (std::size_t i = 1; i < base_u.size(); ++i) {
      if (!(base_u[i] < base_u[i - 1])) {
        throw std::invalid_argument("magi2 schedule: knots must strictly decrease");
      }
    }
  } else {
    if (steps < 1) throw std::invalid_argument("magi2 schedule: steps must be >= 1");
    base_u.resize(static_cast<std::size_t>(steps) + 1u);
    for (int i = 0; i <= steps; ++i) {
      base_u[static_cast<std::size_t>(i)] =
          (i == steps) ? 0.0f : (1.0f - static_cast<float>(i) / static_cast<float>(steps));
    }
  }

  std::vector<float> eff_u;
  constexpr float k_snap_eps = 1e-4f;
  if (denoise >= base_u[0] - k_snap_eps) {
    eff_u = std::move(base_u);
  } else {
    const std::size_t last = base_u.size() - 1u;
    std::size_t nearest = 0;
    float best_dist = std::fabs(base_u[0] - denoise);
    for (std::size_t i = 1; i < last; ++i) {
      const float d = std::fabs(base_u[i] - denoise);
      if (d < best_dist) {
        best_dist = d;
        nearest = i;
      }
    }
    if (best_dist <= k_snap_eps) {
      eff_u.assign(base_u.begin() + static_cast<std::ptrdiff_t>(nearest), base_u.end());
    } else {
      eff_u.reserve(base_u.size() + 1u);
      eff_u.push_back(denoise);
      for (float u : base_u) {
        if (u < denoise) eff_u.push_back(u);
      }
      if (eff_u.size() < 2u) eff_u.push_back(0.0f);
    }
  }

  Schedule out;
  out.video_ts.resize(eff_u.size());
  out.audio_ts.resize(eff_u.size());
  for (std::size_t i = 0; i < eff_u.size(); ++i) {
    out.video_ts[i] = shift_sigma(eff_u[i], video_shift);
    out.audio_ts[i] = shift_sigma(eff_u[i], audio_shift);
  }
  for (std::size_t i = 1; i < eff_u.size(); ++i) {
    if (!(out.video_ts[i] < out.video_ts[i - 1]) || !(out.audio_ts[i] < out.audio_ts[i - 1])) {
      throw std::invalid_argument("magi2 schedule: shifted schedule is not strictly decreasing");
    }
  }
  return out;
}

inline Schedule dual_shift_steps(int steps, float video_shift = 7.0f, float audio_shift = 3.0f) {
  return build_schedule(steps, {}, video_shift, audio_shift, 1.0f);
}

inline std::vector<float> step_video_times_masked(float t_step, int video_t,
                                                  std::span<const std::uint8_t> pinned_lat_frames) {
  if (video_t < 1) {
    throw std::invalid_argument("magi2 schedule: video_t must be >= 1");
  }
  std::vector<float> out(static_cast<std::size_t>(video_t), t_step);
  const std::size_t lim = std::min<std::size_t>(out.size(), pinned_lat_frames.size());
  for (std::size_t t = 0; t < lim; ++t) {
    if (pinned_lat_frames[t] != 0u) out[t] = 0.0f;
  }
  return out;
}

inline std::vector<float> step_video_times(float t_step, int video_t, bool has_first_frame) {
  std::array<std::uint8_t, 1> pin0 = {static_cast<std::uint8_t>(has_first_frame ? 1u : 0u)};
  return step_video_times_masked(t_step, video_t, pin0);
}

inline std::uint64_t stream_seed(std::int64_t seed, std::string_view stream) {
  const std::string payload = std::to_string(seed) + ":" + std::string(stream);
  const std::array<std::uint8_t, 32> digest = Sha256::bytes(payload.data(), payload.size());
  std::uint64_t raw = 0;
  for (int i = 0; i < 8; ++i) {
    raw |= static_cast<std::uint64_t>(digest[static_cast<std::size_t>(i)]) << (8 * i);
  }
  return raw & ((std::uint64_t{1} << 63) - 1ULL);
}

// dead-wiring-ok: test-api
inline std::vector<float> sinusoidal_embedding_1d(std::span<const float> raw_t, int valid_rows, int dim = 64) {
  if (dim <= 0 || (dim % 2) != 0) {
    throw std::invalid_argument("magi2 schedule: sinusoidal_embedding_1d dim must be a positive even integer");
  }
  const int half = dim / 2;
  const int total = static_cast<int>(raw_t.size());
  const int clamped_valid = std::clamp(valid_rows, 0, total);
  std::vector<float> freqs(static_cast<std::size_t>(half));
  const double log_10000 = std::log(10000.0);
  for (int k = 0; k < half; ++k) {
    freqs[static_cast<std::size_t>(k)] = static_cast<float>(std::exp(-log_10000 * double(k) / double(half)));
  }
  std::vector<float> out(static_cast<std::size_t>(total) * static_cast<std::size_t>(dim), 0.0f);
  for (int r = 0; r < clamped_valid; ++r) {
    const float pos = raw_t[static_cast<std::size_t>(r)] * 1000.0f;
    float* row = out.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(dim);
    for (int k = 0; k < half; ++k) {
      const float arg = pos * freqs[static_cast<std::size_t>(k)];
      row[k] = std::cos(arg);
      row[half + k] = std::sin(arg);
    }
  }
  return out;
}

inline double clock_video_seconds(int latent_t, double fps, int stride = k_vae_temporal_stride) noexcept {
  if (latent_t <= 0) return 0.0;
  return (1.0 + double(latent_t - 1) * double(stride)) / fps;
}

inline double clock_audio_seconds(int audio_len, double audio_latent_fps = k_audio_latent_fps_rope) noexcept {
  return (audio_len > 0) ? (double(audio_len) / audio_latent_fps) : 0.0;
}

inline std::vector<float> clock_video_positions(int latent_t, double fps, double seconds,
                                                double time_pos_fps = k_time_pos_fps) {
  std::vector<float> out(static_cast<std::size_t>(latent_t), 0.0f);
  if (latent_t <= 1) return out;
  const double chunk = (seconds - 1.0 / fps) / double(latent_t - 1);
  for (int i = 0; i < latent_t - 1; ++i) {
    out[static_cast<std::size_t>(i + 1)] = static_cast<float>((1.0 / fps + chunk * (double(i) + 0.5)) * time_pos_fps);
  }
  return out;
}

inline std::vector<float> clock_audio_positions(int audio_len, double start, double seconds_opt,
                                                double audio_latent_fps = k_audio_latent_fps_rope,
                                                double time_pos_fps = k_time_pos_fps) {
  std::vector<float> out(static_cast<std::size_t>(audio_len), 0.0f);
  if (audio_len <= 0) return out;
  const double step = (seconds_opt > 0.0) ? (seconds_opt / double(audio_len)) : (1.0 / audio_latent_fps);
  for (int i = 0; i < audio_len; ++i) {
    out[static_cast<std::size_t>(i)] = static_cast<float>(start + (double(i) + 0.5) * step * time_pos_fps);
  }
  return out;
}

inline std::vector<RopeCoord> build_multimodal_coords(std::array<int, 3> video_grid, double fps, int audio_len,
                                                      int text_len, const RefCoordSpecs& refs = {}, int pad_rows = 0,
                                                      int stride = k_vae_temporal_stride,
                                                      double audio_latent_fps = k_audio_latent_fps_rope,
                                                      double time_pos_fps = k_time_pos_fps,
                                                      double target_time_offset_sec = 0.0) {
  const int T = video_grid[0];
  const int H = video_grid[1];
  const int W = video_grid[2];
  if (T < 1 || H < 1 || W < 1 || audio_len < 0 || text_len < 0 || pad_rows < 0) {
    throw std::invalid_argument("magi2 coords: invalid grid or sequence lengths");
  }
  if (!std::isfinite(target_time_offset_sec) || target_time_offset_sec < 0.0) {
    throw std::invalid_argument("magi2 coords: target_time_offset_sec must be finite and >= 0");
  }
  if (refs.audio_lengths.size() != refs.audio_parents.size()) {
    throw std::invalid_argument("magi2 coords: audio_lengths/audio_parents mismatch");
  }

  std::vector<RopeCoord> out;
  const double seconds = std::max(clock_video_seconds(T, fps, stride), clock_audio_seconds(audio_len, audio_latent_fps));
  const double offset_ticks = target_time_offset_sec * time_pos_fps;
  int cursor = 0;

  auto append_grid = [&](int gt, int gh, int gw, int rt, int rh, int rw, std::span<const float> t_pos, int group,
                         bool is_text) {
    int idx = 0;
    for (int ti = 0; ti < gt; ++ti) {
      for (int hi = 0; hi < gh; ++hi) {
        for (int wi = 0; wi < gw; ++wi) {
          RopeCoord c{};
          c.text_pos = static_cast<float>(is_text ? (group + idx) : group);
          if (!is_text) {
            c.t = t_pos.empty() ? static_cast<float>(ti) : t_pos[static_cast<std::size_t>(ti)];
            c.h = static_cast<float>(hi);
            c.w = static_cast<float>(wi);
          }
          c.grid_t = static_cast<float>(gt);
          c.grid_h = static_cast<float>(gh);
          c.grid_w = static_cast<float>(gw);
          c.ref_t = static_cast<float>(rt);
          c.ref_h = static_cast<float>(rh);
          c.ref_w = static_cast<float>(rw);
          out.push_back(c);
          ++idx;
        }
      }
    }
  };

  std::vector<float> vid_t = clock_video_positions(T, fps, seconds, time_pos_fps);
  if (offset_ticks > 0.0) {
    for (float& v : vid_t) v += static_cast<float>(offset_ticks);
  }
  append_grid(T, H, W, T, H, W, vid_t, cursor++, false);

  if (audio_len > 0) {
    const std::vector<float> aud_t =
        clock_audio_positions(audio_len, offset_ticks, seconds, audio_latent_fps, time_pos_fps);
    append_grid(audio_len, 1, 1, audio_len, 1, 1, aud_t, cursor++, false);
  }
  if (text_len > 0) {
    append_grid(text_len, 1, 1, 1, 1, 1, {}, cursor, true);
    cursor += text_len + 1;
  }

  struct SlotLoc {
    int group = 0;
    double t0 = 0.0;
  };
  std::vector<SlotLoc> audio_locs(refs.audio_lengths.size());
  std::vector<SlotLoc> image_locs(refs.image_hw.size());
  std::vector<SlotLoc> video_locs(refs.video_thw.size());

  double start = (target_time_offset_sec + seconds + 1.0) * time_pos_fps;
  for (std::size_t k = 0; k < refs.audio_lengths.size(); ++k) {
    if (refs.audio_parents[k] != -1) continue;
    audio_locs[k] = {cursor++, start};
    start += (clock_audio_seconds(refs.audio_lengths[k], audio_latent_fps) + 1.0) * time_pos_fps;
  }
  for (std::size_t k = 0; k < refs.image_hw.size(); ++k) {
    image_locs[k] = {cursor++, start};
    start += 1.0 * time_pos_fps;
  }
  for (std::size_t k = 0; k < refs.video_thw.size(); ++k) {
    double span = clock_video_seconds(refs.video_thw[k][0], k_ref_video_fps, stride);
    for (std::size_t a = 0; a < refs.audio_parents.size(); ++a) {
      if (refs.audio_parents[a] == static_cast<int>(k)) {
        span = std::max(span, clock_audio_seconds(refs.audio_lengths[a], audio_latent_fps));
      }
    }
    video_locs[k] = {cursor++, start};
    start += (span + 1.0) * time_pos_fps;
  }

  for (std::size_t k = 0; k < refs.audio_lengths.size(); ++k) {
    const int parent = refs.audio_parents[k];
    const SlotLoc loc = (parent == -1) ? audio_locs[k] : video_locs[static_cast<std::size_t>(parent)];
    const int n = refs.audio_lengths[k];
    const std::vector<float> at = clock_audio_positions(n, loc.t0, 0.0, audio_latent_fps, time_pos_fps);
    append_grid(n, 1, 1, n, 1, 1, at, loc.group, false);
  }
  for (std::size_t k = 0; k < refs.image_hw.size(); ++k) {
    const float t0 = static_cast<float>(image_locs[k].t0);
    const std::array<float, 1> single = {t0};
    append_grid(1, refs.image_hw[k][0], refs.image_hw[k][1], 1, refs.image_hw[k][0], refs.image_hw[k][1], single,
                image_locs[k].group, false);
  }
  for (std::size_t k = 0; k < refs.video_thw.size(); ++k) {
    const int rt = refs.video_thw[k][0];
    const int rh = refs.video_thw[k][1];
    const int rw = refs.video_thw[k][2];
    const double span = clock_video_seconds(rt, k_ref_video_fps, stride);
    std::vector<float> vt = clock_video_positions(rt, k_ref_video_fps, span, time_pos_fps);
    for (float& v : vt) v += static_cast<float>(video_locs[k].t0);
    append_grid(rt, rh, rw, rt, rh, rw, vt, video_locs[k].group, false);
  }
  for (int i = 0; i < pad_rows; ++i) {
    RopeCoord c{};
    c.grid_t = static_cast<float>(pad_rows);
    c.grid_h = 1.0f;
    c.grid_w = 1.0f;
    c.ref_t = static_cast<float>(pad_rows);
    c.ref_h = 1.0f;
    c.ref_w = 1.0f;
    out.push_back(c);
  }
  return out;
}

struct StepArenaSpec {
  std::size_t vid_elems = 0;
  std::size_t vid_all_elems = 0;
  std::size_t aud_elems = 0;
  std::size_t aud_all_elems = 0;
  std::size_t v_vid_lat_elems = 0;
  std::size_t v_aud_lat_elems = 0;
  std::size_t prefix_aug_vid_elems = 0;
  std::size_t text_bf16_elems = 0;
  std::size_t coords_rows = 0;
  std::size_t max_total_rows = 0;
  std::size_t plan_state_bytes = 0;
  std::size_t uncond_text_bf16_elems = 0;
  std::size_t uncond_rows = 0;
  std::size_t mask_vid_elems = 0;
  std::size_t init_clean_vid_elems = 0;
  std::size_t init_prev_vid_elems = 0;
  std::size_t mask_aud_elems = 0;
  std::size_t init_prev_aud_elems = 0;
};

struct StepArenaLayout {
  std::size_t vid_lat = 0;
  std::size_t vid_eval = 0;
  std::size_t noise_vid = 0;
  std::size_t carry_mask_vid = 0;
  std::size_t vid_rows = 0;
  std::size_t v_vid_rows = 0;
  std::size_t v_vid_lat = 0;
  std::size_t aud_lat = 0;
  std::size_t aud_rows = 0;
  std::size_t v_aud_rows = 0;
  std::size_t v_aud_lat = 0;
  std::size_t text = 0;
  std::size_t coords = 0;
  std::size_t raw_t = 0;
  std::size_t perm = 0;
  std::size_t inv_perm = 0;
  std::size_t plan_state = 0;
  std::size_t uncond_text = 0;
  std::size_t uncond_coords = 0;
  std::size_t uncond_perm = 0;
  std::size_t uncond_inv_perm = 0;
  std::size_t clean_vid = 0;
  std::size_t mask_vid = 0;
  std::size_t init_clean_vid = 0;
  std::size_t init_prev_vid = 0;
  std::size_t clean_aud = 0;
  std::size_t mask_aud = 0;
  std::size_t init_prev_aud = 0;
  std::size_t total_bytes = 0;
};

inline StepArenaLayout plan_step_arena(const StepArenaSpec& s) {
  constexpr std::size_t k_align = 256u;
  constexpr std::size_t k_bf16_bytes = sizeof(std::uint16_t);
  StepArenaLayout out{};
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> std::size_t {
    if (bytes == 0u) return 0u;
    off = checked::round_up(off, k_align);
    const std::size_t cur = off;
    off = checked::add(off, bytes);
    return cur;
  };
  out.vid_lat = take(checked::mul(s.vid_elems, sizeof(float)));
  out.vid_eval = take(checked::mul(s.prefix_aug_vid_elems, sizeof(float)));
  out.noise_vid = take(checked::mul(s.prefix_aug_vid_elems, sizeof(float)));
  out.carry_mask_vid = take(checked::mul(s.prefix_aug_vid_elems, sizeof(float)));
  out.vid_rows = take(checked::mul(s.vid_all_elems, sizeof(float)));
  out.v_vid_rows = take(checked::mul(s.vid_all_elems, sizeof(float)));
  out.v_vid_lat = take(checked::mul(s.v_vid_lat_elems, sizeof(float)));
  out.aud_lat = take(checked::mul(s.aud_elems, sizeof(float)));
  out.aud_rows = take(checked::mul(s.aud_all_elems, sizeof(float)));
  out.v_aud_rows = take(checked::mul(s.aud_all_elems, sizeof(float)));
  out.v_aud_lat = take(checked::mul(s.v_aud_lat_elems, sizeof(float)));
  out.text = take(checked::mul(s.text_bf16_elems, k_bf16_bytes));
  out.coords = take(checked::mul(s.coords_rows, sizeof(RopeCoord)));
  out.raw_t = take(checked::mul(s.max_total_rows, sizeof(float)));
  out.perm = take(checked::mul(s.coords_rows, sizeof(std::int32_t)));
  out.inv_perm = take(checked::mul(s.coords_rows, sizeof(std::int32_t)));
  out.plan_state = take(s.plan_state_bytes);
  out.uncond_text = take(checked::mul(s.uncond_text_bf16_elems, k_bf16_bytes));
  out.uncond_coords = take(checked::mul(s.uncond_rows, sizeof(RopeCoord)));
  out.uncond_perm = take(checked::mul(s.uncond_rows, sizeof(std::int32_t)));
  out.uncond_inv_perm = take(checked::mul(s.uncond_rows, sizeof(std::int32_t)));
  out.clean_vid = take(checked::mul(s.mask_vid_elems, sizeof(float)));
  out.mask_vid = take(checked::mul(s.mask_vid_elems, sizeof(float)));
  out.init_clean_vid = take(checked::mul(s.init_clean_vid_elems, sizeof(float)));
  out.init_prev_vid = take(checked::mul(s.init_prev_vid_elems, sizeof(float)));
  out.clean_aud = take(checked::mul(s.mask_aud_elems, sizeof(float)));
  out.mask_aud = take(checked::mul(s.mask_aud_elems, sizeof(float)));
  out.init_prev_aud = take(checked::mul(s.init_prev_aud_elems, sizeof(float)));
  out.total_bytes = checked::round_up(off, k_align);
  return out;
}

}  // namespace tela::models::magi2

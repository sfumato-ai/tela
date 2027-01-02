#include "common/test_support.h"
#include "models/common/window.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using check::error_of;
using check::require;
namespace win = tela::window;

template <class Fn>
bool throws(Fn&& fn) {
  return !error_of(std::forward<Fn>(fn)).empty();
}

int h3_default_stride(int win_t) noexcept {
  if (win_t >= 27) return win_t - 12;
  if (win_t == 22) return 15;
  return std::max(5, ((win_t - 7) / 5) * 5);
}

win::Quantum make_h3_quantum() {
  static constexpr std::array<int, 7> k_candidates = {42, 37, 32, 27, 22, 17, 12};
  return {
      .base_tokens = 2,
      .stride_tokens = 5,
      .base_frames = 5,
      .stride_frames = 17,
      .tail_frames = 0,
      .min_window_tokens = 12,
      .audio_ticks_per_frame = 5.0 / 3.0,
      .rope_origin_per_frame = 5.0 / 3.0,
      .ceil_audio_ticks = false,
      .auto_candidates = k_candidates,
      .default_stride = &h3_default_stride,
  };
}

win::Quantum make_magi2_quantum(double fps) {
  static constexpr std::array<int, 6> k_candidates = {32, 25, 21, 17, 13, 9};
  if (!(std::isfinite(fps) && fps > 0.0)) throw std::runtime_error("magi2: fps must be finite and positive");
  return {
      .base_tokens = 1,
      .stride_tokens = 1,
      .base_frames = 1,
      .stride_frames = 4,
      .tail_frames = (std::abs(fps - 25.0) < 0.25) ? 1 : 0,
      .min_window_tokens = 9,
      .audio_ticks_per_frame = (44100.0 / 1024.0) / fps,
      .rope_origin_per_frame = 5.0 / fps,
      .ceil_audio_ticks = true,
      .auto_candidates = k_candidates,
      .default_stride = nullptr,
  };
}

void test_h3_golden_parity() {
  const win::Quantum q = make_h3_quantum();
  q.validate();

  require(q.snap_window_tokens(1) == 12, "H3 snap_window_tokens clamps small frames to 12");
  require(q.snap_window_tokens(39) == 12, "H3 39f -> 12 tok");
  require(q.snap_window_tokens(73) == 22, "H3 73f -> 22 tok");
  require(q.snap_window_tokens(90) == 27, "H3 90f -> 27 tok");
  require(q.snap_window_tokens(124) == 37, "H3 124f -> 37 tok");
  require(q.snap_window_tokens(141) == 42, "H3 141f -> 42 tok");
  require(q.snap_window_tokens(192) == 57, "H3 192f -> 57 tok");
  require(q.snap_window_tokens(209) == 62, "H3 209f -> 62 tok");
  require(q.snap_carry_tokens(5) == 2, "H3 carry 5f -> 2 tok");
  require(q.snap_carry_tokens(22) == 7, "H3 carry 22f -> 7 tok");
  require(q.snap_carry_tokens(39) == 12, "H3 carry 39f -> 12 tok");

  require(q.pixel_frames(0) == 0, "H3 pixel_frames(0) == 0");
  require(q.pixel_frames(2) == 5, "H3 pixel_frames(2) == 5");
  require(q.pixel_frames(12) == 39, "H3 pixel_frames(12) == 39");
  require(q.pixel_frames(22) == 73, "H3 pixel_frames(22) == 73");
  require(q.audio_ticks(2) == 8, "H3 audio_ticks(2) == 8");
  require(q.audio_ticks(12) == 65, "H3 audio_ticks(12) == 65");
  require(q.audio_ticks(22) == 122, "H3 audio_ticks(22) == 122");

  require(q.plan_stride(12, 0) == 5, "H3 default stride for 12 tok");
  require(q.plan_stride(22, 0) == 15, "H3 default stride for 22 tok");
  require(q.plan_stride(27, 0) == 15, "H3 default stride for 27 tok");
  require(q.plan_stride(42, 0) == 30, "H3 default stride for 42 tok");

  const auto w_first = win::pyramid_weights(5, true, false);
  const auto w_mid = win::pyramid_weights(5, false, false);
  const auto w_last = win::pyramid_weights(5, false, true);
  require(w_first[0] == 1.f && w_first[4] < w_first[0], "pyramid first flat left");
  require(std::abs(w_mid[0] - w_mid[4]) < 1e-6f && w_mid[2] == 1.f, "pyramid mid symmetric peak");
  require(w_last[4] == 1.f && w_last[0] < w_last[4], "pyramid last flat right");

  require(win::resolve_schedule({win::BlendMode::auto_, -1, 0}, q, 6, true) == win::Schedule{0, 0},
          "auto + guide -> average");
  require(win::resolve_schedule({win::BlendMode::auto_, -1, 0}, q, 6, false) == win::Schedule{6, 0},
          "auto + no guide -> full pin");
  require(win::resolve_schedule({win::BlendMode::average, -1, 0}, q, 6, false) == win::Schedule{0, 0},
          "average -> 0 seq steps");
  require(win::resolve_schedule({win::BlendMode::pin, -1, 22}, q, 6, true) == win::Schedule{6, 7},
          "pin:22 -> 6 steps, 7 carry tok");
  require(win::resolve_schedule({win::BlendMode::warmup, -1, 0}, q, 6, true) == win::Schedule{4, 2},
          "warmup auto -> 4 seq steps, 2 carry tok");

  for (const int frames : {39, 73, 124, 175, 241, 300}) {
    const int total_t = q.snap_window_tokens(frames);
    const int total_a = q.audio_ticks(total_t);
    const win::Plan p = win::plan(q, total_t, total_a, 0, 73, 22);
    const auto pins = win::plan_pins(p, q, {4, 2});
    std::vector<win::PinSpan> vp;
    std::vector<win::PinSpan> ap;
    vp.reserve(pins.size());
    ap.reserve(pins.size());
    for (const auto& item : pins) {
      vp.push_back(item.video);
      ap.push_back(item.audio);
    }
    win::validate_spans(p.windows, total_t, total_a, vp, ap);
  }

  const win::Plan wp241 = win::plan(q, 72, 405, 0, 192, 39);
  const auto p241 = win::plan_pins(wp241, q, {4, 2});
  require(wp241.windows.size() == 2 && p241[1].video.len() == 2 && p241[1].audio.len() == 8 &&
              p241[1].audio.begin > 200,
          "241f clamped warmup:4:5 parity");

  const win::Plan wp1314 = win::plan(q, 387, 2190, 0, 209, 39);
  const auto p1314 = win::plan_pins(wp1314, q, {4, 2});
  require(wp1314.windows.size() == 8 && p1314.back().video.len() == 2 && p1314.back().audio.len() == 8 &&
              p1314.back().audio.begin > 150,
          "1314f clamped warmup:4:5 parity");
}

void test_magi2_quantum() {
  const win::Quantum q12 = make_magi2_quantum(12.5);
  const win::Quantum q25 = make_magi2_quantum(25.0);
  q12.validate();
  q25.validate();

  require(q12.pixel_frames(1) == 1 && q12.pixel_frames(9) == 33 && q12.pixel_frames(17) == 65,
          "MAGI-2 4*(t-1)+1 pixel_frames");
  require(q12.tail_frames == 0 && q25.tail_frames == 1, "MAGI-2 tail_frames 0@12.5 vs 1@25");
  require(q12.audio_ticks(17) == 224, "MAGI-2 12.5fps 17t -> 224 EAR-VAE audio ticks");
  require(q25.audio_ticks(32) == 218, "MAGI-2 25.0fps 32t -> 218 EAR-VAE audio ticks (with tail_frames=1)");

  require(std::abs(q12.rope_origin(10) - (40.0 * 5.0 / 12.5)) < 1e-9, "MAGI-2 rope_origin uses 5.0/fps");
  require(std::abs(q12.audio_origin(10) - (40.0 * (44100.0 / 1024.0) / 12.5)) < 1e-9,
          "MAGI-2 audio_origin uses 43.06640625/fps");
  require(std::abs(q12.rope_origin(10) - q12.audio_origin(10)) > 100.0,
          "MAGI-2 rope_origin and audio_origin stay strictly distinct");

  const win::Plan p = win::plan(q12, 41, q12.audio_ticks(41), 0, 65, 16);
  require(p.is_windowed() && p.window_t == 17 && p.stride_t == 13 && p.overlap_t == 4,
          "MAGI-2 explicit 65f window / 16f overlap");
  const auto pins = win::plan_pins(p, q12, {4, 2});
  std::vector<win::PinSpan> vp;
  std::vector<win::PinSpan> ap;
  for (const auto& item : pins) {
    vp.push_back(item.video);
    ap.push_back(item.audio);
  }
  win::validate_spans(p.windows, 41, q12.audio_ticks(41), vp, ap);
  require(pins[1].video.len() == 2 && pins[1].audio.len() > 0, "MAGI-2 carry pin populates video and audio");

  const win::Plan p_auto = win::plan(
      q25, 64, q25.audio_ticks(64), 0, 0, 0,
      [](int win_t) -> win::Fit { return {win_t <= 21, std::size_t(win_t) * 1000}; });
  require(p_auto.is_windowed() && p_auto.auto_windowed && p_auto.window_t == 21,
          "MAGI-2 auto_candidates picks 21");
  require(p_auto.stride_t == 16 && p_auto.overlap_t == 5, "MAGI-2 generic 25% default stride");
}

void test_bare_fit_matrix() {
  const win::Quantum q = make_h3_quantum();
  auto cost = [](int win_t, bool cache) -> std::size_t {
    return std::size_t(win_t) * (cache ? 600u : 500u);
  };

  {
    int full_calls = 0;
    int bare_calls = 0;
    const win::Plan p = win::plan(
        q, 47, 250, 0, 0, 0,
        [&](int t) -> win::Fit {
          ++full_calls;
          return {cost(t, true) <= 30000u, cost(t, true)};
        },
        [&](int t) -> win::Fit {
          ++bare_calls;
          return {cost(t, false) <= 30000u, cost(t, false)};
        });
    require(!p.is_windowed() && !p.auto_windowed && !p.dropped_step_cache, "case A: fit_fn fits -> single-pass");
    require(full_calls == 1 && bare_calls == 0 && p.est_single_pass_bytes == cost(47, true), "case A probe counts");
  }

  {
    int full_calls = 0;
    int bare_calls = 0;
    const win::Plan p = win::plan(
        q, 47, 250, 0, 0, 0,
        [&](int t) -> win::Fit {
          ++full_calls;
          return {cost(t, true) <= 25000u, cost(t, true)};
        },
        [&](int t) -> win::Fit {
          ++bare_calls;
          return {cost(t, false) <= 25000u, cost(t, false)};
        });
    require(!p.is_windowed() && !p.auto_windowed && p.dropped_step_cache, "case B: bare fits -> dropped_step_cache");
    require(full_calls == 1 && bare_calls == 1 && p.est_single_pass_bytes == cost(47, false), "case B probe counts");
  }

  {
    const win::Plan p_bare = win::plan(
        q, 47, 250, 0, 0, 0,
        [&](int t) -> win::Fit { return {cost(t, true) <= 19000u, cost(t, true)}; },
        [&](int t) -> win::Fit { return {cost(t, false) <= 19000u, cost(t, false)}; });
    const win::Plan p_full = win::plan(
        q, 47, 250, 0, 0, 0,
        [&](int t) -> win::Fit { return {cost(t, true) <= 19000u, cost(t, true)}; });
    require(p_bare.is_windowed() && p_bare.auto_windowed && !p_bare.dropped_step_cache && p_bare.window_t == 37,
            "case C: bare candidate scan picks 37");
    require(p_full.is_windowed() && p_full.window_t == 27, "case C: full-only candidate scan picks 27");
  }

  {
    struct ExplicitBoolFit {
      bool armed = false;
      explicit operator bool() const noexcept { return armed; }
      win::Fit operator()(int) const { throw std::runtime_error("unarmed ExplicitBoolFit must not be invoked"); }
    };
    const win::Plan p_unarmed = win::plan(q, 47, 250, 0, 0, 0, ExplicitBoolFit{false}, ExplicitBoolFit{false});
    require(!p_unarmed.is_windowed() && !p_unarmed.auto_windowed && !p_unarmed.dropped_step_cache,
            "unarmed explicit-bool callable is treated as empty without invoking it");

    const std::function<win::Fit(int)> empty_fn{};
    const win::Plan p_empty_fn = win::plan(q, 47, 250, 0, 0, 0, empty_fn, empty_fn);
    require(!p_empty_fn.is_windowed() && !p_empty_fn.auto_windowed && !p_empty_fn.dropped_step_cache,
            "empty std::function is treated as empty without invoking it");

    using FitPtr = win::Fit (*)(int);
    const FitPtr null_ptr = nullptr;
    const win::Plan p_null_ptr = win::plan(q, 47, 250, 0, 0, 0, null_ptr, null_ptr);
    require(!p_null_ptr.is_windowed() && !p_null_ptr.auto_windowed && !p_null_ptr.dropped_step_cache,
            "null function pointer is treated as empty without invoking it");

    const FitPtr raw_ptr = +[](int win_t) -> win::Fit { return {win_t <= 27, std::size_t(win_t) * 100u}; };
    const win::Plan p_raw_ptr = win::plan(q, 47, 250, 0, 0, 0, raw_ptr);
    require(p_raw_ptr.is_windowed() && p_raw_ptr.auto_windowed && p_raw_ptr.window_t == 27,
            "non-null function pointer invokes auto candidate scan cleanly");
  }

  {
    const win::Plan p_min = win::plan(
        q, 47, 250, 0, 0, 0,
        [](int t) -> win::Fit { return {false, std::size_t(t) * 9999u}; },
        [](int t) -> win::Fit { return {false, std::size_t(t) * 8888u}; });
    require(p_min.is_windowed() && p_min.auto_windowed && p_min.window_t == q.min_window_tokens,
            "case D: all candidates fail -> deterministic min_window_tokens");
  }
}

void test_latent_oracles() {
  auto run_layout_oracle = [](int channels, int hw, int total_t, int win_t, int stride, win::LatentLayout layout) {
    const std::size_t total_elems = std::size_t(channels) * total_t * hw;
    const std::size_t win_elems = std::size_t(channels) * win_t * hw;
    auto idx = [&](int c, int t, int p, int t_dim) -> std::size_t {
      return layout == win::LatentLayout::c_t_hw
                 ? (std::size_t(c) * t_dim + t) * hw + p
                 : std::size_t(t) * (channels * hw) + std::size_t(c) * hw + p;
    };

    std::vector<float> const_src(total_elems, 3.25f);
    std::vector<float> ramp_src(total_elems, 0.f);
    for (int c = 0; c < channels; ++c)
      for (int t = 0; t < total_t; ++t)
        for (int p = 0; p < hw; ++p)
          ramp_src[idx(c, t, p, total_t)] = static_cast<float>(0.5 * c + 1.25 * t - 0.1 * p);

    std::vector<int> starts;
    for (int s = 0; s + win_t < total_t; s += stride) starts.push_back(s);
    if (starts.empty() || starts.back() != total_t - win_t) starts.push_back(total_t - win_t);

    std::vector<float> acc_const(total_elems, 0.f);
    std::vector<float> acc_ramp(total_elems, 0.f);
    std::vector<float> w_sum(static_cast<std::size_t>(total_t), 0.f);
    std::vector<float> win_buf(win_elems, 0.f);

    for (std::size_t wi = 0; wi < starts.size(); ++wi) {
      const auto weights = win::pyramid_weights(win_t, wi == 0, wi + 1 == starts.size());
      win::copy_span(const_src.data(), total_t, starts[wi], win_buf.data(), win_t, 0, win_t, channels, hw, layout);
      win::accum_span(win_buf.data(), win_t, starts[wi], weights, acc_const.data(), total_t, channels, hw, layout);
      win::copy_span(ramp_src.data(), total_t, starts[wi], win_buf.data(), win_t, 0, win_t, channels, hw, layout);
      win::accum_span(win_buf.data(), win_t, starts[wi], weights, acc_ramp.data(), total_t, channels, hw, layout);
      for (int j = 0; j < win_t; ++j) w_sum[static_cast<std::size_t>(starts[wi] + j)] += weights[static_cast<std::size_t>(j)];
    }
    win::normalize_accum(acc_const.data(), total_t, w_sum, channels, hw, layout);
    win::normalize_accum(acc_ramp.data(), total_t, w_sum, channels, hw, layout);

    double max_const_err = 0.0;
    double max_ramp_err = 0.0;
    for (std::size_t i = 0; i < total_elems; ++i) {
      max_const_err = std::max(max_const_err, std::abs(double(acc_const[i]) - double(const_src[i])));
      max_ramp_err = std::max(max_ramp_err, std::abs(double(acc_ramp[i]) - double(ramp_src[i])));
    }
    require(max_const_err < 1e-6, "constant field pyramid blend preserves exact value");
    require(max_ramp_err < 1e-4, "analytical linear ramp blend matches FP64 oracle");

    std::vector<float> win_a(win_elems, 0.f);
    std::vector<float> win_b(win_elems, 0.f);
    win::copy_span(ramp_src.data(), total_t, starts[0], win_a.data(), win_t, 0, win_t, channels, hw, layout);
    win::copy_span(ramp_src.data(), total_t, starts[1], win_b.data(), win_t, 0, win_t, channels, hw, layout);
    require(win::overlap_rel_l1(win_a.data(), starts[0], win_t, win_b.data(), starts[1], win_t, channels, hw, layout) <
                1e-12,
            "identical overlap yields rel_l1 == 0");
    require(win::overlap_rel_l1(win_a.data(), 0, win_t, win_b.data(), win_t, win_t, channels, hw, layout) == 0.0,
            "disjoint windows yield rel_l1 == 0");

    std::vector<float> zeros(win_elems, 0.f);
    require(win::overlap_rel_l1(zeros.data(), 0, win_t, zeros.data(), 0, win_t, channels, hw, layout) == 0.0,
            "all-zero overlap yields 0.0 without NaN");

    for (float& v : win_b) v *= 2.f;
    const double rel = win::overlap_rel_l1(win_a.data(), starts[0], win_t, win_b.data(), starts[1], win_t, channels, hw,
                                           layout);
    require(std::abs(rel - (2.0 / 3.0)) < 1e-6, "2x scaled overlap has analytical rel_l1 == 2/3");

    std::vector<float> overlap_copy = ramp_src;
    win::copy_span(overlap_copy.data(), total_t, 0, overlap_copy.data(), total_t, 2, total_t - 2, channels, hw,
                   layout);
    for (int c = 0; c < channels; ++c)
      for (int t = 0; t < total_t - 2; ++t)
        for (int p = 0; p < hw; ++p)
          require(overlap_copy[idx(c, t + 2, p, total_t)] == ramp_src[idx(c, t, p, total_t)],
                  "overlapping in-place copy_span preserves values via memmove");
  };

  run_layout_oracle(24, 4, 17, 10, 6, win::LatentLayout::c_t_hw);
  run_layout_oracle(48, 3, 19, 9, 5, win::LatentLayout::c_t_hw);
  run_layout_oracle(64, 1, 25, 11, 7, win::LatentLayout::t_c);
}

void test_options_masks_and_prompts() {
  require(win::parse_blend("window-blend", "auto") == win::Blend{win::BlendMode::auto_, -1, 0}, "parse auto");
  require(win::parse_blend("window-blend", "average") == win::Blend{win::BlendMode::average, -1, 0}, "parse average");
  require(win::parse_blend("window-blend", "pin:17") == win::Blend{win::BlendMode::pin, -1, 17}, "parse pin:17");
  require(win::parse_blend("window-blend", "pin:full") == win::Blend{win::BlendMode::pin, -1, 0}, "parse pin:full");
  require(win::parse_blend("window-blend", "warmup:4:5") == win::Blend{win::BlendMode::warmup, 4, 5},
          "parse warmup:4:5");
  require(win::parse_blend("window-blend", "warmup:auto:10") == win::Blend{win::BlendMode::warmup, -1, 10},
          "parse warmup:auto:10");

  require(win::format_blend({win::BlendMode::auto_, -1, 0}) == "auto", "format auto");
  require(win::format_blend({win::BlendMode::average, -1, 0}) == "average", "format average");
  require(win::format_blend({win::BlendMode::pin, -1, 0}) == "pin", "format pin");
  require(win::format_blend({win::BlendMode::pin, -1, 22}) == "pin:22", "format pin:22");
  require(win::format_blend({win::BlendMode::warmup, 4, 5}) == "warmup:4:5", "format warmup:4:5");
  require(win::format_blend({win::BlendMode::warmup, 4, 0}) == "warmup:4", "format warmup:4");
  require(win::format_blend({win::BlendMode::warmup, -1, 5}) == "warmup:auto:5", "format warmup:auto:5");
  require(win::format_blend({win::BlendMode::warmup, -1, 0}) == "warmup", "format warmup");

  require(!win::parse_rope_global("window-rope", "local"), "parse local");
  require(win::parse_rope_global("window-rope", "GLOBAL"), "parse global case-insensitive");
  require(win::parse_prefix_noise_aug("prefix-noise-aug", "0") == 0.f, "prefix_noise_aug 0.0");
  require(win::parse_prefix_noise_aug("prefix-noise-aug", "0.5") == 0.5f, "prefix_noise_aug 0.5");

  require(!win::scope_includes(0, -1), "scope_includes rejects wi = -1 even for mask == 0");
  require(win::scope_includes(0, 0) && win::scope_includes(0, 63) && win::scope_includes(0, 64),
          "scope_includes mask == 0 allows all non-negative wi");
  const std::uint64_t high_bit = std::uint64_t{1} << 63;
  require(!win::scope_includes(high_bit, -1), "scope_includes rejects wi = -1");
  require(!win::scope_includes(high_bit, 0), "scope_includes bit 0 clear");
  require(win::scope_includes(high_bit, 63), "scope_includes bit 63 set");
  require(!win::scope_includes(high_bit, 64), "scope_includes wi = 64 returns false without shift UB");

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  require(win::pinned_video_timestep(0.f, 0.8f, 0.999f) == 0.999f, "pinned_video_timestep aug=0");
  require(win::pinned_video_timestep(0.1f, 0.8f, 0.999f) == 0.9f, "pinned_video_timestep clamps 1 - aug");
  require(win::pinned_video_timestep(0.1f, 0.02f, 0.999f) == 0.98f, "pinned_video_timestep clamps to 1 - sigma_v");
  require(win::pinned_video_timestep(nan_f, 0.8f, 0.999f) == 0.999f, "pinned_video_timestep guards NaN aug");
  require(win::pinned_video_timestep(0.1f, nan_f, 0.999f) == 0.999f, "pinned_video_timestep guards NaN sigma_v");

  const win::Quantum q = make_h3_quantum();
  const win::Plan p2 = win::plan(q, 42, 235, 0, 90, 0);
  const auto pipe = win::split_prompt("Beat one | Beat two", p2, true);
  require(pipe.split_active && pipe.beat_count == 2 && pipe.texts.size() == 2 && pipe.texts[0] == "Beat one" &&
              pipe.texts[1] == "Beat two",
          "single pipe split");
  require(!win::split_prompt("Beat one | Beat two", p2, false).split_active, "single pipe disabled");
  const auto dbl = win::split_prompt("A\n||\nB", p2, false);
  require(dbl.split_active && dbl.beat_count == 2 && dbl.texts[0] == "A" && dbl.texts[1] == "B", "double pipe split");
}

void test_unhappy_path_guards() {
  const win::Quantum q = make_h3_quantum();
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();

  require(throws([&] { make_magi2_quantum(0.0); }), "fps == 0 rejected");
  require(throws([&] { make_magi2_quantum(-12.5); }), "negative fps rejected");
  require(throws([&] { make_magi2_quantum(nan_d); }), "NaN fps rejected");
  require(throws([&] { make_magi2_quantum(inf_d); }), "Inf fps rejected");

  {
    win::Quantum bad = q;
    bad.stride_tokens = 0;
    require(throws([&] { bad.validate(); }), "stride_tokens <= 0 rejected");
    bad = q;
    bad.min_window_tokens = 13;
    require(throws([&] { bad.validate(); }), "unaligned min_window_tokens rejected");
    bad = q;
    bad.default_stride = [](int) noexcept { return 0; };
    require(throws([&] { (void)bad.plan_stride(22, 0); }), "default_stride <= 0 rejected");
    bad = q;
    bad.default_stride = [](int) noexcept { return 7; };
    require(throws([&] { (void)bad.plan_stride(22, 0); }), "unaligned default_stride rejected");
    static constexpr std::array<int, 2> k_bad_cands = {22, 13};
    bad = q;
    bad.auto_candidates = k_bad_cands;
    require(throws([&] { bad.validate(); }), "unaligned auto_candidates rejected");
  }

  {
    win::Quantum custom{
        .base_tokens = 4,
        .stride_tokens = 5,
        .base_frames = 5,
        .stride_frames = 17,
        .tail_frames = 0,
        .min_window_tokens = 14,
        .audio_ticks_per_frame = 5.0 / 3.0,
        .rope_origin_per_frame = 5.0 / 3.0,
    };
    const int s_def = custom.plan_stride(14, 0);
    const int s_max = custom.plan_stride(14, std::numeric_limits<int>::max());
    require(s_def == 5 && (s_def % 5) == 0, "plan_stride keeps base=4,stride=5,win=14 phase-aligned");
    require(s_max == 5 && (s_max % 5) == 0, "plan_stride with INT_MAX overlap clamps without UB");

    win::Quantum huge_stride{
        .base_tokens = 1,
        .stride_tokens = 1 << 29,
        .base_frames = 1,
        .stride_frames = 4,
        .tail_frames = 0,
        .min_window_tokens = (1 << 30) + 1,
        .audio_ticks_per_frame = 0.0,
        .rope_origin_per_frame = 0.0,
    };
    require(huge_stride.plan_stride((1 << 30) + 1, 0) == (1 << 29),
            "plan_stride handles stride_tokens > INT_MAX / 4 without signed overflow");
    require(huge_stride.plan_stride((1 << 30) + 1, std::numeric_limits<int>::max()) == (1 << 29),
            "plan_stride overlap_frames > 0 handles huge stride_tokens without signed overflow");

    win::Quantum min_eq_stride{
        .base_tokens = 1,
        .stride_tokens = 1,
        .base_frames = 1,
        .stride_frames = 4,
        .min_window_tokens = 1,
    };
    require(throws([&] { min_eq_stride.validate(); }), "Quantum min_window_tokens <= stride_tokens rejected");
    win::Quantum min_lt_two_strides{
        .base_tokens = 2,
        .stride_tokens = 5,
        .base_frames = 5,
        .stride_frames = 17,
        .min_window_tokens = 7,
    };
    require(throws([&] { min_lt_two_strides.validate(); }), "Quantum min_window_tokens < 2 * stride_tokens rejected");

    require(win::slice_begin(100, 20, nan_d, false) == 0, "slice_begin guards NaN origin");
    require(win::slice_begin(100, 20, -inf_d, false) == 0, "slice_begin guards -Inf origin");
    require(win::slice_begin(100, 20, inf_d, false) == 0, "slice_begin guards +Inf origin");
    require(win::slice_begin(100, 20, 1e30, false) == 80, "slice_begin clamps huge finite origin without UB");
    require(win::slice_begin(-5, 20, 10.0, false) == 0, "slice_begin guards negative total_t without underflow");
    require(win::slice_begin(100, 20, nan_d, true) == 80, "slice_begin is_last returns max_begin");
  }

  require(throws([&] { (void)q.plan_stride(0, 0); }), "plan_stride win_t <= 0 rejected");
  require(throws([&] { (void)q.plan_stride(5, 0); }), "plan_stride win_t <= stride_tokens rejected");
  require(throws([&] { (void)win::plan(q, 0, 0, 0, 73, 22); }), "total_video_t <= 0 rejected");
  require(throws([&] { (void)win::plan(q, 42, -1, 0, 73, 22); }), "negative total_audio_t rejected");
  require(throws([&] { (void)win::plan(q, 42, 200, 0, 73, 73); }), "overlap >= window_frames rejected");
  require(throws([&] { (void)win::plan(q, 42, 200, 0, 73, 90); }), "overlap > window_frames rejected");
  require(throws([&] { (void)win::plan_fixed(q, 42, 200, 0, 0, 0); }), "plan_fixed win_t <= 0 rejected");

  const win::Plan short_plan = win::plan(q, 7, 0, 0, 73, 22);
  require(!short_plan.is_windowed() && short_plan.windows.size() == 1 && short_plan.windows[0].video_len == 7 &&
              short_plan.windows[0].audio_len == 0,
          "total_video_t < min_window_tokens & total_audio_t == 0 falls back cleanly");
  const win::Plan unaligned = win::plan(q, 15, 50, 0, 73, 22);
  require(!unaligned.is_windowed() && unaligned.windows[0].video_len == 15,
          "non-phase-aligned H3 falls back cleanly to single-pass");

  require(throws([&] { (void)win::parse_prefix_noise_aug("prefix-noise-aug", "-0.01"); }), "negative aug rejected");
  require(throws([&] { (void)win::parse_prefix_noise_aug("prefix-noise-aug", "0.51"); }), "aug > 0.5 rejected");
  require(throws([&] { (void)win::parse_prefix_noise_aug("prefix-noise-aug", "nan"); }), "NaN aug rejected");
  require(throws([&] { (void)win::parse_prefix_noise_aug("prefix-noise-aug", "inf"); }), "Inf aug rejected");

  require(throws([&] { (void)win::parse_blend("window-blend", ""); }), "empty blend rejected");
  require(throws([&] { (void)win::parse_blend("window-blend", "auto:1"); }), "auto with param rejected");
  require(throws([&] { (void)win::parse_blend("window-blend", "average:1"); }), "average with param rejected");
  require(throws([&] { (void)win::parse_blend("window-blend", "warmup:0"); }), "warmup:0 rejected");
  require(throws([&] { (void)win::parse_blend("window-blend", "warmup:-2"); }), "warmup negative steps rejected");
  require(throws([&] { (void)win::parse_blend("window-blend", "pin:4", 5); }), "pin carry < min rejected");
  require(throws([&] { (void)win::parse_blend("window-blend", "bogus"); }), "unknown blend rejected");
  require(throws([&] { (void)win::parse_rope_global("window-rope", "world"); }), "unknown rope rejected");

  std::vector<float> buf(32, 1.f);
  std::vector<float> zero_w = {1.f, 0.f};
  std::vector<float> neg_w = {1.f, -0.5f};
  std::vector<float> nan_w = {1.f, nan_f};
  std::vector<float> inf_w = {1.f, inf_f};
  require(throws([&] { win::normalize_accum(buf.data(), 2, zero_w, 4, 4); }), "weight_sum == 0 rejected");
  require(throws([&] { win::normalize_accum(buf.data(), 2, neg_w, 4, 4); }), "negative weight_sum rejected");
  require(throws([&] { win::normalize_accum(buf.data(), 2, nan_w, 4, 4); }), "NaN weight_sum rejected");
  require(throws([&] { win::normalize_accum(buf.data(), 2, inf_w, 4, 4); }), "Inf weight_sum rejected");
  require(throws([&] { win::accum_span(buf.data(), 2, 0, zero_w, buf.data(), 2, 4, 4); }),
          "overlapping accum_span buffers rejected");
  require(throws([&] { win::copy_span(buf.data(), 2, 0, buf.data(), 1, 0, 1, 4, 4, win::LatentLayout::c_t_hw); }),
          "overlapping c_t_hw copy_span with src_t != dst_t rejected");
  require(throws([&] { win::copy_span(buf.data(), 2, 0, buf.data() + 1, 2, 0, 1, 2, 2, win::LatentLayout::c_t_hw); }),
          "overlapping c_t_hw copy_span with shifted base pointer rejected");

  const auto bad_layout = static_cast<win::LatentLayout>(99);
  std::vector<float> dst_buf(32, 0.f);
  std::vector<float> ok_w = {1.f, 1.f};
  auto throws_invalid_arg = [](auto&& fn) -> bool {
    try {
      fn();
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  require(throws_invalid_arg([&] { win::copy_span(buf.data(), 2, 0, dst_buf.data(), 2, 0, 1, 4, 4, bad_layout); }),
          "copy_span rejects unknown LatentLayout with invalid_argument");
  require(throws_invalid_arg([&] { win::accum_span(buf.data(), 2, 0, ok_w, dst_buf.data(), 2, 4, 4, bad_layout); }),
          "accum_span rejects unknown LatentLayout with invalid_argument");
  require(throws_invalid_arg([&] { win::normalize_accum(dst_buf.data(), 2, ok_w, 4, 4, bad_layout); }),
          "normalize_accum rejects unknown LatentLayout with invalid_argument");
  require(throws_invalid_arg([&] {
            (void)win::overlap_rel_l1(buf.data(), 0, 2, dst_buf.data(), 0, 2, 4, 4, bad_layout);
          }),
          "overlap_rel_l1 rejects unknown LatentLayout with invalid_argument");
  require(win::overlap_rel_l1(buf.data(), std::numeric_limits<int>::max() - 10, 5, dst_buf.data(),
                              std::numeric_limits<int>::max() - 3, 5, 1, 1) == 0.0,
          "overlap_rel_l1 avoids signed int overflow near INT_MAX");

  const std::vector<float> ones10(10, 1.f);
  std::vector<win::Span> gap_spans = {
      {.video_begin = 0, .video_len = 10, .video_weights = ones10},
      {.video_begin = 12, .video_len = 10, .video_weights = ones10},
  };
  require(throws([&] { win::validate_spans(gap_spans, 22, 0); }), "coverage gap [0..10) + [12..22) rejected");

  std::vector<win::Span> short_cover = {
      {.video_begin = 0, .video_len = 10, .video_weights = ones10},
  };
  require(throws([&] { win::validate_spans(short_cover, 12, 0); }), "uncovered tail rejected");

  std::vector<win::Span> valid_spans = {
      {.video_begin = 0, .video_len = 10, .video_weights = ones10},
      {.video_begin = 6, .video_len = 10, .video_weights = ones10},
  };
  std::vector<win::PinSpan> w0_pin = {{0, 2}, {0, 4}};
  require(throws([&] { win::validate_spans(valid_spans, 16, 0, w0_pin); }), "windows[0] non-empty pin rejected");

  std::vector<win::PinSpan> non_causal = {{0, 0}, {0, 6}};
  require(throws([&] { win::validate_spans(valid_spans, 16, 0, non_causal); }), "non-causal carry pin rejected");

  std::vector<win::PinSpan> bad_pin_end = {{0, 0}, {0, 10}};
  require(throws([&] { win::validate_spans(valid_spans, 16, 0, bad_pin_end); }), "pin end >= len rejected");

  const win::PinSpan inverted{5, 3};
  require(inverted.empty() && inverted.len() == 0, "inverted PinSpan reports empty and len() == 0");
  require(!win::is_valid_pin(inverted, 0) && !win::is_valid_pin(inverted, 10),
          "is_valid_pin rejects inverted PinSpan{5, 3} for both len == 0 and len > 0");
  std::vector<win::PinSpan> inverted_zero_len = {{0, 0}, {5, 3}};
  require(throws([&] { win::validate_spans(valid_spans, 16, 0, {}, inverted_zero_len); }),
          "validate_spans rejects inverted PinSpan{5, 3} with audio_len == 0");
  std::vector<win::PinSpan> nonzero_empty_w0 = {{1, 1}, {0, 2}};
  require(throws([&] { win::validate_spans(valid_spans, 16, 0, nonzero_empty_w0); }),
          "validate_spans rejects non-zero empty pin {1, 1} on windows[0]");

  require(throws([&] { win::validate_pin_ranges(valid_spans, w0_pin, {}); }),
          "seq_steps == 0 range validation rejects non-empty windows[0] video pin");
  require(throws([&] { win::validate_pin_ranges(valid_spans, bad_pin_end, {}); }),
          "seq_steps == 0 range validation rejects out-of-range video pin");
  require(throws([&] { win::validate_pin_ranges(valid_spans, {}, inverted_zero_len); }),
          "seq_steps == 0 / audio_forced range validation rejects inverted audio pin on len == 0");
  win::validate_pin_ranges(valid_spans, non_causal, {});
  win::validate_spans(valid_spans, 16, 0);
}

void test_derived_auto_candidates() {
  win::Quantum q1 = make_magi2_quantum(25.0);
  q1.auto_candidates = {};
  for (int lim : {63, 49, 41, 13, 9}) {
    int probes = 0;
    const win::Plan p = win::plan(q1, 80, q1.audio_ticks(80), 0, 0, 0, [&](int t) -> win::Fit {
      ++probes;
      return {t <= lim, std::size_t(t) * 1000u};
    });
    require(p.is_windowed() && p.auto_windowed && p.window_t == lim,
            "empty auto_candidates binary-searches exact largest fitting window");
    require(probes <= 9, "binary search probes O(log N)");
  }

  win::Quantum q5 = make_h3_quantum();
  q5.auto_candidates = {};
  const win::Plan p5 = win::plan(q5, 62, q5.audio_ticks(62), 0, 0, 0,
                                 [](int t) -> win::Fit { return {t <= 49, std::size_t(t) * 1000u}; });
  require(p5.is_windowed() && p5.auto_windowed && p5.window_t == 47,
          "empty auto_candidates respects stride_tokens phase alignment (47 = 2 + 9*5)");
}


void test_plan_spread_magi2() {
  const win::Quantum q = make_magi2_quantum(16.0);
  q.validate();

  const win::Plan single = win::plan_spread(q, 21, q.audio_ticks(21), 0, 32, 0);
  require(!single.is_windowed() && single.windows.size() == 1u,
          "spread: total <= win_t yields a single window");
  require(single.window_t == 21 && single.overlap_t == 0 && single.stride_t == 21,
          "spread single-window reports exact window geometry");

  require(throws([&] { win::plan_spread(q, 0, 0, 0, 32, 0); }),
          "spread rejects non-positive total_video_t");
  require(throws([&] { win::plan_spread(q, 80, 0, 0, 0, 0); }), "spread rejects non-positive win_t");
  require(throws([&] { win::plan_spread(q, 80, 0, 0, q.stride_tokens, 0); }),
          "spread rejects win_t <= stride_tokens");

  for (const int total : {41, 80, 133, 160, 241}) {
    const int total_a = q.audio_ticks(total);
    const win::Plan p = win::plan_spread(q, total, total_a, 0, 32, 0);
    const win::Plan greedy = win::plan(q, total, total_a, 0, 32, 0);
    require(p.is_windowed(), "spread windowed for long timelines");
    require(p.windows.size() <= greedy.windows.size(),
            "spread never exceeds the greedy default-stride window count");

    // stride_tokens == 1 and win_t == 32 -> ov_min == 1, stride_max == 31.
    const std::int64_t span = total - 32;
    const std::size_t minimal =
        static_cast<std::size_t>((span + 30) / 31) + 1u;
    require(p.windows.size() == minimal,
            "spread uses the minimal window count for the given win_t / overlap budget");

    require(p.windows.front().video_begin == 0, "spread first start is exactly 0");
    require(p.windows.back().video_begin == span, "spread last start is exactly total - win_t");
    int prev = -1;
    for (const auto& s : p.windows) {
      require(s.video_len == 32, "spread keeps window_t constant across windows");
      require(s.video_begin > prev, "spread starts are strictly increasing");
      require(prev < 0 || s.video_begin - prev <= 31, "spread gaps stay within stride_max");
      prev = s.video_begin;
    }

    require(p.windows.front().audio_begin == 0, "spread first audio window starts at 0");
    require(p.windows.back().audio_begin + p.windows.back().audio_len == total_a,
            "spread last audio window reaches the audio tail");

    const win::Plan spaced = win::plan_spread(q, total, total_a, 0, 32, 8);
    require(spaced.windows.size() >= p.windows.size(),
            "an explicit window-overlap costs at least as many spread windows");
  }

  const win::Plan even = win::plan_spread(q, 241, q.audio_ticks(241), 0, 32, 0);
  for (std::size_t i = 2; i < even.windows.size(); ++i) {
    const int g0 = even.windows[i - 1].video_begin - even.windows[i - 2].video_begin;
    const int g1 = even.windows[i].video_begin - even.windows[i - 1].video_begin;
    require(std::abs(g1 - g0) <= 1, "spread distributes starts evenly (adjacent gaps differ by <= 1)");
  }
}

void test_plan_spread_h3() {
  const win::Quantum q = make_h3_quantum();
  q.validate();

  // win_t 27: ov_min == stride_tokens == 5 -> stride_max == 22; span 97 needs 5 gaps.
  const win::Plan p = win::plan_spread(q, 124, q.audio_ticks(124), 0, 27, 0);
  require(p.is_windowed(), "H3 spread windowed for long timelines");
  require(p.windows.size() == 6u, "H3 spread uses the minimal 6-window plan for 124 @ 27");
  require(p.windows.front().video_begin == 0 && p.windows.back().video_begin == 97,
          "H3 spread keeps exact 0 / total - win_t endpoints");
  int prev = -1;
  for (const auto& s : p.windows) {
    require(s.video_len == 27, "H3 spread keeps window_t constant");
    require(s.video_begin > prev, "H3 spread starts are strictly increasing");
    require(prev < 0 || s.video_begin - prev <= 22, "H3 spread gaps stay within stride_max");
    prev = s.video_begin;
  }
  require(p.windows.front().audio_begin == 0, "H3 spread first audio window starts at 0");
  require(p.windows.back().audio_begin + p.windows.back().audio_len == q.audio_ticks(124),
          "H3 spread last audio window reaches the audio tail");
}

}  // namespace

int main() {
  return check::run("common_window", [] {
    test_h3_golden_parity();
    test_magi2_quantum();
    test_derived_auto_candidates();
    test_bare_fit_matrix();
    test_latent_oracles();
    test_options_masks_and_prompts();
    test_unhappy_path_guards();
    test_plan_spread_magi2();
    test_plan_spread_h3();
  });
}

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tela::window {

struct Quantum {
  int base_tokens = 1;
  int stride_tokens = 1;
  int base_frames = 1;
  int stride_frames = 4;
  int tail_frames = 0;
  int min_window_tokens = 5;
  double audio_ticks_per_frame = 0.0;
  double rope_origin_per_frame = 0.0;
  bool ceil_audio_ticks = false;
  std::span<const int> auto_candidates;
  int (*default_stride)(int win_t) noexcept = nullptr;

  void validate() const;
  int snap_window_tokens(int frames) const;
  int snap_carry_tokens(int frames) const;
  int pixel_frames(int latent_t) const;
  int audio_ticks(int latent_t) const;
  double audio_origin(int start_t) const;
  double rope_origin(int start_t) const;
  int plan_stride(int win_t, int overlap_frames) const;
};

enum class BlendMode : std::uint8_t { auto_, average, pin, warmup };

struct Blend {
  BlendMode mode = BlendMode::auto_;
  int seq_steps = -1;
  int carry_frames = 0;
  constexpr bool operator==(const Blend&) const noexcept = default;
};

struct Schedule {
  int seq_steps = 0;
  int carry_tokens = 0;
  constexpr bool operator==(const Schedule&) const noexcept = default;
};

struct PinSpan {
  int begin = 0;
  int end = 0;

  constexpr bool empty() const noexcept { return end <= begin; }
  constexpr int len() const noexcept { return end > begin ? end - begin : 0; }
  constexpr bool operator==(const PinSpan&) const noexcept = default;
};

struct Pins {
  PinSpan video;
  PinSpan audio;
  constexpr bool operator==(const Pins&) const noexcept = default;
};

struct Span {
  int video_begin = 0;
  int video_len = 0;
  int audio_begin = 0;
  int audio_len = 0;
  int ref_audio_begin = 0;
  int ref_audio_len = 0;
  double rope_origin = 0.0;
  double audio_origin = 0.0;
  std::vector<float> video_weights;
  std::vector<float> audio_weights;
};

struct Fit {
  bool fits = true;
  std::size_t peak_bytes = 0;
  constexpr bool operator==(const Fit&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<Quantum>);
static_assert(std::is_trivially_copyable_v<Blend>);
static_assert(std::is_trivially_copyable_v<Schedule>);
static_assert(std::is_trivially_copyable_v<PinSpan>);
static_assert(std::is_trivially_copyable_v<Pins>);
static_assert(std::is_trivially_copyable_v<Fit>);

struct NoFit {};

struct Plan {
  int window_t = 0;
  int stride_t = 0;
  int overlap_t = 0;
  bool auto_windowed = false;
  bool dropped_step_cache = false;
  std::size_t est_single_pass_bytes = 0;
  std::vector<Span> windows;

  bool is_windowed() const noexcept { return windows.size() > 1; }
};

struct PromptBeats {
  std::vector<std::string> texts;
  int beat_count = 0;
  bool split_active = false;
};

enum class LatentLayout : std::uint8_t { c_t_hw, t_c };

Blend parse_blend(std::string_view key, std::string_view value, int min_carry_frames = 5);
std::string format_blend(const Blend& blend);
bool parse_rope_global(std::string_view key, std::string_view value);
float parse_prefix_noise_aug(std::string_view key, std::string_view value);
std::uint64_t parse_scope_mask(std::string_view key, std::string_view full_raw, std::string_view suffix);

constexpr bool scope_includes(std::uint64_t mask, int wi) noexcept {
  if (wi < 0) return false;
  if (mask == 0) return true;
  return wi < 64 && ((mask >> static_cast<unsigned>(wi)) & std::uint64_t{1}) != 0;
}

Schedule resolve_schedule(const Blend& blend, const Quantum& quantum, int steps, bool has_guide);

constexpr PinSpan carry_span(int held, int carry) noexcept {
  const int safe_held = held > 0 ? held : 0;
  const int clamped = carry < 0 ? 0 : (carry > safe_held ? safe_held : carry);
  return {safe_held - clamped, safe_held};
}

constexpr bool is_valid_pin(PinSpan pin, int len) noexcept {
  return len > 0 ? (pin.begin >= 0 && pin.begin <= pin.end && pin.end < len) : (pin == PinSpan{});
}

inline float pinned_video_timestep(float prefix_noise_aug, float sigma_v, float default_pin) noexcept {
  if (std::isfinite(sigma_v)) {
    const float safe_sigma = std::max(sigma_v, 1e-6f);
    const float t_v = 1.f - safe_sigma;
    if (std::isfinite(prefix_noise_aug) && prefix_noise_aug > 0.f) {
      const float sigma_pin = std::min(prefix_noise_aug, safe_sigma);
      return std::max(t_v, std::min(default_pin, 1.f - sigma_pin));
    }
    return std::max(t_v, default_pin);
  }
  return default_pin;
}

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last);

int slice_begin(int total_t, int span_t, double origin, bool is_last) noexcept;

Plan plan_fixed(const Quantum& quantum, int total_video_t, int total_audio_t, int total_ref_audio_t, int win_t,
                int window_overlap, bool auto_windowed = false, bool dropped_step_cache = false,
                std::size_t est_single_pass_bytes = 0);

// Balanced multi-window plan: uses the minimal window count that covers total_video_t for the given
// win_t / overlap and distributes all starts evenly between 0 and total_video_t - win_t. Unlike
// plan_fixed (fixed stride + a forced final window pinned to the tail, which can overlap its
// neighbour almost completely when the sequence is short), every window here carries roughly the
// same amount of unique temporal context.
Plan plan_spread(const Quantum& quantum, int total_video_t, int total_audio_t, int total_ref_audio_t, int win_t,
                 int window_overlap, bool auto_windowed = false, bool dropped_step_cache = false,
                 std::size_t est_single_pass_bytes = 0);

template <class FitFn = NoFit, class BareFitFn = NoFit>
Plan plan(const Quantum& quantum, int total_video_t, int total_audio_t, int total_ref_audio_t, int window_frames,
          int window_overlap, const FitFn& fit_fn = {}, const BareFitFn& bare_fit_fn = {}) {
  quantum.validate();
  if (total_video_t <= 0) throw std::runtime_error("window: total_video_t must be positive");
  if (total_audio_t < 0 || total_ref_audio_t < 0)
    throw std::runtime_error("window: total audio lengths must be non-negative");
  if (window_frames < 0 || window_overlap < 0)
    throw std::runtime_error("window: window_frames and window_overlap must be non-negative");
  if (window_frames > 0 && window_overlap >= window_frames)
    throw std::runtime_error("window: window_overlap must be smaller than window_frames");

  auto is_callable = [](const auto& fn) constexpr noexcept -> bool {
    using T = std::decay_t<decltype(fn)>;
    if constexpr (std::is_same_v<T, NoFit> || std::is_same_v<T, std::nullptr_t>) {
      return false;
    } else if constexpr (std::is_pointer_v<T>) {
      return fn != nullptr;
    } else if constexpr (requires(const T& f) { f.operator bool(); }) {
      return static_cast<bool>(fn);
    } else {
      return true;
    }
  };
  auto invoke = [](const auto& fn, int win_t) -> Fit {
    using T = std::decay_t<decltype(fn)>;
    if constexpr (std::is_same_v<T, NoFit> || std::is_same_v<T, std::nullptr_t>) {
      (void)win_t;
      return {};
    } else {
      return fn(win_t);
    }
  };

  if (total_video_t < quantum.min_window_tokens ||
      (total_video_t - quantum.base_tokens) % quantum.stride_tokens != 0)
    return plan_fixed(quantum, total_video_t, total_audio_t, total_ref_audio_t, total_video_t, 0);

  if (window_frames > 0) {
    const int win_t = quantum.snap_window_tokens(window_frames);
    return plan_fixed(quantum, total_video_t, total_audio_t, total_ref_audio_t, win_t, window_overlap);
  }
  if (!is_callable(fit_fn))
    return plan_fixed(quantum, total_video_t, total_audio_t, total_ref_audio_t, total_video_t, 0);

  const Fit single_fit = invoke(fit_fn, total_video_t);
  std::size_t est_bytes = single_fit.peak_bytes;
  if (single_fit.fits)
    return plan_fixed(quantum, total_video_t, total_audio_t, total_ref_audio_t, total_video_t, 0, false, false,
                      est_bytes);

  const bool has_bare = is_callable(bare_fit_fn);
  if (has_bare) {
    const Fit bare_fit = invoke(bare_fit_fn, total_video_t);
    est_bytes = bare_fit.peak_bytes;
    if (bare_fit.fits)
      return plan_fixed(quantum, total_video_t, total_audio_t, total_ref_audio_t, total_video_t, 0, false, true,
                        est_bytes);
  }

  int win_t = quantum.min_window_tokens;
  if (!quantum.auto_candidates.empty()) {
    for (const int candidate : quantum.auto_candidates) {
      if (candidate >= total_video_t || candidate < quantum.min_window_tokens) continue;
      const Fit candidate_fit = has_bare ? invoke(bare_fit_fn, candidate) : invoke(fit_fn, candidate);
      if (candidate_fit.fits) {
        win_t = candidate;
        break;
      }
    }
  } else if (total_video_t > quantum.min_window_tokens) {
    const std::int64_t k_lo =
        static_cast<std::int64_t>(quantum.min_window_tokens - quantum.base_tokens) / quantum.stride_tokens;
    const std::int64_t k_hi =
        static_cast<std::int64_t>(total_video_t - 1 - quantum.base_tokens) / quantum.stride_tokens;
    std::int64_t lo = k_lo;
    std::int64_t hi = k_hi;
    while (lo <= hi) {
      const std::int64_t mid = lo + (hi - lo) / 2;
      const int candidate = static_cast<int>(quantum.base_tokens + mid * quantum.stride_tokens);
      const Fit candidate_fit = has_bare ? invoke(bare_fit_fn, candidate) : invoke(fit_fn, candidate);
      if (candidate_fit.fits) {
        win_t = candidate;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
  }
  return plan_fixed(quantum, total_video_t, total_audio_t, total_ref_audio_t, win_t, window_overlap, true, false,
                    est_bytes);
}

std::vector<Pins> plan_pins(const Plan& plan, const Quantum& quantum, const Schedule& schedule);

PromptBeats split_prompt(std::string_view prompt, const Plan& plan, bool allow_single_pipe = true);

void validate_pin_ranges(std::span<const Span> windows, std::span<const PinSpan> video_pins = {},
                         std::span<const PinSpan> audio_pins = {});

void validate_spans(std::span<const Span> windows, int total_video_t, int total_audio_t,
                    std::span<const PinSpan> video_pins = {}, std::span<const PinSpan> audio_pins = {});

void copy_span(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count, int channels,
               int spatial_hw, LatentLayout layout = LatentLayout::c_t_hw);

void accum_span(const float* win, int win_t, int begin_t, std::span<const float> weights, float* acc, int total_t,
                int channels, int spatial_hw, LatentLayout layout = LatentLayout::c_t_hw);

void normalize_accum(float* acc, int total_t, std::span<const float> weight_sum, int channels, int spatial_hw,
                     LatentLayout layout = LatentLayout::c_t_hw);

double overlap_rel_l1(const float* a, int a_beg, int a_len, const float* b, int b_beg, int b_len, int channels,
                      int spatial_hw, LatentLayout layout = LatentLayout::c_t_hw);

}  // namespace tela::window

#include "models/common/window.h"

#include "core/checked.h"
#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::window {
namespace {

int parse_carry_frames_token(std::string_view key, std::string_view value, std::string_view part, int min_carry_frames,
                             bool allow_full) {
  const std::string low = parse::ascii_lower(part);
  if (low == "auto" || (allow_full && low == "full")) return 0;
  const int carry = parse::number<int>(key, value, part);
  if (carry < min_carry_frames)
    parse::fail(key, value, "carry_frames must be >= " + std::to_string(min_carry_frames));
  return carry;
}

int snap_tokens_impl(const Quantum& q, int frames, std::int64_t min_j) {
  const std::int64_t half = static_cast<std::int64_t>(q.stride_frames - 1) / 2;
  const std::int64_t numer = static_cast<std::int64_t>(frames) - q.base_frames + half;
  const std::int64_t raw_j = numer >= 0 ? (numer / q.stride_frames) : -1;
  const std::int64_t j = std::max(min_j, raw_j);
  const std::int64_t tokens = static_cast<std::int64_t>(q.base_tokens) + j * q.stride_tokens;
  if (tokens > std::numeric_limits<int>::max()) throw std::overflow_error("window: snapped token count overflow");
  return static_cast<int>(tokens);
}

Span build_span(const Quantum& q, int start_t, int win_t, int win_audio, int win_ref_audio, int total_audio_t,
                int total_ref_audio_t, bool is_first, bool is_last) {
  const double a_origin = q.audio_origin(start_t);
  const double r_origin = q.rope_origin(start_t);
  return Span{
      .video_begin = start_t,
      .video_len = win_t,
      .audio_begin = slice_begin(total_audio_t, win_audio, a_origin, is_last),
      .audio_len = win_audio,
      .ref_audio_begin = slice_begin(total_ref_audio_t, win_ref_audio, a_origin, is_last),
      .ref_audio_len = win_ref_audio,
      .rope_origin = r_origin,
      .audio_origin = a_origin,
      .video_weights = pyramid_weights(win_t, is_first, is_last),
      .audio_weights = pyramid_weights(win_audio, is_first, is_last),
  };
}

}  // namespace

void Quantum::validate() const {
  if (base_tokens < 1 || stride_tokens < 1)
    throw std::runtime_error("window: Quantum base_tokens and stride_tokens must be >= 1");
  if (base_frames < 1 || stride_frames < 1)
    throw std::runtime_error("window: Quantum base_frames and stride_frames must be >= 1");
  if (tail_frames < 0) throw std::runtime_error("window: Quantum tail_frames must be >= 0");
  if (min_window_tokens < base_tokens || (min_window_tokens - base_tokens) % stride_tokens != 0)
    throw std::runtime_error("window: Quantum min_window_tokens must align with base_tokens + k * stride_tokens");
  if (static_cast<std::int64_t>(min_window_tokens) < std::int64_t{2} * stride_tokens)
    throw std::runtime_error("window: Quantum min_window_tokens must be at least 2 * stride_tokens");
  if (!(std::isfinite(audio_ticks_per_frame) && audio_ticks_per_frame >= 0.0))
    throw std::runtime_error("window: Quantum audio_ticks_per_frame must be finite and >= 0");
  if (!(std::isfinite(rope_origin_per_frame) && rope_origin_per_frame >= 0.0))
    throw std::runtime_error("window: Quantum rope_origin_per_frame must be finite and >= 0");
  for (const int candidate : auto_candidates) {
    if (candidate < base_tokens || (candidate - base_tokens) % stride_tokens != 0)
      throw std::runtime_error("window: Quantum auto_candidates must align with base_tokens + k * stride_tokens");
  }
}

int Quantum::snap_window_tokens(int frames) const {
  validate();
  const std::int64_t min_j = static_cast<std::int64_t>(min_window_tokens - base_tokens) / stride_tokens;
  return snap_tokens_impl(*this, frames, min_j);
}

int Quantum::snap_carry_tokens(int frames) const {
  validate();
  return snap_tokens_impl(*this, frames, 0);
}

int Quantum::pixel_frames(int latent_t) const {
  validate();
  if (latent_t <= 0) return 0;
  if (latent_t <= base_tokens) return base_frames;
  const std::int64_t steps = static_cast<std::int64_t>(latent_t - base_tokens) / stride_tokens;
  const std::int64_t px = steps * stride_frames + base_frames;
  if (px > std::numeric_limits<int>::max()) throw std::overflow_error("window: pixel_frames overflow");
  return static_cast<int>(px);
}

int Quantum::audio_ticks(int latent_t) const {
  validate();
  if (latent_t <= 0 || audio_ticks_per_frame <= 0.0) return 0;
  const double px = static_cast<double>(pixel_frames(latent_t)) + static_cast<double>(tail_frames);
  const double raw = px * audio_ticks_per_frame;
  const double rounded = ceil_audio_ticks ? std::ceil(raw) : std::nearbyint(raw);
  if (!(std::isfinite(rounded) && rounded >= 0.0 && rounded <= static_cast<double>(std::numeric_limits<int>::max())))
    throw std::overflow_error("window: audio_ticks overflow");
  return static_cast<int>(rounded);
}

double Quantum::audio_origin(int start_t) const {
  validate();
  if (start_t < 0) throw std::runtime_error("window: start_t must be non-negative");
  const std::int64_t frames = (static_cast<std::int64_t>(start_t) / stride_tokens) * stride_frames;
  return static_cast<double>(frames) * audio_ticks_per_frame;
}

double Quantum::rope_origin(int start_t) const {
  validate();
  if (start_t < 0) throw std::runtime_error("window: start_t must be non-negative");
  const std::int64_t frames = (static_cast<std::int64_t>(start_t) / stride_tokens) * stride_frames;
  return static_cast<double>(frames) * rope_origin_per_frame;
}

int Quantum::plan_stride(int win_t, int overlap_frames) const {
  validate();
  if (win_t <= stride_tokens) throw std::runtime_error("window: win_t must exceed stride_tokens");
  if (overlap_frames < 0) throw std::runtime_error("window: overlap_frames must be non-negative");
  const int max_stride = ((win_t - stride_tokens) / stride_tokens) * stride_tokens;
  if (max_stride < stride_tokens) throw std::runtime_error("window: win_t has no phase-aligned stride");
  if (overlap_frames > 0) {
    const double want_f =
        static_cast<double>(overlap_frames) * static_cast<double>(stride_tokens) / static_cast<double>(stride_frames);
    const double lo_ov = static_cast<double>(stride_tokens);
    const double hi_ov = static_cast<double>(win_t - stride_tokens);
    const std::int64_t want_o = static_cast<std::int64_t>(std::nearbyint(std::clamp(want_f, lo_ov, hi_ov)));
    const std::int64_t raw_stride =
        ((static_cast<std::int64_t>(win_t) - want_o + stride_tokens / 2) / stride_tokens) * stride_tokens;
    return static_cast<int>(
        std::clamp(raw_stride, static_cast<std::int64_t>(stride_tokens), static_cast<std::int64_t>(max_stride)));
  }
  if (default_stride != nullptr) {
    const int stride = default_stride(win_t);
    if (stride < stride_tokens || stride > max_stride || (stride % stride_tokens) != 0)
      throw std::runtime_error("window: default_stride returned out-of-range or unaligned stride");
    return stride;
  }
  const std::int64_t hi_ov = static_cast<std::int64_t>(win_t) - stride_tokens;
  const std::int64_t target_ov = std::max(std::int64_t{4} * stride_tokens, static_cast<std::int64_t>(win_t) / 4);
  const std::int64_t raw_ov = std::clamp(target_ov, static_cast<std::int64_t>(stride_tokens), hi_ov);
  const std::int64_t raw_stride =
      ((static_cast<std::int64_t>(win_t) - raw_ov + stride_tokens / 2) / stride_tokens) * stride_tokens;
  return static_cast<int>(
      std::clamp(raw_stride, static_cast<std::int64_t>(stride_tokens), static_cast<std::int64_t>(max_stride)));
}

Blend parse_blend(std::string_view key, std::string_view value, int min_carry_frames) {
  if (min_carry_frames < 1) throw std::runtime_error("window: min_carry_frames must be >= 1");
  if (value.empty())
    parse::fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  const std::vector<std::string_view> parts = parse::split(value, ':');
  const std::string mode = parse::ascii_lower(parts[0]);
  Blend blend{};
  if (mode == "auto" || mode == "average") {
    if (parts.size() > 1) parse::fail(key, value, mode + " takes no parameters");
    blend.mode = mode == "auto" ? BlendMode::auto_ : BlendMode::average;
  } else if (mode == "pin") {
    if (parts.size() > 2) parse::fail(key, value, "wanted pin[:carry_frames]");
    blend.mode = BlendMode::pin;
    if (parts.size() == 2 && !parts[1].empty())
      blend.carry_frames = parse_carry_frames_token(key, value, parts[1], min_carry_frames, true);
  } else if (mode == "warmup") {
    if (parts.size() > 3) parse::fail(key, value, "wanted warmup[:steps[:carry_frames]]");
    blend.mode = BlendMode::warmup;
    if (parts.size() >= 2 && !parts[1].empty() && parse::ascii_lower(parts[1]) != "auto") {
      const int steps = parse::number<int>(key, value, parts[1]);
      if (steps == 0) parse::fail(key, value, "use --window-blend average for 0 sequential steps");
      if (steps < 0) parse::fail(key, value, "steps must be >= 1");
      blend.seq_steps = steps;
    }
    if (parts.size() == 3 && !parts[2].empty())
      blend.carry_frames = parse_carry_frames_token(key, value, parts[2], min_carry_frames, false);
  } else {
    parse::fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  }
  return blend;
}

std::string format_blend(const Blend& blend) {
  switch (blend.mode) {
    case BlendMode::auto_: return "auto";
    case BlendMode::average: return "average";
    case BlendMode::pin: return blend.carry_frames > 0 ? std::format("pin:{}", blend.carry_frames) : "pin";
    case BlendMode::warmup:
      if (blend.seq_steps > 0 && blend.carry_frames > 0)
        return std::format("warmup:{}:{}", blend.seq_steps, blend.carry_frames);
      if (blend.seq_steps > 0) return std::format("warmup:{}", blend.seq_steps);
      if (blend.carry_frames > 0) return std::format("warmup:auto:{}", blend.carry_frames);
      return "warmup";
  }
  return "auto";
}

bool parse_rope_global(std::string_view key, std::string_view value) {
  const std::string mode = parse::ascii_lower(value);
  if (mode == "local") return false;
  if (mode == "global") return true;
  parse::fail(key, value, "wanted local or global");
}

float parse_prefix_noise_aug(std::string_view key, std::string_view value) {
  const float aug = parse::number<float>(key, value, value);
  if (!(std::isfinite(aug) && aug >= 0.f && aug <= 0.5f))
    parse::fail(key, value, "must be a finite number in [0, 0.5]");
  return aug;
}

std::uint64_t parse_scope_mask(std::string_view key, std::string_view full_raw, std::string_view suffix) {
  if (suffix.size() < 2u || (suffix[0] != 'w' && suffix[0] != 'W')) {
    parse::fail(key, full_raw, "expected :w<n>, :w<a>-<b>, or :w<a>,<b>");
  }
  std::uint64_t mask = 0;
  for (std::string_view rest = suffix.substr(1);;) {
    const std::size_t comma = rest.find(',');
    const std::string_view item = rest.substr(0, comma);
    const std::size_t dash = item.find('-');
    int lo = -1;
    int hi = -1;
    if (dash == std::string_view::npos) {
      lo = hi = parse::number<int>(key, full_raw, item);
    } else {
      if (item.find('-', dash + 1u) != std::string_view::npos) {
        parse::fail(key, full_raw, "invalid window range");
      }
      lo = parse::number<int>(key, full_raw, item.substr(0, dash));
      hi = parse::number<int>(key, full_raw, item.substr(dash + 1u));
    }
    if (lo < 0 || hi < lo || hi >= 64) {
      parse::fail(key, full_raw, "window indices must satisfy 0 <= start <= end <= 63");
    }
    for (int i = lo; i <= hi; ++i) mask |= (std::uint64_t{1} << static_cast<unsigned>(i));
    if (comma == std::string_view::npos) return mask;
    rest.remove_prefix(comma + 1u);
  }
}

Schedule resolve_schedule(const Blend& blend, const Quantum& quantum, int steps, bool has_guide) {
  quantum.validate();
  const int safe_steps = std::max(0, steps);
  switch (blend.mode) {
    case BlendMode::average: return {0, 0};
    case BlendMode::pin: return {safe_steps, blend.carry_frames > 0 ? quantum.snap_carry_tokens(blend.carry_frames) : 0};
    case BlendMode::warmup: {
      const int auto_k = safe_steps <= 1 ? safe_steps : (safe_steps - std::max(1, safe_steps / 3));
      const int k = blend.seq_steps > 0 ? std::min(blend.seq_steps, safe_steps) : auto_k;
      const int carry_f = blend.carry_frames > 0 ? blend.carry_frames : quantum.base_frames;
      return {k, quantum.snap_carry_tokens(carry_f)};
    }
    case BlendMode::auto_: return has_guide ? Schedule{0, 0} : Schedule{safe_steps, 0};
  }
  return {0, 0};
}

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last) {
  std::vector<float> weights(static_cast<std::size_t>(std::max(0, len)), 1.f);
  if (len <= 1) return weights;
  const float mid = 0.5f * static_cast<float>(len + 1);
  for (int j = 0; j < len; ++j) {
    const float left = is_first ? mid : static_cast<float>(j + 1);
    const float right = is_last ? mid : static_cast<float>(len - j);
    weights[static_cast<std::size_t>(j)] = std::min({left, right, mid}) / mid;
  }
  return weights;
}

int slice_begin(int total_t, int span_t, double origin, bool is_last) noexcept {
  if (span_t <= 0) return 0;
  const int max_begin = total_t > span_t ? total_t - span_t : 0;
  if (is_last) return max_begin;
  if (std::isfinite(origin) && origin > 0.0) {
    const double clamped = std::min(origin, static_cast<double>(max_begin));
    return std::clamp(static_cast<int>(std::nearbyint(clamped)), 0, max_begin);
  }
  return 0;
}

Plan plan_fixed(const Quantum& quantum, int total_video_t, int total_audio_t, int total_ref_audio_t, int win_t,
                int window_overlap, bool auto_windowed, bool dropped_step_cache, std::size_t est_single_pass_bytes) {
  quantum.validate();
  if (total_video_t <= 0) throw std::runtime_error("window: total_video_t must be positive");
  if (total_audio_t < 0 || total_ref_audio_t < 0)
    throw std::runtime_error("window: total audio lengths must be non-negative");
  if (win_t <= 0) throw std::runtime_error("window: win_t must be positive");
  if (window_overlap < 0) throw std::runtime_error("window: window_overlap must be non-negative");

  if (total_video_t <= win_t) {
    Span single = build_span(quantum, 0, total_video_t, total_audio_t, total_ref_audio_t, total_audio_t,
                             total_ref_audio_t, true, true);
    return Plan{
        .window_t = total_video_t,
        .stride_t = total_video_t,
        .overlap_t = 0,
        .auto_windowed = false,
        .dropped_step_cache = dropped_step_cache,
        .est_single_pass_bytes = est_single_pass_bytes,
        .windows = {std::move(single)},
    };
  }

  const int stride_t = quantum.plan_stride(win_t, window_overlap);
  std::vector<int> starts;
  const std::int64_t last_start = static_cast<std::int64_t>(total_video_t) - win_t;
  for (std::int64_t start = 0; start < last_start; start += stride_t) starts.push_back(static_cast<int>(start));
  if (starts.empty() || starts.back() != static_cast<int>(last_start)) starts.push_back(static_cast<int>(last_start));

  const int win_audio_ticks = quantum.audio_ticks(win_t);
  const int win_audio = total_audio_t > 0 ? std::min(total_audio_t, win_audio_ticks) : 0;
  const int win_ref_audio = total_ref_audio_t > 0 ? std::min(total_ref_audio_t, win_audio_ticks) : 0;

  Plan out{
      .window_t = win_t,
      .stride_t = stride_t,
      .overlap_t = win_t - stride_t,
      .auto_windowed = auto_windowed,
      .dropped_step_cache = dropped_step_cache,
      .est_single_pass_bytes = est_single_pass_bytes,
      .windows = {},
  };
  out.windows.reserve(starts.size());
  for (std::size_t i = 0; i < starts.size(); ++i) {
    out.windows.push_back(build_span(quantum, starts[i], win_t, win_audio, win_ref_audio, total_audio_t,
                                     total_ref_audio_t, i == 0, i + 1 == starts.size()));
  }
  return out;
}

Plan plan_spread(const Quantum& quantum, int total_video_t, int total_audio_t, int total_ref_audio_t, int win_t,
                 int window_overlap, bool auto_windowed, bool dropped_step_cache, std::size_t est_single_pass_bytes) {
  quantum.validate();
  if (total_video_t <= 0) throw std::runtime_error("window: total_video_t must be positive");
  if (total_audio_t < 0 || total_ref_audio_t < 0)
    throw std::runtime_error("window: total audio lengths must be non-negative");
  if (win_t <= 0) throw std::runtime_error("window: win_t must be positive");
  if (window_overlap < 0) throw std::runtime_error("window: window_overlap must be non-negative");

  if (total_video_t <= win_t) {
    Span single = build_span(quantum, 0, total_video_t, total_audio_t, total_ref_audio_t, total_audio_t,
                             total_ref_audio_t, true, true);
    return Plan{
        .window_t = total_video_t,
        .stride_t = total_video_t,
        .overlap_t = 0,
        .auto_windowed = false,
        .dropped_step_cache = dropped_step_cache,
        .est_single_pass_bytes = est_single_pass_bytes,
        .windows = {std::move(single)},
    };
  }

  if (win_t <= quantum.stride_tokens) throw std::runtime_error("window: win_t must exceed stride_tokens");
  // Minimal tolerance for blending at the seams: one stride token, or the explicit --window-overlap
  // converted to tokens when provided. Using this as the floor (instead of the greedy default
  // overlap) lets plan_spread reach the minimum possible window count.
  int ov_min = quantum.stride_tokens;
  if (window_overlap > 0) {
    const double want_f =
        static_cast<double>(window_overlap) * static_cast<double>(quantum.stride_tokens) /
        static_cast<double>(quantum.stride_frames);
    const std::int64_t want_o =
        static_cast<std::int64_t>(std::nearbyint(std::clamp(want_f, static_cast<double>(quantum.stride_tokens),
                                                            static_cast<double>(win_t - quantum.stride_tokens))));
    ov_min = std::max(quantum.stride_tokens, static_cast<int>(want_o));
  }
  const int stride_max = std::max(quantum.stride_tokens, win_t - ov_min);
  const std::int64_t span = static_cast<std::int64_t>(total_video_t) - win_t;
  // Minimal number of gaps between windows so that (gaps * stride_max) covers the span.
  std::int64_t gaps = (span + stride_max - 1) / stride_max;
  if (gaps < 1) gaps = 1;
  if (gaps > std::numeric_limits<int>::max() - 1) throw std::overflow_error("window: window count overflow");

  std::vector<int> starts;
  starts.reserve(static_cast<std::size_t>(gaps + 1));
  for (std::int64_t i = 0; i <= gaps; ++i) {
    // Evenly spread starts, rounded to the nearest token; endpoints stay exact (0 and total - win_t).
    const std::int64_t s = (i * span + gaps / 2) / gaps;
    starts.push_back(static_cast<int>(s));
  }
  starts.front() = 0;
  starts.back() = static_cast<int>(span);
  for (std::size_t i = 1; i < starts.size(); ++i) {
    if (starts[i] <= starts[i - 1]) {
      // Span is shorter than the gap count; fall back to a consecutive packing.
      starts[i] = std::min(static_cast<int>(span), starts[i - 1] + 1);
    }
  }
  // Trim any accidental duplicates at the tail (cannot happen when span >= gaps, kept for safety).
  starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
  if (starts.size() >= 2) {
    const int max_gap = starts.back() - starts[starts.size() - 2];
    if (max_gap > stride_max) {
      // Rounding pushed one gap above stride_max: pull the trailing starts back by the excess.
      const int shift = max_gap - stride_max;
      for (std::size_t i = 1; i + 1 < starts.size(); ++i) starts[i] -= std::min(shift, starts[i] - starts[i - 1]);
    }
  }

  const int win_audio_ticks = quantum.audio_ticks(win_t);
  const int win_audio = total_audio_t > 0 ? std::min(total_audio_t, win_audio_ticks) : 0;
  const int win_ref_audio = total_ref_audio_t > 0 ? std::min(total_ref_audio_t, win_audio_ticks) : 0;
  const int step_t = starts.size() > 1 ? starts[1] - starts[0] : win_t;

  Plan out{
      .window_t = win_t,
      .stride_t = step_t,
      .overlap_t = win_t - step_t,
      .auto_windowed = auto_windowed,
      .dropped_step_cache = dropped_step_cache,
      .est_single_pass_bytes = est_single_pass_bytes,
      .windows = {},
  };
  out.windows.reserve(starts.size());
  for (std::size_t i = 0; i < starts.size(); ++i) {
    out.windows.push_back(build_span(quantum, starts[i], win_t, win_audio, win_ref_audio, total_audio_t,
                                     total_ref_audio_t, i == 0, i + 1 == starts.size()));
  }
  return out;
}

std::vector<Pins> plan_pins(const Plan& plan, const Quantum& quantum, const Schedule& schedule) {
  quantum.validate();
  std::vector<Pins> pins(plan.windows.size());
  int owned_v = 0;
  int owned_a = 0;
  for (std::size_t wi = 0; wi < plan.windows.size(); ++wi) {
    const Span& span = plan.windows[wi];
    if (schedule.seq_steps > 0 && wi > 0) {
      const int held_v = std::clamp(owned_v - span.video_begin, 0, std::max(0, span.video_len - 1));
      pins[wi].video = carry_span(held_v, schedule.carry_tokens > 0 ? schedule.carry_tokens : held_v);
      if (span.audio_len > 0) {
        const int held_a = std::clamp(owned_a - span.audio_begin, 0, std::max(0, span.audio_len - 1));
        const int carry_a = schedule.carry_tokens > 0 ? quantum.audio_ticks(pins[wi].video.len()) : held_a;
        pins[wi].audio = carry_span(held_a, carry_a);
      }
    }
    owned_v = std::max(owned_v, span.video_begin + span.video_len);
    owned_a = std::max(owned_a, span.audio_begin + span.audio_len);
  }
  return pins;
}

PromptBeats split_prompt(std::string_view prompt, const Plan& plan, bool allow_single_pipe) {
  const std::size_t win_count = plan.windows.size();
  if (win_count <= 1 || prompt.empty()) return {};

  auto is_ws = [](char ch) noexcept { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; };
  auto next_sep = [&](std::size_t from, bool single_pipe) -> std::pair<std::size_t, std::size_t> {
    if (single_pipe) {
      const std::size_t pos = prompt.find(" | ", from);
      return pos == std::string_view::npos ? std::pair{pos, std::size_t{0}} : std::pair{pos, std::size_t{3}};
    }
    for (std::size_t i = std::max(from, std::size_t{1}); i + 2 < prompt.size(); ++i)
      if (prompt[i] == '|' && prompt[i + 1] == '|' && is_ws(prompt[i - 1]) && is_ws(prompt[i + 2]))
        return {i, std::size_t{2}};
    return {std::string_view::npos, std::size_t{0}};
  };

  bool single_pipe = false;
  if (next_sep(0, false).first == std::string_view::npos) {
    if (!allow_single_pipe || prompt.find('\n') != std::string_view::npos ||
        prompt.find('\r') != std::string_view::npos || next_sep(0, true).first == std::string_view::npos)
      return {};
    single_pipe = true;
  }

  std::vector<std::string> parts;
  for (std::size_t pos = 0; pos <= prompt.size();) {
    const auto [at, len] = next_sep(pos, single_pipe);
    const std::string_view seg =
        parse::trim(at == std::string_view::npos ? prompt.substr(pos) : prompt.substr(pos, at - pos));
    if (!seg.empty()) parts.push_back(std::string(seg));
    if (at == std::string_view::npos) break;
    pos = at + len;
  }

  PromptBeats out{{}, static_cast<int>(parts.size()), true};
  if (parts.size() < 2) return out;
  out.texts.resize(win_count);
  for (std::size_t wi = 0; wi < win_count; ++wi) out.texts[wi] = parts[std::min(wi, parts.size() - 1)];
  return out;
}

void validate_pin_ranges(std::span<const Span> windows, std::span<const PinSpan> video_pins,
                         std::span<const PinSpan> audio_pins) {
  if (windows.empty()) throw std::runtime_error("window: spans must not be empty");
  if (!video_pins.empty() && video_pins.size() != windows.size())
    throw std::runtime_error("window: video_pins size must match windows size");
  if (!audio_pins.empty() && audio_pins.size() != windows.size())
    throw std::runtime_error("window: audio_pins size must match windows size");
  if (!video_pins.empty() && video_pins[0] != PinSpan{})
    throw std::runtime_error("window: windows[0] must not have video carry pins");
  if (!audio_pins.empty() && audio_pins[0] != PinSpan{})
    throw std::runtime_error("window: windows[0] must not have audio carry pins");
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    if (!video_pins.empty() && !is_valid_pin(video_pins[wi], windows[wi].video_len))
      throw std::runtime_error("window: invalid video carry pin range");
    if (!audio_pins.empty() && !is_valid_pin(audio_pins[wi], windows[wi].audio_len))
      throw std::runtime_error("window: invalid audio carry pin range");
  }
}

void validate_spans(std::span<const Span> windows, int total_video_t, int total_audio_t,
                    std::span<const PinSpan> video_pins, std::span<const PinSpan> audio_pins) {
  if (windows.empty()) throw std::runtime_error("window: spans must not be empty");
  if (total_video_t <= 0) throw std::runtime_error("window: total_video_t must be positive");
  if (total_audio_t < 0) throw std::runtime_error("window: total_audio_t must be non-negative");
  validate_pin_ranges(windows, video_pins, audio_pins);

  const int win_v = windows[0].video_len;
  const int win_a = windows[0].audio_len;
  if (win_v <= 0) throw std::runtime_error("window: video_len must be positive");
  if (win_a < 0) throw std::runtime_error("window: audio_len must be non-negative");
  if (windows[0].video_begin != 0) throw std::runtime_error("window: first video span must begin at 0");
  if (total_audio_t > 0 && win_a > 0 && windows[0].audio_begin != 0)
    throw std::runtime_error("window: first audio span must begin at 0");

  auto prev_valid_begin = [](int prev_begin, int prev_len, PinSpan prev_pin, int prev_owned) noexcept {
    const int commit = std::clamp(prev_owned - prev_begin, 0, prev_len);
    return !prev_pin.empty() ? (prev_begin + prev_pin.begin) : (prev_begin + commit);
  };

  int covered_v = 0;
  int covered_a = 0;
  int prev_owned_v = 0;
  int prev_owned_a = 0;
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    const Span& span = windows[wi];
    if (span.video_len != win_v || span.audio_len != win_a)
      throw std::runtime_error("window: all spans must have identical video/audio dimensions");
    if (static_cast<int>(span.video_weights.size()) != win_v || static_cast<int>(span.audio_weights.size()) != win_a)
      throw std::runtime_error("window: span weight length mismatch");
    for (const float weight : span.video_weights)
      if (!(std::isfinite(weight) && weight >= 0.f))
        throw std::runtime_error("window: video weights must be finite and non-negative");
    for (const float weight : span.audio_weights)
      if (!(std::isfinite(weight) && weight >= 0.f))
        throw std::runtime_error("window: audio weights must be finite and non-negative");
    if (span.video_begin < 0 || span.video_begin > total_video_t - span.video_len)
      throw std::runtime_error("window: video span out of bounds");
    if (span.audio_begin < 0 || span.audio_begin > total_audio_t - span.audio_len)
      throw std::runtime_error("window: audio span out of bounds");
    if (wi > 0 && span.video_begin > covered_v)
      throw std::runtime_error("window: temporal coverage gap in video spans");
    if (wi > 0 && win_a > 0 && span.audio_begin > covered_a)
      throw std::runtime_error("window: temporal coverage gap in audio spans");

    if (wi > 0) {
      const Span& prev = windows[wi - 1];
      if (!video_pins.empty() && !video_pins[wi].empty()) {
        const int pv_beg = prev_valid_begin(prev.video_begin, prev.video_len, video_pins[wi - 1], prev_owned_v);
        if (span.video_begin + video_pins[wi].begin < pv_beg ||
            span.video_begin + video_pins[wi].end > prev.video_begin + prev.video_len)
          throw std::runtime_error("window: video carry pin exceeds previous window valid span");
      }
      if (!audio_pins.empty() && span.audio_len > 0 && !audio_pins[wi].empty()) {
        const int pa_beg = prev_valid_begin(prev.audio_begin, prev.audio_len, audio_pins[wi - 1], prev_owned_a);
        if (span.audio_begin + audio_pins[wi].begin < pa_beg ||
            span.audio_begin + audio_pins[wi].end > prev.audio_begin + prev.audio_len)
          throw std::runtime_error("window: audio carry pin exceeds previous window valid span");
      }
      prev_owned_v = std::max(prev_owned_v, prev.video_begin + prev.video_len);
      prev_owned_a = std::max(prev_owned_a, prev.audio_begin + prev.audio_len);
    }

    covered_v = std::max(covered_v, span.video_begin + span.video_len);
    covered_a = std::max(covered_a, span.audio_begin + span.audio_len);
  }
  if (covered_v < total_video_t) throw std::runtime_error("window: video spans do not cover total_video_t");
  if (total_audio_t > 0 && win_a > 0 && covered_a < total_audio_t)
    throw std::runtime_error("window: audio spans do not cover total_audio_t");
}

void copy_span(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count, int channels,
               int spatial_hw, LatentLayout layout) {
  if (count < 0) throw std::runtime_error("window: copy_span count must be non-negative");
  if (channels <= 0 || spatial_hw <= 0) throw std::runtime_error("window: copy_span dims must be positive");
  if (src_t < 0 || dst_t < 0) throw std::runtime_error("window: copy_span time lengths must be non-negative");
  if (src_off < 0 || dst_off < 0 || src_off > src_t - count || dst_off > dst_t - count)
    throw std::runtime_error("window: copy_span offset out of bounds");
  if (count == 0) return;
  if (src == nullptr || dst == nullptr) throw std::runtime_error("window: copy_span requires non-null buffers");

  const std::size_t ch = static_cast<std::size_t>(channels);
  const std::size_t hw = static_cast<std::size_t>(spatial_hw);
  const std::size_t n = static_cast<std::size_t>(count);
  const std::size_t src_bytes =
      checked::mul(checked::mul(checked::mul(ch, static_cast<std::size_t>(src_t)), hw), sizeof(float));
  const std::size_t dst_bytes =
      checked::mul(checked::mul(checked::mul(ch, static_cast<std::size_t>(dst_t)), hw), sizeof(float));

  switch (layout) {
    case LatentLayout::c_t_hw: {
      if (tela::overlaps(src, src_bytes, dst, dst_bytes) && (src != dst || src_t != dst_t))
        throw std::runtime_error("window: copy_span c_t_hw overlapping buffers must share base pointer and time stride");
      const std::size_t bytes = checked::mul(checked::mul(n, hw), sizeof(float));
      for (std::size_t c = 0; c < ch; ++c) {
        const std::size_t src_idx = checked::mul(c * static_cast<std::size_t>(src_t) + static_cast<std::size_t>(src_off), hw);
        const std::size_t dst_idx = checked::mul(c * static_cast<std::size_t>(dst_t) + static_cast<std::size_t>(dst_off), hw);
        std::memmove(dst + dst_idx, src + src_idx, bytes);
      }
      return;
    }
    case LatentLayout::t_c: {
      const std::size_t row_elems = checked::mul(ch, hw);
      const std::size_t bytes = checked::mul(checked::mul(n, row_elems), sizeof(float));
      const std::size_t src_idx = checked::mul(static_cast<std::size_t>(src_off), row_elems);
      const std::size_t dst_idx = checked::mul(static_cast<std::size_t>(dst_off), row_elems);
      std::memmove(dst + dst_idx, src + src_idx, bytes);
      return;
    }
    default: throw std::invalid_argument("window: unknown LatentLayout");
  }
}

void accum_span(const float* win, int win_t, int begin_t, std::span<const float> weights, float* acc, int total_t,
                int channels, int spatial_hw, LatentLayout layout) {
  if (win_t < 0 || total_t < 0) throw std::runtime_error("window: accum_span lengths must be non-negative");
  if (channels <= 0 || spatial_hw <= 0) throw std::runtime_error("window: accum_span dims must be positive");
  if (begin_t < 0 || begin_t > total_t - win_t) throw std::runtime_error("window: accum_span out of bounds");
  if (static_cast<int>(weights.size()) < win_t)
    throw std::runtime_error("window: accum_span weights shorter than win_t");
  if (win_t == 0) return;
  if (win == nullptr || acc == nullptr) throw std::runtime_error("window: accum_span requires non-null buffers");
  for (int j = 0; j < win_t; ++j) {
    const float wt = weights[static_cast<std::size_t>(j)];
    if (!(std::isfinite(wt) && wt >= 0.f))
      throw std::runtime_error("window: accum_span weights must be finite and non-negative");
  }

  const std::size_t ch = static_cast<std::size_t>(channels);
  const std::size_t hw = static_cast<std::size_t>(spatial_hw);
  const std::size_t wt_u = static_cast<std::size_t>(win_t);
  const std::size_t tot_u = static_cast<std::size_t>(total_t);
  const std::size_t win_bytes = checked::mul(checked::mul(checked::mul(ch, wt_u), hw), sizeof(float));
  const std::size_t acc_bytes = checked::mul(checked::mul(checked::mul(ch, tot_u), hw), sizeof(float));
  if (tela::overlaps(win, win_bytes, acc, acc_bytes))
    throw std::runtime_error("window: accum_span win and acc buffers must not overlap");

  switch (layout) {
    case LatentLayout::c_t_hw: {
      for (std::size_t c = 0; c < ch; ++c) {
        const float* sc = win + c * wt_u * hw;
        float* dc = acc + c * tot_u * hw;
        for (int j = 0; j < win_t; ++j) {
          const float wt = weights[static_cast<std::size_t>(j)];
          const float* sf = sc + static_cast<std::size_t>(j) * hw;
          float* df = dc + static_cast<std::size_t>(begin_t + j) * hw;
          for (std::size_t i = 0; i < hw; ++i) df[i] += wt * sf[i];
        }
      }
      return;
    }
    case LatentLayout::t_c: {
      const std::size_t row_elems = checked::mul(ch, hw);
      for (int j = 0; j < win_t; ++j) {
        const float wt = weights[static_cast<std::size_t>(j)];
        const float* sr = win + static_cast<std::size_t>(j) * row_elems;
        float* dr = acc + static_cast<std::size_t>(begin_t + j) * row_elems;
        for (std::size_t i = 0; i < row_elems; ++i) dr[i] += wt * sr[i];
      }
      return;
    }
    default: throw std::invalid_argument("window: unknown LatentLayout");
  }
}

void normalize_accum(float* acc, int total_t, std::span<const float> weight_sum, int channels, int spatial_hw,
                     LatentLayout layout) {
  if (total_t < 0) throw std::runtime_error("window: normalize_accum total_t must be non-negative");
  if (channels <= 0 || spatial_hw <= 0) throw std::runtime_error("window: normalize_accum dims must be positive");
  if (static_cast<int>(weight_sum.size()) < total_t)
    throw std::runtime_error("window: normalize_accum weight_sum shorter than total_t");
  if (total_t == 0) return;
  if (acc == nullptr) throw std::runtime_error("window: normalize_accum requires non-null acc");
  for (int t = 0; t < total_t; ++t) {
    const float sum = weight_sum[static_cast<std::size_t>(t)];
    if (!(std::isfinite(sum) && sum > 0.f))
      throw std::runtime_error("window: normalize_accum requires strictly positive finite weight_sum");
  }

  const std::size_t ch = static_cast<std::size_t>(channels);
  const std::size_t hw = static_cast<std::size_t>(spatial_hw);
  const std::size_t tot_u = static_cast<std::size_t>(total_t);
  (void)checked::mul(checked::mul(ch, tot_u), hw);

  switch (layout) {
    case LatentLayout::c_t_hw: {
      for (std::size_t c = 0; c < ch; ++c) {
        float* ch_ptr = acc + c * tot_u * hw;
        for (int t = 0; t < total_t; ++t) {
          const float inv = 1.f / weight_sum[static_cast<std::size_t>(t)];
          float* row = ch_ptr + static_cast<std::size_t>(t) * hw;
          for (std::size_t i = 0; i < hw; ++i) row[i] *= inv;
        }
      }
      return;
    }
    case LatentLayout::t_c: {
      const std::size_t row_elems = checked::mul(ch, hw);
      for (int t = 0; t < total_t; ++t) {
        const float inv = 1.f / weight_sum[static_cast<std::size_t>(t)];
        float* row = acc + static_cast<std::size_t>(t) * row_elems;
        for (std::size_t i = 0; i < row_elems; ++i) row[i] *= inv;
      }
      return;
    }
    default: throw std::invalid_argument("window: unknown LatentLayout");
  }
}

double overlap_rel_l1(const float* a, int a_beg, int a_len, const float* b, int b_beg, int b_len, int channels,
                      int spatial_hw, LatentLayout layout) {
  if (a_len < 0 || b_len < 0) throw std::runtime_error("window: overlap_rel_l1 lengths must be non-negative");
  if (channels <= 0 || spatial_hw <= 0) throw std::runtime_error("window: overlap_rel_l1 dims must be positive");
  const std::int64_t lo = std::max(static_cast<std::int64_t>(a_beg), static_cast<std::int64_t>(b_beg));
  const std::int64_t hi =
      std::min(static_cast<std::int64_t>(a_beg) + a_len, static_cast<std::int64_t>(b_beg) + b_len);
  if (hi <= lo) return 0.0;
  if (a == nullptr || b == nullptr) throw std::runtime_error("window: overlap_rel_l1 requires non-null buffers");

  const std::size_t ch = static_cast<std::size_t>(channels);
  const std::size_t hw = static_cast<std::size_t>(spatial_hw);
  const std::size_t al = static_cast<std::size_t>(a_len);
  const std::size_t bl = static_cast<std::size_t>(b_len);
  const std::size_t a_off = static_cast<std::size_t>(lo - a_beg);
  const std::size_t b_off = static_cast<std::size_t>(lo - b_beg);
  const std::size_t ov = static_cast<std::size_t>(hi - lo);
  (void)checked::mul(checked::mul(ch, al), hw);
  (void)checked::mul(checked::mul(ch, bl), hw);

  double diff = 0.0;
  double mag = 0.0;
  switch (layout) {
    case LatentLayout::c_t_hw: {
      const std::size_t elems = checked::mul(ov, hw);
      for (std::size_t c = 0; c < ch; ++c) {
        const float* ac = a + (c * al + a_off) * hw;
        const float* bc = b + (c * bl + b_off) * hw;
        for (std::size_t i = 0; i < elems; ++i) {
          const double va = static_cast<double>(ac[i]);
          const double vb = static_cast<double>(bc[i]);
          diff += std::abs(va - vb);
          mag += 0.5 * (std::abs(va) + std::abs(vb));
        }
      }
      break;
    }
    case LatentLayout::t_c: {
      const std::size_t row_elems = checked::mul(ch, hw);
      const std::size_t elems = checked::mul(ov, row_elems);
      const float* ap = a + a_off * row_elems;
      const float* bp = b + b_off * row_elems;
      for (std::size_t i = 0; i < elems; ++i) {
        const double va = static_cast<double>(ap[i]);
        const double vb = static_cast<double>(bp[i]);
        diff += std::abs(va - vb);
        mag += 0.5 * (std::abs(va) + std::abs(vb));
      }
      break;
    }
    default: throw std::invalid_argument("window: unknown LatentLayout");
  }
  return mag > 1e-12 ? diff / mag : 0.0;
}

}  // namespace tela::window

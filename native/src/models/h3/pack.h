#pragma once

#include "models/common/window.h"
#include "models/h3/stages.h"
#include "models/h3/dit_sampler.h"

#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <vector>

namespace tela::engine {

using Window = window::Span;
using WindowPlan = window::Plan;

struct PackedWindow {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  std::vector<__nv_bfloat16> text;
  model::TemporalAlign temporal_align;
};

struct WindowPackContext {
  model::Request base_request;
  std::vector<PackedWindow> windows;
};

using WindowSchedule = window::Schedule;

int snap_window_tokens(int frames);
int snap_carry_tokens(int frames);
WindowSchedule resolve_window_schedule(const WindowBlend& blend, int steps, bool has_guide);

int window_pixel_frames(int latent_t);
int window_audio_ticks(int latent_t);

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last);

using WindowFit = window::Fit;
using WindowFitFn = std::function<WindowFit(int win_t)>;

struct WindowTokenEstimate {
  std::size_t media_tokens = 0;
  std::size_t ref_video_tokens = 0;
  int audio_t = 0;
  std::size_t latent_floats = 0;
};

constexpr bool window_tokens_fit_int(const WindowTokenEstimate& est, int text_tokens = 1024) noexcept {
  constexpr std::size_t k_max = std::size_t(std::numeric_limits<int>::max());
  if (text_tokens < 0) return false;
  const std::size_t text = std::size_t(text_tokens);
  return text <= k_max && est.media_tokens <= k_max - text && est.ref_video_tokens <= k_max;
}

WindowTokenEstimate estimate_window_tokens(const Geometry& g, std::span<const RefModBlock> refmods, int win_t,
                                            std::span<const engine::GuideClipSpec> guide_clips = {});

WindowPlan plan_windows(int total_video_t, int total_audio_t, int total_ref_audio_t,
                        int window_frames, int window_overlap, WindowFitFn fit_fn = {},
                        WindowFitFn bare_fit_fn = {});

using WindowPins = window::Pins;
using PromptBeats = window::PromptBeats;

std::vector<WindowPins> plan_window_pins(const WindowPlan& plan, const WindowSchedule& schedule);
PromptBeats split_prompt_for_windows(std::string_view prompt, const WindowPlan& plan, bool allow_single_pipe = true);

struct RenderCompat {
  bool has_dwd_adapter = false;
  float cfg_scale = 0.f;
  std::string_view prompt_neg = {};
  float keyframe_until = 0.f;
  RefTokensMode ref_tokens_mode = RefTokensMode::full;
  bool has_ref_mask = false;
  AudioMode audio_mode = AudioMode::forced;
  AudioWindow audio_window{};
  model::Sampler sampler = model::Sampler::lcm;
  WindowBlend window_blend{};
  int steps = 0;
  int stop_after_step = 0;
  bool has_guidance = false;
  model::TemporalAlignMode temporal_align = model::TemporalAlignMode::off;
  std::span<const engine::GuideClipSpec> guide_clips = {};
};

void check_render_compat(const Geometry& g, const WindowPlan& wplan, const RenderCompat& c);

WindowPackContext pack_windows(const Encoded& encoded, const tela_inputs& inputs, const PackSettings& settings,
                               const WindowPlan& plan, bool is_window_rope_global,
                               std::span<const Prompt> window_prompts = {});

int snap_guide_frames(int raw_frames);
int resolve_guide_frame_index(int frame_index, int total_frames, int guide_frames);
void validate_mask_bridge_span(int resolved_frame_index, int guide_frames, int total_frames, bool has_audio);

layout::Layout build_uncond_layout(const layout::Layout& cond_layout, const Prompt& prompt_neg);

double latent_frame_time_s(int global_latent_t) noexcept;

std::vector<float> make_temporal_penalty_log2(int video_begin, int video_len, int guide_begin, int guide_len,
                                              const model::TemporalAlignSpec& spec);

model::TemporalAlignLayout make_temporal_align_layout(const layout::Layout& layout,
                                                      std::span<const std::int32_t> guide0_raw_frames, int video_t);

std::vector<float> make_temporal_mass_log2(const layout::Layout& layout, std::span<const float> patch_mask,
                                           float outside_mass, float inside_mass);

}

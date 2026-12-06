#include "engine/stages.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace h3::engine {

namespace {

constexpr double k_fps = 24, k_audio_hz = 40;
constexpr int k_canvas_multiple = 32, k_feed_multiple = 16;
constexpr int k_canvas_short_edge = 768, k_canvas_max_pixels = 768 * 1344;
constexpr int k_audio_vae_rate = 32000, k_samples_per_step = k_audio_vae_rate / int(k_audio_hz);

int round_to(double value, int multiple) { return int(std::nearbyint(value / multiple)) * multiple; }

std::pair<int, int> fit_mp(int width, int height, double megapixels, int multiple) {
  const double scale = std::sqrt(megapixels * 1024 * 1024 / (double(width) * height));
  return {round_to(width * scale, multiple), round_to(height * scale, multiple)};
}

std::pair<int, int> reference_canvas(int width, int height) {
  const double ratio = double(width) / height;
  double w = ratio >= 1 ? k_canvas_short_edge * ratio : k_canvas_short_edge, h = ratio >= 1 ? k_canvas_short_edge : k_canvas_short_edge / ratio;
  if (w * h > k_canvas_max_pixels) {
    const double scale = std::sqrt(double(k_canvas_max_pixels) / (w * h));
    w *= scale, h *= scale;
  }
  const int canvas_w = std::max(k_canvas_multiple, round_to(w, k_canvas_multiple)), canvas_h = std::max(k_canvas_multiple, round_to(h, k_canvas_multiple));
  if (width * height < canvas_w * canvas_h)
    return {std::max(k_canvas_multiple, round_to(width, k_canvas_multiple)), std::max(k_canvas_multiple, round_to(height, k_canvas_multiple))};
  return {canvas_w, canvas_h};
}

int clip_frames(int count) { return (count - 5) / 17 * 17 + 5; }

}

std::pair<int, int> size_short_edge(int width, int height, int low, int high) {
  if (width <= 0 || height <= 0 || low <= 0 || high < low)
    throw std::runtime_error("geometry: size_short_edge needs positive dimensions and low <= high");
  const int short_edge = std::min(width, height);
  const double scale = double(std::clamp(short_edge, low, high)) / double(short_edge);
  return {std::max(k_canvas_multiple, round_to(width * scale, k_canvas_multiple)),
          std::max(k_canvas_multiple, round_to(height * scale, k_canvas_multiple))};
}

int latent_frames(int frames) {
  if (frames <= 0) return 0;
  if (frames == 1) return 1;
  return frames <= 5 ? 2 : (frames - 5) / 17 * 5 + 2;
}

int round_up_frames(int frames) {
  while (frames % 17 != 5) ++frames;
  return frames;
}

std::vector<h3_picture> input_sheets(const h3_inputs& in) {
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must not be negative");
  if (in.sheet_count > 0) {
    if (!in.sheets) throw std::runtime_error("inputs: sheets is NULL with positive sheet_count");
    return {in.sheets, in.sheets + in.sheet_count};
  }
  if (!in.sheet && in.sheet_width == 0 && in.sheet_height == 0) return {};
  return {h3_picture{in.sheet, in.sheet_width, in.sheet_height, 0.0}};
}

Geometry geometry(const h3_inputs& in, const PackSettings& settings, const KeyframeInputs* keyframes) {
  const auto refuse = [](const std::string& what) { throw std::runtime_error("inputs: " + what); };
  const bool has_guide = in.guide != nullptr || in.guide_frames > 0 || in.guide_width > 0 || in.guide_height > 0;
  if (has_guide) {
    if (in.guide_frames < 5 || std::min(in.guide_width, in.guide_height) <= 0)
      refuse("the guide needs at least 5 frames of a positive size");
    if (std::abs(in.guide_fps - k_fps) > 1e-3)
      refuse("the guide is " + std::to_string(in.guide_fps) + " fps, the engine renders at 24");
  }
  const bool has_first = keyframes != nullptr && keyframes->has_first();
  const bool has_last = keyframes != nullptr && keyframes->has_last();
  if (has_first && std::min(keyframes->first.width, keyframes->first.height) <= 0)
    refuse("first_frame has no pixels");
  if (has_last && std::min(keyframes->last.width, keyframes->last.height) <= 0)
    refuse("last_frame has no pixels");
  const std::vector<h3_picture> pics = input_sheets(in);
  for (std::size_t i = 0; i < pics.size(); ++i) {
    if (std::min(pics[i].width, pics[i].height) <= 0)
      refuse(pics.size() == 1 ? "the sheet has no pixels" : "sheet " + std::to_string(i + 1) + " has no pixels");
    if (!std::isfinite(pics[i].megapixels) || pics[i].megapixels < 0)
      refuse("sheet " + std::to_string(i + 1) + " megapixels must be non-negative");
  }
  if (in.frames < 0) refuse("frames must be non-negative");
  const int visual_refmod_count = std::max(0, settings.visual_refmod_count);
  if (settings.is_remake) {
    if (!has_guide) refuse("remake mode requires a guide video (--ref <video.mp4>)");
    if (pics.size() + std::size_t(visual_refmod_count) == 0)
      refuse("remake mode requires at least one reference image (--ref <image.png> or --refmod <name>)");
    if (in.frames == 1) refuse("remake mode requires video generation (--frames >= 5)");
    if (has_first || has_last) refuse("remake mode uses --pins instead of --first-frame/--last-frame");
  }

  Geometry g;
  g.is_remake = settings.is_remake;
  g.visual_refmod_count = visual_refmod_count;
  if (in.frames == 1) {
    g.frames = 1;
  } else if (in.frames > 1) {
    g.frames = round_up_frames(in.frames);
  } else {
    g.frames = has_guide ? clip_frames(in.guide_frames) : 73;
  }
  if (settings.is_remake && in.guide_frames < g.frames)
    refuse("remake guide has " + std::to_string(in.guide_frames) + " frames, " + std::to_string(g.frames) + " needed");
  if ((has_first || has_last) && g.frames < 5)
    refuse("first_frame and last_frame require video generation (--frames >= 5)");
  if ((has_first || has_last) && (has_guide || !pics.empty() || !settings.pins.empty()))
    refuse("first_frame and last_frame cannot be combined with ref images, guide video, or --pins");
  if (!settings.pins.empty()) {
    if (g.frames < 5) refuse("--pins requires video generation (--frames >= 5)");
    if (settings.pins.size() != pics.size())
      refuse("--pins must specify one frame index per reference image (" + std::to_string(settings.pins.size()) +
             " pins for " + std::to_string(pics.size()) + " refs)");
    for (int pin : settings.pins)
      if (pin < 0 || pin >= g.frames)
        refuse("pin " + std::to_string(pin) + " must be in [0, " + std::to_string(g.frames) + ")");
    g.pins = settings.pins;
  }
  if (in.width || in.height) {
    if (in.width % k_canvas_multiple || in.height % k_canvas_multiple || std::min(in.width, in.height) <= 0)
      refuse("the output size " + std::to_string(in.width) + "x" + std::to_string(in.height) + " is not a positive multiple of 32");
    g.width = in.width, g.height = in.height;
  } else if (has_guide) {
    std::tie(g.width, g.height) = fit_mp(in.guide_width, in.guide_height, settings.megapixels, k_canvas_multiple);
  } else if (has_first) {
    std::tie(g.width, g.height) = fit_mp(keyframes->first.width, keyframes->first.height, settings.megapixels, k_canvas_multiple);
  } else if (has_last) {
    std::tie(g.width, g.height) = fit_mp(keyframes->last.width, keyframes->last.height, settings.megapixels, k_canvas_multiple);
  } else if (!pics.empty()) {
    std::tie(g.width, g.height) = fit_mp(pics[0].width, pics[0].height, settings.megapixels, k_canvas_multiple);
  } else if (g.frames == 1) {
    std::tie(g.width, g.height) = fit_mp(1, 1, settings.megapixels, k_canvas_multiple);
  } else {
    std::tie(g.width, g.height) = fit_mp(16, 9, settings.megapixels, k_canvas_multiple);
  }
  g.has_first_frame = has_first;
  g.has_last_frame = has_last;
  g.video_t = latent_frames(g.frames);
  g.audio_t = (g.frames == 1) ? 0 : int(std::nearbyint(g.frames / k_fps * k_audio_hz));

  if (has_guide && g.frames >= 5) {
    if (settings.is_remake) {
      g.guide_frames = g.frames;
      if (settings.has_explicit_guide_megapixels) {
        if (!std::isfinite(settings.guide_megapixels) || settings.guide_megapixels <= 0)
          refuse("guide_megapixels must be positive");
        const auto [gw, gh] = fit_mp(g.width, g.height, settings.guide_megapixels, k_canvas_multiple);
        g.guide_width = g.guide_feed_width = std::max(k_canvas_multiple, gw);
        g.guide_height = g.guide_feed_height = std::max(k_canvas_multiple, gh);
      } else {
        g.guide_width = g.guide_feed_width = g.width, g.guide_height = g.guide_feed_height = g.height;
      }
    } else {
      g.guide_frames = clip_frames(std::min(in.guide_frames, g.frames));
      std::tie(g.guide_feed_width, g.guide_feed_height) = fit_mp(in.guide_width, in.guide_height, settings.guide_megapixels, k_feed_multiple);
      std::tie(g.guide_width, g.guide_height) = reference_canvas(g.guide_feed_width, g.guide_feed_height);
    }
  }

  if (settings.sheet_megapixels && (!std::isfinite(*settings.sheet_megapixels) || *settings.sheet_megapixels <= 0))
    refuse("sheet_megapixels must be positive");
  const double default_pixels = settings.sheet_megapixels ? *settings.sheet_megapixels * 1024 * 1024 : double(g.width) * g.height;
  const int remake_short_edge = std::min(g.width, g.height);
  g.sheets.reserve(pics.size());
  for (const h3_picture& pic : pics) {
    if (settings.is_remake && pic.megapixels <= 0 && !settings.sheet_megapixels) {
      const auto [sw, sh] = size_short_edge(pic.width, pic.height, remake_short_edge, remake_short_edge);
      g.sheets.push_back({sw, sh, 0, 0});
    } else if (settings.is_image_model && pic.megapixels <= 0 && !settings.sheet_megapixels) {

      const auto [vw, vh] = size_short_edge(pic.width, pic.height, 1024, 2048);
      const auto [qw, qh] = size_short_edge(pic.width, pic.height, 1024, 1024);
      g.sheets.push_back({vw, vh, qw, qh});
    } else {
      const double sheet_pixels = pic.megapixels > 0 ? pic.megapixels * 1024 * 1024 : default_pixels;
      const double scale = std::min(1.0, std::sqrt(sheet_pixels / (double(pic.width) * pic.height)));
      const int sw = std::max(k_canvas_multiple, round_to(pic.width * scale, k_canvas_multiple));
      const int sh = std::max(k_canvas_multiple, round_to(pic.height * scale, k_canvas_multiple));
      g.sheets.push_back({sw, sh, sw, sh});
    }
  }
  g.sheet_width = g.sheets.empty() ? 0 : g.sheets[0].width;
  g.sheet_height = g.sheets.empty() ? 0 : g.sheets[0].height;

  if (in.audio && g.audio_t > 0) {
    if (in.audio_rate <= 0 || in.audio_channels < 1 || in.audio_channels > 2) refuse("the sound needs a sample rate and one or two channels");
    g.sound_cut = int(std::min<double>(in.audio_samples, std::nearbyint(g.frames / k_fps * in.audio_rate)));
    if (!settings.is_remake) {
      g.sound_samples = int((std::int64_t(g.sound_cut) * k_audio_vae_rate + in.audio_rate - 1) / in.audio_rate);
      g.reference_t = g.sound_samples / k_samples_per_step;
      g.reference_offset = g.sound_samples % k_samples_per_step / 2;
    }
  }
  if (settings.is_remake && settings.audio_mode == AudioMode::forced && g.audio_t > 0) {
    const int target_32k = int(std::nearbyint(double(g.frames + 1) / k_fps * k_audio_vae_rate));
    g.sound_samples = ((target_32k + k_samples_per_step - 1) / k_samples_per_step) * k_samples_per_step;
  }
  return g;
}

}

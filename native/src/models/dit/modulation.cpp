#include "models/dit/model.h"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>

namespace h3::model {

namespace {

constexpr float visual_pin = 0.999f, audio_pin = 1.f;

int tag_of(layout::Kind kind) {
  switch (kind) {
    case layout::Kind::text: return 1;
    case layout::Kind::audio:
    case layout::Kind::cond_audio:
    case layout::Kind::ref_audio: return 2;
    case layout::Kind::video:
    case layout::Kind::cond:
    case layout::Kind::ref_img: return 0;
  }
  throw std::runtime_error("modulation: unknown segment kind");
}

std::vector<float> frame_timesteps(std::span<const float> mask, int frames, std::size_t channels, float stream_t,
                                   float sigma, float pin) {
  if (frames <= 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t total = mask.size();
  const std::size_t denom = channels * std::size_t(frames);
  if (denom == 0 || total % denom != 0)
    throw std::runtime_error("request: per-row denoise mask levels are not supported");
  const std::size_t spatial = total / denom;
  const auto label = [&](float m) { return m >= 1.f - 1e-3f ? stream_t : std::min(1.f - m * sigma, pin); };
  std::vector<float> out(std::size_t(frames), stream_t);
  for (int t = 0; t < frames; ++t) {
    const float first = label(mask[std::size_t(t) * spatial]);
    for (std::size_t c = 0; c < channels; ++c) {
      const std::size_t base = (c * std::size_t(frames) + std::size_t(t)) * spatial;
      for (std::size_t s = 0; s < spatial; ++s) {
        if (label(mask[base + s]) != first)
          throw std::runtime_error("request: per-row denoise mask levels are not supported");
      }
    }
    out[std::size_t(t)] = first;
  }
  return out;
}

float active_stream_timestep(std::span<const float> per_frame, float stream_t) {
  if (per_frame.empty()) return stream_t;
  for (float t : per_frame)
    if (t == stream_t) return stream_t;
  return per_frame.front();
}

}

float shift_sigma(float sigma, float from, float to) {
  const float base = sigma / (from + sigma * (1.f - from));
  return to * base / (1.f + (to - 1.f) * base);
}

Modulation assign_modulation(const Request& request, float sigma) {
  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.f - sigma_v;
  const float t_a = 1.f - shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  const std::vector<float> video_frames_t =
      frame_timesteps(request.mask_video, request.video_t, latent_channels, t_v, sigma_v, std::max(t_v, visual_pin));
  const std::vector<float> audio_frames_t =
      frame_timesteps(request.mask_audio, request.audio_t, std::size_t(audio_in) * audio_streams, t_a, 1.f - t_a,
                      std::max(t_a, audio_pin));
  const float video = active_stream_timestep(video_frames_t, t_v);
  const float audio = active_stream_timestep(audio_frames_t, t_a);

  const auto timestep_of = [&](layout::Kind kind) {
    switch (kind) {
      case layout::Kind::text: return t_v;
      case layout::Kind::video: return video;
      case layout::Kind::audio: return audio;
      case layout::Kind::cond:
      case layout::Kind::ref_img: return std::max(t_v, request.visual_aug);
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio: return std::max(t_a, request.audio_aug);
    }
    throw std::runtime_error("modulation: unknown segment kind");
  };

  const layout::Layout& layout = request.layout;
  Modulation mod;
  mod.timesteps = {t_v, t_a};
  for (const layout::Segment& segment : layout.segments) mod.timesteps.push_back(timestep_of(segment.kind));
  for (float ft : video_frames_t) mod.timesteps.push_back(ft);
  for (float ft : audio_frames_t) mod.timesteps.push_back(ft);
  std::sort(mod.timesteps.begin(), mod.timesteps.end());
  mod.timesteps.erase(std::unique(mod.timesteps.begin(), mod.timesteps.end()), mod.timesteps.end());
  const auto row_of = [&](float timestep) {
    return int(std::lower_bound(mod.timesteps.begin(), mod.timesteps.end(), timestep) - mod.timesteps.begin());
  };
  mod.video_t = row_of(video);
  mod.audio_t = row_of(audio);

  auto emit_frame_runs = [&](int first, int total_rows, std::span<const float> per_frame, int tag) {
    const int frames = int(per_frame.size());
    const int rows_per_frame = total_rows / frames;
    for (int f = 0, run = 0; f < frames; ++f) {
      if (f + 1 == frames || per_frame[f + 1] != per_frame[run]) {
        const int base = row_of(per_frame[run]) * modalities;
        mod.ranges.push_back({first + run * rows_per_frame, first + (f + 1) * rows_per_frame, base + tag});
        run = f + 1;
      }
    }
  };
  for (const layout::Segment& segment : layout.segments) {
    const int first = layout.engine_row[segment.begin];
    const int count = segment.end - segment.begin;
    if (segment.kind == layout::Kind::video && !video_frames_t.empty()) {
      emit_frame_runs(first, count, video_frames_t, tag_of(segment.kind));
      continue;
    }
    if (segment.kind == layout::Kind::audio && !audio_frames_t.empty()) {
      const bool uniform = std::all_of(audio_frames_t.begin(), audio_frames_t.end(),
                                       [&](float v) { return v == audio_frames_t.front(); });
      if (uniform) {
        mod.ranges.push_back({first, first + count, row_of(audio_frames_t.front()) * modalities + tag_of(segment.kind)});
        continue;
      }

      const int frames = int(audio_frames_t.size());
      const int streams = (frames > 0 && count % frames == 0) ? (count / frames) : 1;
      for (int s = 0; s < streams; ++s) emit_frame_runs(first + s * frames, frames, audio_frames_t, tag_of(segment.kind));
      continue;
    }
    const int base = row_of(timestep_of(segment.kind)) * modalities;
    if (segment.kind != layout::Kind::text) {
      mod.ranges.push_back({first, first + count, base + tag_of(segment.kind)});
      continue;
    }
    for (int row = 0, run = 0; row < count; ++row)
      if (row + 1 == count || layout.tags[row + 1] != layout.tags[run]) {
        mod.ranges.push_back({first + run, first + row + 1, base + layout.tags[run]});
        run = row + 1;
      }
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  return mod;
}

}

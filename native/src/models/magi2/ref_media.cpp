#include "models/magi2/ref_media.h"

#include "core/checked.h"
#include "core/parse.h"
#include "models/common/fit.h"
#include "models/common/resample.h"
#include "models/magi2/schedule.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

void check_duration_list(const char* label, std::span<const double> durations, std::vector<std::string>& errors) {
  double total = 0.0;
  for (double s : durations) {
    if (!std::isfinite(s) || s < k_min_ref_clip_seconds - k_ref_seconds_slack ||
        s > k_max_ref_clip_seconds + k_ref_seconds_slack) {
      errors.push_back(std::string("reference ") + label + " run 2-30 s each, got " + std::to_string(s) + " s");
    }
    if (std::isfinite(s) && s > 0.0) total += s;
  }
  const double limit = k_max_ref_total_seconds + k_ref_seconds_slack * static_cast<double>(durations.size());
  if (total > limit) {
    errors.push_back(std::string("reference ") + label + " run at most 60 s in all, got " + std::to_string(total) +
                     " s");
  }
}

void copy_resized_frame(const std::uint8_t* src_rgb, int src_w, int src_h, int dst_w, int dst_h,
                        std::uint8_t* dst_rgb) {
  const std::size_t dst_bytes = checked::mul(checked::mul(std::size_t(dst_w), std::size_t(dst_h)), std::size_t(3));
  if (src_w == dst_w && src_h == dst_h) {
    std::memcpy(dst_rgb, src_rgb, dst_bytes);
    return;
  }
  const std::vector<std::uint8_t> resized = vae::fit_sheet(src_rgb, src_w, src_h, dst_w, dst_h);
  std::memcpy(dst_rgb, resized.data(), dst_bytes);
}

}  // namespace

void validate_ref_limits(const RefLimitsInput& in) {
  std::vector<std::string> errors;
  if (in.image_count < 0 || in.image_count > k_max_ref_images) {
    errors.push_back("at most " + std::to_string(k_max_ref_images) + " reference images, got " +
                     std::to_string(in.image_count));
  }
  if (static_cast<int>(in.video_seconds.size()) > k_max_ref_videos) {
    errors.push_back("at most " + std::to_string(k_max_ref_videos) + " reference videos, got " +
                     std::to_string(in.video_seconds.size()));
  }
  if (static_cast<int>(in.standalone_audio_seconds.size()) > k_max_ref_audios) {
    errors.push_back("at most " + std::to_string(k_max_ref_audios) + " standalone reference audios, got " +
                     std::to_string(in.standalone_audio_seconds.size()));
  }

  check_duration_list("videos", in.video_seconds, errors);
  check_duration_list("standalone audios", in.standalone_audio_seconds, errors);

  const double min_audio_sec = static_cast<double>(k_ref_audio_hop) / static_cast<double>(k_ref_audio_sample_rate);
  for (std::size_t i = 0; i < in.all_audio_seconds.size(); ++i) {
    const double sec = in.all_audio_seconds[i];
    if (!std::isfinite(sec) || sec < min_audio_sec) {
      errors.push_back("reference audio " + std::to_string(i + 1) + " is too short (" + std::to_string(sec) +
                       " s); need at least " + std::to_string(min_audio_sec) + " s");
    }
  }

  if (!errors.empty()) {
    std::string msg = "magi2: references exceed limits: ";
    for (std::size_t i = 0; i < errors.size(); ++i) {
      if (i > 0) msg += "; ";
      msg += errors[i];
    }
    throw parse::ValidationError(msg, "ref");
  }
}

std::pair<int, int> area_resize(int width, int height, int max_pixels, int multiple) {
  if (width <= 0 || height <= 0 || max_pixels <= 0 || multiple <= 0) {
    throw std::invalid_argument("magi2::area_resize: dimensions, max_pixels, and multiple must be positive");
  }
  const std::int64_t area = static_cast<std::int64_t>(width) * static_cast<std::int64_t>(height);
  const std::int64_t limit = std::min(area, static_cast<std::int64_t>(max_pixels));
  const std::int64_t cell_area = static_cast<std::int64_t>(multiple) * static_cast<std::int64_t>(multiple);
  const std::int64_t cells = limit / cell_area;
  if (cells < 1) {
    throw std::invalid_argument("magi2::area_resize: source area cannot fit one grid cell");
  }
  if ((width % multiple) == 0 && (height % multiple) == 0 && area <= limit) {
    return {width, height};
  }

  const double scale = std::sqrt(static_cast<double>(limit) / static_cast<double>(area));
  const double ideal_w = static_cast<double>(width) * scale / static_cast<double>(multiple);
  const double ideal_h = static_cast<double>(height) * scale / static_cast<double>(multiple);
  if (std::min(ideal_w, ideal_h) < 1.0) {
    if (ideal_w < ideal_h) return {multiple, static_cast<int>(cells) * multiple};
    return {static_cast<int>(cells) * multiple, multiple};
  }

  std::vector<std::pair<int, int>> cands;
  auto push_cand = [&](int cw, int ch) {
    if (cw < 1 || ch < 1 || static_cast<std::int64_t>(cw) * static_cast<std::int64_t>(ch) > cells) return;
    for (const auto& e : cands) {
      if (e.first == cw && e.second == ch) return;
    }
    cands.emplace_back(cw, ch);
  };

  const int w_lo = std::max(1, static_cast<int>(std::floor(ideal_w)));
  const int w_hi = std::max(1, static_cast<int>(std::ceil(ideal_w)));
  const int h_lo = std::max(1, static_cast<int>(std::floor(ideal_h)));
  const int h_hi = std::max(1, static_cast<int>(std::ceil(ideal_h)));

  for (int cw : {w_lo, w_hi}) {
    for (int ch : {h_lo, h_hi}) push_cand(cw, ch);
    if (cw <= cells) push_cand(cw, std::max(1, std::min(h_hi, static_cast<int>(cells / cw))));
  }
  for (int ch : {h_lo, h_hi}) {
    if (ch <= cells) push_cand(std::max(1, std::min(w_hi, static_cast<int>(cells / ch))), ch);
  }

  const double src_aspect = static_cast<double>(width) / static_cast<double>(height);
  std::pair<int, int> best = cands.front();
  double best_err = std::numeric_limits<double>::infinity();
  std::int64_t best_area = -1;
  for (const auto& [cw, ch] : cands) {
    const double err = std::abs(std::log((static_cast<double>(cw) / static_cast<double>(ch)) / src_aspect));
    const std::int64_t ca = static_cast<std::int64_t>(cw) * static_cast<std::int64_t>(ch);
    if (err < best_err - 1e-15 || (std::abs(err - best_err) <= 1e-15 && ca > best_area)) {
      best_err = err;
      best_area = ca;
      best = {cw, ch};
    }
  }
  return {best.first * multiple, best.second * multiple};
}

std::vector<int> sample_frame_indices(int num_frames, double src_fps, double target_fps, double max_seconds,
                                      int max_frames) {
  if (num_frames < 1 || !std::isfinite(src_fps) || src_fps <= 0.0 || !std::isfinite(target_fps) || target_fps <= 0.0 ||
      !std::isfinite(max_seconds) || max_seconds <= 0.0) {
    throw std::invalid_argument("magi2::sample_frame_indices: invalid frame count, fps, or duration");
  }
  const double duration = std::min(static_cast<double>(num_frames) / src_fps, max_seconds);
  int count = std::max(1, static_cast<int>(std::floor(duration * target_fps + 0.5)));
  if (max_frames > 0) count = std::min(count, max_frames);

  const double ratio = src_fps / target_fps;
  std::vector<int> out(static_cast<std::size_t>(count));
  for (int k = 0; k < count; ++k) {
    const int idx = static_cast<int>(std::ceil((static_cast<double>(k) + 0.5) * ratio - 1e-10)) - 1;
    out[static_cast<std::size_t>(k)] = std::clamp(idx, 0, num_frames - 1);
  }
  return out;
}

std::pair<int, int> smart_resize_video_pixels(int num_frames, int height, int width, int patch_size, int temporal_patch,
                                              int spatial_merge, double min_pixels, double max_pixels) {
  if (num_frames < temporal_patch || height <= 0 || width <= 0 || patch_size <= 0 || temporal_patch <= 0 ||
      spatial_merge <= 0) {
    throw std::invalid_argument("magi2::smart_resize_video_pixels: invalid dimensions or factors");
  }
  if (!std::isfinite(min_pixels) || !std::isfinite(max_pixels) || min_pixels <= 0.0 || max_pixels < min_pixels) {
    throw std::invalid_argument("magi2::smart_resize_video_pixels: invalid pixel bounds");
  }
  const int factor = patch_size * spatial_merge;
  int h = height;
  int w = width;
  if (h < factor || w < factor) {
    const double sc = std::max(static_cast<double>(factor) / static_cast<double>(h),
                               static_cast<double>(factor) / static_cast<double>(w));
    h = static_cast<int>(static_cast<double>(h) * sc);
    w = static_cast<int>(static_cast<double>(w) * sc);
  }
  if (static_cast<double>(std::max(h, w)) / static_cast<double>(std::min(h, w)) > 200.0) {
    throw std::invalid_argument("magi2::smart_resize_video_pixels: aspect ratio exceeds 200");
  }

  int h_bar = std::max(factor, static_cast<int>(std::nearbyint(static_cast<double>(h) / factor)) * factor);
  int w_bar = std::max(factor, static_cast<int>(std::nearbyint(static_cast<double>(w) / factor)) * factor);
  const int t_bar =
      std::max(temporal_patch, static_cast<int>(std::nearbyint(static_cast<double>(num_frames) / temporal_patch)) *
                                   temporal_patch);

  const double prod = static_cast<double>(t_bar) * static_cast<double>(h_bar) * static_cast<double>(w_bar);
  if (prod > max_pixels) {
    const double beta =
        std::sqrt((static_cast<double>(num_frames) * static_cast<double>(h) * static_cast<double>(w)) / max_pixels);
    h_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(h) / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(static_cast<double>(w) / beta / factor)) * factor);
  } else if (prod < min_pixels) {
    const double beta =
        std::sqrt(min_pixels / (static_cast<double>(num_frames) * static_cast<double>(h) * static_cast<double>(w)));
    h_bar = static_cast<int>(std::ceil(static_cast<double>(h) * beta / factor)) * factor;
    w_bar = static_cast<int>(std::ceil(static_cast<double>(w) * beta / factor)) * factor;
  }
  return {h_bar, w_bar};
}

PreparedRefVideo prepare_reference_video(const std::uint8_t* frames_rgb, int num_frames, int width, int height,
                                         double src_fps) {
  if (frames_rgb == nullptr || num_frames < 1 || width <= 0 || height <= 0 || !std::isfinite(src_fps) ||
      src_fps <= 0.0) {
    throw std::invalid_argument("magi2::prepare_reference_video: invalid video input");
  }
  const auto [dst_w, dst_h] = area_resize(width, height, k_ref_video_max_pixels, 16);
  const std::vector<int> indices = sample_frame_indices(num_frames, src_fps, k_ref_video_fps, k_max_ref_clip_seconds);
  const int sampled = static_cast<int>(indices.size());
  const int padding = (1 - (sampled % 4) + 4) % 4;
  const int out_frames = sampled + padding;

  const std::size_t src_frame_bytes = checked::mul(checked::mul(std::size_t(width), std::size_t(height)), std::size_t(3));
  const std::size_t dst_frame_bytes = checked::mul(checked::mul(std::size_t(dst_w), std::size_t(dst_h)), std::size_t(3));

  PreparedRefVideo out{};
  out.frames = out_frames;
  out.width = dst_w;
  out.height = dst_h;
  out.rgb.resize(checked::mul(static_cast<std::size_t>(out_frames), dst_frame_bytes));

  for (int i = 0; i < sampled; ++i) {
    const std::uint8_t* src = frames_rgb + static_cast<std::size_t>(indices[static_cast<std::size_t>(i)]) * src_frame_bytes;
    std::uint8_t* dst = out.rgb.data() + static_cast<std::size_t>(i) * dst_frame_bytes;
    copy_resized_frame(src, width, height, dst_w, dst_h, dst);
  }
  for (int p = 0; p < padding; ++p) {
    const std::uint8_t* last = out.rgb.data() + static_cast<std::size_t>(sampled - 1) * dst_frame_bytes;
    std::uint8_t* dst = out.rgb.data() + static_cast<std::size_t>(sampled + p) * dst_frame_bytes;
    std::memcpy(dst, last, dst_frame_bytes);
  }
  return out;
}

PreparedQwenVideo prepare_qwen_video(const std::uint8_t* frames_rgb, int num_frames, int width, int height,
                                     double src_fps, int patch_size, int temporal_patch, int spatial_merge) {
  if (frames_rgb == nullptr || num_frames < 1 || width <= 0 || height <= 0 || !std::isfinite(src_fps) ||
      src_fps <= 0.0 || patch_size <= 0 || temporal_patch <= 0 || spatial_merge <= 0) {
    throw std::invalid_argument("magi2::prepare_qwen_video: invalid video input");
  }
  const double seconds = std::min(static_cast<double>(num_frames) / src_fps, k_max_ref_clip_seconds);
  if (!std::isfinite(seconds) || seconds <= 0.0) {
    throw std::invalid_argument("magi2::prepare_qwen_video: duration must be positive and finite");
  }
  const double fps = std::min(k_qwen_video_fps, static_cast<double>(k_qwen_max_video_frames - 1) / seconds);
  const int est_frames =
      std::max(temporal_patch, std::min(k_qwen_max_video_frames, static_cast<int>(std::ceil(seconds * fps))));
  const auto [dst_h, dst_w] =
      smart_resize_video_pixels(est_frames, height, width, patch_size, temporal_patch, spatial_merge);

  std::vector<int> indices =
      sample_frame_indices(num_frames, src_fps, fps, k_max_ref_clip_seconds, k_qwen_max_video_frames);
  if (indices.size() == 1) indices.push_back(indices[0]);

  const int n_frames = static_cast<int>(indices.size());
  const std::size_t src_frame_bytes = checked::mul(checked::mul(std::size_t(width), std::size_t(height)), std::size_t(3));
  const std::size_t dst_frame_bytes = checked::mul(checked::mul(std::size_t(dst_w), std::size_t(dst_h)), std::size_t(3));

  PreparedQwenVideo out{};
  out.frames = n_frames;
  out.width = dst_w;
  out.height = dst_h;
  out.grid_h = dst_h / patch_size;
  out.grid_w = dst_w / patch_size;
  out.fps = fps;
  out.rgb.resize(checked::mul(static_cast<std::size_t>(n_frames), dst_frame_bytes));

  for (int i = 0; i < n_frames; ++i) {
    const std::uint8_t* src = frames_rgb + static_cast<std::size_t>(indices[static_cast<std::size_t>(i)]) * src_frame_bytes;
    std::uint8_t* dst = out.rgb.data() + static_cast<std::size_t>(i) * dst_frame_bytes;
    copy_resized_frame(src, width, height, dst_w, dst_h, dst);
  }

  std::vector<int> ts_indices(static_cast<std::size_t>(n_frames));
  for (int i = 0; i < n_frames; ++i) ts_indices[static_cast<std::size_t>(i)] = i;
  while ((static_cast<int>(ts_indices.size()) % temporal_patch) != 0) {
    ts_indices.push_back(ts_indices.back());
  }
  out.grid_t = static_cast<int>(ts_indices.size()) / temporal_patch;
  out.pair_timestamps.resize(static_cast<std::size_t>(out.grid_t));
  for (int p = 0; p < out.grid_t; ++p) {
    const double t0 = static_cast<double>(ts_indices[static_cast<std::size_t>(p * temporal_patch)]) / fps;
    const double t1 =
        static_cast<double>(ts_indices[static_cast<std::size_t>((p + 1) * temporal_patch - 1)]) / fps;
    out.pair_timestamps[static_cast<std::size_t>(p)] = static_cast<float>((t0 + t1) * 0.5);
  }
  return out;
}

PreparedRefAudio prepare_reference_audio(const float* pcm_interleaved, int sample_frames, int channels,
                                         int sample_rate) {
  if (pcm_interleaved == nullptr || sample_frames < 1 || (channels != 1 && channels != 2) || sample_rate <= 0) {
    throw parse::ValidationError("magi2: reference audio requires non-empty mono or stereo PCM with sample_rate > 0",
                                 "audio");
  }
  const int max_src =
      std::max(1, static_cast<int>(std::ceil(k_max_ref_clip_seconds * static_cast<double>(sample_rate))));
  const int capped_src = std::min(sample_frames, max_src);

  std::vector<float> stereo_in(checked::mul(static_cast<std::size_t>(capped_src), std::size_t(2)));
  if (channels == 1) {
    for (int i = 0; i < capped_src; ++i) {
      const float v = pcm_interleaved[i];
      if (!std::isfinite(v)) {
        throw parse::ValidationError("magi2: reference audio contains non-finite samples", "audio");
      }
      stereo_in[static_cast<std::size_t>(i) * 2u + 0u] = v;
      stereo_in[static_cast<std::size_t>(i) * 2u + 1u] = v;
    }
  } else {
    const std::size_t n = static_cast<std::size_t>(capped_src) * 2u;
    for (std::size_t i = 0; i < n; ++i) {
      const float v = pcm_interleaved[i];
      if (!std::isfinite(v)) {
        throw parse::ValidationError("magi2: reference audio contains non-finite samples", "audio");
      }
      stereo_in[i] = v;
    }
  }

  const int max_out =
      static_cast<int>(std::lround(k_max_ref_clip_seconds * static_cast<double>(k_ref_audio_sample_rate)));
  PreparedRefAudio out{};
  if (sample_rate == k_ref_audio_sample_rate) {
    out.sample_frames = std::min(capped_src, max_out);
    out.stereo_s2 = std::move(stereo_in);
    out.stereo_s2.resize(static_cast<std::size_t>(out.sample_frames) * 2u);
  } else {
    const media::ResampledAudio rs =
        media::resample_polyphase(stereo_in.data(), capped_src, 2, sample_rate, 2, k_ref_audio_sample_rate);
    out.sample_frames = std::min(rs.count, max_out);
    out.stereo_s2.resize(static_cast<std::size_t>(out.sample_frames) * 2u);
    const std::size_t plane_stride = static_cast<std::size_t>(rs.count);
    for (int i = 0; i < out.sample_frames; ++i) {
      out.stereo_s2[static_cast<std::size_t>(i) * 2u + 0u] = rs.samples[static_cast<std::size_t>(i)];
      out.stereo_s2[static_cast<std::size_t>(i) * 2u + 1u] = rs.samples[plane_stride + static_cast<std::size_t>(i)];
    }
  }
  if (out.sample_frames < k_ref_audio_hop) {
    throw parse::ValidationError("magi2: reference audio is too short after resampling (" +
                                     std::to_string(out.sample_frames) + " samples at 44.1 kHz; need >= 1024)",
                                 "audio");
  }

  double sum_sq = 0.0;
  for (float v : out.stereo_s2) {
    if (!std::isfinite(v)) {
      throw parse::ValidationError("magi2: reference audio produced non-finite samples", "audio");
    }
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const double rms = std::sqrt(sum_sq / static_cast<double>(out.stereo_s2.size()));
  if (rms > 0.0) {
    const double cap = std::pow(10.0, k_ref_audio_max_db / 20.0);
    const double gain = std::min(1.0, cap / rms);
    if (gain < 1.0) {
      const auto g = static_cast<float>(gain);
      for (float& v : out.stereo_s2) v *= g;
    }
  }
  return out;
}

}  // namespace tela::models::magi2

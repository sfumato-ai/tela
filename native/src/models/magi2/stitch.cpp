#include "models/magi2/stitch.h"

#include "core/checked.h"
#include "core/parse.h"
#include "models/common/window.h"
#include "models/magi2/options.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace tela::models::magi2 {
namespace {

std::vector<float> linear_crossfade_weights(int len, int left_ov, int right_ov) {
  std::vector<float> w(static_cast<std::size_t>(len), 1.0f);
  if (left_ov > 0) {
    const float denom = static_cast<float>(left_ov + 1);
    for (int k = 0; k < left_ov; ++k) {
      w[static_cast<std::size_t>(k)] = static_cast<float>(k + 1) / denom;
    }
  }
  if (right_ov > 0) {
    const float denom = static_cast<float>(right_ov + 1);
    const int base = len - right_ov;
    for (int k = 0; k < right_ov; ++k) {
      w[static_cast<std::size_t>(base + k)] = static_cast<float>(right_ov - k) / denom;
    }
  }
  return w;
}

}  // namespace

StitchedLatents stitch_segments(std::span<const LatentSegment> segments, std::span<const int> join_overlaps,
                                double fps) {
  if (segments.empty()) {
    throw parse::ValidationError("magi2 decode: at least one latent segment is required", "inputs");
  }
  if (segments.size() > static_cast<std::size_t>(k_max_stitch_segments)) {
    throw parse::ValidationError("magi2 decode: too many latent segments (max 256)", "inputs");
  }
  if (!join_overlaps.empty() && join_overlaps.size() != segments.size() - 1u) {
    throw parse::ValidationError("magi2 decode: join_overlaps count must match segments.size() - 1", "overlap");
  }
  const window::Quantum q = window_quantum(fps);

  const int video_channels = segments[0].video_channels;
  const int h = segments[0].h;
  const int w = segments[0].w;
  const bool has_audio = segments[0].audio_t > 0;
  const int audio_channels = has_audio ? segments[0].audio_channels : 0;
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const LatentSegment& seg = segments[i];
    if (seg.video_channels < 1 || seg.t < 1 || seg.h < 1 || seg.w < 1) {
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " has non-positive video dims",
                                   "inputs");
    }
    if (seg.video_channels != video_channels) {
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " video channel mismatch", "inputs");
    }
    if (seg.h != h || seg.w != w) {
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " spatial shape mismatch", "inputs");
    }
    const std::size_t hw = checked::mul(static_cast<std::size_t>(seg.h), static_cast<std::size_t>(seg.w));
    const std::size_t want_v = checked::mul(
        checked::mul(static_cast<std::size_t>(video_channels), static_cast<std::size_t>(seg.t)), hw);
    if (seg.video.size() != want_v) {
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " video element count mismatch",
                                   "inputs");
    }
    for (float v : seg.video) {
      if (!std::isfinite(v)) {
        throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " video contains non-finite value",
                                     "inputs");
      }
    }
    if (seg.audio_t < 0 || (seg.audio_t > 0) != has_audio) {
      throw parse::ValidationError("magi2 decode: cannot mix audio and silent segments", "inputs");
    }
    if (has_audio) {
      if (seg.audio_channels < 1 || seg.audio_channels != audio_channels) {
        throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " audio channel mismatch",
                                     "inputs");
      }
      const std::size_t want_a =
          checked::mul(static_cast<std::size_t>(seg.audio_t), static_cast<std::size_t>(audio_channels));
      if (seg.audio.size() != want_a) {
        throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " audio element count mismatch",
                                     "inputs");
      }
    } else if (!seg.audio.empty()) {
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " audio element count mismatch",
                                   "inputs");
    }
    for (float v : seg.audio) {
      if (!std::isfinite(v)) {
        throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " audio contains non-finite value",
                                     "inputs");
      }
    }
  }

  if (segments.size() == 1u) {
    return StitchedLatents{segments[0], {}};
  }

  const std::size_t n = segments.size();
  std::vector<int> ov_v(n - 1u, 0);
  std::vector<int> ov_a(n - 1u, 0);
  std::vector<int> v_begin(n, 0);
  std::vector<int> a_begin(n, 0);

  std::int64_t total_v = segments[0].t;
  std::int64_t total_a = has_audio ? segments[0].audio_t : 0;
  for (std::size_t j = 0; j + 1u < n; ++j) {
    if (!join_overlaps.empty() && join_overlaps[j] < -1) {
      throw parse::ValidationError(
          "magi2 decode: :overlap=" + std::to_string(join_overlaps[j]) + " must be >= 0 (or -1 for default)",
          "overlap");
    }
    const int req_ov = join_overlaps.empty() ? 0 : (join_overlaps[j] < 0 ? 0 : join_overlaps[j]);
    const int min_t = std::min(segments[j].t, segments[j + 1u].t);
    if (req_ov >= min_t) {
      throw parse::ValidationError("magi2 decode: :overlap=" + std::to_string(req_ov) +
                                       " must be smaller than min(T1, T2)=" + std::to_string(min_t),
                                   "overlap");
    }
    ov_v[j] = req_ov;
    const std::int64_t prev_left_v = (j > 0u) ? static_cast<std::int64_t>(ov_v[j - 1u]) : 0;
    if (prev_left_v + static_cast<std::int64_t>(ov_v[j]) > static_cast<std::int64_t>(segments[j].t)) {
      throw parse::ValidationError("magi2 decode: adjacent video overlaps exceed segment " + std::to_string(j) +
                                       " length",
                                   "overlap");
    }
    v_begin[j + 1u] = static_cast<int>(total_v - ov_v[j]);
    total_v += static_cast<std::int64_t>(segments[j + 1u].t) - ov_v[j];
    if (total_v > std::numeric_limits<int>::max()) {
      throw parse::ValidationError("magi2 decode: stitched video length overflow", "inputs");
    }

    if (has_audio) {
      std::int64_t req_a_64 = 0;
      if (ov_v[j] > 0) {
        req_a_64 = std::max<std::int64_t>(1, static_cast<std::int64_t>(q.audio_ticks(ov_v[j])));
      }
      const std::int64_t min_a = std::min(segments[j].audio_t, segments[j + 1u].audio_t);
      if (req_a_64 >= min_a) {
        throw parse::ValidationError("magi2 decode: audio overlap " + std::to_string(req_a_64) +
                                         " >= min(A1, A2)=" + std::to_string(min_a),
                                     "overlap");
      }
      ov_a[j] = static_cast<int>(req_a_64);
      const std::int64_t prev_left_a = (j > 0u) ? static_cast<std::int64_t>(ov_a[j - 1u]) : 0;
      if (prev_left_a + req_a_64 > static_cast<std::int64_t>(segments[j].audio_t)) {
        throw parse::ValidationError("magi2 decode: adjacent audio overlaps exceed segment " + std::to_string(j) +
                                         " length",
                                     "overlap");
      }
      a_begin[j + 1u] = static_cast<int>(total_a - req_a_64);
      total_a += static_cast<std::int64_t>(segments[j + 1u].audio_t) - req_a_64;
      if (total_a > std::numeric_limits<int>::max()) {
        throw parse::ValidationError("magi2 decode: stitched audio length overflow", "inputs");
      }
    }
  }

  const int out_v_t = static_cast<int>(total_v);
  const int out_a_t = static_cast<int>(total_a);
  const int hw = checked::narrow<int>(checked::mul(static_cast<std::size_t>(h), static_cast<std::size_t>(w)));

  LatentSegment out{};
  out.video_channels = video_channels;
  out.t = out_v_t;
  out.h = h;
  out.w = w;
  out.audio_channels = audio_channels;
  out.audio_t = out_a_t;
  out.video.assign(checked::mul(checked::mul(static_cast<std::size_t>(video_channels), static_cast<std::size_t>(out_v_t)),
                                static_cast<std::size_t>(hw)),
                   0.0f);
  std::vector<float> wsum_v(static_cast<std::size_t>(out_v_t), 0.0f);

  std::vector<float> wsum_a;
  if (has_audio) {
    out.audio.assign(checked::mul(static_cast<std::size_t>(out_a_t), static_cast<std::size_t>(audio_channels)), 0.0f);
    wsum_a.assign(static_cast<std::size_t>(out_a_t), 0.0f);
  }

  for (std::size_t i = 0; i < n; ++i) {
    const int left_v = (i > 0u) ? ov_v[i - 1u] : 0;
    const int right_v = (i + 1u < n) ? ov_v[i] : 0;
    const std::vector<float> wv = linear_crossfade_weights(segments[i].t, left_v, right_v);
    window::accum_span(segments[i].video.data(), segments[i].t, v_begin[i], wv, out.video.data(), out_v_t,
                       video_channels, hw, window::LatentLayout::c_t_hw);
    for (int k = 0; k < segments[i].t; ++k) {
      wsum_v[static_cast<std::size_t>(v_begin[i] + k)] += wv[static_cast<std::size_t>(k)];
    }

    if (has_audio) {
      const int left_a = (i > 0u) ? ov_a[i - 1u] : 0;
      const int right_a = (i + 1u < n) ? ov_a[i] : 0;
      const std::vector<float> wa = linear_crossfade_weights(segments[i].audio_t, left_a, right_a);
      window::accum_span(segments[i].audio.data(), segments[i].audio_t, a_begin[i], wa, out.audio.data(), out_a_t,
                         audio_channels, 1, window::LatentLayout::t_c);
      for (int k = 0; k < segments[i].audio_t; ++k) {
        wsum_a[static_cast<std::size_t>(a_begin[i] + k)] += wa[static_cast<std::size_t>(k)];
      }
    }
  }

  window::normalize_accum(out.video.data(), out_v_t, wsum_v, video_channels, hw, window::LatentLayout::c_t_hw);
  if (has_audio) {
    window::normalize_accum(out.audio.data(), out_a_t, wsum_a, audio_channels, 1, window::LatentLayout::t_c);
  }
  return StitchedLatents{std::move(out), std::move(ov_v)};
}

}  // namespace tela::models::magi2

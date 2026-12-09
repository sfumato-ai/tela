#include "models/seedvr2/window.h"

#include "models/seedvr2/config.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace h3::models::seedvr2 {

int round_half_to_even(double v) noexcept {
  const double fl = std::floor(v);
  const double frac = v - fl;
  if (frac < 0.5) return static_cast<int>(fl);
  if (frac > 0.5) return static_cast<int>(fl) + 1;
  const auto n = static_cast<long long>(fl);
  return static_cast<int>((n & 1LL) == 0 ? n : (n + 1LL));
}

std::pair<int, int> pad_spatial_dims(int h, int w, int factor) noexcept {
  const int pad_h = (factor - (h % factor)) % factor;
  const int pad_w = (factor - (w % factor)) % factor;
  return {h + pad_h, w + pad_w};
}

int pad_temporal_frames(int frames) noexcept {
  if (frames <= 1) return std::max(frames, 0);
  if (frames <= 4) return 5;
  const int rem = (frames - 1) % 4;
  return rem == 0 ? frames : (frames + (4 - rem));
}

std::vector<WindowSlice> make_windows(int t, int h, int w, bool shifted) {
  if (t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("seedvr2::make_windows: dims must be positive");
  const double scale = std::sqrt(double(k_720p_ref_area) / (double(h) * double(w)));
  const int resized_h = std::max(1, round_half_to_even(double(h) * scale));
  const int resized_w = std::max(1, round_half_to_even(double(w) * scale));
  const int wh = std::max(1, (resized_h + k_win_nh - 1) / k_win_nh);
  const int ww = std::max(1, (resized_w + k_win_nw - 1) / k_win_nw);
  const int wt = std::max(1, (std::min(t, k_max_temporal_window) + k_win_nt - 1) / k_win_nt);

  std::vector<WindowSlice> out;
  if (!shifted) {
    const int nt = (t + wt - 1) / wt;
    const int nh = (h + wh - 1) / wh;
    const int nw = (w + ww - 1) / ww;
    out.reserve(static_cast<std::size_t>(nt) * nh * nw);
    for (int iw = 0; iw < nw; ++iw) {
      const int w0 = iw * ww;
      const int w1 = std::min((iw + 1) * ww, w);
      if (w1 <= w0) continue;
      for (int ih = 0; ih < nh; ++ih) {
        const int h0 = ih * wh;
        const int h1 = std::min((ih + 1) * wh, h);
        if (h1 <= h0) continue;
        for (int it = 0; it < nt; ++it) {
          const int t0 = it * wt;
          const int t1 = std::min((it + 1) * wt, t);
          if (t1 <= t0) continue;
          out.push_back({t0, t1, h0, h1, w0, w1});
        }
      }
    }
    return out;
  }

  const double st = (wt < t) ? 0.5 : 0.0;
  const double sh = (wh < h) ? 0.5 : 0.0;
  const double sw = (ww < w) ? 0.5 : 0.0;
  const int nt = (st > 0.0) ? (static_cast<int>(std::ceil((double(t) - st) / double(wt))) + 1) : 1;
  const int nh = (sh > 0.0) ? (static_cast<int>(std::ceil((double(h) - sh) / double(wh))) + 1) : 1;
  const int nw = (sw > 0.0) ? (static_cast<int>(std::ceil((double(w) - sw) / double(ww))) + 1) : 1;
  out.reserve(static_cast<std::size_t>(nt) * nh * nw);
  for (int iw = 0; iw < nw; ++iw) {
    const int w0 = std::max(static_cast<int>((double(iw) - sw) * double(ww)), 0);
    const int w1 = std::min(static_cast<int>((double(iw) - sw + 1.0) * double(ww)), w);
    if (w1 <= w0) continue;
    for (int ih = 0; ih < nh; ++ih) {
      const int h0 = std::max(static_cast<int>((double(ih) - sh) * double(wh)), 0);
      const int h1 = std::min(static_cast<int>((double(ih) - sh + 1.0) * double(wh)), h);
      if (h1 <= h0) continue;
      for (int it = 0; it < nt; ++it) {
        const int t0 = std::max(static_cast<int>((double(it) - st) * double(wt)), 0);
        const int t1 = std::min(static_cast<int>((double(it) - st + 1.0) * double(wt)), t);
        if (t1 <= t0) continue;
        out.push_back({t0, t1, h0, h1, w0, w1});
      }
    }
  }
  return out;
}

WindowPlan build_window_plan(int t, int h, int w, int txt_len, bool shifted) {
  if (txt_len <= 0) throw std::invalid_argument("seedvr2::build_window_plan: txt_len must be positive");
  WindowPlan plan;
  plan.t = t;
  plan.h = h;
  plan.w = w;
  plan.txt_len = txt_len;
  plan.shifted = shifted;
  plan.windows = make_windows(t, h, w, shifted);
  plan.num_windows = static_cast<int>(plan.windows.size());

  const int total_vid = t * h * w;
  plan.total_rows = total_vid + plan.num_windows * txt_len;
  plan.cu_seqlens.reserve(static_cast<std::size_t>(plan.num_windows) + 1);
  plan.row_meta.reserve(static_cast<std::size_t>(plan.total_rows));
  plan.vid_scatter_src.assign(static_cast<std::size_t>(total_vid), -1);
  plan.txt_win_offsets.reserve(static_cast<std::size_t>(plan.num_windows));

  int cursor = 0;
  plan.cu_seqlens.push_back(0);
  for (const WindowSlice& ws : plan.windows) {
    const auto wt = static_cast<std::int16_t>(ws.ft());
    const auto wh = static_cast<std::int16_t>(ws.fh());
    const auto ww = static_cast<std::int16_t>(ws.fw());
    for (int tt = ws.t0; tt < ws.t1; ++tt) {
      for (int hh = ws.h0; hh < ws.h1; ++hh) {
        for (int ww_i = ws.w0; ww_i < ws.w1; ++ww_i) {
          const int orig_idx = (tt * h + hh) * w + ww_i;
          plan.vid_scatter_src[static_cast<std::size_t>(orig_idx)] = cursor;
          plan.row_meta.push_back(WindowRowMeta{
              orig_idx,
              static_cast<std::int16_t>(tt - ws.t0),
              static_cast<std::int16_t>(hh - ws.h0),
              static_cast<std::int16_t>(ww_i - ws.w0),
              wt,
              wh,
              ww,
              0,
              0,
          });
          ++cursor;
        }
      }
    }
    plan.txt_win_offsets.push_back(cursor);
    for (int p = 0; p < txt_len; ++p) {
      plan.row_meta.push_back(WindowRowMeta{
          p,
          static_cast<std::int16_t>(p),
          0,
          0,
          static_cast<std::int16_t>(txt_len),
          0,
          0,
          1,
          0,
      });
      ++cursor;
    }
    plan.cu_seqlens.push_back(cursor);
  }
  return plan;
}

std::vector<TemporalChunk> make_temporal_chunks(int t_lat, int batch_frames, int overlap, int& effective_overlap) {
  if (t_lat <= 0) throw std::invalid_argument("seedvr2::make_temporal_chunks: t_lat must be positive");
  if (overlap < 0) throw std::invalid_argument("seedvr2::make_temporal_chunks: overlap must be >= 0");
  const int t_pixel = 4 * (t_lat - 1) + 1;
  if (batch_frames <= 0 || t_pixel <= batch_frames) {
    effective_overlap = 0;
    return {{0, t_lat}};
  }
  if ((batch_frames - 1) % 4 != 0)
    throw std::invalid_argument("seedvr2::make_temporal_chunks: batch_frames must be 4n+1");
  const int chunk_lat = (batch_frames - 1) / 4 + 1;
  effective_overlap = std::min(overlap, chunk_lat - 1);
  const int step = chunk_lat - effective_overlap;

  std::vector<TemporalChunk> chunks;
  for (int start = 0; start < t_lat; start += step) {
    const int end = std::min(start + chunk_lat, t_lat);
    chunks.push_back({start, end - start});
    if (end >= t_lat) break;
  }
  return chunks;
}

std::vector<float> hann_crossfade_weights(int fade) {
  if (fade <= 0) return {};
  std::vector<float> w(static_cast<std::size_t>(fade));
  if (fade == 1) {
    w[0] = 1.0f;
    return w;
  }
  for (int i = 0; i < fade; ++i) {
    const double t = double(i) / double(fade - 1);
    const double ramp = std::clamp((t - 1.0 / 3.0) / (1.0 / 3.0), 0.0, 1.0);
    w[static_cast<std::size_t>(i)] = static_cast<float>(0.5 + 0.5 * std::cos(std::numbers::pi * ramp));
  }
  return w;
}

}

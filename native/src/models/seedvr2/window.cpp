#include "models/seedvr2/window.h"

#include "core/checked.h"
#include "core/math.h"
#include "core/scope_guard.h"
#include "models/seedvr2/config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

namespace tela::models::seedvr2 {
namespace {

constexpr std::size_t sat_mul(std::size_t a, std::size_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  return a > vram::k_size_max / b ? vram::k_size_max : a * b;
}

std::vector<TileRange> build_grid_tiles(int h, int w, int ny, int nx, int ov, int align) {
  auto axis_ranges = [&](int len, int n) {
    std::vector<std::pair<int, int>> out;
    if (n <= 1) {
      out.push_back({0, len});
      return out;
    }
    const int eff_ov = std::min(ov, std::max(0, len / (n + 1)));
    const int ti = std::min(len, int(round_up(std::size_t((len + (n - 1) * eff_ov + n - 1) / n), std::size_t(align))));
    const int stride = std::max(align, ti - eff_ov);
    for (int p0 = 0; p0 < len; p0 += stride) {
      int p1 = std::min(p0 + ti, len);
      if (p0 > 0 && (p1 - p0) <= eff_ov) break;
      if (p1 == len && p0 > 0) {
        const int aligned_len = int(round_up(std::size_t(p1 - p0), std::size_t(align)));
        p0 = std::max(0, len - aligned_len);
      }
      out.push_back({p0, p1});
      if (p1 >= len) break;
    }
    return out;
  };
  const auto ys = axis_ranges(h, ny);
  const auto xs = axis_ranges(w, nx);
  std::vector<TileRange> out;
  out.reserve(ys.size() * xs.size());
  for (const auto& [y0, y1] : ys)
    for (const auto& [x0, x1] : xs) out.push_back({y0, y1, x0, x1});
  return out;
}

std::vector<float> make_cosine_ramp(int steps) {
  std::vector<float> r(static_cast<std::size_t>(steps), 1.0f);
  if (steps <= 1) {
    if (steps == 1) r[0] = 0.0f;
    return r;
  }
  for (int i = 0; i < steps; ++i) {
    const double t = double(i) / double(steps - 1);
    r[static_cast<std::size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(t * std::numbers::pi));
  }
  return r;
}

}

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

int plan_auto_batch_frames(int t_lat, int h_lat, int w_lat, int dim, std::size_t vram_usable_bytes,
                           std::size_t host_chunk_budget_bytes) noexcept {
  if (t_lat <= 1 || h_lat <= 0 || w_lat <= 0 || dim <= 0) return 0;
  const int t_pixel = 4 * (t_lat - 1) + 1;
  const std::size_t tok_per_frame = std::size_t(std::max(1, h_lat / 2)) * std::size_t(std::max(1, w_lat / 2));
  const std::size_t bytes_per_lat_frame =
      vram::sat_add(sat_mul(sat_mul(tok_per_frame, std::size_t(dim)), 16u), std::size_t(32) << 20);
  const std::size_t act_budget =
      (vram_usable_bytes > (std::size_t(512) << 20)) ? (vram_usable_bytes / 100) * 65 : (std::size_t(256) << 20);
  const std::size_t vram_max = act_budget / std::max<std::size_t>(bytes_per_lat_frame, 1);
  int max_lat = static_cast<int>(std::clamp<std::size_t>(vram_max, 1u, std::size_t(t_lat)));

  if (host_chunk_budget_bytes > 0) {
    const std::size_t latent_frame_bytes =
        sat_mul(sat_mul(std::size_t(k_latent_channels), sat_mul(std::size_t(h_lat), std::size_t(w_lat))), sizeof(float));
    const std::size_t host_per_lat = std::max<std::size_t>(1u, sat_mul(2u, latent_frame_bytes));
    const int host_max_lat =
        static_cast<int>(std::clamp<std::size_t>(host_chunk_budget_bytes / host_per_lat, 1u, std::size_t(t_lat)));
    max_lat = std::min(max_lat, host_max_lat);
  }
  if (t_lat <= max_lat) return 0;
  const int clamped_lat = std::min(t_lat, std::max(1, max_lat));
  return std::min(t_pixel, 4 * (clamped_lat - 1) + 1);
}

StreamBudgetPlan plan_stream_budget(const StreamBudgetInput& input) noexcept {
  StreamBudgetPlan plan{};
  const int h_pad = std::max(0, input.h_pad);
  const int w_pad = std::max(0, input.w_pad);
  const int target_h = std::max(0, input.target_h > 0 ? input.target_h : h_pad);
  const int target_w = std::max(0, input.target_w > 0 ? input.target_w : w_pad);
  const int out_h = std::max(0, input.out_h > 0 ? input.out_h : target_h);
  const int out_w = std::max(0, input.out_w > 0 ? input.out_w : target_w);
  const int channels = std::max(1, input.channels);
  const int t_lat = std::max(0, input.t_lat);
  const int t_out = std::max(0, input.t_out);

  const std::size_t target_rgb_frame_bytes = sat_mul(sat_mul(std::size_t(target_h), std::size_t(target_w)), 3u);
  const std::size_t out_rgb_frame_bytes = sat_mul(sat_mul(std::size_t(out_h), std::size_t(out_w)), 3u);
  const std::size_t out_rgb_bytes =
      (!input.is_streamed_sink && t_out > 0) ? sat_mul(std::size_t(t_out), out_rgb_frame_bytes) : 0u;
  const std::size_t work_headroom = vram::sat_sub(input.headroom_bytes, out_rgb_bytes);

  plan.latent_ram_budget_bytes = work_headroom / 4;
  plan.dit_chunk_host_budget_bytes = work_headroom / 4;
  plan.decode_window_ram_bytes = (work_headroom / 4) * 3;

  const std::size_t h_lat = std::size_t(h_pad / 8);
  const std::size_t w_lat = std::size_t(w_pad / 8);
  const std::size_t latent_frame_bytes =
      sat_mul(sat_mul(std::size_t(channels), sat_mul(h_lat, w_lat)), sizeof(float));
  const std::size_t pad_f32_frame_bytes =
      sat_mul(sat_mul(std::size_t(h_pad), std::size_t(w_pad)), 3u * sizeof(float));
  const std::size_t weight_acc_bytes = sat_mul(sat_mul(std::size_t(h_pad), std::size_t(w_pad)), sizeof(float));

  std::size_t actual_decode_bytes = 0;
  if (t_lat > 0) {
    if (!input.is_tiled_decode) {
      plan.decode_win_lat = t_lat;
      plan.decode_overlap_lat = 0;
    } else {
      const std::size_t full_pix = std::size_t(std::max(1, 4 * (t_lat - 1) + 1));
      const std::size_t full_decode_bytes =
          vram::sat_add(sat_mul(full_pix, pad_f32_frame_bytes), weight_acc_bytes);
      if (full_decode_bytes <= plan.decode_window_ram_bytes || t_lat <= 3) {
        plan.decode_win_lat = t_lat;
        plan.decode_overlap_lat = 0;
        actual_decode_bytes = full_decode_bytes;
      } else {
        const std::size_t avail_frames_bytes = vram::sat_sub(plan.decode_window_ram_bytes, weight_acc_bytes);
        const std::size_t max_frames =
            pad_f32_frame_bytes > 0 ? (avail_frames_bytes / pad_f32_frame_bytes) : full_pix;
        int chosen_win = 3;
        if (max_frames >= 22u) {
          const std::size_t lat_fit = (max_frames - 5u - 1u) / 4u + 1u;
          chosen_win = static_cast<int>(std::clamp<std::size_t>(lat_fit, 5u, std::size_t(t_lat - 1)));
        } else if (max_frames >= 13u) {
          const std::size_t lat_fit = (max_frames - 4u - 1u) / 4u + 1u;
          chosen_win = static_cast<int>(std::clamp<std::size_t>(lat_fit, 3u, 4u));
        }
        plan.decode_win_lat = chosen_win;
        plan.decode_overlap_lat = std::min((chosen_win >= 5) ? 3 : 2, chosen_win - 1);
        const std::size_t tail_frames = (plan.decode_overlap_lat >= 3) ? 5u : 4u;
        const std::size_t win_pix = std::size_t(4 * (chosen_win - 1) + 1);
        actual_decode_bytes =
            vram::sat_add(sat_mul(vram::sat_add(win_pix, tail_frames), pad_f32_frame_bytes), weight_acc_bytes);
      }
    }
  }

  const int enc_batch_frames = (t_out > 0) ? std::min(t_out, 10) : 10;
  const std::size_t phase1_min_bytes =
      vram::sat_add(sat_mul(std::size_t(enc_batch_frames), target_rgb_frame_bytes), latent_frame_bytes);
  const std::size_t phase2_min_bytes = sat_mul(2u, latent_frame_bytes);
  const std::size_t cf_stage_bytes = vram::sat_add(
      vram::sat_add(sat_mul(target_rgb_frame_bytes, sizeof(float)), target_rgb_frame_bytes), out_rgb_frame_bytes);
  const std::size_t phase3_bytes = vram::sat_add(actual_decode_bytes, cf_stage_bytes);
  const std::size_t work_peak = std::max({phase1_min_bytes, phase2_min_bytes, phase3_bytes});
  plan.peak_host_bytes = vram::sat_add(out_rgb_bytes, work_peak);
  return plan;
}

std::vector<DecodeWindow> plan_decode_windows(int t_lat, int t_out, int win_lat) {
  if (t_lat <= 0 || t_out <= 0 || win_lat <= 0) {
    throw std::invalid_argument("seedvr2::plan_decode_windows: t_lat, t_out, win_lat must be positive");
  }
  const int t_pix_pad = 4 * (t_lat - 1) + 1;
  if (t_out > t_pix_pad) {
    throw std::invalid_argument("seedvr2::plan_decode_windows: t_out exceeds 4*(t_lat-1)+1");
  }
  if (t_lat <= win_lat) {
    return {DecodeWindow{
        .lat_start = 0,
        .lat_count = t_lat,
        .drop_head_pix = 0,
        .fade_pix = 0,
        .emit_pix_start = 0,
        .emit_pix_count = t_out,
        .tail_pix_count = 0,
    }};
  }
  if (win_lat < 3) {
    throw std::invalid_argument("seedvr2::plan_decode_windows: multi-window decode requires win_lat >= 3");
  }

  const int overlap_lat = std::min((win_lat >= 5) ? 3 : 2, win_lat - 1);
  const int step = win_lat - overlap_lat;
  std::vector<std::pair<int, int>> spans;
  for (int start = 0; start < t_lat; start += step) {
    const int end = std::min(start + win_lat, t_lat);
    spans.emplace_back(start, end - start);
    const int g_end = 4 * (end - 1) + 1;
    if (end >= t_lat || g_end >= t_out) break;
  }

  if (spans.size() == 1) {
    return {DecodeWindow{
        .lat_start = spans[0].first,
        .lat_count = spans[0].second,
        .drop_head_pix = 0,
        .fade_pix = 0,
        .emit_pix_start = 0,
        .emit_pix_count = t_out,
        .tail_pix_count = 0,
    }};
  }

  std::vector<DecodeWindow> windows;
  windows.reserve(spans.size());
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const int lat_start = spans[i].first;
    const int lat_count = spans[i].second;
    const int g_begin = 4 * lat_start;
    const int g_end = g_begin + 4 * (lat_count - 1) + 1;

    int drop_head_pix = 0;
    int fade_pix = 0;
    if (i > 0) {
      const int prev_end_g = 4 * (spans[i - 1].first + spans[i - 1].second - 1) + 1;
      const int ov_pix = prev_end_g - g_begin;
      drop_head_pix = (ov_pix >= 9) ? 4 : 1;
      fade_pix = ov_pix - drop_head_pix;
    }

    const int emit_pix_start = g_begin + drop_head_pix;
    int emit_pix_end = std::min(g_end, t_out);
    int tail_pix_count = 0;
    if (i + 1 < spans.size()) {
      const int next_begin_g = 4 * spans[i + 1].first;
      const int next_ov_pix = g_end - next_begin_g;
      const int next_drop = (next_ov_pix >= 9) ? 4 : 1;
      const int next_fade_start = next_begin_g + next_drop;
      emit_pix_end = std::min(next_fade_start, t_out);
      tail_pix_count = std::max(0, std::min(g_end, t_out) - emit_pix_end);
    }

    windows.push_back(DecodeWindow{
        .lat_start = lat_start,
        .lat_count = lat_count,
        .drop_head_pix = drop_head_pix,
        .fade_pix = fade_pix,
        .emit_pix_start = emit_pix_start,
        .emit_pix_count = emit_pix_end - emit_pix_start,
        .tail_pix_count = tail_pix_count,
    });
  }
  return windows;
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

std::vector<float> decode_crossfade_weights(int fade) {
  if (fade <= 0) return {};
  std::vector<float> w(static_cast<std::size_t>(fade));
  for (int i = 0; i < fade; ++i) {
    w[static_cast<std::size_t>(i)] =
        static_cast<float>(0.5 + 0.5 * std::cos(std::numbers::pi * (double(i) + 0.5) / double(fade)));
  }
  return w;
}

OverlapTail::OverlapTail(int channels, int h_lat, int w_lat, int effective_overlap)
    : channels_(channels),
      hw_(checked::mul(h_lat, w_lat)),
      frame_elems_(checked::mul(channels, hw_)),
      effective_overlap_(effective_overlap) {
  TELA_CHECK(channels > 0 && h_lat > 0 && w_lat > 0 && effective_overlap >= 0,
             "seedvr2::OverlapTail: invalid dimensions or overlap");
}

std::vector<float> OverlapTail::acquire_frame() {
  if (!pool_.empty()) {
    std::vector<float> frame = std::move(pool_.back());
    pool_.pop_back();
    frame.resize(frame_elems_);
    return frame;
  }
  return std::vector<float>(frame_elems_);
}

void OverlapTail::recycle_frame(std::vector<float>&& frame) noexcept {
  if (pool_.size() <= static_cast<std::size_t>(effective_overlap_) + 2u) {
    pool_.push_back(std::move(frame));
  }
}

void OverlapTail::push(const TemporalChunk& chunk, const float* chunk_cthw, int next_chunk_start,
                       FunctionRef<void(const float* frame_chw)> emit_frame) {
  TELA_CHECK(chunk_cthw != nullptr && emit_frame && chunk.len > 0 && chunk.start >= 0,
             "seedvr2::OverlapTail::push: invalid chunk arguments");
  if (filled_ == 0) {
    TELA_CHECK(chunk.start == 0, "seedvr2::OverlapTail::push: first chunk must start at 0");
  } else {
    TELA_CHECK(chunk.start >= buf_start_, "seedvr2::OverlapTail::push: non-monotonic chunk start");
    TELA_CHECK(chunk.start <= filled_, "seedvr2::OverlapTail::push: gapped chunk start");
    TELA_CHECK(chunk.start + chunk.len >= filled_, "seedvr2::OverlapTail::push: chunk shrinks filled range");
    if (effective_overlap_ == 0) {
      TELA_CHECK(chunk.start == filled_, "seedvr2::OverlapTail::push: overlapping chunk with effective_overlap == 0");
    }
  }
  TELA_CHECK(next_chunk_start >= chunk.start && next_chunk_start <= chunk.start + chunk.len,
             "seedvr2::OverlapTail::push: invalid next_chunk_start");

  const int fade = (filled_ > 0 && effective_overlap_ > 0) ? std::min(filled_ - chunk.start, chunk.len) : 0;
  if (fade > 0) {
    const std::vector<float> w_prev = hann_crossfade_weights(fade);
    for (int fi = 0; fi < fade; ++fi) {
      const float wp = w_prev[static_cast<std::size_t>(fi)];
      const float wn = 1.0f - wp;
      float* dst_frame = tail_[static_cast<std::size_t>(chunk.start - buf_start_ + fi)].data();
      for (int c = 0; c < channels_; ++c) {
        float* dm = dst_frame + std::size_t(c) * hw_;
        const float* sm = chunk_cthw + (std::size_t(c) * chunk.len + fi) * hw_;
        for (std::size_t p = 0; p < hw_; ++p) dm[p] = dm[p] * wp + sm[p] * wn;
      }
    }
  }

  while (!tail_.empty() && buf_start_ < next_chunk_start) {
    std::vector<float> ready = std::move(tail_.front());
    tail_.pop_front();
    ++buf_start_;
    emit_frame(ready.data());
    recycle_frame(std::move(ready));
  }

  const int fresh_begin = (filled_ == 0) ? 0 : fade;
  for (int fi = fresh_begin; fi < chunk.len; ++fi) {
    std::vector<float> frame = acquire_frame();
    for (int c = 0; c < channels_; ++c) {
      const float* sm = chunk_cthw + (std::size_t(c) * chunk.len + fi) * hw_;
      std::memcpy(frame.data() + std::size_t(c) * hw_, sm, hw_ * sizeof(float));
    }
    const int global_idx = chunk.start + fi;
    if (global_idx < next_chunk_start) {
      buf_start_ = global_idx + 1;
      emit_frame(frame.data());
      recycle_frame(std::move(frame));
    } else {
      tail_.push_back(std::move(frame));
    }
  }
  filled_ = chunk.start + chunk.len;
}

void OverlapTail::finish(FunctionRef<void(const float* frame_chw)> emit_frame) {
  TELA_CHECK(emit_frame, "seedvr2::OverlapTail::finish: null emit_frame");
  while (!tail_.empty()) {
    std::vector<float> ready = std::move(tail_.front());
    tail_.pop_front();
    ++buf_start_;
    emit_frame(ready.data());
    recycle_frame(std::move(ready));
  }
}

std::vector<TileRange> build_tile_ranges(int h, int w, int ti_h, int ti_w, int ov_h, int ov_w) {
  const int stride_h = std::max(1, ti_h - ov_h);
  const int stride_w = std::max(1, ti_w - ov_w);
  std::vector<TileRange> out;
  for (int y0 = 0; y0 < h; y0 += stride_h) {
    const int y1 = std::min(y0 + ti_h, h);
    if (y0 > 0 && (y1 - y0) <= ov_h) continue;
    for (int x0 = 0; x0 < w; x0 += stride_w) {
      const int x1 = std::min(x0 + ti_w, w);
      if (x0 > 0 && (x1 - x0) <= ov_w) continue;
      out.push_back({y0, y1, x0, x1});
    }
  }
  return out;
}

std::vector<TileRange> pick_auto_tile_grid(int h, int w, int ov, int align, std::size_t budget_bytes,
                                           const std::function<std::size_t(int, int)>& measure_tile_bytes) {
  if (measure_tile_bytes(h, w) <= budget_bytes) return {{0, h, 0, w}};
  struct Cand {
    int ny, nx;
    std::size_t area;
    std::vector<TileRange> tiles;
    int max_h, max_w;
  };
  std::vector<Cand> cands;
  for (int ny = 1; ny <= 8; ++ny) {
    for (int nx = 1; nx <= 8; ++nx) {
      if (ny == 1 && nx == 1) continue;
      auto tiles = build_grid_tiles(h, w, ny, nx, ov, align);
      std::size_t area = 0;
      int mh = 0, mw = 0;
      for (const TileRange& t : tiles) {
        mh = std::max(mh, t.y1 - t.y0);
        mw = std::max(mw, t.x1 - t.x0);
        area += std::size_t(t.y1 - t.y0) * std::size_t(t.x1 - t.x0);
      }
      cands.push_back({ny, nx, area, std::move(tiles), mh, mw});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.area != b.area) return a.area < b.area;
    return a.tiles.size() < b.tiles.size();
  });
  for (Cand& c : cands) {
    if (measure_tile_bytes(c.max_h, c.max_w) <= budget_bytes) return std::move(c.tiles);
  }
  const int ti = std::max(align * 4, 256);
  return build_tile_ranges(h, w, ti, ti, std::min(ov, ti - align), std::min(ov, ti - align));
}

void accumulate_tile_weights(int tile_h, int tile_w, int ys, int xs, bool has_top, bool has_bottom, bool has_left,
                             bool has_right, int full_w, int blend_ov, std::vector<float>& wh, std::vector<float>& ww,
                             std::vector<float>& weight_acc) {
  const int cur_ov_h = std::min(blend_ov, tile_h / 2);
  const int cur_ov_w = std::min(blend_ov, tile_w / 2);
  wh.assign(static_cast<std::size_t>(tile_h), 1.0f);
  ww.assign(static_cast<std::size_t>(tile_w), 1.0f);
  if (cur_ov_h > 0) {
    const auto r = make_cosine_ramp(cur_ov_h);
    if (has_top) std::copy(r.begin(), r.end(), wh.begin());
    if (has_bottom) {
      for (int i = 0; i < cur_ov_h; ++i) wh[static_cast<std::size_t>(tile_h - cur_ov_h + i)] = 1.0f - r[i];
    }
  }
  if (cur_ov_w > 0) {
    const auto r = make_cosine_ramp(cur_ov_w);
    if (has_left) std::copy(r.begin(), r.end(), ww.begin());
    if (has_right) {
      for (int i = 0; i < cur_ov_w; ++i) ww[static_cast<std::size_t>(tile_w - cur_ov_w + i)] = 1.0f - r[i];
    }
  }
  for (int y = 0; y < tile_h; ++y) {
    const float wy = wh[static_cast<std::size_t>(y)];
    float* w_row = weight_acc.data() + std::size_t(ys + y) * full_w + xs;
    for (int x = 0; x < tile_w; ++x) w_row[x] += wy * ww[static_cast<std::size_t>(x)];
  }
}

}

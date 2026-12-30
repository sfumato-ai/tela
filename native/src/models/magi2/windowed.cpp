#include "models/magi2/windowed.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/pinned_uploader.h"
#include "core/scope_guard.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/sampling.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numeric>
#include <vector>

namespace tela::models::magi2 {
namespace {

using Clock = std::chrono::steady_clock;

void ensure_arena(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
}

void apply_host_mask(std::span<const float> clean, std::span<const float> mask, std::vector<float>& dst) {
  if (clean.empty() || mask.empty()) return;
  const std::size_t n = dst.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (mask[i] <= 0.0f) dst[i] = clean[i];
  }
}

void zero_video_mask_span(float* mask_v, int win_t, int hw, int channels, window::PinSpan pin) {
  if (pin.empty()) return;
  const std::size_t span_hw = static_cast<std::size_t>(pin.len()) * static_cast<std::size_t>(hw);
  for (int c = 0; c < channels; ++c) {
    const std::size_t off =
        (static_cast<std::size_t>(c) * static_cast<std::size_t>(win_t) + static_cast<std::size_t>(pin.begin)) *
        static_cast<std::size_t>(hw);
    std::fill_n(mask_v + off, span_hw, 0.0f);
  }
}

void zero_audio_mask_span(float* mask_a, int channels, window::PinSpan pin) {
  if (pin.empty()) return;
  const std::size_t off = static_cast<std::size_t>(pin.begin) * static_cast<std::size_t>(channels);
  const std::size_t cnt = static_cast<std::size_t>(pin.len()) * static_cast<std::size_t>(channels);
  std::fill_n(mask_a + off, cnt, 0.0f);
}

void blend_prefix_noise_video(const float* carry_v, const float* noise_v, float* dst_v, int win_t, int hw, int channels,
                              window::PinSpan pin, float sigma_pin) {
  if (pin.empty()) return;
  const float keep = 1.0f - sigma_pin;
  const std::size_t span_hw = static_cast<std::size_t>(pin.len()) * static_cast<std::size_t>(hw);
  for (int c = 0; c < channels; ++c) {
    const std::size_t off =
        (static_cast<std::size_t>(c) * static_cast<std::size_t>(win_t) + static_cast<std::size_t>(pin.begin)) *
        static_cast<std::size_t>(hw);
    for (std::size_t i = 0; i < span_hw; ++i) {
      dst_v[off + i] = keep * carry_v[off + i] + sigma_pin * noise_v[off + i];
    }
  }
}

struct PreparedWindow {
  ModalityPerm mperm{};
  std::vector<RopeCoord> coords;
  ModalityPerm mperm_uncond{};
  std::vector<RopeCoord> coords_uncond;
  int n_ref_video = 0;
  int n_ref_audio = 0;
};

}  // namespace

WindowedSamplingResult run_windowed_sampling(const WindowedSamplingRequest& req, Arena& step_arena,
                                             Arena& sampler_arena,
                                             FunctionRef<void(int step, int steps, double step_ms)> on_step,
                                             cudaStream_t stream) {
  TELA_CHECK(req.dit != nullptr && req.cfg != nullptr && req.plan != nullptr && req.quantum != nullptr,
             "magi2 windowed: null required pointer");
  TELA_CHECK(req.plan->is_windowed(), "magi2 windowed: plan must have > 1 windows");
  TELA_CHECK(req.windows.size() == req.plan->windows.size(), "magi2 windowed: window input count mismatch");
  TELA_CHECK(req.sched.video_ts.size() >= 2u && req.sched.audio_ts.size() == req.sched.video_ts.size(),
             "magi2 windowed: invalid dual-shift schedule");

  const Config& cfg = *req.cfg;
  const int v_ch = cfg.video_in_channels;
  const int a_ch = cfg.audio_in_channels;
  const int hw = checked::narrow<int>(checked::mul(static_cast<std::size_t>(req.lat_h), static_cast<std::size_t>(req.lat_w)));
  const std::size_t total_v_elems = checked::mul(
      checked::mul(static_cast<std::size_t>(v_ch), static_cast<std::size_t>(req.lat_t)), static_cast<std::size_t>(hw));
  const std::size_t total_a_elems = checked::mul(static_cast<std::size_t>(req.n_audio), static_cast<std::size_t>(a_ch));
  TELA_CHECK(req.init_vid_noise.size() == total_v_elems, "magi2 windowed: init_vid_noise size mismatch");
  TELA_CHECK(req.init_aud_noise.size() == total_a_elems, "magi2 windowed: init_aud_noise size mismatch");

  const std::vector<window::Pins> pins = window::plan_pins(*req.plan, *req.quantum, req.win_sched);
  std::vector<window::PinSpan> vpins(pins.size());
  std::vector<window::PinSpan> apins(pins.size());
  for (std::size_t i = 0; i < pins.size(); ++i) {
    vpins[i] = pins[i].video;
    apins[i] = pins[i].audio;
  }
  window::validate_spans(req.plan->windows, req.lat_t, req.n_audio, vpins, apins);

  const int eff_steps = static_cast<int>(req.sched.video_ts.size()) - 1;
  const int seq_steps = std::clamp(req.win_sched.seq_steps, 0, eff_steps);
  const bool need_uncond = req.cfg_scale > 1.0f;
  const std::size_t num_windows = req.plan->windows.size();
  const int win_t = req.plan->windows[0].video_len;
  const int win_a = req.plan->windows[0].audio_len;
  const int win_n_video = checked::narrow<int>(checked::mul(static_cast<std::size_t>(win_t), static_cast<std::size_t>(hw)));
  const std::size_t win_v_elems = checked::mul(static_cast<std::size_t>(v_ch), static_cast<std::size_t>(win_n_video));
  const std::size_t win_a_elems = checked::mul(static_cast<std::size_t>(win_a), static_cast<std::size_t>(a_ch));

  std::vector<PreparedWindow> prep(num_windows);
  int max_total_rows = 0;
  std::array<int, 3> max_ws_sizes{};
  std::size_t max_vid_all_elems = win_v_elems;
  std::size_t max_aud_all_elems = win_a_elems;
  std::size_t max_text_elems = 0;
  std::size_t max_uncond_text_elems = 0;

  for (std::size_t wi = 0; wi < num_windows; ++wi) {
    const window::Span& sp = req.plan->windows[wi];
    const WindowInputs& wi_in = req.windows[wi];
    PreparedWindow& pw = prep[wi];
    pw.n_ref_video = static_cast<int>(wi_in.ref_vid_rows.size() / static_cast<std::size_t>(v_ch));
    pw.n_ref_audio = static_cast<int>(wi_in.ref_aud_rows.size() / static_cast<std::size_t>(a_ch));
    pw.mperm = build_modality_perm(win_n_video, win_a, wi_in.l_text, pw.n_ref_audio, pw.n_ref_video);
    const double t_off_sec = req.is_window_rope_global ? (sp.rope_origin / k_time_pos_fps) : 0.0;
    pw.coords = build_multimodal_coords({win_t, req.lat_h, req.lat_w}, req.fps, win_a, wi_in.l_text, wi_in.ref_specs, 0,
                                        k_vae_temporal_stride, k_audio_latent_fps_rope, k_time_pos_fps, t_off_sec);
    TELA_CHECK(static_cast<int>(pw.coords.size()) == pw.mperm.total_rows,
               "magi2 windowed: multimodal coords count mismatch");

    if (pw.mperm.total_rows > max_total_rows) {
      max_total_rows = pw.mperm.total_rows;
      max_ws_sizes = pw.mperm.sizes;
    }
    max_vid_all_elems = std::max(
        max_vid_all_elems,
        checked::mul(static_cast<std::size_t>(v_ch), static_cast<std::size_t>(win_n_video + pw.n_ref_video)));
    max_aud_all_elems = std::max(
        max_aud_all_elems,
        checked::mul(static_cast<std::size_t>(win_a + pw.n_ref_audio), static_cast<std::size_t>(a_ch)));
    max_text_elems = std::max(max_text_elems, wi_in.text_feats.size());

    if (need_uncond) {
      pw.mperm_uncond = build_modality_perm(win_n_video, win_a, wi_in.l_text_uncond, 0, 0);
      pw.coords_uncond =
          build_multimodal_coords({win_t, req.lat_h, req.lat_w}, req.fps, win_a, wi_in.l_text_uncond, {}, 0,
                                  k_vae_temporal_stride, k_audio_latent_fps_rope, k_time_pos_fps, t_off_sec);
      if (pw.mperm_uncond.total_rows > max_total_rows) {
        max_total_rows = pw.mperm_uncond.total_rows;
        max_ws_sizes = pw.mperm_uncond.sizes;
      }
      max_uncond_text_elems = std::max(max_uncond_text_elems, wi_in.uncond_text_feats.size());
    }
  }

  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> std::size_t {
    off = checked::round_up(off, 256u);
    const std::size_t cur = off;
    off = checked::add(off, bytes);
    return cur;
  };
  const std::size_t o_vid_lat = take(win_v_elems * sizeof(float));
  const std::size_t o_vid_eval = take(win_v_elems * sizeof(float));
  const std::size_t o_vid_rows = take(max_vid_all_elems * sizeof(float));
  const std::size_t o_v_vid_rows = take(max_vid_all_elems * sizeof(float));
  const std::size_t o_v_vid_lat = take(win_v_elems * sizeof(float));
  const std::size_t o_aud_lat = take(win_a_elems * sizeof(float));
  const std::size_t o_aud_rows = take(max_aud_all_elems * sizeof(float));
  const std::size_t o_v_aud_rows = take(max_aud_all_elems * sizeof(float));
  const std::size_t o_v_aud_lat = take(win_a_elems * sizeof(float));
  const std::size_t o_text = take(max_text_elems * sizeof(__nv_bfloat16));
  const std::size_t o_coords = take(static_cast<std::size_t>(max_total_rows) * sizeof(RopeCoord));
  const std::size_t o_raw_t = take(static_cast<std::size_t>(max_total_rows) * sizeof(float));
  const std::size_t o_perm = take(static_cast<std::size_t>(max_total_rows) * sizeof(std::int32_t));
  const std::size_t o_inv_perm = take(static_cast<std::size_t>(max_total_rows) * sizeof(std::int32_t));
  const std::size_t o_uncond_text = need_uncond ? take(max_uncond_text_elems * sizeof(__nv_bfloat16)) : 0u;
  const std::size_t o_uncond_coords =
      need_uncond ? take(static_cast<std::size_t>(max_total_rows) * sizeof(RopeCoord)) : 0u;
  const std::size_t o_uncond_perm =
      need_uncond ? take(static_cast<std::size_t>(max_total_rows) * sizeof(std::int32_t)) : 0u;
  const std::size_t o_uncond_inv_perm =
      need_uncond ? take(static_cast<std::size_t>(max_total_rows) * sizeof(std::int32_t)) : 0u;
  const std::size_t o_clean_vid = take(win_v_elems * sizeof(float));
  const std::size_t o_mask_vid = take(win_v_elems * sizeof(float));
  const std::size_t o_clean_aud = take(win_a_elems * sizeof(float));
  const std::size_t o_mask_aud = take(win_a_elems * sizeof(float));
  ensure_arena(step_arena, checked::round_up(off, 256u));

  auto* d_vid_lat = reinterpret_cast<float*>(step_arena.at(o_vid_lat));
  auto* d_vid_eval = reinterpret_cast<float*>(step_arena.at(o_vid_eval));
  auto* d_vid_rows = reinterpret_cast<float*>(step_arena.at(o_vid_rows));
  auto* d_v_vid_rows = reinterpret_cast<float*>(step_arena.at(o_v_vid_rows));
  auto* d_v_vid_lat = reinterpret_cast<float*>(step_arena.at(o_v_vid_lat));
  auto* d_aud_lat = win_a_elems > 0u ? reinterpret_cast<float*>(step_arena.at(o_aud_lat)) : nullptr;
  auto* d_aud_rows = max_aud_all_elems > 0u ? reinterpret_cast<float*>(step_arena.at(o_aud_rows)) : nullptr;
  auto* d_v_aud_rows = max_aud_all_elems > 0u ? reinterpret_cast<float*>(step_arena.at(o_v_aud_rows)) : nullptr;
  auto* d_v_aud_lat = win_a_elems > 0u ? reinterpret_cast<float*>(step_arena.at(o_v_aud_lat)) : nullptr;
  auto* d_text = max_text_elems > 0u ? reinterpret_cast<__nv_bfloat16*>(step_arena.at(o_text)) : nullptr;
  auto* d_coords = reinterpret_cast<float*>(step_arena.at(o_coords));
  auto* d_raw_t = reinterpret_cast<float*>(step_arena.at(o_raw_t));
  auto* d_perm = reinterpret_cast<std::int32_t*>(step_arena.at(o_perm));
  auto* d_inv_perm = reinterpret_cast<std::int32_t*>(step_arena.at(o_inv_perm));
  auto* d_uncond_text =
      (need_uncond && max_uncond_text_elems > 0u) ? reinterpret_cast<__nv_bfloat16*>(step_arena.at(o_uncond_text)) : nullptr;
  auto* d_uncond_coords = need_uncond ? reinterpret_cast<float*>(step_arena.at(o_uncond_coords)) : nullptr;
  auto* d_uncond_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena.at(o_uncond_perm)) : nullptr;
  auto* d_uncond_inv_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena.at(o_uncond_inv_perm)) : nullptr;
  auto* d_clean_vid = reinterpret_cast<float*>(step_arena.at(o_clean_vid));
  auto* d_mask_vid = reinterpret_cast<float*>(step_arena.at(o_mask_vid));
  auto* d_clean_aud = win_a_elems > 0u ? reinterpret_cast<float*>(step_arena.at(o_clean_aud)) : nullptr;
  auto* d_mask_aud = win_a_elems > 0u ? reinterpret_cast<float*>(step_arena.at(o_mask_aud)) : nullptr;

  const bool want_spark = req.spark && req.spark_topk > 0.0f && req.spark_topk < 1.0f;
  req.dit->prepare_workspace(max_total_rows, max_total_rows, max_ws_sizes, want_spark);

  PinnedUploader stage("magi2_window_stage");
  std::vector<float> raw_t_h(static_cast<std::size_t>(max_total_rows), 0.0f);

  auto upload_window_context = [&](std::size_t wi) {
    const WindowInputs& wi_in = req.windows[wi];
    const PreparedWindow& pw = prep[wi];
    if (!wi_in.ref_vid_rows.empty()) {
      stage.upload(d_vid_rows + win_v_elems, wi_in.ref_vid_rows.data(), wi_in.ref_vid_rows.size() * sizeof(float),
                   stream);
    }
    if (!wi_in.ref_aud_rows.empty()) {
      stage.upload(d_aud_rows + win_a_elems, wi_in.ref_aud_rows.data(), wi_in.ref_aud_rows.size() * sizeof(float),
                   stream);
    }
    if (!wi_in.text_feats.empty()) {
      stage.upload(d_text, wi_in.text_feats.data(), wi_in.text_feats.size() * sizeof(__nv_bfloat16), stream);
    }
    stage.upload(d_coords, pw.coords.data(), pw.coords.size() * sizeof(RopeCoord), stream);
    stage.upload(d_perm, pw.mperm.perm.data(), pw.mperm.perm.size() * sizeof(std::int32_t), stream);
    stage.upload(d_inv_perm, pw.mperm.inv_perm.data(), pw.mperm.inv_perm.size() * sizeof(std::int32_t), stream);
    if (need_uncond) {
      if (!wi_in.uncond_text_feats.empty()) {
        stage.upload(d_uncond_text, wi_in.uncond_text_feats.data(),
                     wi_in.uncond_text_feats.size() * sizeof(__nv_bfloat16), stream);
      }
      stage.upload(d_uncond_coords, pw.coords_uncond.data(), pw.coords_uncond.size() * sizeof(RopeCoord), stream);
      stage.upload(d_uncond_perm, pw.mperm_uncond.perm.data(), pw.mperm_uncond.perm.size() * sizeof(std::int32_t),
                   stream);
      stage.upload(d_uncond_inv_perm, pw.mperm_uncond.inv_perm.data(),
                   pw.mperm_uncond.inv_perm.size() * sizeof(std::int32_t), stream);
    }
  };

  std::vector<float> init_v_global(req.init_vid_noise.begin(), req.init_vid_noise.end());
  std::vector<float> init_a_global(req.init_aud_noise.begin(), req.init_aud_noise.end());
  if (req.denoise < 1.0f && !req.init_clean_vid.empty() && !req.has_dub) {
    const float s0 = req.sched.video_ts[0];
    const float k0 = 1.0f - s0;
    for (std::size_t i = 0; i < total_v_elems; ++i) {
      init_v_global[i] = s0 * init_v_global[i] + k0 * req.init_clean_vid[i];
    }
  }
  apply_host_mask(req.clean_vid, req.mask_vid, init_v_global);
  apply_host_mask(req.clean_aud, req.mask_aud, init_a_global);

  std::vector<float> x_v_global = init_v_global;
  std::vector<float> x_a_global = init_a_global;
  std::vector<float> carry_v_global(total_v_elems, 0.0f);
  std::vector<float> carry_a_global =
      (req.has_forced_audio && !req.clean_aud.empty()) ? std::vector<float>(req.clean_aud.begin(), req.clean_aud.end())
                                                       : std::vector<float>(total_a_elems, 0.0f);

  const bool has_base_v_mask = !req.clean_vid.empty() && !req.mask_vid.empty();
  const bool has_base_a_mask = !req.clean_aud.empty() && !req.mask_aud.empty();

  WindowedSamplingResult result{};
  result.step_ms.reserve(static_cast<std::size_t>(eff_steps));

  if (seq_steps > 0) {
    Schedule seq_sched{};
    seq_sched.video_ts.assign(req.sched.video_ts.begin(), req.sched.video_ts.begin() + seq_steps + 1);
    seq_sched.audio_ts.assign(req.sched.audio_ts.begin(), req.sched.audio_ts.begin() + seq_steps + 1);

    std::vector<float> x_v_w(win_v_elems, 0.0f);
    std::vector<float> x_a_w(win_a_elems, 0.0f);
    std::vector<float> noise_v_w(win_v_elems, 0.0f);
    std::vector<float> clean_v_w(win_v_elems, 0.0f);
    std::vector<float> mask_v_w(win_v_elems, 1.0f);
    std::vector<float> clean_a_w(win_a_elems, 0.0f);
    std::vector<float> mask_a_w(win_a_elems, 1.0f);
    std::vector<float> eval_v_h(win_v_elems, 0.0f);
    std::vector<float> last_x0_v_w(win_v_elems, 0.0f);
    std::vector<float> last_x0_a_w(win_a_elems, 0.0f);

    int owned_v = 0;
    int owned_a = 0;

    for (std::size_t wi = 0; wi < num_windows; ++wi) {
      throw_if_cancelled(req.cancel_flag);
      const window::Span& sp = req.plan->windows[wi];
      const PreparedWindow& pw = prep[wi];
      const window::PinSpan pin_v = pins[wi].video;
      const window::PinSpan pin_a = pins[wi].audio;

      upload_window_context(wi);

      window::copy_span(init_v_global.data(), req.lat_t, sp.video_begin, x_v_w.data(), win_t, 0, win_t, v_ch, hw,
                        window::LatentLayout::c_t_hw);
      window::copy_span(req.init_vid_noise.data(), req.lat_t, sp.video_begin, noise_v_w.data(), win_t, 0, win_t, v_ch,
                        hw, window::LatentLayout::c_t_hw);
      if (win_a > 0) {
        window::copy_span(init_a_global.data(), req.n_audio, sp.audio_begin, x_a_w.data(), win_a, 0, win_a, a_ch, 1,
                          window::LatentLayout::t_c);
      }

      if (has_base_v_mask) {
        window::copy_span(req.clean_vid.data(), req.lat_t, sp.video_begin, clean_v_w.data(), win_t, 0, win_t, v_ch, hw,
                          window::LatentLayout::c_t_hw);
        window::copy_span(req.mask_vid.data(), req.lat_t, sp.video_begin, mask_v_w.data(), win_t, 0, win_t, v_ch, hw,
                          window::LatentLayout::c_t_hw);
      } else {
        std::fill(clean_v_w.begin(), clean_v_w.end(), 0.0f);
        std::fill(mask_v_w.begin(), mask_v_w.end(), 1.0f);
      }
      if (!pin_v.empty()) {
        window::copy_span(carry_v_global.data(), req.lat_t, sp.video_begin + pin_v.begin, clean_v_w.data(), win_t,
                          pin_v.begin, pin_v.len(), v_ch, hw, window::LatentLayout::c_t_hw);
        zero_video_mask_span(mask_v_w.data(), win_t, hw, v_ch, pin_v);
      }

      if (win_a > 0) {
        if (has_base_a_mask) {
          window::copy_span(req.clean_aud.data(), req.n_audio, sp.audio_begin, clean_a_w.data(), win_a, 0, win_a, a_ch,
                            1, window::LatentLayout::t_c);
          window::copy_span(req.mask_aud.data(), req.n_audio, sp.audio_begin, mask_a_w.data(), win_a, 0, win_a, a_ch,
                            1, window::LatentLayout::t_c);
        } else {
          std::fill(clean_a_w.begin(), clean_a_w.end(), 0.0f);
          std::fill(mask_a_w.begin(), mask_a_w.end(), 1.0f);
        }
        if (!pin_a.empty()) {
          window::copy_span(carry_a_global.data(), req.n_audio, sp.audio_begin + pin_a.begin, clean_a_w.data(), win_a,
                            pin_a.begin, pin_a.len(), a_ch, 1, window::LatentLayout::t_c);
          zero_audio_mask_span(mask_a_w.data(), a_ch, pin_a);
        }
      }

      const bool use_v_mask = has_base_v_mask || !pin_v.empty();
      const bool use_a_mask = (win_a > 0) && (has_base_a_mask || !pin_a.empty());

      stage.upload(d_vid_lat, x_v_w.data(), win_v_elems * sizeof(float), stream);
      if (win_a_elems > 0u) stage.upload(d_aud_lat, x_a_w.data(), win_a_elems * sizeof(float), stream);
      if (use_v_mask) {
        stage.upload(d_clean_vid, clean_v_w.data(), win_v_elems * sizeof(float), stream);
        stage.upload(d_mask_vid, mask_v_w.data(), win_v_elems * sizeof(float), stream);
      }
      if (use_a_mask) {
        stage.upload(d_clean_aud, clean_a_w.data(), win_a_elems * sizeof(float), stream);
        stage.upload(d_mask_aud, mask_a_w.data(), win_a_elems * sizeof(float), stream);
      }

      int cur_step = 0;
      auto eval_velocity = [&](const VelocityEval& ev) {
        const bool is_uncond = (ev.branch == EvalBranch::uncond);
        const int cur_total_rows = is_uncond ? pw.mperm_uncond.total_rows : pw.mperm.total_rows;
        const std::array<int, 3> cur_sizes = is_uncond ? pw.mperm_uncond.sizes : pw.mperm.sizes;
        const float sigma_pin =
            (!pin_v.empty() && req.prefix_noise_aug > 0.0f) ? std::min(req.prefix_noise_aug, ev.sigma_v) : 0.0f;

        for (int t = 0; t < win_t; ++t) {
          float rt = ev.sigma_v;
          if (!req.pinned_lat_frames.empty() &&
              req.pinned_lat_frames[static_cast<std::size_t>(sp.video_begin + t)] != 0u) {
            rt = 0.0f;
          } else if (!pin_v.empty() && t >= pin_v.begin && t < pin_v.end) {
            rt = sigma_pin;
          }
          std::fill_n(raw_t_h.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(hw), hw, rt);
        }
        for (int a = 0; a < win_a; ++a) {
          float rt = req.has_forced_audio ? 0.0f : ev.sigma_a;
          if (!pin_a.empty() && a >= pin_a.begin && a < pin_a.end) rt = 0.0f;
          raw_t_h[static_cast<std::size_t>(win_n_video + a)] = rt;
        }
        std::fill_n(raw_t_h.data() + win_n_video + win_a, cur_total_rows - win_n_video - win_a, 0.0f);
        stage.upload(d_raw_t, raw_t_h.data(), static_cast<std::size_t>(cur_total_rows) * sizeof(float), stream);

        const float* x_vid_src = ev.x_vid;
        if (!pin_v.empty() && sigma_pin > 0.0f) {
          stage.download(eval_v_h.data(), ev.x_vid, win_v_elems * sizeof(float), stream);
          blend_prefix_noise_video(clean_v_w.data(), noise_v_w.data(), eval_v_h.data(), win_t, hw, v_ch, pin_v,
                                   sigma_pin);
          stage.upload(d_vid_eval, eval_v_h.data(), win_v_elems * sizeof(float), stream);
          x_vid_src = d_vid_eval;
        }

        tela::magi2::ops::patchify_video(x_vid_src, d_vid_rows, v_ch, win_t, req.lat_h, req.lat_w, v_ch, stream);
        const bool use_ref_aud = !is_uncond && pw.n_ref_audio > 0;
        if (use_ref_aud && win_a_elems > 0u) {
          CUDA_CHECK(cudaMemcpyAsync(d_aud_rows, ev.x_aud, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                     stream));
        }

        ForwardInput fwd{};
        fwd.video_rows_f32 = d_vid_rows;
        fwd.audio_rows_f32 = use_ref_aud ? d_aud_rows : ev.x_aud;
        fwd.text_rows_bf16 = is_uncond ? d_uncond_text : d_text;
        fwd.coords_f32 = is_uncond ? d_uncond_coords : d_coords;
        fwd.raw_t_f32 = d_raw_t;
        fwd.perm = is_uncond ? d_uncond_perm : d_perm;
        fwd.inv_perm = is_uncond ? d_uncond_inv_perm : d_inv_perm;
        fwd.video_out_f32 = d_v_vid_rows;
        fwd.audio_out_f32 = use_ref_aud ? d_v_aud_rows : ev.v_aud_out;
        fwd.total_rows = cur_total_rows;
        fwd.valid_rows = cur_total_rows;
        fwd.main_video_rows = win_n_video;
        fwd.sizes = cur_sizes;
        fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
        fwd.sigma = ev.sigma_v;
        fwd.spark_enabled = req.spark;
        fwd.spark_topk = req.spark_topk;
        fwd.skip_layer_mask = ev.skip_layer_mask;
        fwd.is_window_rope_global = req.is_window_rope_global;
        fwd.window_rope_origin = sp.rope_origin;
        fwd.pin_video_begin = pin_v.begin;
        fwd.pin_video_end = pin_v.end;
        fwd.pin_audio_begin = pin_a.begin;
        fwd.pin_audio_end = pin_a.end;
        req.dit->forward(fwd, stream);

        tela::magi2::ops::unpatchify_video(d_v_vid_rows, ev.v_vid_out, v_ch, win_t, req.lat_h, req.lat_w, v_ch, stream);
        if (use_ref_aud && win_a_elems > 0u) {
          CUDA_CHECK(cudaMemcpyAsync(ev.v_aud_out, d_v_aud_rows, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                     stream));
        }

        if (seq_steps < eff_steps && cur_step == seq_steps - 1 && ev.branch == EvalBranch::cond) {
          CUDA_CHECK(cudaMemcpyAsync(d_v_vid_lat, ev.v_vid_out, win_v_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                     stream));
          model::steps::velocity_to_x0(ev.x_vid, d_v_vid_lat, use_v_mask ? d_clean_vid : nullptr,
                                       use_v_mask ? d_mask_vid : nullptr, win_v_elems, ev.sigma_v, stream);
          stage.download(last_x0_v_w.data(), d_v_vid_lat, win_v_elems * sizeof(float), stream);
          if (win_a_elems > 0u) {
            CUDA_CHECK(cudaMemcpyAsync(d_v_aud_lat, ev.v_aud_out, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                       stream));
            model::steps::velocity_to_x0(ev.x_aud, d_v_aud_lat, use_a_mask ? d_clean_aud : nullptr,
                                         use_a_mask ? d_mask_aud : nullptr, win_a_elems, ev.sigma_a, stream);
            stage.download(last_x0_a_w.data(), d_v_aud_lat, win_a_elems * sizeof(float), stream);
          }
        }
      };

      auto on_win_step = [&](int step, int, double ms) {
        cur_step = step + 1;
        if (wi + 1u == num_windows) {
          result.step_ms.push_back(ms);
          if (on_step) on_step(step, eff_steps, ms);
        }
      };

      SamplingRequest sreq{};
      sreq.d_vid = d_vid_lat;
      sreq.d_aud = d_aud_lat;
      sreq.d_clean_vid = use_v_mask ? d_clean_vid : nullptr;
      sreq.d_mask_vid = use_v_mask ? d_mask_vid : nullptr;
      sreq.d_clean_aud = use_a_mask ? d_clean_aud : nullptr;
      sreq.d_mask_aud = use_a_mask ? d_mask_aud : nullptr;
      sreq.vid_channels = v_ch;
      sreq.vid_spatial = static_cast<std::size_t>(win_n_video);
      sreq.aud_channels = a_ch;
      sreq.aud_spatial = static_cast<std::size_t>(win_a);
      sreq.video_all_locked = req.has_dub;
      sreq.audio_all_locked = req.has_forced_audio;
      sreq.mix_initial_latent = false;
      sreq.sched = seq_sched;
      sreq.sampler = req.sampler;
      sreq.cfg_scale = req.cfg_scale;
      sreq.guidance = req.guidance;
      sreq.video_shift = req.shift;
      sreq.audio_shift = req.audio_shift;
      sreq.cancel_flag = req.cancel_flag;

      run_sampling_loop(sreq, sampler_arena, eval_velocity, on_win_step, stream);

      stage.download(x_v_w.data(), d_vid_lat, win_v_elems * sizeof(float), stream);
      if (win_a_elems > 0u) stage.download(x_a_w.data(), d_aud_lat, win_a_elems * sizeof(float), stream);

      const int commit_v = std::clamp(owned_v - sp.video_begin, 0, win_t);
      const int own_v = win_t - commit_v;
      if (own_v > 0) {
        window::copy_span(x_v_w.data(), win_t, commit_v, x_v_global.data(), req.lat_t, sp.video_begin + commit_v, own_v,
                          v_ch, hw, window::LatentLayout::c_t_hw);
        const float* carry_src_v = (seq_steps < eff_steps) ? last_x0_v_w.data() : x_v_w.data();
        window::copy_span(carry_src_v, win_t, commit_v, carry_v_global.data(), req.lat_t, sp.video_begin + commit_v,
                          own_v, v_ch, hw, window::LatentLayout::c_t_hw);
      }

      if (win_a > 0 && !req.has_forced_audio) {
        const int commit_a = std::clamp(owned_a - sp.audio_begin, 0, win_a);
        const int own_a = win_a - commit_a;
        if (own_a > 0) {
          window::copy_span(x_a_w.data(), win_a, commit_a, x_a_global.data(), req.n_audio, sp.audio_begin + commit_a,
                            own_a, a_ch, 1, window::LatentLayout::t_c);
          const float* carry_src_a = (seq_steps < eff_steps) ? last_x0_a_w.data() : x_a_w.data();
          window::copy_span(carry_src_a, win_a, commit_a, carry_a_global.data(), req.n_audio,
                            sp.audio_begin + commit_a, own_a, a_ch, 1, window::LatentLayout::t_c);
        }
      }
      owned_v = std::max(owned_v, sp.video_begin + win_t);
      owned_a = std::max(owned_a, sp.audio_begin + win_a);
    }
  }

  if (seq_steps < eff_steps) {
    std::vector<float> wsum_v(static_cast<std::size_t>(req.lat_t), 0.0f);
    std::vector<float> wsum_a(static_cast<std::size_t>(req.n_audio), 0.0f);
    for (const window::Span& sp : req.plan->windows) {
      for (int k = 0; k < sp.video_len; ++k) {
        wsum_v[static_cast<std::size_t>(sp.video_begin + k)] += sp.video_weights[static_cast<std::size_t>(k)];
      }
      for (int k = 0; k < sp.audio_len; ++k) {
        wsum_a[static_cast<std::size_t>(sp.audio_begin + k)] += sp.audio_weights[static_cast<std::size_t>(k)];
      }
    }

    std::vector<float> acc_x0_v(total_v_elems, 0.0f);
    std::vector<float> acc_x0_a(total_a_elems, 0.0f);
    std::vector<float> x_v_w(win_v_elems, 0.0f);
    std::vector<float> x_a_w(win_a_elems, 0.0f);
    std::vector<float> x0_v_w(win_v_elems, 0.0f);
    std::vector<float> x0_a_w(win_a_elems, 0.0f);
    std::vector<float> prev_x0_v_w(win_v_elems, 0.0f);
    std::vector<float> clean_v_w(win_v_elems, 0.0f);
    std::vector<float> mask_v_w(win_v_elems, 1.0f);
    std::vector<float> clean_a_w(win_a_elems, 0.0f);
    std::vector<float> mask_a_w(win_a_elems, 1.0f);

    for (int step = seq_steps; step < eff_steps; ++step) {
      throw_if_cancelled(req.cancel_flag);
      const auto ts0 = Clock::now();
      const float sv = req.sched.video_ts[static_cast<std::size_t>(step)];
      const float sa = req.sched.audio_ts[static_cast<std::size_t>(step)];

      std::fill(acc_x0_v.begin(), acc_x0_v.end(), 0.0f);
      std::fill(acc_x0_a.begin(), acc_x0_a.end(), 0.0f);
      double max_ov_l1 = 0.0;

      for (std::size_t wi = 0; wi < num_windows; ++wi) {
        const window::Span& sp = req.plan->windows[wi];
        const PreparedWindow& pw = prep[wi];

        upload_window_context(wi);

        window::copy_span(x_v_global.data(), req.lat_t, sp.video_begin, x_v_w.data(), win_t, 0, win_t, v_ch, hw,
                          window::LatentLayout::c_t_hw);
        stage.upload(d_vid_lat, x_v_w.data(), win_v_elems * sizeof(float), stream);
        if (win_a > 0) {
          window::copy_span(x_a_global.data(), req.n_audio, sp.audio_begin, x_a_w.data(), win_a, 0, win_a, a_ch, 1,
                            window::LatentLayout::t_c);
          stage.upload(d_aud_lat, x_a_w.data(), win_a_elems * sizeof(float), stream);
        }
        if (has_base_v_mask) {
          window::copy_span(req.clean_vid.data(), req.lat_t, sp.video_begin, clean_v_w.data(), win_t, 0, win_t, v_ch,
                            hw, window::LatentLayout::c_t_hw);
          window::copy_span(req.mask_vid.data(), req.lat_t, sp.video_begin, mask_v_w.data(), win_t, 0, win_t, v_ch, hw,
                            window::LatentLayout::c_t_hw);
          stage.upload(d_clean_vid, clean_v_w.data(), win_v_elems * sizeof(float), stream);
          stage.upload(d_mask_vid, mask_v_w.data(), win_v_elems * sizeof(float), stream);
        }
        if (win_a > 0 && has_base_a_mask) {
          window::copy_span(req.clean_aud.data(), req.n_audio, sp.audio_begin, clean_a_w.data(), win_a, 0, win_a, a_ch,
                            1, window::LatentLayout::t_c);
          window::copy_span(req.mask_aud.data(), req.n_audio, sp.audio_begin, mask_a_w.data(), win_a, 0, win_a, a_ch, 1,
                            window::LatentLayout::t_c);
          stage.upload(d_clean_aud, clean_a_w.data(), win_a_elems * sizeof(float), stream);
          stage.upload(d_mask_aud, mask_a_w.data(), win_a_elems * sizeof(float), stream);
        }

        for (int t = 0; t < win_t; ++t) {
          const bool locked = !req.pinned_lat_frames.empty() &&
                              req.pinned_lat_frames[static_cast<std::size_t>(sp.video_begin + t)] != 0u;
          std::fill_n(raw_t_h.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(hw), hw,
                      locked ? 0.0f : sv);
        }
        if (win_a > 0) {
          std::fill_n(raw_t_h.data() + win_n_video, win_a, req.has_forced_audio ? 0.0f : sa);
        }
        std::fill_n(raw_t_h.data() + win_n_video + win_a, pw.mperm.total_rows - win_n_video - win_a, 0.0f);
        stage.upload(d_raw_t, raw_t_h.data(), static_cast<std::size_t>(pw.mperm.total_rows) * sizeof(float), stream);

        tela::magi2::ops::patchify_video(d_vid_lat, d_vid_rows, v_ch, win_t, req.lat_h, req.lat_w, v_ch, stream);
        const bool use_ref_aud = pw.n_ref_audio > 0;
        if (use_ref_aud && win_a_elems > 0u) {
          CUDA_CHECK(cudaMemcpyAsync(d_aud_rows, d_aud_lat, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                     stream));
        }

        ForwardInput fwd{};
        fwd.video_rows_f32 = d_vid_rows;
        fwd.audio_rows_f32 = use_ref_aud ? d_aud_rows : d_aud_lat;
        fwd.text_rows_bf16 = d_text;
        fwd.coords_f32 = d_coords;
        fwd.raw_t_f32 = d_raw_t;
        fwd.perm = d_perm;
        fwd.inv_perm = d_inv_perm;
        fwd.video_out_f32 = d_v_vid_rows;
        fwd.audio_out_f32 = use_ref_aud ? d_v_aud_rows : d_v_aud_lat;
        fwd.total_rows = pw.mperm.total_rows;
        fwd.valid_rows = pw.mperm.total_rows;
        fwd.main_video_rows = win_n_video;
        fwd.sizes = pw.mperm.sizes;
        fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
        fwd.sigma = sv;
        fwd.spark_enabled = req.spark;
        fwd.spark_topk = req.spark_topk;
        fwd.is_window_rope_global = req.is_window_rope_global;
        fwd.window_rope_origin = sp.rope_origin;
        req.dit->forward(fwd, stream);

        tela::magi2::ops::unpatchify_video(d_v_vid_rows, d_v_vid_lat, v_ch, win_t, req.lat_h, req.lat_w, v_ch, stream);
        model::steps::velocity_to_x0(d_vid_lat, d_v_vid_lat, has_base_v_mask ? d_clean_vid : nullptr,
                                     has_base_v_mask ? d_mask_vid : nullptr, win_v_elems, sv, stream);
        stage.download(x0_v_w.data(), d_v_vid_lat, win_v_elems * sizeof(float), stream);

        if (win_a_elems > 0u) {
          if (use_ref_aud) {
            CUDA_CHECK(cudaMemcpyAsync(d_v_aud_lat, d_v_aud_rows, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                       stream));
          }
          model::steps::velocity_to_x0(d_aud_lat, d_v_aud_lat, has_base_a_mask ? d_clean_aud : nullptr,
                                       has_base_a_mask ? d_mask_aud : nullptr, win_a_elems, sa, stream);
          stage.download(x0_a_w.data(), d_v_aud_lat, win_a_elems * sizeof(float), stream);
        }

        window::accum_span(x0_v_w.data(), win_t, sp.video_begin, sp.video_weights, acc_x0_v.data(), req.lat_t, v_ch, hw,
                           window::LatentLayout::c_t_hw);
        if (win_a > 0) {
          window::accum_span(x0_a_w.data(), win_a, sp.audio_begin, sp.audio_weights, acc_x0_a.data(), req.n_audio, a_ch,
                             1, window::LatentLayout::t_c);
        }

        if (wi > 0u) {
          const window::Span& prev_sp = req.plan->windows[wi - 1u];
          const double ov = window::overlap_rel_l1(prev_x0_v_w.data(), prev_sp.video_begin, prev_sp.video_len,
                                                   x0_v_w.data(), sp.video_begin, sp.video_len, v_ch, hw,
                                                   window::LatentLayout::c_t_hw);
          if (std::isfinite(ov)) max_ov_l1 = std::max(max_ov_l1, ov);
        }
        prev_x0_v_w.swap(x0_v_w);
      }

      window::normalize_accum(acc_x0_v.data(), req.lat_t, wsum_v, v_ch, hw, window::LatentLayout::c_t_hw);
      if (win_a > 0) {
        window::normalize_accum(acc_x0_a.data(), req.n_audio, wsum_a, a_ch, 1, window::LatentLayout::t_c);
      }

      const model::StepCoeffs cv = model::step_coeffs(model::Sampler::euler, req.sched.video_ts, step, req.shift);
      if (!req.has_dub) {
        for (std::size_t i = 0; i < total_v_elems; ++i) {
          if (has_base_v_mask && req.mask_vid[i] <= 0.0f) {
            x_v_global[i] = req.clean_vid[i];
          } else {
            x_v_global[i] = cv.c_x * x_v_global[i] + cv.w0 * acc_x0_v[i];
          }
        }
      }
      if (win_a > 0 && !req.has_forced_audio) {
        const model::StepCoeffs ca =
            model::step_coeffs(model::Sampler::euler, req.sched.audio_ts, step, req.audio_shift);
        for (std::size_t i = 0; i < total_a_elems; ++i) {
          if (has_base_a_mask && req.mask_aud[i] <= 0.0f) {
            x_a_global[i] = req.clean_aud[i];
          } else {
            x_a_global[i] = ca.c_x * x_a_global[i] + ca.w0 * acc_x0_a[i];
          }
        }
      }

      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
      result.step_ms.push_back(ms);
      result.overlap_rel_l1.push_back(max_ov_l1);
      log("window", std::format("step={}/{} overlap_rel_l1={:.5f} ms={:.1f}", step + 1, eff_steps, max_ov_l1, ms));
      if (on_step) on_step(step, eff_steps, ms);
    }
  }

  result.video = std::move(x_v_global);
  result.audio = std::move(x_a_global);
  return result;
}

}  // namespace tela::models::magi2

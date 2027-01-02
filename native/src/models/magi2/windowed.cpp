#include "models/magi2/windowed.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/pinned_uploader.h"
#include "gpu/memory_plan.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/sampling.h"
#include "models/magi2/vram_plan.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <vector>

namespace tela::models::magi2 {
namespace {

using Clock = std::chrono::steady_clock;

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

void build_carry_only_video_mask(float* carry_mask, const float* base_mask, std::span<const std::uint8_t> pinned_frames,
                                 int video_begin, int win_t, int hw, int channels, window::PinSpan pin) {
  std::fill_n(carry_mask, static_cast<std::size_t>(channels) * static_cast<std::size_t>(win_t) * static_cast<std::size_t>(hw),
              1.0f);
  if (pin.empty()) return;
  for (int t = pin.begin; t < pin.end; ++t) {
    if (!pinned_frames.empty() && pinned_frames[static_cast<std::size_t>(video_begin + t)] != 0u) continue;
    for (int c = 0; c < channels; ++c) {
      const std::size_t off =
          (static_cast<std::size_t>(c) * static_cast<std::size_t>(win_t) + static_cast<std::size_t>(t)) *
          static_cast<std::size_t>(hw);
      for (int p = 0; p < hw; ++p) {
        const std::size_t idx = off + static_cast<std::size_t>(p);
        if (base_mask == nullptr || base_mask[idx] > 0.0f) carry_mask[idx] = 0.0f;
      }
    }
  }
}

void copy_carry_preserving_base(const float* carry_global, int total_t, int src_begin, float* clean_w,
                                const float* base_mask, int win_t, int dst_begin, int len, int channels, int hw) {
  if (len <= 0) return;
  if (base_mask == nullptr) {
    window::copy_span(carry_global, total_t, src_begin, clean_w, win_t, dst_begin, len, channels, hw,
                      window::LatentLayout::c_t_hw);
    return;
  }
  const std::size_t hw_sz = static_cast<std::size_t>(hw);
  for (int c = 0; c < channels; ++c) {
    for (int k = 0; k < len; ++k) {
      const std::size_t src_off =
          (static_cast<std::size_t>(c) * static_cast<std::size_t>(total_t) + static_cast<std::size_t>(src_begin + k)) *
          hw_sz;
      const std::size_t dst_off =
          (static_cast<std::size_t>(c) * static_cast<std::size_t>(win_t) + static_cast<std::size_t>(dst_begin + k)) *
          hw_sz;
      for (std::size_t p = 0; p < hw_sz; ++p) {
        if (base_mask[dst_off + p] > 0.0f) clean_w[dst_off + p] = carry_global[src_off + p];
      }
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

std::vector<WindowRefSlice> slice_window_refs(std::size_t num_windows, std::span<const std::uint64_t> pic_masks,
                                              std::span<const std::uint64_t> vid_masks, const RefCoordSpecs& ref_specs,
                                              std::span<const float> ref_vid_rows, std::span<const float> ref_aud_rows,
                                              int video_channels, int audio_channels) {
  TELA_CHECK(pic_masks.size() == ref_specs.image_hw.size(), "magi2 windowed: pic mask count mismatch");
  TELA_CHECK(vid_masks.size() == ref_specs.video_thw.size(), "magi2 windowed: vid mask count mismatch");
  TELA_CHECK(ref_specs.audio_lengths.size() == ref_specs.audio_parents.size(),
             "magi2 windowed: ref audio spec count mismatch");

  std::vector<std::size_t> pic_offsets(pic_masks.size(), 0u);
  std::vector<std::size_t> pic_sizes(pic_masks.size(), 0u);
  std::size_t cur_v_off = 0u;
  for (std::size_t i = 0; i < pic_masks.size(); ++i) {
    pic_offsets[i] = cur_v_off;
    const std::size_t sz = checked::mul(
        checked::mul(static_cast<std::size_t>(ref_specs.image_hw[i][0]),
                     static_cast<std::size_t>(ref_specs.image_hw[i][1])),
        static_cast<std::size_t>(video_channels));
    pic_sizes[i] = sz;
    cur_v_off = checked::add(cur_v_off, sz);
  }
  std::vector<std::size_t> vid_offsets(vid_masks.size(), 0u);
  std::vector<std::size_t> vid_sizes(vid_masks.size(), 0u);
  for (std::size_t i = 0; i < vid_masks.size(); ++i) {
    vid_offsets[i] = cur_v_off;
    const std::size_t sz = checked::mul(
        checked::mul(static_cast<std::size_t>(ref_specs.video_thw[i][0]),
                     checked::mul(static_cast<std::size_t>(ref_specs.video_thw[i][1]),
                                  static_cast<std::size_t>(ref_specs.video_thw[i][2]))),
        static_cast<std::size_t>(video_channels));
    vid_sizes[i] = sz;
    cur_v_off = checked::add(cur_v_off, sz);
  }
  TELA_CHECK(cur_v_off == ref_vid_rows.size(), "magi2 windowed: ref_vid_rows size mismatch");

  std::vector<std::size_t> aud_offsets(ref_specs.audio_lengths.size(), 0u);
  std::vector<std::size_t> aud_sizes(ref_specs.audio_lengths.size(), 0u);
  std::size_t cur_a_off = 0u;
  for (std::size_t i = 0; i < ref_specs.audio_lengths.size(); ++i) {
    aud_offsets[i] = cur_a_off;
    const std::size_t sz = checked::mul(static_cast<std::size_t>(ref_specs.audio_lengths[i]),
                                        static_cast<std::size_t>(audio_channels));
    aud_sizes[i] = sz;
    cur_a_off = checked::add(cur_a_off, sz);
  }
  TELA_CHECK(cur_a_off == ref_aud_rows.size(), "magi2 windowed: ref_aud_rows size mismatch");

  std::vector<WindowRefSlice> slices(num_windows);
  for (std::size_t wi = 0; wi < num_windows; ++wi) {
    const int wi_i = static_cast<int>(wi);
    WindowRefSlice& dst = slices[wi];
    std::vector<int> vid_remap(vid_masks.size(), -1);
    for (std::size_t i = 0; i < pic_masks.size(); ++i) {
      if (!window::scope_includes(pic_masks[i], wi_i)) continue;
      dst.pic_indices.push_back(i);
      dst.ref_specs.image_hw.push_back(ref_specs.image_hw[i]);
      dst.ref_vid_rows.insert(dst.ref_vid_rows.end(),
                              ref_vid_rows.begin() + static_cast<std::ptrdiff_t>(pic_offsets[i]),
                              ref_vid_rows.begin() + static_cast<std::ptrdiff_t>(pic_offsets[i] + pic_sizes[i]));
    }
    for (std::size_t i = 0; i < vid_masks.size(); ++i) {
      if (!window::scope_includes(vid_masks[i], wi_i)) continue;
      vid_remap[i] = static_cast<int>(dst.vid_indices.size());
      dst.vid_indices.push_back(i);
      dst.ref_specs.video_thw.push_back(ref_specs.video_thw[i]);
      dst.ref_vid_rows.insert(dst.ref_vid_rows.end(),
                              ref_vid_rows.begin() + static_cast<std::ptrdiff_t>(vid_offsets[i]),
                              ref_vid_rows.begin() + static_cast<std::ptrdiff_t>(vid_offsets[i] + vid_sizes[i]));
    }
    for (std::size_t i = 0; i < ref_specs.audio_lengths.size(); ++i) {
      const int parent = ref_specs.audio_parents[i];
      if (parent >= 0 && vid_remap[static_cast<std::size_t>(parent)] < 0) continue;
      dst.ref_specs.audio_lengths.push_back(ref_specs.audio_lengths[i]);
      dst.ref_specs.audio_parents.push_back(parent >= 0 ? vid_remap[static_cast<std::size_t>(parent)] : -1);
      dst.ref_aud_rows.insert(dst.ref_aud_rows.end(),
                              ref_aud_rows.begin() + static_cast<std::ptrdiff_t>(aud_offsets[i]),
                              ref_aud_rows.begin() + static_cast<std::ptrdiff_t>(aud_offsets[i] + aud_sizes[i]));
    }
  }
  return slices;
}

WindowedSamplingResult run_windowed_sampling(const WindowedSamplingRequest& req, Arena& step_arena,
                                             Arena& sampler_arena, PinnedUploader& stage,
                                             FunctionRef<void(int step, int steps, double step_ms)> on_step,
                                             cudaStream_t stream) {
  TELA_CHECK(req.dit != nullptr && req.cfg != nullptr && req.plan != nullptr && req.quantum != nullptr,
             "magi2 windowed: null required pointer");
  TELA_CHECK(req.plan->is_windowed(), "magi2 windowed: plan must have > 1 windows");
  TELA_CHECK(req.windows.size() == req.plan->windows.size(), "magi2 windowed: window input count mismatch");
  TELA_CHECK(req.sched.video_ts.size() >= 2u && req.sched.audio_ts.size() == req.sched.video_ts.size(),
             "magi2 windowed: invalid dual-shift schedule");
  TELA_CHECK(std::isfinite(req.prefix_noise_aug) && req.prefix_noise_aug >= 0.0f && req.prefix_noise_aug <= 0.5f,
             "magi2 windowed: prefix_noise_aug must be finite and in [0, 0.5]");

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
  const bool has_base_v_mask = !req.clean_vid.empty() && !req.mask_vid.empty();
  const bool has_base_a_mask = !req.clean_aud.empty() && !req.mask_aud.empty();
  const bool need_prefix_aug = (seq_steps > 0 && req.prefix_noise_aug > 0.0f);
  const bool need_v_mask_buf = (seq_steps > 0 || has_base_v_mask);
  const bool need_a_mask_buf = (req.n_audio > 0) && (seq_steps > 0 || has_base_a_mask);

  const std::size_t num_windows = req.plan->windows.size();
  const int win_t = req.plan->windows[0].video_len;
  const int win_a = req.plan->windows[0].audio_len;
  const int win_n_video = checked::narrow<int>(checked::mul(static_cast<std::size_t>(win_t), static_cast<std::size_t>(hw)));
  const std::size_t win_v_elems = checked::mul(static_cast<std::size_t>(v_ch), static_cast<std::size_t>(win_n_video));
  const std::size_t win_a_elems = checked::mul(static_cast<std::size_t>(win_a), static_cast<std::size_t>(a_ch));

  std::vector<PreparedWindow> prep(num_windows);
  int max_total_rows = 0;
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

    max_total_rows = std::max(max_total_rows, pw.mperm.total_rows);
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
      max_total_rows = std::max(max_total_rows, pw.mperm_uncond.total_rows);
      max_uncond_text_elems = std::max(max_uncond_text_elems, wi_in.uncond_text_feats.size());
    }
  }

  const StepArenaSpec arena_spec = build_step_arena_spec(StepArenaParams{
      .vid_elems = win_v_elems,
      .vid_all_elems = max_vid_all_elems,
      .aud_elems = win_a_elems,
      .aud_all_elems = max_aud_all_elems,
      .text_bf16_elems = max_text_elems,
      .cond_rows = static_cast<std::size_t>(max_total_rows),
      .max_total_rows = static_cast<std::size_t>(max_total_rows),
      .is_windowed = true,
      .need_prefix_aug = need_prefix_aug,
      .need_uncond = need_uncond,
      .uncond_text_bf16_elems = max_uncond_text_elems,
      .uncond_rows = static_cast<std::size_t>(max_total_rows),
      .need_v_mask = need_v_mask_buf,
      .need_a_mask = need_a_mask_buf,
  });
  const StepArenaLayout lay = plan_step_arena(arena_spec);
  step_arena.ensure(lay.total_bytes);

  auto* d_vid_lat = reinterpret_cast<float*>(step_arena.at(lay.vid_lat));
  auto* d_vid_eval = need_prefix_aug ? reinterpret_cast<float*>(step_arena.at(lay.vid_eval)) : nullptr;
  auto* d_noise_vid = need_prefix_aug ? reinterpret_cast<float*>(step_arena.at(lay.noise_vid)) : nullptr;
  auto* d_carry_mask_vid = need_prefix_aug ? reinterpret_cast<float*>(step_arena.at(lay.carry_mask_vid)) : nullptr;
  auto* d_vid_rows = reinterpret_cast<float*>(step_arena.at(lay.vid_rows));
  auto* d_v_vid_rows = reinterpret_cast<float*>(step_arena.at(lay.v_vid_rows));
  auto* d_v_vid_lat = reinterpret_cast<float*>(step_arena.at(lay.v_vid_lat));
  auto* d_aud_lat = win_a_elems > 0u ? reinterpret_cast<float*>(step_arena.at(lay.aud_lat)) : nullptr;
  auto* d_aud_rows = max_aud_all_elems > 0u ? reinterpret_cast<float*>(step_arena.at(lay.aud_rows)) : nullptr;
  auto* d_v_aud_rows = max_aud_all_elems > 0u ? reinterpret_cast<float*>(step_arena.at(lay.v_aud_rows)) : nullptr;
  auto* d_v_aud_lat = win_a_elems > 0u ? reinterpret_cast<float*>(step_arena.at(lay.v_aud_lat)) : nullptr;
  auto* d_text = max_text_elems > 0u ? reinterpret_cast<__nv_bfloat16*>(step_arena.at(lay.text)) : nullptr;
  auto* d_coords = reinterpret_cast<float*>(step_arena.at(lay.coords));
  auto* d_raw_t = reinterpret_cast<float*>(step_arena.at(lay.raw_t));
  auto* d_perm = reinterpret_cast<std::int32_t*>(step_arena.at(lay.perm));
  auto* d_inv_perm = reinterpret_cast<std::int32_t*>(step_arena.at(lay.inv_perm));
  auto* d_uncond_text = (need_uncond && max_uncond_text_elems > 0u)
                            ? reinterpret_cast<__nv_bfloat16*>(step_arena.at(lay.uncond_text))
                            : nullptr;
  auto* d_uncond_coords = need_uncond ? reinterpret_cast<float*>(step_arena.at(lay.uncond_coords)) : nullptr;
  auto* d_uncond_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena.at(lay.uncond_perm)) : nullptr;
  auto* d_uncond_inv_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena.at(lay.uncond_inv_perm)) : nullptr;
  auto* d_clean_vid = need_v_mask_buf ? reinterpret_cast<float*>(step_arena.at(lay.clean_vid)) : nullptr;
  auto* d_mask_vid = need_v_mask_buf ? reinterpret_cast<float*>(step_arena.at(lay.mask_vid)) : nullptr;
  auto* d_clean_aud = need_a_mask_buf ? reinterpret_cast<float*>(step_arena.at(lay.clean_aud)) : nullptr;
  auto* d_mask_aud = need_a_mask_buf ? reinterpret_cast<float*>(step_arena.at(lay.mask_aud)) : nullptr;

  const bool want_spark_any =
      (req.attention.variant == plan::Variant::spark && req.attention.topk > 0.0f && req.attention.topk < 1.0f);
  const int qkv_chunk_rows = resolve_qkv_chunk_rows(req.attention, 0);
  if (want_spark_any && max_total_rows < req.attention.min_rows) {
    log("plan", "spark_skipped=dense rows=" + std::to_string(max_total_rows) +
                    " min_rows=" + std::to_string(req.attention.min_rows));
  }
  std::vector<std::pair<int, std::array<int, 3>>> ws_shapes;
  auto add_ws_shape = [&](int rows, std::array<int, 3> sz) {
    for (const auto& s : ws_shapes) {
      if (s.first == rows && s.second == sz) return;
    }
    ws_shapes.emplace_back(rows, sz);
  };
  for (const PreparedWindow& pw : prep) {
    add_ws_shape(pw.mperm.total_rows, pw.mperm.sizes);
    if (need_uncond) add_ws_shape(pw.mperm_uncond.total_rows, pw.mperm_uncond.sizes);
  }
  std::stable_sort(ws_shapes.begin(), ws_shapes.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  WorkspacePlan active_ws_plan = req.workspace_plan;
  for (const auto& [rows, sz] : ws_shapes) {
    const bool shape_spark = want_spark_any && rows >= req.attention.min_rows;
    req.dit->prepare_workspace(rows, rows, sz, shape_spark, 0, qkv_chunk_rows, active_ws_plan);
    active_ws_plan = WorkspacePlan{
        req.dit->moe_token_chunk(),
        req.dit->ring_slots(),
        req.dit->allow_w2_hoist(),
    };
  }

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

  auto run_dit_step = [&](const PreparedWindow& pw, const window::Span& sp, window::PinSpan pin_v,
                          window::PinSpan pin_a, bool is_uncond, const float* x_vid_src, const float* x_aud_src,
                          float* v_vid_out, float* v_aud_out, float sigma_v, int step_idx, int step_count,
                          std::uint64_t skip_layer_mask) {
    const int cur_total_rows = is_uncond ? pw.mperm_uncond.total_rows : pw.mperm.total_rows;
    const std::array<int, 3> cur_sizes = is_uncond ? pw.mperm_uncond.sizes : pw.mperm.sizes;
    tela::magi2::ops::patchify_video(x_vid_src, d_vid_rows, v_ch, win_t, req.lat_h, req.lat_w, v_ch, stream);
    const bool use_ref_aud = !is_uncond && pw.n_ref_audio > 0;
    if (use_ref_aud && win_a_elems > 0u) {
      CUDA_CHECK(cudaMemcpyAsync(d_aud_rows, x_aud_src, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    ForwardInput fwd{};
    fwd.video_rows_f32 = d_vid_rows;
    fwd.audio_rows_f32 = use_ref_aud ? d_aud_rows : x_aud_src;
    fwd.text_rows_bf16 = is_uncond ? d_uncond_text : d_text;
    fwd.coords_f32 = is_uncond ? d_uncond_coords : d_coords;
    fwd.raw_t_f32 = d_raw_t;
    fwd.perm = is_uncond ? d_uncond_perm : d_perm;
    fwd.inv_perm = is_uncond ? d_uncond_inv_perm : d_inv_perm;
    fwd.video_out_f32 = d_v_vid_rows;
    fwd.audio_out_f32 = use_ref_aud ? d_v_aud_rows : v_aud_out;
    fwd.total_rows = cur_total_rows;
    fwd.valid_rows = cur_total_rows;
    fwd.main_video_rows = win_n_video;
    fwd.main_audio_rows = win_a;
    fwd.sizes = cur_sizes;
    fwd.video_grid = {win_t, req.lat_h, req.lat_w};
    fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
    fwd.sigma = sigma_v;
    fwd.step = step_idx;
    fwd.steps = step_count;
    fwd.spark_enabled = spark_active_for_step(req.attention, step_idx, step_count, cur_total_rows);
    fwd.spark_topk = req.attention.topk;
    fwd.qkv_chunk = qkv_chunk_rows;
    fwd.skip_layer_mask = skip_layer_mask;
    fwd.is_window_rope_global = req.is_window_rope_global;
    fwd.window_rope_origin = req.is_window_rope_global ? sp.rope_origin : 0.0;
    fwd.pin_video_begin = pin_v.begin;
    fwd.pin_video_end = pin_v.end;
    fwd.pin_audio_begin = pin_a.begin;
    fwd.pin_audio_end = pin_a.end;
    req.dit->forward(fwd, stream);

    tela::magi2::ops::unpatchify_video(d_v_vid_rows, v_vid_out, v_ch, win_t, req.lat_h, req.lat_w, v_ch, stream);
    if (use_ref_aud && win_a_elems > 0u) {
      CUDA_CHECK(cudaMemcpyAsync(v_aud_out, d_v_aud_rows, win_a_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                                 stream));
    }
  };

  const std::size_t host_global_bytes =
      checked::mul(std::size_t(3), checked::mul(checked::add(total_v_elems, total_a_elems), sizeof(float)));
  const std::size_t host_phase1_bytes =
      (seq_steps > 0)
          ? checked::mul(checked::add(checked::mul(need_prefix_aug ? std::size_t(6) : std::size_t(4), win_v_elems),
                                      checked::mul(std::size_t(4), win_a_elems)),
                         sizeof(float))
          : 0u;
  const std::size_t host_phase2_bytes =
      (seq_steps < eff_steps)
          ? checked::mul(
                checked::add(checked::add(total_v_elems, total_a_elems),
                             checked::add(checked::mul(has_base_v_mask ? std::size_t(5) : std::size_t(3), win_v_elems),
                                          checked::mul(has_base_a_mask ? std::size_t(4) : std::size_t(2), win_a_elems))),
                sizeof(float))
          : 0u;
  gpu::require_host_memory(checked::add(host_global_bytes, std::max(host_phase1_bytes, host_phase2_bytes)),
                           "magi2 windowed latents");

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

  WindowedSamplingResult result{};
  result.step_ms.reserve(static_cast<std::size_t>(eff_steps));

  if (seq_steps > 0) {
    Schedule seq_sched{};
    seq_sched.video_ts.assign(req.sched.video_ts.begin(), req.sched.video_ts.begin() + seq_steps + 1);
    seq_sched.audio_ts.assign(req.sched.audio_ts.begin(), req.sched.audio_ts.begin() + seq_steps + 1);

    std::vector<float> x_v_w(win_v_elems, 0.0f);
    std::vector<float> x_a_w(win_a_elems, 0.0f);
    std::vector<float> noise_v_w(need_prefix_aug ? win_v_elems : 0u, 0.0f);
    std::vector<float> carry_mask_v_w(need_prefix_aug ? win_v_elems : 0u, 1.0f);
    std::vector<float> clean_v_w(win_v_elems, 0.0f);
    std::vector<float> mask_v_w(win_v_elems, 1.0f);
    std::vector<float> clean_a_w(win_a_elems, 0.0f);
    std::vector<float> mask_a_w(win_a_elems, 1.0f);
    std::vector<float> last_x0_v_w(win_v_elems, 0.0f);
    std::vector<float> last_x0_a_w(win_a_elems, 0.0f);

    std::vector<double> phase1_step_ms(static_cast<std::size_t>(seq_steps), 0.0);
    int completed_phase1_work = 0;
    const int total_phase1_work = static_cast<int>(num_windows) * seq_steps;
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

      if (need_prefix_aug && !pin_v.empty()) {
        window::copy_span(req.init_vid_noise.data(), req.lat_t, sp.video_begin, noise_v_w.data(), win_t, 0, win_t, v_ch,
                          hw, window::LatentLayout::c_t_hw);
        build_carry_only_video_mask(carry_mask_v_w.data(), has_base_v_mask ? mask_v_w.data() : nullptr,
                                    req.pinned_lat_frames, sp.video_begin, win_t, hw, v_ch, pin_v);
        stage.upload(d_noise_vid, noise_v_w.data(), win_v_elems * sizeof(float), stream);
        stage.upload(d_carry_mask_vid, carry_mask_v_w.data(), win_v_elems * sizeof(float), stream);
      }

      if (!pin_v.empty()) {
        copy_carry_preserving_base(carry_v_global.data(), req.lat_t, sp.video_begin + pin_v.begin, clean_v_w.data(),
                                   has_base_v_mask ? mask_v_w.data() : nullptr, win_t, pin_v.begin, pin_v.len(), v_ch,
                                   hw);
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
        const float sigma_pin =
            (need_prefix_aug && !pin_v.empty()) ? std::min(req.prefix_noise_aug, ev.sigma_v) : 0.0f;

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
        if (need_prefix_aug && !pin_v.empty() && sigma_pin > 0.0f) {
          model::steps::mask_input(ev.x_vid, d_noise_vid, d_clean_vid, d_carry_mask_vid, d_vid_eval, win_v_elems,
                                   win_v_elems, 1.0f - sigma_pin, 1.0f, stream);
          x_vid_src = d_vid_eval;
        }

        run_dit_step(pw, sp, pin_v, pin_a, is_uncond, x_vid_src, ev.x_aud, ev.v_vid_out, ev.v_aud_out, ev.sigma_v,
                     ev.step, eff_steps, ev.skip_layer_mask);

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
        if (step >= 0 && step < seq_steps) phase1_step_ms[static_cast<std::size_t>(step)] += ms;
        ++completed_phase1_work;
        if (on_step) {
          const int reported_step =
              std::min(seq_steps - 1, (completed_phase1_work * seq_steps - 1) / total_phase1_work);
          on_step(reported_step, eff_steps, ms);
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
      sreq.step_cache = (seq_steps == eff_steps) ? req.attention : plan::Settings{};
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

    result.step_ms.insert(result.step_ms.end(), phase1_step_ms.begin(), phase1_step_ms.end());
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
    std::vector<float> clean_v_w(has_base_v_mask ? win_v_elems : 0u, 0.0f);
    std::vector<float> mask_v_w(has_base_v_mask ? win_v_elems : 0u, 1.0f);
    std::vector<float> clean_a_w(has_base_a_mask ? win_a_elems : 0u, 0.0f);
    std::vector<float> mask_a_w(has_base_a_mask ? win_a_elems : 0u, 1.0f);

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

        run_dit_step(pw, sp, {}, {}, false, d_vid_lat, d_aud_lat, d_v_vid_lat, d_v_aud_lat, sv, step, eff_steps, 0u);

        model::steps::velocity_to_x0(d_vid_lat, d_v_vid_lat, has_base_v_mask ? d_clean_vid : nullptr,
                                     has_base_v_mask ? d_mask_vid : nullptr, win_v_elems, sv, stream);
        stage.download(x0_v_w.data(), d_v_vid_lat, win_v_elems * sizeof(float), stream);

        if (win_a_elems > 0u) {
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

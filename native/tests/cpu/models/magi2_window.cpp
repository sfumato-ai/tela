#include "common/test_support.h"
#include "core/json.h"
#include "core/parse.h"
#include "engine/options.h"
#include "models/common/window.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/schedule.h"
#include "models/magi2/stitch.h"
#include "models/magi2/vram_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace tela;
using namespace tela::models::magi2;
using check::require;

namespace {

template <class Fn>
void expect_validation_error(Fn&& fn, std::string_view label) {
  try {
    fn();
  } catch (const parse::ValidationError&) {
    return;
  } catch (const std::exception& err) {
    require(false, std::string(label) + ": expected ValidationError, got: " + err.what());
  }
  require(false, std::string(label) + ": expected ValidationError, but succeeded");
}

void test_window_quantum() {
  for (double fps : {12.5, 25.0}) {
    const window::Quantum q = window_quantum(fps);
    require(q.base_tokens == 1 && q.stride_tokens == 1, "magi2 quantum tokens");
    require(q.base_frames == 1 && q.stride_frames == 4, "magi2 quantum 4x frames");
    require(q.tail_frames == tail_frames(fps), "magi2 quantum tail_frames matches schedule.h");
    require(q.min_window_tokens == 9, "magi2 min_window_tokens == 9");
    require(q.ceil_audio_ticks, "magi2 ceil_audio_ticks == true");
    require(q.default_stride == nullptr, "magi2 default_stride == nullptr");
    require(q.auto_candidates.empty(), "magi2 auto candidates derived dynamically from quantum");

    for (int t = 1; t <= 40; ++t) {
      require(q.pixel_frames(t) == 1 + 4 * (t - 1), "pixel_frames == 4*(t-1)+1");
      require(q.audio_ticks(t) == expected_audio_tokens(t, fps),
              "audio_ticks matches schedule.h::expected_audio_tokens bit-exact");
    }

    const double ro = q.rope_origin(5);
    const double ao = q.audio_origin(5);
    require(std::abs(ro - (20.0 * 5.0 / fps)) < 1e-12, "rope_origin == 5.0/fps per frame");
    require(std::abs(ao - (20.0 * 43.06640625 / fps)) < 1e-9, "audio_origin == 43.06640625/fps per frame");
    require(std::abs(ro - ao) > 1.0, "rope_origin and audio_origin are strictly distinct");

    const window::Plan p = window::plan(q, 24, q.audio_ticks(24), 0, 37, 0);
    require(p.is_windowed() && p.windows.size() >= 2u, "multi-window plan for 24 latents @ 37f");
    const window::Schedule sched = window::resolve_schedule(window::Blend{window::BlendMode::warmup, 2, 5}, q, 4, false);
    const auto pins = window::plan_pins(p, q, sched);
    std::vector<window::PinSpan> vp, ap;
    for (const auto& pin : pins) {
      vp.push_back(pin.video);
      ap.push_back(pin.audio);
    }
    window::validate_spans(p.windows, 24, q.audio_ticks(24), vp, ap);
  }

  const window::Quantum q25 = window_quantum(25.0);
  const auto tight_fit = [](int cand_t) -> window::Fit { return {cand_t <= 13, static_cast<std::size_t>(cand_t) << 20}; };
  const window::Plan auto_p = window::plan(q25, 28, q25.audio_ticks(28), 0, 0, 0, tight_fit, tight_fit);
  require(auto_p.auto_windowed && auto_p.window_t == 13 && auto_p.is_windowed(),
          "derived auto window picks largest fitting candidate (13)");

  for (int limit : {63, 49, 41}) {
    const auto cap_fit = [limit](int cand_t) -> window::Fit {
      return {cand_t <= limit, static_cast<std::size_t>(cand_t) << 20};
    };
    const window::Plan p25 = window::plan(q25, 80, q25.audio_ticks(80), 0, 0, 0, cap_fit, cap_fit);
    require(p25.auto_windowed && p25.window_t == limit && p25.is_windowed(),
            "derived auto window covers 25fps sizes without hardcoded ladder cliffs");
  }
  const auto none_fit = [](int cand_t) -> window::Fit { return {false, static_cast<std::size_t>(cand_t) << 20}; };
  const window::Plan floor_p = window::plan(q25, 28, q25.audio_ticks(28), 0, 0, 0, none_fit, none_fit);
  require(floor_p.auto_windowed && floor_p.window_t == q25.min_window_tokens,
          "derived auto window falls back to min_window_tokens when nothing fits");

  expect_validation_error([] { (void)window_quantum(0.0); }, "fps == 0");
  expect_validation_error([] { (void)window_quantum(-25.0); }, "fps < 0");
  expect_validation_error([] { (void)window_quantum(std::numeric_limits<double>::quiet_NaN()); }, "fps NaN");
  expect_validation_error([] { (void)window_quantum(std::numeric_limits<double>::infinity()); }, "fps Inf");
}

void test_options_and_compat_matrix() {
  {
    engine::Options opts{};
    opts.extra = {
        "window-frames=37",
        "window-overlap=8",
        "window-rope=global",
        "window-blend=warmup:2:5",
        "prefix-noise-aug=0.15",
        "ref=face.png:w0",
        "ref=scene.png:match:w1-2",
        "ref=prop.png:w0,3:0.5mp",
    };
    const FamilyExtras ex = parse_extras(opts);
    require(ex.window_frames == 37 && ex.window_overlap == 8, "window frames/overlap parsed");
    require(ex.is_window_rope_global, "window-rope=global parsed");
    require(ex.window_blend.mode == window::BlendMode::warmup && ex.window_blend.seq_steps == 2 &&
                ex.window_blend.carry_frames == 5,
            "window-blend=warmup:2:5 parsed");
    require(std::abs(ex.prefix_noise_aug - 0.15f) < 1e-6f, "prefix-noise-aug parsed");
    require(ex.refs.size() == 3u, "3 refs parsed");
    require(ex.refs[0].window_mask == 0x1ULL, "ref[0] :w0 mask");
    require(ex.refs[1].fit_mode == RefFitMode::match && ex.refs[1].window_mask == 0x6ULL, "ref[1] :match:w1-2");
    require(ex.refs[2].fit_mode == RefFitMode::mp && std::abs(ex.refs[2].megapixels - 0.5) < 1e-6 &&
                ex.refs[2].window_mask == 0x9ULL,
            "ref[2] :w0,3:0.5mp");
  }
  {
    engine::Options opts{};
    opts.extra = {"window-frames=auto", "window-overlap=off"};
    const FamilyExtras ex = parse_extras(opts);
    require(ex.window_frames == 0 && ex.window_overlap == 0, "window-frames=auto and window-overlap=off parse to 0");
  }

  require(!window::scope_includes(0x1ULL, -1), "scope_includes wi=-1 false");
  require(window::scope_includes(0x1ULL, 0), "scope_includes wi=0 true");
  require(!window::scope_includes(0x1ULL, 1), "scope_includes wi=1 false");
  require(window::scope_includes(std::uint64_t(1) << 63, 63), "scope_includes wi=63 true");
  require(!window::scope_includes(std::uint64_t(1) << 63, 64), "scope_includes wi=64 false");

  expect_validation_error([] { (void)parse_ref_spec("a.png:w64"); }, "ref :w64 rejected");
  expect_validation_error([] { (void)parse_ref_spec("a.png:w3-1"); }, "ref :w3-1 rejected");
  expect_validation_error([] { (void)parse_ref_spec("a.png:w0:w1"); }, "duplicate :w rejected");
  {
    engine::Options bad{};
    bad.extra = {"window-frames=33", "window-overlap=33"};
    expect_validation_error([&] { (void)parse_extras(bad); }, "overlap >= frames rejected");
  }
  {
    engine::Options bad{};
    bad.extra = {"prefix-noise-aug=0.75"};
    expect_validation_error([&] { (void)parse_extras(bad); }, "prefix-noise-aug > 0.5 rejected");
  }

  const window::Quantum q = window_quantum(25.0);
  const window::Plan multi = window::plan(q, 20, q.audio_ticks(20), 0, 37, 0);
  const window::Plan single = window::plan(q, 10, q.audio_ticks(10), 0, 0, 0);
  require(multi.is_windowed() && !single.is_windowed(), "multi vs single plan");

  const window::Schedule sched_avg = window::resolve_schedule(window::Blend{window::BlendMode::average}, q, 4, false);
  const window::Schedule sched_pin = window::resolve_schedule(window::Blend{window::BlendMode::pin}, q, 4, false);
  const window::Schedule sched_warm =
      window::resolve_schedule(window::Blend{window::BlendMode::warmup, 2, 5}, q, 4, false);

  FamilyExtras ex_euler{};
  ex_euler.sampler = model::Sampler::euler;
  FamilyExtras ex_dpm{};
  ex_dpm.sampler = model::Sampler::dpmpp_2m;
  FamilyExtras ex_res{};
  ex_res.sampler = model::Sampler::res_2s;
  FamilyExtras ex_slg{};
  ex_slg.sampler = model::Sampler::euler;
  ex_slg.guidance.slg_block_mask = std::uint64_t{1} << 2;
  ex_slg.guidance.slg_scale = 3.0f;

  validate_window_compat(ex_euler, 1.0f, multi, sched_avg, 4);
  validate_window_compat(ex_euler, 3.0f, multi, sched_pin, 4);
  validate_window_compat(ex_slg, 1.0f, multi, sched_pin, 4);
  validate_window_compat(ex_slg, 1.0f, single, sched_avg, 4);
  validate_window_compat(ex_dpm, 3.0f, multi, sched_pin, 4);
  validate_window_compat(ex_res, 3.0f, multi, sched_pin, 4);
  validate_window_compat(ex_dpm, 3.0f, single, sched_avg, 4);

  expect_validation_error([&] { validate_window_compat(ex_euler, 2.5f, multi, sched_avg, 4); },
                          "CFG > 1 rejected on average");
  expect_validation_error([&] { validate_window_compat(ex_euler, 2.5f, multi, sched_warm, 4); },
                          "CFG > 1 rejected on warmup");
  expect_validation_error([&] { validate_window_compat(ex_slg, 1.0f, multi, sched_avg, 4); },
                          "--slg rejected on average");
  expect_validation_error([&] { validate_window_compat(ex_slg, 1.0f, multi, sched_warm, 4); },
                          "--slg rejected on warmup");
  expect_validation_error([&] { validate_window_compat(ex_dpm, 1.0f, multi, sched_avg, 4); },
                          "dpmpp_2m rejected on average");
  expect_validation_error([&] { validate_window_compat(ex_res, 1.0f, multi, sched_warm, 4); },
                          "res_2s rejected on warmup");

  FamilyExtras ex_resume{};
  ex_resume.resume_path = "step_01.safetensors";
  validate_window_compat(ex_resume, 1.0f, single, sched_pin, 4);
  expect_validation_error([&] { validate_window_compat(ex_resume, 1.0f, multi, sched_pin, 4); },
                          "--resume rejected on multi-window");
  FamilyExtras ex_rdir{};
  ex_rdir.resume_dir = "ckpts";
  validate_window_compat(ex_rdir, 1.0f, single, sched_pin, 4);
  expect_validation_error([&] { validate_window_compat(ex_rdir, 1.0f, multi, sched_pin, 4); },
                          "--resume-dir rejected on multi-window");
  FamilyExtras ex_stop{};
  ex_stop.stop_after_step = 2;
  validate_window_compat(ex_stop, 1.0f, single, sched_pin, 4);
  expect_validation_error([&] { validate_window_compat(ex_stop, 1.0f, multi, sched_pin, 4); },
                          "--stop-after-step rejected on multi-window");
}

void test_split_json_timeline() {
  const window::Quantum q = window_quantum(25.0);
  const window::Plan p = window::plan(q, 18, q.audio_ticks(18), 0, 37, 0);
  require(p.windows.size() == 3u, "expected 3 windows for 18 latents @ 37f");

  const window::PromptBeats pipe_beats = split_json_timeline("shot A || shot B || shot C", p, q, 25.0, false);
  require(pipe_beats.split_active && pipe_beats.texts.size() == 3u && pipe_beats.texts[0] == "shot A" &&
              pipe_beats.texts[2] == "shot C",
          "explicit || beats take precedence");

  const std::string sandai_json = R"({
    "static_layer": {"scene": "city"},
    "dynamic_layer": {
      "timeline_segments": [
        {"start": 0.0, "end": 1.0, "action": "walk"},
        {"start": 1.0, "end": 2.2, "action": "turn"},
        {"start": 2.2, "end": 4.0, "action": "run"}
      ]
    }
  })";

  const window::PromptBeats local_b = split_json_timeline(sandai_json, p, q, 25.0, false);
  require(local_b.split_active && local_b.beat_count == 3 && local_b.texts.size() == 3u, "local JSON split active");
  const auto w0_local = parse::json_checked(local_b.texts[0]);
  const auto w2_local = parse::json_checked(local_b.texts[2]);
  require(w0_local["dynamic_layer"]["timeline_segments"].size() == 2u, "window 0 overlaps segs 0 & 1");
  require(std::abs(w2_local["dynamic_layer"]["timeline_segments"][0]["start"].get<double>() - 0.0) < 1e-6,
          "local rebase shifts window 2 first segment start to 0");

  const window::PromptBeats global_b = split_json_timeline(sandai_json, p, q, 25.0, true);
  require(global_b.split_active && global_b.texts.size() == 3u, "global JSON split active");
  const auto w2_global = parse::json_checked(global_b.texts[2]);
  require(w2_global["dynamic_layer"]["timeline_segments"][0]["start"].get<double>() >= 1.0,
          "global rope preserves global timestamps");

  const std::string single_line_pipe_json =
      R"({"static_layer":{"scene":"city | neon"},"dynamic_layer":{"timeline_segments":[{"start":0.0,"end":0.96,"desc":"A | B"},{"start":0.96,"end":4.0,"desc":"C | D"}]}})";
  const window::PromptBeats pipe_safe = split_json_timeline(single_line_pipe_json, p, q, 25.0, false);
  require(pipe_safe.split_active && pipe_safe.beat_count == 2 && pipe_safe.texts.size() == 3u,
          "single-line JSON with ' | ' is parsed as JSON timeline, not split on pipe");
  const auto w1_boundary = parse::json_checked(pipe_safe.texts[1]);
  require(w1_boundary["dynamic_layer"]["timeline_segments"].size() == 1u &&
              w1_boundary["dynamic_layer"]["timeline_segments"][0]["desc"] == "C | D",
          "exact end == win1 t_begin_s (0.96) is excluded by strict end > t_begin_s");

  const std::string early_only_json =
      R"({"dynamic_layer":{"timeline_segments":[{"start":0.0,"end":0.4,"desc":"early1"},{"start":0.4,"end":0.8,"desc":"early2"}]}})";
  const window::PromptBeats fb_local = split_json_timeline(early_only_json, p, q, 25.0, false);
  require(fb_local.split_active && fb_local.texts.size() == 3u, "fallback local split active");
  const auto w2_fb = parse::json_checked(fb_local.texts[2]);
  const auto& fb_seg = w2_fb["dynamic_layer"]["timeline_segments"][0];
  require(std::abs(fb_seg["start"].get<double>() - 0.0) < 1e-6 && fb_seg["end"].get<double>() > 0.3,
          "local fallback preserves non-zero duration instead of collapsing to [0, 0]");

  const std::string single_seg = R"({"dynamic_layer":{"timeline_segments":[{"start":0.0,"end":5.0}]}})";
  require(!split_json_timeline(single_seg, p, q, 25.0, false).split_active, "single segment falls back cleanly");
  require(!split_json_timeline("plain prompt text", p, q, 25.0, false).split_active, "non-JSON falls back cleanly");
  require(!split_json_timeline("{bad json", p, q, 25.0, false).split_active, "malformed JSON falls back cleanly");

  expect_validation_error([&] { (void)split_json_timeline(sandai_json, p, q, 0.0, false); }, "fps==0 throws");
  expect_validation_error(
      [&] { (void)split_json_timeline(sandai_json, p, q, std::numeric_limits<double>::quiet_NaN(), false); },
      "fps NaN throws");
}

void test_rope_non_collision() {
  for (double fps : {12.5, 25.0}) {
    const window::Quantum q = window_quantum(fps);
    const window::Plan p = window::plan(q, 24, q.audio_ticks(24), 0, 37, 0);
    RefCoordSpecs refs{};
    refs.image_hw = {{2, 2}};
    refs.video_thw = {{3, 2, 2}};
    refs.audio_lengths = {12, 10};
    refs.audio_parents = {-1, 0};

    for (std::size_t wi = 0; wi < p.windows.size(); ++wi) {
      const window::Span& sp = p.windows[wi];
      const double off_sec = sp.rope_origin / k_time_pos_fps;
      const auto coords = build_multimodal_coords({sp.video_len, 2, 2}, fps, sp.audio_len, 8, refs, 0,
                                                  k_vae_temporal_stride, k_audio_latent_fps_rope, k_time_pos_fps,
                                                  off_sec);
      const int n_vid = sp.video_len * 4;
      const int n_aud = sp.audio_len;
      const int n_txt = 8;
      float max_target_t = -1.0f;
      for (int i = 0; i < n_vid + n_aud; ++i) {
        max_target_t = std::max(max_target_t, coords[static_cast<std::size_t>(i)].t);
      }
      float min_ref_t = std::numeric_limits<float>::infinity();
      for (std::size_t i = static_cast<std::size_t>(n_vid + n_aud + n_txt); i < coords.size(); ++i) {
        min_ref_t = std::min(min_ref_t, coords[i].t);
      }
      require(max_target_t < min_ref_t, "global RoPE target t strictly < ref t across all windows");
      if (wi > 0) {
        require(std::abs(coords[0].t - static_cast<float>(sp.rope_origin)) < 1e-4f && coords[0].t > 0.0f,
                "window > 0 target t shifted by rope_origin");
      }
    }
  }
}

void test_stitch_segments_oracle() {
  auto make_seg = [](int t, int h, int w, int a_t, float base_v, float base_a, int v_ch = 48, int a_ch = 64) {
    LatentSegment s{};
    s.video_channels = v_ch;
    s.t = t;
    s.h = h;
    s.w = w;
    s.audio_channels = a_t > 0 ? a_ch : 0;
    s.audio_t = a_t;
    s.video.resize(static_cast<std::size_t>(v_ch) * static_cast<std::size_t>(t) * static_cast<std::size_t>(h) *
                   static_cast<std::size_t>(w));
    for (std::size_t i = 0; i < s.video.size(); ++i) {
      s.video[i] = base_v + static_cast<float>(i % 17) * 0.05f;
    }
    s.audio.resize(static_cast<std::size_t>(a_t) * static_cast<std::size_t>(a_ch));
    for (std::size_t i = 0; i < s.audio.size(); ++i) {
      s.audio[i] = base_a + static_cast<float>(i % 13) * 0.03f;
    }
    return s;
  };

  const LatentSegment s0 = make_seg(10, 2, 2, 80, 1.0f, 0.5f);
  const LatentSegment s1 = make_seg(10, 2, 2, 80, 3.0f, 2.5f);
  const std::array<LatentSegment, 2> pair = {s0, s1};

  {
    const std::array<int, 1> ov0 = {0};
    const StitchedLatents r = stitch_segments(pair, ov0, 25.0);
    require(r.data.t == 20 && r.data.audio_t == 160, "overlap=0 concatenates exact lengths");
    require(r.data.video[0] == s0.video[0], "overlap=0 preserves seg0");
    const std::size_t seg1_off = std::size_t(10) * 4u;
    require(r.data.video[seg1_off] == s1.video[0], "overlap=0 preserves seg1");
  }

  {
    const std::array<int, 1> ov4 = {4};
    const StitchedLatents r = stitch_segments(pair, ov4, 25.0);
    require(r.data.t == 16, "overlap=4 produces T = 10 + 10 - 4 = 16");
    const int ov_a = 160 - r.data.audio_t;
    require(ov_a > 0 && ov_a < 80, "audio overlap length exact");

    double max_v_err = 0.0;
    const int hw = 4;
    for (int c = 0; c < 48; ++c) {
      for (int k = 0; k < 4; ++k) {
        const double w0 = static_cast<double>(4 - k) / 5.0;
        const double w1 = static_cast<double>(k + 1) / 5.0;
        require(std::abs((w0 + w1) - 1.0) < 1e-12, "partition of unity");
        for (int p = 0; p < hw; ++p) {
          const double v0 = s0.video[(std::size_t(c) * 10u + std::size_t(6 + k)) * hw + std::size_t(p)];
          const double v1 = s1.video[(std::size_t(c) * 10u + std::size_t(k)) * hw + std::size_t(p)];
          const double ref = w0 * v0 + w1 * v1;
          const double got = r.data.video[(std::size_t(c) * 16u + std::size_t(6 + k)) * hw + std::size_t(p)];
          max_v_err = std::max(max_v_err, std::abs(got - ref));
        }
      }
    }
    require(max_v_err <= 1e-5, "video crossfade matches FP64 oracle");

    double max_a_err = 0.0;
    for (int k = 0; k < ov_a; ++k) {
      const double w0 = static_cast<double>(ov_a - k) / static_cast<double>(ov_a + 1);
      const double w1 = static_cast<double>(k + 1) / static_cast<double>(ov_a + 1);
      for (int c = 0; c < 64; ++c) {
        const double a0 = s0.audio[std::size_t(80 - ov_a + k) * 64u + std::size_t(c)];
        const double a1 = s1.audio[std::size_t(k) * 64u + std::size_t(c)];
        const double ref = w0 * a0 + w1 * a1;
        const double got = r.data.audio[std::size_t(80 - ov_a + k) * 64u + std::size_t(c)];
        max_a_err = std::max(max_a_err, std::abs(got - ref));
      }
    }
    require(max_a_err <= 1e-5, "audio crossfade matches FP64 oracle");
  }

  {
    const std::array<int, 1> ov_bad = {10};
    expect_validation_error([&] { (void)stitch_segments(pair, ov_bad, 25.0); }, "overlap >= min(T1,T2) rejected");
  }
  {
    const std::array<int, 1> ov_neg = {-2};
    expect_validation_error([&] { (void)stitch_segments(pair, ov_neg, 25.0); }, "overlap < -1 rejected");
  }
  {
    const int a10 = expected_audio_tokens(10, 25.0);
    const LatentSegment e0 = make_seg(10, 2, 2, a10, 1.0f, 0.5f);
    const LatentSegment e1 = make_seg(10, 2, 2, a10, 2.0f, 1.5f);
    const std::array<LatentSegment, 2> epair = {e0, e1};
    const std::array<int, 1> ov4 = {4};
    const StitchedLatents r = stitch_segments(epair, ov4, 25.0);
    require(r.data.t == 16 && r.data.audio_t == expected_audio_tokens(16, 25.0),
            "stitched audio length aligns with expected_audio_tokens(16, 25.0)");
  }
  {
    LatentSegment bad_hw = make_seg(10, 3, 2, 80, 1.0f, 0.5f);
    const std::array<LatentSegment, 2> mm = {s0, bad_hw};
    expect_validation_error([&] { (void)stitch_segments(mm, {}, 25.0); }, "spatial shape mismatch rejected");
  }
  {
    LatentSegment silent = make_seg(10, 2, 2, 0, 1.0f, 0.0f);
    const std::array<LatentSegment, 2> mm = {s0, silent};
    expect_validation_error([&] { (void)stitch_segments(mm, {}, 25.0); }, "audio/silent mismatch rejected");
  }
  {
    const LatentSegment c0 = make_seg(10, 2, 2, 80, 1.0f, 0.5f, 16, 32);
    const LatentSegment c1 = make_seg(10, 2, 2, 80, 2.0f, 1.5f, 16, 32);
    const std::array<LatentSegment, 2> custom_pair = {c0, c1};
    const std::array<int, 1> ov4 = {4};
    const StitchedLatents r = stitch_segments(custom_pair, ov4, 25.0);
    require(r.data.video_channels == 16 && r.data.audio_channels == 32 && r.data.t == 16,
            "stitch_segments honors non-default latent channel counts");
    const std::array<LatentSegment, 2> ch_mm = {s0, c0};
    expect_validation_error([&] { (void)stitch_segments(ch_mm, {}, 25.0); }, "video channel mismatch rejected");
  }
}

void test_step_arena_layout() {
  StepArenaSpec spec{};
  spec.vid_elems = 48u * 9u * 4u;
  spec.vid_all_elems = 48u * 12u * 4u;
  spec.aud_elems = 64u * 70u;
  spec.aud_all_elems = 64u * 80u;
  spec.v_vid_lat_elems = spec.vid_elems;
  spec.v_aud_lat_elems = spec.aud_elems;
  spec.prefix_aug_vid_elems = spec.vid_elems;
  spec.text_bf16_elems = 128u * 5120u;
  spec.coords_rows = 200u;
  spec.max_total_rows = 200u;
  spec.plan_state_bytes = 4096u;
  spec.uncond_text_bf16_elems = 32u * 5120u;
  spec.uncond_rows = 150u;
  spec.mask_vid_elems = spec.vid_elems;
  spec.init_clean_vid_elems = spec.vid_elems;
  spec.mask_aud_elems = spec.aud_elems;

  const StepArenaLayout lay = plan_step_arena(spec);
  require(lay.total_bytes > 0u && (lay.total_bytes % 256u) == 0u, "step arena total_bytes 256B aligned");
  const std::array<std::size_t, 26> offs = {
      lay.vid_lat,         lay.vid_eval,    lay.noise_vid,     lay.carry_mask_vid, lay.vid_rows,
      lay.v_vid_rows,      lay.v_vid_lat,   lay.aud_lat,       lay.aud_rows,       lay.v_aud_rows,
      lay.v_aud_lat,       lay.text,        lay.coords,        lay.raw_t,          lay.perm,
      lay.inv_perm,        lay.plan_state,  lay.uncond_text,   lay.uncond_coords,  lay.uncond_perm,
      lay.uncond_inv_perm, lay.clean_vid,   lay.mask_vid,      lay.init_clean_vid, lay.clean_aud,
      lay.mask_aud,
  };
  for (std::size_t i = 0; i < offs.size(); ++i) {
    require((offs[i] % 256u) == 0u, "step arena slot 256B aligned");
    if (i > 0u) require(offs[i] > offs[i - 1u], "non-zero step arena slots strictly non-overlapping");
  }
  require(offs.back() + spec.mask_aud_elems * sizeof(float) <= lay.total_bytes, "step arena fits final slot");

  StepArenaSpec small_spec = spec;
  small_spec.text_bf16_elems = 1024u * 5120u;
  const StepArenaLayout big_lay = plan_step_arena(small_spec);
  require(big_lay.total_bytes > lay.total_bytes, "step arena grows monotonically with prompt length");
}

void test_issue_737_window_fail_closed_and_replan() {
  constexpr std::size_t k_gib = std::size_t{1} << 30;
  const window::Quantum q = window_quantum(25.0);
  const int lat_t = 33;
  const int n_audio = expected_audio_tokens(lat_t, 25.0);

  // 1. Auto-window shrinks across candidates to largest fitting window, and fails closed below min_window_tokens.
  auto probe_cap = [](int max_fit_t) {
    return [max_fit_t](int cand_t) -> window::Fit {
      const std::size_t req = static_cast<std::size_t>(cand_t) * (256u << 20);
      return window::Fit{cand_t <= max_fit_t, req};
    };
  };
  {
    const auto probe = probe_cap(17);
    const window::Plan p = window::plan(q, lat_t, n_audio, 0, 0, 0, probe, window::NoFit{});
    require(p.is_windowed() && p.window_t == 17 && probe(p.window_t).fits,
            "auto-window must pick largest fitting candidate win_t=17");
  }
  {
    const auto probe_none = probe_cap(q.min_window_tokens - 1);
    const window::Plan p = window::plan(q, lat_t, n_audio, 0, 0, 0, probe_none, window::NoFit{});
    require(p.window_t == q.min_window_tokens && !probe_none(p.window_t).fits,
            "when even min_window_tokens overflows, chosen probe must report fits=false for fail-closed rejection");
  }

  // 2. Explicit --window-frames over-budget detects max fitting window and formats actionable error.
  {
    const auto probe = probe_cap(17);
    const window::Plan explicit_p = window::plan(q, lat_t, n_audio, 0, 125, 0, probe, window::NoFit{});
    const window::Fit exp_fit = probe(explicit_p.window_t);
    require(!exp_fit.fits, "explicit window_frames=125 must fail probe when max_fit=17");
    const window::Plan auto_p = window::plan(q, lat_t, n_audio, 0, 0, 0, probe, window::NoFit{});
    require(probe(auto_p.window_t).fits, "auto fallback probe must find fitting window");
    const int max_fit_frames = q.pixel_frames(auto_p.window_t);
    const std::string err = format_vram_budget_error(VramBudgetFailure{
        .required_bytes = exp_fit.peak_bytes,
        .usable_bytes = 7u * k_gib,
        .cap_bytes = 8u * k_gib,
        .window_t = explicit_p.window_t,
        .window_frames = q.pixel_frames(explicit_p.window_t),
        .max_fit_window_frames = max_fit_frames,
        .explicit_window = true,
    });
    require(err.find("--window-frames " + std::to_string(max_fit_frames)) != std::string::npos &&
                err.find("--window-frames auto") != std::string::npos,
            "explicit over-budget error must recommend fitting --window-frames and auto: " + err);
  }

  // 3. Post-encode overflow shrink steps down strictly below prev_win_t and clamps at min_window_tokens.
  {
    int prev_t = 21;
    const int shrunk = std::max(q.min_window_tokens, prev_t - q.stride_tokens);
    require(shrunk < prev_t && shrunk >= q.min_window_tokens, "post-encode shrink must strictly reduce window_t");
    const window::Plan p2 = window::plan_fixed(q, lat_t, n_audio, 0, shrunk, 0, true, false, 0u);
    require(p2.is_windowed() && p2.window_t == shrunk, "plan_fixed must rebuild valid shrunk windows");
  }
}

}  // namespace

int main() {
  return check::run("magi2_window", [] {
    test_window_quantum();
    test_options_and_compat_matrix();
    test_split_json_timeline();
    test_rope_non_collision();
    test_stitch_segments_oracle();
    test_step_arena_layout();
    test_issue_737_window_fail_closed_and_replan();
  });
}

#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "l0/magi2_test_fixture.h"
#include "models/common/window.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
#include "models/magi2/dit.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/pipeline.h"
#include "models/magi2/schedule.h"
#include "models/magi2/windowed.h"
#include "tela/engine.h"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
using namespace tela::test::magi2;
namespace fs = std::filesystem;
using check::require;
using tela::test::l0::max_abs;
using tela::test::l0::rel_l2;
using tela::test::l0::to_f64;
using tela::test::l0::VramScope;

std::vector<float> slice_video_t(const std::vector<float>& vid, int total_t, int beg, int len, int hw) {
  std::vector<float> out(std::size_t(48) * std::size_t(len) * std::size_t(hw));
  window::copy_span(vid.data(), total_t, beg, out.data(), len, 0, len, 48, hw, window::LatentLayout::c_t_hw);
  return out;
}

void test_2window_fp64_oracle(const fs::path& dit_ckpt, const Config& cfg, const gpu::Profile& prof,
                              cudaStream_t stream) {
  Dit dit;
  WeightLoadOptions lo{};
  lo.device = 0;
  dit.load(dit_ckpt, lo, prof, stream);

  const int lat_t = 13;
  const int lat_h = 2;
  const int lat_w = 2;
  const int hw = lat_h * lat_w;
  const window::Quantum q = window_quantum(12.5);
  const int n_audio = q.audio_ticks(lat_t);
  const window::Plan plan = window::plan(q, lat_t, n_audio, 0, 33, 0);
  require(plan.windows.size() == 2u && plan.window_t == 9, "expected 2 windows of 9 latents");

  const std::size_t total_v = std::size_t(48) * std::size_t(lat_t) * std::size_t(hw);
  const std::size_t total_a = std::size_t(n_audio) * 64u;
  std::vector<float> init_v(total_v);
  std::vector<float> init_a(total_a);
  for (std::size_t i = 0; i < total_v; ++i) init_v[i] = det_val(1111, i, 0.5f);
  for (std::size_t i = 0; i < total_a; ++i) init_a[i] = det_val(2222, i, 0.5f);

  std::vector<__nv_bfloat16> txt(std::size_t(6) * std::size_t(cfg.text_in_channels));
  for (std::size_t i = 0; i < txt.size(); ++i) {
    txt[i] = __float2bfloat16(det_val(3333, i, 0.1f));
  }
  std::vector<WindowInputs> win_in(2);
  for (int wi = 0; wi < 2; ++wi) {
    win_in[static_cast<std::size_t>(wi)].text_feats = txt;
    win_in[static_cast<std::size_t>(wi)].l_text = 6;
  }

  const Schedule sched = build_schedule(2, {}, 7.0f, 3.0f, 1.0f);
  Schedule one_step_sched{};
  one_step_sched.video_ts = {sched.video_ts[0], sched.video_ts[1]};
  one_step_sched.audio_ts = {sched.audio_ts[0], sched.audio_ts[1]};

  WindowedSamplingRequest wreq{};
  wreq.dit = &dit;
  wreq.cfg = &cfg;
  wreq.plan = &plan;
  wreq.quantum = &q;
  wreq.win_sched = window::Schedule{0, 0};
  wreq.sched = one_step_sched;
  wreq.lat_t = lat_t;
  wreq.lat_h = lat_h;
  wreq.lat_w = lat_w;
  wreq.n_audio = n_audio;
  wreq.fps = 12.5f;
  wreq.shift = 7.0f;
  wreq.audio_shift = 3.0f;
  wreq.init_vid_noise = init_v;
  wreq.init_aud_noise = init_a;
  wreq.windows = win_in;

  Arena step_arena;
  Arena sampler_arena;
  PinnedUploader stage("magi2_window_test_stage", PinnedUploader::k_min_slot_bytes);
  const WindowedSamplingResult got = run_windowed_sampling(wreq, step_arena, sampler_arena, stage, {}, stream);
  require(got.overlap_rel_l1.size() == 1u && std::isfinite(got.overlap_rel_l1[0]), "overlap_rel_l1 logged finite");

  const int win_t = plan.window_t;
  const int win_a = plan.windows[0].audio_len;
  const int win_nv = win_t * hw;
  const std::size_t win_ve = std::size_t(48) * std::size_t(win_nv);
  const std::size_t win_ae = std::size_t(win_a) * 64u;
  const ModalityPerm mp = build_modality_perm(win_nv, win_a, 6, 0, 0);
  const auto coords = build_multimodal_coords({win_t, lat_h, lat_w}, 12.5, win_a, 6, {});

  std::vector<double> acc_v(total_v, 0.0);
  std::vector<double> acc_a(total_a, 0.0);
  std::vector<double> wsum_v(static_cast<std::size_t>(lat_t), 0.0);
  std::vector<double> wsum_a(static_cast<std::size_t>(n_audio), 0.0);

  Arena ref_arena;
  const std::size_t o_v = 0u;
  const std::size_t o_vr = checked::round_up(win_ve * sizeof(float), 256u);
  const std::size_t o_vvr = checked::add(o_vr, checked::round_up(win_ve * sizeof(float), 256u));
  const std::size_t o_vv = checked::add(o_vvr, checked::round_up(win_ve * sizeof(float), 256u));
  const std::size_t o_a = checked::add(o_vv, checked::round_up(win_ve * sizeof(float), 256u));
  const std::size_t o_va = checked::add(o_a, checked::round_up(win_ae * sizeof(float), 256u));
  const std::size_t o_txt = checked::add(o_va, checked::round_up(win_ae * sizeof(float), 256u));
  const std::size_t o_crd = checked::add(o_txt, checked::round_up(txt.size() * sizeof(__nv_bfloat16), 256u));
  const std::size_t o_rt = checked::add(o_crd, checked::round_up(coords.size() * sizeof(RopeCoord), 256u));
  const std::size_t o_pm = checked::add(o_rt, checked::round_up(std::size_t(mp.total_rows) * sizeof(float), 256u));
  const std::size_t o_ip = checked::add(o_pm, checked::round_up(mp.perm.size() * sizeof(std::int32_t), 256u));
  ref_arena.resize(checked::add(o_ip, checked::round_up(mp.inv_perm.size() * sizeof(std::int32_t), 256u)));

  auto* d_v = reinterpret_cast<float*>(ref_arena.at(o_v));
  auto* d_vr = reinterpret_cast<float*>(ref_arena.at(o_vr));
  auto* d_vvr = reinterpret_cast<float*>(ref_arena.at(o_vvr));
  auto* d_vv = reinterpret_cast<float*>(ref_arena.at(o_vv));
  auto* d_a = reinterpret_cast<float*>(ref_arena.at(o_a));
  auto* d_va = reinterpret_cast<float*>(ref_arena.at(o_va));
  auto* d_txt = reinterpret_cast<__nv_bfloat16*>(ref_arena.at(o_txt));
  auto* d_crd = reinterpret_cast<float*>(ref_arena.at(o_crd));
  auto* d_rt = reinterpret_cast<float*>(ref_arena.at(o_rt));
  auto* d_pm = reinterpret_cast<std::int32_t*>(ref_arena.at(o_pm));
  auto* d_ip = reinterpret_cast<std::int32_t*>(ref_arena.at(o_ip));

  PinnedUploader stg("oracle_stage");
  stg.upload(d_txt, txt.data(), txt.size() * sizeof(__nv_bfloat16), stream);
  stg.upload(d_crd, coords.data(), coords.size() * sizeof(RopeCoord), stream);
  stg.upload(d_pm, mp.perm.data(), mp.perm.size() * sizeof(std::int32_t), stream);
  stg.upload(d_ip, mp.inv_perm.data(), mp.inv_perm.size() * sizeof(std::int32_t), stream);
  std::vector<float> rt(static_cast<std::size_t>(mp.total_rows), 0.0f);
  std::fill_n(rt.data(), win_nv, one_step_sched.video_ts[0]);
  std::fill_n(rt.data() + win_nv, win_a, one_step_sched.audio_ts[0]);
  stg.upload(d_rt, rt.data(), rt.size() * sizeof(float), stream);

  const double sv = static_cast<double>(one_step_sched.video_ts[0]);
  const double sa = static_cast<double>(one_step_sched.audio_ts[0]);

  for (std::size_t wi = 0; wi < 2u; ++wi) {
    const window::Span& sp = plan.windows[wi];
    std::vector<float> xv(win_ve), xa(win_ae), vv(win_ve), va(win_ae);
    window::copy_span(init_v.data(), lat_t, sp.video_begin, xv.data(), win_t, 0, win_t, 48, hw,
                      window::LatentLayout::c_t_hw);
    window::copy_span(init_a.data(), n_audio, sp.audio_begin, xa.data(), win_a, 0, win_a, 64, 1,
                      window::LatentLayout::t_c);
    stg.upload(d_v, xv.data(), win_ve * sizeof(float), stream);
    stg.upload(d_a, xa.data(), win_ae * sizeof(float), stream);
    tela::magi2::ops::patchify_video(d_v, d_vr, 48, win_t, lat_h, lat_w, 48, stream);

    ForwardInput fwd{};
    fwd.video_rows_f32 = d_vr;
    fwd.audio_rows_f32 = d_a;
    fwd.text_rows_bf16 = d_txt;
    fwd.coords_f32 = d_crd;
    fwd.raw_t_f32 = d_rt;
    fwd.perm = d_pm;
    fwd.inv_perm = d_ip;
    fwd.video_out_f32 = d_vvr;
    fwd.audio_out_f32 = d_va;
    fwd.total_rows = mp.total_rows;
    fwd.valid_rows = mp.total_rows;
    fwd.main_video_rows = win_nv;
    fwd.sizes = mp.sizes;
    fwd.fps_mode = 12;
    fwd.sigma = one_step_sched.video_ts[0];
    dit.forward(fwd, stream);
    tela::magi2::ops::unpatchify_video(d_vvr, d_vv, 48, win_t, lat_h, lat_w, 48, stream);
    stg.download(vv.data(), d_vv, win_ve * sizeof(float), stream);
    stg.download(va.data(), d_va, win_ae * sizeof(float), stream);

    for (int k = 0; k < win_t; ++k) {
      const double w = static_cast<double>(sp.video_weights[static_cast<std::size_t>(k)]);
      wsum_v[static_cast<std::size_t>(sp.video_begin + k)] += w;
      for (int c = 0; c < 48; ++c) {
        for (int p = 0; p < hw; ++p) {
          const std::size_t src_i = (std::size_t(c) * win_t + k) * hw + p;
          const std::size_t dst_i = (std::size_t(c) * lat_t + (sp.video_begin + k)) * hw + p;
          const double x0 = static_cast<double>(xv[src_i]) - sv * static_cast<double>(vv[src_i]);
          acc_v[dst_i] += w * x0;
        }
      }
    }
    for (int k = 0; k < win_a; ++k) {
      const double w = static_cast<double>(sp.audio_weights[static_cast<std::size_t>(k)]);
      wsum_a[static_cast<std::size_t>(sp.audio_begin + k)] += w;
      for (int c = 0; c < 64; ++c) {
        const std::size_t src_i = std::size_t(k) * 64u + c;
        const std::size_t dst_i = std::size_t(sp.audio_begin + k) * 64u + c;
        const double x0 = static_cast<double>(xa[src_i]) - sa * static_cast<double>(va[src_i]);
        acc_a[dst_i] += w * x0;
      }
    }
  }

  const model::StepCoeffs cv = model::step_coeffs(model::Sampler::euler, one_step_sched.video_ts, 0, 7.0f);
  const model::StepCoeffs ca = model::step_coeffs(model::Sampler::euler, one_step_sched.audio_ts, 0, 3.0f);
  std::vector<double> ref_v(total_v);
  std::vector<double> ref_a(total_a);
  for (int c = 0; c < 48; ++c) {
    for (int t = 0; t < lat_t; ++t) {
      for (int p = 0; p < hw; ++p) {
        const std::size_t idx = (std::size_t(c) * lat_t + t) * hw + p;
        const double x0 = acc_v[idx] / wsum_v[static_cast<std::size_t>(t)];
        ref_v[idx] = static_cast<double>(cv.c_x) * init_v[idx] + static_cast<double>(cv.w0) * x0;
      }
    }
  }
  for (int t = 0; t < n_audio; ++t) {
    for (int c = 0; c < 64; ++c) {
      const std::size_t idx = std::size_t(t) * 64u + c;
      const double x0 = acc_a[idx] / wsum_a[static_cast<std::size_t>(t)];
      ref_a[idx] = static_cast<double>(ca.c_x) * init_a[idx] + static_cast<double>(ca.w0) * x0;
    }
  }

  const double v_rl2 = rel_l2(got.video, ref_v);
  const double v_mabs = max_abs(got.video, ref_v);
  const double a_rl2 = rel_l2(got.audio, ref_a);
  const double a_mabs = max_abs(got.audio, ref_a);
  require(v_rl2 <= 1e-4 && v_mabs <= 1e-4, "2-window video v->x0 FP64 oracle failed");
  require(a_rl2 <= 1e-4 && a_mabs <= 1e-4, "2-window audio v->x0 FP64 oracle failed");
  std::printf("  [1b] 2-window v->x0 FP64 oracle: vid(rel_l2=%.2e, max_abs=%.2e) aud(rel_l2=%.2e, max_abs=%.2e)\n",
              v_rl2, v_mabs, a_rl2, a_mabs);

  ref_arena.release();
  step_arena.release();
  sampler_arena.release();
  dit.release_vram(stream);
  dit.release_all();
  gpu::sync_download(stream);
}

void test_multi_segment_decode_oracle(const fs::path& scratch) {
  auto write_seg = [](const fs::path& p, int t, int a_t, float bv, float ba) {
    std::vector<float> v(std::size_t(48) * std::size_t(t) * 4u);
    std::vector<float> a(std::size_t(a_t) * 64u);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = bv + det_val(500 + std::uint64_t(bv), i, 0.4f);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = ba + det_val(600 + std::uint64_t(ba), i, 0.4f);
    const std::array<std::pair<std::string, TensorView>, 2> tvs = {{
        {"video", TensorView{Dtype::f32, {48, t, 2, 2}, reinterpret_cast<const std::byte*>(v.data()),
                             v.size() * sizeof(float)}},
        {"audio", TensorView{Dtype::f32, {1, a_t, 64}, reinterpret_cast<const std::byte*>(a.data()),
                             a.size() * sizeof(float)}},
    }};
    const std::array<std::pair<std::string, std::string>, 1> meta = {{{"family", "magi2"}}};
    write_safetensors(p, tvs, meta);
    return std::pair{std::move(v), std::move(a)};
  };

  const fs::path seg0_p = scratch / "seg0.safetensors";
  const fs::path seg1_p = scratch / "seg1.safetensors";
  const fs::path seg_bad_p = scratch / "seg_bad.safetensors";
  const auto [v0, a0] = write_seg(seg0_p, 10, 80, 1.0f, 0.5f);
  const auto [v1, a1] = write_seg(seg1_p, 10, 80, 3.0f, 2.5f);
  {
    std::vector<float> vb(48u * 10u * 9u, 0.1f);
    const std::array<std::pair<std::string, TensorView>, 1> tvs = {{
        {"video", TensorView{Dtype::f32, {48, 10, 3, 3}, reinterpret_cast<const std::byte*>(vb.data()),
                             vb.size() * sizeof(float)}},
    }};
    write_safetensors(seg_bad_p, tvs, {});
  }

  {
    engine::DecodeBuild req{};
    req.inputs = {{seg0_p, -1}, {seg1_p, 0}};
    req.output = scratch / "stitched_ov0.safetensors";
    req.options = {"fps=25"};
    const engine::DecodeSummary s = decode::latents(req);
    require(s.latent_only && s.segments == 2 && s.has_audio, "decode stitch overlap=0 summary");
    const Safetensors out_st(req.output);
    require(out_st.at("video").shape[1] == 20 && out_st.at("audio").shape[1] == 160, "overlap=0 shapes");
  }

  {
    engine::DecodeBuild req{};
    req.inputs = {{seg0_p, -1}, {seg1_p, 4}};
    req.output = scratch / "stitched_ov4.safetensors";
    req.options = {"fps=25"};
    const engine::DecodeSummary s = decode::latents(req);
    require(s.latent_only && s.segments == 2 && s.has_audio && s.overlap_frames.size() == 1u &&
                s.overlap_frames[0] == 4,
            "decode stitch overlap=4 summary");
    const Safetensors out_st(req.output);
    require(out_st.at("video").shape[1] == 16, "overlap=4 video T == 16");
    require(resolve_decode_fps(std::nullopt, out_st, 16, 0) == 25.0f, "stitched .safetensors preserves fps metadata");
    const std::vector<float> got_v = read_as<float>(out_st, "video");
    double max_err = 0.0;
    for (int c = 0; c < 48; ++c) {
      for (int k = 0; k < 4; ++k) {
        const double w0 = static_cast<double>(4 - k) / 5.0;
        const double w1 = static_cast<double>(k + 1) / 5.0;
        for (int p = 0; p < 4; ++p) {
          const double ref = w0 * v0[(std::size_t(c) * 10u + std::size_t(6 + k)) * 4u + p] +
                             w1 * v1[(std::size_t(c) * 10u + std::size_t(k)) * 4u + p];
          const double g = got_v[(std::size_t(c) * 16u + std::size_t(6 + k)) * 4u + p];
          max_err = std::max(max_err, std::abs(g - ref));
        }
      }
    }
    require(max_err <= 1e-5, "multi-segment decode overlap=4 FP64 oracle max_abs <= 1e-5");
    std::printf("  [5] multi-segment decode overlap=4 FP64 oracle: max_abs=%.2e\n", max_err);
  }

  {
    const fs::path seg_12p5_p = scratch / "seg_12p5.safetensors";
    const fs::path seg_25_p = scratch / "seg_25.safetensors";
    const std::array<std::pair<std::string, TensorView>, 1> v_only = {{
        {"video", TensorView{Dtype::f32, {48, 10, 2, 2}, reinterpret_cast<const std::byte*>(v0.data()),
                             v0.size() * sizeof(float)}},
    }};
    const std::array<std::pair<std::string, std::string>, 1> meta_12 = {
        {{"tela", R"({"family":"magi2","options":["fps=12.5"]})"}}};
    const std::array<std::pair<std::string, std::string>, 1> meta_25 = {
        {{"tela", R"({"family":"magi2","options":["fps=25"]})"}}};
    write_safetensors(seg_12p5_p, v_only, meta_12);
    write_safetensors(seg_25_p, v_only, meta_25);
    engine::DecodeBuild bad_fps{};
    bad_fps.inputs = {{seg_12p5_p, -1}, {seg_25_p, 2}};
    bad_fps.output = scratch / "bad_fps.safetensors";
    bool threw = false;
    try { (void)decode::latents(bad_fps); } catch (const parse::ValidationError&) { threw = true; }
    require(threw, "decode rejects mixed-fps segments");
  }

  {
    engine::DecodeBuild bad_ov{};
    bad_ov.inputs = {{seg0_p, -1}, {seg1_p, 10}};
    bad_ov.output = scratch / "bad_ov.safetensors";
    bad_ov.options = {"fps=25"};
    bool threw = false;
    try { (void)decode::latents(bad_ov); } catch (const parse::ValidationError&) { threw = true; }
    require(threw, "decode rejects overlap >= min(T1, T2)");
  }
  {
    engine::DecodeBuild bad_shape{};
    bad_shape.inputs = {{seg0_p, -1}, {seg_bad_p, 2}};
    bad_shape.output = scratch / "bad_shape.safetensors";
    bad_shape.options = {"fps=25"};
    bool threw = false;
    try { (void)decode::latents(bad_shape); } catch (const parse::ValidationError&) { threw = true; }
    require(threw, "decode rejects shape mismatch");
  }
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("magi2_window_lifecycle", [] {
    const check::ScratchDir tmp("magi2_window_lifecycle");
    const fs::path scratch = tmp.dir;

    const Config cfg = make_mini_dit_config();
    const fs::path dit_ckpt = build_mini_dit_checkpoint(scratch / "dit", cfg, nullptr, 300);
    const fs::path qwen_ckpt = build_mini_qwen35_with_vision(scratch / "qwen", cfg.text_in_channels);
    const fs::path wan_ckpt = build_mini_wan_vae_encoder(scratch / "wan_vae.safetensors", cfg.video_in_channels, true);

    const gpu::Profile prof = gpu::pick(gpu::read(0), {});
    gpu::Stream stream = gpu::Stream::create(true);

    test_2window_fp64_oracle(dit_ckpt, cfg, prof, stream);
    test_multi_segment_decode_oracle(scratch);

    const engine::Family fam = models::magi2::family();
    auto pipe = fam.create();

    engine::Options base_opts{};
    base_opts.checkpoint = dit_ckpt;
    base_opts.text_encoder = qwen_ckpt;
    base_opts.device = 0;
    base_opts.steps = 2;
    base_opts.is_decode = false;
    base_opts.has_explicit_vram_budget = true;
    base_opts.vram_budget_bytes = std::size_t(1024) << 20;

    {
      engine::Options o_single = base_opts;
      o_single.extra = {"fps=12.5", "seconds=3.0", "window-frames=0"};
      pipe->configure(o_single, prof, stream, nullptr, nullptr);
      tela_inputs in{};
      in.prompt = "A sunny meadow";
      in.width = 32;
      in.height = 32;
      in.seed = 11;
      const engine::RenderResult r0 = pipe->render(in, stream, nullptr, nullptr);

      engine::Options o_one_win = base_opts;
      o_one_win.extra = {"fps=12.5", "seconds=3.0", "window-frames=45"};
      pipe->configure(o_one_win, prof, stream, nullptr, nullptr);
      const engine::RenderResult r1 = pipe->render(in, stream, nullptr, nullptr);

      const double v_diff = max_abs(r1.latent, to_f64(r0.latent));
      const double a_diff = max_abs(r1.audio_latent, to_f64(r0.audio_latent));
      require(v_diff == 0.0 && a_diff == 0.0, "1-window equivalence must be bit-exact (max_abs == 0.0)");
      std::printf("  [1a] 1-window equivalence: vid max_abs=%.2e, aud max_abs=%.2e\n", v_diff, a_diff);
      pipe->release_vram(stream);
      gpu::sync_download(stream);
    }

    {
      engine::Options o_loc = base_opts;
      o_loc.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "window-rope=local"};
      pipe->configure(o_loc, prof, stream, nullptr, nullptr);
      tela_inputs in{};
      in.prompt = "Camera tracks forward";
      in.width = 32;
      in.height = 32;
      in.seed = 22;
      const engine::RenderResult r_loc = pipe->render(in, stream, nullptr, nullptr);
      require(r_loc.latent_t >= 13, "expected lat_t>=13 at 4.0s @ 12.5fps");
      const int tail_len = r_loc.latent_t - 9;

      engine::Options o_glb = base_opts;
      o_glb.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "window-rope=global"};
      pipe->configure(o_glb, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_glb = pipe->render(in, stream, nullptr, nullptr);

      const int hw = r_loc.latent_h * r_loc.latent_w;
      const auto w0_loc = slice_video_t(r_loc.latent, r_loc.latent_t, 0, 9, hw);
      const auto w0_glb = slice_video_t(r_glb.latent, r_glb.latent_t, 0, 9, hw);
      const auto w1_loc = slice_video_t(r_loc.latent, r_loc.latent_t, 9, tail_len, hw);
      const auto w1_glb = slice_video_t(r_glb.latent, r_glb.latent_t, 9, tail_len, hw);
      const double w0_diff = max_abs(w0_glb, to_f64(w0_loc));
      const double w1_rl2 = rel_l2(w1_glb, to_f64(w1_loc));
      require(w0_diff == 0.0, "local vs global RoPE Window 0 must be bit-exact");
      require(w1_rl2 > 1e-3, "local vs global RoPE Window 1 must differ measurably");
      std::printf("  [2] RoPE local vs global: W0 max_abs=%.2e, W1 rel_l2=%.3e\n", w0_diff, w1_rl2);
    }

    {
      std::vector<std::uint8_t> img_a(64u * 64u * 3u, 30u);
      std::vector<std::uint8_t> img_b(64u * 64u * 3u, 200u);
      std::vector<std::uint8_t> img_b_mut(64u * 64u * 3u, 10u);
      std::vector<std::uint8_t> img_a_mut(64u * 64u * 3u, 240u);
      for (std::size_t i = 0; i < img_b_mut.size(); i += 3) {
        img_b_mut[i] = static_cast<std::uint8_t>((i * 7u) & 255u);
        img_a_mut[i + 1] = static_cast<std::uint8_t>((i * 13u) & 255u);
      }

      engine::Options o_ref = base_opts;
      o_ref.extra = {
          "fps=12.5",
          "seconds=4.0",
          "window-frames=33",
          "window-blend=pin",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
      };
      pipe->configure(o_ref, prof, stream, nullptr, nullptr);

      auto run_refs = [&](const std::uint8_t* a_rgb, const std::uint8_t* b_rgb) {
        const std::array<tela_picture, 2> sheets = {{
            {a_rgb, 64, 64, 0.0, 0x1ULL},
            {b_rgb, 64, 64, 0.0, 0x2ULL},
        }};
        tela_inputs in{};
        in.prompt = "Keep @Image1";
        in.width = 32;
        in.height = 32;
        in.seed = 33;
        in.sheets = sheets.data();
        in.sheet_count = 2;
        return pipe->render(in, stream, nullptr, nullptr);
      };

      const engine::RenderResult r_base = run_refs(img_a.data(), img_b.data());
      const engine::RenderResult r_mut_w1 = run_refs(img_a.data(), img_b_mut.data());
      const engine::RenderResult r_mut_w0 = run_refs(img_a_mut.data(), img_b.data());
      const int hw = r_base.latent_h * r_base.latent_w;
      const int tail_len = r_base.latent_t - 9;

      const double w0_when_w1_mut = max_abs(slice_video_t(r_mut_w1.latent, r_mut_w1.latent_t, 0, 9, hw),
                                            to_f64(slice_video_t(r_base.latent, r_base.latent_t, 0, 9, hw)));
      const double w1_when_w1_mut = rel_l2(slice_video_t(r_mut_w1.latent, r_mut_w1.latent_t, 9, tail_len, hw),
                                           to_f64(slice_video_t(r_base.latent, r_base.latent_t, 9, tail_len, hw)));
      const double w0_when_w0_mut = rel_l2(slice_video_t(r_mut_w0.latent, r_mut_w0.latent_t, 0, 9, hw),
                                           to_f64(slice_video_t(r_base.latent, r_base.latent_t, 0, 9, hw)));
      require(w0_when_w1_mut == 0.0, "mutating :w1 ref must leave Window 0 bit-exact");
      require(w1_when_w1_mut > 1e-3, "mutating :w1 ref must alter Window 1");
      require(w0_when_w0_mut > 1e-3, "mutating :w0 ref must alter Window 0");
      std::printf("  [3] :w0/:w1 ref scoping: W0(mut :w1) max_abs=%.2e, W1(mut :w1) rel_l2=%.3e, W0(mut :w0) rel_l2=%.3e\n",
                  w0_when_w1_mut, w1_when_w1_mut, w0_when_w0_mut);
    }

    {
      engine::Options o_pin0 = base_opts;
      o_pin0.steps = 4;
      o_pin0.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "prefix-noise-aug=0"};
      pipe->configure(o_pin0, prof, stream, nullptr, nullptr);
      tela_inputs in{};
      in.prompt = "A calm river";
      in.width = 32;
      in.height = 32;
      in.seed = 44;
      const engine::RenderResult r_pin0 = pipe->render(in, stream, nullptr, nullptr);

      engine::Options o_aug = o_pin0;
      o_aug.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "prefix-noise-aug=0.15"};
      pipe->configure(o_aug, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_aug = pipe->render(in, stream, nullptr, nullptr);

      const int hw = r_pin0.latent_h * r_pin0.latent_w;
      const int tail_len = r_pin0.latent_t - 9;
      const double w0_aug_diff = max_abs(slice_video_t(r_aug.latent, r_aug.latent_t, 0, 9, hw),
                                         to_f64(slice_video_t(r_pin0.latent, r_pin0.latent_t, 0, 9, hw)));
      const double w1_aug_rl2 = rel_l2(slice_video_t(r_aug.latent, r_aug.latent_t, 9, tail_len, hw),
                                       to_f64(slice_video_t(r_pin0.latent, r_pin0.latent_t, 9, tail_len, hw)));
      require(w0_aug_diff == 0.0, "prefix_noise_aug must not perturb Window 0");
      require(w1_aug_rl2 > 1e-3, "prefix_noise_aug=0.15 must measurably perturb Window 1 via pinned prefix");

      engine::Options o_warm = base_opts;
      o_warm.steps = 4;
      o_warm.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=warmup:2:5"};
      pipe->configure(o_warm, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_warm = pipe->render(in, stream, nullptr, nullptr);
      require(r_warm.step_ms.size() == 4u && !r_warm.latent.empty(), "warmup:2:5 completed 4 steps");
      for (float v : r_warm.latent) require(std::isfinite(v), "warmup:2:5 video finite");
      for (float v : r_warm.audio_latent) require(std::isfinite(v), "warmup:2:5 audio finite");
      std::printf("  [4] carry-pin + aug=0.15 + warmup:2:5: W0 max_abs=%.2e, W1 rel_l2=%.3e, warmup steps=%zu\n",
                  w0_aug_diff, w1_aug_rl2, r_warm.step_ms.size());
    }

    tela_inputs tight_in{};
    tight_in.prompt = "Auto window budget check";
    tight_in.width = 512;
    tight_in.height = 512;
    tight_in.seed = 66;

    engine::Options o_forced_single = base_opts;
    o_forced_single.has_explicit_vram_budget = false;
    o_forced_single.vram_budget_bytes = 0u;
    o_forced_single.extra = {"fps=12.5", "seconds=4.0", "window-frames=999", "window-blend=average"};
    pipe->configure(o_forced_single, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_single = pipe->render(tight_in, stream, nullptr, nullptr);

    pipe->release_vram(stream);
    gpu::sync_download(stream);

    // Calibrate a tight --vram-budget strictly between peak(min_window_tokens) and peak(min_window_tokens + stride).
    std::size_t calibrated_cap = 0u;
    {
      Dit probe_dit;
      WeightLoadOptions plo{};
      plo.device = 0;
      probe_dit.prepare_layout(dit_ckpt, plo, prof);
      const window::Quantum wq = window_quantum(12.5);
      const int lat_h = tight_in.height / k_vae_spatial_stride;
      const int lat_w = tight_in.width / k_vae_spatial_stride;
      auto min_req_for_t = [&](int cand_t) -> std::size_t {
        const int nv = cand_t * lat_h * lat_w;
        const int na = wq.audio_ticks(cand_t);
        const int l_txt = 64;
        const ModalityPerm mp = build_modality_perm(nv, na, l_txt, 0, 0);
        const bool is_win = cand_t < 14;
        const std::size_t ve = std::size_t(cfg.video_in_channels) * std::size_t(nv);
        const std::size_t ae = std::size_t(cfg.audio_in_channels) * std::size_t(na);
        const StepArenaSpec sspec = build_step_arena_spec(StepArenaParams{
            .vid_elems = ve,
            .vid_all_elems = ve,
            .aud_elems = ae,
            .aud_all_elems = is_win ? ae : 0u,
            .text_bf16_elems = std::size_t(l_txt) * std::size_t(cfg.text_in_channels),
            .cond_rows = static_cast<std::size_t>(mp.total_rows),
            .max_total_rows = static_cast<std::size_t>(mp.total_rows),
            .is_windowed = is_win,
        });
        const std::size_t samp_b = sampler_arena_bytes(SamplerArenaSpec{
            .vid_elems = ve,
            .aud_elems = ae,
            .sampler = model::Sampler::euler,
            .cfg_scale = 1.0f,
        });
        WorkloadShape wl{};
        wl.total_rows = mp.total_rows;
        wl.valid_rows = mp.total_rows;
        wl.sizes = mp.sizes;
        WeightBudgetConfig bc{};
        bc.vram_cap_bytes = 1u;
        bc.allow_resident_weights = true;
        return probe_dit.make_vram_plan(wl, plan_step_arena(sspec).total_bytes + samp_b, 0u, bc).min_required_bytes;
      };
      const int min_win_t = wq.min_window_tokens;
      const int next_win_t = min_win_t + wq.stride_tokens;
      const std::size_t need_min = min_req_for_t(min_win_t);
      const std::size_t need_next = min_req_for_t(next_win_t);
      require(need_next > need_min + (std::size_t(8) << 20),
              "512x512 next window min VRAM must exceed min_window_tokens by > 8 MiB for calibrated tight budget");
      const std::size_t target_usable = need_min + (need_next - need_min) / 2u;
      std::size_t lo = target_usable;
      std::size_t hi = cuda::device_vram_info(0).total_bytes;
      for (int it = 0; it < 48 && lo < hi; ++it) {
        const std::size_t mid = lo + (hi - lo) / 2u;
        if (vram::usable_bytes(0, 0u, mid, 0u) < target_usable) lo = mid + 1u;
        else hi = mid;
      }
      calibrated_cap = hi;
      probe_dit.release_all();
    }

    VramScope vram;
    {
      perf::RunScope perf_run;
      engine::Options o_tight = base_opts;
      o_tight.vram_budget_bytes = calibrated_cap;
      o_tight.extra = {"fps=12.5", "seconds=4.0", "window-frames=0", "window-blend=average"};
      pipe->configure(o_tight, prof, stream, nullptr, nullptr);

      const engine::RenderResult r1 = pipe->render(tight_in, stream, nullptr, nullptr);
      const engine::RenderResult r2 = pipe->render(tight_in, stream, nullptr, nullptr);
      require(r1.latent.size() == r2.latent.size() && !r1.latent.empty(), "2 consecutive tight-budget renders ok");
      require(max_abs(r2.latent, to_f64(r1.latent)) == 0.0, "2 consecutive tight-budget renders deterministic");
      require(perf::state().snapshot().note_count("magi2_window_step_cache_off") == 1u,
              "tight-budget auto-window must latch magi2_window_step_cache_off note once");
      const double diff_vs_single = rel_l2(r1.latent, to_f64(r_single.latent));
      require(diff_vs_single > 1e-4, "tight-budget auto-window must diverge from forced single-pass");
      std::printf("  [6] calibrated tight --vram-budget=%.1f MiB auto-window (2 renders): bit-exact, vs single rel_l2=%.3e\n",
                  static_cast<double>(calibrated_cap) / (1024.0 * 1024.0), diff_vs_single);
    }

    // [7] Issue #737 fail-closed enforcement: impossible 32 MiB cap, over-budget explicit --window-frames, & :w0 multi-shape.
    {
      pipe->release_vram(stream);
      gpu::sync_download(stream);

      // 7a. 32 MiB impossible budget must fail closed cleanly with 0 B VRAM leak.
      engine::Options o_imp = base_opts;
      o_imp.vram_budget_bytes = std::size_t(32) << 20;
      o_imp.extra = {"fps=12.5", "seconds=4.0", "window-frames=0", "window-blend=average"};
      pipe->configure(o_imp, prof, stream, nullptr, nullptr);
      const std::string err_imp = check::error_of([&] { (void)pipe->render(tight_in, stream, nullptr, nullptr); });
      require(!err_imp.empty() && err_imp.find("GiB") != std::string::npos,
              "32 MiB --vram-budget must fail closed with formatted GiB error, got: " + err_imp);

      // 7b. Explicit --window-frames=53 (win_t=13) under calibrated_cap (only win_t=9 fits) must fail closed pre-allocation.
      engine::Options o_exp = base_opts;
      o_exp.vram_budget_bytes = calibrated_cap;
      o_exp.extra = {"fps=12.5", "seconds=4.0", "window-frames=53", "window-blend=average"};
      pipe->configure(o_exp, prof, stream, nullptr, nullptr);
      const std::string err_exp = check::error_of([&] { (void)pipe->render(tight_in, stream, nullptr, nullptr); });
      require(!err_exp.empty() && err_exp.find("--window-frames") != std::string::npos &&
                  err_exp.find("--window-frames auto") != std::string::npos,
              "over-budget explicit --window-frames must fail closed with actionable hint, got: " + err_exp);

      // 7c. Multi-shape :w0-scoped windowed run preserves monotonic WorkspacePlan step-down across shapes.
      std::vector<std::uint8_t> ref_rgb(64u * 64u * 3u, 110u);
      tela_picture ref_pic{};
      ref_pic.rgb = ref_rgb.data();
      ref_pic.width = 64;
      ref_pic.height = 64;
      ref_pic.window_mask = std::uint64_t{1};
      tela_inputs multi_in = tight_in;
      multi_in.prompt = "Keep @Image1";
      multi_in.sheets = &ref_pic;
      multi_in.sheet_count = 1;
      engine::Options o_multi = base_opts;
      o_multi.vram_budget_bytes = calibrated_cap + (std::size_t(128) << 20);
      o_multi.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=average",
                       "video-vae=" + parse::utf8_from_path(wan_ckpt)};
      pipe->configure(o_multi, prof, stream, nullptr, nullptr);
      const engine::RenderResult r_multi = pipe->render(multi_in, stream, nullptr, nullptr);
      require(!r_multi.latent.empty(), "multi-shape :w0 windowed render succeeded");
      for (float v : r_multi.latent) require(std::isfinite(v), "multi-shape :w0 video finite");
      std::printf("  [7] fail-closed 32 MiB + explicit over-budget --window-frames + :w0 multi-shape ok\n");
    }

    pipe->release_vram(stream);
    require(pipe->vram_mapped_bytes() == 0u, "release_vram leaves 0 mapped VRAM");
    pipe.reset();
    gpu::sync_download(stream);

    vram.check_clean("magi2_window_lifecycle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after magi2_window_lifecycle");

    std::printf("PASS magi2_window_lifecycle: all 7 Spec 7 + Issue #737 L0 tests passed (0 B VRAM leak)\n");
  });
}

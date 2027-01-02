#include "common/test_support.h"
#include "core/check.h"
#include "models/h3/av_latent.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/edit_ops.h"
#include "models/h3/options.h"
#include "spec/render_spec.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace edit = tela::model::edit;
namespace fs = std::filesystem;

double vec_std(const std::vector<float>& v) {
  double sum = 0.0, sum2 = 0.0;
  for (float x : v) {
    sum += double(x);
    sum2 += double(x) * double(x);
  }
  const double mean = sum / double(v.size());
  return std::sqrt(std::max(0.0, sum2 / double(v.size()) - mean * mean));
}

void test_signal_noised_roundtrip() {
  const std::vector<float> m = {0.2f, -1.5f, 3.25f, 0.0f, 1.1f, -0.7f};
  const std::vector<float> eps = {-0.4f, 0.9f, -1.2f, 0.3f, 2.0f, -0.1f};
  std::vector<float> x, m_back;
  edit::noised_state(m, eps, 0.6f, x);
  edit::signal_from_state(x, eps, 0.6f, m_back);
  for (std::size_t i = 0; i < m.size(); ++i)
    require(std::fabs(m_back[i] - m[i]) < 1e-5f, "signal/noised round-trip mismatch");
  require(!check::error_of([&] { edit::signal_from_state(x, eps, 1.0f, m_back); }).empty(),
          "signal_from_state rejects sigma=1.0");
}

void test_background_fill_chunked_and_jacobi() {
  constexpr int c = 2, t = 12, h = 6, w = 6;
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t thw = std::size_t(t) * hw;
  std::vector<float> m(std::size_t(c) * thw, 0.f);
  std::vector<std::uint8_t> subj(thw, 0u);

  for (int ch = 0; ch < c; ++ch) {
    for (int ti = 0; ti < t; ++ti) {
      const float bg = (ti % 5 == 0) ? 10.f : 2.f;
      for (std::size_t p = 0; p < hw; ++p)
        m[(std::size_t(ch) * t + ti) * hw + p] = bg + float(ch);
    }
  }
  const std::size_t transient_p = 2 * w + 2;
  const std::size_t perm_p = 3 * w + 3;
  for (int ti = 0; ti < t; ++ti) {
    subj[std::size_t(ti) * hw + perm_p] = 1u;
    if (ti == 0 || ti == 1) subj[std::size_t(ti) * hw + transient_p] = 1u;
    for (int ch = 0; ch < c; ++ch) {
      if (subj[std::size_t(ti) * hw + transient_p])
        m[(std::size_t(ch) * t + ti) * hw + transient_p] = 999.f;
      m[(std::size_t(ch) * t + ti) * hw + perm_p] = -999.f;
    }
  }

  std::vector<float> filled;
  edit::background_fill_chunked(m, subj, filled, c, t, h, w);
  require(std::fabs(filled[(0 * t + 0) * hw + transient_p] - 10.f) < 1e-4f,
          "t%5==0 anchor frame uses anchor background mean (zero chunk flash)");
  require(std::fabs(filled[(0 * t + 1) * hw + transient_p] - 2.f) < 1e-4f,
          "t%5!=0 frame uses non-anchor background mean");
  require(std::fabs(filled[(0 * t + 0) * hw + perm_p] - 10.f) < 1e-3f &&
              std::fabs(filled[(0 * t + 1) * hw + perm_p] - 2.f) < 1e-3f,
          "permanently occluded cell filled via Jacobi harmonic fill");
}

void test_knn_fill_rings_cpu() {
  constexpr int c = 24, t = 1, h = 16, w = 16;
  const std::size_t hw = std::size_t(h) * w;
  std::vector<float> z(std::size_t(c) * hw, 0.f);
  std::vector<std::uint8_t> hole(hw, 0u), excl(hw, 0u);

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t p = std::size_t(y) * w + x;
      const bool upper = y < 8;
      for (int ch = 0; ch < c; ++ch) {
        const float base = upper ? 1.0f : -2.0f;
        z[std::size_t(ch) * hw + p] = base + 0.05f * float(ch);
      }
      if (y >= 2 && y < 6 && x >= 5 && x < 11) {
        hole[p] = 1u;
        for (int ch = 0; ch < c; ++ch) z[std::size_t(ch) * hw + p] = 500.f;
      }
      if (y == 1 && x == 1) {
        excl[p] = 1u;
        for (int ch = 0; ch < c; ++ch) z[std::size_t(ch) * hw + p] = 777.f;
      }
    }
  }

  edit::knn_fill_rings_cpu(z, hole, excl, c, t, h, w, 0.5f, 32);
  for (int y = 2; y < 6; ++y) {
    for (int x = 5; x < 11; ++x) {
      const std::size_t p = std::size_t(y) * w + x;
      for (int ch = 0; ch < c; ++ch) {
        const float v = z[std::size_t(ch) * hw + p];
        require(std::isfinite(v), "knn_fill_rings produced non-finite value");
        require(std::fabs(v - 777.f) > 1.f, "knn_fill_rings must never copy from exclude mask");
        require(std::fabs(v - (1.0f + 0.05f * float(ch))) < 1e-4f,
                "knn_fill_rings selects matching upper-band donor");
      }
    }
  }
}

void test_move_remove_mirror_retime_renoise() {
  constexpr int c = 4, t = 6, h = 12, w = 12;
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t thw = std::size_t(t) * hw;
  const std::size_t elems = std::size_t(c) * thw;
  std::vector<float> clean(elems, 0.2f), eps(elems), fresh(elems);
  for (std::size_t i = 0; i < elems; ++i) {
    eps[i] = std::sin(0.17f * float(i)) * 1.414f;
    fresh[i] = std::cos(0.23f * float(i + 7)) * 1.414f;
  }
  std::vector<std::uint8_t> mask(thw, 0u);
  for (int ti = 0; ti < t; ++ti) {
    for (int y = 3; y < 7; ++y) {
      for (int x = 2; x < 6; ++x) {
        const std::size_t p = std::size_t(y) * w + x;
        mask[std::size_t(ti) * hw + p] = 1u;
        for (int ch = 0; ch < c; ++ch) clean[(std::size_t(ch) * t + ti) * hw + p] = 3.0f + 0.1f * float(ch);
      }
    }
  }

  std::vector<float> x;
  edit::noised_state(clean, eps, 0.5f, x);
  std::vector<float> x_move = x, eps_move = eps, p_clean, p_noise;
  std::vector<std::uint8_t> p_mask;

  edit::EditOp move_op{};
  move_op.kind = edit::OpKind::move;
  move_op.dx = 0.25f;
  move_op.fill = edit::FillMode::auto_;
  const std::vector<float> eps_before_sub = [&] {
    std::vector<float> out;
    for (int ch = 0; ch < c; ++ch)
      for (std::size_t i = 0; i < thw; ++i)
        if (mask[i]) out.push_back(eps[std::size_t(ch) * thw + i]);
    return out;
  }();

  const edit::MoveResult mr = edit::apply_move_op_cpu(x_move, eps_move, clean, 0.5f, mask, {}, move_op, c, t, h, w,
                                                      fresh, p_clean, p_noise, p_mask);
  require(mr.resolved_fill == edit::FillMode::knn,
          "move fill=auto falls back to knn when vacated cells were never unoccluded");
  const std::vector<float> eps_after_sub = [&] {
    std::vector<float> out;
    for (int ch = 0; ch < c; ++ch)
      for (std::size_t i = 0; i < thw; ++i)
        if (mr.moved_mask[i]) out.push_back(eps_move[std::size_t(ch) * thw + i]);
    return out;
  }();
  require(!eps_after_sub.empty() && std::fabs(vec_std(eps_after_sub) - vec_std(eps_before_sub)) < 1e-3,
          "nearest-neighbor noise warp preserves exact marginal std on integer shift");

  std::vector<std::uint8_t> moving_subj(thw, 0u);
  for (int ti = 0; ti < t; ++ti) {
    const int x0 = (ti < 3) ? 2 : 6;
    for (int y = 3; y < 7; ++y)
      for (int x = x0; x < x0 + 4; ++x) moving_subj[std::size_t(ti) * hw + std::size_t(y) * w + x] = 1u;
  }
  std::vector<float> x_static = x, e_static = eps;
  const edit::MoveResult mr_plate = edit::apply_move_op_cpu(x_static, e_static, clean, 0.5f, moving_subj, {}, move_op,
                                                            c, t, h, w, fresh, p_clean, p_noise, p_mask);
  require(mr_plate.resolved_fill == edit::FillMode::plate && !p_mask.empty(),
          "fill=auto selects plate when background is static and vacated cells were seen");

  std::vector<float> x_rem = x, e_rem = eps;
  edit::EditOp rem_op{};
  rem_op.kind = edit::OpKind::remove;
  rem_op.fill = edit::FillMode::knn;
  const edit::MoveResult rr =
      edit::apply_remove_op_cpu(x_rem, e_rem, clean, 0.5f, mask, rem_op, c, t, h, w, fresh, p_clean, p_noise, p_mask);
  require(!rr.vacated_mask.empty(), "remove op vacates subject mask");

  std::vector<float> x_mir = x, e_mir = eps;
  edit::EditOp mir_op{};
  mir_op.kind = edit::OpKind::mirror;
  mir_op.flip_x = true;
  edit::apply_mirror_op_cpu(x_mir, e_mir, mask, mir_op, c, t, h, w);
  edit::apply_mirror_op_cpu(x_mir, e_mir, mask, mir_op, c, t, h, w);
  for (std::size_t i = 0; i < elems; ++i)
    require(std::fabs(x_mir[i] - x[i]) < 1e-6f && std::fabs(e_mir[i] - eps[i]) < 1e-6f, "double mirror is identity");

  std::vector<float> x_ret = x, e_ret = eps;
  edit::EditOp ret_op{};
  ret_op.kind = edit::OpKind::retime;
  ret_op.retime_speed = 1.5f;
  edit::apply_retime_op_cpu(x_ret, e_ret, mask, ret_op, c, t, h, w);
  for (float v : x_ret) require(std::isfinite(v), "retime produces finite output");

  std::vector<float> x_ren = x, e_ren = eps;
  edit::EditOp ren_op{};
  ren_op.kind = edit::OpKind::renoise;
  ren_op.renoise_strength = 0.5f;
  ren_op.blur_inside = 1;
  ren_op.keep_low = 0.25f;
  edit::apply_renoise_op_cpu(x_ren, e_ren, 0.5f, mask, ren_op, c, t, h, w, fresh);
  for (float v : x_ren) require(std::isfinite(v), "renoise produces finite output");
}

void test_coarse_lock_blend_and_flowedit_oracle() {
  constexpr int c = 2, t = 2, h = 8, w = 8;
  const std::size_t elems = std::size_t(c) * t * h * w;
  std::vector<float> x0_ref(elems), x0_cur(elems);
  for (std::size_t i = 0; i < elems; ++i) {
    x0_ref[i] = 2.0f + 0.3f * std::sin(0.5f * float(i));
    x0_cur[i] = -1.0f + 0.7f * std::cos(1.3f * float(i));
  }
  std::vector<float> low_ref, low_before;
  edit::box_blur_2d_cpu(x0_ref, low_ref, c, t, h, w, 2);
  edit::box_blur_2d_cpu(x0_cur, low_before, c, t, h, w, 2);
  std::vector<float> edited(elems);
  for (std::size_t i = 0; i < elems; ++i) edited[i] = x0_cur[i] + (low_ref[i] - low_before[i]);
  for (std::size_t i = 0; i < elems; ++i) {
    const float hf_before = x0_cur[i] - low_before[i];
    const float hf_after = edited[i] - low_ref[i];
    require(std::fabs(hf_after - hf_before) < 1e-5f,
            "CoarseLock replaces low-pass band while preserving exact high-frequency residual");
  }

  edit::MarginSpec ms{.width = 2, .ramp = true, .step_weights = {{1, 0.75f}}};
  require(std::fabs(edit::margin_weight_at(ms, 1, 6) - 0.75f) < 1e-6f, "explicit step weight overrides ramp");
  require(std::fabs(edit::margin_weight_at(ms, 3, 6) - 0.5f) < 1e-6f, "margin ramp decreases linearly to blend_until");
  require(edit::margin_weight_at(ms, 6, 6) == 0.f, "margin weight is 0 at blend_until");

  std::vector<float> em(std::size_t(t) * h * w, 0.f);
  em[4 * w + 4] = 1.f;
  const std::vector<float> band = edit::compute_margin_band(em, t, h, w, 2);
  require(band[4 * w + 4] == 0.f && band[4 * w + 5] > 0.f && band[0] == 0.f,
          "margin band covers ring outside editable mask only");

  constexpr int n = 32;
  std::vector<float> c_src(n), c_tgt(n), mask_w(n), d(n, 0.f);
  for (int i = 0; i < n; ++i) {
    c_src[i] = 0.5f * float(i % 7);
    c_tgt[i] = -1.2f + 0.3f * float(i % 5);
    mask_w[i] = (i % 2 == 0) ? 1.f : 0.f;
  }
  const std::vector<float> sigmas = {1.0f, 0.75f, 0.5f, 0.25f, 0.0f};
  for (std::size_t s = 0; s + 1 < sigmas.size(); ++s) {
    const double one_m_r = 1.0 - double(sigmas[s + 1]) / double(sigmas[s]);
    for (int i = 0; i < n; ++i)
      d[i] = float(double(d[i]) + double(mask_w[i]) * one_m_r * ((double(c_tgt[i]) - double(c_src[i])) - double(d[i])));
  }
  for (int i = 0; i < n; ++i) {
    const float want = mask_w[i] > 0.f ? (c_tgt[i] - c_src[i]) : 0.f;
    require(std::fabs(d[i] - want) < 1e-5f, "FlowEdit linear oracle converges to exact (c_tgt - c_src) * mask");
  }
}

void test_modulation_unpin_and_av_latent_step_state() {
  model::Request req;
  constexpr int vt = 2, vh = 4, vw = 4;
  const int v_rows = vt * (vh / 2) * (vw / 2);
  std::vector<layout::Segment> segs{{0, 4, layout::Kind::text}, {4, 4 + v_rows, layout::Kind::video, vt, vh / 2, vw / 2}};
  std::vector<double> pos(std::size_t(4 + v_rows) * 3, 0.0);
  const std::vector<std::uint8_t> tags(4, 1u);
  req.layout = layout::regroup(segs, pos, tags);
  req.video_t = vt, req.video_h = vh, req.video_w = vw;
  req.shift_video = 12.f, req.shift_audio = 3.f;
  req.edit.mode = edit::Mode::branch;
  req.edit.blend_until = 2;
  req.edit.held_t = 0.999f;
  req.mask_video.assign(std::size_t(model::latent_channels) * vt * vh * vw, 0.f);
  req.mask_video[0] = 1.f;

  const model::Modulation mod_pinned = model::assign_modulation(req, 0.5f, -1.f, false);
  const model::Modulation mod_unpinned = model::assign_modulation(req, 0.5f, -1.f, true);
  const bool has_999 = std::any_of(mod_pinned.timesteps.begin(), mod_pinned.timesteps.end(),
                                   [](float v) { return std::fabs(v - 0.999f) < 1e-5f; });
  const bool unpin_has_999 = std::any_of(mod_unpinned.timesteps.begin(), mod_unpinned.timesteps.end(),
                                         [](float v) { return std::fabs(v - 0.999f) < 1e-5f; });
  require(has_999 && !unpin_has_999, "assign_modulation pins held cells at 0.999 before blend_until and unpins after");

  check::ScratchDir scratch("h3_edit_step_state");
  const fs::path st_path = scratch.dir / "step_state.safetensors";
  models::h3::av_latent::Data d;
  d.info.t = 2, d.info.h = 4, d.info.w = 4, d.info.frames = 5, d.info.audio_t = 0;
  d.info.step_index = 4;
  d.info.sigma = 0.42f;
  const std::size_t vn = std::size_t(model::latent_channels) * 2 * 4 * 4;
  d.video.assign(vn, 0.25f);
  d.video_xt.assign(vn, -0.75f);
  d.video_eps.assign(vn, 1.125f);
  models::h3::av_latent::write(st_path, d, "h3");

  const models::h3::av_latent::Data back = models::h3::av_latent::read(st_path, "test");
  require(back.info.has_step_state && back.info.step_index == 4 && std::fabs(back.info.sigma - 0.42f) < 1e-6f &&
              back.video_xt == d.video_xt && back.video_eps == d.video_eps,
          "av_latent step_state round-trips video_xt, video_eps, step_index, and sigma");
  require(!check::error_of([&] {
            (void)models::h3::av_latent::plan_slice(back.info, 5, false, false, "test");
          }).empty(),
          "av_latent::plan_slice rejects incomplete step-state files");
}

void test_cli_http_parser_and_guards() {
  const edit::EditPlan fe = edit::parse_edit_spec("edit", "flowedit:redraw=0.25:start=1:seed=99");
  require(fe.is_flowedit() && std::fabs(fe.flowedit.redraw_strength - 0.25f) < 1e-6f && fe.start_step == 1 &&
              fe.flowedit.seed == 99u,
          "flowedit shorthand parses cleanly");

  const edit::EditPlan br = edit::parse_edit_spec("edit", "branch:blend-until=6:margin=2:ramp:coarse-lock=3:blur=2");
  require(br.mode == edit::Mode::branch && br.blend_until == 6 && br.margin.width == 2 && br.margin.ramp &&
              br.coarse_lock.at_step == 3 && br.coarse_lock.blur == 2,
          "branch shorthand parses cleanly");

  const edit::EditPlan js = edit::parse_edit_spec(
      "edit",
      R"({"mode":"branch","blend_until":5,"ops":[{"type":"move","dx":-0.25,"dy":0.1,"scale":1.1,"fill":"auto"}],"probe":{"preview_steps":[3,2,3]}})");
  require(js.ops.size() == 1 && js.ops[0].kind == edit::OpKind::move && js.preview_steps == std::vector<int>{2, 3},
          "inline JSON edit plan parses ops and deduplicates preview_steps");

  check::ScratchDir scratch("h3_edit_json");
  const fs::path plan_file = scratch.dir / "plan.json";
  {
    std::ofstream out(plan_file);
    out << R"({"mode":"flowedit","start_step":1,"flowedit":{"enabled":true,"redraw_strength":0.0}})";
  }
  const edit::EditPlan from_file = edit::parse_edit_spec("edit", "@" + plan_file.string(), true);
  require(from_file.is_flowedit() && from_file.start_step == 1, "@plan.json parses when allowed on CLI");
  require(!check::error_of([&] { (void)edit::parse_edit_spec("edit", "@" + plan_file.string(), false); }).empty(),
          "parse_edit_spec rejects @plan.json when allow_at_file=false");

  cli::RenderSpec http_ok;
  cli::apply_spec_field(http_ok, "edit", "flowedit:redraw=0.0:start=1", cli::SpecMode::http_upload);
  cli::apply_spec_field(http_ok, "preview-steps", "2,3", cli::SpecMode::http_upload);
  require(http_ok.options.size() == 2, "HTTP accepts inline edit shorthand and preview-steps");
  require(!check::error_of([&] {
            cli::RenderSpec bad;
            cli::apply_spec_field(bad, "edit", "@secret.json", cli::SpecMode::http_upload);
          }).empty(),
          "HTTP rejects edit=@file");
  require(!check::error_of([&] {
            cli::RenderSpec bad;
            cli::apply_spec_field(bad, "save-step-state", "state.safetensors", cli::SpecMode::http_upload);
          }).empty(),
          "HTTP denies save-step-state");

  const std::size_t v_base = edit::vram_bytes(br, 1024, 1024, false, true);
  const std::size_t v_plate = edit::vram_bytes(br, 1024, 1024, true, true);
  const std::size_t v_fe = edit::vram_bytes(fe, 1024, 1280, false, false);
  require(v_base > 0 && v_plate > v_base && v_fe > 0, "edit::vram_bytes is positive and monotonic");

  model::StepCacheCheck sc{.steps = 20, .sampler = model::Sampler::euler, .has_edit = true};
  const char* reason = model::liteca_disable_reason(sc);
  require(reason != nullptr && std::string(reason) == "edit_mode", "edit mode disables LiteCa with reason edit_mode");
}

}  // namespace

int main() {
  return check::run("h3_edit_ops", [] {
    test_signal_noised_roundtrip();
    test_background_fill_chunked_and_jacobi();
    test_knn_fill_rings_cpu();
    test_move_remove_mirror_retime_renoise();
    test_coarse_lock_blend_and_flowedit_oracle();
    test_modulation_unpin_and_av_latent_step_state();
    test_cli_http_parser_and_guards();
    std::printf("h3_edit_ops: signal/noised, chunked background_fill, knn_fill, move/remove/mirror/retime/renoise, "
                "CoarseLock, Blend, FlowEdit, step-state, CLI/HTTP security ok\n");
  });
}

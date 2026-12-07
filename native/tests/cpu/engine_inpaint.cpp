#include "check.h"
#include "engine/inpaint.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace h3;
using namespace h3::engine;

namespace {

std::vector<std::uint8_t> make_rgb(int frames, int h, int w, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  std::vector<std::uint8_t> out(std::size_t(frames) * h * w * 3);
  for (std::size_t i = 0; i < std::size_t(frames) * h * w; ++i) {
    out[3 * i] = r, out[3 * i + 1] = g, out[3 * i + 2] = b;
  }
  return out;
}

void test_mask_spec_and_options() {
  const MaskSpec m1 = inpaint::parse_mask_spec("mask", "dir/sub/m.png:invert:grow=12:feather=8");
  check::require(m1.path == "dir/sub/m.png" && m1.invert && m1.grow_px == 12 && m1.feather_px == 8,
                 "parse_mask_spec parses path and all modifiers");
  const MaskSpec m2 = inpaint::parse_mask_spec("mask", "C:\\tmp\\mask.png:grow=4");
  check::require(m2.path == "C:\\tmp\\mask.png" && !m2.invert && m2.grow_px == 4 && m2.feather_px == 0,
                 "parse_mask_spec preserves Windows drive colon");
  check::require(inpaint::parse_mask_spec("mask", "off").empty(), "mask=off clears spec");
  check::require(!check::error_of([&] { inpaint::parse_mask_spec("mask", "m.png:bogus"); }).empty(),
                 "unknown mask modifier throws");
  check::require(!check::error_of([&] { inpaint::parse_mask_spec("mask", "m.png:grow=-1"); }).empty(),
                 "negative grow throws");

  const std::vector<std::string_view> pairs = {
      "canvas=src.png", "mask=mask.png:invert:grow=6:feather=10", "denoise=0.5", "diff-diffusion=on", "facefix=on"};
  const model::Options opts = model::parse(pairs);
  check::require(opts.canvas == "src.png", "options parses canvas");
  check::require(opts.mask.path == "mask.png" && opts.mask.invert && opts.mask.grow_px == 6 && opts.mask.feather_px == 10,
                 "options parses mask modifiers");
  check::require(std::abs(opts.pack.denoise - 0.5f) < 1e-6f, "options parses denoise");
  check::require(opts.pack.diff_diffusion == DiffDiffusion::on, "options parses diff-diffusion");
  check::require(opts.pack.is_facefix, "options parses facefix");
  check::require(!check::error_of([&] {
                   const std::vector<std::string_view> bad = {"denoise=0"};
                   (void)model::parse(bad);
                 }).empty(),
                 "denoise=0 throws");
  check::require(!check::error_of([&] {
                   const std::vector<std::string_view> bad = {"denoise=1.2"};
                   (void)model::parse(bad);
                 }).empty(),
                 "denoise>1 throws");
}

void test_mask_ops_and_latent_reduction() {
  constexpr int w = 64, h = 64;
  std::vector<std::uint8_t> rgb = make_rgb(1, h, w, 0, 0, 0);
  rgb[(std::size_t(32) * w + 32) * 3] = 255;
  rgb[(std::size_t(32) * w + 32) * 3 + 1] = 255;
  rgb[(std::size_t(32) * w + 32) * 3 + 2] = 255;

  const MaskSpec grow_spec{"", false, 3, 0};
  const std::vector<float> grown = inpaint::mask_from_rgb(rgb.data(), 1, h, w, 1, h, w, grow_spec);
  check::require(grown[35 * w + 35] == 1.f && grown[29 * w + 29] == 1.f, "grow=3 dilates +/-3 px");
  check::require(grown[36 * w + 32] == 0.f && grown[28 * w + 32] == 0.f, "grow=3 stays 0 outside radius");

  const MaskSpec inv_spec{"", true, 0, 0};
  const std::vector<float> inv = inpaint::mask_from_rgb(rgb.data(), 1, h, w, 1, h, w, inv_spec);
  check::require(inv[32 * w + 32] == 0.f && inv[0] == 1.f, "invert flips 0 and 1");

  const MaskSpec feat_spec{"", false, 6, 6};
  const std::vector<float> feat = inpaint::mask_from_rgb(rgb.data(), 1, h, w, 1, h, w, feat_spec);
  check::require(inpaint::has_soft_mask(feat), "feathered mask has soft values in (0, 1)");
  check::require(feat[0] == 0.f, "feathered mask stays strictly 0 outside feather halo");

  constexpr int frames = 22;
  std::vector<float> vid_mask(std::size_t(frames) * h * w, 0.f);
  vid_mask[(std::size_t(3) * h + 17) * w + 33] = 0.75f;
  std::vector<int> starts;
  const std::vector<float> lat_mask =
      inpaint::reduce_mask_to_latent(vid_mask, frames, h, w, h3_mask_grid(frames, starts));
  const int t_lat = latent_frames(frames), h_lat = h / 16, w_lat = w / 16;
  check::require(t_lat == 7 && lat_mask.size() == std::size_t(model::latent_channels) * t_lat * h_lat * w_lat,
                 "22f reduces to 7 latent frames across 24 channels");
  const std::size_t plane = std::size_t(t_lat) * h_lat * w_lat;
  const std::size_t hit = (std::size_t(1) * h_lat + 1) * w_lat + 2;
  for (int c = 0; c < model::latent_channels; ++c) {
    check::require(std::abs(lat_mask[std::size_t(c) * plane + hit] - 0.75f) < 1e-6f,
                   "3-stage amax hits exact (tau=1, ly=1, lx=2) cell across all 24 channels");
    check::require(lat_mask[std::size_t(c) * plane + 0] == 0.f, "untouched latent cell remains 0");
  }
}

void test_denoise_sigmas() {
  const std::vector<float> knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  const std::vector<float> full = inpaint::denoise_sigmas(knots, 1.f, model::shift_video);
  check::require(full == knots, "denoise=1.0 preserves knots verbatim");

  const std::vector<float> half = inpaint::denoise_sigmas(knots, 0.5f, model::shift_video);
  check::require(half.size() >= 4, "denoise=0.5 produces multi-step schedule");
  check::require(std::abs(half.front() - 0.5f) < 1e-6f && half.back() == 0.f,
                 "denoise=0.5 starts at 0.5 and ends at 0.0");
  for (std::size_t i = 1; i < half.size(); ++i)
    check::require(half[i] < half[i - 1], "denoise sigmas strictly decrease");
}

void test_facefix_crop_and_compositing() {
  constexpr int w = 768, h = 768;
  std::vector<float> mask(std::size_t(h) * w, 0.f);
  for (int y = 200; y < 320; ++y)
    for (int x = 300; x < 420; ++x) mask[std::size_t(y) * w + x] = 1.f;

  const inpaint::CropPlan plan = inpaint::plan_facefix_crop(mask, 1, h, w, 0.0);
  check::require(plan.active, "facefix plan active");
  check::require(plan.w % 32 == 0 && plan.h % 32 == 0 && plan.render_w % 32 == 0 && plan.render_h % 32 == 0,
                 "crop and render sizes snap to multiples of 32");
  check::require(plan.x <= 240 && plan.x + plan.w >= 480 && plan.y <= 140 && plan.y + plan.h >= 380,
                 "crop encloses mask with 0.5x padding");
  check::require(plan.render_w * plan.render_h >= 250000, "small face crop upscales to >= 0.26 MP");

  const std::vector<std::uint8_t> orig = make_rgb(1, h, w, 40, 80, 120);
  const std::vector<std::uint8_t> gen_full = make_rgb(1, h, w, 220, 180, 60);
  const std::vector<std::uint8_t> comp = inpaint::composite_full(orig.data(), gen_full.data(), mask, 1, h, w, 0);
  int outside_diff = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (mask[std::size_t(y) * w + x] == 0.f) {
        const std::size_t p = (std::size_t(y) * w + x) * 3;
        for (int c = 0; c < 3; ++c) outside_diff = std::max(outside_diff, std::abs(int(comp[p + c]) - int(orig[p + c])));
      }
    }
  }
  check::require(outside_diff == 0, "composite_full is bit-exact outside mask");
  const std::size_t center = (std::size_t(260) * w + 360) * 3;
  check::require(comp[center] == 220 && comp[center + 1] == 180 && comp[center + 2] == 60,
                 "composite_full uses generated pixels inside mask");

  const std::vector<std::uint8_t> gen_crop = make_rgb(1, plan.render_h, plan.render_w, 210, 170, 50);
  const std::vector<std::uint8_t> pasted = inpaint::paste_back_crop(orig.data(), gen_crop.data(), mask, 1, plan, 0);
  int paste_outside_diff = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (mask[std::size_t(y) * w + x] == 0.f) {
        const std::size_t p = (std::size_t(y) * w + x) * 3;
        for (int c = 0; c < 3; ++c)
          paste_outside_diff = std::max(paste_outside_diff, std::abs(int(pasted[p + c]) - int(orig[p + c])));
      }
    }
  }
  check::require(paste_outside_diff == 0, "paste_back_crop is bit-exact outside mask");
  check::require(std::abs(int(pasted[center]) - 210) <= 1, "paste_back_crop transfers generated pixels at center");
}

void test_pack_and_modulation_invariants() {
  Encoded enc;
  enc.prompt.tags = {1, 1, 1, 1};
  enc.prompt.states.assign(4 * model::text_dim, __nv_bfloat16{});
  const int t = 7, lh = 8, lw = 8;
  const std::size_t vf = std::size_t(model::latent_channels) * t * lh * lw;
  enc.canvas.t = t, enc.canvas.h = lh, enc.canvas.w = lw;
  enc.canvas.latent.assign(vf, 0.25f);
  enc.canvas.mask.assign(vf, 0.f);
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int f = 0; f < t; ++f) {
      for (int y = 2; y < 6; ++y) {
        for (int x = 2; x < 6; ++x) {
          const float val = (y == 2 || y == 5 || x == 2 || x == 5) ? 0.01f : 1.f;
          enc.canvas.mask[((std::size_t(c) * t + f) * lh + y) * lw + x] = val;
        }
      }
    }
  }

  h3_inputs in{};
  in.prompt = "test";
  in.width = lw * 16, in.height = lh * 16, in.frames = 22, in.seed = 42;
  PackSettings settings;
  settings.knots = {1.0f, 0.92f, 0.75f, 0.45f, 0.0f};
  settings.audio_mode = AudioMode::none;
  settings.denoise = 0.5f;
  settings.diff_diffusion = DiffDiffusion::off;

  const model::Request req = pack(enc, in, settings);
  check::require(!req.diff_diffusion, "diff_diffusion=off disables diff diffusion");
  check::require(std::abs(req.sigmas.front() - 0.5f) < 1e-6f, "pack applies denoise schedule");
  check::require(req.clean_video == enc.canvas.latent && req.mask_video == enc.canvas.mask,
                 "pack populates clean_video and mask_video from canvas");

  const model::Modulation mod = model::assign_modulation(req, req.sigmas[0]);
  const float pin = std::max(1.f - req.sigmas[0], 0.999f);
  for (std::size_t i = 0; i < mod.video_head_t.size(); ++i) {
    const float ti = mod.timesteps[std::size_t(mod.video_head_t[i])];
    const int py = int((i % 16) / 4), px = int(i % 4);
    if (py >= 1 && py <= 2 && px >= 1 && px <= 2) {
      check::require(ti < pin, "partially masked patch (m=0.01) rounds UP and never pins to 0.999");
    } else {
      check::require(ti == pin, "unmasked patch pins to 0.999");
    }
  }

  settings.diff_diffusion = DiffDiffusion::auto_;
  const model::Request dd_req = pack(enc, in, settings);
  check::require(dd_req.diff_diffusion, "diff_diffusion=auto activates on soft mask");
  const float tau0 = model::diff_threshold_for_step(dd_req, 0, false);
  const float tau_last = model::diff_threshold_for_step(dd_req, int(dd_req.sigmas.size()) - 2, true);
  check::require(tau0 > 0.f && tau0 < 1.f && tau_last < 0.f,
                 "diff threshold active on early steps and soft-blend on final output step");
  const model::Modulation dd_mod = model::assign_modulation(dd_req, dd_req.sigmas[0], tau0);
  check::require(dd_mod.timesteps.size() <= 4, "diff diffusion bounds timesteps to binary active/pin");

  model::ContextWindow win;
  win.layout = req.layout;
  win.video_begin = 2;
  win.video_len = 5;
  const model::Request wreq = model::make_window_request(req, win);
  check::require(wreq.clean_video.size() == std::size_t(model::latent_channels) * 5 * lh * lw &&
                     wreq.mask_video.size() == wreq.clean_video.size(),
                 "make_window_request preserves per-window clean_video and mask_video slices");
  check::require(std::abs(wreq.clean_video[0] - 0.25f) < 1e-6f, "window slice preserves clean_video data");

  model::Request split = req;
  std::fill(split.mask_video.begin(), split.mask_video.end(), 1.f);
  for (int c = 0; c < model::latent_channels; ++c) {
    for (int py = 0; py < 4; ++py) {
      for (int px = 0; px < 4; ++px) {
        const float w0_val = float(py * 2 + (px / 2) + 1) * 0.1f;
        const float w1_val = ((py + px) & 1) ? 0.f : 1.f;
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            const int y = py * 2 + dy, x = px * 2 + dx;
            split.mask_video[((std::size_t(c) * t + 0) * lh + y) * lw + x] = w0_val;
            for (int f = 4; f < 7; ++f)
              split.mask_video[((std::size_t(c) * t + f) * lh + y) * lw + x] = w1_val;
          }
      }
    }
  }
  model::ContextWindow w0{}, w1{};
  w0.layout = req.layout; w0.video_begin = 0; w0.video_len = 3;
  w1.layout = req.layout; w1.video_begin = 4; w1.video_len = 3;
  const std::vector<model::ContextWindow> pair = {w0, w1};
  const model::Modulation m0 = model::assign_modulation(model::make_window_request(split, w0), split.sigmas[0]);
  const model::Modulation m1 = model::assign_modulation(model::make_window_request(split, w1), split.sigmas[0]);
  const model::Request agg = model::make_window_request(split, pair, 0);
  check::require(m0.timesteps.size() > m1.timesteps.size() && !m0.use_row_mod && m1.use_row_mod &&
                     m1.ranges.size() > m0.ranges.size(),
                 "split windows separate timestep maximum from range/row_mod maximum");
  check::require(agg.min_timesteps >= int(m0.timesteps.size()) && agg.min_ranges >= int(m1.ranges.size()) &&
                     agg.force_row_mod && agg.force_video_head_t,
                 "make_window_request captures independent modulation maxima across all windows");

  model::Request unmasked = req;
  unmasked.mask_video.clear();
  unmasked.mask_audio.clear();
  unmasked.audio_t = 20;
  unmasked.audio.assign(std::size_t(model::audio_in) * model::audio_streams * 20, 0.f);
  unmasked.clean_audio.assign(unmasked.audio.size(), 0.f);
  unmasked.noise_audio.assign(unmasked.audio.size(), 0.f);
  model::ContextWindow p0{}, p1{};
  p0.layout = req.layout;
  p0.video_begin = 0; p0.video_len = 7; p0.audio_begin = 0; p0.audio_len = 20;
  p1.layout = req.layout;
  p1.video_begin = 0; p1.video_len = 7; p1.audio_begin = 0; p1.audio_len = 20;
  p1.pin_video = {2, 4};
  p1.pin_audio = {3, 8};
  const std::vector<model::ContextWindow> warmup_pair = {p0, p1};
  const model::Request avg_req = model::make_window_request(unmasked, warmup_pair, 0);
  check::require(avg_req.mask_video.empty() && avg_req.mask_audio.empty(),
                 "make_window_request(seq_steps=0) keeps mask_video and mask_audio empty");
  const model::Request wu_req = model::make_window_request(unmasked, warmup_pair, 2);
  const model::Request p1_req = model::make_window_request(unmasked, p1);
  check::require(p1_req.mask_audio[0] == 1.f && p1_req.mask_audio[2] == 1.f && p1_req.mask_audio[3] == 0.f &&
                     p1_req.mask_audio[7] == 0.f && p1_req.mask_audio[8] == 1.f && p1_req.mask_audio[19] == 1.f,
                 "make_window_request pins interior audio span [pin_audio.begin, pin_audio.end) only");
  const model::Modulation p1_mod = model::assign_modulation(p1_req, unmasked.sigmas[0]);
  check::require(!wu_req.mask_video.empty() && !wu_req.mask_audio.empty(),
                 "make_window_request(seq_steps>0) allocates masks even when windows[0] is best without pins");
  check::require(wu_req.min_ranges >= int(p1_mod.ranges.size()) && wu_req.min_timesteps >= int(p1_mod.timesteps.size()) &&
                     wu_req.force_video_head_t,
                 "make_window_request(seq_steps>0) captures 3-range Phase 1 video + audio carry modulation maxima");

  {
    auto mk_win = [](int text_n, int cond_n, bool use_base) {
      model::ContextWindow w{};
      std::vector<layout::Segment> segs = {{0, text_n, layout::Kind::text, 0, 0, 0}};
      int row = text_n;
      if (cond_n > 0) { segs.push_back({row, row + cond_n, layout::Kind::cond, 1, 4, 4}); row += cond_n; }
      segs.push_back({row, row + 7 * 16, layout::Kind::video, 7, 4, 4});
      row += 7 * 16;
      w.layout = layout::regroup(segs, std::vector<double>(std::size_t(row) * 3, 0.0),
                                 std::vector<std::uint8_t>(std::size_t(text_n), 1));
      w.video_len = 7;
      if (!use_base) w.text.assign(std::size_t(text_n) * model::text_dim, __nv_bfloat16{});
      w.cond_video.assign(std::size_t(cond_n) * model::video_in, 0.f);
      return w;
    };
    struct Case { int t0, c0; bool base0; int t1, c1; bool base1; int seq_steps; };
    for (const Case& c : std::initializer_list<Case>{
             {4, 16, false, 12, 0, false, 0}, {4, 16, true, 12, 0, false, 2}, {12, 0, false, 4, 16, false, 0},
             {6, 16, false, 18, 16, false, 1}, {4, 0, true, 9, 0, false, 0}}) {
      const std::vector<model::ContextWindow> pair_w = {mk_win(c.t0, c.c0, c.base0), mk_win(c.t1, c.c1, c.base1)};
      const std::size_t want_text = std::max(pair_w[0].text.empty() ? req.text.size() : pair_w[0].text.size(),
                                             pair_w[1].text.empty() ? req.text.size() : pair_w[1].text.size());
      const model::Request agg_w = model::make_window_request(req, pair_w, c.seq_steps);
      check::require(agg_w.text.size() >= want_text &&
                         agg_w.cond_video.size() >= std::max(pair_w[0].cond_video.size(), pair_w[1].cond_video.size()) &&
                         agg_w.layout.rows >= std::max(pair_w[0].layout.rows, pair_w[1].layout.rows),
                     "make_window_request sizes text, cond_video, and layout rows to max across all windows");
    }
  }
}

}

int main() {
  return check::run("engine_inpaint", [] {
    test_mask_spec_and_options();
    test_mask_ops_and_latent_reduction();
    test_denoise_sigmas();
    test_facefix_crop_and_compositing();
    test_pack_and_modulation_invariants();
  });
}

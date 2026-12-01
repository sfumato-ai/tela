// pack(): the DiT's request from the encoded pieces: the packed sequence, the seeded noise and the sigma schedule.
#include "engine/pack.h"

#include "layout/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {
namespace {

using layout::Kind;
using layout::Segment;
using model::audio_in;
using model::audio_streams;
using model::latent_channels;
using model::patch;

constexpr int latent_pixels = 16;  // pixels of the output per latent cell
constexpr std::array<int, 5> frames_per_token = {1, 4, 4, 4, 4};
constexpr double frame_rescale = 5.0 / 3.0;  // time-axis units per pixel frame; one per audio step
constexpr std::size_t row_floats = std::size_t(latent_channels) * patch * patch;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

// ---- seeded counter-based RNG (Philox-4x32-10 + Box-Muller) ---------------------------------------------------------

using Words = std::array<std::uint32_t, 4>;

Words philox(std::uint64_t index, std::uint32_t stream, std::uint64_t seed) {
  Words c = {std::uint32_t(index), std::uint32_t(index >> 32), stream, 0};
  std::uint32_t k0 = std::uint32_t(seed), k1 = std::uint32_t(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = std::uint64_t(0xD2511F53u) * c[0], p1 = std::uint64_t(0xCD9E8D57u) * c[2];
    c = {std::uint32_t(p1 >> 32) ^ c[1] ^ k0, std::uint32_t(p1), std::uint32_t(p0 >> 32) ^ c[3] ^ k1, std::uint32_t(p0)};
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return c;
}

void box_muller(std::uint32_t radius_word, std::uint32_t angle_word, float* out) {
  const float u = (float(radius_word >> 9) + 0.5f) * 0x1p-23f;
  const float angle = float(angle_word >> 8) * 0x1p-24f * 2.f * std::numbers::pi_v<float>;
  const float radius = std::sqrt(-2.f * std::log(u));
  out[0] = radius * std::cos(angle), out[1] = radius * std::sin(angle);
}

enum Stream : std::uint32_t { noise_video_stream, noise_audio_stream, cond_video_stream, cond_audio_stream, step_noise_stream };

std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 4) {
    const Words w = philox(i / 4, stream, seed);
    float z[4];
    box_muller(w[0], w[1], z), box_muller(w[2], w[3], z + 2);
    for (std::size_t j = 0; j < 4 && i + j < count; ++j) out[i + j] = z[j];
  }
  return out;
}

// ---- packed sequence ------------------------------------------------------------------------------------------------

struct Frame {
  int rows = 0, cols = 0;
  std::vector<double> row_at, col_at;
};

Frame frame_of(int h, int w) {
  if (h % patch || w % patch || std::min(h, w) <= 0)
    fail("pack: a latent of " + std::to_string(h) + "x" + std::to_string(w) + " does not split into 2x2 patches");
  const double sqrt_area = std::sqrt(double(h) * w);
  const auto axis = [&](int dim) {
    const double ratio = dim / sqrt_area;
    const int n = dim / patch;
    std::vector<double> at(n);
    for (int i = 0; i < n; ++i) at[i] = (double(i) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0;
    return at;
  };
  return {h / patch, w / patch, axis(h), axis(w)};
}

double frame_span(int k) { return frame_rescale * frames_per_token[k % 5]; }

double time_span(int frames) {
  double sum = 0;
  for (int k = 0; k < frames; ++k) sum += frame_span(k);
  return sum;
}

int count_kept(std::span<const std::uint8_t> keep) {
  return int(std::count_if(keep.begin(), keep.end(), [](std::uint8_t v) { return v != 0; }));
}

struct Sequence {
  std::vector<Segment> segments;
  std::vector<double> positions;  // [rows, 3]
  int rows = 0;

  void add(Kind kind, int n, int t, int h, int w, bool sparse = false) {
    segments.push_back({rows, rows + n, kind, t, h, w, sparse});
    rows += n;
  }
  void text(int n) {
    add(Kind::text, n, 0, 0, 0);
    for (int i = 0; i < n; ++i) positions.insert(positions.end(), {double(i), 0., 0.});
  }
  void emit_video_positions(int t, const Frame& f, double cursor, std::span<const std::uint8_t> keep) {
    double span_sum = 0;
    std::size_t idx = 0;
    for (int k = 0; k < t; ++k) {
      for (int i = 0; i < f.rows; ++i)
        for (int j = 0; j < f.cols; ++j, ++idx)
          if (keep.empty() || keep[idx]) positions.insert(positions.end(), {cursor + span_sum, f.row_at[i], f.col_at[j]});
      span_sum += frame_span(k);
    }
  }
  void video(Kind kind, int t, const Frame& f, double cursor) {
    add(kind, t * f.rows * f.cols, t, f.rows, f.cols);
    emit_video_positions(t, f, cursor, {});
  }
  // Sparse reference grid (CodecOPSD / PCRG): keeps rows where keep[idx] != 0 with exact 3D RoPE.
  void video_sparse(Kind kind, int t, const Frame& f, double cursor, std::span<const std::uint8_t> keep, bool reusable_tail = false) {
    if (keep.empty()) return video(kind, t, f, cursor);
    if (keep.size() != std::size_t(t) * f.rows * f.cols) fail("pack: sparse keep mask size mismatch");
    const int kept = count_kept(keep);
    if (kept <= 0) fail("pack: sparse keep mask keeps 0 tokens");
    // PCRG CACHE-KV guide tokens use t=1 (with h=t*rows) so layout::regroup places them in the contiguous reusable tail.
    add(kind, kept, reusable_tail ? 1 : t, reusable_tail ? t * f.rows : f.rows, f.cols, true);
    emit_video_positions(t, f, cursor, keep);
  }
  void audio(Kind kind, int steps, double cursor, double w_low, double w_high) {
    add(kind, audio_streams * steps, 0, 0, 0);
    for (const double w : {w_low, w_high})
      for (int k = 0; k < steps; ++k) positions.insert(positions.end(), {cursor + double(k), 0., w});
  }
};

// ---- rows & validation ----------------------------------------------------------------------------------------------

std::vector<float> patchify(const std::vector<float>& latent, int t, int h, int w) {
  const int rows_h = h / patch, rows_w = w / patch, width = latent_channels * patch * patch;
  std::vector<float> rows(std::size_t(t) * rows_h * rows_w * width);
  for (int c = 0; c < latent_channels; ++c)
    for (int k = 0; k < t; ++k)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          rows[((std::size_t(k) * rows_h + y / patch) * rows_w + x / patch) * width + c * patch * patch + (y % patch) * patch + x % patch] =
              latent[((std::size_t(c) * t + k) * h + y) * w + x];
  return rows;
}

std::vector<float> audio_rows(const std::vector<float>& latent, int steps) {
  std::vector<float> rows(std::size_t(audio_streams) * steps * audio_in);
  for (int c = 0; c < audio_in; ++c)
    for (int s = 0; s < audio_streams; ++s)
      for (int k = 0; k < steps; ++k) rows[(std::size_t(s) * steps + k) * audio_in + c] = latent[(std::size_t(c) * audio_streams + s) * steps + k];
  return rows;
}

void augment(std::span<float> rows, float aug, std::uint64_t seed, std::uint32_t stream) {
  if (aug >= 1.f) return;
  const std::vector<float> noise = normal(rows.size(), seed, stream);
  const float keep = aug, add = float(1.0 - double(aug));
  for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = keep * rows[i] + add * noise[i];
}

void append_filtered(std::vector<float>& dst, std::span<const float> rows, std::span<const std::uint8_t> keep) {
  if (keep.empty()) {
    dst.insert(dst.end(), rows.begin(), rows.end());
    return;
  }
  for (std::size_t i = 0; i < keep.size(); ++i)
    if (keep[i]) dst.insert(dst.end(), rows.begin() + i * row_floats, rows.begin() + (i + 1) * row_floats);
}

std::vector<float> noise_scaling(float sigma, const std::vector<float>& noise, const std::vector<float>& clean) {
  std::vector<float> x(noise.size());
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = sigma * noise[i] + (1.f - sigma) * clean[i];
  return x;
}

std::span<const Sheet> encoded_sheets(const Encoded& e) {
  if (!e.sheets.empty()) return std::span<const Sheet>(e.sheets);
  if (e.sheet.latent.empty() && e.sheet.h == 0 && e.sheet.w == 0) return {};
  return std::span(&e.sheet, 1);
}

void set_cfg_fields(model::Request& r, const Encoded& e, float cfg_scale) {
  if (cfg_scale > 1.0f && !e.prompt_neg.states.empty()) {
    r.text_uncond = e.prompt_neg.states;
    r.layout_uncond = pack_uncond_layout(r.layout, e.prompt_neg);
    r.cfg_scale = cfg_scale;
  }
}

void check_knots(const std::vector<float>& knots, std::string_view who) {
  if (knots.size() < 2) fail(std::string(who) + ": knots needs at least 2 sigmas");
  for (std::size_t i = 1; i < knots.size(); ++i)
    if (!(knots[i] < knots[i - 1])) fail(std::string(who) + ": knots must decrease");
}

struct PcrgGuideMasks {
  bool active = false;
  std::vector<std::uint8_t> keep_only, cache_only;
  int keep_n = 0, cache_n = 0;
};

PcrgGuideMasks split_pcrg_guide(const Guide& guide, const Frame& frame) {
  PcrgGuideMasks out;
  if (guide.cache.empty()) return out;
  out.active = true;
  const std::size_t total = std::size_t(guide.t) * frame.rows * frame.cols;
  if (guide.cache.size() != total || (!guide.keep.empty() && guide.keep.size() != total))
    fail("pack: PCRG cache/keep mask size mismatch");
  out.keep_only.assign(total, 0);
  out.cache_only.assign(total, 0);
  for (std::size_t i = 0; i < total; ++i) {
    if (!guide.keep.empty() && !guide.keep[i]) continue;
    if (guide.cache[i]) out.cache_only[i] = 1, ++out.cache_n;
    else out.keep_only[i] = 1, ++out.keep_n;
  }
  return out;
}

void check_pieces(const Encoded& e, const Geometry& g, AudioMode audio_mode) {
  const auto refuse = [](const std::string& what) { fail("pack: " + what); };
  const std::size_t text_rows = e.prompt.tags.size();
  if (!text_rows || e.prompt.states.size() != text_rows * model::text_dim)
    refuse("the prompt needs one 5120-wide state and one tag per text row");
  const auto grid = [&](const std::string& name, int got_t, int got_h, int got_w, std::size_t floats, int want_t, int want_h, int want_w) {
    if (got_t != want_t || got_h != want_h || got_w != want_w || floats != std::size_t(latent_channels) * got_t * got_h * got_w)
      refuse(name + " is " + std::to_string(got_t) + "x" + std::to_string(got_h) + "x" + std::to_string(got_w) + " latents with " +
             std::to_string(floats) + " values, the inputs need " + std::to_string(want_t) + "x" + std::to_string(want_h) + "x" + std::to_string(want_w));
  };
  const std::span<const Sheet> sheets = encoded_sheets(e);
  if (sheets.size() != g.sheets.size())
    refuse("got " + std::to_string(sheets.size()) + " encoded sheets, the inputs need " + std::to_string(g.sheets.size()));
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::string label = sheets.size() == 1 ? "the sheet" : "sheet " + std::to_string(i + 1);
    grid(label, 1, sheets[i].h, sheets[i].w, sheets[i].latent.size(), 1, g.sheets[i].height / latent_pixels, g.sheets[i].width / latent_pixels);
  }
  if (g.guide_frames > 0) {
    grid("the guide", e.guide.t, e.guide.h, e.guide.w, e.guide.latent.size(), latent_frames(g.guide_frames),
         g.guide_height / latent_pixels, g.guide_width / latent_pixels);
  }
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : audio_mode;
  const auto latent_size = [](int steps) { return std::size_t(audio_in) * audio_streams * steps; };
  if (eff_audio == AudioMode::forced && g.reference_t <= 0)
    refuse("the render needs the clip's sound (forced audio); pass --audio generate or --audio none for silent inputs");
  if ((eff_audio == AudioMode::forced || (eff_audio == AudioMode::generate && g.reference_t > 0)) &&
      (e.sound.reference_t != g.reference_t || e.sound.reference.size() != latent_size(e.sound.reference_t)))
    refuse("the sound's reference has " + std::to_string(e.sound.reference_t) + " audio steps, the inputs need " + std::to_string(g.reference_t));
  if (eff_audio == AudioMode::forced &&
      (e.sound.target_t != g.audio_t || e.sound.target.size() != latent_size(e.sound.target_t)))
    refuse("the sound's target has " + std::to_string(e.sound.target_t) + " audio steps, the target needs " + std::to_string(g.audio_t));
}

struct SequenceSlice {
  const std::vector<std::uint8_t>& prompt_tags;
  std::span<const Sheet> sheets;
  const std::vector<std::vector<float>>& sheet_rows;
  const Frame& target;
  int video_t = 0;
  int audio_t = 0;
  bool has_ref_audio = false;
  int ref_audio_t = 0;
  bool has_guide = false;
  const Frame& guide;
  int guide_t = 0;
  std::span<const float> guide_rows;
  std::span<const std::uint8_t> guide_keep;
  bool pcrg_active = false;
  std::span<const std::uint8_t> pcrg_keep;
  std::span<const std::uint8_t> pcrg_cache;
  double rope_shift = 0.0;
};

struct PackedSequence {
  layout::Layout layout;
  std::vector<float> cond_video;
};

// Shared sequence + cond_video builder for both full-sequence pack() (rope_shift=0) and MultiDiffusion windows.
PackedSequence pack_sequence(const SequenceSlice& s) {
  const int text_rows = int(s.prompt_tags.size());
  Sequence seq;
  double cursor = double(text_rows);
  seq.text(text_rows);
  const double ref_cursor = cursor + double(s.sheets.size()) + s.rope_shift;
  const bool has_pcrg_keep = s.has_guide && s.pcrg_active && count_kept(s.pcrg_keep) > 0;
  const bool has_pcrg_cache = s.has_guide && s.pcrg_active && count_kept(s.pcrg_cache) > 0;

  const auto guide_tail = [&]() -> std::span<const std::uint8_t> {
    if (!s.has_guide) return {};
    if (s.pcrg_active) return has_pcrg_cache ? s.pcrg_cache : std::span<const std::uint8_t>{};
    return s.guide_keep;
  }();
  const bool emit_guide_tail = s.has_guide && (!s.pcrg_active || has_pcrg_cache);

  if (has_pcrg_keep) seq.video_sparse(Kind::cond, s.guide_t, s.guide, ref_cursor, s.pcrg_keep, false);
  for (const Sheet& sh : s.sheets) {
    seq.video_sparse(Kind::ref_img, 1, frame_of(sh.h, sh.w), cursor, sh.keep);
    cursor += 1.0;
  }
  if (s.has_ref_audio && s.ref_audio_t > 0) {
    const Frame& audio_ref_frame = s.has_guide ? s.guide : s.target;
    seq.audio(Kind::ref_audio, s.ref_audio_t, ref_cursor, audio_ref_frame.col_at.front(), audio_ref_frame.col_at.back());
  }
  if (emit_guide_tail) seq.video_sparse(Kind::ref_img, s.guide_t, s.guide, ref_cursor, guide_tail, s.pcrg_active);
  const double target_cursor =
      ref_cursor + std::max(s.has_ref_audio ? double(s.ref_audio_t) : 0.0, s.has_guide ? time_span(s.guide_t) : 0.0);
  if (s.audio_t > 0) seq.audio(Kind::audio, s.audio_t, target_cursor, s.target.col_at.front(), s.target.col_at.back());
  seq.video(Kind::video, s.video_t, s.target, target_cursor);

  PackedSequence out;
  out.layout = layout::regroup(seq.segments, seq.positions, s.prompt_tags);
  if (has_pcrg_keep) append_filtered(out.cond_video, s.guide_rows, s.pcrg_keep);
  for (std::size_t si = 0; si < s.sheets.size(); ++si) append_filtered(out.cond_video, s.sheet_rows[si], s.sheets[si].keep);
  if (emit_guide_tail) append_filtered(out.cond_video, s.guide_rows, guide_tail);
  return out;
}

std::vector<std::vector<float>> build_sheet_rows(std::span<const Sheet> sheets, float visual_aug, std::uint64_t seed) {
  std::vector<std::vector<float>> out;
  out.reserve(sheets.size());
  for (const Sheet& s : sheets) {
    std::vector<float> rows = patchify(s.latent, 1, s.h, s.w);
    augment(rows, visual_aug, seed, cond_video_stream);
    out.push_back(std::move(rows));
  }
  return out;
}

void init_request_noise(model::Request& r, const Encoded& e, const Geometry& g, AudioMode eff_audio,
                        const h3_inputs& inputs, const PackSettings& settings, bool allow_cfg) {
  const std::uint64_t seed = inputs.seed;
  r.text = e.prompt.states;
  r.visual_aug = settings.visual_aug, r.audio_aug = settings.audio_aug;
  r.video_t = g.video_t, r.video_h = g.height / latent_pixels, r.video_w = g.width / latent_pixels, r.audio_t = g.audio_t;
  const std::size_t video_floats = std::size_t(latent_channels) * r.video_t * r.video_h * r.video_w;
  const std::size_t audio_floats = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.shift_video = settings.shift_video, r.shift_audio = settings.shift_audio;
  r.audio_scale = settings.shift_video / settings.shift_audio;

  r.noise_video = normal(video_floats, seed, noise_video_stream);
  r.clean_video.assign(video_floats, 0.f);
  if (audio_floats > 0) {
    r.noise_audio = normal(audio_floats, seed, noise_audio_stream);
    if (eff_audio == AudioMode::forced) {
      r.clean_audio = e.sound.target;
      for (float& value : r.clean_audio) value *= r.audio_scale;
      r.mask_audio.assign(audio_floats, 0.f);
    } else {
      r.clean_audio.assign(audio_floats, 0.f);
      r.mask_audio.clear();
    }
  }
  r.sigmas = settings.knots;
  r.video = noise_scaling(r.sigmas.front(), r.noise_video, r.clean_video);
  if (audio_floats > 0) r.audio = noise_scaling(r.sigmas.front(), r.noise_audio, r.clean_audio);

  r.sampler = settings.sampler;
  const int noises = model::noise_count(settings.sampler, int(r.sigmas.size()) - 1);
  for (int i = 0; i < noises; ++i) {
    r.step_noise_video.push_back(normal(video_floats, seed, step_noise_stream + 2 * i));
    if (audio_floats > 0) r.step_noise_audio.push_back(normal(audio_floats, seed, step_noise_stream + 2 * i + 1));
    else r.step_noise_audio.emplace_back();
  }
  if (allow_cfg) set_cfg_fields(r, e, inputs.cfg_scale);
}

}  // namespace

model::Request pack(const Encoded& e, const h3_inputs& inputs, const PackSettings& settings) {
  const Geometry g = geometry(inputs, settings);
  check_pieces(e, g, settings.audio_mode);
  check_knots(settings.knots, "pack");

  const std::span<const Sheet> sheets = encoded_sheets(e);
  const Frame target = frame_of(g.height / latent_pixels, g.width / latent_pixels);
  const bool has_guide = g.guide_frames > 0;
  const Frame guide = has_guide ? frame_of(e.guide.h, e.guide.w) : Frame{};
  const PcrgGuideMasks pcrg = has_guide ? split_pcrg_guide(e.guide, guide) : PcrgGuideMasks{};
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : settings.audio_mode;
  const bool has_ref_audio = eff_audio != AudioMode::none && g.reference_t > 0;
  const std::uint64_t seed = inputs.seed;

  std::vector<float> guide_rows;
  if (has_guide) {
    guide_rows = patchify(e.guide.latent, e.guide.t, e.guide.h, e.guide.w);
    augment(guide_rows, settings.visual_aug, seed, cond_video_stream);
  }
  const std::vector<std::vector<float>> sheet_rows = build_sheet_rows(sheets, settings.visual_aug, seed);

  PackedSequence packed = pack_sequence({
      .prompt_tags = e.prompt.tags,
      .sheets = sheets,
      .sheet_rows = sheet_rows,
      .target = target,
      .video_t = g.video_t,
      .audio_t = g.audio_t,
      .has_ref_audio = has_ref_audio,
      .ref_audio_t = g.reference_t,
      .has_guide = has_guide,
      .guide = guide,
      .guide_t = e.guide.t,
      .guide_rows = guide_rows,
      .guide_keep = e.guide.keep,
      .pcrg_active = pcrg.active,
      .pcrg_keep = pcrg.keep_only,
      .pcrg_cache = pcrg.cache_only,
      .rope_shift = 0.0,
  });

  model::Request r;
  r.layout = std::move(packed.layout);
  r.cond_video = std::move(packed.cond_video);
  if (has_ref_audio) {
    r.cond_audio = audio_rows(e.sound.reference, e.sound.reference_t);
    augment(r.cond_audio, settings.audio_aug, seed, cond_audio_stream);
  }
  init_request_noise(r, e, g, eff_audio, inputs, settings, /*allow_cfg=*/true);
  return r;
}

int snap_window_tokens(int frames) {
  const int j = std::max(2, (frames - 5 + 8) / 17);
  return 5 * j + 2;
}

int window_pixel_frames(int latent_t) {
  if (latent_t <= 2) return 5;
  return (latent_t - 2) / 5 * 17 + 5;
}

int window_audio_ticks(int latent_t) {
  return int(std::nearbyint(double(window_pixel_frames(latent_t)) * frame_rescale));
}

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last) {
  std::vector<float> w(std::max(0, len), 1.f);
  if (len <= 1) return w;
  const float mid = 0.5f * float(len + 1);
  for (int j = 0; j < len; ++j) {
    const float left = is_first ? mid : float(j + 1);
    const float right = is_last ? mid : float(len - j);
    w[j] = std::min({left, right, mid}) / mid;
  }
  return w;
}

WindowPlan plan_windows(int total_video_t, int total_audio_t, int total_ref_audio_t,
                        int window_frames, int window_overlap, std::size_t effective_vram_budget,
                        int video_h, int video_w) {
  auto single = [&] {
    Window w{.video_begin = 0, .video_len = total_video_t, .audio_begin = 0, .audio_len = total_audio_t,
             .ref_audio_begin = 0, .ref_audio_len = total_ref_audio_t, .time_origin = 0.0,
             .video_weights = pyramid_weights(total_video_t, true, true),
             .audio_weights = pyramid_weights(total_audio_t, true, true)};
    return WindowPlan{.window_t = total_video_t, .stride_t = total_video_t, .overlap_t = 0, .windows = {std::move(w)}};
  };

  if (total_video_t < 12 || (total_video_t - 2) % 5 != 0) return single();

  int win_t = 0;
  bool auto_windowed = false;
  std::size_t est_single_pass_bytes = 0;
  if (window_frames > 0) {
    win_t = snap_window_tokens(window_frames);
    if (total_video_t <= win_t) return single();
  } else {
    // Estimate single-pass DiT VRAM (~400 MiB base + ~78 KiB/row across video, guide, audio, sheet, and text tokens +
    // ~2.5 GiB non-block weights/ring/margin). Window only on explicit --window-frames or when single-pass exceeds VRAM.
    const std::size_t patches = std::size_t(std::max(1, video_h / patch)) * std::size_t(std::max(1, video_w / patch));
    const std::size_t video_tokens = std::size_t(total_video_t) * patches;
    const std::size_t guide_tokens = total_ref_audio_t > 0 ? video_tokens : 0;
    const std::size_t sheet_tokens = patches;
    const std::size_t audio_tokens = std::size_t(audio_streams) * std::size_t(total_audio_t + total_ref_audio_t);
    constexpr std::size_t text_tokens = 256;
    const std::size_t total_tokens = video_tokens + guide_tokens + sheet_tokens + audio_tokens + text_tokens;
    const std::size_t est_arena = (std::size_t(400) << 20) + total_tokens * (std::size_t(78) << 10);
    const std::size_t overhead = std::size_t(2560) << 20;
    est_single_pass_bytes = est_arena + overhead;
    const bool fits_vram = (effective_vram_budget == 0) || (est_single_pass_bytes <= effective_vram_budget);
    if (fits_vram) return single();

    auto_windowed = true;
    if (effective_vram_budget >= (std::size_t(14) << 30)) win_t = 42;       // 141 f (5.875 s), 235 ticks
    else if (effective_vram_budget >= (std::size_t(9) << 30)) win_t = 27;  // 90 f (3.75 s), 150 ticks
    else win_t = 22;                                                       // 73 f (3.04 s), 122 ticks
    if (total_video_t <= win_t) return single();
  }

  // Enforce MiniMax-H3's 5-token (17-frame) phase alignment: stride must be a positive multiple of 5 so
  // FRAME_PER_TOKEN = (1,4,4,4,4) never shifts phase; default presets pick S = 15 or 30 (exact 85 / 170 audio ticks).
  int stride_t = 0;
  if (window_overlap > 0) {
    const int want_o = std::clamp(int(std::nearbyint(double(window_overlap) * 5.0 / 17.0)), 5, win_t - 5);
    stride_t = std::clamp(((win_t - want_o + 2) / 5) * 5, 5, win_t - 5);
  } else if (win_t >= 27) {
    stride_t = win_t - 12;  // O = 12 tokens (39 f): W=42 -> S=30, W=27 -> S=15
  } else if (win_t == 22) {
    stride_t = 15;          // O = 7 tokens (22 f): exact 85-tick audio stride
  } else {
    stride_t = std::max(5, ((win_t - 7) / 5) * 5);
  }
  const int overlap_t = win_t - stride_t;

  std::vector<int> starts;
  for (int s = 0; s + win_t < total_video_t; s += stride_t) starts.push_back(s);
  const int last_s = total_video_t - win_t;  // guaranteed multiple of 5 since both total_video_t and win_t are 5k+2
  if (starts.empty() || starts.back() != last_s) starts.push_back(last_s);

  const int win_audio = total_audio_t > 0 ? std::min(total_audio_t, window_audio_ticks(win_t)) : 0;
  const int win_ref_audio = total_ref_audio_t > 0 ? std::min(total_ref_audio_t, window_audio_ticks(win_t)) : 0;

  WindowPlan plan;
  plan.window_t = win_t;
  plan.stride_t = stride_t;
  plan.overlap_t = overlap_t;
  plan.auto_windowed = auto_windowed;
  plan.est_single_pass_bytes = est_single_pass_bytes;
  plan.windows.reserve(starts.size());
  const std::size_t count = starts.size();
  for (std::size_t i = 0; i < count; ++i) {
    const int s = starts[i];
    const bool is_first = (i == 0), is_last = (i + 1 == count);
    const double origin = time_span(s);
    const int a_begin = win_audio > 0
                            ? (is_last ? (total_audio_t - win_audio)
                                       : std::clamp(int(std::nearbyint(origin)), 0, total_audio_t - win_audio))
                            : 0;
    const int ref_a_begin = win_ref_audio > 0
                                ? (is_last ? (total_ref_audio_t - win_ref_audio)
                                           : std::clamp(int(std::nearbyint(origin)), 0, total_ref_audio_t - win_ref_audio))
                                : 0;
    Window w;
    w.video_begin = s, w.video_len = win_t;
    w.audio_begin = a_begin, w.audio_len = win_audio;
    w.ref_audio_begin = ref_a_begin, w.ref_audio_len = win_ref_audio;
    w.time_origin = origin;
    w.video_weights = pyramid_weights(win_t, is_first, is_last);
    w.audio_weights = pyramid_weights(win_audio, is_first, is_last);
    plan.windows.push_back(std::move(w));
  }
  return plan;
}

std::vector<std::string> split_prompt_for_windows(std::string_view prompt, const WindowPlan& plan) {
  const std::size_t n_win = plan.windows.size();
  if (n_win <= 1 || prompt.empty()) return {};

  auto trim = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) sv.remove_suffix(1);
    return sv;
  };

  // Explicit per-window delimiter (" || " anywhere, or " | " on single-paragraph prompts).
  // Never rewrites or parses prompt prose behind the caller's back.
  const std::string_view sep = (prompt.find(" || ") != std::string_view::npos)
                                   ? std::string_view(" || ")
                                   : ((prompt.find('\n') == std::string_view::npos &&
                                       prompt.find(" | ") != std::string_view::npos)
                                          ? std::string_view(" | ")
                                          : std::string_view{});
  if (sep.empty()) return {};

  std::vector<std::string> parts;
  std::size_t pos = 0;
  while (pos <= prompt.size()) {
    const std::size_t next = prompt.find(sep, pos);
    const std::string_view seg = trim(next == std::string_view::npos ? prompt.substr(pos) : prompt.substr(pos, next - pos));
    if (!seg.empty()) parts.push_back(std::string(seg));
    if (next == std::string_view::npos) break;
    pos = next + sep.size();
  }
  if (parts.size() < 2) return {};

  std::vector<std::string> out(n_win);
  for (std::size_t wi = 0; wi < n_win; ++wi) out[wi] = parts[std::min(wi, parts.size() - 1)];
  return out;
}

WindowPackContext pack_windows(const Encoded& e, const h3_inputs& inputs, const PackSettings& settings,
                               const WindowPlan& plan, bool is_window_rope_global,
                               std::span<const Prompt> window_prompts) {
  const Geometry g = geometry(inputs, settings);
  check_pieces(e, g, settings.audio_mode);
  check_knots(settings.knots, "pack_windows");
  if (plan.windows.empty()) fail("pack_windows: empty window plan");
  if (plan.is_windowed() && inputs.cfg_scale > 1.0f)
    fail("pack_windows: CFG (--cfg > 1.0) is not supported with windowed MultiDiffusion; use --cfg 1.0 or increase --window-frames");

  WindowPackContext ctx;
  const std::span<const Sheet> sheets = encoded_sheets(e);
  const Frame target = frame_of(g.height / latent_pixels, g.width / latent_pixels);
  const bool has_guide = g.guide_frames > 0;
  const Frame guide = has_guide ? frame_of(e.guide.h, e.guide.w) : Frame{};
  const int guide_cells = guide.rows * guide.cols;
  const PcrgGuideMasks pcrg = has_guide ? split_pcrg_guide(e.guide, guide) : PcrgGuideMasks{};
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : settings.audio_mode;
  const bool has_ref_audio = eff_audio != AudioMode::none && g.reference_t > 0;
  const std::uint64_t seed = inputs.seed;

  // Pre-augment the full guide, sheets, and reference audio once so adjacent windows see bit-identical
  // augmented condition rows on every overlap token.
  std::vector<float> full_guide_rows;
  if (has_guide) {
    full_guide_rows = patchify(e.guide.latent, e.guide.t, e.guide.h, e.guide.w);
    augment(full_guide_rows, settings.visual_aug, seed, cond_video_stream);
  }
  const std::vector<std::vector<float>> sheet_rows_list = build_sheet_rows(sheets, settings.visual_aug, seed);
  std::vector<float> full_ref_audio_rows;
  if (has_ref_audio) {
    full_ref_audio_rows = audio_rows(e.sound.reference, e.sound.reference_t);
    augment(full_ref_audio_rows, settings.audio_aug, seed, cond_audio_stream);
  }

  if (!window_prompts.empty() && window_prompts.size() != plan.windows.size())
    fail("pack_windows: window_prompts size must match plan.windows size");

  ctx.windows.reserve(plan.windows.size());
  for (std::size_t wi = 0; wi < plan.windows.size(); ++wi) {
    const Window& win = plan.windows[wi];
    const Prompt& win_prompt = window_prompts.empty() ? e.prompt : window_prompts[wi];
    if (win.video_begin < 0 || win.video_len <= 0 || win.video_begin + win.video_len > g.video_t)
      fail("pack_windows: video window out of bounds");
    if (win.video_begin % 5 != 0 || (win.video_len >= 5 && (win.video_len - 2) % 5 != 0))
      fail("pack_windows: window violates MiniMax-H3 5-token phase invariant");
    if (win.audio_begin < 0 || win.audio_len < 0 || win.audio_begin + win.audio_len > g.audio_t)
      fail("pack_windows: audio window out of bounds");
    if (has_ref_audio && (win.ref_audio_begin < 0 || win.ref_audio_len < 0 || win.ref_audio_begin + win.ref_audio_len > g.reference_t))
      fail("pack_windows: reference audio window out of bounds");

    const int g_len = has_guide ? std::min(win.video_len, e.guide.t) : 0;
    const int g_begin = !has_guide ? 0
                                   : ((e.guide.t == g.video_t)
                                          ? win.video_begin
                                          : std::min(win.video_begin, ((e.guide.t - g_len) / 5) * 5));
    const std::size_t g_tok_off = std::size_t(g_begin) * guide_cells;
    const std::size_t g_tok_cnt = std::size_t(g_len) * guide_cells;
    const std::span<const float> win_guide_rows =
        has_guide ? std::span<const float>(full_guide_rows.data() + g_tok_off * row_floats, g_tok_cnt * row_floats)
                  : std::span<const float>{};

    auto slice_mask = [&](const std::vector<std::uint8_t>& mask) -> std::span<const std::uint8_t> {
      if (!has_guide || mask.empty()) return {};
      return std::span<const std::uint8_t>(mask.data() + g_tok_off, g_tok_cnt);
    };
    const std::span<const std::uint8_t> win_keep = slice_mask(e.guide.keep);
    const std::span<const std::uint8_t> win_pcrg_keep = pcrg.active ? slice_mask(pcrg.keep_only) : std::span<const std::uint8_t>{};
    const std::span<const std::uint8_t> win_pcrg_cache = pcrg.active ? slice_mask(pcrg.cache_only) : std::span<const std::uint8_t>{};

    if (plan.is_windowed() && has_guide && !win_keep.empty() && !pcrg.active && count_kept(win_keep) == 0)
      fail("pack_windows: non-uniform sparse guide dropping is not supported with windowed MultiDiffusion; pass --ref-tokens full or increase --window-frames");

    // When is_window_rope_global is true, shift ref_cursor (guide + ref_audio) and target_cursor (video + audio)
    // together by win.time_origin = time_span(video_begin) so overlapping tokens share identical global temporal RoPE.
    PackedSequence packed = pack_sequence({
        .prompt_tags = win_prompt.tags,
        .sheets = sheets,
        .sheet_rows = sheet_rows_list,
        .target = target,
        .video_t = win.video_len,
        .audio_t = win.audio_len,
        .has_ref_audio = has_ref_audio,
        .ref_audio_t = win.ref_audio_len,
        .has_guide = has_guide,
        .guide = guide,
        .guide_t = g_len,
        .guide_rows = win_guide_rows,
        .guide_keep = win_keep,
        .pcrg_active = pcrg.active,
        .pcrg_keep = win_pcrg_keep,
        .pcrg_cache = win_pcrg_cache,
        .rope_shift = is_window_rope_global ? win.time_origin : 0.0,
    });

    if (plan.is_windowed() && !ctx.windows.empty() &&
        (packed.cond_video.size() != ctx.windows.front().cond_video.size() ||
         (window_prompts.empty() && packed.layout.rows != ctx.windows.front().layout.rows)))
      fail("pack_windows: non-uniform sparse guide dropping is not supported with windowed MultiDiffusion; pass --ref-tokens full or increase --window-frames");

    PackedWindow pw;
    pw.layout = std::move(packed.layout);
    pw.cond_video = std::move(packed.cond_video);
    if (!window_prompts.empty()) pw.text = win_prompt.states;
    if (has_ref_audio && win.ref_audio_len > 0) {
      // audio_rows stores stream 0 [0..ref_t) then stream 1 [ref_t..2*ref_t), each row audio_in floats wide.
      pw.cond_audio.reserve(std::size_t(audio_streams) * win.ref_audio_len * audio_in);
      for (int st = 0; st < audio_streams; ++st) {
        const std::size_t off = (std::size_t(st) * e.sound.reference_t + win.ref_audio_begin) * audio_in;
        const std::size_t cnt = std::size_t(win.ref_audio_len) * audio_in;
        pw.cond_audio.insert(pw.cond_audio.end(), full_ref_audio_rows.begin() + off,
                             full_ref_audio_rows.begin() + off + cnt);
      }
    }
    ctx.windows.push_back(std::move(pw));
  }

  init_request_noise(ctx.base_request, e, g, eff_audio, inputs, settings, /*allow_cfg=*/!plan.is_windowed());
  return ctx;
}

layout::Layout pack_uncond_layout(const layout::Layout& cond_layout, const Prompt& prompt_neg) {
  if (cond_layout.segments.empty() || cond_layout.segments.front().kind != Kind::text)
    fail("pack_uncond_layout: conditional layout must begin with a text segment");
  const int neg_rows = int(prompt_neg.tags.size());
  if (neg_rows <= 0 || prompt_neg.states.size() != std::size_t(neg_rows) * model::text_dim)
    fail("pack_uncond_layout: negative prompt needs positive rows and 5120-wide states");
  const int cond_text_rows = cond_layout.segments.front().end - cond_layout.segments.front().begin;
  const double delta_t = double(neg_rows - cond_text_rows);

  std::vector<Segment> segments;
  segments.reserve(cond_layout.segments.size());
  std::vector<double> positions;
  const int new_total = cond_layout.rows - cond_text_rows + neg_rows;
  positions.reserve(std::size_t(new_total) * 3);

  segments.push_back({0, neg_rows, Kind::text, 0, 0, 0, false});
  for (int i = 0; i < neg_rows; ++i) positions.insert(positions.end(), {double(i), 0.0, 0.0});

  int row_cursor = neg_rows;
  for (std::size_t si = 1; si < cond_layout.segments.size(); ++si) {
    const Segment& s = cond_layout.segments[si];
    const int n = s.end - s.begin;
    segments.push_back({row_cursor, row_cursor + n, s.kind, s.t, s.h, s.w, s.is_sparse});
    for (int r_in = s.begin; r_in < s.end; ++r_in) {
      const int er = cond_layout.engine_row[r_in];
      const double* p = cond_layout.positions.data() + std::size_t(er) * 3;
      positions.insert(positions.end(), {p[0] + delta_t, p[1], p[2]});
    }
    row_cursor += n;
  }
  return layout::regroup(segments, positions, prompt_neg.tags);
}

std::vector<float> piflow_sigmas(int steps, float shift_video, float max_raw_t,
                                 float final_step_size_scale, float min_raw_t) {
  if (steps < 1) fail("piflow_sigmas: steps must be at least 1");
  if (!(shift_video > 0.f)) fail("piflow_sigmas: shift_video must be positive");
  if (!(final_step_size_scale > 0.f)) fail("piflow_sigmas: final_step_size_scale must be positive");
  if (max_raw_t <= 0.f) max_raw_t = (steps <= 2) ? 0.93f : (steps == 4 ? 0.96f : 1.0f);
  if (min_raw_t < 0.f || max_raw_t > 1.f || min_raw_t >= max_raw_t)
    fail("piflow_sigmas: require 0 <= min_raw_t < max_raw_t <= 1");

  // Matches Lakonik/ComfyUI-piFlow piflow_scheduler.py::get_piflow_schedule bit-for-bit.
  const float end_t = (max_raw_t - min_raw_t) * final_step_size_scale /
                          (float(steps - 1) + final_step_size_scale) +
                      min_raw_t;
  std::vector<float> sigmas;
  sigmas.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const float raw_t =
        (steps == 1) ? max_raw_t : max_raw_t + (end_t - max_raw_t) * (float(i) / float(steps - 1));
    const float shifted = (shift_video * raw_t) / (1.f + (shift_video - 1.f) * raw_t);
    sigmas.push_back(shifted);
  }
  sigmas.push_back(0.f);
  for (std::size_t i = 1; i < sigmas.size(); ++i)
    if (!(sigmas[i] < sigmas[i - 1]))
      fail("piflow_sigmas: parameters produced a non-strictly-decreasing sigma schedule");
  return sigmas;
}

}  // namespace h3::engine

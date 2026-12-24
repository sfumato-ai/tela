#include "models/h3/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::h3_vk {
namespace {

std::string detect_h3_prefix(const Safetensors& st) noexcept {
  for (const char* pfx : {"model.diffusion_model.", "diffusion_model.", ""}) {
    const std::string p(pfx);
    const bool has_time = st.has(p + "adaln_t_table") || st.has(p + "time_embedder.proj_in.weight");
    if (has_time && st.has(p + "video_patch_proj.weight") && st.has(p + "rope.inv_freq") &&
        st.has(p + "final_layer.video_out.weight")) {
      return p;
    }
  }
  return "\x01";
}

std::string block_quant_stem(int i, std::string_view leaf) {
  return "blocks." + std::to_string(i) + "." + std::string(leaf);
}

bool has_block_linear(const Safetensors& st, const std::string& pfx, int i, std::string_view leaf) noexcept {
  const std::string qstem = block_quant_stem(i, leaf);
  if (vk_nn::LinearW4A4::exists(st, qstem)) return true;
  if (!pfx.empty() && vk_nn::LinearW4A4::exists(st, pfx + qstem)) return true;
  return st.has(pfx + qstem + ".weight");
}

bool is_convrot_linear(const Safetensors& st, const std::string& stem) noexcept {
  const std::string cq = stem + ".comfy_quant";
  if (st.has(cq)) {
    const TensorView& tv = st.at(cq);
    if (tv.data && tv.bytes > 0) {
      const std::string_view sv(reinterpret_cast<const char*>(tv.data), tv.bytes);
      if (sv.find("\"convrot\"") != std::string_view::npos && sv.find("true") != std::string_view::npos) return true;
    }
  }
  if (const auto it = st.metadata().find("_quantization_metadata"); it != st.metadata().end()) {
    if (it->second.find("convrot") != std::string::npos && st.has(stem + ".weight") &&
        st.at(stem + ".weight").dtype == Dtype::i8) {
      return true;
    }
  }
  return false;
}

vk_nn::WeightFormat detect_linear_format(const Safetensors& st, const std::string& stem) noexcept {
  const std::string wk = stem + ".weight";
  if (!st.has(wk)) return vk_nn::WeightFormat::bf16;
  const Dtype dt = st.at(wk).dtype;
  if (dt == Dtype::i8 && st.has(stem + ".weight_scale")) return vk_nn::WeightFormat::int8;
  if (dt == Dtype::u8 && st.has(stem + ".weight_scale")) {
    if (st.has(stem + ".weight_global_scale") || st.at(stem + ".weight_scale").dtype == Dtype::u8) {
      return vk_nn::WeightFormat::nvfp4;
    }
    return vk_nn::WeightFormat::int4;
  }
  return vk_nn::WeightFormat::bf16;
}

vk_nn::Linear load_block_linear(vk::Context& ctx, const Safetensors& st, const std::string& stem, int group_size,
                                const vk_lora::Stack* lora, bool& out_convrot) {
  out_convrot = false;
  const std::string wk = stem + ".weight";
  const std::string bk = stem + ".bias";
  const vk_nn::WeightFormat fmt = detect_linear_format(st, stem);
  if (fmt == vk_nn::WeightFormat::int8) {
    out_convrot = is_convrot_linear(st, stem);
    return vk_nn::Linear::load_int8(ctx, st, wk, stem + ".weight_scale", bk, lora);
  }
  if (fmt == vk_nn::WeightFormat::int4) {
    int gsz = group_size > 0 ? group_size : 32;
    const auto& ws = st.at(stem + ".weight_scale");
    const auto& wv = st.at(wk);
    if (ws.shape.size() == 2 && wv.shape.size() == 2 && ws.shape[1] > 0) {
      const int in_cols = static_cast<int>(wv.shape[1]) * 2;
      gsz = std::max(1, in_cols / static_cast<int>(ws.shape[1]));
    }
    return vk_nn::Linear::load_int4(ctx, st, wk, stem + ".weight_scale", gsz, bk, lora);
  }
  if (fmt == vk_nn::WeightFormat::nvfp4) {
    float gscale = 1.0f;
    if (st.has(stem + ".weight_global_scale")) {
      const auto gs = read_as<float>(st, stem + ".weight_global_scale");
      if (!gs.empty()) gscale = gs[0];
    }
    return vk_nn::Linear::load_nvfp4(ctx, st, wk, stem + ".weight_scale", gscale, bk, lora);
  }
  return vk_nn::Linear::load_bf16(ctx, st, wk, bk, lora);
}

void eval_unpruned_curve(const Safetensors& st, const std::string& pfx, int& out_rows, int& out_dim,
                         std::vector<float>& out_table) {
  const auto w_in = read_as<float>(st, pfx + "time_embedder.proj_in.weight");
  const auto b_in = read_as<float>(st, pfx + "time_embedder.proj_in.bias");
  const auto w_out = read_as<float>(st, pfx + "time_embedder.proj_out.weight");
  const auto b_out = read_as<float>(st, pfx + "time_embedder.proj_out.bias");
  const auto& wi_tv = st.at(pfx + "time_embedder.proj_in.weight");
  const auto& wo_tv = st.at(pfx + "time_embedder.proj_out.weight");
  const int hid = static_cast<int>(wi_tv.shape[0]);
  const int freq_dim = static_cast<int>(wi_tv.shape[1]);
  const int dim = static_cast<int>(wo_tv.shape[0]);
  out_rows = 1025;
  out_dim = dim;
  out_table.assign(std::size_t(out_rows) * std::size_t(dim), 0.0f);

  const int half = freq_dim / 2;
  std::vector<double> freqs(static_cast<std::size_t>(half));
  const double log_max = std::log(10000.0);
  for (int j = 0; j < half; ++j) freqs[std::size_t(j)] = std::exp(-log_max * double(j) / double(half));

  std::vector<double> sin_emb(static_cast<std::size_t>(freq_dim));
  std::vector<double> h1(static_cast<std::size_t>(hid));
  for (int r = 0; r < out_rows; ++r) {
    const double t = double(r) / double(out_rows - 1) * 1000.0;
    for (int j = 0; j < half; ++j) {
      const double a = t * freqs[std::size_t(j)];
      sin_emb[std::size_t(j)] = std::cos(a);
      sin_emb[std::size_t(half + j)] = std::sin(a);
    }
    for (int i = 0; i < hid; ++i) {
      double acc = double(b_in[std::size_t(i)]);
      const float* row = w_in.data() + std::size_t(i) * freq_dim;
      for (int j = 0; j < freq_dim; ++j) acc += double(row[j]) * sin_emb[std::size_t(j)];
      h1[std::size_t(i)] = acc / (1.0 + std::exp(-acc));
    }
    float* dst = out_table.data() + std::size_t(r) * dim;
    for (int i = 0; i < dim; ++i) {
      double acc = double(b_out[std::size_t(i)]);
      const float* row = w_out.data() + std::size_t(i) * hid;
      for (int j = 0; j < hid; ++j) acc += double(row[j]) * h1[std::size_t(j)];
      dst[i] = static_cast<float>(acc / (1.0 + std::exp(-acc)));
    }
  }
}

void sample_curve(const std::vector<float>& table, int rows, int dim, float t, std::vector<float>& out) {
  out.assign(std::size_t(dim), 0.0f);
  if (rows <= 0 || dim <= 0) return;
  const float pos = std::clamp(t, 0.0f, 1.0f) * float(std::max(0, rows - 1));
  const int lo = std::min(rows - 1, static_cast<int>(std::floor(pos)));
  const int hi = std::min(rows - 1, lo + 1);
  const float frac = pos - float(lo);
  for (int c = 0; c < dim; ++c) {
    out[std::size_t(c)] =
        table[std::size_t(lo) * dim + c] * (1.0f - frac) + table[std::size_t(hi) * dim + c] * frac;
  }
}

constexpr std::array<int, 5> k_frames_per_token = {1, 4, 4, 4, 4};
constexpr double k_frame_rescale = 5.0 / 3.0;

double frame_span(int k) noexcept { return k_frame_rescale * double(k_frames_per_token[static_cast<std::size_t>(k % 5)]); }

std::vector<double> spatial_axis(int dim, int h, int w) {
  const double ratio = double(dim) / std::sqrt(double(h) * double(w));
  const int n = dim / 2;
  std::vector<double> at(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    at[static_cast<std::size_t>(i)] = (double(i) * (ratio / double(n)) + (1.0 - ratio) / 2.0) * 32.0;
  }
  return at;
}

PddBlend blend_on_pdd_grid(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
  if (pdd_steps < 1) throw std::runtime_error("h3_vk: pdd_steps must be positive");
  const int gsz = std::min(pdd_steps + 1, static_cast<int>(grid.size()));
  if (gsz < 2) throw std::runtime_error("h3_vk: pdd grid needs at least 2 sigmas");
  const int bins = gsz - 1;
  const double hi = double(sigma);
  const double lo = double(sigma_next);

  double total = 0.0;
  for (int k = 0; k < bins; ++k) {
    const double ov = std::min(hi, double(grid[std::size_t(k)])) - std::max(lo, double(grid[std::size_t(k + 1)]));
    if (ov > 0.0) total += ov;
  }

  if (!(total > 0.0)) {
    const double mid = 0.5 * (hi + lo);
    int pick = bins - 1;
    if (mid >= double(grid[0])) {
      pick = 0;
    } else {
      for (int k = 0; k < bins; ++k) {
        if (mid >= double(grid[std::size_t(k + 1)])) {
          pick = k;
          break;
        }
      }
    }
    return {.start = pick, .count = 1, .weights = {1.0f}};
  }

  constexpr double k_rel_eps = 1e-4;
  const double min_ov = std::min(total * k_rel_eps, total / double(bins + 1));
  int start = -1, stop = 0;
  for (int k = 0; k < bins; ++k) {
    const double ov = std::min(hi, double(grid[std::size_t(k)])) - std::max(lo, double(grid[std::size_t(k + 1)]));
    if (ov > min_ov) {
      if (start < 0) start = k;
      stop = k + 1;
    }
  }
  const int count = stop - start;
  if (count > 64) throw std::runtime_error("h3_vk: PDD span count exceeds max 64");
  PddBlend out{.start = start, .count = count};
  if (count == 1) return out;
  std::array<double, 64> ovs{};
  double kept = 0.0;
  for (int i = 0; i < count; ++i) {
    const int k = start + i;
    const double ov =
        std::max(0.0, std::min(hi, double(grid[std::size_t(k)])) - std::max(lo, double(grid[std::size_t(k + 1)])));
    ovs[std::size_t(i)] = ov;
    kept += ov;
  }
  for (int i = 0; i < count; ++i) out.weights[std::size_t(i)] = float(ovs[std::size_t(i)] / kept);
  return out;
}

void append_rope_tokens(std::vector<float>& cs, int rot_pairs, std::span<const float> inv_freq, int frames, int h_lat,
                        int w_lat, double time_cursor) {
  const int nf = static_cast<int>(inv_freq.size());
  const int ph = h_lat / 2;
  const int pw = w_lat / 2;
  const std::vector<double> row_at = spatial_axis(h_lat, h_lat, w_lat);
  const std::vector<double> col_at = spatial_axis(w_lat, h_lat, w_lat);
  const std::size_t base_floats = cs.size();
  const int n_tok = frames * ph * pw;
  cs.resize(base_floats + std::size_t(n_tok) * std::size_t(rot_pairs) * 2u, 0.0f);
  int tok = 0;
  double span_sum = 0.0;
  for (int t = 0; t < frames; ++t) {
    for (int py = 0; py < ph; ++py) {
      for (int px = 0; px < pw; ++px, ++tok) {
        const double pos[3] = {time_cursor + span_sum, row_at[std::size_t(py)], col_at[std::size_t(px)]};
        float* dst = cs.data() + base_floats + std::size_t(tok) * std::size_t(rot_pairs) * 2u;
        for (int p = 0; p < rot_pairs; ++p) {
          const int axis = std::min(2, p / nf);
          const float ang = float(pos[axis]) * inv_freq[static_cast<std::size_t>(p % nf)];
          dst[p * 2] = std::cos(ang);
          dst[p * 2 + 1] = std::sin(ang);
        }
      }
    }
    span_sum += frame_span(t);
  }
}

void append_audio_rope_tokens(std::vector<float>& cs, int rot_pairs, std::span<const float> inv_freq, int audio_streams,
                              int audio_t, double time_cursor, double w_low, double w_high) {
  const int nf = static_cast<int>(inv_freq.size());
  const std::size_t base_floats = cs.size();
  const int n_tok = audio_streams * audio_t;
  cs.resize(base_floats + std::size_t(n_tok) * std::size_t(rot_pairs) * 2u, 0.0f);
  int tok = 0;
  for (int pair = 0; pair < audio_streams; ++pair) {
    const double aw = (pair == 0) ? w_low : w_high;
    for (int step = 0; step < audio_t; ++step, ++tok) {
      const double pos[3] = {time_cursor + double(step), 0.0, aw};
      float* dst = cs.data() + base_floats + std::size_t(tok) * std::size_t(rot_pairs) * 2u;
      for (int p = 0; p < rot_pairs; ++p) {
        const int axis = std::min(2, p / nf);
        const float ang = float(pos[axis]) * inv_freq[static_cast<std::size_t>(p % nf)];
        dst[p * 2] = std::cos(ang);
        dst[p * 2 + 1] = std::sin(ang);
      }
    }
  }
}

void record_linear_opt_convrot(vk::Batch& b, vk_ops::Kernels& ops, vk::Arena& arena, const vk_nn::Linear& lin,
                               bool convrot, vk::BufferBinding x, vk::BufferBinding y, int rows) {
  if (convrot && (lin.in_features % 256) == 0) {
    auto sc = arena.scope();
    const vk::BufferBinding x_rot = arena.alloc(std::size_t(rows) * std::size_t(lin.in_features) * 2u);
    ops.record_convrot256_bf16(b, x, x_rot, rows, lin.in_features);
    b.barrier();
    lin.record(b, ops, x_rot, y, rows, &arena);
  } else {
    lin.record(b, ops, x, y, rows, &arena);
  }
}

}

float shift_sigma(float sigma, float from, float to) noexcept {
  const float base = sigma / (from + sigma * (1.0f - from));
  return to * base / (1.0f + (to - 1.0f) * base);
}

std::vector<float> pdd_grid(int pdd_steps, float flow_shift) {
  if (pdd_steps < 1) throw std::runtime_error("h3_vk: pdd_steps must be positive");
  std::vector<float> grid(std::size_t(pdd_steps) + 1u);
  const float s = (std::isfinite(flow_shift) && flow_shift > 0.0f) ? flow_shift : 1.0f;
  for (int k = 0; k <= pdd_steps; ++k) {
    grid[std::size_t(k)] = shift_sigma(float(pdd_steps - k) / float(pdd_steps), 1.0f, s);
  }
  return grid;
}

PddBlend plan_pdd_blend(std::span<const float> pdd_sigmas, int pdd_steps, float cur_v, float next_v,
                        float shift_from, float shift_to) {
  if (pdd_steps <= 1) return {.start = 0, .count = 1, .weights = {1.0f}};
  const bool shifted = shift_from > 0.0f && shift_to > 0.0f && shift_to != shift_from;
  const float cur = shifted ? shift_sigma(cur_v, shift_from, shift_to) : cur_v;
  const float next = shifted ? shift_sigma(next_v, shift_from, shift_to) : next_v;
  std::vector<float> owned;
  std::span<const float> grid = pdd_sigmas;
  if (static_cast<int>(pdd_sigmas.size()) < pdd_steps + 1) {
    owned = pdd_grid(pdd_steps, shifted ? shift_to : shift_from);
    grid = owned;
  } else if (shifted) {
    owned.resize(pdd_sigmas.size());
    for (std::size_t i = 0; i < pdd_sigmas.size(); ++i) owned[i] = shift_sigma(pdd_sigmas[i], shift_from, shift_to);
    grid = owned;
  }
  return blend_on_pdd_grid(grid, pdd_steps, cur, next);
}

std::vector<float> build_video_sigmas(const std::vector<float>& pdd_sigmas, int explicit_steps, float shift_video) {
  if (explicit_steps <= 0) {
    if (pdd_sigmas.size() >= 2) return pdd_sigmas;
    return {k_default_sigmas.begin(), k_default_sigmas.end()};
  }
  const double s = (std::isfinite(shift_video) && shift_video > 0.0f) ? double(shift_video) : double(k_default_shift_video);
  std::vector<float> sig(static_cast<std::size_t>(explicit_steps) + 1u);
  for (int i = 0; i < explicit_steps; ++i) {
    const double t = 1.0 - double(i) / double(explicit_steps);
    sig[static_cast<std::size_t>(i)] = static_cast<float>((s * t) / (1.0 + (s - 1.0) * t));
  }
  sig[static_cast<std::size_t>(explicit_steps)] = 0.0f;
  return sig;
}

double time_span(int latent_frames) noexcept {
  double sum = 0.0;
  for (int k = 0; k < latent_frames; ++k) sum += frame_span(k);
  return sum;
}

std::vector<float> build_rope_cs(int l_text, int frames, int h_lat, int w_lat, int audio_streams, int audio_t,
                                 int head_dim, std::span<const float> inv_freq, double time_offset) {
  const int nf = static_cast<int>(inv_freq.size());
  const int rot_pairs = (std::min(head_dim / 2, nf * 3) / 2) * 2;
  if (rot_pairs <= 0 || nf <= 0) return {};
  const std::vector<double> col_at = spatial_axis(w_lat, h_lat, w_lat);
  const double w_low = col_at.empty() ? 0.0 : col_at.front();
  const double w_high = col_at.empty() ? 0.0 : col_at.back();

  std::vector<float> cs(std::size_t(l_text) * std::size_t(rot_pairs) * 2u, 0.0f);
  for (int i = 0; i < l_text; ++i) {
    float* dst = cs.data() + std::size_t(i) * std::size_t(rot_pairs) * 2u;
    for (int p = 0; p < rot_pairs; ++p) {
      const int axis = std::min(2, p / nf);
      const double pos_v = (axis == 0) ? double(i) : 0.0;
      const float ang = float(pos_v) * inv_freq[static_cast<std::size_t>(p % nf)];
      dst[p * 2] = std::cos(ang);
      dst[p * 2 + 1] = std::sin(ang);
    }
  }
  const double cursor = double(l_text) + time_offset;
  append_rope_tokens(cs, rot_pairs, inv_freq, frames, h_lat, w_lat, cursor);
  if (audio_streams > 0 && audio_t > 0) {
    append_audio_rope_tokens(cs, rot_pairs, inv_freq, audio_streams, audio_t, cursor, w_low, w_high);
  }
  return cs;
}

std::vector<float> build_rope_cs(int l_text, int frames, int h_lat, int w_lat, int audio_streams, int audio_t,
                                 int head_dim, std::span<const float> inv_freq, double time_offset,
                                 std::span<const VideoRefLatent> video_refs,
                                 std::span<const AudioRefLatent> audio_refs) {
  const int nf = static_cast<int>(inv_freq.size());
  const int rot_pairs = (std::min(head_dim / 2, nf * 3) / 2) * 2;
  if (rot_pairs <= 0 || nf <= 0) return {};
  const std::vector<double> col_at = spatial_axis(w_lat, h_lat, w_lat);
  const double w_low = col_at.empty() ? 0.0 : col_at.front();
  const double w_high = col_at.empty() ? 0.0 : col_at.back();

  double sheet_span = 0.0;
  for (const auto& vr : video_refs) {
    if (vr.is_sheet) sheet_span += (vr.frames == 1) ? 1.0 : time_span(vr.frames);
  }
  double sheet_cursor = double(l_text);
  double cursor = double(l_text) + sheet_span + time_offset;
  std::vector<float> ref_v_rope;
  for (const auto& vr : video_refs) {
    const double span = (vr.frames == 1) ? 1.0 : time_span(vr.frames);
    if (vr.is_sheet) {
      append_rope_tokens(ref_v_rope, rot_pairs, inv_freq, vr.frames, vr.h_lat, vr.w_lat, sheet_cursor);
      sheet_cursor += span;
    } else {
      append_rope_tokens(ref_v_rope, rot_pairs, inv_freq, vr.frames, vr.h_lat, vr.w_lat, cursor);
      cursor += span;
    }
  }
  std::vector<float> ref_a_rope;
  for (const auto& ar : audio_refs) {
    append_audio_rope_tokens(ref_a_rope, rot_pairs, inv_freq, audio_streams, ar.steps, cursor, w_low, w_high);
    cursor += double(ar.steps);
  }
  const double target_offset = cursor - double(l_text);
  std::vector<float> rope_cs =
      build_rope_cs(l_text, frames, h_lat, w_lat, audio_streams, audio_t, head_dim, inv_freq, target_offset);
  if (ref_v_rope.empty() && ref_a_rope.empty()) return rope_cs;

  const int l_img = frames * (h_lat / 2) * (w_lat / 2);
  const std::size_t floats_per_tok = std::size_t(rot_pairs) * 2u;
  const std::size_t split_pos = std::size_t(l_text + l_img) * floats_per_tok;
  std::vector<float> merged;
  merged.reserve(rope_cs.size() + ref_v_rope.size() + ref_a_rope.size());
  merged.insert(merged.end(), rope_cs.begin(), rope_cs.begin() + static_cast<std::ptrdiff_t>(split_pos));
  merged.insert(merged.end(), ref_v_rope.begin(), ref_v_rope.end());
  merged.insert(merged.end(), rope_cs.begin() + static_cast<std::ptrdiff_t>(split_pos), rope_cs.end());
  merged.insert(merged.end(), ref_a_rope.begin(), ref_a_rope.end());
  return merged;
}

bool Config::matches(const Safetensors& st) noexcept { return detect_h3_prefix(st) != "\x01"; }

Config Config::probe(const Safetensors& st) {
  const std::string pfx = detect_h3_prefix(st);
  if (pfx == "\x01") throw std::runtime_error(st.path().string() + ": not a MiniMax H3 checkpoint");
  Config c;
  c.prefix = pfx;
  const auto& vp = st.at(pfx + "video_patch_proj.weight");
  const auto& rf = st.at(pfx + "rope.inv_freq");
  const auto& vo = st.at(pfx + "final_layer.video_out.weight");

  c.hidden = static_cast<int>(vp.shape[0]);
  c.video_in = static_cast<int>(vp.shape[1]);
  if (st.has(pfx + "adaln_t_table")) {
    const auto& ct = st.at(pfx + "adaln_t_table");
    c.curve_rows = static_cast<int>(ct.shape[0]);
    c.curve_dim = static_cast<int>(ct.shape[1]);
  } else {
    c.unpruned_adaln = true;
    c.curve_rows = 1025;
    c.curve_dim = static_cast<int>(st.at(pfx + "time_embedder.proj_out.weight").shape[0]);
  }
  c.rope_freqs = static_cast<int>(rf.shape[0]);
  c.pdd_steps = std::max(1, static_cast<int>(vo.shape[0]) / std::max(1, c.video_in));
  c.has_audio = st.has(pfx + "final_layer.audio_out.weight");
  if (st.has(pfx + "audio_patch_proj.weight")) {
    c.audio_in = static_cast<int>(st.at(pfx + "audio_patch_proj.weight").shape[1]);
  }
  if (c.has_audio) {
    const auto& ao = st.at(pfx + "final_layer.audio_out.weight");
    c.pdd_audio_steps = std::max(1, static_cast<int>(ao.shape[0]) / std::max(1, c.audio_in));
  }
  if (st.has(pfx + "condition_proj.weight")) {
    c.text_dim = static_cast<int>(st.at(pfx + "condition_proj.weight").shape[1]);
  }
  if (st.has(pfx + "blocks.0.attn.q_norm.weight")) {
    c.head_dim = static_cast<int>(st.at(pfx + "blocks.0.attn.q_norm.weight").shape[0]);
  }

  const auto& meta = st.metadata();
  if (const auto it = meta.find("group_size"); it != meta.end()) c.group_size = std::stoi(it->second);
  if (const auto it = meta.find("config"); it != meta.end() && !it->second.empty()) {
    try {
      const auto j = nlohmann::json::parse(it->second);
      const nlohmann::json& tr =
          (j.is_object() && j.contains("transformer") && j["transformer"].is_object()) ? j["transformer"] : j;
      if (tr.is_object()) {
        if (tr.contains("pdd_steps") && tr["pdd_steps"].is_number_integer()) {
          c.pdd_steps = tr["pdd_steps"].get<int>();
        }
        if (tr.contains("pdd_sigmas") && tr["pdd_sigmas"].is_array()) {
          for (const auto& s : tr["pdd_sigmas"]) c.pdd_sigmas.push_back(s.get<float>());
        }
      }
    } catch (const std::exception&) {
    }
  }
  if (!c.pdd_sigmas.empty()) {
    if (static_cast<int>(c.pdd_sigmas.size()) != c.pdd_steps + 1) {
      throw std::runtime_error("h3_vk: pdd_sigmas length does not match pdd_steps + 1");
    }
    for (std::size_t i = 1; i < c.pdd_sigmas.size(); ++i) {
      if (!(c.pdd_sigmas[i] < c.pdd_sigmas[i - 1])) {
        throw std::runtime_error("h3_vk: pdd_sigmas must strictly decrease");
      }
    }
  }

  while (has_block_linear(st, pfx, c.layers, "attn.qkv_proj")) ++c.layers;
  if (c.layers <= 0) throw std::runtime_error("h3_vk: no transformer blocks found");

  const std::string qstem0 = block_quant_stem(0, "attn.qkv_proj");
  const std::string fstem0 = block_quant_stem(0, "mlp.fc1");
  const bool w4 = vk_nn::LinearW4A4::exists(st, qstem0) || (!pfx.empty() && vk_nn::LinearW4A4::exists(st, pfx + qstem0));
  if (w4) {
    c.format = vk_nn::WeightFormat::w4a4;
    const std::string qp = vk_nn::LinearW4A4::exists(st, qstem0) ? qstem0 : (pfx + qstem0);
    const std::string fp = vk_nn::LinearW4A4::exists(st, fstem0) ? fstem0 : (pfx + fstem0);
    c.inner = static_cast<int>(st.at(qp + ".q_weight").shape[0]) / 3;
    c.ffn = static_cast<int>(st.at(fp + ".q_weight").shape[0]) / 2;
  } else {
    c.format = detect_linear_format(st, pfx + qstem0);
    c.inner = static_cast<int>(st.at(pfx + qstem0 + ".weight").shape[0]) / 3;
    c.ffn = static_cast<int>(st.at(pfx + fstem0 + ".weight").shape[0]) / 2;
  }
  c.heads = c.inner / std::max(1, c.head_dim);
  return c;
}

Dit Dit::load(vk::Context& ctx, const std::filesystem::path& path, int max_blocks, const vk_lora::Stack* lora) {
  Safetensors st(path);
  return load(ctx, st, max_blocks, lora);
}

Dit Dit::load(vk::Context& ctx, const Safetensors& st, int max_blocks, const vk_lora::Stack* lora) {
  auto up = ctx.batch_uploads();
  Dit m;
  m.cfg_ = Config::probe(st);
  const std::string& pfx = m.cfg_.prefix;
  if (m.cfg_.unpruned_adaln) {
    eval_unpruned_curve(st, pfx, m.cfg_.curve_rows, m.cfg_.curve_dim, m.curve_table_);
  } else {
    m.curve_table_ = read_as<float>(st, pfx + "adaln_t_table");
  }
  m.inv_freq_ = read_as<float>(st, pfx + "rope.inv_freq");
  m.video_patch_proj_ =
      vk_nn::Linear::load_bf16(ctx, st, pfx + "video_patch_proj.weight", pfx + "video_patch_proj.bias", lora);
  if (m.cfg_.has_audio && st.has(pfx + "audio_patch_proj.weight")) {
    m.audio_patch_proj_ =
        vk_nn::Linear::load_bf16(ctx, st, pfx + "audio_patch_proj.weight", pfx + "audio_patch_proj.bias", lora);
  }
  if (st.has(pfx + "condition_proj.weight")) {
    m.condition_proj_ =
        vk_nn::Linear::load_bf16(ctx, st, pfx + "condition_proj.weight", pfx + "condition_proj.bias", lora);
  }
  for (int ri = 0;; ++ri) {
    const std::string rp = pfx + "token_refiner.blocks." + std::to_string(ri) + ".";
    if (!st.has(rp + "norm1.weight")) break;
    RefinerBlock rb;
    rb.norm1_w = vk_nn::upload_bf16(ctx, st, rp + "norm1.weight");
    rb.norm2_w = vk_nn::upload_bf16(ctx, st, rp + "norm2.weight");
    rb.q_norm_w = vk_nn::upload_bf16(ctx, st, rp + "attn.q_norm.weight");
    rb.k_norm_w = vk_nn::upload_bf16(ctx, st, rp + "attn.k_norm.weight");
    rb.qkv = vk_nn::Linear::load_bf16(ctx, st, rp + "attn.qkv_proj.weight", rp + "attn.qkv_proj.bias", lora);
    rb.out = vk_nn::Linear::load_bf16(ctx, st, rp + "attn.out_proj.weight", rp + "attn.out_proj.bias", lora);
    rb.fc1 = vk_nn::Linear::load_bf16(ctx, st, rp + "mlp.fc1.weight", rp + "mlp.fc1.bias", lora);
    rb.fc2 = vk_nn::Linear::load_bf16(ctx, st, rp + "mlp.fc2.weight", rp + "mlp.fc2.bias", lora);
    m.refiner_blocks_.push_back(std::move(rb));
  }
  if (st.has(pfx + "token_refiner.final_norm.weight")) {
    m.refiner_final_norm_ = vk_nn::upload_bf16(ctx, st, pfx + "token_refiner.final_norm.weight");
  }
  m.final_norm_ = vk_nn::upload_bf16(ctx, st, pfx + "final_layer.norm.weight");
  const std::string f_adaln = st.has(pfx + "final_layer.adaln_proj.linear.weight")
                                  ? (pfx + "final_layer.adaln_proj.linear")
                                  : (pfx + "final_layer.adaln_modulation.linear");
  {
    bool dummy_cr = false;
    m.final_adaln_proj_ = load_block_linear(ctx, st, f_adaln, m.cfg_.group_size, lora, dummy_cr);
  }
  m.final_video_out_ = vk_nn::Linear::load_bf16(ctx, st, pfx + "final_layer.video_out.weight",
                                                pfx + "final_layer.video_out.bias", lora);
  if (m.cfg_.has_audio) {
    m.final_audio_out_ = vk_nn::Linear::load_bf16(ctx, st, pfx + "final_layer.audio_out.weight",
                                                  pfx + "final_layer.audio_out.bias", lora);
  }

  const int n_blocks = (max_blocks > 0) ? std::min(max_blocks, m.cfg_.layers) : m.cfg_.layers;
  m.blocks_.reserve(std::size_t(n_blocks));
  for (int i = 0; i < n_blocks; ++i) {
    const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
    Block blk;
    blk.norm1_w = vk_nn::upload_bf16(ctx, st, bp + "norm1.weight");
    blk.norm2_w = vk_nn::upload_bf16(ctx, st, bp + "norm2.weight");
    blk.q_norm_w = vk_nn::upload_bf16(ctx, st, bp + "attn.q_norm.weight");
    blk.k_norm_w = vk_nn::upload_bf16(ctx, st, bp + "attn.k_norm.weight");
    const std::string b_adaln = st.has(bp + "adaln_proj.linear.weight") ? (bp + "adaln_proj.linear")
                                                                        : (bp + "adaln_modulation.linear");
    {
      bool dummy_cr = false;
      blk.adaln_proj = load_block_linear(ctx, st, b_adaln, m.cfg_.group_size, lora, dummy_cr);
    }

    const std::string qstem = block_quant_stem(i, "attn.qkv_proj");
    const std::string ostem = block_quant_stem(i, "attn.out_proj");
    const std::string f1stem = block_quant_stem(i, "mlp.fc1");
    const std::string f2stem = block_quant_stem(i, "mlp.fc2");
    if (vk_nn::LinearW4A4::exists(st, qstem)) {
      blk.is_w4a4 = true;
      blk.qkv_w4 = vk_nn::LinearW4A4::load(ctx, st, qstem, m.cfg_.group_size, {}, lora);
      blk.out_w4 = vk_nn::LinearW4A4::load(ctx, st, ostem, m.cfg_.group_size, {}, lora);
      blk.fc1_w4 = vk_nn::LinearW4A4::load(ctx, st, f1stem, m.cfg_.group_size, {}, lora);
      blk.fc2_w4 = vk_nn::LinearW4A4::load(ctx, st, f2stem, m.cfg_.group_size, {}, lora);
    } else if (!pfx.empty() && vk_nn::LinearW4A4::exists(st, pfx + qstem)) {
      blk.is_w4a4 = true;
      blk.qkv_w4 = vk_nn::LinearW4A4::load(ctx, st, pfx + qstem, m.cfg_.group_size, {}, lora);
      blk.out_w4 = vk_nn::LinearW4A4::load(ctx, st, pfx + ostem, m.cfg_.group_size, {}, lora);
      blk.fc1_w4 = vk_nn::LinearW4A4::load(ctx, st, pfx + f1stem, m.cfg_.group_size, {}, lora);
      blk.fc2_w4 = vk_nn::LinearW4A4::load(ctx, st, pfx + f2stem, m.cfg_.group_size, {}, lora);
    } else {
      blk.qkv_lin = load_block_linear(ctx, st, pfx + qstem, m.cfg_.group_size, lora, blk.qkv_convrot);
      blk.out_lin = load_block_linear(ctx, st, pfx + ostem, m.cfg_.group_size, lora, blk.out_convrot);
      blk.fc1_lin = load_block_linear(ctx, st, pfx + f1stem, m.cfg_.group_size, lora, blk.fc1_convrot);
      blk.fc2_lin = load_block_linear(ctx, st, pfx + f2stem, m.cfg_.group_size, lora, blk.fc2_convrot);
    }
    m.blocks_.push_back(std::move(blk));
  }
  return m;
}

std::vector<float> Dit::forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                                       const std::vector<float>& text_cond, int frames, int h_lat, int w_lat,
                                       float sigma, int pdd_step, const vk_ops::SparkParams* spark) const {
  return forward_av(ctx, ops, video_lat_cthw, {}, text_cond, frames, h_lat, w_lat, 0, sigma, pdd_step, spark).video;
}

AvOutput Dit::forward_av(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                         const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                         int h_lat, int w_lat, int audio_t, float sigma, int pdd_step,
                         const vk_ops::SparkParams* spark) const {
  const int v_heads = std::max(1, cfg_.pdd_steps);
  const int idx = std::clamp(pdd_step, 0, v_heads - 1);
  if (v_heads <= 1) {
    return forward_av_step(ctx, ops, video_lat_cthw, audio_lat_cst, text_cond, frames, h_lat, w_lat, audio_t, sigma,
                           0.0f, k_default_shift_video, k_default_shift_audio, spark);
  }
  const std::vector<float> grid =
      (static_cast<int>(cfg_.pdd_sigmas.size()) >= v_heads + 1) ? cfg_.pdd_sigmas : pdd_grid(v_heads, k_default_shift_video);
  const float cur_s = grid[std::size_t(idx)];
  const float nxt_s = grid[std::size_t(idx + 1)];
  return forward_av_step(ctx, ops, video_lat_cthw, audio_lat_cst, text_cond, frames, h_lat, w_lat, audio_t, sigma,
                         std::min(sigma, nxt_s + 0.5f * (cur_s - nxt_s)), k_default_shift_video, k_default_shift_audio,
                         spark);
}

AvOutput Dit::forward_av_step(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                              const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                              int h_lat, int w_lat, int audio_t, float sigma, float sigma_next, float shift_video,
                              float shift_audio, const vk_ops::SparkParams* spark) const {
  ForwardOptions opts;
  opts.spark = spark;
  return forward_av_step(ctx, ops, video_lat_cthw, audio_lat_cst, text_cond, frames, h_lat, w_lat, audio_t, sigma,
                         sigma_next, shift_video, shift_audio, opts);
}

AvOutput Dit::forward_av_step(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                              const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                              int h_lat, int w_lat, int audio_t, float sigma, float sigma_next, float shift_video,
                              float shift_audio, const ForwardOptions& opts) const {
  if (frames <= 0 || h_lat <= 0 || w_lat <= 0 || (h_lat % 2) != 0 || (w_lat % 2) != 0) {
    throw std::invalid_argument("h3_vk: invalid latent dims (h_lat, w_lat must be even)");
  }
  if (audio_t < 0) throw std::invalid_argument("h3_vk: audio_t must be non-negative");
  const bool with_audio = audio_t > 0;
  if (with_audio && (!cfg_.has_audio || !audio_patch_proj_.valid() || !final_audio_out_.valid())) {
    throw std::invalid_argument("h3_vk: checkpoint has no audio stream weights");
  }
  const int lat_c = cfg_.video_in / 4;
  if (video_lat_cthw.size() != std::size_t(lat_c) * frames * h_lat * w_lat) {
    throw std::invalid_argument("h3_vk: video latent size mismatch");
  }
  const std::size_t audio_elems = with_audio ? std::size_t(cfg_.audio_in) * cfg_.audio_streams * audio_t : 0u;
  if (with_audio && audio_lat_cst.size() != audio_elems) {
    throw std::invalid_argument("h3_vk: audio latent size mismatch");
  }

  if (opts.step_cache && opts.step_cache->mode != StepCacheMode::off && opts.slg_block_mask == 0) {
    auto& sc = *opts.step_cache;
    if (sc.prev_input.size() == video_lat_cthw.size() && sc.prev_output.size() == video_lat_cthw.size() + audio_elems &&
        !sc.prev_input.empty()) {
      double num = 0.0, den = 0.0;
      for (std::size_t i = 0; i < video_lat_cthw.size(); ++i) {
        const double d = double(video_lat_cthw[i]) - double(sc.prev_input[i]);
        num += std::abs(d);
        den += std::abs(double(sc.prev_input[i]));
      }
      const float rel = float(num / std::max(den, 1e-6));
      if (sc.mode == StepCacheMode::liteca) {
        const float damp = std::clamp(sc.alpha, 0.0f, 1.0f);
        sc.accum_delta = damp * sc.accum_delta + rel;
      } else {
        sc.accum_delta += rel;
      }
      if (sc.accum_delta < sc.threshold) {
        ++sc.hits;
        const bool use_taylor =
            (sc.mode == StepCacheMode::taylor && sc.prev2_output.size() == sc.prev_output.size());
        const float damp = std::clamp(sc.alpha, 0.0f, 1.0f);
        AvOutput cached;
        cached.video.resize(video_lat_cthw.size());
        for (std::size_t i = 0; i < video_lat_cthw.size(); ++i) {
          cached.video[i] = use_taylor
                                ? (sc.prev_output[i] + damp * (sc.prev_output[i] - sc.prev2_output[i]))
                                : sc.prev_output[i];
        }
        if (audio_elems > 0) {
          cached.audio.resize(audio_elems);
          const std::size_t v_off = video_lat_cthw.size();
          for (std::size_t i = 0; i < audio_elems; ++i) {
            cached.audio[i] = use_taylor
                                  ? (sc.prev_output[v_off + i] + damp * (sc.prev_output[v_off + i] - sc.prev2_output[v_off + i]))
                                  : sc.prev_output[v_off + i];
          }
        }
        return cached;
      }
      sc.accum_delta = 0.0f;
    }
  }

  const int ph = h_lat / 2, pw = w_lat / 2;
  const int l_img = frames * ph * pw;
  const int l_audio = with_audio ? cfg_.audio_streams * audio_t : 0;
  const int l_text = (cfg_.text_dim > 0 && !text_cond.empty()) ? (int(text_cond.size()) / cfg_.text_dim) : 0;

  int l_vref = 0;
  for (const auto& vr : opts.video_refs) {
    if (vr.frames <= 0 || vr.h_lat <= 0 || vr.w_lat <= 0 || (vr.h_lat % 2) != 0 || (vr.w_lat % 2) != 0 ||
        vr.latent_cthw.size() != std::size_t(lat_c) * vr.frames * vr.h_lat * vr.w_lat) {
      throw std::invalid_argument("h3_vk: invalid video_ref latent dimensions");
    }
    l_vref += vr.frames * (vr.h_lat / 2) * (vr.w_lat / 2);
  }
  int l_aref = 0;
  for (const auto& ar : opts.audio_refs) {
    if (ar.steps <= 0 || !audio_patch_proj_.valid() ||
        ar.latent_cst.size() != std::size_t(cfg_.audio_in) * cfg_.audio_streams * ar.steps) {
      throw std::invalid_argument("h3_vk: invalid audio_ref latent dimensions");
    }
    l_aref += cfg_.audio_streams * ar.steps;
  }

  const int l_video_all = l_img + l_vref;
  const int l_audio_all = l_audio + l_aref;
  const int l_total = l_text + l_video_all + l_audio_all;
  const int d = cfg_.hidden;
  const int inner = cfg_.inner;
  const int ffn = cfg_.ffn;

  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.0f - std::clamp(sigma_v, 0.0f, 1.0f);
  const float t_a = 1.0f - std::clamp(shift_sigma(sigma_v, shift_video, shift_audio), 0.0f, 1.0f);
  const float t_vref = std::max(t_v, std::clamp(opts.visual_aug, 0.0f, 1.0f));
  const float t_aref = std::max(t_a, std::clamp(opts.audio_aug, 0.0f, 1.0f));
  std::vector<float> t_list = {t_v};
  auto add_t = [&](float t) -> int {
    for (std::size_t i = 0; i < t_list.size(); ++i) {
      if (t_list[i] == t) return static_cast<int>(i);
    }
    t_list.push_back(t);
    return static_cast<int>(t_list.size()) - 1;
  };
  const int row_v = 0;
  const int row_vref = (l_vref > 0) ? add_t(t_vref) : row_v;
  const int row_a = (l_audio > 0) ? add_t(t_a) : row_v;
  const int row_aref = (l_aref > 0) ? add_t(t_aref) : row_a;
  const int n_t = static_cast<int>(t_list.size());
  std::vector<float> curve_va;
  curve_va.reserve(std::size_t(n_t) * std::size_t(cfg_.curve_dim));
  std::vector<float> curve_row;
  for (float tv : t_list) {
    sample_curve(curve_table_, cfg_.curve_rows, cfg_.curve_dim, tv, curve_row);
    curve_va.insert(curve_va.end(), curve_row.begin(), curve_row.end());
  }
  if (!ws_) ws_ = std::make_unique<StepWorkspace>();
  auto& ws = *ws_;
  auto ensure_buf = [&](vk::Buffer& buf, std::size_t bytes) {
    if (!buf.valid() || buf.size_bytes() < bytes) {
      buf = vk::Buffer(ctx, std::max<std::size_t>(bytes, 64u), vk::MemoryUsage::device_local);
    }
  };
  auto to_bf16 = [](std::span<const float> src) {
    std::vector<BF16> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = host_dtype::float_to_bf16(src[i]);
    return dst;
  };

  const int rot_pairs = (std::min(cfg_.head_dim / 2, cfg_.rope_freqs * 3) / 2) * 2;
  std::vector<int> rope_key = {l_text, frames, h_lat, w_lat, with_audio ? cfg_.audio_streams : 0, audio_t};
  for (const auto& vr : opts.video_refs) {
    rope_key.push_back(vr.frames);
    rope_key.push_back(vr.h_lat);
    rope_key.push_back(vr.w_lat);
    rope_key.push_back(vr.is_sheet ? 1 : 0);
  }
  rope_key.push_back(-1);
  for (const auto& ar : opts.audio_refs) rope_key.push_back(ar.steps);
  const bool rope_hit = ws.d_rope.valid() && ws.rope_key == rope_key && ws.rope_time_offset == opts.rope_time_offset;

  const bool text_hit = (l_text > 0) && ws.d_text_refined.valid() && ws.cached_l_text == l_text &&
                        ws.cached_text_cond == text_cond &&
                        ws.cached_dial_bias.size() == opts.dial_cond_bias.size() &&
                        std::equal(ws.cached_dial_bias.begin(), ws.cached_dial_bias.end(), opts.dial_cond_bias.begin()) &&
                        ws.cached_dial_shift.size() == opts.dial_shift.size() &&
                        std::equal(ws.cached_dial_shift.begin(), ws.cached_dial_shift.end(), opts.dial_shift.begin());

  std::vector<BF16> curve_bf16 = to_bf16(curve_va);
  const std::size_t curve_bytes = curve_bf16.size() * sizeof(BF16);
  const std::size_t lat_bytes = video_lat_cthw.size() * sizeof(float);
  ensure_buf(ws.d_curve, curve_bytes);
  ensure_buf(ws.d_lat, lat_bytes);
  ensure_buf(ws.d_out, lat_bytes);

  vk::Buffer d_txt;
  vk::Buffer d_dial_shift;
  std::vector<vk::Buffer> ref_bufs;
  ref_bufs.reserve(opts.video_refs.size());
  {
    auto up = ctx.batch_uploads();
    ws.d_curve.upload(ctx, curve_bf16.data(), curve_bytes);
    ws.d_lat.upload(ctx, video_lat_cthw.data(), lat_bytes);

    if (!rope_hit) {
      std::vector<float> rope_cs =
          build_rope_cs(l_text, frames, h_lat, w_lat, with_audio ? cfg_.audio_streams : 0, audio_t, cfg_.head_dim,
                        inv_freq_, opts.rope_time_offset, opts.video_refs, opts.audio_refs);
      ws.d_rope = vk_nn::upload_f32_vec(ctx, rope_cs);
      ws.rope_key = std::move(rope_key);
      ws.rope_time_offset = opts.rope_time_offset;
    }

    if (l_text > 0 && !text_hit) {
      if (opts.dial_cond_bias.size() == std::size_t(cfg_.text_dim)) {
        std::vector<float> biased = text_cond;
        for (int r = 0; r < l_text; ++r) {
          for (int c = 0; c < cfg_.text_dim; ++c) biased[std::size_t(r) * cfg_.text_dim + c] += opts.dial_cond_bias[std::size_t(c)];
        }
        d_txt = vk_nn::upload_bf16_vec(ctx, biased);
      } else {
        d_txt = vk_nn::upload_bf16_vec(ctx, text_cond);
      }
    }

    if (opts.dial_shift.size() == std::size_t(d)) {
      d_dial_shift = vk_nn::upload_bf16_vec(ctx, std::vector<float>(opts.dial_shift.begin(), opts.dial_shift.end()));
    }

    if (l_audio_all > 0) {
      std::vector<BF16> a_rows(std::size_t(l_audio_all) * cfg_.audio_in, BF16(0));
      std::size_t row_off = 0;
      if (with_audio) {
        for (int pair = 0; pair < cfg_.audio_streams; ++pair) {
          for (int step = 0; step < audio_t; ++step) {
            const std::size_t row = row_off + std::size_t(pair) * audio_t + step;
            for (int c = 0; c < cfg_.audio_in; ++c) {
              a_rows[row * cfg_.audio_in + c] = host_dtype::float_to_bf16(
                  audio_lat_cst[(std::size_t(c) * cfg_.audio_streams + pair) * audio_t + step]);
            }
          }
        }
        row_off += std::size_t(l_audio);
      }
      for (const auto& ar : opts.audio_refs) {
        for (int pair = 0; pair < cfg_.audio_streams; ++pair) {
          for (int step = 0; step < ar.steps; ++step) {
            const std::size_t row = row_off + std::size_t(pair) * ar.steps + step;
            for (int c = 0; c < cfg_.audio_in; ++c) {
              a_rows[row * cfg_.audio_in + c] = host_dtype::float_to_bf16(
                  ar.strength * ar.latent_cst[(std::size_t(c) * cfg_.audio_streams + pair) * ar.steps + step]);
            }
          }
        }
        row_off += std::size_t(cfg_.audio_streams * ar.steps);
      }
      const std::size_t aud_bytes = a_rows.size() * sizeof(BF16);
      ensure_buf(ws.d_aud_rows, aud_bytes);
      ws.d_aud_rows.upload(ctx, a_rows.data(), aud_bytes);
    }

    for (const auto& vr : opts.video_refs) {
      std::vector<float> scaled = vr.latent_cthw;
      if (vr.strength != 1.0f) {
        for (float& x : scaled) x *= vr.strength;
      }
      ref_bufs.push_back(vk_nn::upload_f32_vec(ctx, scaled));
    }
  }

  const std::size_t al = ctx.info().min_storage_buffer_align;
  std::size_t w4_ws = 0;
  std::size_t convrot_ws = 0;
  std::size_t lora_ws = std::max({video_patch_proj_.lora_scratch_bytes(std::max(1, l_video_all), al),
                                  audio_patch_proj_.lora_scratch_bytes(std::max(1, l_audio_all), al),
                                  condition_proj_.lora_scratch_bytes(std::max(1, l_text), al),
                                  final_adaln_proj_.lora_scratch_bytes(n_t, al),
                                  final_video_out_.lora_scratch_bytes(l_img, al),
                                  final_audio_out_.lora_scratch_bytes(std::max(1, l_audio), al)});
  for (const auto& blk : blocks_) {
    lora_ws = std::max(lora_ws, blk.adaln_proj.lora_scratch_bytes(n_t, al));
    if (blk.is_w4a4) {
      w4_ws = std::max(w4_ws, blk.qkv_w4.scratch_bytes(l_total, al));
      w4_ws = std::max(w4_ws, blk.out_w4.scratch_bytes(l_total, al));
      w4_ws = std::max(w4_ws, blk.fc1_w4.scratch_bytes(l_total, al));
      w4_ws = std::max(w4_ws, blk.fc2_w4.scratch_bytes(l_total, al));
    } else {
      lora_ws = std::max({lora_ws, blk.qkv_lin.lora_scratch_bytes(l_total, al),
                          blk.out_lin.lora_scratch_bytes(l_total, al),
                          blk.fc1_lin.lora_scratch_bytes(l_total, al),
                          blk.fc2_lin.lora_scratch_bytes(l_total, al)});
      if (blk.qkv_convrot || blk.out_convrot || blk.fc1_convrot || blk.fc2_convrot) {
        convrot_ws = std::max(convrot_ws, round_up(std::size_t(l_total) * std::max({d, inner, ffn}) * 2u, al));
      }
    }
  }
  const std::size_t h_b = round_up(std::size_t(l_total) * d * 2u, al);
  const std::size_t i_b = round_up(std::size_t(l_total) * inner * 2u, al);
  const std::size_t f_b = round_up(std::size_t(l_total) * ffn * 2u, al);
  const std::size_t a_out_b =
      with_audio ? round_up(std::size_t(l_audio) * std::size_t(final_audio_out_.out_features) * 2u, al) : 0u;
  const std::size_t a_sel_b = with_audio ? round_up(std::size_t(l_audio) * std::size_t(cfg_.audio_in) * 2u, al) : 0u;
  const std::size_t patch_b = round_up(std::size_t(l_video_all) * cfg_.video_in * 2u, al);
  const std::size_t v_sel_b = round_up(std::size_t(l_img) * cfg_.video_in * 2u, al);
  const std::size_t scratch_b = h_b * 7u + i_b * 7u + f_b * 3u + w4_ws + convrot_ws + lora_ws + a_out_b + a_sel_b +
                                patch_b * 2u + v_sel_b + round_up(std::size_t(n_t) * 18u * d * 2u, al) +
                                round_up(std::size_t(l_img) * cfg_.video_in * 2u * std::size_t(std::max(1, cfg_.pdd_steps)), al) +
                                al * 48u;
  if (ws.arena_cap < scratch_b) {
    ws.arena = vk::Arena(ctx, scratch_b, vk::MemoryUsage::device_local);
    ws.arena_cap = scratch_b;
  }
  vk::Arena& arena = ws.arena;
  arena.rewind(0);

  const vk::BufferBinding curve_b{&ws.d_curve, 0u, curve_bytes};
  const vk::BufferBinding lat_b{&ws.d_lat, 0u, lat_bytes};
  const vk::BufferBinding out_v_b{&ws.d_out, 0u, lat_bytes};
  const vk::BufferBinding rope_b = vk_ops::whole(ws.d_rope);
  const vk::BufferBinding h = arena.alloc(std::size_t(l_total) * d * 2u);
  const vk::BufferBinding h_txt{h.buffer, h.offset, std::size_t(l_text) * d * 2u};
  const vk::BufferBinding h_vid_all_off{h.buffer, h.offset + std::size_t(l_text) * d * 2u,
                                        std::size_t(l_video_all) * d * 2u};
  const vk::BufferBinding h_aud_all_off{h.buffer, h.offset + std::size_t(l_text + l_video_all) * d * 2u,
                                        std::size_t(l_audio_all) * d * 2u};
  const vk::BufferBinding sel_a_out = with_audio ? arena.alloc(std::size_t(l_audio) * cfg_.audio_in * 2u)
                                                 : vk::BufferBinding{};

  if (l_text > 0 && !text_hit) {
    ensure_buf(ws.d_text_refined, std::size_t(l_text) * d * 2u);
  }

  const int out_cols = final_video_out_.out_features;
  const PddBlend v_blend = plan_pdd_blend(cfg_.pdd_sigmas, cfg_.pdd_steps, sigma, sigma_next, shift_video, shift_video);
  const int a_out_cols = with_audio ? final_audio_out_.out_features : 0;
  const int a_heads = with_audio ? std::max(1, a_out_cols / std::max(1, cfg_.audio_in)) : 1;
  const PddBlend a_blend =
      with_audio ? plan_pdd_blend(cfg_.pdd_sigmas, std::min(cfg_.pdd_audio_steps, a_heads), sigma, sigma_next,
                                  shift_video, shift_audio)
                 : PddBlend{};

  {
    vk::Batch b(ctx);
    {
      auto sc = arena.scope();
      const vk::BufferBinding patch_tok = arena.alloc(std::size_t(l_video_all) * cfg_.video_in * 2u);
      ops.record_patchify(b, lat_b, {patch_tok.buffer, patch_tok.offset, std::size_t(l_img) * cfg_.video_in * 2u},
                          frames, lat_c, h_lat, w_lat, 2, true);
      b.barrier();
      std::size_t ref_tok_off = std::size_t(l_img);
      for (std::size_t ri = 0; ri < opts.video_refs.size(); ++ri) {
        const auto& vr = opts.video_refs[ri];
        const int r_tok = vr.frames * (vr.h_lat / 2) * (vr.w_lat / 2);
        const std::size_t r_bytes = std::size_t(r_tok) * cfg_.video_in * 2u;
        auto rsc = arena.scope();
        const vk::BufferBinding r_tmp = arena.alloc(r_bytes);
        ops.record_patchify(b, vk_ops::whole(ref_bufs[ri]), r_tmp, vr.frames, lat_c, vr.h_lat, vr.w_lat, 2, true);
        b.barrier();
        b.copy_buffer(r_tmp, {patch_tok.buffer, patch_tok.offset + ref_tok_off * cfg_.video_in * 2u, r_bytes}, r_bytes);
        b.barrier();
        ref_tok_off += std::size_t(r_tok);
      }
      const vk::BufferBinding vid_tmp = arena.alloc(std::size_t(l_video_all) * d * 2u);
      video_patch_proj_.record(b, ops, patch_tok, vid_tmp, l_video_all, &arena);
      b.barrier();
      b.copy_buffer(vid_tmp, h_vid_all_off, std::size_t(l_video_all) * d * 2u);
      if (l_audio_all > 0) {
        const vk::BufferBinding aud_tmp = arena.alloc(std::size_t(l_audio_all) * d * 2u);
        const vk::BufferBinding aud_in_b{&ws.d_aud_rows, 0u, std::size_t(l_audio_all) * cfg_.audio_in * 2u};
        audio_patch_proj_.record(b, ops, aud_in_b, aud_tmp, l_audio_all, &arena);
        b.barrier();
        b.copy_buffer(aud_tmp, h_aud_all_off, std::size_t(l_audio_all) * d * 2u);
      }
      if (l_text > 0) {
        if (text_hit) {
          b.copy_buffer({&ws.d_text_refined, 0u, std::size_t(l_text) * d * 2u}, h_txt, std::size_t(l_text) * d * 2u);
        } else if (condition_proj_.valid()) {
          condition_proj_.record(b, ops, vk_ops::whole(d_txt), h_txt, l_text, &arena);
        }
      }
      b.barrier();
    }

    if (d_dial_shift.valid()) {
      const std::size_t shift_row0 = text_hit ? std::size_t(l_text) : 0u;
      const std::size_t shift_rows = std::size_t(l_total) - shift_row0;
      if (shift_rows > 0u) {
        ops.record_add_slice_bf16(b, h, vk_ops::whole(d_dial_shift), h,
                                  {shift_rows * std::size_t(d), shift_row0 * std::size_t(d), 0u,
                                   shift_row0 * std::size_t(d), 0u, std::size_t(d)});
        b.barrier();
      }
    }

    if (l_text > 0 && !text_hit) {
      if (!refiner_blocks_.empty() || refiner_final_norm_.valid()) {
        for (const RefinerBlock& rb : refiner_blocks_) {
          auto sc = arena.scope();
          const vk::BufferBinding u = arena.alloc(std::size_t(l_text) * d * 2u);
          const vk::BufferBinding qkv = arena.alloc(std::size_t(l_text) * 3 * inner * 2u);
          const vk::BufferBinding qb = arena.alloc(std::size_t(l_text) * inner * 2u);
          const vk::BufferBinding kb = arena.alloc(std::size_t(l_text) * inner * 2u);
          const vk::BufferBinding vb = arena.alloc(std::size_t(l_text) * inner * 2u);
          const vk::BufferBinding ao = arena.alloc(std::size_t(l_text) * inner * 2u);
          const vk::BufferBinding po = arena.alloc(std::size_t(l_text) * d * 2u);
          const vk::BufferBinding gu = arena.alloc(std::size_t(l_text) * 2 * ffn * 2u);
          const vk::BufferBinding mid = arena.alloc(std::size_t(l_text) * ffn * 2u);
          const auto n1w = vk_ops::whole(rb.norm1_w);
          const auto qnw = vk_ops::whole(rb.q_norm_w);
          const auto knw = vk_ops::whole(rb.k_norm_w);
          ops.record_rmsnorm_bf16(b, h_txt, &n1w, nullptr, nullptr, nullptr, nullptr, u, l_text, d, cfg_.rms_eps);
          b.barrier();
          rb.qkv.record(b, ops, u, qkv, l_text, &arena);
          b.barrier();
          const vk::BufferBinding txt_rope{&ws.d_rope, 0,
                                           std::size_t(l_text) * std::size_t(rot_pairs) * 2u * sizeof(float)};
          vk_ops::QkvSplitParams qsp{};
          qsp.rows = l_text;
          qsp.heads = cfg_.heads;
          qsp.head_dim = cfg_.head_dim;
          qsp.rot_pairs = rot_pairs;
          qsp.eps = cfg_.rms_eps;
          qsp.qk_rmsnorm = true;
          qsp.apply_rope = (rot_pairs > 0);
          ops.record_qkv_split_bf16(b, qkv, rot_pairs > 0 ? &txt_rope : nullptr, qb, kb, vb, qsp, &qnw, &knw);
          b.barrier();
          ops.record_attn_bf16(b, qb, kb, vb, ao, {l_text, l_text, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false});
          b.barrier();
          rb.out.record(b, ops, ao, po, l_text, &arena);
          b.barrier();
          ops.record_add_bf16(b, h_txt, po, std::size_t(l_text) * d);
          b.barrier();
          const auto n2w = vk_ops::whole(rb.norm2_w);
          ops.record_rmsnorm_bf16(b, h_txt, &n2w, nullptr, nullptr, nullptr, nullptr, u, l_text, d, cfg_.rms_eps);
          b.barrier();
          rb.fc1.record(b, ops, u, gu, l_text, &arena);
          b.barrier();
          ops.record_swiglu_bf16(b, gu, mid, l_text, ffn);
          b.barrier();
          rb.fc2.record(b, ops, mid, po, l_text, &arena);
          b.barrier();
          ops.record_add_bf16(b, h_txt, po, std::size_t(l_text) * d);
          b.barrier();
        }
        if (refiner_final_norm_.valid()) {
          auto sc = arena.scope();
          const vk::BufferBinding tmp = arena.alloc(std::size_t(l_text) * d * 2u);
          const auto rfw = vk_ops::whole(refiner_final_norm_);
          ops.record_rmsnorm_bf16(b, h_txt, &rfw, nullptr, nullptr, nullptr, nullptr, tmp, l_text, d, cfg_.rms_eps);
          b.barrier();
          b.copy_buffer(tmp, h_txt, std::size_t(l_text) * d * 2u);
          b.barrier();
        }
      }
      b.copy_buffer(h_txt, {&ws.d_text_refined, 0u, std::size_t(l_text) * d * 2u}, std::size_t(l_text) * d * 2u);
      ws.cached_l_text = l_text;
      ws.cached_text_cond = text_cond;
      ws.cached_dial_bias.assign(opts.dial_cond_bias.begin(), opts.dial_cond_bias.end());
      ws.cached_dial_shift.assign(opts.dial_shift.begin(), opts.dial_shift.end());
    }
    b.submit();
  }

  struct ModRun {
    int begin = 0;
    int count = 0;
    int mod = 1;
  };
  std::vector<ModRun> text_runs;
  if (l_text > 0) {
    if (opts.text_tags.size() == std::size_t(l_text)) {
      for (int r = 0, run = 0; r < l_text; ++r) {
        const int cur_m = opts.text_tags[std::size_t(r)] ? 1 : 0;
        const int nxt_m = (r + 1 < l_text) ? (opts.text_tags[std::size_t(r + 1)] ? 1 : 0) : -1;
        if (nxt_m != cur_m) {
          text_runs.push_back({run, r + 1 - run, cur_m});
          run = r + 1;
        }
      }
    } else {
      text_runs.push_back({0, l_text, 1});
    }
  }

  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    if (bi < 64u && ((opts.slg_block_mask >> bi) & 1ULL) != 0ULL) continue;
    const auto& blk = blocks_[bi];
    auto sc = arena.scope();
    const int adaln_out = blk.adaln_proj.out_features;
    const vk::BufferBinding mod_b = arena.alloc(std::size_t(n_t) * std::size_t(adaln_out) * 2u);
    const vk::BufferBinding u = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding qkv = arena.alloc(std::size_t(l_total) * 3 * inner * 2u);
    const vk::BufferBinding qb = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding kb = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding vb = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(l_total) * 2 * ffn * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(l_total) * ffn * 2u);

    auto mod_off = [&](int t_row, int mod_idx, int slot) -> int {
      const int src_col0 = (mod_idx * 6 * d + 6 * d <= adaln_out) ? (mod_idx * 6 * d) : 0;
      return t_row * adaln_out + src_col0 + slot * d;
    };
    auto record_mod_norm = [&](vk::Batch& b, const vk::BufferBinding& nw, int shift_slot, int scale_slot) {
      for (const ModRun& run : text_runs) {
        ops.record_rmsnorm_bf16_slice(
            b, h, &nw, &mod_b, &mod_b, nullptr, nullptr, u,
            {run.count, d, cfg_.rms_eps, run.begin, run.begin, mod_off(row_v, run.mod, shift_slot),
             mod_off(row_v, run.mod, scale_slot), 0, true});
      }
      if (l_img > 0) {
        ops.record_rmsnorm_bf16_slice(
            b, h, &nw, &mod_b, &mod_b, nullptr, nullptr, u,
            {l_img, d, cfg_.rms_eps, l_text, l_text, mod_off(row_v, 0, shift_slot), mod_off(row_v, 0, scale_slot), 0,
             true});
      }
      if (l_vref > 0) {
        ops.record_rmsnorm_bf16_slice(
            b, h, &nw, &mod_b, &mod_b, nullptr, nullptr, u,
            {l_vref, d, cfg_.rms_eps, l_text + l_img, l_text + l_img, mod_off(row_vref, 0, shift_slot),
             mod_off(row_vref, 0, scale_slot), 0, true});
      }
      if (l_audio > 0) {
        ops.record_rmsnorm_bf16_slice(
            b, h, &nw, &mod_b, &mod_b, nullptr, nullptr, u,
            {l_audio, d, cfg_.rms_eps, l_text + l_video_all, l_text + l_video_all, mod_off(row_a, 2, shift_slot),
             mod_off(row_a, 2, scale_slot), 0, true});
      }
      if (l_aref > 0) {
        ops.record_rmsnorm_bf16_slice(
            b, h, &nw, &mod_b, &mod_b, nullptr, nullptr, u,
            {l_aref, d, cfg_.rms_eps, l_text + l_video_all + l_audio, l_text + l_video_all + l_audio,
             mod_off(row_aref, 2, shift_slot), mod_off(row_aref, 2, scale_slot), 0, true});
      }
    };
    auto record_mod_gate_add = [&](vk::Batch& b, int gate_slot) {
      for (const ModRun& run : text_runs) {
        ops.record_gated_add_bf16_slice(
            b, h, po, mod_b, {run.count, d, false, true, run.begin, run.begin, mod_off(row_v, run.mod, gate_slot)});
      }
      if (l_img > 0) {
        ops.record_gated_add_bf16_slice(
            b, h, po, mod_b, {l_img, d, false, true, l_text, l_text, mod_off(row_v, 0, gate_slot)});
      }
      if (l_vref > 0) {
        ops.record_gated_add_bf16_slice(
            b, h, po, mod_b, {l_vref, d, false, true, l_text + l_img, l_text + l_img, mod_off(row_vref, 0, gate_slot)});
      }
      if (l_audio > 0) {
        ops.record_gated_add_bf16_slice(
            b, h, po, mod_b,
            {l_audio, d, false, true, l_text + l_video_all, l_text + l_video_all, mod_off(row_a, 2, gate_slot)});
      }
      if (l_aref > 0) {
        ops.record_gated_add_bf16_slice(
            b, h, po, mod_b,
            {l_aref, d, false, true, l_text + l_video_all + l_audio, l_text + l_video_all + l_audio,
             mod_off(row_aref, 2, gate_slot)});
      }
    };

    const auto n1w = vk_ops::whole(blk.norm1_w);
    const auto qnw = vk_ops::whole(blk.q_norm_w);
    const auto knw = vk_ops::whole(blk.k_norm_w);
    const auto n2w = vk_ops::whole(blk.norm2_w);
    const bool split_subblocks = (l_total > 2048);

    std::optional<vk::Batch> b;
    b.emplace(ctx);
    blk.adaln_proj.record(*b, ops, curve_b, mod_b, n_t, &arena);
    b->barrier();
    record_mod_norm(*b, n1w, 0, 1);
    b->barrier();
    if (blk.is_w4a4) blk.qkv_w4.record(*b, ops, arena, u, qkv, l_total);
    else record_linear_opt_convrot(*b, ops, arena, blk.qkv_lin, blk.qkv_convrot, u, qkv, l_total);
    b->barrier();
    vk_ops::QkvSplitParams qsp{};
    qsp.rows = l_total;
    qsp.heads = cfg_.heads;
    qsp.head_dim = cfg_.head_dim;
    qsp.rot_pairs = rot_pairs;
    qsp.eps = cfg_.rms_eps;
    qsp.qk_rmsnorm = true;
    qsp.apply_rope = (rot_pairs > 0);
    ops.record_qkv_split_bf16(*b, qkv, rot_pairs > 0 ? &rope_b : nullptr, qb, kb, vb, qsp, &qnw, &knw);
    b->barrier();
    const vk_ops::AttnParams ap{l_total, l_total, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false};
    if (opts.spark && opts.spark->enabled) ops.record_attn_spark_bf16(*b, qb, kb, vb, ao, ap, *opts.spark);
    else ops.record_attn_bf16(*b, qb, kb, vb, ao, ap);
    b->barrier();
    if (blk.is_w4a4) blk.out_w4.record(*b, ops, arena, ao, po, l_total);
    else record_linear_opt_convrot(*b, ops, arena, blk.out_lin, blk.out_convrot, ao, po, l_total);
    b->barrier();
    record_mod_gate_add(*b, 2);
    if (split_subblocks) {
      b->submit();
      b.emplace(ctx);
    } else {
      b->barrier();
    }

    record_mod_norm(*b, n2w, 3, 4);
    b->barrier();
    if (blk.is_w4a4) blk.fc1_w4.record(*b, ops, arena, u, gu, l_total);
    else record_linear_opt_convrot(*b, ops, arena, blk.fc1_lin, blk.fc1_convrot, u, gu, l_total);
    b->barrier();
    ops.record_swiglu_bf16(*b, gu, mid, l_total, ffn);
    b->barrier();
    if (blk.is_w4a4) blk.fc2_w4.record(*b, ops, arena, mid, po, l_total);
    else record_linear_opt_convrot(*b, ops, arena, blk.fc2_lin, blk.fc2_convrot, mid, po, l_total);
    b->barrier();
    record_mod_gate_add(*b, 5);
    b->submit();
    if (opts.on_block) {
      const int done = static_cast<int>(bi) + 1;
      const int total = static_cast<int>(blocks_.size());
      if ((done % 5) == 0 || done == total) opts.on_block(opts.on_block_ctx, done, total);
    }
  }

  {
    vk::Batch b(ctx);
    auto sc = arena.scope();
    const vk::BufferBinding fmod_b = arena.alloc(std::size_t(n_t) * 2u * std::size_t(d) * 2u);
    const vk::BufferBinding u_img = arena.alloc(std::size_t(l_img) * d * 2u);
    const vk::BufferBinding all_v = arena.alloc(std::size_t(l_img) * out_cols * 2u);
    const vk::BufferBinding sel_v = arena.alloc(std::size_t(l_img) * cfg_.video_in * 2u);
    const vk::BufferBinding fnw = vk_ops::whole(final_norm_);

    final_adaln_proj_.record(b, ops, curve_b, fmod_b, n_t, &arena);
    b.barrier();
    ops.record_rmsnorm_bf16_slice(b, h, &fnw, &fmod_b, &fmod_b, nullptr, nullptr, u_img,
                                  {l_img, d, cfg_.rms_eps, l_text, 0, 0, d, 0, true});
    b.barrier();
    final_video_out_.record(b, ops, u_img, all_v, l_img, &arena);
    b.barrier();
    ops.record_pdd_blend_bf16(b, all_v, sel_v,
                              {l_img, cfg_.video_in, out_cols, v_blend.start, v_blend.count, v_blend.weights.data()});
    b.barrier();
    ops.record_unpatchify(b, sel_v, out_v_b, frames, lat_c, h_lat, w_lat, 2, true);

    if (with_audio) {
      auto asc = arena.scope();
      const vk::BufferBinding u_aud = arena.alloc(std::size_t(l_audio) * d * 2u);
      const vk::BufferBinding all_a = arena.alloc(std::size_t(l_audio) * a_out_cols * 2u);
      const int a_off = row_a * 2 * d;
      ops.record_rmsnorm_bf16_slice(b, h, &fnw, &fmod_b, &fmod_b, nullptr, nullptr, u_aud,
                                    {l_audio, d, cfg_.rms_eps, l_text + l_video_all, 0, a_off, a_off + d, 0, true});
      b.barrier();
      final_audio_out_.record(b, ops, u_aud, all_a, l_audio, &arena);
      b.barrier();
      ops.record_pdd_blend_bf16(
          b, all_a, sel_a_out,
          {l_audio, cfg_.audio_in, a_out_cols, a_blend.start, a_blend.count, a_blend.weights.data()});
    }
    b.submit();
  }

  std::vector<float> out(video_lat_cthw.size());
  ws.d_out.download(ctx, out.data(), out.size() * sizeof(float));

  std::vector<float> out_audio;
  if (with_audio) {
    std::vector<BF16> ah(std::size_t(l_audio) * cfg_.audio_in);
    sel_a_out.buffer->download(ctx, ah.data(), ah.size() * sizeof(BF16), sel_a_out.offset);
    out_audio.assign(audio_elems, 0.0f);
    for (int pair = 0; pair < cfg_.audio_streams; ++pair) {
      for (int step = 0; step < audio_t; ++step) {
        const std::size_t row = std::size_t(pair) * audio_t + step;
        const BF16* row_base = ah.data() + row * cfg_.audio_in;
        for (int c = 0; c < cfg_.audio_in; ++c) {
          out_audio[(std::size_t(c) * cfg_.audio_streams + pair) * audio_t + step] =
              host_dtype::bf16_to_float(row_base[c]);
        }
      }
    }
  }

  if (opts.step_cache && opts.step_cache->mode != StepCacheMode::off && opts.slg_block_mask == 0) {
    auto& sc = *opts.step_cache;
    sc.prev2_output = std::move(sc.prev_output);
    sc.prev_input = video_lat_cthw;
    sc.prev_output.clear();
    sc.prev_output.reserve(out.size() + out_audio.size());
    sc.prev_output.insert(sc.prev_output.end(), out.begin(), out.end());
    sc.prev_output.insert(sc.prev_output.end(), out_audio.begin(), out_audio.end());
  }

  return {std::move(out), std::move(out_audio)};
}

}

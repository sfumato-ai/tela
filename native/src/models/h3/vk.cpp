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

constexpr std::string_view k_dm = "model.diffusion_model.";

std::string dm_key(std::string_view suffix) {
  std::string out(k_dm);
  out.append(suffix);
  return out;
}

std::string block_quant_stem(int i, std::string_view leaf) {
  return "blocks." + std::to_string(i) + "." + std::string(leaf);
}

std::string block_dm_key(int i, std::string_view leaf) {
  return dm_key("blocks." + std::to_string(i) + "." + std::string(leaf));
}

bool has_block_linear(const Safetensors& st, int i, std::string_view leaf) noexcept {
  const std::string qstem = block_quant_stem(i, leaf);
  if (vk_nn::LinearW4A4::exists(st, qstem)) return true;
  if (vk_nn::LinearW4A4::exists(st, dm_key(qstem))) return true;
  return st.has(block_dm_key(i, std::string(leaf) + ".weight"));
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

PddBlend blend_on_grid(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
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
  return blend_on_grid(grid, pdd_steps, cur, next);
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

std::vector<float> build_rope_cs(int l_text, int frames, int h_lat, int w_lat, int audio_streams, int audio_t,
                                 int head_dim, std::span<const float> inv_freq) {
  const int nf = static_cast<int>(inv_freq.size());
  const int rot_pairs = (std::min(head_dim / 2, nf * 3) / 2) * 2;
  const int ph = h_lat / 2;
  const int pw = w_lat / 2;
  const int l_img = frames * ph * pw;
  const int l_audio = audio_streams * audio_t;
  const int l_total = l_text + l_img + l_audio;
  std::vector<float> cs(std::size_t(l_total) * std::size_t(rot_pairs) * 2u, 0.0f);
  if (rot_pairs <= 0 || nf <= 0 || l_total <= 0) return cs;

  const std::vector<double> row_at = spatial_axis(h_lat, h_lat, w_lat);
  const std::vector<double> col_at = spatial_axis(w_lat, h_lat, w_lat);
  const double cursor = double(l_text);
  const double w_low = col_at.empty() ? 0.0 : col_at.front();
  const double w_high = col_at.empty() ? 0.0 : col_at.back();

  auto write_tok = [&](int tok, double p0, double p1, double p2) {
    const double pos[3] = {p0, p1, p2};
    float* dst = cs.data() + std::size_t(tok) * std::size_t(rot_pairs) * 2u;
    for (int p = 0; p < rot_pairs; ++p) {
      const int axis = std::min(2, p / nf);
      const float ang = float(pos[axis]) * inv_freq[static_cast<std::size_t>(p % nf)];
      dst[p * 2] = std::cos(ang);
      dst[p * 2 + 1] = std::sin(ang);
    }
  };

  int tok = 0;
  for (int i = 0; i < l_text; ++i, ++tok) write_tok(tok, double(i), 0.0, 0.0);

  double span_sum = 0.0;
  for (int t = 0; t < frames; ++t) {
    for (int py = 0; py < ph; ++py) {
      for (int px = 0; px < pw; ++px, ++tok) {
        write_tok(tok, cursor + span_sum, row_at[static_cast<std::size_t>(py)], col_at[static_cast<std::size_t>(px)]);
      }
    }
    span_sum += frame_span(t);
  }

  for (int pair = 0; pair < audio_streams; ++pair) {
    const double aw = (pair == 0) ? w_low : w_high;
    for (int step = 0; step < audio_t; ++step, ++tok) {
      write_tok(tok, cursor + double(step), 0.0, aw);
    }
  }
  return cs;
}

bool Config::matches(const Safetensors& st) noexcept {
  return st.has(dm_key("adaln_t_table")) && st.has(dm_key("video_patch_proj.weight")) &&
         st.has(dm_key("rope.inv_freq")) && st.has(dm_key("final_layer.video_out.weight"));
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not a MiniMax H3 checkpoint");
  Config c;
  const auto& vp = st.at(dm_key("video_patch_proj.weight"));
  const auto& ct = st.at(dm_key("adaln_t_table"));
  const auto& rf = st.at(dm_key("rope.inv_freq"));
  const auto& vo = st.at(dm_key("final_layer.video_out.weight"));

  c.hidden = static_cast<int>(vp.shape[0]);
  c.video_in = static_cast<int>(vp.shape[1]);
  c.curve_rows = static_cast<int>(ct.shape[0]);
  c.curve_dim = static_cast<int>(ct.shape[1]);
  c.rope_freqs = static_cast<int>(rf.shape[0]);
  c.pdd_steps = std::max(1, static_cast<int>(vo.shape[0]) / std::max(1, c.video_in));
  c.has_audio = st.has(dm_key("final_layer.audio_out.weight"));
  if (st.has(dm_key("audio_patch_proj.weight"))) {
    c.audio_in = static_cast<int>(st.at(dm_key("audio_patch_proj.weight")).shape[1]);
  }
  if (c.has_audio) {
    const auto& ao = st.at(dm_key("final_layer.audio_out.weight"));
    c.pdd_audio_steps = std::max(1, static_cast<int>(ao.shape[0]) / std::max(1, c.audio_in));
  }
  if (st.has(dm_key("condition_proj.weight"))) {
    c.text_dim = static_cast<int>(st.at(dm_key("condition_proj.weight")).shape[1]);
  }
  if (st.has(block_dm_key(0, "attn.q_norm.weight"))) {
    c.head_dim = static_cast<int>(st.at(block_dm_key(0, "attn.q_norm.weight")).shape[0]);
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

  while (has_block_linear(st, c.layers, "attn.qkv_proj")) ++c.layers;
  if (c.layers <= 0) throw std::runtime_error("h3_vk: no transformer blocks found");

  const std::string qstem0 = block_quant_stem(0, "attn.qkv_proj");
  const std::string fstem0 = block_quant_stem(0, "mlp.fc1");
  const bool w4 = vk_nn::LinearW4A4::exists(st, qstem0) || vk_nn::LinearW4A4::exists(st, dm_key(qstem0));
  c.format = w4 ? vk_nn::WeightFormat::w4a4 : vk_nn::WeightFormat::bf16;
  if (w4) {
    const std::string qp = vk_nn::LinearW4A4::exists(st, qstem0) ? qstem0 : dm_key(qstem0);
    const std::string fp = vk_nn::LinearW4A4::exists(st, fstem0) ? fstem0 : dm_key(fstem0);
    c.inner = static_cast<int>(st.at(qp + ".q_weight").shape[0]) / 3;
    c.ffn = static_cast<int>(st.at(fp + ".q_weight").shape[0]) / 2;
  } else {
    c.inner = static_cast<int>(st.at(block_dm_key(0, "attn.qkv_proj.weight")).shape[0]) / 3;
    c.ffn = static_cast<int>(st.at(block_dm_key(0, "mlp.fc1.weight")).shape[0]) / 2;
  }
  c.heads = c.inner / std::max(1, c.head_dim);
  return c;
}

Dit Dit::load(vk::Context& ctx, const std::filesystem::path& path, int max_blocks, const vk_lora::Stack* lora) {
  Safetensors st(path);
  return load(ctx, st, max_blocks, lora);
}

Dit Dit::load(vk::Context& ctx, const Safetensors& st, int max_blocks, const vk_lora::Stack* lora) {
  Dit m;
  m.cfg_ = Config::probe(st);
  m.curve_table_ = read_as<float>(st, dm_key("adaln_t_table"));
  m.inv_freq_ = read_as<float>(st, dm_key("rope.inv_freq"));
  m.video_patch_proj_ =
      vk_nn::Linear::load_bf16(ctx, st, dm_key("video_patch_proj.weight"), dm_key("video_patch_proj.bias"), lora);
  if (m.cfg_.has_audio && st.has(dm_key("audio_patch_proj.weight"))) {
    m.audio_patch_proj_ =
        vk_nn::Linear::load_bf16(ctx, st, dm_key("audio_patch_proj.weight"), dm_key("audio_patch_proj.bias"), lora);
  }
  if (st.has(dm_key("condition_proj.weight"))) {
    m.condition_proj_ =
        vk_nn::Linear::load_bf16(ctx, st, dm_key("condition_proj.weight"), dm_key("condition_proj.bias"), lora);
  }
  for (int ri = 0;; ++ri) {
    const std::string rp = dm_key("token_refiner.blocks." + std::to_string(ri) + ".");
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
  if (st.has(dm_key("token_refiner.final_norm.weight"))) {
    m.refiner_final_norm_ = vk_nn::upload_bf16(ctx, st, dm_key("token_refiner.final_norm.weight"));
  }
  m.final_norm_ = vk_nn::upload_bf16(ctx, st, dm_key("final_layer.norm.weight"));
  m.final_adaln_proj_ = vk_nn::Linear::load_bf16(ctx, st, dm_key("final_layer.adaln_proj.linear.weight"),
                                                 dm_key("final_layer.adaln_proj.linear.bias"), lora);
  m.final_video_out_ = vk_nn::Linear::load_bf16(ctx, st, dm_key("final_layer.video_out.weight"),
                                                dm_key("final_layer.video_out.bias"), lora);
  if (m.cfg_.has_audio) {
    m.final_audio_out_ = vk_nn::Linear::load_bf16(ctx, st, dm_key("final_layer.audio_out.weight"),
                                                  dm_key("final_layer.audio_out.bias"), lora);
  }

  const int n_blocks = (max_blocks > 0) ? std::min(max_blocks, m.cfg_.layers) : m.cfg_.layers;
  m.blocks_.reserve(std::size_t(n_blocks));
  for (int i = 0; i < n_blocks; ++i) {
    Block blk;
    blk.norm1_w = vk_nn::upload_bf16(ctx, st, block_dm_key(i, "norm1.weight"));
    blk.norm2_w = vk_nn::upload_bf16(ctx, st, block_dm_key(i, "norm2.weight"));
    blk.q_norm_w = vk_nn::upload_bf16(ctx, st, block_dm_key(i, "attn.q_norm.weight"));
    blk.k_norm_w = vk_nn::upload_bf16(ctx, st, block_dm_key(i, "attn.k_norm.weight"));
    blk.adaln_proj = vk_nn::Linear::load_bf16(ctx, st, block_dm_key(i, "adaln_proj.linear.weight"),
                                              block_dm_key(i, "adaln_proj.linear.bias"), lora);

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
    } else if (vk_nn::LinearW4A4::exists(st, dm_key(qstem))) {
      blk.is_w4a4 = true;
      blk.qkv_w4 = vk_nn::LinearW4A4::load(ctx, st, dm_key(qstem), m.cfg_.group_size, {}, lora);
      blk.out_w4 = vk_nn::LinearW4A4::load(ctx, st, dm_key(ostem), m.cfg_.group_size, {}, lora);
      blk.fc1_w4 = vk_nn::LinearW4A4::load(ctx, st, dm_key(f1stem), m.cfg_.group_size, {}, lora);
      blk.fc2_w4 = vk_nn::LinearW4A4::load(ctx, st, dm_key(f2stem), m.cfg_.group_size, {}, lora);
    } else {
      blk.qkv_bf16 = vk_nn::Linear::load_bf16(ctx, st, block_dm_key(i, "attn.qkv_proj.weight"),
                                              block_dm_key(i, "attn.qkv_proj.bias"), lora);
      blk.out_bf16 = vk_nn::Linear::load_bf16(ctx, st, block_dm_key(i, "attn.out_proj.weight"),
                                              block_dm_key(i, "attn.out_proj.bias"), lora);
      blk.fc1_bf16 = vk_nn::Linear::load_bf16(ctx, st, block_dm_key(i, "mlp.fc1.weight"),
                                              block_dm_key(i, "mlp.fc1.bias"), lora);
      blk.fc2_bf16 = vk_nn::Linear::load_bf16(ctx, st, block_dm_key(i, "mlp.fc2.weight"),
                                              block_dm_key(i, "mlp.fc2.bias"), lora);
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
  const int ph = h_lat / 2, pw = w_lat / 2;
  const int l_img = frames * ph * pw;
  const int l_audio = with_audio ? cfg_.audio_streams * audio_t : 0;
  const int l_text = (cfg_.text_dim > 0 && !text_cond.empty()) ? (int(text_cond.size()) / cfg_.text_dim) : 0;
  const int l_total = l_text + l_img + l_audio;
  const int d = cfg_.hidden;
  const int inner = cfg_.inner;
  const int ffn = cfg_.ffn;

  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.0f - std::clamp(sigma_v, 0.0f, 1.0f);
  const float t_a = 1.0f - std::clamp(shift_sigma(sigma_v, shift_video, shift_audio), 0.0f, 1.0f);
  const int n_t = with_audio ? 2 : 1;
  std::vector<float> curve_v, curve_a;
  sample_curve(curve_table_, cfg_.curve_rows, cfg_.curve_dim, t_v, curve_v);
  std::vector<float> curve_va = curve_v;
  if (with_audio) {
    sample_curve(curve_table_, cfg_.curve_rows, cfg_.curve_dim, t_a, curve_a);
    curve_va.insert(curve_va.end(), curve_a.begin(), curve_a.end());
  }
  const vk::Buffer d_curve = vk_nn::upload_bf16_vec(ctx, curve_va);
  const vk::Buffer d_lat = vk_nn::upload_f32_vec(ctx, video_lat_cthw);
  const int rot_pairs = (std::min(cfg_.head_dim / 2, cfg_.rope_freqs * 3) / 2) * 2;
  const vk::Buffer d_rope = vk_nn::upload_f32_vec(
      ctx, build_rope_cs(l_text, frames, h_lat, w_lat, with_audio ? cfg_.audio_streams : 0, audio_t, cfg_.head_dim,
                         inv_freq_));
  vk::Buffer d_txt;
  if (l_text > 0) d_txt = vk_nn::upload_bf16_vec(ctx, text_cond);
  vk::Buffer d_aud_rows;
  if (with_audio) {
    std::vector<float> a_rows(std::size_t(l_audio) * cfg_.audio_in);
    for (int pair = 0; pair < cfg_.audio_streams; ++pair) {
      for (int step = 0; step < audio_t; ++step) {
        const std::size_t row = std::size_t(pair) * audio_t + step;
        for (int c = 0; c < cfg_.audio_in; ++c) {
          a_rows[row * cfg_.audio_in + c] = audio_lat_cst[(std::size_t(c) * cfg_.audio_streams + pair) * audio_t + step];
        }
      }
    }
    d_aud_rows = vk_nn::upload_bf16_vec(ctx, a_rows);
  }

  const std::size_t al = ctx.info().min_storage_buffer_align;
  std::size_t w4_ws = 0;
  std::size_t lora_ws = std::max({video_patch_proj_.lora_scratch_bytes(l_img, al),
                                  audio_patch_proj_.lora_scratch_bytes(std::max(1, l_audio), al),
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
      lora_ws = std::max({lora_ws, blk.qkv_bf16.lora_scratch_bytes(l_total, al),
                          blk.out_bf16.lora_scratch_bytes(l_total, al),
                          blk.fc1_bf16.lora_scratch_bytes(l_total, al),
                          blk.fc2_bf16.lora_scratch_bytes(l_total, al)});
    }
  }
  const std::size_t h_b = round_up(std::size_t(l_total) * d * 2u, al);
  const std::size_t i_b = round_up(std::size_t(l_total) * inner * 2u, al);
  const std::size_t f_b = round_up(std::size_t(l_total) * ffn * 2u, al);
  const std::size_t a_out_b =
      with_audio ? round_up(std::size_t(l_audio) * std::size_t(final_audio_out_.out_features) * 2u, al) : 0u;
  const std::size_t scratch_b = h_b * 4u + i_b * 7u + f_b * 3u + w4_ws + lora_ws + a_out_b +
                                round_up(std::size_t(n_t) * 18u * d * 2u, al) +
                                round_up(std::size_t(l_img) * cfg_.video_in * 2u * std::size_t(std::max(1, cfg_.pdd_steps)), al) +
                                al * 32u;
  vk::Arena arena(ctx, scratch_b, vk::MemoryUsage::device_local);

  const vk::BufferBinding h = arena.alloc(std::size_t(l_total) * d * 2u);
  const vk::BufferBinding h_img{h.buffer, h.offset + std::size_t(l_text) * d * 2u, std::size_t(l_img) * d * 2u};
  const vk::BufferBinding h_aud{h.buffer, h.offset + std::size_t(l_text + l_img) * d * 2u,
                                std::size_t(l_audio) * d * 2u};
  {
    vk::Batch b(ctx);
    auto sc = arena.scope();
    if (l_text > 0 && condition_proj_.valid()) {
      condition_proj_.record(b, ops, vk_ops::whole(d_txt), {h.buffer, h.offset, std::size_t(l_text) * d * 2u}, l_text,
                             &arena);
    }
    const vk::BufferBinding patch_tok = arena.alloc(std::size_t(l_img) * cfg_.video_in * 2u);
    ops.record_patchify(b, vk_ops::whole(d_lat), patch_tok, frames, lat_c, h_lat, w_lat, 2, true);
    b.barrier();
    video_patch_proj_.record(b, ops, patch_tok, h_img, l_img, &arena);
    if (with_audio) {
      audio_patch_proj_.record(b, ops, vk_ops::whole(d_aud_rows), h_aud, l_audio, &arena);
    }
    b.submit();
  }
  if (l_text > 0 && (!refiner_blocks_.empty() || refiner_final_norm_.valid())) {
    const vk::BufferBinding h_txt{h.buffer, h.offset, std::size_t(l_text) * d * 2u};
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
      {
        vk::Batch b(ctx);
        const auto n1w = vk_ops::whole(rb.norm1_w);
        ops.record_rmsnorm_bf16(b, h_txt, &n1w, nullptr, nullptr, nullptr, nullptr, u, l_text, d, cfg_.rms_eps);
        b.barrier();
        rb.qkv.record(b, ops, u, qkv, l_text, &arena);
        b.barrier();
        const std::size_t row_b = std::size_t(inner) * sizeof(BF16);
        for (int r = 0; r < l_text; ++r) {
          const std::size_t src_base = qkv.offset + std::size_t(r) * 3u * row_b;
          b.copy_buffer({qkv.buffer, src_base, row_b}, {qb.buffer, qb.offset + std::size_t(r) * row_b, row_b}, row_b);
          b.copy_buffer({qkv.buffer, src_base + row_b, row_b}, {kb.buffer, kb.offset + std::size_t(r) * row_b, row_b},
                        row_b);
          b.copy_buffer({qkv.buffer, src_base + 2u * row_b, row_b},
                        {vb.buffer, vb.offset + std::size_t(r) * row_b, row_b}, row_b);
        }
        ops.record_rmsnorm_heads_bf16(b, qb, vk_ops::whole(rb.q_norm_w), l_text * cfg_.heads, cfg_.head_dim,
                                      cfg_.rms_eps);
        ops.record_rmsnorm_heads_bf16(b, kb, vk_ops::whole(rb.k_norm_w), l_text * cfg_.heads, cfg_.head_dim,
                                      cfg_.rms_eps);
        b.barrier();
        if (rot_pairs > 0) {
          const vk::BufferBinding txt_rope{&d_rope, 0,
                                           std::size_t(l_text) * std::size_t(rot_pairs) * 2u * sizeof(float)};
          ops.record_rope_3d_bf16(b, qb, txt_rope, {l_text, cfg_.heads, cfg_.head_dim, rot_pairs, 0, true});
          ops.record_rope_3d_bf16(b, kb, txt_rope, {l_text, cfg_.heads, cfg_.head_dim, rot_pairs, 0, true});
          b.barrier();
        }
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
        b.submit();
      }
    }
    if (refiner_final_norm_.valid()) {
      auto sc = arena.scope();
      const vk::BufferBinding tmp = arena.alloc(std::size_t(l_text) * d * 2u);
      const auto rfw = vk_ops::whole(refiner_final_norm_);
      vk::Batch b(ctx);
      ops.record_rmsnorm_bf16(b, h_txt, &rfw, nullptr, nullptr, nullptr, nullptr, tmp, l_text, d, cfg_.rms_eps);
      b.copy_buffer(tmp, h_txt, std::size_t(l_text) * d * 2u);
      b.submit();
    }
  }

  const std::size_t mod_slot_floats = round_up(std::size_t(d) * sizeof(float), al) / sizeof(float);
  for (const auto& blk : blocks_) {
    auto sc = arena.scope();
    const int adaln_out = blk.adaln_proj.out_features;
    const vk::BufferBinding mod_b = arena.alloc(std::size_t(n_t) * std::size_t(adaln_out) * 2u);
    {
      vk::Batch mb(ctx);
      blk.adaln_proj.record(mb, ops, vk_ops::whole(d_curve), mod_b, n_t, &arena);
      mb.submit();
    }
    std::vector<BF16> mh(std::size_t(n_t) * static_cast<std::size_t>(adaln_out));
    mod_b.buffer->download(ctx, mh.data(), mh.size() * 2, mod_b.offset);
    // Modality layout matches CUDA dit.cpp: 0 = video (t_v), 1 = text (t_v), 2 = audio (t_a).
    std::vector<float> mf(18u * mod_slot_floats, 0.0f);
    auto copy_mod = [&](int dst_mod, int src_t_row, int src_mod) {
      const int src_col0 = (src_mod * 6 * d + 6 * d <= adaln_out) ? (src_mod * 6 * d) : 0;
      const int avail = std::max(0, std::min(6 * d, adaln_out - src_col0));
      const std::size_t src_base = std::size_t(src_t_row) * std::size_t(adaln_out) + std::size_t(src_col0);
      for (int s = 0; s < 6; ++s) {
        const int col0 = s * d;
        const int n_copy = std::max(0, std::min(d, avail - col0));
        float* dst = mf.data() + std::size_t(dst_mod * 6 + s) * mod_slot_floats;
        for (int c = 0; c < n_copy; ++c) {
          dst[c] = host_dtype::bf16_to_float(mh[src_base + std::size_t(col0 + c)]);
        }
      }
    };
    copy_mod(0, 0, 0);
    copy_mod(1, 0, 1);
    copy_mod(2, with_audio ? 1 : 0, 2);
    const vk::Buffer d_mod = vk_nn::upload_f32_vec(ctx, mf);
    auto slice_mod = [&](int mod_idx, int slot) -> vk::BufferBinding {
      return {&d_mod, std::size_t(mod_idx * 6 + slot) * mod_slot_floats * sizeof(float),
              std::size_t(d) * sizeof(float)};
    };
    auto slice_rows = [&](vk::BufferBinding base, int row0, int rows) -> vk::BufferBinding {
      return {base.buffer, base.offset + std::size_t(row0) * std::size_t(d) * 2u,
              std::size_t(rows) * std::size_t(d) * 2u};
    };
    auto record_mod_norm = [&](vk::Batch& b, vk::BufferBinding src, const vk::BufferBinding& nw, vk::BufferBinding dst,
                               int shift_slot, int scale_slot) {
      if (l_text > 0) {
        const auto sh = slice_mod(1, shift_slot), sc_b = slice_mod(1, scale_slot);
        ops.record_rmsnorm_bf16(b, slice_rows(src, 0, l_text), &nw, &sh, &sc_b, nullptr, nullptr,
                                slice_rows(dst, 0, l_text), l_text, d, cfg_.rms_eps);
      }
      if (l_img > 0) {
        const auto sh = slice_mod(0, shift_slot), sc_b = slice_mod(0, scale_slot);
        ops.record_rmsnorm_bf16(b, slice_rows(src, l_text, l_img), &nw, &sh, &sc_b, nullptr, nullptr,
                                slice_rows(dst, l_text, l_img), l_img, d, cfg_.rms_eps);
      }
      if (l_audio > 0) {
        const auto sh = slice_mod(2, shift_slot), sc_b = slice_mod(2, scale_slot);
        ops.record_rmsnorm_bf16(b, slice_rows(src, l_text + l_img, l_audio), &nw, &sh, &sc_b, nullptr, nullptr,
                                slice_rows(dst, l_text + l_img, l_audio), l_audio, d, cfg_.rms_eps);
      }
    };
    auto record_mod_gate_add = [&](vk::Batch& b, vk::BufferBinding dst, vk::BufferBinding src, int gate_slot) {
      if (l_text > 0) {
        ops.record_gated_add_bf16(b, slice_rows(dst, 0, l_text), slice_rows(src, 0, l_text), slice_mod(1, gate_slot),
                                  l_text, d, false);
      }
      if (l_img > 0) {
        ops.record_gated_add_bf16(b, slice_rows(dst, l_text, l_img), slice_rows(src, l_text, l_img),
                                  slice_mod(0, gate_slot), l_img, d, false);
      }
      if (l_audio > 0) {
        ops.record_gated_add_bf16(b, slice_rows(dst, l_text + l_img, l_audio),
                                  slice_rows(src, l_text + l_img, l_audio), slice_mod(2, gate_slot), l_audio, d, false);
      }
    };

    const vk::BufferBinding u = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding qkv = arena.alloc(std::size_t(l_total) * 3 * inner * 2u);
    const vk::BufferBinding qb = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding kb = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding vb = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(l_total) * inner * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(l_total) * 2 * ffn * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(l_total) * ffn * 2u);

    {
      vk::Batch b(ctx);
      const auto n1w = vk_ops::whole(blk.norm1_w);
      record_mod_norm(b, h, n1w, u, 0, 1);
      b.barrier();
      if (blk.is_w4a4) blk.qkv_w4.record(b, ops, arena, u, qkv, l_total);
      else blk.qkv_bf16.record(b, ops, u, qkv, l_total, &arena);
      b.submit();
    }

    std::vector<BF16> qkv_h(std::size_t(l_total) * 3 * inner);
    qkv.buffer->download(ctx, qkv_h.data(), qkv_h.size() * 2, qkv.offset);
    std::vector<BF16> qh(std::size_t(l_total) * inner), kh(qh.size()), vh(qh.size());
    for (int r = 0; r < l_total; ++r) {
      const BF16* src = qkv_h.data() + std::size_t(r) * 3 * inner;
      std::copy_n(src + 0 * inner, inner, qh.data() + std::size_t(r) * inner);
      std::copy_n(src + 1 * inner, inner, kh.data() + std::size_t(r) * inner);
      std::copy_n(src + 2 * inner, inner, vh.data() + std::size_t(r) * inner);
    }
    arena.buffer_mut().upload(ctx, qh.data(), qh.size() * 2, qb.offset);
    arena.buffer_mut().upload(ctx, kh.data(), kh.size() * 2, kb.offset);
    arena.buffer_mut().upload(ctx, vh.data(), vh.size() * 2, vb.offset);

    {
      vk::Batch b(ctx);
      ops.record_rmsnorm_heads_bf16(b, qb, vk_ops::whole(blk.q_norm_w), l_total * cfg_.heads, cfg_.head_dim,
                                    cfg_.rms_eps);
      ops.record_rmsnorm_heads_bf16(b, kb, vk_ops::whole(blk.k_norm_w), l_total * cfg_.heads, cfg_.head_dim,
                                    cfg_.rms_eps);
      b.barrier();
      if (rot_pairs > 0) {
        ops.record_rope_3d_bf16(b, qb, vk_ops::whole(d_rope),
                                {l_total, cfg_.heads, cfg_.head_dim, rot_pairs, 0, true});
        ops.record_rope_3d_bf16(b, kb, vk_ops::whole(d_rope),
                                {l_total, cfg_.heads, cfg_.head_dim, rot_pairs, 0, true});
        b.barrier();
      }
      const vk_ops::AttnParams ap{l_total, l_total, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false};
      if (spark && spark->enabled) ops.record_attn_spark_bf16(b, qb, kb, vb, ao, ap, *spark);
      else ops.record_attn_bf16(b, qb, kb, vb, ao, ap);
      b.barrier();
      if (blk.is_w4a4) blk.out_w4.record(b, ops, arena, ao, po, l_total);
      else blk.out_bf16.record(b, ops, ao, po, l_total, &arena);
      b.barrier();
      record_mod_gate_add(b, h, po, 2);
      b.barrier();

      const auto n2w = vk_ops::whole(blk.norm2_w);
      record_mod_norm(b, h, n2w, u, 3, 4);
      b.barrier();
      if (blk.is_w4a4) blk.fc1_w4.record(b, ops, arena, u, gu, l_total);
      else blk.fc1_bf16.record(b, ops, u, gu, l_total, &arena);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, l_total, ffn);
      b.barrier();
      if (blk.is_w4a4) blk.fc2_w4.record(b, ops, arena, mid, po, l_total);
      else blk.fc2_bf16.record(b, ops, mid, po, l_total, &arena);
      b.barrier();
      record_mod_gate_add(b, h, po, 5);
      b.submit();
    }
  }

  std::vector<float> out_audio;
  vk::Buffer d_out(ctx, video_lat_cthw.size() * sizeof(float), vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding fmod_b = arena.alloc(std::size_t(n_t) * 2u * std::size_t(d) * 2u);
    {
      vk::Batch b(ctx);
      final_adaln_proj_.record(b, ops, vk_ops::whole(d_curve), fmod_b, n_t, &arena);
      b.submit();
    }
    std::vector<BF16> fh(std::size_t(n_t) * 2u * std::size_t(d));
    fmod_b.buffer->download(ctx, fh.data(), fh.size() * 2, fmod_b.offset);
    std::vector<float> ff(4u * mod_slot_floats, 0.0f);
    for (int s = 0; s < 2; ++s) {
      for (int c = 0; c < d; ++c) {
        ff[std::size_t(s) * mod_slot_floats + std::size_t(c)] = host_dtype::bf16_to_float(fh[std::size_t(s * d + c)]);
        const std::size_t a_row = with_audio ? std::size_t(2 * d) : 0u;
        ff[std::size_t(2 + s) * mod_slot_floats + std::size_t(c)] =
            host_dtype::bf16_to_float(fh[a_row + std::size_t(s * d + c)]);
      }
    }
    const vk::Buffer d_ff = vk_nn::upload_f32_vec(ctx, ff);
    const vk::BufferBinding fsh_v{&d_ff, 0u, std::size_t(d) * sizeof(float)};
    const vk::BufferBinding fsc_v{&d_ff, mod_slot_floats * sizeof(float), std::size_t(d) * sizeof(float)};
    const vk::BufferBinding fsh_a{&d_ff, 2u * mod_slot_floats * sizeof(float), std::size_t(d) * sizeof(float)};
    const vk::BufferBinding fsc_a{&d_ff, 3u * mod_slot_floats * sizeof(float), std::size_t(d) * sizeof(float)};
    const vk::BufferBinding u_img = arena.alloc(std::size_t(l_img) * d * 2u);
    const int out_cols = final_video_out_.out_features;
    const vk::BufferBinding all_v = arena.alloc(std::size_t(l_img) * out_cols * 2u);
    const vk::BufferBinding fnw = vk_ops::whole(final_norm_);

    vk::Batch b(ctx);
    ops.record_rmsnorm_bf16(b, h_img, &fnw, &fsh_v, &fsc_v, nullptr, nullptr, u_img, l_img, d, cfg_.rms_eps);
    b.barrier();
    final_video_out_.record(b, ops, u_img, all_v, l_img, &arena);
    b.submit();

    const PddBlend v_blend = plan_pdd_blend(cfg_.pdd_sigmas, cfg_.pdd_steps, sigma, sigma_next, shift_video, shift_video);
    const int v_heads = std::max(1, out_cols / std::max(1, cfg_.video_in));
    std::vector<BF16> all_h(std::size_t(l_img) * out_cols);
    all_v.buffer->download(ctx, all_h.data(), all_h.size() * 2, all_v.offset);
    std::vector<BF16> sel_h(std::size_t(l_img) * cfg_.video_in);
    for (int r = 0; r < l_img; ++r) {
      const BF16* row_base = all_h.data() + std::size_t(r) * out_cols;
      BF16* dst = sel_h.data() + std::size_t(r) * cfg_.video_in;
      if (v_blend.count == 1) {
        const int h_idx = std::clamp(v_blend.start, 0, v_heads - 1);
        std::copy_n(row_base + std::size_t(h_idx) * cfg_.video_in, cfg_.video_in, dst);
      } else {
        for (int c = 0; c < cfg_.video_in; ++c) {
          float acc = 0.0f;
          for (int k = 0; k < v_blend.count; ++k) {
            const int h_idx = std::clamp(v_blend.start + k, 0, v_heads - 1);
            acc += v_blend.weights[std::size_t(k)] *
                   host_dtype::bf16_to_float(row_base[std::size_t(h_idx) * cfg_.video_in + c]);
          }
          dst[c] = host_dtype::float_to_bf16(acc);
        }
      }
    }
    vk::Buffer d_sel(ctx, sel_h.size() * 2u, vk::MemoryUsage::device_local);
    d_sel.upload(ctx, sel_h.data(), sel_h.size() * 2u);
    vk::Batch ub(ctx);
    ops.record_unpatchify(ub, vk_ops::whole(d_sel), vk_ops::whole(d_out), frames, lat_c, h_lat, w_lat, 2, true);
    ub.submit();

    if (with_audio) {
      auto asc = arena.scope();
      const vk::BufferBinding u_aud = arena.alloc(std::size_t(l_audio) * d * 2u);
      const int a_out_cols = final_audio_out_.out_features;
      const vk::BufferBinding all_a = arena.alloc(std::size_t(l_audio) * a_out_cols * 2u);
      vk::Batch ab(ctx);
      ops.record_rmsnorm_bf16(ab, h_aud, &fnw, &fsh_a, &fsc_a, nullptr, nullptr, u_aud, l_audio, d, cfg_.rms_eps);
      ab.barrier();
      final_audio_out_.record(ab, ops, u_aud, all_a, l_audio, &arena);
      ab.submit();

      std::vector<BF16> ah(std::size_t(l_audio) * a_out_cols);
      all_a.buffer->download(ctx, ah.data(), ah.size() * 2u, all_a.offset);
      const int a_heads = std::max(1, a_out_cols / std::max(1, cfg_.audio_in));
      const PddBlend a_blend =
          plan_pdd_blend(cfg_.pdd_sigmas, std::min(cfg_.pdd_audio_steps, a_heads), sigma, sigma_next, shift_video, shift_audio);
      out_audio.assign(audio_elems, 0.0f);
      for (int pair = 0; pair < cfg_.audio_streams; ++pair) {
        for (int step = 0; step < audio_t; ++step) {
          const std::size_t row = std::size_t(pair) * audio_t + step;
          const BF16* row_base = ah.data() + row * a_out_cols;
          for (int c = 0; c < cfg_.audio_in; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < a_blend.count; ++k) {
              const int h_idx = std::clamp(a_blend.start + k, 0, a_heads - 1);
              acc += a_blend.weights[std::size_t(k)] *
                     host_dtype::bf16_to_float(row_base[std::size_t(h_idx) * cfg_.audio_in + c]);
            }
            out_audio[(std::size_t(c) * cfg_.audio_streams + pair) * audio_t + step] = acc;
          }
        }
      }
    }
  }

  std::vector<float> out(video_lat_cthw.size());
  d_out.download(ctx, out.data(), out.size() * sizeof(float));
  return {std::move(out), std::move(out_audio)};
}

}

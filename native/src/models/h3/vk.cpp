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

std::vector<float> build_h3_rope_cs(int l_text, int frames, int ph, int pw, int audio_streams, int audio_t, int head_dim,
                                    const std::vector<float>& inv_freq) {
  const int nf = static_cast<int>(inv_freq.size());
  const int rot_pairs = std::min(head_dim / 2, nf * 3);
  const int l_img = frames * ph * pw;
  const int l_audio = audio_streams * audio_t;
  const int l_total = l_text + l_img + l_audio;
  std::vector<float> cs(std::size_t(l_total) * rot_pairs * 2u, 0.0f);

  for (int tok = 0; tok < l_total; ++tok) {
    float pos[3] = {0.0f, 0.0f, 0.0f};
    if (tok < l_text) {
      pos[0] = pos[1] = pos[2] = float(tok);
    } else if (tok < l_text + l_img) {
      const int idx = tok - l_text;
      const int px = idx % pw;
      const int tmp = idx / pw;
      const int py = tmp % ph;
      const int t = tmp / ph;
      pos[0] = float(l_text + t);
      pos[1] = float(l_text + py);
      pos[2] = float(l_text + px);
    } else {
      const int idx = tok - l_text - l_img;
      const int step = idx % std::max(1, audio_t);
      const int pair = idx / std::max(1, audio_t);
      pos[0] = float(l_text + step);
      pos[1] = float(l_text + pair);
      pos[2] = float(l_text + step);
    }
    float* dst = cs.data() + std::size_t(tok) * rot_pairs * 2u;
    for (int p = 0; p < rot_pairs; ++p) {
      const int axis = std::min(2, p / std::max(1, nf));
      const float ang = pos[axis] * inv_freq[std::size_t(p % std::max(1, nf))];
      dst[p * 2] = std::cos(ang);
      dst[p * 2 + 1] = std::sin(ang);
    }
  }
  return cs;
}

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
      if (j.contains("transformer") && j["transformer"].is_object()) {
        const auto& tr = j["transformer"];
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

  std::vector<float> curve_v;
  sample_curve(curve_table_, cfg_.curve_rows, cfg_.curve_dim, 1.0f - std::clamp(sigma, 0.0f, 1.0f), curve_v);
  const vk::Buffer d_curve = vk_nn::upload_bf16_vec(ctx, curve_v);
  const vk::Buffer d_lat = vk_nn::upload_f32_vec(ctx, video_lat_cthw);
  const vk::Buffer d_rope = vk_nn::upload_f32_vec(
      ctx, build_h3_rope_cs(l_text, frames, ph, pw, with_audio ? cfg_.audio_streams : 0, audio_t, cfg_.head_dim,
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
                                  final_adaln_proj_.lora_scratch_bytes(1, al),
                                  final_video_out_.lora_scratch_bytes(l_img, al),
                                  final_audio_out_.lora_scratch_bytes(std::max(1, l_audio), al)});
  for (const auto& blk : blocks_) {
    lora_ws = std::max(lora_ws, blk.adaln_proj.lora_scratch_bytes(1, al));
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
                                round_up(std::size_t(18) * d * 2u, al) +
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
    ops.record_patchify(b, vk_ops::whole(d_lat), patch_tok, frames, lat_c, h_lat, w_lat, 2);
    b.barrier();
    video_patch_proj_.record(b, ops, patch_tok, h_img, l_img, &arena);
    if (with_audio) {
      audio_patch_proj_.record(b, ops, vk_ops::whole(d_aud_rows), h_aud, l_audio, &arena);
    }
    b.submit();
  }

  for (const auto& blk : blocks_) {
    auto sc = arena.scope();
    const int adaln_out = blk.adaln_proj.out_features;
    const vk::BufferBinding mod_b = arena.alloc(std::size_t(adaln_out) * 2u);
    {
      vk::Batch mb(ctx);
      blk.adaln_proj.record(mb, ops, vk_ops::whole(d_curve), mod_b, 1, &arena);
      mb.submit();
    }
    std::vector<BF16> mh(static_cast<std::size_t>(adaln_out));
    mod_b.buffer->download(ctx, mh.data(), mh.size() * 2, mod_b.offset);
    std::vector<float> mf(std::min(adaln_out, 6 * d));
    for (std::size_t j = 0; j < mf.size(); ++j) mf[j] = host_dtype::bf16_to_float(mh[j]);
    const vk::Buffer d_mod = vk_nn::upload_f32_vec(ctx, mf);
    auto slice_f = [&](int slot) -> vk::BufferBinding {
      return {&d_mod, std::size_t(slot) * d * sizeof(float), std::size_t(d) * sizeof(float)};
    };
    const auto sh1 = slice_f(0), sc1 = slice_f(1), g1 = slice_f(2);
    const auto sh2 = slice_f(3), sc2 = slice_f(4), g2 = slice_f(5);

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
      ops.record_rmsnorm_bf16(b, h, &n1w, &sh1, &sc1, nullptr, nullptr, u, l_total, d, cfg_.rms_eps);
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
      const int rot_pairs = std::min(cfg_.head_dim / 2, cfg_.rope_freqs * 3);
      ops.record_rope_3d_bf16(b, qb, vk_ops::whole(d_rope),
                              {l_total, cfg_.heads, cfg_.head_dim, rot_pairs, 0, false});
      ops.record_rope_3d_bf16(b, kb, vk_ops::whole(d_rope),
                              {l_total, cfg_.heads, cfg_.head_dim, rot_pairs, 0, false});
      b.barrier();
      const vk_ops::AttnParams ap{l_total, l_total, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false};
      if (spark && spark->enabled) ops.record_attn_spark_bf16(b, qb, kb, vb, ao, ap, *spark);
      else ops.record_attn_bf16(b, qb, kb, vb, ao, ap);
      b.barrier();
      if (blk.is_w4a4) blk.out_w4.record(b, ops, arena, ao, po, l_total);
      else blk.out_bf16.record(b, ops, ao, po, l_total, &arena);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, g1, l_total, d, false);
      b.barrier();

      const auto n2w = vk_ops::whole(blk.norm2_w);
      ops.record_rmsnorm_bf16(b, h, &n2w, &sh2, &sc2, nullptr, nullptr, u, l_total, d, cfg_.rms_eps);
      b.barrier();
      if (blk.is_w4a4) blk.fc1_w4.record(b, ops, arena, u, gu, l_total);
      else blk.fc1_bf16.record(b, ops, u, gu, l_total, &arena);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, l_total, ffn);
      b.barrier();
      if (blk.is_w4a4) blk.fc2_w4.record(b, ops, arena, mid, po, l_total);
      else blk.fc2_bf16.record(b, ops, mid, po, l_total, &arena);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, g2, l_total, d, false);
      b.submit();
    }
  }

  std::vector<float> out_audio;
  vk::Buffer d_out(ctx, video_lat_cthw.size() * sizeof(float), vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding fmod_b = arena.alloc(std::size_t(2) * d * 2u);
    {
      vk::Batch b(ctx);
      final_adaln_proj_.record(b, ops, vk_ops::whole(d_curve), fmod_b, 1, &arena);
      b.submit();
    }
    std::vector<BF16> fh(std::size_t(2) * d);
    fmod_b.buffer->download(ctx, fh.data(), fh.size() * 2, fmod_b.offset);
    std::vector<float> ff(fh.size());
    for (std::size_t j = 0; j < fh.size(); ++j) ff[j] = host_dtype::bf16_to_float(fh[j]);
    const vk::Buffer d_ff = vk_nn::upload_f32_vec(ctx, ff);
    const vk::BufferBinding fsh{&d_ff, 0, std::size_t(d) * sizeof(float)};
    const vk::BufferBinding fsc{&d_ff, std::size_t(d) * sizeof(float), std::size_t(d) * sizeof(float)};
    const vk::BufferBinding u_img = arena.alloc(std::size_t(l_img) * d * 2u);
    const int out_cols = final_video_out_.out_features;
    const vk::BufferBinding all_v = arena.alloc(std::size_t(l_img) * out_cols * 2u);
    const vk::BufferBinding fnw = vk_ops::whole(final_norm_);

    vk::Batch b(ctx);
    ops.record_rmsnorm_bf16(b, h_img, &fnw, &fsh, &fsc, nullptr, nullptr, u_img, l_img, d, cfg_.rms_eps);
    b.barrier();
    final_video_out_.record(b, ops, u_img, all_v, l_img, &arena);
    b.submit();

    const int head_idx = std::clamp(pdd_step, 0, std::max(0, cfg_.pdd_steps - 1));
    std::vector<BF16> all_h(std::size_t(l_img) * out_cols);
    all_v.buffer->download(ctx, all_h.data(), all_h.size() * 2, all_v.offset);
    std::vector<BF16> sel_h(std::size_t(l_img) * cfg_.video_in);
    for (int r = 0; r < l_img; ++r) {
      std::copy_n(all_h.data() + std::size_t(r) * out_cols + std::size_t(head_idx) * cfg_.video_in, cfg_.video_in,
                  sel_h.data() + std::size_t(r) * cfg_.video_in);
    }
    vk::Buffer d_sel(ctx, sel_h.size() * 2u, vk::MemoryUsage::device_local);
    d_sel.upload(ctx, sel_h.data(), sel_h.size() * 2u);
    vk::Batch ub(ctx);
    ops.record_unpatchify(ub, vk_ops::whole(d_sel), vk_ops::whole(d_out), frames, lat_c, h_lat, w_lat, 2);
    ub.submit();

    if (with_audio) {
      auto asc = arena.scope();
      const vk::BufferBinding u_aud = arena.alloc(std::size_t(l_audio) * d * 2u);
      const int a_out_cols = final_audio_out_.out_features;
      const vk::BufferBinding all_a = arena.alloc(std::size_t(l_audio) * a_out_cols * 2u);
      vk::Batch ab(ctx);
      ops.record_rmsnorm_bf16(ab, h_aud, &fnw, &fsh, &fsc, nullptr, nullptr, u_aud, l_audio, d, cfg_.rms_eps);
      ab.barrier();
      final_audio_out_.record(ab, ops, u_aud, all_a, l_audio, &arena);
      ab.submit();

      std::vector<BF16> ah(std::size_t(l_audio) * a_out_cols);
      all_a.buffer->download(ctx, ah.data(), ah.size() * 2u, all_a.offset);
      const int a_heads = std::max(1, a_out_cols / std::max(1, cfg_.audio_in));
      const int a_head = std::clamp(pdd_step, 0, a_heads - 1);
      out_audio.assign(audio_elems, 0.0f);
      for (int pair = 0; pair < cfg_.audio_streams; ++pair) {
        for (int step = 0; step < audio_t; ++step) {
          const std::size_t row = std::size_t(pair) * audio_t + step;
          const BF16* src = ah.data() + row * a_out_cols + std::size_t(a_head) * cfg_.audio_in;
          for (int c = 0; c < cfg_.audio_in; ++c) {
            out_audio[(std::size_t(c) * cfg_.audio_streams + pair) * audio_t + step] =
                host_dtype::bf16_to_float(src[c]);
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

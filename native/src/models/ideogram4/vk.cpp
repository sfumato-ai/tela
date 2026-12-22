#include "models/ideogram4/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::ideogram4_vk {
namespace {

constexpr double k_rope_theta = 5000000.0;
constexpr int k_image_pos_offset = 65536;
constexpr std::array<int, 3> k_mrope_section = {24, 20, 20};

std::string detect_prefix(const Safetensors& st) noexcept {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "input_proj.weight") && st.has(p + "llm_cond_proj.weight") &&
        st.has(p + "layers.0.attention.qkv.weight")) {
      return p;
    }
  }
  return "\x01";
}

std::vector<float> build_sinusoidal_t(float t, int dim) {
  std::vector<float> out(static_cast<std::size_t>(dim));
  const int half = dim / 2;
  for (int i = 0; i < half; ++i) {
    const double freq = std::exp(-std::log(10000.0) * double(i) / double(half));
    const double ang = double(t) * freq;
    out[std::size_t(i)] = static_cast<float>(std::cos(ang));
    out[std::size_t(half + i)] = static_cast<float>(std::sin(ang));
  }
  return out;
}

std::vector<float> build_mrope_cs(int l_text, int grid_h, int grid_w, int head_dim,
                                  std::span<const Dit::RefImageTokens> refs = {}) {
  const int half = head_dim / 2;
  const int l_img = grid_h * grid_w;
  int l_ref = 0;
  for (const auto& rf : refs) l_ref += rf.grid_h * rf.grid_w;
  const int l_total = l_text + l_img + l_ref;
  std::vector<double> inv_freq(static_cast<std::size_t>(half));
  for (int k = 0; k < half; ++k) {
    inv_freq[std::size_t(k)] = 1.0 / std::pow(k_rope_theta, double(2 * k) / double(head_dim));
  }
  const int h_end = std::min(half, k_mrope_section[1] * 3);
  const int w_end = std::min(half, k_mrope_section[2] * 3);
  std::vector<float> cs(std::size_t(l_total) * half * 2u);
  auto write_pos = [&](int tok, float pt, float ph, float pw) {
    float* row = cs.data() + std::size_t(tok) * half * 2u;
    for (int k = 0; k < half; ++k) {
      float p_axis = pt;
      if (k < h_end && (k % 3) == 1) p_axis = ph;
      else if (k < w_end && (k % 3) == 2) p_axis = pw;
      const double ang = double(p_axis) * inv_freq[std::size_t(k)];
      row[k * 2] = static_cast<float>(std::cos(ang));
      row[k * 2 + 1] = static_cast<float>(std::sin(ang));
    }
  };
  for (int tok = 0; tok < l_text; ++tok) write_pos(tok, float(tok), float(tok), float(tok));
  for (int idx = 0; idx < l_img; ++idx) {
    const int r = idx / grid_w, c = idx - r * grid_w;
    write_pos(l_text + idx, float(k_image_pos_offset), float(k_image_pos_offset + r), float(k_image_pos_offset + c));
  }
  int cursor = l_text + l_img;
  int ref_t = 1;
  for (const auto& rf : refs) {
    const int n = rf.grid_h * rf.grid_w;
    for (int idx = 0; idx < n; ++idx) {
      const int r = idx / rf.grid_w, c = idx - r * rf.grid_w;
      write_pos(cursor + idx, float(k_image_pos_offset + ref_t), float(k_image_pos_offset + r),
                float(k_image_pos_offset + c));
    }
    cursor += n;
    ++ref_t;
  }
  return cs;
}

vk_nn::Linear load_lin(vk::Context& ctx, const Safetensors& st, const std::string& stem, vk_nn::WeightFormat fmt,
                       const vk_lora::Stack* lora = nullptr) {
  const std::string wk = stem + ".weight";
  const std::string bk = stem + ".bias";
  if (fmt == vk_nn::WeightFormat::int8 && st.at(wk).dtype == Dtype::i8) {
    return vk_nn::Linear::load_int8(ctx, st, wk, stem + ".weight_scale", bk, lora);
  }
  return vk_nn::Linear::load_bf16(ctx, st, wk, bk, lora);
}

}

bool Config::matches(const Safetensors& st) noexcept { return detect_prefix(st) != "\x01"; }

Config Config::probe(const Safetensors& st) {
  const std::string pfx = detect_prefix(st);
  if (pfx == "\x01") throw std::runtime_error(st.path().string() + ": not an Ideogram4 checkpoint");
  Config c;
  c.prefix = pfx;
  const auto& in_p = st.at(pfx + "input_proj.weight");
  const auto& llm_p = st.at(pfx + "llm_cond_proj.weight");
  const auto& adaln_p = st.at(pfx + "adaln_proj.weight");
  const auto& w13 = st.at(pfx + "layers.0.feed_forward.w13.weight");

  c.emb_dim = static_cast<int>(in_p.shape[0]);
  c.in_channels = static_cast<int>(in_p.shape[1]);
  c.llm_features_dim = static_cast<int>(llm_p.shape[1]);
  c.adaln_dim = static_cast<int>(adaln_p.shape[0]);
  c.intermediate_size = static_cast<int>(w13.shape[0]) / 2;

  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) {
    c.head_dim = std::stoi(it->second);
  } else if (st.has(pfx + "layers.0.attention.q_norm.weight")) {
    c.head_dim = static_cast<int>(st.at(pfx + "layers.0.attention.q_norm.weight").shape[0]);
  } else {
    c.head_dim = (c.emb_dim % 256 == 0) ? 256 : std::min(128, c.emb_dim);
  }
  c.num_heads = c.emb_dim / c.head_dim;

  while (st.has(pfx + "layers." + std::to_string(c.num_layers) + ".attention.qkv.weight")) ++c.num_layers;
  if (c.num_layers <= 0) throw std::runtime_error("ideogram4_vk: no layers found");
  c.format = (st.at(pfx + "layers.0.attention.qkv.weight").dtype == Dtype::i8) ? vk_nn::WeightFormat::int8
                                                                                : vk_nn::WeightFormat::bf16;
  return c;
}

Dit Dit::load(vk::Context& ctx, const std::filesystem::path& path, const vk_lora::Stack* lora) {
  Safetensors st(path);
  return load(ctx, st, lora);
}

Dit Dit::load(vk::Context& ctx, const Safetensors& st, const vk_lora::Stack* lora) {
  Dit m;
  m.cfg_ = Config::probe(st);
  const std::string& pfx = m.cfg_.prefix;

  m.embed_image_ind_ = vk_nn::upload_bf16(ctx, st, pfx + "embed_image_indicator.weight");
  m.ref_latent_ind_ = vk_nn::maybe_upload_bf16(ctx, st, pfx + "reference_latent_indicator.weight");
  m.llm_cond_norm_ = vk_nn::upload_bf16(ctx, st, pfx + "llm_cond_norm.weight");
  m.input_proj_ = load_lin(ctx, st, pfx + "input_proj", vk_nn::WeightFormat::bf16, lora);
  m.llm_cond_proj_ = load_lin(ctx, st, pfx + "llm_cond_proj", vk_nn::WeightFormat::bf16, lora);
  m.t_mlp_in_ = load_lin(ctx, st, pfx + "t_embedding.mlp_in", vk_nn::WeightFormat::bf16, lora);
  m.t_mlp_out_ = load_lin(ctx, st, pfx + "t_embedding.mlp_out", vk_nn::WeightFormat::bf16, lora);
  m.adaln_proj_ = load_lin(ctx, st, pfx + "adaln_proj", vk_nn::WeightFormat::bf16, lora);
  m.final_adaln_ = load_lin(ctx, st, pfx + "final_layer.adaln_modulation", vk_nn::WeightFormat::bf16, lora);
  m.final_linear_ = load_lin(ctx, st, pfx + "final_layer.linear", vk_nn::WeightFormat::bf16, lora);
  m.final_norm_w_ = vk_nn::maybe_upload_bf16(ctx, st, pfx + "final_layer.norm.weight");

  m.blocks_.reserve(std::size_t(m.cfg_.num_layers));
  for (int i = 0; i < m.cfg_.num_layers; ++i) {
    const std::string lp = pfx + "layers." + std::to_string(i) + ".";
    Block blk;
    blk.norm1_w = vk_nn::upload_bf16(ctx, st, lp + "norm1.weight");
    blk.norm2_w = vk_nn::upload_bf16(ctx, st, lp + "norm2.weight");
    blk.q_norm_w = vk_nn::maybe_upload_bf16(ctx, st, lp + "attention.q_norm.weight");
    blk.k_norm_w = vk_nn::maybe_upload_bf16(ctx, st, lp + "attention.k_norm.weight");
    blk.adaln_modulation = load_lin(ctx, st, lp + "adaln_modulation", vk_nn::WeightFormat::bf16, lora);
    blk.qkv = load_lin(ctx, st, lp + "attention.qkv", m.cfg_.format, lora);
    blk.o = load_lin(ctx, st, lp + "attention.o", m.cfg_.format, lora);
    blk.w13 = load_lin(ctx, st, lp + "feed_forward.w13", m.cfg_.format, lora);
    blk.w2 = load_lin(ctx, st, lp + "feed_forward.w2", m.cfg_.format, lora);
    m.blocks_.push_back(std::move(blk));
  }
  return m;
}

std::vector<float> Dit::forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& z_tokens,
                                       const std::vector<float>& llm_cond, int grid_h, int grid_w,
                                       float timestep, const vk_ops::SparkParams* spark,
                                       std::span<const RefImageTokens> refs) const {
  const int l_img = grid_h * grid_w;
  int l_ref = 0;
  for (const auto& rf : refs) {
    if (rf.grid_h <= 0 || rf.grid_w <= 0 ||
        rf.tokens.size() != std::size_t(rf.grid_h) * rf.grid_w * cfg_.in_channels) {
      throw std::invalid_argument("ideogram4_vk: ref image token shape mismatch");
    }
    l_ref += rf.grid_h * rf.grid_w;
  }
  const int l_img_all = l_img + l_ref;
  const int l_text = int(llm_cond.size()) / cfg_.llm_features_dim;
  const int l_total = l_text + l_img_all;
  const int d = cfg_.emb_dim;
  const int inter = cfg_.intermediate_size;
  if (z_tokens.size() != std::size_t(l_img) * cfg_.in_channels || l_text <= 0 ||
      llm_cond.size() != std::size_t(l_text) * cfg_.llm_features_dim) {
    throw std::invalid_argument("ideogram4_vk: input token shape mismatch");
  }

  std::vector<float> z_all = z_tokens;
  if (l_ref > 0) {
    z_all.reserve(std::size_t(l_img_all) * cfg_.in_channels);
    for (const auto& rf : refs) z_all.insert(z_all.end(), rf.tokens.begin(), rf.tokens.end());
  }
  const auto d_z = vk_nn::upload_bf16_vec(ctx, z_all);
  const auto d_llm = vk_nn::upload_bf16_vec(ctx, llm_cond);
  const auto d_tsin = vk_nn::upload_bf16_vec(ctx, build_sinusoidal_t(timestep, d));
  const auto d_rope = vk_nn::upload_f32_vec(ctx, build_mrope_cs(l_text, grid_h, grid_w, cfg_.head_dim, refs));

  const std::size_t al = ctx.info().min_storage_buffer_align;
  std::size_t lora_ws = std::max({input_proj_.lora_scratch_bytes(l_img_all, al),
                                  llm_cond_proj_.lora_scratch_bytes(l_text, al),
                                  t_mlp_in_.lora_scratch_bytes(1, al),
                                  t_mlp_out_.lora_scratch_bytes(1, al),
                                  adaln_proj_.lora_scratch_bytes(1, al),
                                  final_adaln_.lora_scratch_bytes(1, al),
                                  final_linear_.lora_scratch_bytes(l_img, al)});
  for (const auto& blk : blocks_) {
    lora_ws = std::max({lora_ws, blk.adaln_modulation.lora_scratch_bytes(1, al),
                        blk.qkv.lora_scratch_bytes(l_total, al), blk.o.lora_scratch_bytes(l_total, al),
                        blk.w13.lora_scratch_bytes(l_total, al), blk.w2.lora_scratch_bytes(l_total, al)});
  }
  const std::size_t h_b = round_up(std::size_t(l_total) * d * 2u, al);
  const std::size_t qkv_b = round_up(std::size_t(l_total) * 3 * d * 2u, al);
  const std::size_t mlp_b = round_up(std::size_t(l_total) * 2 * inter * 2u, al);
  const std::size_t scratch_b = h_b * 9u + qkv_b + mlp_b + lora_ws + round_up(std::size_t(4) * d * 2u, al) +
                                round_up(std::size_t(l_text) * cfg_.llm_features_dim * 2u, al) +
                                round_up(std::size_t(cfg_.adaln_dim) * 2u, al) +
                                round_up(std::size_t(l_img_all) * cfg_.in_channels * 2u, al) + al * 32u;
  vk::Arena arena(ctx, scratch_b, vk::MemoryUsage::device_local);

  const vk::BufferBinding h = arena.alloc(std::size_t(l_total) * d * 2u);
  const vk::BufferBinding adaln_slot = arena.alloc(std::size_t(cfg_.adaln_dim) * 2u);
  const vk::BufferBinding final_silu = arena.alloc(std::size_t(cfg_.adaln_dim) * 2u);
  const vk::BufferBinding h_text{h.buffer, h.offset, std::size_t(l_text) * d * 2u};
  const vk::BufferBinding h_img_off{h.buffer, h.offset + std::size_t(l_text) * d * 2u, std::size_t(l_img) * d * 2u};
  const vk::BufferBinding h_img_all_off{h.buffer, h.offset + std::size_t(l_text) * d * 2u,
                                        std::size_t(l_img_all) * d * 2u};

  {
    vk::Batch batch(ctx);
    auto sc = arena.scope();
    const vk::BufferBinding ln_out = arena.alloc(std::size_t(l_text) * cfg_.llm_features_dim * 2u);
    const vk::BufferBinding img_tmp = arena.alloc(std::size_t(l_img_all) * d * 2u);
    const auto lnw = vk_ops::whole(llm_cond_norm_);
    ops.record_rmsnorm_bf16(batch, vk_ops::whole(d_llm), &lnw, nullptr, nullptr, nullptr, nullptr, ln_out, l_text,
                            cfg_.llm_features_dim, 1e-6f);
    batch.barrier();
    llm_cond_proj_.record(batch, ops, ln_out, h_text, l_text, &arena);
    input_proj_.record(batch, ops, vk_ops::whole(d_z), img_tmp, l_img_all, &arena);
    batch.barrier();
    batch.copy_buffer(img_tmp, h_img_all_off, std::size_t(l_img_all) * d * 2u);
    batch.barrier();

    const vk::BufferBinding t1 = arena.alloc(std::size_t(d) * 2u);
    const vk::BufferBinding t2 = arena.alloc(std::size_t(d) * 2u);
    t_mlp_in_.record(batch, ops, vk_ops::whole(d_tsin), t1, 1, &arena);
    batch.barrier();
    ops.record_silu_bf16(batch, t1, nullptr, std::size_t(d));
    batch.barrier();
    t_mlp_out_.record(batch, ops, t1, t2, 1, &arena);
    batch.barrier();
    adaln_proj_.record(batch, ops, t2, adaln_slot, 1, &arena);
    batch.barrier();
    ops.record_silu_bf16(batch, adaln_slot, nullptr, std::size_t(cfg_.adaln_dim));
    batch.barrier();
    batch.copy_buffer(adaln_slot, final_silu, std::size_t(cfg_.adaln_dim) * 2u);
    batch.barrier();
    ops.record_silu_bf16(batch, final_silu, nullptr, std::size_t(cfg_.adaln_dim));
    batch.submit();
  }

  std::vector<BF16> img_ind_h(std::size_t(2) * d), ref_ind_h(std::size_t(2) * d, BF16(0));
  embed_image_ind_.download(ctx, img_ind_h.data(), img_ind_h.size() * 2);
  if (ref_latent_ind_.valid()) ref_latent_ind_.download(ctx, ref_ind_h.data(), ref_ind_h.size() * 2);
  std::vector<BF16> h_img_cpu(std::size_t(l_img_all) * d);
  h_img_all_off.buffer->download(ctx, h_img_cpu.data(), h_img_cpu.size() * 2, h_img_all_off.offset);
  for (int r = 0; r < l_img_all; ++r) {
    const bool is_ref = (r >= l_img);
    for (int c = 0; c < d; ++c) {
      const float v = host_dtype::bf16_to_float(h_img_cpu[std::size_t(r) * d + c]) +
                      host_dtype::bf16_to_float(img_ind_h[std::size_t(d + c)]) +
                      host_dtype::bf16_to_float(ref_ind_h[std::size_t((is_ref ? d : 0) + c)]);
      h_img_cpu[std::size_t(r) * d + c] = host_dtype::float_to_bf16(v);
    }
  }
  arena.buffer_mut().upload(ctx, h_img_cpu.data(), h_img_cpu.size() * 2, h_img_all_off.offset);

  const vk::Buffer d_zero = vk_nn::upload_f32_vec(ctx, std::vector<float>(std::size_t(d), 0.0f));
  const vk::BufferBinding zero_b = vk_ops::whole(d_zero);
  const std::size_t mod_slot_floats = vk_nn::align_up_bytes(std::size_t(d) * sizeof(float), al) / sizeof(float);

  for (int i = 0; i < cfg_.num_layers; ++i) {
    const Block& blk = blocks_[std::size_t(i)];
    auto sc = arena.scope();
    const vk::BufferBinding mod_bf16 = arena.alloc(std::size_t(4) * d * 2u);
    {
      vk::Batch mb(ctx);
      blk.adaln_modulation.record(mb, ops, adaln_slot, mod_bf16, 1, &arena);
      mb.submit();
    }
    std::vector<BF16> mh(std::size_t(4) * d);
    mod_bf16.buffer->download(ctx, mh.data(), mh.size() * 2, mod_bf16.offset);
    std::vector<float> mf(4u * mod_slot_floats, 0.0f);
    for (int sl = 0; sl < 4; ++sl) {
      for (int c = 0; c < d; ++c) mf[std::size_t(sl) * mod_slot_floats + c] = host_dtype::bf16_to_float(mh[std::size_t(sl * d + c)]);
    }
    const vk::Buffer d_mod = vk_nn::upload_f32_vec(ctx, mf);
    auto slice_f = [&](int slot) -> vk::BufferBinding {
      return {&d_mod, std::size_t(slot) * mod_slot_floats * sizeof(float), std::size_t(d) * sizeof(float)};
    };
    const auto sc1 = slice_f(0), g1 = slice_f(1), sc2 = slice_f(2), g2 = slice_f(3);

    const vk::BufferBinding u = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding qkv = arena.alloc(std::size_t(l_total) * 3 * d * 2u);
    const vk::BufferBinding qb = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding kb = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding vb = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(l_total) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(l_total) * 2 * inter * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(l_total) * inter * 2u);

    {
      vk::Batch b(ctx);
      const auto n1w = vk_ops::whole(blk.norm1_w);
      ops.record_rmsnorm_bf16(b, h, &n1w, &zero_b, &sc1, nullptr, nullptr, u, l_total, d, cfg_.rms_eps);
      b.barrier();
      blk.qkv.record(b, ops, u, qkv, l_total, &arena);
      b.submit();
    }
    std::vector<BF16> qkv_h(std::size_t(l_total) * 3 * d);
    qkv.buffer->download(ctx, qkv_h.data(), qkv_h.size() * 2, qkv.offset);
    std::vector<BF16> qh(std::size_t(l_total) * d), kh(qh.size()), vh(qh.size());
    for (int r = 0; r < l_total; ++r) {
      const BF16* src = qkv_h.data() + std::size_t(r) * 3 * d;
      std::copy_n(src + 0 * d, d, qh.data() + std::size_t(r) * d);
      std::copy_n(src + 1 * d, d, kh.data() + std::size_t(r) * d);
      std::copy_n(src + 2 * d, d, vh.data() + std::size_t(r) * d);
    }
    arena.buffer_mut().upload(ctx, qh.data(), qh.size() * 2, qb.offset);
    arena.buffer_mut().upload(ctx, kh.data(), kh.size() * 2, kb.offset);
    arena.buffer_mut().upload(ctx, vh.data(), vh.size() * 2, vb.offset);

    {
      vk::Batch b(ctx);
      if (blk.q_norm_w.valid()) {
        ops.record_rmsnorm_heads_bf16(b, qb, vk_ops::whole(blk.q_norm_w), l_total * cfg_.num_heads, cfg_.head_dim,
                                      cfg_.rms_eps);
      }
      if (blk.k_norm_w.valid()) {
        ops.record_rmsnorm_heads_bf16(b, kb, vk_ops::whole(blk.k_norm_w), l_total * cfg_.num_heads, cfg_.head_dim,
                                      cfg_.rms_eps);
      }
      b.barrier();
      ops.record_rope_3d_bf16(b, qb, vk_ops::whole(d_rope),
                              {l_total, cfg_.num_heads, cfg_.head_dim, cfg_.head_dim / 2, 0, true});
      ops.record_rope_3d_bf16(b, kb, vk_ops::whole(d_rope),
                              {l_total, cfg_.num_heads, cfg_.head_dim, cfg_.head_dim / 2, 0, true});
      b.barrier();
      const vk_ops::AttnParams ap{l_total, l_total, cfg_.num_heads, cfg_.num_heads, cfg_.head_dim, 0.0f, false};
      if (spark && spark->enabled) ops.record_attn_spark_bf16(b, qb, kb, vb, ao, ap, *spark);
      else ops.record_attn_bf16(b, qb, kb, vb, ao, ap);
      b.barrier();
      blk.o.record(b, ops, ao, po, l_total, &arena);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, g1, l_total, d, true);
      b.barrier();

      const auto n2w = vk_ops::whole(blk.norm2_w);
      ops.record_rmsnorm_bf16(b, h, &n2w, &zero_b, &sc2, nullptr, nullptr, u, l_total, d, cfg_.rms_eps);
      b.barrier();
      blk.w13.record(b, ops, u, gu, l_total, &arena);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, l_total, inter);
      b.barrier();
      blk.w2.record(b, ops, mid, po, l_total, &arena);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, g2, l_total, d, true);
      b.submit();
    }
  }

  vk::Buffer d_out(ctx, std::size_t(l_img) * cfg_.in_channels * 2u, vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding fmod_bf16 = arena.alloc(std::size_t(d) * 2u);
    {
      vk::Batch b(ctx);
      final_adaln_.record(b, ops, final_silu, fmod_bf16, 1, &arena);
      b.submit();
    }
    std::vector<BF16> fh(d);
    fmod_bf16.buffer->download(ctx, fh.data(), fh.size() * 2, fmod_bf16.offset);
    std::vector<float> fsc(d);
    for (int c = 0; c < d; ++c) fsc[std::size_t(c)] = host_dtype::bf16_to_float(fh[std::size_t(c)]);
    const vk::Buffer d_fsc = vk_nn::upload_f32_vec(ctx, fsc);
    const vk::BufferBinding fsc_b = vk_ops::whole(d_fsc);
    const vk::BufferBinding h_img_al = arena.alloc(std::size_t(l_img) * d * 2u);
    const vk::BufferBinding u_img = arena.alloc(std::size_t(l_img) * d * 2u);
    const vk::BufferBinding fnw = vk_ops::whole(final_norm_w_);

    vk::Batch b(ctx);
    b.copy_buffer(h_img_off, h_img_al, std::size_t(l_img) * d * 2u);
    b.barrier();
    ops.record_rmsnorm_bf16(b, h_img_al, final_norm_w_.valid() ? &fnw : nullptr, &zero_b, &fsc_b, nullptr, nullptr,
                            u_img, l_img, d, cfg_.rms_eps);
    b.barrier();
    final_linear_.record(b, ops, u_img, vk_ops::whole(d_out), l_img, &arena);
    b.submit();
  }

  std::vector<BF16> out_bf16(std::size_t(l_img) * cfg_.in_channels);
  d_out.download(ctx, out_bf16.data(), out_bf16.size() * 2);
  std::vector<float> out_f32(out_bf16.size());
  for (std::size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = host_dtype::bf16_to_float(out_bf16[i]);
  return out_f32;
}

}

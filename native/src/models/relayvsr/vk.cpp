#include "models/relayvsr/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::relayvsr_vk {
namespace {

constexpr int k_dit_head_dim = 128;
constexpr double k_rope_theta = 10000.0;
constexpr int k_rope_axes[3] = {44, 42, 42};

std::string detect_prefix(const Safetensors& st) noexcept {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "lq_proj_in.conv1.weight") && st.has(p + "positive_conditioning") &&
        st.has(p + "patch_embedding.weight") && st.has(p + "blocks.0.self_attn.q.weight")) {
      return p;
    }
  }
  return "\x01";
}

std::vector<float> build_sinusoidal_1d(int dim, float pos) {
  std::vector<float> out(static_cast<std::size_t>(dim));
  const int half = dim / 2;
  for (int i = 0; i < half; ++i) {
    const double omega = std::pow(10000.0, -double(i) / double(half));
    const double arg = double(pos) * omega;
    out[std::size_t(i)] = static_cast<float>(std::cos(arg));
    out[std::size_t(half + i)] = static_cast<float>(std::sin(arg));
  }
  return out;
}

std::vector<float> build_rope_3d_cs(int frames, int hp, int wp, int head_dim) {
  int ax[3] = {k_rope_axes[0], k_rope_axes[1], k_rope_axes[2]};
  if (head_dim != k_dit_head_dim) {
    const int p = head_dim / 2;
    const int pt = std::max(2, (p / 3) * 2);
    const int ph = std::max(2, ((p - pt / 2) / 2) * 2);
    ax[0] = pt;
    ax[1] = ph;
    ax[2] = head_dim - pt - ph;
  }
  auto omegas = [](int ad) {
    const int pairs = ad / 2;
    std::vector<double> om(static_cast<std::size_t>(pairs));
    for (int i = 0; i < pairs; ++i) om[std::size_t(i)] = 1.0 / std::pow(k_rope_theta, double(2 * i) / double(ad));
    return om;
  };
  const auto ot = omegas(ax[0]), oh = omegas(ax[1]), ow = omegas(ax[2]);
  const int pt = int(ot.size()), ph = int(oh.size()), pw = int(ow.size());
  const int total_pairs = pt + ph + pw;
  std::vector<float> out(std::size_t(frames) * hp * wp * total_pairs * 2u);
  for (int t = 0; t < frames; ++t) {
    for (int h = 0; h < hp; ++h) {
      for (int w = 0; w < wp; ++w) {
        float* dst = out.data() + (((std::size_t(t) * hp + h) * wp + w) * total_pairs) * 2u;
        for (int i = 0; i < pt; ++i) {
          const double a = double(t) * ot[std::size_t(i)];
          dst[i * 2] = static_cast<float>(std::cos(a));
          dst[i * 2 + 1] = static_cast<float>(std::sin(a));
        }
        dst += pt * 2;
        for (int i = 0; i < ph; ++i) {
          const double a = double(h) * oh[std::size_t(i)];
          dst[i * 2] = static_cast<float>(std::cos(a));
          dst[i * 2 + 1] = static_cast<float>(std::sin(a));
        }
        dst += ph * 2;
        for (int i = 0; i < pw; ++i) {
          const double a = double(w) * ow[std::size_t(i)];
          dst[i * 2] = static_cast<float>(std::cos(a));
          dst[i * 2 + 1] = static_cast<float>(std::sin(a));
        }
      }
    }
  }
  return out;
}

vk_nn::Linear load_linear(vk::Context& ctx, const Safetensors& st, const std::string& stem, vk_nn::WeightFormat fmt,
                          const vk_lora::Stack* lora = nullptr) {
  const std::string wk = stem + ".weight";
  const std::string bk = stem + ".bias";
  if (fmt == vk_nn::WeightFormat::int8 && st.at(wk).dtype == Dtype::i8) {
    return vk_nn::Linear::load_int8(ctx, st, wk, stem + ".weight_scale", bk, lora);
  }
  return vk_nn::Linear::load_bf16(ctx, st, wk, bk, lora);
}

vk_nn::Linear load_patch_embed(vk::Context& ctx, const Safetensors& st, const std::string& pfx, int dim, int c_in,
                               const vk_lora::Stack* lora = nullptr) {
  auto vals = read_as<BF16>(st, pfx + "patch_embedding.weight");
  const int cols = c_in * 4;
  vk_nn::Linear lin;
  lin.format = vk_nn::WeightFormat::bf16;
  lin.out_features = dim;
  lin.in_features = cols;
  if (lora && !lora->empty()) {
    lora->fold_into_bf16(pfx + "patch_embedding.weight", vals, dim, cols);
    lin.attach_lora(ctx, lora, pfx + "patch_embedding.weight", false);
  }
  lin.weight = vk::Buffer(ctx, vals.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  lin.weight.upload(ctx, vals.data(), vals.size() * sizeof(BF16));
  lin.bias = vk_nn::maybe_upload_bf16(ctx, st, pfx + "patch_embedding.bias");
  return lin;
}

}

bool Config::matches(const Safetensors& st) noexcept { return detect_prefix(st) != "\x01"; }

Config Config::probe(const Safetensors& st) {
  const std::string pfx = detect_prefix(st);
  if (pfx == "\x01") throw std::runtime_error(st.path().string() + ": not a RelayVSR checkpoint");
  Config c;
  c.prefix = pfx;
  const auto& conv1 = st.at(pfx + "lq_proj_in.conv1.weight");
  const auto& conv2 = st.at(pfx + "lq_proj_in.conv2.weight");
  const auto& patch_w = st.at(pfx + "patch_embedding.weight");
  const auto& pos_c = st.at(pfx + "positive_conditioning");
  const auto& time0 = st.at(pfx + "time_embedding.0.weight");
  const auto& ffn0 = st.at(pfx + "blocks.0.ffn.0.weight");

  c.lq_hidden1 = static_cast<int>(conv1.shape[0]);
  c.lq_hidden2 = static_cast<int>(conv2.shape[0]);
  c.dim = static_cast<int>(patch_w.shape[0]);
  c.in_channels = static_cast<int>(patch_w.shape[1]);
  c.out_channels = c.in_channels;
  c.head_dim = (c.dim % k_dit_head_dim == 0) ? k_dit_head_dim : (c.dim / std::max(1, c.dim / 64));
  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) c.head_dim = std::stoi(it->second);
  c.heads = c.dim / c.head_dim;
  c.text_len = static_cast<int>(pos_c.shape[0]);
  c.text_dim = static_cast<int>(pos_c.shape[1]);
  c.freq_dim = static_cast<int>(time0.shape[1]);
  c.ffn_dim = static_cast<int>(ffn0.shape[0]);

  while (st.has(pfx + "blocks." + std::to_string(c.depth) + ".self_attn.q.weight")) ++c.depth;
  if (c.depth <= 0) throw std::runtime_error("relayvsr_vk: no blocks found");
  c.format = (st.at(pfx + "blocks.0.self_attn.q.weight").dtype == Dtype::i8) ? vk_nn::WeightFormat::int8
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

  m.pos_cond_ = vk_nn::upload_bf16(ctx, st, pfx + "positive_conditioning");
  m.lq_linear_ = load_linear(ctx, st, pfx + "lq_proj_in.linear", vk_nn::WeightFormat::bf16, lora);
  m.patch_embed_ = load_patch_embed(ctx, st, pfx, m.cfg_.dim, m.cfg_.in_channels, lora);
  m.text_emb0_ = load_linear(ctx, st, pfx + "text_embedding.0", vk_nn::WeightFormat::bf16, lora);
  m.text_emb2_ = load_linear(ctx, st, pfx + "text_embedding.2", vk_nn::WeightFormat::bf16, lora);
  m.time_emb0_ = load_linear(ctx, st, pfx + "time_embedding.0", vk_nn::WeightFormat::bf16, lora);
  m.time_emb2_ = load_linear(ctx, st, pfx + "time_embedding.2", vk_nn::WeightFormat::bf16, lora);
  m.time_proj_ = load_linear(ctx, st, pfx + "time_projection.1", vk_nn::WeightFormat::bf16, lora);
  m.head_mod_ = vk_nn::upload_bf16(ctx, st, pfx + "head.modulation");
  m.head_proj_ = load_linear(ctx, st, pfx + "head.head", vk_nn::WeightFormat::bf16, lora);

  m.blocks_.reserve(std::size_t(m.cfg_.depth));
  for (int i = 0; i < m.cfg_.depth; ++i) {
    const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
    Block b;
    b.modulation = vk_nn::upload_bf16(ctx, st, bp + "modulation");
    b.sa_norm_q = vk_nn::upload_bf16(ctx, st, bp + "self_attn.norm_q.weight");
    b.sa_norm_k = vk_nn::upload_bf16(ctx, st, bp + "self_attn.norm_k.weight");
    b.ca_norm_q = vk_nn::upload_bf16(ctx, st, bp + "cross_attn.norm_q.weight");
    b.ca_norm_k = vk_nn::upload_bf16(ctx, st, bp + "cross_attn.norm_k.weight");
    b.norm3_w = vk_nn::upload_bf16(ctx, st, bp + "norm3.weight");
    b.norm3_b = vk_nn::upload_bf16(ctx, st, bp + "norm3.bias");
    b.sa_q = load_linear(ctx, st, bp + "self_attn.q", m.cfg_.format, lora);
    b.sa_k = load_linear(ctx, st, bp + "self_attn.k", m.cfg_.format, lora);
    b.sa_v = load_linear(ctx, st, bp + "self_attn.v", m.cfg_.format, lora);
    b.sa_o = load_linear(ctx, st, bp + "self_attn.o", m.cfg_.format, lora);
    b.ca_q = load_linear(ctx, st, bp + "cross_attn.q", m.cfg_.format, lora);
    b.ca_k = load_linear(ctx, st, bp + "cross_attn.k", m.cfg_.format, lora);
    b.ca_v = load_linear(ctx, st, bp + "cross_attn.v", m.cfg_.format, lora);
    b.ca_o = load_linear(ctx, st, bp + "cross_attn.o", m.cfg_.format, lora);
    b.ffn0 = load_linear(ctx, st, bp + "ffn.0", m.cfg_.format, lora);
    b.ffn2 = load_linear(ctx, st, bp + "ffn.2", m.cfg_.format, lora);
    m.blocks_.push_back(std::move(b));
  }
  return m;
}

std::vector<float> Dit::forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& x1_cthw,
                                       const std::vector<float>& lq_tokens, int frames, int h_lat, int w_lat,
                                       float timestep, const vk_ops::SparkParams* spark) const {
  if (frames <= 0 || h_lat <= 0 || w_lat <= 0 || (h_lat % 2) != 0 || (w_lat % 2) != 0) {
    throw std::invalid_argument("relayvsr_vk: invalid latent dims (h_lat, w_lat must be even)");
  }
  const int hp = h_lat / 2, wp = w_lat / 2;
  const int rows = frames * hp * wp;
  const int d = cfg_.dim;
  const int ffn = cfg_.ffn_dim;
  const int tlen = cfg_.text_len;
  const int pdim = cfg_.in_channels * 4;
  if (x1_cthw.size() != std::size_t(cfg_.in_channels) * frames * h_lat * w_lat) {
    throw std::invalid_argument("relayvsr_vk: x1_cthw size mismatch");
  }

  const auto t_sin_h = build_sinusoidal_1d(cfg_.freq_dim, timestep);
  const auto rope_cs_h = build_rope_3d_cs(frames, hp, wp, cfg_.head_dim);
  const vk::Buffer d_tsin = vk_nn::upload_bf16_vec(ctx, t_sin_h);
  const vk::Buffer d_rope = vk_nn::upload_f32_vec(ctx, rope_cs_h);
  const vk::Buffer d_x1 = vk_nn::upload_f32_vec(ctx, x1_cthw);

  vk::Buffer d_lq;
  if (!lq_tokens.empty()) {
    if (lq_tokens.size() != std::size_t(rows) * cfg_.lq_hidden2) {
      throw std::invalid_argument("relayvsr_vk: lq_tokens size mismatch");
    }
    d_lq = vk_nn::upload_bf16_vec(ctx, lq_tokens);
  }

  const std::size_t al = ctx.info().min_storage_buffer_align;
  std::size_t lora_ws = std::max({lq_linear_.lora_scratch_bytes(rows, al), patch_embed_.lora_scratch_bytes(rows, al),
                                  text_emb0_.lora_scratch_bytes(tlen, al), text_emb2_.lora_scratch_bytes(tlen, al),
                                  time_emb0_.lora_scratch_bytes(1, al), time_emb2_.lora_scratch_bytes(1, al),
                                  time_proj_.lora_scratch_bytes(1, al), head_proj_.lora_scratch_bytes(rows, al)});
  for (const auto& blk : blocks_) {
    lora_ws = std::max({lora_ws, blk.sa_q.lora_scratch_bytes(rows, al), blk.sa_k.lora_scratch_bytes(rows, al),
                        blk.sa_v.lora_scratch_bytes(rows, al), blk.sa_o.lora_scratch_bytes(rows, al),
                        blk.ca_q.lora_scratch_bytes(rows, al), blk.ca_k.lora_scratch_bytes(tlen, al),
                        blk.ca_v.lora_scratch_bytes(tlen, al), blk.ca_o.lora_scratch_bytes(rows, al),
                        blk.ffn0.lora_scratch_bytes(rows, al), blk.ffn2.lora_scratch_bytes(rows, al)});
  }
  const std::size_t h_b = round_up(std::size_t(rows) * d * sizeof(BF16), al);
  const std::size_t ffn_b = round_up(std::size_t(rows) * ffn * sizeof(BF16), al);
  const std::size_t p_b = round_up(std::size_t(rows) * pdim * sizeof(BF16), al);
  const std::size_t tc_b = round_up(std::size_t(tlen) * d * sizeof(BF16), al);
  const std::size_t e_b = round_up(std::size_t(d) * sizeof(BF16), al);
  const std::size_t e6_b = round_up(std::size_t(6) * d * sizeof(BF16), al);
  const std::size_t mf_b = round_up(std::size_t(d) * sizeof(float), al);
  const std::size_t total_scratch =
      h_b * 7u + ffn_b + p_b * 2u + tc_b * 3u + e_b * 2u + e6_b + mf_b * 10u + lora_ws + al * 20u;
  vk::Arena arena(ctx, total_scratch, vk::MemoryUsage::device_local);

  const vk::BufferBinding hidden = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
  const vk::BufferBinding ctx_tok = arena.alloc(std::size_t(tlen) * d * sizeof(BF16));
  const vk::BufferBinding e0 = arena.alloc(std::size_t(6) * d * sizeof(BF16));
  const vk::BufferBinding e1 = arena.alloc(std::size_t(d) * sizeof(BF16));

  {
    vk::Batch batch(ctx);
    auto sc = arena.scope();
    const vk::BufferBinding th = arena.alloc(std::size_t(d) * sizeof(BF16));
    time_emb0_.record(batch, ops, vk_ops::whole(d_tsin), th, 1, &arena);
    batch.barrier();
    ops.record_silu_bf16(batch, th, nullptr, std::size_t(d));
    batch.barrier();
    time_emb2_.record(batch, ops, th, e1, 1, &arena);
    batch.barrier();
    const vk::BufferBinding e_silu = arena.alloc(std::size_t(d) * sizeof(BF16));
    batch.copy_buffer(e1, e_silu, std::size_t(d) * sizeof(BF16));
    batch.barrier();
    ops.record_silu_bf16(batch, e_silu, nullptr, std::size_t(d));
    batch.barrier();
    time_proj_.record(batch, ops, e_silu, e0, 1, &arena);

    const vk::BufferBinding t0 = arena.alloc(std::size_t(tlen) * d * sizeof(BF16));
    text_emb0_.record(batch, ops, vk_ops::whole(pos_cond_), t0, tlen, &arena);
    batch.barrier();
    ops.record_gelu_tanh_bf16(batch, t0, std::size_t(tlen) * d);
    batch.barrier();
    text_emb2_.record(batch, ops, t0, ctx_tok, tlen, &arena);

    const vk::BufferBinding patch_tok = arena.alloc(std::size_t(rows) * pdim * sizeof(BF16));
    ops.record_patchify(batch, vk_ops::whole(d_x1), patch_tok, frames, cfg_.in_channels, h_lat, w_lat, 2, true);
    batch.barrier();
    patch_embed_.record(batch, ops, patch_tok, hidden, rows, &arena);
    if (d_lq.valid()) {
      const vk::BufferBinding lq_h = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
      lq_linear_.record(batch, ops, vk_ops::whole(d_lq), lq_h, rows, &arena);
      batch.barrier();
      ops.record_add_bf16(batch, hidden, lq_h, std::size_t(rows) * d);
    }
    batch.submit();
  }

  std::vector<BF16> e0_h(std::size_t(6) * d), e1_h(static_cast<std::size_t>(d)), hmod_h(std::size_t(2) * d);
  e0.buffer->download(ctx, e0_h.data(), e0_h.size() * sizeof(BF16), e0.offset);
  e1.buffer->download(ctx, e1_h.data(), e1_h.size() * sizeof(BF16), e1.offset);
  head_mod_.download(ctx, hmod_h.data(), hmod_h.size() * sizeof(BF16));

  std::vector<float> hshift(d), hscale(d);
  for (int c = 0; c < d; ++c) {
    hshift[std::size_t(c)] = host_dtype::bf16_to_float(e1_h[std::size_t(c)]) +
                             host_dtype::bf16_to_float(hmod_h[std::size_t(c)]);
    hscale[std::size_t(c)] = host_dtype::bf16_to_float(e1_h[std::size_t(c)]) +
                             host_dtype::bf16_to_float(hmod_h[std::size_t(d + c)]);
  }
  const vk::Buffer d_hshift = vk_nn::upload_f32_vec(ctx, hshift);
  const vk::Buffer d_hscale = vk_nn::upload_f32_vec(ctx, hscale);

  const std::size_t mod_slot_floats = vk_nn::align_up_bytes(std::size_t(d) * sizeof(float), al) / sizeof(float);
  for (int i = 0; i < cfg_.depth; ++i) {
    const Block& blk = blocks_[std::size_t(i)];
    std::vector<BF16> bmod_h(std::size_t(6) * d);
    blk.modulation.download(ctx, bmod_h.data(), bmod_h.size() * sizeof(BF16));
    std::vector<float> m6(6u * mod_slot_floats, 0.0f);
    for (int sl = 0; sl < 6; ++sl) {
      for (int c = 0; c < d; ++c) {
        const std::size_t j = std::size_t(sl * d + c);
        m6[std::size_t(sl) * mod_slot_floats + c] = host_dtype::bf16_to_float(e0_h[j]) + host_dtype::bf16_to_float(bmod_h[j]);
      }
    }
    const vk::Buffer d_mod = vk_nn::upload_f32_vec(ctx, m6);
    auto slice_f = [&](int slot) -> vk::BufferBinding {
      return {&d_mod, std::size_t(slot) * mod_slot_floats * sizeof(float), std::size_t(d) * sizeof(float)};
    };
    const vk::BufferBinding sh_sa = slice_f(0), sc_sa = slice_f(1), g_sa = slice_f(2);
    const vk::BufferBinding sh_ff = slice_f(3), sc_ff = slice_f(4), g_ff = slice_f(5);

    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
    const vk::BufferBinding q = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
    const vk::BufferBinding k = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
    const vk::BufferBinding v = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
    const vk::BufferBinding ao = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
    const vk::BufferBinding po = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
    const vk::BufferBinding kc = arena.alloc(std::size_t(tlen) * d * sizeof(BF16));
    const vk::BufferBinding vc = arena.alloc(std::size_t(tlen) * d * sizeof(BF16));
    const vk::BufferBinding fm = arena.alloc(std::size_t(rows) * ffn * sizeof(BF16));

    vk::Batch batch(ctx);
    ops.record_layernorm_bf16(batch, hidden, nullptr, nullptr, &sh_sa, &sc_sa, nullptr, nullptr, u,
                              {rows, d, cfg_.norm_eps});
    batch.barrier();
    blk.sa_q.record(batch, ops, u, q, rows, &arena);
    blk.sa_k.record(batch, ops, u, k, rows, &arena);
    blk.sa_v.record(batch, ops, u, v, rows, &arena);
    batch.barrier();
    ops.record_rmsnorm_heads_bf16(batch, q, vk_ops::whole(blk.sa_norm_q), rows, d, cfg_.norm_eps);
    ops.record_rmsnorm_heads_bf16(batch, k, vk_ops::whole(blk.sa_norm_k), rows, d, cfg_.norm_eps);
    batch.barrier();
    ops.record_rope_3d_bf16(batch, q, vk_ops::whole(d_rope), {rows, cfg_.heads, cfg_.head_dim, cfg_.head_dim / 2, 0, false});
    ops.record_rope_3d_bf16(batch, k, vk_ops::whole(d_rope), {rows, cfg_.heads, cfg_.head_dim, cfg_.head_dim / 2, 0, false});
    batch.barrier();
    const vk_ops::AttnParams sa_ap{rows, rows, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false};
    if (spark && spark->enabled) ops.record_attn_spark_bf16(batch, q, k, v, ao, sa_ap, *spark);
    else ops.record_attn_bf16(batch, q, k, v, ao, sa_ap);
    batch.barrier();
    blk.sa_o.record(batch, ops, ao, po, rows, &arena);
    batch.barrier();
    ops.record_gated_add_bf16(batch, hidden, po, g_sa, rows, d, false);
    batch.barrier();

    const vk::BufferBinding n3w = vk_ops::whole(blk.norm3_w);
    const vk::BufferBinding n3b = vk_ops::whole(blk.norm3_b);
    ops.record_layernorm_bf16(batch, hidden, &n3w, &n3b, nullptr, nullptr, nullptr, nullptr, u,
                              {rows, d, cfg_.norm_eps});
    batch.barrier();
    blk.ca_q.record(batch, ops, u, q, rows, &arena);
    blk.ca_k.record(batch, ops, ctx_tok, kc, tlen, &arena);
    blk.ca_v.record(batch, ops, ctx_tok, vc, tlen, &arena);
    batch.barrier();
    ops.record_rmsnorm_heads_bf16(batch, q, vk_ops::whole(blk.ca_norm_q), rows, d, cfg_.norm_eps);
    ops.record_rmsnorm_heads_bf16(batch, kc, vk_ops::whole(blk.ca_norm_k), tlen, d, cfg_.norm_eps);
    batch.barrier();
    ops.record_attn_bf16(batch, q, kc, vc, ao, {rows, tlen, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false});
    batch.barrier();
    blk.ca_o.record(batch, ops, ao, po, rows, &arena);
    batch.barrier();
    ops.record_add_bf16(batch, hidden, po, std::size_t(rows) * d);
    batch.barrier();

    ops.record_layernorm_bf16(batch, hidden, nullptr, nullptr, &sh_ff, &sc_ff, nullptr, nullptr, u,
                              {rows, d, cfg_.norm_eps});
    batch.barrier();
    blk.ffn0.record(batch, ops, u, fm, rows, &arena);
    batch.barrier();
    ops.record_gelu_tanh_bf16(batch, fm, std::size_t(rows) * ffn);
    batch.barrier();
    blk.ffn2.record(batch, ops, fm, po, rows, &arena);
    batch.barrier();
    ops.record_gated_add_bf16(batch, hidden, po, g_ff, rows, d, false);
    batch.submit();
  }

  auto sc = arena.scope();
  const vk::BufferBinding u_head = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
  const vk::BufferBinding head_tok = arena.alloc(std::size_t(rows) * pdim * sizeof(BF16));
  vk::Buffer d_out(ctx, x1_cthw.size() * sizeof(float), vk::MemoryUsage::device_local);
  {
    vk::Batch batch(ctx);
    const vk::BufferBinding shb = vk_ops::whole(d_hshift), scb = vk_ops::whole(d_hscale);
    ops.record_layernorm_bf16(batch, hidden, nullptr, nullptr, &shb, &scb, nullptr, nullptr, u_head,
                              {rows, d, cfg_.norm_eps});
    batch.barrier();
    head_proj_.record(batch, ops, u_head, head_tok, rows, &arena);
    batch.barrier();
    ops.record_unpatchify(batch, head_tok, vk_ops::whole(d_out), frames, cfg_.out_channels, h_lat, w_lat, 2, true);
    batch.submit();
  }

  std::vector<float> out(x1_cthw.size());
  d_out.download(ctx, out.data(), out.size() * sizeof(float));
  return out;
}

}

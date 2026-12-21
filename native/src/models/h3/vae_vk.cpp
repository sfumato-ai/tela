#include "models/h3/vae_vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::h3_vae_vk {

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("decoder.proj_out.weight") && st.has("decoder.x_embedder.weight") &&
         st.has("decoder.transformer_blocks.0.attn.to_qkv.weight");
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not an H3 Image VAE checkpoint");
  Config c;
  const auto& xemb = st.at("decoder.x_embedder.weight");
  const auto& pout = st.at("decoder.proj_out.weight");
  const auto& ff1 = st.at("decoder.transformer_blocks.0.ff.w1.weight");
  c.dim = static_cast<int>(xemb.shape[0]);
  c.latent_channels = static_cast<int>(xemb.shape[1]);
  c.proj_dim = static_cast<int>(pout.shape[0]);
  c.ff_dim = static_cast<int>(ff1.shape[0]) / 2;
  c.head_dim = (c.dim % 64 == 0) ? 64 : std::min(32, c.dim);
  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) c.head_dim = std::stoi(it->second);
  c.heads = c.dim / std::max(1, c.head_dim);
  if (st.has("decoder.register_tokens")) {
    const auto& rt = st.at("decoder.register_tokens");
    c.reg_tokens = static_cast<int>(rt.shape.size() == 3 ? rt.shape[1] : rt.shape[0]);
  }
  const int pp = c.proj_dim / 3;
  const int ps = static_cast<int>(std::lround(std::sqrt(double(pp))));
  if (ps > 0 && ps * ps == pp) c.patch_size = ps;
  while (st.has("decoder.transformer_blocks." + std::to_string(c.layers) + ".norm1.weight")) ++c.layers;
  if (c.layers <= 0) throw std::runtime_error("h3_vae_vk: no decoder.transformer_blocks found");
  return c;
}

ImageDecoder ImageDecoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

ImageDecoder ImageDecoder::load(vk::Context& ctx, const Safetensors& st) {
  ImageDecoder dec;
  dec.cfg_ = Config::probe(st);
  if (st.has("latents_mean")) dec.mean_ = read_as<float>(st, "latents_mean");
  else dec.mean_.assign(static_cast<std::size_t>(dec.cfg_.latent_channels), 0.0f);
  if (st.has("latents_std")) dec.std_ = read_as<float>(st, "latents_std");
  else dec.std_.assign(static_cast<std::size_t>(dec.cfg_.latent_channels), 1.0f);

  dec.post_q_w_ = vk_nn::maybe_upload_bf16(ctx, st, "post_quant_conv.weight");
  dec.post_q_b_ = vk_nn::maybe_upload_bf16(ctx, st, "post_quant_conv.bias");
  dec.x_emb_ = vk_nn::Linear::load_bf16(ctx, st, "decoder.x_embedder.weight", "decoder.x_embedder.bias");
  dec.reg_tokens_ = vk_nn::maybe_upload_bf16(ctx, st, "decoder.register_tokens");
  dec.norm_out_w_ = vk_nn::upload_bf16(ctx, st, "decoder.norm_out.weight");
  dec.norm_out_b_ = vk_nn::upload_bf16(ctx, st, "decoder.norm_out.bias");
  dec.proj_out_ = vk_nn::Linear::load_bf16(ctx, st, "decoder.proj_out.weight", "decoder.proj_out.bias");

  dec.blocks_.reserve(static_cast<std::size_t>(dec.cfg_.layers));
  for (int i = 0; i < dec.cfg_.layers; ++i) {
    const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
    Block b;
    b.norm1_w = vk_nn::upload_bf16(ctx, st, p + "norm1.weight");
    b.scale1 = vk_nn::upload_f32(ctx, st, p + "scale1");
    b.norm2_w = vk_nn::upload_bf16(ctx, st, p + "norm2.weight");
    b.scale2 = vk_nn::upload_f32(ctx, st, p + "scale2");
    b.qkv = vk_nn::Linear::load_bf16(ctx, st, p + "attn.to_qkv.weight", p + "attn.to_qkv.bias");
    b.out = vk_nn::Linear::load_bf16(ctx, st, p + "attn.to_out.weight", p + "attn.to_out.bias");
    b.w1 = vk_nn::Linear::load_bf16(ctx, st, p + "ff.w1.weight", p + "ff.w1.bias");
    b.w2 = vk_nn::Linear::load_bf16(ctx, st, p + "ff.w2.weight", p + "ff.w2.bias");
    dec.blocks_.push_back(std::move(b));
  }
  return dec;
}

std::vector<std::uint8_t> ImageDecoder::decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops,
                                                     const std::vector<float>& lat_chw, int lat_h, int lat_w) const {
  const int c = cfg_.latent_channels;
  if (lat_h <= 0 || lat_w <= 0 || lat_chw.size() != std::size_t(c) * lat_h * lat_w) {
    throw std::invalid_argument("h3_vae_vk: latent shape mismatch");
  }
  const int hw = lat_h * lat_w;
  const int d = cfg_.dim;
  const int total_tok = hw + cfg_.reg_tokens;

  std::vector<float> z = lat_chw;
  for (int ch = 0; ch < c; ++ch) {
    const float mu = mean_[static_cast<std::size_t>(ch)];
    const float sd = std_[static_cast<std::size_t>(ch)];
    for (int i = 0; i < hw; ++i) {
      z[std::size_t(ch) * hw + i] = z[std::size_t(ch) * hw + i] * sd + mu;
    }
  }
  vk::Buffer d_z = vk_nn::upload_f32_vec(ctx, z);
  if (post_q_w_.valid()) {
    vk::Buffer d_pq(ctx, z.size() * sizeof(float), vk::MemoryUsage::device_local);
    vk::Batch b(ctx);
    const auto pb = vk_ops::whole(post_q_b_);
    ops.record_conv2d(b, vk_ops::whole(d_z), vk_ops::whole(post_q_w_), post_q_b_.valid() ? &pb : nullptr,
                      vk_ops::whole(d_pq), {1, c, lat_h, lat_w, c, 1, 1, 1, 0, false});
    b.submit();
    d_z = std::move(d_pq);
  }
  d_z.download(ctx, z.data(), z.size() * sizeof(float));

  std::vector<float> tok_in(std::size_t(hw) * c);
  for (int i = 0; i < hw; ++i) {
    for (int ch = 0; ch < c; ++ch) tok_in[std::size_t(i) * c + ch] = z[std::size_t(ch) * hw + i];
  }
  const vk::Buffer d_tin = vk_nn::upload_bf16_vec(ctx, tok_in);

  const std::size_t al = ctx.info().min_storage_buffer_align;
  const std::size_t h_b = round_up(std::size_t(total_tok) * d * 2u, al);
  const std::size_t ff_b = round_up(std::size_t(total_tok) * 2u * cfg_.ff_dim * 2u, al);
  vk::Arena arena(ctx, h_b * 10u + ff_b + round_up(std::size_t(hw) * cfg_.proj_dim * 2u, al) + al * 16u,
                  vk::MemoryUsage::device_local);

  const vk::BufferBinding h = arena.alloc(std::size_t(total_tok) * d * 2u);
  {
    vk::Batch b(ctx);
    x_emb_.record(b, ops, vk_ops::whole(d_tin), {h.buffer, h.offset, std::size_t(hw) * d * 2u}, hw);
    if (cfg_.reg_tokens > 0 && reg_tokens_.valid()) {
      b.copy_buffer(vk_ops::whole(reg_tokens_),
                    {h.buffer, h.offset + std::size_t(hw) * d * 2u, std::size_t(cfg_.reg_tokens) * d * 2u},
                    std::size_t(cfg_.reg_tokens) * d * 2u);
    }
    b.submit();
  }

  for (const auto& blk : blocks_) {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding qkv = arena.alloc(std::size_t(total_tok) * 3 * d * 2u);
    const vk::BufferBinding qb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding kb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding vb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(total_tok) * 2u * cfg_.ff_dim * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(total_tok) * cfg_.ff_dim * 2u);

    {
      vk::Batch b(ctx);
      const auto n1 = vk_ops::whole(blk.norm1_w);
      ops.record_rmsnorm_bf16(b, h, &n1, nullptr, nullptr, nullptr, nullptr, u, total_tok, d, cfg_.eps);
      b.barrier();
      blk.qkv.record(b, ops, u, qkv, total_tok);
      b.submit();
    }
    std::vector<BF16> qkv_h(std::size_t(total_tok) * 3 * d);
    qkv.buffer->download(ctx, qkv_h.data(), qkv_h.size() * 2, qkv.offset);
    std::vector<BF16> qh(std::size_t(total_tok) * d), kh(qh.size()), vh(qh.size());
    for (int r = 0; r < total_tok; ++r) {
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
      ops.record_attn_bf16(b, qb, kb, vb, ao, {total_tok, total_tok, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false});
      b.barrier();
      blk.out.record(b, ops, ao, po, total_tok);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, vk_ops::whole(blk.scale1), total_tok, d, false);
      b.barrier();
      const auto n2 = vk_ops::whole(blk.norm2_w);
      ops.record_rmsnorm_bf16(b, h, &n2, nullptr, nullptr, nullptr, nullptr, u, total_tok, d, cfg_.eps);
      b.barrier();
      blk.w1.record(b, ops, u, gu, total_tok);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, total_tok, cfg_.ff_dim);
      b.barrier();
      blk.w2.record(b, ops, mid, po, total_tok);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, vk_ops::whole(blk.scale2), total_tok, d, false);
      b.submit();
    }
  }

  vk::Buffer d_proj(ctx, std::size_t(hw) * cfg_.proj_dim * 2u, vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(hw) * d * 2u);
    const vk::BufferBinding h_img{h.buffer, h.offset, std::size_t(hw) * d * 2u};
    const auto nw = vk_ops::whole(norm_out_w_), nb = vk_ops::whole(norm_out_b_);
    vk::Batch b(ctx);
    ops.record_layernorm_bf16(b, h_img, &nw, &nb, nullptr, nullptr, nullptr, nullptr, u, {hw, d, cfg_.eps});
    b.barrier();
    proj_out_.record(b, ops, u, vk_ops::whole(d_proj), hw);
    b.submit();
  }

  std::vector<BF16> proj_h(std::size_t(hw) * cfg_.proj_dim);
  d_proj.download(ctx, proj_h.data(), proj_h.size() * 2);
  const int ps = cfg_.patch_size;
  const int out_h = lat_h * ps, out_w = lat_w * ps;
  std::vector<std::uint8_t> rgb(std::size_t(out_h) * out_w * 3u);
  for (int py = 0; py < lat_h; ++py) {
    for (int px = 0; px < lat_w; ++px) {
      const BF16* row = proj_h.data() + std::size_t(py * lat_w + px) * cfg_.proj_dim;
      for (int c_i = 0; c_i < 3; ++c_i) {
        for (int dy = 0; dy < ps; ++dy) {
          for (int dx = 0; dx < ps; ++dx) {
            const float v = host_dtype::bf16_to_float(row[(c_i * ps + dy) * ps + dx]);
            const int u8 = static_cast<int>(std::round(std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
            rgb[(std::size_t(py * ps + dy) * out_w + (px * ps + dx)) * 3u + c_i] = static_cast<std::uint8_t>(u8);
          }
        }
      }
    }
  }
  return rgb;
}

}

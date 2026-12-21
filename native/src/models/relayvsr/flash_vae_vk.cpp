#include "models/relayvsr/flash_vae_vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace tela::relayvsr_flash_vae_vk {

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("condition_encoder.projection.weight") && st.has("spatial_head.0.weight") &&
         st.has("residual_projection.weight") && st.has("backbone.blocks.0.attention.query.weight");
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not a RelayVSR FlashVAE checkpoint");
  Config c;
  const auto& cp = st.at("condition_encoder.projection.weight");
  const auto& kn = st.at("backbone.blocks.0.attention.key_norm.weight");
  const auto& ck = st.at("backbone.blocks.0.attention.condition_key.weight");
  const auto& gu = st.at("backbone.blocks.0.feed_forward.gate_up_proj.weight");
  const auto& sh = st.at("spatial_head.0.weight");
  const auto& rp = st.at("residual_projection.weight");
  c.dim = static_cast<int>(cp.shape[0]);
  c.latent_channels = static_cast<int>(cp.shape[1]);
  c.head_dim = static_cast<int>(kn.shape[0]);
  c.num_heads = c.dim / c.head_dim;
  c.kv_groups = static_cast<int>(ck.shape[0]) / c.head_dim;
  c.hidden_dim = static_cast<int>(gu.shape[0]) / 2;
  c.spatial_head_dim = static_cast<int>(sh.shape[0]);
  c.residual_channels = static_cast<int>(rp.shape[0]);
  while (st.has("backbone.blocks." + std::to_string(c.depth) + ".attention.query.weight")) ++c.depth;
  if (c.depth <= 0) throw std::runtime_error("relayvsr_flash_vae_vk: no backbone blocks found");
  return c;
}

Decoder Decoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

Decoder Decoder::load(vk::Context& ctx, const Safetensors& st) {
  Decoder d;
  d.cfg_ = Config::probe(st);
  d.cond_proj_.format = vk_nn::WeightFormat::bf16;
  d.cond_proj_.out_features = d.cfg_.dim;
  d.cond_proj_.in_features = d.cfg_.latent_channels;
  d.cond_proj_.weight = vk_nn::upload_bf16(ctx, st, "condition_encoder.projection.weight");
  d.cond_proj_.bias = vk_nn::maybe_upload_bf16(ctx, st, "condition_encoder.projection.bias");
  d.cond_norm_ = vk_nn::upload_bf16(ctx, st, "condition_encoder.norm.weight");
  d.cond_type_embed_ = vk_nn::maybe_upload_bf16(ctx, st, "condition_type_embedding");
  d.spatial_head_ = vk_nn::Linear::load_bf16(ctx, st, "spatial_head.0.weight", "spatial_head.0.bias");
  d.residual_proj_ = vk_nn::Linear::load_bf16(ctx, st, "residual_projection.weight", "residual_projection.bias");

  d.blocks_.reserve(static_cast<std::size_t>(d.cfg_.depth));
  for (int i = 0; i < d.cfg_.depth; ++i) {
    const std::string p = "backbone.blocks." + std::to_string(i) + ".";
    Block blk;
    blk.attn_norm = vk_nn::upload_bf16(ctx, st, p + "attention_norm.weight");
    blk.ffn_norm = vk_nn::upload_bf16(ctx, st, p + "feed_forward_norm.weight");
    blk.q = vk_nn::Linear::load_bf16(ctx, st, p + "attention.query.weight", p + "attention.query.bias");
    blk.k = vk_nn::Linear::load_bf16(ctx, st, p + "attention.condition_key.weight", p + "attention.condition_key.bias");
    blk.v = vk_nn::Linear::load_bf16(ctx, st, p + "attention.condition_value.weight", p + "attention.condition_value.bias");
    blk.o = vk_nn::Linear::load_bf16(ctx, st, p + "attention.output.weight", p + "attention.output.bias");
    blk.key_norm = vk_nn::upload_bf16(ctx, st, p + "attention.key_norm.weight");
    blk.value_norm = vk_nn::upload_bf16(ctx, st, p + "attention.value_norm.weight");
    blk.gate_up = vk_nn::Linear::load_bf16(ctx, st, p + "feed_forward.gate_up_proj.weight");
    blk.down = vk_nn::Linear::load_bf16(ctx, st, p + "feed_forward.down.weight");
    d.blocks_.push_back(std::move(blk));
  }
  return d;
}

std::vector<float> Decoder::decode_residual(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& cond_chw,
                                            int lat_h, int lat_w) const {
  const int rows = lat_h * lat_w;
  const int c = cfg_.latent_channels;
  const int d = cfg_.dim;
  const int kv_dim = cfg_.kv_groups * cfg_.head_dim;
  if (rows <= 0 || cond_chw.size() != std::size_t(c) * rows) {
    throw std::invalid_argument("relayvsr_flash_vae_vk: latent shape mismatch");
  }
  std::vector<float> tok_in(std::size_t(rows) * c);
  for (int i = 0; i < rows; ++i) {
    for (int ch = 0; ch < c; ++ch) tok_in[std::size_t(i) * c + ch] = cond_chw[std::size_t(ch) * rows + i];
  }
  const vk::Buffer d_in = vk_nn::upload_bf16_vec(ctx, tok_in);

  const std::size_t al = ctx.info().min_storage_buffer_align;
  const std::size_t hb = round_up(std::size_t(rows) * d * 2u, al);
  const std::size_t ffb = round_up(std::size_t(rows) * 2u * cfg_.hidden_dim * 2u, al);
  const std::size_t shb = round_up(std::size_t(rows) * cfg_.spatial_head_dim * 2u, al);
  vk::Arena arena(ctx, hb * 8u + ffb + shb + al * 16u, vk::MemoryUsage::device_local);

  const vk::BufferBinding h = arena.alloc(std::size_t(rows) * d * 2u);
  {
    auto sc = arena.scope();
    const vk::BufferBinding h0 = arena.alloc(std::size_t(rows) * d * 2u);
    const auto cn = vk_ops::whole(cond_norm_);
    vk::Batch b(ctx);
    cond_proj_.record(b, ops, vk_ops::whole(d_in), h0, rows);
    b.barrier();
    ops.record_rmsnorm_bf16(b, h0, &cn, nullptr, nullptr, nullptr, nullptr, h, rows, d, cfg_.eps);
    b.submit();
  }

  for (const auto& blk : blocks_) {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(rows) * d * 2u);
    const vk::BufferBinding q = arena.alloc(std::size_t(rows) * d * 2u);
    const vk::BufferBinding k = arena.alloc(std::size_t(rows) * kv_dim * 2u);
    const vk::BufferBinding v = arena.alloc(std::size_t(rows) * kv_dim * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(rows) * d * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(rows) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(rows) * 2u * cfg_.hidden_dim * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(rows) * cfg_.hidden_dim * 2u);
    const auto an = vk_ops::whole(blk.attn_norm);
    const auto fn = vk_ops::whole(blk.ffn_norm);
    vk::Batch b(ctx);
    ops.record_rmsnorm_bf16(b, h, &an, nullptr, nullptr, nullptr, nullptr, u, rows, d, cfg_.eps);
    b.barrier();
    blk.q.record(b, ops, u, q, rows);
    blk.k.record(b, ops, u, k, rows);
    blk.v.record(b, ops, u, v, rows);
    b.barrier();
    ops.record_rmsnorm_heads_bf16(b, k, vk_ops::whole(blk.key_norm), rows * cfg_.kv_groups, cfg_.head_dim, cfg_.eps);
    ops.record_rmsnorm_heads_bf16(b, v, vk_ops::whole(blk.value_norm), rows * cfg_.kv_groups, cfg_.head_dim, cfg_.eps);
    b.barrier();
    ops.record_attn_bf16(b, q, k, v, ao, {rows, rows, cfg_.num_heads, cfg_.kv_groups, cfg_.head_dim, 0.0f, false});
    b.barrier();
    blk.o.record(b, ops, ao, po, rows);
    b.barrier();
    ops.record_add_bf16(b, h, po, std::size_t(rows) * d);
    b.barrier();
    ops.record_rmsnorm_bf16(b, h, &fn, nullptr, nullptr, nullptr, nullptr, u, rows, d, cfg_.eps);
    b.barrier();
    blk.gate_up.record(b, ops, u, gu, rows);
    b.barrier();
    ops.record_swiglu_bf16(b, gu, mid, rows, cfg_.hidden_dim);
    b.barrier();
    blk.down.record(b, ops, mid, po, rows);
    b.barrier();
    ops.record_add_bf16(b, h, po, std::size_t(rows) * d);
    b.submit();
  }

  vk::Buffer d_out(ctx, std::size_t(rows) * cfg_.residual_channels * 2u, vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding sh = arena.alloc(std::size_t(rows) * cfg_.spatial_head_dim * 2u);
    vk::Batch b(ctx);
    spatial_head_.record(b, ops, h, sh, rows);
    b.barrier();
    ops.record_gelu_tanh_bf16(b, sh, std::size_t(rows) * cfg_.spatial_head_dim);
    b.barrier();
    residual_proj_.record(b, ops, sh, vk_ops::whole(d_out), rows);
    b.submit();
  }

  std::vector<BF16> out_h(std::size_t(rows) * cfg_.residual_channels);
  d_out.download(ctx, out_h.data(), out_h.size() * 2);
  std::vector<float> out_f(out_h.size());
  for (std::size_t i = 0; i < out_h.size(); ++i) out_f[i] = host_dtype::bf16_to_float(out_h[i]);
  return out_f;
}

}

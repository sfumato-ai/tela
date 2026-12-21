#include "models/qwen3vl/vk.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tela::qwen3vl_vk {
namespace {

std::string detect_lm_root(const Safetensors& st) {
  if (st.has("model.language_model.layers.0.input_layernorm.weight")) return "model.language_model.";
  if (st.has("model.layers.0.input_layernorm.weight")) return "model.";
  throw std::runtime_error(st.path().string() + ": unrecognized Qwen3VL text checkpoint layout");
}

int count_layers(const Safetensors& st, const std::string& root) {
  int n = 0;
  while (st.has(root + "layers." + std::to_string(n) + ".input_layernorm.weight")) ++n;
  if (n == 0) throw std::runtime_error(st.path().string() + ": no transformer layers found");
  return n;
}

vk::Buffer upload_bf16(vk::Context& ctx, const Safetensors& st, const std::string& key) {
  const auto vals = read_as<BF16>(st, key);
  vk::Buffer buf(ctx, vals.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  buf.upload(ctx, vals.data(), vals.size() * sizeof(BF16));
  return buf;
}

}

Config Config::probe(const Safetensors& st, int head_dim_hint, float rms_eps, float rope_theta) {
  Config cfg;
  cfg.lm_root = detect_lm_root(st);
  cfg.layers = count_layers(st, cfg.lm_root);
  cfg.rms_eps = rms_eps;
  cfg.rope_theta = rope_theta;

  const auto& emb = st.at(cfg.lm_root + "embed_tokens.weight");
  if (emb.shape.size() != 2) throw std::runtime_error("qwen3vl_vk: embed_tokens.weight must be 2D");
  cfg.vocab = static_cast<int>(emb.shape[0]);
  cfg.hidden = static_cast<int>(emb.shape[1]);

  const std::string l0 = cfg.lm_root + "layers.0.";
  const std::string qn_key = l0 + "self_attn.q_norm.weight";
  cfg.has_qk_norm = st.has(qn_key);
  if (cfg.has_qk_norm) {
    cfg.head_dim = static_cast<int>(st.at(qn_key).shape[0]);
  } else if (head_dim_hint > 0) {
    cfg.head_dim = head_dim_hint;
  } else {
    cfg.head_dim = 128;
  }

  const auto& q_w = st.at(l0 + "self_attn.q_proj.weight");
  const auto& k_w = st.at(l0 + "self_attn.k_proj.weight");
  const auto& gu_w = st.at(l0 + "mlp.gate_up_proj.weight");
  cfg.q_heads = static_cast<int>(q_w.shape[0]) / cfg.head_dim;
  cfg.kv_heads = static_cast<int>(k_w.shape[0]) / cfg.head_dim;
  cfg.intermediate = static_cast<int>(gu_w.shape[0]) / 2;
  cfg.has_final_norm = st.has(cfg.lm_root + "norm.weight");
  if (cfg.q_heads <= 0 || cfg.kv_heads <= 0 || cfg.intermediate <= 0) {
    throw std::runtime_error("qwen3vl_vk: invalid probed head or intermediate dimensions");
  }
  return cfg;
}

Encoder Encoder::load(vk::Context& ctx, const std::filesystem::path& path, vk_nn::WeightFormat format,
                      int int4_group_size, int head_dim_hint) {
  Safetensors st(path);
  Encoder enc;
  enc.cfg_ = Config::probe(st, head_dim_hint);
  enc.cfg_.format = format;
  enc.cfg_.int4_group_size = int4_group_size;

  enc.embed_tokens_ = upload_bf16(ctx, st, enc.cfg_.lm_root + "embed_tokens.weight");
  if (enc.cfg_.has_final_norm) {
    enc.final_norm_ = upload_bf16(ctx, st, enc.cfg_.lm_root + "norm.weight");
  }

  vk_nn::BlockConfig bcfg;
  bcfg.hidden = enc.cfg_.hidden;
  bcfg.intermediate = enc.cfg_.intermediate;
  bcfg.q_heads = enc.cfg_.q_heads;
  bcfg.kv_heads = enc.cfg_.kv_heads;
  bcfg.head_dim = enc.cfg_.head_dim;
  bcfg.rms_eps = enc.cfg_.rms_eps;
  bcfg.rope_theta = enc.cfg_.rope_theta;
  bcfg.causal = true;
  bcfg.has_qk_norm = enc.cfg_.has_qk_norm;
  bcfg.format = format;
  bcfg.int4_group_size = int4_group_size;

  enc.blocks_.reserve(std::size_t(enc.cfg_.layers));
  for (int i = 0; i < enc.cfg_.layers; ++i) {
    const std::string prefix = enc.cfg_.lm_root + "layers." + std::to_string(i) + ".";
    enc.blocks_.push_back(vk_nn::TransformerBlock::load(ctx, st, prefix, bcfg));
  }
  return enc;
}

std::vector<BF16> Encoder::encode(vk::Context& ctx, vk_ops::Kernels& ops, std::span<const std::int32_t> token_ids,
                                  vk_nn::KVCache* kv_cache) const {
  if (token_ids.empty()) return {};
  const int seq_len = static_cast<int>(token_ids.size());
  const std::size_t h_bytes = std::size_t(seq_len) * std::size_t(cfg_.hidden) * sizeof(BF16);

  vk::Buffer ids_buf(ctx, token_ids.size() * sizeof(std::int32_t), vk::MemoryUsage::device_local);
  ids_buf.upload(ctx, token_ids.data(), token_ids.size() * sizeof(std::int32_t));

  vk::Buffer hidden_buf(ctx, h_bytes, vk::MemoryUsage::device_local);

  std::size_t scratch = 0;
  for (const auto& blk : blocks_) {
    scratch = std::max(scratch, blk.scratch_bytes(seq_len, ctx.info().min_storage_buffer_align));
  }
  if (cfg_.has_final_norm) {
    scratch = std::max(scratch, h_bytes + ctx.info().min_storage_buffer_align);
  }
  vk::Arena arena(ctx, scratch, vk::MemoryUsage::device_local);

  const int base_pos = kv_cache ? kv_cache->cursor() : 0;
  {
    vk::Batch batch(ctx);
    ops.record_embed_bf16(batch, vk_ops::whole(ids_buf), vk_ops::whole(embed_tokens_), vk_ops::whole(hidden_buf),
                          seq_len, cfg_.hidden, cfg_.vocab);
    batch.barrier();

    for (int i = 0; i < static_cast<int>(blocks_.size()); ++i) {
      blocks_[std::size_t(i)].record(batch, ops, arena, vk_ops::whole(hidden_buf), seq_len, base_pos, kv_cache, i);
    }

    if (cfg_.has_final_norm && final_norm_.valid()) {
      auto scope = arena.scope();
      const vk::BufferBinding norm_tmp = arena.alloc(h_bytes);
      const vk::BufferBinding fnw = vk_ops::whole(final_norm_);
      ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &fnw, nullptr, nullptr, nullptr, nullptr, norm_tmp,
                              seq_len, cfg_.hidden, cfg_.rms_eps);
      batch.copy_buffer(norm_tmp, vk_ops::whole(hidden_buf), h_bytes);
    }
    batch.submit();
  }
  if (kv_cache) kv_cache->advance(seq_len);

  std::vector<BF16> out(std::size_t(seq_len) * std::size_t(cfg_.hidden));
  hidden_buf.download(ctx, out.data(), h_bytes);
  return out;
}

}

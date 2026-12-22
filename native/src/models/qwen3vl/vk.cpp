#include "models/qwen3vl/vk.h"

#include "core/math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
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

bool has_convrot_meta(const Safetensors& st, const std::string& stem) {
  const std::string cq = stem + ".comfy_quant";
  if (!st.has(cq)) return false;
  const TensorView& tv = st.at(cq);
  if (tv.bytes == 0 || !tv.data) return false;
  try {
    const std::string text(reinterpret_cast<const char*>(tv.data), tv.bytes);
    const auto j = nlohmann::json::parse(text);
    return j.is_object() && j.value("convrot", false);
  } catch (const std::exception&) {
    return false;
  }
}

std::vector<float> read_embed_scales(const Safetensors& st, const std::string& base, int vocab) {
  const TensorView& sv = st.at(base + ".weight_scale");
  const bool is_scalar = sv.bytes == sizeof(float) &&
                         (sv.shape.empty() || (sv.shape.size() == 1 && sv.shape[0] == 1) ||
                          (sv.shape.size() == 2 && sv.shape[0] == 1 && sv.shape[1] == 1));
  const bool is_per_row = (sv.shape.size() == 1 && sv.shape[0] == vocab) ||
                          (sv.shape.size() == 2 && sv.shape[0] == vocab && sv.shape[1] == 1);
  if (sv.dtype != Dtype::f32 || (!is_scalar && !is_per_row)) {
    throw std::runtime_error("qwen3vl_vk: " + base + ".weight_scale must be scalar or per-row F32");
  }
  if (is_scalar) {
    float s = 0.0f;
    std::memcpy(&s, sv.data, sizeof(s));
    return std::vector<float>(static_cast<std::size_t>(vocab), s);
  }
  std::vector<float> out(static_cast<std::size_t>(vocab));
  std::memcpy(out.data(), sv.data, out.size() * sizeof(float));
  return out;
}

std::vector<BF16> gather_embed_rows_i8(const Safetensors& st, const std::string& key,
                                       const std::vector<float>& scales, int vocab, int hidden,
                                       std::span<const std::int32_t> token_ids) {
  const TensorView& emb = st.at(key);
  const auto* base = reinterpret_cast<const std::int8_t*>(emb.data);
  std::vector<BF16> out(token_ids.size() * static_cast<std::size_t>(hidden));
  for (std::size_t r = 0; r < token_ids.size(); ++r) {
    const std::int32_t tid = token_ids[r];
    if (tid < 0 || tid >= vocab) {
      throw std::out_of_range("qwen3vl_vk: token id " + std::to_string(tid) + " out of embed_tokens range");
    }
    const std::int8_t* src = base + static_cast<std::size_t>(tid) * static_cast<std::size_t>(hidden);
    const float sc = scales[static_cast<std::size_t>(tid)];
    BF16* dst = out.data() + r * static_cast<std::size_t>(hidden);
    for (int c = 0; c < hidden; ++c) {
      dst[c] = host_dtype::float_to_bf16(static_cast<float>(src[c]) * sc);
    }
  }
  return out;
}

struct StreamedW4Block {
  vk::Buffer norm1_w{}, norm2_w{};
  vk::Buffer q_norm_w{}, k_norm_w{};
  vk_nn::LinearW4A4 qkv_proj{}, o_proj{}, gate_up_proj{}, down_proj{};
};

StreamedW4Block load_w4_block(vk::Context& ctx, const Safetensors& st, const std::string& prefix,
                              const Config& cfg) {
  StreamedW4Block blk;
  blk.norm1_w = upload_bf16(ctx, st, prefix + "input_layernorm.weight");
  blk.norm2_w = upload_bf16(ctx, st, prefix + "post_attention_layernorm.weight");
  if (cfg.has_qk_norm) {
    blk.q_norm_w = upload_bf16(ctx, st, prefix + "self_attn.q_norm.weight");
    blk.k_norm_w = upload_bf16(ctx, st, prefix + "self_attn.k_norm.weight");
  }
  blk.qkv_proj = vk_nn::LinearW4A4::load(ctx, st, prefix + "self_attn.qkv_proj", cfg.w4a4_group_size);
  blk.o_proj = vk_nn::LinearW4A4::load(ctx, st, prefix + "self_attn.o_proj", cfg.w4a4_group_size);
  blk.gate_up_proj = vk_nn::LinearW4A4::load(ctx, st, prefix + "mlp.gate_up_proj", cfg.w4a4_group_size);
  blk.down_proj = vk_nn::LinearW4A4::load(ctx, st, prefix + "mlp.down_proj", cfg.w4a4_group_size);
  return blk;
}

struct StreamedFusedBlock {
  vk::Buffer norm1_w{}, norm2_w{};
  vk::Buffer q_norm_w{}, k_norm_w{};
  vk_nn::Linear qkv_proj{}, o_proj{}, gate_up_proj{}, down_proj{};
  bool qkv_convrot = false;
  bool o_convrot = false;
  bool gu_convrot = false;
  bool down_convrot = false;
};

StreamedFusedBlock load_fused_block(vk::Context& ctx, const Safetensors& st, const std::string& prefix,
                                    const Config& cfg) {
  StreamedFusedBlock blk;
  blk.norm1_w = upload_bf16(ctx, st, prefix + "input_layernorm.weight");
  blk.norm2_w = upload_bf16(ctx, st, prefix + "post_attention_layernorm.weight");
  if (cfg.has_qk_norm) {
    blk.q_norm_w = upload_bf16(ctx, st, prefix + "self_attn.q_norm.weight");
    blk.k_norm_w = upload_bf16(ctx, st, prefix + "self_attn.k_norm.weight");
  }
  auto load_lin = [&](const std::string& stem, bool& convrot_flag) {
    convrot_flag = has_convrot_meta(st, stem);
    const TensorView& tv = st.at(stem + ".weight");
    if (tv.dtype == Dtype::i8) {
      return vk_nn::Linear::load_int8(ctx, st, stem + ".weight", stem + ".weight_scale");
    }
    return vk_nn::Linear::load_bf16(ctx, st, stem + ".weight", stem + ".bias");
  };
  blk.qkv_proj = load_lin(prefix + "self_attn.qkv_proj", blk.qkv_convrot);
  blk.o_proj = load_lin(prefix + "self_attn.o_proj", blk.o_convrot);
  blk.gate_up_proj = load_lin(prefix + "mlp.gate_up_proj", blk.gu_convrot);
  blk.down_proj = load_lin(prefix + "mlp.down_proj", blk.down_convrot);
  return blk;
}

void split_packed_qkv(vk::Batch& batch, vk::BufferBinding qkv, vk::BufferBinding q, vk::BufferBinding k,
                      vk::BufferBinding v, int seq_len, int q_dim, int kv_dim) {
  const std::size_t q_row = std::size_t(q_dim) * sizeof(BF16);
  const std::size_t kv_row = std::size_t(kv_dim) * sizeof(BF16);
  const std::size_t qkv_row = q_row + 2u * kv_row;
  for (int r = 0; r < seq_len; ++r) {
    const std::size_t src_base = qkv.offset + std::size_t(r) * qkv_row;
    batch.copy_buffer({qkv.buffer, src_base, q_row}, {q.buffer, q.offset + std::size_t(r) * q_row, q_row}, q_row);
    batch.copy_buffer({qkv.buffer, src_base + q_row, kv_row}, {k.buffer, k.offset + std::size_t(r) * kv_row, kv_row},
                      kv_row);
    batch.copy_buffer({qkv.buffer, src_base + q_row + kv_row, kv_row},
                      {v.buffer, v.offset + std::size_t(r) * kv_row, kv_row}, kv_row);
  }
}

void run_streamed_w4_layer(vk::Context& ctx, vk_ops::Kernels& ops, const Config& cfg, const StreamedW4Block& blk,
                           vk::Buffer& hidden_buf, int seq_len, int base_pos, vk_nn::KVCache* kv_cache, int layer_idx) {
  const std::size_t al = ctx.info().min_storage_buffer_align;
  const int q_dim = cfg.q_heads * cfg.head_dim;
  const int kv_dim = cfg.kv_heads * cfg.head_dim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t h_bytes = std::size_t(seq_len) * std::size_t(cfg.hidden) * sizeof(BF16);
  const std::size_t qkv_bytes = std::size_t(seq_len) * std::size_t(qkv_dim) * sizeof(BF16);
  const std::size_t q_bytes = std::size_t(seq_len) * std::size_t(q_dim) * sizeof(BF16);
  const std::size_t kv_bytes = std::size_t(seq_len) * std::size_t(kv_dim) * sizeof(BF16);
  const std::size_t gu_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * 2u * sizeof(BF16);
  const std::size_t mid_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * sizeof(BF16);
  const std::size_t w4_ws = std::max({blk.qkv_proj.scratch_bytes(seq_len, al), blk.o_proj.scratch_bytes(seq_len, al),
                                      blk.gate_up_proj.scratch_bytes(seq_len, al),
                                      blk.down_proj.scratch_bytes(seq_len, al)});
  const std::size_t attn_mem = round_up(h_bytes, al) + round_up(qkv_bytes, al) + 2u * round_up(q_bytes, al) +
                               2u * round_up(kv_bytes, al) + w4_ws;
  const std::size_t mlp_mem = 2u * round_up(h_bytes, al) + round_up(gu_bytes, al) + round_up(mid_bytes, al) + w4_ws;
  vk::Arena arena(ctx, std::max(attn_mem, mlp_mem) + al * 8u, vk::MemoryUsage::device_local);

  const int eff_pos = kv_cache ? kv_cache->cursor() : base_pos;
  vk::Batch batch(ctx);
  {
    auto sc = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding qkv = arena.alloc(qkv_bytes);
    const vk::BufferBinding q = arena.alloc(q_bytes);
    const vk::BufferBinding k = arena.alloc(kv_bytes);
    const vk::BufferBinding v = arena.alloc(kv_bytes);
    const vk::BufferBinding attn_out = arena.alloc(q_bytes);
    const vk::BufferBinding n1w = vk_ops::whole(blk.norm1_w);

    ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &n1w, nullptr, nullptr, nullptr, nullptr, norm_out,
                            seq_len, cfg.hidden, cfg.rms_eps);
    batch.barrier();
    blk.qkv_proj.record(batch, ops, arena, norm_out, qkv, seq_len);
    batch.barrier();
    split_packed_qkv(batch, qkv, q, k, v, seq_len, q_dim, kv_dim);

    if (cfg.has_qk_norm && blk.q_norm_w.valid() && blk.k_norm_w.valid()) {
      ops.record_rmsnorm_heads_bf16(batch, q, vk_ops::whole(blk.q_norm_w), seq_len * cfg.q_heads, cfg.head_dim,
                                    cfg.rms_eps);
      ops.record_rmsnorm_heads_bf16(batch, k, vk_ops::whole(blk.k_norm_w), seq_len * cfg.kv_heads, cfg.head_dim,
                                    cfg.rms_eps);
      batch.barrier();
    }

    vk_ops::RopeParams rp;
    rp.theta = cfg.rope_theta;
    rp.head_dim = cfg.head_dim;
    rp.rotary_dim = cfg.head_dim;
    rp.pos_offset = eff_pos;
    ops.record_rope_neox_bf16(batch, q, &k, seq_len, cfg.q_heads, cfg.kv_heads, rp);
    batch.barrier();

    vk::BufferBinding k_attn = k;
    vk::BufferBinding v_attn = v;
    int kv_len = seq_len;
    if (kv_cache) {
      const std::size_t dst_off = std::size_t(eff_pos) * kv_cache->row_bytes();
      const std::size_t total_kv_bytes = std::size_t(eff_pos + seq_len) * kv_cache->row_bytes();
      batch.copy_buffer(k, {&kv_cache->k_buffer(layer_idx), dst_off, kv_bytes}, kv_bytes);
      batch.copy_buffer(v, {&kv_cache->v_buffer(layer_idx), dst_off, kv_bytes}, kv_bytes);
      k_attn = {&kv_cache->k_buffer(layer_idx), 0, total_kv_bytes};
      v_attn = {&kv_cache->v_buffer(layer_idx), 0, total_kv_bytes};
      kv_len = eff_pos + seq_len;
    }

    ops.record_attn_bf16(batch, q, k_attn, v_attn, attn_out,
                         {seq_len, kv_len, cfg.q_heads, cfg.kv_heads, cfg.head_dim, 0.0f, true});
    batch.barrier();
    blk.o_proj.record(batch, ops, arena, attn_out, norm_out, seq_len);
    batch.barrier();
    ops.record_add_bf16(batch, vk_ops::whole(hidden_buf), norm_out,
                        std::size_t(seq_len) * std::size_t(cfg.hidden));
    batch.barrier();
  }
  {
    auto sc = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding gate_up = arena.alloc(gu_bytes);
    const vk::BufferBinding mid = arena.alloc(mid_bytes);
    const vk::BufferBinding mlp_out = arena.alloc(h_bytes);
    const vk::BufferBinding n2w = vk_ops::whole(blk.norm2_w);

    ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &n2w, nullptr, nullptr, nullptr, nullptr, norm_out,
                            seq_len, cfg.hidden, cfg.rms_eps);
    batch.barrier();
    blk.gate_up_proj.record(batch, ops, arena, norm_out, gate_up, seq_len);
    batch.barrier();
    ops.record_swiglu_bf16(batch, gate_up, mid, seq_len, cfg.intermediate);
    batch.barrier();
    blk.down_proj.record(batch, ops, arena, mid, mlp_out, seq_len);
    batch.barrier();
    ops.record_add_bf16(batch, vk_ops::whole(hidden_buf), mlp_out,
                        std::size_t(seq_len) * std::size_t(cfg.hidden));
  }
  batch.submit();
}

void run_streamed_fused_layer(vk::Context& ctx, vk_ops::Kernels& ops, const Config& cfg, const StreamedFusedBlock& blk,
                              vk::Buffer& hidden_buf, int seq_len, int base_pos, vk_nn::KVCache* kv_cache,
                              int layer_idx) {
  const std::size_t al = ctx.info().min_storage_buffer_align;
  const int q_dim = cfg.q_heads * cfg.head_dim;
  const int kv_dim = cfg.kv_heads * cfg.head_dim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t h_bytes = std::size_t(seq_len) * std::size_t(cfg.hidden) * sizeof(BF16);
  const std::size_t qkv_bytes = std::size_t(seq_len) * std::size_t(qkv_dim) * sizeof(BF16);
  const std::size_t q_bytes = std::size_t(seq_len) * std::size_t(q_dim) * sizeof(BF16);
  const std::size_t kv_bytes = std::size_t(seq_len) * std::size_t(kv_dim) * sizeof(BF16);
  const std::size_t gu_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * 2u * sizeof(BF16);
  const std::size_t mid_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * sizeof(BF16);
  const std::size_t rot_bytes = std::max({h_bytes, q_bytes, mid_bytes});
  const std::size_t attn_mem = round_up(h_bytes, al) + round_up(rot_bytes, al) + round_up(qkv_bytes, al) +
                               2u * round_up(q_bytes, al) + 2u * round_up(kv_bytes, al);
  const std::size_t mlp_mem = 2u * round_up(h_bytes, al) + round_up(rot_bytes, al) + round_up(gu_bytes, al) +
                              round_up(mid_bytes, al);
  vk::Arena arena(ctx, std::max(attn_mem, mlp_mem) + al * 8u, vk::MemoryUsage::device_local);

  const int eff_pos = kv_cache ? kv_cache->cursor() : base_pos;
  vk::Batch batch(ctx);
  {
    auto sc = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding rot_buf = arena.alloc(rot_bytes);
    const vk::BufferBinding qkv = arena.alloc(qkv_bytes);
    const vk::BufferBinding q = arena.alloc(q_bytes);
    const vk::BufferBinding k = arena.alloc(kv_bytes);
    const vk::BufferBinding v = arena.alloc(kv_bytes);
    const vk::BufferBinding attn_out = arena.alloc(q_bytes);
    const vk::BufferBinding n1w = vk_ops::whole(blk.norm1_w);

    ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &n1w, nullptr, nullptr, nullptr, nullptr, norm_out,
                            seq_len, cfg.hidden, cfg.rms_eps);
    batch.barrier();
    vk::BufferBinding qkv_in = norm_out;
    if (blk.qkv_convrot && (cfg.hidden % 256) == 0) {
      ops.record_convrot256_bf16(batch, norm_out, {rot_buf.buffer, rot_buf.offset, h_bytes}, seq_len, cfg.hidden);
      batch.barrier();
      qkv_in = {rot_buf.buffer, rot_buf.offset, h_bytes};
    }
    blk.qkv_proj.record(batch, ops, qkv_in, qkv, seq_len);
    batch.barrier();
    split_packed_qkv(batch, qkv, q, k, v, seq_len, q_dim, kv_dim);

    if (cfg.has_qk_norm && blk.q_norm_w.valid() && blk.k_norm_w.valid()) {
      ops.record_rmsnorm_heads_bf16(batch, q, vk_ops::whole(blk.q_norm_w), seq_len * cfg.q_heads, cfg.head_dim,
                                    cfg.rms_eps);
      ops.record_rmsnorm_heads_bf16(batch, k, vk_ops::whole(blk.k_norm_w), seq_len * cfg.kv_heads, cfg.head_dim,
                                    cfg.rms_eps);
      batch.barrier();
    }

    vk_ops::RopeParams rp;
    rp.theta = cfg.rope_theta;
    rp.head_dim = cfg.head_dim;
    rp.rotary_dim = cfg.head_dim;
    rp.pos_offset = eff_pos;
    ops.record_rope_neox_bf16(batch, q, &k, seq_len, cfg.q_heads, cfg.kv_heads, rp);
    batch.barrier();

    vk::BufferBinding k_attn = k;
    vk::BufferBinding v_attn = v;
    int kv_len = seq_len;
    if (kv_cache) {
      const std::size_t dst_off = std::size_t(eff_pos) * kv_cache->row_bytes();
      const std::size_t total_kv_bytes = std::size_t(eff_pos + seq_len) * kv_cache->row_bytes();
      batch.copy_buffer(k, {&kv_cache->k_buffer(layer_idx), dst_off, kv_bytes}, kv_bytes);
      batch.copy_buffer(v, {&kv_cache->v_buffer(layer_idx), dst_off, kv_bytes}, kv_bytes);
      k_attn = {&kv_cache->k_buffer(layer_idx), 0, total_kv_bytes};
      v_attn = {&kv_cache->v_buffer(layer_idx), 0, total_kv_bytes};
      kv_len = eff_pos + seq_len;
    }

    ops.record_attn_bf16(batch, q, k_attn, v_attn, attn_out,
                         {seq_len, kv_len, cfg.q_heads, cfg.kv_heads, cfg.head_dim, 0.0f, true});
    batch.barrier();
    vk::BufferBinding o_in = attn_out;
    if (blk.o_convrot && (q_dim % 256) == 0) {
      ops.record_convrot256_bf16(batch, attn_out, {rot_buf.buffer, rot_buf.offset, q_bytes}, seq_len, q_dim);
      batch.barrier();
      o_in = {rot_buf.buffer, rot_buf.offset, q_bytes};
    }
    blk.o_proj.record(batch, ops, o_in, norm_out, seq_len);
    batch.barrier();
    ops.record_add_bf16(batch, vk_ops::whole(hidden_buf), norm_out,
                        std::size_t(seq_len) * std::size_t(cfg.hidden));
    batch.barrier();
  }
  {
    auto sc = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding rot_buf = arena.alloc(rot_bytes);
    const vk::BufferBinding gate_up = arena.alloc(gu_bytes);
    const vk::BufferBinding mid = arena.alloc(mid_bytes);
    const vk::BufferBinding mlp_out = arena.alloc(h_bytes);
    const vk::BufferBinding n2w = vk_ops::whole(blk.norm2_w);

    ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &n2w, nullptr, nullptr, nullptr, nullptr, norm_out,
                            seq_len, cfg.hidden, cfg.rms_eps);
    batch.barrier();
    vk::BufferBinding gu_in = norm_out;
    if (blk.gu_convrot && (cfg.hidden % 256) == 0) {
      ops.record_convrot256_bf16(batch, norm_out, {rot_buf.buffer, rot_buf.offset, h_bytes}, seq_len, cfg.hidden);
      batch.barrier();
      gu_in = {rot_buf.buffer, rot_buf.offset, h_bytes};
    }
    blk.gate_up_proj.record(batch, ops, gu_in, gate_up, seq_len);
    batch.barrier();
    ops.record_swiglu_bf16(batch, gate_up, mid, seq_len, cfg.intermediate);
    batch.barrier();
    vk::BufferBinding dn_in = mid;
    if (blk.down_convrot && (cfg.intermediate % 256) == 0) {
      ops.record_convrot256_bf16(batch, mid, {rot_buf.buffer, rot_buf.offset, mid_bytes}, seq_len, cfg.intermediate);
      batch.barrier();
      dn_in = {rot_buf.buffer, rot_buf.offset, mid_bytes};
    }
    blk.down_proj.record(batch, ops, dn_in, mlp_out, seq_len);
    batch.barrier();
    ops.record_add_bf16(batch, vk_ops::whole(hidden_buf), mlp_out,
                        std::size_t(seq_len) * std::size_t(cfg.hidden));
  }
  batch.submit();
}

}

Config Config::probe(const Safetensors& st, int head_dim_hint, float rms_eps, float rope_theta) {
  Config cfg;
  cfg.lm_root = detect_lm_root(st);
  cfg.layers = count_layers(st, cfg.lm_root);
  cfg.rms_eps = rms_eps;
  cfg.rope_theta = rope_theta;

  const auto& meta = st.metadata();
  if (const auto it = meta.find("rope_theta"); it != meta.end() && !it->second.empty()) {
    cfg.rope_theta = std::stof(it->second);
  }
  if (const auto it = meta.find("group_size"); it != meta.end() && !it->second.empty()) {
    cfg.w4a4_group_size = std::stoi(it->second);
  }

  const std::string emb_stem = cfg.lm_root + "embed_tokens";
  const auto& emb = st.at(emb_stem + ".weight");
  if (emb.shape.size() != 2) throw std::runtime_error("qwen3vl_vk: embed_tokens.weight must be 2D");
  cfg.vocab = static_cast<int>(emb.shape[0]);
  cfg.hidden = static_cast<int>(emb.shape[1]);
  cfg.embed_i8 = (emb.dtype == Dtype::i8);
  cfg.embed_convrot = cfg.embed_i8 && has_convrot_meta(st, emb_stem);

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

  const std::string qkv_stem = l0 + "self_attn.qkv_proj";
  const std::string o_stem = l0 + "self_attn.o_proj";
  const std::string gu_stem = l0 + "mlp.gate_up_proj";
  cfg.is_w4a4 = vk_nn::LinearW4A4::exists(st, qkv_stem);
  cfg.fused_qkv = cfg.is_w4a4 || st.has(qkv_stem + ".weight");

  if (cfg.is_w4a4) {
    const auto& qkv_q = st.at(qkv_stem + ".q_weight");
    const auto& o_q = st.at(o_stem + ".q_weight");
    const auto& gu_q = st.at(gu_stem + ".q_weight");
    const int q_dim = static_cast<int>(o_q.shape[1]) * 2;
    const int qkv_rows = static_cast<int>(qkv_q.shape[0]);
    const int kv_dim = (qkv_rows - q_dim) / 2;
    cfg.q_heads = q_dim / cfg.head_dim;
    cfg.kv_heads = kv_dim / cfg.head_dim;
    cfg.intermediate = static_cast<int>(gu_q.shape[0]) / 2;
    const auto& ws = st.at(qkv_stem + ".w_scale");
    if (ws.shape.size() == 2 && ws.shape[1] > 0) {
      cfg.w4a4_group_size = cfg.hidden / static_cast<int>(ws.shape[1]);
    }
    cfg.format = vk_nn::WeightFormat::w4a4;
  } else if (cfg.fused_qkv) {
    const auto& qkv_w = st.at(qkv_stem + ".weight");
    const auto& o_w = st.at(o_stem + ".weight");
    const auto& gu_w = st.at(gu_stem + ".weight");
    const int q_dim = static_cast<int>(o_w.shape[1]);
    const int qkv_rows = static_cast<int>(qkv_w.shape[0]);
    const int kv_dim = (qkv_rows - q_dim) / 2;
    cfg.q_heads = q_dim / cfg.head_dim;
    cfg.kv_heads = kv_dim / cfg.head_dim;
    cfg.intermediate = static_cast<int>(gu_w.shape[0]) / 2;
    cfg.format = (qkv_w.dtype == Dtype::i8) ? vk_nn::WeightFormat::int8 : vk_nn::WeightFormat::bf16;
  } else {
    const auto& q_w = st.at(l0 + "self_attn.q_proj.weight");
    const auto& k_w = st.at(l0 + "self_attn.k_proj.weight");
    const auto& gu_w = st.at(gu_stem + ".weight");
    cfg.q_heads = static_cast<int>(q_w.shape[0]) / cfg.head_dim;
    cfg.kv_heads = static_cast<int>(k_w.shape[0]) / cfg.head_dim;
    cfg.intermediate = static_cast<int>(gu_w.shape[0]) / 2;
  }

  cfg.has_final_norm = st.has(cfg.lm_root + "norm.weight");
  if (const auto it = meta.find("minimax_h3_te"); it != meta.end() && !it->second.empty()) {
    try {
      const auto j = nlohmann::json::parse(it->second);
      if (j.is_object()) {
        if (j.contains("num_hidden_layers") && j["num_hidden_layers"].is_number_integer()) {
          cfg.layers = std::min(cfg.layers, j["num_hidden_layers"].get<int>());
        }
        if (j.contains("output") && j["output"].is_string()) {
          const std::string out_mode = j["output"].get<std::string>();
          if (out_mode.find("unnormalized") != std::string::npos) cfg.has_final_norm = false;
        }
      }
    } catch (const std::exception&) {
    }
  }
  if (cfg.q_heads <= 0 || cfg.kv_heads <= 0 || cfg.intermediate <= 0) {
    throw std::runtime_error("qwen3vl_vk: invalid probed head or intermediate dimensions");
  }
  return cfg;
}

Encoder Encoder::load(vk::Context& ctx, const std::filesystem::path& path, vk_nn::WeightFormat format,
                      int int4_group_size, int head_dim_hint) {
  auto st_ptr = std::make_unique<Safetensors>(path);
  const Safetensors& st = *st_ptr;
  Encoder enc;
  enc.cfg_ = Config::probe(st, head_dim_hint);
  if (!enc.cfg_.fused_qkv) {
    enc.cfg_.format = format;
  }
  enc.cfg_.int4_group_size = int4_group_size;

  if (enc.cfg_.embed_i8) {
    enc.embed_scales_ = read_embed_scales(st, enc.cfg_.lm_root + "embed_tokens", enc.cfg_.vocab);
  } else {
    enc.embed_tokens_ = upload_bf16(ctx, st, enc.cfg_.lm_root + "embed_tokens.weight");
  }
  if (enc.cfg_.has_final_norm && st.has(enc.cfg_.lm_root + "norm.weight")) {
    enc.final_norm_ = upload_bf16(ctx, st, enc.cfg_.lm_root + "norm.weight");
  }

  if (enc.cfg_.fused_qkv) {
    enc.file_ = std::move(st_ptr);
    return enc;
  }

  if (enc.cfg_.embed_i8) {
    enc.file_ = std::move(st_ptr);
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
  bcfg.format = enc.cfg_.format;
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
  vk::Buffer hidden_buf(ctx, h_bytes, vk::MemoryUsage::device_local);

  if (cfg_.embed_i8) {
    const auto emb_rows =
        gather_embed_rows_i8(*file_, cfg_.lm_root + "embed_tokens.weight", embed_scales_, cfg_.vocab, cfg_.hidden,
                             token_ids);
    hidden_buf.upload(ctx, emb_rows.data(), h_bytes);
    if (cfg_.embed_convrot && (cfg_.hidden % 256) == 0) {
      vk::Buffer rot_buf(ctx, h_bytes, vk::MemoryUsage::device_local);
      vk::Batch b(ctx);
      ops.record_convrot256_bf16(b, vk_ops::whole(hidden_buf), vk_ops::whole(rot_buf), seq_len, cfg_.hidden);
      b.copy_buffer(vk_ops::whole(rot_buf), vk_ops::whole(hidden_buf), h_bytes);
      b.submit();
    }
  } else {
    vk::Buffer ids_buf(ctx, token_ids.size() * sizeof(std::int32_t), vk::MemoryUsage::device_local);
    ids_buf.upload(ctx, token_ids.data(), token_ids.size() * sizeof(std::int32_t));
    vk::Batch b(ctx);
    ops.record_embed_bf16(b, vk_ops::whole(ids_buf), vk_ops::whole(embed_tokens_), vk_ops::whole(hidden_buf), seq_len,
                          cfg_.hidden, cfg_.vocab);
    b.submit();
  }

  const int base_pos = kv_cache ? kv_cache->cursor() : 0;
  if (cfg_.fused_qkv) {
    for (int i = 0; i < cfg_.layers; ++i) {
      const std::string prefix = cfg_.lm_root + "layers." + std::to_string(i) + ".";
      if (cfg_.is_w4a4) {
        const auto blk = load_w4_block(ctx, *file_, prefix, cfg_);
        run_streamed_w4_layer(ctx, ops, cfg_, blk, hidden_buf, seq_len, base_pos, kv_cache, i);
      } else {
        const auto blk = load_fused_block(ctx, *file_, prefix, cfg_);
        run_streamed_fused_layer(ctx, ops, cfg_, blk, hidden_buf, seq_len, base_pos, kv_cache, i);
      }
    }
    if (cfg_.has_final_norm && final_norm_.valid()) {
      vk::Buffer norm_tmp(ctx, h_bytes, vk::MemoryUsage::device_local);
      vk::Batch batch(ctx);
      const vk::BufferBinding fnw = vk_ops::whole(final_norm_);
      ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &fnw, nullptr, nullptr, nullptr, nullptr,
                              vk_ops::whole(norm_tmp), seq_len, cfg_.hidden, cfg_.rms_eps);
      batch.copy_buffer(vk_ops::whole(norm_tmp), vk_ops::whole(hidden_buf), h_bytes);
      batch.submit();
    }
  } else {
    std::size_t scratch = 0;
    for (const auto& blk : blocks_) {
      scratch = std::max(scratch, blk.scratch_bytes(seq_len, ctx.info().min_storage_buffer_align));
    }
    if (cfg_.has_final_norm) {
      scratch = std::max(scratch, h_bytes + ctx.info().min_storage_buffer_align);
    }
    vk::Arena arena(ctx, scratch, vk::MemoryUsage::device_local);
    vk::Batch batch(ctx);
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

#include "nn/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace tela::vk_nn {
namespace {

vk::Buffer upload_bf16_tensor(vk::Context& ctx, const Safetensors& st, std::string_view key, int& dim0, int& dim1) {
  const TensorView& tv = st.at(key);
  if (tv.shape.size() == 1) {
    dim0 = static_cast<int>(tv.shape[0]);
    dim1 = 1;
  } else if (tv.shape.size() == 2) {
    dim0 = static_cast<int>(tv.shape[0]);
    dim1 = static_cast<int>(tv.shape[1]);
  } else {
    throw std::runtime_error(std::string(key) + ": expected 1D or 2D tensor, got " + format_shape(tv.shape));
  }
  const std::size_t count = std::size_t(dim0) * std::size_t(dim1);
  const auto data = read_as<BF16>(st, key);
  vk::Buffer buf(ctx, count * sizeof(BF16), vk::MemoryUsage::device_local);
  buf.upload(ctx, data.data(), data.size() * sizeof(BF16));
  return buf;
}

vk::Buffer upload_raw_tensor(vk::Context& ctx, const Safetensors& st, std::string_view key) {
  const TensorView& tv = st.at(key);
  const std::size_t padded = round_up(tv.bytes, std::size_t(4));
  vk::Buffer buf(ctx, padded, vk::MemoryUsage::device_local);
  if (tv.bytes > 0) {
    if (padded == tv.bytes) {
      buf.upload(ctx, tv.data, tv.bytes);
    } else {
      std::vector<std::byte> tmp(padded, std::byte{0});
      std::memcpy(tmp.data(), tv.data, tv.bytes);
      buf.upload(ctx, tmp.data(), tmp.size());
    }
  }
  return buf;
}

vk::Buffer upload_f32_tensor(vk::Context& ctx, const Safetensors& st, std::string_view key) {
  const auto data = read_as<float>(st, key);
  vk::Buffer buf(ctx, data.size() * sizeof(float), vk::MemoryUsage::device_local);
  buf.upload(ctx, data.data(), data.size() * sizeof(float));
  return buf;
}

void maybe_load_bias(vk::Context& ctx, const Safetensors& st, std::string_view bias_key, int out_features,
                     vk::Buffer& bias_out) {
  if (bias_key.empty() || !st.has(bias_key)) return;
  int b0 = 0, b1 = 0;
  bias_out = upload_bf16_tensor(ctx, st, bias_key, b0, b1);
  if (b0 != out_features || b1 != 1) {
    throw std::runtime_error(std::string(bias_key) + ": bias shape mismatch");
  }
}

std::string join_key(std::string_view prefix, std::string_view suffix) {
  std::string out(prefix);
  out.append(suffix);
  return out;
}

}

Linear Linear::load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                         std::string_view bias_key) {
  Linear lin;
  lin.format = WeightFormat::bf16;
  lin.weight = upload_bf16_tensor(ctx, st, weight_key, lin.out_features, lin.in_features);
  maybe_load_bias(ctx, st, bias_key, lin.out_features, lin.bias);
  return lin;
}

Linear Linear::load_int8(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                         std::string_view scale_key, std::string_view bias_key) {
  const TensorView& tv = st.at(weight_key);
  if (tv.dtype != Dtype::i8 || tv.shape.size() != 2) {
    throw std::runtime_error(std::string(weight_key) + ": expected 2D I8 weight tensor");
  }
  Linear lin;
  lin.format = WeightFormat::int8;
  lin.out_features = static_cast<int>(tv.shape[0]);
  lin.in_features = static_cast<int>(tv.shape[1]);
  lin.weight = upload_raw_tensor(ctx, st, weight_key);
  lin.scale = upload_f32_tensor(ctx, st, scale_key);
  maybe_load_bias(ctx, st, bias_key, lin.out_features, lin.bias);
  return lin;
}

Linear Linear::load_int4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                         std::string_view scale_key, int group_size, std::string_view bias_key) {
  if (group_size <= 0) throw std::invalid_argument("vk_nn::Linear::load_int4: group_size must be positive");
  const TensorView& sv = st.at(scale_key);
  if (sv.shape.size() != 2) throw std::runtime_error(std::string(scale_key) + ": expected 2D scale tensor");
  Linear lin;
  lin.format = WeightFormat::int4;
  lin.out_features = static_cast<int>(sv.shape[0]);
  lin.in_features = static_cast<int>(sv.shape[1]) * group_size;
  lin.group_size = group_size;
  lin.weight = upload_raw_tensor(ctx, st, weight_key);
  lin.scale = upload_f32_tensor(ctx, st, scale_key);
  maybe_load_bias(ctx, st, bias_key, lin.out_features, lin.bias);
  return lin;
}

Linear Linear::load_nvfp4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view block_scale_key, float global_scale, std::string_view bias_key) {
  const TensorView& bsv = st.at(block_scale_key);
  if (bsv.shape.size() != 2) {
    throw std::runtime_error(std::string(block_scale_key) + ": expected 2D block_scale tensor");
  }
  Linear lin;
  lin.format = WeightFormat::nvfp4;
  lin.out_features = static_cast<int>(bsv.shape[0]);
  lin.in_features = static_cast<int>(bsv.shape[1]) * 16;
  lin.global_scale = global_scale;
  lin.weight = upload_raw_tensor(ctx, st, weight_key);
  lin.scale = upload_raw_tensor(ctx, st, block_scale_key);
  maybe_load_bias(ctx, st, bias_key, lin.out_features, lin.bias);
  return lin;
}

void Linear::record(vk::Batch& batch, vk_ops::Kernels& ops, vk::BufferBinding x, vk::BufferBinding y, int rows) const {
  const vk::BufferBinding bias_b = vk_ops::whole(bias);
  const vk::BufferBinding* bias_ptr = has_bias() ? &bias_b : nullptr;
  switch (format) {
    case WeightFormat::bf16:
      ops.record_gemm_bf16(batch, x, vk_ops::whole(weight), bias_ptr, y, rows, out_features, in_features);
      break;
    case WeightFormat::int8:
      ops.record_gemm_int8(batch, x, vk_ops::whole(weight), vk_ops::whole(scale), bias_ptr, y, rows, out_features,
                           in_features);
      break;
    case WeightFormat::int4:
      ops.record_gemm_int4(batch, x, vk_ops::whole(weight), vk_ops::whole(scale), bias_ptr, y, rows, out_features,
                           in_features, group_size);
      break;
    case WeightFormat::nvfp4:
      ops.record_gemm_nvfp4(batch, x, vk_ops::whole(weight), vk_ops::whole(scale), global_scale, bias_ptr, y, rows,
                            out_features, in_features);
      break;
  }
}

TransformerBlock TransformerBlock::load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view prefix,
                                             const BlockConfig& cfg) {
  if (cfg.hidden <= 0 || cfg.intermediate <= 0 || cfg.q_heads <= 0 || cfg.kv_heads <= 0 || cfg.head_dim <= 0) {
    throw std::invalid_argument("vk_nn::TransformerBlock: invalid config dimensions");
  }
  TransformerBlock blk;
  blk.cfg = cfg;
  int d0 = 0, d1 = 0;
  blk.norm1_w = upload_bf16_tensor(ctx, st, join_key(prefix, "norm1.weight"), d0, d1);
  if (d0 != cfg.hidden) throw std::runtime_error("vk_nn::TransformerBlock: norm1.weight dim mismatch");

  blk.q_proj = Linear::load_bf16(ctx, st, join_key(prefix, "q_proj.weight"), join_key(prefix, "q_proj.bias"));
  blk.k_proj = Linear::load_bf16(ctx, st, join_key(prefix, "k_proj.weight"), join_key(prefix, "k_proj.bias"));
  blk.v_proj = Linear::load_bf16(ctx, st, join_key(prefix, "v_proj.weight"), join_key(prefix, "v_proj.bias"));
  blk.o_proj = Linear::load_bf16(ctx, st, join_key(prefix, "o_proj.weight"), join_key(prefix, "o_proj.bias"));

  blk.norm2_w = upload_bf16_tensor(ctx, st, join_key(prefix, "norm2.weight"), d0, d1);
  if (d0 != cfg.hidden) throw std::runtime_error("vk_nn::TransformerBlock: norm2.weight dim mismatch");

  blk.gate_up_proj =
      Linear::load_bf16(ctx, st, join_key(prefix, "gate_up_proj.weight"), join_key(prefix, "gate_up_proj.bias"));
  blk.down_proj = Linear::load_bf16(ctx, st, join_key(prefix, "down_proj.weight"), join_key(prefix, "down_proj.bias"));
  return blk;
}

std::size_t TransformerBlock::scratch_bytes(int seq_len, std::size_t align_bytes) const noexcept {
  if (seq_len <= 0) return 0;
  const std::size_t t = std::size_t(seq_len);
  const std::size_t h_bytes = round_up(t * std::size_t(cfg.hidden) * sizeof(BF16), align_bytes);
  const std::size_t q_bytes = round_up(t * std::size_t(cfg.q_heads * cfg.head_dim) * sizeof(BF16), align_bytes);
  const std::size_t kv_bytes = round_up(t * std::size_t(cfg.kv_heads * cfg.head_dim) * sizeof(BF16), align_bytes);
  const std::size_t gu_bytes = round_up(t * std::size_t(cfg.intermediate) * 2u * sizeof(BF16), align_bytes);
  const std::size_t mid_bytes = round_up(t * std::size_t(cfg.intermediate) * sizeof(BF16), align_bytes);
  const std::size_t attn_phase = h_bytes + q_bytes + kv_bytes + kv_bytes + q_bytes;
  const std::size_t mlp_phase = h_bytes + gu_bytes + mid_bytes;
  return std::max(attn_phase, mlp_phase) + align_bytes;
}

void TransformerBlock::record(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, vk::BufferBinding hidden,
                              int seq_len, int pos_offset) const {
  if (seq_len <= 0) return;
  const std::size_t t = std::size_t(seq_len);
  const std::size_t h_bytes = t * std::size_t(cfg.hidden) * sizeof(BF16);
  const std::size_t q_bytes = t * std::size_t(cfg.q_heads * cfg.head_dim) * sizeof(BF16);
  const std::size_t kv_bytes = t * std::size_t(cfg.kv_heads * cfg.head_dim) * sizeof(BF16);
  const std::size_t gu_bytes = t * std::size_t(cfg.intermediate) * 2u * sizeof(BF16);
  const std::size_t mid_bytes = t * std::size_t(cfg.intermediate) * sizeof(BF16);

  {
    auto scope = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding q = arena.alloc(q_bytes);
    const vk::BufferBinding k = arena.alloc(kv_bytes);
    const vk::BufferBinding v = arena.alloc(kv_bytes);
    const vk::BufferBinding attn_out = arena.alloc(q_bytes);

    const vk::BufferBinding n1w = vk_ops::whole(norm1_w);
    ops.record_rmsnorm_bf16(batch, hidden, &n1w, nullptr, nullptr, nullptr, nullptr, norm_out, seq_len, cfg.hidden,
                            cfg.rms_eps);
    batch.barrier();

    q_proj.record(batch, ops, norm_out, q, seq_len);
    k_proj.record(batch, ops, norm_out, k, seq_len);
    v_proj.record(batch, ops, norm_out, v, seq_len);
    batch.barrier();

    vk_ops::RopeParams rp;
    rp.theta = cfg.rope_theta;
    rp.head_dim = cfg.head_dim;
    rp.rotary_dim = cfg.head_dim;
    rp.pos_offset = pos_offset;
    ops.record_rope_neox_bf16(batch, q, &k, seq_len, cfg.q_heads, cfg.kv_heads, rp);
    batch.barrier();

    vk_ops::AttnParams ap;
    ap.q_len = seq_len;
    ap.kv_len = seq_len;
    ap.q_heads = cfg.q_heads;
    ap.kv_heads = cfg.kv_heads;
    ap.head_dim = cfg.head_dim;
    ap.causal = cfg.causal;
    ops.record_attn_bf16(batch, q, k, v, attn_out, ap);
    batch.barrier();

    o_proj.record(batch, ops, attn_out, norm_out, seq_len);
    batch.barrier();

    ops.record_add_bf16(batch, hidden, norm_out, t * std::size_t(cfg.hidden));
    batch.barrier();
  }

  {
    auto scope = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding gate_up = arena.alloc(gu_bytes);
    const vk::BufferBinding mid = arena.alloc(mid_bytes);

    const vk::BufferBinding n2w = vk_ops::whole(norm2_w);
    ops.record_rmsnorm_bf16(batch, hidden, &n2w, nullptr, nullptr, nullptr, nullptr, norm_out, seq_len, cfg.hidden,
                            cfg.rms_eps);
    batch.barrier();

    gate_up_proj.record(batch, ops, norm_out, gate_up, seq_len);
    batch.barrier();

    ops.record_swiglu_bf16(batch, gate_up, mid, seq_len, cfg.intermediate);
    batch.barrier();

    down_proj.record(batch, ops, mid, norm_out, seq_len);
    batch.barrier();

    ops.record_add_bf16(batch, hidden, norm_out, t * std::size_t(cfg.hidden));
    batch.barrier();
  }
}

}

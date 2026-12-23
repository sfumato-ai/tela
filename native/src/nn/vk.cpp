#include "nn/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <cstring>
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
    std::size_t count = 1;
    for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
    dim0 = static_cast<int>(count);
    dim1 = 1;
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

vk::Buffer upload_bf16(vk::Context& ctx, const Safetensors& st, std::string_view key) {
  int d0 = 0, d1 = 0;
  return upload_bf16_tensor(ctx, st, key, d0, d1);
}

vk::Buffer maybe_upload_bf16(vk::Context& ctx, const Safetensors& st, std::string_view key) {
  if (key.empty() || !st.has(key)) return {};
  return upload_bf16(ctx, st, key);
}

vk::Buffer upload_f32(vk::Context& ctx, const Safetensors& st, std::string_view key) {
  return upload_f32_tensor(ctx, st, key);
}

vk::Buffer upload_f32_vec(vk::Context& ctx, const std::vector<float>& vals) {
  vk::Buffer buf(ctx, vals.size() * sizeof(float), vk::MemoryUsage::device_local);
  if (!vals.empty()) buf.upload(ctx, vals.data(), vals.size() * sizeof(float));
  return buf;
}

vk::Buffer upload_bf16_vec(vk::Context& ctx, const std::vector<float>& vals) {
  std::vector<BF16> out(vals.size());
  for (std::size_t i = 0; i < vals.size(); ++i) out[i] = host_dtype::float_to_bf16(vals[i]);
  vk::Buffer buf(ctx, out.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  if (!out.empty()) buf.upload(ctx, out.data(), out.size() * sizeof(BF16));
  return buf;
}

bool LinearW4A4::exists(const Safetensors& st, std::string_view stem) noexcept {
  return st.has(join_key(stem, ".q_weight")) && st.has(join_key(stem, ".w_scale"));
}

LinearW4A4 LinearW4A4::load(vk::Context& ctx, const Safetensors& st, std::string_view stem, int group_size,
                            std::string_view bias_key, const vk_lora::Stack* lora) {
  const std::string qk = join_key(stem, ".q_weight");
  const std::string sk = join_key(stem, ".w_scale");
  const std::string smk = join_key(stem, ".smooth_scale");
  const std::string ldk = join_key(stem, ".lora_down");
  const std::string luk = join_key(stem, ".lora_up");
  const TensorView& qv = st.at(qk);
  const TensorView& sv = st.at(sk);
  if (qv.shape.size() != 2 || sv.shape.size() != 2) {
    throw std::runtime_error(qk + ": expected 2D q_weight and w_scale tensors");
  }
  LinearW4A4 lin;
  lin.out_features = static_cast<int>(qv.shape[0]);
  lin.in_features = static_cast<int>(qv.shape[1]) * 2;
  lin.group_size = sv.shape[1] > 0 ? (lin.in_features / static_cast<int>(sv.shape[1])) : group_size;
  lin.q_weight = upload_raw_tensor(ctx, st, qk);
  lin.w_scale = upload_raw_tensor(ctx, st, sk);
  std::vector<BF16> sm_host;
  if (st.has(smk)) {
    sm_host = read_as<BF16>(st, smk);
    if (static_cast<int>(sm_host.size()) != lin.in_features) {
      throw std::runtime_error(smk + ": smooth_scale length mismatch");
    }
    lin.smooth_scale = vk::Buffer(ctx, sm_host.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    lin.smooth_scale.upload(ctx, sm_host.data(), sm_host.size() * sizeof(BF16));
  }
  if (st.has(ldk) && st.has(luk)) {
    const TensorView& lv = st.at(ldk);
    lin.rank = static_cast<int>(lv.shape[0]);
    if (!sm_host.empty()) {
      std::vector<BF16> ld = read_as<BF16>(st, ldk);
      if (ld.size() != std::size_t(lin.rank) * std::size_t(lin.in_features)) {
        throw std::runtime_error(ldk + ": lora_down shape mismatch");
      }
      for (int r = 0; r < lin.rank; ++r) {
        const std::size_t row_off = std::size_t(r) * std::size_t(lin.in_features);
        for (int c = 0; c < lin.in_features; ++c) {
          const float sm = host_dtype::bf16_to_float(sm_host[static_cast<std::size_t>(c)]);
          if (sm != 0.0f) {
            const float v = host_dtype::bf16_to_float(ld[row_off + static_cast<std::size_t>(c)]);
            ld[row_off + static_cast<std::size_t>(c)] = host_dtype::float_to_bf16(v / sm);
          }
        }
      }
      lin.lora_down = vk::Buffer(ctx, ld.size() * sizeof(BF16), vk::MemoryUsage::device_local);
      lin.lora_down.upload(ctx, ld.data(), ld.size() * sizeof(BF16));
    } else {
      lin.lora_down = upload_bf16(ctx, st, ldk);
    }
    lin.lora_up = upload_bf16(ctx, st, luk);
  }
  if (!bias_key.empty() && st.has(bias_key)) lin.bias = upload_bf16(ctx, st, bias_key);
  if (lora && !lora->empty()) {
    lin.lora_branches = lora->upload_branches(ctx, stem, lin.out_features, lin.in_features, true);
  }
  return lin;
}

std::size_t LinearW4A4::scratch_bytes(int rows, std::size_t align_bytes) const noexcept {
  const std::size_t xrot = round_up(std::size_t(rows) * std::size_t(in_features) * sizeof(float), align_bytes);
  const std::size_t lt = rank > 0 ? round_up(std::size_t(rows) * std::size_t(rank) * sizeof(BF16), align_bytes) : 0u;
  return xrot + lt + vk_lora::branches_scratch_bytes(lora_branches, rows, align_bytes);
}

void LinearW4A4::record(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, vk::BufferBinding x,
                        vk::BufferBinding y, int rows) const {
  if (!valid() || rows <= 0) return;
  auto scope = arena.scope();
  const vk::BufferBinding x_rot = arena.alloc(std::size_t(rows) * std::size_t(in_features) * sizeof(float));
  const vk::BufferBinding sm = vk_ops::whole(smooth_scale);
  ops.record_hadamard_smooth_bf16(batch, x, smooth_scale.valid() ? &sm : nullptr, x_rot, rows, in_features, group_size);
  vk::BufferBinding lt{};
  if (rank > 0) {
    lt = arena.alloc(std::size_t(rows) * std::size_t(rank) * sizeof(BF16));
    ops.record_gemm_bf16(batch, x, vk_ops::whole(lora_down), nullptr, lt, rows, rank, in_features);
  }
  batch.barrier();
  const vk::BufferBinding lu = vk_ops::whole(lora_up);
  const vk::BufferBinding b = vk_ops::whole(bias);
  ops.record_gemm_w4a4_bf16(batch, x_rot, vk_ops::whole(q_weight), vk_ops::whole(w_scale),
                            rank > 0 ? &lt : nullptr, rank > 0 ? &lu : nullptr, bias.valid() ? &b : nullptr, y, rows,
                            out_features, in_features, group_size, rank);
  vk_lora::record_branches(batch, ops, arena, lora_branches, x, y, rows);
}

void Linear::attach_lora(vk::Context& ctx, const vk_lora::Stack* lora, std::string_view key, bool include_fold) {
  if (lora && !lora->empty()) {
    lora_branches = lora->upload_branches(ctx, key, out_features, in_features, include_fold);
  }
}

std::size_t Linear::lora_scratch_bytes(int rows, std::size_t align_bytes) const noexcept {
  return vk_lora::branches_scratch_bytes(lora_branches, rows, align_bytes);
}

Linear Linear::load_bf16(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                         std::string_view bias_key, const vk_lora::Stack* lora) {
  Linear lin;
  lin.format = WeightFormat::bf16;
  const TensorView& tv = st.at(weight_key);
  if (tv.shape.size() == 1) {
    lin.out_features = static_cast<int>(tv.shape[0]);
    lin.in_features = 1;
  } else if (tv.shape.size() == 2) {
    lin.out_features = static_cast<int>(tv.shape[0]);
    lin.in_features = static_cast<int>(tv.shape[1]);
  } else {
    throw std::runtime_error(std::string(weight_key) + ": expected 1D or 2D tensor, got " + format_shape(tv.shape));
  }
  auto data = read_as<BF16>(st, weight_key);
  if (lora && !lora->empty()) {
    lora->fold_into_bf16(weight_key, data, lin.out_features, lin.in_features);
    lin.attach_lora(ctx, lora, weight_key, false);
  }
  lin.weight = vk::Buffer(ctx, data.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  lin.weight.upload(ctx, data.data(), data.size() * sizeof(BF16));
  maybe_load_bias(ctx, st, bias_key, lin.out_features, lin.bias);
  return lin;
}

Linear Linear::load_int8(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                         std::string_view scale_key, std::string_view bias_key, const vk_lora::Stack* lora) {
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
  lin.attach_lora(ctx, lora, weight_key, true);
  return lin;
}

Linear Linear::load_int4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                         std::string_view scale_key, int group_size, std::string_view bias_key,
                         const vk_lora::Stack* lora) {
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
  lin.attach_lora(ctx, lora, weight_key, true);
  return lin;
}

Linear Linear::load_nvfp4(vk::Context& ctx, const Safetensors& st, std::string_view weight_key,
                          std::string_view block_scale_key, float global_scale, std::string_view bias_key,
                          const vk_lora::Stack* lora) {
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
  lin.attach_lora(ctx, lora, weight_key, true);
  return lin;
}

Linear Linear::load_auto(vk::Context& ctx, const Safetensors& st, std::string_view prefix, WeightFormat fmt,
                         int group_size, float global_scale, const vk_lora::Stack* lora) {
  const std::string wk = join_key(prefix, ".weight");
  const std::string bk = join_key(prefix, ".bias");
  switch (fmt) {
    case WeightFormat::bf16:
      return load_bf16(ctx, st, wk, bk, lora);
    case WeightFormat::int8:
      return load_int8(ctx, st, wk, join_key(prefix, ".weight_scale"), bk, lora);
    case WeightFormat::int4:
      return load_int4(ctx, st, wk, join_key(prefix, ".weight_scale"), group_size, bk, lora);
    case WeightFormat::nvfp4: {
      float gs = global_scale;
      const std::string gsk = join_key(prefix, ".weight_global_scale");
      if (st.has(gsk)) gs = static_cast<float>(read_scalar_f64(st, gsk));
      return load_nvfp4(ctx, st, wk, join_key(prefix, ".weight_scale"), gs, bk, lora);
    }
    case WeightFormat::w4a4:
      throw std::invalid_argument("vk_nn::Linear::load_auto: use LinearW4A4::load for w4a4 weights");
  }
  throw std::invalid_argument("vk_nn::Linear::load_auto: unsupported format");
}

void Linear::record(vk::Batch& batch, vk_ops::Kernels& ops, vk::BufferBinding x, vk::BufferBinding y, int rows,
                    vk::Arena* arena) const {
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
    case WeightFormat::w4a4:
      throw std::invalid_argument("vk_nn::Linear::record: use LinearW4A4::record for w4a4 weights");
  }
  if (!lora_branches.empty()) {
    if (!arena) throw std::invalid_argument("vk_nn::Linear::record: arena required for LoRA branches");
    vk_lora::record_branches(batch, ops, *arena, lora_branches, x, y, rows);
  }
}

KVCache::KVCache(vk::Context& ctx, int layers, int max_seq_len, int kv_heads, int head_dim)
    : layers_(layers), max_seq_len_(max_seq_len) {
  if (layers <= 0 || max_seq_len <= 0 || kv_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("vk_nn::KVCache: dimensions must be positive");
  }
  row_bytes_ = std::size_t(kv_heads) * std::size_t(head_dim) * sizeof(BF16);
  const std::size_t layer_bytes = std::size_t(max_seq_len) * row_bytes_;
  k_.reserve(std::size_t(layers));
  v_.reserve(std::size_t(layers));
  for (int i = 0; i < layers; ++i) {
    k_.emplace_back(ctx, layer_bytes, vk::MemoryUsage::device_local);
    v_.emplace_back(ctx, layer_bytes, vk::MemoryUsage::device_local);
  }
}

void KVCache::advance(int tokens) {
  if (tokens < 0 || cursor_ + tokens > max_seq_len_) {
    throw std::out_of_range("vk_nn::KVCache::advance: exceeds max_seq_len");
  }
  cursor_ += tokens;
}

TransformerBlock TransformerBlock::load(vk::Context& ctx, const Safetensors& st, std::string_view prefix,
                                        const BlockConfig& cfg, const vk_lora::Stack* lora) {
  if (cfg.hidden <= 0 || cfg.intermediate <= 0 || cfg.q_heads <= 0 || cfg.kv_heads <= 0 || cfg.head_dim <= 0) {
    throw std::invalid_argument("vk_nn::TransformerBlock: invalid config dimensions");
  }
  TransformerBlock blk;
  blk.cfg = cfg;
  int d0 = 0, d1 = 0;
  const std::string n1_key = st.has(join_key(prefix, "input_layernorm.weight"))
                                 ? join_key(prefix, "input_layernorm.weight")
                                 : join_key(prefix, "norm1.weight");
  const std::string n2_key = st.has(join_key(prefix, "post_attention_layernorm.weight"))
                                 ? join_key(prefix, "post_attention_layernorm.weight")
                                 : join_key(prefix, "norm2.weight");
  blk.norm1_w = upload_bf16_tensor(ctx, st, n1_key, d0, d1);
  if (d0 != cfg.hidden) throw std::runtime_error("vk_nn::TransformerBlock: norm1 weight dim mismatch");

  const std::string attn_prefix = st.has(join_key(prefix, "self_attn.q_proj.weight"))
                                      ? join_key(prefix, "self_attn.")
                                      : std::string(prefix);
  const std::string mlp_prefix = st.has(join_key(prefix, "mlp.gate_up_proj.weight"))
                                     ? join_key(prefix, "mlp.")
                                     : std::string(prefix);

  blk.q_proj = Linear::load_auto(ctx, st, attn_prefix + "q_proj", cfg.format, cfg.int4_group_size, 1.0f, lora);
  blk.k_proj = Linear::load_auto(ctx, st, attn_prefix + "k_proj", cfg.format, cfg.int4_group_size, 1.0f, lora);
  blk.v_proj = Linear::load_auto(ctx, st, attn_prefix + "v_proj", cfg.format, cfg.int4_group_size, 1.0f, lora);
  blk.o_proj = Linear::load_auto(ctx, st, attn_prefix + "o_proj", cfg.format, cfg.int4_group_size, 1.0f, lora);

  if (cfg.has_qk_norm) {
    const std::string qn_key = attn_prefix + "q_norm.weight";
    const std::string kn_key = attn_prefix + "k_norm.weight";
    blk.q_norm_w = upload_bf16_tensor(ctx, st, qn_key, d0, d1);
    if (d0 != cfg.head_dim) throw std::runtime_error("vk_nn::TransformerBlock: q_norm weight dim mismatch");
    blk.k_norm_w = upload_bf16_tensor(ctx, st, kn_key, d0, d1);
    if (d0 != cfg.head_dim) throw std::runtime_error("vk_nn::TransformerBlock: k_norm weight dim mismatch");
  }

  blk.norm2_w = upload_bf16_tensor(ctx, st, n2_key, d0, d1);
  if (d0 != cfg.hidden) throw std::runtime_error("vk_nn::TransformerBlock: norm2 weight dim mismatch");

  blk.gate_up_proj = Linear::load_auto(ctx, st, mlp_prefix + "gate_up_proj", cfg.format, cfg.int4_group_size, 1.0f, lora);
  blk.down_proj = Linear::load_auto(ctx, st, mlp_prefix + "down_proj", cfg.format, cfg.int4_group_size, 1.0f, lora);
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
  const std::size_t lora_ws = std::max({q_proj.lora_scratch_bytes(seq_len, align_bytes),
                                        k_proj.lora_scratch_bytes(seq_len, align_bytes),
                                        v_proj.lora_scratch_bytes(seq_len, align_bytes),
                                        o_proj.lora_scratch_bytes(seq_len, align_bytes),
                                        gate_up_proj.lora_scratch_bytes(seq_len, align_bytes),
                                        down_proj.lora_scratch_bytes(seq_len, align_bytes)});
  const std::size_t attn_phase = h_bytes + q_bytes + kv_bytes + kv_bytes + q_bytes + lora_ws;
  const std::size_t mlp_phase = h_bytes + gu_bytes + mid_bytes + lora_ws;
  return std::max(attn_phase, mlp_phase) + align_bytes;
}

void TransformerBlock::record(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, vk::BufferBinding hidden,
                              int seq_len, int pos_offset, KVCache* kv_cache, int layer_idx,
                              const vk_ops::SparkParams* spark, const vk::BufferBinding* rope_cs_f32) const {
  if (seq_len <= 0) return;
  const std::size_t t = std::size_t(seq_len);
  const std::size_t h_bytes = t * std::size_t(cfg.hidden) * sizeof(BF16);
  const std::size_t q_bytes = t * std::size_t(cfg.q_heads * cfg.head_dim) * sizeof(BF16);
  const std::size_t kv_bytes = t * std::size_t(cfg.kv_heads * cfg.head_dim) * sizeof(BF16);
  const std::size_t gu_bytes = t * std::size_t(cfg.intermediate) * 2u * sizeof(BF16);
  const std::size_t mid_bytes = t * std::size_t(cfg.intermediate) * sizeof(BF16);

  const int eff_pos = kv_cache ? kv_cache->cursor() : pos_offset;
  if (kv_cache && eff_pos + seq_len > kv_cache->max_seq_len()) {
    throw std::out_of_range("vk_nn::TransformerBlock::record: KV cache overflow");
  }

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

    q_proj.record(batch, ops, norm_out, q, seq_len, &arena);
    k_proj.record(batch, ops, norm_out, k, seq_len, &arena);
    v_proj.record(batch, ops, norm_out, v, seq_len, &arena);
    batch.barrier();

    if (cfg.has_qk_norm && q_norm_w.valid() && k_norm_w.valid()) {
      ops.record_rmsnorm_heads_bf16(batch, q, vk_ops::whole(q_norm_w), seq_len * cfg.q_heads, cfg.head_dim,
                                    cfg.rms_eps);
      ops.record_rmsnorm_heads_bf16(batch, k, vk_ops::whole(k_norm_w), seq_len * cfg.kv_heads, cfg.head_dim,
                                    cfg.rms_eps);
      batch.barrier();
    }

    if (rope_cs_f32) {
      ops.record_rope_3d_bf16(
          batch, q, *rope_cs_f32,
          {seq_len, cfg.q_heads, cfg.head_dim, cfg.head_dim / 2, cfg.q_heads * cfg.head_dim, true});
      ops.record_rope_3d_bf16(
          batch, k, *rope_cs_f32,
          {seq_len, cfg.kv_heads, cfg.head_dim, cfg.head_dim / 2, cfg.kv_heads * cfg.head_dim, true});
    } else {
      vk_ops::RopeParams rp;
      rp.theta = cfg.rope_theta;
      rp.head_dim = cfg.head_dim;
      rp.rotary_dim = cfg.head_dim;
      rp.pos_offset = eff_pos;
      ops.record_rope_neox_bf16(batch, q, &k, seq_len, cfg.q_heads, cfg.kv_heads, rp);
    }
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

    vk_ops::AttnParams ap;
    ap.q_len = seq_len;
    ap.kv_len = kv_len;
    ap.q_heads = cfg.q_heads;
    ap.kv_heads = cfg.kv_heads;
    ap.head_dim = cfg.head_dim;
    ap.causal = cfg.causal;
    if (spark && spark->enabled) {
      ops.record_attn_spark_bf16(batch, q, k_attn, v_attn, attn_out, ap, *spark);
    } else {
      ops.record_attn_bf16(batch, q, k_attn, v_attn, attn_out, ap);
    }
    batch.barrier();

    o_proj.record(batch, ops, attn_out, norm_out, seq_len, &arena);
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

    gate_up_proj.record(batch, ops, norm_out, gate_up, seq_len, &arena);
    batch.barrier();

    ops.record_swiglu_bf16(batch, gate_up, mid, seq_len, cfg.intermediate);
    batch.barrier();

    down_proj.record(batch, ops, mid, norm_out, seq_len, &arena);
    batch.barrier();

    ops.record_add_bf16(batch, hidden, norm_out, t * std::size_t(cfg.hidden));
    batch.barrier();
  }
}

}

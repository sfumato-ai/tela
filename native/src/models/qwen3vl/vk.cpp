#include "models/qwen3vl/vk.h"

#include "core/math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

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
  auto up = ctx.batch_uploads();
  StreamedW4Block blk;
  blk.norm1_w = vk_nn::upload_bf16(ctx, st, prefix + "input_layernorm.weight");
  blk.norm2_w = vk_nn::upload_bf16(ctx, st, prefix + "post_attention_layernorm.weight");
  if (cfg.has_qk_norm) {
    blk.q_norm_w = vk_nn::upload_bf16(ctx, st, prefix + "self_attn.q_norm.weight");
    blk.k_norm_w = vk_nn::upload_bf16(ctx, st, prefix + "self_attn.k_norm.weight");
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
  auto up = ctx.batch_uploads();
  StreamedFusedBlock blk;
  blk.norm1_w = vk_nn::upload_bf16(ctx, st, prefix + "input_layernorm.weight");
  blk.norm2_w = vk_nn::upload_bf16(ctx, st, prefix + "post_attention_layernorm.weight");
  if (cfg.has_qk_norm) {
    blk.q_norm_w = vk_nn::upload_bf16(ctx, st, prefix + "self_attn.q_norm.weight");
    blk.k_norm_w = vk_nn::upload_bf16(ctx, st, prefix + "self_attn.k_norm.weight");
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

std::size_t streamed_layer_scratch_bytes(const Config& cfg, int seq_len, std::size_t al, std::size_t extra_ws,
                                         bool need_rot) noexcept {
  const int q_dim = cfg.q_heads * cfg.head_dim;
  const int kv_dim = cfg.kv_heads * cfg.head_dim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t h_bytes = std::size_t(seq_len) * std::size_t(cfg.hidden) * sizeof(BF16);
  const std::size_t qkv_bytes = std::size_t(seq_len) * std::size_t(qkv_dim) * sizeof(BF16);
  const std::size_t q_bytes = std::size_t(seq_len) * std::size_t(q_dim) * sizeof(BF16);
  const std::size_t kv_bytes = std::size_t(seq_len) * std::size_t(kv_dim) * sizeof(BF16);
  const std::size_t gu_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * 2u * sizeof(BF16);
  const std::size_t mid_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * sizeof(BF16);
  const std::size_t rot_bytes = need_rot ? std::max({h_bytes, q_bytes, mid_bytes}) : 0u;
  const std::size_t attn_mem = round_up(h_bytes, al) + round_up(rot_bytes, al) + round_up(qkv_bytes, al) +
                               2u * round_up(q_bytes, al) + 2u * round_up(kv_bytes, al) + extra_ws;
  const std::size_t mlp_mem = 2u * round_up(h_bytes, al) + round_up(rot_bytes, al) + round_up(gu_bytes, al) +
                              round_up(mid_bytes, al) + extra_ws;
  return std::max(attn_mem, mlp_mem) + al * 8u;
}

template <class BlockT, class RecordProjFn>
void run_streamed_layer_common(vk::Context& ctx, vk_ops::Kernels& ops, const Config& cfg, const BlockT& blk,
                               vk::Arena& arena, vk::Buffer& hidden_buf, int seq_len, int base_pos,
                               vk_nn::KVCache* kv_cache, int layer_idx, bool need_rot,
                               const vk::BufferBinding* rope_cs, RecordProjFn&& rec_proj) {
  const int q_dim = cfg.q_heads * cfg.head_dim;
  const int kv_dim = cfg.kv_heads * cfg.head_dim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t h_bytes = std::size_t(seq_len) * std::size_t(cfg.hidden) * sizeof(BF16);
  const std::size_t qkv_bytes = std::size_t(seq_len) * std::size_t(qkv_dim) * sizeof(BF16);
  const std::size_t q_bytes = std::size_t(seq_len) * std::size_t(q_dim) * sizeof(BF16);
  const std::size_t kv_bytes = std::size_t(seq_len) * std::size_t(kv_dim) * sizeof(BF16);
  const std::size_t gu_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * 2u * sizeof(BF16);
  const std::size_t mid_bytes = std::size_t(seq_len) * std::size_t(cfg.intermediate) * sizeof(BF16);
  const std::size_t rot_bytes = need_rot ? std::max({h_bytes, q_bytes, mid_bytes}) : 0u;
  arena.rewind(0);

  const int eff_pos = kv_cache ? kv_cache->cursor() : base_pos;
  vk::Batch batch(ctx);
  {
    auto sc = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding rot_buf = need_rot ? arena.alloc(rot_bytes) : vk::BufferBinding{};
    const vk::BufferBinding qkv = arena.alloc(qkv_bytes);
    const vk::BufferBinding q = arena.alloc(q_bytes);
    const vk::BufferBinding k = arena.alloc(kv_bytes);
    const vk::BufferBinding v = arena.alloc(kv_bytes);
    const vk::BufferBinding attn_out = arena.alloc(q_bytes);
    const vk::BufferBinding n1w = vk_ops::whole(blk.norm1_w);

    ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &n1w, nullptr, nullptr, nullptr, nullptr, norm_out,
                            seq_len, cfg.hidden, cfg.rms_eps);
    batch.barrier();
    rec_proj(batch, arena, blk.qkv_proj, norm_out, qkv, rot_buf, cfg.hidden, 0);
    batch.barrier();
    const bool do_qk_norm = cfg.has_qk_norm && blk.q_norm_w.valid() && blk.k_norm_w.valid();
    const vk::BufferBinding qnw = do_qk_norm ? vk_ops::whole(blk.q_norm_w) : vk::BufferBinding{};
    const vk::BufferBinding knw = do_qk_norm ? vk_ops::whole(blk.k_norm_w) : vk::BufferBinding{};
    vk_ops::QkvSplitParams qsp{};
    qsp.rows = seq_len;
    qsp.heads = cfg.q_heads;
    qsp.kv_heads = cfg.kv_heads;
    qsp.head_dim = cfg.head_dim;
    qsp.eps = cfg.rms_eps;
    qsp.qk_rmsnorm = do_qk_norm;
    if (rope_cs) {
      qsp.apply_rope = true;
      qsp.rot_pairs = cfg.head_dim / 2;
      qsp.rope_interleaved = false;
    }
    ops.record_qkv_split_bf16(batch, qkv, rope_cs, q, k, v, qsp, do_qk_norm ? &qnw : nullptr,
                              do_qk_norm ? &knw : nullptr);
    batch.barrier();

    if (!rope_cs) {
      vk_ops::RopeParams rp;
      rp.theta = cfg.rope_theta;
      rp.head_dim = cfg.head_dim;
      rp.rotary_dim = cfg.head_dim;
      rp.pos_offset = eff_pos;
      ops.record_rope_neox_bf16(batch, q, &k, seq_len, cfg.q_heads, cfg.kv_heads, rp);
      batch.barrier();
    }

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
    rec_proj(batch, arena, blk.o_proj, attn_out, norm_out, rot_buf, q_dim, 1);
    batch.barrier();
    ops.record_add_bf16(batch, vk_ops::whole(hidden_buf), norm_out,
                        std::size_t(seq_len) * std::size_t(cfg.hidden));
    batch.barrier();
  }
  {
    auto sc = arena.scope();
    const vk::BufferBinding norm_out = arena.alloc(h_bytes);
    const vk::BufferBinding rot_buf = need_rot ? arena.alloc(rot_bytes) : vk::BufferBinding{};
    const vk::BufferBinding gate_up = arena.alloc(gu_bytes);
    const vk::BufferBinding mid = arena.alloc(mid_bytes);
    const vk::BufferBinding mlp_out = arena.alloc(h_bytes);
    const vk::BufferBinding n2w = vk_ops::whole(blk.norm2_w);

    ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &n2w, nullptr, nullptr, nullptr, nullptr, norm_out,
                            seq_len, cfg.hidden, cfg.rms_eps);
    batch.barrier();
    rec_proj(batch, arena, blk.gate_up_proj, norm_out, gate_up, rot_buf, cfg.hidden, 2);
    batch.barrier();
    ops.record_swiglu_bf16(batch, gate_up, mid, seq_len, cfg.intermediate);
    batch.barrier();
    rec_proj(batch, arena, blk.down_proj, mid, mlp_out, rot_buf, cfg.intermediate, 3);
    batch.barrier();
    ops.record_add_bf16(batch, vk_ops::whole(hidden_buf), mlp_out,
                        std::size_t(seq_len) * std::size_t(cfg.hidden));
  }
  batch.submit();
}

void run_streamed_w4_layer(vk::Context& ctx, vk_ops::Kernels& ops, const Config& cfg, const StreamedW4Block& blk,
                           vk::Arena& arena, vk::Buffer& hidden_buf, int seq_len, int base_pos,
                           vk_nn::KVCache* kv_cache, int layer_idx, const vk::BufferBinding* rope_cs = nullptr) {
  run_streamed_layer_common(
      ctx, ops, cfg, blk, arena, hidden_buf, seq_len, base_pos, kv_cache, layer_idx, false, rope_cs,
      [&](vk::Batch& b, vk::Arena& a, const vk_nn::LinearW4A4& lin, vk::BufferBinding x, vk::BufferBinding y,
          vk::BufferBinding, int, int) { lin.record(b, ops, a, x, y, seq_len); });
}

void run_streamed_fused_layer(vk::Context& ctx, vk_ops::Kernels& ops, const Config& cfg, const StreamedFusedBlock& blk,
                              vk::Arena& arena, vk::Buffer& hidden_buf, int seq_len, int base_pos,
                              vk_nn::KVCache* kv_cache, int layer_idx, const vk::BufferBinding* rope_cs = nullptr) {
  const bool any_rot = blk.qkv_convrot || blk.o_convrot || blk.gu_convrot || blk.down_convrot;
  const std::array<bool, 4> rots = {blk.qkv_convrot, blk.o_convrot, blk.gu_convrot, blk.down_convrot};
  run_streamed_layer_common(
      ctx, ops, cfg, blk, arena, hidden_buf, seq_len, base_pos, kv_cache, layer_idx, any_rot, rope_cs,
      [&](vk::Batch& b, vk::Arena&, const vk_nn::Linear& lin, vk::BufferBinding x, vk::BufferBinding y,
          vk::BufferBinding rot, int cols, int slot) {
        vk::BufferBinding in = x;
        if (rots[std::size_t(slot)] && (cols % 256) == 0) {
          const std::size_t bytes = std::size_t(seq_len) * std::size_t(cols) * sizeof(BF16);
          ops.record_convrot256_bf16(b, x, {rot.buffer, rot.offset, bytes}, seq_len, cols);
          b.barrier();
          in = {rot.buffer, rot.offset, bytes};
        }
        lin.record(b, ops, in, y, seq_len);
      });
}

constexpr float k_vision_eps = 1e-6f;
constexpr double k_vision_rope_theta = 10000.0;

std::pair<int, int> smart_resize_vision(int height, int width, int patch, int merge) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("qwen3vl_vk: picture dimensions must be positive");
  const int factor = patch * merge;
  constexpr double k_min_pixels = 3136.0;
  constexpr double k_max_pixels = 12845056.0;
  int h_bar = static_cast<int>(std::nearbyint(double(height) / factor)) * factor;
  int w_bar = static_cast<int>(std::nearbyint(double(width) / factor)) * factor;
  if (double(h_bar) * w_bar > k_max_pixels) {
    const double beta = std::sqrt((double(height) * width) / k_max_pixels);
    h_bar = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
  } else if (double(h_bar) * w_bar < k_min_pixels) {
    const double beta = std::sqrt(k_min_pixels / (double(height) * width));
    h_bar = static_cast<int>(std::ceil(height * beta / factor)) * factor;
    w_bar = static_cast<int>(std::ceil(width * beta / factor)) * factor;
  }
  return {h_bar, w_bar};
}

void patch_yx(int local_r, int grid_w, int spatial_merge, int& py, int& px) noexcept {
  const int m2 = spatial_merge * spatial_merge;
  const int mw_blocks = grid_w / spatial_merge;
  const int b = local_r / m2;
  const int bh = b / mw_blocks;
  const int bw = b % mw_blocks;
  const int in_b = local_r % m2;
  py = bh * spatial_merge + (in_b / spatial_merge);
  px = bw * spatial_merge + (in_b % spatial_merge);
}

float sample_rgb_bilinear(const std::uint8_t* rgb, int sh, int sw, int dh, int dw, int y, int x, int c) noexcept {
  if (sh == dh && sw == dw) return float(rgb[(std::size_t(y) * sw + x) * 3u + c]) * (1.0f / 255.0f);
  float sy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
  float sx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
  sy = std::clamp(sy, 0.0f, float(sh - 1));
  sx = std::clamp(sx, 0.0f, float(sw - 1));
  const int y0 = static_cast<int>(std::floor(sy));
  const int y1 = std::min(y0 + 1, sh - 1);
  const int x0 = static_cast<int>(std::floor(sx));
  const int x1 = std::min(x0 + 1, sw - 1);
  const float wy = sy - float(y0);
  const float wx = sx - float(x0);
  const float v00 = float(rgb[(std::size_t(y0) * sw + x0) * 3u + c]);
  const float v01 = float(rgb[(std::size_t(y0) * sw + x1) * 3u + c]);
  const float v10 = float(rgb[(std::size_t(y1) * sw + x0) * 3u + c]);
  const float v11 = float(rgb[(std::size_t(y1) * sw + x1) * 3u + c]);
  const float top = v00 + (v01 - v00) * wx;
  const float bot = v10 + (v11 - v10) * wx;
  return (top + (bot - top) * wy) * (1.0f / 255.0f);
}

vk_nn::Linear load_bf16_flat(vk::Context& ctx, const Safetensors& st, const std::string& wkey, const std::string& bkey,
                             int out_f, int in_f) {
  auto data = read_as<BF16>(st, wkey);
  if (data.size() != std::size_t(out_f) * std::size_t(in_f)) {
    throw std::runtime_error("qwen3vl_vk: flat weight size mismatch for " + wkey);
  }
  vk_nn::Linear lin;
  lin.format = vk_nn::WeightFormat::bf16;
  lin.out_features = out_f;
  lin.in_features = in_f;
  lin.weight = vk::Buffer(ctx, data.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  lin.weight.upload(ctx, data.data(), data.size() * sizeof(BF16));
  if (!bkey.empty() && st.has(bkey)) {
    auto bdata = read_as<BF16>(st, bkey);
    lin.bias = vk::Buffer(ctx, bdata.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    lin.bias.upload(ctx, bdata.data(), bdata.size() * sizeof(BF16));
  }
  return lin;
}

struct VisionSpan {
  int token_start = 0;
  int merged_count = 0;
  int grid_h = 0;
  int grid_w = 0;
  Picture pic{};
};

struct VisionMerger {
  vk::Buffer norm_w{}, norm_b{};
  int norm_width = 0;
  vk_nn::Linear fc1{}, fc2{};
};

struct VisionBlock {
  vk::Buffer norm1_w{}, norm1_b{}, norm2_w{}, norm2_b{};
  vk_nn::Linear qkv{}, proj{}, fc1{}, fc2{};
};

struct VisionOutputs {
  vk::Buffer merged{};
  std::array<vk::Buffer, 4> deepstack{};
};

VisionMerger load_vision_merger(vk::Context& ctx, const Safetensors& st, const std::string& pfx) {
  VisionMerger m;
  m.norm_width = static_cast<int>(st.at(pfx + "norm.weight").shape[0]);
  m.norm_w = vk_nn::upload_bf16(ctx, st, pfx + "norm.weight");
  m.norm_b = vk_nn::upload_bf16(ctx, st, pfx + "norm.bias");
  m.fc1 = vk_nn::Linear::load_bf16(ctx, st, pfx + "linear_fc1.weight", pfx + "linear_fc1.bias");
  m.fc2 = vk_nn::Linear::load_bf16(ctx, st, pfx + "linear_fc2.weight", pfx + "linear_fc2.bias");
  return m;
}

VisionBlock load_vision_block(vk::Context& ctx, const Safetensors& st, const std::string& pfx) {
  VisionBlock b;
  b.norm1_w = vk_nn::upload_bf16(ctx, st, pfx + "norm1.weight");
  b.norm1_b = vk_nn::upload_bf16(ctx, st, pfx + "norm1.bias");
  b.norm2_w = vk_nn::upload_bf16(ctx, st, pfx + "norm2.weight");
  b.norm2_b = vk_nn::upload_bf16(ctx, st, pfx + "norm2.bias");
  b.qkv = vk_nn::Linear::load_bf16(ctx, st, pfx + "attn.qkv.weight", pfx + "attn.qkv.bias");
  b.proj = vk_nn::Linear::load_bf16(ctx, st, pfx + "attn.proj.weight", pfx + "attn.proj.bias");
  b.fc1 = vk_nn::Linear::load_bf16(ctx, st, pfx + "mlp.linear_fc1.weight", pfx + "mlp.linear_fc1.bias");
  b.fc2 = vk_nn::Linear::load_bf16(ctx, st, pfx + "mlp.linear_fc2.weight", pfx + "mlp.linear_fc2.bias");
  return b;
}

void run_vision_merger(vk::Batch& b, vk_ops::Kernels& ops, vk::Arena& arena, const Config& cfg, const VisionMerger& m,
                       vk::BufferBinding x_patches, int patches, vk::BufferBinding dst_out) {
  auto sc = arena.scope();
  const int m2 = cfg.spatial_merge * cfg.spatial_merge;
  const int merged_rows = patches / m2;
  const int mcols = cfg.merged_cols();
  const int norm_rows = (m.norm_width == mcols) ? merged_rows : patches;
  const vk::BufferBinding normed = arena.alloc(std::size_t(merged_rows) * std::size_t(mcols) * sizeof(BF16));
  const vk::BufferBinding mid = arena.alloc(std::size_t(merged_rows) * std::size_t(m.fc1.out_features) * sizeof(BF16));
  const auto nw = vk_ops::whole(m.norm_w);
  const auto nb = vk_ops::whole(m.norm_b);
  ops.record_layernorm_bf16(b, x_patches, &nw, &nb, nullptr, nullptr, nullptr, nullptr, normed,
                            {norm_rows, m.norm_width, k_vision_eps});
  b.barrier();
  m.fc1.record(b, ops, normed, mid, merged_rows, &arena);
  b.barrier();
  ops.record_gelu_tanh_bf16(b, mid, std::size_t(merged_rows) * std::size_t(m.fc1.out_features));
  b.barrier();
  m.fc2.record(b, ops, mid, dst_out, merged_rows, &arena);
  b.barrier();
}

std::vector<VisionOutputs> run_vision_tower(vk::Context& ctx, vk_ops::Kernels& ops, const Safetensors& st,
                                            const Config& cfg, std::span<const VisionSpan> spans) {
  std::vector<VisionOutputs> outputs(spans.size());
  if (spans.empty()) return outputs;

  const std::string& vis = cfg.visual_root;
  const int vh = cfg.vision_hidden;
  const int vheads = cfg.vision_heads;
  const int vhd = cfg.vision_head_dim;
  const int vffn = cfg.vision_ffn;
  const int pcols = cfg.patch_cols();
  const int mcols = cfg.merged_cols();
  const int m2 = cfg.spatial_merge * cfg.spatial_merge;

  vk_nn::Linear patch_proj;
  VisionMerger final_merger;
  std::array<VisionMerger, 4> ds_mergers;
  std::vector<VisionBlock> vblocks;
  std::vector<float> pos_table_f32 = read_as<float>(st, vis + "pos_embed.weight");
  {
    auto up = ctx.batch_uploads();
    patch_proj = load_bf16_flat(ctx, st, vis + "patch_embed.proj.weight", vis + "patch_embed.proj.bias", vh, pcols);
    final_merger = load_vision_merger(ctx, st, vis + "merger.");
    for (int k = 0; k < cfg.deepstack_count; ++k) {
      ds_mergers[std::size_t(k)] =
          load_vision_merger(ctx, st, vis + "deepstack_merger_list." + std::to_string(k) + ".");
    }
    vblocks.reserve(std::size_t(cfg.vision_blocks));
    for (int bi = 0; bi < cfg.vision_blocks; ++bi) {
      vblocks.push_back(load_vision_block(ctx, st, vis + "blocks." + std::to_string(bi) + "."));
    }
  }

  for (std::size_t si = 0; si < spans.size(); ++si) {
    const VisionSpan& sp = spans[si];
    const int gh = sp.grid_h;
    const int gw = sp.grid_w;
    const int patches = gh * gw;
    const int merged_rows = patches / m2;
    const int dh = gh * cfg.patch_size;
    const int dw = gw * cfg.patch_size;
    const int p2 = cfg.patch_size * cfg.patch_size;

    std::vector<BF16> patch_bf16(std::size_t(patches) * std::size_t(pcols));
    std::vector<BF16> pos_bf16(std::size_t(patches) * std::size_t(vh));
    const int half_d = vhd / 2;
    const int quarter = half_d / 2;
    std::vector<float> rope_cs(std::size_t(patches) * std::size_t(half_d) * 2u);
    std::vector<double> inv_f(static_cast<std::size_t>(quarter));
    for (int k = 0; k < quarter; ++k) {
      inv_f[std::size_t(k)] = 1.0 / std::pow(k_vision_rope_theta, double(2 * k) / double(half_d));
    }

    for (int r = 0; r < patches; ++r) {
      int py = 0, px = 0;
      patch_yx(r, gw, cfg.spatial_merge, py, px);
      const int y0 = py * cfg.patch_size;
      const int x0 = px * cfg.patch_size;
      BF16* prow = patch_bf16.data() + std::size_t(r) * std::size_t(pcols);
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < cfg.patch_size; ++dy) {
          for (int dx = 0; dx < cfg.patch_size; ++dx) {
            const float v =
                (sample_rgb_bilinear(sp.pic.rgb, sp.pic.height, sp.pic.width, dh, dw, y0 + dy, x0 + dx, c) - 0.5f) *
                2.0f;
            const BF16 bv = host_dtype::float_to_bf16(v);
            for (int t = 0; t < cfg.temporal_patch; ++t) {
              prow[(c * cfg.temporal_patch + t) * p2 + dy * cfg.patch_size + dx] = bv;
            }
          }
        }
      }

      const double fy =
          (gh <= 1 || py == gh - 1) ? double(cfg.pos_grid - 1) : double(py) * double(cfg.pos_grid - 1) / double(gh - 1);
      const double fx =
          (gw <= 1 || px == gw - 1) ? double(cfg.pos_grid - 1) : double(px) * double(cfg.pos_grid - 1) / double(gw - 1);
      const int h0 = std::min(static_cast<int>(std::floor(fy)), cfg.pos_grid - 1);
      const int h1 = std::min(h0 + 1, cfg.pos_grid - 1);
      const int w0 = std::min(static_cast<int>(std::floor(fx)), cfg.pos_grid - 1);
      const int w1 = std::min(w0 + 1, cfg.pos_grid - 1);
      const double fdh = fy - double(h0);
      const double fdw = fx - double(w0);
      const float wt00 = float((1.0 - fdh) * (1.0 - fdw));
      const float wt01 = float((1.0 - fdh) * fdw);
      const float wt10 = float(fdh * (1.0 - fdw));
      const float wt11 = float(fdh * fdw);
      const float* p00 = pos_table_f32.data() + std::size_t(h0 * cfg.pos_grid + w0) * vh;
      const float* p01 = pos_table_f32.data() + std::size_t(h0 * cfg.pos_grid + w1) * vh;
      const float* p10 = pos_table_f32.data() + std::size_t(h1 * cfg.pos_grid + w0) * vh;
      const float* p11 = pos_table_f32.data() + std::size_t(h1 * cfg.pos_grid + w1) * vh;
      BF16* dst_pos = pos_bf16.data() + std::size_t(r) * vh;
      for (int c = 0; c < vh; ++c) {
        dst_pos[c] = host_dtype::float_to_bf16(wt00 * p00[c] + wt01 * p01[c] + wt10 * p10[c] + wt11 * p11[c]);
      }

      float* rdst = rope_cs.data() + std::size_t(r) * std::size_t(half_d) * 2u;
      for (int j = 0; j < half_d; ++j) {
        const int k = (j < quarter) ? j : (j - quarter);
        const double ang = double(j < quarter ? py : px) * inv_f[std::size_t(k)];
        rdst[j * 2] = float(std::cos(ang));
        rdst[j * 2 + 1] = float(std::sin(ang));
      }
    }

    vk::Buffer d_patch(ctx, patch_bf16.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    vk::Buffer d_pos(ctx, pos_bf16.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    vk::Buffer d_rope(ctx, rope_cs.size() * sizeof(float), vk::MemoryUsage::device_local);
    {
      auto up = ctx.batch_uploads();
      d_patch.upload(ctx, patch_bf16.data(), patch_bf16.size() * sizeof(BF16));
      d_pos.upload(ctx, pos_bf16.data(), pos_bf16.size() * sizeof(BF16));
      d_rope.upload(ctx, rope_cs.data(), rope_cs.size() * sizeof(float));
    }

    const std::size_t al = ctx.info().min_storage_buffer_align;
    const std::size_t x_b = round_up(std::size_t(patches) * std::size_t(vh) * sizeof(BF16), al);
    const std::size_t qkv_b = round_up(std::size_t(patches) * 3u * std::size_t(vh) * sizeof(BF16), al);
    const std::size_t mlp_b = round_up(std::size_t(patches) * std::size_t(vffn) * sizeof(BF16), al);
    const std::size_t merge_b = round_up(std::size_t(merged_rows) * std::size_t(mcols) * sizeof(BF16), al);
    vk::Arena arena(ctx, x_b * 8u + qkv_b + mlp_b + merge_b * 3u + al * 16u, vk::MemoryUsage::device_local);

    const std::size_t out_bytes = std::size_t(merged_rows) * std::size_t(cfg.hidden) * sizeof(BF16);
    outputs[si].merged = vk::Buffer(ctx, out_bytes, vk::MemoryUsage::device_local);
    for (int k = 0; k < cfg.deepstack_count; ++k) {
      outputs[si].deepstack[std::size_t(k)] = vk::Buffer(ctx, out_bytes, vk::MemoryUsage::device_local);
    }

    const vk::BufferBinding x = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
    const vk::BufferBinding rope_b = vk_ops::whole(d_rope);
    {
      vk::Batch b(ctx);
      patch_proj.record(b, ops, vk_ops::whole(d_patch), x, patches, &arena);
      b.barrier();
      ops.record_add_bf16(b, x, vk_ops::whole(d_pos), std::size_t(patches) * std::size_t(vh));
      b.submit();
    }

    for (int bi = 0; bi < cfg.vision_blocks; ++bi) {
      const VisionBlock& blk = vblocks[std::size_t(bi)];
      vk::Batch b(ctx);
      {
        auto sc = arena.scope();
        const vk::BufferBinding u = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding qkv = arena.alloc(std::size_t(patches) * 3u * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding q = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding k = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding v = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding ao = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding po = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const auto n1w = vk_ops::whole(blk.norm1_w);
        const auto n1b = vk_ops::whole(blk.norm1_b);
        ops.record_layernorm_bf16(b, x, &n1w, &n1b, nullptr, nullptr, nullptr, nullptr, u, {patches, vh, k_vision_eps});
        b.barrier();
        blk.qkv.record(b, ops, u, qkv, patches, &arena);
        b.barrier();
        vk_ops::QkvSplitParams qsp{};
        qsp.rows = patches;
        qsp.heads = vheads;
        qsp.kv_heads = vheads;
        qsp.head_dim = vhd;
        qsp.rot_pairs = half_d;
        qsp.apply_rope = true;
        qsp.rope_interleaved = false;
        ops.record_qkv_split_bf16(b, qkv, &rope_b, q, k, v, qsp);
        b.barrier();
        ops.record_attn_bf16(b, q, k, v, ao, {patches, patches, vheads, vheads, vhd, 0.0f, false});
        b.barrier();
        blk.proj.record(b, ops, ao, po, patches, &arena);
        b.barrier();
        ops.record_add_bf16(b, x, po, std::size_t(patches) * std::size_t(vh));
        b.barrier();
      }
      {
        auto sc = arena.scope();
        const vk::BufferBinding u = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const vk::BufferBinding mid = arena.alloc(std::size_t(patches) * std::size_t(vffn) * sizeof(BF16));
        const vk::BufferBinding po = arena.alloc(std::size_t(patches) * std::size_t(vh) * sizeof(BF16));
        const auto n2w = vk_ops::whole(blk.norm2_w);
        const auto n2b = vk_ops::whole(blk.norm2_b);
        ops.record_layernorm_bf16(b, x, &n2w, &n2b, nullptr, nullptr, nullptr, nullptr, u, {patches, vh, k_vision_eps});
        b.barrier();
        blk.fc1.record(b, ops, u, mid, patches, &arena);
        b.barrier();
        ops.record_gelu_tanh_bf16(b, mid, std::size_t(patches) * std::size_t(vffn));
        b.barrier();
        blk.fc2.record(b, ops, mid, po, patches, &arena);
        b.barrier();
        ops.record_add_bf16(b, x, po, std::size_t(patches) * std::size_t(vh));
        b.barrier();
      }
      for (int dk = 0; dk < cfg.deepstack_count; ++dk) {
        if (bi == cfg.deepstack_blocks[std::size_t(dk)]) {
          run_vision_merger(b, ops, arena, cfg, ds_mergers[std::size_t(dk)], x, patches,
                            vk_ops::whole(outputs[si].deepstack[std::size_t(dk)]));
        }
      }
      b.submit();
    }

    {
      vk::Batch b(ctx);
      run_vision_merger(b, ops, arena, cfg, final_merger, x, patches, vk_ops::whole(outputs[si].merged));
      b.submit();
    }
  }
  return outputs;
}

std::vector<float> build_mrope_cs(std::span<const float> positions, int rows, const Config& cfg) {
  const int pairs = cfg.head_dim / 2;
  if (rows <= 0 || pairs <= 0) return {};
  std::vector<float> inv_freq(static_cast<std::size_t>(pairs));
  for (int j = 0; j < pairs; ++j) {
    inv_freq[std::size_t(j)] = 1.0f / std::pow(cfg.rope_theta, float(2 * j) / float(cfg.head_dim));
  }
  const int s0 = cfg.mrope_section[0];
  const int s1 = cfg.mrope_section[1];
  const int s2 = cfg.mrope_section[2];
  const int h_lim = s1 * 3;
  const int w_lim = s2 * 3;

  std::vector<float> out(std::size_t(rows) * std::size_t(pairs) * 2u);
  for (int r = 0; r < rows; ++r) {
    const float t_pos = positions[std::size_t(r)];
    const float h_pos = positions[std::size_t(rows) + std::size_t(r)];
    const float w_pos = positions[std::size_t(2) * std::size_t(rows) + std::size_t(r)];
    float* dst = out.data() + std::size_t(r) * std::size_t(pairs) * 2u;
    for (int j = 0; j < pairs; ++j) {
      float pos = t_pos;
      if (cfg.mrope_interleaved) {
        pos = (j < h_lim && (j % 3) == 1) ? h_pos : (j < w_lim && (j % 3) == 2) ? w_pos : t_pos;
      } else {
        pos = (j < s0) ? t_pos : (j < s0 + s1) ? h_pos : w_pos;
      }
      const double ang = double(inv_freq[std::size_t(j)]) * double(pos);
      dst[j * 2] = static_cast<float>(std::cos(ang));
      dst[j * 2 + 1] = static_cast<float>(std::sin(ang));
    }
  }
  return out;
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

  const bool has_qkv_bias = st.has(l0 + "self_attn.q_proj.bias") || st.has(l0 + "self_attn.qkv_proj.bias");
  if (!cfg.has_qk_norm && has_qkv_bias) {
    cfg.rope_theta = 1e6f;
    cfg.mrope_section = {16, 24, 24};
    cfg.mrope_interleaved = false;
  } else {
    cfg.mrope_section = {24, 20, 20};
    cfg.mrope_interleaved = true;
  }
  if (const auto it = meta.find("rope_theta"); it != meta.end() && !it->second.empty()) {
    cfg.rope_theta = std::stof(it->second);
  }

  cfg.visual_root = st.has("model.visual.patch_embed.proj.weight") ? "model.visual." : "visual.";
  if (st.has(cfg.visual_root + "patch_embed.proj.weight") &&
      st.has(cfg.visual_root + "blocks.0.mlp.linear_fc1.weight")) {
    const TensorView& pv = st.at(cfg.visual_root + "patch_embed.proj.weight");
    if (pv.shape.size() == 5) {
      cfg.vision_hidden = static_cast<int>(pv.shape[0]);
      cfg.temporal_patch = static_cast<int>(pv.shape[2]);
      cfg.patch_size = static_cast<int>(pv.shape[3]);
      while (st.has(cfg.visual_root + "blocks." + std::to_string(cfg.vision_blocks) + ".attn.qkv.weight")) {
        ++cfg.vision_blocks;
      }
      cfg.vision_ffn = static_cast<int>(st.at(cfg.visual_root + "blocks.0.mlp.linear_fc1.weight").shape[0]);
      if (st.has(cfg.visual_root + "pos_embed.weight")) {
        cfg.pos_grid =
            static_cast<int>(std::lround(std::sqrt(double(st.at(cfg.visual_root + "pos_embed.weight").shape[0]))));
      }
      if (st.has(cfg.visual_root + "merger.linear_fc1.weight") && cfg.vision_hidden > 0) {
        const int mcols = static_cast<int>(st.at(cfg.visual_root + "merger.linear_fc1.weight").shape[0]);
        if (mcols >= cfg.vision_hidden) {
          cfg.spatial_merge = static_cast<int>(std::lround(std::sqrt(double(mcols) / double(cfg.vision_hidden))));
        }
      }
      while (cfg.deepstack_count < 4 &&
             st.has(cfg.visual_root + "deepstack_merger_list." + std::to_string(cfg.deepstack_count) +
                    ".linear_fc1.weight")) {
        ++cfg.deepstack_count;
      }
      if (cfg.deepstack_count == 3) {
        cfg.deepstack_blocks = (cfg.vision_blocks == 24) ? std::array<int, 4>{5, 11, 17, 0}
                                                         : std::array<int, 4>{8, 16, 24, 0};
      }
      cfg.vision_heads = 16;
      cfg.vision_head_dim = cfg.vision_hidden / cfg.vision_heads;
    }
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
  auto up = ctx.batch_uploads();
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
    enc.embed_tokens_ = vk_nn::upload_bf16(ctx, st, enc.cfg_.lm_root + "embed_tokens.weight");
  }
  if (enc.cfg_.has_final_norm && st.has(enc.cfg_.lm_root + "norm.weight")) {
    enc.final_norm_ = vk_nn::upload_bf16(ctx, st, enc.cfg_.lm_root + "norm.weight");
  }

  if (enc.cfg_.fused_qkv) {
    enc.file_ = std::move(st_ptr);
    return enc;
  }

  if (enc.cfg_.embed_i8 || enc.cfg_.has_vision()) {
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
      b.barrier();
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
    const std::size_t al = ctx.info().min_storage_buffer_align;
    const int q_dim = cfg_.q_heads * cfg_.head_dim;
    const std::size_t max_k = std::size_t(std::max({cfg_.hidden, q_dim, cfg_.intermediate}));
    const std::size_t max_w4_ws =
        cfg_.is_w4a4 ? (round_up(std::size_t(seq_len) * max_k * sizeof(float), al) +
                        round_up(std::size_t(seq_len) * 256u * sizeof(BF16), al) + al * 4u)
                     : 0u;
    vk::Arena stream_arena(ctx, streamed_layer_scratch_bytes(cfg_, seq_len, al, max_w4_ws, !cfg_.is_w4a4),
                           vk::MemoryUsage::device_local);
    for (int i = 0; i < cfg_.layers; ++i) {
      const std::string prefix = cfg_.lm_root + "layers." + std::to_string(i) + ".";
      if (cfg_.is_w4a4) {
        const auto blk = load_w4_block(ctx, *file_, prefix, cfg_);
        const std::size_t need =
            streamed_layer_scratch_bytes(cfg_, seq_len, al,
                                         std::max({blk.qkv_proj.scratch_bytes(seq_len, al),
                                                   blk.o_proj.scratch_bytes(seq_len, al),
                                                   blk.gate_up_proj.scratch_bytes(seq_len, al),
                                                   blk.down_proj.scratch_bytes(seq_len, al)}),
                                         false);
        if (stream_arena.capacity() < need) {
          stream_arena = vk::Arena(ctx, need, vk::MemoryUsage::device_local);
        }
        run_streamed_w4_layer(ctx, ops, cfg_, blk, stream_arena, hidden_buf, seq_len, base_pos, kv_cache, i);
      } else {
        const auto blk = load_fused_block(ctx, *file_, prefix, cfg_);
        run_streamed_fused_layer(ctx, ops, cfg_, blk, stream_arena, hidden_buf, seq_len, base_pos, kv_cache, i);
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
    for (int i = 0; i < static_cast<int>(blocks_.size()); ++i) {
      vk::Batch batch(ctx);
      blocks_[std::size_t(i)].record(batch, ops, arena, vk_ops::whole(hidden_buf), seq_len, base_pos, kv_cache, i);
      batch.submit();
    }
    if (cfg_.has_final_norm && final_norm_.valid()) {
      vk::Batch batch(ctx);
      auto scope = arena.scope();
      const vk::BufferBinding norm_tmp = arena.alloc(h_bytes);
      const vk::BufferBinding fnw = vk_ops::whole(final_norm_);
      ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &fnw, nullptr, nullptr, nullptr, nullptr, norm_tmp,
                              seq_len, cfg_.hidden, cfg_.rms_eps);
      batch.barrier();
      batch.copy_buffer(norm_tmp, vk_ops::whole(hidden_buf), h_bytes);
      batch.submit();
    }
  }
  if (kv_cache) kv_cache->advance(seq_len);

  std::vector<BF16> out(std::size_t(seq_len) * std::size_t(cfg_.hidden));
  hidden_buf.download(ctx, out.data(), h_bytes);
  return out;
}

MultimodalOutput Encoder::encode_multimodal(vk::Context& ctx, vk_ops::Kernels& ops,
                                            const text_encoder::Tokenizer& tokenizer, std::span<const Picture> sheets,
                                            std::string_view prompt, std::string_view picture_label) const {
  if (sheets.empty() || !cfg_.has_vision() || !file_) {
    const std::vector<std::int32_t> ids = tokenizer.encode(prompt);
    MultimodalOutput out;
    out.states = encode(ctx, ops, ids);
    out.tags.assign(ids.size(), 1u);
    return out;
  }

  std::vector<std::int32_t> ids;
  std::vector<std::uint8_t> tags;
  std::vector<VisionSpan> spans;
  spans.reserve(sheets.size());

  const std::int32_t vs_id = tokenizer.special_id("<|vision_start|>");
  const std::int32_t ve_id = tokenizer.special_id("<|vision_end|>");
  auto append_txt = [&](std::string_view txt) {
    if (txt.empty()) return;
    const auto tids = tokenizer.encode(txt);
    ids.insert(ids.end(), tids.begin(), tids.end());
    tags.insert(tags.end(), tids.size(), 1u);
  };

  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const Picture& pic = sheets[i];
    if (!pic.rgb || pic.height <= 0 || pic.width <= 0) {
      throw std::invalid_argument("qwen3vl_vk: invalid sheet picture in encode_multimodal");
    }
    std::string label(picture_label);
    const int idx = (pic.label_index > 0) ? pic.label_index : static_cast<int>(i + 1);
    if (const std::size_t at = label.find("%d"); at != std::string::npos) {
      label.replace(at, 2, std::to_string(idx));
    }
    append_txt(label);
    const auto [hb, wb] = smart_resize_vision(pic.height, pic.width, cfg_.patch_size, cfg_.spatial_merge);
    const int gh = hb / cfg_.patch_size;
    const int gw = wb / cfg_.patch_size;
    const int count = (gh / cfg_.spatial_merge) * (gw / cfg_.spatial_merge);
    ids.push_back(vs_id);
    tags.push_back(0u);
    const int start = static_cast<int>(ids.size());
    ids.resize(std::size_t(start) + std::size_t(count), 0);
    tags.resize(std::size_t(start) + std::size_t(count), 0u);
    spans.push_back({start, count, gh, gw, pic});
    ids.push_back(ve_id);
    tags.push_back(0u);
  }
  append_txt(prompt);

  const int seq_len = static_cast<int>(ids.size());
  if (seq_len == 0) return {};

  std::vector<float> positions(std::size_t(3) * std::size_t(seq_len), 0.0f);
  auto pos_at = [&](int axis, int r) -> float& { return positions[std::size_t(axis) * std::size_t(seq_len) + r]; };
  for (int r = 0; r < spans[0].token_start; ++r) {
    const float p = float(r);
    pos_at(0, r) = pos_at(1, r) = pos_at(2, r) = p;
  }
  float offset = 0.0f;
  for (std::size_t s = 0; s < spans.size(); ++s) {
    const VisionSpan& sp = spans[s];
    const int mh = sp.grid_h / cfg_.spatial_merge;
    const int mw = sp.grid_w / cfg_.spatial_merge;
    const int len_max = std::max({1, mh, mw});
    const float p0 = float(sp.token_start) + offset;
    for (int k = 0; k < sp.merged_count; ++k) pos_at(0, sp.token_start + k) = p0;
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        const int idx = sp.token_start + r * mw + c;
        pos_at(1, idx) = p0 + float(r);
        pos_at(2, idx) = p0 + float(c);
      }
    }
    const int end_local = sp.token_start + sp.merged_count;
    const float start_next = float(len_max + sp.token_start) + offset;
    const int next_end = (s + 1 < spans.size()) ? spans[s + 1].token_start : seq_len;
    for (int r = end_local; r < next_end; ++r) {
      const float p = start_next + float(r - end_local);
      pos_at(0, r) = pos_at(1, r) = pos_at(2, r) = p;
    }
    offset += float(len_max - sp.merged_count);
  }

  const std::vector<float> mrope_cs = build_mrope_cs(positions, seq_len, cfg_);
  const vk::Buffer d_mrope = vk_nn::upload_f32_vec(ctx, mrope_cs);
  const vk::BufferBinding mrope_b = vk_ops::whole(d_mrope);

  const std::vector<VisionOutputs> vis_outs = run_vision_tower(ctx, ops, *file_, cfg_, spans);

  const std::size_t h_bytes = std::size_t(seq_len) * std::size_t(cfg_.hidden) * sizeof(BF16);
  vk::Buffer hidden_buf(ctx, h_bytes, vk::MemoryUsage::device_local);

  if (cfg_.embed_i8) {
    const auto emb_rows =
        gather_embed_rows_i8(*file_, cfg_.lm_root + "embed_tokens.weight", embed_scales_, cfg_.vocab, cfg_.hidden, ids);
    hidden_buf.upload(ctx, emb_rows.data(), h_bytes);
    if (cfg_.embed_convrot && (cfg_.hidden % 256) == 0) {
      vk::Buffer rot_buf(ctx, h_bytes, vk::MemoryUsage::device_local);
      vk::Batch b(ctx);
      ops.record_convrot256_bf16(b, vk_ops::whole(hidden_buf), vk_ops::whole(rot_buf), seq_len, cfg_.hidden);
      b.barrier();
      b.copy_buffer(vk_ops::whole(rot_buf), vk_ops::whole(hidden_buf), h_bytes);
      b.submit();
    }
  } else {
    vk::Buffer ids_buf(ctx, ids.size() * sizeof(std::int32_t), vk::MemoryUsage::device_local);
    ids_buf.upload(ctx, ids.data(), ids.size() * sizeof(std::int32_t));
    vk::Batch b(ctx);
    ops.record_embed_bf16(b, vk_ops::whole(ids_buf), vk_ops::whole(embed_tokens_), vk_ops::whole(hidden_buf), seq_len,
                          cfg_.hidden, cfg_.vocab);
    b.submit();
  }

  {
    vk::Batch b(ctx);
    for (std::size_t s = 0; s < spans.size(); ++s) {
      const std::size_t off_b = std::size_t(spans[s].token_start) * std::size_t(cfg_.hidden) * sizeof(BF16);
      const std::size_t sz_b = std::size_t(spans[s].merged_count) * std::size_t(cfg_.hidden) * sizeof(BF16);
      b.copy_buffer(vk_ops::whole(vis_outs[s].merged), {&hidden_buf, off_b, sz_b}, sz_b);
    }
    b.submit();
  }

  auto inject_deepstack = [&](int layer_idx) {
    if (layer_idx >= cfg_.deepstack_count) return;
    vk::Batch b(ctx);
    for (std::size_t s = 0; s < spans.size(); ++s) {
      const std::size_t off_b = std::size_t(spans[s].token_start) * std::size_t(cfg_.hidden) * sizeof(BF16);
      const std::size_t elems = std::size_t(spans[s].merged_count) * std::size_t(cfg_.hidden);
      ops.record_add_bf16(b, {&hidden_buf, off_b, elems * sizeof(BF16)},
                          vk_ops::whole(vis_outs[s].deepstack[std::size_t(layer_idx)]), elems);
    }
    b.submit();
  };

  if (cfg_.fused_qkv) {
    const std::size_t al = ctx.info().min_storage_buffer_align;
    const int q_dim = cfg_.q_heads * cfg_.head_dim;
    const std::size_t max_k = std::size_t(std::max({cfg_.hidden, q_dim, cfg_.intermediate}));
    const std::size_t max_w4_ws =
        cfg_.is_w4a4 ? (round_up(std::size_t(seq_len) * max_k * sizeof(float), al) +
                        round_up(std::size_t(seq_len) * 256u * sizeof(BF16), al) + al * 4u)
                     : 0u;
    vk::Arena stream_arena(ctx, streamed_layer_scratch_bytes(cfg_, seq_len, al, max_w4_ws, !cfg_.is_w4a4),
                           vk::MemoryUsage::device_local);
    for (int i = 0; i < cfg_.layers; ++i) {
      const std::string prefix = cfg_.lm_root + "layers." + std::to_string(i) + ".";
      if (cfg_.is_w4a4) {
        const auto blk = load_w4_block(ctx, *file_, prefix, cfg_);
        const std::size_t need =
            streamed_layer_scratch_bytes(cfg_, seq_len, al,
                                         std::max({blk.qkv_proj.scratch_bytes(seq_len, al),
                                                   blk.o_proj.scratch_bytes(seq_len, al),
                                                   blk.gate_up_proj.scratch_bytes(seq_len, al),
                                                   blk.down_proj.scratch_bytes(seq_len, al)}),
                                         false);
        if (stream_arena.capacity() < need) {
          stream_arena = vk::Arena(ctx, need, vk::MemoryUsage::device_local);
        }
        run_streamed_w4_layer(ctx, ops, cfg_, blk, stream_arena, hidden_buf, seq_len, 0, nullptr, i, &mrope_b);
      } else {
        const auto blk = load_fused_block(ctx, *file_, prefix, cfg_);
        run_streamed_fused_layer(ctx, ops, cfg_, blk, stream_arena, hidden_buf, seq_len, 0, nullptr, i, &mrope_b);
      }
      inject_deepstack(i);
    }
    if (cfg_.has_final_norm && final_norm_.valid()) {
      vk::Buffer norm_tmp(ctx, h_bytes, vk::MemoryUsage::device_local);
      vk::Batch batch(ctx);
      const vk::BufferBinding fnw = vk_ops::whole(final_norm_);
      ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &fnw, nullptr, nullptr, nullptr, nullptr,
                              vk_ops::whole(norm_tmp), seq_len, cfg_.hidden, cfg_.rms_eps);
      batch.barrier();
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
    for (int i = 0; i < static_cast<int>(blocks_.size()); ++i) {
      vk::Batch batch(ctx);
      blocks_[std::size_t(i)].record(batch, ops, arena, vk_ops::whole(hidden_buf), seq_len, 0, nullptr, i, nullptr,
                                     &mrope_b);
      batch.submit();
      inject_deepstack(i);
    }
    if (cfg_.has_final_norm && final_norm_.valid()) {
      vk::Batch batch(ctx);
      auto scope = arena.scope();
      const vk::BufferBinding norm_tmp = arena.alloc(h_bytes);
      const vk::BufferBinding fnw = vk_ops::whole(final_norm_);
      ops.record_rmsnorm_bf16(batch, vk_ops::whole(hidden_buf), &fnw, nullptr, nullptr, nullptr, nullptr, norm_tmp,
                              seq_len, cfg_.hidden, cfg_.rms_eps);
      batch.barrier();
      batch.copy_buffer(norm_tmp, vk_ops::whole(hidden_buf), h_bytes);
      batch.submit();
    }
  }

  MultimodalOutput out;
  out.states.resize(std::size_t(seq_len) * std::size_t(cfg_.hidden));
  hidden_buf.download(ctx, out.states.data(), h_bytes);
  out.tags = std::move(tags);
  return out;
}

}

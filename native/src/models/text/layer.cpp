#include "models/text/layer.h"

#include "kernels/flash/flash.h"
#include "models/text/config.h"

#include <algorithm>

namespace h3::text_encoder {
namespace {

constexpr auto int8 = linear::Format::int8;
constexpr auto base = linear::Path::base;

linear::Weight resolve_weight(const linear::Weight& w, std::int8_t*, cudaStream_t) { return w; }

linear::Weight resolve_weight(const W4Linear& w, std::int8_t* unpack, cudaStream_t stream) {
  unpack_w4_to_i8(w.codes, w.params, w.rows, w.cols, unpack, stream);
  return {.codes = unpack, .scale = w.scale, .rows = w.rows, .cols = w.cols};
}

template <class WeightT>
void project(const __nv_bfloat16* x, int rows, const WeightT& w, const Scratch& s, __nv_bfloat16* y, cudaStream_t stream) {
  const linear::Weight iw = resolve_weight(w, s.w_unpack, stream);
  linear::multiply(int8, base, linear::quantize(int8, base, linear::Input::plain, x, rows, iw.cols, s.coded, stream), iw, y, stream);
}

template <class WeightT>
void project_swiglu(const __nv_bfloat16* x, int rows, const WeightT& w, const Scratch& s, __nv_bfloat16* y, cudaStream_t stream) {
  const linear::Weight iw = resolve_weight(w, s.w_unpack, stream);
  linear::multiply_swiglu(int8, base, linear::quantize(int8, base, linear::Input::plain, x, rows, iw.cols, s.coded, stream), iw, y, stream);
}

void attend_common(int kv_slot_index, int real_index, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, const Rows& r,
                   const Scratch& s, cudaStream_t stream) {
  const std::size_t kv_layer = std::size_t(2) * kv_heads * r.cached_rows * head_dim;
  __nv_bfloat16* cache = s.prefix_kv + std::size_t(kv_slot_index) * kv_layer;
  const auto at_row = [&](int row) {
    __nv_bfloat16* q = s.qkv + std::size_t(row) * qkv_rows;
    return flash::Args{.q = q, .k = q + q_heads * head_dim, .v = q + (q_heads + kv_heads) * head_dim, .row_stride = qkv_rows,
                       .head_stride = head_dim, .q_heads = q_heads, .kv_heads = kv_heads, .head_dim = head_dim,
                       .norm = flash::Norm::rms_weight, .q_norm = q_norm, .k_norm = k_norm, .eps = eps,
                       .rope = r.rope + std::size_t(row) * (head_dim / 2), .rope_pairs = head_dim / 2, .mask = flash::Mask::causal,
                       .out = s.attn + std::size_t(row) * q_heads * head_dim};
  };
  if (r.prefix_rows > 0) {
    flash::Args p = at_row(0);
    p.rows = r.prefix_rows;
    p.kv_out = cache;
    flash::attend(p, stream);
  }
  flash::Args c = at_row(r.prefix_rows);
  c.rows = r.rows - r.prefix_rows;
  c.segments = r.segments;
  c.segment_count = r.clips;
  c.prefix = cache;
  c.prefix_rows = r.cached_rows;
  flash::attend(c, stream);

  if (s.capture && (real_index == 24 || real_index == 40)) {
    if (float* dst = (real_index == 24) ? s.capture->l24 : s.capture->l40) {
      const __nv_bfloat16* clip_qkv = s.qkv + std::size_t(r.prefix_rows) * qkv_rows;
      reduce_prompt_attn(clip_qkv, cache, r.cached_rows, s.capture->clip_rows, s.capture->prompt_begin, dst, stream);
    }
  }
}

template <class LayerT>
void run_layer_budgeted_impl(int index, const LayerT& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                             const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                             cudaStream_t stream) {
  const int a_step = std::max(attn_chunk, 1);
  const int m_step = std::max(mlp_chunk_rows, 1);

  const linear::Weight iqkv = resolve_weight(w.qkv, attn_s.w_unpack, stream);
  for (int begin = 0; begin < r.rows; begin += a_step) {
    const int n = std::min(a_step, r.rows - begin);
    rms_norm_bf16(attn_s.h + std::size_t(begin) * hidden, w.ln1, n, eps, attn_s.normed, stream);
    linear::multiply(int8, base, linear::quantize(int8, base, linear::Input::plain, attn_s.normed, n, iqkv.cols, attn_s.coded, stream),
                     iqkv, attn_s.qkv + std::size_t(begin) * qkv_rows, stream);
  }

  attend_common(is_single_kv_slot ? 0 : index, index, w.q_norm, w.k_norm, r, attn_s, stream);

  const linear::Weight io = resolve_weight(w.o, attn_s.w_unpack, stream);
  for (int begin = 0; begin < r.rows; begin += a_step) {
    const int n = std::min(a_step, r.rows - begin);
    linear::multiply(int8, base,
                     linear::quantize(int8, base, linear::Input::plain, attn_s.attn + std::size_t(begin) * q_heads * head_dim,
                                      n, io.cols, attn_s.coded, stream),
                     io, attn_s.out, stream);
    add_residual(attn_s.h + std::size_t(begin) * hidden, attn_s.out, std::size_t(n) * hidden, stream);
  }

  for (int begin = 0; begin < r.rows; begin += m_step) {
    const int n = std::min(m_step, r.rows - begin);
    rms_norm_bf16(gate_s.h + std::size_t(begin) * hidden, w.ln2, n, eps, gate_s.normed, stream);
    project_swiglu(gate_s.normed, n, w.gate_up, gate_s, gate_s.gate_up, stream);
    project(gate_s.gate_up, n, w.down, down_s, down_s.out, stream);
    add_residual(down_s.h + std::size_t(begin) * hidden, down_s.out, std::size_t(n) * hidden, stream);
  }
}

}

void run_layer_budgeted(int index, const Layer& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                        const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot, cudaStream_t stream) {
  run_layer_budgeted_impl(index, w, r, attn_s, gate_s, down_s, attn_chunk, mlp_chunk_rows, is_single_kv_slot, stream);
}

void run_layer_w4_budgeted(int index, const LayerW4& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                           const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot, cudaStream_t stream) {
  run_layer_budgeted_impl(index, w, r, attn_s, gate_s, down_s, attn_chunk, mlp_chunk_rows, is_single_kv_slot, stream);
}

void run_layer_nvfp4_budgeted(int index, const LayerNvfp4& w, const Rows& r, const Scratch& attn_s,
                              const Scratch& mlp_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                              cudaStream_t stream) {
  const int a_step = std::max(attn_chunk, 1);
  const int m_step = std::max(mlp_chunk_rows, 1);
  constexpr int q = q_heads * head_dim, kv = kv_heads * head_dim;

  auto unpack = [&](const Nvfp4Linear& lin, __nv_bfloat16* dst) -> linear::Weight {
    unpack_nvfp4_to_bf16(lin.codes, lin.block_scale, lin.scale_2, lin.rows, lin.cols, dst, stream);
    return {.codes = dst, .rows = lin.rows, .cols = lin.cols};
  };

  unpack(w.q, attn_s.w_unpack_bf16);
  unpack(w.k, attn_s.w_unpack_bf16 + std::size_t(q) * hidden);
  unpack(w.v, attn_s.w_unpack_bf16 + std::size_t(q + kv) * hidden);
  const linear::Weight qkv_w{.codes = attn_s.w_unpack_bf16, .rows = qkv_rows, .cols = hidden};
  for (int begin = 0; begin < r.rows; begin += a_step) {
    const int n = std::min(a_step, r.rows - begin);
    rms_norm_bf16(attn_s.h + std::size_t(begin) * hidden, w.ln1, n, eps, attn_s.normed, stream);
    linear::bf16::multiply({attn_s.normed, nullptr, n, hidden}, qkv_w, attn_s.qkv + std::size_t(begin) * qkv_rows, stream);
  }

  attend_common(is_single_kv_slot ? 0 : index, index, w.q_norm, w.k_norm, r, attn_s, stream);

  const linear::Weight o_w = unpack(w.o, attn_s.w_unpack_bf16);
  if (w.o.pre_quant_scale) scale_rows_bf16(attn_s.attn, w.o.pre_quant_scale, r.rows, q, stream);
  for (int begin = 0; begin < r.rows; begin += a_step) {
    const int n = std::min(a_step, r.rows - begin);
    linear::bf16::multiply({attn_s.attn + std::size_t(begin) * q, nullptr, n, q}, o_w, attn_s.out, stream);
    add_residual(attn_s.h + std::size_t(begin) * hidden, attn_s.out, std::size_t(n) * hidden, stream);
  }

  for (int begin = 0; begin < r.rows; begin += m_step) {
    const int n = std::min(m_step, r.rows - begin);
    rms_norm_bf16(mlp_s.h + std::size_t(begin) * hidden, w.ln2, n, eps, mlp_s.normed, stream);
    const linear::Weight gate_w = unpack(w.gate, mlp_s.w_unpack_bf16);
    linear::bf16::multiply({mlp_s.normed, nullptr, n, hidden}, gate_w, mlp_s.gate_up, stream);
    const linear::Weight up_w = unpack(w.up, mlp_s.w_unpack_bf16);
    linear::bf16::multiply({mlp_s.normed, nullptr, n, hidden}, up_w, mlp_s.up, stream);
    swiglu_bf16(mlp_s.gate_up, mlp_s.up, w.down.pre_quant_scale, n, ffn, stream);
    const linear::Weight down_w = unpack(w.down, mlp_s.w_unpack_bf16);
    linear::bf16::multiply({mlp_s.gate_up, nullptr, n, ffn}, down_w, mlp_s.out, stream);
    add_residual(mlp_s.h + std::size_t(begin) * hidden, mlp_s.out, std::size_t(n) * hidden, stream);
  }
}

void run_layer(int index, const Layer& w, const Rows& r, const Scratch& s, cudaStream_t stream) {
  run_layer_budgeted_impl(index, w, r, s, s, s, std::max(r.rows, 1), mlp_chunk, false, stream);
}

}

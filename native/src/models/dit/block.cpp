// One DiT block on engine rows [0, active_rows): modulate, qkv, plan, attend, finish, out, gate; modulate, MLP, gate.
// Also the linear layer and the MLP the token refiner runs the same way.
#include "models/dit/model.h"
#include "core/math.h"
#include "core/perf.h"

#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cstdint>

namespace h3::model {
namespace {

// Ranges are sorted by begin and a block that skips rows skips the reusable tail, which starts on a segment
// boundary, so the ranges it touches are a prefix and none straddles the cut.
int count_ranges(const Modulation& mod, int rows) {
  return int(std::count_if(mod.ranges.begin(), mod.ranges.end(), [&](const norm::Range& range) { return range.begin < rows; }));
}

void write_norm(const linear::Norm& norm, __nv_bfloat16* h, __nv_bfloat16* out, cudaStream_t stream) {
  if (norm.residual) norm::gate(h, norm.residual->y, norm.residual->gate, norm.stride, norm.ranges, norm.count, hidden, stream);
  norm::modulate(h, norm.weight, norm.eps, norm.shift, norm.scale, norm.stride, norm.ranges, norm.count, hidden, out, stream);
}

bool can_swiglu(linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2) {
  return linear::is_quantized(format) && fc1.rows == 2 * fc2.cols && fc2.cols % 128 == 0;
}

// Fused FC1 DualSwiGLU -> FC2 quantize in one pass (eliminates [M, ffn] BF16 roundtrip for g=128/r=64 and g=256/r=32).
linear::Coded run_fc1_swiglu(linear::Format format, linear::Path path, const linear::Coded& fc1_in,
                             const linear::Weight& fc1, const linear::Weight& fc2, const Buffers& b, int rows,
                             cudaStream_t stream, bool* used_fused = nullptr) {
  const bool can_fuse_128 = (fc2.group_size == 128 && fc2.rank == 64 && (fc1.rank == 0 || fc1.rank == 64));
  const bool can_fuse_256 = (fc2.group_size == 256 && fc2.rank == 32 && (fc1.rank == 0 || fc1.rank == 32) &&
                             fc2.cols % 256 == 0 && fc1.cols % 256 == 0);
  if (format == linear::Format::int4 && fc1.group_size == fc2.group_size && fc2.lora_down != nullptr &&
      fc1.bias == nullptr) {
    if (path == linear::Path::w4a8 && can_fuse_256) {
      if (used_fused) *used_fused = true;
      return linear::w4a8::multiply_swiglu_quantize(fc1_in, fc1, fc2, b.codes_fc2, b.fc1, stream);
    }
    if (path != linear::Path::w4a8 && (can_fuse_128 || can_fuse_256)) {
      if (used_fused) *used_fused = true;
      return linear::int4::multiply_swiglu_quantize(fc1_in, fc1, fc2, b.codes_fc2, b.fc1, stream);
    }
  }
  if (used_fused) *used_fused = false;
  linear::multiply_swiglu(format, path, fc1_in, fc1, b.fc1, stream);
  return linear::quantize(format, path, linear::Input::plain, b.fc1, rows, fc2.cols, b.codes_fc2, stream, &fc2);
}

void run_mlp_norm(const Model& model, linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2,
                  std::span<const lora::Factors> fc2_branch, const linear::Norm& norm, __nv_bfloat16* h, int rows,
                  __nv_bfloat16* y, const linear::Gate* out_gate, const lora::RefBlock* ref_blk,
                  int ref_begin, int ref_end, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const linear::Path path = model.profile.precision.linear;
  const bool swiglu_ok = can_swiglu(format, fc1, fc2) && fc2_branch.empty();
  const bool has_ref = ref_blk && (ref_blk->fc1 || ref_blk->fc2);
  const int chunk = (swiglu_ok && !has_ref && b.swiglu_chunk > 0) ? b.swiglu_chunk : mlp_rows;
  for (int begin = 0; begin < rows; begin += chunk) {
    const int n = std::min(chunk, rows - begin);
    const linear::Coded fc1_in = linear::quantize_norm(format, path, norm, h, begin, n, fc1.cols, b.codes_fc1, stream, &fc1, b.h2);
    const bool chunk_has_ref = has_ref && begin < ref_end && (begin + n) > ref_begin;
    linear::Coded coded;
    if (swiglu_ok && !chunk_has_ref) {
      bool fused_sq = false;
      coded = run_fc1_swiglu(format, path, fc1_in, fc1, fc2, b, n, stream, &fused_sq);
      perf::state().swiglu_quant.hit(fused_sq, format != linear::Format::int4 ? "mode" : "group_rank");
    } else {
      const char* sq_reason = !linear::is_quantized(format) ? "bf16"
                              : !can_swiglu(format, fc1, fc2) ? "shape"
                              : !fc2_branch.empty() ? "branch_lora" : "ref_lora";
      perf::state().swiglu_quant.hit(false, sq_reason);
      linear::multiply(format, path, fc1_in, fc1, b.fc1, stream);
      if (chunk_has_ref && ref_blk->fc1)
        model.ref_lora->add_fc1(*ref_blk, norm, h, begin, n, ref_begin, ref_end, b.fc1, b.ref_branch_scratch, stream);
      coded = linear::quantize(format, path, linear::Input::swiglu, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
    }
    if (out_gate != nullptr && fc2_branch.empty()) {
      linear::Gate chunk_gate = *out_gate;
      chunk_gate.begin = begin;
      linear::multiply_gate(format, path, coded, fc2, chunk_gate, stream);
    } else {
      __nv_bfloat16* out = y + std::size_t(begin) * fc2.rows;
      linear::multiply(format, path, coded, fc2, out, stream);
      if (!fc2_branch.empty())
        lora::branch(fc2_branch, linear::Input::swiglu, b.fc1, n, fc2.cols, out, b.branch_scratch, stream);
      if (chunk_has_ref && ref_blk->fc2)
        model.ref_lora->add_fc2(*ref_blk, b.fc1, begin, n, ref_begin, ref_end, out, b.ref_branch_scratch, stream);
    }
  }
}

}  // namespace

void run_linear(const Model& model, linear::Format format, const linear::Weight& w, std::span<const lora::Factors> branch,
                const __nv_bfloat16* x, int rows, void* codes, __nv_bfloat16* y, cudaStream_t stream) {
  const linear::Path path = model.profile.precision.linear;
  const linear::Coded coded = linear::quantize(format, path, linear::Input::plain, x, rows, w.cols, codes, stream, &w);
  linear::multiply(format, path, coded, w, y, stream);
  if (!branch.empty()) lora::branch(branch, linear::Input::plain, x, rows, w.cols, y, model.buffers.branch_scratch, stream);
}

void run_mlp(const Model& model, linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2,
             std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
             const __nv_bfloat16* x, int rows, __nv_bfloat16* y, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const linear::Path path = model.profile.precision.linear;
  const bool swiglu_ok = can_swiglu(format, fc1, fc2) && fc1_branch.empty() && fc2_branch.empty();
  for (int begin = 0; begin < rows; begin += mlp_rows) {
    const int n = std::min(mlp_rows, rows - begin);
    __nv_bfloat16* out = y + std::size_t(begin) * fc2.rows;
    linear::Coded coded;
    if (swiglu_ok) {
      const linear::Coded fc1_in =
          linear::quantize(format, path, linear::Input::plain, x + std::size_t(begin) * fc1.cols, n, fc1.cols, b.codes_fc1, stream, &fc1);
      coded = run_fc1_swiglu(format, path, fc1_in, fc1, fc2, b, n, stream);
    } else {
      run_linear(model, format, fc1, fc1_branch, x + std::size_t(begin) * fc1.cols, n, b.codes_fc1, b.fc1, stream);
      coded = linear::quantize(format, path, linear::Input::swiglu, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
    }
    linear::multiply(format, path, coded, fc2, out, stream);
    if (!fc2_branch.empty())
      lora::branch(fc2_branch, linear::Input::swiglu, b.fc1, n, fc2.cols, out, b.branch_scratch, stream);
  }
}

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t delta = std::intptr_t(new_base) - std::intptr_t(old_base);
  auto shift = [delta]<class T>(T* p) -> T* {
    return p ? reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) + delta) : nullptr;
  };
  auto shift_w = [&](linear::Weight w) {
    w.codes = shift(w.codes);
    w.scale = shift(w.scale);
    w.bias = shift(w.bias);
    w.w_scale = shift(w.w_scale);
    w.lora_up = shift(w.lora_up);
    w.lora_down = shift(w.lora_down);
    w.smooth_scale = shift(w.smooth_scale);
    return w;
  };
  Block dst = src;
  dst.qkv = shift_w(src.qkv);
  dst.out = shift_w(src.out);
  dst.fc1 = shift_w(src.fc1);
  dst.fc2 = shift_w(src.fc2);
  dst.norm1 = shift(src.norm1);
  dst.norm2 = shift(src.norm2);
  dst.q_norm = shift(src.q_norm);
  dst.k_norm = shift(src.k_norm);
  dst.adaln = shift(src.adaln);
  dst.adaln_bias = shift(src.adaln_bias);
  return dst;
}

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h, stream);
  const int n = rows.active_rows, count = count_ranges(mod, n);
  const int ref_begin = at.layout->ref_video_begin, ref_end = std::min(at.layout->ref_video_end, n);
  const bool ref_active = model.ref_lora != nullptr && ref_end > ref_begin && model.ref_lora->has_block(at.block);
  const lora::RefBlock ref_blk = ref_active ? model.ref_lora->acquire(at.block, b.ref_branch_scratch, stream) : lora::RefBlock{};
  const norm::Range* ranges = b.ranges + std::size_t(at.step) * b.range_count;
  const float* curve = b.curve + std::size_t(at.step) * b.timesteps * curve_dim;

  const int stride = 6 * hidden;
  norm::project_adaln(curve, int(mod.timesteps.size()), block.adaln, block.adaln_bias, modalities * stride,
                      b.adaln, stream);
  const float* table = b.adaln;

  const linear::Norm norm1{.weight = block.norm1, .eps = eps, .shift = table, .scale = table + hidden, .stride = stride,
                           .ranges = ranges, .count = count};
  const bool fused_quant = linear::is_quantized(precision.weights);
  const bool use_qkv_chunk = b.qkv_chunk > 0 && fused_quant && block.branch[0].empty();
  if (use_qkv_chunk) {
    perf::Range nvtx_attn("attention");
    perf::state().qkv_chunk.hit(true);
    perf::state().quant_norm.hit(true);
    const int total_rows = at.layout->rows;
    const int stat_slot = at.block * 2 + b.qkv_cfg_branch;
    const std::size_t stat_stride = attn::chunked::stats_floats_per_slot(heads);
    float* lagged_k_mean = b.qkv_stats + std::size_t(stat_slot) * stat_stride;
    float* lagged_v_peak = lagged_k_mean + std::size_t(heads) * attn::head_dim;
    const bool has_lagged = b.qkv_stats_valid[stat_slot];
    const bool dense_step = plan::is_dense_step(attention, at);
    const int tail_begin = plan::reusable_begin(*at.layout);

    __nv_bfloat16* reuse_store_slot = nullptr;
    const __nv_bfloat16* reuse_load_slot = nullptr;
    if (rows.reuse == attn::Reuse::store) {
      reuse_store_slot = model.plan.cache->acquire_store(at.block, stream);
    } else if (rows.reuse == attn::Reuse::load) {
      reuse_load_slot = model.plan.cache->acquire_load(at.block, stream);
    }

    auto run_qkv_chunk = [&](int r0, int len) {
      perf::Range nvtx_lin("linear");
      const linear::Coded coded = linear::quantize_norm(precision.weights, precision.linear, norm1, h, r0, len, hidden,
                                                        b.codes_qkv, stream, &block.qkv, b.h1);
      linear::multiply(precision.weights, precision.linear, coded, block.qkv, b.qkv, stream);
      if (ref_active) {
        const int rb = std::max(ref_begin, r0), re = std::min(ref_end, r0 + len);
        if (re > rb) model.ref_lora->add_qkv(ref_blk, norm1, h, rb, re, b.qkv, b.ref_branch_scratch, stream, r0);
      }
      if (reuse_store_slot) {
        attn::chunked::extract_reuse_kv_chunk(b.qkv, block.k_norm, b.rope, eps, r0, len, tail_begin, total_rows, heads,
                                              reuse_store_slot, stream);
      }
    };

    if (dense_step) {
      const auto* dense_order = static_cast<const std::int32_t*>(b.plan_state);
      const auto* dense_inv = dense_order + std::size_t(heads) * total_rows;
      const attn::chunked::DenseCtx dctx = attn::chunked::dense_begin(
          precision.dense, total_rows, n, heads, has_lagged, b.attn_workspace, dense_order, dense_inv,
          block.q_norm, block.k_norm, b.rope, eps, b.attn, lagged_k_mean, lagged_v_peak, b.qkv_v_peak_next, stream);
      for (int r0 = 0; r0 < n; r0 += b.qkv_chunk) {
        const int len = std::min(b.qkv_chunk, n - r0);
        run_qkv_chunk(r0, len);
        attn::chunked::dense_consume_chunk(dctx, b.qkv, r0, len, stream);
      }
      if (reuse_store_slot) model.plan.cache->commit_store(at.block, stream);
      if (reuse_load_slot) {
        attn::chunked::dense_consume_reuse_tail(dctx, reuse_load_slot, stream);
        model.plan.cache->release_load(
            at.block, stream, at.block + 1 < plan::reuse_blocks_for_step(attention, at.step, at.steps));
      }
      const attn::Shape shape = attn::pick_shape(precision.dense, gpu::device(model.profile.facts));
      attn::chunked::dense_finish_and_run(dctx, shape, b.attn, stream);
      b.qkv_stats_valid[stat_slot] = true;
    } else {
      const void* spark_state = static_cast<const char*>(b.plan_state) + plan::dense_state_bytes(*at.layout, heads);
      const plan::SparkTables st = plan::spark_tables(*at.layout, heads, spark_state);
      const std::size_t perm_stride = round_up(std::size_t(heads) * st.sparse_rows * 4, 256);
      auto* query_perm = static_cast<std::int32_t*>(b.plan_scratch);
      auto* key_perm = reinterpret_cast<std::int32_t*>(static_cast<char*>(b.plan_scratch) + perm_stride);

      plan::ReblockCache* rb_cache = model.plan.reblock_cache.get();
      if (rb_cache) rb_cache->wait_d2h(stream);
      const int warmup = plan::warmup_steps(attention, at.steps);
      const int spark_idx = at.step - warmup;
      const bool want_reuse = rb_cache && at.steps >= warmup + 2 && spark_idx > 0 &&
                              rb_cache->can_reuse(at.block, at.step, st.sparse_rows, heads);
      if (want_reuse) {
        rb_cache->load_async(at.block, at.step, key_perm, stream);
        if (rows.reuse == attn::Reuse::load)
          attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, n, query_perm, stream);
        else
          query_perm = key_perm;
      }

      attn::chunked::SparkCtx sctx = attn::chunked::spark_begin(
          precision.sparse, total_rows, n, heads, st.sparse_rows, attention.topk, want_reuse, has_lagged,
          b.attn_workspace, b.attn, st.order, st.q_samples, st.sample_slot, st.sample_count, query_perm, key_perm,
          block.q_norm, block.k_norm, b.rope, eps, lagged_k_mean, lagged_v_peak, b.qkv_v_peak_next, stream);

      for (int r0 = 0; r0 < n; r0 += b.qkv_chunk) {
        const int len = std::min(b.qkv_chunk, n - r0);
        run_qkv_chunk(r0, len);
        attn::chunked::spark_consume_chunk(sctx, b.qkv, r0, len, stream);
      }
      if (reuse_store_slot) model.plan.cache->commit_store(at.block, stream);
      if (reuse_load_slot) {
        attn::chunked::spark_consume_reuse_tail(sctx, reuse_load_slot, stream);
        model.plan.cache->release_load(
            at.block, stream, at.block + 1 < plan::reuse_blocks_for_step(attention, at.step, at.steps));
      }

      if (!want_reuse) {
        attn::chunked::spark_even_reblock(sctx, stream);
        if (rb_cache && at.steps >= warmup + 2 && spark_idx >= 0 && at.step + 1 < at.steps)
          rb_cache->store_async(at.block, at.step, key_perm, stream);
        if (rows.reuse == attn::Reuse::load)
          attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, n, query_perm, stream);
        else
          sctx.query_perm = key_perm;
      }

      attn::chunked::spark_finish_and_run(sctx, b.attn, stream);
      if (rb_cache) rb_cache->wait_d2h(stream);
      b.qkv_stats_valid[stat_slot] = true;
    }
  } else {
    const int qkv_thresh = attention.qkv_chunk > 0 ? attention.qkv_chunk : 32768;
    const bool short_seq = fused_quant && block.branch[0].empty() && attention.qkv_chunk != 0 && at.layout->rows <= qkv_thresh;
    const char* qkv_reason = !fused_quant ? "bf16"
                             : !block.branch[0].empty() ? "branch_lora"
                             : attention.qkv_chunk == 0 ? "mode"
                             : short_seq ? "rows<=32k" : "branch_lora";
    perf::state().qkv_chunk.hit(false, qkv_reason, /*is_warn=*/!short_seq);
    {
      perf::Range nvtx_lin("linear");
      const bool fuse_qnorm1 = fused_quant && block.branch[0].empty();
      perf::state().quant_norm.hit(fuse_qnorm1, !fused_quant ? "bf16" : "branch_lora");
      if (fuse_qnorm1) {
        const linear::Coded coded = linear::quantize_norm(precision.weights, precision.linear, norm1, h, 0, n, hidden, b.codes_qkv, stream, &block.qkv, b.h1);
        linear::multiply(precision.weights, precision.linear, coded, block.qkv, b.qkv, stream);
      } else {
        write_norm(norm1, h, b.h1, stream);
        run_linear(model, precision.weights, block.qkv, block.branch[0], b.h1, n, b.codes_qkv, b.qkv, stream);
      }
      if (ref_active) model.ref_lora->add_qkv(ref_blk, norm1, h, ref_begin, ref_end, b.qkv, b.ref_branch_scratch, stream);
    }

    {
      perf::Range nvtx_attn("attention");
      const auto ws_base = reinterpret_cast<std::uintptr_t>(b.attn_workspace);
      const auto qkv_at = reinterpret_cast<std::uintptr_t>(b.qkv);
      const std::size_t prefix_bytes =
          qkv_at > ws_base && qkv_at - ws_base < b.attn_workspace_bytes ? qkv_at - ws_base : b.attn_workspace_bytes;
      attn::Args args{.qkv = b.qkv, .q_norm = block.q_norm, .k_norm = block.k_norm, .rope = b.rope, .eps = eps,
                      .rows = at.layout->rows, .heads = heads, .device = gpu::device(model.profile.facts), .path = precision.dense,
                      .workspace = b.attn_workspace, .workspace_bytes = prefix_bytes, .out = b.attn};
      const attn::Plan plan = plan::make(attention, at, rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
      if (plan.keys != attn::Keys::all) args.path = precision.sparse;
      attn::attend(args, plan, stream);
      plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
    }
  }

  const bool large_l2 = model.profile.facts.l2 >= (32ull << 20);
  const bool gate_fast = large_l2 || precision.weights == linear::Format::int4;
  const bool fuse_attn_gate = gate_fast && fused_quant && block.branch[1].empty() && !ref_active;
  perf::state().attn_gate.hit(
      fuse_attn_gate, !fused_quant ? "bf16" : (!gate_fast ? "small_l2" : (!block.branch[1].empty() ? "branch_lora" : "ref_lora")));
  {
    perf::Range nvtx_lin("linear");
    if (fuse_attn_gate) {
      const linear::Coded out_coded =
          linear::quantize(precision.weights, precision.linear, linear::Input::plain, b.attn, n, block.out.cols, b.codes_out, stream, &block.out);
      const linear::Gate attn_gate{.h = h, .table = table + 2 * hidden, .stride = stride, .ranges = ranges, .count = count, .begin = 0};
      linear::multiply_gate(precision.weights, precision.linear, out_coded, block.out, attn_gate, stream);
    } else {
      run_linear(model, precision.weights, block.out, block.branch[1], b.attn, n, b.codes_out, b.y, stream);
      if (ref_active) model.ref_lora->add_out(ref_blk, b.attn, ref_begin, ref_end, b.y, b.ref_branch_scratch, stream);
    }
  }

  linear::Norm norm2{.weight = block.norm2, .eps = eps, .shift = table + 3 * hidden, .scale = table + 4 * hidden,
                     .stride = stride, .ranges = ranges, .count = count, .residual = std::nullopt};
  if (!fuse_attn_gate) norm2.residual = linear::Residual{.y = b.y, .gate = table + 2 * hidden};
  {
    perf::Range nvtx_lin("linear");
    const bool fuse_qnorm2 = fused_quant && block.branch[2].empty();
    perf::state().quant_norm.hit(fuse_qnorm2, !fused_quant ? "bf16" : "branch_lora");
    if (fuse_qnorm2) {
      const linear::Gate mlp_gate{.h = h, .table = table + 5 * hidden, .stride = stride, .ranges = ranges, .count = count, .begin = 0};
      const bool ref_mlp = ref_active && ref_blk.has_mlp();
      const bool fuse_out_gate = gate_fast && block.branch[3].empty() && !ref_mlp;
      perf::state().mlp_gate.hit(
          fuse_out_gate, !gate_fast ? "small_l2" : (!block.branch[3].empty() ? "branch_lora" : "ref_lora"));
      run_mlp_norm(model, precision.weights, block.fc1, block.fc2, block.branch[3], norm2, h, n, b.y,
                   fuse_out_gate ? &mlp_gate : nullptr, ref_mlp ? &ref_blk : nullptr, ref_begin, ref_end, stream);
      if (!fuse_out_gate) norm::gate(h, b.y, table + 5 * hidden, stride, ranges, count, hidden, stream);
    } else {
      const char* mlp_reason = !fused_quant ? "bf16" : "branch_lora";
      perf::state().swiglu_quant.hit(false, mlp_reason);
      perf::state().mlp_gate.hit(false, mlp_reason);
      write_norm(norm2, h, b.h2, stream);
      if (ref_active && ref_blk.has_mlp()) {
        for (int begin = 0; begin < n; begin += mlp_rows) {
          const int m = std::min(mlp_rows, n - begin);
          __nv_bfloat16* out = b.y + std::size_t(begin) * block.fc2.rows;
          run_linear(model, precision.weights, block.fc1, block.branch[2], b.h2 + std::size_t(begin) * block.fc1.cols, m, b.codes_fc1, b.fc1, stream);
          if (ref_blk.fc1) model.ref_lora->add_fc1(ref_blk, norm2, h, begin, m, ref_begin, ref_end, b.fc1, b.ref_branch_scratch, stream);
          const linear::Coded coded = linear::quantize(precision.weights, precision.linear, linear::Input::swiglu, b.fc1, m, block.fc2.cols, b.codes_fc2, stream, &block.fc2);
          linear::multiply(precision.weights, precision.linear, coded, block.fc2, out, stream);
          if (!block.branch[3].empty()) lora::branch(block.branch[3], linear::Input::swiglu, b.fc1, m, block.fc2.cols, out, b.branch_scratch, stream);
          if (ref_blk.fc2) model.ref_lora->add_fc2(ref_blk, b.fc1, begin, m, ref_begin, ref_end, out, b.ref_branch_scratch, stream);
        }
      } else {
        run_mlp(model, precision.weights, block.fc1, block.fc2, block.branch[2], block.branch[3], b.h2, n, b.y, stream);
      }
      norm::gate(h, b.y, table + 5 * hidden, stride, ranges, count, hidden, stream);
    }
  }
  if (ref_active) model.ref_lora->release(at.block, stream);
}

void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream) {
  run_block(model, model.weights.blocks[at.block], at, mod, attention, h, stream);
}

}  // namespace h3::model

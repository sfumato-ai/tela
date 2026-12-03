#include "models/dit/model.h"
#include "models/dit/hessian_capture.h"
#include "core/math.h"
#include "core/perf.h"

#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace h3::model {
namespace {

int count_ranges(const Modulation& mod, int rows) {
  return int(std::count_if(mod.ranges.begin(), mod.ranges.end(), [&](const norm::Range& r) { return r.begin < rows; }));
}

bool can_swiglu(linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2) {
  return linear::is_quantized(format) && fc1.rows == 2 * fc2.cols && fc2.cols % 128 == 0;
}

linear::Coded run_fc1_swiglu(linear::Format format, linear::Path path, const linear::Coded& fc1_in,
                             const linear::Weight& fc1, const linear::Weight& fc2, const Buffers& b, int rows,
                             cudaStream_t stream, bool* used_fused = nullptr) {
  const bool fuse_128 = (fc2.group_size == 128 && fc2.rank == 64 && (fc1.rank == 0 || fc1.rank == 64));
  const bool fuse_256 = (fc2.group_size == 256 && fc2.rank == 32 && (fc1.rank == 0 || fc1.rank == 32) &&
                         fc2.cols % 256 == 0 && fc1.cols % 256 == 0);
  if (format == linear::Format::int4 && fc1.group_size == fc2.group_size && fc2.lora_down && !fc1.bias) {
    if (path == linear::Path::w4a8 && fuse_256) {
      if (used_fused) *used_fused = true;
      return linear::w4a8::multiply_swiglu_quantize(fc1_in, fc1, fc2, b.codes_fc2, b.fc1, stream);
    }
    if (path != linear::Path::w4a8 && (fuse_128 || fuse_256)) {
      if (used_fused) *used_fused = true;
      return linear::int4::multiply_swiglu_quantize(fc1_in, fc1, fc2, b.codes_fc2, b.fc1, stream);
    }
  }
  if (used_fused) *used_fused = false;
  linear::multiply_swiglu(format, path, fc1_in, fc1, b.fc1, stream);
  return linear::quantize(format, path, linear::Input::plain, b.fc1, rows, fc2.cols, b.codes_fc2, stream, &fc2);
}

void run_mlp_block(const Model& model, linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2,
                  std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
                  const linear::Norm& norm, __nv_bfloat16* h, int rows, __nv_bfloat16* y,
                  const linear::Gate* out_gate, const lora::RefBlock* ref_blk, int ref_begin, int ref_end,
                  int block_idx, const layout::Layout* layout, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const linear::Path path = model.profile.precision.linear;
  const bool fused_quant = linear::is_quantized(format);
  const bool capture_h = model.hessian_capture != nullptr && layout != nullptr && block_idx >= 0;
  const bool swiglu_ok = can_swiglu(format, fc1, fc2) && !lora::active(fc1_branch);
  const bool has_ref_fc1 = ref_blk && bool(ref_blk->fc1);
  const bool has_ref_fc2 = ref_blk && bool(ref_blk->fc2);
  const int chunk = (swiglu_ok && !has_ref_fc1 && b.swiglu_chunk > 0) ? b.swiglu_chunk : mlp_rows;

  for (int begin = 0; begin < rows; begin += chunk) {
    const int n = std::min(chunk, rows - begin);
    linear::Coded fc1_in;
    const bool use_fused_qnorm = fused_quant && !lora::active(fc1_branch) && !capture_h;
    perf::state().quant_norm.hit(use_fused_qnorm, !fused_quant ? "bf16" : (capture_h ? "hessian_capture" : "branch_lora"), !fused_quant);
    if (use_fused_qnorm) {
      fc1_in = linear::quantize_norm(format, path, norm, h, begin, n, fc1.cols, b.codes_fc1, stream, &fc1, b.h2);
    } else {
      lora::norm_slice(norm, h, begin, n, fc1.cols, b.h2, stream);
      if (capture_h) model.hessian_capture->record(block_idx * 4 + 2, b.h2, n, begin, *layout, stream);
      fc1_in = linear::quantize(format, path, linear::Input::plain, b.h2, n, fc1.cols, b.codes_fc1, stream, &fc1);
    }

    const bool chunk_ref_fc1 = has_ref_fc1 && begin < ref_end && (begin + n) > ref_begin;
    const bool chunk_ref_fc2 = has_ref_fc2 && begin < ref_end && (begin + n) > ref_begin;
    linear::Coded coded;
    linear::Input fc2_in_kind = linear::Input::swiglu;
    const __nv_bfloat16* fc2_in_ptr = b.fc1;

    if (swiglu_ok && !chunk_ref_fc1) {
      if (!lora::active(fc2_branch) && !chunk_ref_fc2 && !capture_h) {
        bool fused_sq = false;
        coded = run_fc1_swiglu(format, path, fc1_in, fc1, fc2, b, n, stream, &fused_sq);
        perf::state().swiglu_quant.hit(fused_sq, format != linear::Format::int4 ? "mode" : "group_rank", format == linear::Format::int4);
      } else {
        perf::state().swiglu_quant.hit(false, capture_h ? "hessian_capture" : (!fc2_branch.empty() ? "branch_lora" : "ref_lora"), false);
        linear::multiply_swiglu(format, path, fc1_in, fc1, b.fc1, stream);
        if (capture_h) model.hessian_capture->record(block_idx * 4 + 3, b.fc1, n, begin, *layout, stream);
        coded = linear::quantize(format, path, linear::Input::plain, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
        fc2_in_kind = linear::Input::plain;
      }
    } else {
      const char* sq_reason = !fused_quant ? "bf16"
                              : !can_swiglu(format, fc1, fc2) ? "shape"
                              : !fc1_branch.empty() ? "branch_lora" : "ref_lora";
      perf::state().swiglu_quant.hit(false, sq_reason, fc1_branch.empty() && !chunk_ref_fc1);
      linear::multiply(format, path, fc1_in, fc1, b.fc1, stream);
      if (!fc1_branch.empty())
        lora::branch(fc1_branch, linear::Input::plain, b.h2, n, fc1.cols, b.fc1, b.branch_scratch, stream);
      if (chunk_ref_fc1)
        model.ref_lora->add_fc1(*ref_blk, norm, h, begin, n, ref_begin, ref_end, b.fc1, b.ref_branch_scratch, stream);
      if (capture_h || format == linear::Format::int4 ||
          (format == linear::Format::nvfp4 && (lora::active(fc2_branch) || chunk_ref_fc2))) {
        auto* sw = reinterpret_cast<__nv_bfloat16*>(
            static_cast<std::byte*>(b.codes_fc2) + linear::coded_bytes(format, linear::Input::plain, n, fc2.cols, path));
        lora::swiglu_strip(b.fc1, 0, n, fc2.cols, sw, stream);
        if (capture_h) model.hessian_capture->record(block_idx * 4 + 3, sw, n, begin, *layout, stream);
        coded = linear::quantize(format, path, linear::Input::plain, sw, n, fc2.cols, b.codes_fc2, stream, &fc2);
        fc2_in_kind = linear::Input::plain;
        fc2_in_ptr = sw;
      } else {
        coded = linear::quantize(format, path, linear::Input::swiglu, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
      }
    }

    if (out_gate) {
      linear::Gate cg = *out_gate;
      cg.begin = begin;
      linear::multiply_gate(format, path, coded, fc2, cg, stream);
      if (lora::active(fc2_branch)) lora::branch_gate(fc2_branch, fc2_in_kind, fc2_in_ptr, n, fc2.cols, cg, b.branch_scratch, stream);
      if (chunk_ref_fc2) model.ref_lora->add_fc2_gate(*ref_blk, fc2_in_ptr, begin, n, ref_begin, ref_end, cg, b.ref_branch_scratch, stream, fc2_in_kind);
    } else {
      __nv_bfloat16* out = y + std::size_t(begin) * fc2.rows;
      linear::multiply(format, path, coded, fc2, out, stream);
      if (!fc2_branch.empty()) lora::branch(fc2_branch, fc2_in_kind, fc2_in_ptr, n, fc2.cols, out, b.branch_scratch, stream);
      if (chunk_ref_fc2) model.ref_lora->add_fc2(*ref_blk, fc2_in_ptr, begin, n, ref_begin, ref_end, out, b.ref_branch_scratch, stream, fc2_in_kind);
    }
  }
}

struct BlockCtx {
  const Block& block;
  const plan::Position& at;
  const plan::Settings& attention;
  const attn::Rows& rows;
  const lora::RefBlock& ref_blk;
  __nv_bfloat16* h;
  int n, ref_begin, ref_end;
  bool ref_active;
};

void run_qkv_chunked_attn(Model& model, const BlockCtx& ctx, const linear::Norm& norm1, cudaStream_t stream) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const Block& block = ctx.block;
  const plan::Position& at = ctx.at;
  const int total_rows = at.layout->rows, stat_slot = at.block * 2 + b.qkv_cfg_branch;
  float* lagged_k_mean = b.qkv_stats + std::size_t(stat_slot) * attn::chunked::stats_floats_per_slot(heads);
  float* lagged_v_peak = lagged_k_mean + std::size_t(heads) * attn::head_dim;
  const bool has_lagged = b.qkv_stats_valid[stat_slot];
  const int tail_begin = plan::reusable_begin(*at.layout);

  __nv_bfloat16* reuse_store = ctx.rows.reuse == attn::Reuse::store ? model.plan.cache->acquire_store(at.block, stream) : nullptr;
  const __nv_bfloat16* reuse_load = ctx.rows.reuse == attn::Reuse::load ? model.plan.cache->acquire_load(at.block, stream) : nullptr;

  auto feed_chunks = [&](auto&& consume_chunk, auto&& consume_tail) {
    perf::Range nvtx_lin("linear");
    for (int r0 = 0; r0 < ctx.n; r0 += b.qkv_chunk) {
      const int len = std::min(b.qkv_chunk, ctx.n - r0);
      linear::Coded coded;
      const bool use_qnorm = !lora::active(block.branch[0]) && model.hessian_capture == nullptr;
      perf::state().quant_norm.hit(use_qnorm, model.hessian_capture ? "hessian_capture" : "branch_lora", false);
      if (use_qnorm) {
        coded = linear::quantize_norm(precision.weights, precision.linear, norm1, ctx.h, r0, len, hidden, b.codes_qkv, stream, &block.qkv, b.h1);
      } else {
        lora::norm_slice(norm1, ctx.h, r0, len, hidden, b.h1, stream);
        if (model.hessian_capture) model.hessian_capture->record(at.block * 4 + 0, b.h1, len, r0, *at.layout, stream);
        coded = linear::quantize(precision.weights, precision.linear, linear::Input::plain, b.h1, len, hidden, b.codes_qkv, stream, &block.qkv);
      }
      linear::multiply(precision.weights, precision.linear, coded, block.qkv, b.qkv, stream);
      if (!block.branch[0].empty()) lora::branch(block.branch[0], linear::Input::plain, b.h1, len, hidden, b.qkv, b.branch_scratch, stream);
      if (ctx.ref_active) {
        const int rb = std::max(ctx.ref_begin, r0), re = std::min(ctx.ref_end, r0 + len);
        if (re > rb) model.ref_lora->add_qkv(ctx.ref_blk, norm1, ctx.h, rb, re, b.qkv, b.ref_branch_scratch, stream, r0);
      }
      if (reuse_store)
        attn::chunked::extract_reuse_kv_chunk(b.qkv, block.k_norm, b.rope, eps, r0, len, tail_begin, total_rows, heads, reuse_store, stream);
      consume_chunk(r0, len);
    }
    if (reuse_store) model.plan.cache->commit_store(at.block, stream);
    if (reuse_load) {
      consume_tail(reuse_load);
      model.plan.cache->release_load(at.block, stream, at.block + 1 < plan::reuse_blocks_for_step(ctx.attention, at.step, at.steps));
    }
  };

  perf::state().qkv_chunk.hit(true);
  if (plan::is_dense_step(ctx.attention, at)) {
    const auto* dense_order = static_cast<const std::int32_t*>(b.plan_state);
    const auto* dense_inv = dense_order + std::size_t(heads) * total_rows;
    const attn::chunked::DenseCtx dctx = attn::chunked::dense_begin(
        precision.dense, total_rows, ctx.n, heads, has_lagged, b.attn_workspace, dense_order, dense_inv,
        block.q_norm, block.k_norm, b.rope, eps, b.attn, lagged_k_mean, lagged_v_peak, b.qkv_v_peak_next, stream);
    feed_chunks([&](int r0, int len) { attn::chunked::dense_consume_chunk(dctx, b.qkv, r0, len, stream); },
                [&](const __nv_bfloat16* tail) { attn::chunked::dense_consume_reuse_tail(dctx, tail, stream); });
    perf::Range nvtx_attn("attention");
    attn::chunked::dense_finish_and_run(dctx, attn::pick_shape(precision.dense, gpu::device(model.profile.facts)), b.attn, stream);
  } else {
    const void* spark_state = static_cast<const char*>(b.plan_state) + plan::dense_state_bytes(*at.layout, heads);
    const plan::SparkTables st = plan::spark_tables(*at.layout, heads, spark_state);
    const std::size_t perm_stride = round_up(std::size_t(heads) * st.sparse_rows * 4, 256);
    auto* query_perm = static_cast<std::int32_t*>(b.plan_scratch);
    auto* key_perm = reinterpret_cast<std::int32_t*>(static_cast<char*>(b.plan_scratch) + perm_stride);

    plan::ReblockCache* rb_cache = model.plan.reblock_cache.get();
    if (rb_cache) rb_cache->wait_d2h(stream);
    const int warmup = plan::warmup_steps(ctx.attention, at.steps), spark_idx = at.step - warmup;
    const bool want_reuse = rb_cache && at.steps >= warmup + 2 && spark_idx > 0 &&
                            rb_cache->can_reuse(at.block, at.step, st.sparse_rows, heads);
    if (want_reuse) {
      rb_cache->load_async(at.block, at.step, key_perm, stream);
      if (ctx.rows.reuse == attn::Reuse::load)
        attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, ctx.n, query_perm, stream);
      else
        query_perm = key_perm;
    }
    attn::chunked::SparkCtx sctx = attn::chunked::spark_begin(
        precision.sparse, total_rows, ctx.n, heads, st.sparse_rows, ctx.attention.topk, want_reuse, has_lagged,
        b.attn_workspace, b.attn, st.order, st.q_samples, st.sample_slot, st.sample_count, query_perm, key_perm,
        block.q_norm, block.k_norm, b.rope, eps, lagged_k_mean, lagged_v_peak, b.qkv_v_peak_next, stream);
    feed_chunks([&](int r0, int len) { attn::chunked::spark_consume_chunk(sctx, b.qkv, r0, len, stream); },
                [&](const __nv_bfloat16* tail) { attn::chunked::spark_consume_reuse_tail(sctx, tail, stream); });
    perf::Range nvtx_attn("attention");
    if (!want_reuse) {
      attn::chunked::spark_even_reblock(sctx, stream);
      if (rb_cache && at.steps >= warmup + 2 && spark_idx >= 0 && at.step + 1 < at.steps)
        rb_cache->store_async(at.block, at.step, key_perm, stream);
      if (ctx.rows.reuse == attn::Reuse::load)
        attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, ctx.n, query_perm, stream);
      else
        sctx.query_perm = key_perm;
    }
    attn::chunked::spark_finish_and_run(sctx, b.attn, stream);
    if (rb_cache) rb_cache->wait_d2h(stream);
  }
  b.qkv_stats_valid[stat_slot] = true;
}

void run_full_attn(Model& model, const BlockCtx& ctx, const linear::Norm& norm1, bool fused_quant, cudaStream_t stream) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const Block& block = ctx.block;
  perf::state().qkv_chunk.hit(false, b.qkv_chunk <= 0 ? "rows<=32k" : "bf16", false);
  {
    perf::Range nvtx_lin("linear");
    const bool use_fused_qnorm = fused_quant && !lora::active(block.branch[0]) && model.hessian_capture == nullptr;
    perf::state().quant_norm.hit(use_fused_qnorm, !fused_quant ? "bf16" : (model.hessian_capture ? "hessian_capture" : "branch_lora"), !fused_quant);
    if (use_fused_qnorm) {
      const linear::Coded coded = linear::quantize_norm(precision.weights, precision.linear, norm1, ctx.h, 0, ctx.n, hidden, b.codes_qkv, stream, &block.qkv, b.h1);
      linear::multiply(precision.weights, precision.linear, coded, block.qkv, b.qkv, stream);
    } else {
      lora::norm_slice(norm1, ctx.h, 0, ctx.n, hidden, b.h1, stream);
      if (model.hessian_capture) model.hessian_capture->record(ctx.at.block * 4 + 0, b.h1, ctx.n, 0, *ctx.at.layout, stream);
      run_linear(model, precision.weights, block.qkv, block.branch[0], b.h1, ctx.n, b.codes_qkv, b.qkv, stream);
    }
    if (ctx.ref_active) model.ref_lora->add_qkv(ctx.ref_blk, norm1, ctx.h, ctx.ref_begin, ctx.ref_end, b.qkv, b.ref_branch_scratch, stream);
  }

  const auto ws_base = reinterpret_cast<std::uintptr_t>(b.attn_workspace), qkv_at = reinterpret_cast<std::uintptr_t>(b.qkv);
  const std::size_t prefix_bytes = qkv_at > ws_base && qkv_at - ws_base < b.attn_workspace_bytes ? qkv_at - ws_base : b.attn_workspace_bytes;
  attn::Args args{.qkv = b.qkv, .q_norm = block.q_norm, .k_norm = block.k_norm, .rope = b.rope, .eps = eps,
                  .rows = ctx.at.layout->rows, .heads = heads, .device = gpu::device(model.profile.facts), .path = precision.dense,
                  .workspace = b.attn_workspace, .workspace_bytes = prefix_bytes, .out = b.attn};
  perf::Range nvtx_attn("attention");
  const attn::Plan plan = plan::make(ctx.attention, ctx.at, ctx.rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
  if (plan.keys != attn::Keys::all) args.path = precision.sparse;
  attn::attend(args, plan, stream);
  plan::finish(ctx.attention, ctx.at, plan, model.plan, b.plan_state, b.attn, stream);
}

void run_ffn_phase(Model& model, const BlockCtx& ctx, const float* table, int stride, const norm::Range* ranges,
                   int count, bool fused_quant, cudaStream_t stream) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const Block& block = ctx.block;
  const bool fuse_gate =
      (model.profile.facts.l2 >= (32ull << 20) || precision.weights == linear::Format::int4 ||
       precision.weights == linear::Format::nvfp4) &&
      fused_quant;
  const char* gate_off = !fused_quant ? "bf16" : "small_l2";
  perf::state().attn_gate.hit(fuse_gate, gate_off, false);
  perf::Range nvtx_lin("linear");
  if (model.hessian_capture) model.hessian_capture->record(ctx.at.block * 4 + 1, b.attn, ctx.n, 0, *ctx.at.layout, stream);
  if (fuse_gate) {
    const linear::Coded out_coded =
        linear::quantize(precision.weights, precision.linear, linear::Input::plain, b.attn, ctx.n, block.out.cols, b.codes_out, stream, &block.out);
    const linear::Gate attn_gate{.h = ctx.h, .table = table + 2 * hidden, .stride = stride, .ranges = ranges, .count = count, .begin = 0};
    linear::multiply_gate(precision.weights, precision.linear, out_coded, block.out, attn_gate, stream);
    if (lora::active(block.branch[1])) lora::branch_gate(block.branch[1], linear::Input::plain, b.attn, ctx.n, block.out.cols, attn_gate, b.branch_scratch, stream);
    if (ctx.ref_active) model.ref_lora->add_out_gate(ctx.ref_blk, b.attn, ctx.ref_begin, ctx.ref_end, attn_gate, b.ref_branch_scratch, stream);
  } else {
    run_linear(model, precision.weights, block.out, block.branch[1], b.attn, ctx.n, b.codes_out, b.y, stream);
    if (ctx.ref_active) model.ref_lora->add_out(ctx.ref_blk, b.attn, ctx.ref_begin, ctx.ref_end, b.y, b.ref_branch_scratch, stream);
  }

  linear::Norm norm2{.weight = block.norm2, .eps = eps, .shift = table + 3 * hidden, .scale = table + 4 * hidden,
                     .stride = stride, .ranges = ranges, .count = count, .residual = std::nullopt};
  if (!fuse_gate) norm2.residual = linear::Residual{.y = b.y, .gate = table + 2 * hidden};
  const linear::Gate mlp_gate{.h = ctx.h, .table = table + 5 * hidden, .stride = stride, .ranges = ranges, .count = count, .begin = 0};
  const bool ref_mlp = ctx.ref_active && ctx.ref_blk.has_mlp();
  perf::state().mlp_gate.hit(fuse_gate, gate_off, false);
  run_mlp_block(model, precision.weights, block.fc1, block.fc2, block.branch[2], block.branch[3], norm2, ctx.h, ctx.n, b.y,
                fuse_gate ? &mlp_gate : nullptr, ref_mlp ? &ctx.ref_blk : nullptr, ctx.ref_begin, ctx.ref_end,
                ctx.at.block, ctx.at.layout, stream);
  if (!fuse_gate) norm::gate(ctx.h, b.y, table + 5 * hidden, stride, ranges, count, hidden, stream);
}

}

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
  for (int begin = 0; begin < rows; begin += mlp_rows) {
    const int n = std::min(mlp_rows, rows - begin);
    __nv_bfloat16* out = y + std::size_t(begin) * fc2.rows;
    run_linear(model, format, fc1, fc1_branch, x + std::size_t(begin) * fc1.cols, n, b.codes_fc1, b.fc1, stream);
    const linear::Coded coded = linear::quantize(format, path, linear::Input::swiglu, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
    linear::multiply(format, path, coded, fc2, out, stream);
    if (!fc2_branch.empty()) lora::branch(fc2_branch, linear::Input::swiglu, b.fc1, n, fc2.cols, out, b.branch_scratch, stream);
  }
}

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t delta = std::intptr_t(new_base) - std::intptr_t(old_base);
  auto shift = [delta]<class T>(T* p) -> T* { return p ? reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) + delta) : nullptr; };
  auto shift_w = [&](linear::Weight w) {
    w.codes = shift(w.codes); w.scale = shift(w.scale); w.bias = shift(w.bias); w.w_scale = shift(w.w_scale);
    w.block_scale = shift(w.block_scale);
    w.lora_up = shift(w.lora_up); w.lora_down = shift(w.lora_down); w.smooth_scale = shift(w.smooth_scale);
    return w;
  };
  Block dst = src;
  dst.qkv = shift_w(src.qkv); dst.out = shift_w(src.out); dst.fc1 = shift_w(src.fc1); dst.fc2 = shift_w(src.fc2);
  dst.norm1 = shift(src.norm1); dst.norm2 = shift(src.norm2); dst.q_norm = shift(src.q_norm); dst.k_norm = shift(src.k_norm);
  dst.adaln = shift(src.adaln); dst.adaln_bias = shift(src.adaln_bias);
  return dst;
}

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h, stream);
  const int n = rows.active_rows;
  const int count = b.use_step_staging ? b.range_count : count_ranges(mod, n);
  const int num_timesteps = b.use_step_staging ? b.timesteps : int(mod.timesteps.size());
  const int ref_begin = at.layout->ref_video_begin, ref_end = std::min(at.layout->ref_video_end, n);
  const bool ref_active = model.ref_lora != nullptr && ref_end > ref_begin && model.ref_lora->has_block(at.block);
  const lora::RefBlock ref_blk = ref_active ? model.ref_lora->acquire(at.block, b.ref_branch_scratch, stream) : lora::RefBlock{};
  const norm::Range* ranges = b.use_step_staging ? b.step_ranges : (b.ranges + std::size_t(at.step) * b.range_count);
  const float* curve = b.use_step_staging ? b.step_curve : (b.curve + std::size_t(at.step) * b.timesteps * curve_dim);

  const int stride = 6 * hidden;
  norm::project_adaln(curve, num_timesteps, block.adaln, block.adaln_bias, modalities * stride, b.adaln, stream);
  const float* table = b.adaln;
  const linear::Norm norm1{.weight = block.norm1, .eps = eps, .shift = table, .scale = table + hidden, .stride = stride,
                           .ranges = ranges, .count = count};
  const bool fused_quant = linear::is_quantized(model.profile.precision.weights);
  const BlockCtx ctx{block, at, attention, rows, ref_blk, h, n, ref_begin, ref_end, ref_active};

  if (b.qkv_chunk > 0 && fused_quant) run_qkv_chunked_attn(model, ctx, norm1, stream);
  else run_full_attn(model, ctx, norm1, fused_quant, stream);
  run_ffn_phase(model, ctx, table, stride, ranges, count, fused_quant, stream);
  if (ref_active) model.ref_lora->release(at.block, stream);
}

void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream) {
  run_block(model, model.weights.blocks[at.block], at, mod, attention, h, stream);
}

}

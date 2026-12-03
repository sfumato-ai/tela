#include "models/dit/graph.h"

#include "core/check.h"
#include "core/perf.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <exception>
#include <memory>

namespace h3::model {

Model::Model() = default;
Model::~Model() = default;

namespace {

std::uint64_t hash_weights(const Model& model) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  auto mix_ptr = [&](const void* p) { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };

  mix(static_cast<std::uint64_t>(model.heap.base_address()));
  mix(static_cast<std::uint64_t>(model.heap.mapped()));
  mix(static_cast<std::uint64_t>(model.branch_heap.base_address()));
  mix(static_cast<std::uint64_t>(model.branch_heap.mapped()));

  for (const Block& blk : model.weights.blocks) {
    mix_ptr(blk.qkv.codes);
    mix_ptr(blk.qkv.scale);
    mix_ptr(blk.qkv.lora_down);
    mix_ptr(blk.qkv.lora_up);
    mix((std::uint64_t(blk.qkv.group_size) << 16) | std::uint64_t(blk.qkv.rank));
    mix_ptr(blk.out.codes);
    mix_ptr(blk.fc1.codes);
    mix_ptr(blk.fc2.codes);
    mix_ptr(blk.norm1);
    mix_ptr(blk.norm2);
    mix_ptr(blk.q_norm);
    mix_ptr(blk.k_norm);
    mix_ptr(blk.adaln);
    mix_ptr(blk.adaln_bias);
    for (int j = 0; j < 4; ++j) {
      mix_ptr(blk.branch[j].data());
      mix(static_cast<std::uint64_t>(blk.branch[j].size()));
      for (const lora::Factors& f : blk.branch[j]) {
        mix_ptr(f.a);
        mix_ptr(f.b);
        mix(std::uint64_t(f.rank));
        mix(std::uint64_t(std::bit_cast<std::uint32_t>(f.scale)));
      }
    }
  }
  return h;
}

WarmShapeKey make_warm_shape_key(const Model& model, int rows) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {rows, b.qkv_chunk, b.swiglu_chunk, p.weights, p.linear, p.dense, p.sparse};
}

GraphKey make_graph_key(const Model& model, const layout::Layout& layout, bool has_lagged, bool is_dense,
                        cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {
      .rows = layout.rows,
      .qkv_chunk = b.qkv_chunk,
      .swiglu_chunk = b.swiglu_chunk,
      .timesteps = b.timesteps,
      .range_count = b.range_count,
      .cfg_branch = b.qkv_cfg_branch,
      .has_lagged = has_lagged,
      .is_dense = is_dense,
      .weights = p.weights,
      .linear = p.linear,
      .dense = p.dense,
      .sparse = p.sparse,
      .stream = reinterpret_cast<std::uintptr_t>(stream),
      .h_ptr = reinterpret_cast<std::uintptr_t>(b.h),
      .attn_ws_ptr = reinterpret_cast<std::uintptr_t>(b.attn_workspace),
      .rope_ptr = reinterpret_cast<std::uintptr_t>(b.rope),
      .plan_state_ptr = reinterpret_cast<std::uintptr_t>(b.plan_state),
      .step_curve_ptr = reinterpret_cast<std::uintptr_t>(b.step_curve),
      .step_ranges_ptr = reinterpret_cast<std::uintptr_t>(b.step_ranges),
      .qkv_stats_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_stats),
      .weights_hash = hash_weights(model),
  };
}

void stage_step_tables(const Buffers& b, int step, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(b.step_curve, b.curve + std::size_t(step) * b.timesteps * curve_dim,
                             std::size_t(b.timesteps) * curve_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(b.step_ranges, b.ranges + std::size_t(step) * b.range_count,
                             std::size_t(b.range_count) * sizeof(norm::Range), cudaMemcpyDeviceToDevice, stream));
}

GraphPerfSnapshot take_perf_snapshot() {
  const perf::State& s = perf::state();
  return {s.qkv_chunk, s.quant_norm, s.attn_gate, s.swiglu_quant, s.mlp_gate};
}

void set_perf_fusions(const GraphPerfSnapshot& snap) {
  perf::State& s = perf::state();
  s.qkv_chunk = snap.qkv_chunk;
  s.quant_norm = snap.quant_norm;
  s.attn_gate = snap.attn_gate;
  s.swiglu_quant = snap.swiglu_quant;
  s.mlp_gate = snap.mlp_gate;
}

void merge_fusion(perf::Fusion& dst, const perf::Fusion& src) {
  if (!src.seen) return;
  if (!src.off) dst.hit(true);
  else dst.hit(false, src.reason, src.warn_off);
}

void merge_perf_snapshot(const GraphPerfSnapshot& snap) {
  perf::State& s = perf::state();
  merge_fusion(s.qkv_chunk, snap.qkv_chunk);
  merge_fusion(s.quant_norm, snap.quant_norm);
  merge_fusion(s.attn_gate, snap.attn_gate);
  merge_fusion(s.swiglu_quant, snap.swiglu_quant);
  merge_fusion(s.mlp_gate, snap.mlp_gate);
}

struct StagingGuard {
  bool& flag;
  explicit StagingGuard(bool& f) : flag(f) { flag = true; }
  ~StagingGuard() { flag = false; }
  StagingGuard(const StagingGuard&) = delete;
  StagingGuard& operator=(const StagingGuard&) = delete;
};

struct CaptureGuard {
  cudaStream_t stream = nullptr;
  bool active = false;
  ~CaptureGuard() {
    if (!active) return;
    cudaGraph_t discarded = nullptr;
    (void)cudaStreamEndCapture(stream, &discarded);
    if (discarded) cudaGraphDestroy(discarded);
    (void)cudaGetLastError();
  }
  CaptureGuard(const CaptureGuard&) = delete;
  CaptureGuard& operator=(const CaptureGuard&) = delete;
  explicit CaptureGuard(cudaStream_t s) : stream(s), active(true) {}
  void disarm() noexcept { active = false; }
};

struct GraphHandle {
  cudaGraph_t graph = nullptr;
  ~GraphHandle() {
    if (graph) cudaGraphDestroy(graph);
  }
  GraphHandle() = default;
  GraphHandle(const GraphHandle&) = delete;
  GraphHandle& operator=(const GraphHandle&) = delete;
};

bool all_qkv_stats_valid(const Buffers& b) {
  for (int blk = 0; blk < block_count; ++blk)
    if (!b.qkv_stats_valid[blk * 2 + b.qkv_cfg_branch]) return false;
  return true;
}

bool is_capture_exception(const std::exception& e) {
  const char* msg = e.what();
  return msg && (std::strstr(msg, "Capture") != nullptr || std::strstr(msg, "capture") != nullptr);
}

}

DitGraphCache::~DitGraphCache() { clear(); }

bool DitGraphCache::is_warmed(const WarmShapeKey& shape) const {
  return std::find(warmed_shapes.begin(), warmed_shapes.end(), shape) != warmed_shapes.end();
}

void DitGraphCache::mark_warmed(const WarmShapeKey& shape) {
  if (is_warmed(shape)) return;
  if (warmed_shapes.size() >= k_max_warm_shapes) warmed_shapes.erase(warmed_shapes.begin());
  warmed_shapes.push_back(shape);
}

GraphEntry* DitGraphCache::find(const GraphKey& key) {
  for (GraphEntry& entry : entries) {
    if (entry.key == key) {
      entry.last_use = ++clock;
      return &entry;
    }
  }
  return nullptr;
}

GraphEntry& DitGraphCache::insert(const GraphKey& key, cudaGraphExec_t exec, const GraphPerfSnapshot& perf) {
  if (entries.size() >= k_max_graph_entries) {
    auto victim = std::min_element(entries.begin(), entries.end(),
                                   [](const GraphEntry& a, const GraphEntry& b) { return a.last_use < b.last_use; });
    if (victim->exec) cudaGraphExecDestroy(victim->exec);
    entries.erase(victim);
  }
  entries.push_back(GraphEntry{key, exec, perf, ++clock});
  return entries.back();
}

void DitGraphCache::evict_branch(int cfg_branch) noexcept {
  for (auto it = entries.begin(); it != entries.end();) {
    if (it->key.cfg_branch == cfg_branch) {
      if (it->exec) cudaGraphExecDestroy(it->exec);
      it = entries.erase(it);
    } else {
      ++it;
    }
  }
}

void DitGraphCache::clear() noexcept {
  for (GraphEntry& entry : entries) {
    if (entry.exec) {
      cudaGraphExecDestroy(entry.exec);
      entry.exec = nullptr;
    }
  }
  entries.clear();
}

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps,
                           const plan::Settings& attention, cudaStream_t stream) {
  if (attention.cuda_graph == plan::CudaGraph::off) return {false, "disabled"};
  if (model.hessian_capture != nullptr) return {false, "hessian_capture"};
  if (stream == nullptr) return {false, "default_stream"};
  if (model.resident_blocks < block_count) return {false, "streamed_blocks"};

  const layout::Layout& layout = request.layout;
  if (plan::reuse_max_blocks(attention) > 0 && plan::reusable_begin(layout) < layout.rows &&
      step >= attention.reuse_anchor) {
    return {false, "reuse_cache"};
  }

  const plan::Position at0{.step = step, .steps = steps, .block = 0, .layout = &layout};
  if (!plan::is_dense_step(attention, at0)) return {false, "spark_reblock"};

  const int ref_begin = layout.ref_video_begin;
  const int ref_end = std::min(layout.ref_video_end, layout.rows);
  if (model.ref_lora != nullptr && ref_end > ref_begin) return {false, "ref_lora"};

  const Buffers& b = model.buffers;
  if (b.step_curve == nullptr || b.step_ranges == nullptr || b.timesteps <= 0 || b.range_count <= 0 ||
      b.range_count > b.step_ranges_cap) {
    return {false, "no_staging"};
  }

  if (attention.cuda_graph == plan::CudaGraph::auto_ && layout.rows > k_auto_max_tokens)
    return {false, "tokens_above_auto"};

  return {true, nullptr};
}

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, const plan::Settings& attention,
                         cudaStream_t stream, EagerBlocksFn run_eager, void* ctx) {
  const GraphGate gate = check_graph_gate(model, request, step, steps, attention, stream);
  if (!gate.eligible) {
    perf::state().cuda_graph.record_off(gate.reason);
    run_eager(ctx, true);
    return;
  }

  if (!model.graph_cache) model.graph_cache = std::make_unique<DitGraphCache>();
  DitGraphCache& cache = *model.graph_cache;
  Buffers& b = model.buffers;
  const layout::Layout& layout = request.layout;
  const WarmShapeKey shape = make_warm_shape_key(model, layout.rows);
  const bool chunked_qkv = b.qkv_chunk > 0 && linear::is_quantized(model.profile.precision.weights);
  const bool has_lagged = chunked_qkv && all_qkv_stats_valid(b);

  if (chunked_qkv && !has_lagged) {
    run_eager(ctx, true);
    cache.mark_warmed(shape);
    if (steps < 2) perf::state().cuda_graph.record_off("single_step");
    return;
  }

  const GraphKey key = make_graph_key(model, layout, has_lagged, true, stream);
  if (GraphEntry* hit = cache.find(key)) {
    stage_step_tables(b, step, stream);
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream));
    merge_perf_snapshot(hit->perf);
    perf::state().cuda_graph.record_replay();
    return;
  }

  if (!cache.is_warmed(shape)) {
    run_eager(ctx, true);
    cache.mark_warmed(shape);
    if (steps < 2) perf::state().cuda_graph.record_off("single_step");
    return;
  }

  if (attention.cuda_graph == plan::CudaGraph::auto_ && steps < 2) {
    perf::state().cuda_graph.record_off("single_step");
    run_eager(ctx, true);
    return;
  }

  stage_step_tables(b, step, stream);
  const GraphPerfSnapshot saved_perf = take_perf_snapshot();
  set_perf_fusions({});

  const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (begin_err != cudaSuccess) {
    (void)cudaGetLastError();
    set_perf_fusions(saved_perf);
    const bool warn = attention.cuda_graph == plan::CudaGraph::on;
    perf::state().cuda_graph.record_off("capture_failed", warn);
    if (warn) perf::state().note("cuda_graph", cudaGetErrorName(begin_err));
    run_eager(ctx, true);
    return;
  }

  GraphHandle captured;
  cudaError_t end_err = cudaSuccess;
  {
    CaptureGuard cap_guard(stream);
    StagingGuard stage_guard(b.use_step_staging);
    try {
      run_eager(ctx, false);
    } catch (const std::exception& e) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
      if (cap_status != cudaStreamCaptureStatusInvalidated && !is_capture_exception(e)) {
        set_perf_fusions(saved_perf);
        throw;
      }
      cap_guard.disarm();
      cudaGraph_t discarded = nullptr;
      end_err = cudaStreamEndCapture(stream, &discarded);
      if (discarded) cudaGraphDestroy(discarded);
      (void)cudaGetLastError();
      set_perf_fusions(saved_perf);
      const bool warn = attention.cuda_graph == plan::CudaGraph::on;
      perf::state().cuda_graph.record_off("capture_failed", warn);
      if (warn) perf::state().note("cuda_graph", end_err != cudaSuccess ? cudaGetErrorName(end_err) : "capture_error");
      run_eager(ctx, true);
      return;
    }
    cap_guard.disarm();
    end_err = cudaStreamEndCapture(stream, &captured.graph);
  }

  const GraphPerfSnapshot captured_perf = take_perf_snapshot();
  set_perf_fusions(saved_perf);

  if (end_err != cudaSuccess || captured.graph == nullptr) {
    (void)cudaGetLastError();
    const bool warn = attention.cuda_graph == plan::CudaGraph::on;
    perf::state().cuda_graph.record_off("capture_failed", warn);
    if (warn) perf::state().note("cuda_graph", cudaGetErrorName(end_err));
    run_eager(ctx, true);
    return;
  }

  cudaGraphExec_t exec = nullptr;
  const cudaError_t inst_err = cudaGraphInstantiate(&exec, captured.graph, 0);
  if (inst_err != cudaSuccess || exec == nullptr) {
    (void)cudaGetLastError();
    const bool warn = attention.cuda_graph == plan::CudaGraph::on;
    perf::state().cuda_graph.record_off("capture_failed", warn);
    if (warn) perf::state().note("cuda_graph", cudaGetErrorName(inst_err));
    run_eager(ctx, true);
    return;
  }

  cache.insert(key, exec, captured_perf);
  merge_perf_snapshot(captured_perf);
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  perf::state().cuda_graph.record_capture();
  perf::state().cuda_graph.record_replay();
}

}

#pragma once

#include "models/common/graph.h"
#include "models/h3/dit.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::model {

inline constexpr int resolve_out_chunk(int qkv_chunk, int head_groups) noexcept {
  return head_groups > 1 ? qkv_chunk : 0;
}

struct WarmShapeKey {
  int device = 0;
  int rows = 0;
  int qkv_chunk = 0;
  int out_chunk = 0;
  int head_groups = 1;
  int swiglu_chunk = 0;
  bool swiglu_quant = true;
  linear::Format weights = linear::Format::int8;
  linear::Path linear = linear::Path::base;
  attn::Path dense = attn::Path::mma_int8;
  attn::Path sparse = attn::Path::mma_int8;
  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  int device = 0;
  int rows = 0;
  int qkv_chunk = 0;
  int out_chunk = 0;
  int head_groups = 1;
  int swiglu_chunk = 0;
  bool swiglu_quant = true;
  int timesteps = 0;
  int range_count = 0;
  int cfg_branch = 0;
  bool has_lagged = false;
  linear::Format weights = linear::Format::int8;
  linear::Path linear = linear::Path::base;
  attn::Path dense = attn::Path::mma_int8;
  attn::Path sparse = attn::Path::mma_int8;
  std::uintptr_t stream = 0;
  std::uintptr_t h_ptr = 0;
  std::uintptr_t attn_ptr = 0;
  std::uintptr_t y_ptr = 0;
  std::uintptr_t adaln_ptr = 0;
  std::uintptr_t attn_scratch_ptr = 0;
  std::uintptr_t out_scratch_ptr = 0;
  std::uintptr_t mlp_scratch_ptr = 0;
  std::size_t attn_scratch_bytes = 0;
  std::size_t out_scratch_bytes = 0;
  std::size_t mlp_scratch_bytes = 0;
  std::size_t attn_ws_bytes = 0;
  std::uintptr_t rope_ptr = 0;
  std::uintptr_t plan_state_ptr = 0;
  std::uintptr_t plan_scratch_ptr = 0;
  std::uintptr_t ref_branch_scratch_ptr = 0;
  std::uintptr_t step_curve_ptr = 0;
  std::uintptr_t step_ranges_ptr = 0;
  std::uintptr_t step_row_mod_ptr = 0;
  std::uintptr_t qkv_stats_ptr = 0;
  std::uintptr_t qkv_v_peak_next_ptr = 0;
  std::uint64_t weights_hash = 0;
  bool operator==(const GraphKey&) const = default;
};

struct GraphPerfSnapshot {
  perf::Fusion qkv_chunk;
  perf::Fusion quant_norm;
  perf::Fusion attn_gate;
  perf::Fusion swiglu_quant;
  perf::Fusion mlp_gate;
  std::size_t pdl_launches = 0;
};

using GraphEntry = GraphCacheEntry<GraphKey, GraphPerfSnapshot>;

struct DitGraphCache : GraphCache<GraphKey, GraphPerfSnapshot, k_max_graph_entries, WarmShapeKey> {
  void evict_branch(int cfg_branch) noexcept;
};

struct GraphGate {
  bool eligible = false;
  const char* reason = nullptr;
};

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps, float sigma,
                           const plan::Settings& attention, cudaStream_t stream);

using EagerBlocksFn = void (*)(void* ctx, bool allow_block_progress);

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, float sigma,
                         const plan::Settings& attention, cudaStream_t stream, EagerBlocksFn run_eager, void* ctx);

}

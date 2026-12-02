#pragma once

#include "core/perf.h"
#include "models/dit/model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace h3::model {

inline constexpr std::size_t k_max_graph_entries = 4;
inline constexpr std::size_t k_max_warm_shapes = 16;
inline constexpr int k_auto_max_tokens = 16384;

struct WarmShapeKey {
  int rows = 0;
  int qkv_chunk = 0;
  int swiglu_chunk = 0;
  linear::Format weights = linear::Format::int8;
  linear::Path linear = linear::Path::base;
  attn::Path dense = attn::Path::mma_int8;
  attn::Path sparse = attn::Path::mma_int8;
  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  int rows = 0;
  int qkv_chunk = 0;
  int swiglu_chunk = 0;
  int timesteps = 0;
  int range_count = 0;
  int cfg_branch = 0;
  bool has_lagged = false;
  bool is_dense = true;
  linear::Format weights = linear::Format::int8;
  linear::Path linear = linear::Path::base;
  attn::Path dense = attn::Path::mma_int8;
  attn::Path sparse = attn::Path::mma_int8;
  std::uintptr_t stream = 0;
  std::uintptr_t h_ptr = 0;
  std::uintptr_t attn_ws_ptr = 0;
  std::uintptr_t rope_ptr = 0;
  std::uintptr_t plan_state_ptr = 0;
  std::uintptr_t step_curve_ptr = 0;
  std::uintptr_t step_ranges_ptr = 0;
  std::uintptr_t qkv_stats_ptr = 0;
  std::uint64_t weights_hash = 0;
  bool operator==(const GraphKey&) const = default;
};

struct GraphPerfSnapshot {
  perf::Fusion qkv_chunk;
  perf::Fusion quant_norm;
  perf::Fusion attn_gate;
  perf::Fusion swiglu_quant;
  perf::Fusion mlp_gate;
};

struct GraphEntry {
  GraphKey key;
  cudaGraphExec_t exec = nullptr;
  GraphPerfSnapshot perf;
  std::uint64_t last_use = 0;
};

struct DitGraphCache {
  std::vector<GraphEntry> entries;
  std::vector<WarmShapeKey> warmed_shapes;
  std::uint64_t clock = 0;

  DitGraphCache() = default;
  ~DitGraphCache();
  DitGraphCache(const DitGraphCache&) = delete;
  DitGraphCache& operator=(const DitGraphCache&) = delete;

  bool is_warmed(const WarmShapeKey& shape) const;
  void mark_warmed(const WarmShapeKey& shape);
  GraphEntry* find(const GraphKey& key);
  GraphEntry& insert(const GraphKey& key, cudaGraphExec_t exec, const GraphPerfSnapshot& perf);
  void evict_branch(int cfg_branch) noexcept;
  void clear() noexcept;
};

struct GraphGate {
  bool eligible = false;
  const char* reason = nullptr;
};

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps,
                           const plan::Settings& attention, cudaStream_t stream);

using EagerBlocksFn = void (*)(void* ctx, bool allow_block_progress);

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, const plan::Settings& attention,
                         cudaStream_t stream, EagerBlocksFn run_eager, void* ctx);

}

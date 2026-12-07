#pragma once

#include <atomic>
#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define H3_HAS_NVTX 1
#define NVTX_AS_SYSTEM_HEADER
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace h3::perf {

struct Fusion {
  bool seen = false;
  bool off = false;
  bool warn_off = false;
  const char* reason = nullptr;

  void hit(bool active, const char* off_reason = nullptr, bool is_warn = true) {
    seen = true;
    if (!active && (!off || (is_warn && !warn_off))) {
      off = true;
      warn_off = is_warn;
      reason = off_reason ? off_reason : "unknown";
    }
  }
};

struct CudaGraphStats {
  bool seen = false;
  int captures = 0;
  int replays = 0;
  const char* off_reason = nullptr;
  bool warn_off = false;

  void record_off(const char* reason, bool is_warn = false) {
    seen = true;
    if (!off_reason || (is_warn && !warn_off)) {
      off_reason = reason ? reason : "unknown";
      warn_off = is_warn;
    }
  }
  void record_capture() {
    seen = true;
    ++captures;
  }
  void record_replay() {
    seen = true;
    ++replays;
  }
};

struct RefCacheStats {
  bool active = false;
  std::string steps;
  int ref_pct = 0;
};

struct State {
  Fusion qkv_chunk;
  Fusion quant_norm;
  Fusion attn_gate;
  Fusion swiglu_quant;
  Fusion mlp_gate;
  CudaGraphStats cuda_graph;
  RefCacheStats ref_cache;
  std::atomic<int> text_evictions{0};
  std::atomic<int> heap_parks{0};
  const char* heap_park_reason = nullptr;
  bool overlap_encode = false;
  int gpu_limit = 100;
  std::string vram_plan;
  mutable std::mutex notes_mu;
  std::unordered_map<std::string, std::pair<std::size_t, std::string>> notes;

  void reset();
  void record_heap_park(const char* reason);
  void note(const char* tag, const char* reason);
  std::string cuda_graph_summary() const;
  std::string ref_cache_summary() const;
  void emit(int streamed_blocks, int total_blocks, double enc_ms, double dit_ms, double vae_ms, double total_ms) const;
};

State& state();

struct Range {
#ifdef H3_HAS_NVTX
  explicit Range(const char* name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
#else
  explicit Range(const char*) {}
#endif
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

}

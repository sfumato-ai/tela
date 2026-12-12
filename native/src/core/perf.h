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
#define TELA_HAS_NVTX 1
#define NVTX_AS_SYSTEM_HEADER
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace tela::perf {

struct Fusion {
  std::atomic<bool> seen{false};
  std::atomic<bool> off{false};
  std::atomic<bool> warn_off{false};
  std::atomic<const char*> reason{nullptr};

  Fusion() noexcept = default;
  Fusion(const Fusion& o) noexcept
      : seen(o.seen.load(std::memory_order_acquire)),
        off(o.off.load(std::memory_order_acquire)),
        warn_off(o.warn_off.load(std::memory_order_acquire)),
        reason(o.reason.load(std::memory_order_acquire)) {}
  Fusion& operator=(const Fusion& o) noexcept {
    if (this != &o) {
      reason.store(o.reason.load(std::memory_order_acquire), std::memory_order_relaxed);
      warn_off.store(o.warn_off.load(std::memory_order_acquire), std::memory_order_relaxed);
      off.store(o.off.load(std::memory_order_acquire), std::memory_order_relaxed);
      seen.store(o.seen.load(std::memory_order_acquire), std::memory_order_release);
    }
    return *this;
  }

  void reset() noexcept {
    seen.store(false, std::memory_order_relaxed);
    off.store(false, std::memory_order_relaxed);
    warn_off.store(false, std::memory_order_relaxed);
    reason.store(nullptr, std::memory_order_release);
  }

  void hit(bool active, const char* off_reason = nullptr, bool is_warn = true) noexcept {
    if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
    if (active) return;
    const bool was_off = off.load(std::memory_order_acquire);
    const bool was_warn = warn_off.load(std::memory_order_acquire);
    if (!was_off || (is_warn && !was_warn)) {
      reason.store(off_reason ? off_reason : "unknown", std::memory_order_relaxed);
      if (is_warn) warn_off.store(true, std::memory_order_release);
      off.store(true, std::memory_order_release);
    }
  }
};

namespace detail {

inline void latch_off(std::atomic<const char*>& slot, std::atomic<bool>& warn_slot, const char* reason,
                      bool is_warn) noexcept {
  const char* val = reason ? reason : "unknown";
  if (!is_warn) {
    const char* expected = nullptr;
    (void)slot.compare_exchange_strong(expected, val, std::memory_order_release, std::memory_order_relaxed);
    return;
  }
  if (!warn_slot.load(std::memory_order_acquire)) {
    slot.store(val, std::memory_order_release);
    warn_slot.store(true, std::memory_order_release);
  }
}

}

struct CudaGraphStats {
  std::atomic<bool> seen{false};
  std::atomic<int> captures{0};
  std::atomic<int> replays{0};
  std::atomic<int> nodes{0};
  std::atomic<const char*> off_reason{nullptr};
  std::atomic<bool> warn_off{false};

  void reset() noexcept {
    seen.store(false, std::memory_order_relaxed);
    captures.store(0, std::memory_order_relaxed);
    replays.store(0, std::memory_order_relaxed);
    nodes.store(0, std::memory_order_relaxed);
    off_reason.store(nullptr, std::memory_order_relaxed);
    warn_off.store(false, std::memory_order_release);
  }

  static bool is_expected_off(const char* reason) noexcept {
    if (!reason) return false;
    const std::string_view r(reason);
    return r == "user" || r == "not_applicable" || r == "disabled" || r == "single_step" || r == "gpu_limit" ||
           r == "hessian_capture" || r == "short_run";
  }

  void record_off(const char* reason, bool is_warn) noexcept {
    detail::latch_off(off_reason, warn_off, reason, is_warn);
    seen.store(true, std::memory_order_release);
  }

  void record_off(const char* reason) noexcept { record_off(reason, !is_expected_off(reason)); }

  void record_capture(int graph_nodes = 0) noexcept {
    if (graph_nodes > 0) nodes.store(graph_nodes, std::memory_order_relaxed);
    captures.fetch_add(1, std::memory_order_release);
    seen.store(true, std::memory_order_release);
  }

  void record_replay(int graph_nodes = 0) noexcept {
    if (graph_nodes > 0) nodes.store(graph_nodes, std::memory_order_relaxed);
    replays.fetch_add(1, std::memory_order_release);
    seen.store(true, std::memory_order_release);
  }
};

struct PdlStats {
  std::atomic<bool> seen{false};
  std::atomic<std::size_t> launches{0};
  std::atomic<const char*> off_reason{nullptr};
  std::atomic<bool> warn_off{false};
  std::atomic<bool> force_off{false};

  void reset() noexcept {
    seen.store(false, std::memory_order_relaxed);
    launches.store(0, std::memory_order_relaxed);
    off_reason.store(nullptr, std::memory_order_relaxed);
    warn_off.store(false, std::memory_order_release);
  }

  static bool is_expected_off(const char* reason) noexcept {
    if (!reason) return false;
    const std::string_view r(reason);
    return r == "sm<90" || r == "user";
  }

  void record_launch(std::size_t count = 1) noexcept {
    launches.fetch_add(count, std::memory_order_release);
    seen.store(true, std::memory_order_release);
  }

  void record_off(const char* reason, bool is_warn) noexcept {
    detail::latch_off(off_reason, warn_off, reason, is_warn);
    seen.store(true, std::memory_order_release);
  }

  void record_off(const char* reason) noexcept { record_off(reason, !is_expected_off(reason)); }
};

struct L2PinStats {
  std::atomic<bool> seen{false};
  std::atomic<std::size_t> pinned_bytes{0};
  std::atomic<std::size_t> l2_bytes{0};
  std::atomic<const char*> off_reason{nullptr};
  std::atomic<bool> warn_off{false};

  void reset() noexcept {
    seen.store(false, std::memory_order_relaxed);
    pinned_bytes.store(0, std::memory_order_relaxed);
    l2_bytes.store(0, std::memory_order_relaxed);
    off_reason.store(nullptr, std::memory_order_relaxed);
    warn_off.store(false, std::memory_order_release);
  }

  static bool is_expected_off(const char* reason) noexcept {
    if (!reason) return false;
    const std::string_view r(reason);
    return r == "unsupported" || r == "small_l2" || r == "not_applicable" || r == "user";
  }

  void record_on(std::size_t pinned, std::size_t l2) noexcept {
    l2_bytes.store(l2, std::memory_order_relaxed);
    pinned_bytes.store(pinned, std::memory_order_release);
    seen.store(true, std::memory_order_release);
  }

  void record_off(const char* reason, bool is_warn) noexcept {
    detail::latch_off(off_reason, warn_off, reason, is_warn);
    seen.store(true, std::memory_order_release);
  }

  void record_off(const char* reason) noexcept { record_off(reason, !is_expected_off(reason)); }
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
  PdlStats pdl;
  L2PinStats l2_pin;
  RefCacheStats ref_cache;
  std::atomic<int> text_evictions{0};
  std::atomic<int> heap_parks{0};
  std::atomic<const char*> heap_park_reason{nullptr};
  std::atomic<bool> overlap_encode{false};
  std::atomic<int> gpu_limit{100};
  std::string vram_plan;
  mutable std::mutex notes_mu;
  std::unordered_map<std::string, std::pair<std::size_t, std::string>> notes;

  void reset();
  void record_heap_park(const char* reason);
  void set_ref_cache(RefCacheStats stats);
  void set_vram_plan(std::string plan);
  void note(const char* tag, const char* reason);
  std::string cuda_graph_summary() const;
  std::string pdl_summary() const;
  std::string l2_pin_summary() const;
  std::string ref_cache_summary() const;
  std::string format_summary(int streamed_blocks, int total_blocks, double enc_ms, double dit_ms, double vae_ms,
                             double total_ms) const;
  std::string format_warnings() const;
  void emit(int streamed_blocks, int total_blocks, double enc_ms, double dit_ms, double vae_ms, double total_ms) const;
};

State& state();

struct Range {
#ifdef TELA_HAS_NVTX
  explicit Range(const char* name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
#else
  explicit Range(const char*) {}
#endif
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

}

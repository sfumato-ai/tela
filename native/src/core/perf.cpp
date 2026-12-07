#include "core/perf.h"

#include <format>
#include <string>

#include "core/log.h"

namespace h3::perf {
namespace {

std::string format_fusion(const Fusion& f) {
  if (!f.seen) return "N/A";
  if (!f.off) return "ON";
  return std::format("OFF({})", f.reason ? f.reason : "unknown");
}

}

State& state() {
  static State s;
  return s;
}

void State::reset() {
  qkv_chunk = quant_norm = attn_gate = swiglu_quant = mlp_gate = {};
  cuda_graph = {};
  ref_cache = {};
  text_evictions.store(0, std::memory_order_relaxed);
  heap_parks.store(0, std::memory_order_relaxed);
  heap_park_reason = nullptr;
  overlap_encode = false;
  gpu_limit = 100;
  vram_plan.clear();
  std::lock_guard<std::mutex> lk(notes_mu);
  notes.clear();
}

void State::record_heap_park(const char* reason) {
  heap_parks.fetch_add(1, std::memory_order_relaxed);
  if (!heap_park_reason && reason) heap_park_reason = reason;
}

void State::note(const char* tag, const char* reason) {
  std::lock_guard<std::mutex> lk(notes_mu);
  auto& entry = notes[tag ? tag : "unknown"];
  ++entry.first;
  if (entry.second.empty() && reason && *reason) entry.second = reason;
}

std::string State::cuda_graph_summary() const {
  if (!cuda_graph.seen) return "N/A";
  if (cuda_graph.replays > 0) {
    if (cuda_graph.off_reason)
      return std::format("ON(replays={},partial={})", cuda_graph.replays, cuda_graph.off_reason);
    return std::format("ON(replays={})", cuda_graph.replays);
  }
  return std::format("OFF({})", cuda_graph.off_reason ? cuda_graph.off_reason : "disabled");
}

std::string State::ref_cache_summary() const {
  if (!ref_cache.active) return "OFF";
  return std::format("ON(steps={},ref={}%)", ref_cache.steps, ref_cache.ref_pct);
}

void State::emit(int streamed_blocks, int total_blocks, double enc_ms, double dit_ms, double vae_ms,
                 double total_ms) const {
  const int text_ev = text_evictions.load(std::memory_order_relaxed);
  const int parks = heap_parks.load(std::memory_order_relaxed);
  const std::string limit_field = gpu_limit < 100 ? std::format(" gpu_limit={}%", gpu_limit) : std::string{};
  const std::string vram_field = vram_plan.empty() ? std::string{} : (" vram_plan=" + vram_plan);
  log(std::format(
      "[tela:perf] qkv_chunk={} quant_norm={} attn_gate={} swiglu_quant={} mlp_gate={} cuda_graph={} ref_cache={} "
      "text_evictions={} heap_parks={} streamed_blocks={}/{} overlap_encode={}{} "
      "enc={:.2f}s dit={:.2f}s vae={:.2f}s total={:.2f}s{}",
      format_fusion(qkv_chunk), format_fusion(quant_norm), format_fusion(attn_gate),
      format_fusion(swiglu_quant), format_fusion(mlp_gate), cuda_graph_summary(), ref_cache_summary(), text_ev, parks,
      streamed_blocks, total_blocks, overlap_encode ? "ON" : "OFF", limit_field, enc_ms / 1000.0, dit_ms / 1000.0,
      vae_ms / 1000.0, total_ms / 1000.0, vram_field), {});

  std::string warns;
  auto add_warn = [&](std::string_view item) {
    if (!warns.empty()) warns += "; ";
    warns += item;
  };
  for (const auto& [name, f] : {std::pair{"qkv_chunk", &qkv_chunk}, std::pair{"quant_norm", &quant_norm},
                                std::pair{"attn_gate", &attn_gate}, std::pair{"swiglu_quant", &swiglu_quant},
                                std::pair{"mlp_gate", &mlp_gate}}) {
    if (f->warn_off) add_warn(std::format("{}=OFF({})", name, f->reason ? f->reason : "unknown"));
  }
  if (cuda_graph.warn_off)
    add_warn(std::format("cuda_graph=OFF({})", cuda_graph.off_reason ? cuda_graph.off_reason : "unknown"));
  if (text_ev > 0) add_warn(std::format("text_evictions={} (text_encoder evicted after encode_prompt)", text_ev));
  if (parks > 0) add_warn(std::format("heap_parks={} ({})", parks, heap_park_reason ? heap_park_reason : "vram"));
  {
    std::lock_guard<std::mutex> lk(notes_mu);
    for (const auto& [tag, info] : notes)
      add_warn(std::format("{}(x{}: {})", tag, info.first,
                           info.second.empty() ? std::string_view("fallback") : std::string_view(info.second)));
  }
  if (!warns.empty()) log("[tela:perf:warn] " + warns, {});
}

}

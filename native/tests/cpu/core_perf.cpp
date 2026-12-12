#include "check.h"
#include "core/perf.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace {

using check::require;
namespace perf = tela::perf;

bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

void test_reset_and_defaults() {
  perf::State st;
  require(st.cuda_graph_summary() == "N/A", "fresh cuda_graph must be N/A");
  require(st.pdl_summary() == "N/A", "fresh pdl must be N/A");
  require(st.l2_pin_summary() == "N/A", "fresh l2_pin must be N/A");
  require(st.ref_cache_summary() == "OFF", "fresh ref_cache must be OFF");
  require(st.format_warnings().empty(), "fresh state must have zero warnings");

  st.qkv_chunk.hit(true);
  st.cuda_graph.record_capture(412);
  st.cuda_graph.record_replay(412);
  st.pdl.record_launch(250);
  st.l2_pin.record_on(48ull << 20, 72ull << 20);
  st.text_evictions.store(2);
  st.record_heap_park("vram_cap");
  st.overlap_encode.store(true);
  st.gpu_limit.store(60);
  st.set_ref_cache({.active = true, .steps = "1..5", .ref_pct = 33});
  st.set_vram_plan("resident=50/50");
  st.note("test_tag", "test_reason");

  st.reset();
  require(st.cuda_graph_summary() == "N/A", "reset must clear cuda_graph");
  require(st.cuda_graph.captures.load() == 0 && st.cuda_graph.replays.load() == 0 && st.cuda_graph.nodes.load() == 0,
          "reset must zero cuda_graph counters");
  require(st.pdl_summary() == "N/A" && st.pdl.launches.load() == 0, "reset must clear pdl");
  require(st.l2_pin_summary() == "N/A" && st.l2_pin.pinned_bytes.load() == 0 && st.l2_pin.l2_bytes.load() == 0,
          "reset must clear l2_pin");
  require(st.ref_cache_summary() == "OFF", "reset must clear ref_cache");
  require(st.gpu_limit.load() == 100 && !st.overlap_encode.load(), "reset must restore gpu_limit and overlap_encode");
  require(st.format_warnings().empty(), "reset must clear all warnings and notes");
}

void test_cuda_graph_formatting_and_warnings() {
  perf::State st;
  st.cuda_graph.record_capture(412);
  for (int i = 0; i < 5; ++i) st.cuda_graph.record_replay(412);
  require(st.cuda_graph_summary() == "ON(nodes=412,replays=5)",
          "expected ON(nodes=412,replays=5), got " + st.cuda_graph_summary());
  require(st.format_warnings().empty(), "active cuda_graph must not warn");

  st.reset();
  st.cuda_graph.record_replay(320);
  st.cuda_graph.record_replay(320);
  require(st.cuda_graph_summary() == "ON(nodes=320,replays=2)",
          "warm replay without capture must still report nodes, got " + st.cuda_graph_summary());

  st.reset();
  st.cuda_graph.record_off("partial_step", false);
  st.cuda_graph.record_replay(128);
  require(st.cuda_graph_summary() == "ON(nodes=128,replays=1,partial=partial_step)",
          "partial graph replay summary mismatch: " + st.cuda_graph_summary());
  require(st.format_warnings().empty(), "non-warn partial reason must not warn");

  st.reset();
  st.cuda_graph.record_replay(256);
  st.cuda_graph.record_off("capture_failed");
  require(st.cuda_graph_summary() == "ON(nodes=256,replays=1,partial=capture_failed)",
          "warn partial graph replay summary mismatch: " + st.cuda_graph_summary());
  {
    const std::string warns = st.format_warnings();
    require(contains(warns, "cuda_graph=ON(partial=capture_failed)"),
            "partial replay warning must report cuda_graph=ON(partial=capture_failed), got '" + warns + "'");
    require(!contains(warns, "cuda_graph=OFF("),
            "partial replay warning must not contradict ON summary with OFF, got '" + warns + "'");
  }

  for (const char* expected_off :
       {"user", "not_applicable", "disabled", "single_step", "gpu_limit", "hessian_capture"}) {
    st.reset();
    st.cuda_graph.record_off(expected_off);
    require(st.cuda_graph_summary() == std::string("OFF(") + expected_off + ")",
            std::string("cuda_graph expected off summary mismatch: ") + st.cuda_graph_summary());
    require(st.format_warnings().empty(),
            std::string("cuda_graph=OFF(") + expected_off + ") must not warn, got " + st.format_warnings());
  }

  for (const char* unexpected_off :
       {"tokens_above_auto", "streamed_branch", "spark_reblock", "capture_failed", "streamed_blocks"}) {
    st.reset();
    st.cuda_graph.record_off(unexpected_off);
    const std::string want = std::string("cuda_graph=OFF(") + unexpected_off + ")";
    require(st.cuda_graph_summary() == std::string("OFF(") + unexpected_off + ")",
            "unexpected off summary mismatch: " + st.cuda_graph_summary());
    require(contains(st.format_warnings(), want),
            "expected warning '" + want + "', got '" + st.format_warnings() + "'");
  }

  st.reset();
  st.cuda_graph.record_off("user");
  require(st.format_warnings().empty(), "initial user off must not warn");
  st.cuda_graph.record_off("capture_failed");
  require(contains(st.format_warnings(), "cuda_graph=OFF(capture_failed)"),
          "unexpected off must upgrade prior non-warn reason");
}

void test_pdl_formatting_and_warnings() {
  perf::State st;
  st.pdl.record_launch(100);
  st.pdl.record_launch(150);
  require(st.pdl_summary() == "ON(launches=250)", "expected ON(launches=250), got " + st.pdl_summary());
  require(st.format_warnings().empty(), "active pdl must not warn");

  for (const char* expected_off : {"sm<90", "user"}) {
    st.reset();
    st.pdl.record_off(expected_off);
    require(st.pdl_summary() == std::string("OFF(") + expected_off + ")",
            "pdl expected off summary mismatch: " + st.pdl_summary());
    require(st.format_warnings().empty(),
            std::string("pdl=OFF(") + expected_off + ") must not warn, got " + st.format_warnings());
  }

  for (const char* unexpected_off : {"not_enabled", "unsupported_driver"}) {
    st.reset();
    st.pdl.record_off(unexpected_off);
    const std::string want = std::string("pdl=OFF(") + unexpected_off + ")";
    require(st.pdl_summary() == std::string("OFF(") + unexpected_off + ")",
            "pdl unexpected off summary mismatch: " + st.pdl_summary());
    require(contains(st.format_warnings(), want),
            "expected warning '" + want + "', got '" + st.format_warnings() + "'");
  }

  st.reset();
  st.pdl.record_off("not_enabled");
  st.pdl.record_launch(12);
  require(st.pdl_summary() == "ON(launches=12)", "recorded launches must take precedence over prior off");
  require(st.format_warnings().empty(), "active pdl launches must suppress pdl=OFF warning");
}

void test_l2_pin_formatting_and_warnings() {
  perf::State st;
  st.l2_pin.record_on(48ull << 20, 72ull << 20);
  require(st.l2_pin_summary() == "ON(48.0/72.0MiB)", "expected ON(48.0/72.0MiB), got " + st.l2_pin_summary());
  require(st.format_warnings().empty(), "active l2_pin must not warn");

  st.reset();
  st.l2_pin.record_on((9ull << 19), 6ull << 20);
  require(st.l2_pin_summary() == "ON(4.5/6.0MiB)", "expected fractional ON(4.5/6.0MiB), got " + st.l2_pin_summary());

  for (const char* expected_off : {"unsupported", "small_l2", "not_applicable", "user"}) {
    st.reset();
    st.l2_pin.record_off(expected_off);
    require(st.l2_pin_summary() == std::string("OFF(") + expected_off + ")",
            "l2_pin expected off summary mismatch: " + st.l2_pin_summary());
    require(st.format_warnings().empty(),
            std::string("l2_pin=OFF(") + expected_off + ") must not warn, got " + st.format_warnings());
  }

  for (const char* unexpected_off : {"not_enabled", "set_limit_failed"}) {
    st.reset();
    st.l2_pin.record_off(unexpected_off);
    const std::string want = std::string("l2_pin=OFF(") + unexpected_off + ")";
    require(st.l2_pin_summary() == std::string("OFF(") + unexpected_off + ")",
            "l2_pin unexpected off summary mismatch: " + st.l2_pin_summary());
    require(contains(st.format_warnings(), want),
            "expected warning '" + want + "', got '" + st.format_warnings() + "'");
  }

  st.reset();
  st.l2_pin.record_off("not_enabled");
  st.l2_pin.record_on(32ull << 20, 96ull << 20);
  require(st.l2_pin_summary() == "ON(32.0/96.0MiB)", "recorded l2_pin must take precedence over prior off");
  require(st.format_warnings().empty(), "active l2_pin must suppress l2_pin=OFF warning");
}

void test_full_summary_and_combined_warnings() {
  perf::State st;
  st.qkv_chunk.hit(false, "rows<=32k", false);
  st.quant_norm.hit(true);
  st.attn_gate.hit(true);
  st.swiglu_quant.hit(true);
  st.mlp_gate.hit(true);
  st.cuda_graph.record_capture(412);
  for (int i = 0; i < 5; ++i) st.cuda_graph.record_replay(412);
  st.pdl.record_launch(250);
  st.l2_pin.record_on(48ull << 20, 72ull << 20);
  st.set_vram_plan("resident=50/50");

  const std::string line = st.format_summary(0, 50, 1420.0, 850.0, 210.0, 2550.0);
  const std::string expected =
      "[tela:perf] qkv_chunk=OFF(rows<=32k) quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON "
      "cuda_graph=ON(nodes=412,replays=5) pdl=ON(launches=250) l2_pin=ON(48.0/72.0MiB) ref_cache=OFF "
      "text_evictions=0 heap_parks=0 streamed_blocks=0/50 overlap_encode=OFF "
      "enc=1.42s dit=0.85s vae=0.21s total=2.55s vram_plan=resident=50/50";
  require(line == expected, "summary line mismatch:\n  got:  " + line + "\n  want: " + expected);
  require(st.format_warnings().empty(), "healthy summary must emit zero warnings");

  st.reset();
  st.cuda_graph.record_off("spark_reblock");
  st.pdl.record_off("not_enabled");
  st.l2_pin.record_off("not_enabled");
  st.text_evictions.store(1);
  st.record_heap_park("dwd_vram");
  const std::string warns = st.format_warnings();
  require(contains(warns, "cuda_graph=OFF(spark_reblock)"), "missing cuda_graph warning: " + warns);
  require(contains(warns, "pdl=OFF(not_enabled)"), "missing pdl warning: " + warns);
  require(contains(warns, "l2_pin=OFF(not_enabled)"), "missing l2_pin warning: " + warns);
  require(contains(warns, "text_evictions=1"), "missing text_evictions warning: " + warns);
  require(contains(warns, "heap_parks=1 (dwd_vram)"), "missing heap_parks warning: " + warns);
}

}

int main() {
  test_reset_and_defaults();
  test_cuda_graph_formatting_and_warnings();
  test_pdl_formatting_and_warnings();
  test_l2_pin_formatting_and_warnings();
  test_full_summary_and_combined_warnings();
  return 0;
}

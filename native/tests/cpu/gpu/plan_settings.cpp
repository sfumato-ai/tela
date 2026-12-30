#include "common/test_support.h"
#include "plan/types.h"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

using namespace tela;
using check::require;

void expect_rejected(const char* key, const char* value, int max_blocks = 40) {
  plan::Settings s;
  const std::string err = check::error_of([&] { plan::set(s, key, value, max_blocks); });
  require(!err.empty(), std::string(key) + "=" + value + " must throw");
  require(err.find(key) != std::string::npos,
          std::string(key) + "=" + value + " error must mention key, got: " + err);
}

void test_model_dims_helpers() {
  constexpr plan::ModelDims empty{};
  static_assert(empty.effective_kv_heads() == 0);
  static_assert(empty.effective_boundary_dim() == 0);

  constexpr plan::ModelDims mha{50, 56, 128, 5376};
  static_assert(mha.blocks == 50 && mha.heads == 56 && mha.head_dim == 128 && mha.hidden == 5376);
  static_assert(mha.kv_heads == 0 && mha.boundary_dim == 0);
  static_assert(mha.effective_kv_heads() == 56);
  static_assert(mha.effective_boundary_dim() == 5376);

  constexpr plan::ModelDims gqa_mhc{
      .blocks = 40,
      .heads = 64,
      .head_dim = 128,
      .hidden = 6144,
      .kv_heads = 8,
      .boundary_dim = 24576,
  };
  static_assert(gqa_mhc.effective_kv_heads() == 8);
  static_assert(gqa_mhc.effective_boundary_dim() == 24576);

  constexpr plan::ModelDims neg{40, 64, 128, 6144, -2, -1};
  static_assert(neg.effective_kv_heads() == 64);
  static_assert(neg.effective_boundary_dim() == 6144);
  require(gqa_mhc.heads / gqa_mhc.effective_kv_heads() == 8, "GQA 64:8 ratio");
  require(gqa_mhc.effective_boundary_dim() == 4 * gqa_mhc.hidden, "4-stream mHC boundary dim");
}

void test_spark_flags() {
  plan::Settings s;
  require(plan::set(s, "spark", "on", 40) && s.variant == plan::Variant::spark, "spark=on");
  require(plan::set(s, "spark", "0", 40) && s.variant == plan::Variant::dense, "spark=0");
  require(plan::set(s, "spark", "", 40) && s.variant == plan::Variant::spark, "spark empty=on");
  require(plan::set(s, "spark", "off", 40) && s.variant == plan::Variant::dense, "spark=off");
  expect_rejected("spark", "maybe");

  require(plan::set(s, "spark_warmup", "0.25", 40) && std::fabs(s.warmup - 0.25f) < 1e-6f && s.warmup_explicit,
          "spark_warmup underscore");
  require(plan::set(s, "spark-warmup", "0", 40) && s.warmup == 0.f, "spark-warmup=0");
  require(plan::set(s, "spark-warmup", "1", 40) && s.warmup == 1.f, "spark-warmup=1");
  expect_rejected("spark-warmup", "-0.01");
  expect_rejected("spark-warmup", "1.01");
  expect_rejected("spark-warmup", "nan");

  require(plan::set(s, "spark-min-rows", "0", 40) && s.min_rows == 0, "spark-min-rows=0");
  require(plan::set(s, "spark_min_rows", "16384", 40) && s.min_rows == 16384, "spark_min_rows=16384");
  expect_rejected("spark-min-rows", "-1");

  require(plan::set(s, "spark-topk", "0.15", 40) && std::fabs(s.topk - 0.15f) < 1e-6f, "spark-topk");
  expect_rejected("spark-topk", "0");
  expect_rejected("spark-topk", "1");
  expect_rejected("spark-topk", "-0.5");

  require(plan::set(s, "spark-tau", "1.5", 40) && std::fabs(s.tau - 1.5f) < 1e-6f, "spark-tau");
  expect_rejected("spark-tau", "0");
  expect_rejected("spark-tau", "-2");
  expect_rejected("spark-tau", "inf");

  require(plan::set(s, "spark-reblock-reuse", "off", 40) && !s.reblock_reuse, "spark-reblock-reuse=off");
  require(plan::set(s, "spark_reblock_reuse", "1", 40) && s.reblock_reuse, "spark_reblock_reuse=1");
  expect_rejected("spark-reblock-reuse", "yes");
}

void test_step_cache_and_reuse_flags() {
  plan::Settings s;
  require(plan::set(s, "step-cache", "reuse", 40), "step-cache=reuse");
  require(s.step_cache == plan::StepCache::reuse && s.reuse_blocks == 24 && s.reuse_adaptive && !s.reuse_explicit,
          "step-cache=reuse sets 60% adaptive blocks");

  plan::Settings auto_s;
  require(plan::set(auto_s, "step-cache", "reuse", 0), "step-cache=reuse max_blocks=0");
  require(auto_s.reuse_blocks == plan::k_reuse_auto && auto_s.reuse_adaptive, "max_blocks=0 uses k_reuse_auto");

  require(plan::set(s, "step-cache", "tea", 40), "step-cache=tea");
  require(s.step_cache == plan::StepCache::tea && s.reuse_blocks == 0 && !s.reuse_adaptive, "tea clears default reuse");

  require(plan::set(s, "step-cache", "reuse+tea", 40), "step-cache=reuse+tea");
  require(s.step_cache == plan::StepCache::tea && s.reuse_blocks == 24 && s.reuse_adaptive, "reuse+tea enables reuse");

  require(plan::set(s, "step-cache", "taylor", 40), "step-cache=taylor");
  require(s.step_cache == plan::StepCache::taylor && s.reuse_blocks == 0 && !s.reuse_adaptive, "taylor");

  require(plan::set(s, "step-cache", "reuse+taylor", 40), "step-cache=reuse+taylor");
  require(s.step_cache == plan::StepCache::taylor && s.reuse_blocks == 24 && s.reuse_adaptive, "reuse+taylor");

  require(plan::set(s, "step-cache", "liteca", 40), "step-cache=liteca");
  require(s.step_cache == plan::StepCache::liteca && s.reuse_blocks == 0 && !s.reuse_adaptive && !s.reuse_explicit,
          "liteca");

  require(plan::set(s, "step-cache", "off", 40), "step-cache=off");
  require(s.step_cache == plan::StepCache::off && s.reuse_blocks == 0, "step-cache=off");
  expect_rejected("step-cache", "bogus");

  require(plan::set(s, "step_cache_thresh", "0.18", 40) && std::fabs(s.tea_threshold - 0.18f) < 1e-6f,
          "step-cache-thresh");
  expect_rejected("step-cache-thresh", "0");
  expect_rejected("step-cache-thresh", "-0.1");
  expect_rejected("step-cache-thresh", "inf");
  expect_rejected("step-cache-thresh", "nan");

  require(plan::set(s, "step-cache-alpha", "-1", 40) && s.taylor_alpha == -1.f, "alpha=-1");
  require(plan::set(s, "step_cache_alpha", "2", 40) && s.taylor_alpha == 2.f, "alpha=2");
  expect_rejected("step-cache-alpha", "-1.01");
  expect_rejected("step-cache-alpha", "2.01");
  expect_rejected("step-cache-alpha", "nan");

  require(plan::set(s, "reuse-schedule", "adaptive", 40) && s.reuse_adaptive && !s.reuse_explicit &&
              s.reuse_blocks == 24 && s.step_cache == plan::StepCache::reuse,
          "reuse-schedule=adaptive");
  require(plan::set(s, "reuse-schedule", "flat", 40) && !s.reuse_adaptive && s.reuse_explicit && s.reuse_blocks == 24,
          "reuse-schedule=flat");
  expect_rejected("reuse-schedule", "linear");

  require(plan::set(s, "reuse", "off", 40) && s.reuse_blocks == 0 && !s.reuse_explicit &&
              s.step_cache == plan::StepCache::off,
          "reuse=off");
  require(plan::set(s, "reuse", "on", 40) && s.reuse_blocks == 24 && s.reuse_explicit && !s.reuse_adaptive &&
              s.step_cache == plan::StepCache::reuse,
          "reuse=on");

  require(plan::set(s, "reuse-blocks", "12", 40) && s.reuse_blocks == 12 && s.reuse_explicit && !s.reuse_adaptive,
          "reuse-blocks=12");
  require(plan::set(s, "step-cache", "tea", 40) && s.reuse_blocks == 12 && s.reuse_explicit,
          "explicit reuse-blocks survives step-cache=tea");
  require(plan::set(s, "reuse-blocks", "0", 40) && s.reuse_blocks == 0 && !s.reuse_explicit, "reuse-blocks=0");
  expect_rejected("reuse-blocks", "-1", 40);
  expect_rejected("reuse-blocks", "41", 40);
  require(plan::set(s, "reuse_blocks", "100", 0) && s.reuse_blocks == 100, "reuse-blocks unbounded when max_blocks=0");

  require(plan::set(s, "reuse-anchor", "3", 40) && s.reuse_anchor == 3, "reuse-anchor=3");
  expect_rejected("reuse-anchor", "-1");
}

void test_chunk_swiglu_ref_cache_and_unknown() {
  plan::Settings s;
  require(plan::set(s, "qkv-chunk", "auto", 40) && s.qkv_chunk == -1, "qkv-chunk=auto");
  require(plan::set(s, "qkv-chunk", "off", 40) && s.qkv_chunk == 0, "qkv-chunk=off");
  require(plan::set(s, "qkv-chunk", "false", 40) && s.qkv_chunk == 0, "qkv-chunk=false");
  require(plan::set(s, "qkv-chunk", "0", 40) && s.qkv_chunk == 0, "qkv-chunk=0");
  require(plan::set(s, "qkv_chunk", "4096", 40) && s.qkv_chunk == 4096, "qkv_chunk=4096");
  expect_rejected("qkv-chunk", "32");
  expect_rejected("qkv-chunk", "100");
  expect_rejected("qkv-chunk", "-64");

  require(plan::set(s, "swiglu-quant", "off", 40) && !s.swiglu_quant, "swiglu-quant=off");
  require(plan::set(s, "swiglu_quant", "on", 40) && s.swiglu_quant, "swiglu_quant=on");

  require(plan::set(s, "ref-cache", "on", 40) && s.ref_cache == plan::RefCache::on && s.ref_cache_mask == 0,
          "ref-cache=on");
  require(plan::set(s, "ref-cache", "auto", 40) && s.ref_cache == plan::RefCache::auto_, "ref-cache=auto");
  require(plan::set(s, "ref-cache", "dna:3,7", 40) && s.ref_cache == plan::RefCache::steps &&
              s.ref_cache_mask == (1ULL | (1ULL << 3) | (1ULL << 7)),
          "ref-cache=dna:3,7 always sets bit 0");
  require(plan::ref_cache_mode_label(s) == "dna:0,3,7", "ref_cache_mode_label");
  require(plan::set(s, "ref_cache", "2,5", 40) && s.ref_cache == plan::RefCache::steps &&
              s.ref_cache_mask == (1ULL | (1ULL << 2) | (1ULL << 5)),
          "ref_cache numeric list");
  require(plan::set(s, "ref-cache", "off", 40) && s.ref_cache == plan::RefCache::off && s.ref_cache_mask == 0,
          "ref-cache=off");
  expect_rejected("ref-cache", "dna:");
  expect_rejected("ref-cache", "dna:64");
  expect_rejected("ref-cache", "dna:-1");
  expect_rejected("ref-cache", "dna:1,,2");

  const plan::Settings before = s;
  require(!plan::set(s, "unknown-flag", "123", 40), "unknown key returns false");
  require(s == before, "unknown key must not mutate settings");
}

}  // namespace

int main() {
  test_model_dims_helpers();
  test_spark_flags();
  test_step_cache_and_reuse_flags();
  test_chunk_swiglu_ref_cache_and_unknown();
  std::printf("[PASS] plan_settings\n");
  return 0;
}

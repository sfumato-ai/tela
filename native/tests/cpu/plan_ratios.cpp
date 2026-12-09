#include "check.h"
#include "kernels/attn/spark/reblock.h"
#include "plan/plan.h"

#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

using namespace h3;

namespace {

void spark_limits() {
  using check::require;
  for (int bytes : {0, 32 * 1024, 48 * 1024}) {
    require(attn::spark_max_node_rows_for_smem(bytes) == 0, "insufficient factor shared memory");
    require(attn::spark_max_sparse_rows_for_smem(bytes) == 0, "ineligible Spark budget");
  }
  require(attn::spark_max_node_rows_for_smem(99 * 1024) == 12416, "99 KiB node");
  require(attn::spark_max_node_rows_for_smem(163 * 1024) == 25472, "163 KiB node");
  require(attn::spark_max_node_rows_for_smem(227 * 1024) == 38592, "227 KiB node");
  require(attn::spark_max_sparse_rows_for_smem(99 * 1024) == 3178496, "99 KiB sparse rows");
  for (int bytes : {163 * 1024, 227 * 1024, std::numeric_limits<int>::max()})
    require(attn::spark_max_sparse_rows_for_smem(bytes) == 4194240, "16-bit tile cap");

  const auto dense = [](int sparse, int total) {
    plan::Settings settings{.variant = plan::Variant::spark, .warmup = 0.f, .min_rows = 0};
    plan::Layout layout;
    layout.rows = total;
    layout.segments = {{0, sparse, true}, {sparse, total, false}};
    return plan::is_dense_step(settings, {.steps = 1, .layout = &layout});
  };
  const int cap = attn::spark_max_sparse_rows();
  if (attn::spark_device_smem_optin() >= attn::spark_smem_ceiling)
    require(cap >= 3162112, "device or CPU fallback lost the 99 KiB capacity floor");
  require(dense(218280, 218408) == (cap < 218280), "1080p Spark eligibility");
  require(dense(17 * attn::tile - 1, 218408), "undersized root");
  require(dense(cap + 1, cap + 1), "oversized sparse domain");
  if (cap >= 218280) require(!dense(218280, attn::spark_max_total_rows), "last valid total row");
  require(dense(218280, attn::spark_max_total_rows + 1), "text overflows tile domain");
  require(dense(attn::spark_max_total_rows, attn::spark_max_total_rows + 1), "full sparse domain plus one text row");
  require(attn::reblock_bytes(197632, 56) == 3554912256ULL, "legacy workspace");
  require(attn::reblock_bytes(218280, 56) == 3926080768ULL, "lifted workspace");
}

void spark_samples() {
  for (const int n : {218280, 2097153}) {
    const auto samples = attn::hilbert_samples({1, 1, n});
    check::require(int(samples.size()) == n / attn::tile, "one sample per full tile");
    std::vector<bool> seen(n);
    for (int row : samples) {
      if (row < 0 || row >= n || seen[row]) throw std::runtime_error("invalid Hilbert sample");
      seen[row] = true;
    }
    if (n == 2097153)
      check::require(samples.front() == 47 && samples[16384] == 1572831 && samples.back() == 2097135,
                     "22-bit Hilbert midpoint ranks");
  }
}

}

int main() {
  return check::run("plan_ratios", [] {
    spark_limits();
    spark_samples();
    {
      plan::Settings s;
      check::require(plan::set(s, "step-cache", "reuse", 50), "set step-cache=reuse (50)");
      check::require(s.reuse_blocks == 30, "50 blocks default reuse == 30");
      check::require(s.reuse_adaptive, "50 blocks adaptive == true");
      check::require(plan::reuse_blocks_for_step(s, 1, 6, 50) == 24, "50 blocks step 1 == 24");
      check::require(plan::reuse_blocks_for_step(s, 2, 6, 50) == 30, "50 blocks step 2 == 30");
      check::require(plan::reuse_blocks_for_step(s, 3, 6, 50) == 36, "50 blocks step 3 == 36");
      check::require(plan::reuse_max_blocks(s, 50) == 36, "50 blocks max == 36");
    }

    {
      plan::Settings s;
      check::require(plan::set(s, "step-cache", "reuse", 60), "set step-cache=reuse (60)");
      check::require(s.reuse_blocks == 36, "60 blocks default reuse == 36");
      check::require(plan::reuse_blocks_for_step(s, 1, 6, 60) == 29, "60 blocks step 1 == 29");
      check::require(plan::reuse_blocks_for_step(s, 2, 6, 60) == 36, "60 blocks step 2 == 36");
      check::require(plan::reuse_blocks_for_step(s, 3, 6, 60) == 43, "60 blocks step 3 == 43");
      check::require(plan::reuse_max_blocks(s, 60) == 43, "60 blocks max == 43");
    }

    {
      plan::Settings s;
      check::require(plan::set(s, "step-cache", "reuse", 40), "set step-cache=reuse (40)");
      check::require(s.reuse_blocks == 24, "40 blocks default reuse == 24");
      check::require(plan::reuse_blocks_for_step(s, 1, 6, 40) == 19, "40 blocks step 1 == 19");
      check::require(plan::reuse_blocks_for_step(s, 2, 6, 40) == 24, "40 blocks step 2 == 24");
      check::require(plan::reuse_blocks_for_step(s, 3, 6, 40) == 29, "40 blocks step 3 == 29");
      check::require(plan::reuse_max_blocks(s, 40) == 29, "40 blocks max == 29");
    }

    {
      check::require(plan::scaled_blocks(plan::k_default_reuse_ratio, 20) == 12, "20 blocks default == 12");
      check::require(plan::scaled_blocks(plan::k_adaptive_step1_ratio, 20) == 10, "20 blocks step 1 == 10");
      check::require(plan::scaled_blocks(plan::k_adaptive_max_ratio, 20) == 14, "20 blocks max == 14");
      check::require(plan::scaled_blocks(plan::k_default_reuse_ratio, 1) == 1, "1 block default == 1");
      check::require(plan::scaled_blocks(plan::k_adaptive_step1_ratio, 1) == 0, "1 block step 1 == 0");
      check::require(plan::scaled_blocks(plan::k_default_reuse_ratio, 0) == 0, "0 blocks default == 0");
    }

    {
      plan::Settings s;
      check::require(plan::set(s, "step-cache", "reuse", 0), "set step-cache=reuse (0)");
      check::require(s.reuse_blocks == plan::k_reuse_auto, "max_blocks=0 stores k_reuse_auto");
      check::require(plan::reuse_blocks_for_step(s, 1, 6, 50) == 24, "auto resolves step 1 == 24");
      check::require(plan::reuse_blocks_for_step(s, 2, 6, 50) == 30, "auto resolves step 2 == 30");
      check::require(plan::reuse_blocks_for_step(s, 3, 6, 50) == 36, "auto resolves step 3 == 36");
      check::require(plan::reuse_max_blocks(s, 50) == 36, "auto resolves max == 36");

      plan::Settings flat;
      check::require(plan::set(flat, "reuse", "on", 0), "set reuse=on (0)");
      check::require(flat.reuse_blocks == plan::k_reuse_auto && !flat.reuse_adaptive, "flat auto");
      check::require(plan::reuse_blocks_for_step(flat, 1, 6, 50) == 30, "flat auto resolves 30");
      check::require(plan::reuse_max_blocks(flat, 60) == 36, "flat auto resolves 36 for 60 blocks");
    }

    {
      plan::Layout layout;
      layout.rows = 1024;
      layout.segments = {
          {0, 128, false},
          {128, 768, true},
          {768, 1024, false},
      };
      layout.engine_row.resize(static_cast<std::size_t>(layout.rows));
      std::iota(layout.engine_row.begin(), layout.engine_row.end(), 0);
      layout.reusable_begin = 768;

      check::require(plan::spark::sparse_rows(layout) == 640, "plan::Layout sparse_rows == 640");
      check::require(plan::reusable_begin(layout) == 768, "plan::Layout reusable_begin == 768");
      const plan::SparkOrder ord = plan::spark::order(layout);
      check::require(ord.sparse_rows == 640 && ord.rows.size() == 1024, "spark::order sizes");
      check::require(ord.rows[0] == 128 && ord.rows[639] == 767 && ord.rows[640] == 0, "spark::order layout");
    }
  });
}

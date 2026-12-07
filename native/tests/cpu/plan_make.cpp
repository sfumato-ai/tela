// The plan seam's dispatch, dense order, Spark order, and reference-row reuse decision on real crush layouts
// (0.5 MP capture and 0.92 MP rows.json). No CUDA call is made.
#include "check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "plan/plan.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace h3;

namespace {

constexpr int heads = 56;
constexpr int k_blocks = 50;
constexpr plan::ModelDims k_dims{k_blocks, heads, 128, 5376};

// What `make` returns at one place in a render; `state` stands in for the device table, which make_dense only points into.
attn::Plan plan_at(const plan::Settings& settings, const layout::Layout& layout, int step, int steps, std::vector<std::int32_t>& state) {
  plan::Resources resources;
  attn::Args args;
  args.rows = layout.rows;
  args.heads = heads;
  const plan::Position at{step, steps, 0, k_blocks, &layout.plan};
  const attn::Rows rows = plan::begin_block(settings, at, resources, nullptr, nullptr, nullptr);
  return plan::make(settings, at, rows, args, resources, state.data(), nullptr, nullptr);
}

// The step numbers (of `steps`) that make runs dense; a step the Spark maker takes throws or routes, and counts as not dense.
std::vector<int> dense_steps(const plan::Settings& settings, const layout::Layout& layout, int steps, std::vector<std::int32_t>& state) {
  std::vector<int> dense;
  for (int step = 0; step < steps; ++step) {
    bool is_dense = false;
    try {
      is_dense = plan_at(settings, layout, step, steps, state).keys == attn::Keys::all;
    } catch (const std::exception&) {
    }
    if (is_dense) dense.push_back(step);
  }
  return dense;
}

void expect_rejected(const char* key, const char* value) {
  plan::Settings settings;
  const std::string message = check::error_of([&] { plan::set(settings, key, value, k_blocks); });
  check::require(message.find(key) != std::string::npos, std::string(key) + "=" + value + " must throw naming the key, got \"" + message + "\"");
}

layout::Layout layout_from_rows_json(const std::string& entry) {
  std::ifstream file(check::data("S1-01/published/rows.json"));
  const nlohmann::json size = nlohmann::json::parse(file).at(entry);
  std::vector<layout::Segment> segments;
  auto refs = size.at("refs").begin();
  const int video_h = size.at("output_wh")[1].get<int>() / 32, video_w = size.at("output_wh")[0].get<int>() / 32;
  int row = 0;
  for (const auto& seg : size.at("segments")) {
    const std::string kind = seg.at("kind");
    const int n = seg.at("rows");
    if (kind == "text") segments.push_back({row, row + n, layout::Kind::text});
    else if (kind == "ref_audio") segments.push_back({row, row + n, layout::Kind::ref_audio});
    else if (kind == "audio") segments.push_back({row, row + n, layout::Kind::audio});
    else if (kind == "video") segments.push_back({row, row + n, layout::Kind::video, size.at("latent_t").get<int>(), video_h, video_w});
    else if (kind == "ref_img") {
      const int t = refs->at("kind") == "image" ? 1 : refs->at("latent_t").get<int>();
      segments.push_back({row, row + n, layout::Kind::ref_img, t, refs->at("latent_h").get<int>() / 2, refs->at("latent_w").get<int>() / 2});
      ++refs;
    }
    row += n;
  }
  std::vector<double> positions(std::size_t(row) * 3, 0.0);
  std::vector<std::uint8_t> tags(std::size_t(segments.front().end), 1);
  return layout::regroup(segments, positions, tags);
}

void check_reuse_rows(const layout::Layout& layout, int expected_rows, int expected_reusable) {
  check::require(layout.rows == expected_rows, "unexpected row count " + std::to_string(layout.rows));
  const int tail = plan::reusable_begin(layout.plan);
  const int reusable = layout.rows - tail;
  check::require(reusable == expected_reusable,
                 "expected " + std::to_string(expected_reusable) + " reusable rows, got " + std::to_string(reusable));

  // Verify every engine row in [tail, S) belongs to ref_img (sheet/guide) or ref_audio, and none in [0, tail) does.
  std::vector<layout::Kind> kind_by_engine(layout.rows);
  for (const layout::Segment& s : layout.segments)
    for (int r = s.begin; r < s.end; ++r) kind_by_engine[layout.engine_row[r]] = s.kind;
  auto is_ref = [](layout::Kind k) { return k == layout::Kind::ref_img || k == layout::Kind::ref_audio; };
  for (int e = 0; e < layout.rows; ++e) {
    if (e < tail)
      check::require(!is_ref(kind_by_engine[e]), "engine row " + std::to_string(e) + " before tail is a reference row");
    else
      check::require(is_ref(kind_by_engine[e]), "engine row " + std::to_string(e) + " in reusable tail is not a reference row");
  }

  // Reuse on (defaults: blocks 0-29, anchor 0): step 0 stores in 0-29, steps 1-5 load S-R in 0-29, 30-49 none.
  plan::Settings on;
  check::require(plan::set(on, "reuse", "on", k_blocks) && on.reuse_blocks == 30 && on.reuse_anchor == 0, "reuse=on defaults");
  for (int step = 0; step < 6; ++step) {
    for (int block = 0; block < 50; ++block) {
      const attn::Rows got = plan::decide_rows(on, {step, 6, block, k_blocks, &layout.plan});
      if (block >= 30) {
        check::require(got.active_rows == layout.rows && got.reuse == attn::Reuse::none,
                       "blocks 30-49 must compute all rows with Reuse::none");
      } else if (step == 0) {
        check::require(got.active_rows == layout.rows && got.reuse == attn::Reuse::store,
                       "anchor step 0 blocks 0-29 must compute all rows with Reuse::store");
      } else {
        check::require(got.active_rows == layout.rows - expected_reusable && got.reuse == attn::Reuse::load,
                       "reuse step blocks 0-29 must run S-R rows with Reuse::load");
      }
    }
  }

  // Reuse off: {S, none} everywhere.
  plan::Settings off = on;
  check::require(plan::set(off, "reuse", "off", k_blocks) && off.reuse_blocks == 0, "reuse=off");
  for (int step = 0; step < 6; ++step)
    for (int block = 0; block < 50; ++block) {
      const attn::Rows got = plan::decide_rows(off, {step, 6, block, k_blocks, &layout.plan});
      check::require(got.active_rows == layout.rows && got.reuse == attn::Reuse::none, "reuse=off must be {S, none}");
    }

  // Non-zero anchor: steps before anchor are none, anchor stores, later steps load.
  plan::Settings anchor1 = on;
  check::require(plan::set(anchor1, "reuse-anchor", "1", k_blocks) && anchor1.reuse_anchor == 1, "reuse-anchor=1");
  check::require(plan::decide_rows(anchor1, {0, 6, 0, k_blocks, &layout.plan}).reuse == attn::Reuse::none, "step before anchor is none");
  check::require(plan::decide_rows(anchor1, {1, 6, 0, k_blocks, &layout.plan}).reuse == attn::Reuse::store, "anchor step 1 stores");
  check::require(plan::decide_rows(anchor1, {2, 6, 0, k_blocks, &layout.plan}).reuse == attn::Reuse::load, "step after anchor loads");

  const std::size_t base_state = plan::state_bytes(off, layout.plan, k_dims);
  const std::size_t reuse_state = plan::state_bytes(on, layout.plan, k_dims);
  const std::size_t slot = ((std::size_t(expected_reusable) * heads * (2 * 128 + 8) + 255) / 256) * 256;
  const std::size_t expected_state = ((base_state + 255) / 256) * 256 + slot;
  check::require(reuse_state == expected_state, "reuse state_bytes must include the INT8+scale K/V device slot");
}

void test_spark_state_bytes() {
  for (const int video_rows : {512, 547, 16500, 16 * 8192}) {
    plan::Layout lay;
    constexpr int k_text = 128;
    constexpr int k_guide = 96;
    lay.rows = k_text + k_guide + video_rows;
    lay.segments = {
        {0, k_text, false},
        {k_text, k_text + k_guide, true},
        {k_text + k_guide, lay.rows, true},
    };
    const int sparse = plan::spark::sparse_rows(lay);
    check::require(sparse == k_guide + video_rows, "spark::sparse_rows counts guide + video");
    const std::size_t expected =
        round_up(std::size_t(heads) * lay.rows * sizeof(std::int32_t), 256) +
        round_up(std::size_t(sparse / attn::tile) * sizeof(std::int32_t), 256) +
        round_up(std::size_t(lay.rows) * sizeof(std::int32_t), 256);
    check::require(plan::spark::state_bytes(lay, heads) == expected,
                   "spark::state_bytes matches exact sparse_rows / attn::tile formula");
    const plan::SparkTables tbl = plan::spark::tables(lay, heads, reinterpret_cast<const void*>(std::uintptr_t(0x1000)));
    check::require(tbl.sparse_rows == sparse && tbl.sample_count == sparse / attn::tile,
                   "spark::tables sample_count matches state_bytes");
  }
}

}  // namespace

int main() {
  return check::run("plan_make", [] {
    test_spark_state_bytes();
    {
      plan::Layout lay;
      lay.rows = 1000, lay.reusable_begin = 500;
      auto check_no_skip_on_store = [&](const plan::Settings& s, const char* label) {
        int stores = 0;
        for (int steps : {5, 6, 8, 9, 12, 25}) {
          for (int step = 0; step < steps; ++step) {
            if (plan::decide_rows(s, {step, steps, 0, k_blocks, &lay}).reuse != attn::Reuse::store) continue;
            ++stores;
            check::require(!plan::should_skip_step(s, step, steps, 0.01f, true, true, 0, 0.01f, true),
                           std::string(label) + ": must never skip Reuse::store step " + std::to_string(step) + "/" +
                               std::to_string(steps));
          }
        }
        check::require(stores > 0, std::string(label) + ": expected at least one Reuse::store step");
      };
      for (const char* sc : {"reuse+tea", "reuse+taylor"}) {
        for (int anchor : {0, 2, 3, 4, 6}) {
          plan::Settings s;
          plan::set(s, "step-cache", sc, k_blocks);
          plan::set(s, "reuse-anchor", std::to_string(anchor), k_blocks);
          check_no_skip_on_store(s, sc);
        }
      }
      for (const char* sc : {"tea", "taylor"}) {
        for (const char* rc : {"dna", "auto", "dna:0,4", "dna:0,3,7"}) {
          plan::Settings s;
          plan::set(s, "step-cache", sc, k_blocks);
          plan::set(s, "ref-cache", rc, k_blocks);
          check_no_skip_on_store(s, rc);
        }
      }
      plan::Settings r_tea, dna_tea;
      plan::set(r_tea, "step-cache", "reuse+tea", k_blocks);
      plan::set(r_tea, "reuse-anchor", "4", k_blocks);
      plan::set(dna_tea, "step-cache", "tea", k_blocks);
      plan::set(dna_tea, "ref-cache", "dna", k_blocks);
      check::require(plan::should_skip_step(r_tea, 3, 6, 0.05f, true, true, 0) &&
                         plan::should_skip_step(dna_tea, 5, 12, 0.05f, true, true, 0),
                     "reuse+tea and ref-cache=dna still skip non-store eligible steps");
    }
    const model::Request request = engine::request::read(check::data("p01/crush-05mp/request.safetensors"));
    const layout::Layout& layout = request.layout;
    check::require(layout.rows == 19948, "crush has 19,948 rows");
    std::vector<std::int32_t> state(plan::state_bytes({}, layout.plan, k_dims) / sizeof(std::int32_t));
    check::require(state.size() == 2 * std::size_t(heads) * layout.rows, "state holds the order and the inverse of every head");

    // Spark on with its default settings, 6 steps: steps 0 and 1 are dense with the reuse fields empty; a render under
    // min_rows is dense throughout. Without Spark (the seam's default) every step is dense.
    check::require(dense_steps({}, layout, 6, state).size() == 6, "default settings (Spark off): every step dense");
    plan::Settings spark;
    spark.variant = plan::Variant::spark;
    check::require((dense_steps(spark, layout, 6, state) == std::vector<int>{0, 1}), "Spark on, 6 steps: dense on steps 0 and 1 only");
    const attn::Plan first = plan_at(spark, layout, 0, 6, state);
    check::require(first.keys == attn::Keys::all && first.rows.active_rows == layout.rows && first.rows.reuse == attn::Reuse::none &&
                       first.tile_keys == nullptr && first.sparse_rows == 0,
                   "the dense plan is Keys::all with every row active and no reuse");
    plan::Settings small_limit = spark;
    small_limit.min_rows = layout.rows + 1;
    check::require(dense_steps(small_limit, layout, 6, state).size() == 6, "fewer rows than min_rows: every step dense");
    small_limit.min_rows = layout.rows;
    check::require(dense_steps(small_limit, layout, 6, state).size() == 2, "exactly min_rows rows is not fewer");

    // The warm-up is ceil(steps * warmup): 5 steps at 0.2 is exactly 1.
    check::require((dense_steps(spark, layout, 5, state) == std::vector<int>{0}), "5 steps at warmup 0.2: ceil(1.0) = 1 dense step");
    check::require(plan::warmup_steps(spark, 5) == 1 && plan::warmup_steps(spark, 6) == 2, "warmup_steps is the rule make uses");
    plan::Settings warmup = spark;
    warmup.warmup = 0.f;
    check::require(dense_steps(warmup, layout, 6, state).empty(), "warmup 0: no dense step");
    warmup.warmup = 1.f;
    check::require(dense_steps(warmup, layout, 6, state).size() == 6, "warmup 1: every step dense");
    plan::Settings dense_only;
    dense_only.variant = plan::Variant::dense;
    check::require(dense_steps(dense_only, layout, 6, state).size() == 6, "spark=off: every step dense");

    // The dense order: kernel row r of every head is the engine row of ComfyUI row r, so the engine's positions gathered
    // through it are the capture's own, ComfyUI-ordered positions; the inverse undoes it.
    const std::vector<std::int32_t> tables = plan::dense::order(layout.plan, heads);
    const std::size_t rows = layout.rows;
    check::require(tables.size() == state.size(), "dense_order fills exactly state_bytes");
    const Safetensors original(check::data("p01/crush-05mp/request.safetensors"));
    const TensorView& comfy_positions = original.at("positions");
    const std::int32_t* order = tables.data();
    const std::int32_t* inverse = tables.data() + std::size_t(heads) * rows;
    int moved = 0;
    for (std::size_t r = 0; r < rows; ++r) {
      check::require(std::memcmp(&layout.positions[std::size_t(order[r]) * 3], comfy_positions.data + r * 3 * sizeof(double), 3 * sizeof(double)) == 0,
                     "kernel row " + std::to_string(r) + " does not read ComfyUI row " + std::to_string(r) + "'s engine row");
      check::require(order[inverse[r]] == std::int32_t(r) && inverse[order[r]] == std::int32_t(r), "inverse undoes order at row " + std::to_string(r));
      moved += order[r] != std::int32_t(r);
    }
    check::require(moved > 0, "the capture's engine order differs from ComfyUI's, so the check above is not an identity");
    for (int head = 1; head < heads; ++head)
      check::require(std::equal(order, order + rows, order + std::size_t(head) * rows) &&
                         std::equal(inverse, inverse + rows, inverse + std::size_t(head) * rows),
                     "every head has the same dense order: head " + std::to_string(head));

    // make_dense hands the kernel those tables in place: order, then inverse.
    check::require(first.order == state.data() && first.inverse == state.data() + std::size_t(heads) * rows, "the plan points into the state, order then inverse");
    plan::Layout repeated = layout.plan;
    repeated.engine_row[1] = repeated.engine_row[0];
    check::require(!check::error_of([&] { plan::dense::order(repeated, heads); }).empty(), "an engine order that is not a permutation throws");

    const plan::SparkOrder spark_rows = plan::spark::order(layout.plan);
    const Safetensors spark_layout(check::data("S1-01/published/spark-layout/crush-05mp.safetensors"));
    const auto* dumped = reinterpret_cast<const std::int32_t*>(spark_layout.at("permutation").data);
    check::require(spark_rows.sparse_rows == 16500 && std::equal(spark_rows.rows.begin(), spark_rows.rows.end(), dumped),
                   "spark_order is the dumped Spark permutation, 16,500 sparse rows");

    // Reference-row reuse decision on both 0.5 MP (R=6,022) and 0.92 MP (S=30,310, R=6,440: guide 5,280 + sheet 918 + ref_audio 242).
    check_reuse_rows(layout, 19948, 6022);
    const layout::Layout layout_092 = layout_from_rows_json("crush-092mp");
    check_reuse_rows(layout_092, 30310, 6440);

    // The seam's other calls with reuse off.
    plan::Resources resources = plan::open({});
    check::require(resources.cache == nullptr, "reuse off: empty resources");
    plan::close(resources);
    check::require(plan::scratch_bytes({}, layout.plan, heads) == 0, "the dense plan needs no scratch");

    // set: good values land, a foreign key is not ours, a bad value throws naming its key.
    plan::Settings settings;
    check::require(plan::set(settings, "spark", "", k_blocks) && settings.variant == plan::Variant::spark, "spark with no value turns it on");
    check::require(plan::set(settings, "spark", "off", k_blocks) && plan::set(settings, "spark-warmup", "0.5", k_blocks) && plan::set(settings, "spark-min-rows", "100", k_blocks) &&
                       plan::set(settings, "spark-topk", "0.1", k_blocks) && plan::set(settings, "spark-tau", "2", k_blocks) && plan::set(settings, "reuse-blocks", "30", k_blocks) &&
                       plan::set(settings, "reuse-anchor", "2", k_blocks),
                   "every key of the seam is taken");
    check::require(settings.variant == plan::Variant::dense && settings.warmup == 0.5f && settings.min_rows == 100 && settings.topk == 0.1f &&
                       settings.tau == 2.f && settings.reuse_blocks == 30 && settings.reuse_anchor == 2,
                   "set stores each value");
    check::require(plan::set(settings, "reuse_blocks", "25", k_blocks) && settings.reuse_blocks == 25 &&
                       plan::set(settings, "reuse", "on", k_blocks) && settings.reuse_blocks == 25 &&
                       plan::set(settings, "reuse", "off", k_blocks) && settings.reuse_blocks == 0 &&
                       plan::set(settings, "reuse", "on", k_blocks) && settings.reuse_blocks == 30 &&
                       plan::set(settings, "reuse_anchor", "0", k_blocks) && settings.reuse_anchor == 0 &&
                       plan::set(settings, "spark_warmup", "0", k_blocks) && settings.warmup == 0.f,
                   "reuse aliases and defaults work");
    check::require(!plan::set(settings, "sampler", "lcm", k_blocks), "a key of another seam is not taken");
    expect_rejected("spark", "foo");
    expect_rejected("spark-warmup", "1.5");
    expect_rejected("spark-warmup", "-0.1");
    expect_rejected("spark-warmup", "0.2x");
    expect_rejected("spark-min-rows", "-1");
    expect_rejected("spark-min-rows", "1.5");
    expect_rejected("spark-topk", "0");
    expect_rejected("spark-topk", "1");
    expect_rejected("spark-topk", "1.5");
    expect_rejected("spark-tau", "0");
    expect_rejected("spark-tau", "nan");
    expect_rejected("reuse", "maybe");
    expect_rejected("reuse-blocks", "-1");
    expect_rejected("reuse-blocks", "51");
    expect_rejected("reuse-blocks", "");
    expect_rejected("reuse-anchor", "-1");
    expect_rejected("reuse-anchor", "foo");

    // step-cache: off, reuse (adaptive 0/24/30/36/36/36 or explicit flat N), tea, taylor, reuse+tea, reuse+taylor.
    {
      plan::Settings sc;
      check::require(sc.step_cache == plan::StepCache::off && sc.reuse_blocks == 0 && !sc.reuse_adaptive,
                     "default step_cache is off");
      check::require(plan::set(sc, "step-cache", "reuse", k_blocks) && sc.step_cache == plan::StepCache::reuse &&
                         sc.reuse_blocks == 30 && sc.reuse_adaptive && plan::reuse_max_blocks(sc, k_blocks) == 36,
                     "step-cache=reuse enables adaptive 0/24/30/36/36/36 schedule (nominal reuse_blocks=30, max=36)");
      const int expected_depths[6] = {36, 24, 30, 36, 36, 36};
      for (int step = 0; step < 6; ++step) {
        check::require(plan::reuse_blocks_for_step(sc, step, 6, k_blocks) == expected_depths[step],
                       "adaptive depth mismatch at step " + std::to_string(step));
        for (int block = 0; block < 50; ++block) {
          const attn::Rows got = plan::decide_rows(sc, {step, 6, block, k_blocks, &layout_092.plan});
          if (block >= expected_depths[step]) {
            check::require(got.active_rows == layout_092.rows && got.reuse == attn::Reuse::none,
                           "adaptive reuse past step depth must be {S, none}");
          } else if (step == 0) {
            check::require(got.active_rows == layout_092.rows && got.reuse == attn::Reuse::store,
                           "adaptive reuse anchor step 0 must store blocks 0..35");
          } else {
            check::require(got.active_rows == layout_092.rows - 6440 && got.reuse == attn::Reuse::load,
                           "adaptive reuse step must load S-R rows");
          }
        }
      }
      // Adaptive reuse keeps the exact 1-slot device staging size (no extra device VRAM vs flat reuse).
      plan::Settings flat_reuse;
      check::require(plan::set(flat_reuse, "reuse-blocks", "30", k_blocks), "flat reuse-blocks=30 parses");
      check::require(plan::state_bytes(sc, layout_092.plan, k_dims) == plan::state_bytes(flat_reuse, layout_092.plan, k_dims),
                     "adaptive reuse must keep identical 1-slot device staging bytes");

      check::require(plan::set(sc, "reuse-blocks", "20", k_blocks) && !sc.reuse_adaptive &&
                         plan::set(sc, "step-cache", "reuse", k_blocks) && sc.reuse_blocks == 20 && !sc.reuse_adaptive,
                     "step-cache=reuse preserves explicit reuse-blocks (flat)");
      check::require(plan::set(sc, "step-cache", "off", k_blocks) && sc.step_cache == plan::StepCache::off &&
                         sc.reuse_blocks == 0 && !sc.reuse_adaptive,
                     "step-cache=off clears reuse_blocks and adaptive flag");

      // Stacking reuse + taylor works in either flag order and via reuse+taylor shorthand.
      plan::Settings stack_a, stack_b, stack_c;
      check::require(plan::set(stack_a, "reuse-blocks", "30", k_blocks) && plan::set(stack_a, "step-cache", "taylor", k_blocks) &&
                         stack_a.step_cache == plan::StepCache::taylor && stack_a.reuse_blocks == 30 && !stack_a.reuse_adaptive,
                     "reuse-blocks then step-cache=taylor stacks cleanly");
      check::require(plan::set(stack_b, "step-cache", "taylor", k_blocks) && plan::set(stack_b, "reuse-blocks", "30", k_blocks) &&
                         stack_b.step_cache == plan::StepCache::taylor && stack_b.reuse_blocks == 30 && !stack_b.reuse_adaptive,
                     "step-cache=taylor then reuse-blocks stacks cleanly");
      check::require(plan::set(stack_c, "step-cache", "reuse+taylor", k_blocks) &&
                         stack_c.step_cache == plan::StepCache::taylor && stack_c.reuse_adaptive &&
                         plan::reuse_max_blocks(stack_c, k_blocks) == 36,
                     "step-cache=reuse+taylor enables adaptive reuse + taylor");

      // tea and taylor pass plan::state_bytes and plan_at cleanly (no extra plan_state when reuse is off).
      for (const char* mode : {"tea", "taylor"}) {
        plan::Settings m;
        check::require(plan::set(m, "step-cache", mode, k_blocks), std::string("step-cache=") + mode + " parses");
        check::require(m.step_cache == (std::string(mode) == "tea" ? plan::StepCache::tea : plan::StepCache::taylor) &&
                           m.reuse_blocks == 0,
                       "step-cache stores enum and keeps reuse_blocks=0");
        check::require(plan::state_bytes(m, layout.plan, k_dims) == plan::state_bytes({}, layout.plan, k_dims),
                       "tea/taylor without reuse adds zero plan_state bytes");
        const attn::Plan p = plan_at(m, layout, 0, 6, state);
        check::require(p.keys == attn::Keys::all && p.rows.reuse == attn::Reuse::none, "plan_at works for tea/taylor");
      }

      // Tunables and rejections.
      plan::Settings tuned;
      check::require(plan::set(tuned, "step-cache-thresh", "0.25", k_blocks) && tuned.tea_threshold == 0.25f &&
                         plan::set(tuned, "step-cache-alpha", "-0.20", k_blocks) && tuned.taylor_alpha == -0.20f &&
                         plan::set(tuned, "reuse-schedule", "adaptive", k_blocks) && tuned.reuse_adaptive &&
                         plan::set(tuned, "reuse-schedule", "flat", k_blocks) && !tuned.reuse_adaptive,
                     "step-cache tunables parse");
      expect_rejected("step-cache", "foo");
      expect_rejected("step-cache", "on");
      expect_rejected("step-cache", "");
      expect_rejected("step-cache-thresh", "0");
      expect_rejected("step-cache-thresh", "-0.1");
      expect_rejected("step-cache-alpha", "2.5");
      expect_rejected("step-cache-alpha", "-1.5");
      plan::Settings qc;
      check::require(qc.qkv_chunk == -1 && plan::resolve_qkv_chunk(qc, 90000, 72ull << 20) == 4096 &&
                         plan::resolve_qkv_chunk(qc, 30312, 72ull << 20) == 0 &&
                         plan::resolve_qkv_chunk(qc, 2048, 72ull << 20) == 0,
                     "qkv-chunk default auto resolves to 4096 for long clips (>32768 rows) and off for short clips");
      check::require(plan::set(qc, "qkv-chunk", "off", k_blocks) && qc.qkv_chunk == 0 &&
                         plan::resolve_qkv_chunk(qc, 90000, 72ull << 20) == 0,
                     "qkv-chunk=off disables chunking");
      check::require(plan::set(qc, "qkv-chunk", "4096", k_blocks) && qc.qkv_chunk == 4096 &&
                         plan::resolve_qkv_chunk(qc, 90000, 72ull << 20) == 4096 &&
                         plan::set(qc, "qkv-chunk", "auto", k_blocks) && qc.qkv_chunk == -1,
                     "qkv-chunk parses explicit multiples of 64 and auto");
      expect_rejected("qkv-chunk", "32");
      expect_rejected("qkv-chunk", "100");
      expect_rejected("qkv-chunk", "bogus");
      expect_rejected("reuse-schedule", "random");

      plan::Settings cg;
      check::require(cg.cuda_graph == plan::CudaGraph::off, "cuda-graph defaults to off");
      check::require(plan::set(cg, "cuda-graph", "on", k_blocks) && cg.cuda_graph == plan::CudaGraph::on &&
                         plan::set(cg, "cuda_graph", "off", k_blocks) && cg.cuda_graph == plan::CudaGraph::off &&
                         plan::set(cg, "cuda-graph", "auto", k_blocks) && cg.cuda_graph == plan::CudaGraph::auto_ &&
                         plan::set(cg, "cuda-graph", "1", k_blocks) && cg.cuda_graph == plan::CudaGraph::on &&
                         plan::set(cg, "cuda-graph", "0", k_blocks) && cg.cuda_graph == plan::CudaGraph::off &&
                         plan::set(cg, "cuda-graph", "true", k_blocks) && cg.cuda_graph == plan::CudaGraph::on &&
                         plan::set(cg, "cuda-graph", "false", k_blocks) && cg.cuda_graph == plan::CudaGraph::off &&
                         plan::set(cg, "cuda-graph", "", k_blocks) && cg.cuda_graph == plan::CudaGraph::on &&
                         plan::set(cg, "cuda-graph", "AUTO", k_blocks) && cg.cuda_graph == plan::CudaGraph::auto_,
                     "cuda-graph parses on/off/auto aliases");
      expect_rejected("cuda-graph", "maybe");
      expect_rejected("cuda-graph", "2");

      {
        plan::Settings rc;
        check::require(rc.ref_cache == plan::RefCache::off && !plan::ref_cache_active(rc, layout_092.plan),
                       "ref-cache defaults to off");
        check::require(plan::set(rc, "ref-cache", "dna", k_blocks) && rc.ref_cache == plan::RefCache::on &&
                           plan::ref_cache_active(rc, layout_092.plan) && plan::reuse_max_blocks(rc, layout_092.plan, k_blocks) == 50 &&
                           plan::ref_cache_steps_label(rc, 6) == "0" && plan::ref_cache_steps_label(rc, 25) == "0,12",
                       "ref-cache=dna enables all 50 blocks with {0} for <=8 steps and {0, steps/2} for >8 steps");
        check::require(plan::decide_rows(rc, {0, 6, 49, k_blocks, &layout_092.plan}).reuse == attn::Reuse::store &&
                           plan::decide_rows(rc, {1, 6, 49, k_blocks, &layout_092.plan}).reuse == attn::Reuse::load &&
                           plan::decide_rows(rc, {3, 6, 49, k_blocks, &layout_092.plan}).reuse == attn::Reuse::load &&
                           plan::decide_rows(rc, {0, 25, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::store &&
                           plan::decide_rows(rc, {12, 25, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::store &&
                           plan::decide_rows(rc, {11, 25, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::load,
                       "ref-cache=dna schedules store vs load steps");

        plan::Settings rc_steps;
        check::require(plan::set(rc_steps, "ref-cache", "dna:0,3", k_blocks) && rc_steps.ref_cache == plan::RefCache::steps &&
                           plan::ref_cache_steps_label(rc_steps, 6) == "0,3" &&
                           plan::ref_cache_mode_label(rc_steps) == "dna:0,3" &&
                           plan::decide_rows(rc_steps, {0, 6, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::store &&
                           plan::decide_rows(rc_steps, {1, 6, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::load &&
                           plan::decide_rows(rc_steps, {3, 6, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::store &&
                           plan::decide_rows(rc_steps, {4, 6, 0, k_blocks, &layout_092.plan}).reuse == attn::Reuse::load,
                       "ref-cache=dna:0,3 refreshes on steps 0 and 3");

        plan::Settings rc_auto;
        check::require(plan::set(rc_auto, "ref-cache", "auto", k_blocks) && rc_auto.ref_cache == plan::RefCache::auto_,
                       "ref-cache=auto parses");
        check::require(!plan::ref_cache_active(rc_auto, layout_092.plan) &&
                           plan::state_bytes(rc_auto, layout_092.plan, k_dims) == plan::state_bytes({}, layout_092.plan, k_dims),
                       "ref-cache=auto stays off below 35% ref ratio (crush 0.92mp is 21.2%)");
        plan::Layout heavy_ref = layout_092.plan;
        heavy_ref.reusable_begin = layout_092.rows / 2;
        check::require(plan::ref_cache_active(rc_auto, heavy_ref) &&
                           plan::reuse_max_blocks(rc_auto, heavy_ref, k_blocks) == 50 &&
                           plan::decide_rows(rc_auto, {1, 6, 0, k_blocks, &heavy_ref}).reuse == attn::Reuse::load,
                       "ref-cache=auto activates at >= 35% ref ratio");
        for (const char* bad : {"bogus", "dna:", "dna:0,,3", "dna:-1", "dna:64", "dna:0,", "dna:,0", "off:0", "auto:0"})
          expect_rejected("ref-cache", bad);
      }

      // Hard 6-step LCM safety rails for should_skip_step.
      plan::Settings tea_s, taylor_s;
      plan::set(tea_s, "step-cache", "tea", k_blocks);
      plan::set(taylor_s, "step-cache", "taylor", k_blocks);
      for (int s = 0; s < 3; ++s) {
        check::require(!plan::should_skip_step(tea_s, s, 6, 0.01f, true, true, false), "tea never skips warmup 0..2");
        check::require(!plan::should_skip_step(taylor_s, s, 6, 0.01f, true, true, false), "taylor never skips warmup 0..2");
      }
      check::require(!plan::should_skip_step(tea_s, 5, 6, 0.01f, true, true, false), "tea never skips final step 5");
      check::require(!plan::should_skip_step(taylor_s, 5, 6, 0.01f, true, true, false), "taylor never skips final step 5");
      check::require(!plan::should_skip_step(tea_s, 4, 6, 0.10f, true, true, true), "tea never skips two consecutive steps");
      check::require(!plan::should_skip_step(tea_s, 3, 6, 0.268f, true, true, false), "tea computes step 3 on crush d2=0.268");
      check::require(plan::should_skip_step(tea_s, 4, 6, 0.189f, true, true, false), "tea skips step 4 on crush d3=0.189");
      check::require(!plan::should_skip_step(taylor_s, 3, 6, 0.10f, true, true, false), "taylor computes step 3");
      check::require(plan::should_skip_step(taylor_s, 4, 6, 0.99f, false, true, false), "taylor forecasts step 4");
      check::require(!plan::should_skip_step(taylor_s, 2, 4, 0.01f, true, true, 0), "never skips when steps < 5");

      // Multi-step Euler/PiFlow (25-step) audio-safe rails: 24% warmup (0..5), 20% cooldown (20..24), max 2 consec,
      // and split video+audio rel_l1 gating.
      plan::Settings euler_tea = tea_s, euler_taylor = taylor_s;
      plan::set(euler_tea, "step-cache-thresh", "0.30", k_blocks);
      plan::set(euler_taylor, "step-cache-thresh", "0.30", k_blocks);
      for (int step_i = 0; step_i < 6; ++step_i) {
        check::require(!plan::should_skip_step(euler_tea, step_i, 25, 0.05f, true, true, 0, 0.05f, true),
                       "25-step tea never skips warmup 0..5");
      }
      for (int step_i = 20; step_i < 25; ++step_i) {
        check::require(!plan::should_skip_step(euler_tea, step_i, 25, 0.02f, true, true, 0, 0.02f, true),
                       "25-step tea never skips cooldown 20..24");
      }
      check::require(plan::should_skip_step(euler_tea, 6, 25, 0.10f, true, true, 0, 0.15f, true),
                     "25-step tea skips eligible mid step when both video and audio <= thresh");
      check::require(plan::should_skip_step(euler_tea, 7, 25, 0.10f, true, true, 1, 0.15f, true),
                     "25-step tea allows second consecutive skip");
      check::require(!plan::should_skip_step(euler_tea, 8, 25, 0.10f, true, true, 2, 0.15f, true),
                     "25-step tea blocks third consecutive skip");
      check::require(!plan::should_skip_step(euler_tea, 10, 25, 0.05f, true, true, 0, 0.35f, true),
                     "25-step tea blocks skip when audio rel_l1 exceeds thresh");
      check::require(plan::should_skip_step(euler_tea, 10, 25, 0.05f, true, true, 0, 0.35f, false),
                     "25-step tea ignores audio rel_l1 when video-only");
      check::require(!plan::should_skip_step(euler_taylor, 10, 25, 0.05f, true, false, 0, 0.05f, true),
                     "25-step taylor requires prev2");
      check::require(plan::should_skip_step(euler_taylor, 10, 25, 0.05f, true, true, 0, 0.05f, true),
                     "25-step taylor skips when prev2 and both gates pass");
    }
  });
}

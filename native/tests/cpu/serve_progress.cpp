#include "check.h"

#include "serve/progress.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

using check::require;
namespace serve = tela::serve;

tela_progress_event make(tela_stage stage, int step = 0, int steps = 0, int block = 0, int blocks = 0) {
  tela_progress_event ev{};
  ev.stage = stage;
  ev.step = step;
  ev.steps = steps;
  ev.block = block;
  ev.blocks = blocks;
  return ev;
}

int pct(tela_stage stage, int pass, int passes, int step = 0, int steps = 0, int block = 0, int blocks = 0) {
  return serve::stage_pct(make(stage, step, steps, block, blocks), pass, passes);
}

void test_bands() {
  const auto one = serve::sample_band(0, 1);
  require(one.lo == 18 && one.hi == 85, "single pass keeps the full 18-85 band");
  const auto p0 = serve::sample_band(0, 2);
  const auto p1 = serve::sample_band(1, 2);
  require(p0.lo == 18 && p0.hi == 51, "stage 1 of two owns 18-51");
  require(p1.lo == 51 && p1.hi == 85, "stage 2 of two owns 51-85");
  require(p0.hi == p1.lo, "the two passes meet without a gap");
  for (int passes = 1; passes <= 4; ++passes) {
    for (int pass = 0; pass < passes; ++pass) {
      const auto b = serve::sample_band(pass, passes);
      require(b.lo >= 18 && b.hi <= 85 && b.lo < b.hi, "every pass stays inside the sampling band");
      if (pass > 0) require(serve::sample_band(pass - 1, passes).hi == b.lo, "passes tile the band");
    }
  }
  const auto clamped_low = serve::sample_band(-3, 2);
  require(clamped_low.lo == p0.lo, "negative pass clamps to the first band");
  const auto clamped_high = serve::sample_band(9, 2);
  require(clamped_high.hi == p1.hi, "pass beyond the count clamps to the last band");
  const auto legacy = serve::sample_band(0, 0);
  require(legacy.lo == 18 && legacy.hi == 85, "a missing pass count falls back to a single pass");
}

void test_single_pass() {
  require(pct(TELA_STAGE_ENCODE_START, 0, 1) == 5, "encode start 5");
  require(pct(TELA_STAGE_ENCODE_DONE, 0, 1) == 15, "encode done 15");
  require(pct(TELA_STAGE_SAMPLE_START, 0, 1) == 18, "sample start 18");
  require(pct(TELA_STAGE_STEP_X0, 0, 1, 3, 10) == 44, "step 4 of 10 lands on 44");
  require(pct(TELA_STAGE_STEP_X0, 0, 1, 9, 10) == 85, "last step reaches 85");
  require(pct(TELA_STAGE_BLOCK, 0, 1, 1, 4, 2, 4) == 43, "block 2 of 4 in step 2 lands on 43");
  require(pct(TELA_STAGE_DECODE_START, 0, 1) == 86, "decode start 86");
  require(pct(TELA_STAGE_DECODE_DONE, 0, 1) == 95, "decode done 95");
  require(pct(TELA_STAGE_DONE, 0, 1) == 99, "done 99");
  require(pct(TELA_STAGE_CALIBRATE, 0, 1) == -1, "calibrate carries no progress");
  require(pct(TELA_STAGE_BLOCK, 0, 1, 0, 0, 0, 0) == -1, "block without counts carries none");
}

void test_two_pass() {
  int cur = 0;
  cur = serve::advance_pct(cur, make(TELA_STAGE_ENCODE_DONE), 0, 2);
  require(cur == 15, "two-pass encode done 15");
  cur = serve::advance_pct(cur, make(TELA_STAGE_SAMPLE_START), 0, 2);
  require(cur == 18, "stage 1 starts at 18");
  cur = serve::advance_pct(cur, make(TELA_STAGE_STEP_X0, 9, 10), 0, 2);
  require(cur == 51, "stage 1 tops out at 51");
  cur = serve::advance_pct(cur, make(TELA_STAGE_SAMPLE_START), 1, 2);
  require(cur == 51, "stage 2 start does not drop the counter");
  cur = serve::advance_pct(cur, make(TELA_STAGE_STEP_X0, 0, 10), 1, 2);
  require(cur == 54, "stage 2 first step moves past 51");
  cur = serve::advance_pct(cur, make(TELA_STAGE_STEP_X0, 4, 10), 1, 2);
  require(cur == 68, "stage 2 midpoint lands on 68");
  cur = serve::advance_pct(cur, make(TELA_STAGE_STEP_X0, 9, 10), 1, 2);
  require(cur == 85, "stage 2 reaches 85");
  cur = serve::advance_pct(cur, make(TELA_STAGE_DECODE_START), 1, 2);
  require(cur == 86, "decode follows stage 2");
}

void test_monotonic_sequence() {
  std::vector<int> seen;
  int cur = 0;
  struct Step {
    tela_progress_event ev;
    int pass;
    int passes;
  };
  const std::vector<Step> steps = {
      {make(TELA_STAGE_ENCODE_START), 0, 2},
      {make(TELA_STAGE_ENCODE_DONE), 0, 2},
      {make(TELA_STAGE_SAMPLE_START), 0, 2},
      {make(TELA_STAGE_STEP_X0, 2, 10), 0, 2},
      {make(TELA_STAGE_STEP_X0, 9, 10), 0, 2},
      {make(TELA_STAGE_SAMPLE_START), 1, 2},
      {make(TELA_STAGE_BLOCK, 0, 10, 1, 4), 1, 2},
      {make(TELA_STAGE_STEP_X0, 1, 10), 1, 2},
      {make(TELA_STAGE_STEP_X0, 5, 10), 1, 2},
      {make(TELA_STAGE_STEP_X0, 9, 10), 1, 2},
      {make(TELA_STAGE_DECODE_START), 1, 2},
      {make(TELA_STAGE_DECODE_DONE), 1, 2},
      {make(TELA_STAGE_DONE), 1, 2},
  };
  for (const auto& s : steps) {
    const int next = serve::advance_pct(cur, s.ev, s.pass, s.passes);
    if (next != cur) seen.push_back(next);
    cur = next;
  }
  require(std::is_sorted(seen.begin(), seen.end()), "progress never moves backwards");
  require(seen.size() >= 9, "two-pass sequence keeps emitting distinct steps, got " + std::to_string(seen.size()));
  require(cur == 99, "sequence ends at 99");
  const int stage2_moves = int(std::count_if(seen.begin(), seen.end(), [](int v) { return v > 51 && v < 85; }));
  require(stage2_moves >= 2, "stage 2 produces more than one visible value, got " + std::to_string(stage2_moves));
}

}

int main() {
  return check::run("serve_progress", [] {
    test_bands();
    test_single_pass();
    test_two_pass();
    test_monotonic_sequence();
  });
}

#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/qwenimage/layout.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

// The fixture is one 8x8 condition image then one 8x8 target, each 64 latent tokens, written by
// scripts/qwenimage_parity_fixture.py from the diffusers reference.
constexpr int k_side = 8;

std::vector<float> read_floats(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<float> out(count);
  read_into(st, name, out.data(), count);
  return out;
}

template <class T>
std::vector<T> read_raw(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::vector<T> out(v.bytes / sizeof(T));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

void test_matches_reference(const std::filesystem::path& fixture) {
  const Safetensors st(fixture);
  const auto slots = read_raw<std::uint8_t>(st, "input.img_mask");
  const auto image_ids = read_raw<std::int32_t>(st, "stage.image_ids");
  const auto target_mask = read_raw<std::uint8_t>(st, "stage.target_token_mask");

  const std::vector<qwenimage::Extent> images = {{1, k_side, k_side}, {1, k_side, k_side}};
  const qwenimage::Layout layout = qwenimage::Layout::plan(slots, images);

  require(layout.rows == int(image_ids.size()),
          "joint rows = " + std::to_string(layout.rows) + ", reference has " + std::to_string(image_ids.size()));

  // `image_ids` is -1 at text positions, so its sign reproduces the per-row image flag.
  int row_mismatch = -1;
  for (int r = 0; r < layout.rows; ++r)
    if ((image_ids[std::size_t(r)] >= 0) != (layout.image_token[std::size_t(r)] != 0)) {
      row_mismatch = r;
      break;
    }
  require(row_mismatch < 0, "image_token agrees with the reference's image_ids (first bad row " +
                                std::to_string(row_mismatch) + ")");

  const int reference_prefix =
      int(std::count(target_mask.begin(), target_mask.end(), std::uint8_t{0}));
  require(layout.prefix_rows == reference_prefix,
          "prefix_rows = " + std::to_string(layout.prefix_rows) + ", reference has " +
              std::to_string(reference_prefix));
  require(layout.target_rows() == images.back().tokens(), "the target run holds exactly its own tokens");

  // Runs must alternate text/image and tile the sequence exactly.
  require(layout.bounds.size() == std::size_t(layout.runs()) + 1, "one more bound than runs");
  require(layout.bounds.front() == 0 && layout.bounds.back() == layout.rows, "bounds tile the sequence");
  for (int s = 0; s + 1 < layout.runs(); ++s)
    require(layout.text_run[std::size_t(s)] != layout.text_run[std::size_t(s + 1)] ||
                image_ids[std::size_t(layout.bounds[std::size_t(s)])] !=
                    image_ids[std::size_t(layout.bounds[std::size_t(s + 1)])],
            "adjacent runs differ in kind or in image block");

  require(layout.mod_ranges.size() == 2, "two modulation stretches: cacheable prefix, then target");
  require(layout.mod_ranges[0].mod == 1 && layout.mod_ranges[1].mod == 0,
          "the prefix reads the t=0 row and the target the sampled row");
}

void test_rope_matches_reference(const std::filesystem::path& fixture) {
  const Safetensors st(fixture);
  const auto slots = read_raw<std::uint8_t>(st, "input.img_mask");
  const std::vector<qwenimage::Extent> images = {{1, k_side, k_side}, {1, k_side, k_side}};
  const qwenimage::Layout layout = qwenimage::Layout::plan(slots, images);

  qwenimage::Config cfg{};
  cfg.head_dim = qwenimage::k_head_dim;
  const std::vector<float2> got = qwenimage::rope_table(cfg, layout, images);
  const std::vector<float> want = read_floats(st, "stage.rotary_emb");

  require(want.size() == got.size() * 2, "the reference table is (rows, pairs, 2)");

  std::vector<double> errs(got.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double dr = double(got[i].x) - double(want[2 * i]);
    const double di = double(got[i].y) - double(want[2 * i + 1]);
    errs[i] = std::sqrt(dr * dr + di * di);
  }
  std::vector<double> sorted = errs;
  std::sort(sorted.begin(), sorted.end());
  const double worst = sorted.back();
  const double median = sorted[sorted.size() / 2];
  const std::size_t over = std::size_t(std::count_if(errs.begin(), errs.end(), [](double e) { return e > 1e-7; }));
  std::printf("  rope deviation: median=%.3e worst=%.3e  (%zu of %zu pairs over 1e-7)\n", median, worst,
              over, errs.size());

  // Both sides take the angle in double and round once to float, so one ulp at this magnitude is
  // ~1.2e-7 per component; the bar allows a few of those and nothing structural.
  require(worst < 5e-6, "rope table matches the reference (worst " + std::to_string(worst) + ")");
  require(median < 1e-6, "the deviation is rounding, not a systematic offset (median " +
                             std::to_string(median) + ")");
}

void test_refuses_mismatched_extents() {
  const std::vector<std::uint8_t> slots = {0, 1, 1, 0};  // 2 slots = 8 latent tokens
  const std::string err = check::error_of([&] {
    qwenimage::Layout::plan(slots, std::vector<qwenimage::Extent>{{1, 2, 2}});  // only 4
  });
  require(err.find("latent tokens") != std::string::npos, "a slot/extent mismatch is refused: " + err);

  const std::string frames = check::error_of([&] {
    qwenimage::Layout::plan(slots, std::vector<qwenimage::Extent>{{2, 2, 2}});
  });
  require(frames.find("single-frame") != std::string::npos, "a multi-frame extent is refused: " + frames);

  // Two 2x2 blocks account for all 8 slotted tokens, but a text row trails the target.
  const std::string tail = check::error_of([&] {
    const std::vector<std::uint8_t> trailing_text = {1, 1, 0};
    qwenimage::Layout::plan(trailing_text, std::vector<qwenimage::Extent>{{1, 2, 2}, {1, 2, 2}});
  });
  require(tail.find("tail of the joint sequence") != std::string::npos,
          "a target that is not the tail is refused: " + tail);
}

}

int main() {
  return check::run("qwenimage_layout", [] {
    test_refuses_mismatched_extents();
    const std::filesystem::path fixture = check::repo("native/tests/data/qi21_layout.safetensors");
    test_matches_reference(fixture);
    test_rope_matches_reference(fixture);
  });
}

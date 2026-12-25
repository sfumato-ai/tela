#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/krea2/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

// What scripts/krea2_parity_fixture.py dumps: a 4x6 token grid behind seven text rows, with the
// miniature rope axes (8, 12, 12) tiling a 32-wide head at theta 1000.
constexpr int k_grid_h = 4, k_grid_w = 6, k_text_rows = 7;
constexpr int k_head_dim = 128;
constexpr std::array<int, 3> k_axes = {32, 48, 48};

std::vector<float> read_floats(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<float> out(count);
  read_into(st, name, out.data(), count);
  return out;
}

krea2::Config fixture_config() {
  krea2::Config cfg{};
  cfg.head_dim = k_head_dim;
  cfg.rope_axes = k_axes;
  cfg.rope_theta = krea2::k_rope_theta;
  return cfg;
}

void test_rows_are_text_then_image() {
  const krea2::Layout layout = krea2::Layout::plan(k_text_rows, {k_grid_h, k_grid_w});
  require(layout.text_rows == k_text_rows, "the text rows come first");
  require(layout.grid.tokens() == k_grid_h * k_grid_w,
          "the grid is " + std::to_string(layout.grid.tokens()) + " tokens");
  require(layout.rows() == k_text_rows + k_grid_h * k_grid_w,
          "the joint sequence is text + image, got " + std::to_string(layout.rows()));
}

void test_rope_matches_reference(const std::filesystem::path& fixture) {
  const Safetensors st(fixture);
  const krea2::Config cfg = fixture_config();
  const krea2::Layout layout = krea2::Layout::plan(k_text_rows, {k_grid_h, k_grid_w});
  const std::vector<float2> got = krea2::rope_table(cfg, layout);

  const std::vector<float> cos = read_floats(st, "stage.rotary_emb.cos");
  const std::vector<float> sin = read_floats(st, "stage.rotary_emb.sin");
  const std::size_t rows = std::size_t(layout.rows()), pairs = std::size_t(k_head_dim / 2);
  require(cos.size() == rows * std::size_t(k_head_dim),
          "the reference table is (rows, head_dim), got " + std::to_string(cos.size()));
  require(sin.size() == cos.size(), "cos and sin have the same extent");
  require(got.size() == rows * pairs, "tela's table is (rows, pairs)");

  double worst = 0;
  std::size_t worst_at = 0;
  std::vector<double> errs(got.size());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t j = 0; j < pairs; ++j) {
      const std::size_t mine = r * pairs + j, theirs = r * std::size_t(k_head_dim) + 2 * j;
      const double dc = double(got[mine].x) - double(cos[theirs]);
      const double ds = double(got[mine].y) - double(sin[theirs]);
      errs[mine] = std::sqrt(dc * dc + ds * ds);
      if (errs[mine] > worst) worst = errs[mine], worst_at = mine;
      // The duplicated odd channel has to agree too, or the two sides disagree about the pairing.
      require(cos[theirs] == cos[theirs + 1] && sin[theirs] == sin[theirs + 1],
              "the reference repeat-interleaves each pair (row " + std::to_string(r) + ", pair " +
                  std::to_string(j) + ")");
    }
  }
  std::vector<double> sorted = errs;
  std::sort(sorted.begin(), sorted.end());
  std::printf("  rope deviation: median=%.3e worst=%.3e at row %zu\n", sorted[sorted.size() / 2], worst,
              worst_at / pairs);

  // Both sides take the angle in double and round once to float, so only float rounding survives.
  require(worst < 5e-6, "rope table matches the reference (worst " + std::to_string(worst) + ")");
  require(sorted[sorted.size() / 2] < 1e-6,
          "the deviation is rounding, not an offset (median " + std::to_string(sorted[sorted.size() / 2]) + ")");

  // Text rows sit at the origin on all three axes, so their rotation is the identity. If that ever
  // stops holding, dropping the padding rows stops being equivalent to masking them.
  for (std::size_t j = 0; j < pairs; ++j)
    require(got[j].x == 1.f && got[j].y == 0.f, "a text row does not rotate (pair " + std::to_string(j) + ")");
}

void test_refuses_an_empty_request() {
  const std::string no_text = check::error_of([] { krea2::Layout::plan(0, {4, 6}); });
  require(no_text.find("no text rows") != std::string::npos, "an empty prompt is refused: " + no_text);

  const std::string no_grid = check::error_of([] { krea2::Layout::plan(7, {0, 6}); });
  require(no_grid.find("token grid must be positive") != std::string::npos,
          "an empty grid is refused: " + no_grid);

  krea2::Config cfg = fixture_config();
  cfg.rope_axes = {8, 12, 10};  // 30, not the 32-wide head
  const std::string bad_axes =
      check::error_of([&] { (void)krea2::rope_table(cfg, krea2::Layout::plan(7, {4, 6})); });
  require(bad_axes.find("do not tile one head") != std::string::npos,
          "axes that do not fill a head are refused: " + bad_axes);
}

}

void test_boost_weights_land_on_their_own_references() {
  const krea2::Layout layout = krea2::Layout::plan(5, {4, 6}, {{3, 5}, {2, 2}});
  const int scene_tokens = 15, subject_tokens = 4;
  require(layout.ref_rows() == scene_tokens + subject_tokens, "the fixture's two references");

  // Unset, or set to one, there is nothing to weight and nothing is allocated.
  require(layout.boost_weights(1.0f, 1.0f, false).empty(), "a weight of one is no weight at all");
  require(krea2::Layout::plan(5, {4, 6}).boost_weights(2.5f, 0.4f, false).empty(),
          "a render with no references has nothing to weight");

  // Carried: the references are the tail of the sequence, after text and image.
  {
    const std::vector<float> w = layout.boost_weights(2.5f, 0.4f, false);
    require(w.size() == std::size_t(layout.rows()), "one weight per key of the joint sequence");
    for (int i = 0; i < layout.split(); ++i) require(w[std::size_t(i)] == 0.f, "text and image carry none");
    for (int i = 0; i < scene_tokens; ++i)
      require(std::abs(w[std::size_t(layout.split() + i)] - std::log(0.4f)) < 1e-6f,
              "the earlier reference is the scene");
    for (int i = 0; i < subject_tokens; ++i)
      require(std::abs(w[std::size_t(layout.split() + scene_tokens + i)] - std::log(2.5f)) < 1e-6f,
              "the last reference is the subject");
  }

  // Cached: the references are a prefix the kernel walks first, so they come first here too.
  {
    const std::vector<float> w = layout.boost_weights(2.5f, 0.4f, true);
    require(w.size() == std::size_t(layout.ref_rows() + layout.split()),
            "one weight per key, the prefix's rows and then the sequence's");
    require(std::abs(w[0] - std::log(0.4f)) < 1e-6f, "the prefix starts with the scene");
    require(std::abs(w[std::size_t(scene_tokens)] - std::log(2.5f)) < 1e-6f, "then the subject");
    for (int i = 0; i < layout.split(); ++i)
      require(w[std::size_t(layout.ref_rows() + i)] == 0.f, "and the sequence itself carries none");
  }

  // A single reference is the subject, not the scene -- the convention reads from the end.
  {
    const krea2::Layout one = krea2::Layout::plan(5, {4, 6}, {{2, 2}});
    const std::vector<float> w = one.boost_weights(2.5f, 0.4f, false);
    require(std::abs(w[std::size_t(one.split())] - std::log(2.5f)) < 1e-6f,
            "the only reference is the subject");
  }

  // Zero is a reference the image cannot see, and log(0) would be an infinity the kernel would
  // carry into its softmax, so it is floored where the node that trained these adapters floors it.
  {
    const std::vector<float> w = layout.boost_weights(0.0f, 1.0f, false);
    require(std::isfinite(w[std::size_t(layout.split() + scene_tokens)]), "a weight of zero stays finite");
  }
}

// Placement is rotation coordinates, and the whole point of `beside` is that it shares none with
// the target. Checked through the one thing that reads them.
void test_placement_moves_a_reference_off_the_target() {
  const krea2::Config cfg = fixture_config();
  const krea2::Grid target{4, 6};

  auto columns_of = [&](krea2::Place place) {
    krea2::Layout layout = krea2::Layout::plan(5, target, {{2, 3}});
    layout.refs.back().place = place;
    // Two layouts that differ only in placement give the same table exactly when the coordinates
    // agree, so comparing tables is comparing the coordinates.
    return krea2::rope_table(cfg, layout);
  };
  auto same = [](const std::vector<float2>& a, const std::vector<float2>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (a[i].x != b[i].x || a[i].y != b[i].y) return false;
    return true;
  };

  const std::vector<float2> aligned = columns_of(krea2::Place::aligned);
  require(same(columns_of(krea2::Place::aligned), aligned), "the table is a function of the layout");
  require(!same(columns_of(krea2::Place::beside), aligned), "beside is not where aligned is");
  require(!same(columns_of(krea2::Place::bag), aligned), "nor is bag");
  require(!same(columns_of(krea2::Place::beside), columns_of(krea2::Place::bag)),
          "and the two are not each other");

  // The target's own rows are untouched by where a reference went: only the reference moved.
  const krea2::Layout layout = krea2::Layout::plan(5, target, {{2, 3}});
  const std::size_t pairs = std::size_t(cfg.head_dim / 2);
  const std::vector<float2> beside = columns_of(krea2::Place::beside);
  for (std::size_t r = 0; r < std::size_t(layout.split()) * pairs; ++r)
    require(aligned[r].x == beside[r].x && aligned[r].y == beside[r].y,
            "text and image rows sit where they always did");
}

int main() {
  return check::run("krea2_layout", [] {
    test_rows_are_text_then_image();
    test_refuses_an_empty_request();
    test_boost_weights_land_on_their_own_references();
    test_placement_moves_a_reference_off_the_target();
    test_rope_matches_reference(check::repo("native/tests/data/krea2_layout.safetensors"));
  });
}

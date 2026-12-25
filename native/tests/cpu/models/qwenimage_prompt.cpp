#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/qwenimage/prompt_format.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace pf = tela::qwenimage::prompt_format;

// Matches scripts/qwenimage_prompt_fixture.py.
constexpr const char* k_prompt =
    "Close-up editorial studio portrait of a young woman with freckles, curly auburn hair, crisp green "
    "eyes, soft key light on warm neutral backdrop, natural skin pores, 85mm f/2 lens, medium format "
    "photography";

template <class T>
std::vector<T> read_raw(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::vector<T> out(v.bytes / sizeof(T));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

std::string head_of(const std::vector<std::int32_t>& ids, std::size_t from, std::size_t count) {
  std::string s = "[";
  for (std::size_t i = from; i < std::min(from + count, ids.size()); ++i) {
    if (i > from) s += ", ";
    s += std::to_string(ids[i]);
  }
  return s + "]";
}

// The engine leaves a vision row's id at zero, since nothing reads it, while the reference carries
// the `<|image_pad|>` id there. Everywhere else the two token streams have to agree exactly.
void compare_ids(const std::string& label, const std::vector<std::int32_t>& got,
                 const std::vector<std::int32_t>& want, const std::vector<std::uint8_t>& got_mask,
                 const std::vector<std::uint8_t>& want_mask, std::int32_t pad_id) {
  require(got.size() == want.size(), label + ": " + std::to_string(got.size()) + " rows, the reference has " +
                                         std::to_string(want.size()));
  require(got_mask == want_mask, label + ": the condition-image mask differs from the reference");
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (want_mask[i] != 0) {
      require(want[i] == pad_id, label + ": the reference marks row " + std::to_string(i) +
                                     " as an image row but its id is not the pad token");
      continue;
    }
    require(got[i] == want[i], label + ": row " + std::to_string(i) + " is " + std::to_string(got[i]) +
                                   ", the reference has " + std::to_string(want[i]) + " (near " +
                                   head_of(got, i > 3 ? i - 3 : 0, 8) + " vs " +
                                   head_of(want, i > 3 ? i - 3 : 0, 8) + ")");
  }
}

void test_matches_reference(const std::filesystem::path& fixture, const std::filesystem::path& assets) {
  const Safetensors st(fixture);
  const std::vector<std::int32_t> meta = read_raw<std::int32_t>(st, "meta");
  require(meta.size() == 7, "the fixture's meta row carries seven fields");
  const int want_drop = meta[0], pad_id = meta[1];
  const int ref_w = meta[2], ref_h = meta[3], src_w = meta[4], src_h = meta[5], side = meta[6];

  const text_encoder::Tokenizer tok(assets);
  // `build` reads only the vision geometry, so the test states exactly that much rather than
  // standing in a whole checkpoint's config.
  const text_encoder::Config cfg{.patch_size = 16, .spatial_merge = 2};
  require(tok.special_id("<|image_pad|>") == pad_id,
          "the bundled tokenizer agrees with the processor on the image pad token");

  // The pipeline's resize has to land where the reference's did, since the grid follows from it.
  const pf::Size fitted = pf::fit(side, src_w, src_h);
  std::printf("  fit(%d, %dx%d) = %dx%d, reference %dx%d\n", side, src_w, src_h, fitted.width, fitted.height,
              ref_w, ref_h);
  require(fitted.width == ref_w && fitted.height == ref_h,
          "the condition image is resized to the size the reference used");

  {
    const pf::Built built = pf::build(tok, cfg, k_prompt, {});
    std::printf("  t2i : %d rows, drop %d\n", built.kept_rows(), built.drop_rows);
    require(built.drop_rows == want_drop, "the system turn is " + std::to_string(built.drop_rows) +
                                              " rows, the reference drops " + std::to_string(want_drop));
    require(built.spans.empty(), "a text-only prompt has no vision spans");
    const std::vector<std::int32_t> ids(built.tokens.ids.begin() + built.drop_rows, built.tokens.ids.end());
    compare_ids("t2i", ids, read_raw<std::int32_t>(st, "t2i.kept_ids"), built.img_mask,
                read_raw<std::uint8_t>(st, "t2i.img_mask"), pad_id);
  }

  {
    const pf::Ref ref{fitted.width, fitted.height};
    const pf::Built built = pf::build(tok, cfg, k_prompt, {&ref, 1});
    const std::vector<std::int32_t> grid = read_raw<std::int32_t>(st, "ti2i.grid_thw");
    require(grid.size() == 3, "one condition image means one grid row");
    require(built.tokens.grids.size() == 1, "one condition image means one grid");
    std::printf("  ti2i: %d rows, grid %dx%d (reference %dx%d), span [%d, %d)\n", built.kept_rows(),
                built.tokens.grids[0].h, built.tokens.grids[0].w, grid[1], grid[2], built.spans[0].first,
                built.spans[0].second);
    require(built.tokens.grids[0].h == grid[1] && built.tokens.grids[0].w == grid[2],
            "the vision grid matches the processor's");
    require(built.drop_rows == want_drop, "the system turn is the same length with a condition image");

    const std::vector<std::int32_t> ids(built.tokens.ids.begin() + built.drop_rows, built.tokens.ids.end());
    compare_ids("ti2i", ids, read_raw<std::int32_t>(st, "ti2i.kept_ids"), built.img_mask,
                read_raw<std::uint8_t>(st, "ti2i.img_mask"), pad_id);

    // Every merged patch gets a row, and the span has to cover exactly those.
    const int merged = (grid[1] / cfg.spatial_merge) * (grid[2] / cfg.spatial_merge);
    require(built.spans[0].second - built.spans[0].first == merged,
            "the span covers one row per merged patch (" + std::to_string(merged) + ")");
    require(built.tokens.positions.size() == 3 * built.tokens.ids.size(),
            "positions cover three axes of every row");
  }
}

}

int main() {
  return check::run("qwenimage_prompt", [] {
    test_matches_reference(check::repo("native/tests/data/qi21_prompt.safetensors"),
                           check::repo("native/assets/qwen2-tokenizer"));
  });
}

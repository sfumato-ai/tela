#include "common/test_support.h"
#include "models/common/tokenizer.h"
#include "models/krea2/prompt_format.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace pf = tela::krea2::prompt_format;

// The builder reads the encoder config only to place a reference picture's vision grid; a prompt
// with no references never touches it, so these cases pass the merge factor and nothing else.
text_encoder::Config text_config() {
  text_encoder::Config cfg{};
  cfg.spatial_merge = 2;
  return cfg;
}

void test_template_matches_the_reference_counts(const std::filesystem::path& tokenizer_dir) {
  const text_encoder::Tokenizer tok(tokenizer_dir);
  const text_encoder::Config cfg = text_config();

  const pf::Built built = pf::build(tok, cfg, "a red apple on a wooden table");
  std::printf("  drop_rows=%d kept_rows=%d total=%zu\n", built.drop_rows, built.kept_rows(),
              built.tokens.ids.size());

  require(built.drop_rows == pf::k_prefix_rows,
          "the system prefix is " + std::to_string(built.drop_rows) + " tokens, the reference's 34");
  require(built.kept_rows() > pf::k_suffix_rows, "the prompt contributes rows of its own");

  const pf::Built empty = pf::build(tok, cfg, "");
  require(empty.kept_rows() > pf::k_suffix_rows, "an empty prompt still reads as something");

  // Positions count real tokens only, which with the padding left out is the row index.
  require(built.tokens.positions.size() == 3 * built.tokens.ids.size(),
          "positions cover three axes of every row");
  for (std::size_t axis = 0; axis < 3; ++axis) {
    for (std::size_t r = 0; r < built.tokens.ids.size(); ++r) {
      const float want = float(r);
      const float got = built.tokens.positions[axis * built.tokens.ids.size() + r];
      require(got == want, "axis " + std::to_string(axis) + " row " + std::to_string(r) + " is at " +
                               std::to_string(got) + ", wanted " + std::to_string(want));
    }
  }
}

void test_a_long_prompt_keeps_its_assistant_turn(const std::filesystem::path& tokenizer_dir) {
  const text_encoder::Tokenizer tok(tokenizer_dir);
  const text_encoder::Config cfg = text_config();

  std::string long_prompt;
  for (int i = 0; i < 4000; ++i) long_prompt += "a very long prompt about nothing in particular ";

  const pf::Built built = pf::build(tok, cfg, long_prompt);
  std::printf("  truncated kept_rows=%d of %d\n", built.kept_rows(), pf::k_max_rows);
  require(built.kept_rows() == pf::k_max_rows,
          "a long prompt fills the block exactly, got " + std::to_string(built.kept_rows()));

  // The suffix is what tells the encoder the user's turn ended; losing it to truncation would
  // change what every tapped layer sees.
  const pf::Built short_built = pf::build(tok, cfg, "a red apple on a wooden table");
  const std::size_t n = std::size_t(pf::k_suffix_rows);
  require(std::vector<std::int32_t>(built.tokens.ids.end() - n, built.tokens.ids.end()) ==
              std::vector<std::int32_t>(short_built.tokens.ids.end() - n, short_built.tokens.ids.end()),
          "the assistant turn survives truncation");

  bool refused = false;
  try {
    pf::build(tok, cfg, "anything", {}, pf::k_suffix_rows);
  } catch (const std::exception&) {
    refused = true;
  }
  require(refused, "a block with no room for the assistant turn is refused");
}

void test_the_taps_are_layer_outputs_of_a_36_layer_encoder() {
  require(pf::k_tap_layers.size() == 12, "twelve taps");
  for (std::size_t i = 0; i < pf::k_tap_layers.size(); ++i) {
    const int index = pf::k_tap_layers[i];
    // 0 is the embedding output and 36 is the final normed state; neither is a layer output.
    require(index >= 1 && index <= 35, "tap " + std::to_string(index) + " is a layer output");
    if (i > 0) require(index > pf::k_tap_layers[i - 1], "the taps climb through the stack");
  }
}

}

int main() {
  return check::run("krea2_prompt", [] {
    const std::filesystem::path tokenizer_dir = check::repo("native/assets/qwen2-tokenizer");
    test_template_matches_the_reference_counts(tokenizer_dir);
    test_a_long_prompt_keeps_its_assistant_turn(tokenizer_dir);
    test_the_taps_are_layer_outputs_of_a_36_layer_encoder();
  });
}

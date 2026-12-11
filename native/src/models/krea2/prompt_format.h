#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <array>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::krea2::prompt_format {

// Krea 2 wraps the prompt in a chat template and drops the system turn from what the transformer
// reads. Unlike every other family here it pads in the *middle*: the reference tokenizes
// `[system | user | prompt]` to a fixed length and concatenates the assistant suffix after the
// padding, so the suffix sits downstream of a hole. tela leaves the padding out.
//
// That is the same arithmetic, not an approximation. The reference numbers positions by
// `cumsum(mask) - 1`, so a padded row consumes no rotary position; it is excluded as an attention
// key everywhere by the key-padding mask; and its own output lane is dropped at the transformer's
// output slice. The parity fixture asserts the two agree end to end.
inline constexpr std::string_view k_prefix =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
inline constexpr std::string_view k_suffix = "<|im_end|>\n<|im_start|>assistant\n";

inline constexpr int k_prefix_rows = 34;
inline constexpr int k_suffix_rows = 5;

inline constexpr int k_max_rows = 512;

inline constexpr std::array<int, 12> k_tap_layers = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};

struct Ref {
  int width = 0, height = 0;
};

Ref fit_vision(int width, int height);

struct Built {
  text_encoder::Tokens tokens;
  std::vector<std::pair<int, int>> spans;
  int drop_rows = 0;

  int kept_rows() const noexcept { return int(tokens.ids.size()) - drop_rows; }
};

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs = {}, int max_rows = k_max_rows);

}

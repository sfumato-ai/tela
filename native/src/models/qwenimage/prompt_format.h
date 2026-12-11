#pragma once

#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::qwenimage::prompt_format {

inline constexpr std::string_view k_system = "Comprehend and analyze the provided prompt.";

struct Ref {
  int width = 0, height = 0;
};

struct Size {
  int width = 0, height = 0;
};

Size fit(int output_side, int width, int height);

struct Built {
  text_encoder::Tokens tokens;
  std::vector<std::pair<int, int>> spans;
  std::vector<std::uint8_t> img_mask;
  int drop_rows = 0;

  int kept_rows() const noexcept { return int(tokens.ids.size()) - drop_rows; }
};

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs);

}

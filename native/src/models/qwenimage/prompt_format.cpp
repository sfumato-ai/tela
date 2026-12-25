#include "models/qwenimage/prompt_format.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace tela::qwenimage::prompt_format {

namespace {

constexpr int k_multiple = 32;

std::string user_prefix() {
  return "<|im_start|>system\n" + std::string(k_system) + "<|im_end|>\n";
}

}

Size fit(int output_side, int width, int height) {
  TELA_CHECK(output_side > 0 && width > 0 && height > 0,
           "qwenimage prompt: a fit needs a positive output side and image size");
  const double ratio = double(width) / double(height);
  const double area = double(output_side) * double(output_side);
  const double w = std::sqrt(area * ratio);
  const auto snap = [](double value) {
    return std::max(k_multiple, int(std::nearbyint(value / k_multiple)) * k_multiple);
  };
  return {snap(w), snap(w / ratio)};
}

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs) {
  Built built{};

  text_encoder::append_text(built.tokens, tok, user_prefix());
  built.drop_rows = int(built.tokens.ids.size());

  text_encoder::append_text(built.tokens, tok, "<|im_start|>user\n");
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const std::string label = (i == 0 ? "" : " ") + ("<image" + std::to_string(i + 1) + ">");
    text_encoder::append_text(built.tokens, tok, label);
    TELA_CHECK(refs[i].width > 0 && refs[i].height > 0, "qwenimage prompt: a condition image needs a size");
    text_encoder::append_vision(built.tokens, tok, refs[i].height, refs[i].width, cfg.patch_size,
                                cfg.spatial_merge, built.spans);
  }
  text_encoder::append_text(built.tokens, tok, prompt.empty() ? std::string_view(" ") : prompt);
  text_encoder::append_text(built.tokens, tok, "<|im_end|>\n<|im_start|>assistant\n");

  text_encoder::fill_positions(built.tokens, built.spans, 0, 0.f, cfg.spatial_merge);
  for (auto& span : built.spans) span.second += span.first;

  built.img_mask.assign(std::size_t(built.kept_rows()), 0);
  for (std::int32_t row : built.tokens.vision) {
    TELA_CHECK(row >= built.drop_rows, "qwenimage prompt: a condition image landed in the dropped system turn");
    built.img_mask[std::size_t(row - built.drop_rows)] = 1;
  }
  return built;
}

}

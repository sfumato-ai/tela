#include "models/krea2/prompt_format.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace tela::krea2::prompt_format {
namespace {

constexpr int k_vision_pixels = 384 * 384;
constexpr int k_vision_multiple = 16;

}

Ref fit_vision(int width, int height) {
  TELA_CHECK(width > 0 && height > 0, "krea2 prompt: a reference picture needs a positive size");
  const double scale = std::min(1.0, std::sqrt(double(k_vision_pixels) / (double(width) * double(height))));
  const auto snap = [](double value) {
    return std::max(k_vision_multiple,
                    int(std::nearbyint(value / k_vision_multiple)) * k_vision_multiple);
  };
  return {snap(double(width) * scale), snap(double(height) * scale)};
}

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs, int max_rows) {
  TELA_CHECK(max_rows > k_suffix_rows,
           "krea2 prompt: " + std::to_string(max_rows) + " rows leaves no room for the assistant turn");

  Built built{};
  text_encoder::append_text(built.tokens, tok, k_prefix);
  built.drop_rows = int(built.tokens.ids.size());
  TELA_CHECK(built.drop_rows == k_prefix_rows,
           "krea2 prompt: the system prefix came to " + std::to_string(built.drop_rows) +
               " tokens, not the " + std::to_string(k_prefix_rows) + " the reference slices off");

  for (std::size_t i = 0; i < refs.size(); ++i) {
    text_encoder::append_text(built.tokens, tok, "Picture " + std::to_string(i + 1) + ": ");
    TELA_CHECK(refs[i].width > 0 && refs[i].height > 0,
             "krea2 prompt: reference " + std::to_string(i + 1) + " needs a size");
    text_encoder::append_vision(built.tokens, tok, refs[i].height, refs[i].width, cfg.patch_size,
                                cfg.spatial_merge, built.spans);
  }
  const std::size_t fixed = built.tokens.ids.size();
  const std::size_t room = std::size_t(k_prefix_rows) + std::size_t(max_rows - k_suffix_rows);
  TELA_CHECK(fixed < room, "krea2 prompt: " + std::to_string(refs.size()) +
                             " reference pictures come to " + std::to_string(fixed - std::size_t(k_prefix_rows)) +
                             " rows, which fills the " + std::to_string(max_rows) +
                             " the text encoder reads");

  text_encoder::append_text(built.tokens, tok, prompt.empty() ? std::string_view(" ") : prompt);

  if (built.tokens.ids.size() > room) built.tokens.ids.resize(room);

  const std::size_t before_suffix = built.tokens.ids.size();
  text_encoder::append_text(built.tokens, tok, k_suffix);
  TELA_CHECK(int(built.tokens.ids.size() - before_suffix) == k_suffix_rows,
           "krea2 prompt: the assistant suffix came to " +
               std::to_string(built.tokens.ids.size() - before_suffix) + " tokens, not " +
               std::to_string(k_suffix_rows));

  text_encoder::fill_positions(built.tokens, built.spans, 0, 0.f, cfg.spatial_merge);
  for (auto& span : built.spans) span.second += span.first;
  return built;
}

}

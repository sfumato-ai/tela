#pragma once

#include "text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {

inline constexpr std::size_t k_max_prompt_tokens = 16384;
inline constexpr int k_qwen35_feature_layer = 61;
inline constexpr int k_qwen35_feature_dim = 5120;

enum class RefKind : std::uint8_t { image, video, audio };

struct TokenizedPrompt {
  std::vector<std::int32_t> ids;
  std::size_t prompt_start = 0;
  std::size_t prompt_token_count = 0;
};

std::string_view rules_header() noexcept;
std::string_view audio_placeholder() noexcept;
std::string normalize_prompt_aliases(std::string_view prompt);
std::string render_markdown(std::string_view json_text);
std::string format_text(std::string_view raw_prompt);
std::string format_ref_prefix(std::span<const RefKind> refs);
TokenizedPrompt tokenize_prompt(const seppia::text::Tokenizer& tokenizer, std::string_view prompt,
                                std::span<const RefKind> refs = {});

}  // namespace tela::models::magi2

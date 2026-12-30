#pragma once

#include "models/common/window.h"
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

struct RefSlot {
  RefKind kind = RefKind::image;
  int grid_h = 0;
  int grid_w = 0;
  std::vector<float> video_timestamps;
};

struct VisionSpan {
  int token_offset = 0;
  int grid_h = 0;
  int grid_w = 0;
  int image_index = 0;
  RefKind kind = RefKind::image;
  int pair_index = 0;
};

struct TokenizedPrompt {
  std::vector<std::int32_t> ids;
  std::size_t prompt_start = 0;
  std::size_t prompt_token_count = 0;
  std::vector<VisionSpan> vision_spans;
  std::vector<std::int32_t> pos_t;
  std::vector<std::int32_t> pos_h;
  std::vector<std::int32_t> pos_w;
};

std::string_view rules_header() noexcept;
std::string_view audio_placeholder() noexcept;
std::string normalize_prompt_aliases(std::string_view prompt);
std::string render_markdown(std::string_view json_text);
std::string format_text(std::string_view raw_prompt);
std::string format_ref_prefix(std::span<const RefKind> refs);
TokenizedPrompt tokenize_prompt(const seppia::text::Tokenizer& tokenizer, std::string_view prompt,
                                std::span<const RefKind> refs = {});
TokenizedPrompt tokenize_multimodal_prompt(const seppia::text::Tokenizer& tokenizer, std::string_view prompt,
                                           std::span<const RefSlot> refs, int spatial_merge = 2);

window::PromptBeats split_json_timeline(std::string_view json_prompt, const window::Plan& p, const window::Quantum& q,
                                        double fps, bool is_rope_global);

}  // namespace tela::models::magi2

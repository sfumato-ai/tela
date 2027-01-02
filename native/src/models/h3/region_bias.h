#pragma once

#include "kernels/attn/region_bias.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::model::rb {

inline constexpr float k_log2_e = 1.4426950408889634f;
inline constexpr std::uint64_t k_all_bits = ~std::uint64_t(0);

struct Rule {
  std::string phrase;
  std::filesystem::path mask_path;
  float inside = 2.0f;
  float outside = 0.0f;
  std::uint64_t step_mask = k_all_bits;
  std::uint64_t layer_mask = k_all_bits;
  bool record_only = false;

  bool has_mask() const noexcept { return !mask_path.empty(); }
  bool active_at_step(int step) const noexcept {
    return step >= 0 && step < 64 && ((step_mask >> step) & 1ull) != 0ull;
  }
  bool operator==(const Rule&) const = default;
};

struct Spec {
  std::vector<Rule> rules;

  bool active() const noexcept { return !rules.empty(); }
  bool operator==(const Spec&) const = default;
};

struct CompiledStep {
  std::uint64_t layer_mask = 0;
  int active_text_count = 0;
  int num_records = 0;
  std::vector<float> text_bias_log2;
  std::vector<std::int32_t> text_col_to_slot;
  std::vector<float> bias_table_log2;
  std::vector<std::int32_t> record_col_to_rec;

  bool has_bias() const noexcept {
    return !text_bias_log2.empty() || (active_text_count > 0 && !bias_table_log2.empty());
  }
  bool has_record() const noexcept { return num_records > 0 && !record_col_to_rec.empty(); }
  bool active() const noexcept { return layer_mask != 0 && (has_bias() || has_record()); }
};

struct Compiled {
  int text_rows = 0;
  int video_begin = 0;
  int video_rows = 0;
  std::vector<CompiledStep> configs;
  std::vector<int> step_to_config;

  bool active() const noexcept { return !configs.empty() && text_rows > 0 && video_rows > 0; }
};

Rule parse_rule(std::string_view key, std::string_view value, int total_blocks = 64);
bool is_clear_token(std::string_view value);

std::vector<std::int32_t> resolve_subsequence_rows(std::span<const std::int32_t> prompt_ids,
                                                   std::span<const std::int32_t> phrase_ids, int text_offset,
                                                   int text_rows);

using TokenizeFn = std::function<std::vector<std::int32_t>(std::string_view)>;

std::vector<std::int32_t> resolve_phrase_token_rows(const TokenizeFn& tokenize, std::string_view prompt_text,
                                                    std::string_view phrase, int text_rows);

Compiled compile(const Spec& spec, std::span<const std::vector<std::int32_t>> rule_text_rows,
                 std::span<const std::vector<float>> rule_video_masks, int text_rows, int video_begin, int video_rows,
                 int total_steps, int total_blocks);

std::size_t vram_bytes(const Compiled& compiled) noexcept;
std::size_t estimate_vram_bytes(const Spec& spec, int text_rows, int video_rows) noexcept;

}  // namespace tela::model::rb

#include "models/h3/region_bias.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::model::rb {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::number;
using parse::split;
using parse::trim;

std::size_t align256(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }

std::uint64_t parse_bitmask(std::string_view key, std::string_view value, std::string_view raw, int limit,
                            const char* label) {
  const std::string low = ascii_lower(trim(raw));
  if (low.empty() || low == "all") return k_all_bits;
  std::uint64_t mask = 0;
  for (const std::string_view part_raw : split(low, ',')) {
    const std::string_view part = trim(part_raw);
    if (part.empty()) fail(key, value, std::string("empty entry in ") + label);
    const std::size_t dots = part.find("..");
    if (dots != std::string_view::npos) {
      const int lo = number<int>(key, value, trim(part.substr(0, dots)));
      const int hi = number<int>(key, value, trim(part.substr(dots + 2)));
      if (lo < 0 || hi < lo || hi >= limit || hi >= 64)
        fail(key, value, std::string(label) + " range out of bounds [0, " + std::to_string(std::min(limit, 64) - 1) + "]");
      for (int i = lo; i <= hi; ++i) mask |= (std::uint64_t(1) << i);
    } else {
      const int idx = number<int>(key, value, part);
      if (idx < 0 || idx >= limit || idx >= 64)
        fail(key, value, std::string(label) + " index out of bounds [0, " + std::to_string(std::min(limit, 64) - 1) + "]");
      mask |= (std::uint64_t(1) << idx);
    }
  }
  if (mask == 0) fail(key, value, std::string(label) + " must select at least one index");
  return mask;
}

bool is_modifier_token(std::string_view tok) noexcept {
  const std::string low = ascii_lower(trim(tok));
  if (low == "record") return true;
  const std::size_t eq = low.find('=');
  if (eq == std::string_view::npos || eq == 0) return false;
  const std::string_view k = trim(std::string_view(low).substr(0, eq));
  return k == "in" || k == "inside" || k == "out" || k == "outside" || k == "steps" || k == "layers" || k == "mask";
}

}  // namespace

bool is_clear_token(std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  return low == "off" || low == "none";
}

Rule parse_rule(std::string_view key, std::string_view value, int total_blocks) {
  const std::string_view trimmed = trim(value);
  if (trimmed.empty())
    fail(key, value,
         "wanted <phrase>[:<mask.png>][:in=<f>][:out=<f>][:steps=0..4][:layers=0..41][:record] or off");
  const std::vector<std::string_view> parts = split(trimmed, ':');
  if (parts.empty() || trim(parts[0]).empty()) fail(key, value, "missing target phrase");

  Rule r;
  r.phrase = std::string(trim(parts[0]));
  bool has_in = false, has_out = false, has_steps = false, has_layers = false;
  std::size_t idx = 1;

  if (idx < parts.size()) {
    const std::string_view second = trim(parts[idx]);
    const bool looks_like_kv =
        second.find('=') != std::string_view::npos && second.find('/') == std::string_view::npos &&
        second.find('\\') == std::string_view::npos;
    if (!second.empty() && !is_modifier_token(second) && !looks_like_kv) {
      if (second.size() == 1 && idx + 1 < parts.size() &&
          ((second[0] >= 'A' && second[0] <= 'Z') || (second[0] >= 'a' && second[0] <= 'z')) &&
          !is_modifier_token(parts[idx + 1])) {
        r.mask_path = parse::path_from_utf8(std::string(second) + ":" + std::string(trim(parts[idx + 1])));
        idx += 2;
      } else {
        r.mask_path = parse::path_from_utf8(second);
        ++idx;
      }
    }
  }

  for (; idx < parts.size(); ++idx) {
    const std::string_view tok = trim(parts[idx]);
    if (tok.empty()) fail(key, value, "empty modifier after ':'");
    if (ascii_lower(tok) == "record") {
      r.record_only = true;
      continue;
    }
    const std::size_t eq = tok.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1u == tok.size())
      fail(key, value, "unknown region-bias modifier '" + std::string(tok) + "'");
    const std::string mk = ascii_lower(trim(tok.substr(0, eq)));
    const std::string_view mv = trim(tok.substr(eq + 1u));
    if (mk == "mask") {
      if (!r.mask_path.empty()) fail(key, value, "duplicate mask modifier");
      if (mv.size() == 1 && idx + 1 < parts.size() &&
          ((mv[0] >= 'A' && mv[0] <= 'Z') || (mv[0] >= 'a' && mv[0] <= 'z')) &&
          !is_modifier_token(parts[idx + 1])) {
        r.mask_path = parse::path_from_utf8(std::string(mv) + ":" + std::string(trim(parts[++idx])));
      } else {
        r.mask_path = parse::path_from_utf8(mv);
      }
    } else if (mk == "in" || mk == "inside") {
      if (has_in) fail(key, value, "duplicate inside bias");
      r.inside = number<float>(key, value, mv);
      if (!std::isfinite(r.inside) || std::fabs(r.inside) > 64.f)
        fail(key, value, "inside bias must be finite in [-64, 64]");
      has_in = true;
    } else if (mk == "out" || mk == "outside") {
      if (has_out) fail(key, value, "duplicate outside bias");
      r.outside = number<float>(key, value, mv);
      if (!std::isfinite(r.outside) || std::fabs(r.outside) > 64.f)
        fail(key, value, "outside bias must be finite in [-64, 64]");
      has_out = true;
    } else if (mk == "steps") {
      if (has_steps) fail(key, value, "duplicate steps mask");
      r.step_mask = parse_bitmask(key, value, mv, 64, "steps");
      has_steps = true;
    } else if (mk == "layers") {
      if (has_layers) fail(key, value, "duplicate layers mask");
      r.layer_mask = parse_bitmask(key, value, mv, std::max(1, total_blocks), "layers");
      has_layers = true;
    } else {
      fail(key, value, "unknown region-bias modifier '" + mk + "'");
    }
  }

  if (r.record_only && !has_in && !has_out) {
    r.inside = 0.f;
    r.outside = 0.f;
  }
  if (!r.has_mask() && has_out && r.outside != 0.f)
    fail(key, value, "outside bias requires a mask path (mask=<path> or positional :<mask.png>)");
  return r;
}

std::vector<std::int32_t> resolve_subsequence_rows(std::span<const std::int32_t> prompt_ids,
                                                   std::span<const std::int32_t> phrase_ids, int text_offset,
                                                   int text_rows) {
  std::vector<std::int32_t> rows;
  if (prompt_ids.empty() || phrase_ids.empty() || text_rows <= 0 || phrase_ids.size() > prompt_ids.size()) return rows;
  for (std::size_t i = 0; i + phrase_ids.size() <= prompt_ids.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0; j < phrase_ids.size(); ++j) {
      if (prompt_ids[i + j] != phrase_ids[j]) {
        match = false;
        break;
      }
    }
    if (!match) continue;
    for (std::size_t j = 0; j < phrase_ids.size(); ++j) {
      const int r = text_offset + int(i + j);
      if (r >= 0 && r < text_rows) rows.push_back(std::int32_t(r));
    }
  }
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}

std::vector<std::int32_t> resolve_phrase_token_rows(const TokenizeFn& tokenize, std::string_view prompt_text,
                                                    std::string_view phrase, int text_rows) {
  if (!tokenize || prompt_text.empty() || phrase.empty() || text_rows <= 0) return {};
  const std::vector<std::int32_t> prompt_ids = tokenize(prompt_text);
  const std::vector<std::int32_t> direct_ids = tokenize(phrase);
  std::vector<std::int32_t> rows = resolve_subsequence_rows(prompt_ids, direct_ids, 0, text_rows);
  if (!rows.empty()) return rows;
  const std::vector<std::int32_t> spaced_ids = tokenize(" " + std::string(phrase));
  rows = resolve_subsequence_rows(prompt_ids, spaced_ids, 0, text_rows);
  if (!rows.empty()) return rows;

  const std::string low_prompt = ascii_lower(prompt_text);
  const std::string low_phrase = ascii_lower(phrase);
  std::size_t pos = low_prompt.find(low_phrase);
  while (pos != std::string::npos) {
    const std::size_t prefix_len = tokenize(prompt_text.substr(0, pos)).size();
    const std::size_t upto_len = tokenize(prompt_text.substr(0, pos + phrase.size())).size();
    for (std::size_t k = prefix_len; k < upto_len; ++k) {
      if (int(k) < text_rows) rows.push_back(std::int32_t(k));
    }
    pos = low_prompt.find(low_phrase, pos + phrase.size());
  }
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}

Compiled compile(const Spec& spec, std::span<const std::vector<std::int32_t>> rule_text_rows,
                 std::span<const std::vector<float>> rule_video_masks, int text_rows, int video_begin, int video_rows,
                 int total_steps, int total_blocks) {
  Compiled out;
  out.text_rows = text_rows;
  out.video_begin = video_begin;
  out.video_rows = video_rows;
  if (!spec.active() || text_rows <= 0 || video_rows <= 0 || total_steps <= 0) return out;
  if (rule_text_rows.size() != spec.rules.size())
    throw std::invalid_argument("region_bias::compile: rule_text_rows size mismatch");
  if (!rule_video_masks.empty() && rule_video_masks.size() != spec.rules.size())
    throw std::invalid_argument("region_bias::compile: rule_video_masks size mismatch");

  const std::uint64_t valid_layers =
      (total_blocks >= 64) ? k_all_bits : ((std::uint64_t(1) << std::max(0, total_blocks)) - 1ull);
  out.step_to_config.assign(std::size_t(total_steps), -1);

  std::vector<std::vector<std::size_t>> config_signatures;
  for (int step = 0; step < total_steps; ++step) {
    std::vector<std::size_t> active_rules;
    for (std::size_t ri = 0; ri < spec.rules.size(); ++ri) {
      if (!spec.rules[ri].active_at_step(step)) continue;
      if (rule_text_rows[ri].empty()) continue;
      if ((spec.rules[ri].layer_mask & valid_layers) == 0) continue;
      active_rules.push_back(ri);
    }
    if (active_rules.empty()) continue;

    int existing = -1;
    for (std::size_t ci = 0; ci < config_signatures.size(); ++ci) {
      if (config_signatures[ci] == active_rules) {
        existing = int(ci);
        break;
      }
    }
    if (existing >= 0) {
      out.step_to_config[std::size_t(step)] = existing;
      continue;
    }

    CompiledStep cfg;
    std::vector<float> scalar_bias(std::size_t(text_rows), 0.f);
    bool any_scalar = false;
    std::vector<std::int32_t> col_to_slot(std::size_t(text_rows), -1);
    std::vector<std::int32_t> active_cols;
    std::vector<std::int32_t> rec_col(std::size_t(text_rows), -1);
    int rec_count = 0;

    for (const std::size_t ri : active_rules) {
      const Rule& r = spec.rules[ri];
      cfg.layer_mask |= (r.layer_mask & valid_layers);
      const bool masked = !rule_video_masks.empty() && !rule_video_masks[ri].empty();
      if (masked && rule_video_masks[ri].size() != std::size_t(video_rows))
        throw std::invalid_argument("region_bias::compile: video mask size mismatch");
      if (r.record_only) {
        const int rid = rec_count++;
        for (const std::int32_t col : rule_text_rows[ri]) {
          if (col >= 0 && col < text_rows) rec_col[std::size_t(col)] = rid;
        }
      }
      if (!r.record_only || r.inside != 0.f || r.outside != 0.f) {
        if (!masked) {
          if (r.inside != 0.f) {
            any_scalar = true;
            for (const std::int32_t col : rule_text_rows[ri]) {
              if (col >= 0 && col < text_rows) scalar_bias[std::size_t(col)] += r.inside * k_log2_e;
            }
          }
        } else {
          for (const std::int32_t col : rule_text_rows[ri]) {
            if (col < 0 || col >= text_rows) continue;
            if (col_to_slot[std::size_t(col)] < 0) {
              col_to_slot[std::size_t(col)] = std::int32_t(active_cols.size());
              active_cols.push_back(col);
            }
          }
        }
      }
    }

    if (any_scalar) cfg.text_bias_log2 = std::move(scalar_bias);
    if (!active_cols.empty()) {
      cfg.active_text_count = int(active_cols.size());
      cfg.text_col_to_slot = std::move(col_to_slot);
      cfg.bias_table_log2.assign(std::size_t(video_rows) * std::size_t(cfg.active_text_count), 0.f);
      for (const std::size_t ri : active_rules) {
        const Rule& r = spec.rules[ri];
        const bool masked = !rule_video_masks.empty() && !rule_video_masks[ri].empty();
        if (!masked || (r.inside == 0.f && r.outside == 0.f)) continue;
        const std::vector<float>& vm = rule_video_masks[ri];
        const float in_l2 = r.inside * k_log2_e;
        const float out_l2 = r.outside * k_log2_e;
        for (const std::int32_t col : rule_text_rows[ri]) {
          if (col < 0 || col >= text_rows) continue;
          const int sl = cfg.text_col_to_slot[std::size_t(col)];
          if (sl < 0) continue;
          for (int v = 0; v < video_rows; ++v) {
            const float m = std::clamp(vm[std::size_t(v)], 0.f, 1.f);
            cfg.bias_table_log2[std::size_t(v) * std::size_t(cfg.active_text_count) + std::size_t(sl)] +=
                m * in_l2 + (1.f - m) * out_l2;
          }
        }
      }
    }
    if (rec_count > 0) {
      cfg.num_records = rec_count;
      cfg.record_col_to_rec = std::move(rec_col);
    }

    if (cfg.active()) {
      const int idx = int(out.configs.size());
      out.configs.push_back(std::move(cfg));
      config_signatures.push_back(std::move(active_rules));
      out.step_to_config[std::size_t(step)] = idx;
    }
  }
  return out;
}

std::size_t vram_bytes(const Compiled& compiled) noexcept {
  if (!compiled.active()) return 0;
  std::size_t total = 0;
  int max_records = 0;
  for (const CompiledStep& cfg : compiled.configs) {
    if (!cfg.text_bias_log2.empty()) total += align256(cfg.text_bias_log2.size() * sizeof(float));
    if (!cfg.text_col_to_slot.empty()) total += align256(cfg.text_col_to_slot.size() * sizeof(std::int32_t));
    if (!cfg.bias_table_log2.empty()) total += align256(cfg.bias_table_log2.size() * sizeof(float));
    if (!cfg.record_col_to_rec.empty()) total += align256(cfg.record_col_to_rec.size() * sizeof(std::int32_t));
    max_records = std::max(max_records, cfg.num_records);
  }
  if (max_records > 0)
    total += align256(std::size_t(max_records) * std::size_t(compiled.video_rows) * sizeof(float));
  return total;
}

std::size_t estimate_vram_bytes(const Spec& spec, int text_rows, int video_rows) noexcept {
  if (!spec.active() || text_rows <= 0 || video_rows <= 0) return 0;
  std::size_t total = align256(std::size_t(text_rows) * sizeof(float)) +
                      align256(std::size_t(text_rows) * sizeof(std::int32_t));
  int masked_rules = 0, rec_rules = 0;
  for (const Rule& r : spec.rules) {
    if (r.has_mask()) ++masked_rules;
    if (r.record_only) ++rec_rules;
  }
  if (masked_rules > 0) {
    const std::size_t est_cols = std::min<std::size_t>(std::size_t(text_rows), std::size_t(masked_rules) * 16u);
    total += align256(std::size_t(video_rows) * est_cols * sizeof(float));
  }
  if (rec_rules > 0) {
    total += align256(std::size_t(text_rows) * sizeof(std::int32_t)) +
             align256(std::size_t(rec_rules) * std::size_t(video_rows) * sizeof(float));
  }
  return total;
}

}  // namespace tela::model::rb

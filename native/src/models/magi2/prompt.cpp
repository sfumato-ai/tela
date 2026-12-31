#include "models/magi2/prompt.h"

#include "core/checked.h"
#include "core/json.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

constexpr std::string_view k_rules_utf8 =
    "\xe4\xbb\xa5\xe4\xb8\x8b\xe6\x98\xaf\xe6\x9c\xac\xe6\xac\xa1\xe8\xaf\xb7\xe6\xb1\x82\xe7\x9a\x84\xe5\x8f\x82"
    "\xe8\x80\x83\xe7\xb4\xa0\xe6\x9d\x90\xe3\x80\x82"
    "ref_N "
    "\xe6\x98\xaf\xe5\x85\xa8\xe5\xb1\x80\xe6\xa7\xbd\xe4\xbd\x8d\xe7\xbc\x96\xe5\x8f\xb7\xef\xbc\x9b"
    "figure_N"
    "\xe3\x80\x81"
    "video_N"
    "\xe3\x80\x81\n"
    "audio_N "
    "\xe6\x98\xaf\xe5\x90\x84\xe6\xa8\xa1\xe6\x80\x81\xe5\x86\x85\xe7\x9a\x84\xe6\xa7\xbd\xe4\xbd\x8d\xe7\xbc\x96"
    "\xe5\x8f\xb7\xe3\x80\x82\xe5\x90\x8c\xe4\xb8\x80\xe8\xa1\x8c\xe4\xb8\xa4\xe4\xb8\xaa\xe7\xbc\x96\xe5\x8f\xb7"
    "\xe6\x8c\x87\xe5\x90\x8c\xe4\xb8\x80\xe4\xb8\xaa\xe5\x8f\x82\xe8\x80\x83\xe6\xa7\xbd\xe4\xbd\x8d\xe3\x80\x82\n"
    "\xe8\xaf\xb7\xe7\xbb\x93\xe5\x90\x88\xe5\x8f\x82\xe8\x80\x83\xe7\xb4\xa0\xe6\x9d\x90\xe7\x90\x86\xe8\xa7\xa3"
    "\xe5\x90\x8e\xe9\x9d\xa2\xe7\x9a\x84 User Prompt"
    "\xe3\x80\x82\n\n";

constexpr std::string_view k_audio_placeholder_utf8 = "[\xe9\x9f\xb3\xe9\xa2\x91\xe7\xb4\xa0\xe6\x9d\x90]";

constexpr int k_max_heading_level = 6;

bool is_word_char(unsigned char ch) noexcept {
  return std::isalnum(ch) != 0 || ch == '_' || ch >= 0x80;
}

bool is_email_guard_prev(unsigned char ch) noexcept {
  return is_word_char(ch) || ch == '.' || ch == '@';
}

bool is_blank_str(std::string_view sv) noexcept {
  for (unsigned char ch : sv) {
    if (!std::isspace(ch)) return false;
  }
  return true;
}

std::string rstrip_ascii(std::string_view sv) {
  std::size_t end = sv.size();
  while (end > 0 && (sv[end - 1] == ' ' || sv[end - 1] == '\t' || sv[end - 1] == '\r' || sv[end - 1] == '\n' ||
                     sv[end - 1] == '\v' || sv[end - 1] == '\f')) {
    --end;
  }
  return std::string(sv.substr(0, end));
}

using OrderedJson = nlohmann::ordered_json;

std::optional<OrderedJson> drop_empty(const OrderedJson& value) {
  if (value.is_null()) return std::nullopt;
  if (value.is_string()) {
    const auto& s = value.get_ref<const std::string&>();
    return is_blank_str(s) ? std::nullopt : std::optional<OrderedJson>(value);
  }
  if (value.is_object()) {
    OrderedJson kept = OrderedJson::object();
    for (const auto& [k, v] : value.items()) {
      if (auto cleaned = drop_empty(v)) kept[k] = std::move(*cleaned);
    }
    return kept.empty() ? std::nullopt : std::optional<OrderedJson>(std::move(kept));
  }
  if (value.is_array()) {
    OrderedJson kept = OrderedJson::array();
    for (const auto& item : value) {
      if (auto cleaned = drop_empty(item)) kept.push_back(std::move(*cleaned));
    }
    return kept.empty() ? std::nullopt : std::optional<OrderedJson>(std::move(kept));
  }
  return value;
}

bool is_plain(const OrderedJson& value) noexcept { return !value.is_object() && !value.is_array(); }

bool is_one_line(const OrderedJson& value) noexcept {
  if (is_plain(value)) return true;
  if (!value.is_array()) return false;
  for (const auto& elem : value) {
    if (!is_plain(elem)) return false;
  }
  return true;
}

std::string format_scalar(const OrderedJson& value) {
  if (value.is_string()) {
    const auto& s = value.get_ref<const std::string&>();
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
      if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') {
        out += "\\n";
        ++i;
      } else if (s[i] == '\n') {
        out += "\\n";
      } else if (s[i] == '\r') {
        out += "\\r";
      } else if (s[i] == '\t') {
        out += "\\t";
      } else {
        out.push_back(s[i]);
      }
    }
    return out;
  }
  return value.dump(-1, ' ', false);
}

std::string heading(int level, std::string_view title) {
  if (level <= k_max_heading_level) {
    std::string out(static_cast<std::size_t>(level), '#');
    out.push_back(' ');
    out.append(title);
    return out;
  }
  std::string out;
  out.reserve(title.size() + 2);
  out.push_back('*');
  out.append(title);
  out.push_back('*');
  return out;
}

void render_fields(const OrderedJson& obj, int level, std::vector<std::string>& lines);

void render_node(std::optional<std::string_view> key, const OrderedJson& value, int level,
                 std::vector<std::string>& lines) {
  if (is_plain(value)) {
    const std::string txt = format_scalar(value);
    lines.push_back(key.has_value() ? (std::string(*key) + ":" + txt) : txt);
    return;
  }
  if (value.is_array()) {
    if (key.has_value()) {
      if (is_one_line(value)) {
        std::string line = std::string(*key) + ":";
        for (std::size_t i = 0; i < value.size(); ++i) {
          if (i > 0) line += " | ";
          line += format_scalar(value[i]);
        }
        lines.push_back(std::move(line));
        return;
      }
      lines.push_back(heading(level, *key));
      lines.emplace_back();
    }
    for (std::size_t i = 0; i < value.size(); ++i) {
      const std::string title = (key.has_value() ? std::string(*key) : std::string("item")) + std::to_string(i + 1);
      const OrderedJson& item = value[i];
      if (is_plain(item)) {
        lines.push_back(title + ":" + format_scalar(item));
      } else if (item.is_array()) {
        lines.push_back(heading(level + 1, title));
        lines.emplace_back();
        render_node(std::nullopt, item, level + 2, lines);
      } else {
        lines.push_back(heading(level + 1, title));
        lines.emplace_back();
        render_fields(item, level + 2, lines);
        lines.emplace_back();
      }
    }
    return;
  }
  if (key.has_value()) {
    lines.push_back(heading(level, *key));
    lines.emplace_back();
  }
  render_fields(value, level + (key.has_value() ? 1 : 0), lines);
}

void render_fields(const OrderedJson& obj, int level, std::vector<std::string>& lines) {
  std::vector<std::pair<std::string_view, const OrderedJson*>> pairs;
  pairs.reserve(obj.size());
  for (const auto& [k, v] : obj.items()) {
    pairs.emplace_back(k, &v);
  }
  std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
    return is_one_line(*a.second) && !is_one_line(*b.second);
  });
  for (std::size_t idx = 0; idx < pairs.size(); ++idx) {
    const auto [key, child] = pairs[idx];
    if (idx > 0 && !is_plain(*child) && !lines.empty() && !lines.back().empty()) {
      lines.emplace_back();
    }
    render_node(key, *child, level, lines);
  }
}

std::int32_t require_special(const seppia::text::Tokenizer& tok, std::string_view token) {
  if (const auto id = tok.token_id(token)) return *id;
  throw std::runtime_error("magi2 prompt: tokenizer missing required special token " + std::string(token));
}

}  // namespace

std::string_view rules_header() noexcept { return k_rules_utf8; }

std::string_view audio_placeholder() noexcept { return k_audio_placeholder_utf8; }

std::string normalize_prompt_aliases(std::string_view prompt) {
  struct AliasRule {
    std::string_view tag;
    std::string_view repl;
  };
  static constexpr std::array<AliasRule, 5> k_rules = {{
      {"image", "figure_"},
      {"figure", "figure_"},
      {"video", "video_"},
      {"audio", "audio_"},
      {"ref", "ref_"},
  }};

  std::string out;
  out.reserve(prompt.size());
  std::size_t i = 0;
  while (i < prompt.size()) {
    if (prompt[i] == '@' && (i == 0 || !is_email_guard_prev(static_cast<unsigned char>(prompt[i - 1])))) {
      bool replaced = false;
      for (const AliasRule& r : k_rules) {
        const std::size_t tag_start = i + 1;
        if (tag_start + r.tag.size() >= prompt.size()) continue;
        bool tag_eq = true;
        for (std::size_t k = 0; k < r.tag.size(); ++k) {
          if (std::tolower(static_cast<unsigned char>(prompt[tag_start + k])) !=
              static_cast<unsigned char>(r.tag[k])) {
            tag_eq = false;
            break;
          }
        }
        if (!tag_eq) continue;
        const std::size_t dig_start = tag_start + r.tag.size();
        std::size_t dig_end = dig_start;
        while (dig_end < prompt.size() && std::isdigit(static_cast<unsigned char>(prompt[dig_end])) != 0) {
          ++dig_end;
        }
        if (dig_end == dig_start) continue;
        if (dig_end < prompt.size() && is_word_char(static_cast<unsigned char>(prompt[dig_end]))) continue;
        out.append(r.repl);
        out.append(prompt.substr(dig_start, dig_end - dig_start));
        i = dig_end;
        replaced = true;
        break;
      }
      if (replaced) continue;
    }
    out.push_back(prompt[i++]);
  }
  return out;
}

std::string render_markdown(std::string_view json_text) {
  const std::string_view trimmed = parse::trim(json_text);
  const OrderedJson parsed = parse::ordered_json_checked(trimmed);
  const auto cleaned = drop_empty(parsed);
  if (!cleaned.has_value()) return {};

  std::vector<std::string> lines;
  if (cleaned->is_object()) {
    std::size_t idx = 0;
    for (const auto& [k, v] : cleaned->items()) {
      if (idx++ > 0) lines.emplace_back();
      render_node(k, v, 1, lines);
    }
  } else {
    render_node(std::nullopt, *cleaned, 1, lines);
  }

  std::vector<std::string> compact;
  compact.reserve(lines.size());
  int blanks = 0;
  for (const std::string& line : lines) {
    blanks = line.empty() ? (blanks + 1) : 0;
    if (blanks <= 1) compact.push_back(rstrip_ascii(line));
  }
  while (!compact.empty() && compact.back().empty()) compact.pop_back();
  if (compact.empty()) return {};

  std::string out;
  for (const std::string& line : compact) {
    out += line;
    out.push_back('\n');
  }
  return out;
}

std::string format_text(std::string_view raw_prompt) {
  const std::string normalized = normalize_prompt_aliases(raw_prompt);
  const std::string_view trimmed = parse::trim(normalized);
  if (!trimmed.empty() && trimmed.front() == '{') {
    return render_markdown(trimmed);
  }
  return normalized;
}

std::string format_ref_prefix(std::span<const RefKind> refs) {
  std::string out(rules_header());
  int img_n = 0;
  int vid_n = 0;
  int aud_n = 0;
  for (std::size_t i = 0; i < refs.size(); ++i) {
    out += "ref_";
    out += std::to_string(i + 1);
    out += " / ";
    switch (refs[i]) {
      case RefKind::image:
        out += "figure_";
        out += std::to_string(++img_n);
        out += ": \n";
        break;
      case RefKind::video:
        out += "video_";
        out += std::to_string(++vid_n);
        out += ": \n";
        break;
      case RefKind::audio:
        out += "audio_";
        out += std::to_string(++aud_n);
        out += ": ";
        out += audio_placeholder();
        out += "\n";
        break;
    }
  }
  return out;
}

namespace {

TokenizedPrompt tokenize_prompt_impl(const seppia::text::Tokenizer& tokenizer, std::string_view prompt,
                                     std::span<const RefSlot> refs, int spatial_merge, bool emit_vision_tokens) {
  if (emit_vision_tokens && spatial_merge <= 0) {
    throw std::invalid_argument("magi2 prompt: spatial_merge must be positive");
  }
  const std::int32_t im_start = require_special(tokenizer, "<|im_start|>");
  const std::int32_t im_end = require_special(tokenizer, "<|im_end|>");
  const std::vector<std::int32_t> delim_ids = tokenizer.encode("\n", false);
  const std::vector<std::int32_t> prompt_ids = tokenizer.encode(prompt, false);
  if (prompt_ids.size() > k_max_prompt_tokens) {
    throw std::invalid_argument("magi2 prompt: at most " + std::to_string(k_max_prompt_tokens) +
                                " prompt tokens supported, got " + std::to_string(prompt_ids.size()));
  }

  bool has_image = false;
  bool has_video = false;
  if (emit_vision_tokens) {
    for (const RefSlot& slot : refs) {
      if (slot.kind == RefKind::image) has_image = true;
      else if (slot.kind == RefKind::video) has_video = true;
    }
  }
  const bool has_visual = has_image || has_video;
  const std::int32_t vision_start = has_visual ? require_special(tokenizer, "<|vision_start|>") : 0;
  const std::int32_t vision_end = has_visual ? require_special(tokenizer, "<|vision_end|>") : 0;
  const std::int32_t image_pad = has_image ? require_special(tokenizer, "<|image_pad|>") : 0;
  const std::int32_t video_pad = has_video ? require_special(tokenizer, "<|video_pad|>") : 0;

  TokenizedPrompt out;
  out.ids.push_back(im_start);

  std::string pending = "user\n";
  pending.append(rules_header());
  auto flush_pending = [&] {
    if (pending.empty()) return;
    const std::vector<std::int32_t> chunk = tokenizer.encode(pending, true);
    out.ids.insert(out.ids.end(), chunk.begin(), chunk.end());
    pending.clear();
  };

  auto checked_vision_budget = [&](std::size_t add_tokens) {
    if (add_tokens > k_max_prompt_tokens || out.ids.size() > k_max_prompt_tokens - add_tokens) {
      throw std::invalid_argument("magi2 prompt: vision token expansion exceeds " +
                                  std::to_string(k_max_prompt_tokens) + " token limit");
    }
  };
  auto checked_grid_tokens = [&](int mh, int mw) -> std::size_t {
    const std::size_t uh = static_cast<std::size_t>(mh);
    const std::size_t uw = static_cast<std::size_t>(mw);
    if (uh > k_max_prompt_tokens || uw > k_max_prompt_tokens / uh) {
      throw std::invalid_argument("magi2 prompt: vision grid exceeds " + std::to_string(k_max_prompt_tokens) +
                                  " token limit");
    }
    return checked::mul(uh, uw);
  };

  int img_n = 0;
  int vid_n = 0;
  int aud_n = 0;
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const RefSlot& slot = refs[i];
    pending += "ref_";
    pending += std::to_string(i + 1);
    pending += " / ";
    switch (slot.kind) {
      case RefKind::image: {
        const int img_idx = img_n++;
        pending += "figure_";
        pending += std::to_string(img_n);
        if (!emit_vision_tokens) {
          pending += ": \n";
          break;
        }
        if (slot.grid_h <= 0 || slot.grid_w <= 0 || (slot.grid_h % spatial_merge) != 0 ||
            (slot.grid_w % spatial_merge) != 0) {
          throw std::invalid_argument("magi2 prompt: image RefSlot grid_h/grid_w must be positive multiples of merge");
        }
        const int mh = slot.grid_h / spatial_merge;
        const int mw = slot.grid_w / spatial_merge;
        const std::size_t img_tokens = checked_grid_tokens(mh, mw);
        pending += ": ";
        flush_pending();
        checked_vision_budget(img_tokens);
        out.ids.push_back(vision_start);
        out.vision_spans.push_back(
            VisionSpan{static_cast<int>(out.ids.size()), slot.grid_h, slot.grid_w, img_idx, RefKind::image, 0});
        out.ids.insert(out.ids.end(), img_tokens, image_pad);
        out.ids.push_back(vision_end);
        pending.push_back('\n');
        break;
      }
      case RefKind::video: {
        const int vid_idx = vid_n++;
        pending += "video_";
        pending += std::to_string(vid_n);
        if (!emit_vision_tokens) {
          pending += ": \n";
          break;
        }
        if (slot.grid_h <= 0 || slot.grid_w <= 0 || (slot.grid_h % spatial_merge) != 0 ||
            (slot.grid_w % spatial_merge) != 0 || slot.video_timestamps.empty()) {
          throw std::invalid_argument(
              "magi2 prompt: video RefSlot requires positive grid_h/grid_w multiples of merge and timestamps");
        }
        pending += ": ";
        const int mh = slot.grid_h / spatial_merge;
        const int mw = slot.grid_w / spatial_merge;
        const std::size_t frame_tokens = checked_grid_tokens(mh, mw);
        if (slot.video_timestamps.size() > k_max_prompt_tokens / frame_tokens) {
          throw std::invalid_argument("magi2 prompt: video vision tokens exceed " +
                                      std::to_string(k_max_prompt_tokens) + " token limit");
        }
        checked_vision_budget(checked::mul(frame_tokens, slot.video_timestamps.size()));
        for (std::size_t p = 0; p < slot.video_timestamps.size(); ++p) {
          const float ts = slot.video_timestamps[p];
          if (!std::isfinite(ts) || ts < 0.0f) {
            throw std::invalid_argument("magi2 prompt: video timestamp must be finite and >= 0");
          }
          pending += std::format("<{:.1f} seconds>", static_cast<double>(ts));
          flush_pending();
          checked_vision_budget(frame_tokens);
          out.ids.push_back(vision_start);
          out.vision_spans.push_back(VisionSpan{static_cast<int>(out.ids.size()), slot.grid_h, slot.grid_w, vid_idx,
                                                RefKind::video, static_cast<int>(p)});
          out.ids.insert(out.ids.end(), frame_tokens, video_pad);
          out.ids.push_back(vision_end);
        }
        pending.push_back('\n');
        break;
      }
      case RefKind::audio:
        pending += "audio_";
        pending += std::to_string(++aud_n);
        pending += ": ";
        pending += audio_placeholder();
        pending += "\n";
        break;
    }
  }

  pending += "User Prompt:";
  flush_pending();
  out.ids.insert(out.ids.end(), delim_ids.begin(), delim_ids.end());
  out.prompt_start = out.ids.size();
  out.prompt_token_count = prompt_ids.size();
  out.ids.insert(out.ids.end(), prompt_ids.begin(), prompt_ids.end());
  out.ids.push_back(im_end);
  out.ids.insert(out.ids.end(), delim_ids.begin(), delim_ids.end());

  if (!emit_vision_tokens) return out;

  const std::size_t total = out.ids.size();
  out.pos_t.resize(total);
  out.pos_h.resize(total);
  out.pos_w.resize(total);
  std::size_t cursor = 0;
  std::int32_t cur_pos = 0;
  for (const VisionSpan& sp : out.vision_spans) {
    const std::size_t start = static_cast<std::size_t>(sp.token_offset);
    while (cursor < start) {
      out.pos_t[cursor] = cur_pos;
      out.pos_h[cursor] = cur_pos;
      out.pos_w[cursor] = cur_pos;
      ++cur_pos;
      ++cursor;
    }
    const int mh = sp.grid_h / spatial_merge;
    const int mw = sp.grid_w / spatial_merge;
    const std::int32_t p0 = cur_pos;
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        out.pos_t[cursor] = p0;
        out.pos_h[cursor] = p0 + r;
        out.pos_w[cursor] = p0 + c;
        ++cursor;
      }
    }
    cur_pos = p0 + std::max({1, mh, mw});
  }
  while (cursor < total) {
    out.pos_t[cursor] = cur_pos;
    out.pos_h[cursor] = cur_pos;
    out.pos_w[cursor] = cur_pos;
    ++cur_pos;
    ++cursor;
  }
  return out;
}

}  // namespace

TokenizedPrompt tokenize_prompt(const seppia::text::Tokenizer& tokenizer, std::string_view prompt,
                                std::span<const RefKind> refs) {
  std::vector<RefSlot> slots;
  slots.reserve(refs.size());
  for (RefKind k : refs) slots.push_back(RefSlot{k, 0, 0, {}});
  return tokenize_prompt_impl(tokenizer, prompt, slots, 1, false);
}

TokenizedPrompt tokenize_multimodal_prompt(const seppia::text::Tokenizer& tokenizer, std::string_view prompt,
                                           std::span<const RefSlot> refs, int spatial_merge) {
  return tokenize_prompt_impl(tokenizer, prompt, refs, spatial_merge, true);
}

window::PromptBeats split_json_timeline(std::string_view json_prompt, const window::Plan& p, const window::Quantum& q,
                                        double fps, bool is_rope_global) {
  if (!std::isfinite(fps) || fps <= 0.0) {
    throw parse::ValidationError("magi2 prompt: fps must be finite and > 0", "fps");
  }
  q.validate();
  if (!p.is_windowed() || json_prompt.empty()) return {};

  const std::string_view trimmed = parse::trim(json_prompt);
  const bool allow_single_pipe = !trimmed.starts_with('{');
  const window::PromptBeats explicit_beats = window::split_prompt(json_prompt, p, allow_single_pipe);
  if (explicit_beats.split_active && !explicit_beats.texts.empty()) return explicit_beats;

  if (!trimmed.starts_with('{')) return {};

  nlohmann::ordered_json doc;
  try {
    doc = parse::ordered_json_checked(trimmed, std::size_t(4) << 20);
  } catch (...) {
    return {};
  }
  if (!doc.is_object()) return {};

  const auto dl_it = doc.find("dynamic_layer");
  if (dl_it == doc.end() || !dl_it->is_object()) return {};
  const auto segs_it = dl_it->find("timeline_segments");
  if (segs_it == dl_it->end() || !segs_it->is_array() || segs_it->size() < 2u) return {};

  struct ParsedSeg {
    double start = 0.0;
    double end = 0.0;
    const char* start_key = "start";
    const char* end_key = "end";
  };
  std::vector<ParsedSeg> parsed;
  parsed.reserve(segs_it->size());
  for (const auto& seg : *segs_it) {
    if (!seg.is_object()) return {};
    const char* sk = "start";
    const char* ek = "end";
    auto s_it = seg.find(sk);
    auto e_it = seg.find(ek);
    if (s_it == seg.end() || e_it == seg.end()) {
      sk = "start_time";
      ek = "end_time";
      s_it = seg.find(sk);
      e_it = seg.find(ek);
    }
    if (s_it == seg.end() || e_it == seg.end() || !s_it->is_number() || !e_it->is_number()) return {};
    const double s_val = s_it->get<double>();
    const double e_val = e_it->get<double>();
    if (!std::isfinite(s_val) || !std::isfinite(e_val) || s_val < 0.0 || !(e_val > s_val)) return {};
    parsed.push_back(ParsedSeg{s_val, e_val, sk, ek});
  }

  window::PromptBeats out{};
  out.beat_count = static_cast<int>(parsed.size());
  out.split_active = true;
  out.texts.resize(p.windows.size());

  for (std::size_t wi = 0; wi < p.windows.size(); ++wi) {
    const window::Span& win = p.windows[wi];
    const double t_begin_s =
        static_cast<double>((static_cast<std::int64_t>(win.video_begin) / q.stride_tokens) * q.stride_frames) / fps;
    const double t_dur_s =
        static_cast<double>(static_cast<std::int64_t>(q.pixel_frames(win.video_len)) + q.tail_frames) / fps;
    const double t_end_s = t_begin_s + t_dur_s;

    std::vector<std::size_t> picked;
    for (std::size_t i = 0; i < parsed.size(); ++i) {
      if (parsed[i].start < t_end_s && parsed[i].end > t_begin_s) picked.push_back(i);
    }
    const bool used_fallback = picked.empty();
    if (used_fallback) {
      std::size_t best_i = 0;
      double best_dist = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < parsed.size(); ++i) {
        const double d = std::max(0.0, std::max(t_begin_s - parsed[i].end, parsed[i].start - t_end_s));
        if (d < best_dist) {
          best_dist = d;
          best_i = i;
        }
      }
      picked.push_back(best_i);
    }

    nlohmann::ordered_json win_doc = doc;
    nlohmann::ordered_json win_segs = nlohmann::ordered_json::array();
    for (const std::size_t idx : picked) {
      nlohmann::ordered_json seg_copy = (*segs_it)[idx];
      if (!is_rope_global) {
        double rebased_s = 0.0;
        double rebased_e = 0.0;
        if (used_fallback) {
          rebased_s = 0.0;
          rebased_e = std::min(t_dur_s, parsed[idx].end - parsed[idx].start);
        } else {
          rebased_s = std::max(0.0, parsed[idx].start - t_begin_s);
          rebased_e = std::min(t_dur_s, parsed[idx].end - t_begin_s);
        }
        seg_copy[parsed[idx].start_key] = rebased_s;
        seg_copy[parsed[idx].end_key] = rebased_e;
      }
      win_segs.push_back(std::move(seg_copy));
    }
    win_doc["dynamic_layer"]["timeline_segments"] = std::move(win_segs);
    out.texts[wi] = win_doc.dump();
  }
  return out;
}

}  // namespace tela::models::magi2

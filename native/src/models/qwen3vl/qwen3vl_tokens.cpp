#include "models/qwen3vl/qwen3vl_tokens.h"

#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::text_encoder {

std::span<const std::pair<std::string_view, std::int32_t>> h3_added_tokens() {
  static constexpr std::array<std::pair<std::string_view, std::int32_t>, 7> k_tokens = {{
      {"<d>", 151669},
      {"</d>", 151670},
      {"<|cutoff|>", 151671},
      {"<|lyrics_start|>", 151672},
      {"<|lyrics_end|>", 151673},
      {"<|caption_start|>", 151674},
      {"<|caption_end|>", 151675},
  }};
  return k_tokens;
}

namespace {

std::pair<int, int> smart_resize(int height, int width) {
  if (height <= 0 || width <= 0) throw std::runtime_error("tokens: picture dimensions must be positive");
  constexpr int k_factor = patch * merge;
  constexpr double k_min_pixels = 3136.0;
  constexpr double k_max_pixels = 12845056.0;
  int h_bar = int(std::nearbyint(double(height) / k_factor)) * k_factor;
  int w_bar = int(std::nearbyint(double(width) / k_factor)) * k_factor;
  if (double(h_bar) * w_bar > k_max_pixels) {
    const double beta = std::sqrt((double(height) * width) / k_max_pixels);
    h_bar = std::max(k_factor, int(std::floor(height / beta / k_factor)) * k_factor);
    w_bar = std::max(k_factor, int(std::floor(width / beta / k_factor)) * k_factor);
  } else if (double(h_bar) * w_bar < k_min_pixels) {
    const double beta = std::sqrt(k_min_pixels / (double(height) * width));
    h_bar = int(std::ceil(height * beta / k_factor)) * k_factor;
    w_bar = int(std::ceil(width * beta / k_factor)) * k_factor;
  }
  return {h_bar, w_bar};
}

std::string unescape_parens(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      out.push_back(text[++i]);
    } else {
      out.push_back(text[i]);
    }
  }
  return out;
}

void append_text(Tokens& out, const Tokenizer& tokenizer, std::string_view text) {
  if (text.empty()) return;
  const std::vector<std::int32_t> ids = tokenizer.encode(text);
  out.ids.insert(out.ids.end(), ids.begin(), ids.end());
  out.tags.insert(out.tags.end(), ids.size(), 1);
}

void append_vision(Tokens& out, const Picture& pic, std::vector<std::pair<int, int>>& spans) {
  const auto [hb, wb] = smart_resize(pic.h, pic.w);
  const Grid grid{hb / patch, wb / patch};
  const int mh = grid.h / merge, mw = grid.w / merge;
  const int count = mh * mw;

  out.ids.push_back(vision_start);
  out.tags.push_back(0);
  const int start = int(out.ids.size());
  out.ids.resize(std::size_t(start) + count, 0);
  out.tags.resize(std::size_t(start) + count, 0);
  for (int k = 0; k < count; ++k) out.vision.push_back(start + k);
  out.grids.push_back(grid);
  spans.emplace_back(start, count);
  out.ids.push_back(vision_end);
  out.tags.push_back(0);
}

void fill_positions(Tokens& out, const std::vector<std::pair<int, int>>& spans, int prefix_rows, float prefix_position) {
  const int rows = int(out.ids.size());
  out.positions.resize(std::size_t(3) * rows);
  auto at = [&](int axis, int r) -> float& { return out.positions[std::size_t(axis) * rows + r]; };

  if (spans.empty()) {
    for (int r = 0; r < rows; ++r) {
      const float p = prefix_position + float(r);
      at(0, r) = at(1, r) = at(2, r) = p;
    }
    out.next = prefix_position + float(rows);
    return;
  }

  for (int r = 0; r < spans[0].first; ++r) {
    const float p = prefix_position + float(r);
    at(0, r) = at(1, r) = at(2, r) = p;
  }

  float offset = prefix_position - float(prefix_rows);
  for (std::size_t s = 0; s < spans.size(); ++s) {
    const int start_local = spans[s].first;
    const int count = spans[s].second;
    const int end_local = start_local + count;
    const Grid g = out.grids[s];
    const int mh = g.h / merge, mw = g.w / merge;
    const int len_max = std::max({1, g.h, g.w}) / 2;
    const int start_global = prefix_rows + start_local;
    const float p0 = float(start_global) + offset;

    for (int k = 0; k < count; ++k) at(0, start_local + k) = p0;
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        const int idx = start_local + r * mw + c;
        at(1, idx) = p0 + float(r);
        at(2, idx) = p0 + float(c);
      }
    }

    const float start_next = float(len_max + start_global) + offset;
    const int next_end = (s + 1 < spans.size()) ? spans[s + 1].first : rows;
    for (int r = end_local; r < next_end; ++r) {
      const float p = start_next + float(r - end_local);
      at(0, r) = at(1, r) = at(2, r) = p;
    }
    if (s + 1 == spans.size()) out.next = start_next + float(rows - end_local);
    offset += float(len_max - count);
  }
}

}

Tokens present(const Tokenizer& tokenizer, std::span<const Picture> sheets, std::string_view picture_label) {
  Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    std::string label(picture_label);
    if (const std::size_t at = label.find("%d"); at != std::string::npos)
      label.replace(at, 2, std::to_string(i + 1));
    append_text(out, tokenizer, label);
    append_vision(out, sheets[i], spans);
  }
  fill_positions(out, spans, 0, 0.f);
  return out;
}

Tokens present(const Tokenizer& tokenizer, const Picture& sheet, std::string_view picture_label) {
  return present(tokenizer, std::span(&sheet, 1), picture_label);
}

Tokens present(const Tokenizer& tokenizer, const Clip& clip, int prefix_rows, float prefix_position) {
  Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (const std::string& segment : clip.prefix_segments) append_text(out, tokenizer, segment);
  int audio_idx = 0;
  for (std::size_t v = 0; v < clip.videos.size(); ++v) {
    const Video& video = clip.videos[v];
    if (video.has_soundtrack) append_text(out, tokenizer, std::format("<Audio {}>: ", ++audio_idx));
    if (!video.frames.empty()) {
      append_text(out, tokenizer, std::format("<Video {}>: ", v + 1));
      const int n = int(video.frames.size());
      const int padded = (n % 2 == 1) ? n + 1 : n;
      for (int i = 0; i < padded; i += 2) {
        const double t0 = double(std::min(i, n - 1)) / 2.0;
        const double t1 = double(std::min(i + 1, n - 1)) / 2.0;
        append_text(out, tokenizer, std::format("<{:.1f} seconds>", (t0 + t1) / 2.0));
        append_vision(out, video.frames[std::min(i, n - 1)], spans);
      }
    }
  }
  for (int a = 0; a < clip.standalone_audio_count; ++a)
    append_text(out, tokenizer, std::format("<Audio {}>: ", ++audio_idx));

  append_text(out, tokenizer, unescape_parens(clip.prompt));
  fill_positions(out, spans, prefix_rows, prefix_position);
  return out;
}

std::vector<float2> rope(const Tokens& tokens) {
  const int rows = int(tokens.ids.size());
  constexpr int k_pairs = head_dim / 2;
  std::array<float, k_pairs> inv_freq{};
  for (int j = 0; j < k_pairs; ++j) inv_freq[j] = 1.0f / std::pow(k_rope_theta, float(2 * j) / float(head_dim));

  std::vector<float2> out(std::size_t(rows) * k_pairs);
  for (int r = 0; r < rows; ++r) {
    const float t_pos = tokens.positions[r];
    const float h_pos = tokens.positions[std::size_t(rows) + r];
    const float w_pos = tokens.positions[std::size_t(2) * rows + r];
    for (int j = 0; j < k_pairs; ++j) {
      const float pos = (j < k_mrope_hw_pairs && j % 3 == 1) ? h_pos : (j < k_mrope_hw_pairs && j % 3 == 2) ? w_pos : t_pos;
      const double angle = double(inv_freq[j] * pos);
      out[std::size_t(r) * k_pairs + j] = float2{float(std::cos(angle)), float(std::sin(angle))};
    }
  }
  return out;
}

}

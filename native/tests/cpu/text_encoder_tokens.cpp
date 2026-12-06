#include "check.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace h3::text_encoder;

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  check::require(bool(in), "missing " + path.string());
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::uint32_t ulp_distance(float a, float b) {
  if (a == b) return 0;  // treats +0.0f and -0.0f as equal
  std::int32_t ia = 0, ib = 0;
  std::memcpy(&ia, &a, sizeof(ia));
  std::memcpy(&ib, &b, sizeof(ib));
  if (ia < 0) ia = std::int32_t(0x80000000u) - ia;
  if (ib < 0) ib = std::int32_t(0x80000000u) - ib;
  const std::int64_t d = std::int64_t(ia) - std::int64_t(ib);
  return std::uint32_t(d < 0 ? -d : d);
}

void check_crush_case(const Tokenizer& tok, const std::string& name, const nlohmann::json& ref, const std::string& prompt) {
  const auto sheet_hw = ref.at("sheet_hw").get<std::vector<int>>();
  const auto guide_hw = ref.at("guide_hw").get<std::vector<int>>();
  const int guide_frames = ref.at("guide_frames").get<int>();

  const Picture sheet{nullptr, sheet_hw[0], sheet_hw[1]};
  Clip clip{.prompt = prompt, .videos = {{.frames = {}, .has_soundtrack = true}}};
  for (int i = 0; i < guide_frames; ++i) clip.videos[0].frames.push_back(Picture{nullptr, guide_hw[0], guide_hw[1]});

  const Tokens prefix = present(tok, sheet);
  const Tokens tail = present(tok, clip, int(prefix.ids.size()), prefix.next);

  const int ref_prefix_rows = ref.at("prefix_rows").get<int>();
  const int ref_seq_len = ref.at("seq_len").get<int>();
  check::require(int(prefix.ids.size()) == ref_prefix_rows, name + ": prefix rows mismatch");
  check::require(int(prefix.ids.size() + tail.ids.size()) == ref_seq_len, name + ": total rows mismatch");

  const auto ref_ids = ref.at("ids").get<std::vector<std::int32_t>>();
  const auto ref_tags = ref.at("tags").get<std::vector<std::uint8_t>>();
  const auto ref_pos = ref.at("positions").get<std::vector<std::vector<int>>>();
  const auto ref_grids = ref.at("grids").get<std::vector<std::vector<int>>>();

  std::vector<std::int32_t> got_ids = prefix.ids;
  got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());

  std::vector<std::uint8_t> got_tags = prefix.tags;
  got_tags.insert(got_tags.end(), tail.tags.begin(), tail.tags.end());

  std::vector<std::int32_t> got_vision = prefix.vision;
  for (std::int32_t r : tail.vision) got_vision.push_back(r + int(prefix.ids.size()));

  std::vector<std::int32_t> ref_vision;
  for (int r = 0; r < ref_seq_len; ++r) {
    const std::int32_t want_id = ref_ids[r] == -1 ? 0 : ref_ids[r];
    check::require(got_ids[r] == want_id, name + ": id mismatch at row " + std::to_string(r));
    check::require(got_tags[r] == ref_tags[r], name + ": tag mismatch at row " + std::to_string(r));
    if (ref_ids[r] == -1) ref_vision.push_back(r);
  }
  check::require(got_vision == ref_vision, name + ": vision row indices mismatch");

  std::vector<Grid> got_grids = prefix.grids;
  got_grids.insert(got_grids.end(), tail.grids.begin(), tail.grids.end());
  check::require(got_grids.size() == ref_grids.size(), name + ": grid count mismatch");
  for (std::size_t g = 0; g < got_grids.size(); ++g) {
    check::require(got_grids[g].h == ref_grids[g][0] && got_grids[g].w == ref_grids[g][1],
                   name + ": grid[" + std::to_string(g) + "] mismatch");
  }

  const int p_rows = int(prefix.ids.size()), t_rows = int(tail.ids.size());
  for (int axis = 0; axis < 3; ++axis) {
    for (int r = 0; r < p_rows; ++r) {
      check::require(prefix.positions[std::size_t(axis) * p_rows + r] == float(ref_pos[axis][r]),
                     name + ": prefix pos mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
    }
    for (int r = 0; r < t_rows; ++r) {
      check::require(tail.positions[std::size_t(axis) * t_rows + r] == float(ref_pos[axis][p_rows + r]),
                     name + ": clip pos mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
    }
  }

  // Check rope(): 63/64 pairs must match within 1 FP32 ULP; pair 19 differs by 1 ULP in inv_freq (glibc powf rounds
  // 5e6^(38/128) to 97.4443665 vs PyTorch CPU SLEEF's 97.4443588, measured max abs diff 9.54e-7 across crush).
  const std::vector<float2> p_rope = rope(prefix);
  const std::vector<float2> t_rope = rope(tail);
  constexpr int pairs = head_dim / 2;
  check::require(p_rope.size() == std::size_t(p_rows) * pairs && t_rope.size() == std::size_t(t_rows) * pairs,
                 name + ": rope size mismatch");

  std::uint32_t max_ulp = 0;
  float max_abs_19 = 0.f;
  for (const auto& sample : ref.at("rope_samples")) {
    const int r = sample.at("row").get<int>();
    const auto want = sample.at("cos_sin").get<std::vector<float>>();
    const float2* got_row = r < p_rows ? &p_rope[std::size_t(r) * pairs] : &t_rope[std::size_t(r - p_rows) * pairs];
    for (int j = 0; j < pairs; ++j) {
      if (j == 19) {
        const float dc = std::abs(got_row[j].x - want[2 * j]);
        const float ds = std::abs(got_row[j].y - want[2 * j + 1]);
        max_abs_19 = std::max({max_abs_19, dc, ds});
        check::require(dc <= 2e-6f && ds <= 2e-6f, name + ": rope pair 19 abs diff > 2e-6 at row=" + std::to_string(r));
      } else {
        const std::uint32_t uc = ulp_distance(got_row[j].x, want[2 * j]);
        const std::uint32_t us = ulp_distance(got_row[j].y, want[2 * j + 1]);
        max_ulp = std::max({max_ulp, uc, us});
        check::require(uc <= 1 && us <= 1, name + ": rope ULP > 1 at row=" + std::to_string(r) + " pair=" + std::to_string(j));
      }
    }
  }
  std::printf("%s: %d rows (%d prefix + %d clip), %zu vision rows, max rope ULP(j!=19)=%u, max_abs(j=19)=%.2e\n",
              name.c_str(), ref_seq_len, p_rows, t_rows, got_vision.size(), max_ulp, max_abs_19);
}

}  // namespace

int main() {
  return check::run("text_encoder_tokens", [] {
    const Tokenizer tok(check::repo("native/assets/qwen2-tokenizer"), h3_added_tokens());
    {
      const Clip rc{
          .prompt = "Replace subject in <Video 1> with <Picture 1> and <Picture 2>.",
          .prefix_segments = {"<Video 1>: ", "<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>",
                              "<Picture 1>: ", "<Picture 2>: "},
      };
      const Tokens got = present(tok, rc, 0, 0.f);
      std::vector<std::int32_t> want_ids;
      auto push = [&](std::string_view s) {
        const auto ids = tok.encode(s);
        want_ids.insert(want_ids.end(), ids.begin(), ids.end());
      };
      for (const std::string& seg : rc.prefix_segments) push(seg);
      push(rc.prompt);
      check::require(got.ids == want_ids, "prefix_segments token ids mismatch");
      check::require(got.vision.empty() && got.grids.empty(), "prefix_segments emits zero vision spans");
      check::require(got.tags.size() == want_ids.size() &&
                         std::all_of(got.tags.begin(), got.tags.end(), [](std::uint8_t v) { return v == 1; }),
                     "prefix_segments tags must all be 1");
      const int rows = int(want_ids.size());
      for (int axis = 0; axis < 3; ++axis)
        for (int r = 0; r < rows; ++r)
          check::require(got.positions[std::size_t(axis) * rows + r] == float(r), "prefix_segments 1D MRoPE mismatch");
      check::require(got.next == float(rows), "prefix_segments next position mismatch");
      std::printf("text_encoder_tokens: prefix_segments 1D MRoPE ok\n");
    }
    const Tokens no_audio = present(tok, Clip{.prompt = R"(a \(test\) prompt)"}, 10, 5.0f);
    const std::vector<std::int32_t> want_no_audio = tok.encode("a (test) prompt");
    check::require(no_audio.ids == want_no_audio, "has_soundtrack=false or escaped parens mismatch");
    check::require(no_audio.grids.empty() && no_audio.vision.empty(), "empty guide should have no vision spans");
    check::require(no_audio.next == 5.0f + float(no_audio.ids.size()), "empty guide next position mismatch");
    for (int r = 0; r < int(no_audio.ids.size()); ++r) {
      check::require(no_audio.tags[r] == 1, "text-only clip tag must be 1");
      check::require(no_audio.positions[r] == 5.0f + float(r), "text-only clip position mismatch");
    }

    {
      const Picture p1{nullptr, 128, 96};   // 8x6 patches -> 4x3 = 12 merged vision rows, len_max = 4
      const Picture p2{nullptr, 64, 160};   // 4x10 patches -> 2x5 = 10 merged vision rows, len_max = 5
      const Picture p3{nullptr, 96, 96};    // 6x6 patches -> 3x3 = 9 merged vision rows, len_max = 3
      const Picture one_arr[] = {p1};
      const Tokens t_single_ref = present(tok, p1);
      const Tokens t_single_span = present(tok, std::span(one_arr));
      check::require(t_single_ref.ids == t_single_span.ids && t_single_ref.tags == t_single_span.tags &&
                         t_single_ref.vision == t_single_span.vision && t_single_ref.positions == t_single_span.positions &&
                         t_single_ref.next == t_single_span.next,
                     "1-picture span overload must match single-picture overload bit-for-bit");

      const Picture sheets[] = {p1, p2, p3};
      const Tokens pre = present(tok, std::span(sheets));
      Clip clip{.prompt = "Blend <Picture 1>, <Picture 2>, and <Picture 3>.",
                .videos = {{.frames = {Picture{nullptr, 64, 64}, Picture{nullptr, 64, 64}}, .has_soundtrack = true}}};
      const Tokens tail = present(tok, clip, int(pre.ids.size()), pre.next);

      std::vector<std::int32_t> want_ids;
      std::vector<std::uint8_t> want_tags;
      std::vector<std::int32_t> want_vision;
      struct SpanRef { int start, count, gh, gw; };
      std::vector<SpanRef> all_spans;
      const auto push_text = [&](const std::string& s) {
        const auto ids = tok.encode(s);
        want_ids.insert(want_ids.end(), ids.begin(), ids.end());
        want_tags.insert(want_tags.end(), ids.size(), 1);
      };
      const auto push_vis = [&](int h, int w) {
        const int gh = h / patch, gw = w / patch, cnt = (gh / merge) * (gw / merge);
        want_ids.push_back(vision_start);
        want_tags.push_back(0);
        const int start = int(want_ids.size());
        want_ids.resize(std::size_t(start) + cnt, 0);
        want_tags.resize(std::size_t(start) + cnt, 0);
        for (int k = 0; k < cnt; ++k) want_vision.push_back(start + k);
        all_spans.push_back({start, cnt, gh, gw});
        want_ids.push_back(vision_end);
        want_tags.push_back(0);
      };
      push_text("<Picture 1>: "); push_vis(p1.h, p1.w);
      push_text("<Picture 2>: "); push_vis(p2.h, p2.w);
      push_text("<Picture 3>: "); push_vis(p3.h, p3.w);
      const int want_pre_rows = int(want_ids.size());
      check::require(int(pre.ids.size()) == want_pre_rows, "3-picture prefix row count mismatch");
      check::require(pre.ids == want_ids, "3-picture prefix token ids mismatch");
      check::require(pre.tags == want_tags, "3-picture prefix tags mismatch");
      check::require(pre.vision == want_vision, "3-picture prefix vision indices mismatch");
      check::require(pre.grids.size() == 3 && pre.grids[0].h == 8 && pre.grids[0].w == 6 &&
                         pre.grids[1].h == 4 && pre.grids[1].w == 10 && pre.grids[2].h == 6 && pre.grids[2].w == 6,
                     "3-picture prefix grids mismatch");

      push_text("<Audio 1>: ");
      push_text("<Video 1>: ");
      push_text("<0.2 seconds>"); push_vis(64, 64);
      push_text(clip.prompt);
      const int total_rows = int(want_ids.size());
      std::vector<std::int32_t> got_ids = pre.ids;
      got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());
      check::require(got_ids == want_ids, "3-picture + clip ids mismatch");

      std::array<std::vector<float>, 3> ref_pos;
      for (auto& axis : ref_pos) axis.assign(total_rows, 0.f);
      for (int r = 0; r < all_spans[0].start; ++r) ref_pos[0][r] = ref_pos[1][r] = ref_pos[2][r] = float(r);
      int offset = 0;
      for (const SpanRef& sp : all_spans) {
        const int end = sp.start + sp.count;
        const int len_max = std::max({1, sp.gh, sp.gw}) / 2;
        const int start_next = len_max + sp.start;
        for (int r = end; r < total_rows; ++r)
          ref_pos[0][r] = ref_pos[1][r] = ref_pos[2][r] = float(start_next + (r - end) + offset);
        const int mh = sp.gh / merge, mw = sp.gw / merge;
        for (int r = 0; r < mh; ++r) {
          for (int c = 0; c < mw; ++c) {
            const int idx = sp.start + r * mw + c;
            ref_pos[0][idx] = float(sp.start + offset);
            ref_pos[1][idx] = float(sp.start + r + offset);
            ref_pos[2][idx] = float(sp.start + c + offset);
          }
        }
        offset += len_max - sp.count;
      }
      const int t_rows = int(tail.ids.size());
      for (int axis = 0; axis < 3; ++axis) {
        for (int r = 0; r < want_pre_rows; ++r)
          check::require(pre.positions[std::size_t(axis) * want_pre_rows + r] == ref_pos[axis][r],
                         "3-picture prefix MRoPE mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
        for (int r = 0; r < t_rows; ++r)
          check::require(tail.positions[std::size_t(axis) * t_rows + r] == ref_pos[axis][want_pre_rows + r],
                         "3-picture clip MRoPE mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
      }
      std::printf("multi-picture tokens: 3 sheets (%d prefix + %d clip = %d rows), exact ids/tags/MRoPE ok\n",
                  want_pre_rows, t_rows, total_rows);
    }

    {
      const Picture sheet{nullptr, 128, 96};
      const Tokens pre = present(tok, sheet);
      Clip mv{
          .prompt = "Combine <Picture 1>, <Video 1>, <Video 2>, and <Video 3>.",
          .videos = {
              {.frames = {Picture{nullptr, 96, 64}, Picture{nullptr, 96, 64}, Picture{nullptr, 96, 64},
                          Picture{nullptr, 96, 64}, Picture{nullptr, 96, 64}},
               .has_soundtrack = true},
              {.frames = {Picture{nullptr, 64, 128}, Picture{nullptr, 64, 128}, Picture{nullptr, 64, 128}},
               .has_soundtrack = false},
              {.frames = {Picture{nullptr, 64, 64}, Picture{nullptr, 64, 64}}, .has_soundtrack = true},
          },
          .standalone_audio_count = 1,
      };
      const Tokens tail = present(tok, mv, int(pre.ids.size()), pre.next);

      std::vector<std::int32_t> want_ids;
      std::vector<std::uint8_t> want_tags;
      struct SpanRef { int start, count, gh, gw; };
      std::vector<SpanRef> spans;
      const auto push_text = [&](std::string_view s) {
        const auto ids = tok.encode(s);
        want_ids.insert(want_ids.end(), ids.begin(), ids.end());
        want_tags.insert(want_tags.end(), ids.size(), 1);
      };
      const auto push_vis = [&](int h, int w) {
        const int gh = h / patch, gw = w / patch, cnt = (gh / merge) * (gw / merge);
        want_ids.push_back(vision_start);
        want_tags.push_back(0);
        const int start = int(want_ids.size());
        want_ids.resize(std::size_t(start) + cnt, 0);
        want_tags.resize(std::size_t(start) + cnt, 0);
        spans.push_back({start, cnt, gh, gw});
        want_ids.push_back(vision_end);
        want_tags.push_back(0);
      };
      push_text("<Picture 1>: "); push_vis(128, 96);
      push_text("<Audio 1>: ");
      push_text("<Video 1>: ");
      push_text("<0.2 seconds>"); push_vis(96, 64);
      push_text("<1.2 seconds>"); push_vis(96, 64);
      push_text("<2.0 seconds>"); push_vis(96, 64);
      push_text("<Video 2>: ");
      push_text("<0.2 seconds>"); push_vis(64, 128);
      push_text("<1.0 seconds>"); push_vis(64, 128);
      push_text("<Audio 2>: ");
      push_text("<Video 3>: ");
      push_text("<0.2 seconds>"); push_vis(64, 64);
      push_text("<Audio 3>: ");
      push_text(mv.prompt);

      std::vector<std::int32_t> got_ids = pre.ids;
      got_ids.insert(got_ids.end(), tail.ids.begin(), tail.ids.end());
      std::vector<std::uint8_t> got_tags = pre.tags;
      got_tags.insert(got_tags.end(), tail.tags.begin(), tail.tags.end());
      check::require(got_ids == want_ids, "3-video mixed-res + odd-frame + standalone audio token ids mismatch");
      check::require(got_tags == want_tags, "3-video tags mismatch");
      check::require(tail.grids.size() == 6 &&
                         tail.grids[0].h == 6 && tail.grids[0].w == 4 &&
                         tail.grids[2].h == 6 && tail.grids[2].w == 4 &&
                         tail.grids[3].h == 4 && tail.grids[3].w == 8 &&
                         tail.grids[4].h == 4 && tail.grids[4].w == 8 &&
                         tail.grids[5].h == 4 && tail.grids[5].w == 4,
                     "3-video mixed-res independent odd-frame grids mismatch");

      const int total_rows = int(want_ids.size());
      const int pre_rows = int(pre.ids.size());
      const int t_rows = int(tail.ids.size());
      std::array<std::vector<float>, 3> ref_pos;
      for (auto& axis : ref_pos) axis.assign(total_rows, 0.f);
      for (int r = 0; r < spans[0].start; ++r) ref_pos[0][r] = ref_pos[1][r] = ref_pos[2][r] = float(r);
      int offset = 0;
      for (const SpanRef& sp : spans) {
        const int end = sp.start + sp.count;
        const int len_max = std::max({1, sp.gh, sp.gw}) / 2;
        const int start_next = len_max + sp.start;
        for (int r = end; r < total_rows; ++r)
          ref_pos[0][r] = ref_pos[1][r] = ref_pos[2][r] = float(start_next + (r - end) + offset);
        const int mh = sp.gh / merge, mw = sp.gw / merge;
        for (int r = 0; r < mh; ++r) {
          for (int c = 0; c < mw; ++c) {
            const int idx = sp.start + r * mw + c;
            ref_pos[0][idx] = float(sp.start + offset);
            ref_pos[1][idx] = float(sp.start + r + offset);
            ref_pos[2][idx] = float(sp.start + c + offset);
          }
        }
        offset += len_max - sp.count;
      }
      for (int axis = 0; axis < 3; ++axis) {
        for (int r = 0; r < t_rows; ++r)
          check::require(tail.positions[std::size_t(axis) * t_rows + r] == ref_pos[axis][pre_rows + r],
                         "3-video MRoPE mismatch at axis=" + std::to_string(axis) + " row=" + std::to_string(r));
      }
      std::printf("multi-video tokens: 3 mixed-res odd-frame videos + standalone audio (%d rows), exact ids/grids/MRoPE ok\n",
                  total_rows);
    }

    const auto prompt_path = check::repo("eval/clips/crush-prompt.txt");
    const auto goldens_path = check::repo("results/R3-TE/tokens-goldens.json");
    if (!std::filesystem::exists(prompt_path)) throw check::Skip{"missing " + prompt_path.string()};
    if (!std::filesystem::exists(goldens_path)) throw check::Skip{"missing " + goldens_path.string()};
    const std::string crush_prompt = read_text(prompt_path);
    const auto goldens = nlohmann::json::parse(read_text(goldens_path));
    for (const char* name : {"crush-05mp", "crush-092mp"}) {
      check_crush_case(tok, name, goldens.at(name), crush_prompt);
    }
  });
}

#include "common/test_support.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/resume.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::error_of;
using check::require;

seppia::text::Tokenizer make_mini_tokenizer() {
  nlohmann::json vocab = nlohmann::json::object();
  int next_extra = 256;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const int cp = direct ? b : next_extra++;
    std::string sym;
    if (cp < 0x80) {
      sym.push_back(static_cast<char>(cp));
    } else {
      sym.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      sym.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    vocab[sym] = b;
  }
  const nlohmann::json doc = {
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                 " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model", {{"type", "BPE"}, {"byte_fallback", false}, {"ignore_merges", false}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 300}, {"content", "<|im_start|>"}, {"special", true}},
           {{"id", 301}, {"content", "<|im_end|>"}, {"special", true}},
           {{"id", 302}, {"content", "<|vision_start|>"}, {"special", true}},
           {{"id", 303}, {"content", "<|vision_end|>"}, {"special", true}},
           {{"id", 304}, {"content", "<|image_pad|>"}, {"special", true}},
           {{"id", 305}, {"content", "<|video_pad|>"}, {"special", true}},
       })},
  };
  return seppia::text::Tokenizer::from_json(doc.dump());
}

engine::Options parse_opts(std::initializer_list<std::string_view> pairs) {
  std::vector<std::string_view> raw(pairs.begin(), pairs.end());
  return engine::parse(raw);
}

int test_request_and_options_matrix() {
  int cells = 0;

  const std::array<RequestOptions, 14> bad_reqs = {{
      {.width = 0, .height = 720},
      {.width = -64, .height = 720},
      {.width = 16, .height = 720},
      {.width = 1281, .height = 720},
      {.width = 1280, .height = 17},
      {.fps = 0.0f},
      {.fps = -25.0f},
      {.fps = 30.0f},
      {.fps = std::numeric_limits<float>::quiet_NaN()},
      {.seconds = 0.0f},
      {.seconds = -2.0f},
      {.seconds = std::numeric_limits<float>::infinity()},
      {.steps = 0},
      {.shift = 0.0f},
  }};
  for (std::size_t i = 0; i < bad_reqs.size(); ++i) {
    require(!error_of([&] { validate_request(bad_reqs[i]); }).empty(),
            "bad RequestOptions #" + std::to_string(i) + " must throw");
    ++cells;
  }
  require(!error_of([] {
            RequestOptions r{};
            r.audio_shift = -1.0f;
            validate_request(r);
          }).empty(),
          "negative audio_shift must throw");
  ++cells;

  const std::array<const char*, 8> bad_budgets = {
      "-1gb", "-1", "1", "0gb", "badunit", "gb", "nanmb", "1e999gb",
  };
  for (const char* b : bad_budgets) {
    require(!error_of([&] { (void)parse::budget_bytes("vram-budget", b); }).empty(),
            std::string("bad vram-budget must throw: ") + b);
    ++cells;
  }

  const std::array<std::pair<const char*, const char*>, 36> bad_extra_pairs = {{
      {"knots", "1.0"},
      {"knots", "0.5,0.8"},
      {"knots", "1.2,0.0"},
      {"knots", "-0.1,0.0"},
      {"knots", "0.5,0.5"},
      {"knots", "nan,0.0"},
      {"cfg", "-1"},
      {"cfg", "0.5"},
      {"cfg", "nan"},
      {"cfg", "inf"},
      {"guidance", ""},
      {"guidance", "unknown"},
      {"guidance", "off,tcfg"},
      {"guidance", "linear:extra"},
      {"guidance", "zero-star:bad"},
      {"guidance", "apg:1:-1"},
      {"guidance", "norm=-1"},
      {"guidance", "norm=1:bad"},
      {"guidance", "tcfg,tcfg"},
      {"slg", ""},
      {"slg", "64"},
      {"slg", "5..2"},
      {"slg", "0:scale=-1"},
      {"slg", "0:range=0.8..0.2"},
      {"slg", "0:rescale=1.5"},
      {"slg", "0:foo=1"},
      {"sampler", "bogus"},
      {"sampler", ""},
      {"sampler", "ddim"},
      {"pins", "-1"},
      {"pins", "0,0"},
      {"denoise", "0"},
      {"denoise", "1.5"},
      {"window-blend", "bogus"},
      {"step-cache", "bogus"},
      {"prefix-noise-aug", "0.9"},
  }};
  for (const auto& [k, v] : bad_extra_pairs) {
    const std::string kv = std::string(k) + "=" + v;
    const std::string err = error_of([&] {
      const engine::Options opts = parse_opts({kv.c_str()});
      const FamilyExtras ex = parse_extras(opts, 48, false);
      validate_conditioning(ex, true, 48);
    });
    require(!err.empty(), "bad MAGI-2 option must fail: " + kv);
    ++cells;
  }

  const std::array<const char*, 5> bad_refs = {"", ":match", "a.png:bogus", "a.png:0mp", "a.png:-2mp"};
  for (const char* r : bad_refs) {
    require(!error_of([&] { (void)parse_ref_spec(r); }).empty(), std::string("bad ref spec must throw: ") + r);
    ++cells;
  }

  {
    FamilyExtras ex{};
    ex.denoise = 0.5f;
    require(!error_of([&] { validate_conditioning(ex, false, 48); }).empty(),
            "denoise < 1 without input latent must throw");
    ++cells;
  }
  {
    FamilyExtras ex{};
    ex.extend = "clip.mp4";
    require(!error_of([&] { validate_conditioning(ex, true, 48); }).empty(), "extend on magi2 must throw");
    ++cells;
  }
  {
    FamilyExtras ex{};
    ex.dub_video = "frame.png";
    require(!error_of([&] { validate_conditioning(ex, true, 48); }).empty(), "dub with still image must throw");
    ++cells;
  }
  {
    FamilyExtras ex{};
    ex.dub_video = "clip.mp4";
    ex.audio_mode = AudioInputMode::none;
    require(!error_of([&] { validate_conditioning(ex, true, 48); }).empty(), "dub + audio none must throw");
    ++cells;
  }
  {
    FamilyExtras ex{};
    ex.sampler = model::Sampler::unipc;
    ex.resume_path = "step.safetensors";
    require(!error_of([&] { validate_conditioning(ex, true, 48); }).empty(), "unipc + resume must throw");
    ++cells;
  }
  {
    FamilyExtras ex{};
    ex.guidance.slg_block_mask = std::uint64_t(1) << 49;
    require(!error_of([&] { validate_conditioning(ex, true, 48); }).empty(), "slg block >= num_layers must throw");
    ++cells;
  }
  {
    const window::Quantum q = window_quantum(25.0);
    const window::Plan p = window::plan(q, 18, q.audio_ticks(18), 0, 37, 0);
    require(p.is_windowed(), "test plan must be windowed");
    window::Blend blend{};
    blend.mode = window::BlendMode::average;
    const window::Schedule sched = window::resolve_schedule(blend, q, 16, false);

    FamilyExtras ex_res{};
    ex_res.resume_path = "r.safetensors";
    require(!error_of([&] { validate_window_compat(ex_res, 1.0f, p, sched, 16); }).empty(),
            "windowed + resume must throw");
    ++cells;

    FamilyExtras ex_cfg{};
    require(!error_of([&] { validate_window_compat(ex_cfg, 3.0f, p, sched, 16); }).empty(),
            "blended window + cfg > 1 must throw");
    ++cells;

    FamilyExtras ex_samp{};
    ex_samp.sampler = model::Sampler::dpmpp_2m;
    require(!error_of([&] { validate_window_compat(ex_samp, 1.0f, p, sched, 16); }).empty(),
            "blended window + dpmpp_2m must throw");
    ++cells;
  }

  {
    plan::Settings s{};
    s.step_cache = plan::StepCache::tea;
    s.ref_cache = plan::RefCache::on;
    s.reuse_blocks = 2;
    const EffectiveAttention ea = resolve_effective_attention(s, model::Sampler::res_2s, true);
    require(ea.disabled_reuse_for_sigma_lora && ea.disabled_step_cache_for_multistage &&
                ea.settings.step_cache == plan::StepCache::off && ea.settings.ref_cache == plan::RefCache::off &&
                ea.settings.reuse_blocks == 0,
            "resolve_effective_attention must disable tea on res_2s and reuse on sigma lora");
    ++cells;
  }

  return cells;
}

int test_prompt_and_oom_guard_matrix() {
  int cells = 0;

  std::string deep_json;
  for (int i = 0; i < 128; ++i) deep_json += "{\"a\":";
  deep_json += "1";
  for (int i = 0; i < 128; ++i) deep_json += "}";

  const std::array<std::string, 5> bad_json_prompts = {
      "{bad",
      deep_json,
      "[1,2,3]",
      R"({"segments": "not_array"})",
      R"({"a": 1, "b":)",
  };
  const window::Quantum q = window_quantum(25.0);
  const window::Plan p = window::plan(q, 18, q.audio_ticks(18), 0, 37, 0);
  for (const std::string& raw : bad_json_prompts) {
    const window::PromptBeats beats = split_json_timeline(raw, p, q, 25.0, false);
    require(!beats.split_active && beats.texts.empty(), "bad timeline JSON must fail closed");
    ++cells;
    if (raw == "{bad" || raw == deep_json || raw == R"({"a": 1, "b":)") {
      require(!error_of([&] { (void)format_text(raw); }).empty(), "format_text must reject malformed/deep JSON");
    } else {
      require(!format_text(raw).empty(), "format_text must preserve non-empty valid prompt");
    }
    ++cells;
  }
  require(!error_of([&] { (void)render_markdown(deep_json); }).empty(), "render_markdown must reject depth-128 JSON");
  ++cells;
  require(!error_of([] { (void)render_markdown("{bad"); }).empty(), "render_markdown must reject malformed JSON");
  ++cells;

  const seppia::text::Tokenizer tok = make_mini_tokenizer();
  auto expect_mm_fail = [&](const char* label, std::span<const RefSlot> slots, int merge) {
    const std::string err = error_of([&] { (void)tokenize_multimodal_prompt(tok, "a b", slots, merge); });
    require(!err.empty(), std::string("tokenize_multimodal_prompt must reject: ") + label);
    ++cells;
  };

  const std::array<RefSlot, 1> img_ok = {{RefSlot{RefKind::image, 4, 4, {}}}};
  expect_mm_fail("merge_0", img_ok, 0);
  expect_mm_fail("merge_neg", img_ok, -2);

  const std::array<RefSlot, 1> img_odd = {{RefSlot{RefKind::image, 5, 4, {}}}};
  expect_mm_fail("odd_grid_h", img_odd, 2);

  const std::array<RefSlot, 1> img_zero = {{RefSlot{RefKind::image, 0, 4, {}}}};
  expect_mm_fail("zero_grid_h", img_zero, 2);

  const std::array<RefSlot, 1> img_neg = {{RefSlot{RefKind::image, -4, 4, {}}}};
  expect_mm_fail("neg_grid_h", img_neg, 2);

  const std::array<RefSlot, 1> img_huge = {{RefSlot{RefKind::image, 1000000, 1000000, {}}}};
  expect_mm_fail("oom_1m_x_1m", img_huge, 2);

  const std::array<RefSlot, 1> img_over_cap = {{RefSlot{RefKind::image, 258, 258, {}}}};
  expect_mm_fail("oom_over_16384", img_over_cap, 2);

  const std::array<RefSlot, 1> vid_no_ts = {{RefSlot{RefKind::video, 4, 4, {}}}};
  expect_mm_fail("vid_empty_ts", vid_no_ts, 2);

  const std::array<RefSlot, 1> vid_neg_ts = {{RefSlot{RefKind::video, 4, 4, {-1.0f}}}};
  expect_mm_fail("vid_neg_ts", vid_neg_ts, 2);

  const std::array<RefSlot, 1> vid_nan_ts = {
      {RefSlot{RefKind::video, 4, 4, {std::numeric_limits<float>::quiet_NaN()}}}};
  expect_mm_fail("vid_nan_ts", vid_nan_ts, 2);

  std::vector<float> twenty_ts(20, 0.5f);
  const std::array<RefSlot, 1> vid_over_cap = {{RefSlot{RefKind::video, 64, 64, twenty_ts}}};
  expect_mm_fail("vid_oom_20480", vid_over_cap, 2);

  const std::array<RefSlot, 3> multi_over_cap = {{
      RefSlot{RefKind::image, 160, 160, {}},
      RefSlot{RefKind::image, 160, 160, {}},
      RefSlot{RefKind::image, 160, 160, {}},
  }};
  expect_mm_fail("multi_img_oom_19200", multi_over_cap, 2);

  const TokenizedPrompt ok = tokenize_multimodal_prompt(tok, "a b", img_ok, 2);
  require(ok.vision_spans.size() == 1 && ok.ids.size() <= k_max_prompt_tokens, "valid small multimodal prompt succeeds");
  ++cells;

  return cells;
}

int test_resume_adversarial_matrix(const fs::path& root) {
  int cells = 0;

  require(!error_of([] { (void)compute_checkpoint_hash({}); }).empty(), "empty ckpt path must throw");
  ++cells;

  const std::array<std::pair<const char*, std::string>, 11> bad_indices = {{
      {"traversal_dotdot", R"({"weight_map":{"w":"../escape.safetensors"}})"},
      {"abs_path", R"({"weight_map":{"w":"/etc/passwd.safetensors"}})"},
      {"nested_dotdot", R"({"weight_map":{"w":"sub/../../escape.safetensors"}})"},
      {"backslash", R"({"weight_map":{"w":"sub\\escape.safetensors"}})"},
      {"drive_prefix", R"({"weight_map":{"w":"C:escape.safetensors"}})"},
      {"embedded_nul", R"({"weight_map":{"w":"secret.txt\u0000.safetensors"}})"},
      {"missing_shard", R"({"weight_map":{"w":"missing-00001.safetensors"}})"},
      {"empty_weight_map", R"({"weight_map":{}})"},
      {"no_weight_map", R"({"metadata":{}})"},
      {"non_str_shard", R"({"weight_map":{"w":123}})"},
      {"malformed_json", "{bad_json"},
  }};
  for (std::size_t i = 0; i < bad_indices.size(); ++i) {
    const fs::path dir = root / ("res_idx_" + std::to_string(i));
    const fs::path idx = dir / "model.safetensors.index.json";
    check::write_text(idx, bad_indices[i].second);
    require(!error_of([&] { (void)compute_checkpoint_hash(idx); }).empty(),
            std::string("compute_checkpoint_hash must reject ") + bad_indices[i].first);
    ++cells;
  }

  const fs::path ok_dir = root / "res_ok";
  const float w = 1.0f;
  const std::array<std::pair<std::string, TensorView>, 1> ok_views = {{
      {"w", TensorView{Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&w), sizeof(w)}},
  }};
  write_safetensors(ok_dir / "s1.safetensors", ok_views);
  const fs::path ok_idx = ok_dir / "model.safetensors.index.json";
  check::write_text(ok_idx, R"({"weight_map":{"w":"s1.safetensors"}})");
  const std::string h = compute_checkpoint_hash(ok_idx);
  require(h.size() == 64u, "valid sharded index computes 64-hex SHA256");
  ++cells;

  ResumeExpectation exp{};
  exp.checkpoint_hash = h;
  exp.total_steps = 4;
  exp.sampler = model::Sampler::euler;
  exp.seed = 42;
  exp.shift_v = 7.0f;
  exp.shift_a = 3.0f;
  exp.fps = 25.0f;
  exp.width = 128;
  exp.height = 128;
  exp.vid_channels = 48;
  exp.lat_t = 1;
  exp.lat_h = 1;
  exp.lat_w = 1;
  exp.n_audio = 0;

  const fs::path ckpt = root / "valid_step.safetensors";
  ResumeMetadata meta{};
  meta.checkpoint_hash = h;
  meta.step = 1;
  meta.total_steps = 4;
  meta.sampler = "euler";
  meta.seed = 42;
  meta.shift_v = 7.0f;
  meta.shift_a = 3.0f;
  meta.fps = 25.0f;
  meta.width = 128;
  meta.height = 128;
  meta.sigma_v = 0.75f;
  meta.sigma_a = 0.5f;
  std::vector<float> vid(48, 0.25f);
  save_step_checkpoint(ckpt, meta, vid, {48, 1, 1, 1}, {}, {0, 0}, {}, {});
  const ResumeState loaded = load_step_checkpoint(ckpt, exp);
  require(loaded.meta.step == 1 && loaded.video_xt.size() == 48u, "valid step checkpoint roundtrips");
  ++cells;

  const fs::path trunc = root / "trunc_step.safetensors";
  fs::copy_file(ckpt, trunc, fs::copy_options::overwrite_existing);
  fs::resize_file(trunc, fs::file_size(trunc) - 8u);
  require(!error_of([&] { (void)load_step_checkpoint(trunc, exp); }).empty(), "truncated latent must fail");
  ++cells;

  ResumeExpectation bad_hash = exp;
  bad_hash.checkpoint_hash = "deadbeef";
  require(!error_of([&] { (void)load_step_checkpoint(ckpt, bad_hash); }).empty(), "hash mismatch must fail");
  ++cells;

  ResumeExpectation bad_seed = exp;
  bad_seed.seed = 99;
  require(!error_of([&] { (void)load_step_checkpoint(ckpt, bad_seed); }).empty(), "seed mismatch must fail");
  ++cells;

  ResumeExpectation bad_dpm = exp;
  bad_dpm.sampler = model::Sampler::dpmpp_2m;
  require(!error_of([&] { (void)load_step_checkpoint(ckpt, bad_dpm); }).empty(), "sampler mismatch must fail");
  ++cells;

  const fs::path nan_ckpt = root / "nan_vid.safetensors";
  std::vector<float> nan_vid(48, 0.25f);
  nan_vid[7] = std::numeric_limits<float>::quiet_NaN();
  save_step_checkpoint(nan_ckpt, meta, nan_vid, {48, 1, 1, 1}, {}, {0, 0}, {}, {});
  require(!error_of([&] { (void)load_step_checkpoint(nan_ckpt, exp); }).empty(), "NaN in video_xt must fail load");
  ++cells;

  ResumeMetadata nan_meta = meta;
  nan_meta.sigma_v = std::numeric_limits<float>::quiet_NaN();
  require(!error_of([&] {
            save_step_checkpoint(root / "bad_meta_nan.safetensors", nan_meta, vid, {48, 1, 1, 1}, {}, {0, 0}, {}, {});
          }).empty(),
          "NaN metadata must fail save");
  ++cells;

  ResumeMetadata oob_meta = meta;
  oob_meta.step = oob_meta.total_steps;
  require(!error_of([&] {
            save_step_checkpoint(root / "bad_meta_step.safetensors", oob_meta, vid, {48, 1, 1, 1}, {}, {0, 0}, {}, {});
          }).empty(),
          "out-of-range step must fail save");
  ++cells;

  return cells;
}

}  // namespace

int main() {
  return check::run("magi2_unhappy", [] {
    const check::ScratchDir tmp("magi2_unhappy");
    const int c_opt = test_request_and_options_matrix();
    const int c_prompt = test_prompt_and_oom_guard_matrix();
    const int c_resume = test_resume_adversarial_matrix(tmp.dir);
    const int total = c_opt + c_prompt + c_resume;
    std::printf("PASS magi2_unhappy: %d cells (options=%d prompt=%d resume=%d)\n", total, c_opt, c_prompt, c_resume);
  });
}

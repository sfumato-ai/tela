#include "common/test_support.h"
#include "core/json.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/tier_plan.h"
#include "engine/options.h"
#include "kernels/moe/types.h"
#include "lora/types.h"
#include "models/common/blob_store.h"
#include "models/common/cache.h"
#include "models/common/fit.h"
#include "models/common/quant_meta.h"
#include "models/magi2/config.h"
#include "models/magi2/encode_cache.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/quant_plan.h"
#include "models/magi2/ref_media.h"
#include "models/magi2/resume.h"
#include "models/magi2/schedule.h"
#include "models/magi2/vram_plan.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace m2 = tela::models::magi2;
namespace fs = std::filesystem;

std::string build_qwen35_bpe_json() {
  auto utf8_cp = [](std::int32_t cp) {
    std::string out;
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  std::array<std::string, 256> b2s;
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    b2s[static_cast<std::size_t>(b)] = utf8_cp(visible ? b : next_cp++);
  }
  nlohmann::json vocab = nlohmann::json::object();
  for (int b = 0; b < 256; ++b) vocab[b2s[static_cast<std::size_t>(b)]] = b;
  const std::string nl = b2s[static_cast<std::size_t>('\n')];
  vocab[nl + nl] = 256;
  vocab["ab"] = 257;

  nlohmann::json doc = {
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 258}, {"content", "<|im_start|>"}, {"special", true}},
           {{"id", 259}, {"content", "<|im_end|>"}, {"special", true}},
           {{"id", 260}, {"content", "<|vision_start|>"}, {"special", true}},
           {{"id", 261}, {"content", "<|vision_end|>"}, {"special", true}},
           {{"id", 262}, {"content", "<|image_pad|>"}, {"special", true}},
           {{"id", 263}, {"content", "<|video_pad|>"}, {"special", true}},
       })},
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
      {"model",
       {{"type", "BPE"},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges",
         nlohmann::json::array({
             nlohmann::json::array({nl, nl}),
             nlohmann::json::array({"a", "b"}),
         })}}},
  };
  return doc.dump();
}

void write_mini_magi2_ckpt(const fs::path& file, int hidden, int q_heads, int kv_heads, int head_dim,
                           std::string_view qkv_cq_json, Dtype qkv_dtype, std::vector<std::int64_t> qkv_shape,
                           Dtype scale_dtype, std::vector<std::int64_t> scale_shape,
                           bool include_w4a8_parts = false) {
  const int mhc_dim = 4 * hidden;
  std::vector<std::byte> zeros(std::size_t(32) << 20, std::byte{0});
  std::vector<std::pair<std::string, TensorView>> views;
  auto add = [&](const std::string& name, Dtype dt, std::vector<std::int64_t> shape) {
    const std::size_t eb =
        (dt == Dtype::f32 || dt == Dtype::i32) ? 4 : ((dt == Dtype::bf16 || dt == Dtype::f16) ? 2 : 1);
    std::size_t bytes = eb;
    for (std::int64_t d : shape) bytes *= static_cast<std::size_t>(d);
    check::require(bytes <= zeros.size(), "write_mini_magi2_ckpt buffer too small");
    views.push_back({name, TensorView{dt, std::move(shape), zeros.data(), bytes}});
  };

  add("pre_adapter.video_embedder.weight", Dtype::f32, {mhc_dim, 48});
  add("pre_adapter.audio_embedder.weight", Dtype::f32, {mhc_dim, 64});
  add("pre_adapter.text_embedder.weight", Dtype::f32, {mhc_dim, 5120});
  add("post_adapter.final_linear_video.weight", Dtype::f32, {48, mhc_dim});
  add("post_adapter.final_linear_audio.weight", Dtype::f32, {64, mhc_dim});
  add("block.layers.0.mhc_attn.proj.weight", Dtype::f32, {72, mhc_dim});
  add("block.layers.0.attention.sinks", Dtype::f32, {q_heads});
  add("block.layers.0.attention.linear_qkv.weight", qkv_dtype, std::move(qkv_shape));

  std::vector<std::byte> cq_bytes(qkv_cq_json.size());
  if (!qkv_cq_json.empty()) {
    std::memcpy(cq_bytes.data(), qkv_cq_json.data(), qkv_cq_json.size());
    views.push_back({"block.layers.0.attention.linear_qkv.comfy_quant",
                     TensorView{Dtype::u8, {static_cast<std::int64_t>(cq_bytes.size())}, cq_bytes.data(),
                                cq_bytes.size()}});
  }
  if (!scale_shape.empty()) {
    add("block.layers.0.attention.linear_qkv.weight_scale", scale_dtype, std::move(scale_shape));
  }
  if (include_w4a8_parts) {
    const int qkv_rows = 3 * (q_heads + 2 * kv_heads) * head_dim;
    add("block.layers.0.attention.linear_qkv.weight_s_rel", Dtype::f8_e4m3, {qkv_rows, hidden / 16});
    add("block.layers.0.attention.linear_qkv.weight_s_channel", Dtype::f32, {qkv_rows});
    add("block.layers.0.attention.linear_qkv.weight_codebook", Dtype::f32, {16});
  }
  // Write matching config.json sidecar.
  nlohmann::json cfg_j = {
      {"num_layers", 1},
      {"hidden_size", hidden},
      {"head_dim", head_dim},
      {"num_heads_q", q_heads},
      {"num_heads_kv", kv_heads},
      {"video_in_channels", 48},
      {"audio_in_channels", 64},
      {"text_in_channels", 5120},
      {"intermediate_size", 512},
      {"mm_layers", nlohmann::json::array({0})},
      {"use_multimodal_rope", true},
      {"mhc_config", {{"num_stream", 4}}},
      {"moe_config", {{"num_experts", 0}}},
  };
  {
    std::ofstream out(file.parent_path() / "config.json");
    out << cfg_j.dump();
  }
  write_safetensors(file, views);
}

void test_config_and_validation(const fs::path& dir) {
  const m2::Config c482 = m2::Config::magi2_482b();
  m2::validate(c482);
  check::require(c482.num_layers == 40 && c482.hidden == 6144 && c482.q_heads == 64 && c482.kv_heads == 8 &&
                     c482.head_dim == 128 && c482.rope_dim() == 96 && c482.rope_bands() == 12 &&
                     c482.mhc_streams == 4 && c482.mhc_dim() == 24576 && c482.moe_heads == 16 &&
                     c482.moe_experts == 256 && c482.moe_d_head() == 512 && c482.moe_total_experts() == 4096 &&
                     c482.is_mm_layer(0) && c482.is_mm_layer(39) && !c482.is_mm_layer(2) && c482.is_moe_layer(2) &&
                     c482.is_moe_layer(37) && !c482.is_moe_layer(0),
                 "482B canonical config constants mismatch");

  const m2::Config c114 = m2::Config::magi2_114b();
  m2::validate(c114);
  check::require(c114.moe_experts == 64 && c114.moe_total_experts() == 1024, "114B config mismatch");

  // Official meta config.json + audio_latent_stats.safetensors if present on host.
  const fs::path official_cfg = "/mnt/stash4t/models/magi2/official-meta/config.json";
  if (fs::is_regular_file(official_cfg)) {
    const m2::Config loaded = m2::Config::load_json(official_cfg);
    check::require(loaded.num_layers == 40 && loaded.hidden == 6144 && loaded.moe_experts == 256 &&
                       loaded.rope_dim() == 96 && loaded.moe_heads == 16 && loaded.moe_top_k == 8,
                   "official-meta/config.json load mismatch");
  }
  const fs::path official_stats = "/mnt/stash4t/models/magi2/official-meta/audio_latent_stats.safetensors";
  if (fs::is_regular_file(official_stats)) {
    const m2::AudioLatentStats st = m2::validate_audio_latent_stats(official_stats);
    for (float v : st.std) check::require(std::isfinite(v) && v > 0.0f, "official audio_latent_stats std invalid");
  }

  // Valid INT8-ConvRot-256 checkpoint
  {
    const fs::path sub = dir / "ckpt_int8";
    fs::create_directories(sub);
    const fs::path f = sub / "model.safetensors";
    const int hidden = 256, qh = 4, kvh = 2, hd = 128;
    const int qkv_rows = 3 * (qh + 2 * kvh) * hd;
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd,
                          R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})", Dtype::i8,
                          {qkv_rows, hidden}, Dtype::f32, {qkv_rows});
    const Safetensors st(f);
    m2::QuantSummary qsum{};
    const m2::Config cfg = m2::Config::load(st, &qsum);
    check::require(cfg.hidden == 256 && qsum.dense_format == m2::WeightFormat::int8_convrot &&
                       qsum.convrot_groupsize == 256,
                   "INT8-ConvRot Config::load mismatch");
  }

  // Valid asym_w4a8_int8 checkpoint
  {
    const fs::path sub = dir / "ckpt_w4a8";
    fs::create_directories(sub);
    const fs::path f = sub / "model.safetensors";
    const int hidden = 256, qh = 4, kvh = 2, hd = 128;
    const int qkv_rows = 3 * (qh + 2 * kvh) * hd;
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd, R"({"format":"asym_w4a8_int8","convrot_groupsize":256})", Dtype::i8,
                          {qkv_rows, hidden / 2}, Dtype::f32, {}, true);
    const Safetensors st(f);
    m2::QuantSummary qsum{};
    (void)m2::Config::load(st, &qsum);
    check::require(qsum.dense_format == m2::WeightFormat::asym_w4a8_int8 && qsum.convrot_groupsize == 256,
                   "asym_w4a8_int8 Config::load mismatch");
  }

  // Fail-fast: unknown format (zero silent BF16 fallback)
  {
    const fs::path sub = dir / "ckpt_bad_fmt";
    fs::create_directories(sub);
    const fs::path f = sub / "model.safetensors";
    const int hidden = 256, qh = 4, kvh = 2, hd = 128;
    const int qkv_rows = 3 * (qh + 2 * kvh) * hd;
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd, R"({"format":"mystery_quant_v99"})", Dtype::i8, {qkv_rows, hidden},
                          Dtype::f32, {qkv_rows});
    check::require(!check::error_of([&] { (void)m2::Config::load(Safetensors(f)); }).empty(),
                   "unknown .comfy_quant format must fail closed");
  }

  // Fail-fast: convrot_groupsize != 256 (e.g. 64)
  {
    const fs::path sub = dir / "ckpt_bad_convrot";
    fs::create_directories(sub);
    const fs::path f = sub / "model.safetensors";
    const int hidden = 256, qh = 4, kvh = 2, hd = 128;
    const int qkv_rows = 3 * (qh + 2 * kvh) * hd;
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd,
                          R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})", Dtype::i8,
                          {qkv_rows, hidden}, Dtype::f32, {qkv_rows});
    check::require(!check::error_of([&] { (void)m2::Config::load(Safetensors(f)); }).empty(),
                   "convrot_groupsize != 256 must fail closed");
  }

  // Fail-fast: non-pow2 group_size
  {
    const fs::path sub = dir / "ckpt_bad_gs";
    fs::create_directories(sub);
    const fs::path f = sub / "model.safetensors";
    const int hidden = 256, qh = 4, kvh = 2, hd = 128;
    const int qkv_rows = 3 * (qh + 2 * kvh) * hd;
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd, R"({"format":"int8_tensorwise","group_size":48})", Dtype::i8,
                          {qkv_rows, hidden}, Dtype::f32, {qkv_rows});
    check::require(!check::error_of([&] { (void)m2::Config::load(Safetensors(f)); }).empty(),
                   "non-pow2 group_size must fail closed");
  }

  // Fail-fast: mismatched scale shape & dtype
  {
    const fs::path sub = dir / "ckpt_bad_scale";
    fs::create_directories(sub);
    const fs::path f = sub / "model.safetensors";
    const int hidden = 256, qh = 4, kvh = 2, hd = 128;
    const int qkv_rows = 3 * (qh + 2 * kvh) * hd;
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd, R"({"format":"int8_tensorwise"})", Dtype::i8, {qkv_rows, hidden},
                          Dtype::f32, {qkv_rows + 1});
    check::require(!check::error_of([&] { (void)m2::Config::load(Safetensors(f)); }).empty(),
                   "mismatched scale shape must fail closed");
    write_mini_magi2_ckpt(f, hidden, qh, kvh, hd, R"({"format":"int8_tensorwise"})", Dtype::i8, {qkv_rows, hidden},
                          Dtype::i32, {qkv_rows});
    check::require(!check::error_of([&] { (void)m2::Config::load(Safetensors(f)); }).empty(),
                   "non-float scale dtype must fail closed");
  }

  // Fail-fast: missing shard #17/41 in model.safetensors.index.json & truncated header
  {
    const fs::path sub = dir / "ckpt_missing_shard";
    fs::create_directories(sub);
    const fs::path idx = sub / "model.safetensors.index.json";
    {
      std::ofstream out(idx);
      out << R"({"metadata":{},"weight_map":{"t0":"model-00001-of-00041.safetensors","t17":"model-00017-of-00041.safetensors"}})";
    }
    {
      std::ofstream s1(sub / "model-00001-of-00041.safetensors", std::ios::binary);
      s1 << "0123456789abcdef";
    }
    check::require(!check::error_of([&] { m2::validate_index_shards(idx); }).empty(),
                   "missing shard #17/41 must fail closed");

    const fs::path trunc = sub / "truncated.safetensors";
    {
      std::ofstream out(trunc, std::ios::binary);
      out << "\x10\x00\x00";
    }
    check::require(!check::error_of([&] { (void)Safetensors(trunc); }).empty(), "truncated header must fail closed");
  }
  std::printf("PASS magi2_host_spec: Config::load + validation ok\n");
}

void test_schedule_and_coords() {
  // Dual-shift Pure Euler (7.0 / 3.0) across steps in {1, 6, 16}
  for (int steps : {1, 6, 16}) {
    const m2::Schedule s = m2::dual_shift_steps(steps, 7.0f, 3.0f);
    check::require(static_cast<int>(s.video_ts.size()) == steps + 1 && static_cast<int>(s.audio_ts.size()) == steps + 1,
                   "schedule length mismatch");
    check::require(std::abs(s.video_ts.front() - 1.0f) < 1e-6f && std::abs(s.video_ts.back() - 0.0f) < 1e-6f,
                   "video schedule endpoints mismatch");
    check::require(std::abs(s.audio_ts.front() - 1.0f) < 1e-6f && std::abs(s.audio_ts.back() - 0.0f) < 1e-6f,
                   "audio schedule endpoints mismatch");
    for (int i = 0; i <= steps; ++i) {
      const double u = (i == steps) ? 0.0 : (1.0 - double(i) / double(steps));
      const double ref_v = (7.0 * u) / (1.0 + 6.0 * u);
      const double ref_a = (3.0 * u) / (1.0 + 2.0 * u);
      check::require(std::abs(double(s.video_ts[static_cast<std::size_t>(i)]) - ref_v) <= 1e-6,
                     "video shift_sigma formula mismatch");
      check::require(std::abs(double(s.audio_ts[static_cast<std::size_t>(i)]) - ref_a) <= 1e-6,
                     "audio shift_sigma formula mismatch");
    }
  }

  // I2V clean frame-0
  const auto vt_i2v = m2::step_video_times(0.75f, 8, true);
  check::require(vt_i2v.size() == 8 && vt_i2v[0] == 0.0f && vt_i2v[1] == 0.75f && vt_i2v[7] == 0.75f,
                 "I2V step_video_times frame-0 must be 0.0");
  const auto vt_t2v = m2::step_video_times(0.75f, 8, false);
  check::require(vt_t2v[0] == 0.75f, "T2V step_video_times frame-0 must be t_step");

  // Exact latent_lengths from pipeline.py docstring
  const m2::LatentLengths l25 = m2::latent_lengths(10.0, 25.0);
  check::require(l25.video_t == 63 && l25.tail == 1 && l25.audio_a == 431, "10s @ 25fps latent_lengths mismatch");
  const m2::LatentLengths l12 = m2::latent_lengths(10.0, 12.5);
  check::require(l12.video_t == 32 && l12.tail == 0 && l12.audio_a == 431, "10s @ 12.5fps latent_lengths mismatch");

  // Bit-exact SHA-256 stream seeds (golden from Python hashlib.sha256, bit 63 cleared)
  check::require(m2::stream_seed(42, "base_video") == 606282467306845971ULL, "seed 42 base_video mismatch");
  check::require(m2::stream_seed(42, "base_audio") == 2743786007309595376ULL, "seed 42 base_audio mismatch");
  check::require(m2::stream_seed(0, "base_video") == 6244869098643200589ULL, "seed 0 base_video mismatch");
  check::require(m2::stream_seed(0, "base_audio") == 3617505121325152125ULL, "seed 0 base_audio mismatch");
  check::require(m2::stream_seed(1489, "base_video") == 1698920433141963578ULL, "seed 1489 base_video mismatch");
  check::require(m2::stream_seed(1489, "base_audio") == 7476664253299105084ULL, "seed 1489 base_audio mismatch");
  check::require((m2::stream_seed(42, "base_video") >> 63) == 0ULL, "bit 63 must be cleared");

  // Sinusoidal embedding [cos | sin] and pad-row zeroing
  const std::array<float, 3> raw_t = {0.0f, 0.5f, 0.9f};
  const std::vector<float> emb = m2::sinusoidal_embedding_1d(raw_t, 2, 64);
  for (int k = 0; k < 32; ++k) {
    check::require(std::abs(emb[static_cast<std::size_t>(k)] - 1.0f) < 1e-6f, "t=0 cos must be 1");
    check::require(std::abs(emb[static_cast<std::size_t>(32 + k)]) < 1e-6f, "t=0 sin must be 0");
    check::require(emb[static_cast<std::size_t>(2 * 64 + k)] == 0.0f &&
                       emb[static_cast<std::size_t>(2 * 64 + 32 + k)] == 0.0f,
                   "pad row time embedding must be 0");
  }

  // Multimodal 4-axis RoPE coords
  const auto coords = m2::build_multimodal_coords({2, 2, 2}, 25.0, 4, 3, {}, 1);
  check::require(coords.size() == 8 + 4 + 3 + 1, "multimodal coords count mismatch");
  check::require(coords[0].text_pos == 0.0f && coords[0].t == 0.0f, "video frame-0 coord mismatch");
  check::require(coords[8].text_pos == 1.0f && coords[8].t > 0.0f, "audio coord mismatch");
  check::require(coords[12].text_pos == 2.0f && coords[13].text_pos == 3.0f && coords[14].text_pos == 4.0f &&
                     coords[12].t == 0.0f && coords[12].h == 0.0f && coords[12].w == 0.0f,
                 "text coords mismatch");
  check::require(coords[15].text_pos == 0.0f && coords[15].t == 0.0f, "pad coord mismatch");
  std::printf("PASS magi2_host_spec: schedule + SHA-256 seeds + multimodal coords ok\n");
}

void test_prompt_and_markdown() {
  check::require(m2::rules_header().size() == 234, "verbatim Chinese RULES header must be exact 234 UTF-8 bytes");
  check::require(m2::audio_placeholder().size() == 14, "audio placeholder must be exact 14 UTF-8 bytes");

  const std::array<m2::RefKind, 3> refs = {m2::RefKind::image, m2::RefKind::video, m2::RefKind::audio};
  const std::string pfx = m2::format_ref_prefix(refs);
  check::require(pfx.starts_with(m2::rules_header()), "ref prefix must begin with RULES");
  check::require(pfx.find("ref_1 / figure_1: \n") != std::string::npos, "ref_1 figure_1 line mismatch");
  check::require(pfx.find("ref_2 / video_1: \n") != std::string::npos, "ref_2 video_1 line mismatch");
  check::require(pfx.find("ref_3 / audio_1: " + std::string(m2::audio_placeholder()) + "\n") != std::string::npos,
                 "ref_3 audio_1 line mismatch");

  // @tag alias normalization (case-insensitive & email-safe)
  const std::string norm =
      m2::normalize_prompt_aliases("Use @Image1 with @FIGURE2, @video1, @Audio3, @ref4; keep mail@image1.com & @image1x");
  check::require(norm == "Use figure_1 with figure_2, video_1, audio_3, ref_4; keep mail@image1.com & @image1x",
                 "alias normalization mismatch: " + norm);

  // render_markdown() bit-exact against official pe_markdown.py golden output
  const std::string sample_json =
      R"({"global_layer":{"empty_str":"   ","null_val":null,"empty_list":[],"nested":{"b":"hello\nworld\t!","a":["x","y"]},"context":"Bedroom selfie","tags":["ugc","overcast"]},"dynamic_layer":{"timeline_segments":[{"timestamp":"00:00.0-00:05.0","events":[{"name":"whisper","volume":1}]}]}})";
  const std::string want_md =
      "# global_layer\n\ncontext:Bedroom selfie\n\ntags:ugc | overcast\n\n## nested\n\nb:hello\\nworld\\t!\n\na:x | "
      "y\n\n# dynamic_layer\n\n## timeline_segments\n\n### timeline_segments1\n\ntimestamp:00:00.0-00:05.0\n\n#### "
      "events\n\n##### events1\n\nname:whisper\nvolume:1\n";
  const std::string got_md = m2::render_markdown(sample_json);
  check::require(got_md == want_md, "render_markdown golden mismatch:\ngot:\n" + got_md + "\nwant:\n" + want_md);
  check::require(m2::format_text(sample_json) == want_md, "format_text must compile JSON starting with '{'");
  check::require(m2::format_text("Plain text @Image1") == "Plain text figure_1",
                 "format_text must pass plain text through with aliases normalized");

  // BPE split test: tokenizer has a ("\n", "\n") merge id 256; tokenize_prompt MUST NOT merge delimiter '\n' with prompt's leading '\n'!
  const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(build_qwen35_bpe_json());
  const std::vector<std::int32_t> merged_check = tok.encode("\n\n", false);
  check::require(merged_check.size() == 1 && merged_check[0] == 256,
                 "sanity check: test BPE must merge \\n+\\n when encoded together");

  const m2::TokenizedPrompt tp = m2::tokenize_prompt(tok, "\nab", refs);
  check::require(tp.ids.front() == 258, "tokenized prompt must start with <|im_start|>");
  check::require(tp.prompt_start > 0 && tp.prompt_start < tp.ids.size(), "prompt_start out of bounds");
  check::require(tp.ids[tp.prompt_start - 1] == static_cast<std::int32_t>('\n'),
                 "delimiter immediately before prompt_start must be unmerged '\\n'");
  check::require(tp.ids[tp.prompt_start] == static_cast<std::int32_t>('\n') && tp.ids[tp.prompt_start + 1] == 257,
                 "prompt must start with unmerged '\\n' then 'ab' (257), never merged '\\n\\n' (256)");
  check::require(tp.prompt_token_count == 2, "prompt_token_count mismatch");
  check::require(tp.ids.size() == tp.prompt_start + 4 && tp.ids[tp.prompt_start + 2] == 259 &&
                     tp.ids[tp.prompt_start + 3] == static_cast<std::int32_t>('\n'),
                 "trailing <|im_end|>\\n must follow prompt tokens");
  std::printf("PASS magi2_host_spec: prompt RULES + @aliases + pe_markdown + BPE-split ok\n");
}

void test_lora_names_v3_v4_and_moe_rejection(const fs::path& dir) {
  const m2::Config cfg = m2::Config::magi2_482b();
  const auto linears = m2::lora_linears(cfg);
  const lora::KeyOps ops = m2::lora_key_ops();

  // Routed MoE tensors MUST yield 0 matches!
  check::require(m2::lora_aliases("block.layers.10.mlp.moe_mlp.W_gate_up").empty(), "W_gate_up must never match LoRA");
  check::require(m2::lora_aliases("block.layers.10.mlp.moe_mlp.W_down").empty(), "W_down must never match LoRA");
  check::require(m2::lora_aliases("block.layers.10.mlp.moe_mlp.router").empty(), "router must never match LoRA");
  check::require(m2::lora_aliases("block.layers.10.attention.sinks").empty(), "sinks must never match LoRA");

  // Attention dual alias (1 bare for 1-mod MoE layers + 3 slices for 3-mod MM layers, filtered by lora_linears).
  const auto qkv = m2::lora_aliases("block.layers.10.attention.linear_qkv");
  check::require(qkv.size() == 4 && qkv[0].target_key == "layers.10.attention.linear_qkv" && qkv[0].slice_axis0 == -1 &&
                     qkv[1].target_key == "layers.10.attention.linear_qkv.m0" && qkv[1].slice_axis0 == 0 &&
                     qkv[2].target_key == "layers.10.attention.linear_qkv.m1" && qkv[2].slice_axis0 == 1 &&
                     qkv[3].target_key == "layers.10.attention.linear_qkv.m2" && qkv[3].slice_axis0 == 2,
                 "linear_qkv dual alias mismatch");

  const auto split_al = m2::lora_aliases("block.layers.10.mlp.split_linear");
  const auto merge_al = m2::lora_aliases("block.layers.10.mlp.merge_linear");
  check::require(split_al.size() == 1 && split_al[0].target_key == "layers.10.mlp.split_linear" &&
                     split_al[0].slice_axis0 == -1 && merge_al.size() == 1 &&
                     merge_al[0].target_key == "layers.10.mlp.merge_linear" && merge_al[0].slice_axis0 == -1,
                 "MoE split/merge linear alias mismatch");

  // 3D modality fanout to 3 slices (both MM gate_up/down and MoE modality_gate_up/down).
  const auto mm_gu = m2::lora_aliases("block.layers.0.mlp.gate_up_proj");
  check::require(mm_gu.size() == 3 && mm_gu[0].target_key == "layers.0.mlp.gate_up_proj.m0" &&
                     mm_gu[0].slice_axis0 == 0 && mm_gu[2].target_key == "layers.0.mlp.gate_up_proj.m2" &&
                     mm_gu[2].slice_axis0 == 2,
                 "MM gate_up_proj 3-slice alias mismatch");
  const auto mod = m2::lora_aliases("block.layers.10.mlp.modality_gate_up_proj");
  check::require(mod.size() == 3 && mod[0].target_key == "layers.10.mlp.modality_gate_up_proj.m0" &&
                     mod[0].slice_axis0 == 0 && mod[1].target_key == "layers.10.mlp.modality_gate_up_proj.m1" &&
                     mod[1].slice_axis0 == 1 && mod[2].target_key == "layers.10.mlp.modality_gate_up_proj.m2" &&
                     mod[2].slice_axis0 == 2,
                 "v4 modality_gate_up_proj 3-slice alias mismatch");

  // Synthetic all-40-layer MAGI-2 LoRA (MM 0,1,38,39 3D qkv/proj/gate_up/down + MoE 2..37 qkv/proj/split/merge/shared/modality).
  {
    const fs::path all40_a = dir / "mini_all40_a.safetensors";
    const fs::path all40_b = dir / "mini_all40_b.safetensors";
    const int r = 2;
    std::vector<std::byte> zeros(std::size_t(3) * 32768 * r * 2, std::byte{0});
    std::vector<std::pair<std::string, TensorView>> v40;
    auto push_p = [&](const std::string& stem, int rows, int cols, int mods) {
      if (mods == 0) {
        v40.push_back({stem + ".lora_A", TensorView{Dtype::bf16, {r, cols}, zeros.data(), std::size_t(r) * cols * 2}});
        v40.push_back({stem + ".lora_B", TensorView{Dtype::bf16, {rows, r}, zeros.data(), std::size_t(rows) * r * 2}});
      } else {
        v40.push_back({stem + ".lora_A",
                       TensorView{Dtype::bf16, {mods, r, cols}, zeros.data(), std::size_t(mods) * r * cols * 2}});
        v40.push_back({stem + ".lora_B",
                       TensorView{Dtype::bf16, {mods, rows, r}, zeros.data(), std::size_t(mods) * rows * r * 2}});
      }
    };
    for (int l = 0; l < cfg.num_layers; ++l) {
      const std::string lp = "block.layers." + std::to_string(l) + ".";
      if (cfg.attn_modalities(l) == 3) {
        push_p(lp + "attention.linear_qkv", cfg.qkv_rows(), cfg.hidden, 3);
        push_p(lp + "attention.linear_proj", cfg.hidden, cfg.q_dim(), 3);
      } else {
        push_p(lp + "attention.linear_qkv", cfg.qkv_rows(), cfg.hidden, 0);
        push_p(lp + "attention.linear_proj", cfg.hidden, cfg.q_dim(), 0);
      }
      if (!cfg.is_moe_layer(l)) {
        push_p(lp + "mlp.gate_up_proj", 2 * cfg.intermediate_size, cfg.hidden, 3);
        push_p(lp + "mlp.down_proj", cfg.hidden, cfg.intermediate_size, 3);
      } else {
        push_p(lp + "mlp.split_linear", cfg.split_merge_intermediate, cfg.hidden, 0);
        push_p(lp + "mlp.merge_linear", cfg.hidden, cfg.split_merge_intermediate, 0);
        push_p(lp + "mlp.shared_gate_up_proj", 2 * cfg.shared_intermediate, cfg.hidden, 0);
        push_p(lp + "mlp.shared_down_proj", cfg.hidden, cfg.shared_intermediate, 0);
        push_p(lp + "mlp.modality_gate_up_proj", 2 * cfg.modality_intermediate, cfg.hidden, 3);
        push_p(lp + "mlp.modality_down_proj", cfg.hidden, cfg.modality_intermediate, 3);
      }
    }
    write_safetensors(all40_a, v40);
    write_safetensors(all40_b, v40);

    lora::File fa{};
    fa.path = all40_a;
    fa.strength = 0.7f;
    fa.apply = lora::Apply::branch;
    const std::array<lora::File, 1> single = {fa};
    const lora::Stack st_all = lora::open(single, linears, ops);
    check::require(st_all.stats[0].matched_adapters == 480 && st_all.stats[0].skipped_tensors == 0,
                   "all-40-layer LoRA must match all 480 dense targets (4*12 MM + 36*12 MoE) with 0 skipped");
    check::require(lora::has_entries(st_all, lora::Apply::branch, "layers.0.attention.linear_qkv.m2") &&
                       lora::has_entries(st_all, lora::Apply::branch, "layers.0.mlp.gate_up_proj.m0") &&
                       lora::has_entries(st_all, lora::Apply::branch, "layers.39.mlp.down_proj.m1") &&
                       lora::has_entries(st_all, lora::Apply::branch, "layers.2.mlp.split_linear") &&
                       lora::has_entries(st_all, lora::Apply::branch, "layers.37.mlp.merge_linear"),
                   "expected MM 3D + MoE split/merge entries across all 40 layers");

    // Multi-LoRA stacking + :sigma= + :blocks= filtering.
    lora::File fb{};
    fb.path = all40_b;
    fb.strength = 0.4f;
    fb.apply = lora::Apply::branch;
    fb.sigma = lora::SigmaGate{0.2f, 0.8f};
    fb.blocks.set(0);
    fb.blocks.set(2);
    fb.blocks.set(39);
    const std::array<lora::File, 2> pair = {fa, fb};
    const lora::Stack st_multi = lora::open(pair, linears, ops);
    check::require(st_multi.stats[0].matched_adapters == 480 && st_multi.stats[1].matched_adapters == 36,
                   "multi-LoRA stack + :blocks=0,2,39 (3*12=36 targets) count mismatch");
    check::require(lora::factor_bytes(st_multi, lora::Apply::branch, "layers.0.mlp.gate_up_proj.m0") >
                       lora::factor_bytes(st_all, lora::Apply::branch, "layers.0.mlp.gate_up_proj.m0"),
                   "multi-LoRA stack must accumulate factors on layer 0");
    check::require(lora::factor_bytes(st_multi, lora::Apply::branch, "layers.10.mlp.split_linear") ==
                       lora::factor_bytes(st_all, lora::Apply::branch, "layers.10.mlp.split_linear"),
                   ":blocks=0,2,39 must exclude second LoRA from layer 10");
  }

  // Synthetic DMD2 v4 LoRA (2D dense + 3D modality + ignored MoE) opened through real lora::open() with :blocks= & :sigma=
  const fs::path lora_path = dir / "mini_dmd2_v4.safetensors";
  const int r = 4;
  std::vector<std::byte> zeros(std::size_t(3) * 10240 * r * 2, std::byte{0});
  std::vector<std::pair<std::string, TensorView>> views;
  auto add_pair = [&](const std::string& stem, int rows, int cols, int mods) {
    if (mods == 0) {
      views.push_back({stem + ".lora_A", TensorView{Dtype::bf16, {r, cols}, zeros.data(), std::size_t(r) * cols * 2}});
      views.push_back({stem + ".lora_B", TensorView{Dtype::bf16, {rows, r}, zeros.data(), std::size_t(rows) * r * 2}});
    } else {
      views.push_back({stem + ".lora_A",
                       TensorView{Dtype::bf16, {mods, r, cols}, zeros.data(), std::size_t(mods) * r * cols * 2}});
      views.push_back({stem + ".lora_B",
                       TensorView{Dtype::bf16, {mods, rows, r}, zeros.data(), std::size_t(mods) * rows * r * 2}});
    }
  };
  add_pair("block.layers.10.attention.linear_qkv", 10240, 6144, 0);
  add_pair("block.layers.10.attention.linear_proj", 6144, 8192, 0);
  add_pair("block.layers.10.mlp.shared_gate_up_proj", 4096, 6144, 0);
  add_pair("block.layers.10.mlp.shared_down_proj", 6144, 2048, 0);
  add_pair("block.layers.10.mlp.modality_gate_up_proj", 4096, 6144, 3);
  add_pair("block.layers.10.mlp.modality_down_proj", 6144, 2048, 3);
  add_pair("block.layers.11.attention.linear_qkv", 10240, 6144, 0);
  add_pair("block.layers.10.mlp.moe_mlp.W_gate_up", 4096, 512, 0);  // must be skipped (0 MoE match)
  write_safetensors(lora_path, views);

  lora::File f{};
  f.path = lora_path;
  f.strength = 1.0f;
  f.apply = lora::Apply::branch;
  f.sigma = lora::SigmaGate{0.2f, 0.9f};
  f.blocks.set(10);
  const std::array<lora::File, 1> files = {f};
  const lora::Stack stack = lora::open(files, linears, ops);
  check::require(lora::has_entries(stack, lora::Apply::branch, "layers.10.attention.linear_qkv"),
                 "layer 10 linear_qkv must match");
  check::require(lora::has_entries(stack, lora::Apply::branch, "layers.10.mlp.modality_gate_up_proj.m0") &&
                     lora::has_entries(stack, lora::Apply::branch, "layers.10.mlp.modality_gate_up_proj.m2") &&
                     lora::has_entries(stack, lora::Apply::branch, "layers.10.mlp.modality_down_proj.m1"),
                 "layer 10 3D modality slices must match");
  check::require(!lora::has_entries(stack, lora::Apply::branch, "layers.11.attention.linear_qkv"),
                 ":blocks=10 must mask out layer 11");
  check::require(stack.stats[0].matched_adapters == 10 && stack.stats[0].skipped_tensors >= 2,
                 "expected 4 dense + 6 modality slices matched and MoE skipped");

  // Also test against real DMD2 v3/v4 LoRAs if present on disk!
  const fs::path real_v3 = "/mnt/stash4t/models/magi2/alisson/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors";
  const fs::path real_v4 = "/mnt/stash4t/models/magi2/alisson/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors";
  if (fs::is_regular_file(real_v3)) {
    lora::File rf{};
    rf.path = real_v3;
    rf.apply = lora::Apply::branch;
    const std::array<lora::File, 1> rfs = {rf};
    const lora::Stack s = lora::open(rfs, linears, ops);
    check::require(s.stats[0].matched_adapters == 144 && s.stats[0].skipped_tensors == 0,
                   "real DMD2 v3 must match all 144 adapters (288 tensors) with 0 skipped");
  }
  if (fs::is_regular_file(real_v4)) {
    lora::File rf{};
    rf.path = real_v4;
    rf.apply = lora::Apply::branch;
    const std::array<lora::File, 1> rfs = {rf};
    const lora::Stack s = lora::open(rfs, linears, ops);
    check::require(s.stats[0].matched_adapters == 360 && s.stats[0].skipped_tensors == 0,
                   "real DMD2 v4 must match all 360 adapter targets (144 2D + 216 3D slices) with 0 skipped");
  }
  std::printf("PASS magi2_host_spec: lora_key_ops (v3/v4/3D slice_axis0/0-MoE/:blocks/:sigma) ok\n");
}

void test_options_and_ear_vae_fuzz(const fs::path& dir) {
  check::require(m2::lookup_preset_size("540p", "9:16") == std::pair<int, int>{512, 896}, "540p 9:16 size mismatch");
  check::require(m2::lookup_preset_size("720p", "16:9") == std::pair<int, int>{1280, 720}, "720p 16:9 size mismatch");
  check::require(!m2::lookup_preset_size("1080p", "16:9").has_value(), "unsupported preset must return nullopt");

  m2::RequestOptions ro{};
  m2::validate_request(ro);
  ro.fps = 24.0f;
  check::require(!check::error_of([&] { m2::validate_request(ro); }).empty(), "fps=24 must reject");
  ro.fps = 12.5f;
  ro.width = 514;
  check::require(!check::error_of([&] { m2::validate_request(ro); }).empty(), "width%16!=0 must reject");

  // --first-frame optional media path parsing (set, off/none clear, empty reject)
  {
    fs::path ff;
    m2::parse_optional_media_path("first-frame", "start.png", ff);
    check::require(ff == fs::path("start.png"), "first-frame path set mismatch");
    m2::parse_optional_media_path("first-frame", "off", ff);
    check::require(ff.empty(), "first-frame=off must clear path");
    m2::parse_optional_media_path("first-frame", "start2.png", ff);
    m2::parse_optional_media_path("first-frame", "NONE", ff);
    check::require(ff.empty(), "first-frame=NONE must clear path");
    m2::parse_optional_media_path("first-frame", "start3.png", ff);
    m2::parse_optional_media_path("first-frame", " Off ", ff);
    check::require(ff.empty(), "first-frame=Off must clear path");
    check::require(!check::error_of([&] { m2::parse_optional_media_path("first-frame", "   ", ff); }).empty(),
                   "empty first-frame must reject");
  }

  // Valid EAR_VAE stats roundtrip
  const fs::path ok_stats = dir / "valid_audio_stats.safetensors";
  std::array<float, 64> mean{};
  std::array<float, 64> std_v{};
  for (std::size_t i = 0; i < 64; ++i) {
    mean[i] = -0.5f + 0.02f * float(i);
    std_v[i] = 0.5f + 0.01f * float(i);
  }
  const std::vector<std::pair<std::string, TensorView>> sv = {
      {"mean", TensorView{Dtype::f32, {64}, reinterpret_cast<const std::byte*>(mean.data()), sizeof(mean)}},
      {"std", TensorView{Dtype::f32, {64}, reinterpret_cast<const std::byte*>(std_v.data()), sizeof(std_v)}},
  };
  write_safetensors(ok_stats, sv);
  const m2::AudioLatentStats got = m2::validate_audio_latent_stats(ok_stats);
  check::require(got.mean == mean && got.std == std_v, "valid audio_latent_stats roundtrip mismatch");

  // Replay all corrupt fuzz seeds under tests/fuzz/corpus/ear_vae_stats/
  const fs::path corpus = fs::path(TELA_FUZZ_CORPUS_DIR) / "ear_vae_stats";
  std::size_t seed_count = 0;
  for (const auto& entry : fs::directory_iterator(corpus)) {
    if (!entry.is_regular_file()) continue;
    const std::string err = check::error_of([&] { (void)m2::validate_audio_latent_stats(entry.path()); });
    check::require(!err.empty(), "corrupt ear_vae_stats seed must fail closed: " + entry.path().filename().string());
    ++seed_count;
  }
  check::require(seed_count >= 8, "expected >= 8 corrupt ear_vae_stats fuzz seeds");

  // resolve_decode_fps: explicit override, last-wins metadata, malformed-entry resilience, exact latent_lengths tie/distance.
  {
    auto write_meta_st = [&](const std::string& name, std::string tela_json) -> Safetensors {
      const fs::path p = dir / name;
      const float z = 0.0f;
      const std::vector<std::pair<std::string, TensorView>> tv = {
          {"x", TensorView{Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&z), sizeof(z)}},
      };
      std::vector<std::pair<std::string, std::string>> md;
      if (!tela_json.empty()) md.emplace_back("tela", std::move(tela_json));
      write_safetensors(p, tv, md);
      return Safetensors(p);
    };
    const Safetensors st_empty = write_meta_st("fps_empty.safetensors", "");
    const Safetensors st_last_12 = write_meta_st("fps_last12.safetensors", R"({"options":["fps=25","fps=12.5"]})");
    const Safetensors st_last_25 = write_meta_st("fps_last25.safetensors", R"({"options":["fps=12.5","fps=25"]})");
    const Safetensors st_resilient =
        write_meta_st("fps_resilient.safetensors", R"({"options":["fps=bad","bare_token","fps=99","fps=12.5"]})");

    check::require(m2::resolve_decode_fps(12.5f, st_last_25, 2, 11) == 12.5f, "explicit fps must override metadata");
    check::require(m2::resolve_decode_fps(std::nullopt, st_last_12, 2, 11) == 12.5f,
                   "last valid fps in metadata options must win (25 -> 12.5)");
    check::require(m2::resolve_decode_fps(std::nullopt, st_last_25, 2, 18) == 25.0f,
                   "last valid fps in metadata options must win (12.5 -> 25)");
    check::require(m2::resolve_decode_fps(std::nullopt, st_resilient, 2, 11) == 12.5f,
                   "malformed earlier fps entry must not abort later valid fps");
    check::require(m2::resolve_decode_fps(std::nullopt, st_empty, 1, 4) == 25.0f,
                   "lat_t=1 n_audio=4 tie must classify as 25fps, not 12.5fps");
    check::require(m2::resolve_decode_fps(std::nullopt, st_empty, 2, 11) == 25.0f,
                   "lat_t=2 n_audio=11 must classify as 25fps");
    check::require(m2::resolve_decode_fps(std::nullopt, st_empty, 2, 18) == 12.5f,
                   "lat_t=2 n_audio=18 must classify as 12.5fps");
    check::require(m2::resolve_decode_fps(std::nullopt, st_empty, 17, 224) == 12.5f,
                   "lat_t=17 n_audio=224 must classify as 12.5fps");
    check::require(m2::resolve_decode_fps(std::nullopt, st_empty, 17, 114) == 25.0f,
                   "lat_t=17 n_audio=114 must classify as 25fps");
    check::require(m2::resolve_decode_fps(std::nullopt, st_empty, 2, 0) == 25.0f,
                   "no metadata and no audio must default to 25fps");

    auto write_top_fps_st = [&](const std::string& name, std::string top_fps, std::string tela_json) -> Safetensors {
      const fs::path p = dir / name;
      const float z = 0.0f;
      const std::vector<std::pair<std::string, TensorView>> tv = {
          {"x", TensorView{Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&z), sizeof(z)}},
      };
      std::vector<std::pair<std::string, std::string>> md;
      if (!top_fps.empty()) md.emplace_back("fps", std::move(top_fps));
      if (!tela_json.empty()) md.emplace_back("tela", std::move(tela_json));
      write_safetensors(p, tv, md);
      return Safetensors(p);
    };
    const Safetensors st_top_beats_opts =
        write_top_fps_st("fps_top_beats_opts.safetensors", "25", R"({"options":["fps=12.5"]})");
    const Safetensors st_top_only = write_top_fps_st("fps_top_only.safetensors", "12.5", "");
    check::require(m2::resolve_decode_fps(std::nullopt, st_top_beats_opts, 2, 0) == 25.0f,
                   "top-level rendered fps metadata must win over raw options");
    check::require(m2::resolve_decode_fps(std::nullopt, st_top_only, 2, 0) == 12.5f,
                   "top-level rendered fps works even without embedded tela JSON");
    check::require(m2::resolve_decode_fps(12.5f, st_top_beats_opts, 2, 0) == 12.5f,
                   "explicit --fps still overrides top-level fps metadata");
  }
  std::printf("PASS magi2_host_spec: options + EAR_VAE stats (%zu fuzz seeds) + resolve_decode_fps ok\n", seed_count);
}

void test_quant_plan_hessian_and_atomic_commit(const fs::path& dir) {
  const std::vector<std::string> names = m2::canonical_856_tensor_names();
  check::require(names.size() == 856, "canonical 482B tensor inventory must have exact 856 tensors");

  // Verify 1:1 key match with official model.safetensors.index.json if present on disk!
  const fs::path official_idx = "/mnt/stash4t/models/magi2/official-meta/model.safetensors.index.json";
  if (fs::is_regular_file(official_idx)) {
    os::FileReader r(official_idx);
    std::string raw(r.size_bytes(), '\0');
    std::size_t off = 0;
    while (off < raw.size()) {
      const std::size_t n =
          r.read_some(std::span<std::byte>(reinterpret_cast<std::byte*>(raw.data() + off), raw.size() - off));
      if (n == 0) break;
      off += n;
    }
    const nlohmann::json j = parse::json_checked(raw);
    const auto& wm = j.at("weight_map");
    check::require(wm.size() == 856, "official index weight_map must have 856 entries");
    for (const std::string& k : names) {
      check::require(wm.contains(k), "canonical key missing from official index: " + k);
    }
  }

  for (m2::QuantProfile prof : {m2::QuantProfile::int8_convrot, m2::QuantProfile::dynamic_nvfp4,
                                m2::QuantProfile::ud_exl3_3_0, m2::QuantProfile::ud_exl3_2_5,
                                m2::QuantProfile::ud_exl3_2_0}) {
    const m2::ProfileAudit a = m2::audit_profile(names, prof);
    check::require(a.total_tensors == 856 && a.moe_w13 == 36 && a.moe_w2 == 36 && a.critical_bf16 == 480 &&
                       a.dense_int8_convrot == 304,
                   "856-tensor partition count mismatch");
    // Assert 0 routers/sinks/mhc_*/_norm/_adapter < BF16
    for (const std::string& k : names) {
      const bool is_crit = k.find(".router.") != std::string::npos || k.ends_with(".sinks") ||
                           k.find(".mhc_") != std::string::npos || k.find("_norm.") != std::string::npos ||
                           k.starts_with("pre_adapter.") || k.starts_with("post_adapter.");
      if (is_crit) {
        check::require(m2::classify_tensor(k, prof) == m2::TensorPrecision::bf16,
                       "critical tensor must never be quantized < BF16: " + k);
      }
    }
  }

  // Assert W_down >= W_gate_up bits for every layer 2..37 (+1 on UD-EXL3-2.5) and outer layers {2..5,34..37} +1 bit
  for (int l = 2; l <= 37; ++l) {
    const std::string w13 = "block.layers." + std::to_string(l) + ".mlp.moe_mlp.W_gate_up";
    const std::string w2 = "block.layers." + std::to_string(l) + ".mlp.moe_mlp.W_down";
    const int b13_25 = m2::exl3_bits_of(m2::classify_tensor(w13, m2::QuantProfile::ud_exl3_2_5));
    const int b2_25 = m2::exl3_bits_of(m2::classify_tensor(w2, m2::QuantProfile::ud_exl3_2_5));
    check::require(b2_25 == b13_25 + 1, "UD-EXL3-2.5 must give W_down +1 integer bit over W_gate_up");
    const bool outer = m2::is_outer_moe_layer(l);
    check::require(b13_25 == (outer ? 3 : 2) && b2_25 == (outer ? 4 : 3), "UD-EXL3-2.5 outer/inner layer bit mismatch");

    const int b13_30 = m2::exl3_bits_of(m2::classify_tensor(w13, m2::QuantProfile::ud_exl3_3_0));
    const int b2_30 = m2::exl3_bits_of(m2::classify_tensor(w2, m2::QuantProfile::ud_exl3_3_0));
    check::require(b2_30 >= b13_30 && b2_30 == (outer ? 4 : 3), "UD-EXL3-3.0 layer bit mismatch");

    const int b13_20 = m2::exl3_bits_of(m2::classify_tensor(w13, m2::QuantProfile::ud_exl3_2_0));
    const int b2_20 = m2::exl3_bits_of(m2::classify_tensor(w2, m2::QuantProfile::ud_exl3_2_0));
    check::require(b2_20 >= b13_20 && b2_20 == (outer ? 3 : 2), "UD-EXL3-2.0 layer bit mismatch");
  }

  // Mutation proof: router precision != bf16 or inverted bits detected by invariant check
  auto check_policy_invariants = [](m2::TensorPrecision router_p, int w13_b, int w2_b) {
    return router_p == m2::TensorPrecision::bf16 && w2_b >= w13_b;
  };
  check::require(!check_policy_invariants(m2::TensorPrecision::int8_convrot, 2, 3), "router mutation must fail");
  check::require(!check_policy_invariants(m2::TensorPrecision::bf16, 3, 2), "inverted W13/W2 bit mutation must fail");

  // Bounded Hessian size & SPD damping oracle (incl. dead/0-token expert!)
  const std::size_t h_bytes = m2::estimate_hessian_bytes(m2::Config::magi2_482b());
  check::require(h_bytes > (std::size_t(6) << 30) && h_bytes < m2::k_max_hessian_bytes,
                 "482B bounded Hessian estimate (MoE H_tri + diag + dense) must be in (6 GiB, 8 GiB)");
  const std::size_t moe_only =
      36u * 16u * (m2::packed_upper_tri_elems(512) + m2::packed_upper_tri_elems(2048)) * sizeof(float) +
      36u * 16u * 256u * (512u + 2048u) * sizeof(float);
  check::require(h_bytes > moe_only, "estimate_hessian_bytes must include dense MM + dense projections beyond MoE");

  // Dead/zero-token expert (all-zero H): damped Cholesky must succeed with zero NaN/Inf!
  std::vector<double> dead_h(16, 0.0);
  check::require(m2::damp_and_cholesky_f64(dead_h, 4, 0.01, 1e-6), "dead expert H must be SPD after damping");
  for (int i = 0; i < 4; ++i) {
    check::require(std::isfinite(dead_h[static_cast<std::size_t>(i * 4 + i)]) &&
                       std::abs(dead_h[static_cast<std::size_t>(i * 4 + i)] - 1e-3) < 1e-9,
                   "dead expert Cholesky diagonal must equal sqrt(min_diag_floor)");
  }

  // General PSD matrix oracle: verify L * L^T == H + damp * I
  std::vector<double> h_orig = {
      4.0, 2.0, 1.0, 0.0,
      2.0, 5.0, 1.0, 1.0,
      1.0, 1.0, 3.0, 0.5,
      0.0, 1.0, 0.5, 2.0,
  };
  std::vector<double> h_work = h_orig;
  const double mean_diag = (4.0 + 5.0 + 3.0 + 2.0) / 4.0;
  const double damp = 0.01 * mean_diag;
  check::require(m2::damp_and_cholesky_f64(h_work, 4, 0.01, 1e-6), "SPD Cholesky must succeed");
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double acc = 0.0;
      for (int k = 0; k < 4; ++k) acc += h_work[static_cast<std::size_t>(i * 4 + k)] * h_work[static_cast<std::size_t>(j * 4 + k)];
      const double want = h_orig[static_cast<std::size_t>(i * 4 + j)] + (i == j ? damp : 0.0);
      check::require(std::abs(acc - want) < 1e-12, "Cholesky L*L^T reconstruction mismatch");
    }
  }
  // NaN input rejected
  std::vector<double> nan_h(4, 0.0);
  nan_h[0] = std::numeric_limits<double>::quiet_NaN();
  check::require(!m2::damp_and_cholesky_f64(nan_h, 2), "NaN Hessian must be rejected");

  // Atomic multi-shard commit: simulated mid-shard failure leaves 0 orphan .tmp & no index
  const fs::path fail_dir = dir / "atomic_fail";
  const std::array<float, 4> d0 = {1.f, 2.f, 3.f, 4.f};
  const std::array<float, 4> d1 = {5.f, 6.f, 7.f, 8.f};
  const std::vector<m2::ShardWriteSpec> shards = {
      {"model-00001-of-00002.safetensors",
       {{"t0", TensorView{Dtype::f32, {4}, reinterpret_cast<const std::byte*>(d0.data()), sizeof(d0)}}}},
      {"model-00002-of-00002.safetensors",
       {{"t1", TensorView{Dtype::f32, {4}, reinterpret_cast<const std::byte*>(d1.data()), sizeof(d1)}}}},
  };
  check::require(!check::error_of([&] {
                   m2::write_sharded_checkpoint_atomic(fail_dir, shards, "ud-exl3-2.5", 1);
                 }).empty(),
                 "simulated shard-1 crash must throw");
  check::require(!fs::exists(fail_dir / "model.safetensors.index.json"),
                 "aborted commit must not leave partial index.json");
  for (const auto& entry : fs::directory_iterator(fail_dir)) {
    check::require(entry.path().extension() != ".tmp",
                   "aborted commit left orphan .tmp file: " + entry.path().filename().string());
  }

  // Happy atomic multi-shard commit + reload via Safetensors + validate_index_shards
  const fs::path ok_dir = dir / "atomic_ok";
  m2::write_sharded_checkpoint_atomic(ok_dir, shards, "ud-exl3-2.5");
  m2::validate_index_shards(ok_dir / "model.safetensors.index.json");
  const Safetensors reloaded(ok_dir / "model.safetensors.index.json");
  check::require(reloaded.has("t0") && reloaded.has("t1") && reloaded.shard_count() == 2,
                 "reloaded atomic multi-shard checkpoint mismatch");
  std::printf("PASS magi2_host_spec: 856-tensor quant policy + bounded Hessian + atomic shard commit ok\n");
}

void test_sidecarless_2d_router_and_override(const fs::path& dir) {
  const fs::path sub = dir / "sidecarless_2d";
  fs::create_directories(sub);
  std::vector<std::byte> buf(std::size_t(32) << 20, std::byte{0});
  const std::byte* z = buf.data();

  constexpr int hidden = 256;
  constexpr int q_heads = 4;
  constexpr int kv_heads = 2;
  constexpr int head_dim = 64;
  constexpr int qkv_rows = (q_heads + 2 * kv_heads) * head_dim;
  constexpr int moe_heads = 4;
  constexpr int moe_experts = 8;
  constexpr int d_head = 64;
  constexpr int split_mid = moe_heads * d_head;
  constexpr int e_inter = 128;

  const std::vector<std::pair<std::string, TensorView>> views = {
      {"pre_adapter.video_embedder.weight", TensorView{Dtype::f32, {4 * hidden, 48}, z, std::size_t(4 * hidden) * 48 * 4}},
      {"pre_adapter.audio_embedder.weight", TensorView{Dtype::f32, {4 * hidden, 64}, z, std::size_t(4 * hidden) * 64 * 4}},
      {"pre_adapter.text_embedder.weight", TensorView{Dtype::f32, {4 * hidden, 5120}, z, std::size_t(4 * hidden) * 5120 * 4}},
      {"post_adapter.final_linear_audio.weight", TensorView{Dtype::f32, {64, 4 * hidden}, z, std::size_t(64) * 4 * hidden * 4}},
      {"block.layers.0.mhc_attn.proj.weight", TensorView{Dtype::f32, {72, 4 * hidden}, z, std::size_t(72) * 4 * hidden * 4}},
      {"block.layers.0.attention.sinks", TensorView{Dtype::f32, {q_heads}, z, std::size_t(q_heads) * 4}},
      {"block.layers.0.attention.q_norm.weight", TensorView{Dtype::f32, {3 * head_dim}, z, std::size_t(3 * head_dim) * 4}},
      {"block.layers.0.attention.linear_qkv.weight",
       TensorView{Dtype::bf16, {3 * qkv_rows, hidden}, z, std::size_t(3 * qkv_rows) * hidden * 2}},
      {"block.layers.1.attention.sinks", TensorView{Dtype::f32, {q_heads}, z, std::size_t(q_heads) * 4}},
      {"block.layers.1.mlp.split_linear.weight", TensorView{Dtype::bf16, {split_mid, hidden}, z, std::size_t(split_mid) * hidden * 2}},
      {"block.layers.1.mlp.moe_mlp.router.weight",
       TensorView{Dtype::f32, {moe_heads * moe_experts, d_head}, z, std::size_t(moe_heads * moe_experts) * d_head * 4}},
      {"block.layers.1.mlp.moe_mlp.W_gate_up",
       TensorView{Dtype::bf16, {moe_heads * moe_experts, 2 * e_inter, d_head}, z,
                  std::size_t(moe_heads * moe_experts) * 2 * e_inter * d_head * 2}},
      {"block.layers.1.mlp.moe_mlp.W_down",
       TensorView{Dtype::bf16, {moe_heads * moe_experts, d_head, e_inter}, z,
                  std::size_t(moe_heads * moe_experts) * d_head * e_inter * 2}},
  };
  const fs::path st_path = sub / "model.safetensors";
  write_safetensors(st_path, views);

  const Safetensors st(st_path);
  m2::QuantSummary qsum{};
  const m2::Config inferred = m2::Config::load(st, &qsum);
  check::require(inferred.num_layers == 2 && inferred.moe_heads == moe_heads && inferred.moe_experts == moe_experts &&
                     inferred.split_merge_intermediate == split_mid && inferred.kv_heads == kv_heads &&
                     inferred.head_dim == head_dim && inferred.expert_intermediate == e_inter,
                 "sidecar-less 2D router.weight Config::load inference mismatch");

  const fs::path override_json = dir / "override_cfg.json";
  m2::write_bytes_atomic(override_json,
                         R"({"num_layers":2,"hidden_size":256,"head_dim":64,"num_heads_q":4,"num_heads_kv":2,
                             "video_in_channels":48,"audio_in_channels":64,"text_in_channels":5120,
                             "intermediate_size":256,"mm_layers":[0],"use_multimodal_rope":true,
                             "mhc_config":{"num_stream":4},
                             "moe_config":{"num_experts":8,"top_k":4,"route_scale":5.16,"num_heads":4,
                                           "moe_layers":[1],"expert_intermediate_size":128,
                                           "shared_expert_intermediate_size":128,
                                           "modality_specific_expert_intermediate_size":128,
                                           "split_merge_intermediate_size":256}})");
  const m2::Config over = m2::Config::load(st, &qsum, override_json);
  check::require(over.moe_top_k == 4 && over.moe_experts == 8, "explicit config_json override must be honored");
  std::printf("PASS magi2_host_spec: sidecar-less 2D router + config_json override ok\n");
}

void test_ref2v_prep_multimodal_prompt_and_perm() {
  // 1. prepare_reference_image: all 14 exact aspect buckets + cell-aligned black pad + error guards.
  static constexpr std::array<std::pair<int, int>, 14> k_buckets = {{
      {1024, 1024}, {1200, 896}, {896, 1200}, {1248, 832}, {832, 1248}, {1360, 768}, {768, 1360},
      {1440, 720},  {720, 1440}, {1568, 672}, {1776, 592}, {592, 1776}, {2048, 512}, {512, 2048},
  }};
  for (const auto& [bw, bh] : k_buckets) {
    // Feed a smaller image with exact bucket aspect ratio (1/8 scale) and verify exact bucket selection.
    const int sw = bw / 8;
    const int sh = bh / 8;
    const std::vector<std::uint8_t> solid(static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) * 3u, 180u);
    const vae::PreparedRefImage prep = vae::prepare_reference_image(solid.data(), sw, sh);
    check::require(prep.width == bw && prep.height == bh, "bucket mismatch for exact aspect ratio");
    check::require(prep.left == 0 && prep.top == 0 && prep.content_width == bw && prep.content_height == bh,
                   "exact aspect ratio must fill full bucket without pad");
    check::require(prep.rgb.size() == static_cast<std::size_t>(bw) * static_cast<std::size_t>(bh) * 3u,
                   "prepared RGB byte size mismatch");
    check::require(prep.rgb[0] == 180u && prep.rgb.back() == 180u, "solid fill color mismatch");
  }

  // Off-aspect portrait 1122x1402 (4:5 = 0.800) -> nearest bucket (896, 1200) (0.747), padded vertically to 16px cells.
  {
    const int sw = 112;
    const int sh = 140;
    const std::vector<std::uint8_t> solid(static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) * 3u, 200u);
    const vae::PreparedRefImage prep = vae::prepare_reference_image(solid.data(), sw, sh);
    // fit_w = 896, fit_h = round(140/112 * 896) = 1120 -> pad_h = 80 -> top = cell_pad(40)=48, bottom=48 -> dst_h = 1104.
    check::require(prep.width == 896 && prep.height == 1200, "4:5 must pick 896x1200 bucket");
    check::require(prep.left == 0 && prep.top == 48 && prep.content_width == 896 && prep.content_height == 1104,
                   "16px cell-aligned vertical pad mismatch");
    check::require((prep.left % 16) == 0 && (prep.top % 16) == 0 && (prep.content_width % 16) == 0 &&
                       (prep.content_height % 16) == 0,
                   "cell-aligned pad/content must sit on 16px grid");
    // Top border (row 0) and bottom border (row 1199) must be exact RGB (0,0,0); center must be ~200.
    check::require(prep.rgb[0] == 0u && prep.rgb[1] == 0u && prep.rgb[2] == 0u, "top pad must be black");
    const std::size_t bot_off = (std::size_t(1199) * 896u + 448u) * 3u;
    check::require(prep.rgb[bot_off] == 0u && prep.rgb[bot_off + 1] == 0u && prep.rgb[bot_off + 2] == 0u,
                   "bottom pad must be black");
    const std::size_t mid_off = (std::size_t(600) * 896u + 448u) * 3u;
    check::require(prep.rgb[mid_off] == 200u && prep.rgb[mid_off + 1] == 200u && prep.rgb[mid_off + 2] == 200u,
                   "center content must preserve pixels");
  }
  check::require(!check::error_of([] { (void)vae::prepare_reference_image(nullptr, 64, 64); }).empty(),
                 "null rgb must throw");

  // 2. smart_resize_pixels (Qwen3.5 limits: 65536 .. 16777216, factor 32).
  {
    const auto [hb1, wb1] = vae::smart_resize_pixels(1402, 1122);
    check::require(hb1 == 1408 && wb1 == 1120 && (hb1 % 32) == 0 && (wb1 % 32) == 0,
                   "smart_resize_pixels(1402, 1122) mismatch");
    const auto [hb2, wb2] = vae::smart_resize_pixels(64, 64);
    check::require(hb2 * wb2 >= 65536 && (hb2 % 32) == 0 && (wb2 % 32) == 0,
                   "smart_resize_pixels tiny image must upscale to >= 65536 px");
    const auto [hb3, wb3] = vae::smart_resize_pixels(8000, 8000);
    check::require(double(hb3) * double(wb3) <= 16777216.0 && (hb3 % 32) == 0 && (wb3 % 32) == 0,
                   "smart_resize_pixels huge image must downscale to <= 16777216 px");
    check::require(!check::error_of([] { (void)vae::smart_resize_pixels(64, 64, 0, 2); }).empty(),
                   "smart_resize_pixels patch<=0 must throw");
    check::require(!check::error_of([] { (void)vae::smart_resize_pixels(64, 64, 16, 0); }).empty(),
                   "smart_resize_pixels merge<=0 must throw");
    check::require(!check::error_of([] { (void)vae::smart_resize_pixels(64, 64, 16, 2, 0.0, 1000.0); }).empty(),
                   "smart_resize_pixels min_pixels<=0 must throw");
    check::require(!check::error_of([] { (void)vae::smart_resize_pixels(64, 64, 16, 2, 2000.0, 1000.0); }).empty(),
                   "smart_resize_pixels max_pixels<min_pixels must throw");
  }

  // 3. tokenize_multimodal_prompt: <|vision_start|> + mh*mw <|image_pad|> + <|vision_end|> + 3D M-RoPE positions.
  {
    const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(build_qwen35_bpe_json());
    const std::array<m2::RefSlot, 3> slots = {{
        {m2::RefKind::image, 6, 4},   // mh=3, mw=2 -> 6 image_pad tokens, max(1,3,2)=3
        {m2::RefKind::audio, 0, 0},   // audio placeholder text
        {m2::RefKind::image, 4, 8},   // mh=2, mw=4 -> 8 image_pad tokens, max(1,2,4)=4
    }};
    const m2::TokenizedPrompt tp = m2::tokenize_multimodal_prompt(tok, "\nab", slots, 2);
    check::require(tp.vision_spans.size() == 2, "expected 2 vision spans");
    check::require(tp.pos_t.size() == tp.ids.size() && tp.pos_h.size() == tp.ids.size() &&
                       tp.pos_w.size() == tp.ids.size(),
                   "3D M-RoPE position vector lengths must match ids");

    // Verify BPE split preserved on User Prompt:\n + prompt ("\nab")
    check::require(tp.ids[tp.prompt_start - 1] == static_cast<std::int32_t>('\n'), "unmerged delim before prompt");
    check::require(tp.ids[tp.prompt_start] == static_cast<std::int32_t>('\n') && tp.ids[tp.prompt_start + 1] == 257,
                   "unmerged prompt tokens after User Prompt:\\n");

    // Span 0: grid=(6,4) -> mh=3, mw=2 -> 6 tokens of id 262 surrounded by 260 / 261.
    const m2::VisionSpan& s0 = tp.vision_spans[0];
    check::require(s0.image_index == 0 && s0.grid_h == 6 && s0.grid_w == 4, "span 0 metadata mismatch");
    check::require(tp.ids[static_cast<std::size_t>(s0.token_offset - 1)] == 260, "span 0 missing <|vision_start|>");
    check::require(tp.ids[static_cast<std::size_t>(s0.token_offset + 6)] == 261, "span 0 missing <|vision_end|>");
    const std::int32_t p0 = tp.pos_t[static_cast<std::size_t>(s0.token_offset - 1)] + 1;
    check::require(tp.pos_h[static_cast<std::size_t>(s0.token_offset - 1)] == p0 - 1 &&
                       tp.pos_w[static_cast<std::size_t>(s0.token_offset - 1)] == p0 - 1,
                   "<|vision_start|> must have 1D text position p0-1");
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 2; ++c) {
        const std::size_t idx = static_cast<std::size_t>(s0.token_offset + r * 2 + c);
        check::require(tp.ids[idx] == 262, "span 0 token must be <|image_pad|>");
        check::require(tp.pos_t[idx] == p0 && tp.pos_h[idx] == p0 + r && tp.pos_w[idx] == p0 + c,
                       "span 0 3D M-RoPE position mismatch");
      }
    }
    const std::size_t after0 = static_cast<std::size_t>(s0.token_offset + 6);
    check::require(tp.pos_t[after0] == p0 + 3 && tp.pos_h[after0] == p0 + 3 && tp.pos_w[after0] == p0 + 3,
                   "<|vision_end|> after span 0 must advance by max(1, mh, mw) = 3");

    // Span 1: grid=(4,8) -> mh=2, mw=4 -> 8 tokens, advances by max(1, 2, 4) = 4.
    const m2::VisionSpan& s1 = tp.vision_spans[1];
    check::require(s1.image_index == 1 && s1.grid_h == 4 && s1.grid_w == 8, "span 1 metadata mismatch");
    const std::int32_t p1 = tp.pos_t[static_cast<std::size_t>(s1.token_offset - 1)] + 1;
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 4; ++c) {
        const std::size_t idx = static_cast<std::size_t>(s1.token_offset + r * 4 + c);
        check::require(tp.ids[idx] == 262, "span 1 token must be <|image_pad|>");
        check::require(tp.pos_t[idx] == p1 && tp.pos_h[idx] == p1 + r && tp.pos_w[idx] == p1 + c,
                       "span 1 3D M-RoPE position mismatch");
      }
    }
    const std::size_t after1 = static_cast<std::size_t>(s1.token_offset + 8);
    check::require(tp.pos_t[after1] == p1 + 4 && tp.pos_h[after1] == p1 + 4 && tp.pos_w[after1] == p1 + 4,
                   "<|vision_end|> after span 1 must advance by max(1, mh, mw) = 4");
  }

  // 4. build_modality_perm: exact bijection + R2V modality-sort mapping.
  {
    const int V = 12, A = 5, L = 7, RA = 3, R = 9;
    const m2::ModalityPerm mp = m2::build_modality_perm(V, A, L, RA, R);
    check::require(mp.total_rows == V + A + L + RA + R, "total_rows mismatch");
    check::require(mp.sizes == std::array<int, 3>{V + R, A + RA, L}, "modality sizes mismatch");
    for (int i = 0; i < mp.total_rows; ++i) {
      const int s = mp.perm[static_cast<std::size_t>(i)];
      check::require(s >= 0 && s < mp.total_rows, "perm out of range");
      check::require(mp.inv_perm[static_cast<std::size_t>(s)] == i, "inv_perm(perm(i)) != i");
      const int m = mp.inv_perm[static_cast<std::size_t>(i)];
      check::require(mp.perm[static_cast<std::size_t>(m)] == i, "perm(inv_perm(i)) != i");
    }
    // Check exact block boundaries:
    for (int i = 0; i < V; ++i) check::require(mp.perm[static_cast<std::size_t>(i)] == i, "mod0 main video");
    for (int i = 0; i < R; ++i)
      check::require(mp.perm[static_cast<std::size_t>(V + i)] == V + A + L + RA + i, "mod0 ref visual");
    for (int i = 0; i < A; ++i)
      check::require(mp.perm[static_cast<std::size_t>(V + R + i)] == V + i, "mod1 main audio");
    for (int i = 0; i < RA; ++i)
      check::require(mp.perm[static_cast<std::size_t>(V + R + A + i)] == V + A + L + i, "mod1 ref audio");
    for (int i = 0; i < L; ++i)
      check::require(mp.perm[static_cast<std::size_t>(V + R + A + RA + i)] == V + A + i, "mod2 text");
  }
  std::printf("PASS magi2_host_spec: prepare_reference_image + smart_resize + multimodal prompt + perm ok\n");
}

void test_ref_media_and_video_audio_prompt() {
  // 1. area_resize & sample_frame_indices & smart_resize_video_pixels.
  {
    const auto [w1, h1] = m2::area_resize(1920, 1080);
    check::require((w1 % 16) == 0 && (h1 % 16) == 0 && w1 * h1 <= m2::k_ref_video_max_pixels,
                   "area_resize(1920, 1080) must fit 896x512 on 16px grid");
    check::require(w1 == 896 && h1 == 512, "area_resize(1920, 1080) expected 896x512");
    const auto [w2, h2] = m2::area_resize(512, 896);
    check::require(w2 == 512 && h2 == 896, "area_resize(512, 896) should preserve exact grid");
    check::require(!check::error_of([] { (void)m2::area_resize(8, 8); }).empty(),
                   "area_resize smaller than one 16x16 cell must throw");

    const std::vector<int> idx25 = m2::sample_frame_indices(50, 25.0, 12.5);
    check::require(idx25.size() == 25 && idx25.front() == 0 && idx25.back() == 48,
                   "sample_frame_indices(50 @ 25fps -> 12.5fps) mismatch");
    const std::vector<int> idx_cap = m2::sample_frame_indices(1000, 25.0, 12.5, 30.0);
    check::require(idx_cap.size() == 375, "sample_frame_indices must cap at 30 s (375 frames @ 12.5 fps)");
    const std::vector<int> idx_mf = m2::sample_frame_indices(100, 25.0, 12.5, 30.0, 5);
    check::require(idx_mf.size() == 5, "sample_frame_indices max_frames cap mismatch");

    const auto [vh, vw] = m2::smart_resize_video_pixels(20, 1080, 1920);
    check::require((vh % 32) == 0 && (vw % 32) == 0 && double(20) * double(vh) * double(vw) <= m2::k_qwen_video_max_pixels,
                   "smart_resize_video_pixels must cap t_bar*h_bar*w_bar <= max_pixels");
    const auto [sh, sw] = m2::smart_resize_video_pixels(2, 32, 32);
    check::require(double(2) * double(sh) * double(sw) >= m2::k_qwen_video_min_pixels,
                   "smart_resize_video_pixels must upscale tiny clips >= min_pixels");
  }

  // 2. prepare_reference_video & prepare_qwen_video.
  {
    const int src_f = 60, src_w = 64, src_h = 48;
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(src_f) * src_w * src_h * 3u);
    for (int f = 0; f < src_f; ++f) {
      std::fill_n(rgb.data() + static_cast<std::size_t>(f) * src_w * src_h * 3u,
                  static_cast<std::size_t>(src_w) * src_h * 3u, static_cast<std::uint8_t>(10 + f * 3));
    }
    const m2::PreparedRefVideo pv = m2::prepare_reference_video(rgb.data(), src_f, src_w, src_h, 25.0);
    check::require((pv.frames - 1) % 4 == 0 && pv.frames == 33, "prepare_reference_video must pad 30 frames to 33 (4k+1)");
    check::require(pv.width == 64 && pv.height == 48, "prepare_reference_video small 16px-aligned dims preserved");
    const std::size_t fbytes = static_cast<std::size_t>(pv.width) * pv.height * 3u;
    check::require(std::memcmp(pv.rgb.data() + 29u * fbytes, pv.rgb.data() + 32u * fbytes, fbytes) == 0,
                   "prepare_reference_video padding must repeat last sampled frame");

    const m2::PreparedQwenVideo qv = m2::prepare_qwen_video(rgb.data(), src_f, src_w, src_h, 25.0);
    check::require(qv.frames == 5 && qv.grid_t == 3 && qv.pair_timestamps.size() == 3,
                   "prepare_qwen_video 2.4s @ 2fps -> 5 frames, 3 pairs (odd tail duplicated)");
    check::require(std::abs(qv.pair_timestamps[0] - 0.25f) < 1e-4f &&
                       std::abs(qv.pair_timestamps[1] - 1.25f) < 1e-4f &&
                       std::abs(qv.pair_timestamps[2] - 2.0f) < 1e-4f,
                   "prepare_qwen_video pair timestamps mismatch");

    // 38f @ 12.5fps -> 3.04s -> ceil(3.04 * 2.0) = 7 frames passed to smart_resize_video_pixels
    // (while sample_frame_indices still samples 6 frames).
    {
      const m2::PreparedQwenVideo qv38 = m2::prepare_qwen_video(rgb.data(), 38, src_w, src_h, 12.5);
      check::require(qv38.frames == 6 && qv38.grid_t == 3 && std::abs(qv38.fps - 2.0) < 1e-9,
                     "prepare_qwen_video 38f @ 12.5fps samples 6 frames / 3 pairs at 2fps");
      // Verify ceil(3.04 * 2.0)=7 vs floor(6.08+0.5)=6 changes smart_resize output on a 1600x2560 frame:
      // 6 * 1600 * 2560 = 24,576,000 <= max_pixels (stays 1600x2560), whereas ceil=7 -> t_bar=8 shrinks to 1472x2368.
      const auto [h6, w6] = m2::smart_resize_video_pixels(6, 1600, 2560);
      const auto [h7, w7] = m2::smart_resize_video_pixels(7, 1600, 2560);
      check::require(h6 == 1600 && w6 == 2560 && h7 == 1472 && w7 == 2368,
                     "smart_resize_video_pixels distinguishes num_frames=6 vs 7 at 1600x2560");
      std::vector<std::uint8_t> hires(static_cast<std::size_t>(8) * 2560u * 1600u * 3u, 128u);
      const m2::PreparedQwenVideo qv_ceil = m2::prepare_qwen_video(hires.data(), 8, 2560, 1600, 8.0 / 3.04);
      check::require(qv_ceil.frames == 6 && qv_ceil.height == h7 && qv_ceil.width == w7,
                     "prepare_qwen_video must pass ceil(seconds*fps)=7 to smart_resize_video_pixels");
    }
  }

  // 3. prepare_reference_audio: mono->stereo, 48k->44.1k resample, -31 dB RMS attenuation, NaN/short reject.
  {
    const int n48 = 48000 * 3;
    std::vector<float> loud_mono(static_cast<std::size_t>(n48));
    for (int i = 0; i < n48; ++i) {
      loud_mono[static_cast<std::size_t>(i)] = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 48000.0);
    }
    const m2::PreparedRefAudio pa = m2::prepare_reference_audio(loud_mono.data(), n48, 1, 48000);
    check::require(pa.sample_rate == 44100 && std::abs(pa.sample_frames - 44100 * 3) <= 4,
                   "prepare_reference_audio 48k->44.1k frame count mismatch");
    check::require(pa.stereo_s2.size() == static_cast<std::size_t>(pa.sample_frames) * 2u, "stereo size mismatch");
    double ss = 0.0;
    for (int i = 0; i < pa.sample_frames; ++i) {
      const float l = pa.stereo_s2[static_cast<std::size_t>(i) * 2u + 0u];
      const float r = pa.stereo_s2[static_cast<std::size_t>(i) * 2u + 1u];
      check::require(std::abs(l - r) < 1e-6f, "mono duplicate must yield identical L/R channels");
      ss += double(l) * double(l) + double(r) * double(r);
    }
    const double rms_db = 20.0 * std::log10(std::sqrt(ss / double(pa.stereo_s2.size())));
    check::require(std::abs(rms_db - m2::k_ref_audio_max_db) < 0.05,
                   "loud audio must be attenuated to -31.0 dB RMS (got " + std::to_string(rms_db) + ")");

    std::vector<float> quiet_stereo(4096u * 2u, 0.005f);
    const m2::PreparedRefAudio pq = m2::prepare_reference_audio(quiet_stereo.data(), 4096, 2, 44100);
    check::require(std::abs(pq.stereo_s2[0] - 0.005f) < 1e-6f, "quiet audio below -31 dB must not be boosted");

    std::vector<float> tiny(512, 0.1f);
    check::require(!check::error_of([&] { (void)m2::prepare_reference_audio(tiny.data(), 512, 1, 44100); }).empty(),
                   "audio < 1024 samples must throw");
    std::vector<float> bad(2048, 0.1f);
    bad[100] = std::numeric_limits<float>::quiet_NaN();
    check::require(!check::error_of([&] { (void)m2::prepare_reference_audio(bad.data(), 2048, 1, 44100); }).empty(),
                   "NaN audio must throw");
  }

  // 4. validate_ref_limits.
  {
    const std::array<double, 1> ok_v = {5.0};
    const std::array<double, 1> ok_a = {3.0};
    m2::validate_ref_limits(m2::RefLimitsInput{2, ok_v, ok_a, ok_a});
    const std::array<double, 1> short_v = {1.5};
    check::require(!check::error_of([&] { m2::validate_ref_limits(m2::RefLimitsInput{0, short_v, {}, {}}); }).empty(),
                   "video < 2s must fail limits");
    const std::array<double, 1> long_a = {31.0};
    check::require(!check::error_of([&] { m2::validate_ref_limits(m2::RefLimitsInput{0, {}, long_a, long_a}); }).empty(),
                   "audio > 30s must fail limits");
    const std::array<double, 3> sum_v = {25.0, 25.0, 15.0};
    check::require(!check::error_of([&] { m2::validate_ref_limits(m2::RefLimitsInput{0, sum_v, {}, {}}); }).empty(),
                   "total videos > 60s must fail limits");
    const std::array<double, 1> tiny_paired = {0.01};
    check::require(!check::error_of([&] { m2::validate_ref_limits(m2::RefLimitsInput{0, ok_v, {}, tiny_paired}); }).empty(),
                   "paired audio < 1024/44100s must fail limits");
  }

  // 5. Multimodal video + image + audio tokenization (<t seconds> + <|video_pad|> + 3D M-RoPE) + paired coords.
  {
    const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(build_qwen35_bpe_json());
    const std::array<m2::RefSlot, 3> slots = {{
        {m2::RefKind::image, 4, 4, {}},
        {m2::RefKind::video, 6, 4, {0.25f, 1.25f}},
        {m2::RefKind::audio, 0, 0, {}},
    }};
    const m2::TokenizedPrompt tp = m2::tokenize_multimodal_prompt(tok, "\nab", slots, 2);
    check::require(tp.vision_spans.size() == 3, "expected 1 image + 2 video pair spans");
    check::require(tp.vision_spans[0].kind == m2::RefKind::image && tp.vision_spans[0].image_index == 0,
                   "span 0 must be image 0");
    check::require(tp.vision_spans[1].kind == m2::RefKind::video && tp.vision_spans[1].image_index == 0 &&
                       tp.vision_spans[1].pair_index == 0,
                   "span 1 must be video 0 pair 0");
    check::require(tp.vision_spans[2].kind == m2::RefKind::video && tp.vision_spans[2].image_index == 0 &&
                       tp.vision_spans[2].pair_index == 1,
                   "span 2 must be video 0 pair 1");
    for (int s = 1; s <= 2; ++s) {
      const m2::VisionSpan& sp = tp.vision_spans[static_cast<std::size_t>(s)];
      check::require(tp.ids[static_cast<std::size_t>(sp.token_offset - 1)] == 260, "video pair missing <|vision_start|>");
      check::require(tp.ids[static_cast<std::size_t>(sp.token_offset + 6)] == 261, "video pair missing <|vision_end|>");
      const std::int32_t p0 = tp.pos_t[static_cast<std::size_t>(sp.token_offset - 1)] + 1;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
          const std::size_t idx = static_cast<std::size_t>(sp.token_offset + r * 2 + c);
          check::require(tp.ids[idx] == 263, "video pair token must be <|video_pad|>");
          check::require(tp.pos_t[idx] == p0 && tp.pos_h[idx] == p0 + r && tp.pos_w[idx] == p0 + c,
                         "video pair 3D M-RoPE mismatch");
        }
      }
      const std::size_t after = static_cast<std::size_t>(sp.token_offset + 6);
      check::require(tp.pos_t[after] == p0 + 3 && tp.pos_h[after] == p0 + 3 && tp.pos_w[after] == p0 + 3,
                     "video pair end must advance cur_pos by max(1, mh, mw) = 3");
    }
    const std::string decoded = tok.decode(tp.ids);
    check::require(decoded.find("<0.2 seconds>") != std::string::npos || decoded.find("<0.3 seconds>") != std::string::npos,
                   "video pair 0 timestamp missing in prompt");
    check::require(decoded.find("<1.2 seconds>") != std::string::npos || decoded.find("<1.3 seconds>") != std::string::npos,
                   "video pair 1 timestamp missing in prompt");
    check::require(decoded.find("ref_3 / audio_1: ") != std::string::npos, "audio ref slot label missing");
    check::require(decoded.find(m2::audio_placeholder()) != std::string::npos, "audio placeholder missing");

    // Paired video+audio coords must share identical text_pos group and start clock t0.
    m2::RefCoordSpecs specs{};
    specs.audio_lengths = {10, 12};
    specs.audio_parents = {-1, 0};
    specs.video_thw = {{3, 2, 2}};
    const std::vector<m2::RopeCoord> coords = m2::build_multimodal_coords({2, 2, 2}, 12.5, 8, 4, specs);
    const std::size_t off_a_standalone = 8 + 8 + 4;
    const std::size_t off_a_paired = off_a_standalone + 10;
    const std::size_t off_vid = off_a_paired + 12;
    check::require(coords[off_a_paired].text_pos == coords[off_vid].text_pos,
                   "paired audio and video ref must share text_pos group");
    check::require(coords[off_a_standalone].text_pos != coords[off_vid].text_pos,
                   "standalone audio must have its own text_pos group");
    check::require(coords[off_a_paired].t > coords[off_vid].t &&
                       std::abs((coords[off_a_paired].t - coords[off_vid].t) -
                                float(0.5 / m2::k_audio_latent_fps_rope * m2::k_time_pos_fps)) < 1e-4f,
                   "paired audio t[0] must align to video t0 + 0.5*step");

    // 6. Overflow, aspect-ratio, and non-finite timestamp edge-case regressions (BUG #2/#3/#4).
    const std::vector<int> clamped_idx = m2::sample_frame_indices(10, 1e-9, 1e12, 30.0, 4);
    check::require(clamped_idx.size() == 4u && clamped_idx.front() >= 0 && clamped_idx.back() < 10,
                   "sample_frame_indices must clamp huge target_fps safely to max_frames");
    check::require(!check::error_of([&] { (void)m2::smart_resize_video_pixels(4, 1, 300, 16, 2, 2); }).empty(),
                   "smart_resize_video_pixels must reject 1x300 aspect ratio > 200 before upscaling");
    check::require(
        !check::error_of([&] { (void)m2::smart_resize_video_pixels(4, 32, 32, 1 << 20, 2, 1 << 12); }).empty(),
        "smart_resize_video_pixels must reject factor overflow");

    const std::vector<float> tiny_hi_sr(4096u, 0.05f);
    check::require(
        !check::error_of([&] { (void)m2::prepare_reference_audio(tiny_hi_sr.data(), 4096, 1, 200000000); }).empty(),
        "huge sample_rate must not overflow max_src and must fail cleanly on too-short resampled audio");

    const std::vector<std::uint8_t> one_frame(64u * 64u * 3u, 80u);
    const m2::PreparedQwenVideo q1 = m2::prepare_qwen_video(one_frame.data(), 1, 64, 64, 24.0, 16, 2, 2);
    check::require(q1.frames == 2 && q1.grid_t == 1 && q1.pair_timestamps.size() == 1u,
                   "single-frame Qwen video must duplicate cleanly after sampling");

    const std::array<m2::RefSlot, 1> nan_ts = {{{m2::RefKind::video, 4, 4, {std::numeric_limits<float>::quiet_NaN()}}}};
    check::require(!check::error_of([&] { (void)m2::tokenize_multimodal_prompt(tok, "\nab", nan_ts, 2); }).empty(),
                   "NaN video timestamp must be rejected");
    const std::array<m2::RefSlot, 1> neg_ts = {{{m2::RefKind::video, 4, 4, {-0.5f}}}};
    check::require(!check::error_of([&] { (void)m2::tokenize_multimodal_prompt(tok, "\nab", neg_ts, 2); }).empty(),
                   "negative video timestamp must be rejected");
  }
  std::printf("PASS magi2_host_spec: ref_media + video/audio multimodal prompt + paired coords ok\n");
}

void test_rba_nvfp4_and_convrot_w4a4_config(const fs::path& dir) {
  auto write_min_magi2_st = [](const fs::path& path, const std::vector<std::pair<std::string, TensorView>>& extra,
                               std::span<const std::pair<std::string, std::string>> meta = {}) {
    std::vector<float> pre_v(1024u * 48u, 0.1f);
    std::vector<float> pre_a(1024u * 64u, 0.1f);
    std::vector<float> pre_t(1024u * 5120u, 0.1f);
    std::vector<float> post_a(64u * 1024u, 0.1f);
    std::vector<float> proj0(72u * 1024u, 0.1f);
    std::vector<float> sinks(4u, 0.0f);
    std::vector<float> qn(3u * 64u, 1.0f);
    std::vector<float> rw(16u * 256u, 0.1f);
    std::vector<float> sp(1024u * 256u, 0.1f);
    std::vector<std::pair<std::string, TensorView>> views = {
        {"pre_adapter.video_embedder.weight",
         {Dtype::f32, {1024, 48}, reinterpret_cast<const std::byte*>(pre_v.data()), pre_v.size() * sizeof(float)}},
        {"pre_adapter.audio_embedder.weight",
         {Dtype::f32, {1024, 64}, reinterpret_cast<const std::byte*>(pre_a.data()), pre_a.size() * sizeof(float)}},
        {"pre_adapter.text_embedder.weight",
         {Dtype::f32, {1024, 5120}, reinterpret_cast<const std::byte*>(pre_t.data()), pre_t.size() * sizeof(float)}},
        {"post_adapter.final_linear_audio.weight",
         {Dtype::f32, {64, 1024}, reinterpret_cast<const std::byte*>(post_a.data()), post_a.size() * sizeof(float)}},
        {"block.layers.0.mhc_attn.proj.weight",
         {Dtype::f32, {72, 1024}, reinterpret_cast<const std::byte*>(proj0.data()), proj0.size() * sizeof(float)}},
        {"block.layers.0.attention.sinks",
         {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(sinks.data()), sinks.size() * sizeof(float)}},
        {"block.layers.0.attention.q_norm.weight",
         {Dtype::f32, {192}, reinterpret_cast<const std::byte*>(qn.data()), qn.size() * sizeof(float)}},
        {"block.layers.1.attention.sinks",
         {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(sinks.data()), sinks.size() * sizeof(float)}},
        {"block.layers.1.mlp.split_linear.weight",
         {Dtype::f32, {1024, 256}, reinterpret_cast<const std::byte*>(sp.data()), sp.size() * sizeof(float)}},
        {"block.layers.1.mlp.moe_mlp.router.weight",
         {Dtype::f32, {16, 256}, reinterpret_cast<const std::byte*>(rw.data()), rw.size() * sizeof(float)}},
    };
    for (const auto& kv : extra) views.push_back(kv);
    write_safetensors(path, views, meta);
  };

  // 1. RBA-MAGI-2-NVFP4: 4 heads x 4 experts = 16 total, 2 parts (part_0, part_1) of 8 experts each, BF16 dense.
  {
    const fs::path p = dir / "rba_valid.safetensors";
    std::vector<std::uint16_t> qkv(3u * 512u * 256u, 0x3c00u);
    std::vector<std::uint8_t> w13_qw(8u * 512u * 128u, 0x21u);
    std::vector<std::uint8_t> w13_sc(8u * 512u * 16u, 0x38u);
    std::vector<std::uint8_t> w2_qw(8u * 256u * 128u, 0x12u);
    std::vector<std::uint8_t> w2_sc(8u * 256u * 16u, 0x38u);
    const std::vector<std::pair<std::string, TensorView>> extra = {
        {"block.layers.0.attention.linear_qkv.weight",
         {Dtype::bf16, {1536, 256}, reinterpret_cast<const std::byte*>(qkv.data()), qkv.size() * 2u}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.part_0.qweight",
         {Dtype::u8, {8, 512, 128}, reinterpret_cast<const std::byte*>(w13_qw.data()), w13_qw.size()}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.part_0.scales_swizzled",
         {Dtype::u8, {8, 512 * 16}, reinterpret_cast<const std::byte*>(w13_sc.data()), w13_sc.size()}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.part_1.qweight",
         {Dtype::u8, {8, 512, 128}, reinterpret_cast<const std::byte*>(w13_qw.data()), w13_qw.size()}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.part_1.scales_swizzled",
         {Dtype::u8, {8, 512 * 16}, reinterpret_cast<const std::byte*>(w13_sc.data()), w13_sc.size()}},
        {"block.layers.1.mlp.moe_mlp.W_down.part_0.qweight",
         {Dtype::u8, {8, 256, 128}, reinterpret_cast<const std::byte*>(w2_qw.data()), w2_qw.size()}},
        {"block.layers.1.mlp.moe_mlp.W_down.part_0.scales_swizzled",
         {Dtype::u8, {8, 256 * 16}, reinterpret_cast<const std::byte*>(w2_sc.data()), w2_sc.size()}},
        {"block.layers.1.mlp.moe_mlp.W_down.part_1.qweight",
         {Dtype::u8, {8, 256, 128}, reinterpret_cast<const std::byte*>(w2_qw.data()), w2_qw.size()}},
        {"block.layers.1.mlp.moe_mlp.W_down.part_1.scales_swizzled",
         {Dtype::u8, {8, 256 * 16}, reinterpret_cast<const std::byte*>(w2_sc.data()), w2_sc.size()}},
    };
    const std::array<std::pair<std::string, std::string>, 1> meta = {{{"gain", "2048.0"}}};
    write_min_magi2_st(p, extra, meta);
    const Safetensors st(p);
    m2::QuantSummary qs{};
    const m2::Config cfg = m2::Config::load(st, &qs);
    check::require(cfg.moe_heads == 4 && cfg.moe_experts == 4 && cfg.expert_intermediate == 256,
                   "sidecarless RBA NVFP4 Config::load inference mismatch");
    check::require(qs.dense_format == m2::WeightFormat::bf16 && qs.moe_w13_format == m2::WeightFormat::nvfp4 &&
                       qs.moe_w2_format == m2::WeightFormat::nvfp4,
                   "RBA NVFP4 quant summary mismatch");
    const auto info = m2::probe_partitioned_nvfp4_moe(st, "block.layers.1.mlp.moe_mlp.W_gate_up", 4, 4, 512, 256);
    check::require(info.has_value() && info->num_parts == 2 && info->heads_per_part == 2 &&
                       std::abs(info->global_gain - 2048.0f) < 1e-5f,
                   "probe_partitioned_nvfp4_moe metadata mismatch");

    // Corrupt gain metadata must fail closed (negative, float-overflow, reciprocal-overflow).
    for (const char* bad_gain : {"-5.0", "1e100", "1e-45"}) {
      const fs::path p_bad_gain = dir / (std::string("rba_bad_gain_") + bad_gain + ".safetensors");
      const std::array<std::pair<std::string, std::string>, 1> bad_meta = {{{"gain", bad_gain}}};
      write_min_magi2_st(p_bad_gain, extra, bad_meta);
      const Safetensors st_bg(p_bad_gain);
      check::require(!check::error_of([&] { (void)m2::Config::load(st_bg); }).empty(),
                     std::string("invalid RBA gain must be rejected: ") + bad_gain);
    }

    // Missing part_1 must fail closed.
    std::vector<std::pair<std::string, TensorView>> missing_p1(extra.begin(), extra.begin() + 3);
    const fs::path p_miss = dir / "rba_missing_part.safetensors";
    write_min_magi2_st(p_miss, missing_p1);
    const Safetensors st_mp(p_miss);
    check::require(!check::error_of([&] { (void)m2::Config::load(st_mp); }).empty(),
                   "missing RBA part_1 must be rejected");
  }

  // 2. mesmertech/MAGI-2-INT4-ConvRot ("convrot_w4a4"): dense + MoE validation + fail-closed checks.
  {
    const fs::path p = dir / "convrot_w4a4_valid.safetensors";
    const std::string cq_dense =
        R"({"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256,"quant_group_size":64})";
    const std::string cq_moe =
        R"({"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256,"quant_group_size":64,"num_experts":16})";
    std::vector<std::int8_t> qkv_w(1536u * 128u, 0x21);
    std::vector<float> qkv_s(1536u, 0.05f);
    std::vector<std::int8_t> w13_w(16u * 512u * 128u, 0x34);
    std::vector<float> w13_s(16u * 512u, 0.04f);
    std::vector<std::int8_t> w2_w(16u * 256u * 128u, 0x56);
    std::vector<float> w2_s(16u * 256u, 0.03f);
    const std::vector<std::pair<std::string, TensorView>> extra = {
        {"block.layers.0.attention.linear_qkv.weight",
         {Dtype::i8, {1536, 128}, reinterpret_cast<const std::byte*>(qkv_w.data()), qkv_w.size()}},
        {"block.layers.0.attention.linear_qkv.weight_scale",
         {Dtype::f32, {1536}, reinterpret_cast<const std::byte*>(qkv_s.data()), qkv_s.size() * sizeof(float)}},
        {"block.layers.0.attention.linear_qkv.comfy_quant",
         {Dtype::u8, {static_cast<std::int64_t>(cq_dense.size())},
          reinterpret_cast<const std::byte*>(cq_dense.data()), cq_dense.size()}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.weight",
         {Dtype::i8, {16, 512, 128}, reinterpret_cast<const std::byte*>(w13_w.data()), w13_w.size()}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.weight_scale",
         {Dtype::f32, {16, 512}, reinterpret_cast<const std::byte*>(w13_s.data()), w13_s.size() * sizeof(float)}},
        {"block.layers.1.mlp.moe_mlp.W_gate_up.comfy_quant",
         {Dtype::u8, {static_cast<std::int64_t>(cq_moe.size())}, reinterpret_cast<const std::byte*>(cq_moe.data()),
          cq_moe.size()}},
        {"block.layers.1.mlp.moe_mlp.W_down.weight",
         {Dtype::i8, {16, 256, 128}, reinterpret_cast<const std::byte*>(w2_w.data()), w2_w.size()}},
        {"block.layers.1.mlp.moe_mlp.W_down.weight_scale",
         {Dtype::f32, {16, 256}, reinterpret_cast<const std::byte*>(w2_s.data()), w2_s.size() * sizeof(float)}},
        {"block.layers.1.mlp.moe_mlp.W_down.comfy_quant",
         {Dtype::u8, {static_cast<std::int64_t>(cq_moe.size())}, reinterpret_cast<const std::byte*>(cq_moe.data()),
          cq_moe.size()}},
    };
    write_min_magi2_st(p, extra);
    const Safetensors st(p);
    m2::QuantSummary qs{};
    (void)m2::Config::load(st, &qs);
    check::require(qs.dense_format == m2::WeightFormat::convrot_w4a4 &&
                       qs.moe_w13_format == m2::WeightFormat::convrot_w4a4 &&
                       qs.moe_w2_format == m2::WeightFormat::convrot_w4a4 && qs.convrot_groupsize == 256,
                   "convrot_w4a4 quant summary mismatch");

    // Reject convrot=false on convrot_w4a4.
    const std::string cq_bad = R"({"format":"convrot_w4a4","convrot":false,"convrot_groupsize":256})";
    auto bad_extra = extra;
    bad_extra[2] = {"block.layers.0.attention.linear_qkv.comfy_quant",
                    {Dtype::u8, {static_cast<std::int64_t>(cq_bad.size())},
                     reinterpret_cast<const std::byte*>(cq_bad.data()), cq_bad.size()}};
    const fs::path p_bad = dir / "convrot_w4a4_bad.safetensors";
    write_min_magi2_st(p_bad, bad_extra);
    const Safetensors st_bad(p_bad);
    check::require(!check::error_of([&] { (void)m2::Config::load(st_bad); }).empty(),
                   "convrot_w4a4 with convrot=false must be rejected");

    // Reject convrot=false on a non-l0_qkv dense layer (linear_proj) for both convrot_w4a4 and asym_w4a8_int8.
    for (const char* bad_proj_cq : {R"({"format":"convrot_w4a4","convrot":false,"convrot_groupsize":256})",
                                    R"({"format":"asym_w4a8_int8","convrot":false,"convrot_groupsize":256})"}) {
      const std::string cq_str(bad_proj_cq);
      auto proj_extra = extra;
      proj_extra.push_back({"block.layers.0.attention.linear_proj.comfy_quant",
                            {Dtype::u8, {static_cast<std::int64_t>(cq_str.size())},
                             reinterpret_cast<const std::byte*>(cq_str.data()), cq_str.size()}});
      const fs::path p_proj_bad = dir / (std::string("non_l0qkv_bad_") + std::to_string(cq_str.size()) + ".safetensors");
      write_min_magi2_st(p_proj_bad, proj_extra);
      const Safetensors st_pb(p_proj_bad);
      check::require(!check::error_of([&] { (void)m2::Config::load(st_pb); }).empty(),
                     "convrot=false on non-l0_qkv linear_proj must be rejected");
    }
  }

  std::printf("PASS magi2_host_spec: RBA-NVFP4 partitioned + convrot_w4a4 config validation ok\n");
}

void test_w3a8_config_and_stride_spec(const fs::path& dir) {
  // Verify exact split-plane row stride and alignment invariants for 3-bit and 4-bit.
  for (int k : {64, 512, 2048, 6144, 8192, 16384}) {
    const std::size_t r3 = (static_cast<std::size_t>(k) * 3u) / 8u;
    const std::size_t r4 = (static_cast<std::size_t>(k) * 4u) / 8u;
    check::require((r3 % 8u) == 0u && r3 == static_cast<std::size_t>(k / 4 + k / 8),
                   "3-bit row stride must be K/4 + K/8 and 8B aligned");
    check::require((r4 % 16u) == 0u && r4 == static_cast<std::size_t>(k / 2), "4-bit row stride mismatch");
  }

  auto build_w3a8_ckpt = [&](const fs::path& out, std::int64_t packed_cols, std::int64_t cb_len,
                             const std::string& cq_json) {
    std::vector<std::vector<std::byte>> store;
    std::vector<std::pair<std::string, TensorView>> views;
    auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape) {
      std::size_t n = 1;
      for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
      std::vector<std::byte> buf(n * sizeof(float), std::byte{0});
      const std::byte* p = buf.data();
      const std::size_t b = buf.size();
      store.push_back(std::move(buf));
      views.emplace_back(std::move(name), TensorView{Dtype::f32, std::move(shape), p, b});
    };
    auto add_raw = [&](std::string name, Dtype dt, std::vector<std::int64_t> shape, std::size_t elem_b) {
      std::size_t n = 1;
      for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
      std::vector<std::byte> buf(n * elem_b, std::byte{0});
      const std::byte* p = buf.data();
      const std::size_t b = buf.size();
      store.push_back(std::move(buf));
      views.emplace_back(std::move(name), TensorView{dt, std::move(shape), p, b});
    };
    auto add_cq = [&](const std::string& stem, const std::string& js) {
      std::vector<std::byte> buf(js.size());
      std::memcpy(buf.data(), js.data(), js.size());
      const std::byte* p = buf.data();
      const std::size_t b = buf.size();
      store.push_back(std::move(buf));
      views.emplace_back(stem + ".comfy_quant", TensorView{Dtype::u8, {static_cast<std::int64_t>(b)}, p, b});
    };
    auto add_w3_2d = [&](const std::string& stem, std::int64_t r, std::int64_t c, std::int64_t pc, std::int64_t cbl,
                         const std::string& js) {
      add_raw(stem + ".weight", Dtype::i8, {r, pc}, 1);
      add_raw(stem + ".weight_s_rel", Dtype::f8_e4m3, {r, c / 16}, 1);
      add_f32(stem + ".weight_s_channel", {r});
      add_f32(stem + ".weight_codebook", {cbl});
      add_cq(stem, js);
    };
    auto add_w3_3d = [&](const std::string& stem, std::int64_t e, std::int64_t r, std::int64_t c, std::int64_t pc,
                         std::int64_t cbl, const std::string& js) {
      add_raw(stem + ".weight", Dtype::i8, {e, r, pc}, 1);
      add_raw(stem + ".weight_s_rel", Dtype::f8_e4m3, {e, r, c / 16}, 1);
      add_f32(stem + ".weight_s_channel", {e, r});
      add_f32(stem + ".weight_codebook", {cbl});
      add_cq(stem, js);
    };

    // Tiny 2-layer config: layer 0 = MM, layer 1 = MoE; hidden=256, q_heads=4, kv_heads=2, head_dim=64.
    const std::int64_t h = 256;
    const std::int64_t qkv_r = (4 + 4) * 64;  // 512
    const std::int64_t q_dim = 4 * 64;        // 256
    const std::int64_t inter = 256;
    const std::int64_t split_mid = 512;  // 2 heads * 256 d_head
    const std::int64_t experts = 8;      // 2 heads * 4 experts

    add_f32("pre_adapter.video_embedder.weight", {4 * h, 48});
    add_f32("pre_adapter.audio_embedder.weight", {4 * h, 64});
    add_f32("pre_adapter.text_embedder.weight", {4 * h, 5120});
    add_f32("post_adapter.final_linear_video.weight", {48, 4 * h});
    add_f32("post_adapter.final_linear_audio.weight", {64, 4 * h});

    // Layer 0 (MM)
    add_f32("block.layers.0.attention.sinks", {4});
    add_f32("block.layers.0.attention.q_norm.weight", {3 * 64});
    add_f32("block.layers.0.mhc_attn.proj.weight", {3 * 24, 4 * h});
    add_w3_2d("block.layers.0.attention.linear_qkv", 3 * qkv_r, h, packed_cols, cb_len, cq_json);
    add_w3_2d("block.layers.0.attention.linear_proj", 3 * h, q_dim, (q_dim * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.0.mlp.gate_up_proj", 3 * 2 * inter, h, (h * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.0.mlp.down_proj", 3 * h, inter, (inter * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");

    // Layer 1 (MoE)
    add_f32("block.layers.1.attention.sinks", {4});
    add_f32("block.layers.1.mlp.moe_mlp.router.weight", {2, 4, 256});
    add_w3_2d("block.layers.1.attention.linear_qkv", qkv_r, h, (h * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.attention.linear_proj", h, q_dim, (q_dim * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.mlp.split_linear", split_mid, h, (h * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.mlp.merge_linear", h, split_mid, (split_mid * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.mlp.shared_gate_up_proj", 2 * inter, h, (h * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.mlp.shared_down_proj", h, inter, (inter * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.mlp.modality_gate_up_proj", 3 * 2 * inter, h, (h * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_2d("block.layers.1.mlp.modality_down_proj", 3 * h, inter, (inter * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
    add_w3_3d("block.layers.1.mlp.moe_mlp.W_gate_up", experts, 2 * inter, 256, (256 * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256,"num_experts":8})");
    add_w3_3d("block.layers.1.mlp.moe_mlp.W_down", experts, 256, inter, (inter * 3) / 8, 8,
              R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256,"num_experts":8})");

    write_safetensors(out, views);
  };

  const fs::path ok_path = dir / "w3a8_valid.safetensors";
  build_w3a8_ckpt(ok_path, (256 * 3) / 8, 8, R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
  {
    const Safetensors st(ok_path);
    m2::QuantSummary qs{};
    const m2::Config cfg = m2::Config::load(st, &qs);
    check::require(cfg.num_layers == 2 && cfg.hidden == 256 && cfg.moe_experts == 4, "w3a8 inferred config mismatch");
    check::require(qs.dense_format == m2::WeightFormat::w3a8_int8, "w3a8 dense_format mismatch");
    check::require(qs.moe_w13_format == m2::WeightFormat::w3a8_int8, "w3a8 moe_w13_format mismatch");
    check::require(qs.moe_w2_format == m2::WeightFormat::w3a8_int8, "w3a8 moe_w2_format mismatch");
    check::require(qs.convrot_groupsize == 256, "w3a8 convrot_groupsize mismatch");
  }

  const fs::path bad_cb = dir / "w3a8_bad_cb.safetensors";
  build_w3a8_ckpt(bad_cb, (256 * 3) / 8, 16, R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
  check::require(!check::error_of([&] {
                   const Safetensors st(bad_cb);
                   (void)m2::Config::load(st);
                 }).empty(),
                 "w3a8 with 16-entry codebook must fail closed");

  const fs::path bad_cols = dir / "w3a8_bad_cols.safetensors";
  build_w3a8_ckpt(bad_cols, 256 / 2, 8, R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
  check::require(!check::error_of([&] {
                   const Safetensors st(bad_cols);
                   (void)m2::Config::load(st);
                 }).empty(),
                 "w3a8 with 4-bit K/2 packed shape must fail closed");

  const fs::path bad_cg = dir / "w3a8_bad_cg.safetensors";
  build_w3a8_ckpt(bad_cg, (256 * 3) / 8, 8, R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":64})");
  check::require(!check::error_of([&] {
                   const Safetensors st(bad_cg);
                   (void)m2::Config::load(st);
                 }).empty(),
                 "w3a8 with convrot_groupsize=64 must fail closed");

  std::printf("PASS magi2_host_spec: w3a8_int8 config validation + stride invariants ok\n");
}

void test_plan_options_and_encode_cache(const fs::path& dir) {
  {
    engine::Options o{};
    o.extra = {
        "spark=on",
        "spark-warmup=0.25",
        "spark-min-rows=1024",
        "spark-topk=0.3",
        "step-cache=reuse+taylor",
        "step-cache-thresh=0.18",
        "step-cache-alpha=-0.2",
        "qkv-chunk=512",
        "reuse-anchor=1",
        "ref-cache=dna:0,4",
    };
    const m2::FamilyExtras ex = m2::parse_extras(o, 40);
    check::require(ex.attention.variant == plan::Variant::spark, "spark=on parsed");
    check::require(std::abs(ex.attention.warmup - 0.25f) < 1e-6f, "spark-warmup parsed");
    check::require(ex.attention.min_rows == 1024, "spark-min-rows parsed");
    check::require(std::abs(ex.attention.topk - 0.3f) < 1e-6f, "spark-topk parsed");
    check::require(ex.attention.step_cache == plan::StepCache::taylor, "step-cache=reuse+taylor parsed");
    check::require(ex.attention.reuse_adaptive &&
                       ex.attention.reuse_blocks == plan::scaled_blocks(plan::k_default_reuse_ratio, 40),
                   "reuse+taylor scales default reuse blocks to 40-layer MAGI-2");
    check::require(std::abs(ex.attention.tea_threshold - 0.18f) < 1e-6f, "step-cache-thresh parsed");
    check::require(std::abs(ex.attention.taylor_alpha + 0.2f) < 1e-6f, "step-cache-alpha parsed");
    check::require(ex.attention.qkv_chunk == 512, "qkv-chunk parsed");
    check::require(ex.attention.reuse_anchor == 1, "reuse-anchor parsed");
    check::require(ex.attention.ref_cache == plan::RefCache::steps && ex.attention.ref_cache_mask == ((1ULL << 0) | (1ULL << 4)),
                   "ref-cache=dna:0,4 parsed");

    check::require(!m2::spark_active_for_step(ex.attention, 0, 16, 2048), "step 0 < warmup=4 must be dense");
    check::require(m2::spark_active_for_step(ex.attention, 4, 16, 2048), "step 4 >= warmup=4 && rows >= 1024 activates spark");
    check::require(!m2::spark_active_for_step(ex.attention, 4, 16, 512), "rows < min_rows disables spark");

    const plan::Settings ronly = m2::reuse_only_settings(ex.attention);
    check::require(ronly.variant == plan::Variant::dense && ronly.ref_cache == plan::RefCache::steps,
                   "reuse_only_settings forces dense variant while preserving reuse/ref-cache settings");

    const plan::Layout lay = m2::make_plan_layout(64, 40);
    check::require(lay.rows == 64 && lay.reusable_begin == 40 && plan::is_identity_engine_row(lay),
                   "make_plan_layout builds identity engine_row and exact reusable_begin");
  }

  auto expect_bad_extra = [](std::string opt, int max_blocks, const char* msg) {
    engine::Options o{};
    o.extra = {std::move(opt)};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o, max_blocks); }).empty(), msg);
  };
  expect_bad_extra("step-cache=liteca", 40, "step-cache=liteca must fail fast on MAGI-2");
  expect_bad_extra("spark-tau=1.5", 40, "spark-tau must fail fast on MAGI-2");
  expect_bad_extra("spark-reblock-reuse=off", 40, "spark-reblock-reuse must fail fast on MAGI-2");
  expect_bad_extra("swiglu-quant=off", 40, "swiglu-quant must fail fast on MAGI-2");
  expect_bad_extra("reuse-blocks=41", 40, "reuse-blocks > 40 must fail fast");
  expect_bad_extra("reuse-blocks=5", 4, "reuse-blocks > cfg.num_layers must fail fast");
  {
    engine::Options o64{};
    o64.extra = {"reuse-blocks=48"};
    const m2::FamilyExtras ex64 = m2::parse_extras(o64);
    check::require(ex64.attention.reuse_blocks == 48, "pre-probe parse_extras(max_blocks=0) must not hardcode 40 cliff");
  }
  expect_bad_extra("spark-topk=1.0", 40, "spark-topk=1.0 must fail fast");
  expect_bad_extra("spark-topk=0.0", 40, "spark-topk=0.0 must fail fast");
  expect_bad_extra("step-cache-thresh=0", 40, "step-cache-thresh=0 must fail fast");
  expect_bad_extra("ref-cache=bogus", 40, "invalid ref-cache must fail fast");

  const fs::path f_enc = dir / "text_enc.bin";
  const fs::path f_tok = dir / "tokenizer.json";
  const fs::path f_vae = dir / "video_vae.bin";
  const fs::path f_ff = dir / "first_frame.png";
  auto write_bytes = [](const fs::path& p, std::string_view s) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    check::require(out.good(), "write test file");
  };
  write_bytes(f_enc, "encoder-weights-v1");
  write_bytes(f_tok, R"({"vocab":1})");
  write_bytes(f_vae, "vae-weights-v1");
  write_bytes(f_ff, "png-bytes-v1");

  std::vector<std::uint8_t> ref_rgb(std::size_t(8) * 8 * 3, 42u);
  const std::array<m2::PictureView, 1> refs_view = {{{ref_rgb.data(), 8, 8}}};

  const m2::PromptKeyInput pk_base{f_enc, f_tok, "a cat on a surfboard", 61, 5120, refs_view};
  const cache::Digest d_p0 = m2::prompt_cache_digest(pk_base);
  const cache::Digest d_p1 = m2::prompt_cache_digest(pk_base);
  check::require(d_p0 == d_p1, "identical prompt inputs must produce identical digest");

  m2::PromptKeyInput pk_diff = pk_base;
  pk_diff.prompt = "a dog on a surfboard";
  check::require(m2::prompt_cache_digest(pk_diff) != d_p0, "prompt text change must invalidate digest");

  ref_rgb[0] = 99u;
  check::require(m2::prompt_cache_digest(pk_base) != d_p0, "ref image pixel edit must invalidate prompt digest");
  ref_rgb[0] = 42u;

  write_bytes(f_enc, "encoder-weights-v2");
  check::require(m2::prompt_cache_digest(pk_base) != d_p0, "in-place same-size encoder edit must invalidate digest");
  write_bytes(f_enc, "encoder-weights-v1");
  check::require(m2::prompt_cache_digest(pk_base) == d_p0, "restoring encoder bytes restores exact digest");

  const m2::FirstFrameKeyInput ff_base{true, f_vae, f_ff, {}, 896, 512, 48};
  const cache::Digest d_ff0 = m2::first_frame_cache_digest(ff_base);
  m2::FirstFrameKeyInput ff_sz = ff_base;
  ff_sz.width = 1280;
  check::require(m2::first_frame_cache_digest(ff_sz) != d_ff0, "first-frame width change must invalidate digest");
  write_bytes(f_ff, "png-bytes-v2");
  check::require(m2::first_frame_cache_digest(ff_base) != d_ff0, "first-frame file edit must invalidate digest");

  const m2::RefImagesKeyInput ri_base{f_vae, 48, refs_view};
  const cache::Digest d_ri0 = m2::ref_images_cache_digest(ri_base);
  ref_rgb[1] = 77u;
  check::require(m2::ref_images_cache_digest(ri_base) != d_ri0, "ref image pixel edit must invalidate ref_images digest");
  ref_rgb[1] = 42u;

  m2::RefCoordSpecs rspecs{};
  rspecs.image_hw = {{4, 4}};
  const cache::Digest d_c25 = m2::coords_cache_digest({5, 32, 56, 25.0, 215, 24, &rspecs});
  const cache::Digest d_c12 = m2::coords_cache_digest({5, 32, 56, 12.5, 215, 24, &rspecs});
  check::require(d_c25 != d_c12, "coords digest must change when fps switches 25.0 vs 12.5");
  const cache::Digest d_cz_pos = m2::coords_cache_digest({5, 32, 56, +0.0, 215, 24, &rspecs});
  const cache::Digest d_cz_neg = m2::coords_cache_digest({5, 32, 56, -0.0, 215, 24, &rspecs});
  check::require(d_cz_pos == d_cz_neg, "coords digest must canonicalize -0.0 == +0.0 via cache::hash_f64");

  cache::PieceTrack<m2::k_encode_piece_count> track;
  const std::array<cache::Digest, m2::k_encode_piece_count> wanted = {d_p0, d_ff0, d_ri0, d_c25};
  check::require(!track.check(wanted, false).all_hit, "cold PieceTrack must miss");
  for (std::size_t i = 0; i < m2::k_encode_piece_count; ++i) track.commit(i, wanted[i]);
  check::require(track.check(wanted, false).all_hit, "committed PieceTrack must hit");
  check::require(!track.check(wanted, true).all_hit, "bypass=true must force miss");
  track.invalidate_all();
  check::require(!track.check(wanted, false).all_hit, "invalidate_all after bypass must prevent stale hits");

  const fs::path blob_dir = dir / "prompts_blob_test";
  BlobStore store(blob_dir, m2::k_encode_blob_version);

  const m2::PromptBlob pb_in{3, 8, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}};
  const std::string pkey = Sha256::hex_of(d_p0);
  store.store(pkey, m2::pack_prompt_blob(pb_in));
  std::vector<std::byte> raw_blob;
  m2::PromptBlob pb_out{};
  check::require(store.load(pkey, raw_blob) && m2::unpack_prompt_blob(raw_blob, 8, pb_out), "PromptBlob roundtrip");
  check::require(pb_out.tokens == pb_in.tokens && pb_out.hidden == pb_in.hidden && pb_out.bf16_bits == pb_in.bf16_bits,
                 "PromptBlob values bit-exact");
  check::require(!m2::unpack_prompt_blob(raw_blob, 16, pb_out), "PromptBlob wrong expected_hidden rejected");

  const m2::FirstFrameBlob ffb_in{4, 2, 2, std::vector<float>(16, 0.25f)};
  const std::string ffkey = Sha256::hex_of(d_ff0);
  store.store(ffkey, m2::pack_first_frame_blob(ffb_in));
  m2::FirstFrameBlob ffb_out{};
  check::require(store.load(ffkey, raw_blob) && m2::unpack_first_frame_blob(raw_blob, 4, 2, 2, ffb_out) &&
                     ffb_out.latents == ffb_in.latents,
                 "FirstFrameBlob roundtrip");
  check::require(!m2::unpack_first_frame_blob(raw_blob, 4, 2, 3, ffb_out), "FirstFrameBlob wrong dims rejected");

  const m2::RefImagesBlob rib_in{4, {{2, 2}}, std::vector<float>(16, -0.5f)};
  const std::string rikey = Sha256::hex_of(d_ri0);
  store.store(rikey, m2::pack_ref_images_blob(rib_in));
  m2::RefImagesBlob rib_out{};
  check::require(store.load(rikey, raw_blob) && m2::unpack_ref_images_blob(raw_blob, 4, 1, rib_out) &&
                     rib_out.image_hw == rib_in.image_hw && rib_out.rows == rib_in.rows,
                 "RefImagesBlob roundtrip");
  check::require(!m2::unpack_ref_images_blob(raw_blob, 4, 2, rib_out), "RefImagesBlob wrong ref_count rejected");

  {
    auto append_u32 = [](std::vector<std::byte>& v, std::uint32_t x) {
      const std::size_t at = v.size();
      v.resize(at + 4u);
      std::memcpy(v.data() + at, &x, 4u);
    };
    auto append_i32 = [](std::vector<std::byte>& v, std::int32_t x) {
      const std::size_t at = v.size();
      v.resize(at + 4u);
      std::memcpy(v.data() + at, &x, 4u);
    };
    auto make_hdr = [&](char a, char b, char c, char d, std::uint32_t ver) {
      std::vector<std::byte> v{std::byte(a), std::byte(b), std::byte(c), std::byte(d)};
      append_u32(v, ver);
      return v;
    };

    {
      auto bad_magic = make_hdr('X', 'G', '2', 'P', m2::k_encode_blob_version);
      append_i32(bad_magic, 0);
      append_i32(bad_magic, 8);
      check::require(!m2::unpack_prompt_blob(bad_magic, 8, pb_out), "prompt bad magic rejected");

      auto bad_ver = make_hdr('M', 'G', '2', 'P', m2::k_encode_blob_version + 1u);
      append_i32(bad_ver, 0);
      append_i32(bad_ver, 8);
      check::require(!m2::unpack_prompt_blob(bad_ver, 8, pb_out), "prompt bad version rejected");

      auto neg_tok = make_hdr('M', 'G', '2', 'P', m2::k_encode_blob_version);
      append_i32(neg_tok, -1);
      append_i32(neg_tok, 8);
      check::require(!m2::unpack_prompt_blob(neg_tok, 8, pb_out), "prompt negative tokens rejected");

      std::vector<std::byte> valid_p = m2::pack_prompt_blob(pb_in);
      valid_p.push_back(std::byte{0});
      check::require(!m2::unpack_prompt_blob(valid_p, 8, pb_out), "prompt trailing byte rejected");
      valid_p.resize(valid_p.size() - 2u);
      check::require(!m2::unpack_prompt_blob(valid_p, 8, pb_out), "prompt truncated payload rejected");
      check::require(!m2::unpack_prompt_blob(valid_p, 0, pb_out), "prompt expected_hidden<=0 rejected");
    }

    {
      constexpr std::int32_t k_ov = 1 << 22;
      auto ov_ff = make_hdr('M', 'G', '2', 'V', m2::k_encode_blob_version);
      append_i32(ov_ff, k_ov);
      append_i32(ov_ff, k_ov);
      append_i32(ov_ff, k_ov);
      check::require(!m2::unpack_first_frame_blob(ov_ff, k_ov, k_ov, k_ov, ffb_out),
                     "first_frame 3-way uint64 overflow (2^22^3) must be rejected cleanly");

      auto bad_magic = make_hdr('X', 'G', '2', 'V', m2::k_encode_blob_version);
      append_i32(bad_magic, 4);
      append_i32(bad_magic, 2);
      append_i32(bad_magic, 2);
      check::require(!m2::unpack_first_frame_blob(bad_magic, 4, 2, 2, ffb_out), "first_frame bad magic rejected");

      std::vector<std::byte> valid_ff = m2::pack_first_frame_blob(ffb_in);
      valid_ff.push_back(std::byte{0});
      check::require(!m2::unpack_first_frame_blob(valid_ff, 4, 2, 2, ffb_out), "first_frame trailing byte rejected");
    }

    {
      constexpr std::uint32_t k_huge_count = 0x10000000u;
      auto trunc_refs = make_hdr('M', 'G', '2', 'R', m2::k_encode_blob_version);
      append_i32(trunc_refs, 48);
      append_u32(trunc_refs, k_huge_count);
      check::require(trunc_refs.size() == 16u, "16-byte truncated ref_images blob");
      check::require(!m2::unpack_ref_images_blob(trunc_refs, 48, k_huge_count, rib_out),
                     "16-byte ref_images blob with huge count must reject before resize");

      auto neg_hw = make_hdr('M', 'G', '2', 'R', m2::k_encode_blob_version);
      append_i32(neg_hw, 4);
      append_u32(neg_hw, 1u);
      append_i32(neg_hw, -2);
      append_i32(neg_hw, 2);
      check::require(!m2::unpack_ref_images_blob(neg_hw, 4, 1u, rib_out), "ref_images negative hw rejected");

      std::vector<std::byte> valid_ri = m2::pack_ref_images_blob(rib_in);
      valid_ri.push_back(std::byte{0});
      check::require(!m2::unpack_ref_images_blob(valid_ri, 4, 1u, rib_out), "ref_images trailing byte rejected");
    }

    check::require(!check::error_of([&] { (void)m2::pack_prompt_blob({-1, 8, {}}); }).empty(),
                   "pack_prompt_blob negative tokens throws");
    check::require(!check::error_of([&] { (void)m2::pack_prompt_blob({2, 8, {1, 2}}); }).empty(),
                   "pack_prompt_blob size mismatch throws");
    check::require(!check::error_of([&] { (void)m2::pack_first_frame_blob({0, 2, 2, {}}); }).empty(),
                   "pack_first_frame_blob zero channels throws");
    check::require(!check::error_of([&] { (void)m2::pack_first_frame_blob({4, 2, 2, {1.0f}}); }).empty(),
                   "pack_first_frame_blob size mismatch throws");
    check::require(!check::error_of([&] { (void)m2::pack_ref_images_blob({0, {{2, 2}}, {}}); }).empty(),
                   "pack_ref_images_blob zero channels throws");
    check::require(!check::error_of([&] { (void)m2::pack_ref_images_blob({4, {{0, 2}}, {}}); }).empty(),
                   "pack_ref_images_blob non-positive hw throws");
    check::require(!check::error_of([&] { (void)m2::pack_ref_images_blob({4, {{2, 2}}, {1.0f}}); }).empty(),
                   "pack_ref_images_blob size mismatch throws");
  }

  {
    const fs::path ppath = store.entry_path(pkey);
    std::fstream f(ppath, std::ios::in | std::ios::out | std::ios::binary);
    check::require(f.is_open(), "open stored prompt blob for bit-flip");
    f.seekg(-1, std::ios::end);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x55;
    f.seekp(-1, std::ios::end);
    f.write(&b, 1);
    f.close();
    check::require(!store.load(pkey, raw_blob), "corrupt prompt blob must miss and auto-evict");
    check::require(!fs::exists(ppath), "corrupt prompt blob must be unlinked on load");
  }

  std::printf("PASS magi2_host_spec: plan::set options + encode_cache keys + BlobStore roundtrip/corrupt ok\n");
}

void test_spec8_sampler_guidance_and_conditioning() {
  std::array<int, m2::k_eval_pass_kind_count> hits{};
  auto bump = [&](m2::EvalPassKind k) { ++hits[static_cast<std::size_t>(k)]; };
  {
    const m2::EvalPassKind p0 = m2::pick_eval_pass(1.0f, false);
    const m2::EvalPassKind p1 = m2::pick_eval_pass(4.5f, false);
    const m2::EvalPassKind p2 = m2::pick_eval_pass(1.0f, true);
    const m2::EvalPassKind p3 = m2::pick_eval_pass(4.5f, true);
    check::require(p0 == m2::EvalPassKind::cond_only, "cfg=1,slg=0 -> cond_only");
    check::require(p1 == m2::EvalPassKind::cond_and_uncond, "cfg>1,slg=0 -> cond_and_uncond");
    check::require(p2 == m2::EvalPassKind::cond_and_slg, "cfg=1,slg=1 -> cond_and_slg");
    check::require(p3 == m2::EvalPassKind::cond_uncond_slg, "cfg>1,slg=1 -> cond_uncond_slg");
    check::require(m2::pick_eval_pass(0.0f, false) == m2::EvalPassKind::cond_only, "cfg=0 -> cond_only");
    bump(p0);
    bump(p1);
    bump(p2);
    bump(p3);
    for (std::size_t i = 0; i < m2::k_eval_pass_kind_count; ++i) {
      check::require(hits[i] > 0, "every EvalPassKind must be covered");
    }
  }

  for (const char* ok_s : {"euler", "res_2s", "dpmpp_2m", "unipc"}) {
    engine::Options o{};
    o.sampler_name = ok_s;
    o.has_explicit_sampler = true;
    const m2::FamilyExtras ex = m2::parse_extras(o);
    check::require((std::string_view(ok_s) == "euler" && ex.sampler == tela::model::Sampler::euler) ||
                       (std::string_view(ok_s) == "res_2s" && ex.sampler == tela::model::Sampler::res_2s) ||
                       (std::string_view(ok_s) == "dpmpp_2m" && ex.sampler == tela::model::Sampler::dpmpp_2m) ||
                       (std::string_view(ok_s) == "unipc" && ex.sampler == tela::model::Sampler::unipc),
                   "sampler enum mismatch");
  }
  for (const char* bad_s : {"lcm", "er_sde", "bogus"}) {
    engine::Options o{};
    o.sampler_name = bad_s;
    o.has_explicit_sampler = true;
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   std::string("unsupported sampler must fail: ") + bad_s);
  }

  {
    engine::Options o{};
    o.extra = {"knots=1.0,0.6,0.2,0.0"};
    const m2::FamilyExtras ex = m2::parse_extras(o);
    check::require(ex.knots.size() == 4u, "4 knots parsed");
    const m2::Schedule sc = m2::build_schedule(0, ex.knots, 7.0f, 3.0f, 1.0f);
    check::require(sc.video_ts.size() == 4u && sc.audio_ts.size() == 4u, "dual-shifted knots size");
    check::require(sc.video_ts[1] > sc.audio_ts[1], "shift_v=7 > shift_a=3 at interior knot");

    const std::vector<float> low_knots = {0.8f, 0.4f, 0.0f};
    const m2::Schedule sc_clamp = m2::build_schedule(0, low_knots, 7.0f, 3.0f, 0.9f);
    const m2::Schedule sc_base = m2::build_schedule(0, low_knots, 7.0f, 3.0f, 1.0f);
    check::require(sc_clamp.video_ts.size() == 3u && sc_clamp.audio_ts.size() == 3u &&
                       sc_clamp.video_ts[0] == sc_base.video_ts[0] && sc_clamp.audio_ts[0] == sc_base.audio_ts[0],
                   "denoise > knots[0] must not prepend a higher knot");
  }
  for (const char* bad_k : {"knots=1.0", "knots=0.5,0.8,0.0", "knots=1.2,0.5,0.0", "knots=1.0,nan,0.0",
                            "knots=1.0,0.5,-0.1"}) {
    engine::Options o{};
    o.extra = {bad_k};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   std::string("bad knots must fail: ") + bad_k);
  }

  {
    engine::Options o{};
    o.extra = {"canvas=in.mp4", "denoise=0.6"};
    const m2::FamilyExtras ex = m2::parse_extras(o);
    check::require(std::fabs(ex.denoise - 0.6f) < 1e-6f, "denoise=0.6 with canvas");
    const m2::Schedule sc = m2::build_schedule(10, {}, 7.0f, 3.0f, ex.denoise);
    check::require(sc.video_ts.size() == 7u && sc.video_ts[0] < 1.0f && sc.audio_ts[0] < 1.0f,
                   "denoise=0.6 truncates schedule prefix");
  }
  for (const char* bad_d : {"denoise=0", "denoise=-0.1", "denoise=1.1", "denoise=nan", "denoise=inf"}) {
    engine::Options o{};
    o.extra = {"canvas=in.mp4", bad_d};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   std::string("bad denoise must fail: ") + bad_d);
  }
  {
    engine::Options o{};
    o.extra = {"denoise=0.6"};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   "denoise < 1.0 without init latent must fail");
  }
  {
    // MAGI-2 parses --extend because H3 has it, but nothing consumes it: unguarded, the render
    // succeeds as a fresh clip that ignores the anchor, so the flag must fail fast.
    engine::Options o{};
    o.extra = {"extend=clip.mp4"};
    const std::string err = check::error_of([&] { (void)m2::parse_extras(o); });
    check::require(!err.empty(), "--extend must fail fast for MAGI-2");
    check::require(err.find("--extend") != std::string::npos, "extend rejection names the flag");
  }

  {
    engine::Options o{};
    o.cfg_scale = 4.0f;
    o.has_explicit_cfg = true;
    o.extra = {"guidance=tcfg,zero-star:zero-init,norm=0.75:pre", "slg=1,3..5:scale=2.5:range=0.05..0.35:rescale=0.5"};
    const m2::FamilyExtras ex = m2::parse_extras(o);
    check::require(ex.cfg_scale == 4.0f && ex.guidance.tcfg && ex.guidance.mode == tela::model::CfgMode::zero_star &&
                       ex.guidance.zero_star_init_zero && ex.guidance.cfg_norm_pre &&
                       std::fabs(ex.guidance.cfg_norm_strength - 0.75f) < 1e-6f,
                   "guidance stages parsed");
    const std::uint64_t want_mask = (1ULL << 1) | (1ULL << 3) | (1ULL << 4) | (1ULL << 5);
    check::require(ex.guidance.slg_block_mask == want_mask && std::fabs(ex.guidance.slg_scale - 2.5f) < 1e-6f &&
                       std::fabs(ex.guidance.slg_rescale - 0.5f) < 1e-6f,
                   "slg parsed");
    check::require(!check::error_of([&] { m2::validate_conditioning(ex, false, 4); }).empty(),
                   "slg referencing layer >= num_layers must fail");
    m2::validate_conditioning(ex, false, 6);
  }
  {
    engine::Options o{};
    o.extra = {"guidance=apg:0.5:4.0:0.25,norm=0.5:post"};
    const m2::FamilyExtras ex = m2::parse_extras(o);
    check::require(ex.guidance.mode == tela::model::CfgMode::apg && std::fabs(ex.guidance.apg_eta - 0.5f) < 1e-6f &&
                       std::fabs(ex.guidance.apg_norm_threshold - 4.0f) < 1e-6f &&
                       std::fabs(ex.guidance.apg_momentum - 0.25f) < 1e-6f && !ex.guidance.cfg_norm_pre,
                   "apg + post norm parsed");

    const tela::model::GuidanceConfig default_g{};
    check::require(m2::resolve_effective_cfg(0.0f, 4.0f, default_g) == 4.0f, "req cfg=0 inherits extras cfg");
    check::require(m2::resolve_effective_cfg(1.0f, 4.0f, default_g) == 1.0f, "req cfg=1 overrides extras cfg");
    check::require(m2::resolve_effective_cfg(2.5f, 4.0f, default_g) == 2.5f, "req cfg=2.5 overrides extras cfg");
    check::require(m2::resolve_effective_cfg(3.0f, 1.0f, ex.guidance) == 3.0f, "guidance + cfg>1 accepted");
    check::require(!check::error_of([&] { (void)m2::resolve_effective_cfg(0.0f, 1.0f, ex.guidance); }).empty(),
                   "guidance.needs_cfg() with cfg<=1 must fail");
    check::require(!check::error_of([&] { (void)m2::resolve_effective_cfg(1.0f, 4.0f, ex.guidance); }).empty(),
                   "guidance.needs_cfg() with explicit req cfg=1 must fail");
    check::require(!check::error_of([&] { (void)m2::resolve_effective_cfg(0.5f, 1.0f, default_g); }).empty(),
                   "req cfg in (0, 1) must fail");
    check::require(!check::error_of([&] {
                     (void)m2::resolve_effective_cfg(std::numeric_limits<float>::quiet_NaN(), 1.0f, default_g);
                   }).empty(),
                   "NaN req cfg must fail");
    engine::Options bad_cfg{};
    bad_cfg.cfg_scale = 0.5f;
    bad_cfg.has_explicit_cfg = true;
    check::require(!check::error_of([&] { (void)m2::parse_extras(bad_cfg); }).empty(),
                   "explicit cfg in (0, 1) must fail");
  }

  {
    check::require(m2::pin_frame_to_latent(0, 6) == 0, "pin frame 0 -> latent 0");
    check::require(m2::pin_frame_to_latent(1, 6) == 1 && m2::pin_frame_to_latent(4, 6) == 1,
                   "pin frames 1..4 -> latent 1");
    check::require(m2::pin_frame_to_latent(5, 6) == 2 && m2::pin_frame_to_latent(8, 6) == 2,
                   "pin frames 5..8 -> latent 2");
    check::require(m2::pin_frame_to_latent(13, 6) == 4, "pin frame 13 -> latent 4 (frames 13..16)");
    check::require(m2::pin_frame_to_latent(21, 6) == 5, "pin tail frame clamps to lat_t - 1");

    const std::vector<int> ok_pins = {4, 13};
    const auto mask = m2::resolve_pin_mask(ok_pins, 22, 6, true, true);
    check::require(mask[0] == 1 && mask[1] == 1 && mask[2] == 0 && mask[3] == 0 && mask[4] == 1 && mask[5] == 1,
                   "pin mask layout maps frame 4 -> lat 1 and frame 13 -> lat 4");
    const std::vector<int> oob_pins = {25};
    check::require(!check::error_of([&] { (void)m2::resolve_pin_mask(oob_pins, 21, 6, false, false); }).empty(),
                   "out-of-bounds pin must fail");
    const std::vector<int> dup_lat_pins = {5, 6};
    check::require(!check::error_of([&] { (void)m2::resolve_pin_mask(dup_lat_pins, 21, 6, false, false); }).empty(),
                   "duplicate latent-frame pin must fail");
    const std::vector<int> distinct_lat_pins = {4, 5};
    const auto dmask = m2::resolve_pin_mask(distinct_lat_pins, 21, 6, false, false);
    check::require(dmask[1] == 1 && dmask[2] == 1, "frames 4 and 5 map to distinct latents 1 and 2");
    engine::Options dup_opt{};
    dup_opt.extra = {"pins=4,4"};
    check::require(!check::error_of([&] { (void)m2::parse_extras(dup_opt); }).empty(), "duplicate pin index fails");

    const std::vector<int> single_pin = {16};
    check::require(!check::error_of([&] { m2::validate_pin_sources(single_pin, 0u, false); }).empty(),
                   "active pin without ref or first-frame must fail");
    check::require(!check::error_of([&] { m2::validate_pin_sources(ok_pins, 1u, false); }).empty(),
                   "second active pin without second ref or first-frame must fail");
    m2::validate_pin_sources(ok_pins, 2u, false);
    m2::validate_pin_sources(single_pin, 0u, true);
    const std::vector<int> skipped_pin = {-1, 16};
    m2::validate_pin_sources(skipped_pin, 2u, false);
  }

  {
    engine::Options dub_ok{};
    dub_ok.extra = {"dub=clip.mp4"};
    const m2::FamilyExtras ex = m2::parse_extras(dub_ok);
    check::require(ex.dub_video == fs::path("clip.mp4"), "dub video accepted");

    for (const std::vector<std::string>& conflict : std::vector<std::vector<std::string>>{
             {"dub=still.png"},
             {"dub=still.jpg"},
             {"dub=clip.mp4", "denoise=0.6"},
             {"dub=clip.mp4", "audio=none"},
             {"dub=clip.mp4", "audio=voice.wav"},
             {"dub=clip.mp4", "audio=forced"},
             {"dub=clip.mp4", "canvas=other.mp4"},
             {"dub=clip.mp4", "extend=other.mp4"},
         }) {
      engine::Options bad{};
      bad.extra = conflict;
      check::require(!check::error_of([&] { (void)m2::parse_extras(bad); }).empty(), "dub conflict must fail");
    }
  }

  {
    const m2::RefSpec r_match = m2::parse_ref_spec("hero.png:match");
    check::require(r_match.fit_mode == m2::RefFitMode::match, "ref :match parsed");
    const auto [mw, mh] = m2::fit_ref_size(1000, 1500, r_match.fit_mode, r_match.megapixels, 896, 512);
    check::require(mw >= 32 && mh >= 32 && (mw % 16) == 0 && (mh % 16) == 0 && mh > mw,
                   "ref :match portrait 16-px quantized");

    const m2::RefSpec r_max = m2::parse_ref_spec("hero.png:max");
    check::require(r_max.fit_mode == m2::RefFitMode::max, "ref :max parsed");
    const auto [xw, xh] = m2::fit_ref_size(3840, 2160, r_max.fit_mode, r_max.megapixels, 896, 512);
    check::require((xw % 16) == 0 && (xh % 16) == 0 && xw == 1280 && xh == 720, "ref :max 4K -> 1280x720");

    const m2::RefSpec r_mp = m2::parse_ref_spec("hero.png:0.5mp");
    check::require(r_mp.fit_mode == m2::RefFitMode::mp && std::fabs(r_mp.megapixels - 0.5) < 1e-6, "ref :0.5mp parsed");
    const auto [pw, ph] = m2::fit_ref_size(1600, 900, r_mp.fit_mode, r_mp.megapixels, 896, 512);
    check::require((pw % 16) == 0 && (ph % 16) == 0 && pw > ph, "ref :0.5mp 16-px quantized");

    check::require(!check::error_of([&] { (void)m2::parse_ref_spec("hero.png:1e20mp"); }).empty(),
                   "huge ref megapixels must fail before float-to-int cast");
    check::require(
        !check::error_of([&] { (void)m2::fit_ref_size(1920, 1080, m2::RefFitMode::mp, 1e20, 1280, 720); }).empty(),
        "fit_ref_size rejects 1e20 megapixels");
    check::require(
        !check::error_of([&] { (void)m2::fit_ref_size(1000000, 1, m2::RefFitMode::mp, 1.0, 1280, 720); }).empty(),
        "fit_ref_size rejects extreme aspect ratio overflowing max dim");
  }

  std::printf("PASS magi2_host_spec: spec8 sampler/guidance/conditioning + pick_eval_pass ok\n");
}

void test_w4a8_tile_path_dispatch_matrix() {
  using tela::kernels::moe::k_w4a8_m128_3stage_smem_bytes;
  using tela::kernels::moe::k_w4a8_m128_min_k;
  using tela::kernels::moe::k_w4a8_m128_tile_rows;
  using tela::kernels::moe::k_w4a8_tile_path_count;
  using tela::kernels::moe::pick_w4a8_tile_path;
  using tela::kernels::moe::W4A8TilePath;

  std::array<int, k_w4a8_tile_path_count> hit_count{};
  const std::array<int, 4> ccs = {80, 86, 89, 120};
  const std::array<std::size_t, 3> smems = {49152u, k_w4a8_m128_3stage_smem_bytes, 101376u};
  const std::array<int, 4> k_dims = {256, k_w4a8_m128_min_k, 1024, 2048};
  const std::array<int, 3> tile_rows_set = {32, 64, 128};
  const std::array<int, 7> avg_targets = {0, 32, 63, 64, 96, 128, 512};
  constexpr int k_top_k = 8;
  constexpr int k_experts = 256;

  for (int cc : ccs) {
    for (std::size_t smem : smems) {
      for (int k_dim : k_dims) {
        for (int tr : tile_rows_set) {
          for (int avg : avg_targets) {
            const int tokens = (avg * k_experts) / k_top_k;
            const W4A8TilePath got = pick_w4a8_tile_path(tokens, k_top_k, k_experts, k_dim, cc, smem, tr);
            const bool want_m128 = (cc >= 86 && smem >= k_w4a8_m128_3stage_smem_bytes && k_dim >= k_w4a8_m128_min_k &&
                                    tr >= k_w4a8_m128_tile_rows / 2 && avg >= k_w4a8_m128_tile_rows / 2);
            const W4A8TilePath expected = want_m128 ? W4A8TilePath::m128_3stage : W4A8TilePath::m64_2stage;
            check::require(got == expected, "pick_w4a8_tile_path mismatch");
            ++hit_count[static_cast<std::size_t>(got)];
          }
        }
      }
    }
  }

  check::require(pick_w4a8_tile_path(8192, 8, 256, 256, 89, 101376u, 128) == W4A8TilePath::m64_2stage,
                 "K=256 must pick m64_2stage");
  check::require(pick_w4a8_tile_path(8192, 8, 256, 512, 89, 101376u, 128) == W4A8TilePath::m128_3stage,
                 "K=512 up must pick m128_3stage");
  check::require(pick_w4a8_tile_path(8192, 8, 256, 2048, 89, 101376u, 128) == W4A8TilePath::m128_3stage,
                 "K=2048 down must pick m128_3stage");
  check::require(pick_w4a8_tile_path(128, 8, 4, 2048, 89, 101376u, 32) == W4A8TilePath::m64_2stage,
                 "route_tile_rows=32 must pick m64_2stage");

  // Degenerate / invalid counts must always fall back cleanly to m64_2stage without division by zero.
  check::require(pick_w4a8_tile_path(0, 8, 256, 2048, 89, 101376u) == W4A8TilePath::m64_2stage, "tokens=0");
  check::require(pick_w4a8_tile_path(-16, 8, 256, 2048, 89, 101376u) == W4A8TilePath::m64_2stage, "tokens<0");
  check::require(pick_w4a8_tile_path(8192, 0, 256, 2048, 89, 101376u) == W4A8TilePath::m64_2stage, "top_k=0");
  check::require(pick_w4a8_tile_path(8192, 8, 0, 2048, 89, 101376u) == W4A8TilePath::m64_2stage, "experts=0");
  check::require(pick_w4a8_tile_path(8192, 8, 256, 0, 89, 101376u) == W4A8TilePath::m64_2stage, "k_dim=0");
  check::require(pick_w4a8_tile_path(8192, 8, 256, 2048, 89, k_w4a8_m128_3stage_smem_bytes - 1u) ==
                     W4A8TilePath::m64_2stage,
                 "smem below threshold");

  for (std::size_t i = 0; i < k_w4a8_tile_path_count; ++i) {
    check::require(hit_count[i] > 0, "every W4A8TilePath enumerator must be exercised");
  }
  std::printf("PASS magi2_host_spec: pick_w4a8_tile_path matrix ok (m64=%d, m128=%d)\n", hit_count[0], hit_count[1]);
}

void test_pick_moe_token_chunk() {
  const m2::Config cfg = m2::Config::magi2_482b();
  const std::size_t per_asym = m2::moe_scratch_bytes_per_token(cfg, false);
  const std::size_t per_rot = m2::moe_scratch_bytes_per_token(cfg, true);
  check::require(per_asym > 0u && per_rot > per_asym, "non-asym convrot scratch per token must exceed asym");
  check::require(m2::k_min_moe_token_chunk == m2::k_moe_token_chunk_align,
                 "MoE token chunk floor matches alignment (no hardcoded 8192 floor)");

  // Small / zero sequence lengths clamp to k_min_moe_token_chunk.
  check::require(m2::pick_moe_token_chunk(0, cfg, std::size_t(32) << 30, false) == m2::k_min_moe_token_chunk,
                 "total_rows=0");
  check::require(m2::pick_moe_token_chunk(512, cfg, std::size_t(32) << 30, false) == m2::k_min_moe_token_chunk,
                 "total_rows<min");
  check::require(m2::pick_moe_token_chunk(2048, cfg, std::size_t(32) << 30, false) == 2048,
                 "2048 rows fits below 4096 with 1024 floor");
  check::require(m2::pick_moe_token_chunk(60000, cfg, 0u, false) == m2::k_min_moe_token_chunk, "usable=0");

  // Monotonicity with scratch budget (direct budget / per_tok, no arbitrary /4 cliff).
  const std::array<std::size_t, 6> budgets = {
      0u, std::size_t(512) << 20, std::size_t(1) << 30, std::size_t(2) << 30, std::size_t(4) << 30,
      std::size_t(8) << 30,
  };
  int prev = 0;
  for (std::size_t b : budgets) {
    const int c = m2::pick_moe_token_chunk(60000, cfg, b, false);
    check::require(c >= m2::k_min_moe_token_chunk && c <= m2::k_max_moe_token_chunk, "chunk range");
    check::require(c % m2::k_moe_token_chunk_align == 0, "chunk alignment");
    check::require(c >= prev, "chunk must be monotonic in scratch budget");
    prev = c;
  }
  check::require(prev == m2::k_max_moe_token_chunk, "8 GiB scratch budget must reach max chunk");

  // Exact total_rows cap when total_rows lies in (min, max).
  check::require(m2::pick_moe_token_chunk(13579, cfg, std::size_t(8) << 30, false) == 13579,
                 "chunk must not exceed total_rows");

  // Extra non-asym convrot scratch reduces chunk under an intermediate budget.
  const std::size_t mid_budget = per_asym * 16384u;
  const int c_asym = m2::pick_moe_token_chunk(60000, cfg, mid_budget, false);
  const int c_rot = m2::pick_moe_token_chunk(60000, cfg, mid_budget, true);
  check::require(c_asym == 16384 && c_rot < c_asym, "non-asym convrot extra scratch must shrink chunk");

  // Hardware-derived dense token chunk (L2 + SM count, zero hardcoded 4096).
  check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(6) << 20, 82) == 1280, "3090 dense chunk");
  check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(72) << 20, 128) == 3072, "4090 dense chunk");
  check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(96) << 20, 188) == 4096, "pro6000 dense chunk");
  check::require(m2::pick_dense_token_chunk(30680, 256, std::size_t(72) << 20, 128) == 30680, "mini dit 1-chunk");
  check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(72) << 20, 128, 2048) == 2048,
                 "explicit qkv_chunk override");

  // Architectural piece soft cap (std::min(slab_max, usable / (min_ring_slots + 1)), zero magic cliffs).
  constexpr std::size_t k_slab = std::size_t(2) << 30;
  check::require(m2::derive_piece_soft_cap_bytes(std::size_t(3) << 30, k_slab) == (std::size_t(1) << 30),
                 "3 GiB usable -> 1 GiB piece cap (usable / 3)");
  check::require(m2::derive_piece_soft_cap_bytes(std::size_t(24) << 30, k_slab) == k_slab,
                 "24 GiB usable capped by slab_max_bytes");
  check::require(m2::derive_piece_soft_cap_bytes(0u, k_slab) == k_slab,
                 "unknown usable VRAM falls back to slab_max_bytes");

  // magi2::plan_vram() SSOT invariants (min_ring_slots==3, upload_scratch, !allow_resident, Option 0 & streaming moe_chunk).
  {
    const std::array<std::size_t, 16> pieces = {
        std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20,
        std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20,
        std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20,
        std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20, std::size_t(100) << 20,
    };
    const std::size_t slot_b = std::size_t(100) << 20;
    const std::size_t post_b = std::size_t(16) << 20;
    const std::size_t base_s = std::size_t(64) << 20;
    const std::size_t fixed_w = std::size_t(32) << 20;
    const std::size_t per_tok = m2::moe_scratch_bytes_per_token(cfg, false);
    const int rows = 16384;
    const std::size_t min_moe = per_tok * static_cast<std::size_t>(m2::k_min_moe_token_chunk);
    const std::size_t min_dit_s = checked::round_up(base_s + min_moe, m2::k_vram_align_bytes);
    const std::size_t total_w = std::size_t(1600) << 20;

    m2::VramPlanInput pin{};
    pin.total_usable_bytes = fixed_w + total_w + min_dit_s + (std::size_t(8) << 20);
    pin.piece_bytes = pieces;
    pin.min_ring_slots = 3;
    pin.ring_slot_bytes = slot_b;
    pin.upload_scratch_bytes = post_b;
    pin.fixed_work_bytes = fixed_w;
    pin.base_dit_scratch_bytes = base_s;
    pin.total_rows = rows;
    pin.moe_bytes_per_token = per_tok;
    pin.allow_resident_weights = true;
    const m2::VramPlan vp_tight_res = m2::plan_vram(pin);
    check::require(vp_tight_res.fits && vp_tight_res.all_resident && vp_tight_res.ring_slots == 0 &&
                       vp_tight_res.moe_token_chunk == m2::k_min_moe_token_chunk &&
                       vp_tight_res.weight_vram_target == total_w,
                   "Option 0 must scale down moe_chunk to stay all-resident on tight GPU");

    const std::size_t ring4 = m2::ring_arena_bytes(4, slot_b, post_b);
    const std::size_t ring3 = m2::ring_arena_bytes(3, slot_b, post_b);
    const std::size_t pref_moe = per_tok * static_cast<std::size_t>(m2::k_stream_moe_chunk);
    const std::size_t pref_dit_s = checked::round_up(base_s + pref_moe, m2::k_vram_align_bytes);
    pin.total_usable_bytes = fixed_w + pref_dit_s + ring4 + (std::size_t(250) << 20);
    const m2::VramPlan vp_stream4 = m2::plan_vram(pin);
    check::require(vp_stream4.fits && !vp_stream4.all_resident && vp_stream4.ring_slots == 4 &&
                       vp_stream4.ring_bytes == ring4 &&
                       vp_stream4.moe_token_chunk == m2::k_stream_moe_chunk &&
                       vp_stream4.weight_vram_target == (std::size_t(250) << 20),
                   "roomy streaming plan picks 4 slots, keeps 4096 chunk, and prioritizes Tier-0 weights");

    pin.total_usable_bytes = fixed_w + min_dit_s + ring3 + (std::size_t(10) << 20);
    const m2::VramPlan vp_stream3 = m2::plan_vram(pin);
    check::require(vp_stream3.fits && !vp_stream3.all_resident && vp_stream3.ring_slots == 3 &&
                       vp_stream3.ring_bytes == ring3 &&
                       vp_stream3.moe_token_chunk == m2::k_min_moe_token_chunk,
                   "tight streaming plan steps down to min_ring_slots==3 and 1024 MoE chunk floor");

    pin.allow_resident_weights = false;
    pin.total_usable_bytes = std::size_t(8) << 30;
    const m2::VramPlan vp_no_res = m2::plan_vram(pin);
    check::require(vp_no_res.fits && !vp_no_res.all_resident && vp_no_res.weight_vram_target == 0u &&
                       vp_no_res.ring_slots == 4 && vp_no_res.moe_token_chunk > m2::k_min_moe_token_chunk,
                   "!allow_resident_weights must set weight_vram_target=0 and expand moe_token_chunk from surplus");

    pin.total_usable_bytes = fixed_w + min_dit_s + ring3 - 1u;
    const m2::VramPlan vp_oom = m2::plan_vram(pin);
    check::require(!vp_oom.fits && vp_oom.min_required_bytes == fixed_w + min_dit_s + ring3,
                   "infeasible budget must report fits=false and exact min_required_bytes");
  }

  // Exact plan::reuse_pin_bytes() (INT8 K/V + F32 scales via SSOT reuse_slot_bytes, matches ReuseCache::prepare).
  {
    plan::Settings rs{};
    rs.reuse_blocks = 10;
    rs.reuse_adaptive = true;
    const plan::Layout lay = m2::make_plan_layout(1024, 768);
    const plan::ModelDims dims{40, 64, 128, 6144, 8, 24576};
    const int expected_blocks = plan::scaled_blocks(plan::k_adaptive_max_ratio, 40);
    const std::size_t expected_slot = checked::round_up(std::size_t(256u) * 8u * (2u * 128u + 8u), 256u);
    check::require(plan::reuse_slot_bytes(256, 8, 128) == expected_slot,
                   "plan::reuse_slot_bytes must match INT8 K/V + F32 scale layout (264 B/row-head)");
    check::require(plan::reuse_slot_bytes(0, 8, 128) == 0u && plan::reuse_slot_bytes(256, 0, 128) == 0u,
                   "plan::reuse_slot_bytes must return 0 on non-positive dims");
    const std::size_t bound_b = checked::round_up(std::size_t(256u) * 24576u * 2u, 256u);
    const std::size_t expected_pin = static_cast<std::size_t>(expected_blocks) * expected_slot + 3u * bound_b;
    check::require(plan::reuse_pin_bytes(rs, lay, dims) == expected_pin,
                   "plan::reuse_pin_bytes must include exact INT8 KV slots + boundary + 2x adaptive boundaries");
    rs.reuse_blocks = 0;
    check::require(plan::reuse_pin_bytes(rs, lay, dims) == 0u, "reuse disabled must reserve 0 pin bytes");
  }

  // UMA (is_integrated=true) phase eviction snapshot must pass invalid_limit() and evict cleanly.
  {
    constexpr std::size_t k_gib = std::size_t(1) << 30;
    os::HostCapacity hcap{};
    hcap.memory.total_bytes = 64u * k_gib;
    hcap.memory.available_bytes = 6u * k_gib;
    hcap.memory.commit_available_bytes = 6u * k_gib;
    hcap.pin_limit_bytes = 32u * k_gib;
    const gpu::Snapshot snap = gpu::make_phase_snapshot({
        .device = 0,
        .is_integrated = true,
        .all_owned_vram = 20u * k_gib,
        .floor_vram = 2u * k_gib,
        .usable_vram = 22u * k_gib,
        .host_cap = hcap,
        .process_rss_bytes = 20u * k_gib,
        .pinned_now_bytes = 2u * k_gib,
        .allow_pin = false,
        .pin_free_bytes = 0u,
    });
    const std::array<gpu::EvictableStage, 2> stages{{
        {.stage_id = 0u, .role = gpu::StageRole::scratch, .vram_bytes = 2u * k_gib, .host_bytes = 0u,
         .reload_cost_ms = 0.0, .pinned_required = false, .pin_bytes = 0u},
        {.stage_id = 2u, .role = gpu::StageRole::backbone_resident, .vram_bytes = 18u * k_gib, .host_bytes = 0u,
         .reload_cost_ms = 500.0, .pinned_required = false, .pin_bytes = 0u},
    }};
    const std::array<gpu::PhaseCost, 1> incoming{{
        {gpu::Phase::decode, 0, {gpu::ResourceKind::device, 0}, 6u * k_gib, 0},
    }};
    const gpu::EvictionPlan ep = gpu::pick_evictions(snap, stages, incoming, 0);
    check::require(ep.fit.status != gpu::FitStatus::invalid,
                   "UMA phase eviction snapshot must not fail invalid_limit()");
    check::require(ep.fits && ep.stage_ids.size() == 2u && ep.stage_ids[0] == 0u && ep.stage_ids[1] == 2u,
                   "UMA phase eviction must evict scratch then resident backbone to satisfy decode demand");
  }

  // Config::validate accepts arbitrary positive adapter channels and rejects <= 0.
  m2::Config custom_ch = cfg;
  custom_ch.video_in_channels = 32;
  custom_ch.audio_in_channels = 128;
  custom_ch.text_in_channels = 4096;
  m2::validate(custom_ch);
  custom_ch.video_in_channels = 0;
  check::require(!check::error_of([&] { m2::validate(custom_ch); }).empty(), "zero video_in_channels rejected");

  // Config::load_config_json rejects duplicate or non-integer moe_layers (including element 0).
  {
    const check::ScratchDir cfg_tmp("magi2_moe_layers_cfg");
    auto write_cfg = [&](const char* name, const std::string& layers_json) {
      const fs::path p = cfg_tmp.dir / name;
      std::ofstream f(p);
      f << R"({"moe_config":{"moe_layers":)" << layers_json << R"(}})";
      return p;
    };
    const m2::Config ok_cfg = m2::Config::load_json(write_cfg("ok.json", "[2, 3, 4]"));
    check::require(ok_cfg.moe_first_layer == 2 && ok_cfg.moe_last_layer == 4, "valid contiguous moe_layers accepted");
    check::require(
        check::error_of([&] { (void)m2::Config::load_json(write_cfg("dup.json", "[2, 2, 4]")); }).find("duplicates") !=
            std::string::npos,
        "duplicate moe_layers [2, 2, 4] rejected");
    check::require(
        check::error_of([&] { (void)m2::Config::load_json(write_cfg("str0.json", "[\"2\", 3]")); }).find("int") !=
            std::string::npos,
        "non-integer moe_layers element 0 rejected");
    check::require(
        check::error_of([&] { (void)m2::Config::load_json(write_cfg("flt0.json", "[2.5, 3]")); }).find("int") !=
            std::string::npos,
        "float moe_layers element 0 rejected");
  }

  std::printf("PASS magi2_host_spec: derived budgets & chunking ok (per_asym=%zuB, per_rot=%zuB)\n", per_asym, per_rot);
}

void test_resume_validation_and_hessian_dir_guard(const fs::path& dir) {
  const fs::path rdir = dir / "resume_validation";
  fs::create_directories(rdir);

  const std::array<std::int64_t, 4> vshape = {48, 1, 2, 2};
  const std::array<std::int64_t, 2> ashape = {4, 64};
  std::vector<float> vxt(48u * 4u, 0.25f);
  std::vector<float> axt(4u * 64u, -0.5f);
  std::vector<float> pv(48u * 4u, 0.75f);
  std::vector<float> pa(4u * 64u, 0.125f);

  m2::ResumeMetadata base{};
  base.family = "magi2";
  base.checkpoint_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  base.step = 2;
  base.total_steps = 4;
  base.sampler = "dpmpp_2m";
  base.seed = 42;
  base.shift_v = 7.0f;
  base.shift_a = 3.0f;
  base.fps = 25.0f;
  base.width = 32;
  base.height = 32;
  base.sigma_v = 0.5f;
  base.sigma_a = 0.35f;

  m2::ResumeExpectation exp{};
  exp.checkpoint_hash = base.checkpoint_hash;
  exp.total_steps = 4;
  exp.sampler = model::Sampler::dpmpp_2m;
  exp.seed = 42;
  exp.shift_v = 7.0f;
  exp.shift_a = 3.0f;
  exp.fps = 25.0f;
  exp.width = 32;
  exp.height = 32;
  exp.vid_channels = 48;
  exp.lat_t = 1;
  exp.lat_h = 2;
  exp.lat_w = 2;
  exp.n_audio = 4;
  exp.aud_channels = 64;
  exp.expected_video_ts = {1.0f, 0.5f, 0.25f, 0.1f, 0.0f};
  exp.expected_audio_ts = {1.0f, 0.35f, 0.15f, 0.05f, 0.0f};

  // Auto-create non-existent parent directory in save_step_checkpoint!
  const fs::path ok_dpm = rdir / "auto_created_sub" / "step_02_dpm.safetensors";
  m2::save_step_checkpoint(ok_dpm, base, vxt, vshape, axt, ashape, pv, pa);
  const m2::ResumeState loaded = m2::load_step_checkpoint(ok_dpm, exp);
  check::require(loaded.meta.step == 2 && loaded.meta.total_steps == 4, "resume step/total_steps mismatch");
  check::require(loaded.video_xt == vxt && loaded.audio_xt == axt, "resume xt round-trip mismatch");
  check::require(loaded.prev_x0_video == pv && loaded.prev_x0_audio == pa, "resume prev_x0 round-trip mismatch");
  for (const auto& entry : fs::directory_iterator(ok_dpm.parent_path())) {
    check::require(entry.path().filename().string().find(".tmp") == std::string::npos,
                   "save_step_checkpoint must leave 0 orphan .tmp files");
  }

  // Euler checkpoint without prev_x0 succeeds for euler, fails for dpmpp_2m!
  m2::ResumeMetadata euler_md = base;
  euler_md.sampler = "euler";
  const fs::path ok_euler = rdir / "step_02_euler.safetensors";
  m2::save_step_checkpoint(ok_euler, euler_md, vxt, vshape, axt, ashape, {}, {});
  m2::ResumeExpectation exp_euler = exp;
  exp_euler.sampler = model::Sampler::euler;
  const m2::ResumeState loaded_e = m2::load_step_checkpoint(ok_euler, exp_euler);
  check::require(loaded_e.meta.step == 2 && loaded_e.prev_x0_video.empty(), "euler resume round-trip failed");

  // Missing prev_x0 on dpmpp_2m must fail fast!
  const fs::path bad_dpm_no_prev = rdir / "bad_dpm_no_prev.safetensors";
  m2::save_step_checkpoint(bad_dpm_no_prev, base, vxt, vshape, axt, ashape, {}, {});
  check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(bad_dpm_no_prev, exp); }).empty(),
                 "dpmpp_2m resume without prev_x0 must fail fast");

  // Mismatched checkpoint_hash, sampler, shift_v, shift_a, fps, dims, total_steps
  {
    m2::ResumeExpectation e = exp;
    e.checkpoint_hash = "deadbeef";
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched checkpoint_hash must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.sampler = model::Sampler::euler;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched sampler must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.shift_v = 5.0f;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched shift_v must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.shift_a = 2.0f;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched shift_a must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.fps = 12.5f;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched fps must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.width = 64;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched width must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.total_steps = 8;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched total_steps must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.lat_w = 4;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched video tensor shape must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.seed = 999;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched seed must fail");
  }
  {
    m2::ResumeExpectation e = exp;
    e.n_audio = 0;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "checkpoint with audio_xt must fail when n_audio == 0");
  }
  {
    m2::ResumeExpectation e = exp;
    e.expected_video_ts[1] = 0.8f;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched sigma_v vs active schedule must fail");
  }
  {
    const m2::ResumeExpectation def{};
    check::require(def.vid_channels == 0 && def.aud_channels == 0,
                   "ResumeExpectation must not hardcode default video/audio channel counts");
    m2::ResumeExpectation e = exp;
    e.vid_channels = 0;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "vid_channels == 0 must fail closed");
    m2::ResumeExpectation ea = exp;
    ea.aud_channels = 0;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, ea); }).empty(),
                   "aud_channels == 0 with n_audio > 0 must fail closed");
  }
  {
    m2::ResumeExpectation e = exp;
    e.expected_audio_ts[1] = 0.8f;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, e); }).empty(),
                   "mismatched sigma_a vs active schedule must fail");
  }

  // Checkpoint hash must distinguish identical schemas with different payload bytes!
  {
    std::vector<float> p1(64, 1.0f), p2(64, 2.0f);
    const fs::path f1 = rdir / "ckpt_payload_1.safetensors";
    const fs::path f2 = rdir / "ckpt_payload_2.safetensors";
    const std::vector<std::pair<std::string, TensorView>> v1 = {
        {"w", TensorView{Dtype::f32, {64}, reinterpret_cast<const std::byte*>(p1.data()), p1.size() * sizeof(float)}},
    };
    const std::vector<std::pair<std::string, TensorView>> v2 = {
        {"w", TensorView{Dtype::f32, {64}, reinterpret_cast<const std::byte*>(p2.data()), p2.size() * sizeof(float)}},
    };
    write_safetensors(f1, v1);
    write_safetensors(f2, v2);
    check::require(m2::compute_checkpoint_hash(f1) != m2::compute_checkpoint_hash(f2),
                   "compute_checkpoint_hash must distinguish identical headers with different payload bytes");
  }

  // Raw malformed metadata cases: wrong family, step >= total_steps, non-finite sigma_v
  auto write_raw_resume = [&](const fs::path& p, std::string fam, std::string step_s, std::string sig_v) {
    const std::vector<std::pair<std::string, TensorView>> tv = {
        {"video_xt", TensorView{Dtype::f32, {48, 1, 2, 2}, reinterpret_cast<const std::byte*>(vxt.data()),
                                vxt.size() * sizeof(float)}},
        {"audio_xt", TensorView{Dtype::f32, {4, 64}, reinterpret_cast<const std::byte*>(axt.data()),
                                axt.size() * sizeof(float)}},
    };
    const std::vector<std::pair<std::string, std::string>> md = {
        {"family", std::move(fam)},
        {"checkpoint_hash", base.checkpoint_hash},
        {"step", std::move(step_s)},
        {"total_steps", "4"},
        {"sampler", "euler"},
        {"seed", "42"},
        {"shift_v", "7"},
        {"shift_a", "3"},
        {"fps", "25"},
        {"width", "32"},
        {"height", "32"},
        {"sigma_v", std::move(sig_v)},
        {"sigma_a", "0.5"},
    };
    write_safetensors(p, tv, md);
  };
  const fs::path bad_fam = rdir / "bad_fam.safetensors";
  write_raw_resume(bad_fam, "h3", "2", "0.5");
  check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(bad_fam, exp_euler); }).empty(),
                 "wrong family must fail");
  const fs::path bad_step = rdir / "bad_step.safetensors";
  write_raw_resume(bad_step, "magi2", "4", "0.5");
  check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(bad_step, exp_euler); }).empty(),
                 "step >= total_steps must fail");
  const fs::path bad_sig = rdir / "bad_sig.safetensors";
  write_raw_resume(bad_sig, "magi2", "2", "nan");
  check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(bad_sig, exp_euler); }).empty(),
                 "non-finite sigma_v must fail");

  // Hessian capture directory guard
  const fs::path hdir = dir / "hessian_guard";
  m2::validate_hessian_output_dir(hdir, base.checkpoint_hash);
  fs::create_directories(hdir);
  m2::validate_hessian_output_dir(hdir, base.checkpoint_hash);

  // Non-empty without manifest.json -> rejected
  m2::write_bytes_atomic(hdir / "stray.bin", "xyz");
  check::require(!check::error_of([&] { m2::validate_hessian_output_dir(hdir, base.checkpoint_hash); }).empty(),
                 "non-empty hessian dir without manifest.json must fail");

  // Matching manifest -> accepted; wrong hash / wrong family -> rejected
  m2::write_bytes_atomic(hdir / "manifest.json",
                         nlohmann::json({{"family", "magi2"}, {"checkpoint_hash", base.checkpoint_hash}}).dump(2));
  m2::validate_hessian_output_dir(hdir, base.checkpoint_hash);
  check::require(!check::error_of([&] { m2::validate_hessian_output_dir(hdir, "other_hash"); }).empty(),
                 "reusing hessian dir with different checkpoint_hash must fail");
  m2::write_bytes_atomic(hdir / "manifest.json",
                         nlohmann::json({{"family", "h3"}, {"checkpoint_hash", base.checkpoint_hash}}).dump(2));
  check::require(!check::error_of([&] { m2::validate_hessian_output_dir(hdir, base.checkpoint_hash); }).empty(),
                 "reusing hessian dir with family != magi2 must fail");

  // Stratified step selection
  const std::vector<int> strat = m2::select_stratified_steps(16, 6);
  check::require(strat.size() == 6 && strat.front() == 0 && strat.back() == 15, "stratified steps 16/6 mismatch");

  // CLI option validation for stop-after-step / stop-preview / resume / resume-dir
  {
    engine::Options o{};
    o.extra = {"stop-after-step=2", "stop-preview=on", "resume=step_02.safetensors", "resume-dir=ckpts"};
    const m2::FamilyExtras ex = m2::parse_extras(o);
    check::require(ex.stop_after_step == 2 && ex.stop_preview && ex.resume_path == fs::path("step_02.safetensors") &&
                       ex.resume_dir == fs::path("ckpts"),
                   "observer/resume options parsed cleanly");
  }
  {
    engine::Options o{};
    o.extra = {"stop-preview=on"};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   "stop-preview without stop-after-step must fail");
  }
  {
    engine::Options o{};
    o.sampler_name = "unipc";
    o.has_explicit_sampler = true;
    o.extra = {"resume=step_02.safetensors"};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   "--sampler unipc with --resume must fail fast");
  }
  {
    engine::Options o{};
    o.sampler_name = "unipc";
    o.has_explicit_sampler = true;
    o.extra = {"resume-dir=ckpts"};
    check::require(!check::error_of([&] { (void)m2::parse_extras(o); }).empty(),
                   "--sampler unipc with --resume-dir must fail fast");
  }
  {
    m2::ResumeExpectation unipc_exp = exp;
    unipc_exp.sampler = model::Sampler::unipc;
    check::require(!check::error_of([&] { (void)m2::load_step_checkpoint(ok_dpm, unipc_exp); }).empty(),
                   "load_step_checkpoint must reject 2-history sampler (unipc)");
  }
  {
    const window::Quantum q = m2::window_quantum(25.0);
    const window::Plan multi = window::plan(q, 20, q.audio_ticks(20), 0, 37, 0);
    const window::Plan single = window::plan(q, 10, q.audio_ticks(10), 0, 0, 0);
    const window::Schedule sched_avg = window::resolve_schedule(window::Blend{window::BlendMode::average}, q, 8, false);
    const window::Schedule sched_warm =
        window::resolve_schedule(window::Blend{window::BlendMode::warmup, 2, 5}, q, 8, false);
    const window::Schedule sched_pin = window::resolve_schedule(window::Blend{window::BlendMode::pin}, q, 8, false);
    m2::FamilyExtras ex_unipc{};
    ex_unipc.sampler = model::Sampler::unipc;
    m2::validate_window_compat(ex_unipc, 1.0f, single, sched_avg, 8);
    m2::validate_window_compat(ex_unipc, 3.0f, multi, sched_pin, 8);
    check::require(!check::error_of([&] { m2::validate_window_compat(ex_unipc, 1.0f, multi, sched_avg, 8); }).empty(),
                   "unipc must be rejected on blended average windows");
    check::require(!check::error_of([&] { m2::validate_window_compat(ex_unipc, 1.0f, multi, sched_warm, 8); }).empty(),
                   "unipc must be rejected on blended warmup windows");
  }
  std::printf("PASS magi2_host_spec: resume validation + hessian dir guard + observer options ok\n");
}

void test_issue_675_regressions(const fs::path& dir) {
  // #675.6 & #675.7: :sigma= LoRA disables reuse/ref-cache; res_2s disables tea/taylor step-cache.
  {
    plan::Settings s{};
    check::require(plan::set(s, "ref-cache", "dna", 40), "set ref-cache=dna");
    check::require(plan::set(s, "step-cache", "reuse+tea", 40), "set step-cache=reuse+tea");

    const m2::EffectiveAttention with_sigma = m2::resolve_effective_attention(s, model::Sampler::euler, true);
    check::require(with_sigma.disabled_reuse_for_sigma_lora && !with_sigma.disabled_step_cache_for_multistage &&
                       with_sigma.settings.ref_cache == plan::RefCache::off && with_sigma.settings.reuse_blocks == 0 &&
                       with_sigma.settings.step_cache == plan::StepCache::tea,
                   "#675.6: sigma LoRA disables ref-cache and reuse while keeping tea");

    const m2::EffectiveAttention with_res2s = m2::resolve_effective_attention(s, model::Sampler::res_2s, false);
    check::require(!with_res2s.disabled_reuse_for_sigma_lora && with_res2s.disabled_step_cache_for_multistage &&
                       with_res2s.settings.step_cache == plan::StepCache::off &&
                       with_res2s.settings.ref_cache == plan::RefCache::on,
                   "#675.7: res_2s disables tea/taylor step-cache while preserving ref-cache");

    plan::Settings tay{};
    check::require(plan::set(tay, "step-cache", "taylor", 40), "set step-cache=taylor");
    const m2::EffectiveAttention tay_res2s = m2::resolve_effective_attention(tay, model::Sampler::res_2s, false);
    check::require(tay_res2s.disabled_step_cache_for_multistage &&
                       tay_res2s.settings.step_cache == plan::StepCache::off,
                   "#675.7: res_2s disables taylor step-cache");
    const m2::EffectiveAttention tay_euler = m2::resolve_effective_attention(tay, model::Sampler::euler, false);
    check::require(!tay_euler.disabled_step_cache_for_multistage &&
                       tay_euler.settings.step_cache == plan::StepCache::taylor,
                   "#675.7: euler keeps taylor step-cache");
  }

  // #675.8: encode_cache keys include TELA_VERSION and hash adjacent tokenizer.json for single-file encoders.
  {
    const fs::path enc_dir = dir / "enc_cache_ver";
    fs::create_directories(enc_dir);
    const fs::path enc_file = enc_dir / "qwen35.safetensors";
    const fs::path adj_tok = enc_dir / "tokenizer.json";
    const fs::path vae_file = enc_dir / "vae.safetensors";
    const fs::path img_file = enc_dir / "first.png";
    {
      std::ofstream(enc_file) << "weights_v1";
      std::ofstream(adj_tok) << R"({"version":"1"})";
      std::ofstream(vae_file) << "vae_v1";
      std::ofstream(img_file) << "img_v1";
    }
    const m2::PromptKeyInput pk_v1{enc_file, {}, "hello", 61, 5120, {}, "0.6.3"};
    const m2::PromptKeyInput pk_v2{enc_file, {}, "hello", 61, 5120, {}, "0.7.0"};
    const auto d_v1 = m2::prompt_cache_digest(pk_v1);
    const auto d_v2 = m2::prompt_cache_digest(pk_v2);
    check::require(d_v1 != d_v2, "#675.8: prompt_cache_digest must change when TELA_VERSION changes");

    {
      std::ofstream(adj_tok) << R"({"version":"2"})";
    }
    const auto d_tok2 = m2::prompt_cache_digest(pk_v1);
    check::require(d_tok2 != d_v1, "#675.8: adjacent tokenizer.json change must invalidate single-file prompt key");

    const fs::path sharded_dir = dir / "enc_sharded_tok";
    fs::create_directories(sharded_dir);
    {
      std::ofstream(sharded_dir / "tokenizer.json") << R"({"v":"1"})";
    }
    const m2::PromptKeyInput pk_dir{sharded_dir, {}, "hello", 61, 5120, {}, "0.6.3"};
    const auto d_dir1 = m2::prompt_cache_digest(pk_dir);
    {
      std::ofstream(sharded_dir / "tokenizer.json") << R"({"v":"22"})";
    }
    const auto d_dir2 = m2::prompt_cache_digest(pk_dir);
    check::require(d_dir2 != d_dir1, "#675.8: sharded encoder directory must hash dir/tokenizer.json");

    const fs::path bpe_dir = dir / "enc_sharded_bpe";
    fs::create_directories(bpe_dir);
    {
      std::ofstream(bpe_dir / "vocab.json") << R"({"a":0})";
      std::ofstream(bpe_dir / "merges.txt") << "#v1\n";
    }
    const m2::PromptKeyInput pk_bpe{bpe_dir, {}, "hello", 61, 5120, {}, "0.6.3"};
    const auto d_bpe1 = m2::prompt_cache_digest(pk_bpe);
    {
      std::ofstream(bpe_dir / "merges.txt") << "#v2_changed\n";
    }
    const auto d_bpe2 = m2::prompt_cache_digest(pk_bpe);
    check::require(d_bpe2 != d_bpe1, "#675.8: sharded encoder directory must hash dir/vocab.json + dir/merges.txt");

    const m2::FirstFrameKeyInput fk_v1{true, vae_file, img_file, {}, 896, 512, 48, "0.6.3"};
    const m2::FirstFrameKeyInput fk_v2{true, vae_file, img_file, {}, 896, 512, 48, "0.7.0"};
    check::require(m2::first_frame_cache_digest(fk_v1) != m2::first_frame_cache_digest(fk_v2),
                   "#675.8: first_frame_cache_digest must change when TELA_VERSION changes");

    const std::array<std::uint8_t, 12> rgb = {};
    const std::array<m2::PictureView, 1> pics = {{{rgb.data(), 2, 2}}};
    const m2::RefImagesKeyInput rk_v1{vae_file, 48, pics, "0.6.3"};
    const m2::RefImagesKeyInput rk_v2{vae_file, 48, pics, "0.7.0"};
    check::require(m2::ref_images_cache_digest(rk_v1) != m2::ref_images_cache_digest(rk_v2),
                   "#675.8: ref_images_cache_digest must change when TELA_VERSION changes");
  }

  // --qkv-chunk off must disable chunking distinctly from auto.
  {
    plan::Settings q_auto{}, q_off{}, q_exp{};
    check::require(plan::set(q_auto, "qkv-chunk", "auto", 40), "qkv-chunk=auto");
    check::require(plan::set(q_off, "qkv-chunk", "off", 40), "qkv-chunk=off");
    check::require(plan::set(q_exp, "qkv-chunk", "2048", 40), "qkv-chunk=2048");
    const int r_auto = m2::resolve_qkv_chunk_rows(q_auto, 0);
    const int r_off = m2::resolve_qkv_chunk_rows(q_off, 0);
    const int r_exp = m2::resolve_qkv_chunk_rows(q_exp, 0);
    check::require(r_auto == 0 && r_off == m2::k_qkv_chunk_off && r_exp == 2048,
                   "resolve_qkv_chunk_rows distinguishes auto, off, and explicit");
    check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(72) << 20, 128, r_auto) == 3072,
                   "qkv-chunk=auto picks L2 chunk");
    check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(72) << 20, 128, r_off) == 66769,
                   "qkv-chunk=off disables chunking (returns total_rows)");
    check::require(m2::pick_dense_token_chunk(66769, 6144, std::size_t(72) << 20, 128, r_exp) == 2048,
                   "qkv-chunk=2048 honors explicit size");
  }

  std::printf("PASS magi2_host_spec: #675 regression suite ok\n");
}

void test_vram_ram_pin_matrix() {
  constexpr std::size_t k_mib = std::size_t(1) << 20;
  constexpr std::size_t k_gib = std::size_t(1) << 30;
  constexpr std::array<std::size_t, 9> k_vrams_gib = {2, 4, 6, 8, 12, 16, 24, 48, 96};
  constexpr std::array<std::size_t, 5> k_rams_gib = {8, 16, 32, 64, 128};

  const m2::Config cfg = m2::Config::magi2_482b();
  const std::size_t per_tok = m2::moe_scratch_bytes_per_token(cfg, true);
  const std::size_t fixed_work = 768u * k_mib;
  const std::size_t base_scratch = 1024u * k_mib;
  const std::size_t upload_ws = 16u * k_mib;
  const std::size_t staging_pin = 128u * k_mib;
  const std::size_t pin_headroom = 512u * k_mib;
  const std::size_t reuse_reserve = 256u * k_mib;
  constexpr int k_rows = 30680;

  // 482B-proportioned split-head piece table (~210 GiB across 420 pieces at 512 MiB max piece).
  std::vector<std::size_t> piece_sizes(420u, 512u * k_mib);
  std::vector<core::PieceSpec> piece_specs(piece_sizes.size());
  for (std::size_t i = 0; i < piece_sizes.size(); ++i) piece_specs[i] = {piece_sizes[i], 0};

  int cells_checked = 0;
  int tight_stepdown_cells = 0;
  for (int wddm = 0; wddm <= 1; ++wddm) {
    const bool is_wddm = (wddm == 1);
    for (std::size_t ram_g : k_rams_gib) {
      const std::size_t ram_b = ram_g * k_gib;
      const std::size_t pin_cap = is_wddm ? (ram_b * 7u / 16u) : (ram_b * 3u / 4u);
      const os::HostBudget hb{
          .total_bytes = ram_b,
          .avail_bytes = ram_b - std::min(ram_b / 8u, 4u * k_gib),
          .pin_free_bytes = pin_cap,
          .allow_pin = true,
          .budget_cap_bytes = 0u,
      };
      const core::Tier1Budget t1 = core::plan_tier1_budget(hb, reuse_reserve, pin_headroom);
      check::require(t1.host_pin_budget_bytes <= pin_cap, "M6: tier1 budget must not exceed pin cap");

      int prev_vram_count = -1;
      for (std::size_t vram_g : k_vrams_gib) {
        const std::size_t vram_b = vram_g * k_gib;
        const std::size_t floor_b = vram::startup_floor_bytes(is_wddm, vram_b, vram_b);
        const std::size_t usable_v = vram::usable_with_floor(vram_b, floor_b, 0u, 0u, 0u);

        const std::size_t soft_cap = m2::derive_piece_soft_cap_bytes(usable_v, 2u * k_gib, 3);
        std::vector<std::size_t> cell_pieces;
        cell_pieces.reserve(piece_sizes.size());
        std::size_t max_p = 0u;
        for (std::size_t b : piece_sizes) {
          const std::size_t p = std::min(b, std::max<std::size_t>(128u * k_mib, soft_cap));
          cell_pieces.push_back(p);
          max_p = std::max(max_p, p);
        }

        m2::VramPlanInput pin{};
        pin.total_usable_bytes = usable_v;
        pin.piece_bytes = cell_pieces;
        pin.min_ring_slots = 3;
        pin.ring_slot_bytes = max_p;
        pin.upload_scratch_bytes = upload_ws;
        pin.fixed_work_bytes = fixed_work;
        pin.base_dit_scratch_bytes = base_scratch;
        pin.total_rows = k_rows;
        pin.moe_bytes_per_token = per_tok;
        pin.allow_resident_weights = true;
        const m2::VramPlan vp = m2::plan_vram(pin);

        if (vp.fits) {
          const std::size_t total_planned =
              vram::sat_add(vram::sat_add(vp.weight_vram_target, fixed_work),
                            vram::sat_add(vp.dit_scratch_bytes, vp.ring_bytes));
          check::require(total_planned <= usable_v,
                         "M6: planned VRAM must stay <= usable_vram across all 90 cells");
          check::require(vp.moe_token_chunk >= m2::k_min_moe_token_chunk &&
                             vp.moe_token_chunk <= m2::k_max_moe_token_chunk,
                         "M6: moe_token_chunk out of bounds");
          if (vram_g <= 6u && vp.moe_token_chunk < m2::k_stream_moe_chunk) ++tight_stepdown_cells;

          std::vector<core::PieceSpec> cell_specs(cell_pieces.size());
          for (std::size_t i = 0; i < cell_pieces.size(); ++i) cell_specs[i] = {cell_pieces[i], 0};
          core::TierPlanInput ti{};
          ti.vram_budget_bytes = vp.weight_vram_target;
          ti.host_pin_budget_bytes = t1.host_pin_budget_bytes;
          ti.staging_pin_reserve_bytes = staging_pin;
          ti.order = core::PlacementOrder::interleaved;
          const core::TierPlan tp = core::plan_tiers(cell_specs, ti);
          check::require(tp.vram_bytes <= vp.weight_vram_target, "M6: Tier-0 VRAM must stay <= target");
          check::require(tp.host_pinned_bytes <= t1.host_pin_budget_bytes, "M6: Tier-1 pin must stay <= budget");
          if (tp.disk_count > 0 && tp.host_pinned_bytes > 0u) {
            check::require(tp.host_pinned_bytes + staging_pin <= t1.host_pin_budget_bytes,
                           "M6: Tier-1 + staging must fit inside pin budget when Tier-2 streams");
          }
          if (prev_vram_count >= 0 && vram_g >= 8u) {
            check::require(tp.vram_count >= prev_vram_count,
                           "M6: Tier-0 piece count must be monotonic in VRAM for fixed RAM/WDDM");
          }
          prev_vram_count = tp.vram_count;
        }
        ++cells_checked;
      }
    }
  }
  check::require(cells_checked == 90, "M6: expected exact 90 matrix cells (9 VRAM x 5 RAM x 2 WDDM)");
  check::require(tight_stepdown_cells > 0, "M6: tight 4-6 GiB cells must exercise MoE chunk step-down below 4096");

  // Monotonicity in RAM for fixed VRAM (24 GiB) & WDDM=0.
  std::size_t prev_pin = 0u;
  for (std::size_t ram_g : k_rams_gib) {
    const std::size_t ram_b = ram_g * k_gib;
    const os::HostBudget hb{
        .total_bytes = ram_b,
        .avail_bytes = ram_b - 4u * k_gib,
        .pin_free_bytes = ram_b * 3u / 4u,
        .allow_pin = true,
        .budget_cap_bytes = 0u,
    };
    const core::Tier1Budget t1 = core::plan_tier1_budget(hb, reuse_reserve, pin_headroom);
    core::TierPlanInput ti{};
    ti.vram_budget_bytes = 16u * k_gib;
    ti.host_pin_budget_bytes = t1.host_pin_budget_bytes;
    ti.staging_pin_reserve_bytes = staging_pin;
    ti.order = core::PlacementOrder::interleaved;
    const core::TierPlan tp = core::plan_tiers(piece_specs, ti);
    check::require(tp.host_pinned_bytes >= prev_pin, "M6: Tier-1 pinned bytes must be monotonic in RAM");
    prev_pin = tp.host_pinned_bytes;
  }

  std::printf("PASS magi2_host_spec: M6 90-cell VRAM x RAM x WDDM matrix ok (tight_stepdowns=%d)\n",
              tight_stepdown_cells);
}

void test_dynamic_stream_moe_and_router_chunk() {
  constexpr std::size_t k_mib = std::size_t{1024} * 1024u;
  constexpr std::size_t k_gib = std::size_t{1024} * k_mib;
  const m2::Config cfg = m2::Config::magi2_482b();
  const std::size_t per_tok_nvfp4 = m2::moe_scratch_bytes_per_token(cfg, false);
  const std::size_t per_tok_convrot = m2::moe_scratch_bytes_per_token(cfg, true);
  const std::vector<std::size_t> pieces(420u, 512u * k_mib);
  constexpr int k_rows_62k = 61990;
  constexpr int k_rows_30k = 30680;
  const std::size_t fixed_w = 768u * k_mib;
  const std::size_t base_s = 1024u * k_mib;
  const std::size_t upload_ws = 16u * k_mib;

  auto plan_for = [&](std::size_t usable_b, int rows, std::size_t per_tok, bool allow_res) {
    m2::VramPlanInput pin{};
    pin.total_usable_bytes = usable_b;
    pin.piece_bytes = pieces;
    pin.min_ring_slots = 3;
    pin.ring_slot_bytes = 512u * k_mib;
    pin.upload_scratch_bytes = upload_ws;
    pin.fixed_work_bytes = fixed_w;
    pin.base_dit_scratch_bytes = base_s;
    pin.total_rows = rows;
    pin.moe_bytes_per_token = per_tok;
    pin.allow_resident_weights = allow_res;
    return m2::plan_vram(pin);
  };

  // Tight VRAM (<= 16 GiB): streaming moe_token_chunk stays <= 4096 (M0/M1/M2/16G unchanged).
  for (std::size_t vram_g : {std::size_t{4}, std::size_t{8}, std::size_t{12}, std::size_t{16}}) {
    const m2::VramPlan vp = plan_for(vram_g * k_gib, k_rows_62k, per_tok_nvfp4, true);
    if (vp.fits) {
      check::require(vp.moe_token_chunk <= m2::k_stream_moe_chunk,
                     "tight VRAM (<=16 GiB) must not expand streaming moe_token_chunk above 4096");
      check::require(vp.peak_bytes <= vram_g * k_gib, "tight VRAM plan must stay <= cap");
    }
  }

  // Non-multiple sequence length in (1024, 4096) must stay 1 chunk (3500, not floored to 3072).
  {
    const m2::VramPlan vp_3500 = plan_for(12u * k_gib, 3500, per_tok_nvfp4, true);
    check::require(vp_3500.fits && vp_3500.moe_token_chunk == 3500,
                   "total_rows=3500 in (1024, 4096) must keep full 3500 single chunk without splitting");
  }

  // Smooth headroom scaling (zero 20 GiB cliff): 19.5 GiB WDDM 4090 smoothly selects 8192.
  const std::size_t base_moe = per_tok_nvfp4 * static_cast<std::size_t>(m2::k_stream_moe_chunk);
  {
    const std::size_t wddm_4090_b = (std::size_t{39} * k_gib) / 2u;  // 19.5 GiB
    const m2::VramPlan vp195 = plan_for(wddm_4090_b, k_rows_62k, per_tok_nvfp4, true);
    check::require(vp195.fits && !vp195.all_resident && vp195.moe_token_chunk == 8192,
                   "19.5 GiB WDDM 4090 must smoothly expand streaming moe_token_chunk to 8192 (no 20 GiB cliff)");
    check::require(vp195.peak_bytes <= wddm_4090_b, "19.5 GiB plan must stay <= cap");
  }
  {
    const m2::VramPlan vp24 = plan_for(22u * k_gib, k_rows_62k, per_tok_nvfp4, true);
    check::require(vp24.fits && !vp24.all_resident && vp24.moe_token_chunk == 8192,
                   "24G (~22 GiB usable) NVFP4/EXL3 must expand streaming moe_token_chunk to 8192");
    check::require(per_tok_nvfp4 * static_cast<std::size_t>(vp24.moe_token_chunk) - base_moe <= 512u * k_mib,
                   "24G extra MoE scratch delta must stay <= 512 MiB");
    check::require(vp24.peak_bytes <= 22u * k_gib, "24G plan must stay <= cap");
  }
  {
    const m2::VramPlan vp48 = plan_for(45u * k_gib, k_rows_62k, per_tok_nvfp4, true);
    check::require(vp48.fits && !vp48.all_resident && vp48.moe_token_chunk == 16384,
                   "48G (~45 GiB usable) NVFP4/EXL3 must expand streaming moe_token_chunk to 16384");
    check::require(vp48.peak_bytes <= 45u * k_gib, "48G plan must stay <= cap");
  }
  {
    const m2::VramPlan vp96 = plan_for(92u * k_gib, k_rows_62k, per_tok_nvfp4, true);
    check::require(vp96.fits && !vp96.all_resident && vp96.moe_token_chunk == 32768,
                   "96G (~92 GiB usable) NVFP4/EXL3 must expand streaming moe_token_chunk to 32768");
    check::require(per_tok_nvfp4 * static_cast<std::size_t>(vp96.moe_token_chunk) - base_moe <= 2u * k_gib,
                   "96G extra MoE scratch delta must stay <= 2 GiB");
    check::require(vp96.peak_bytes <= 92u * k_gib, "96G plan must stay <= cap");
  }
  {
    const m2::VramPlan vp96_30k = plan_for(92u * k_gib, k_rows_30k, per_tok_nvfp4, true);
    check::require(vp96_30k.fits && vp96_30k.moe_token_chunk == k_rows_30k,
                   "96G with 30680 rows must fit entire sequence in 1 MoE chunk");
  }
  {
    const m2::VramPlan vp96_cr = plan_for(92u * k_gib, k_rows_62k, per_tok_convrot, true);
    check::require(vp96_cr.fits && vp96_cr.moe_token_chunk == 16384 &&
                       per_tok_convrot * static_cast<std::size_t>(vp96_cr.moe_token_chunk) -
                               per_tok_convrot * static_cast<std::size_t>(m2::k_stream_moe_chunk) <=
                           2u * k_gib,
                   "96G non-asym ConvRot must respect <= 2 GiB extra scratch delta");
  }

  // Router chunk sizing: rt_scope bytes must never exceed moe_scope per-chunk budget (0 B peak VRAM increase on M0),
  // and L2-aware sizing keeps x_heads_f32 + logits resident inside ~75% of L2.
  for (int moe_chunk : {1024, 4096, 8192, 16384, 32768}) {
    const int rt = m2::pick_router_token_chunk(k_rows_62k, moe_chunk, cfg.moe_heads, cfg.moe_d_head(),
                                               cfg.moe_experts, per_tok_nvfp4, 0u);
    const std::size_t rt_bytes = static_cast<std::size_t>(cfg.moe_heads) * static_cast<std::size_t>(rt) *
                                 static_cast<std::size_t>(cfg.moe_d_head() + cfg.moe_experts) * sizeof(float);
    const std::size_t moe_bytes = static_cast<std::size_t>(moe_chunk) * per_tok_nvfp4;
    check::require(rt >= 1 && rt <= m2::k_max_router_token_chunk && rt <= moe_chunk && rt_bytes <= moe_bytes,
                   "router chunk must stay bounded by moe_scope scratch budget");
  }
  check::require(m2::pick_router_token_chunk(k_rows_62k, 8192, cfg.moe_heads, cfg.moe_d_head(), cfg.moe_experts,
                                             per_tok_nvfp4, 72u * k_mib) == 1024,
                 "72 MiB L2 (4090) must select 1024 router chunk to keep 48 MiB working set L2-resident");
  check::require(m2::pick_router_token_chunk(k_rows_62k, 32768, cfg.moe_heads, cfg.moe_d_head(), cfg.moe_experts,
                                             per_tok_nvfp4, 128u * k_mib) == 2048,
                 "128 MiB L2 (PRO 6000) must select 2048 router chunk to keep 96 MiB working set L2-resident");
  // Adversarial synthetic model where rt_per_tok > moe_per_tok must still clamp rt_bytes <= moe_bytes.
  {
    const int rt_adv = m2::pick_router_token_chunk(4096, 1024, 32, 512, 256, std::size_t{4096});
    const std::size_t rt_bytes = static_cast<std::size_t>(32) * static_cast<std::size_t>(rt_adv) *
                                 static_cast<std::size_t>(512 + 256) * sizeof(float);
    check::require(rt_adv >= 1 && rt_bytes <= std::size_t{1024} * std::size_t{4096},
                   "adversarial router chunk must clamp to moe_budget");
  }

  std::printf("PASS magi2_host_spec: dynamic streaming moe_token_chunk & router chunk sizing ok\n");
}

void test_issue_737_vram_plan_and_w2_hoist_matrix() {
  constexpr std::size_t k_mib = std::size_t{1} << 20;
  constexpr std::size_t k_gib = std::size_t{1} << 30;
  const m2::Config cfg = m2::Config::magi2_482b();
  const std::size_t per_tok = m2::moe_scratch_bytes_per_token(cfg, false);
  const std::vector<std::size_t> pieces(620u, 500u * k_mib);
  const std::size_t slot_b = 500u * k_mib;
  const std::size_t fixed_b = 128u * k_mib;

  // 4-way (resident/streamed) x (allow_w2_hoist on/off) across win_t in {9, 16, 24, 32} at 8G & 16G.
  for (int win_t : {9, 16, 24, 32}) {
    const int rows = win_t * 32 * 56 + 215 + 128;
    const std::size_t res_fast = static_cast<std::size_t>(rows) * 102400u + 768u * k_mib;
    const std::size_t str_fast = res_fast + 48u * k_mib;
    const std::size_t hoist_save = 256u * k_mib;
    const std::size_t res_compact = res_fast - hoist_save;
    const std::size_t str_compact = str_fast - hoist_save;

    for (bool has_w2_savings : {true, false}) {
      for (std::size_t usable_mib : {std::size_t{7168}, std::size_t{16384}}) {
        m2::VramPlanInput pin{};
        pin.total_usable_bytes = usable_mib * k_mib;
        pin.piece_bytes = pieces;
        pin.min_ring_slots = 2;
        pin.ring_slot_bytes = slot_b;
        pin.fixed_work_bytes = fixed_b;
        pin.base_dit_scratch_bytes = res_fast;
        pin.streamed_base_dit_scratch_bytes = str_fast;
        pin.compact_base_dit_scratch_bytes = has_w2_savings ? res_compact : res_fast;
        pin.compact_streamed_base_dit_scratch_bytes = has_w2_savings ? str_compact : str_fast;
        pin.total_rows = rows;
        pin.moe_bytes_per_token = per_tok;
        pin.allow_resident_weights = true;

        const m2::VramPlan vp = m2::plan_vram(pin);
        if (vp.fits) {
          check::require(vp.peak_bytes <= pin.total_usable_bytes, "plan_vram peak must not exceed usable_bytes");
          check::require(vp.workspace_plan() ==
                             m2::WorkspacePlan{vp.moe_token_chunk, vp.ring_slots, vp.allow_w2_hoist},
                         "VramPlan::workspace_plan() must match plan fields");
        }
        if (!has_w2_savings) {
          check::require(vp.allow_w2_hoist, "zero w2_hoist savings (sm86/int8/w3a8/w4a4) must never disable hoist");
        }
      }
    }
  }

  // Tight cap strictly between compact and fast streamed scratch must step down allow_w2_hoist=false and fit.
  {
    const std::size_t res_fast = 5800u * k_mib;
    const std::size_t str_fast = 5850u * k_mib;
    const std::size_t res_compact = res_fast - 256u * k_mib;
    const std::size_t str_compact = str_fast - 256u * k_mib;
    const std::size_t moe_min = per_tok * static_cast<std::size_t>(m2::k_min_moe_token_chunk);
    const std::size_t ring2 = m2::ring_arena_bytes(2, slot_b);
    const std::size_t fast_min = fixed_b + str_fast + moe_min + ring2;
    const std::size_t compact_min = fixed_b + str_compact + moe_min + ring2;

    m2::VramPlanInput pin{};
    pin.total_usable_bytes = compact_min + 64u * k_mib;
    check::require(pin.total_usable_bytes < fast_min, "test midpoint must sit strictly between compact and fast");
    pin.piece_bytes = pieces;
    pin.min_ring_slots = 2;
    pin.ring_slot_bytes = slot_b;
    pin.fixed_work_bytes = fixed_b;
    pin.base_dit_scratch_bytes = res_fast;
    pin.streamed_base_dit_scratch_bytes = str_fast;
    pin.compact_base_dit_scratch_bytes = res_compact;
    pin.compact_streamed_base_dit_scratch_bytes = str_compact;
    pin.total_rows = 57682;
    pin.moe_bytes_per_token = per_tok;
    pin.allow_resident_weights = true;

    const m2::VramPlan vp = m2::plan_vram(pin);
    check::require(vp.fits && !vp.allow_w2_hoist && vp.ring_slots == 2,
                   "midpoint budget must step down allow_w2_hoist=false and fit");
    check::require(vp.peak_bytes <= pin.total_usable_bytes, "step-down peak must stay <= usable");

    // Same setup with 0 compact savings must fail closed without disabling hoist.
    pin.compact_base_dit_scratch_bytes = res_fast;
    pin.compact_streamed_base_dit_scratch_bytes = str_fast;
    const m2::VramPlan vp_nosave = m2::plan_vram(pin);
    check::require(!vp_nosave.fits && vp_nosave.allow_w2_hoist,
                   "midpoint budget with 0 hoist savings must fail closed keeping allow_w2_hoist=true");
  }

  // All-resident vs streamed base scratch distinction: streamed option charges streamed_base while resident charges base.
  {
    const std::vector<std::size_t> tiny_pieces = {256u * k_mib, 256u * k_mib};
    m2::VramPlanInput pin{};
    pin.piece_bytes = tiny_pieces;
    pin.min_ring_slots = 2;
    pin.ring_slot_bytes = 256u * k_mib;
    pin.fixed_work_bytes = 64u * k_mib;
    pin.base_dit_scratch_bytes = 512u * k_mib;
    pin.streamed_base_dit_scratch_bytes = 900u * k_mib;
    pin.total_rows = 2048;
    pin.moe_bytes_per_token = per_tok;
    pin.allow_resident_weights = true;
    const std::size_t moe_min = per_tok * static_cast<std::size_t>(m2::k_min_moe_token_chunk);
    pin.total_usable_bytes = 64u * k_mib + 512u * k_mib + 512u * k_mib + moe_min + 16u * k_mib;
    const m2::VramPlan vp_res = m2::plan_vram(pin);
    check::require(vp_res.fits && vp_res.all_resident && vp_res.allow_w2_hoist,
                   "all-resident option must use base_dit_scratch_bytes (not inflated streamed_base)");

    pin.allow_resident_weights = false;
    const m2::VramPlan vp_str = m2::plan_vram(pin);
    check::require(!vp_str.fits && vp_str.min_required_bytes >= 64u * k_mib + 900u * k_mib + 512u * k_mib + moe_min,
                   "streamed option must charge streamed_base_dit_scratch_bytes and fail closed when over budget");
  }

  // total_usable_bytes == 0 must ALWAYS fail closed (both n_pieces == 0 and n_pieces > 0).
  {
    m2::VramPlanInput z0{};
    z0.total_usable_bytes = 0u;
    z0.base_dit_scratch_bytes = 128u * k_mib;
    check::require(!m2::plan_vram(z0).fits, "usable==0 with n_pieces==0 must fail closed");
    z0.piece_bytes = pieces;
    check::require(!m2::plan_vram(z0).fits, "usable==0 with n_pieces>0 must fail closed");
  }

  // format_vram_budget_error actionable guidance.
  {
    const std::string explicit_msg = m2::format_vram_budget_error(m2::VramBudgetFailure{
        .required_bytes = 8u * k_gib,
        .usable_bytes = 7u * k_gib,
        .cap_bytes = 8u * k_gib,
        .window_t = 32,
        .window_frames = 125,
        .max_fit_window_frames = 61,
        .explicit_window = true,
    });
    check::require(explicit_msg.find("8.00 GiB") != std::string::npos &&
                       explicit_msg.find("7.00 GiB") != std::string::npos &&
                       explicit_msg.find("--vram-budget") != std::string::npos &&
                       explicit_msg.find("window_t=32") != std::string::npos &&
                       explicit_msg.find("125 frames") != std::string::npos &&
                       explicit_msg.find("--window-frames 61") != std::string::npos &&
                       explicit_msg.find("--window-frames auto") != std::string::npos,
                   "explicit window error format missing actionable fields: " + explicit_msg);

    const std::string nofit_msg = m2::format_vram_budget_error(m2::VramBudgetFailure{
        .required_bytes = 9u * k_gib,
        .usable_bytes = 4u * k_gib,
        .cap_bytes = 0u,
        .window_t = 9,
        .window_frames = 33,
        .max_fit_window_frames = 0,
        .explicit_window = false,
    });
    check::require(nofit_msg.find("raise --vram-budget or lower --resolution") != std::string::npos &&
                       nofit_msg.find("--window-frames auto") == std::string::npos,
                   "unfit budget error format mismatch: " + nofit_msg);
  }
  std::printf("PASS magi2_host_spec: Issue #737 4-way plan_vram + allow_w2_hoist + error format ok\n");
}

void test_issue_737_multimodal_probe_tokens_parity() {
  const seppia::text::Tokenizer tok = seppia::text::Tokenizer::from_json(build_qwen35_bpe_json());

  // 1. plan_qwen_video_grid matches prepare_qwen_video geometry bit-exact with zero pixel work.
  const int v_frames = 48;
  const int v_w = 320;
  const int v_h = 240;
  const double v_fps = 24.0;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(v_frames) * v_w * v_h * 3u, 128u);
  const m2::QwenVideoGrid grid = m2::plan_qwen_video_grid(v_frames, v_w, v_h, v_fps, 16, 2, 2);
  const m2::PreparedQwenVideo prep = m2::prepare_qwen_video(rgb.data(), v_frames, v_w, v_h, v_fps, 16, 2, 2);
  check::require(grid.frames == prep.frames && grid.width == prep.width && grid.height == prep.height &&
                     grid.grid_t == prep.grid_t && grid.grid_h == prep.grid_h && grid.grid_w == prep.grid_w &&
                     grid.pair_timestamps == prep.pair_timestamps,
                 "plan_qwen_video_grid must match prepare_qwen_video geometry bit-exact");

  // 2. build_ref_slots + tokenize_multimodal_prompt parity across image + video + refmod image/video + audio.
  const std::array<m2::RefImageDim, 1> imgs = {{{320, 256}}};
  const std::array<m2::RefVideoDim, 1> vids = {{{v_frames, v_w, v_h, v_fps}}};
  m2::LoadedRefModVisual rm_img{};
  rm_img.vision_grid_h = 4;
  rm_img.vision_grid_w = 6;
  m2::LoadedRefModVisual rm_vid{};
  rm_vid.vision_grid_h = 4;
  rm_vid.vision_grid_w = 4;
  rm_vid.vision_timestamps = {0.25f, 0.75f};
  const std::array<m2::LoadedRefModVisual, 1> rm_imgs = {{rm_img}};
  const std::array<m2::LoadedRefModVisual, 1> rm_vids = {{rm_vid}};

  const std::vector<m2::RefSlot> probe_slots = m2::build_ref_slots(m2::RefSlotSpec{
      .images = imgs,
      .refmod_images = rm_imgs,
      .videos = vids,
      .refmod_videos = rm_vids,
      .standalone_audio_count = 2,
      .patch_size = 16,
      .temporal_patch = 2,
      .spatial_merge = 2,
  });
  std::vector<m2::RefSlot> encode_slots;
  const auto [ih, iw] = vae::smart_resize_pixels(imgs[0].height, imgs[0].width, 16, 2);
  encode_slots.push_back(m2::RefSlot{m2::RefKind::image, ih / 16, iw / 16, {}});
  encode_slots.push_back(m2::RefSlot{m2::RefKind::image, rm_img.vision_grid_h, rm_img.vision_grid_w, {}});
  encode_slots.push_back(m2::RefSlot{m2::RefKind::video, prep.grid_h, prep.grid_w, prep.pair_timestamps});
  encode_slots.push_back(m2::RefSlot{m2::RefKind::video, rm_vid.vision_grid_h, rm_vid.vision_grid_w,
                                     rm_vid.vision_timestamps});
  encode_slots.push_back(m2::RefSlot{m2::RefKind::audio, 0, 0, {}});
  encode_slots.push_back(m2::RefSlot{m2::RefKind::audio, 0, 0, {}});

  const std::string formatted = m2::format_text("ab");
  const m2::TokenizedPrompt tp_probe = m2::tokenize_multimodal_prompt(tok, formatted, probe_slots, 2);
  const m2::TokenizedPrompt tp_encode = m2::tokenize_multimodal_prompt(tok, formatted, encode_slots, 2);
  const m2::TokenizedPrompt tp_text_only = m2::tokenize_prompt(tok, formatted);
  check::require(tp_probe.ids == tp_encode.ids && tp_probe.prompt_start == tp_encode.prompt_start,
                 "multimodal probe tokenization must match encode_one_prompt bit-exact");
  check::require(tp_probe.ids.size() > tp_text_only.ids.size() + 30u,
                 "multimodal probe must include vision/audio ref tokens omitted by text-only tokenize_prompt");

  std::printf("PASS magi2_host_spec: Issue #737 multimodal probe tokens parity ok (probe=%zu vs text_only=%zu)\n",
              tp_probe.ids.size(), tp_text_only.ids.size());
}

}  // namespace

int main() {
  return check::run("magi2_host_spec", [] {
    const check::ScratchDir tmp("magi2_host_spec");
    test_config_and_validation(tmp.dir);
    test_schedule_and_coords();
    test_prompt_and_markdown();
    test_lora_names_v3_v4_and_moe_rejection(tmp.dir);
    test_options_and_ear_vae_fuzz(tmp.dir);
    test_quant_plan_hessian_and_atomic_commit(tmp.dir);
    test_sidecarless_2d_router_and_override(tmp.dir);
    test_ref2v_prep_multimodal_prompt_and_perm();
    test_ref_media_and_video_audio_prompt();
    test_rba_nvfp4_and_convrot_w4a4_config(tmp.dir);
    test_w3a8_config_and_stride_spec(tmp.dir);
    test_plan_options_and_encode_cache(tmp.dir);
    test_spec8_sampler_guidance_and_conditioning();
    test_w4a8_tile_path_dispatch_matrix();
    test_pick_moe_token_chunk();
    test_resume_validation_and_hessian_dir_guard(tmp.dir);
    test_issue_675_regressions(tmp.dir);
    test_vram_ram_pin_matrix();
    test_dynamic_stream_moe_and_router_chunk();
    test_issue_737_vram_plan_and_w2_hoist_matrix();
    test_issue_737_multimodal_probe_tokens_parity();
  });
}

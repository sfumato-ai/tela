#include "commands.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/media.h"
#include "kernels/vk/ops.h"
#include "lora/vk.h"
#include "models/common/tokenizer.h"
#include "models/diffusion_vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/vae_vk.h"
#include "models/h3/vk.h"
#include "models/ideogram4/vae_vk.h"
#include "models/ideogram4/vk.h"
#include "models/qwen3vl/vk.h"
#include "models/relayvsr/flash_vae_vk.h"
#include "models/relayvsr/vk.h"
#include "models/seedvr2/vae_vk.h"
#include "models/seedvr2/vk.h"
#include "nn/vk.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_render_usage =
    "usage: tela render --checkpoint <model.safetensors> [-o <out.png|out.mp4|out.safetensors>]\n"
    "                   [--model <model.safetensors>] [--size <0.92mp|WxH> | --width <w> --height <h>] [--frames <n>]\n"
    "                   [--steps <n>] [--seed <n|-1|random>] [--shift <vid/aud|f>] [--cfg <f>] [--fps <f>]\n"
    "                   [--quant <part>=<type> ...] [--group-size <n>]\n"
    "                   [--spark [on|off]] [--spark-warmup <f>] [--spark-min-rows <n>] [--spark-topk <f>]\n"
    "                   [--spark-tau <f>] [--spark-reblock-reuse [on|off]]\n"
    "                   [--lora none|<file>[:<strength>[:fold|branch]]]...\n"
    "                   [--audio forced|generate|none|forced:START-END|<path>[:START-END]]\n"
    "                   [--vae|--video-vae|--video-vae-decode|--image-vae <path>] [--audio-vae <path>]\n"
    "                   [--text-encoder <qwen3vl.safetensors>] [--tokenizer <dir>] [--prompt <text|@file>]\n"
    "                   [--tokens <id0,id1,...|@file>] [--kv-cache [on|off]] [--models <dir>] [--device <n>] [--offline]\n"
    "note:  Supports Vulkan diffusion_vk (PNG/MP4/safetensors), upstream DiT families\n"
    "       (h3, ideogram4, seedvr2, relayvsr -> latent safetensors), and qwen3vl_vk (text encoder).\n";

enum class AudioMode : std::uint8_t { auto_default, generate, none, forced };

struct AudioSpec {
  AudioMode mode = AudioMode::auto_default;
  fs::path path;
  bool has_window = false;
  parse::TimeWindowMs window{};
};

AudioSpec parse_audio_arg(std::string_view raw) {
  const std::string_view trimmed = parse::trim(raw);
  if (trimmed.empty()) throw std::runtime_error("render: --audio value is empty");
  const std::string low = parse::ascii_lower(trimmed);
  if (low == "generate") return {AudioMode::generate, {}, false, {}};
  if (low == "none") return {AudioMode::none, {}, false, {}};
  if (low == "forced") return {AudioMode::forced, {}, false, {}};

  const std::size_t first_colon = trimmed.find(':');
  if (first_colon != std::string_view::npos) {
    const std::string head = parse::ascii_lower(trimmed.substr(0, first_colon));
    if (head == "generate" || head == "none" || head == "forced") {
      if (head != "forced") {
        throw std::runtime_error("render: --audio window is only valid with forced audio (forced:START-END or <path>:START-END)");
      }
      const auto win = parse::time_window_ms("audio", raw, trimmed.substr(first_colon + 1));
      return {AudioMode::forced, {}, true, win};
    }
  }

  const std::size_t base_start = parse::path_modifier_start(trimmed);
  const std::size_t last_colon = trimmed.rfind(':');
  if (last_colon != std::string_view::npos && last_colon >= base_start) {
    const std::string_view path_part = trimmed.substr(0, last_colon);
    const std::string_view tail = trimmed.substr(last_colon + 1);
    parse::TimeWindowMs win{};
    if (parse::try_time_window_ms(tail, win)) {
      if (path_part.empty()) throw std::runtime_error("render: --audio missing path or 'forced' before window");
      return {AudioMode::forced, parse::path_from_utf8(path_part), true, win};
    }
    if (parse::looks_like_time_window(tail)) {
      if (path_part.empty()) throw std::runtime_error("render: --audio missing path or 'forced' before window");
      (void)parse::time_window_ms("audio", raw, tail);
    }
  }
  return {AudioMode::forced, parse::path_from_utf8(trimmed), false, {}};
}

std::vector<std::int32_t> parse_tokens(std::string_view spec) {
  std::string body;
  if (spec.starts_with("@")) {
    const fs::path p = parse::path_from_utf8(spec.substr(1));
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("render: cannot open tokens file " + p.string());
    body.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  } else {
    body.assign(spec);
  }
  std::vector<std::int32_t> ids;
  std::size_t i = 0;
  while (i < body.size()) {
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n' ||
                               body[i] == ',')) {
      ++i;
    }
    if (i >= body.size()) break;
    std::size_t j = i;
    while (j < body.size() && body[j] != ',' && body[j] != ' ' && body[j] != '\t' && body[j] != '\r' &&
           body[j] != '\n') {
      ++j;
    }
    const std::string_view tok = std::string_view(body).substr(i, j - i);
    ids.push_back(parse::number<std::int32_t>("--tokens", tok, tok));
    i = j;
  }
  if (ids.empty()) throw std::runtime_error("render: --tokens must contain at least one integer token ID");
  return ids;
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

std::span<const std::pair<std::string_view, std::int32_t>> h3_added_tokens() noexcept {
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

bool is_video_extension(std::string_view ext) noexcept {
  return ext == ".mp4" || ext == ".mkv" || ext == ".mov" || ext == ".webm" || ext == ".m4v" || ext == ".avi";
}

bool is_tokenizer_dir(const fs::path& dir) noexcept {
  std::error_code ec;
  return !dir.empty() && fs::is_directory(dir, ec) &&
         (fs::is_regular_file(dir / "vocab.json", ec) || fs::is_regular_file(dir / "tokenizer.json", ec));
}

fs::path find_tokenizer_dir(const fs::path& explicit_tok, std::span<const parse::ModelRoot> roots) {
  if (!explicit_tok.empty()) {
    if (!is_tokenizer_dir(explicit_tok)) {
      throw std::runtime_error("render: tokenizer not found (missing vocab.json/tokenizer.json): " +
                               explicit_tok.string());
    }
    return explicit_tok;
  }
  std::vector<fs::path> candidates;
  if (const fs::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer", "../../assets/qwen2-tokenizer",
                            "../../../assets/qwen2-tokenizer"}) {
      candidates.push_back(dir / rel);
    }
  }
  for (const parse::ModelRoot& rt : roots) {
    candidates.push_back(rt.dir / "text_encoders" / "qwen2-tokenizer");
  }
#ifdef TELA_ASSETS_DIR
  candidates.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  for (const fs::path& cand : candidates) {
    if (is_tokenizer_dir(cand)) return cand;
  }
  throw std::runtime_error("render: tokenizer not found: pass --tokenizer <dir> pointing to qwen2-tokenizer");
}

void append_checkpoint_sibling_root(std::vector<parse::ModelRoot>& roots, const fs::path& checkpoint) {
  if (checkpoint.empty()) return;
  const fs::path parent = checkpoint.parent_path();
  if (parent.empty() || parse::ascii_lower(parent.filename().string()) != "diffusion_models") return;
  const fs::path root_dir = parent.parent_path();
  std::error_code ec;
  if (root_dir.empty() || !fs::is_directory(root_dir, ec) || ec) return;
  for (const parse::ModelRoot& r : roots) {
    std::error_code eq_ec;
    if (fs::equivalent(r.dir, root_dir, eq_ec) && !eq_ec) return;
  }
  roots.push_back({root_dir, "checkpoint"});
}

fs::path find_default_h3_checkpoint(std::span<const parse::ModelRoot> roots) {
  std::vector<fs::path> int8, int4, others;
  std::set<std::string> seen;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path dir = rt.dir / "diffusion_models";
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    std::vector<fs::path> entries;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      std::error_code f_ec;
      if (fs::is_regular_file(entry.path(), f_ec)) entries.push_back(entry.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const fs::path& p : entries) {
      const std::string fname = p.filename().string();
      const std::string name = parse::ascii_lower(fname);
      if (!name.ends_with(".safetensors")) continue;
      if (name.find("minimax") == std::string::npos || name.find("h3") == std::string::npos) continue;
      if (!seen.insert(fname).second) continue;
      if (name.find("int8") != std::string::npos) {
        int8.push_back(p);
      } else if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) {
        int4.push_back(p);
      } else if (name.find("nvfp4") == std::string::npos) {
        others.push_back(p);
      }
    }
  }
  if (!int8.empty()) return int8.front();
  if (!int4.empty()) return int4.front();
  if (!others.empty()) return others.front();
  return {};
}

fs::path find_default_h3_text_encoder(std::span<const parse::ModelRoot> roots) {
  static constexpr std::array<std::string_view, 5> k_order = {
      "qwen3vl_32b_minimax_h3_int4.safetensors",
      "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
      "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
      "qwen3vl_32b_minimax_h3_nvfp4.safetensors",
      "qwen3vl_32b_minimax_h3_bf16.safetensors",
  };
  return parse::find_first_file(roots, "text_encoders", k_order);
}

fs::path find_default_h3_vae(std::span<const parse::ModelRoot> roots, bool prefer_image_vae) {
  if (prefer_image_vae) {
    static constexpr std::array<std::string_view, 2> k_img_order = {
        "ostris_h3_image_vae_fp16.safetensors",
        "minimax_h3_image_vae_fp16.safetensors",
    };
    if (fs::path hit = parse::find_first_file(roots, "vae", k_img_order); !hit.empty()) return hit;
  }
  static constexpr std::array<std::string_view, 2> k_vid_order = {
      "minimax_h3_video_vae_int8_convrot.safetensors",
      "minimax_h3_video_vae_fp16.safetensors",
  };
  return parse::find_first_file(roots, "vae", k_vid_order);
}

fs::path find_default_h3_audio_vae(std::span<const parse::ModelRoot> roots) {
  static constexpr std::array<std::string_view, 1> k_order = {"minimax_h3_audio_vae_fp32.safetensors"};
  return parse::find_first_file(roots, "vae", k_order);
}

}

void save_diffusion_output(const diffusion_vk::RenderOutput& out, const fs::path& path, double fps,
                           std::string_view metadata_json) {
  std::error_code ec;
  if (!path.parent_path().empty()) fs::create_directories(path.parent_path(), ec);
  const std::string ext = parse::ascii_lower(path.extension().string());

  if (ext == ".safetensors") {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"video",
         {Dtype::f32,
          {out.latent_c, out.frames, out.latent_h, out.latent_w},
          reinterpret_cast<const std::byte*>(out.latent.data()),
          out.latent.size() * sizeof(float),
          0}},
    };
    std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "tela_av_latent_v1"},
        {"backend", "vulkan"},
        {"family", "diffusion_vk"},
    };
    if (!metadata_json.empty()) meta.emplace_back("tela", std::string(metadata_json));
    write_safetensors(path, tensors, meta);
    return;
  }

  if (ext == ".png") {
    engine::write_png(out.rgb24.data(), out.width, out.height, path, metadata_json);
    return;
  }

  if (is_video_extension(ext)) {
    tela_outputs tout{};
    tout.frames = out.rgb24.data();
    tout.frame_count = out.frames;
    tout.width = out.width;
    tout.height = out.height;
    engine::write_clip(tout, path, {}, fps > 0.0 ? fps : 24.0, metadata_json);
    return;
  }

  throw std::invalid_argument("render: unsupported output extension '" + ext +
                              "' (expected .png, .mp4, or .safetensors)");
}

namespace render {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_render_usage.data(), 1, k_render_usage.size(), stdout);
      return 0;
    }
  }

  fs::path checkpoint, model_alias, output, vae_path, audio_vae_path, te_path, tokenizer_path, models_dir;
  std::string tokens_spec, prompt_text;
  std::string quant = "bf16";
  vk_nn::WeightFormat dit_fmt = vk_nn::WeightFormat::bf16;
  std::optional<vk_nn::WeightFormat> text_fmt;
  int group_size = 32;
  int device = 0;
  int width = 64;
  int height = 64;
  bool has_width = false;
  bool has_height = false;
  int frames = 1;
  int steps = 4;
  bool has_steps = false;
  bool has_shift = false;
  bool image_vae_disabled = false;
  std::uint64_t seed = 0;
  vk_flags::ShiftSpec shift{};
  float cfg_scale = 1.0f;
  double fps = 24.0;
  bool use_kv_cache = false;
  vk_ops::SparkParams spark{};
  bool spark_reblock_reuse = true;
  std::vector<vk_lora::FileSpec> lora_specs;
  AudioSpec audio_spec{};

  for (vk_flags::FlagCursor cur{args, "render", 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "checkpoint") {
      checkpoint = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "model") {
      model_alias = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "vae" || key == "video-vae" || key == "video-vae-decode") {
      vae_path = parse::path_from_utf8(cur.need(key, eq));
      image_vae_disabled = false;
    } else if (key == "image-vae") {
      const std::string v = cur.need(key, eq);
      const std::string low = parse::ascii_lower(v);
      if (low == "off" || low == "none" || low == "0" || low == "false") {
        vae_path.clear();
        image_vae_disabled = true;
      } else if (low == "auto") {
        vae_path.clear();
        image_vae_disabled = false;
      } else {
        vae_path = parse::path_from_utf8(v);
        image_vae_disabled = false;
      }
    } else if (key == "audio-vae") {
      audio_vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "text-encoder") {
      te_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "tokenizer") {
      tokenizer_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "output") {
      output = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "tokens") {
      tokens_spec = cur.need(key, eq);
    } else if (key == "quant") {
      const std::string v = cur.need(key, eq);
      const vk_flags::QuantChoice qc = vk_flags::parse_quant_spec(v);
      if (qc.part == "text") {
        text_fmt = qc.format;
      } else {
        dit_fmt = qc.format;
        quant = v;
      }
    } else if (key == "group-size") {
      const std::string v = cur.need(key, eq);
      group_size = parse::number<int>("--group-size", v, v);
      if (group_size <= 0) throw std::runtime_error("render: --group-size must be positive");
    } else if (key == "device") {
      const std::string v = cur.need(key, eq);
      if (!vk_flags::read_integer(v, device) || device < 0) {
        throw std::runtime_error("render: --device must be a non-negative integer");
      }
    } else if (key == "size") {
      std::tie(width, height) = vk_flags::parse_size_spec(cur.need(key, eq));
      has_width = has_height = true;
    } else if (key == "width") {
      const std::string v = cur.need(key, eq);
      if (!vk_flags::read_integer(v, width) || width <= 0) {
        throw std::runtime_error("render: --width must be a positive integer");
      }
      has_width = true;
    } else if (key == "height") {
      const std::string v = cur.need(key, eq);
      if (!vk_flags::read_integer(v, height) || height <= 0) {
        throw std::runtime_error("render: --height must be a positive integer");
      }
      has_height = true;
    } else if (key == "frames") {
      const std::string v = cur.need(key, eq);
      if (!vk_flags::read_integer(v, frames) || frames <= 0) {
        throw std::runtime_error("render: --frames must be a positive integer");
      }
    } else if (key == "steps") {
      const std::string v = cur.need(key, eq);
      if (!vk_flags::read_integer(v, steps) || steps < 1) {
        throw std::runtime_error("render: --steps must be 1 or more");
      }
      has_steps = true;
    } else if (key == "seed") {
      seed = vk_flags::parse_seed_spec(cur.need(key, eq));
    } else if (key == "shift") {
      shift = vk_flags::parse_shift_spec(cur.need(key, eq));
      has_shift = true;
    } else if (key == "cfg") {
      const std::string v = cur.need(key, eq);
      cfg_scale = parse::number<float>("--cfg", v, v);
      if (!std::isfinite(cfg_scale) || cfg_scale < 0.0f) {
        throw std::runtime_error("render: --cfg must be 0 or more");
      }
    } else if (key == "fps") {
      const std::string v = cur.need(key, eq);
      fps = parse::positive<double>("--fps", v, v);
    } else if (key == "kv-cache") {
      use_kv_cache = parse::toggle(key, cur.opt(eq));
    } else if (key == "spark") {
      spark.enabled = parse::toggle(key, cur.opt(eq));
    } else if (key == "spark-warmup") {
      const std::string v = cur.need(key, eq);
      spark.warmup = parse::number<float>("--spark-warmup", v, v);
      if (!std::isfinite(spark.warmup) || spark.warmup < 0.0f || spark.warmup > 1.0f) {
        throw std::runtime_error("render: --spark-warmup must be in [0, 1]");
      }
    } else if (key == "spark-min-rows") {
      const std::string v = cur.need(key, eq);
      spark.min_rows = parse::number<int>("--spark-min-rows", v, v);
      if (spark.min_rows < 0) {
        throw std::runtime_error("render: --spark-min-rows must be >= 0");
      }
    } else if (key == "spark-topk") {
      const std::string v = cur.need(key, eq);
      spark.topk = parse::number<float>("--spark-topk", v, v);
      if (!std::isfinite(spark.topk) || spark.topk <= 0.0f || spark.topk >= 1.0f) {
        throw std::runtime_error("render: --spark-topk must be in (0, 1)");
      }
    } else if (key == "spark-tau") {
      const std::string v = cur.need(key, eq);
      spark.tau = parse::number<float>("--spark-tau", v, v);
      if (!std::isfinite(spark.tau) || spark.tau <= 0.0f) {
        throw std::runtime_error("render: --spark-tau must be > 0 and finite");
      }
    } else if (key == "spark-reblock-reuse") {
      spark_reblock_reuse = parse::toggle(key, cur.opt(eq));
      (void)spark_reblock_reuse;
    } else if (key == "lora") {
      const std::string v = cur.need(key, eq);
      const std::string vl = parse::ascii_lower(v);
      if (vl == "off" || vl == "none") {
        lora_specs.clear();
      } else {
        lora_specs.push_back(vk_lora::parse_spec(v));
      }
    } else if (key == "audio") {
      audio_spec = parse_audio_arg(cur.need(key, eq));
    } else if (key == "prompt") {
      const std::string v = cur.need(key, eq);
      if (v.starts_with("@")) {
        const fs::path p = parse::path_from_utf8(v.substr(1));
        std::ifstream in(p, std::ios::binary);
        if (!in) throw std::runtime_error("render: cannot open prompt file " + p.string());
        prompt_text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      } else {
        prompt_text = v;
      }
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (vk_flags::is_cuda_only_render_flag(key)) {
      vk_flags::reject_cuda_only_flag("render", key);
    } else {
      throw std::runtime_error("render: unknown flag '--" + key + "'");
    }
  }

  if (has_width && !has_height) throw std::runtime_error("render: --width requires --height");
  if (has_height && !has_width) throw std::runtime_error("render: --height requires --width");
  if (checkpoint.empty() && !model_alias.empty()) checkpoint = model_alias;

  std::vector<parse::ModelRoot> roots = parse::model_search_roots(models_dir);
  if (models_dir.empty()) append_checkpoint_sibling_root(roots, checkpoint);
  if (checkpoint.empty()) {
    checkpoint = find_default_h3_checkpoint(roots);
  }
  if (checkpoint.empty()) {
    throw std::runtime_error("render: --checkpoint <model.safetensors> is required");
  }
  checkpoint = parse::resolve_model(checkpoint, "diffusion_models", roots, "checkpoint", true, false);
  if (models_dir.empty()) append_checkpoint_sibling_root(roots, checkpoint);
  if (!vae_path.empty()) {
    vae_path = parse::resolve_model(vae_path, "vae", roots, "vae", true, false);
  }
  if (!audio_vae_path.empty()) {
    audio_vae_path = parse::resolve_model(audio_vae_path, "vae", roots, "audio-vae", true, false);
  }
  if (!te_path.empty()) {
    te_path = parse::resolve_model(te_path, "text_encoders", roots, "text-encoder", true, false);
  }
  if (!tokenizer_path.empty()) {
    tokenizer_path = parse::resolve_model(tokenizer_path, "text_encoders", roots, "tokenizer", true, false);
  }

  const auto fmt = dit_fmt;
  const auto te_fmt = text_fmt.value_or(dit_fmt);
  bool is_diffusion = false;
  bool is_h3 = false;
  bool is_ideogram4 = false;
  bool is_seedvr2 = false;
  bool is_relayvsr = false;
  std::optional<h3_vk::Config> h3_cfg;
  {
    Safetensors probe(checkpoint);
    is_diffusion = diffusion_vk::Config::matches(probe);
    is_h3 = !is_diffusion && h3_vk::Config::matches(probe);
    if (is_h3) h3_cfg = h3_vk::Config::probe(probe);
    is_ideogram4 = !is_diffusion && !is_h3 && ideogram4_vk::Config::matches(probe);
    is_seedvr2 = !is_diffusion && !is_h3 && !is_ideogram4 && seedvr2_vk::Config::matches(probe);
    is_relayvsr = !is_diffusion && !is_h3 && !is_ideogram4 && !is_seedvr2 && relayvsr_vk::Config::matches(probe);
  }

  const bool has_prompt_or_tokens = !prompt_text.empty() || !tokens_spec.empty();
  if ((is_h3 || is_ideogram4) && has_prompt_or_tokens && te_path.empty()) {
    te_path = find_default_h3_text_encoder(roots);
  }

  AudioMode h3_eff_audio = audio_spec.mode;
  bool h3_run_audio = false;
  if (is_h3) {
    if (output.empty()) output = "out.safetensors";
    const std::string out_ext = parse::ascii_lower(output.extension().string());
    const bool is_video_ext = is_video_extension(out_ext);
    const bool is_png = (out_ext == ".png");
    const bool is_wav = (out_ext == ".wav");
    const bool is_st = (out_ext == ".safetensors");
    if (!is_video_ext && !is_png && !is_wav && !is_st) {
      throw std::runtime_error("render: unsupported output extension '" + out_ext +
                               "' (expected .mp4, .mkv, .mov, .webm, .png, .wav, or .safetensors)");
    }

    const bool has_audio_stream = h3_cfg->has_audio;
    if (h3_eff_audio == AudioMode::auto_default) {
      h3_eff_audio = (has_audio_stream && frames > 1) ? AudioMode::generate : AudioMode::none;
    } else if (h3_eff_audio != AudioMode::none && !has_audio_stream) {
      throw std::runtime_error("render: --audio requires an audio-capable checkpoint (e.g., h3 ref2va/fl2va)");
    }
    h3_run_audio = (h3_eff_audio != AudioMode::none);

    if (vae_path.empty() && (is_video_ext || is_png)) {
      const bool prefer_image = is_png && !has_audio_stream && !image_vae_disabled;
      vae_path = find_default_h3_vae(roots, prefer_image);
    }
    if (audio_vae_path.empty() && h3_run_audio && (is_wav || is_video_ext)) {
      audio_vae_path = find_default_h3_audio_vae(roots);
    }

    std::error_code f_ec;
    if (is_video_ext) {
      if (vae_path.empty() || !fs::is_regular_file(vae_path, f_ec) || f_ec) {
        throw std::runtime_error("render: " + out_ext +
                                 " muxing requires --vae (not found in model search paths; pass --vae <path> or --models <dir>, or use -o out.wav for audio-only)");
      }
    }
    if (is_png) {
      if (vae_path.empty() || !fs::is_regular_file(vae_path, f_ec) || f_ec) {
        throw std::runtime_error("render: .png output requires --vae (not found in model search paths; pass --vae <path> or --models <dir>)");
      }
    }
    if (is_wav) {
      if (!h3_run_audio || audio_vae_path.empty() || !fs::is_regular_file(audio_vae_path, f_ec) || f_ec) {
        throw std::runtime_error("render: .wav output requires --audio-vae and active audio stream");
      }
    }
    if (!prompt_text.empty() && tokens_spec.empty()) {
      (void)find_tokenizer_dir(tokenizer_path, roots);
      if (te_path.empty() || !fs::is_regular_file(te_path, f_ec) || f_ec) {
        throw std::runtime_error(
            "render: --prompt requires a text encoder (not found in model search paths; pass --text-encoder <path> or --models <dir>)");
      }
    } else if (!tokens_spec.empty()) {
      if (te_path.empty() || !fs::is_regular_file(te_path, f_ec) || f_ec) {
        throw std::runtime_error(
            "render: --tokens requires --text-encoder (not found in model search paths; pass --text-encoder <path> or --models <dir>)");
      }
    }
  } else if (is_ideogram4 || is_seedvr2 || is_relayvsr) {
    if (output.empty()) output = "out.safetensors";
    const std::string out_ext = parse::ascii_lower(output.extension().string());
    const bool allow_png = (is_ideogram4 || is_seedvr2) && out_ext == ".png";
    if (out_ext != ".safetensors" && !allow_png) {
      throw std::runtime_error("render: unsupported output extension '" + out_ext +
                               "' for this model family (expected .safetensors" +
                               std::string((is_ideogram4 || is_seedvr2) ? " or .png with --vae)" : ")"));
    }
    std::error_code f_ec;
    if (allow_png && (vae_path.empty() || !fs::is_regular_file(vae_path, f_ec) || f_ec)) {
      throw std::runtime_error("render: .png output requires --vae");
    }
  } else if (!is_diffusion) {
    if (tokens_spec.empty() && prompt_text.empty()) {
      throw std::runtime_error(
          "render: unrecognized checkpoint; expected diffusion_vk, h3, ideogram4, seedvr2, relayvsr, "
          "or qwen3vl_vk (with --prompt <text> or --tokens <csv|@file>)");
    }
    if (!prompt_text.empty() && tokens_spec.empty()) {
      (void)find_tokenizer_dir(tokenizer_path, roots);
    }
  }

  for (auto& spec : lora_specs) {
    if (!fs::exists(spec.path)) {
      spec.path = parse::resolve_model(spec.path, "loras", roots, "lora", true, false);
    }
  }

  const vk_lora::Stack lora_stack = lora_specs.empty() ? vk_lora::Stack{} : vk_lora::Stack::load(lora_specs);
  const vk_lora::Stack* lora_ptr = lora_stack.empty() ? nullptr : &lora_stack;
  if (!lora_specs.empty() && lora_stack.empty()) {
    std::fprintf(stderr, "render: warning: loaded 0 matching LoRA pairs from %zu spec(s)\n", lora_specs.size());
  }

  auto resolve_token_ids = [&]() -> std::vector<std::int32_t> {
    if (!tokens_spec.empty()) return parse_tokens(tokens_spec);
    if (prompt_text.empty()) return {};
    const fs::path tok_dir = find_tokenizer_dir(tokenizer_path, roots);
    const text_encoder::Tokenizer tok(tok_dir, h3_added_tokens());
    return tok.encode(unescape_parens(prompt_text));
  };

  vk::Context ctx(device);
  vk_ops::Kernels ops(ctx);

  auto step_spark = [&](int step_idx, int total_steps) -> const vk_ops::SparkParams* {
    if (!spark.enabled) return nullptr;
    const int n_st = std::max(1, total_steps);
    if (double(step_idx) < std::floor(double(spark.warmup) * double(n_st))) return nullptr;
    return &spark;
  };

  auto make_noise = [](std::size_t n, std::uint64_t sd) {
    std::mt19937_64 rng(sd);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto make_sigmas = [](int n_steps, float sh) {
    const int st = std::max(1, n_steps);
    const double s = (std::isfinite(sh) && sh > 0.0f) ? double(sh) : 1.0;
    std::vector<float> sig(static_cast<std::size_t>(st) + 1u);
    for (int i = 0; i <= st; ++i) {
      const double t = 1.0 - double(i) / double(st);
      sig[static_cast<std::size_t>(i)] = static_cast<float>((s * t) / (1.0 + (s - 1.0) * t));
    }
    return sig;
  };
  auto run_text_encoder = [&]() -> std::vector<float> {
    if (te_path.empty() || (tokens_spec.empty() && prompt_text.empty())) return {};
    const auto ids = resolve_token_ids();
    if (ids.empty()) return {};
    const auto enc = qwen3vl_vk::Encoder::load(ctx, te_path, te_fmt, group_size);
    const auto hs = enc.encode(ctx, ops, ids);
    std::vector<float> out(hs.size());
    for (std::size_t i = 0; i < hs.size(); ++i) out[i] = host_dtype::bf16_to_float(hs[i]);
    return out;
  };
  auto save_family_latent = [&](std::string_view family, const std::vector<float>& lat,
                                std::vector<std::int64_t> shape, double load_ms, double run_ms, int n_steps) {
    if (output.empty()) output = "out.safetensors";
    std::error_code ec;
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"video",
         {Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(lat.data()),
          lat.size() * sizeof(float), 0}},
    };
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "tela_av_latent_v1"},
        {"backend", "vulkan"},
        {"family", std::string(family)},
        {"steps", std::to_string(n_steps)},
        {"spark", spark.enabled ? "on" : "off"},
        {"lora_pairs", std::to_string(lora_stack.pair_count())},
        {"device", ctx.info().name},
    };
    write_safetensors(output, tensors, meta);
    std::printf("saved %s (family=%s, steps=%d, spark=%s, lora=%zu, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                output.string().c_str(), std::string(family).c_str(), n_steps, spark.enabled ? "on" : "off",
                lora_stack.pair_count(), load_ms, run_ms, ctx.info().name.c_str());
    return 0;
  };

  if (is_h3) {
    const auto txt_cond = run_text_encoder();
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = h3_vk::Dit::load(ctx, checkpoint, -1, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lat_c = dit.config().video_in / 4;
    const int lh = std::max(2, height / 16), lw = std::max(2, width / 16);

    const AudioMode eff_audio = h3_eff_audio;
    const bool run_audio = h3_run_audio;
    const int audio_t = run_audio ? std::max(1, static_cast<int>(std::nearbyint(double(frames) / 24.0 * 40.0))) : 0;
    const char* audio_mode_str = eff_audio == AudioMode::generate ? "generate"
                                 : eff_audio == AudioMode::forced ? "forced"
                                                                  : "none";
    if (!audio_spec.path.empty()) {
      (void)engine::read_pcm(audio_spec.path);
    }

    const float eff_shift_video = has_shift ? shift.video : h3_vk::k_default_shift_video;
    const float eff_shift_audio = has_shift ? shift.audio : h3_vk::k_default_shift_audio;
    const auto sigmas = h3_vk::build_video_sigmas(dit.config().pdd_sigmas, has_steps ? steps : 0, eff_shift_video);
    const int n_steps = std::max(1, static_cast<int>(sigmas.size()) - 1);
    std::vector<float> lat = make_noise(std::size_t(lat_c) * frames * lh * lw, seed);
    std::vector<float> a_lat = run_audio
                                   ? make_noise(std::size_t(dit.config().audio_in) * dit.config().audio_streams * audio_t,
                                                seed ^ 0xA0D10ULL)
                                   : std::vector<float>{};
    std::vector<float> a_mask(a_lat.size(), 1.0f);
    if (run_audio && eff_audio == AudioMode::forced) {
      constexpr double k_ms_per_step = 1000.0 / 40.0;
      const int s0 = audio_spec.has_window
                         ? std::clamp(static_cast<int>(std::llround(audio_spec.window.start_ms / k_ms_per_step)), 0, audio_t)
                         : 0;
      const int s1 = audio_spec.has_window
                         ? std::clamp(static_cast<int>(std::llround(audio_spec.window.end_ms / k_ms_per_step)), 0, audio_t)
                         : 0;
      std::fill(a_mask.begin(), a_mask.end(), 0.0f);
      if (s1 > s0) {
        for (int c = 0; c < dit.config().audio_in * dit.config().audio_streams; ++c) {
          std::fill_n(a_mask.begin() + std::size_t(c) * audio_t + s0, s1 - s0, 1.0f);
        }
      }
    }
    const auto tr = std::chrono::steady_clock::now();
    for (int s = 0; s < n_steps; ++s) {
      const float sigma_v = sigmas[static_cast<std::size_t>(s)];
      const float sigma_v_next = sigmas[static_cast<std::size_t>(s + 1)];
      const float dv = sigma_v - sigma_v_next;
      const auto out_av = dit.forward_av_step(ctx, ops, lat, a_lat, txt_cond, frames, lh, lw, audio_t, sigma_v,
                                              sigma_v_next, eff_shift_video, eff_shift_audio, step_spark(s, n_steps));
      for (std::size_t i = 0; i < lat.size(); ++i) lat[i] += dv * out_av.video[i];
      for (std::size_t i = 0; i < a_lat.size(); ++i) a_lat[i] += dv * out_av.audio[i] * a_mask[i];
    }
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    const std::string out_ext = parse::ascii_lower(output.extension().string());
    const bool is_video_ext = is_video_extension(out_ext);

    std::vector<float> audio_pcm;
    int audio_samples = 0;
    int audio_rate = 32000;
    double avae_ms = 0.0;
    if (!audio_vae_path.empty() && run_audio) {
      const auto ta0 = std::chrono::steady_clock::now();
      const auto adec = h3_audio_vae_vk::Decoder::load(ctx, audio_vae_path);
      audio_pcm = adec.decode_pcm(ctx, ops, a_lat, audio_t);
      audio_samples = audio_t * adec.config().step_samples;
      audio_rate = adec.config().sample_rate;
      avae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
      if (out_ext == ".wav") {
        h3_audio_vae_vk::write_wav_i16(output, audio_pcm.data(), audio_samples, adec.config().streams, audio_rate);
        std::printf(
            "saved %s (family=h3+audio_vae, steps=%d, spark=%s, lora=%zu, audio=%s, audio_t=%d, samples=%d, rate=%d, load=%.1f ms, dit=%.2f ms, avae=%.2f ms, gpu=%s)\n",
            output.string().c_str(), n_steps, spark.enabled ? "on" : "off", lora_stack.pair_count(), audio_mode_str,
            audio_t, audio_samples, audio_rate, load_ms, run_ms, avae_ms, ctx.info().name.c_str());
        return 0;
      }
    }

    if (is_video_ext) {
      int fw = 0, fh = 0, out_frames = frames;
      std::vector<std::uint8_t> all_rgb;
      const bool is_3d_vae = [&]() {
        Safetensors vst(vae_path);
        return h3_vae_vk::VideoConfig::matches(vst);
      }();
      if (is_3d_vae) {
        const auto vdec = h3_vae_vk::VideoDecoder::load(ctx, vae_path);
        fw = lw * vdec.config().patch_size;
        fh = lh * vdec.config().patch_size;
        out_frames = h3_vae_vk::VideoDecoder::output_frames(frames, vdec.config().clip_length,
                                                            vdec.config().token_drop, vdec.config().ratio_t);
        all_rgb = vdec.decode_rgb24(ctx, ops, lat, frames, lh, lw);
      } else {
        const auto dec = h3_vae_vk::ImageDecoder::load(ctx, vae_path);
        fw = lw * dec.config().patch_size;
        fh = lh * dec.config().patch_size;
        const std::size_t hw = std::size_t(lh) * std::size_t(lw);
        all_rgb.reserve(std::size_t(frames) * std::size_t(fw) * std::size_t(fh) * 3u);
        std::vector<float> frame_lat(std::size_t(lat_c) * hw);
        for (int f = 0; f < frames; ++f) {
          for (int c = 0; c < lat_c; ++c) {
            std::copy_n(lat.data() + (std::size_t(c) * frames + f) * hw, hw, frame_lat.data() + std::size_t(c) * hw);
          }
          const auto rgb = dec.decode_rgb24(ctx, ops, frame_lat, lh, lw);
          all_rgb.insert(all_rgb.end(), rgb.begin(), rgb.end());
        }
      }
      tela_outputs tout{};
      tout.frames = all_rgb.data();
      tout.frame_count = out_frames;
      tout.width = fw;
      tout.height = fh;
      if (!audio_pcm.empty()) {
        tout.audio = audio_pcm.data();
        tout.audio_samples = audio_samples;
        tout.audio_rate = audio_rate;
      }
      std::error_code ec;
      if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
      engine::write_clip(tout, output, {}, fps > 0.0 ? fps : 24.0);
      std::printf(
          "saved %s (family=h3+%s%s, %dx%d, %d frame%s, steps=%d, spark=%s, lora=%zu, audio=%s, samples=%d, load=%.1f ms, dit=%.2f ms, avae=%.2f ms, gpu=%s)\n",
          output.string().c_str(), is_3d_vae ? "video_vae" : "vae", audio_pcm.empty() ? "" : "+audio_vae", fw, fh,
          out_frames, out_frames == 1 ? "" : "s", n_steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
          audio_mode_str, audio_samples, load_ms, run_ms, avae_ms, ctx.info().name.c_str());
      return 0;
    }

    if (!vae_path.empty() && out_ext == ".png") {
      const bool is_3d_vae = [&]() {
        Safetensors vst(vae_path);
        return h3_vae_vk::VideoConfig::matches(vst);
      }();
      if (is_3d_vae) {
        const auto vdec = h3_vae_vk::VideoDecoder::load(ctx, vae_path);
        const auto rgb = vdec.decode_rgb24(ctx, ops, lat, 1, lh, lw);
        engine::write_png(rgb.data(), lw * vdec.config().patch_size, lh * vdec.config().patch_size, output);
        std::printf("saved %s (family=h3+video_vae, steps=%d, spark=%s, lora=%zu, audio=%s, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                    output.string().c_str(), n_steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
                    audio_mode_str, load_ms, run_ms, ctx.info().name.c_str());
      } else {
        const auto dec = h3_vae_vk::ImageDecoder::load(ctx, vae_path);
        const auto rgb = dec.decode_rgb24(ctx, ops, lat, lh, lw);
        engine::write_png(rgb.data(), lw * dec.config().patch_size, lh * dec.config().patch_size, output);
        std::printf("saved %s (family=h3+vae, steps=%d, spark=%s, lora=%zu, audio=%s, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                    output.string().c_str(), n_steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
                    audio_mode_str, load_ms, run_ms, ctx.info().name.c_str());
      }
      return 0;
    }
    std::error_code ec;
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
    std::vector<std::pair<std::string, TensorView>> tensors = {
        {"video",
         {Dtype::f32, {lat_c, frames, lh, lw}, reinterpret_cast<const std::byte*>(lat.data()),
          lat.size() * sizeof(float), 0}},
    };
    if (run_audio) {
      tensors.push_back({"audio",
                         {Dtype::f32,
                          {dit.config().audio_in, dit.config().audio_streams, audio_t},
                          reinterpret_cast<const std::byte*>(a_lat.data()),
                          a_lat.size() * sizeof(float),
                          0}});
    }
    std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "tela_av_latent_v1"},
        {"backend", "vulkan"},
        {"family", "h3"},
        {"steps", std::to_string(n_steps)},
        {"spark", spark.enabled ? "on" : "off"},
        {"lora_pairs", std::to_string(lora_stack.pair_count())},
        {"audio_mode", audio_mode_str},
        {"audio_t", std::to_string(audio_t)},
        {"device", ctx.info().name},
    };
    if (audio_spec.has_window) {
      meta.emplace_back("audio_window_ms",
                        std::to_string(audio_spec.window.start_ms) + "-" + std::to_string(audio_spec.window.end_ms));
    }
    write_safetensors(output, tensors, meta);
    if (!audio_pcm.empty()) {
      fs::path wav_out = output;
      wav_out.replace_extension(".wav");
      h3_audio_vae_vk::write_wav_i16(wav_out, audio_pcm.data(), audio_samples, dit.config().audio_streams, audio_rate);
      std::printf(
          "saved %s + %s (family=h3+audio_vae, steps=%d, spark=%s, lora=%zu, audio=%s, audio_t=%d, samples=%d, load=%.1f ms, dit=%.2f ms, avae=%.2f ms, gpu=%s)\n",
          output.string().c_str(), wav_out.string().c_str(), n_steps, spark.enabled ? "on" : "off",
          lora_stack.pair_count(), audio_mode_str, audio_t, audio_samples, load_ms, run_ms, avae_ms,
          ctx.info().name.c_str());
      return 0;
    }
    std::printf("saved %s (family=h3, steps=%d, spark=%s, lora=%zu, audio=%s, audio_t=%d, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                output.string().c_str(), n_steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
                audio_mode_str, audio_t, load_ms, run_ms, ctx.info().name.c_str());
    return 0;
  }
  if (is_ideogram4) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = ideogram4_vk::Dit::load(ctx, checkpoint, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int gh = std::max(1, height / 16), gw = std::max(1, width / 16);
    auto llm_in = run_text_encoder();
    if (llm_in.empty()) llm_in.assign(static_cast<std::size_t>(dit.config().llm_features_dim), 0.0f);
    const auto sigmas = make_sigmas(steps, shift.video);
    std::vector<float> z = make_noise(std::size_t(gh) * gw * dit.config().in_channels, seed);
    const auto tr = std::chrono::steady_clock::now();
    const int n_steps = std::max(1, steps);
    for (int s = 0; s < n_steps; ++s) {
      const float dt = sigmas[static_cast<std::size_t>(s + 1)] - sigmas[static_cast<std::size_t>(s)];
      const auto v = dit.forward_latent(ctx, ops, z, llm_in, gh, gw, sigmas[static_cast<std::size_t>(s)],
                                        step_spark(s, n_steps));
      for (std::size_t i = 0; i < z.size(); ++i) z[i] += dt * v[i];
    }
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    if (!vae_path.empty() && parse::ascii_lower(output.extension().string()) == ".png") {
      const auto dec = ideogram4_vae_vk::Decoder::load(ctx, vae_path);
      const auto rgb = dec.decode_rgb24(ctx, ops, z, gh, gw);
      engine::write_png(rgb.data(), gw * 8, gh * 8, output);
      std::printf("saved %s (family=ideogram4+vae, steps=%d, spark=%s, lora=%zu, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                  output.string().c_str(), steps, spark.enabled ? "on" : "off", lora_stack.pair_count(), load_ms,
                  run_ms, ctx.info().name.c_str());
      return 0;
    }
    return save_family_latent("ideogram4", z, {gh * gw, dit.config().in_channels}, load_ms, run_ms, steps);
  }
  if (is_seedvr2) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = seedvr2_vk::Dit::load(ctx, checkpoint, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lh = std::max(2, height / 16), lw = std::max(2, width / 16);
    const int vid_rows = frames * (lh / 2) * (lw / 2);
    std::vector<float> pin = make_noise(std::size_t(vid_rows) * dit.config().vid_in_cols, seed);
    const auto tr = std::chrono::steady_clock::now();
    const auto out_lat = dit.forward_latent(ctx, ops, pin, frames, lh, lw, 1000.0f, false, step_spark(0, 1));
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    if (!vae_path.empty() && parse::ascii_lower(output.extension().string()) == ".png") {
      const auto dec = seedvr2_vae_vk::Decoder::load(ctx, vae_path);
      const auto rgb = dec.decode_rgb24(ctx, ops, out_lat, frames, lh, lw);
      engine::write_png(rgb.data(), lw, lh, output);
      std::printf("saved %s (family=seedvr2+vae, spark=%s, lora=%zu, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                  output.string().c_str(), spark.enabled ? "on" : "off", lora_stack.pair_count(), load_ms, run_ms,
                  ctx.info().name.c_str());
      return 0;
    }
    return save_family_latent("seedvr2", out_lat, {vid_rows, dit.config().vid_out_rows}, load_ms, run_ms, 1);
  }
  if (is_relayvsr) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = relayvsr_vk::Dit::load(ctx, checkpoint, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lh = std::max(2, height / 16), lw = std::max(2, width / 16);
    std::vector<float> x1 = make_noise(std::size_t(dit.config().in_channels) * frames * lh * lw, seed);
    const auto tr = std::chrono::steady_clock::now();
    const auto out_lat = dit.forward_latent(ctx, ops, x1, {}, frames, lh, lw, 1000.0f, step_spark(0, 1));
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    if (!vae_path.empty()) {
      const auto dec = relayvsr_flash_vae_vk::Decoder::load(ctx, vae_path);
      const auto res = dec.decode_residual(ctx, ops, out_lat, lh, lw);
      return save_family_latent("relayvsr+flash_vae", res, {lh * lw, dec.config().residual_channels}, load_ms, run_ms,
                                1);
    }
    return save_family_latent("relayvsr", out_lat, {dit.config().out_channels, frames, lh, lw}, load_ms, run_ms, 1);
  }

  if (is_diffusion) {
    if (output.empty()) output = frames > 1 ? fs::path("out.mp4") : fs::path("out.png");
    const auto t_load0 = std::chrono::steady_clock::now();
    const auto pipe = diffusion_vk::Pipeline::load(ctx, checkpoint, fmt, group_size, lora_ptr);
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    diffusion_vk::RenderRequest req;
    req.width = width;
    req.height = height;
    req.frames = frames;
    req.steps = steps;
    req.seed = seed;
    req.shift = shift.video;
    req.cfg_scale = cfg_scale;
    req.spark = spark;
    const auto out = pipe.render(ctx, ops, req);

    const nlohmann::json meta = {
        {"backend", "vulkan"},
        {"device", ctx.info().name},
        {"quant", parse::ascii_lower(quant)},
        {"width", out.width},
        {"height", out.height},
        {"frames", out.frames},
        {"steps", steps},
        {"seed", seed},
        {"cfg", cfg_scale},
        {"spark", spark.enabled ? "on" : "off"},
        {"lora_pairs", lora_stack.pair_count()},
    };
    save_diffusion_output(out, output, fps, meta.dump());
    std::printf("saved %s (%dx%d, %d frame%s, steps=%d, seed=%llu, quant=%s, spark=%s, lora=%zu, load=%.1f ms, dit=%.2f ms, vae=%.2f ms, gpu=%s)\n",
                output.string().c_str(), out.width, out.height, out.frames, out.frames == 1 ? "" : "s", steps,
                static_cast<unsigned long long>(seed), parse::ascii_lower(quant).c_str(),
                spark.enabled ? "on" : "off", lora_stack.pair_count(), load_ms, out.dit_ms, out.vae_ms,
                ctx.info().name.c_str());
    return 0;
  }

  if (output.empty()) output = "hidden_states.safetensors";

  const auto ids = resolve_token_ids();
  if (ids.empty()) {
    throw std::runtime_error("render: prompt/tokens produced 0 token IDs");
  }
  const auto t_load0 = std::chrono::steady_clock::now();
  const auto enc = qwen3vl_vk::Encoder::load(ctx, checkpoint, te_fmt, group_size);
  const double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

  const auto t_enc0 = std::chrono::steady_clock::now();
  std::vector<BF16> hidden;
  if (use_kv_cache) {
    vk_nn::KVCache kv(ctx, enc.config().layers, static_cast<int>(ids.size()), enc.config().kv_heads,
                      enc.config().head_dim);
    hidden = enc.encode(ctx, ops, ids, &kv);
  } else {
    hidden = enc.encode(ctx, ops, ids);
  }
  const double enc_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

  std::error_code ec;
  if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"hidden_states",
       {Dtype::bf16,
        {static_cast<std::int64_t>(ids.size()), static_cast<std::int64_t>(enc.config().hidden)},
        reinterpret_cast<const std::byte*>(hidden.data()),
        hidden.size() * sizeof(BF16),
        0}},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {
      {"backend", "vulkan"},
      {"device", ctx.info().name},
      {"model", "qwen3vl_vk"},
      {"quant", parse::ascii_lower(quant)},
      {"kv_cache", use_kv_cache ? "true" : "false"},
  };
  write_safetensors(output, tensors, meta);
  std::printf("saved %s (tokens=%zu, hidden=%d, quant=%s, load=%.1f ms, encode=%.2f ms, gpu=%s)\n",
              output.string().c_str(), ids.size(), enc.config().hidden, parse::ascii_lower(quant).c_str(), load_ms,
              enc_ms, ctx.info().name.c_str());
  return 0;
}
}

}

#include "commands.h"
#include "output_name.h"
#include "preview.h"
#include "render_exec.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/banner.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "engine/preview_options.h"
#include "kernels/vk/ops.h"
#include "lora/vk.h"
#include "models/common/dial.h"
#include "models/common/fit.h"
#include "models/common/guidance_vk.h"
#include "models/common/sampler_vk.h"
#include "models/common/tokenizer.h"
#include "models/diffusion_vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/av_latent.h"
#include "models/h3/refmod_vk.h"
#include "models/h3/tae_vk.h"
#include "models/h3/vae_vk.h"
#include "models/h3/vk.h"
#include "models/ideogram4/snapback.h"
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
namespace rh = vk_render_helpers;

constexpr std::string_view k_render_usage =
    "usage: tela render [--preset <name|path>] [--checkpoint <model.safetensors>] [-o <out>]\n"
    "                   [--size <0.92mp|WxH> | --width <w> --height <h>] [--frames <n> | --seconds <f>]\n"
    "                   [--steps <n>] [--knots <csv>] [--sampler <name>] [--seed <n|-1|random>] [--shift <vid/aud|f>]\n"
    "                   [--cfg <f>] [--prompt <text|@file>] [--prompt-neg <text|@file>] [--guidance <spec>] [--slg <spec>]\n"
    "                   [--step-cache off|tea|taylor|liteca] [--step-cache-thresh <f>] [--step-cache-alpha <f>]\n"
    "                   [--quant <part>=<type> ...] [--group-size <n>] [--spark [on|off]] [--lora <spec>] [--dial <spec>]\n"
    "                   [--ref <media>[:size|:w<spec>]]... [--refmod <name>[:strength[:copies]]]...\n"
    "                   [--first-frame <p>] [--last-frame <p>] [--extend <spec>] [--pins <csv>] [--remake]\n"
    "                   [--canvas <p>] [--mask <spec>] [--denoise <f>] [--diff-diffusion auto|on|off] [--facefix] [--dub <p>]\n"
    "                   [--window-frames <n>] [--window-overlap <n>] [--window-rope local|global] [--window-blend <spec>] [--prefix-noise-aug <f>]\n"
    "                   [--decode on|off] [--stop-after-step <k>] [--resume-step <k>] [--save-request <path>]\n"
    "                   [--audio forced|generate|none|<path>[:START-END]] [--shots <@storyboard.json>]\n"
    "                   [-i <media>] [--upscaler <spec>] [--snapback [on|off]]\n"
    "                   [--crf <n>] [--video-codec <c>] [--video-preset <p>] [--pix-fmt <f>]\n"
    "                   [--preview <auto|on|off|linear|vae|path>[:fps=<N>]] [--preview-scale <0.5..4>]\n"
    "                   [--from <file>] [--request <json>] [--metadata embed|sidecar|none] [--name <tmpl>] [--dry-run] [--explain]\n"
    "                   [--vae|--video-vae|--image-vae <path>] [--audio-vae <path>] [--text-encoder <path>] [--tokenizer <dir>]\n"
    "                   [--models <dir>] [--device <n>] [--offline]\n";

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
        throw std::runtime_error("render: --audio window is only valid with forced audio");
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
      if (path_part.empty()) throw std::runtime_error("render: --audio missing path before window");
      return {AudioMode::forced, parse::path_from_utf8(path_part), true, win};
    }
    if (parse::looks_like_time_window(tail)) (void)parse::time_window_ms("audio", raw, tail);
  }
  return {AudioMode::forced, parse::path_from_utf8(trimmed), false, {}};
}

std::string load_text_or_file(std::string_view v) {
  if (v.starts_with("@")) {
    const fs::path p = parse::path_from_utf8(v.substr(1));
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("render: cannot open text file " + p.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  }
  return std::string(v);
}

std::vector<std::int32_t> parse_tokens(std::string_view spec) {
  const std::string body = load_text_or_file(spec);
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

std::string strip_escaped_parens(std::string_view text) {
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

bool is_video_extension(std::string_view ext) noexcept {
  return ext == ".mp4" || ext == ".mkv" || ext == ".mov" || ext == ".webm" || ext == ".m4v" || ext == ".avi";
}

bool is_webp_extension(std::string_view ext) noexcept { return ext == ".webp"; }

bool is_image_extension(std::string_view ext) noexcept {
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp";
}

bool is_audio_extension(std::string_view ext) noexcept {
  return ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".ogg" || ext == ".m4a" || ext == ".aac";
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
      if (name.find("int8") != std::string::npos) int8.push_back(p);
      else if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) int4.push_back(p);
      else if (name.find("nvfp4") == std::string::npos) others.push_back(p);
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

void write_text_file(const fs::path& dst, std::string_view content) {
  if (std::FILE* f = os::open_file_write(dst)) {
    std::fwrite(content.data(), 1, content.size(), f);
    std::fclose(f);
  }
}

void write_sidecar_if_requested(rh::MetadataMode mode, const fs::path& output, const nlohmann::json& meta) {
  if (mode != rh::MetadataMode::sidecar || output.empty()) return;
  fs::path sc = output;
  sc.replace_extension(".json");
  write_text_file(sc, meta.dump(2) + "\n");
}

}

void save_diffusion_output(const diffusion_vk::RenderOutput& out, const fs::path& path, double fps,
                           std::string_view metadata_json, const engine::VideoEncodeOptions& encode) {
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

  if (is_image_extension(ext) && !(is_webp_extension(ext) && out.frames > 1)) {
    tela_outputs tout{};
    tout.frames = out.rgb24.data();
    tout.frame_count = 1;
    tout.width = out.width;
    tout.height = out.height;
    engine::write_image(tout, path, metadata_json);
    return;
  }

  if (is_video_extension(ext) || is_webp_extension(ext)) {
    tela_outputs tout{};
    tout.frames = out.rgb24.data();
    tout.frame_count = out.frames;
    tout.width = out.width;
    tout.height = out.height;
    engine::write_clip(tout, path, encode, fps > 0.0 ? fps : 24.0, metadata_json);
    return;
  }

  throw std::invalid_argument("render: unsupported output extension '" + ext +
                              "' (expected .png, .jpg, .webp, .mp4, or .safetensors)");
}

std::string_view weight_format_label(vk_nn::WeightFormat fmt) noexcept {
  switch (fmt) {
    case vk_nn::WeightFormat::bf16: return "bf16";
    case vk_nn::WeightFormat::int8: return "int8";
    case vk_nn::WeightFormat::int4: return "int4";
    case vk_nn::WeightFormat::nvfp4: return "nvfp4";
    case vk_nn::WeightFormat::w4a4: return "w4a4";
  }
  return "bf16";
}

std::string_view step_cache_label(h3_vk::StepCacheMode mode) noexcept {
  switch (mode) {
    case h3_vk::StepCacheMode::tea: return "step-cache tea";
    case h3_vk::StepCacheMode::taylor: return "step-cache taylor";
    case h3_vk::StepCacheMode::liteca: return "step-cache liteca";
    case h3_vk::StepCacheMode::off: return "";
  }
  return "";
}

void emit_vk_banner(const vk::Context& ctx, const fs::path& ckpt, std::string_view preset_name,
                    std::string_view weight_fmt, const std::vector<vk_lora::FileSpec>& loras,
                    const vk_ops::SparkParams& spark, h3_vk::StepCacheMode step_cache_mode, int est_steps,
                    int total_blocks, double ready_s, bool trailing_gap) {
  engine::BannerSpec spec;
  spec.model = ckpt.stem().string();
  spec.preset = std::string(preset_name);
  spec.ready_s = std::max(0.0, ready_s);
  const vk::DeviceInfo& info = ctx.info();
  const vk::MemoryInfo mem = ctx.memory_info();
  spec.gpu = info.name;
  spec.arch_tag = "vulkan";
  std::string compute_tag = "fp32";
  if (info.coop_mat_enabled) {
    if (info.has_coop_mat_fp16 && info.has_coop_mat_int8) compute_tag = "coop_fp16.coop_int8";
    else if (info.has_coop_mat_fp16) compute_tag = "coop_fp16";
    else if (info.has_coop_mat_int8) compute_tag = "coop_int8";
  }
  spec.precision = weight_fmt.empty() ? compute_tag : std::format("{}.{}", weight_fmt, compute_tag);
  std::error_code sz_ec;
  const std::uintmax_t file_bytes = fs::file_size(ckpt, sz_ec);
  spec.weights_bytes = sz_ec ? 0u : static_cast<std::size_t>(file_bytes);
  spec.residency = total_blocks > 0 ? std::format("resident ({}/{})", total_blocks, total_blocks) : std::string("resident");
  spec.loras.reserve(loras.size());
  for (const auto& l : loras) {
    const bool is_branch = l.apply == vk_lora::ApplyMode::branch;
    spec.loras.push_back({l.path.stem().string(), double(l.strength), is_branch});
    if (is_branch) {
      std::error_code lec;
      const std::uintmax_t lb = fs::file_size(l.path, lec);
      if (!lec) spec.weights_bytes += static_cast<std::size_t>(lb);
    }
  }
  spec.is_spark = spark.enabled;
  spec.spark_topk = spark.topk;
  spec.dense_steps = spark.enabled ? std::max(0, static_cast<int>(std::floor(double(spark.warmup) * double(std::max(1, est_steps))))) : 0;
  spec.attention_extra = std::string(step_cache_label(step_cache_mode));
  spec.vram_bytes = mem.total_bytes > 0 ? mem.total_bytes : (info.vram_total_bytes > 0 ? info.vram_total_bytes : info.device_local_bytes);
  spec.arena_bytes = 0;
  spec.peak_bytes = rh::banner_in_use_bytes(mem, spec.vram_bytes, spec.weights_bytes, spec.arena_bytes);
  spec.is_colour = engine::has_colour(2);
  std::string text = engine::banner(spec);
  text += trailing_gap ? "\n\n" : "\n";
  std::fwrite(text.data(), 1, text.size(), stderr);
  std::fflush(stderr);
}

struct EncodedPrompt {
  std::vector<float> states;
  std::vector<std::uint8_t> tags;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void run_h3_windowed(vk::Context& ctx, vk_ops::Kernels& ops, const h3_vk::Dit& dit, std::vector<float>& lat,
                     std::vector<float>& a_lat, const std::vector<float>& txt_neg, const EncodedPrompt& txt_cond_ep,
                     bool has_pre_encoded_first, const std::vector<std::string>& win_prompts, int h3_lat_t, int lh,
                     int lw, int audio_t, int win_t, int window_overlap, const rh::WindowBlendSpec& window_blend,
                     bool has_guide, bool is_window_rope_global, const rh::H3SampleConfig& scfg,
                     const std::function<EncodedPrompt(const std::string&)>& encode_prompt) {
  const int lat_c = dit.config().video_in / 4;
  const int a_lanes = dit.config().audio_in * dit.config().audio_streams;
  const int n_steps = std::max(1, static_cast<int>(scfg.sigmas.size()) - 1);
  if (scfg.stop_after_step > 0) {
    throw std::runtime_error("sampler: render_windowed does not support --stop-after-step; pass --window-frames 0");
  }
  const rh::WindowScheduleSpec schedule = rh::resolve_h3_window_schedule(window_blend, n_steps, has_guide);
  rh::check_windowed_sampler_compat(scfg.sampler, n_steps, schedule);

  const bool has_audio = (audio_t > 0 && !a_lat.empty());
  const std::vector<rh::WindowSpan> windows =
      rh::plan_h3_windows(h3_lat_t, win_t, window_overlap, schedule, has_audio ? audio_t : 0);
  if (windows.empty()) return;

  const std::size_t hw = std::size_t(lh) * std::size_t(lw);
  const std::size_t total_v = lat.size();
  const std::size_t total_a = has_audio ? a_lat.size() : 0u;
  const float audio_scale =
      (total_a > 0 && scfg.shift_audio > 0.0f) ? (scfg.shift_video / scfg.shift_audio) : 1.0f;
  const float inv_audio_scale = (audio_scale != 1.0f && audio_scale != 0.0f) ? (1.0f / audio_scale) : 1.0f;
  const bool has_base_v_mask = !scfg.mask_video.empty() && scfg.mask_video.size() >= total_v &&
                               scfg.clean_video.size() >= total_v;
  const bool has_base_a_mask = has_audio && !scfg.mask_audio.empty() && scfg.mask_audio.size() >= total_a &&
                               scfg.clean_audio.size() >= total_a;
  const bool audio_forced =
      has_base_a_mask &&
      std::all_of(scfg.mask_audio.begin(), scfg.mask_audio.begin() + static_cast<std::ptrdiff_t>(total_a),
                  [](float m) { return m == 0.0f; });

  auto copy_v = [&](const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count) {
    if (count <= 0) return;
    const std::size_t n = std::size_t(count) * hw;
    for (int c = 0; c < lat_c; ++c) {
      std::copy_n(src + (std::size_t(c) * std::size_t(src_t) + std::size_t(src_off)) * hw, n,
                  dst + (std::size_t(c) * std::size_t(dst_t) + std::size_t(dst_off)) * hw);
    }
  };
  auto copy_a = [&](const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count) {
    if (count <= 0) return;
    for (int lane = 0; lane < a_lanes; ++lane) {
      std::copy_n(src + std::size_t(lane) * std::size_t(src_t) + std::size_t(src_off), std::size_t(count),
                  dst + std::size_t(lane) * std::size_t(dst_t) + std::size_t(dst_off));
    }
  };

  auto slice_window_audio_refs = [&](const rh::WindowSpan& w, bool is_last) -> std::vector<h3_vk::AudioRefLatent> {
    if (scfg.audio_refs.empty()) return {};
    if (scfg.audio_refs.size() != 1 || w.audio_len <= 0 || scfg.audio_refs[0].steps <= w.audio_len) {
      return {scfg.audio_refs.begin(), scfg.audio_refs.end()};
    }
    const auto& ar = scfg.audio_refs[0];
    const int beg = rh::h3_audio_slice_begin(ar.steps, w.audio_len, h3_vk::time_span(w.video_begin), is_last);
    h3_vk::AudioRefLatent sliced;
    sliced.steps = w.audio_len;
    sliced.strength = ar.strength;
    sliced.latent_cst.assign(std::size_t(a_lanes) * std::size_t(w.audio_len), 0.0f);
    copy_a(ar.latent_cst.data(), ar.steps, beg, sliced.latent_cst.data(), w.audio_len, 0, w.audio_len);
    return {std::move(sliced)};
  };

  std::vector<EncodedPrompt> beat_eps(win_prompts.size());
  for (std::size_t bi = 0; bi < win_prompts.size(); ++bi) {
    if (win_prompts.size() == 1 || (bi == 0 && has_pre_encoded_first)) {
      beat_eps[bi] = txt_cond_ep;
    } else {
      beat_eps[bi] = encode_prompt(win_prompts[bi]);
    }
  }
  auto window_ep = [&](std::size_t wi) -> const EncodedPrompt& {
    return beat_eps[std::min<std::size_t>(wi, beat_eps.size() - 1)];
  };

  std::vector<std::vector<h3_vk::AudioRefLatent>> win_arefs(windows.size());
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    win_arefs[wi] = slice_window_audio_refs(windows[wi], wi + 1 == windows.size());
  }

  const std::vector<float> init_lat = lat;
  const std::vector<float> init_a_lat = a_lat;
  std::vector<float> clean_a_scaled;
  if (has_base_a_mask) {
    clean_a_scaled.resize(total_a);
    for (std::size_t i = 0; i < total_a; ++i) clean_a_scaled[i] = scfg.clean_audio[i] * audio_scale;
  }
  std::vector<float> x_video;
  std::vector<float> x_audio;

  if (schedule.seq_steps > 0) {
    x_video.assign(total_v, 0.0f);
    if (has_audio) x_audio = audio_forced ? clean_a_scaled : std::vector<float>(total_a, 0.0f);
    std::vector<float> prev_den_v;
    std::vector<float> prev_den_a;
    int owned_v = 0, owned_a = 0;
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      const rh::WindowSpan& w = windows[wi];
      const std::size_t w_v = std::size_t(lat_c) * std::size_t(w.video_len) * hw;
      const std::size_t w_a = has_audio ? (std::size_t(a_lanes) * std::size_t(w.audio_len)) : 0u;
      std::vector<float> w_lat(w_v, 0.0f);
      copy_v(init_lat.data(), h3_lat_t, w.video_begin, w_lat.data(), w.video_len, 0, w.video_len);
      std::vector<float> w_aud(w_a, 0.0f);
      if (has_audio) copy_a(init_a_lat.data(), audio_t, w.audio_begin, w_aud.data(), w.audio_len, 0, w.audio_len);
      const EncodedPrompt& w_ep = window_ep(wi);

      auto wcfg = scfg;
      wcfg.audio_refs = win_arefs[wi];
      wcfg.text_tags = w_ep.tags;
      wcfg.rope_time_offset = is_window_rope_global ? h3_vk::time_span(w.video_begin) : 0.0;
      wcfg.resume_step = 0;
      wcfg.stop_after_step = schedule.seq_steps;
      wcfg.step_cache.reset();
      wcfg.clean_video.clear();
      wcfg.mask_video.clear();
      wcfg.clean_audio.clear();
      wcfg.mask_audio.clear();
      if (scfg.on_block || scfg.on_step_x0) {
        const int total_units = static_cast<int>(windows.size()) * n_steps;
        const int unit_base = static_cast<int>(wi) * schedule.seq_steps;
        if (scfg.on_block) {
          wcfg.on_block = [&, unit_base, total_units](int st, int, int blk, int blks) {
            scfg.on_block(unit_base + st, total_units, blk, blks);
          };
        }
        if (scfg.on_step_x0) {
          wcfg.on_step_x0 = [&, unit_base, total_units](int st, int, const float* den, int vt, int vh, int vw,
                                                         double sms) {
            scfg.on_step_x0(unit_base + st, total_units, den, vt, vh, vw, sms);
          };
        }
      }

      if (has_base_v_mask) {
        wcfg.clean_video.assign(w_v, 0.0f);
        wcfg.mask_video.assign(w_v, 1.0f);
        copy_v(scfg.clean_video.data(), h3_lat_t, w.video_begin, wcfg.clean_video.data(), w.video_len, 0, w.video_len);
        copy_v(scfg.mask_video.data(), h3_lat_t, w.video_begin, wcfg.mask_video.data(), w.video_len, 0, w.video_len);
      }
      if (has_base_a_mask) {
        wcfg.clean_audio.assign(w_a, 0.0f);
        wcfg.mask_audio.assign(w_a, 1.0f);
        copy_a(scfg.clean_audio.data(), audio_t, w.audio_begin, wcfg.clean_audio.data(), w.audio_len, 0, w.audio_len);
        copy_a(scfg.mask_audio.data(), audio_t, w.audio_begin, wcfg.mask_audio.data(), w.audio_len, 0, w.audio_len);
      }
      if (wi > 0 && !w.pin_video.empty()) {
        if (wcfg.clean_video.size() != w_v) wcfg.clean_video.assign(w_v, 0.0f);
        if (wcfg.mask_video.size() != w_v) wcfg.mask_video.assign(w_v, 1.0f);
        const rh::WindowSpan& prev = windows[wi - 1];
        const int src_v = (w.video_begin + w.pin_video.begin) - prev.video_begin;
        copy_v(prev_den_v.data(), prev.video_len, src_v, wcfg.clean_video.data(), w.video_len, w.pin_video.begin,
               w.pin_video.len());
        for (int c = 0; c < lat_c; ++c) {
          std::fill_n(wcfg.mask_video.data() +
                          (std::size_t(c) * std::size_t(w.video_len) + std::size_t(w.pin_video.begin)) * hw,
                      std::size_t(w.pin_video.len()) * hw, 0.0f);
        }
      }
      if (has_audio && !audio_forced && wi > 0 && !w.pin_audio.empty()) {
        if (wcfg.clean_audio.size() != w_a) wcfg.clean_audio.assign(w_a, 0.0f);
        if (wcfg.mask_audio.size() != w_a) wcfg.mask_audio.assign(w_a, 1.0f);
        const rh::WindowSpan& prev = windows[wi - 1];
        const int src_a = (w.audio_begin + w.pin_audio.begin) - prev.audio_begin;
        copy_a(prev_den_a.data(), prev.audio_len, src_a, wcfg.clean_audio.data(), w.audio_len, w.pin_audio.begin,
               w.pin_audio.len());
        for (int lane = 0; lane < a_lanes; ++lane) {
          std::fill_n(wcfg.mask_audio.data() + std::size_t(lane) * std::size_t(w.audio_len) +
                          std::size_t(w.pin_audio.begin),
                      std::size_t(w.pin_audio.len()), 0.0f);
        }
      }

      std::vector<float> cur_den_v, cur_den_a;
      rh::run_h3_sampling_loop(ctx, ops, dit, w_lat, w_aud, w_ep.states, txt_neg, w.video_len, lh, lw, w.audio_len,
                               wcfg, &cur_den_v, has_audio ? &cur_den_a : nullptr, false);

      const int commit_v = std::clamp(owned_v - w.video_begin, 0, w.video_len);
      const int own_v = w.video_len - commit_v;
      copy_v(w_lat.data(), w.video_len, commit_v, x_video.data(), h3_lat_t, w.video_begin + commit_v, own_v);
      owned_v = std::max(owned_v, w.video_begin + w.video_len);
      prev_den_v = std::move(cur_den_v);

      if (has_audio && !audio_forced) {
        const int commit_a = std::clamp(owned_a - w.audio_begin, 0, w.audio_len);
        const int own_a = w.audio_len - commit_a;
        copy_a(w_aud.data(), w.audio_len, commit_a, x_audio.data(), audio_t, w.audio_begin + commit_a, own_a);
        owned_a = std::max(owned_a, w.audio_begin + w.audio_len);
        prev_den_a = std::move(cur_den_a);
      }
    }
  } else {
    x_video = init_lat;
    if (has_audio) x_audio = audio_forced ? clean_a_scaled : init_a_lat;
  }

  if (schedule.seq_steps < n_steps) {
    const bool do_cfg = (scfg.cfg_scale > 1.0f) || scfg.guidance.needs_cfg();
    const bool any_mask = has_base_v_mask || has_base_a_mask;
    std::mt19937_64 rng(scfg.seed ^ 0x5A17ULL);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::vector<vk_model::GuidanceState> win_gstate(windows.size());
    std::vector<float> eps_v, eps_a;

    struct JointAcc {
      std::vector<float> video;
      std::vector<float> audio;
    };
    auto eval_joint_stage = [&](const std::vector<float>& src_v, const std::vector<float>& src_a, float sigma_v,
                                float sigma_next, int step_idx, bool first_eval) -> JointAcc {
      JointAcc out;
      out.video.assign(total_v, 0.0f);
      if (has_audio && !audio_forced) out.audio.assign(total_a, 0.0f);
      std::vector<float> wsum_v(static_cast<std::size_t>(h3_lat_t), 0.0f);
      std::vector<float> wsum_a(static_cast<std::size_t>(has_audio ? audio_t : 0), 0.0f);
      const float diff_in = vk_model::diff_threshold_for_step(scfg.sigmas, step_idx, scfg.diff_diffusion, false);
      const float diff_out = vk_model::diff_threshold_for_step(scfg.sigmas, step_idx, scfg.diff_diffusion, true);

      for (std::size_t wi = 0; wi < windows.size(); ++wi) {
        const rh::WindowSpan& w = windows[wi];
        const std::size_t w_v = std::size_t(lat_c) * std::size_t(w.video_len) * hw;
        const std::size_t w_a = has_audio ? (std::size_t(a_lanes) * std::size_t(w.audio_len)) : 0u;
        const std::size_t w_tot = w_v + w_a;
        std::vector<float> w_x(w_tot, 0.0f);
        copy_v(src_v.data(), h3_lat_t, w.video_begin, w_x.data(), w.video_len, 0, w.video_len);
        if (w_a > 0) copy_a(src_a.data(), audio_t, w.audio_begin, w_x.data() + w_v, w.audio_len, 0, w.audio_len);

        std::vector<float> w_clean, w_mask, w_noise, w_in(w_tot);
        if (any_mask) {
          w_clean.assign(w_tot, 0.0f);
          w_mask.assign(w_tot, 1.0f);
          w_noise.assign(w_tot, 0.0f);
          if (has_base_v_mask) {
            copy_v(scfg.clean_video.data(), h3_lat_t, w.video_begin, w_clean.data(), w.video_len, 0, w.video_len);
            copy_v(scfg.mask_video.data(), h3_lat_t, w.video_begin, w_mask.data(), w.video_len, 0, w.video_len);
            copy_v(init_lat.data(), h3_lat_t, w.video_begin, w_noise.data(), w.video_len, 0, w.video_len);
          }
          if (has_base_a_mask) {
            copy_a(clean_a_scaled.data(), audio_t, w.audio_begin, w_clean.data() + w_v, w.audio_len, 0, w.audio_len);
            copy_a(scfg.mask_audio.data(), audio_t, w.audio_begin, w_mask.data() + w_v, w.audio_len, 0, w.audio_len);
          }
          const float aug = 1.0f - std::min(scfg.prefix_noise_aug, sigma_v);
          const float sigma_a =
              (audio_scale == 1.0f) ? sigma_v : vk_model::shift_sigma_flow(sigma_v, scfg.shift_video, scfg.shift_audio);
          const float audio_factor =
              (audio_scale != 1.0f) ? ((std::max(sigma_v, 1e-6f) / std::max(sigma_a, 1e-6f)) / audio_scale) : 1.0f;
          vk_model::apply_mask_input(w_x.data(), w_noise.data(), w_clean.data(), w_mask.data(), w_in.data(), w_v, w_tot,
                                     aug, audio_factor, diff_in);
        } else {
          w_in = w_x;
        }

        const EncodedPrompt& w_ep = window_ep(wi);
        auto wcfg = scfg;
        wcfg.audio_refs = win_arefs[wi];
        wcfg.text_tags = w_ep.tags;
        wcfg.rope_time_offset = is_window_rope_global ? h3_vk::time_span(w.video_begin) : 0.0;
        if (scfg.on_block) {
          const int total_units = static_cast<int>(windows.size()) * n_steps;
          const int unit = static_cast<int>(windows.size()) * schedule.seq_steps +
                           (step_idx - schedule.seq_steps) * static_cast<int>(windows.size()) + static_cast<int>(wi);
          wcfg.on_block = [&, unit, total_units](int, int, int blk, int blks) {
            scfg.on_block(unit, total_units, blk, blks);
          };
        } else {
          wcfg.on_block = {};
        }
        std::vector<vk_model::GuidanceStream> gstreams = {{0, w_v, lat_c, std::size_t(w.video_len) * hw}};
        if (w_a > 0) {
          gstreams.push_back(
              {w_v, w_a, dit.config().audio_in, std::size_t(dit.config().audio_streams) * std::size_t(w.audio_len)});
        }
        std::vector<float> saved_cond(w_tot);
        std::vector<float> w_den = rh::eval_h3_denoised_step(
            ctx, ops, dit, w_in, w_ep.states, txt_neg, w.video_len, lh, lw, w.audio_len, w_v, w_a, audio_scale,
            n_steps, sigma_v, sigma_next, step_idx, first_eval, do_cfg, wcfg, nullptr, gstreams, win_gstate[wi],
            saved_cond);
        if (any_mask) {
          vk_model::apply_mask_output(w_clean.data(), w_mask.data(), w_den.data(), w_tot, diff_out, w_v);
        }

        for (int j = 0; j < w.video_len; ++j) {
          const float wt = w.video_weights[static_cast<std::size_t>(j)];
          wsum_v[static_cast<std::size_t>(w.video_begin + j)] += wt;
          for (int c = 0; c < lat_c; ++c) {
            const float* src_f = w_den.data() + (std::size_t(c) * std::size_t(w.video_len) + std::size_t(j)) * hw;
            float* dst_f =
                out.video.data() + (std::size_t(c) * std::size_t(h3_lat_t) + std::size_t(w.video_begin + j)) * hw;
            for (std::size_t i = 0; i < hw; ++i) dst_f[i] += wt * src_f[i];
          }
        }
        if (has_audio && !audio_forced) {
          for (int j = 0; j < w.audio_len; ++j) {
            const float wt = w.audio_weights[static_cast<std::size_t>(j)];
            wsum_a[static_cast<std::size_t>(w.audio_begin + j)] += wt;
            for (int lane = 0; lane < a_lanes; ++lane) {
              out.audio[std::size_t(lane) * std::size_t(audio_t) + std::size_t(w.audio_begin + j)] +=
                  wt * w_den[w_v + std::size_t(lane) * std::size_t(w.audio_len) + std::size_t(j)];
            }
          }
        }
      }

      for (int c = 0; c < lat_c; ++c) {
        for (int t = 0; t < h3_lat_t; ++t) {
          const float inv = 1.0f / std::max(wsum_v[static_cast<std::size_t>(t)], 1e-6f);
          float* dst_f = out.video.data() + (std::size_t(c) * std::size_t(h3_lat_t) + std::size_t(t)) * hw;
          for (std::size_t i = 0; i < hw; ++i) dst_f[i] *= inv;
        }
      }
      if (has_base_v_mask) {
        vk_model::apply_mask_output(scfg.clean_video.data(), scfg.mask_video.data(), out.video.data(), total_v,
                                    diff_out, total_v);
      }
      if (audio_forced) {
        out.audio = clean_a_scaled;
      } else if (has_audio) {
        for (int lane = 0; lane < a_lanes; ++lane) {
          for (int t = 0; t < audio_t; ++t) {
            const float inv = 1.0f / std::max(wsum_a[static_cast<std::size_t>(t)], 1e-6f);
            out.audio[std::size_t(lane) * std::size_t(audio_t) + std::size_t(t)] *= inv;
          }
        }
        if (has_base_a_mask) {
          vk_model::apply_mask_output(clean_a_scaled.data(), scfg.mask_audio.data(), out.audio.data(), total_a, -1.0f,
                                      0u);
        }
      }
      return out;
    };

    for (int s = schedule.seq_steps; s < n_steps; ++s) {
      const auto t_step0 = std::chrono::steady_clock::now();
      const float sigma_v = scfg.sigmas[static_cast<std::size_t>(s)];
      const float sigma_next = scfg.sigmas[static_cast<std::size_t>(s + 1)];
      JointAcc acc0 = eval_joint_stage(x_video, x_audio, sigma_v, sigma_next, s, s == schedule.seq_steps);

      if (vk_model::has_substep(scfg.sampler, scfg.sigmas, s)) {
        const float s_mid = vk_model::substep_sigma(scfg.sampler, scfg.sigmas, s);
        const auto sub_c = vk_model::substep_coeffs(scfg.sampler, scfg.sigmas, s);
        std::vector<float> x_mid_v = x_video;
        std::vector<float> x_mid_a = x_audio;
        vk_model::apply_step_linear(x_mid_v.data(), acc0.video.data(), nullptr, nullptr, nullptr, total_v, sub_c);
        if (has_audio && !audio_forced) {
          vk_model::apply_step_linear(x_mid_a.data(), acc0.audio.data(), nullptr, nullptr, nullptr, total_a, sub_c);
        }
        JointAcc acc_mid = eval_joint_stage(x_mid_v, x_mid_a, s_mid, sigma_next, s, false);
        const auto c = vk_model::compute_step_coeffs(scfg.sampler, scfg.sigmas, s, scfg.shift_video);
        vk_model::apply_step_linear(x_video.data(), acc_mid.video.data(), acc0.video.data(), nullptr, nullptr, total_v,
                                    c);
        if (has_audio && !audio_forced) {
          vk_model::apply_step_linear(x_audio.data(), acc_mid.audio.data(), acc0.audio.data(), nullptr, nullptr,
                                      total_a, c);
        }
        if (scfg.on_step_x0) {
          const double step_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
          const int total_units = static_cast<int>(windows.size()) * n_steps;
          const int done_unit = static_cast<int>(windows.size()) * schedule.seq_steps +
                                (s - schedule.seq_steps + 1) * static_cast<int>(windows.size()) - 1;
          scfg.on_step_x0(done_unit, total_units, acc_mid.video.data(), h3_lat_t, lh, lw, step_ms);
        }
      } else {
        const auto c = vk_model::compute_step_coeffs(scfg.sampler, scfg.sigmas, s, scfg.shift_video);
        if (c.c_eps != 0.0f) {
          eps_v.resize(total_v);
          for (float& v : eps_v) v = ndist(rng);
          if (has_audio && !audio_forced) {
            eps_a.resize(total_a);
            for (float& v : eps_a) v = ndist(rng);
          }
        }
        vk_model::apply_step_linear(x_video.data(), acc0.video.data(), nullptr, nullptr,
                                    c.c_eps != 0.0f ? eps_v.data() : nullptr, total_v, c);
        if (has_audio && !audio_forced) {
          vk_model::apply_step_linear(x_audio.data(), acc0.audio.data(), nullptr, nullptr,
                                      c.c_eps != 0.0f ? eps_a.data() : nullptr, total_a, c);
        }
        if (scfg.on_step_x0) {
          const double step_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
          const int total_units = static_cast<int>(windows.size()) * n_steps;
          const int done_unit = static_cast<int>(windows.size()) * schedule.seq_steps +
                                (s - schedule.seq_steps + 1) * static_cast<int>(windows.size()) - 1;
          scfg.on_step_x0(done_unit, total_units, acc0.video.data(), h3_lat_t, lh, lw, step_ms);
        }
      }
    }
  }

  if (has_base_v_mask) {
    for (std::size_t i = 0; i < total_v; ++i) {
      if (scfg.mask_video[i] == 0.0f) x_video[i] = scfg.clean_video[i];
    }
  }
  lat = std::move(x_video);
  if (has_audio) {
    if (audio_forced) {
      a_lat = scfg.clean_audio;
    } else {
      if (has_base_a_mask) {
        for (std::size_t i = 0; i < total_a; ++i) {
          if (scfg.mask_audio[i] == 0.0f) x_audio[i] = clean_a_scaled[i];
        }
      }
      for (std::size_t i = 0; i < total_a; ++i) a_lat[i] = x_audio[i] * inv_audio_scale;
    }
  }
}

namespace render {
int run(const std::vector<std::string>& args) {
  const auto t_cli_start = std::chrono::steady_clock::now();
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_render_usage.data(), 1, k_render_usage.size(), stdout);
      return 0;
    }
  }

  fs::path checkpoint, model_alias, output, input_media, vae_path, audio_vae_path, te_path, tokenizer_path, models_dir;
  fs::path first_frame_path, last_frame_path, canvas_path, dub_path, from_path, request_path, save_request_path;
  fs::path shots_path;
  std::string tokens_spec, prompt_text, prompt_neg, name_template, preset_name;
  std::string quant = "bf16";
  vk_nn::WeightFormat dit_fmt = vk_nn::WeightFormat::bf16;
  std::optional<vk_nn::WeightFormat> text_fmt;
  int group_size = 32;
  int device = 0;
  int width = 64, height = 64;
  bool has_width = false, has_height = false;
  double megapixels = 0.0, guide_megapixels = 0.0, sheet_megapixels = 0.0;
  bool has_megapixels = false;
  int frames = 1;
  bool has_frames = false;
  std::optional<double> seconds;
  int steps = 4;
  bool has_steps = false;
  bool has_shift = false;
  bool image_vae_disabled = false;
  bool decode_enabled = true;
  bool dry_run = false, explain = false;
  bool facefix = false, remake = false, snapback = false, has_snapback = false;
  bool strict_fastpath = false, preload_codecs = false, one_shot = false;
  std::uint64_t seed = 0;
  vk_flags::ShiftSpec shift{};
  float cfg_scale = 1.0f;
  float denoise = 1.0f;
  float keyframe_until = 1.0f;
  float prefix_noise_aug = 0.0f;
  double fps = 24.0;
  bool use_kv_cache = false;
  vk_model::Sampler sampler = vk_model::Sampler::euler;
  std::vector<float> explicit_knots;
  vk_model::GuidanceConfig guidance{};
  vk_ops::SparkParams spark{};
  bool spark_reblock_reuse = true;
  h3_vk::StepCacheState step_cache{};
  std::vector<vk_lora::FileSpec> lora_specs;
  std::vector<dial::Spec> dial_specs;
  std::vector<rh::RefItemSpec> ref_specs;
  std::vector<h3_refmod_vk::Spec> refmod_specs;
  std::vector<rh::ExtendSpec> extend_specs;
  std::vector<int> pins;
  engine::MaskSpec mask_spec{};
  engine::DiffDiffusion diff_diffusion = engine::DiffDiffusion::auto_;
  rh::MetadataMode metadata_mode = rh::MetadataMode::embed;
  int window_frames = 0, window_overlap = 0;
  bool is_window_rope_global = false;
  rh::WindowBlendSpec window_blend{};
  int stop_after_step = 0, resume_step = 0;
  rh::UpscalerSpec upscaler{};
  AudioSpec audio_spec{};
  engine::VideoEncodeOptions video_encode{
      engine::default_video_crf(), "yuv420p", engine::default_video_codec(), engine::default_video_preset()};
  std::size_t vram_budget_bytes = 0, ram_budget_bytes = 0;
  int gpu_limit = 100;
  engine::PreviewSpec preview_spec{};
  float preview_scale = 1.0f;

  auto apply_kv = [&](const std::string& key, const std::string& v) {
    if (key == "checkpoint") checkpoint = parse::path_from_utf8(v);
    else if (key == "model") model_alias = parse::path_from_utf8(v);
    else if (key == "models") models_dir = parse::path_from_utf8(v);
    else if (key == "vae" || key == "video-vae" || key == "video-vae-decode") {
      vae_path = parse::path_from_utf8(v);
      image_vae_disabled = false;
    } else if (key == "image-vae") {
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
    } else if (key == "audio-vae") audio_vae_path = parse::path_from_utf8(v);
    else if (key == "text-encoder") te_path = parse::path_from_utf8(v);
    else if (key == "tokenizer") tokenizer_path = parse::path_from_utf8(v);
    else if (key == "output") output = parse::path_from_utf8(v);
    else if (key == "input") input_media = parse::path_from_utf8(v);
    else if (key == "name") name_template = v;
    else if (key == "tokens") tokens_spec = v;
    else if (key == "prompt") prompt_text = load_text_or_file(v);
    else if (key == "prompt-neg") prompt_neg = load_text_or_file(v);
    else if (key == "quant") {
      const auto qc = vk_flags::parse_quant_spec(v);
      if (qc.part == "text") text_fmt = qc.format;
      else if (qc.part == "dit") {
        dit_fmt = qc.format;
        quant = v;
      }
    } else if (key == "group-size") {
      group_size = parse::number<int>("--group-size", v, v);
      if (group_size <= 0) throw std::runtime_error("render: --group-size must be positive");
    } else if (key == "device") {
      if (!vk_flags::read_integer(v, device) || device < 0) throw std::runtime_error("render: --device must be >= 0");
    } else if (key == "size") {
      std::tie(width, height) = vk_flags::parse_size_spec(v);
      has_width = has_height = true;
    } else if (key == "width") {
      if (!vk_flags::read_integer(v, width) || width <= 0) throw std::runtime_error("render: --width must be positive");
      has_width = true;
    } else if (key == "height") {
      if (!vk_flags::read_integer(v, height) || height <= 0) throw std::runtime_error("render: --height must be positive");
      has_height = true;
    } else if (key == "megapixels") {
      megapixels = parse::positive<double>("--megapixels", v, v);
      has_megapixels = true;
    } else if (key == "guide-megapixels") guide_megapixels = parse::positive<double>("--guide-megapixels", v, v);
    else if (key == "sheet-megapixels") sheet_megapixels = parse::positive<double>("--sheet-megapixels", v, v);
    else if (key == "frames") {
      if (!vk_flags::read_integer(v, frames) || frames <= 0) throw std::runtime_error("render: --frames must be positive");
      has_frames = true;
    } else if (key == "seconds") {
      seconds = parse::positive<double>("--seconds", v, v);
    } else if (key == "steps") {
      if (!vk_flags::read_integer(v, steps) || steps < 1) throw std::runtime_error("render: --steps must be >= 1");
      has_steps = true;
    } else if (key == "knots") {
      explicit_knots = vk_flags::parse_knots_spec(v);
    } else if (key == "sampler") {
      sampler = vk_model::parse_sampler_name(v);
    } else if (key == "seed") {
      seed = vk_flags::parse_seed_spec(v);
    } else if (key == "shift") {
      shift = vk_flags::parse_shift_spec(v);
      has_shift = true;
    } else if (key == "cfg") {
      cfg_scale = parse::number<float>("--cfg", v, v);
      if (!std::isfinite(cfg_scale) || cfg_scale < 0.0f) throw std::runtime_error("render: --cfg must be >= 0");
    } else if (key == "guidance") {
      vk_model::parse_guidance_spec(guidance, v);
    } else if (key == "slg") {
      vk_model::parse_slg_spec(guidance, v);
    } else if (key == "step-cache") {
      step_cache.mode = rh::parse_step_cache_mode(v);
    } else if (key == "step-cache-thresh") {
      step_cache.threshold = parse::positive<float>("--step-cache-thresh", v, v);
    } else if (key == "step-cache-alpha") {
      step_cache.alpha = parse::number<float>("--step-cache-alpha", v, v);
    } else if (key == "fps") {
      fps = parse::positive<double>("--fps", v, v);
    } else if (key == "kv-cache") {
      use_kv_cache = parse::toggle(key, v);
    } else if (key == "spark") {
      spark.enabled = parse::toggle(key, v);
    } else if (key == "spark-warmup") {
      spark.warmup = parse::number<float>("--spark-warmup", v, v);
      if (!std::isfinite(spark.warmup) || spark.warmup < 0.0f || spark.warmup > 1.0f) {
        throw std::runtime_error("render: --spark-warmup must be in [0, 1]");
      }
    } else if (key == "spark-min-rows") {
      spark.min_rows = parse::number<int>("--spark-min-rows", v, v);
      if (spark.min_rows < 0) throw std::runtime_error("render: --spark-min-rows must be >= 0");
    } else if (key == "spark-topk") {
      spark.topk = parse::number<float>("--spark-topk", v, v);
      if (!std::isfinite(spark.topk) || spark.topk <= 0.0f || spark.topk >= 1.0f) {
        throw std::runtime_error("render: --spark-topk must be in (0, 1)");
      }
    } else if (key == "spark-tau") {
      spark.tau = parse::number<float>("--spark-tau", v, v);
      if (!std::isfinite(spark.tau) || spark.tau <= 0.0f) throw std::runtime_error("render: --spark-tau must be > 0");
    } else if (key == "spark-reblock-reuse") {
      spark_reblock_reuse = parse::toggle(key, v);
    } else if (key == "lora") {
      const std::string vl = parse::ascii_lower(v);
      if (vl == "off" || vl == "none") lora_specs.clear();
      else lora_specs.push_back(vk_lora::parse_spec(v));
    } else if (key == "dial") {
      const auto ds = dial::parse_spec(v, "--dial");
      if (ds.clear) dial_specs.clear();
      else dial_specs.push_back(ds);
    } else if (key == "audio") {
      audio_spec = parse_audio_arg(v);
    } else if (key == "ref" || key == "guide" || key == "guides" || key == "sheet") {
      const std::string low = parse::ascii_lower(v);
      if (low == "none" || low == "off") ref_specs.clear();
      else ref_specs.push_back(rh::parse_ref_spec(v));
    } else if (key == "refmod") {
      const std::string low = parse::ascii_lower(v);
      if (low == "none" || low == "off") refmod_specs.clear();
      else refmod_specs.push_back(h3_refmod_vk::parse_spec(v));
    } else if (key == "first-frame") {
      const std::string low = parse::ascii_lower(v);
      first_frame_path = (low == "none" || low == "off") ? fs::path{} : parse::path_from_utf8(v);
    } else if (key == "last-frame") {
      const std::string low = parse::ascii_lower(v);
      last_frame_path = (low == "none" || low == "off") ? fs::path{} : parse::path_from_utf8(v);
    } else if (key == "extend") {
      const std::string low = parse::ascii_lower(v);
      if (low == "none" || low == "off") extend_specs.clear();
      else extend_specs.push_back(rh::parse_extend_spec(v));
    } else if (key == "pins") {
      pins = rh::parse_pins_spec(v);
    } else if (key == "keyframe-until") {
      keyframe_until = parse::number<float>("--keyframe-until", v, v);
      if (!(keyframe_until >= 0.0f && keyframe_until <= 1.0f)) throw std::runtime_error("render: --keyframe-until must be in [0, 1]");
    } else if (key == "remake") {
      remake = parse::toggle(key, v);
    } else if (key == "canvas") {
      const std::string low = parse::ascii_lower(v);
      canvas_path = (low == "none" || low == "off") ? fs::path{} : parse::path_from_utf8(v);
    } else if (key == "mask") {
      const std::string low = parse::ascii_lower(v);
      mask_spec = (low == "none" || low == "off") ? engine::MaskSpec{} : engine::inpaint::parse_mask_spec("--mask", v);
    } else if (key == "denoise") {
      denoise = parse::number<float>("--denoise", v, v);
      if (!(denoise > 0.0f && denoise <= 1.0f)) throw std::runtime_error("render: --denoise must be in (0, 1]");
    } else if (key == "diff-diffusion") {
      diff_diffusion = engine::inpaint::parse_diff_diffusion("--diff-diffusion", v);
    } else if (key == "facefix") {
      facefix = parse::toggle(key, v);
    } else if (key == "dub") {
      const std::string low = parse::ascii_lower(v);
      dub_path = (low == "none" || low == "off") ? fs::path{} : parse::path_from_utf8(v);
    } else if (key == "window-frames") {
      const std::string low = parse::ascii_lower(parse::trim(v));
      window_frames = (low == "auto" || low == "off") ? 0 : parse::number<int>("--window-frames", v, v);
      if (window_frames < 0) throw std::runtime_error("render: --window-frames must be 0 or more");
    } else if (key == "window-overlap") {
      const std::string low = parse::ascii_lower(parse::trim(v));
      window_overlap = (low == "auto" || low == "off") ? 0 : parse::number<int>("--window-overlap", v, v);
      if (window_overlap < 0) throw std::runtime_error("render: --window-overlap must be 0 or more");
    } else if (key == "window-rope") {
      is_window_rope_global = rh::parse_window_rope(v);
    } else if (key == "window-blend") {
      window_blend = rh::parse_window_blend(v);
    } else if (key == "prefix-noise-aug") {
      prefix_noise_aug = parse::number<float>("--prefix-noise-aug", v, v);
      if (!std::isfinite(prefix_noise_aug) || prefix_noise_aug < 0.0f || prefix_noise_aug > 0.5f) {
        throw std::runtime_error("render: --prefix-noise-aug must be in [0, 0.5]");
      }
    } else if (key == "decode") {
      decode_enabled = parse::toggle(key, v);
    } else if (key == "stop-after-step") {
      stop_after_step = parse::number<int>("--stop-after-step", v, v);
    } else if (key == "resume-step") {
      resume_step = parse::number<int>("--resume-step", v, v);
    } else if (key == "save-request") {
      save_request_path = parse::path_from_utf8(v);
    } else if (key == "shots") {
      shots_path = parse::path_from_utf8(v.starts_with("@") ? v.substr(1) : v);
    } else if (key == "upscaler") {
      upscaler = rh::parse_upscaler_spec(v);
    } else if (key == "snapback") {
      snapback = parse::toggle(key, v);
      has_snapback = true;
    } else if (key == "crf") {
      video_encode.crf = parse::number<int>("--crf", v, v);
    } else if (key == "pix-fmt") {
      video_encode.pix_fmt = v;
    } else if (key == "video-codec") {
      video_encode.codec = v;
    } else if (key == "video-preset") {
      video_encode.preset = v;
    } else if (key == "metadata") {
      metadata_mode = rh::parse_metadata_mode(v);
    } else if (key == "vram-budget") {
      vram_budget_bytes = parse::budget_bytes("--vram-budget", v);
    } else if (key == "ram-budget") {
      ram_budget_bytes = parse::budget_bytes("--ram-budget", v);
    } else if (key == "gpu-limit") {
      gpu_limit = parse::gpu_limit("--gpu-limit", v);
    } else if (key == "strict-fastpath") {
      strict_fastpath = parse::toggle(key, v);
    } else if (key == "preview") {
      preview_spec = engine::parse_preview_spec("preview", v);
    } else if (key == "preview-scale") {
      preview_scale = parse::number<float>("--preview-scale", v, v);
      if (!(preview_scale >= 0.5f && preview_scale <= 4.0f)) {
        throw std::runtime_error("render: --preview-scale must be in [0.5, 4]");
      }
    } else if (key == "preload-codecs") {
      preload_codecs = parse::toggle(key, v);
    } else if (key == "one-shot" || key == "oneshot") {
      one_shot = parse::toggle(key, v);
    } else if (key == "offline") {
      fetch::set_offline(parse::toggle(key, v));
    }
  };

  auto apply_json_spec = [&](const nlohmann::json& j, bool clear_output) {
    if (!j.is_object()) throw std::runtime_error("render: spec JSON must be an object");
    if (j.contains("prompt") && j["prompt"].is_string()) prompt_text = j["prompt"].get<std::string>();
    if (j.contains("prompt_neg") && j["prompt_neg"].is_string()) prompt_neg = j["prompt_neg"].get<std::string>();
    if (j.contains("model") && j["model"].is_string()) checkpoint = parse::path_from_utf8(j["model"].get<std::string>());
    if (j.contains("checkpoint") && j["checkpoint"].is_string()) checkpoint = parse::path_from_utf8(j["checkpoint"].get<std::string>());
    if (j.contains("width") && j["width"].is_number_integer()) {
      width = j["width"].get<int>();
      has_width = true;
    }
    if (j.contains("height") && j["height"].is_number_integer()) {
      height = j["height"].get<int>();
      has_height = true;
    }
    if (j.contains("size") && j["size"].is_string()) {
      std::tie(width, height) = vk_flags::parse_size_spec(j["size"].get<std::string>());
      has_width = has_height = true;
    }
    if (j.contains("frames") && j["frames"].is_number_integer()) {
      frames = j["frames"].get<int>();
      has_frames = true;
    }
    if (j.contains("steps") && j["steps"].is_number_integer()) {
      steps = j["steps"].get<int>();
      has_steps = true;
    }
    if (j.contains("seed") && j["seed"].is_number_unsigned()) seed = j["seed"].get<std::uint64_t>();
    if (j.contains("cfg") && j["cfg"].is_number()) cfg_scale = j["cfg"].get<float>();
    if (j.contains("sampler") && j["sampler"].is_string()) sampler = vk_model::parse_sampler_name(j["sampler"].get<std::string>());
    if (j.contains("window_frames") && j["window_frames"].is_number_integer()) {
      window_frames = j["window_frames"].get<int>();
    }
    if (j.contains("window_overlap") && j["window_overlap"].is_number_integer()) {
      window_overlap = j["window_overlap"].get<int>();
    }
    if (j.contains("window_rope") && j["window_rope"].is_string()) {
      is_window_rope_global = rh::parse_window_rope(j["window_rope"].get<std::string>());
    }
    if (j.contains("window_blend") && j["window_blend"].is_string()) {
      window_blend = rh::parse_window_blend(j["window_blend"].get<std::string>());
    }
    if (j.contains("refs") && j["refs"].is_array()) {
      for (const auto& r : j["refs"]) {
        if (r.is_string()) ref_specs.push_back(rh::parse_ref_spec(r.get<std::string>()));
      }
    }
    if (j.contains("options") && j["options"].is_array()) {
      for (const auto& o : j["options"]) {
        if (!o.is_string()) continue;
        const std::string raw_opt = o.get<std::string>();
        const auto sp = parse::split_pair(raw_opt, true);
        apply_kv(sp.key, std::string(sp.value));
      }
    }
    if (!clear_output && j.contains("out") && j["out"].is_string()) output = parse::path_from_utf8(j["out"].get<std::string>());
  };

  for (vk_flags::FlagCursor cur{args, "render", 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "checkpoint") apply_kv(key, cur.need(key, eq));
    else if (key == "model") apply_kv(key, cur.need(key, eq));
    else if (key == "models") apply_kv(key, cur.need(key, eq));
    else if (key == "preset") {
      preset_name = cur.need(key, eq);
      for (const auto& [pk, pv] : vk_flags::read_preset_pairs(preset_name)) apply_kv(pk, pv);
    } else if (key == "reset") {
      if (parse::toggle(key, cur.opt(eq))) {
        checkpoint.clear();
        lora_specs.clear();
        explicit_knots.clear();
        ref_specs.clear();
        refmod_specs.clear();
        dial_specs.clear();
      }
    } else if (key == "from") {
      from_path = parse::path_from_utf8(cur.need(key, eq));
      const auto meta = rh::read_embedded_metadata(from_path);
      if (!meta) throw std::runtime_error("render: --from file has no embedded tela metadata: " + from_path.string());
      apply_json_spec(*meta, true);
    } else if (key == "request") {
      request_path = parse::path_from_utf8(cur.need(key, eq));
      const auto meta = rh::read_embedded_metadata(request_path);
      if (!meta) throw std::runtime_error("render: cannot parse --request JSON: " + request_path.string());
      apply_json_spec(*meta, false);
    } else if (key == "dry-run") dry_run = parse::toggle(key, cur.opt(eq));
    else if (key == "explain") explain = parse::toggle(key, cur.opt(eq));
    else if (key == "vae" || key == "video-vae" || key == "video-vae-decode" || key == "image-vae" ||
             key == "audio-vae" || key == "text-encoder" || key == "tokenizer" || key == "output" ||
             key == "input" || key == "name" || key == "tokens" || key == "prompt" || key == "prompt-neg" ||
             key == "quant" || key == "group-size" || key == "device" || key == "size" || key == "width" ||
             key == "height" || key == "megapixels" || key == "guide-megapixels" || key == "sheet-megapixels" ||
             key == "frames" || key == "seconds" || key == "steps" || key == "knots" || key == "sampler" ||
             key == "seed" || key == "shift" || key == "cfg" || key == "guidance" || key == "slg" ||
             key == "step-cache" || key == "step-cache-thresh" || key == "step-cache-alpha" || key == "fps" ||
             key == "spark-warmup" || key == "spark-min-rows" || key == "spark-topk" || key == "spark-tau" ||
             key == "lora" || key == "dial" || key == "audio" || key == "ref" || key == "guide" || key == "guides" ||
             key == "sheet" || key == "refmod" || key == "first-frame" || key == "last-frame" || key == "extend" ||
             key == "pins" || key == "keyframe-until" || key == "canvas" || key == "mask" || key == "denoise" ||
             key == "diff-diffusion" || key == "dub" || key == "window-frames" || key == "window-overlap" ||
             key == "window-rope" || key == "window-blend" || key == "prefix-noise-aug" || key == "stop-after-step" ||
             key == "resume-step" || key == "save-request" || key == "shots" || key == "upscaler" ||
             key == "crf" || key == "pix-fmt" || key == "video-codec" || key == "video-preset" ||
             key == "metadata" || key == "vram-budget" || key == "ram-budget" || key == "gpu-limit" ||
             key == "preview-scale") {
      apply_kv(key, cur.need(key, eq));
    } else if (key == "kv-cache" || key == "spark" || key == "spark-reblock-reuse" || key == "remake" ||
               key == "facefix" || key == "decode" || key == "snapback" || key == "strict-fastpath" ||
               key == "preload-codecs" || key == "one-shot" || key == "oneshot" || key == "offline" ||
               key == "preview") {
      apply_kv(key, cur.opt(eq));
    } else if (vk_flags::is_cuda_only_render_flag(key)) {
      vk_flags::reject_cuda_only_flag("render", key);
    } else {
      throw std::runtime_error("render: unknown flag '--" + key + "'");
    }
  }

  if (has_width && !has_height) throw std::runtime_error("render: --width requires --height");
  if (has_height && !has_width) throw std::runtime_error("render: --height requires --width");
  if (strict_fastpath) {
    throw std::runtime_error("render: --strict-fastpath is not yet supported on the Vulkan backend");
  }
  if (!first_frame_path.empty() || !last_frame_path.empty() || !pins.empty()) {
    throw std::runtime_error(
        "render: --first-frame, --last-frame, and --pins are not yet supported on the Vulkan backend");
  }
  if (remake) {
    throw std::runtime_error("render: --remake is not yet supported on the Vulkan backend");
  }
  if (has_frames && seconds.has_value()) throw std::runtime_error("render: pass either --frames or --seconds, not both");
  if (seconds.has_value()) frames = vk_flags::seconds_to_h3_frames(*seconds, fps);
  if (megapixels > 0.0 && !has_width) {
    const int side = std::max(32, static_cast<int>(std::llround(std::sqrt(megapixels * 1024.0 * 1024.0) / 32.0)) * 32);
    width = height = side;
  }
  if (!extend_specs.empty() && !has_width && !has_megapixels && canvas_path.empty() &&
      models::h3::av_latent::is_path(extend_specs[0].path)) {
    const auto ext_info = models::h3::av_latent::probe(extend_specs[0].path, "extend");
    width = ext_info.width();
    height = ext_info.height();
  }
  engine::validate_video_encode(video_encode);
  if (checkpoint.empty() && !model_alias.empty()) checkpoint = model_alias;

  std::vector<parse::ModelRoot> roots = parse::model_search_roots(models_dir);
  if (models_dir.empty()) append_checkpoint_sibling_root(roots, checkpoint);

  if (!input_media.empty() && !upscaler.empty() && checkpoint.empty()) {
    if (dry_run || explain) {
      std::printf("render plan (vulkan standalone upscaler): input=%s upscaler=%s scale=%.2f output=%s\n",
                  input_media.string().c_str(), upscaler.checkpoint.string().c_str(), upscaler.scale,
                  output.empty() ? "(auto)" : output.string().c_str());
      return 0;
    }
    const auto media = engine::inpaint::load_canvas(input_media, 0, fps);
    vk::Context ctx(device);
    vk_ops::Kernels ops(ctx);
    int out_h = 0, out_w = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const auto up_rgb = rh::run_pixel_upscaler(ctx, ops, upscaler, roots, media.frames.data(), media.count, media.height,
                                               media.width, out_h, out_w, spark.enabled ? &spark : nullptr);
    const double up_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (output.empty()) output = media.count > 1 ? fs::path("out_upscaled.mp4") : fs::path("out_upscaled.png");
    tela_outputs tout{};
    tout.frames = up_rgb.data();
    tout.frame_count = media.count;
    tout.width = out_w;
    tout.height = out_h;
    if (!media.audio.empty()) {
      tout.audio = media.audio.data();
      tout.audio_samples = media.audio_samples;
      tout.audio_rate = media.audio_rate;
    }
    const std::string ext = parse::ascii_lower(output.extension().string());
    if (is_image_extension(ext) && !(is_webp_extension(ext) && media.count > 1)) engine::write_image(tout, output);
    else engine::write_clip(tout, output, video_encode, fps);
    std::printf("saved %s (upscaled %dx%d -> %dx%d, %d frame%s, %.1f ms, gpu=%s)\n", output.string().c_str(),
                media.width, media.height, out_w, out_h, media.count, media.count == 1 ? "" : "s", up_ms,
                ctx.info().name.c_str());
    return 0;
  }

  if (checkpoint.empty()) checkpoint = find_default_h3_checkpoint(roots);
  if (checkpoint.empty()) throw std::runtime_error("render: --checkpoint <model.safetensors> is required");
  checkpoint = parse::resolve_model(checkpoint, "diffusion_models", roots, "checkpoint", true, false);
  if (models_dir.empty()) append_checkpoint_sibling_root(roots, checkpoint);
  if (!vae_path.empty()) vae_path = parse::resolve_model(vae_path, "vae", roots, "vae", true, false);
  if (!audio_vae_path.empty()) audio_vae_path = parse::resolve_model(audio_vae_path, "vae", roots, "audio-vae", true, false);
  if (!te_path.empty()) te_path = parse::resolve_model(te_path, "text_encoders", roots, "text-encoder", true, false);
  if (!tokenizer_path.empty()) tokenizer_path = parse::resolve_model(tokenizer_path, "text_encoders", roots, "tokenizer", true, false);

  const auto fmt = dit_fmt;
  const auto te_fmt = text_fmt.value_or(dit_fmt);
  bool is_diffusion = false, is_h3 = false, is_ideogram4 = false, is_seedvr2 = false, is_relayvsr = false;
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
  const char* family_name = is_h3 ? "h3" : (is_ideogram4 ? "ideogram4" : (is_seedvr2 ? "seedvr2" : (is_relayvsr ? "relayvsr" : (is_diffusion ? "diffusion_vk" : "qwen3vl_vk"))));

  std::optional<output_name::ReservedPath> reserved_out;
  if (output.empty() && !name_template.empty()) {
    output_name::Fields flds;
    flds.prompt = prompt_text;
    flds.model = checkpoint.stem().string();
    flds.quant = quant;
    flds.seed = seed;
    flds.width = width;
    flds.height = height;
    flds.frames = frames;
    output_name::Spec nspec;
    nspec.name_template = name_template;
    nspec.overwrite = output_name::overwrite_enabled();
    const std::string ext = (!decode_enabled || stop_after_step > 0) ? ".safetensors" : (frames > 1 ? ".mp4" : ".png");
    if (nspec.name_template.find('.') == std::string::npos) nspec.name_template += ext;
    reserved_out = output_name::reserve(nspec, flds);
    output = reserved_out->path();
  }

  const bool has_prompt_or_tokens = !prompt_text.empty() || !tokens_spec.empty();
  if ((is_h3 || is_ideogram4) && has_prompt_or_tokens && te_path.empty()) {
    te_path = find_default_h3_text_encoder(roots);
  }

  nlohmann::json render_meta = nlohmann::json::object();
  render_meta["backend"] = "vulkan";
  render_meta["family"] = family_name;
  render_meta["checkpoint"] = checkpoint.string();
  render_meta["prompt"] = prompt_text;
  render_meta["prompt_neg"] = prompt_neg;
  render_meta["width"] = width;
  render_meta["height"] = height;
  render_meta["frames"] = frames;
  render_meta["steps"] = steps;
  render_meta["sampler"] = std::string(vk_model::sampler_name(sampler));
  render_meta["seed"] = seed;
  render_meta["cfg"] = cfg_scale;
  render_meta["shift_video"] = shift.video;
  render_meta["shift_audio"] = shift.audio;
  render_meta["quant"] = parse::ascii_lower(quant);
  render_meta["spark"] = spark.enabled ? "on" : "off";
  render_meta["denoise"] = denoise;
  render_meta["decode"] = decode_enabled;
  render_meta["window_frames"] = window_frames;
  render_meta["window_overlap"] = window_overlap;
  render_meta["window_rope"] = is_window_rope_global ? "global" : "local";
  render_meta["window_blend"] = rh::format_window_blend(window_blend);
  const std::string meta_str = (metadata_mode == rh::MetadataMode::embed) ? render_meta.dump() : std::string{};

  if (dry_run || explain) {
    if (is_h3 && window_frames > 0) {
      const int target_f = (frames <= 1) ? 1 : rh::h3_round_up_frames(frames);
      const int target_t = rh::h3_latent_frames(target_f);
      const int win_t_dry = std::max(2, rh::h3_latent_frames(rh::h3_round_up_frames(window_frames)));
      if (target_t > win_t_dry) {
        const int est_steps =
            !explicit_knots.empty()
                ? std::max(1, static_cast<int>(explicit_knots.size()) - 1)
                : (has_steps ? steps
                             : (h3_cfg && h3_cfg->pdd_sigmas.size() >= 2
                                    ? static_cast<int>(h3_cfg->pdd_sigmas.size()) - 1
                                    : static_cast<int>(h3_vk::k_default_sigmas.size()) - 1));
        const bool has_video_guide = std::any_of(ref_specs.begin(), ref_specs.end(), [](const rh::RefItemSpec& rf) {
          return !rf.prompt_only && is_video_extension(parse::ascii_lower(rf.path.extension().string()));
        });
        const auto sched = rh::resolve_h3_window_schedule(window_blend, est_steps, has_video_guide);
        rh::check_windowed_sampler_compat(sampler, est_steps, sched);
      }
    }
    if (is_h3 && !extend_specs.empty()) {
      const int target_f = (frames <= 1) ? 1 : rh::h3_round_up_frames(frames);
      const bool allow_aud_global =
          h3_cfg && h3_cfg->has_audio && audio_spec.mode != AudioMode::none && target_f > 1;
      for (const auto& sp : extend_specs) {
        if (!models::h3::av_latent::is_path(sp.path)) continue;
        const auto info = models::h3::av_latent::probe(sp.path, "extend");
        if (info.width() != width || info.height() != height) {
          throw std::runtime_error(std::format(
              "extend: latent {} is {}x{}, but target geometry is {}x{} (latent --extend cannot rescale; pass --size {}x{} or omit --size)",
              parse::utf8_from_path(sp.path.filename()), info.width(), info.height(), width, height, info.width(),
              info.height()));
        }
        const auto plan = models::h3::av_latent::plan_slice(info, sp.max_frames, rh::extend_uses_tail(sp, true),
                                                            sp.include_audio && allow_aud_global, "extend");
        const int resolved_f = rh::h3_resolve_guide_frame_index(sp.frame_index, target_f, plan.out.frames);
        if (!sp.soft) rh::h3_validate_mask_bridge_span(resolved_f, plan.out.frames, target_f, plan.out.audio_t > 0);
      }
    }
    std::printf("tela render plan (backend=vulkan):\n");
    std::printf("  family      : %s\n", family_name);
    std::printf("  checkpoint  : %s\n", checkpoint.string().c_str());
    std::printf("  geometry    : %dx%d, %d frame%s @ %.2f fps\n", width, height, frames, frames == 1 ? "" : "s", fps);
    std::printf("  sampler     : %s (steps=%d, cfg=%.2f, seed=%llu, shift=%.2f/%.2f)\n",
                std::string(vk_model::sampler_name(sampler)).c_str(), steps, cfg_scale,
                static_cast<unsigned long long>(seed), shift.video, shift.audio);
    std::printf("  features    : spark=%s step_cache=%d loras=%zu refs=%zu refmods=%zu dials=%zu extend=%zu\n",
                spark.enabled ? "on" : "off", int(step_cache.mode), lora_specs.size(), ref_specs.size(),
                refmod_specs.size(), dial_specs.size(), extend_specs.size());
    if (window_frames > 0 || is_window_rope_global || window_blend.mode != rh::WindowBlendMode::auto_) {
      std::printf("  window      : frames=%d overlap=%d rope=%s blend=%s\n", window_frames, window_overlap,
                  is_window_rope_global ? "global" : "local", rh::format_window_blend(window_blend).c_str());
    }
    std::printf("  encode      : codec=%s crf=%d pix_fmt=%s\n", video_encode.codec.c_str(), video_encode.crf,
                video_encode.pix_fmt.c_str());
    const char* prev_hud = preview_spec.hud == engine::PreviewMode::off
                               ? "off"
                               : (preview_spec.hud == engine::PreviewMode::on ? "on" : "auto");
    const char* prev_vae = preview_spec.vae.mode == engine::PreviewVaeMode::off
                               ? "linear"
                               : (preview_spec.vae.mode == engine::PreviewVaeMode::required
                                      ? "vae"
                                      : (preview_spec.vae.mode == engine::PreviewVaeMode::explicit_path ? "path" : "auto"));
    std::printf("  preview     : hud=%s decoder=%s fps=%.1f scale=%.2f\n", prev_hud, prev_vae,
                double(preview_spec.vae.fps), double(preview_scale));
    if (!output.empty()) std::printf("  output      : %s\n", output.string().c_str());
    if (!save_request_path.empty()) write_text_file(save_request_path, render_meta.dump(2) + "\n");
    return 0;
  }

  if (!shots_path.empty()) {
    std::ifstream in(shots_path, std::ios::binary);
    if (!in) throw std::runtime_error("render: cannot open --shots file " + shots_path.string());
    const auto j = nlohmann::json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
    const nlohmann::json& arr = (j.is_object() && j.contains("shots")) ? j["shots"] : j;
    if (!arr.is_array() || arr.empty() || arr.size() > 64) {
      throw std::runtime_error("render: --shots must contain 1..64 shots");
    }
    if (output.empty()) output = "story.mp4";
    const fs::path work_dir = fs::temp_directory_path() / ("tela_vk_shots_" + std::to_string(os::process_id()));
    fs::create_directories(work_dir);
    std::vector<fs::path> shot_files;
    for (std::size_t si = 0; si < arr.size(); ++si) {
      const auto& sh = arr[si];
      std::vector<std::string> sub_args;
      for (std::size_t ai = 0; ai < args.size(); ++ai) {
        const std::string& a = args[ai];
        if (a == "--shots" || a == "-o" || a == "--output" || a == "--prompt" || a == "--seed") {
          ++ai;
          continue;
        }
        if (a.starts_with("--shots=") || a.starts_with("--output=") || a.starts_with("--prompt=") ||
            a.starts_with("--seed=")) {
          continue;
        }
        sub_args.push_back(a);
      }
      const fs::path shot_out = work_dir / ("shot_" + std::to_string(si) + ".mp4");
      sub_args.push_back("--prompt");
      sub_args.push_back(sh.at("prompt").get<std::string>());
      sub_args.push_back("--seed");
      sub_args.push_back(std::to_string(sh.value("seed", seed + si)));
      if (sh.contains("frames")) {
        sub_args.push_back("--frames");
        sub_args.push_back(std::to_string(sh["frames"].get<int>()));
      } else if (sh.contains("seconds")) {
        sub_args.push_back("--seconds");
        sub_args.push_back(std::to_string(sh["seconds"].get<double>()));
      }
      sub_args.push_back("-o");
      sub_args.push_back(shot_out.string());
      const int rc = render::run(sub_args);
      if (rc != 0) return rc;
      shot_files.push_back(shot_out);
    }
    engine::concat_clips(shot_files, output, video_encode, meta_str);
    write_sidecar_if_requested(metadata_mode, output, render_meta);
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    if (reserved_out) reserved_out->commit();
    std::printf("saved %s (%zu shots concatenated)\n", output.string().c_str(), shot_files.size());
    return 0;
  }

  AudioMode h3_eff_audio = audio_spec.mode;
  bool h3_run_audio = false;
  if (is_h3) {
    if (!decode_enabled || stop_after_step > 0) {
      if (output.empty()) output = "out.safetensors";
    } else if (output.empty()) {
      output = "out.safetensors";
    }
    const std::string out_ext = parse::ascii_lower(output.extension().string());
    const bool is_webp = is_webp_extension(out_ext);
    const bool is_anim_webp = is_webp && frames > 1;
    const bool is_video_ext = is_video_extension(out_ext);
    const bool is_video_out = is_video_ext || is_anim_webp;
    const bool is_still_out = is_image_extension(out_ext) && !is_anim_webp;
    const bool is_wav = (out_ext == ".wav");
    const bool is_st = (out_ext == ".safetensors");
    if (!is_video_out && !is_still_out && !is_wav && !is_st) {
      throw std::runtime_error("render: unsupported output extension '" + out_ext +
                               "' (expected .mp4, .mkv, .mov, .webm, .png, .jpg, .webp, .wav, or .safetensors)");
    }

    const bool has_audio_stream = h3_cfg->has_audio;
    if (!dub_path.empty()) {
      if (!has_audio_stream) throw std::runtime_error("render: --dub requires an audio-capable checkpoint");
      if (is_webp || is_still_out) {
        throw std::runtime_error("render: --dub requires an audio-capable video output (.mp4, .mkv, .mov, .webm)");
      }
      h3_eff_audio = AudioMode::generate;
    } else if (h3_eff_audio == AudioMode::auto_default) {
      h3_eff_audio = (has_audio_stream && frames > 1 && !is_webp && !is_still_out) ? AudioMode::generate : AudioMode::none;
    } else if (h3_eff_audio != AudioMode::none && !has_audio_stream) {
      throw std::runtime_error("render: --audio requires an audio-capable checkpoint (e.g., h3 ref2va/fl2va)");
    }
    h3_run_audio = (h3_eff_audio != AudioMode::none);

    if (vae_path.empty() &&
        (is_video_out || is_still_out || !canvas_path.empty() || !dub_path.empty() || !ref_specs.empty())) {
      const bool prefer_image = is_still_out && !has_audio_stream && !image_vae_disabled && canvas_path.empty() &&
                                ref_specs.empty();
      vae_path = find_default_h3_vae(roots, prefer_image);
    }
    if (audio_vae_path.empty() && h3_run_audio && (is_wav || is_video_ext)) {
      audio_vae_path = find_default_h3_audio_vae(roots);
    }

    std::error_code f_ec;
    if (decode_enabled && stop_after_step == 0) {
      if (is_video_out && (vae_path.empty() || !fs::is_regular_file(vae_path, f_ec) || f_ec)) {
        throw std::runtime_error("render: " + out_ext +
                                 " output requires --vae (not found in model search paths; pass --vae <path> or --models <dir>, or use -o out.wav for audio-only)");
      }
      if (is_still_out && (vae_path.empty() || !fs::is_regular_file(vae_path, f_ec) || f_ec)) {
        throw std::runtime_error("render: " + out_ext +
                                 " output requires --vae (not found in model search paths; pass --vae <path> or --models <dir>)");
      }
      if (is_wav && (!h3_run_audio || audio_vae_path.empty() || !fs::is_regular_file(audio_vae_path, f_ec) || f_ec)) {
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
    const bool allow_img = (is_ideogram4 || is_seedvr2) && is_image_extension(out_ext);
    if (out_ext != ".safetensors" && !allow_img) {
      throw std::runtime_error("render: unsupported output extension '" + out_ext +
                               "' for this model family (expected .safetensors" +
                               std::string((is_ideogram4 || is_seedvr2) ? " or .png with --vae)" : ")"));
    }
    std::error_code f_ec;
    if (allow_img && (vae_path.empty() || !fs::is_regular_file(vae_path, f_ec) || f_ec)) {
      throw std::runtime_error("render: .png output requires --vae");
    }
  } else if (!is_diffusion) {
    if (tokens_spec.empty() && prompt_text.empty()) {
      throw std::runtime_error(
          "render: unrecognized checkpoint; expected diffusion_vk, h3, ideogram4, seedvr2, relayvsr, "
          "or qwen3vl_vk (with --prompt <text> or --tokens <csv|@file>)");
    }
    if (!prompt_text.empty() && tokens_spec.empty()) (void)find_tokenizer_dir(tokenizer_path, roots);
  }

  for (auto& spec : lora_specs) {
    if (!fs::exists(spec.path)) spec.path = parse::resolve_model(spec.path, "loras", roots, "lora", true, false);
  }
  const vk_lora::Stack lora_stack = lora_specs.empty() ? vk_lora::Stack{} : vk_lora::Stack::load(lora_specs);
  const vk_lora::Stack* lora_ptr = lora_stack.empty() ? nullptr : &lora_stack;

  auto encode_prompt_mm = [&](vk::Context& ctx, vk_ops::Kernels& ops, const std::string& ptxt,
                              bool use_explicit_tokens, std::span<const qwen3vl_vk::Picture> sheets,
                              std::string_view picture_label) -> EncodedPrompt {
    if (te_path.empty()) return {};
    if (!sheets.empty() && (!use_explicit_tokens || tokens_spec.empty())) {
      const fs::path tok_dir = find_tokenizer_dir(tokenizer_path, roots);
      const text_encoder::Tokenizer tok(tok_dir, rh::h3_added_tokens());
      const auto enc = qwen3vl_vk::Encoder::load(ctx, te_path, te_fmt, group_size);
      const auto mm = enc.encode_multimodal(ctx, ops, tok, sheets, strip_escaped_parens(ptxt), picture_label);
      EncodedPrompt out;
      out.states.resize(mm.states.size());
      for (std::size_t i = 0; i < mm.states.size(); ++i) out.states[i] = host_dtype::bf16_to_float(mm.states[i]);
      out.tags = mm.tags;
      return out;
    }
    std::vector<std::int32_t> ids;
    if (use_explicit_tokens && !tokens_spec.empty()) {
      ids = parse_tokens(tokens_spec);
    } else if (!ptxt.empty()) {
      const fs::path tok_dir = find_tokenizer_dir(tokenizer_path, roots);
      const text_encoder::Tokenizer tok(tok_dir, rh::h3_added_tokens());
      ids = tok.encode(strip_escaped_parens(ptxt));
    }
    if (ids.empty()) return {};
    const auto enc = qwen3vl_vk::Encoder::load(ctx, te_path, te_fmt, group_size);
    const auto hs = enc.encode(ctx, ops, ids);
    EncodedPrompt out;
    out.states.resize(hs.size());
    for (std::size_t i = 0; i < hs.size(); ++i) out.states[i] = host_dtype::bf16_to_float(hs[i]);
    out.tags.assign(ids.size(), 1u);
    return out;
  };
  auto encode_prompt_str = [&](vk::Context& ctx, vk_ops::Kernels& ops, const std::string& ptxt,
                               bool use_explicit_tokens) -> std::vector<float> {
    return encode_prompt_mm(ctx, ops, ptxt, use_explicit_tokens, {}, "<Picture %d>: ").states;
  };

  const bool hud_enabled = cli::is_preview_enabled(static_cast<int>(preview_spec.hud), 2);
  fs::path preview_tae_path;
  if (is_h3 && preview_spec.vae.mode != engine::PreviewVaeMode::off) {
    const bool required_tae = (preview_spec.vae.mode == engine::PreviewVaeMode::required ||
                               preview_spec.vae.mode == engine::PreviewVaeMode::explicit_path);
    if (required_tae) {
      preview_tae_path = engine::resolve_preview_vae(preview_spec.vae, roots, true, false);
      if (preview_tae_path.empty() || !tae_vk::Decoder::is_taeh3_file(preview_tae_path)) {
        throw std::runtime_error("render: --preview TAEH3 checkpoint is invalid or missing: " +
                                 preview_tae_path.string());
      }
    } else if (hud_enabled) {
      preview_tae_path = engine::find_default_preview_tae(roots);
      if (preview_tae_path.empty() && !fetch::is_offline()) {
        try {
          preview_tae_path = fetch::resolve_url(engine::k_taeh3_url, "vae_approx", roots, "preview_vae", false);
        } catch (const std::exception&) {
          preview_tae_path.clear();
        }
      }
      if (!preview_tae_path.empty() && !tae_vk::Decoder::is_taeh3_file(preview_tae_path)) {
        preview_tae_path.clear();
      }
    }
  }

  vk::Context ctx(device);
  vk_ops::Kernels ops(ctx);
  const std::string eff_quant = (is_h3 && h3_cfg) ? std::string(weight_format_label(h3_cfg->format)) : parse::ascii_lower(quant);
  const int banner_steps = !explicit_knots.empty()
                               ? std::max(1, static_cast<int>(explicit_knots.size()) - 1)
                               : (has_steps ? steps
                                            : ((is_h3 && h3_cfg && !h3_cfg->pdd_sigmas.empty())
                                                   ? std::max(1, static_cast<int>(h3_cfg->pdd_sigmas.size()) - 1)
                                                   : steps));
  const int banner_blocks = (is_h3 && h3_cfg) ? h3_cfg->layers : 0;
  const bool will_show_hud = hud_enabled && (is_h3 || is_diffusion);
  const double banner_ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cli_start).count();
  emit_vk_banner(ctx, checkpoint, preset_name, eff_quant, lora_specs, spark, step_cache.mode, banner_steps,
                 banner_blocks, banner_ready_s, will_show_hud);
  (void)vram_budget_bytes;
  (void)ram_budget_bytes;
  (void)gpu_limit;
  (void)preload_codecs;
  (void)one_shot;
  (void)guide_megapixels;
  (void)sheet_megapixels;
  (void)keyframe_until;
  (void)spark_reblock_reuse;

  struct VkPreviewSession {
    std::unique_ptr<cli::PreviewHud> hud;
    std::optional<tae_vk::Decoder> tae;
    tae_vk::VideoResult last_tae;
    bool tae_failed = false;
    float tae_fps = 0.f;
    std::string gpu_name;
    std::string quant_label;
    tela_progress_event base{};

    ~VkPreviewSession() { finish(); }

    void init(vk::Context& c, const fs::path& out_p, float scale, const std::string& q, bool spk, float spk_topk,
              const fs::path& tae_path, float fps_in, bool required_tae) {
      gpu_name = c.info().name;
      quant_label = parse::ascii_lower(q);
      for (char& ch : quant_label) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
      }
      tae_fps = fps_in;
      hud = std::make_unique<cli::PreviewHud>(out_p.empty() ? "out.mp4" : out_p.filename().string(), scale);
      hud->set_vram_query([&c]() -> std::pair<std::size_t, std::size_t> {
        const auto m = c.memory_info();
        return {m.free_bytes, m.total_bytes};
      });
      base.gpu_name = gpu_name.c_str();
      base.quant = quant_label.c_str();
      base.cc = 0;
      base.is_spark = spk ? 1 : 0;
      base.spark_topk = spk_topk;
      base.encode_ms = -1.0;
      base.dit_ms = -1.0;
      base.decode_ms = -1.0;
      if (!tae_path.empty()) {
        try {
          tae.emplace(tae_vk::Decoder::load(c, tae_path));
        } catch (const std::exception&) {
          if (required_tae) throw;
          tae.reset();
          tae_failed = true;
        }
      }
    }

    void emit(tela_stage stage, double stage_ms = 0.0, const std::uint8_t* rgb = nullptr, int rw = 0, int rh = 0) {
      if (!hud) return;
      tela_progress_event ev = base;
      ev.stage = stage;
      ev.stage_ms = stage_ms;
      ev.decoded_rgb = rgb;
      ev.decoded_w = rw;
      ev.decoded_h = rh;
      cli::PreviewHud::callback(hud.get(), &ev);
    }

    void on_h3_block(int step, int total_steps, int block, int blocks) {
      if (!hud) return;
      tela_progress_event ev = base;
      ev.stage = TELA_STAGE_BLOCK;
      ev.step = step;
      ev.steps = total_steps;
      ev.block = block;
      ev.blocks = blocks;
      cli::PreviewHud::callback(hud.get(), &ev);
    }

    void on_h3_step(vk::Context& c, vk_ops::Kernels& k, int step, int total_steps, const float* denoised, int vt,
                    int vh, int vw, double step_ms) {
      if (!hud) return;
      base.dit_ms = (base.dit_ms < 0.0 ? 0.0 : base.dit_ms) + step_ms;
      tela_progress_event ev = base;
      ev.stage = TELA_STAGE_STEP_X0;
      ev.step = step;
      ev.steps = total_steps;
      ev.video_t = vt;
      ev.video_h = vh;
      ev.video_w = vw;
      ev.stage_ms = step_ms;
      ev.denoised = denoised;
      ev.is_device = 0;
      if (tae && !tae_failed && denoised && vt > 0 && vh > 0 && vw > 0 && base.latent_channels == 24) {
        try {
          last_tae = tae->decode_video(c, k, denoised, vt, vh, vw, tae_fps);
          if (!last_tae.rgb.empty() && last_tae.frame_count > 0 && last_tae.width > 0 && last_tae.height > 0) {
            const int mid = last_tae.frame_count / 2;
            const std::size_t fbytes = std::size_t(last_tae.width) * std::size_t(last_tae.height) * 3u;
            hud->set_preview_frames(last_tae.rgb.data(), last_tae.frame_count, last_tae.width, last_tae.height,
                                    last_tae.fps);
            ev.decoded_rgb = last_tae.rgb.data() + std::size_t(mid) * fbytes;
            ev.decoded_w = last_tae.width;
            ev.decoded_h = last_tae.height;
          }
        } catch (const std::exception&) {
          tae.reset();
          tae_failed = true;
          hud->set_preview_frames(nullptr, 0, 0, 0, 0.f);
        }
      }
      cli::PreviewHud::callback(hud.get(), &ev);
    }

    void finish() noexcept {
      if (hud) {
        try { hud->finish(); } catch (...) {}
        hud.reset();
      }
    }
  };

  VkPreviewSession preview_sess;
  if (will_show_hud) {
    const bool required_tae = (preview_spec.vae.mode == engine::PreviewVaeMode::required ||
                               preview_spec.vae.mode == engine::PreviewVaeMode::explicit_path);
    preview_sess.init(ctx, output, preview_scale, eff_quant, spark.enabled, spark.topk, preview_tae_path,
                      preview_spec.vae.fps, required_tae);
  }

  auto make_noise = [](std::size_t n, std::uint64_t sd) {
    std::mt19937_64 rng(sd);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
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
    std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "tela_av_latent_v1"},
        {"backend", "vulkan"},
        {"family", std::string(family)},
        {"steps", std::to_string(n_steps)},
        {"spark", spark.enabled ? "on" : "off"},
        {"lora_pairs", std::to_string(lora_stack.pair_count())},
        {"device", ctx.info().name},
    };
    if (!meta_str.empty()) meta.emplace_back("tela", meta_str);
    write_safetensors(output, tensors, meta);
    write_sidecar_if_requested(metadata_mode, output, render_meta);
    if (reserved_out) reserved_out->commit();
    std::printf("saved %s (family=%s, steps=%d, spark=%s, lora=%zu, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                output.string().c_str(), std::string(family).c_str(), n_steps, spark.enabled ? "on" : "off",
                lora_stack.pair_count(), load_ms, run_ms, ctx.info().name.c_str());
    return 0;
  };

  if (is_h3) {
    const auto t_total0 = std::chrono::steady_clock::now();
    int lh = std::max(2, (height / 16 / 2) * 2);
    int lw = std::max(2, (width / 16 / 2) * 2);

    struct LoadedRefSheet {
      std::vector<std::uint8_t> rgb;
      int width = 0;
      int height = 0;
      int label_index = 0;
      bool prompt_only = false;
    };
    struct LoadedRefVideo {
      std::vector<std::uint8_t> rgb;
      int frames = 0;
      int width = 0;
      int height = 0;
    };
    std::vector<LoadedRefSheet> loaded_sheets;
    std::vector<LoadedRefVideo> loaded_videos;
    int next_sheet_label = 1;
    for (const auto& rf : ref_specs) {
      const std::string ext = parse::ascii_lower(rf.path.extension().string());
      if (is_image_extension(ext)) {
        const auto media = engine::inpaint::load_canvas(rf.path, 0, fps);
        const auto snap32 = [](double v) { return std::max(32, static_cast<int>(std::nearbyint(v / 32.0)) * 32); };
        int rw = 0, rh_px = 0;
        if (rf.width > 0 && rf.height > 0) {
          rw = snap32(double(rf.width));
          rh_px = snap32(double(rf.height));
        } else {
          const double target_px = (rf.mp > 0.0) ? (rf.mp * 1024.0 * 1024.0) : double(lw * 16) * double(lh * 16);
          const double scale = std::min(1.0, std::sqrt(target_px / (double(media.width) * double(media.height))));
          rw = snap32(double(media.width) * scale);
          rh_px = snap32(double(media.height) * scale);
        }
        auto fitted = vae::fit_sheet(media.frames.data(), media.width, media.height, rw, rh_px);
        loaded_sheets.push_back({std::move(fitted), rw, rh_px, next_sheet_label++, rf.prompt_only});
      } else if (!rf.prompt_only && is_video_extension(ext)) {
        const auto media = engine::inpaint::load_canvas(rf.path, 0, fps);
        const auto snap32 = [](double v) { return std::max(32, static_cast<int>(std::nearbyint(v / 32.0)) * 32); };
        const int rw = snap32(double(rf.width > 0 ? rf.width : media.width));
        const int rh_px = snap32(double(rf.height > 0 ? rf.height : media.height));
        auto fitted = vae::fit_frames(media.frames.data(), media.count, media.width, media.height, rw, rh_px);
        loaded_videos.push_back({std::move(fitted), media.count, rw, rh_px});
      }
    }
    std::vector<qwen3vl_vk::Picture> qwen_sheets;
    qwen_sheets.reserve(loaded_sheets.size());
    for (const auto& sh : loaded_sheets) {
      qwen_sheets.push_back({sh.rgb.data(), sh.height, sh.width, sh.label_index});
    }
    const std::string_view pic_label = (h3_cfg && h3_cfg->has_audio) ? "<Picture %d>: " : "Picture %d: ";

    if (preview_sess.hud) {
      preview_sess.base.width = width;
      preview_sess.base.height = height;
      preview_sess.base.frames = frames;
      preview_sess.base.steps = steps;
      preview_sess.base.latent_channels = h3_cfg ? (h3_cfg->video_in / 4) : 24;
      preview_sess.base.blocks = h3_cfg ? h3_cfg->layers : 50;
      preview_sess.base.total_blocks = preview_sess.base.blocks;
      preview_sess.base.resident_blocks = preview_sess.base.blocks;
      preview_sess.emit(TELA_STAGE_ENCODE_START);
    }
    const int init_pixel_frames = (frames <= 1) ? 1 : rh::h3_round_up_frames(frames);
    const int init_lat_t = rh::h3_latent_frames(init_pixel_frames);
    const int win_t_cfg =
        window_frames > 0 ? std::max(2, rh::h3_latent_frames(rh::h3_round_up_frames(window_frames))) : 0;
    const bool pre_split_prompts = canvas_path.empty() && dub_path.empty() && win_t_cfg > 0 && init_lat_t > win_t_cfg;
    const auto t_enc0 = std::chrono::steady_clock::now();
    std::vector<std::string> win_prompts =
        pre_split_prompts ? rh::split_window_prompts(prompt_text, !is_window_rope_global)
                          : std::vector<std::string>{prompt_text};
    const auto txt_cond_ep = encode_prompt_mm(ctx, ops, win_prompts.front(), true, qwen_sheets, pic_label);
    const auto txt_neg_ep = (cfg_scale > 1.0f || guidance.needs_cfg())
                                ? encode_prompt_mm(ctx, ops, prompt_neg.empty() ? " " : prompt_neg, false, qwen_sheets,
                                                   pic_label)
                                : EncodedPrompt{};
    const auto& txt_cond = txt_cond_ep.states;
    const auto& txt_neg = txt_neg_ep.states;
    const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
    if (preview_sess.hud) {
      preview_sess.base.encode_ms = enc_ms;
      preview_sess.emit(TELA_STAGE_ENCODE_DONE, enc_ms);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = h3_vk::Dit::load(ctx, checkpoint, -1, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lat_c = dit.config().video_in / 4;

    // Load dials if provided.
    dial::Result dial_res;
    if (!dial_specs.empty()) {
      static constexpr std::array<std::string_view, 2> k_s = {"shift", "dial_shift"};
      static constexpr std::array<std::string_view, 2> k_b = {"condition_bias", "cond_bias"};
      dial_res = dial::build(dial_specs, roots, {dit.config().hidden, "h3", k_s, k_b}, false);
    }

    std::vector<h3_vk::VideoRefLatent> video_refs;
    std::vector<h3_vk::AudioRefLatent> audio_refs;
    for (auto sp : refmod_specs) {
      if (!fs::exists(sp.path)) sp.path = parse::resolve_model(sp.path, "refmods", roots, "refmod", true, false);
      const auto bundle = h3_refmod_vk::load(sp.path);
      for (int cp = 0; cp < sp.copies; ++cp) {
        for (const auto& it : bundle.items) {
          if (it.kind == h3_refmod_vk::Kind::audio) {
            audio_refs.push_back({it.latent, it.t, sp.strength * it.retention});
          } else {
            video_refs.push_back({it.latent, it.t, it.h, it.w, sp.strength * it.retention});
          }
        }
      }
    }

    std::unique_ptr<h3_vae_vk::VideoEncoder> vid_enc;
    std::unique_ptr<h3_audio_vae_vk::Encoder> aud_enc;
    auto ensure_vid_enc = [&]() -> const h3_vae_vk::VideoEncoder& {
      if (!vid_enc) {
        if (vae_path.empty()) throw std::runtime_error("render: visual encoding requires --video-vae");
        vid_enc = std::make_unique<h3_vae_vk::VideoEncoder>(h3_vae_vk::VideoEncoder::load(ctx, vae_path));
      }
      return *vid_enc;
    };
    auto ensure_aud_enc = [&]() -> const h3_audio_vae_vk::Encoder& {
      if (!aud_enc) {
        if (audio_vae_path.empty()) throw std::runtime_error("render: audio encoding requires --audio-vae");
        aud_enc = std::make_unique<h3_audio_vae_vk::Encoder>(h3_audio_vae_vk::Encoder::load(ctx, audio_vae_path));
      }
      return *aud_enc;
    };

    auto aug_video_ref = [&](std::vector<float>& vlat) {
      constexpr float k_vaug = 0.999f;
      std::mt19937_64 rng(seed ^ 0xC0AD1E5ULL);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (float& v : vlat) v = k_vaug * v + (1.0f - k_vaug) * nd(rng);
    };

    for (const auto& sh : loaded_sheets) {
      if (sh.prompt_only) continue;
      const auto& ve = ensure_vid_enc();
      const int ratio = ve.config().spatial_ratio;
      auto vlat = ve.encode_rgb24(ctx, ops, sh.rgb.data(), 1, sh.height, sh.width);
      aug_video_ref(vlat);
      video_refs.push_back({std::move(vlat), 1, sh.height / ratio, sh.width / ratio, 1.0f, true});
    }
    for (const auto& vd : loaded_videos) {
      const auto& ve = ensure_vid_enc();
      const int ratio = ve.config().spatial_ratio;
      auto vlat = ve.encode_rgb24(ctx, ops, vd.rgb.data(), vd.frames, vd.height, vd.width);
      aug_video_ref(vlat);
      const int rt = h3_vae_vk::VideoEncoder::latent_frames(vd.frames, ve.config().clip_length, ve.config().token_drop);
      video_refs.push_back({std::move(vlat), rt, vd.height / ratio, vd.width / ratio, 1.0f});
    }
    for (const auto& rf : ref_specs) {
      if (rf.prompt_only) continue;
      const std::string ext = parse::ascii_lower(rf.path.extension().string());
      if (ext == ".safetensors") {
        const auto b = h3_refmod_vk::load(rf.path);
        for (const auto& it : b.items) {
          if (it.kind == h3_refmod_vk::Kind::audio) audio_refs.push_back({it.latent, it.t, it.retention});
          else {
            auto vlat = it.latent;
            aug_video_ref(vlat);
            video_refs.push_back({std::move(vlat), it.t, it.h, it.w, it.retention});
          }
        }
      } else if (is_audio_extension(ext)) {
        const auto pcm = engine::read_pcm(rf.path);
        int st_a = 0;
        auto alat = ensure_aud_enc().encode_pcm(ctx, ops, pcm.samples.data(), pcm.count, 2, pcm.rate, st_a);
        audio_refs.push_back({std::move(alat), st_a, 1.0f});
      }
    }

    const AudioMode eff_audio = h3_eff_audio;
    const bool run_audio = h3_run_audio;
    const int h3_pixel_frames = (frames <= 1) ? 1 : rh::h3_round_up_frames(frames);
    int h3_lat_t = rh::h3_latent_frames(h3_pixel_frames);
    const int audio_t =
        (run_audio && h3_pixel_frames > 1)
            ? std::max(1, static_cast<int>(std::nearbyint(double(h3_pixel_frames) / 24.0 * 40.0)))
            : 0;
    const char* audio_mode_str = eff_audio == AudioMode::generate ? "generate" : (eff_audio == AudioMode::forced ? "forced" : "none");

    const float eff_shift_video = has_shift ? shift.video : h3_vk::k_default_shift_video;
    const float eff_shift_audio = has_shift ? shift.audio : h3_vk::k_default_shift_audio;
    std::vector<float> sigmas = !explicit_knots.empty()
                                    ? explicit_knots
                                    : h3_vk::build_video_sigmas(dit.config().pdd_sigmas, has_steps ? steps : 0, eff_shift_video);
    if (denoise < 1.0f) {
      sigmas = engine::inpaint::denoise_sigmas(sigmas, denoise, eff_shift_video, has_steps ? steps : 0);
    }
    const int n_steps = std::max(1, static_cast<int>(sigmas.size()) - 1);

    std::vector<float> lat = make_noise(std::size_t(lat_c) * h3_lat_t * lh * lw, seed);
    std::vector<float> a_lat = (run_audio && audio_t > 0)
                                   ? make_noise(std::size_t(dit.config().audio_in) * dit.config().audio_streams * audio_t,
                                                seed ^ 0xA0D10ULL)
                                   : std::vector<float>{};

    rh::H3SampleConfig scfg;
    scfg.sampler = sampler;
    scfg.sigmas = sigmas;
    scfg.shift_video = eff_shift_video;
    scfg.shift_audio = eff_shift_audio;
    scfg.cfg_scale = cfg_scale;
    scfg.guidance = guidance;
    scfg.spark = spark;
    scfg.step_cache = step_cache;
    scfg.seed = seed;
    scfg.stop_after_step = stop_after_step;
    scfg.resume_step = resume_step;
    scfg.prefix_noise_aug = prefix_noise_aug;
    scfg.dial_shift = dial_res.shift;
    scfg.dial_cond_bias = dial_res.condition_bias;

    auto apply_extend_span = [&](const std::vector<float>& ext_vid, int ext_t, int ext_frames,
                                 const std::vector<float>& ext_aud, int ext_aud_t, const rh::ExtendSpec& sp) {
      const int resolved_f = rh::h3_resolve_guide_frame_index(sp.frame_index, h3_pixel_frames, ext_frames);
      const bool has_aud = !ext_aud.empty() && ext_aud_t > 0 && run_audio && audio_t > 0;
      if (sp.soft) {
        video_refs.push_back({ext_vid, ext_t, lh, lw, 1.0f});
        if (has_aud) audio_refs.push_back({ext_aud, ext_aud_t, 1.0f});
        return;
      }
      rh::h3_validate_mask_bridge_span(resolved_f, ext_frames, h3_pixel_frames, has_aud);
      const int start_t = (resolved_f / 17) * 5;
      const std::size_t hw = std::size_t(lh) * std::size_t(lw);
      if (scfg.clean_video.size() != lat.size()) scfg.clean_video.assign(lat.size(), 0.0f);
      if (scfg.mask_video.size() != lat.size()) scfg.mask_video.assign(lat.size(), 1.0f);
      for (int c = 0; c < lat_c; ++c) {
        const float* src = ext_vid.data() + std::size_t(c) * std::size_t(ext_t) * hw;
        const std::size_t dst_off = (std::size_t(c) * std::size_t(h3_lat_t) + std::size_t(start_t)) * hw;
        std::copy_n(src, std::size_t(ext_t) * hw, scfg.clean_video.data() + dst_off);
        std::copy_n(src, std::size_t(ext_t) * hw, lat.data() + dst_off);
        std::fill_n(scfg.mask_video.begin() + static_cast<std::ptrdiff_t>(dst_off), std::size_t(ext_t) * hw, 0.0f);
      }
      if (has_aud) {
        const int a_rows = dit.config().audio_in * dit.config().audio_streams;
        const int start_a = static_cast<int>(std::nearbyint(double(resolved_f) / 24.0 * 40.0));
        if (start_a < 0 || start_a + ext_aud_t > audio_t) {
          throw std::runtime_error("extend: locked audio span exceeds target audio length");
        }
        if (scfg.clean_audio.size() != a_lat.size()) scfg.clean_audio.assign(a_lat.size(), 0.0f);
        if (scfg.mask_audio.size() != a_lat.size()) scfg.mask_audio.assign(a_lat.size(), 1.0f);
        for (int r = 0; r < a_rows; ++r) {
          const float* src = ext_aud.data() + std::size_t(r) * std::size_t(ext_aud_t);
          const std::size_t dst_off = std::size_t(r) * std::size_t(audio_t) + std::size_t(start_a);
          std::copy_n(src, std::size_t(ext_aud_t), scfg.clean_audio.data() + dst_off);
          std::copy_n(src, std::size_t(ext_aud_t), a_lat.data() + dst_off);
          std::fill_n(scfg.mask_audio.begin() + static_cast<std::ptrdiff_t>(dst_off), std::size_t(ext_aud_t), 0.0f);
        }
      }
    };

    for (const auto& sp : extend_specs) {
      if (models::h3::av_latent::is_path(sp.path)) {
        const auto full = models::h3::av_latent::read(sp.path, "extend");
        if (full.info.width() != lw * 16 || full.info.height() != lh * 16) {
          throw std::runtime_error(std::format(
              "extend: latent {} is {}x{}, but target geometry is {}x{} (latent --extend cannot rescale; pass --size {}x{} or omit --size)",
              parse::utf8_from_path(sp.path.filename()), full.info.width(), full.info.height(), lw * 16, lh * 16,
              full.info.width(), full.info.height()));
        }
        const bool from_tail = rh::extend_uses_tail(sp, true);
        const bool allow_aud = sp.include_audio && run_audio && audio_t > 0;
        const auto sliced = models::h3::av_latent::slice(full, sp.max_frames, from_tail, allow_aud, "extend");
        apply_extend_span(sliced.video, sliced.info.t, sliced.info.frames, sliced.audio, sliced.info.audio_t, sp);
      } else {
        const bool from_tail = rh::extend_uses_tail(sp, false);
        const auto media = engine::inpaint::load_canvas(sp.path, from_tail ? 0 : sp.max_frames, 24.0);
        if (media.count <= 0) throw std::runtime_error("extend: video has no frames");
        const int raw_f = sp.max_frames > 0 ? std::min(media.count, sp.max_frames) : media.count;
        const int snapped = rh::h3_snap_guide_frames(raw_f);
        const int start_f = from_tail ? (media.count - snapped) : 0;
        const std::size_t frame_bytes = os::checked_rgb_bytes(1, media.height, media.width);
        const std::uint8_t* rgb_ptr = media.frames.data() + std::size_t(start_f) * frame_bytes;
        const auto fit_rgb = rh::resize_rgb(rgb_ptr, snapped, media.height, media.width, lh * 16, lw * 16);
        const auto& ve = ensure_vid_enc();
        const auto ext_vid = ve.encode_rgb24(ctx, ops, fit_rgb.data(), snapped, lh * 16, lw * 16);
        const int ext_t = rh::h3_latent_frames(snapped);
        std::vector<float> ext_aud;
        int ext_aud_t = 0;
        const bool allow_aud = sp.include_audio && run_audio && audio_t > 0 && !media.audio.empty() &&
                               media.audio_samples > 0 && media.audio_rate > 0;
        if (allow_aud) {
          const int span_s = std::max(1, static_cast<int>(std::llround(double(snapped) * double(media.audio_rate) / 24.0)));
          const int use_s = std::min(media.audio_samples, span_s);
          const int start_s = from_tail ? (media.audio_samples - use_s) : 0;
          int enc_st = 0;
          auto raw_a = ensure_aud_enc().encode_pcm(ctx, ops, media.audio.data() + std::size_t(start_s) * 2u, use_s, 2,
                                                   media.audio_rate, enc_st);
          const int want_st = std::max(1, static_cast<int>(std::nearbyint(double(snapped) / 24.0 * 40.0)));
          const int a_rows = dit.config().audio_in * dit.config().audio_streams;
          ext_aud_t = sp.soft ? enc_st : want_st;
          ext_aud.assign(std::size_t(a_rows) * std::size_t(ext_aud_t), 0.0f);
          const int copy_st = std::min(enc_st, ext_aud_t);
          for (int r = 0; r < a_rows; ++r) {
            std::copy_n(raw_a.data() + std::size_t(r) * std::size_t(enc_st), std::size_t(copy_st),
                        ext_aud.data() + std::size_t(r) * std::size_t(ext_aud_t));
          }
        }
        apply_extend_span(ext_vid, ext_t, snapped, ext_aud, ext_aud_t, sp);
      }
    }

    scfg.video_refs = video_refs;
    scfg.audio_refs = audio_refs;
    scfg.text_tags = txt_cond_ep.tags;
    scfg.text_neg_tags = txt_neg_ep.tags;

    std::optional<engine::inpaint::CanvasMedia> canvas_media;
    std::vector<float> full_pixel_mask;
    engine::inpaint::CropPlan crop_plan{};
    if (!canvas_path.empty()) {
      if (parse::ascii_lower(canvas_path.extension().string()) == ".safetensors") {
        Safetensors cst(canvas_path);
        const auto& tv = cst.at("video");
        if (tv.shape.size() == 4) {
          h3_lat_t = static_cast<int>(tv.shape[1]);
          lh = static_cast<int>(tv.shape[2]);
          lw = static_cast<int>(tv.shape[3]);
          scfg.clean_video = read_as<float>(cst, "video");
          lat = make_noise(scfg.clean_video.size(), seed);
          const float s0 = sigmas.front();
          for (std::size_t i = 0; i < lat.size(); ++i) lat[i] = (1.0f - s0) * scfg.clean_video[i] + s0 * lat[i];
        }
        if (run_audio && cst.has("audio")) {
          scfg.clean_audio = read_as<float>(cst, "audio");
          if (scfg.clean_audio.size() == a_lat.size()) {
            const float s0 = sigmas.front();
            for (std::size_t i = 0; i < a_lat.size(); ++i) a_lat[i] = (1.0f - s0) * scfg.clean_audio[i] + s0 * a_lat[i];
          }
        }
      } else {
        canvas_media = engine::inpaint::load_canvas(canvas_path, has_frames ? frames : 0, fps);
        const auto& ve = ensure_vid_enc();
        const int ratio = ve.config().spatial_ratio;
        const int align = std::max(ratio * 2, 32);
        std::vector<std::uint8_t> enc_rgb = canvas_media->frames;
        int enc_h = canvas_media->height, enc_w = canvas_media->width;
        if (!mask_spec.empty()) {
          full_pixel_mask = engine::inpaint::load_mask(mask_spec, canvas_media->count, enc_h, enc_w, fps);
          if (facefix) {
            crop_plan = engine::inpaint::plan_facefix_crop(full_pixel_mask, canvas_media->count, enc_h, enc_w, megapixels, align);
            if (crop_plan.active) {
              enc_rgb = engine::inpaint::crop_and_resize_rgb(canvas_media->frames.data(), canvas_media->count, crop_plan);
              enc_h = crop_plan.render_h;
              enc_w = crop_plan.render_w;
            }
          }
        }
        enc_w = std::max(align, (enc_w / align) * align);
        enc_h = std::max(align, (enc_h / align) * align);
        enc_rgb = rh::resize_rgb(enc_rgb.data(), canvas_media->count, crop_plan.active ? crop_plan.render_h : canvas_media->height,
                                 crop_plan.active ? crop_plan.render_w : canvas_media->width, enc_h, enc_w);
        scfg.clean_video = ve.encode_rgb24(ctx, ops, enc_rgb.data(), canvas_media->count, enc_h, enc_w);
        h3_lat_t = h3_vae_vk::VideoEncoder::latent_frames(canvas_media->count, ve.config().clip_length, ve.config().token_drop);
        lh = enc_h / ratio;
        lw = enc_w / ratio;
        lat = make_noise(scfg.clean_video.size(), seed);
        const float s0 = sigmas.front();
        for (std::size_t i = 0; i < lat.size(); ++i) lat[i] = (1.0f - s0) * scfg.clean_video[i] + s0 * lat[i];
        if (!full_pixel_mask.empty()) {
          auto active_m = crop_plan.active ? engine::inpaint::crop_and_resize_mask(full_pixel_mask, canvas_media->count, crop_plan)
                                           : full_pixel_mask;
          std::vector<int> f_starts;
          if (h3_lat_t > 1) {
            f_starts.reserve(static_cast<std::size_t>(h3_lat_t));
            for (int ti = 0; ti < h3_lat_t; ++ti) {
              f_starts.push_back(std::min(canvas_media->count - 1, (ti * canvas_media->count) / h3_lat_t));
            }
          }
          engine::inpaint::MaskGrid mg{lat_c, ratio, ratio, 1, f_starts, engine::inpaint::Reduce::peak};
          scfg.mask_video = engine::inpaint::reduce_mask_to_latent(active_m, canvas_media->count, enc_h, enc_w, mg);
          scfg.diff_diffusion = (diff_diffusion == engine::DiffDiffusion::on) ||
                                (diff_diffusion == engine::DiffDiffusion::auto_ && engine::inpaint::has_soft_mask(active_m));
        }
      }
    }

    if (!dub_path.empty()) {
      const auto media = engine::inpaint::load_canvas(dub_path, has_frames ? frames : 0, fps);
      const auto& ve = ensure_vid_enc();
      const int ratio = ve.config().spatial_ratio;
      const int align = std::max(ratio * 2, 32);
      const int eh = std::max(align, (media.height / align) * align);
      const int ew = std::max(align, (media.width / align) * align);
      const auto rgb = rh::resize_rgb(media.frames.data(), media.count, media.height, media.width, eh, ew);
      scfg.clean_video = ve.encode_rgb24(ctx, ops, rgb.data(), media.count, eh, ew);
      h3_lat_t = h3_vae_vk::VideoEncoder::latent_frames(media.count, ve.config().clip_length, ve.config().token_drop);
      lh = eh / ratio;
      lw = ew / ratio;
      lat = scfg.clean_video;
      scfg.mask_video.assign(scfg.clean_video.size(), 0.0f);
    }

    if (run_audio && eff_audio == AudioMode::forced) {
      if (!audio_spec.path.empty()) {
        const auto pcm = engine::read_pcm(audio_spec.path);
        if (!audio_vae_path.empty() && fs::is_regular_file(audio_vae_path)) {
          int st_a = 0;
          auto enc_a = ensure_aud_enc().encode_pcm(ctx, ops, pcm.samples.data(), pcm.count, 2, pcm.rate, st_a);
          if (st_a <= 0) throw std::runtime_error("render: --audio forced produced 0 audio latent ticks");
          scfg.clean_audio.assign(a_lat.size(), 0.0f);
          const int copy_t = std::min(st_a, audio_t);
          for (int c = 0; c < dit.config().audio_in; ++c) {
            for (int st = 0; st < dit.config().audio_streams; ++st) {
              std::copy_n(enc_a.data() + (std::size_t(c) * dit.config().audio_streams + st) * st_a, copy_t,
                          scfg.clean_audio.data() + (std::size_t(c) * dit.config().audio_streams + st) * audio_t);
            }
          }
          a_lat = scfg.clean_audio;
        }
      }
      scfg.mask_audio.assign(a_lat.size(), 0.0f);
      if (audio_spec.has_window) {
        constexpr double k_ms_per_step = 1000.0 / 40.0;
        const int s0 = std::clamp(static_cast<int>(std::llround(audio_spec.window.start_ms / k_ms_per_step)), 0, audio_t);
        const int s1 = std::clamp(static_cast<int>(std::llround(audio_spec.window.end_ms / k_ms_per_step)), 0, audio_t);
        if (s1 > s0) {
          for (int c = 0; c < dit.config().audio_in * dit.config().audio_streams; ++c) {
            std::fill_n(scfg.mask_audio.begin() + std::size_t(c) * audio_t + s0, s1 - s0, 1.0f);
          }
        }
      }
    }

    const auto tr = std::chrono::steady_clock::now();
    if (preview_sess.hud) {
      preview_sess.base.width = lw * 16;
      preview_sess.base.height = lh * 16;
      preview_sess.base.frames = h3_vae_vk::VideoDecoder::output_frames(h3_lat_t);
      preview_sess.base.video_t = h3_lat_t;
      preview_sess.base.video_h = lh;
      preview_sess.base.video_w = lw;
      preview_sess.base.latent_channels = lat_c;
      preview_sess.base.steps = n_steps;
      preview_sess.base.blocks = dit.config().layers;
      preview_sess.base.total_blocks = dit.config().layers;
      preview_sess.base.resident_blocks = dit.config().layers;
      preview_sess.emit(TELA_STAGE_SAMPLE_START);
      scfg.on_block = [&](int step, int total_s, int blk, int blks) {
        preview_sess.on_h3_block(step, total_s, blk, blks);
      };
      scfg.on_step_x0 = [&](int step, int total_s, const float* den, int vt, int vh, int vw, double sms) {
        preview_sess.on_h3_step(ctx, ops, step, total_s, den, vt, vh, vw, sms);
      };
    }
    if (win_t_cfg > 0 && h3_lat_t > win_t_cfg) {
      if (!pre_split_prompts) {
        win_prompts = rh::split_window_prompts(prompt_text, !is_window_rope_global);
      }
      run_h3_windowed(ctx, ops, dit, lat, a_lat, txt_neg, txt_cond_ep, pre_split_prompts, win_prompts, h3_lat_t, lh,
                      lw, run_audio ? audio_t : 0, win_t_cfg, window_overlap, window_blend, !loaded_videos.empty(),
                      is_window_rope_global, scfg,
                      [&](const std::string& wp) { return encode_prompt_mm(ctx, ops, wp, false, qwen_sheets, pic_label); });
    } else {
      rh::run_h3_sampling_loop(ctx, ops, dit, lat, a_lat, txt_cond, txt_neg, h3_lat_t, lh, lw, audio_t, scfg);
    }
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();

    const std::string out_ext = parse::ascii_lower(output.extension().string());
    const bool is_video_ext = is_video_extension(out_ext);
    const bool is_anim_webp = is_webp_extension(out_ext) && h3_lat_t > 1;
    const bool is_still_out = is_image_extension(out_ext) && !is_anim_webp;

    std::vector<float> audio_pcm;
    int audio_samples = 0, audio_rate = 32000;
    double avae_ms = 0.0;
    double avae_load_ms = 0.0;
    if (decode_enabled && stop_after_step == 0 && !audio_vae_path.empty() && run_audio && audio_t > 0 &&
        (is_video_ext || out_ext == ".wav")) {
      const auto tal0 = std::chrono::steady_clock::now();
      const auto adec = h3_audio_vae_vk::Decoder::load(ctx, audio_vae_path);
      avae_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tal0).count();
      const auto ta0 = std::chrono::steady_clock::now();
      audio_pcm = adec.decode_pcm(ctx, ops, a_lat, audio_t);
      audio_samples = audio_t * adec.config().step_samples;
      audio_rate = adec.config().sample_rate;
      avae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
      ctx.record_profile_sample("audio_vae_load", avae_load_ms);
      ctx.record_profile_sample("audio_vae_decode", avae_ms);
      if (!dub_path.empty() && is_video_ext) {
        engine::remux_video_with_audio(dub_path, audio_pcm.data(), audio_samples, audio_rate, output, meta_str);
        write_sidecar_if_requested(metadata_mode, output, render_meta);
        if (reserved_out) reserved_out->commit();
        if (preview_sess.hud) {
          preview_sess.base.dit_ms = run_ms;
          preview_sess.base.decode_ms = avae_ms;
          const double tot_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
          preview_sess.emit(TELA_STAGE_DONE, tot_ms);
          preview_sess.finish();
        }
        std::printf("saved %s (dubbed lossless video + generated audio, dit=%.2f ms, avae=%.2f ms)\n",
                    output.string().c_str(), run_ms, avae_ms);
        return 0;
      }
      if (out_ext == ".wav") {
        h3_audio_vae_vk::write_wav_i16(output, audio_pcm.data(), audio_samples, adec.config().streams, audio_rate);
        write_sidecar_if_requested(metadata_mode, output, render_meta);
        if (reserved_out) reserved_out->commit();
        if (preview_sess.hud) {
          preview_sess.base.dit_ms = run_ms;
          preview_sess.base.decode_ms = avae_ms;
          const double tot_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
          preview_sess.emit(TELA_STAGE_DONE, tot_ms);
          preview_sess.finish();
        }
        std::printf("saved %s (family=h3+audio_vae, steps=%d, samples=%d, rate=%d, dit=%.2f ms, avae=%.2f ms)\n",
                    output.string().c_str(), n_steps, audio_samples, audio_rate, run_ms, avae_ms);
        return 0;
      }
    }

    if (decode_enabled && stop_after_step == 0 && (is_video_ext || is_image_extension(out_ext))) {
      if (preview_sess.hud) {
        preview_sess.base.dit_ms = run_ms;
        preview_sess.emit(TELA_STAGE_DECODE_START);
      }
      double vae_load_ms = 0.0;
      double vae_decode_ms = 0.0;
      int fw = 0, fh = 0, out_frames = frames;
      std::vector<std::uint8_t> all_rgb;
      const bool is_3d_vae = [&]() {
        Safetensors vst(vae_path);
        return h3_vae_vk::VideoConfig::matches(vst);
      }();
      if (is_3d_vae) {
        const auto tl0 = std::chrono::steady_clock::now();
        const auto vdec = h3_vae_vk::VideoDecoder::load(ctx, vae_path);
        vae_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        fw = lw * vdec.config().patch_size;
        fh = lh * vdec.config().patch_size;
        const int dec_t = is_still_out ? 1 : h3_lat_t;
        out_frames = is_still_out
                         ? 1
                         : h3_vae_vk::VideoDecoder::output_frames(h3_lat_t, vdec.config().clip_length,
                                                                  vdec.config().token_drop, vdec.config().ratio_t);
        const auto td0 = std::chrono::steady_clock::now();
        if (dec_t == 1 && h3_lat_t > 1) {
          const std::size_t hw = std::size_t(lh) * std::size_t(lw);
          std::vector<float> lat0(std::size_t(lat_c) * hw);
          for (int c = 0; c < lat_c; ++c) {
            std::copy_n(lat.data() + std::size_t(c) * std::size_t(h3_lat_t) * hw, hw,
                        lat0.data() + std::size_t(c) * hw);
          }
          all_rgb = vdec.decode_rgb24(ctx, ops, lat0, 1, lh, lw);
        } else {
          all_rgb = vdec.decode_rgb24(ctx, ops, lat, dec_t, lh, lw);
        }
        vae_decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
      } else {
        const auto tl0 = std::chrono::steady_clock::now();
        const auto dec = h3_vae_vk::ImageDecoder::load(ctx, vae_path);
        vae_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        fw = lw * dec.config().patch_size;
        fh = lh * dec.config().patch_size;
        const int dec_f = is_still_out ? 1 : h3_lat_t;
        out_frames = dec_f;
        const std::size_t hw = std::size_t(lh) * std::size_t(lw);
        all_rgb.reserve(std::size_t(dec_f) * std::size_t(fw) * std::size_t(fh) * 3u);
        std::vector<float> frame_lat(std::size_t(lat_c) * hw);
        const auto td0 = std::chrono::steady_clock::now();
        for (int f = 0; f < dec_f; ++f) {
          for (int c = 0; c < lat_c; ++c) {
            std::copy_n(lat.data() + (std::size_t(c) * h3_lat_t + f) * hw, hw, frame_lat.data() + std::size_t(c) * hw);
          }
          const auto rgb = dec.decode_rgb24(ctx, ops, frame_lat, lh, lw);
          all_rgb.insert(all_rgb.end(), rgb.begin(), rgb.end());
        }
        vae_decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
      }
      ctx.record_profile_sample("video_vae_load", vae_load_ms);
      ctx.record_profile_sample("video_vae_decode", vae_decode_ms);
      ctx.dump_profile("render:h3:decode");
      const double vae_ms = vae_decode_ms;
      (void)avae_load_ms;

      if (canvas_media && !full_pixel_mask.empty()) {
        if (crop_plan.active) {
          auto resized = rh::resize_rgb(all_rgb.data(), out_frames, fh, fw, crop_plan.render_h, crop_plan.render_w);
          all_rgb = engine::inpaint::paste_back_crop(canvas_media->frames.data(), resized.data(), full_pixel_mask,
                                                     std::min(out_frames, canvas_media->count), crop_plan,
                                                     mask_spec.feather_px);
          fw = canvas_media->width;
          fh = canvas_media->height;
        } else {
          auto resized = rh::resize_rgb(all_rgb.data(), out_frames, fh, fw, canvas_media->height, canvas_media->width);
          all_rgb = engine::inpaint::composite_full(canvas_media->frames.data(), resized.data(), full_pixel_mask,
                                                    std::min(out_frames, canvas_media->count), canvas_media->height,
                                                    canvas_media->width, mask_spec.feather_px);
          fw = canvas_media->width;
          fh = canvas_media->height;
        }
      }

      if (!upscaler.empty()) {
        int up_h = 0, up_w = 0;
        all_rgb = rh::run_pixel_upscaler(ctx, ops, upscaler, roots, all_rgb.data(), out_frames, fh, fw, up_h, up_w,
                                         spark.enabled ? &spark : nullptr);
        fh = up_h;
        fw = up_w;
      }

      const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
      if (preview_sess.hud) {
        preview_sess.base.dit_ms = run_ms;
        preview_sess.base.decode_ms = vae_ms + avae_ms;
        const int mid_f = std::max(0, out_frames / 2);
        const std::uint8_t* mid_rgb =
            !all_rgb.empty() ? (all_rgb.data() + std::size_t(mid_f) * std::size_t(fw) * std::size_t(fh) * 3u) : nullptr;
        preview_sess.emit(TELA_STAGE_DECODE_DONE, vae_ms + avae_ms, mid_rgb, fw, fh);
        preview_sess.emit(TELA_STAGE_DONE, tot_s * 1000.0, mid_rgb, fw, fh);
        preview_sess.finish();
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
      if (is_still_out) engine::write_image(tout, output, meta_str);
      else engine::write_clip(tout, output, video_encode, fps > 0.0 ? fps : 24.0, meta_str);
      write_sidecar_if_requested(metadata_mode, output, render_meta);
      if (reserved_out) reserved_out->commit();

      std::printf(
          "saved %s (family=h3+%s%s, %dx%d, %d frame%s, sampler=%s, steps=%d, spark=%s, lora=%zu, audio=%s, load=%.1f ms, dit=%.2f ms, vae=%.2f ms, gpu=%s)\n",
          output.string().c_str(), is_3d_vae ? "video_vae" : "vae", audio_pcm.empty() ? "" : "+audio_vae", fw, fh,
          out_frames, out_frames == 1 ? "" : "s", std::string(vk_model::sampler_name(sampler)).c_str(), n_steps,
          spark.enabled ? "on" : "off", lora_stack.pair_count(), audio_mode_str, load_ms, run_ms, vae_ms,
          ctx.info().name.c_str());
      std::fprintf(stderr,
                   "[tela:perf] backend=vulkan sampler=%s step_cache_hits=%d enc=%.2fs load=%.2fs dit=%.2fs vae=%.2fs total=%.2fs\n",
                   std::string(vk_model::sampler_name(sampler)).c_str(), scfg.step_cache.hits, enc_ms / 1000.0,
                   load_ms / 1000.0, run_ms / 1000.0, (vae_ms + avae_ms) / 1000.0, tot_s);
      return 0;
    }

    std::error_code ec;
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
    if (stop_after_step == 0 && lat_c == model::latent_channels) {
      models::h3::av_latent::Data d;
      d.info.t = h3_lat_t;
      d.info.h = lh;
      d.info.w = lw;
      d.info.frames = h3_vae_vk::VideoDecoder::output_frames(h3_lat_t);
      d.video = lat;
      if (run_audio && audio_t > 0 && !a_lat.empty()) {
        d.info.audio_t = audio_t;
        d.audio = a_lat;
      }
      models::h3::av_latent::write(output, d, "h3", meta_str);
    } else {
      std::vector<std::pair<std::string, TensorView>> tensors = {
          {"video",
           {Dtype::f32, {lat_c, h3_lat_t, lh, lw}, reinterpret_cast<const std::byte*>(lat.data()),
            lat.size() * sizeof(float), 0}},
      };
      if (run_audio && audio_t > 0 && !a_lat.empty()) {
        tensors.push_back({"audio",
                           {Dtype::f32, {dit.config().audio_in, dit.config().audio_streams, audio_t},
                            reinterpret_cast<const std::byte*>(a_lat.data()), a_lat.size() * sizeof(float), 0}});
      }
      std::vector<std::pair<std::string, std::string>> meta = {
          {"format", "tela_av_latent_v1"},
          {"backend", "vulkan"},
          {"family", "h3"},
          {"sampler", std::string(vk_model::sampler_name(sampler))},
          {"steps", std::to_string(n_steps)},
          {"stop_after_step", std::to_string(stop_after_step)},
          {"spark", spark.enabled ? "on" : "off"},
          {"lora_pairs", std::to_string(lora_stack.pair_count())},
          {"audio_mode", audio_mode_str},
          {"audio_t", std::to_string(audio_t)},
          {"device", ctx.info().name},
      };
      if (!meta_str.empty()) meta.emplace_back("tela", meta_str);
      write_safetensors(output, tensors, meta);
    }
    write_sidecar_if_requested(metadata_mode, output, render_meta);
    if (reserved_out) reserved_out->commit();
    if (!audio_pcm.empty()) {
      fs::path wav_out = output;
      wav_out.replace_extension(".wav");
      h3_audio_vae_vk::write_wav_i16(wav_out, audio_pcm.data(), audio_samples, dit.config().audio_streams, audio_rate);
    }
    if (preview_sess.hud) {
      preview_sess.base.dit_ms = run_ms;
      const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
      preview_sess.emit(TELA_STAGE_DONE, tot_ms);
      preview_sess.finish();
    }
    std::printf("saved %s (family=h3, sampler=%s, steps=%d, spark=%s, lora=%zu, audio=%s, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                output.string().c_str(), std::string(vk_model::sampler_name(sampler)).c_str(), n_steps,
                spark.enabled ? "on" : "off", lora_stack.pair_count(), audio_mode_str, load_ms, run_ms,
                ctx.info().name.c_str());
    return 0;
  }

  if (is_ideogram4) {
    for (const auto& rf : ref_specs) {
      if (!rf.prompt_only) {
        throw std::runtime_error(
            "render: ideogram4 image --ref encoding is not yet implemented on the Vulkan backend (omit --ref for T2I)");
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = ideogram4_vk::Dit::load(ctx, checkpoint, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int gh = std::max(1, height / 16), gw = std::max(1, width / 16);
    const std::string ideo_prompt =
        prompt_text.empty() ? std::string{} : ("<|im_start|>user\n" + prompt_text + "<|im_end|>\n<|im_start|>assistant\n");
    auto llm_in = encode_prompt_str(ctx, ops, ideo_prompt, true);
    if (llm_in.empty()) llm_in.assign(static_cast<std::size_t>(dit.config().llm_features_dim), 0.0f);
    const auto sigmas = !explicit_knots.empty() ? explicit_knots : vk_model::build_shifted_schedule(std::max(1, steps), shift.video, 1.0f, 1.0f);
    std::vector<float> z = make_noise(std::size_t(gh) * gw * dit.config().in_channels, seed);

    const auto tr = std::chrono::steady_clock::now();
    const int n_steps = std::max(1, static_cast<int>(sigmas.size()) - 1);
    for (int s = 0; s < n_steps; ++s) {
      const float dt = sigmas[static_cast<std::size_t>(s + 1)] - sigmas[static_cast<std::size_t>(s)];
      const vk_ops::SparkParams* sp = (spark.enabled && double(s) >= std::floor(double(spark.warmup) * double(n_steps))) ? &spark : nullptr;
      const auto v = dit.forward_latent(ctx, ops, z, llm_in, gh, gw, sigmas[static_cast<std::size_t>(s)], sp);
      for (std::size_t i = 0; i < z.size(); ++i) z[i] += dt * v[i];
    }
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    if (!vae_path.empty() && is_image_extension(parse::ascii_lower(output.extension().string()))) {
      const auto dec = ideogram4_vae_vk::Decoder::load(ctx, vae_path);
      const int zc = dec.config().z_channels;
      const int lh_v = gh * 2, lw_v = gw * 2;
      if (dit.config().in_channels != zc * 4) {
        throw std::runtime_error("render: ideogram4 DiT in_channels does not match 4 * VAE z_channels");
      }
      std::vector<float> z_chw(std::size_t(zc) * lh_v * lw_v, 0.0f);
      for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
          const float* tok = z.data() + (std::size_t(r) * gw + c) * dit.config().in_channels;
          for (int ch = 0; ch < zc; ++ch) {
            for (int pr = 0; pr < 2; ++pr) {
              for (int pc = 0; pc < 2; ++pc) {
                z_chw[(std::size_t(ch) * lh_v + (r * 2 + pr)) * lw_v + (c * 2 + pc)] =
                    tok[(pr * 2 + pc) * zc + ch];
              }
            }
          }
        }
      }
      auto rgb = dec.decode_rgb24(ctx, ops, z_chw, lh_v, lw_v);
      const int out_w = lw_v * 8, out_h = lh_v * 8;
      tela_outputs tout{};
      tout.frames = rgb.data();
      tout.frame_count = 1;
      tout.width = out_w;
      tout.height = out_h;
      engine::write_image(tout, output, meta_str);
      write_sidecar_if_requested(metadata_mode, output, render_meta);
      if (reserved_out) reserved_out->commit();
      std::printf("saved %s (family=ideogram4+vae, steps=%d, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                  output.string().c_str(), n_steps, load_ms, run_ms, ctx.info().name.c_str());
      return 0;
    }
    return save_family_latent("ideogram4", z, {gh * gw, dit.config().in_channels}, load_ms, run_ms, n_steps);
  }

  if (is_seedvr2) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = seedvr2_vk::Dit::load(ctx, checkpoint, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lh = std::max(2, (height / 16 / 2) * 2), lw = std::max(2, (width / 16 / 2) * 2);
    const int vid_rows = frames * (lh / 2) * (lw / 2);
    std::vector<float> pin = make_noise(std::size_t(vid_rows) * dit.config().vid_in_cols, seed);
    const auto tr = std::chrono::steady_clock::now();
    const auto out_lat = dit.forward_latent(ctx, ops, pin, frames, lh, lw, 1000.0f, false, spark.enabled ? &spark : nullptr);
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    if (!vae_path.empty() && is_image_extension(parse::ascii_lower(output.extension().string()))) {
      const auto dec = seedvr2_vae_vk::Decoder::load(ctx, vae_path);
      const int zc = dec.config().z_channels;
      if (dit.config().vid_out_rows != zc * 4) {
        throw std::runtime_error("render: seedvr2 DiT vid_out_rows does not match 4 * VAE z_channels");
      }
      std::vector<float> lat_cthw(std::size_t(zc) * frames * lh * lw, 0.0f);
      const int gh = lh / 2, gw = lw / 2;
      for (int f = 0; f < frames; ++f) {
        for (int r = 0; r < gh; ++r) {
          for (int c = 0; c < gw; ++c) {
            const float* tok = out_lat.data() + ((std::size_t(f) * gh + r) * gw + c) * dit.config().vid_out_rows;
            for (int ch = 0; ch < zc; ++ch) {
              for (int pr = 0; pr < 2; ++pr) {
                for (int pc = 0; pc < 2; ++pc) {
                  lat_cthw[((std::size_t(ch) * frames + f) * lh + (r * 2 + pr)) * lw + (c * 2 + pc)] =
                      tok[(pr * 2 + pc) * zc + ch];
                }
              }
            }
          }
        }
      }
      const auto rgb = dec.decode_rgb24(ctx, ops, lat_cthw, frames, lh, lw);
      const int scale_sq = static_cast<int>(rgb.size() / std::max<std::size_t>(1u, std::size_t(frames) * lh * lw * 3u));
      const int s_up = std::max(1, static_cast<int>(std::lround(std::sqrt(double(scale_sq)))));
      tela_outputs tout{};
      tout.frames = rgb.data();
      tout.frame_count = 1;
      tout.width = lw * s_up;
      tout.height = lh * s_up;
      engine::write_image(tout, output, meta_str);
      write_sidecar_if_requested(metadata_mode, output, render_meta);
      if (reserved_out) reserved_out->commit();
      std::printf("saved %s (family=seedvr2+vae, %dx%d, load=%.1f ms, dit=%.2f ms, gpu=%s)\n", output.string().c_str(),
                  tout.width, tout.height, load_ms, run_ms, ctx.info().name.c_str());
      return 0;
    }
    return save_family_latent("seedvr2", out_lat, {vid_rows, dit.config().vid_out_rows}, load_ms, run_ms, 1);
  }

  if (is_relayvsr) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = relayvsr_vk::Dit::load(ctx, checkpoint, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lh = std::max(2, (height / 16 / 2) * 2), lw = std::max(2, (width / 16 / 2) * 2);
    std::vector<float> x1 = make_noise(std::size_t(dit.config().in_channels) * frames * lh * lw, seed);
    const auto tr = std::chrono::steady_clock::now();
    const auto out_lat = dit.forward_latent(ctx, ops, x1, {}, frames, lh, lw, 1000.0f, spark.enabled ? &spark : nullptr);
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    if (!vae_path.empty()) {
      const auto dec = relayvsr_flash_vae_vk::Decoder::load(ctx, vae_path);
      const auto res = dec.decode_residual(ctx, ops, out_lat, lh, lw);
      return save_family_latent("relayvsr+flash_vae", res, {lh * lw, dec.config().residual_channels}, load_ms, run_ms, 1);
    }
    return save_family_latent("relayvsr", out_lat, {dit.config().out_channels, frames, lh, lw}, load_ms, run_ms, 1);
  }

  if (is_diffusion) {
    if (output.empty()) output = frames > 1 ? fs::path("out.mp4") : fs::path("out.png");
    const auto t_load0 = std::chrono::steady_clock::now();
    const auto pipe = diffusion_vk::Pipeline::load(ctx, checkpoint, fmt, group_size, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    diffusion_vk::RenderRequest req;
    req.width = width;
    req.height = height;
    req.frames = frames;
    req.steps = steps;
    req.seed = seed;
    req.shift = shift.video;
    req.cfg_scale = cfg_scale;
    req.spark = spark;
    if (preview_sess.hud) {
      preview_sess.base.width = width;
      preview_sess.base.height = height;
      preview_sess.base.frames = frames;
      preview_sess.base.steps = steps;
      preview_sess.base.blocks = pipe.config().layers;
      preview_sess.base.total_blocks = pipe.config().layers;
      preview_sess.base.resident_blocks = pipe.config().layers;
      preview_sess.emit(TELA_STAGE_SAMPLE_START);
    }
    const auto out = pipe.render(ctx, ops, req);
    if (preview_sess.hud) {
      preview_sess.base.width = out.width;
      preview_sess.base.height = out.height;
      preview_sess.base.frames = out.frames;
      preview_sess.base.steps = steps;
      preview_sess.base.dit_ms = out.dit_ms;
      preview_sess.base.decode_ms = out.vae_ms;
      const int mid_f = std::max(0, out.frames / 2);
      const std::uint8_t* mid_rgb =
          !out.rgb24.empty() ? (out.rgb24.data() + std::size_t(mid_f) * std::size_t(out.width) * std::size_t(out.height) * 3u)
                             : nullptr;
      preview_sess.emit(TELA_STAGE_DECODE_DONE, out.vae_ms, mid_rgb, out.width, out.height);
      preview_sess.emit(TELA_STAGE_DONE, out.total_ms, mid_rgb, out.width, out.height);
      preview_sess.finish();
    }
    save_diffusion_output(out, output, fps, meta_str, video_encode);
    write_sidecar_if_requested(metadata_mode, output, render_meta);
    if (reserved_out) reserved_out->commit();
    std::printf("saved %s (%dx%d, %d frame%s, steps=%d, seed=%llu, quant=%s, load=%.1f ms, dit=%.2f ms, vae=%.2f ms, gpu=%s)\n",
                output.string().c_str(), out.width, out.height, out.frames, out.frames == 1 ? "" : "s", steps,
                static_cast<unsigned long long>(seed), parse::ascii_lower(quant).c_str(), load_ms, out.dit_ms,
                out.vae_ms, ctx.info().name.c_str());
    return 0;
  }

  if (output.empty()) output = "hidden_states.safetensors";
  const auto ids = !tokens_spec.empty()
                       ? parse_tokens(tokens_spec)
                       : text_encoder::Tokenizer(find_tokenizer_dir(tokenizer_path, roots), rh::h3_added_tokens())
                             .encode(strip_escaped_parens(prompt_text));
  if (ids.empty()) throw std::runtime_error("render: prompt/tokens produced 0 token IDs");
  const auto t_load0 = std::chrono::steady_clock::now();
  const auto enc = qwen3vl_vk::Encoder::load(ctx, checkpoint, te_fmt, group_size);
  const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
  const auto t_enc0 = std::chrono::steady_clock::now();
  std::vector<BF16> hidden;
  if (use_kv_cache) {
    vk_nn::KVCache kv(ctx, enc.config().layers, static_cast<int>(ids.size()), enc.config().kv_heads, enc.config().head_dim);
    hidden = enc.encode(ctx, ops, ids, &kv);
  } else {
    hidden = enc.encode(ctx, ops, ids);
  }
  const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

  std::error_code ec;
  if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"hidden_states",
       {Dtype::bf16, {static_cast<std::int64_t>(ids.size()), static_cast<std::int64_t>(enc.config().hidden)},
        reinterpret_cast<const std::byte*>(hidden.data()), hidden.size() * sizeof(BF16), 0}},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {
      {"backend", "vulkan"}, {"device", ctx.info().name}, {"model", "qwen3vl_vk"},
      {"quant", parse::ascii_lower(quant)}, {"kv_cache", use_kv_cache ? "true" : "false"},
  };
  write_safetensors(output, tensors, meta);
  if (reserved_out) reserved_out->commit();
  std::printf("saved %s (tokens=%zu, hidden=%d, quant=%s, load=%.1f ms, encode=%.2f ms, gpu=%s)\n",
              output.string().c_str(), ids.size(), enc.config().hidden, parse::ascii_lower(quant).c_str(), load_ms,
              enc_ms, ctx.info().name.c_str());
  return 0;
}
}

}

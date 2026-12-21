#include "commands.h"

#include "core/dtype.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/media.h"
#include "kernels/vk/ops.h"
#include "lora/vk.h"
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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_render_usage =
    "usage: tela render --checkpoint <model.safetensors> -o <out.png|out.mp4|out.safetensors>\n"
    "                   [--width <w>] [--height <h>] [--frames <n>] [--steps <n>] [--seed <n>]\n"
    "                   [--shift <f>] [--cfg <f>] [--fps <f>] [--quant bf16|int8|int4|nvfp4] [--group-size <n>]\n"
    "                   [--spark[=on|off]] [--spark-warmup <f>] [--spark-min-rows <n>] [--spark-topk <f>]\n"
    "                   [--spark-tau <f>] [--spark-reblock-reuse[=on|off]]\n"
    "                   [--lora <file>[:<strength>[:fold|branch]] | --lora off|none]...\n"
    "                   [--audio generate|none|forced|forced:START-END|<path>[:START-END]]\n"
    "                   [--vae <vae.safetensors>] [--audio-vae <audio_vae.safetensors>] (writes .wav or muxed .mp4)\n"
    "                   [--text-encoder <qwen3vl.safetensors>]\n"
    "                   [--tokens <id0,id1,...|@file>] [--kv-cache] [--device <n>]\n"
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

  if (ext == ".mp4" || ext == ".mkv" || ext == ".mov" || ext == ".webm") {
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
  fs::path checkpoint, output, vae_path, audio_vae_path, te_path;
  std::string tokens_spec;
  std::string quant = "bf16";
  int group_size = 32;
  int device = 0;
  int width = 64;
  int height = 64;
  int frames = 1;
  int steps = 4;
  std::uint64_t seed = 0;
  float shift = 1.0f;
  float cfg_scale = 1.0f;
  double fps = 24.0;
  bool use_kv_cache = false;
  vk_ops::SparkParams spark{};
  bool spark_reblock_reuse = true;
  std::vector<vk_lora::FileSpec> lora_specs;
  AudioSpec audio_spec{};

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_render_usage.data(), 1, k_render_usage.size(), stdout);
      return 0;
    }
    if (arg == "-o") {
      if (i + 1 >= args.size()) throw std::runtime_error("render: -o requires a path");
      output = parse::path_from_utf8(args[++i]);
      continue;
    }
    const std::size_t eq = arg.find('=');
    const std::string_view flag = eq == std::string_view::npos ? arg : arg.substr(0, eq);
    auto need_val = [&]() -> std::string {
      if (eq != std::string_view::npos) return std::string(arg.substr(eq + 1));
      if (i + 1 >= args.size()) throw std::runtime_error("render: missing value for " + std::string(flag));
      return args[++i];
    };
    if (flag == "--checkpoint") checkpoint = parse::path_from_utf8(need_val());
    else if (flag == "--vae") vae_path = parse::path_from_utf8(need_val());
    else if (flag == "--audio-vae") audio_vae_path = parse::path_from_utf8(need_val());
    else if (flag == "--text-encoder") te_path = parse::path_from_utf8(need_val());
    else if (flag == "--output") output = parse::path_from_utf8(need_val());
    else if (flag == "--tokens") tokens_spec = need_val();
    else if (flag == "--quant") quant = need_val();
    else if (flag == "--group-size") {
      const std::string v = need_val();
      group_size = parse::number<int>("--group-size", v, v);
    } else if (flag == "--device") {
      const std::string v = need_val();
      device = parse::number<int>("--device", v, v);
    } else if (flag == "--width") {
      const std::string v = need_val();
      width = parse::number<int>("--width", v, v);
    } else if (flag == "--height") {
      const std::string v = need_val();
      height = parse::number<int>("--height", v, v);
    } else if (flag == "--frames") {
      const std::string v = need_val();
      frames = parse::number<int>("--frames", v, v);
    } else if (flag == "--steps") {
      const std::string v = need_val();
      steps = parse::number<int>("--steps", v, v);
    } else if (flag == "--seed") {
      const std::string v = need_val();
      seed = parse::number<std::uint64_t>("--seed", v, v);
    } else if (flag == "--shift") {
      const std::string v = need_val();
      shift = parse::number<float>("--shift", v, v);
    } else if (flag == "--cfg") {
      const std::string v = need_val();
      cfg_scale = parse::number<float>("--cfg", v, v);
    } else if (flag == "--fps") {
      const std::string v = need_val();
      fps = parse::number<double>("--fps", v, v);
    } else if (flag == "--kv-cache") {
      use_kv_cache = eq == std::string_view::npos ? true : parse::toggle("kv-cache", need_val());
    } else if (flag == "--spark") {
      spark.enabled = eq == std::string_view::npos ? true : parse::toggle("spark", need_val());
    } else if (flag == "--spark-warmup") {
      const std::string v = need_val();
      spark.warmup = parse::number<float>("--spark-warmup", v, v);
      if (!std::isfinite(spark.warmup) || spark.warmup < 0.0f || spark.warmup > 1.0f) {
        throw std::runtime_error("render: --spark-warmup must be in [0, 1]");
      }
    } else if (flag == "--spark-min-rows") {
      const std::string v = need_val();
      spark.min_rows = parse::number<int>("--spark-min-rows", v, v);
      if (spark.min_rows < 0) {
        throw std::runtime_error("render: --spark-min-rows must be >= 0");
      }
    } else if (flag == "--spark-topk") {
      const std::string v = need_val();
      spark.topk = parse::number<float>("--spark-topk", v, v);
      if (!std::isfinite(spark.topk) || spark.topk <= 0.0f || spark.topk >= 1.0f) {
        throw std::runtime_error("render: --spark-topk must be in (0, 1)");
      }
    } else if (flag == "--spark-tau") {
      const std::string v = need_val();
      spark.tau = parse::number<float>("--spark-tau", v, v);
      if (!std::isfinite(spark.tau) || spark.tau <= 0.0f) {
        throw std::runtime_error("render: --spark-tau must be > 0 and finite");
      }
    } else if (flag == "--spark-reblock-reuse") {
      spark_reblock_reuse = eq == std::string_view::npos ? true : parse::toggle("spark-reblock-reuse", need_val());
      (void)spark_reblock_reuse;
    } else if (flag == "--lora") {
      const std::string v = need_val();
      const std::string vl = parse::ascii_lower(v);
      if (vl == "off" || vl == "none") {
        lora_specs.clear();
      } else {
        lora_specs.push_back(vk_lora::parse_spec(v));
      }
    } else if (flag == "--audio") {
      audio_spec = parse_audio_arg(need_val());
    } else if (flag == "--prompt") {
      (void)need_val();
    } else {
      throw std::runtime_error("render: unknown flag '" + std::string(arg) + "'");
    }
  }

  if (checkpoint.empty()) {
    throw std::runtime_error("render: --checkpoint <model.safetensors> is required");
  }

  const auto fmt = parse_weight_format(quant);
  bool is_diffusion = false;
  bool is_h3 = false;
  bool is_ideogram4 = false;
  bool is_seedvr2 = false;
  bool is_relayvsr = false;
  {
    Safetensors probe(checkpoint);
    is_diffusion = diffusion_vk::Config::matches(probe);
    is_h3 = !is_diffusion && h3_vk::Config::matches(probe);
    is_ideogram4 = !is_diffusion && !is_h3 && ideogram4_vk::Config::matches(probe);
    is_seedvr2 = !is_diffusion && !is_h3 && !is_ideogram4 && seedvr2_vk::Config::matches(probe);
    is_relayvsr = !is_diffusion && !is_h3 && !is_ideogram4 && !is_seedvr2 && relayvsr_vk::Config::matches(probe);
  }

  const vk_lora::Stack lora_stack = lora_specs.empty() ? vk_lora::Stack{} : vk_lora::Stack::load(lora_specs);
  const vk_lora::Stack* lora_ptr = lora_stack.empty() ? nullptr : &lora_stack;
  if (!lora_specs.empty() && lora_stack.empty()) {
    std::fprintf(stderr, "render: warning: loaded 0 matching LoRA pairs from %zu spec(s)\n", lora_specs.size());
  }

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
    if (te_path.empty() || tokens_spec.empty()) return {};
    const auto ids = parse_tokens(tokens_spec);
    const auto enc = qwen3vl_vk::Encoder::load(ctx, te_path, fmt, group_size);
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
    const auto t0 = std::chrono::steady_clock::now();
    const auto dit = h3_vk::Dit::load(ctx, checkpoint, -1, lora_ptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int lat_c = dit.config().video_in / 4;
    const int lh = std::max(2, height / 16), lw = std::max(2, width / 16);

    const bool has_audio_stream = dit.config().has_audio;
    AudioMode eff_audio = audio_spec.mode;
    if (eff_audio == AudioMode::auto_default) {
      eff_audio = (has_audio_stream && frames > 1) ? AudioMode::generate : AudioMode::none;
    } else if (eff_audio != AudioMode::none && !has_audio_stream) {
      throw std::runtime_error("render: --audio requires an audio-capable checkpoint (e.g., h3 ref2va/fl2va)");
    }
    const bool run_audio = (eff_audio != AudioMode::none);
    const int audio_t = run_audio ? std::max(1, static_cast<int>(std::nearbyint(double(frames) / 24.0 * 40.0))) : 0;
    const char* audio_mode_str = eff_audio == AudioMode::generate ? "generate"
                                 : eff_audio == AudioMode::forced ? "forced"
                                                                  : "none";
    if (!audio_spec.path.empty()) {
      (void)engine::read_pcm(audio_spec.path);
    }

    const auto txt_cond = run_text_encoder();
    const auto sigmas = make_sigmas(steps, shift);
    const auto a_sigmas = make_sigmas(steps, 3.0f);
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
    const int n_steps = std::max(1, steps);
    for (int s = 0; s < n_steps; ++s) {
      const float dt = sigmas[static_cast<std::size_t>(s + 1)] - sigmas[static_cast<std::size_t>(s)];
      const float dt_a = a_sigmas[static_cast<std::size_t>(s + 1)] - a_sigmas[static_cast<std::size_t>(s)];
      const auto out_av = dit.forward_av(ctx, ops, lat, a_lat, txt_cond, frames, lh, lw, audio_t,
                                         sigmas[static_cast<std::size_t>(s)], s, step_spark(s, n_steps));
      for (std::size_t i = 0; i < lat.size(); ++i) lat[i] += dt * out_av.video[i];
      for (std::size_t i = 0; i < a_lat.size(); ++i) a_lat[i] += dt_a * out_av.audio[i] * a_mask[i];
    }
    const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    const std::string out_ext = parse::ascii_lower(output.extension().string());
    const bool is_video_ext =
        (out_ext == ".mp4" || out_ext == ".mkv" || out_ext == ".mov" || out_ext == ".webm");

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
            output.string().c_str(), steps, spark.enabled ? "on" : "off", lora_stack.pair_count(), audio_mode_str,
            audio_t, audio_samples, audio_rate, load_ms, run_ms, avae_ms, ctx.info().name.c_str());
        return 0;
      }
    } else if (out_ext == ".wav") {
      throw std::runtime_error("render: .wav output requires --audio-vae and active audio stream");
    }

    if (is_video_ext) {
      if (vae_path.empty()) {
        throw std::runtime_error("render: .mp4 muxing requires --vae (or use -o out.wav for audio-only)");
      }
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
          out_frames, out_frames == 1 ? "" : "s", steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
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
                    output.string().c_str(), steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
                    audio_mode_str, load_ms, run_ms, ctx.info().name.c_str());
      } else {
        const auto dec = h3_vae_vk::ImageDecoder::load(ctx, vae_path);
        const auto rgb = dec.decode_rgb24(ctx, ops, lat, lh, lw);
        engine::write_png(rgb.data(), lw * dec.config().patch_size, lh * dec.config().patch_size, output);
        std::printf("saved %s (family=h3+vae, steps=%d, spark=%s, lora=%zu, audio=%s, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                    output.string().c_str(), steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
                    audio_mode_str, load_ms, run_ms, ctx.info().name.c_str());
      }
      return 0;
    }
    if (output.empty()) output = "out.safetensors";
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
        {"steps", std::to_string(steps)},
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
          output.string().c_str(), wav_out.string().c_str(), steps, spark.enabled ? "on" : "off",
          lora_stack.pair_count(), audio_mode_str, audio_t, audio_samples, load_ms, run_ms, avae_ms,
          ctx.info().name.c_str());
      return 0;
    }
    std::printf("saved %s (family=h3, steps=%d, spark=%s, lora=%zu, audio=%s, audio_t=%d, load=%.1f ms, dit=%.2f ms, gpu=%s)\n",
                output.string().c_str(), steps, spark.enabled ? "on" : "off", lora_stack.pair_count(),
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
    const auto sigmas = make_sigmas(steps, shift);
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
    req.shift = shift;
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

  if (tokens_spec.empty()) {
    throw std::runtime_error(
        "render: unrecognized checkpoint; expected diffusion_vk, h3, ideogram4, seedvr2, relayvsr, "
        "or qwen3vl_vk (with --tokens <csv|@file>)");
  }
  if (output.empty()) output = "hidden_states.safetensors";

  const auto ids = parse_tokens(tokens_spec);
  const auto t_load0 = std::chrono::steady_clock::now();
  const auto enc = qwen3vl_vk::Encoder::load(ctx, checkpoint, fmt, group_size);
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

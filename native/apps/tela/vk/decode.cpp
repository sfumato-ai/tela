#include "vk/commands.h"

#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/media.h"
#include "kernels/vk/ops.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/av_latent.h"
#include "models/h3/vae_vk.h"
#include "tela/engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd::decode {
namespace {

namespace fs = std::filesystem;
namespace av = models::h3::av_latent;
using Clock = std::chrono::steady_clock;

constexpr const char* k_decode_usage =
    "usage: tela decode <seg1.safetensors> [<seg2.safetensors>[:overlap=<N|auto>] ...] -o <out.mp4|out.png|out.safetensors>\n"
    "                   [--overlap <auto|N>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p]\n"
    "                   [--video-codec libx264|h264_nvenc|auto] [--video-preset <preset>]\n"
    "                   [--models <dir>] [--device <n>] [--vram-budget <spec>] [--ram-budget <spec>] [--spill-dir <dir>]\n"
    "                   [--video-vae-decode <path>] [--image-vae auto|off|<path>] [--audio-vae <path>]\n"
    "                   [--quant vae-video-dec=int8|int8:bf16|int4|fp16] [--offline [on|off]]\n";

struct InputSegment {
  fs::path path;
  int overlap_frames = -1;
};

enum class OutputKind : std::uint8_t { latent, image, webp, video };

OutputKind classify_output_kind(const fs::path& output) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(output.extension()));
  if (ext == ".safetensors") return OutputKind::latent;
  if (ext == ".webp") return OutputKind::webp;
  if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") return OutputKind::image;
  if (ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".webm" || ext == ".avi") return OutputKind::video;
  throw std::runtime_error(
      std::format("decode: unsupported output extension '{}' (expected .mp4/.mov/.mkv/.webm/.avi/.webp, .png/.jpg/.webp, or "
                  ".safetensors)",
                  ext));
}

int parse_overlap_value(std::string_view key, std::string_view value) {
  const std::string low = parse::ascii_lower(parse::trim(value));
  if (low == "auto") return -1;
  int frames = 0;
  if (!vk_flags::read_integer(low, frames) || frames <= 0) {
    throw std::runtime_error("decode: " + std::string(key) + " must be 'auto' or a positive integer (5 + 17k), got '" +
                             std::string(value) + "'");
  }
  return frames;
}

InputSegment parse_input_spec(std::string_view raw, std::size_t index, bool& has_explicit_overlap) {
  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty()) throw std::runtime_error("decode: empty latent input path");
  InputSegment in;
  in.path = parse::path_from_utf8(tokens[0]);
  has_explicit_overlap = false;
  for (std::size_t ti = 1; ti < tokens.size(); ++ti) {
    const std::string_view tok = tokens[ti];
    if (tok.empty()) throw std::runtime_error("decode: empty modifier after ':' in '" + std::string(raw) + "'");
    const std::string low_tok = parse::ascii_lower(tok);
    if (low_tok.starts_with("overlap=")) {
      if (index == 0) {
        throw std::runtime_error("decode: :overlap= is not allowed on the first input segment ('" + std::string(raw) +
                                 "')");
      }
      if (has_explicit_overlap) {
        throw std::runtime_error("decode: duplicate :overlap= modifier in '" + std::string(raw) + "'");
      }
      has_explicit_overlap = true;
      in.overlap_frames = parse_overlap_value(":overlap", tok.substr(8));
    } else {
      throw std::runtime_error("decode: unknown input modifier ':" + std::string(tok) + "' in '" + std::string(raw) +
                               "' (expected :overlap=<N|auto>)");
    }
  }
  return in;
}

bool is_toggle_word(std::string_view sv) noexcept {
  const std::string low = parse::ascii_lower(sv);
  return low == "on" || low == "off" || low == "1" || low == "0" || low == "true" || low == "false";
}

fs::path find_default_vae(std::span<const parse::ModelRoot> roots, bool prefer_image) {
  static constexpr std::array<std::string_view, 7> k_vid = {
      "minimax_h3_video_vae_decode_int8_convrot.safetensors",
      "minimax_h3_video_vae_int8_convrot.safetensors",
      "minimax_h3_video_vae_decode_int8.safetensors",
      "minimax_h3_video_vae_decode.safetensors",
      "minimax_h3_video_vae_fp16.safetensors",
      "minimax_h3_video_vae.safetensors",
      "h3_video_vae.safetensors",
  };
  static constexpr std::array<std::string_view, 5> k_img = {
      "minimax_h3_image_vae_decode.safetensors",
      "ostris_h3_image_vae_fp16.safetensors",
      "minimax_h3_image_vae_fp16.safetensors",
      "minimax_h3_image_vae.safetensors",
      "h3_image_vae.safetensors",
  };
  std::error_code ec;
  auto probe = [&](const auto& names) -> fs::path {
    for (const auto& rt : roots) {
      if (rt.dir.empty()) continue;
      for (std::string_view n : names) {
        const fs::path p = rt.dir / "vae" / n;
        if (fs::is_regular_file(p, ec) && !ec) return p;
      }
    }
    return {};
  };
  if (prefer_image) {
    if (fs::path p = probe(k_img); !p.empty()) return p;
  }
  if (fs::path p = probe(k_vid); !p.empty()) return p;
  return prefer_image ? fs::path{} : probe(k_img);
}

fs::path find_default_audio_vae(std::span<const parse::ModelRoot> roots) {
  static constexpr std::array<std::string_view, 3> k_names = {
      "minimax_h3_audio_vae.safetensors",
      "minimax_h3_audio_vae_fp32.safetensors",
      "h3_audio_vae.safetensors",
  };
  std::error_code ec;
  for (const auto& rt : roots) {
    if (rt.dir.empty()) continue;
    for (std::string_view n : k_names) {
      const fs::path p = rt.dir / "vae" / n;
      if (fs::is_regular_file(p, ec) && !ec) return p;
    }
  }
  return {};
}

}

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fputs(k_decode_usage, stdout);
      return 0;
    }
  }

  const auto t0 = Clock::now();
  std::vector<InputSegment> inputs;
  std::vector<bool> explicit_overlap;
  fs::path output;
  int default_overlap = -1;
  engine::VideoEncodeOptions video_encode{
      engine::default_video_crf(), "yuv420p", engine::default_video_codec(), engine::default_video_preset()};
  fs::path models_dir, video_vae_path, image_vae_path, audio_vae_path;
  bool image_vae_off = false;
  int device = 0;
  std::optional<bool> offline;
  std::size_t vram_budget = 0, ram_budget = 0;

  vk_flags::FlagCursor cur{args, "decode", 0, true};
  while (!cur.done()) {
    const std::string_view peek = args[cur.i];
    if (!peek.starts_with("--") && peek != "-o") {
      if (peek.starts_with("-") && peek.size() > 1) {
        throw std::runtime_error("decode: unknown flag '" + std::string(peek) + "'");
      }
      ++cur.i;
      bool has_exp = false;
      inputs.push_back(parse_input_spec(peek, inputs.size(), has_exp));
      explicit_overlap.push_back(has_exp);
      continue;
    }
    auto [key, eq] = cur.next();
    if (key == "output" || key == "out") {
      output = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "overlap") {
      default_overlap = parse_overlap_value("--overlap", cur.need(key, eq));
    } else if (key == "crf") {
      const std::string v = cur.need(key, eq);
      video_encode.crf = parse::number<int>("--crf", v, v);
    } else if (key == "pix-fmt") {
      video_encode.pix_fmt = cur.need(key, eq);
    } else if (key == "video-codec") {
      video_encode.codec = cur.need(key, eq);
    } else if (key == "video-preset") {
      video_encode.preset = cur.need(key, eq);
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "device") {
      if (!vk_flags::read_integer(cur.need(key, eq), device) || device < 0) {
        throw std::runtime_error("decode: --device must be a non-negative integer");
      }
    } else if (key == "vram-budget") {
      vram_budget = parse::budget_bytes("--vram-budget", cur.need(key, eq));
    } else if (key == "ram-budget") {
      ram_budget = parse::budget_bytes("--ram-budget", cur.need(key, eq));
    } else if (key == "spill-dir") {
      (void)cur.need(key, eq);
    } else if (key == "video-vae" || key == "video-vae-decode" || key == "vae") {
      video_vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "image-vae") {
      const std::string v = cur.need(key, eq);
      const std::string low = parse::ascii_lower(v);
      if (low == "off" || low == "none" || low == "0" || low == "false") {
        image_vae_path.clear();
        image_vae_off = true;
      } else if (low == "auto") {
        image_vae_path.clear();
        image_vae_off = false;
      } else {
        image_vae_path = parse::path_from_utf8(v);
        image_vae_off = false;
      }
    } else if (key == "audio-vae") {
      audio_vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "quant") {
      (void)vk_flags::parse_quant_spec(cur.need(key, eq));
    } else if (key == "offline") {
      if (eq) offline = parse::toggle(key, *eq);
      else if (cur.peek() && is_toggle_word(args[cur.i])) offline = parse::toggle(key, args[cur.i++]);
      else offline = true;
    } else {
      throw std::runtime_error("decode: unknown option '--" + key + "'");
    }
  }
  (void)vram_budget;
  (void)ram_budget;

  if (inputs.empty()) throw std::runtime_error("decode: at least one latent .safetensors input is required");
  if (inputs.size() > av::k_max_stitch_segments) {
    throw std::runtime_error(std::format("decode: at most {} latent segments are supported, got {}",
                                         av::k_max_stitch_segments, inputs.size()));
  }
  if (output.empty()) throw std::runtime_error("decode: -o <output> is required");
  if (offline) fetch::set_offline(*offline);

  for (std::size_t idx = 1; idx < inputs.size(); ++idx) {
    if (!explicit_overlap[idx] && default_overlap >= 0) inputs[idx].overlap_frames = default_overlap;
  }

  const OutputKind out_kind = classify_output_kind(output);
  if (out_kind == OutputKind::video) engine::validate_video_encode(video_encode);

  std::vector<Safetensors> opened;
  opened.reserve(inputs.size());
  std::vector<av::Info> probes;
  probes.reserve(inputs.size());
  std::vector<int> join_overlaps;
  if (inputs.size() > 1) join_overlaps.reserve(inputs.size() - 1);

  std::error_code ec;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (!fs::is_regular_file(inputs[i].path, ec) || ec) {
      throw std::runtime_error("decode: file not found: " + parse::utf8_from_path(inputs[i].path));
    }
    opened.emplace_back(inputs[i].path);
    probes.push_back(av::probe(opened.back(), "decode"));
    if (i > 0) join_overlaps.push_back(inputs[i].overlap_frames);
  }
  av::validate_stitch_headers(probes, join_overlaps, "decode");

  const bool is_still = (inputs.size() == 1 && probes[0].frames == 1);
  const bool is_webp_out = (out_kind == OutputKind::webp);
  const bool write_as_image = (out_kind == OutputKind::image) || (is_webp_out && is_still);
  const bool write_as_video = (out_kind == OutputKind::video) || (is_webp_out && !is_still);
  if (is_still && out_kind == OutputKind::video) {
    throw std::runtime_error(
        "decode: 1-frame still latent requires an image output (.png/.jpg/.webp) or .safetensors");
  }
  if (!is_still && out_kind == OutputKind::image) {
    throw std::runtime_error(
        "decode: multi-frame video latent requires a video output (.mp4/.mov/.mkv/.webm/.avi/.webp) or .safetensors");
  }
  if (write_as_video || is_webp_out) {
    engine::require_media_tool("ffmpeg", "decode -o " + parse::utf8_from_path(output));
  }

  std::vector<av::Data> segments;
  segments.reserve(opened.size());
  for (const Safetensors& st : opened) segments.push_back(av::read(st, "decode"));
  opened.clear();

  av::StitchResult stitched = av::stitch(segments, join_overlaps);
  segments.clear();
  segments.shrink_to_fit();

  const av::Info out_info = stitched.data.info;
  const bool has_audio = !stitched.data.audio.empty() && out_info.audio_t > 0 && !is_webp_out;

  std::string ov_text;
  if (!stitched.overlap_frames.empty()) {
    ov_text = ", overlaps=[";
    for (std::size_t i = 0; i < stitched.overlap_frames.size(); ++i) {
      if (i > 0) ov_text += ",";
      ov_text += std::to_string(stitched.overlap_frames[i]);
    }
    ov_text += "]";
  }

  if (out_kind == OutputKind::latent) {
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
    av::write(output, stitched.data, "h3");
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("saved %s (latent, %dx%d, %df, %zu segment%s%s, audio=%s, %.1f ms)\n",
                parse::utf8_from_path(output).c_str(), out_info.width(), out_info.height(), out_info.frames,
                inputs.size(), inputs.size() == 1 ? "" : "s", ov_text.c_str(), has_audio ? "yes" : "no", elapsed);
    return 0;
  }

  const auto roots = parse::model_search_roots(models_dir);
  fs::path active_vae = (is_still && !image_vae_off && !image_vae_path.empty()) ? image_vae_path : video_vae_path;
  if (!active_vae.empty() && !fs::exists(active_vae)) {
    active_vae = parse::resolve_model(active_vae, "vae", roots, "vae", true, false);
  }
  if (active_vae.empty()) active_vae = find_default_vae(roots, is_still && !image_vae_off);
  if (active_vae.empty() || !fs::is_regular_file(active_vae, ec) || ec) {
    throw std::runtime_error(
        "decode: VAE checkpoint required for media output (pass --video-vae-decode <path>, --image-vae <path>, or --models <dir>)");
  }
  if (has_audio) {
    if (!audio_vae_path.empty() && !fs::exists(audio_vae_path)) {
      audio_vae_path = parse::resolve_model(audio_vae_path, "vae", roots, "audio-vae", true, false);
    }
    if (audio_vae_path.empty()) audio_vae_path = find_default_audio_vae(roots);
    if (audio_vae_path.empty() || !fs::is_regular_file(audio_vae_path, ec) || ec) {
      throw std::runtime_error(
          "decode: audio latent present but --audio-vae checkpoint not found (pass --audio-vae <path> or --models <dir>)");
    }
  }

  vk::Context ctx(device);
  vk_ops::Kernels ops(ctx);
  std::vector<std::uint8_t> rgb;
  int fw = out_info.width();
  int fh = out_info.height();
  int frame_count = out_info.frames;

  const bool is_3d_vae = [&]() {
    Safetensors vst(active_vae);
    return h3_vae_vk::VideoConfig::matches(vst);
  }();
  double vae_load_ms = 0.0;
  double decode_ms = 0.0;
  if (is_3d_vae) {
    const auto l0 = Clock::now();
    const auto vdec = h3_vae_vk::VideoDecoder::load(ctx, active_vae);
    vae_load_ms += std::chrono::duration<double, std::milli>(Clock::now() - l0).count();
    fw = out_info.w * vdec.config().patch_size;
    fh = out_info.h * vdec.config().patch_size;
    frame_count = h3_vae_vk::VideoDecoder::output_frames(out_info.t, vdec.config().clip_length,
                                                         vdec.config().token_drop, vdec.config().ratio_t);
    const auto d0 = Clock::now();
    rgb = vdec.decode_rgb24(ctx, ops, stitched.data.video, out_info.t, out_info.h, out_info.w);
    decode_ms += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
  } else {
    const auto l0 = Clock::now();
    const auto dec = h3_vae_vk::ImageDecoder::load(ctx, active_vae);
    vae_load_ms += std::chrono::duration<double, std::milli>(Clock::now() - l0).count();
    fw = out_info.w * dec.config().patch_size;
    fh = out_info.h * dec.config().patch_size;
    frame_count = 1;
    const auto d0 = Clock::now();
    rgb = dec.decode_rgb24(ctx, ops, stitched.data.video, out_info.h, out_info.w);
    decode_ms += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
  }

  std::vector<float> audio_pcm;
  int audio_samples = 0;
  int audio_rate = 32000;
  if (has_audio) {
    const auto l0 = Clock::now();
    const auto adec = h3_audio_vae_vk::Decoder::load(ctx, audio_vae_path);
    vae_load_ms += std::chrono::duration<double, std::milli>(Clock::now() - l0).count();
    const auto d0 = Clock::now();
    audio_pcm = adec.decode_pcm(ctx, ops, stitched.data.audio, out_info.audio_t);
    decode_ms += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    audio_samples = out_info.audio_t * adec.config().step_samples;
    audio_rate = adec.config().sample_rate;
  }
  ctx.record_profile_sample("vae_load", vae_load_ms);
  ctx.record_profile_sample("vae_decode", decode_ms);
  ctx.dump_profile("decode");

  if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frame_count;
  out.width = fw;
  out.height = fh;
  if (!audio_pcm.empty()) {
    out.audio = audio_pcm.data();
    out.audio_samples = audio_samples;
    out.audio_rate = audio_rate;
  }
  if (write_as_image) engine::write_image(out, output);
  else engine::write_clip(out, output, video_encode, 24.0);

  const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  std::printf("saved %s (%dx%d, %df, %zu segment%s%s, audio=%s, decode %.1f ms, total %.1f ms)\n",
              parse::utf8_from_path(output).c_str(), fw, fh, frame_count, inputs.size(),
              inputs.size() == 1 ? "" : "s", ov_text.c_str(), out.audio != nullptr ? "yes" : "no", decode_ms,
              elapsed);
  return 0;
}

}

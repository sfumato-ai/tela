#include "cli.h"
#include "core/fetch.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "spec/render_spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::decode {
namespace {

constexpr const char* k_decode_usage =
    "usage: tela decode <seg1.safetensors> [<seg2.safetensors>[:overlap=<N|auto>] ...] -o <out.mp4|out.png|out.safetensors>\n"
    "                   [--overlap <auto|N>] [--fps <rate>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p]\n"
    "                   [--video-codec libx264|h264_nvenc|auto] [--video-preset <preset>]\n"
    "                   [--models <dir>] [--device <n>] [--vram-budget <spec>] [--ram-budget <spec>] [--spill-dir <dir>]\n"
    "                   [--video-vae-decode <path>] [--turbo-vae <path>] [--image-vae auto|off|<path>]\n"
    "                   [--audio-vae <path>] [--audio-latent-stats <path>]\n"
    "                   [--quant vae-video-dec=int8|int8:bf16|int4|fp16] [--offline [on|off]]\n";

bool is_allowed_decode_option(std::string_view norm) noexcept {
  if (norm == "models" || norm == "device" || norm == "vram-budget" || norm == "ram-budget" ||
      norm == "spill-dir" || norm == "quant" || norm == "fps")
    return true;
  const engine::OptionDef* def = find_known_option(norm);
  return def && def->kind == engine::OptionKind::model_asset && def->model_subdir &&
         std::string_view(def->model_subdir) == "vae";
}

bool is_toggle_word(std::string_view sv) noexcept {
  const std::string low = parse::ascii_lower(sv);
  return low == "on" || low == "off" || low == "1" || low == "0" || low == "true" || low == "false";
}

}

ParsedArgs parse_args(const std::vector<std::string>& args) {
  ParsedArgs out;
  engine::DecodeBuild& req = out.build;
  VideoEncodeFlags video_flags{};
  int default_overlap = -1;
  std::vector<bool> explicit_overlap;

  FlagCursor cur{args, 0, true};
  while (!cur.done()) {
    const std::string_view peek = args[cur.i];
    if (!peek.starts_with("--") && peek != "-o") {
      if (peek.starts_with("-") && peek.size() > 1)
        throw std::runtime_error("decode: unknown flag '" + std::string(peek) + "'");
      ++cur.i;
      bool has_exp = false;
      req.inputs.push_back(parse_decode_input(peek, req.inputs.size(), has_exp));
      explicit_overlap.push_back(has_exp);
      continue;
    }
    auto [raw_key, eq] = cur.next();
    std::string key = parse::ascii_lower(raw_key);
    std::replace(key.begin(), key.end(), '_', '-');

    if (key == "output" || key == "out") {
      req.output = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "overlap") {
      default_overlap = parse_decode_overlap_value("--overlap", cur.need(key, eq));
    } else if (parse_video_encode_flag(key, eq, cur, req.video_encode, video_flags)) {
      continue;
    } else if (key == "offline") {
      if (eq) out.offline = parse::toggle(key, *eq);
      else if (cur.peek() && is_toggle_word(args[cur.i])) out.offline = parse::toggle(key, args[cur.i++]);
      else out.offline = true;
    } else if (key == "dry-run") {
      out.dry_run = eq ? parse::toggle(key, *eq) : true;
    } else if (is_allowed_decode_option(key)) {
      req.options.push_back(key + "=" + cur.need(key, eq));
    } else {
      throw std::runtime_error("decode: unknown option '--" + key + "'");
    }
  }

  if (req.inputs.empty()) throw std::runtime_error("decode: at least one latent .safetensors input is required");
  if (req.output.empty()) throw std::runtime_error("decode: -o <output> is required");

  for (std::size_t idx = 1; idx < req.inputs.size(); ++idx) {
    if (!explicit_overlap[idx] && default_overlap >= 0) req.inputs[idx].overlap_frames = default_overlap;
  }

  resolve_video_encode(req.video_encode, video_flags);
  return out;
}

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fputs(k_decode_usage, stdout);
      return 0;
    }
  }
  const ParsedArgs parsed = parse_args(args);
  if (parsed.dry_run) {
    std::vector<std::string_view> views(parsed.build.options.begin(), parsed.build.options.end());
    (void)engine::parse(views);
    nlohmann::json inputs = nlohmann::json::array();
    for (const engine::DecodeLatentInput& item : parsed.build.inputs) {
      inputs.push_back({{"path", parse::utf8_from_path(item.path)}, {"overlap_frames", item.overlap_frames}});
    }
    const nlohmann::json out = {
        {"dry_run", true},
        {"command", "decode"},
        {"inputs", std::move(inputs)},
        {"output", parse::utf8_from_path(parsed.build.output)},
        {"options", parsed.build.options},
    };
    const std::string text = out.dump(2) + "\n";
    std::fwrite(text.data(), 1, text.size(), stdout);
    return 0;
  }
  if (parsed.offline) fetch::set_offline(*parsed.offline);
  const engine::DecodeSummary s = engine::decode_latents(parsed.build);
  std::string ov_text;
  if (!s.overlap_frames.empty()) {
    ov_text = ", overlaps=[";
    for (std::size_t i = 0; i < s.overlap_frames.size(); ++i) {
      if (i > 0) ov_text += ",";
      ov_text += std::to_string(s.overlap_frames[i]);
    }
    ov_text += "]";
  }
  if (s.latent_only) {
    std::printf("saved %s (latent, %dx%d, %df, %d segment%s%s, audio=%s, %.1f ms)\n",
                parse::utf8_from_path(s.path).c_str(), s.width, s.height, s.frames, s.segments,
                s.segments == 1 ? "" : "s", ov_text.c_str(), s.has_audio ? "yes" : "no", s.elapsed_ms);
  } else {
    std::printf("saved %s (%dx%d, %df, %d segment%s%s, audio=%s, decode %.1f ms, total %.1f ms)\n",
                parse::utf8_from_path(s.path).c_str(), s.width, s.height, s.frames, s.segments,
                s.segments == 1 ? "" : "s", ov_text.c_str(), s.has_audio ? "yes" : "no", s.decode_ms, s.elapsed_ms);
  }
  return 0;
}

}

namespace tela::cli {

void write_latent_output(const tela_engine* eng, const tela_outputs& out, const tela_output_spec& spec,
                         const std::filesystem::path& dst, std::string_view metadata_json) {
  if (!out.latent || out.latent_floats == 0 || spec.latent_c <= 0 || spec.latent_t <= 0 || spec.latent_h <= 0 ||
      spec.latent_w <= 0)
    throw std::runtime_error("render produced no latent tensor for " + parse::utf8_from_path(dst));
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.emplace_back(
      "video", TensorView{Dtype::f32, {spec.latent_c, spec.latent_t, spec.latent_h, spec.latent_w},
                          reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)});
  const float* audio_data = nullptr;
  std::size_t audio_floats = 0;
  int audio_shape[4]{};
  int audio_ndim = 0;
  if (tela_get_audio_latent(eng, &audio_data, &audio_floats, audio_shape, &audio_ndim) == 0 && audio_data != nullptr &&
      audio_floats > 0 && audio_ndim > 0) {
    std::vector<std::int64_t> ashape(audio_shape, audio_shape + audio_ndim);
    tensors.emplace_back("audio", TensorView{Dtype::f32, std::move(ashape),
                                             reinterpret_cast<const std::byte*>(audio_data),
                                             audio_floats * sizeof(float)});
  }
  const engine::AudioStateView audio_state = engine::last_audio_state(eng);
  if (!audio_state.data.empty() && audio_state.ndim > 0 && audio_state.ndim <= int(audio_state.shape.size())) {
    std::vector<std::int64_t> sshape(audio_state.shape.begin(), audio_state.shape.begin() + audio_state.ndim);
    tensors.emplace_back("audio_state", TensorView{Dtype::f32, std::move(sshape),
                                                   reinterpret_cast<const std::byte*>(audio_state.data.data()),
                                                   audio_state.data.size() * sizeof(float)});
  }
  std::vector<std::pair<std::string, std::string>> meta = {{"format", "tela_av_latent_v1"}};
  if (spec.family && *spec.family) meta.emplace_back("family", spec.family);
  if (spec.fps > 0.f && std::isfinite(spec.fps)) meta.emplace_back("fps", std::format("{:.6g}", spec.fps));
  if (!metadata_json.empty()) meta.emplace_back("tela", std::string(metadata_json));
  write_safetensors(dst, tensors, meta);
}

}

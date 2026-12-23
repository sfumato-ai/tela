#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "kernels/vk/ops.h"
#include "lora/vk.h"
#include "models/common/dial.h"
#include "models/common/guidance_vk.h"
#include "models/common/sampler_vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/refmod_vk.h"
#include "models/h3/vae_vk.h"
#include "models/h3/vk.h"
#include "models/relayvsr/flash_vae_vk.h"
#include "models/relayvsr/vk.h"
#include "models/seedvr2/vae_vk.h"
#include "models/seedvr2/vk.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_render_helpers {

namespace fs = std::filesystem;

enum class MetadataMode : std::uint8_t { embed, sidecar, none };
enum class WindowBlendMode : std::uint8_t { auto_, average, pin, warmup };

struct WindowBlendSpec {
  WindowBlendMode mode = WindowBlendMode::auto_;
  int seq_steps = 0;
  int carry_frames = 0;
};

struct UpscalerSpec {
  fs::path checkpoint;
  fs::path vae;
  float scale = 2.0f;
  std::string quant;
  bool empty() const noexcept { return checkpoint.empty(); }
};

enum class ExtendAnchor : std::uint8_t { auto_, head, tail };

struct ExtendSpec {
  fs::path path;
  int max_frames = 0;
  int frame_index = 0;
  bool include_audio = true;
  bool soft = false;
  ExtendAnchor anchor = ExtendAnchor::auto_;
};

inline bool extend_uses_tail(const ExtendSpec& sp, bool is_latent) noexcept {
  if (sp.anchor == ExtendAnchor::tail) return true;
  if (sp.anchor == ExtendAnchor::head) return false;
  return is_latent ? (sp.frame_index >= 0) : false;
}

inline std::span<const std::pair<std::string_view, std::int32_t>> h3_added_tokens() noexcept {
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

inline int h3_round_up_frames(int frames) {
  if (frames <= 1) return 1;
  const int rem = (5 - (frames % 17) + 17) % 17;
  return frames + rem;
}

inline int h3_latent_frames(int pixel_frames) {
  if (pixel_frames <= 0) return 0;
  if (pixel_frames == 1) return 1;
  return pixel_frames <= 5 ? 2 : (pixel_frames - 5) / 17 * 5 + 2;
}

inline int h3_snap_guide_frames(int raw_frames) {
  if (raw_frames <= 0) throw std::runtime_error("extend: frame count must be positive");
  if (raw_frames < 5) return 1;
  return ((raw_frames - 5) / 17) * 17 + 5;
}

inline int h3_resolve_guide_frame_index(int frame_index, int total_frames, int guide_frames) {
  if (total_frames <= 0 || guide_frames <= 0) {
    throw std::runtime_error("extend: total_frames and guide_frames must be positive");
  }
  const int resolved = frame_index >= 0 ? frame_index : (total_frames + frame_index);
  if (resolved < 0 || resolved + guide_frames > total_frames) {
    throw std::runtime_error("extend: frame_index " + std::to_string(frame_index) + " (resolved " +
                             std::to_string(resolved) + ") with " + std::to_string(guide_frames) +
                             " frames exceeds target " + std::to_string(total_frames));
  }
  return resolved;
}

inline void h3_validate_mask_bridge_span(int resolved_frame_index, int guide_frames, int total_frames, bool has_audio) {
  if (guide_frames < 5 || (guide_frames - 5) % 17 != 0) {
    throw std::runtime_error("extend: locked span requires frame length 5 + 17k (5, 22, 39, ...), got " +
                             std::to_string(guide_frames) +
                             "; pass :soft for 1 or 5+17k lengths and arbitrary :at=<idx> offsets");
  }
  if (resolved_frame_index < 0 || resolved_frame_index + guide_frames > total_frames) {
    throw std::runtime_error("extend: locked span out of target range");
  }
  if (resolved_frame_index % 17 != 0) {
    throw std::runtime_error("extend: locked start offset " + std::to_string(resolved_frame_index) +
                             " must be divisible by 17 (5-latent video boundary); pass :soft for arbitrary offsets");
  }
  if (has_audio) {
    if (resolved_frame_index % 51 != 0) {
      throw std::runtime_error("extend: locked audio+video span requires start offset divisible by 51 (shared AV "
                               "boundary), got " +
                               std::to_string(resolved_frame_index) + "; pass :no-audio or :soft");
    }
    if (guide_frames < 39 || (guide_frames - 39) % 51 != 0) {
      throw std::runtime_error("extend: locked audio+video span requires length 39 + 51k (39, 90, 141, ...), got " +
                               std::to_string(guide_frames) + "; pass :<N> (e.g. :39), :no-audio, or :soft");
    }
  }
}

struct RefItemSpec {
  fs::path path;
  double mp = 0.0;
  int width = 0;
  int height = 0;
  std::uint64_t window_mask = 0;
  bool prompt_only = false;
};

inline MetadataMode parse_metadata_mode(std::string_view raw) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  if (low == "embed" || low == "on" || low == "true" || low == "1") return MetadataMode::embed;
  if (low == "sidecar" || low == "json") return MetadataMode::sidecar;
  if (low == "none" || low == "off" || low == "false" || low == "0") return MetadataMode::none;
  throw std::runtime_error("render: --metadata must be embed, sidecar, or none");
}

inline WindowBlendSpec parse_window_blend(std::string_view raw) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  const auto parts = parse::split(low, ':');
  if (parts.empty() || parts[0].empty()) throw std::runtime_error("render: --window-blend is empty");
  WindowBlendSpec wb;
  if (parts[0] == "auto") wb.mode = WindowBlendMode::auto_;
  else if (parts[0] == "average") wb.mode = WindowBlendMode::average;
  else if (parts[0] == "pin") {
    wb.mode = WindowBlendMode::pin;
    if (parts.size() >= 2 && !parts[1].empty() && parts[1] != "auto" && parts[1] != "full") {
      wb.carry_frames = parse::number<int>("--window-blend", raw, parts[1]);
    }
  } else if (parts[0] == "warmup") {
    wb.mode = WindowBlendMode::warmup;
    if (parts.size() >= 2 && !parts[1].empty() && parts[1] != "auto") {
      wb.seq_steps = parse::number<int>("--window-blend", raw, parts[1]);
    }
    if (parts.size() >= 3 && !parts[2].empty() && parts[2] != "auto") {
      wb.carry_frames = parse::number<int>("--window-blend", raw, parts[2]);
    }
  } else {
    throw std::runtime_error("render: --window-blend must be auto, average, pin[:carry], or warmup[:steps[:carry]]");
  }
  return wb;
}

inline h3_vk::StepCacheMode parse_step_cache_mode(std::string_view raw) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  if (low.empty() || low == "off" || low == "none" || low == "0" || low == "false") return h3_vk::StepCacheMode::off;
  if (low == "tea" || low == "teacache") return h3_vk::StepCacheMode::tea;
  if (low == "taylor" || low == "taylorseer") return h3_vk::StepCacheMode::taylor;
  if (low == "liteca") return h3_vk::StepCacheMode::liteca;
  throw std::runtime_error("render: --step-cache must be off, tea, taylor, or liteca");
}

inline UpscalerSpec parse_upscaler_spec(std::string_view raw) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  if (low.empty() || low == "off" || low == "none") return {};
  const auto tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty()) throw std::runtime_error("render: --upscaler missing checkpoint");
  UpscalerSpec sp;
  const std::string head_low = parse::ascii_lower(tokens[0]);
  if (head_low == "relayvsr") sp.checkpoint = "relayvsr_x2_lightx2v_int8_convrot.safetensors";
  else if (head_low == "seedvr2-3b" || head_low == "seedvr2") sp.checkpoint = "seedvr2_3b_int8_convrot.safetensors";
  else if (head_low == "seedvr2-7b") sp.checkpoint = "seedvr2_7b_sharp_fp16.safetensors";
  else sp.checkpoint = parse::path_from_utf8(tokens[0]);
  for (std::size_t i = 1; i < tokens.size(); ++i) {
    const std::string_view tok = tokens[i];
    if (tok.empty()) continue;
    const std::size_t eq = tok.find('=');
    if (eq == std::string_view::npos && (tok[0] == 'x' || tok[0] == 'X') && tok.size() > 1) {
      sp.scale = parse::positive<float>("--upscaler", raw, tok.substr(1));
    } else if (eq != std::string_view::npos) {
      const std::string mk = parse::ascii_lower(tok.substr(0, eq));
      const std::string_view mv = tok.substr(eq + 1);
      if (mk == "vae") sp.vae = parse::path_from_utf8(mv);
      else if (mk == "quant") sp.quant = std::string(mv);
    }
  }
  return sp;
}

inline ExtendSpec parse_extend_spec(std::string_view raw) {
  const auto tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty()) throw std::runtime_error("render: --extend missing path");
  ExtendSpec sp;
  sp.path = parse::path_from_utf8(tokens[0]);
  bool seen_audio = false, seen_soft = false, seen_anchor = false, seen_at = false, seen_frames = false;
  for (std::size_t i = 1; i < tokens.size(); ++i) {
    const std::string_view tok = tokens[i];
    if (tok.empty()) throw std::runtime_error("render: --extend has empty modifier in '" + std::string(raw) + "'");
    const std::string low = parse::ascii_lower(tok);
    if (low == "no-audio" || low == "no_audio") {
      if (seen_audio) throw std::runtime_error("render: --extend duplicate :no-audio modifier");
      seen_audio = true;
      sp.include_audio = false;
    } else if (low == "soft") {
      if (seen_soft) throw std::runtime_error("render: --extend duplicate :soft modifier");
      seen_soft = true;
      sp.soft = true;
    } else if (low == "head") {
      if (seen_anchor) throw std::runtime_error("render: --extend duplicate :head/:tail modifier");
      seen_anchor = true;
      sp.anchor = ExtendAnchor::head;
    } else if (low == "tail") {
      if (seen_anchor) throw std::runtime_error("render: --extend duplicate :head/:tail modifier");
      seen_anchor = true;
      sp.anchor = ExtendAnchor::tail;
    } else if (low.starts_with("at=")) {
      if (seen_at) throw std::runtime_error("render: --extend duplicate :at=<idx> modifier");
      seen_at = true;
      sp.frame_index = parse::number<int>("--extend", raw, low.substr(3));
    } else {
      if (seen_frames) throw std::runtime_error("render: --extend duplicate frames modifier");
      const int f = parse::number<int>("--extend", raw, tok);
      if (f <= 0) throw std::runtime_error("render: --extend frames must be positive");
      sp.max_frames = f;
      seen_frames = true;
    }
  }
  return sp;
}

inline RefItemSpec parse_ref_spec(std::string_view raw) {
  const auto tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty()) throw std::runtime_error("render: --ref path is empty");
  RefItemSpec out;
  out.path = parse::path_from_utf8(tokens[0]);
  for (std::size_t i = 1; i < tokens.size(); ++i) {
    const std::string low = parse::ascii_lower(tokens[i]);
    if (low == "prompt") {
      out.prompt_only = true;
    } else if (low.size() > 1 && low[0] == 'w') {
      for (std::string_view part : parse::split(std::string_view(low).substr(1), ',')) {
        const std::size_t dash = part.find('-');
        int lo = 0, hi = 0;
        if (dash == std::string_view::npos) lo = hi = parse::number<int>("--ref", raw, part);
        else {
          lo = parse::number<int>("--ref", raw, part.substr(0, dash));
          hi = parse::number<int>("--ref", raw, part.substr(dash + 1));
        }
        for (int b = std::max(0, lo); b <= std::min(63, hi); ++b) out.window_mask |= (std::uint64_t{1} << b);
      }
    } else if (low.ends_with("mp") && low.size() > 2) {
      out.mp = parse::positive<double>("--ref", raw, std::string_view(low).substr(0, low.size() - 2));
    } else if (low.find('x') != std::string::npos) {
      const std::size_t x = low.find('x');
      out.width = parse::number<int>("--ref", raw, std::string_view(low).substr(0, x));
      out.height = parse::number<int>("--ref", raw, std::string_view(low).substr(x + 1));
    }
  }
  return out;
}

inline std::vector<int> parse_pins_spec(std::string_view raw) {
  std::vector<int> out;
  std::string low = parse::ascii_lower(parse::trim(raw));
  if (low.empty() || low == "none" || low == "off") return out;
  std::replace(low.begin(), low.end(), ',', ' ');
  for (std::string_view tok : parse::split(low, ' ')) {
    const std::string_view t = parse::trim(tok);
    if (t.empty()) continue;
    if (t == "none" || t == "off" || t == "-" || t == "x") out.push_back(-1);
    else out.push_back(parse::number<int>("--pins", raw, t));
  }
  return out;
}

inline std::optional<nlohmann::json> read_embedded_metadata(const fs::path& src) {
  const std::string ext = parse::ascii_lower(src.extension().string());
  if (ext == ".json") {
    std::ifstream in(src, std::ios::binary);
    if (!in) throw std::runtime_error("render: cannot open metadata file " + src.string());
    return nlohmann::json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
  }
  if (ext == ".safetensors") {
    Safetensors st(src);
    if (const auto it = st.metadata().find("tela"); it != st.metadata().end()) {
      return nlohmann::json::parse(it->second);
    }
    return std::nullopt;
  }
  if (ext == ".png") {
    if (auto txt = engine::read_png_metadata(src)) return nlohmann::json::parse(*txt);
    return std::nullopt;
  }
  if (auto cmt = engine::read_media_comment(src)) return nlohmann::json::parse(*cmt);
  return std::nullopt;
}

inline std::vector<std::uint8_t> resize_rgb(const std::uint8_t* src, int frames, int sh, int sw, int dh, int dw) {
  if (sh == dh && sw == dw) return std::vector<std::uint8_t>(src, src + std::size_t(frames) * sh * sw * 3u);
  std::vector<std::uint8_t> dst(std::size_t(frames) * dh * dw * 3u);
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t* sf = src + std::size_t(f) * sh * sw * 3u;
    std::uint8_t* df = dst.data() + std::size_t(f) * dh * dw * 3u;
    for (int y = 0; y < dh; ++y) {
      const float fy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
      const int y0 = std::clamp(int(std::floor(fy)), 0, sh - 1);
      const int y1 = std::min(y0 + 1, sh - 1);
      const float wy = std::clamp(fy - float(y0), 0.0f, 1.0f);
      for (int x = 0; x < dw; ++x) {
        const float fx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
        const int x0 = std::clamp(int(std::floor(fx)), 0, sw - 1);
        const int x1 = std::min(x0 + 1, sw - 1);
        const float wx = std::clamp(fx - float(x0), 0.0f, 1.0f);
        for (int c = 0; c < 3; ++c) {
          const float v00 = float(sf[(std::size_t(y0) * sw + x0) * 3u + c]);
          const float v01 = float(sf[(std::size_t(y0) * sw + x1) * 3u + c]);
          const float v10 = float(sf[(std::size_t(y1) * sw + x0) * 3u + c]);
          const float v11 = float(sf[(std::size_t(y1) * sw + x1) * 3u + c]);
          const float v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) + (v10 * (1.0f - wx) + v11 * wx) * wy;
          df[(std::size_t(y) * dw + x) * 3u + c] = static_cast<std::uint8_t>(std::clamp(int(std::lrint(v)), 0, 255));
        }
      }
    }
  }
  return dst;
}

inline std::vector<std::string> split_window_prompts(std::string_view prompt) {
  std::vector<std::string> out;
  std::size_t pos = 0;
  const std::string_view sep = (prompt.find(" || ") != std::string_view::npos) ? " || " : "";
  if (sep.empty()) {
    out.emplace_back(prompt);
    return out;
  }
  while (pos <= prompt.size()) {
    const std::size_t hit = prompt.find(sep, pos);
    if (hit == std::string_view::npos) {
      out.emplace_back(parse::trim(prompt.substr(pos)));
      break;
    }
    out.emplace_back(parse::trim(prompt.substr(pos, hit - pos)));
    pos = hit + sep.size();
  }
  return out;
}

inline std::vector<std::uint8_t> run_pixel_upscaler(vk::Context&, vk_ops::Kernels&, const UpscalerSpec&,
                                                    std::span<const parse::ModelRoot>, const std::uint8_t*, int, int,
                                                    int, int&, int&, const vk_ops::SparkParams*) {
  throw std::runtime_error(
      "render: --upscaler pixel upscaling requires the CUDA backend (Vulkan RelayVSR/SeedVR2 pixel encoders are not "
      "yet implemented; run RelayVSR/SeedVR2 latent checkpoints directly via --checkpoint)");
}

struct H3SampleConfig {
  vk_model::Sampler sampler = vk_model::Sampler::euler;
  std::vector<float> sigmas;
  float shift_video = h3_vk::k_default_shift_video;
  float shift_audio = h3_vk::k_default_shift_audio;
  float cfg_scale = 1.0f;
  vk_model::GuidanceConfig guidance{};
  vk_ops::SparkParams spark{};
  h3_vk::StepCacheState step_cache{};
  std::uint64_t seed = 0;
  int stop_after_step = 0;
  int resume_step = 0;
  float prefix_noise_aug = 0.0f;
  bool diff_diffusion = false;
  std::vector<float> clean_video;
  std::vector<float> clean_audio;
  std::vector<float> mask_video;
  std::vector<float> mask_audio;
  std::span<const h3_vk::VideoRefLatent> video_refs{};
  std::span<const h3_vk::AudioRefLatent> audio_refs{};
  std::span<const std::uint8_t> text_tags{};
  std::span<const std::uint8_t> text_neg_tags{};
  std::span<const float> dial_shift{};
  std::span<const float> dial_cond_bias{};
  double rope_time_offset = 0.0;
  std::function<void(int step, int steps, const float* denoised_video, int vt, int vh, int vw, double step_ms)>
      on_step_x0{};
};

inline void run_h3_sampling_loop(vk::Context& ctx, vk_ops::Kernels& ops, const h3_vk::Dit& dit,
                                 std::vector<float>& lat, std::vector<float>& a_lat,
                                 const std::vector<float>& txt_cond, const std::vector<float>& txt_neg, int frames,
                                 int lh, int lw, int audio_t, H3SampleConfig& scfg) {
  const int lat_c = dit.config().video_in / 4;
  const int n_steps = std::max(1, static_cast<int>(scfg.sigmas.size()) - 1);
  const int start_step = std::clamp(scfg.resume_step, 0, n_steps);
  const int end_step = (scfg.stop_after_step > 0) ? std::min(n_steps, scfg.stop_after_step) : n_steps;
  const std::size_t v_floats = lat.size();
  const std::size_t a_floats = a_lat.size();
  const std::size_t tot_floats = v_floats + a_floats;
  const float audio_scale =
      (a_floats > 0 && scfg.shift_audio > 0.0f) ? (scfg.shift_video / scfg.shift_audio) : 1.0f;

  std::vector<float> x(tot_floats, 0.0f);
  std::copy(lat.begin(), lat.end(), x.begin());
  if (a_floats > 0) std::copy(a_lat.begin(), a_lat.end(), x.begin() + static_cast<std::ptrdiff_t>(v_floats));

  std::vector<float> clean_all, mask_all;
  const bool has_mask = !scfg.mask_video.empty() || !scfg.mask_audio.empty();
  if (has_mask) {
    clean_all.assign(tot_floats, 0.0f);
    mask_all.assign(tot_floats, 1.0f);
    if (!scfg.clean_video.empty()) {
      std::copy_n(scfg.clean_video.begin(), std::min(v_floats, scfg.clean_video.size()), clean_all.begin());
    }
    if (!scfg.mask_video.empty()) {
      std::copy_n(scfg.mask_video.begin(), std::min(v_floats, scfg.mask_video.size()), mask_all.begin());
    }
    if (a_floats > 0 && !scfg.clean_audio.empty()) {
      const std::size_t na = std::min(a_floats, scfg.clean_audio.size());
      for (std::size_t i = 0; i < na; ++i) clean_all[v_floats + i] = scfg.clean_audio[i] * audio_scale;
    }
    if (a_floats > 0 && !scfg.mask_audio.empty()) {
      std::copy_n(scfg.mask_audio.begin(), std::min(a_floats, scfg.mask_audio.size()),
                  mask_all.begin() + static_cast<std::ptrdiff_t>(v_floats));
    }
  }

  std::mt19937_64 rng(scfg.seed ^ 0x5A17ULL);
  std::normal_distribution<float> ndist(0.0f, 1.0f);
  auto fill_noise = [&](std::vector<float>& dst) {
    dst.resize(tot_floats);
    for (float& v : dst) v = ndist(rng);
  };

  std::vector<vk_model::GuidanceStream> gstreams;
  gstreams.push_back({0, v_floats, lat_c, std::size_t(frames) * lh * lw});
  if (a_floats > 0) {
    gstreams.push_back({v_floats, a_floats, dit.config().audio_in, std::size_t(dit.config().audio_streams) * audio_t});
  }
  vk_model::GuidanceState gstate;

  const bool do_cfg = (scfg.cfg_scale > 1.0f) || scfg.guidance.needs_cfg();
  std::vector<float> d_hist[2];
  std::vector<float> x_in(tot_floats), eps_buf, saved_cond(tot_floats);

  auto eval_denoised = [&](const std::vector<float>& cur_x, float sigma_v, float sigma_next, int step_idx,
                           bool first_eval) -> std::vector<float> {
    std::vector<float> xv(cur_x.begin(), cur_x.begin() + static_cast<std::ptrdiff_t>(v_floats));
    const float sigma_a =
        (audio_scale == 1.0f) ? sigma_v : vk_model::shift_sigma_flow(sigma_v, scfg.shift_video, scfg.shift_audio);
    const float carry = (audio_scale == 1.0f) ? 1.0f : (sigma_a / std::max(sigma_v, 1e-6f));
    std::vector<float> xa;
    if (a_floats > 0) {
      xa.resize(a_floats);
      for (std::size_t i = 0; i < a_floats; ++i) xa[i] = cur_x[v_floats + i] * carry;
    }

    h3_vk::ForwardOptions fopts;
    if (scfg.spark.enabled && double(step_idx) >= std::floor(double(scfg.spark.warmup) * double(n_steps))) {
      fopts.spark = &scfg.spark;
    }
    fopts.video_refs = scfg.video_refs;
    fopts.audio_refs = scfg.audio_refs;
    fopts.text_tags = scfg.text_tags;
    fopts.dial_shift = scfg.dial_shift;
    fopts.dial_cond_bias = scfg.dial_cond_bias;
    fopts.rope_time_offset = scfg.rope_time_offset;
    fopts.step_cache = &scfg.step_cache;

    auto pack_den = [&](const h3_vk::AvOutput& vel) {
      std::vector<float> den(tot_floats);
      for (std::size_t i = 0; i < v_floats; ++i) den[i] = cur_x[i] + sigma_v * vel.video[i];
      if (a_floats > 0) {
        const float vel_scale = 1.0f + (audio_scale - 1.0f) * sigma_a;
        for (std::size_t i = 0; i < a_floats; ++i) {
          const float x_src = cur_x[v_floats + i];
          const float raw_out = -vel.audio[i];
          const float v_eff =
              (audio_scale != 1.0f) ? ((1.0f - audio_scale) * (x_src * carry) + vel_scale * raw_out) : raw_out;
          den[v_floats + i] = x_src - sigma_v * v_eff;
        }
      }
      return den;
    };

    const auto out_c = dit.forward_av_step(ctx, ops, xv, xa, txt_cond, frames, lh, lw, audio_t, sigma_v, sigma_next,
                                           scfg.shift_video, scfg.shift_audio, fopts);
    std::vector<float> cond_den = pack_den(out_c);

    if (do_cfg) {
      h3_vk::ForwardOptions uopts = fopts;
      uopts.step_cache = nullptr;
      if (!scfg.text_neg_tags.empty()) uopts.text_tags = scfg.text_neg_tags;
      const auto out_u = dit.forward_av_step(ctx, ops, xv, xa, txt_neg, frames, lh, lw, audio_t, sigma_v, sigma_next,
                                             scfg.shift_video, scfg.shift_audio, uopts);
      std::vector<float> uncond_den = pack_den(out_u);
      vk_model::apply_cfg_guidance(scfg.guidance, cur_x.data(), cond_den.data(), uncond_den.data(), saved_cond.data(),
                                   scfg.cfg_scale, first_eval, gstreams, gstate);
    }

    if (scfg.guidance.slg_active(sigma_v, scfg.shift_video)) {
      const std::vector<float> base_cond = do_cfg ? saved_cond : cond_den;
      h3_vk::ForwardOptions sopts = fopts;
      sopts.slg_block_mask = scfg.guidance.slg_block_mask;
      sopts.step_cache = nullptr;
      const auto out_s = dit.forward_av_step(ctx, ops, xv, xa, txt_cond, frames, lh, lw, audio_t, sigma_v, sigma_next,
                                             scfg.shift_video, scfg.shift_audio, sopts);
      const std::vector<float> slg_den = pack_den(out_s);
      vk_model::apply_slg_guidance(base_cond.data(), slg_den.data(), cond_den.data(), scfg.guidance.slg_scale,
                                   scfg.guidance.slg_rescale, gstreams);
    }
    return cond_den;
  };

  for (int s = start_step; s < end_step; ++s) {
    const auto t_step0 = std::chrono::steady_clock::now();
    const float sigma_v = scfg.sigmas[static_cast<std::size_t>(s)];
    const float sigma_next = scfg.sigmas[static_cast<std::size_t>(s + 1)];
    const float diff_in = vk_model::diff_threshold_for_step(scfg.sigmas, s, scfg.diff_diffusion, false);
    const float diff_out = vk_model::diff_threshold_for_step(scfg.sigmas, s, scfg.diff_diffusion, true);

    if (has_mask) {
      fill_noise(eps_buf);
      const float aug = 1.0f - std::min(scfg.prefix_noise_aug, sigma_v);
      const float sigma_a =
          (audio_scale == 1.0f) ? sigma_v : vk_model::shift_sigma_flow(sigma_v, scfg.shift_video, scfg.shift_audio);
      const float audio_factor =
          (audio_scale != 1.0f) ? ((std::max(sigma_v, 1e-6f) / std::max(sigma_a, 1e-6f)) / audio_scale) : 1.0f;
      vk_model::apply_mask_input(x.data(), eps_buf.data(), clean_all.data(), mask_all.data(), x_in.data(), v_floats,
                                 tot_floats, aug, audio_factor, diff_in);
    } else {
      x_in = x;
    }

    std::vector<float> d0 = eval_denoised(x_in, sigma_v, sigma_next, s, s == start_step);
    if (has_mask) vk_model::apply_mask_output(clean_all.data(), mask_all.data(), d0.data(), tot_floats, diff_out, v_floats);

    if (vk_model::has_substep(scfg.sampler, scfg.sigmas, s)) {
      const float s_mid = vk_model::substep_sigma(scfg.sampler, scfg.sigmas, s);
      const auto sub_c = vk_model::substep_coeffs(scfg.sampler, scfg.sigmas, s);
      std::vector<float> x_mid = x;
      vk_model::apply_step_linear(x_mid.data(), d0.data(), nullptr, nullptr, nullptr, tot_floats, sub_c);
      std::vector<float> d_mid = eval_denoised(x_mid, s_mid, sigma_next, s, false);
      if (has_mask) vk_model::apply_mask_output(clean_all.data(), mask_all.data(), d_mid.data(), tot_floats, diff_out, v_floats);
      const auto c = vk_model::compute_step_coeffs(scfg.sampler, scfg.sigmas, s, scfg.shift_video);
      vk_model::apply_step_linear(x.data(), d_mid.data(), d0.data(), nullptr, nullptr, tot_floats, c);
      if (scfg.on_step_x0) {
        const double step_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        scfg.on_step_x0(s, end_step, d_mid.data(), frames, lh, lw, step_ms);
      }
    } else {
      const auto c = vk_model::compute_step_coeffs(scfg.sampler, scfg.sigmas, s, scfg.shift_video);
      if (c.c_eps != 0.0f) fill_noise(eps_buf);
      const float* d1 = d_hist[0].empty() ? nullptr : d_hist[0].data();
      const float* d2 = d_hist[1].empty() ? nullptr : d_hist[1].data();
      vk_model::apply_step_linear(x.data(), d0.data(), d1, d2, c.c_eps != 0.0f ? eps_buf.data() : nullptr, tot_floats, c);
      if (scfg.on_step_x0) {
        const double step_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        scfg.on_step_x0(s, end_step, d0.data(), frames, lh, lw, step_ms);
      }
      const int nh = vk_model::sampler_history_count(scfg.sampler);
      if (nh >= 2) d_hist[1] = std::move(d_hist[0]);
      if (nh >= 1) d_hist[0] = std::move(d0);
    }
  }

  if (has_mask && scfg.stop_after_step == 0) {
    for (std::size_t i = 0; i < tot_floats; ++i) {
      if (mask_all[i] == 0.0f) x[i] = clean_all[i];
    }
  }

  std::copy_n(x.begin(), v_floats, lat.begin());
  if (a_floats > 0) {
    const float inv_a = (audio_scale != 1.0f && audio_scale != 0.0f) ? (1.0f / audio_scale) : 1.0f;
    for (std::size_t i = 0; i < a_floats; ++i) a_lat[i] = x[v_floats + i] * inv_a;
  }
}

}

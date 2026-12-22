#include "commands.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "kernels/vk/ops.h"
#include "models/common/fit.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/refmod_vk.h"
#include "models/h3/vae_vk.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_refmod_usage =
    "usage: tela refmod --ref <image|video|audio|latent.safetensors>[:<size>|:match|:max] ... -o <name|path>\n"
    "                   [--name <label>] [--concept <type>] [--description <text>] [--mask <path>]\n"
    "                   [--retention <0..1|preset>] [--size <WxH|Xmp>] [--frames <n>] [--max-seconds <f>]\n"
    "                   [--dtype f32|f16|bf16] [--vae|--video-vae <path>] [--audio-vae <path>]\n"
    "                   [--models <dir>] [--device <n>] [--offline]\n";

fs::path resolve_output_path(const std::string& raw, const fs::path& models_dir) {
  fs::path p = parse::path_from_utf8(raw);
  if (p.has_parent_path() || p.extension() == ".safetensors") {
    if (p.extension().empty()) p += ".safetensors";
    return p;
  }
  const fs::path root = parse::writable_models_dir(models_dir);
  if (root.empty()) return p.string() + ".safetensors";
  return root / "refmods" / (raw + ".safetensors");
}

bool is_image_ext(std::string_view ext) noexcept {
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".webp";
}

bool is_audio_ext(std::string_view ext) noexcept {
  return ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".ogg" || ext == ".m4a" || ext == ".aac";
}

bool is_video_ext(std::string_view ext) noexcept {
  return ext == ".mp4" || ext == ".mkv" || ext == ".mov" || ext == ".webm" || ext == ".m4v" || ext == ".avi";
}

fs::path find_video_vae_default(std::span<const parse::ModelRoot> roots) {
  static constexpr std::array<std::string_view, 2> k_order = {
      "minimax_h3_video_vae_int8_convrot.safetensors",
      "minimax_h3_video_vae_fp16.safetensors",
  };
  return parse::find_first_file(roots, "vae", k_order);
}

fs::path find_audio_vae_default(std::span<const parse::ModelRoot> roots) {
  static constexpr std::array<std::string_view, 1> k_order = {"minimax_h3_audio_vae_fp32.safetensors"};
  return parse::find_first_file(roots, "vae", k_order);
}

std::vector<std::uint8_t> resize_rgb_bilinear(const std::uint8_t* src, int frames, int sh, int sw, int dh, int dw) {
  if (sh == dh && sw == dw) {
    return std::vector<std::uint8_t>(src, src + std::size_t(frames) * sh * sw * 3u);
  }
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

}

namespace refmod {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_refmod_usage.data(), 1, k_refmod_usage.size(), stdout);
      return 0;
    }
  }

  std::vector<fs::path> refs;
  std::string output, name, concept_type = "generic", description;
  float retention = 1.0f;
  Dtype dtype = Dtype::f32;
  fs::path models_dir, vae_path, audio_vae_path;
  engine::MaskSpec mask_spec{};
  int device = 0;
  int max_frames = 0;
  double max_seconds = 30.0;
  int target_w = 0, target_h = 0;

  for (vk_flags::FlagCursor cur{args, "refmod", 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "ref") {
      refs.emplace_back(parse::path_from_utf8(vk_flags::strip_refmod_ref_modifiers(cur.need(key, eq))));
    } else if (key == "output") {
      output = cur.need(key, eq);
    } else if (key == "name") {
      name = cur.need(key, eq);
    } else if (key == "concept" || key == "concept-type") {
      concept_type = cur.need(key, eq);
    } else if (key == "description") {
      description = cur.need(key, eq);
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "vae" || key == "video-vae") {
      vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "audio-vae") {
      audio_vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "mask") {
      mask_spec = engine::inpaint::parse_mask_spec("--mask", cur.need(key, eq));
    } else if (key == "size") {
      std::tie(target_w, target_h) = vk_flags::parse_size_spec(cur.need(key, eq));
    } else if (key == "frames") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, max_frames) || max_frames <= 0) {
        throw std::runtime_error("refmod: --frames must be a positive integer");
      }
    } else if (key == "max-seconds") {
      const std::string val = cur.need(key, eq);
      max_seconds = parse::positive<double>("--max-seconds", val, val);
    } else if (key == "device") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, device) || device < 0) {
        throw std::runtime_error("refmod: --device must be a non-negative integer");
      }
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (key == "retention") {
      retention = vk_flags::parse_retention_spec(cur.need(key, eq));
    } else if (key == "dtype") {
      const std::string low = parse::ascii_lower(cur.need(key, eq));
      if (low == "f32" || low == "fp32") dtype = Dtype::f32;
      else if (low == "f16" || low == "fp16") dtype = Dtype::f16;
      else if (low == "bf16") dtype = Dtype::bf16;
      else throw std::runtime_error("refmod: --dtype must be f32, f16, or bf16");
    } else if (vk_flags::is_cuda_only_refmod_flag(key)) {
      vk_flags::reject_cuda_only_flag("refmod", key);
    } else {
      throw std::runtime_error("refmod: unknown flag '--" + key + "'");
    }
  }

  if (refs.empty()) throw std::runtime_error("refmod: at least one --ref is required");
  if (output.empty()) throw std::runtime_error("refmod: -o <name|path> is missing");

  const auto roots = parse::model_search_roots(models_dir);
  if (!vae_path.empty()) vae_path = parse::resolve_model(vae_path, "vae", roots, "vae", true, false);
  if (!audio_vae_path.empty()) audio_vae_path = parse::resolve_model(audio_vae_path, "vae", roots, "audio-vae", true, false);

  const auto t0 = std::chrono::steady_clock::now();
  std::optional<vk::Context> ctx;
  std::optional<vk_ops::Kernels> ops;
  std::optional<h3_vae_vk::VideoEncoder> vid_enc;
  std::optional<h3_audio_vae_vk::Encoder> aud_enc;

  auto ensure_gpu = [&]() {
    if (!ctx) {
      ctx.emplace(device);
      ops.emplace(*ctx);
    }
  };

  std::vector<h3_refmod_vk::Item> items;
  int total_tokens = 0;

  for (const fs::path& src : refs) {
    const std::string ext = parse::ascii_lower(src.extension().string());
    if (ext == ".safetensors") {
      Safetensors st(src);
      std::string key;
      if (st.has("latent")) key = "latent";
      else if (st.has("video")) key = "video";
      else if (!st.names().empty()) key = st.names().front();
      else throw std::runtime_error("refmod: " + src.string() + " contains no tensors");

      const TensorView& tv = st.at(key);
      h3_refmod_vk::Item it;
      it.name = name.empty() ? src.stem().string() : name;
      it.concept_type = concept_type;
      it.description = description;
      it.retention = retention;
      it.source = src.filename().string();
      it.latent = read_as<float>(st, key);
      if (tv.shape.size() == 5) {
        it.c = static_cast<int>(tv.shape[1]);
        it.t = static_cast<int>(tv.shape[2]);
        it.h = static_cast<int>(tv.shape[3]);
        it.w = static_cast<int>(tv.shape[4]);
        it.kind = (it.t > 1) ? h3_refmod_vk::Kind::video : h3_refmod_vk::Kind::image;
        total_tokens += it.t * (it.h / 2) * (it.w / 2);
      } else if (tv.shape.size() == 4) {
        it.c = static_cast<int>(tv.shape[0]);
        it.t = static_cast<int>(tv.shape[1]);
        it.h = static_cast<int>(tv.shape[2]);
        it.w = static_cast<int>(tv.shape[3]);
        it.kind = (it.t > 1) ? h3_refmod_vk::Kind::video : h3_refmod_vk::Kind::image;
        total_tokens += it.t * (it.h / 2) * (it.w / 2);
      } else if (tv.shape.size() == 3) {
        it.kind = h3_refmod_vk::Kind::audio;
        it.c = static_cast<int>(tv.shape[0]);
        it.t = static_cast<int>(tv.shape[2]);
        total_tokens += 2 * it.t;
      } else {
        it.kind = h3_refmod_vk::Kind::image;
        it.c = 1;
        it.t = 1;
        it.h = 2;
        it.w = std::max(2, static_cast<int>(it.latent.size() / 2));
        total_tokens += static_cast<int>(it.latent.size());
      }
      items.push_back(std::move(it));
      continue;
    }

    if (is_audio_ext(ext)) {
      if (audio_vae_path.empty()) audio_vae_path = find_audio_vae_default(roots);
      if (audio_vae_path.empty() || !fs::is_regular_file(audio_vae_path)) {
        throw std::runtime_error("refmod: encoding audio '" + src.string() +
                                 "' requires --audio-vae <minimax_h3_audio_vae_fp32.safetensors>");
      }
      ensure_gpu();
      if (!aud_enc) aud_enc = h3_audio_vae_vk::Encoder::load(*ctx, audio_vae_path);
      const engine::Pcm pcm = engine::read_pcm(src);
      const int max_s = std::min(pcm.count, static_cast<int>(std::llround(max_seconds * double(pcm.rate))));
      int steps = 0;
      auto lat = aud_enc->encode_pcm(*ctx, *ops, pcm.samples.data(), max_s, 2, pcm.rate, steps);
      h3_refmod_vk::Item it;
      it.kind = h3_refmod_vk::Kind::audio;
      it.c = aud_enc->config().channels;
      it.t = steps;
      it.sample_rate = aud_enc->config().sample_rate;
      it.name = name.empty() ? src.stem().string() : name;
      it.concept_type = (concept_type == "generic") ? "voice" : concept_type;
      it.description = description;
      it.retention = retention;
      it.source = src.filename().string();
      it.latent = std::move(lat);
      total_tokens += 2 * steps;
      items.push_back(std::move(it));
      continue;
    }

    if (is_image_ext(ext) || is_video_ext(ext)) {
      if (vae_path.empty()) vae_path = find_video_vae_default(roots);
      if (vae_path.empty() || !fs::is_regular_file(vae_path)) {
        throw std::runtime_error("refmod: encoding visual media '" + src.string() +
                                 "' requires --video-vae <minimax_h3_video_vae_*.safetensors>");
      }
      ensure_gpu();
      if (!vid_enc) vid_enc = h3_vae_vk::VideoEncoder::load(*ctx, vae_path);
      const auto media = engine::inpaint::load_canvas(src, max_frames, 24.0);
      const int ratio = vid_enc->config().spatial_ratio;
      const int align = std::max(ratio * 2, 32);
      int dst_w = target_w > 0 ? target_w : media.width;
      int dst_h = target_h > 0 ? target_h : media.height;
      dst_w = std::max(align, (dst_w / align) * align);
      dst_h = std::max(align, (dst_h / align) * align);
      auto rgb = resize_rgb_bilinear(media.frames.data(), media.count, media.height, media.width, dst_h, dst_w);
      if (!mask_spec.empty()) {
        const auto m = engine::inpaint::load_mask(mask_spec, media.count, dst_h, dst_w, 24.0);
        for (std::size_t i = 0; i < m.size(); ++i) {
          const float keep = std::clamp(m[i], 0.0f, 1.0f);
          rgb[i * 3u + 0u] = static_cast<std::uint8_t>(std::lrint(float(rgb[i * 3u + 0u]) * keep));
          rgb[i * 3u + 1u] = static_cast<std::uint8_t>(std::lrint(float(rgb[i * 3u + 1u]) * keep));
          rgb[i * 3u + 2u] = static_cast<std::uint8_t>(std::lrint(float(rgb[i * 3u + 2u]) * keep));
        }
      }
      auto lat = vid_enc->encode_rgb24(*ctx, *ops, rgb.data(), media.count, dst_h, dst_w);
      const int lt = h3_vae_vk::VideoEncoder::latent_frames(media.count, vid_enc->config().clip_length,
                                                            vid_enc->config().token_drop);
      const int lh = dst_h / ratio;
      const int lw = dst_w / ratio;
      h3_refmod_vk::Item it;
      it.kind = (media.count > 1) ? h3_refmod_vk::Kind::video : h3_refmod_vk::Kind::image;
      it.c = vid_enc->config().latent_channels;
      it.t = lt;
      it.h = lh;
      it.w = lw;
      it.name = name.empty() ? src.stem().string() : name;
      it.concept_type = concept_type;
      it.description = description;
      it.retention = retention;
      it.source = src.filename().string();
      it.latent = std::move(lat);
      total_tokens += lt * (lh / 2) * (lw / 2);
      items.push_back(std::move(it));
      continue;
    }

    throw std::runtime_error("refmod: unsupported file extension '" + ext + "' in " + src.string());
  }

  const fs::path dst = resolve_output_path(output, models_dir);
  h3_refmod_vk::save(dst, items, dtype);
  const int ver = items.size() > 1 ? 5 : 4;
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("saved %s (v%d, %zu item%s, %d tokens, %.1f ms)\n", dst.string().c_str(), ver, items.size(),
              items.size() == 1 ? "" : "s", total_tokens, ms);
  return 0;
}
}

}

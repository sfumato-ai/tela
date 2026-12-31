#include "models/magi2/pipeline.h"

#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/common/fit.h"
#include "models/common/refmod.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/cond_media.h"
#include "models/magi2/options.h"
#include "models/magi2/ref_media.h"
#include "models/magi2/schedule.h"
#include "models/qwen35/qwen35.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

fs::path resolve_asset(const fs::path& path, const char* folder, std::span<const parse::ModelRoot> roots,
                       const char* label) {
  if (path.empty()) return {};
  return parse::resolve_model(path, folder, roots, label, true, false);
}

void resolve_extra_vae_assets(engine::Options& opts, std::span<const parse::ModelRoot> roots) {
  for (std::string& entry : opts.extra) {
    const parse::OptionPair pair = parse::split_pair(entry, true);
    const std::string_view key = parse::trim(pair.key);
    const std::string_view val = parse::trim(pair.value);
    if (val.empty()) continue;
    const char* label = nullptr;
    if (key == "video-vae" || key == "vae") label = "video-vae";
    else if (key == "audio-vae" || key == "ear-vae") label = "audio-vae";
    else if (key == "audio-latent-stats" || key == "audio-stats") label = "audio-latent-stats";
    if (label != nullptr) {
      const fs::path resolved = resolve_asset(parse::path_from_utf8(val), "vae", roots, label);
      entry = std::string(key) + "=" + parse::utf8_from_path(resolved);
    }
  }
}

std::vector<float> rgb_u8_to_chw_f32(const std::uint8_t* rgb, int frames, int h, int w) {
  const std::size_t px = checked::mul(std::size_t(h), std::size_t(w));
  std::vector<float> out(checked::mul(std::size_t(frames), checked::mul(std::size_t(3), px)));
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t* src_f = rgb + static_cast<std::size_t>(f) * px * 3u;
    float* dst_f = out.data() + static_cast<std::size_t>(f) * 3u * px;
    for (std::size_t i = 0; i < px; ++i) {
      for (int c = 0; c < 3; ++c) {
        dst_f[static_cast<std::size_t>(c) * px + i] =
            static_cast<float>(src_f[i * 3u + static_cast<std::size_t>(c)]) / 127.5f - 1.0f;
      }
    }
  }
  return out;
}

refmod::Item make_base_item(const engine::RefModSource& src, const engine::RefModBuild& req, refmod::Kind kind) {
  if (!std::isfinite(req.retention)) {
    throw parse::ValidationError("magi2 refmod: retention must be finite", "retention");
  }
  const refmod::Schema& schema = k_magi2_refmod_schema;
  refmod::Item item;
  item.kind = kind;
  item.family = std::string(schema.family);
  item.spatial_patch = schema.spatial_patch;
  item.sample_rate = schema.default_sample_rate;
  item.name = parse::utf8_from_path(src.path.stem());
  item.mode = "encode";
  item.description = req.description;
  item.retention = std::clamp(req.retention, 0.0f, 1.0f);
  item.concept_type =
      req.concept_type.empty() ? (kind == refmod::Kind::audio ? "voice" : "generic") : req.concept_type;
  return item;
}

refmod::Item encode_image_item(const engine::RefModSource& src, const engine::RefModBuild& req,
                               const engine::Picture* mask_pic, wan_vae::Encoder& vae, qwen35::Encoder& qwen,
                               Arena& arena, PinnedUploader& stage, std::size_t vram_cap_bytes, cudaStream_t stream) {
  const refmod::Schema& schema = k_magi2_refmod_schema;
  refmod::Item item = make_base_item(src, req, refmod::Kind::image);
  item.channels = schema.visual_channels;
  item.audio_streams = 1;

  const engine::Picture pic = engine::read_picture(src.path);
  const vae::PreparedRefImage prep = vae::prepare_reference_image(pic.rgb.data(), pic.width, pic.height);

  const std::vector<float> rgb_chw = rgb_u8_to_chw_f32(prep.rgb.data(), 1, prep.height, prep.width);
  const int ref_h = prep.height / k_vae_spatial_stride;
  const int ref_w = prep.width / k_vae_spatial_stride;
  const std::size_t rgb_bytes = rgb_chw.size() * sizeof(float);
  const std::size_t lat_elems =
      checked::mul(std::size_t(schema.visual_channels), checked::mul(std::size_t(ref_h), std::size_t(ref_w)));
  const std::size_t lat_bytes = lat_elems * sizeof(float);
  const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
  const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
  const int enc_tile = pick_wan_encode_tile(prep.height, prep.width, arena.capacity(), o_ws,
                                            [&](int t) { return vae.frame_scratch_bytes(prep.height, prep.width, t); },
                                            vram_cap_bytes);
  const std::size_t vae_ws = vae.frame_scratch_bytes(prep.height, prep.width, enc_tile);
  arena.ensure(checked::add(o_ws, checked::round_up(vae_ws, 256u)));

  auto* d_rgb = reinterpret_cast<float*>(arena.at(0));
  auto* d_lat = reinterpret_cast<float*>(arena.at(o_lat));
  void* d_ws = arena.at(o_ws);
  stage.upload(d_rgb, rgb_chw.data(), rgb_bytes, stream);
  nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
  vae.encode_frame(vctx, d_rgb, prep.height, prep.width, d_lat, stream, enc_tile);

  item.t = 1;
  item.h = ref_h;
  item.w = ref_w;
  item.latent.resize(lat_elems);
  stage.download(item.latent.data(), d_lat, lat_bytes, stream);
  item.source = "image";
  item.source_shape = std::to_string(item.t) + "x" + std::to_string(item.h) + "x" + std::to_string(item.w);

  const qwen35::VisionConfig& vc = qwen.config().vision;
  const auto [hb, wb] = vae::smart_resize_pixels(pic.height, pic.width, vc.patch_size, vc.spatial_merge);
  const int gh = hb / vc.patch_size;
  const int gw = wb / vc.patch_size;
  const qwen35::ImageRef img_ref{pic.rgb.data(), pic.width, pic.height, 0, gh, gw, nullptr};
  qwen35::VisionEncodeResult vres = qwen.encode_vision(std::span<const qwen35::ImageRef>(&img_ref, 1), stream);
  item.vision_rows = vres.rows;
  item.vision_dim = vres.dim;
  item.vision_grid_h = gh;
  item.vision_grid_w = gw;
  item.vision_encoder_id = std::string(schema.vision_encoder_id);
  item.vision_tokens = std::move(vres.tokens);

  if (mask_pic != nullptr) refmod::apply_mask(item, mask_pic->rgb, mask_pic->width, mask_pic->height);
  return item;
}

refmod::Item encode_video_item(const engine::RefModSource& src, const engine::RefModBuild& req,
                               const engine::Picture* mask_pic, wan_vae::Encoder& vae, qwen35::Encoder& qwen,
                               Arena& arena, PinnedUploader& stage, std::size_t vram_cap_bytes, cudaStream_t stream) {
  const refmod::Schema& schema = k_magi2_refmod_schema;
  refmod::Item item = make_base_item(src, req, refmod::Kind::video);
  item.channels = schema.visual_channels;
  item.audio_streams = 1;

  const engine::Clip clip = engine::read_clip(src.path, req.max_frames <= 0 ? 0 : req.max_frames, k_ref_video_fps);
  const double src_fps = (std::isfinite(clip.fps) && clip.fps > 0.0) ? clip.fps : k_ref_video_fps;
  const PreparedRefVideo pv = prepare_reference_video(clip.frames.data(), clip.count, clip.width, clip.height, src_fps);
  const std::vector<float> rgb_tchw = rgb_u8_to_chw_f32(pv.rgb.data(), pv.frames, pv.height, pv.width);
  const int ref_t = 1 + (pv.frames - 1) / k_vae_temporal_stride;
  const int ref_h = pv.height / k_vae_spatial_stride;
  const int ref_w = pv.width / k_vae_spatial_stride;
  const std::size_t rgb_bytes = rgb_tchw.size() * sizeof(float);
  const std::size_t lat_elems =
      checked::mul(std::size_t(schema.visual_channels),
                   checked::mul(std::size_t(ref_t), checked::mul(std::size_t(ref_h), std::size_t(ref_w))));
  const std::size_t lat_bytes = lat_elems * sizeof(float);
  const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
  const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
  const int enc_tile = pick_wan_encode_tile(
      pv.height, pv.width, arena.capacity(), o_ws,
      [&](int t) { return vae.scratch_bytes(pv.frames, pv.height, pv.width, false, t); }, vram_cap_bytes);
  const std::size_t vae_ws = vae.scratch_bytes(pv.frames, pv.height, pv.width, false, enc_tile);
  arena.ensure(checked::add(o_ws, checked::round_up(vae_ws, 256u)));

  auto* d_rgb = reinterpret_cast<float*>(arena.at(0));
  auto* d_lat = reinterpret_cast<float*>(arena.at(o_lat));
  void* d_ws = arena.at(o_ws);
  stage.upload(d_rgb, rgb_tchw.data(), rgb_bytes, stream);
  nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
  vae.encode(vctx, d_rgb, pv.frames, pv.height, pv.width, d_lat, nullptr, stream, enc_tile);

  item.t = ref_t;
  item.h = ref_h;
  item.w = ref_w;
  item.latent.resize(lat_elems);
  stage.download(item.latent.data(), d_lat, lat_bytes, stream);
  item.source = "video";
  item.source_shape = std::to_string(item.t) + "x" + std::to_string(item.h) + "x" + std::to_string(item.w);

  const qwen35::VisionConfig& vc = qwen.config().vision;
  const PreparedQwenVideo qv = prepare_qwen_video(clip.frames.data(), clip.count, clip.width, clip.height, src_fps,
                                                  vc.patch_size, vc.temporal_patch, vc.spatial_merge);
  std::vector<qwen35::ImageRef> qimgs;
  qimgs.reserve(static_cast<std::size_t>(qv.grid_t));
  const std::size_t frame_bytes = checked::mul(checked::mul(std::size_t(qv.width), std::size_t(qv.height)), 3u);
  for (int p = 0; p < qv.grid_t; ++p) {
    const int f0 = p * vc.temporal_patch;
    const int f1 = std::min(f0 + vc.temporal_patch - 1, qv.frames - 1);
    qimgs.push_back(qwen35::ImageRef{qv.rgb.data() + static_cast<std::size_t>(f0) * frame_bytes, qv.width, qv.height,
                                     0, qv.grid_h, qv.grid_w,
                                     qv.rgb.data() + static_cast<std::size_t>(f1) * frame_bytes});
  }
  qwen35::VisionEncodeResult vres = qwen.encode_vision(qimgs, stream);
  item.vision_rows = vres.rows;
  item.vision_dim = vres.dim;
  item.vision_grid_h = qv.grid_h;
  item.vision_grid_w = qv.grid_w;
  item.vision_timestamps = qv.pair_timestamps;
  item.vision_encoder_id = std::string(schema.vision_encoder_id);
  item.vision_tokens = std::move(vres.tokens);

  if (mask_pic != nullptr) refmod::apply_mask(item, mask_pic->rgb, mask_pic->width, mask_pic->height);
  return item;
}

refmod::Item encode_audio_item(const engine::RefModSource& src, const engine::RefModBuild& req,
                               tela::magi2::AudioVae& audio_vae, Arena& arena, PinnedUploader& stage,
                               cudaStream_t stream) {
  const refmod::Schema& schema = k_magi2_refmod_schema;
  refmod::Item item = make_base_item(src, req, refmod::Kind::audio);
  item.channels = schema.audio_channels;
  item.audio_streams = schema.audio_streams;

  const engine::Pcm pcm = engine::read_pcm(src.path);
  const double max_s = (std::isfinite(req.max_seconds) && req.max_seconds > 0.0)
                           ? std::min(req.max_seconds, k_max_ref_clip_seconds)
                           : k_max_ref_clip_seconds;
  const double max_samples_d = std::round(max_s * static_cast<double>(pcm.rate));
  const int use_samples =
      (!std::isfinite(max_samples_d) || max_samples_d >= static_cast<double>(pcm.count))
          ? pcm.count
          : static_cast<int>(std::min<std::int64_t>(
                pcm.count, std::max<std::int64_t>(1, static_cast<std::int64_t>(max_samples_d))));
  const PreparedRefAudio pa = prepare_reference_audio(pcm.samples.data(), use_samples, 2, pcm.rate);

  const int a_steps = audio_vae.config().encode_steps(pa.sample_frames);
  TELA_CHECK(a_steps > 0 && audio_vae.config().latent_dim == schema.audio_channels,
             "magi2 refmod: invalid EAR-VAE encoder latent steps or dim");
  const std::size_t pcm_bytes = pa.stereo_s2.size() * sizeof(float);
  const std::size_t lat_elems =
      checked::mul(static_cast<std::size_t>(a_steps), static_cast<std::size_t>(schema.audio_channels));
  const std::size_t lat_bytes = lat_elems * sizeof(float);
  const std::size_t enc_ws = audio_vae.encode_scratch_bytes(pa.sample_frames);
  const std::size_t o_lat = checked::round_up(pcm_bytes, 256u);
  const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
  arena.ensure(checked::add(o_ws, checked::round_up(enc_ws, 256u)));

  auto* d_pcm = reinterpret_cast<float*>(arena.at(0));
  auto* d_lat = reinterpret_cast<float*>(arena.at(o_lat));
  void* d_ws = arena.at(o_ws);
  stage.upload(d_pcm, pa.stereo_s2.data(), pcm_bytes, stream);
  nn::Ctx actx = nn::Ctx::over(d_ws, enc_ws, stream);
  audio_vae.encode(actx, d_pcm, pa.sample_frames, d_lat, stream);

  std::vector<float> lat_tc(lat_elems);
  stage.download(lat_tc.data(), d_lat, lat_bytes, stream);

  item.t = a_steps;
  item.latent.resize(lat_elems);
  const std::size_t ch = static_cast<std::size_t>(schema.audio_channels);
  const std::size_t t_len = static_cast<std::size_t>(a_steps);
  for (std::size_t c = 0; c < ch; ++c) {
    for (std::size_t ti = 0; ti < t_len; ++ti) {
      item.latent[c * t_len + ti] = lat_tc[ti * ch + c];
    }
  }
  item.source = "audio";
  item.source_shape = std::to_string(item.t);
  return item;
}

}  // namespace

engine::RefModSummary build_refmod(const engine::RefModBuild& req) {
  if (req.sources.empty()) throw parse::ValidationError("refmod: at least one --ref input is required", "ref");
  if (req.sources.size() > refmod::k_max_bundle_members) {
    throw parse::ValidationError("refmod: at most 256 --ref inputs are supported per bundle", "ref");
  }
  if (req.output.empty()) throw parse::ValidationError("refmod: -o <name|path> is missing", "output");

  const auto t0 = Clock::now();
  std::vector<std::string_view> option_views;
  option_views.reserve(req.options.size());
  for (const std::string& entry : req.options) {
    const auto [key, raw_val, has_eq] = parse::split_pair(entry, true);
    (void)raw_val;
    (void)has_eq;
    if (key == "family") continue;
    option_views.push_back(entry);
  }
  engine::Options opts = engine::parse(option_views);
  engine::apply_env_defaults(opts);

  const fs::path explicit_models = opts.has_explicit_models ? opts.models : fs::path{};
  const auto roots = parse::model_search_roots(explicit_models);
  resolve_extra_vae_assets(opts, roots);
  const FamilyExtras extras = parse_extras(opts);
  const fs::path out_path = refmod::resolve_save_path(req.output, explicit_models);

  bool need_visual = false;
  bool need_audio = false;
  for (const engine::RefModSource& src : req.sources) {
    engine::check_file(src.path, "ref");
    if (src.kind == engine::RefModKind::audio) need_audio = true;
    else need_visual = true;
  }

  std::optional<engine::Picture> mask_pic;
  if (!req.mask.empty()) {
    if (!need_visual) {
      throw parse::ValidationError("magi2 refmod: --mask is only supported for image/video refmod inputs", "mask");
    }
    engine::check_file(req.mask, "mask");
    mask_pic = engine::read_picture(req.mask);
  }

  fs::path video_vae_path;
  fs::path text_enc_path;
  fs::path tokenizer_path;
  if (need_visual) {
    if (extras.video_vae.empty()) {
      throw parse::ValidationError("magi2 refmod: --video-vae is required for image/video refmod encoding",
                                   "video-vae");
    }
    if (opts.text_encoder.empty()) {
      throw parse::ValidationError(
          "magi2 refmod: --text-encoder (Qwen3.5 with vision weights) is required for image/video refmod encoding",
          "text_encoder");
    }
    video_vae_path = extras.video_vae;
    text_enc_path = resolve_asset(opts.text_encoder, "text_encoders", roots, "text-encoder");
    tokenizer_path = resolve_asset(opts.tokenizer, "text_encoders", roots, "tokenizer");
  }

  fs::path audio_vae_path;
  fs::path audio_stats_path;
  if (need_audio) {
    if (extras.audio_vae.empty() || extras.audio_latent_stats.empty()) {
      throw parse::ValidationError(
          "magi2 refmod: --audio-vae and --audio-latent-stats are required for audio refmod encoding",
          extras.audio_vae.empty() ? "audio-vae" : "audio-latent-stats");
    }
    audio_vae_path = extras.audio_vae;
    audio_stats_path = extras.audio_latent_stats;
  }

  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  if (opts.device < 0 || opts.device >= dev_count) {
    throw parse::ValidationError("magi2 refmod: invalid CUDA device index " + std::to_string(opts.device), "device");
  }
  const gpu::DeviceGuard dg(opts.device);
  gpu::Stream stream = gpu::Stream::create(true);

  std::unique_ptr<wan_vae::Encoder> wan_enc;
  std::unique_ptr<qwen35::Encoder> qwen_enc;
  std::unique_ptr<tela::magi2::AudioVae> audio_enc;
  Arena arena;

  CodecCleanup<wan_vae::Encoder> wan_guard{nullptr, &arena, stream};
  CodecCleanup<tela::magi2::AudioVae> audio_guard{nullptr, &arena, stream};
  TextEvictGuard qwen_guard{nullptr};

  if (need_visual) {
    wan_enc = wan_vae::Encoder::load(video_vae_path, stream);
    wan_guard.codec = wan_enc.get();
    TELA_CHECK(wan_enc->config().z_dim == k_magi2_refmod_schema.visual_channels,
               "magi2 refmod: Wan2.2 VAE encoder z_dim " + std::to_string(wan_enc->config().z_dim) + " != expected " +
                   std::to_string(k_magi2_refmod_schema.visual_channels));

    qwen35::OpenOptions qopts{};
    qopts.device = opts.device;
    if (opts.vram_budget_bytes > 0u) qopts.vram_budget_bytes = opts.vram_budget_bytes;
    qwen_enc = qwen35::Encoder::open(text_enc_path, tokenizer_path, qopts);
    qwen_guard.enc = qwen_enc.get();
    if (!qwen_enc->has_vision()) {
      throw parse::ValidationError(
          "magi2 refmod: --text-encoder checkpoint has no Qwen3.5 vision tower (model.visual.*)", "text_encoder");
    }
    if (qwen_enc->config().vision.out_hidden != k_magi2_refmod_schema.vision_dim) {
      throw parse::ValidationError(
          "magi2 refmod: Qwen3.5 vision out_hidden " + std::to_string(qwen_enc->config().vision.out_hidden) +
              " != expected " + std::to_string(k_magi2_refmod_schema.vision_dim),
          "text_encoder");
    }
  }

  if (need_audio) {
    audio_enc = tela::magi2::AudioVae::load_encoder(audio_vae_path, audio_stats_path, stream);
    audio_guard.codec = audio_enc.get();
  }

  PinnedUploader stage("magi2_refmod_stage");
  std::vector<refmod::Item> items;
  items.reserve(req.sources.size());
  int total_tokens = 0;
  for (const engine::RefModSource& src : req.sources) {
    refmod::Item item = [&]() -> refmod::Item {
      switch (src.kind) {
        case engine::RefModKind::image:
          return encode_image_item(src, req, mask_pic ? &*mask_pic : nullptr, *wan_enc, *qwen_enc, arena, stage,
                                   opts.vram_budget_bytes, stream);
        case engine::RefModKind::video:
          return encode_video_item(src, req, mask_pic ? &*mask_pic : nullptr, *wan_enc, *qwen_enc, arena, stage,
                                   opts.vram_budget_bytes, stream);
        case engine::RefModKind::audio:
          return encode_audio_item(src, req, *audio_enc, arena, stage, stream);
      }
      throw parse::ValidationError("magi2 refmod: unknown source kind", "ref");
    }();
    if (req.sources.size() == 1 && !req.name.empty()) item.name = req.name;
    total_tokens += item.token_count();
    items.push_back(std::move(item));
  }
  gpu::sync_download(stream);

  const std::string bundle_name = req.name.empty() ? parse::utf8_from_path(out_path.stem()) : req.name;
  refmod::save(out_path, items, k_magi2_refmod_schema, bundle_name, req.dtype);

  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  const int fmt = items.size() == 1 ? 4 : 5;
  log("refmod", std::format("saved {} format=v{} items={} tokens={} dtype={} ms={:.1f}",
                            parse::utf8_from_path(out_path), fmt, items.size(), total_tokens, dtype_name(req.dtype),
                            elapsed_ms));
  return {out_path, fmt, static_cast<int>(items.size()), total_tokens, req.dtype, elapsed_ms};
}

}  // namespace tela::models::magi2

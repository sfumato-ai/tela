#include "models/magi2/decode.h"

#include "core/capacity.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "gpu/memory_plan.h"
#include "models/common/observer.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/schedule.h"
#include "models/magi2/stitch.h"
#include "models/magi2/vram_plan.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2::decode {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr int k_rgb_channels = 3;

std::optional<float> validate_segment_metadata(const Safetensors& st, std::size_t idx) {
  if (const auto fam_it = st.metadata().find("family"); fam_it != st.metadata().end() && !fam_it->second.empty()) {
    if (parse::ascii_lower(parse::trim(fam_it->second)) != "magi2") {
      throw parse::ValidationError(
          "magi2 decode: segment " + std::to_string(idx) + " has incompatible family '" + fam_it->second + "'",
          "inputs");
    }
  }
  if (const auto it = st.metadata().find("tela"); it != st.metadata().end() && !it->second.empty()) {
    try {
      const nlohmann::json j = parse::json_checked(it->second, std::size_t(4) << 20);
      if (j.is_object()) {
        if (const auto fi = j.find("family"); fi != j.end() && fi->is_string()) {
          const std::string f = fi->get<std::string>();
          if (!f.empty() && parse::ascii_lower(parse::trim(f)) != "magi2") {
            throw parse::ValidationError(
                "magi2 decode: segment " + std::to_string(idx) + " has incompatible family '" + f + "'", "inputs");
          }
        }
      }
    } catch (const parse::ValidationError&) {
      throw;
    } catch (...) {
    }
  }
  return read_metadata_fps(st);
}

void check_decode_cancel(const std::atomic<bool>* cancel_flag) {
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
    throw model::CancelledError("render cancelled");
  }
}

}  // namespace

VaeCleanup::~VaeCleanup() noexcept {
  if (!active) return;
  if (stream != nullptr) gpu::drain_teardown(stream);
  if (turbo_vae && *turbo_vae) {
    try { (*turbo_vae)->free_vram(stream); } catch (...) {}
    turbo_vae->reset();
  }
  if (audio_vae && *audio_vae) {
    try { (*audio_vae)->free_vram(stream); } catch (...) {}
    audio_vae->reset();
  }
  if (codec_arena) codec_arena->release();
  if (lat_arena) lat_arena->release();
}

VideoFrames video_latent(tela::magi2::TurboVAED& vae, const float* d_vid_lat, int lat_t, int lat_h, int lat_w,
                         int tail, Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream,
                         const std::atomic<bool>* cancel_flag, int tile_px, std::size_t vram_cap_bytes) {
  TELA_CHECK(lat_t > 0 && lat_h > 0 && lat_w > 0 && tail >= 0, "magi2::decode::video_latent: invalid dimensions");
  check_decode_cancel(cancel_flag);
  const auto& config = vae.config();
  const int height = lat_h * config.spatial_compression_ratio;
  const int width = lat_w * config.spatial_compression_ratio;
  const int dec_frames = tela::magi2::TurboVAED::output_frames(lat_t);
  const std::size_t hw = checked::mul(std::size_t(height), std::size_t(width));
  const std::size_t frame_rgb_bytes = checked::mul(std::size_t(k_rgb_channels), hw);

  const int max_chunk_frames = std::min(
      dec_frames,
      tela::magi2::turbo_vaed_max_keep_frames(config.first_chunk_size, config.step_size,
                                              config.temporal_compression_ratio));
  const std::size_t chunk_u8_bytes = checked::mul(std::size_t(max_chunk_frames), frame_rgb_bytes);
  int eff_tile = tile_px;
  if (eff_tile <= 0) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const std::size_t avail = vram::usable_bytes(dev, codec_arena.capacity(), vram_cap_bytes, chunk_u8_bytes);
    eff_tile = vram::pick_spatial_tile(height, width, avail, wan_vae::k_spatial_tile_candidates,
                                       [&](int t) { return vae.streaming_scratch_bytes(lat_h, lat_w, t); });
  }
  const std::size_t ws_bytes = vae.streaming_scratch_bytes(lat_h, lat_w, eff_tile);
  const std::size_t o_u8 = checked::round_up(ws_bytes, k_vram_align_bytes);
  codec_arena.ensure(checked::add(o_u8, checked::round_up(chunk_u8_bytes, k_vram_align_bytes)));
  auto* d_chunk_u8 = reinterpret_cast<std::uint8_t*>(codec_arena.at(o_u8));

  const int total_frames = dec_frames + tail;
  const std::size_t total_frame_bytes = checked::mul(std::size_t(total_frames), frame_rgb_bytes);
  gpu::require_host_memory(total_frame_bytes, "magi2 decoded video frames");

  VideoFrames out{};
  out.frame_count = total_frames;
  out.width = width;
  out.height = height;
  out.frames.resize(total_frame_bytes);

  int decoded_frames = 0;
  auto on_chunk = [&](const tela::magi2::DecodeChunk& chunk) {
    check_decode_cancel(cancel_flag);
    TELA_CHECK(chunk.rgb_tchw_dev != nullptr && chunk.frame_begin == decoded_frames && chunk.frame_count > 0 &&
                   chunk.frame_count <= max_chunk_frames && chunk.frame_begin + chunk.frame_count <= dec_frames,
               "magi2::decode::video_latent: chunk frame range out of bounds");
    tela::magi2::ops::f32_tchw_to_u8_thwc(chunk.rgb_tchw_dev, d_chunk_u8, chunk.frame_count, height, width, stream);
    const std::size_t chunk_bytes = checked::mul(std::size_t(chunk.frame_count), frame_rgb_bytes);
    std::uint8_t* dst = out.frames.data() + checked::mul(std::size_t(chunk.frame_begin), frame_rgb_bytes);
    stage.download(dst, d_chunk_u8, chunk_bytes, stream);
    decoded_frames += chunk.frame_count;
    check_decode_cancel(cancel_flag);
  };

  nn::Ctx dctx = nn::Ctx::over(codec_arena.at(0), ws_bytes, stream);
  vae.decode_streaming(dctx, d_vid_lat, lat_t, lat_h, lat_w, on_chunk, stream, eff_tile);
  TELA_CHECK(decoded_frames == dec_frames, "magi2::decode::video_latent: incomplete frame decode");

  for (int extra = 0; extra < tail; ++extra) {
    const std::byte* last = reinterpret_cast<const std::byte*>(
        out.frames.data() + static_cast<std::size_t>(dec_frames - 1) * frame_rgb_bytes);
    std::byte* dst = reinterpret_cast<std::byte*>(
        out.frames.data() + static_cast<std::size_t>(dec_frames + extra) * frame_rgb_bytes);
    std::memcpy(dst, last, frame_rgb_bytes);
  }
  return out;
}

std::vector<float> audio_latent(tela::magi2::AudioVae& vae, const float* d_aud_lat, int n_audio,
                                Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream,
                                const std::atomic<bool>* cancel_flag, std::size_t vram_cap_bytes) {
  check_decode_cancel(cancel_flag);
  const int samples = vae.config().output_samples(n_audio);
  const std::size_t out_floats = checked::mul(std::size_t(2), std::size_t(samples));
  const std::size_t out_bytes = checked::mul(out_floats, sizeof(float));
  const std::size_t ws_bytes = vae.scratch_bytes(n_audio);
  const std::size_t o_ws = checked::round_up(out_bytes, k_vram_align_bytes);
  const std::size_t need_vram = checked::add(o_ws, checked::round_up(ws_bytes, k_vram_align_bytes));
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const std::size_t usable_vram = vram::usable_bytes(dev, codec_arena.capacity(), vram_cap_bytes, 0);
  TELA_CHECK(need_vram <= usable_vram,
             "magi2::decode::audio_latent: requires " + std::to_string(need_vram >> 20) + " MiB VRAM, only " +
                 std::to_string(usable_vram >> 20) + " MiB usable");
  gpu::require_host_memory(checked::mul(std::size_t(2), out_bytes), "magi2 decoded audio pcm");
  codec_arena.ensure(need_vram);

  auto* d_stereo = reinterpret_cast<float*>(codec_arena.at(0));
  void* d_ws = codec_arena.at(o_ws);
  nn::Ctx actx = nn::Ctx::over(d_ws, ws_bytes, stream);
  vae.decode(actx, d_aud_lat, n_audio, d_stereo, stream);
  std::vector<float> planar(out_floats);
  stage.download(planar.data(), d_stereo, out_bytes, stream);
  check_decode_cancel(cancel_flag);

  std::vector<float> interleaved(out_floats);
  for (int i = 0; i < samples; ++i) {
    interleaved[static_cast<std::size_t>(i) * 2u + 0u] = planar[static_cast<std::size_t>(i)];
    interleaved[static_cast<std::size_t>(i) * 2u + 1u] = planar[static_cast<std::size_t>(samples + i)];
  }
  return interleaved;
}

OutputKind classify_output(const fs::path& output) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(output.extension()));
  switch (engine::classify_media_extension(ext)) {
    case engine::MediaKind::latent: return OutputKind::latent;
    case engine::MediaKind::image: return OutputKind::image;
    case engine::MediaKind::video: return OutputKind::video;
    case engine::MediaKind::unknown: break;
  }
  throw parse::ValidationError(
      "magi2 decode: unsupported output extension '" + ext +
          "' (expected .mp4/.mov/.mkv/.webm/.avi, .png/.jpg/.webp/.bmp, or .safetensors)",
      "output");
}

namespace {

int probe_video_channels(const fs::path& turbo_vae_path) {
  const int fallback = tela::magi2::TurboVAEDConfig{}.latent_channels;
  if (turbo_vae_path.empty()) return fallback;
  const Safetensors vae_st(turbo_vae_path);
  if (!tela::magi2::is_turbo_vaed_checkpoint(vae_st)) return fallback;
  return tela::magi2::TurboVAEDConfig::load(vae_st, turbo_vae_path).latent_channels;
}

LatentSegment read_segment(const Safetensors& st, std::size_t idx, int expected_video_channels,
                           int expected_audio_channels) {
  if (!st.has("video")) {
    throw parse::ValidationError("magi2 decode: segment " + std::to_string(idx) + " is missing required 'video' tensor",
                                 "inputs");
  }
  const TensorView& vtv = st.at("video");
  const bool bad_v_ch = (expected_video_channels > 0) ? (vtv.shape.size() != 4u || vtv.shape[0] != expected_video_channels)
                                                      : (vtv.shape.size() != 4u || vtv.shape[0] < 1);
  if (vtv.dtype != Dtype::f32 || bad_v_ch || vtv.shape[1] < 1 || vtv.shape[2] < 1 || vtv.shape[3] < 1) {
    const std::string ch_str = expected_video_channels > 0 ? std::to_string(expected_video_channels) : "C";
    throw parse::ValidationError("magi2 decode: segment " + std::to_string(idx) + " 'video' tensor must be F32 [" +
                                     ch_str + ", T, H, W] with T,H,W >= 1",
                                 "inputs");
  }
  LatentSegment seg{};
  seg.video_channels = checked::narrow<int>(vtv.shape[0]);
  seg.t = checked::narrow<int>(vtv.shape[1]);
  seg.h = checked::narrow<int>(vtv.shape[2]);
  seg.w = checked::narrow<int>(vtv.shape[3]);
  const std::size_t vid_elems =
      checked::mul(checked::mul(static_cast<std::size_t>(seg.video_channels), static_cast<std::size_t>(seg.t)),
                   checked::mul(static_cast<std::size_t>(seg.h), static_cast<std::size_t>(seg.w)));
  const std::size_t vid_bytes = checked::mul(vid_elems, sizeof(float));
  if (vtv.bytes != vid_bytes) {
    throw parse::ValidationError("magi2 decode: segment " + std::to_string(idx) + " 'video' tensor byte size mismatch",
                                 "inputs");
  }
  seg.video.resize(vid_elems);
  std::memcpy(seg.video.data(), vtv.data, vid_bytes);

  if (st.has("audio")) {
    const TensorView& atv = st.at("audio");
    const bool ok_3d =
        (atv.shape.size() == 3u && atv.shape[0] == 1 && atv.shape[1] >= 1 &&
         (expected_audio_channels > 0 ? atv.shape[2] == expected_audio_channels : atv.shape[2] >= 1));
    const bool ok_2d =
        (atv.shape.size() == 2u && atv.shape[0] >= 1 &&
         (expected_audio_channels > 0 ? atv.shape[1] == expected_audio_channels : atv.shape[1] >= 1));
    if (atv.dtype != Dtype::f32 || (!ok_3d && !ok_2d)) {
      const std::string ch_str = expected_audio_channels > 0 ? std::to_string(expected_audio_channels) : "C";
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(idx) + " 'audio' tensor must be F32 [1, A, " +
                                       ch_str + "] or [A, " + ch_str + "] with A >= 1",
                                   "inputs");
    }
    seg.audio_t = checked::narrow<int>(ok_3d ? atv.shape[1] : atv.shape[0]);
    seg.audio_channels = checked::narrow<int>(ok_3d ? atv.shape[2] : atv.shape[1]);
    const std::size_t aud_elems =
        checked::mul(static_cast<std::size_t>(seg.audio_t), static_cast<std::size_t>(seg.audio_channels));
    const std::size_t aud_bytes = checked::mul(aud_elems, sizeof(float));
    if (atv.bytes != aud_bytes) {
      throw parse::ValidationError("magi2 decode: segment " + std::to_string(idx) + " 'audio' tensor byte size mismatch",
                                   "inputs");
    }
    seg.audio.resize(aud_elems);
    std::memcpy(seg.audio.data(), atv.data, aud_bytes);
  }
  return seg;
}

}  // namespace

engine::DecodeSummary latents(const engine::DecodeBuild& req) {
  const auto t0 = Clock::now();
  if (req.inputs.empty()) {
    throw parse::ValidationError("magi2 decode: at least one latent .safetensors input is required", "inputs");
  }
  if (req.inputs.size() > static_cast<std::size_t>(k_max_stitch_segments)) {
    throw parse::ValidationError("magi2 decode: at most 256 latent segments are supported", "inputs");
  }
  if (req.output.empty()) {
    throw parse::ValidationError("magi2 decode: -o <output> is required", "output");
  }
  if (req.inputs[0].overlap_frames >= 0) {
    throw parse::ValidationError("magi2 decode: :overlap= is only valid on segments after the first", "overlap");
  }

  const OutputKind out_kind = classify_output(req.output);
  if (out_kind == OutputKind::video) engine::validate_video_encode(req.video_encode);

  std::vector<std::string_view> opt_views(req.options.begin(), req.options.end());
  const engine::Options opts = engine::parse_with_auto_preset(opt_views, {}, false);
  const FamilyExtras extras = parse_extras(opts);
  int expected_video_channels = 0;
  int expected_audio_channels = 0;
  if (out_kind != OutputKind::latent) {
    if (extras.turbo_vae.empty()) {
      throw parse::ValidationError("magi2 decode: --turbo-vae is required", "turbo-vae");
    }
    engine::check_file(extras.turbo_vae, "turbo-vae");
    expected_video_channels = probe_video_channels(extras.turbo_vae);
    if (!extras.audio_vae.empty()) {
      engine::check_file(extras.audio_vae, "audio-vae");
      engine::check_file(extras.audio_latent_stats, "audio-latent-stats");
      expected_audio_channels = tela::magi2::AudioVaeConfig{}.latent_dim;
    }
  }

  std::vector<LatentSegment> segments;
  segments.reserve(req.inputs.size());
  std::vector<int> join_overlaps;
  if (req.inputs.size() > 1u) join_overlaps.reserve(req.inputs.size() - 1u);

  float fps = 25.0f;
  const std::optional<float> explicit_fps = extras.has_explicit_fps ? std::optional<float>(extras.fps) : std::nullopt;
  for (std::size_t i = 0; i < req.inputs.size(); ++i) {
    engine::check_file(req.inputs[i].path, "decode");
    const Safetensors st(req.inputs[i].path);
    const std::optional<float> meta_fps = validate_segment_metadata(st, i);
    LatentSegment seg = read_segment(st, i, expected_video_channels, expected_audio_channels);
    if (i == 0u) {
      fps = resolve_decode_fps(explicit_fps, st, seg.t, seg.audio_t);
    } else if (!explicit_fps.has_value()) {
      if (meta_fps.has_value() && *meta_fps != fps) {
        throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " fps (" +
                                         std::to_string(*meta_fps) + ") disagrees with segment 0 fps (" +
                                         std::to_string(fps) + ")",
                                     "fps");
      }
      if (!meta_fps.has_value() && seg.audio_t > 0) {
        const float inferred = resolve_decode_fps(std::nullopt, st, seg.t, seg.audio_t);
        if (inferred != fps) {
          throw parse::ValidationError("magi2 decode: segment " + std::to_string(i) + " audio rate implies fps " +
                                           std::to_string(inferred) + ", mismatching segment 0 fps " +
                                           std::to_string(fps),
                                       "fps");
        }
      }
    }
    segments.push_back(std::move(seg));
    if (i > 0u) join_overlaps.push_back(req.inputs[i].overlap_frames);
  }

  const StitchedLatents stitched = stitch_segments(segments, join_overlaps, static_cast<double>(fps));
  segments.clear();
  segments.shrink_to_fit();

  const int lat_t = stitched.data.t;
  const int lat_h = stitched.data.h;
  const int lat_w = stitched.data.w;
  const int n_audio = stitched.data.audio_t;
  const bool has_audio = (n_audio > 0 && !stitched.data.audio.empty());

  if (out_kind == OutputKind::image && lat_t != 1) {
    throw parse::ValidationError(
        "magi2 decode: multi-frame latent (T > 1) requires a video output (.mp4/.mov/.mkv/.webm/.avi) or .safetensors",
        "output");
  }
  if (out_kind == OutputKind::latent) {
    if (!req.output.parent_path().empty()) fs::create_directories(req.output.parent_path());
    std::vector<std::pair<std::string, TensorView>> views;
    views.emplace_back(
        "video", TensorView{Dtype::f32,
                            {stitched.data.video_channels, lat_t, lat_h, lat_w},
                            reinterpret_cast<const std::byte*>(stitched.data.video.data()),
                            stitched.data.video.size() * sizeof(float)});
    if (has_audio) {
      views.emplace_back(
          "audio", TensorView{Dtype::f32,
                              {1, n_audio, stitched.data.audio_channels},
                              reinterpret_cast<const std::byte*>(stitched.data.audio.data()),
                              stitched.data.audio.size() * sizeof(float)});
    }
    const std::string fps_str = (fps == 12.5f) ? "12.5" : (fps == 16.0f) ? "16" : (fps == 20.0f) ? "20" : "25";
    const std::string tela_meta =
        nlohmann::json{{"family", "magi2"},
                       {"fps", fps},
                       {"options", nlohmann::json::array({"fps=" + fps_str})}}
            .dump();
    const std::array<std::pair<std::string, std::string>, 3> meta = {
        {{"family", "magi2"}, {"fps", fps_str}, {"tela", tela_meta}}};
    write_safetensors(req.output, views, meta);
    const int out_frames = tela::magi2::TurboVAED::output_frames(lat_t) + (lat_t > 1 ? tail_frames(fps) : 0);
    const double elapsed = engine::elapsed_ms(t0);
    return engine::DecodeSummary{
        .path = req.output,
        .family = "magi2",
        .width = lat_w * k_vae_spatial_stride,
        .height = lat_h * k_vae_spatial_stride,
        .frames = out_frames,
        .fps = static_cast<double>(fps),
        .segments = static_cast<int>(req.inputs.size()),
        .overlap_frames = stitched.video_overlaps,
        .has_audio = has_audio,
        .latent_only = true,
        .decode_ms = 0.0,
        .elapsed_ms = elapsed,
    };
  }

  if (out_kind == OutputKind::video) {
    engine::require_media_tool("ffmpeg", "decode -o " + parse::utf8_from_path(req.output));
  }

  const bool decode_audio = (out_kind == OutputKind::video && has_audio && !extras.audio_vae.empty());

  if (!os::has_cuda_driver()) {
    throw std::runtime_error("magi2 decode: no CUDA driver found");
  }
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    throw std::runtime_error("magi2 decode: no CUDA devices available");
  }
  if (opts.device < 0 || opts.device >= dev_count) {
    throw parse::ValidationError("magi2 decode: device " + std::to_string(opts.device) + " out of range (0.." +
                                     std::to_string(dev_count - 1) + ")",
                                 "device");
  }
  const os::ScopedRamBudget ram_guard(opts.ram_budget_bytes, opts.has_explicit_ram_budget);

  if (!req.output.parent_path().empty()) fs::create_directories(req.output.parent_path());

  const std::size_t vid_bytes = checked::mul(stitched.data.video.size(), sizeof(float));
  const std::size_t aud_bytes = decode_audio ? checked::mul(stitched.data.audio.size(), sizeof(float)) : 0u;

  VideoFrames video{};
  std::vector<float> audio_pcm;
  double decode_ms = 0.0;
  {
    const gpu::DeviceGuard dg(opts.device);
    gpu::Stream stream = gpu::Stream::create(true);
    Arena lat_arena;
    Arena codec_arena;
    std::unique_ptr<tela::magi2::TurboVAED> tvae;
    std::unique_ptr<tela::magi2::AudioVae> avae;
    VaeCleanup cleanup{stream, &tvae, &avae, &codec_arena, &lat_arena};

    PinnedUploader stage("magi2_decode_stage", PinnedUploader::k_min_slot_bytes);
    const std::size_t o_aud = checked::round_up(vid_bytes, 256u);
    lat_arena.ensure(checked::add(o_aud, checked::round_up(aud_bytes, 256u)));
    auto* d_vid_lat = reinterpret_cast<float*>(lat_arena.at(0));
    auto* d_aud_lat = decode_audio ? reinterpret_cast<float*>(lat_arena.at(o_aud)) : nullptr;

    stage.upload(d_vid_lat, stitched.data.video.data(), vid_bytes, stream);
    if (decode_audio) stage.upload(d_aud_lat, stitched.data.audio.data(), aud_bytes, stream);

    const auto d0 = Clock::now();
    check_decode_cancel(req.cancel);
    tvae = tela::magi2::TurboVAED::load(extras.turbo_vae, stream);
    if (stitched.data.video_channels != tvae->config().latent_channels) {
      throw parse::ValidationError("magi2 decode: 'video' channels (" + std::to_string(stitched.data.video_channels) +
                                       ") != TurboVAED latent_channels (" +
                                       std::to_string(tvae->config().latent_channels) + ")",
                                   "inputs");
    }
    check_decode_cancel(req.cancel);
    const int tail = (out_kind == OutputKind::image) ? 0 : tail_frames(fps);
    video = video_latent(*tvae, d_vid_lat, lat_t, lat_h, lat_w, tail, codec_arena, stage, stream, req.cancel, 0,
                         opts.vram_budget_bytes);
    tvae->free_vram(stream);
    tvae.reset();
    codec_arena.release();

    if (decode_audio) {
      check_decode_cancel(req.cancel);
      avae = tela::magi2::AudioVae::load(extras.audio_vae, extras.audio_latent_stats, stream);
      if (stitched.data.audio_channels != avae->config().latent_dim) {
        throw parse::ValidationError("magi2 decode: 'audio' channels (" +
                                         std::to_string(stitched.data.audio_channels) + ") != AudioVae latent_dim (" +
                                         std::to_string(avae->config().latent_dim) + ")",
                                     "inputs");
      }
      check_decode_cancel(req.cancel);
      audio_pcm = audio_latent(*avae, d_aud_lat, n_audio, codec_arena, stage, stream, req.cancel,
                               opts.vram_budget_bytes);
      avae->free_vram(stream);
      avae.reset();
      codec_arena.release();
    }
    decode_ms = engine::elapsed_ms(d0);
    lat_arena.release();
    cleanup.dismiss();
  }

  if (out_kind == OutputKind::image) {
    check_decode_cancel(req.cancel);
    tela_outputs out{};
    out.frames = video.frames.data();
    out.frame_count = video.frame_count;
    out.width = video.width;
    out.height = video.height;
    engine::write_image(out, req.output);
  } else {
    check_decode_cancel(req.cancel);
    engine::VideoWriter writer(req.output, engine::VideoWriterOptions{.encode = req.video_encode, .cancel = req.cancel});
    engine::VideoAudioSource audio_src{};
    if (!audio_pcm.empty()) {
      audio_src.kind = engine::AudioSourceKind::pcm_f32;
      audio_src.pcm = engine::AudioSpan{audio_pcm.data(), static_cast<int>(audio_pcm.size() / 2u),
                                        tela::magi2::AudioVae::k_sample_rate};
    }
    writer.open(video.width, video.height, video.frame_count, static_cast<double>(fps), audio_src);
    const std::size_t frame_bytes =
        checked::mul(checked::mul(std::size_t(video.width), std::size_t(video.height)), std::size_t(3));
    for (int f = 0; f < video.frame_count; ++f) {
      check_decode_cancel(req.cancel);
      writer.write_frame(video.frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    }
    writer.finish();
  }

  const bool wrote_audio = !audio_pcm.empty();
  const double elapsed = engine::elapsed_ms(t0);
  log("decode", "saved " + parse::utf8_from_path(req.output) + " size=" + std::to_string(video.width) + "x" +
                    std::to_string(video.height) + " frames=" + std::to_string(video.frame_count) +
                    " segments=" + std::to_string(req.inputs.size()) + " audio=" + (wrote_audio ? "yes" : "no"));
  return engine::DecodeSummary{
      .path = req.output,
      .family = "magi2",
      .width = video.width,
      .height = video.height,
      .frames = video.frame_count,
      .fps = static_cast<double>(fps),
      .segments = static_cast<int>(req.inputs.size()),
      .overlap_frames = stitched.video_overlaps,
      .has_audio = wrote_audio,
      .latent_only = false,
      .decode_ms = decode_ms,
      .elapsed_ms = elapsed,
  };
}

}  // namespace tela::models::magi2::decode

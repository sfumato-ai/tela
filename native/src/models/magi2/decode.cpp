#include "models/magi2/decode.h"

#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/magi2/options.h"
#include "models/magi2/schedule.h"
#include "nn/ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
constexpr std::size_t k_arena_align_bytes = 256u;

void ensure_capacity(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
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
                         int tail, Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream) {
  TELA_CHECK(lat_t > 0 && lat_h > 0 && lat_w > 0 && tail >= 0, "magi2::decode::video_latent: invalid dimensions");
  const auto& config = vae.config();
  const int height = lat_h * config.spatial_compression_ratio;
  const int width = lat_w * config.spatial_compression_ratio;
  const int dec_frames = tela::magi2::TurboVAED::output_frames(lat_t);
  const std::size_t hw = checked::mul(std::size_t(height), std::size_t(width));
  const std::size_t frame_rgb_floats = checked::mul(std::size_t(k_rgb_channels), hw);
  const std::size_t ws_bytes = vae.streaming_scratch_bytes(lat_h, lat_w);
  ensure_capacity(codec_arena, checked::round_up(ws_bytes, k_arena_align_bytes));

  const int max_chunk_frames = std::min(
      dec_frames,
      tela::magi2::turbo_vaed_max_keep_frames(config.first_chunk_size, config.step_size,
                                              config.temporal_compression_ratio));
  std::vector<float> chunk_host(checked::mul(std::size_t(max_chunk_frames), frame_rgb_floats));

  const int total_frames = dec_frames + tail;
  VideoFrames out{};
  out.frame_count = total_frames;
  out.width = width;
  out.height = height;
  out.frames.resize(checked::mul(std::size_t(total_frames), frame_rgb_floats));

  int decoded_frames = 0;
  auto on_chunk = [&](const tela::magi2::DecodeChunk& chunk) {
    TELA_CHECK(chunk.rgb_tchw_dev != nullptr && chunk.frame_begin == decoded_frames && chunk.frame_count > 0 &&
                   chunk.frame_count <= max_chunk_frames && chunk.frame_begin + chunk.frame_count <= dec_frames,
               "magi2::decode::video_latent: chunk frame range out of bounds");
    const std::size_t chunk_floats = checked::mul(std::size_t(chunk.frame_count), frame_rgb_floats);
    const std::size_t chunk_bytes = checked::mul(chunk_floats, sizeof(float));
    stage.download(chunk_host.data(), chunk.rgb_tchw_dev, chunk_bytes, stream);
    for (int f = 0; f < chunk.frame_count; ++f) {
      const float* src_frame = chunk_host.data() + static_cast<std::size_t>(f) * frame_rgb_floats;
      std::uint8_t* dst_frame = out.frames.data() + static_cast<std::size_t>(chunk.frame_begin + f) * frame_rgb_floats;
      for (std::size_t i = 0; i < hw; ++i) {
        for (int c = 0; c < k_rgb_channels; ++c) {
          const float v = std::clamp(src_frame[static_cast<std::size_t>(c) * hw + i] * 0.5f + 0.5f, 0.0f, 1.0f);
          dst_frame[i * std::size_t(k_rgb_channels) + static_cast<std::size_t>(c)] =
              static_cast<std::uint8_t>(std::lround(v * 255.0f));
        }
      }
    }
    decoded_frames += chunk.frame_count;
  };

  nn::Ctx dctx = nn::Ctx::over(codec_arena.at(0), ws_bytes, stream);
  vae.decode_streaming(dctx, d_vid_lat, lat_t, lat_h, lat_w, on_chunk, stream);
  TELA_CHECK(decoded_frames == dec_frames, "magi2::decode::video_latent: incomplete frame decode");

  for (int extra = 0; extra < tail; ++extra) {
    const std::byte* last = reinterpret_cast<const std::byte*>(
        out.frames.data() + static_cast<std::size_t>(dec_frames - 1) * frame_rgb_floats);
    std::byte* dst = reinterpret_cast<std::byte*>(
        out.frames.data() + static_cast<std::size_t>(dec_frames + extra) * frame_rgb_floats);
    std::memcpy(dst, last, frame_rgb_floats);
  }
  return out;
}

std::vector<float> audio_latent(tela::magi2::AudioVae& vae, const float* d_aud_lat, int n_audio,
                                Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream) {
  const int samples = vae.config().output_samples(n_audio);
  const std::size_t out_floats = checked::mul(std::size_t(2), std::size_t(samples));
  const std::size_t out_bytes = checked::mul(out_floats, sizeof(float));
  const std::size_t ws_bytes = vae.scratch_bytes(n_audio);
  const std::size_t o_ws = checked::round_up(out_bytes, 256u);
  ensure_capacity(codec_arena, checked::add(o_ws, checked::round_up(ws_bytes, 256u)));

  auto* d_stereo = reinterpret_cast<float*>(codec_arena.at(0));
  void* d_ws = codec_arena.at(o_ws);
  nn::Ctx actx = nn::Ctx::over(d_ws, ws_bytes, stream);
  vae.decode(actx, d_aud_lat, n_audio, d_stereo, stream);
  std::vector<float> planar(out_floats);
  stage.download(planar.data(), d_stereo, out_bytes, stream);

  std::vector<float> interleaved(out_floats);
  for (int i = 0; i < samples; ++i) {
    interleaved[static_cast<std::size_t>(i) * 2u + 0u] = planar[static_cast<std::size_t>(i)];
    interleaved[static_cast<std::size_t>(i) * 2u + 1u] = planar[static_cast<std::size_t>(samples + i)];
  }
  return interleaved;
}

OutputKind classify_output(const fs::path& output) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(output.extension()));
  if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp") return OutputKind::image;
  if (ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".webm" || ext == ".avi") return OutputKind::video;
  throw parse::ValidationError(
      "magi2 decode: unsupported output extension '" + ext +
          "' (expected .mp4/.mov/.mkv/.webm/.avi or .png/.jpg/.webp)",
      "output");
}

engine::DecodeSummary latents(const engine::DecodeBuild& req) {
  const auto t0 = Clock::now();
  if (req.inputs.empty()) {
    throw parse::ValidationError("magi2 decode: at least one latent .safetensors input is required", "inputs");
  }
  if (req.inputs.size() != 1u) {
    throw parse::ValidationError("magi2 decode: multi-segment latent stitching is not yet supported", "inputs");
  }
  if (req.output.empty()) {
    throw parse::ValidationError("magi2 decode: -o <output> is required", "output");
  }
  if (req.inputs[0].overlap_frames >= 0) {
    throw parse::ValidationError("magi2 decode: :overlap= is not supported", "overlap");
  }

  const OutputKind out_kind = classify_output(req.output);
  if (out_kind == OutputKind::video) engine::validate_video_encode(req.video_encode);

  std::vector<std::string_view> opt_views(req.options.begin(), req.options.end());
  const engine::Options opts = engine::parse_with_auto_preset(opt_views, {}, false);
  const FamilyExtras extras = parse_extras(opts);
  if (extras.turbo_vae.empty()) {
    throw parse::ValidationError("magi2 decode: --turbo-vae is required", "turbo-vae");
  }
  engine::check_file(extras.turbo_vae, "turbo-vae");
  if (!extras.audio_vae.empty()) {
    engine::check_file(extras.audio_vae, "audio-vae");
    engine::check_file(extras.audio_latent_stats, "audio-latent-stats");
  }

  engine::check_file(req.inputs[0].path, "decode");
  const Safetensors st(req.inputs[0].path);
  if (!st.has("video")) {
    throw parse::ValidationError("magi2 decode: latent file is missing required 'video' tensor", "inputs");
  }
  const TensorView& vtv = st.at("video");
  if (vtv.dtype != Dtype::f32 || vtv.shape.size() != 4u || vtv.shape[0] != 48 || vtv.shape[1] < 1 ||
      vtv.shape[2] < 1 || vtv.shape[3] < 1) {
    throw parse::ValidationError("magi2 decode: 'video' tensor must be F32 [48, T, H, W] with T,H,W >= 1", "inputs");
  }
  const int lat_t = checked::narrow<int>(vtv.shape[1]);
  const int lat_h = checked::narrow<int>(vtv.shape[2]);
  const int lat_w = checked::narrow<int>(vtv.shape[3]);
  const std::size_t vid_elems =
      checked::mul(checked::mul(std::size_t(48), std::size_t(lat_t)), checked::mul(std::size_t(lat_h), std::size_t(lat_w)));
  const std::size_t vid_bytes = checked::mul(vid_elems, sizeof(float));
  if (vtv.bytes != vid_bytes) {
    throw parse::ValidationError("magi2 decode: 'video' tensor byte size mismatch", "inputs");
  }

  int n_audio = 0;
  const TensorView* atv = nullptr;
  if (st.has("audio")) {
    atv = &st.at("audio");
    const bool ok_3d = (atv->shape.size() == 3u && atv->shape[0] == 1 && atv->shape[1] >= 1 && atv->shape[2] == 64);
    const bool ok_2d = (atv->shape.size() == 2u && atv->shape[0] >= 1 && atv->shape[1] == 64);
    if (atv->dtype != Dtype::f32 || (!ok_3d && !ok_2d)) {
      throw parse::ValidationError("magi2 decode: 'audio' tensor must be F32 [1, A, 64] or [A, 64] with A >= 1",
                                   "inputs");
    }
    n_audio = checked::narrow<int>(ok_3d ? atv->shape[1] : atv->shape[0]);
    const std::size_t aud_bytes = checked::mul(checked::mul(std::size_t(n_audio), std::size_t(64)), sizeof(float));
    if (atv->bytes != aud_bytes) {
      throw parse::ValidationError("magi2 decode: 'audio' tensor byte size mismatch", "inputs");
    }
  }

  if (out_kind == OutputKind::image && lat_t != 1) {
    throw parse::ValidationError(
        "magi2 decode: multi-frame latent (T > 1) requires a video output (.mp4/.mov/.mkv/.webm/.avi)", "output");
  }
  if (out_kind == OutputKind::video) {
    engine::require_media_tool("ffmpeg", "decode -o " + parse::utf8_from_path(req.output));
  }

  const std::optional<float> explicit_fps = extras.has_explicit_fps ? std::optional<float>(extras.fps) : std::nullopt;
  const float fps = resolve_decode_fps(explicit_fps, st, lat_t, n_audio);
  const bool decode_audio = (out_kind == OutputKind::video && atv != nullptr && !extras.audio_vae.empty());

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

  VideoFrames video{};
  std::vector<float> audio_pcm;
  double decode_ms = 0.0;
  {
    const gpu::DeviceGuard dg(opts.device);
    gpu::Stream stream = gpu::Stream::create(false);
    Arena lat_arena;
    Arena codec_arena;
    std::unique_ptr<tela::magi2::TurboVAED> tvae;
    std::unique_ptr<tela::magi2::AudioVae> avae;
    VaeCleanup cleanup{stream, &tvae, &avae, &codec_arena, &lat_arena};

    PinnedUploader stage("magi2_decode_stage");
    const std::size_t aud_bytes = decode_audio ? atv->bytes : 0u;
    const std::size_t o_aud = checked::round_up(vid_bytes, 256u);
    ensure_capacity(lat_arena, checked::add(o_aud, checked::round_up(aud_bytes, 256u)));
    auto* d_vid_lat = reinterpret_cast<float*>(lat_arena.at(0));
    auto* d_aud_lat = decode_audio ? reinterpret_cast<float*>(lat_arena.at(o_aud)) : nullptr;

    stage.upload(d_vid_lat, vtv.data, vid_bytes, stream);
    if (decode_audio) stage.upload(d_aud_lat, atv->data, aud_bytes, stream);

    const auto d0 = Clock::now();
    tvae = tela::magi2::TurboVAED::load(extras.turbo_vae, stream);
    const int tail = (out_kind == OutputKind::image) ? 0 : tail_frames(fps);
    video = video_latent(*tvae, d_vid_lat, lat_t, lat_h, lat_w, tail, codec_arena, stage, stream);
    tvae->free_vram(stream);
    tvae.reset();
    codec_arena.release();

    if (decode_audio) {
      avae = tela::magi2::AudioVae::load(extras.audio_vae, extras.audio_latent_stats, stream);
      audio_pcm = audio_latent(*avae, d_aud_lat, n_audio, codec_arena, stage, stream);
      avae->free_vram(stream);
      avae.reset();
      codec_arena.release();
    }
    decode_ms = engine::elapsed_ms(d0);
    lat_arena.release();
    cleanup.dismiss();
  }

  if (out_kind == OutputKind::image) {
    tela_outputs out{};
    out.frames = video.frames.data();
    out.frame_count = video.frame_count;
    out.width = video.width;
    out.height = video.height;
    engine::write_image(out, req.output);
  } else {
    engine::VideoWriter writer(req.output, engine::VideoWriterOptions{.encode = req.video_encode});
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
      writer.write_frame(video.frames.data() + static_cast<std::size_t>(f) * frame_bytes);
    }
    writer.finish();
  }

  const bool wrote_audio = !audio_pcm.empty();
  const double elapsed = engine::elapsed_ms(t0);
  log("decode", "saved " + parse::utf8_from_path(req.output) + " size=" + std::to_string(video.width) + "x" +
                    std::to_string(video.height) + " frames=" + std::to_string(video.frame_count) +
                    " audio=" + (wrote_audio ? "yes" : "no"));
  return engine::DecodeSummary{
      .path = req.output,
      .family = "magi2",
      .width = video.width,
      .height = video.height,
      .frames = video.frame_count,
      .segments = 1,
      .overlap_frames = {},
      .has_audio = wrote_audio,
      .latent_only = false,
      .decode_ms = decode_ms,
      .elapsed_ms = elapsed,
  };
}

}  // namespace tela::models::magi2::decode

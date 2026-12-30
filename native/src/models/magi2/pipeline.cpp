#include "models/magi2/pipeline.h"

#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "lora/lora.h"
#include "models/common/checkpoint.h"
#include "models/common/fit.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/quant_policy.h"
#include "models/magi2/quantize.h"
#include "models/magi2/schedule.h"
#include "models/magi2/turbo_vaed.h"
#include "models/qwen35/qwen35.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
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
using engine::elapsed_ms;
using engine::emit_progress;

struct FamilyExtras {
  fs::path video_vae;
  fs::path turbo_vae;
  fs::path audio_vae;
  fs::path audio_latent_stats;
  fs::path dit_config;
  fs::path first_frame;
  float shift = 7.0f;
  float audio_shift = 3.0f;
  float fps = 25.0f;
  float seconds = 5.0f;
  std::string resolution;
  std::string aspect_ratio;
  bool has_explicit_fps = false;
  bool has_explicit_seconds = false;
  bool enable_tier1 = true;
  bool spark = false;
  float spark_topk = 0.25f;
};

constexpr std::array<engine::OptionDef, 15> k_family_options = {{
    {"video-vae", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"turbo-vae", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"audio-vae", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"audio-latent-stats", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"dit-config", engine::OptionKind::host_path, engine::HttpMode::deny},
    {"first-frame", engine::OptionKind::media_input, engine::HttpMode::upload_only, engine::OptionRole::first_frame},
    {"shift", engine::OptionKind::number, engine::HttpMode::allow},
    {"audio-shift", engine::OptionKind::number, engine::HttpMode::allow},
    {"fps", engine::OptionKind::number, engine::HttpMode::allow},
    {"seconds", engine::OptionKind::number, engine::HttpMode::allow},
    {"resolution", engine::OptionKind::text, engine::HttpMode::allow},
    {"aspect-ratio", engine::OptionKind::text, engine::HttpMode::allow},
    {"tier1", engine::OptionKind::flag, engine::HttpMode::allow},
    {"spark", engine::OptionKind::flag, engine::HttpMode::allow},
    {"spark-topk", engine::OptionKind::number, engine::HttpMode::allow},
}};

FamilyExtras parse_extras(const engine::Options& opts) {
  FamilyExtras ex{};
  for (const std::string& raw : opts.extra) {
    const parse::OptionPair pair = parse::split_pair(raw, true);
    const std::string_view key = parse::trim(pair.key);
    const std::string_view val = parse::trim(pair.value);
    if (key == "video-vae" || key == "vae") {
      ex.video_vae = parse::path_from_utf8(val);
    } else if (key == "turbo-vae" || key == "turbo-vaed") {
      ex.turbo_vae = parse::path_from_utf8(val);
    } else if (key == "audio-vae" || key == "ear-vae") {
      ex.audio_vae = parse::path_from_utf8(val);
    } else if (key == "audio-latent-stats" || key == "audio-stats") {
      ex.audio_latent_stats = parse::path_from_utf8(val);
    } else if (key == "dit-config") {
      ex.dit_config = parse::path_from_utf8(val);
    } else if (key == "first-frame") {
      parse_optional_media_path(key, val, ex.first_frame);
    } else if (key == "shift") {
      ex.shift = parse::number<float>("shift", val, val);
    } else if (key == "audio-shift") {
      ex.audio_shift = parse::number<float>("audio-shift", val, val);
    } else if (key == "fps") {
      ex.fps = parse::number<float>("fps", val, val);
      ex.has_explicit_fps = true;
    } else if (key == "seconds" || key == "duration") {
      ex.seconds = parse::number<float>("seconds", val, val);
      ex.has_explicit_seconds = true;
    } else if (key == "resolution") {
      ex.resolution = std::string(val);
    } else if (key == "aspect-ratio") {
      ex.aspect_ratio = std::string(val);
    } else if (key == "tier1") {
      ex.enable_tier1 = parse::toggle("tier1", val);
    } else if (key == "spark") {
      ex.spark = parse::toggle("spark", val);
    } else if (key == "spark-topk") {
      ex.spark_topk = parse::number<float>("spark-topk", val, val);
    } else {
      throw parse::ValidationError("magi2: unknown option '" + std::string(key) + "'", std::string(key));
    }
  }
  if (!std::isfinite(ex.spark_topk) || ex.spark_topk <= 0.0f || ex.spark_topk > 1.0f) {
    throw parse::ValidationError("magi2: spark-topk must be in (0, 1]", "spark-topk");
  }
  if (!std::isfinite(ex.shift) || ex.shift <= 0.0f) {
    throw parse::ValidationError("magi2: shift must be positive and finite", "shift");
  }
  if (!std::isfinite(ex.audio_shift) || ex.audio_shift <= 0.0f) {
    throw parse::ValidationError("magi2: audio-shift must be positive and finite", "audio-shift");
  }
  if (ex.fps != 12.5f && ex.fps != 25.0f) {
    throw parse::ValidationError("magi2: fps must be 12.5 or 25.0", "fps");
  }
  if (!std::isfinite(ex.seconds) || ex.seconds <= 0.0f) {
    throw parse::ValidationError("magi2: seconds must be positive and finite", "seconds");
  }
  if (!ex.resolution.empty() || !ex.aspect_ratio.empty()) {
    const std::string res = ex.resolution.empty() ? "540p" : ex.resolution;
    const std::string asp = ex.aspect_ratio.empty() ? "16:9" : ex.aspect_ratio;
    if (!lookup_preset_size(res, asp).has_value()) {
      throw parse::ValidationError("magi2: unsupported resolution/aspect-ratio preset (" + res + ", " + asp + ")",
                                   "resolution");
    }
  }
  if (!ex.audio_latent_stats.empty()) {
    (void)validate_audio_latent_stats(ex.audio_latent_stats);
  }
  if (ex.audio_vae.empty() != ex.audio_latent_stats.empty()) {
    throw parse::ValidationError(
        "magi2: --audio-vae and --audio-latent-stats must be provided together",
        ex.audio_vae.empty() ? "audio-vae" : "audio-latent-stats");
  }
  return ex;
}

engine::ModelSpec make_model_spec(const Config& cfg) noexcept {
  engine::ModelSpec s{};
  s.family = "magi2";
  s.total_blocks = cfg.num_layers;
  s.spatial_multiple = k_vae_spatial_stride;
  s.latent_channels = cfg.video_in_channels;
  s.default_fps = 25.0f;
  s.supports_video = true;
  s.supports_audio = true;
  s.requires_prompt = true;
  s.is_upscaler = false;
  s.supports_image = true;
  s.supports_controlnet = false;
  s.supports_dials = false;
  s.supports_prompt_refs = true;
  s.supports_spectral_trace = false;
  return s;
}

std::optional<engine::ModelSpec> probe_st(const Safetensors& ckpt) {
  if (!is_magi2_checkpoint(ckpt)) return std::nullopt;
  const Config cfg = Config::load(ckpt);
  return make_model_spec(cfg);
}

std::optional<engine::ModelSpec> probe_any_meta(const checkpoint::Meta& meta) {
  if (const Safetensors* st = checkpoint::as_safetensors(meta)) {
    return probe_st(*st);
  }
  if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
    const auto& f = gm->file;
    if (!f.contains("block.layers.0.mhc_attn.proj.weight") || !f.contains("pre_adapter.video_embedder.weight")) {
      return std::nullopt;
    }
    return make_model_spec(Config::magi2_482b());
  }
  return std::nullopt;
}

void validate_options(const engine::Options& opts) {
  (void)parse_extras(opts);
  if (opts.steps < 0) throw parse::ValidationError("magi2: steps must be >= 0", "steps");
  if (!opts.quantize_profile.empty() && !parse_quant_profile(opts.quantize_profile).has_value()) {
    throw parse::ValidationError("magi2: unknown quantize_profile '" + opts.quantize_profile + "'", "quantize_profile");
  }
}

void run_quantize(const engine::Options& opts, const fs::path& out, engine::StreamHandle stream,
                  tela_progress_fn, void*) {
  if (!opts.loras.empty()) {
    throw parse::ValidationError("magi2 quantize: --lora baking is not yet supported", "lora");
  }
  const FamilyExtras ex = parse_extras(opts);
  QuantizeOptions qopts{};
  qopts.device = opts.device;
  qopts.config_json = ex.dit_config;
  if (!opts.quantize_profile.empty()) {
    const auto parsed = parse_quant_profile(opts.quantize_profile);
    if (!parsed.has_value()) {
      throw parse::ValidationError("magi2 quantize: invalid profile '" + opts.quantize_profile + "'",
                                   "quantize_profile");
    }
    qopts.profile = *parsed;
  } else {
    qopts.profile =
        (opts.quantize_format == linear::Format::nvfp4) ? QuantProfile::dynamic_nvfp4 : QuantProfile::int8_convrot;
  }
  (void)quantize_checkpoint(opts.checkpoint, out, qopts, stream);
}

std::vector<float> sample_standard_normal(std::size_t count, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uni(1e-12, 1.0);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 2) {
    const double u1 = uni(rng);
    const double u2 = uni(rng);
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * std::numbers::pi * u2;
    out[i] = static_cast<float>(r * std::cos(theta));
    if (i + 1 < count) out[i + 1] = static_cast<float>(r * std::sin(theta));
  }
  return out;
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path text_encoder_path;
  fs::path tokenizer_path;
  FamilyExtras extras{};
  std::vector<lora::File> loras;
  std::optional<std::size_t> vram_budget;
  std::optional<std::size_t> host_pin_budget;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool strict_fastpath = false;
  bool is_decode = true;
  int default_steps = 16;
  gpu::Profile profile{};
  Config cfg{};
};

void prepare_arena(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
}

struct DecodedVideo {
  std::vector<std::uint8_t> frames;
  int frame_count = 0;
  int width = 0;
  int height = 0;
};

DecodedVideo decode_video_latent(tela::magi2::TurboVAED& vae, const float* d_vid_lat, int lat_t, int lat_h, int lat_w,
                                 int tail, Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream) {
  const int height = lat_h * k_vae_spatial_stride;
  const int width = lat_w * k_vae_spatial_stride;
  const int dec_frames = tela::magi2::TurboVAED::output_frames(lat_t);
  const std::size_t hw = checked::mul(std::size_t(height), std::size_t(width));
  const std::size_t out_floats = checked::mul(checked::mul(std::size_t(dec_frames), std::size_t(3)), hw);
  const std::size_t out_bytes = checked::mul(out_floats, sizeof(float));
  const std::size_t ws_bytes = vae.scratch_bytes(lat_t, lat_h, lat_w);
  const std::size_t o_ws = checked::round_up(out_bytes, 256u);
  prepare_arena(codec_arena, checked::add(o_ws, checked::round_up(ws_bytes, 256u)));

  auto* d_rgb_tchw = reinterpret_cast<float*>(codec_arena.at(0));
  void* d_ws = codec_arena.at(o_ws);
  nn::Ctx dctx = nn::Ctx::over(d_ws, ws_bytes, stream);
  vae.decode(dctx, d_vid_lat, lat_t, lat_h, lat_w, d_rgb_tchw, stream);
  std::vector<float> rgb_tchw(out_floats);
  stage.download(rgb_tchw.data(), d_rgb_tchw, out_bytes, stream);

  const int total_frames = dec_frames + tail;
  DecodedVideo out{};
  out.frame_count = total_frames;
  out.width = width;
  out.height = height;
  out.frames.resize(checked::mul(checked::mul(std::size_t(total_frames), hw), std::size_t(3)));
  for (int f = 0; f < dec_frames; ++f) {
    const float* src_f = rgb_tchw.data() + static_cast<std::size_t>(f) * 3u * hw;
    std::uint8_t* dst_f = out.frames.data() + static_cast<std::size_t>(f) * hw * 3u;
    for (std::size_t i = 0; i < hw; ++i) {
      for (int c = 0; c < 3; ++c) {
        const float v = std::clamp(src_f[static_cast<std::size_t>(c) * hw + i] * 0.5f + 0.5f, 0.0f, 1.0f);
        dst_f[i * 3u + static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
      }
    }
  }
  for (int extra = 0; extra < tail; ++extra) {
    const std::byte* last = reinterpret_cast<const std::byte*>(out.frames.data() +
                                                               static_cast<std::size_t>(dec_frames - 1) * hw * 3u);
    std::byte* dst = reinterpret_cast<std::byte*>(out.frames.data() +
                                                  static_cast<std::size_t>(dec_frames + extra) * hw * 3u);
    std::memcpy(dst, last, hw * 3u);
  }
  return out;
}

std::vector<float> decode_audio_latent(tela::magi2::AudioVae& vae, const float* d_aud_lat, int n_audio,
                                       Arena& codec_arena, PinnedUploader& stage, cudaStream_t stream) {
  const int samples = vae.config().output_samples(n_audio);
  const std::size_t out_floats = checked::mul(std::size_t(2), std::size_t(samples));
  const std::size_t out_bytes = checked::mul(out_floats, sizeof(float));
  const std::size_t ws_bytes = vae.scratch_bytes(n_audio);
  const std::size_t o_ws = checked::round_up(out_bytes, 256u);
  prepare_arena(codec_arena, checked::add(o_ws, checked::round_up(ws_bytes, 256u)));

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

enum class DecodeOutKind : std::uint8_t { image, video };

DecodeOutKind classify_decode_output(const fs::path& output) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(output.extension()));
  if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp") return DecodeOutKind::image;
  if (ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".webm" || ext == ".avi") return DecodeOutKind::video;
  throw parse::ValidationError(
      "magi2 decode: unsupported output extension '" + ext +
          "' (expected .mp4/.mov/.mkv/.webm/.avi or .png/.jpg/.webp)",
      "output");
}

float resolve_decode_fps(const FamilyExtras& extras, const Safetensors& st, int lat_t, int n_audio) {
  if (extras.has_explicit_fps) return extras.fps;
  if (const auto it = st.metadata().find("tela"); it != st.metadata().end() && !it->second.empty()) {
    try {
      const nlohmann::json j = parse::json_checked(it->second, std::size_t(4) << 20);
      if (j.is_object() && j.contains("options") && j["options"].is_array()) {
        for (const auto& item : j["options"]) {
          if (!item.is_string()) continue;
          const parse::OptionPair p = parse::split_pair(item.get<std::string>(), true);
          if (parse::trim(p.key) != "fps") continue;
          const float v = parse::number<float>("fps", p.value, parse::trim(p.value));
          if (v == 12.5f || v == 25.0f) return v;
        }
      }
    } catch (...) {
    }
  }
  if (n_audio > 0) {
    const double frames = static_cast<double>(1 + k_vae_temporal_stride * (lat_t - 1));
    return (static_cast<double>(n_audio) / frames > 2.5) ? 12.5f : 25.0f;
  }
  return 25.0f;
}

engine::DecodeSummary decode_latents(const engine::DecodeBuild& req) {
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

  const DecodeOutKind out_kind = classify_decode_output(req.output);
  if (out_kind == DecodeOutKind::video) engine::validate_video_encode(req.video_encode);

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
  const int lat_t = static_cast<int>(vtv.shape[1]);
  const int lat_h = static_cast<int>(vtv.shape[2]);
  const int lat_w = static_cast<int>(vtv.shape[3]);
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
    n_audio = static_cast<int>(ok_3d ? atv->shape[1] : atv->shape[0]);
    const std::size_t aud_bytes = checked::mul(checked::mul(std::size_t(n_audio), std::size_t(64)), sizeof(float));
    if (atv->bytes != aud_bytes) {
      throw parse::ValidationError("magi2 decode: 'audio' tensor byte size mismatch", "inputs");
    }
  }

  if (out_kind == DecodeOutKind::image && lat_t != 1) {
    throw parse::ValidationError(
        "magi2 decode: multi-frame latent (T > 1) requires a video output (.mp4/.mov/.mkv/.webm/.avi)", "output");
  }
  if (out_kind == DecodeOutKind::video) {
    engine::require_media_tool("ffmpeg", "decode -o " + parse::utf8_from_path(req.output));
  }

  const float fps = resolve_decode_fps(extras, st, lat_t, n_audio);
  const bool decode_audio = (atv != nullptr && !extras.audio_vae.empty());

  if (!os::has_cuda_driver()) {
    throw std::runtime_error("magi2 decode: no CUDA driver found");
  }
  const os::ScopedRamBudget ram_guard(opts.ram_budget_bytes, opts.has_explicit_ram_budget);

  if (!req.output.parent_path().empty()) fs::create_directories(req.output.parent_path());

  DecodedVideo video{};
  std::vector<float> audio_pcm;
  double decode_ms = 0.0;
  {
    const gpu::DeviceGuard dg(opts.device);
    gpu::Stream stream = gpu::Stream::create(false);
    Arena lat_arena;
    Arena codec_arena;
    std::unique_ptr<tela::magi2::TurboVAED> tvae;
    std::unique_ptr<tela::magi2::AudioVae> avae;
    struct DecodeCleanup {
      cudaStream_t s = nullptr;
      std::unique_ptr<tela::magi2::TurboVAED>* tv = nullptr;
      std::unique_ptr<tela::magi2::AudioVae>* av = nullptr;
      Arena* ca = nullptr;
      Arena* la = nullptr;
      ~DecodeCleanup() noexcept {
        if (s != nullptr) gpu::drain_teardown(s);
        if (tv && *tv) {
          try { (*tv)->free_vram(s); } catch (...) {}
          tv->reset();
        }
        if (av && *av) {
          try { (*av)->free_vram(s); } catch (...) {}
          av->reset();
        }
        if (ca) ca->release();
        if (la) la->release();
      }
    } cleanup{stream, &tvae, &avae, &codec_arena, &lat_arena};

    PinnedUploader stage("magi2_decode_stage");
    const std::size_t aud_bytes = decode_audio ? atv->bytes : 0u;
    const std::size_t o_aud = checked::round_up(vid_bytes, 256u);
    prepare_arena(lat_arena, checked::add(o_aud, checked::round_up(aud_bytes, 256u)));
    auto* d_vid_lat = reinterpret_cast<float*>(lat_arena.at(0));
    auto* d_aud_lat = decode_audio ? reinterpret_cast<float*>(lat_arena.at(o_aud)) : nullptr;

    stage.upload(d_vid_lat, vtv.data, vid_bytes, stream);
    if (decode_audio) stage.upload(d_aud_lat, atv->data, aud_bytes, stream);

    const auto d0 = Clock::now();
    tvae = tela::magi2::TurboVAED::load(extras.turbo_vae, stream);
    const int tail = (out_kind == DecodeOutKind::image) ? 0 : tail_frames(fps);
    video = decode_video_latent(*tvae, d_vid_lat, lat_t, lat_h, lat_w, tail, codec_arena, stage, stream);
    tvae->free_vram(stream);
    tvae.reset();
    codec_arena.release();

    if (decode_audio) {
      avae = tela::magi2::AudioVae::load(extras.audio_vae, extras.audio_latent_stats, stream);
      audio_pcm = decode_audio_latent(*avae, d_aud_lat, n_audio, codec_arena, stage, stream);
      avae->free_vram(stream);
      avae.reset();
      codec_arena.release();
    }
    decode_ms = engine::elapsed_ms(d0);
  }

  if (out_kind == DecodeOutKind::image) {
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

class Magi2Pipeline final : public engine::Pipeline {
 public:
  Magi2Pipeline() = default;
  ~Magi2Pipeline() noexcept override { release_vram_impl(nullptr); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec s = make_model_spec(cfg_);
    if (is_ready_) s.default_fps = extras_.fps;
    return s;
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "magi2";
    m.model = ckpt_path_.empty() ? "magi2" : parse::utf8_from_path(ckpt_path_.filename());
    switch (dit_.is_loaded() ? dit_.weights().quant_summary().moe_w13_format : WeightFormat::bf16) {
      case WeightFormat::bf16: m.quant = "bf16"; break;
      case WeightFormat::int8_convrot: m.quant = "int8"; break;
      case WeightFormat::asym_w4a8_int8: m.quant = "w4a8"; break;
      case WeightFormat::nvfp4: m.quant = "nvfp4"; break;
      case WeightFormat::fp8_e4m3: m.quant = "fp8"; break;
      case WeightFormat::exl3: m.quant = "exl3"; break;
    }
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
  }

  void set_progress_tracker(engine::ProgressBands* tracker) noexcept override { progress_bands_ = tracker; }

  std::size_t vram_mapped_bytes() const noexcept override {
    std::size_t total = dit_.vram_bytes() + step_arena_.capacity() + codec_arena_.capacity();
    if (text_enc_) total += text_enc_->vram_bytes();
    if (turbo_vae_) total += turbo_vae_->vram_bytes();
    if (audio_vae_) total += audio_vae_->vram_bytes();
    return total;
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    if (!dit_.is_loaded()) return st;
    const PieceSummary ps = dit_.weights().summary();
    st.host_resident_bytes = ps.tier1_bytes;
    st.spill_bytes = ps.tier2_bytes;
    if (ps.tier1_partial_pin) st.degraded_reason = "magi2_tier1_partial_pin";
    return st;
  }

  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                 tela_progress_fn, void*) override {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (opts.device < 0 || opts.device >= dev_count) {
      throw parse::ValidationError("magi2: invalid CUDA device index " + std::to_string(opts.device), "device");
    }

    ConfigurePlan plan{};
    plan.device = opts.device;
    plan.ckpt_path = opts.checkpoint;
    plan.text_encoder_path = opts.text_encoder;
    plan.tokenizer_path = opts.tokenizer;
    plan.extras = parse_extras(opts);
    plan.loras = opts.loras;
    plan.vram_budget = resolve_optional_budget(opts.vram_budget_bytes);
    plan.host_pin_budget = resolve_optional_budget(opts.ram_budget_bytes);
    plan.cuda_graph = opts.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.strict_fastpath = opts.is_strict_fastpath || perf::strict_fastpath();
    plan.is_decode = opts.is_decode;
    plan.default_steps = (opts.steps > 0) ? opts.steps : 16;
    plan.profile = profile;

    if (plan.ckpt_path.empty()) {
      throw parse::ValidationError("magi2: checkpoint path is required", "checkpoint");
    }
    if (plan.is_decode) {
      if (!plan.extras.turbo_vae.empty()) engine::check_file(plan.extras.turbo_vae, "turbo-vae");
      if (!plan.extras.audio_vae.empty()) engine::check_file(plan.extras.audio_vae, "audio-vae");
      if (!plan.extras.audio_latent_stats.empty()) {
        engine::check_file(plan.extras.audio_latent_stats, "audio-latent-stats");
      }
    }

    const checkpoint::Meta probed = checkpoint::probe(plan.ckpt_path);
    if (const Safetensors* st = checkpoint::as_safetensors(probed)) {
      plan.cfg = Config::load(*st, nullptr, plan.extras.dit_config);
    } else {
      plan.cfg = plan.extras.dit_config.empty() ? Config::magi2_482b() : Config::load_json(plan.extras.dit_config);
      validate(plan.cfg);
    }

    if (!plan.loras.empty()) {
      bool any_fold = false;
      std::vector<lora::File> check_loras = plan.loras;
      for (lora::File& f : check_loras) {
        if (f.apply == lora::Apply::fold) any_fold = true;
        f.apply = lora::Apply::branch;
      }
      if (any_fold) log("magi2", "LoRA :fold requested; running as runtime :branch on MAGI-2");
      (void)lora::open(check_loras, lora_linears(plan.cfg), lora_key_ops());
    }

    const bool same_ckpt =
        is_ready_ && plan.ckpt_path == ckpt_path_ && plan.device == device_ && plan.extras.dit_config == extras_.dit_config;
    const bool same_budget =
        plan.vram_budget == vram_budget_ && plan.host_pin_budget == host_pin_budget_ &&
        plan.extras.enable_tier1 == extras_.enable_tier1 && !is_parked_;

    if (!same_ckpt) {
      plan.action = WeightAction::reload;
    } else if (!same_budget) {
      plan.action = WeightAction::rebudget;
    } else {
      plan.action = WeightAction::keep;
    }

    const bool loras_changed = !is_ready_ || is_parked_ || plan.loras != loras_;

    if (plan.action == WeightAction::reload) {
      const gpu::DeviceGuard dg(plan.device);
      release_vram_impl(stream);
      is_ready_ = false;
      try {
        WeightLoadOptions lo{};
        lo.device = plan.device;
        lo.vram_budget_bytes = plan.vram_budget;
        lo.vram_work_reserve_bytes = std::size_t(6) << 30;
        lo.host_pin_budget_bytes = plan.host_pin_budget;
        lo.enable_tier1 = plan.extras.enable_tier1;
        lo.config_json = plan.extras.dit_config;
        dit_.load(plan.ckpt_path, lo, plan.profile, stream);
        if (plan.strict_fastpath && dit_.weights().summary().tier1_partial_pin) {
          throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
        }
        dit_.set_cuda_graph(plan.cuda_graph);
        dit_.set_cancel_flag(cancel_flag_);
        dit_.set_loras(plan.loras, stream);
      } catch (...) {
        dit_.release_all();
        is_ready_ = false;
        throw;
      }
    } else {
      const bool did_rebudget = (plan.action == WeightAction::rebudget);
      if (did_rebudget) {
        (void)dit_.rebudget(plan.vram_budget, stream);
        if (plan.strict_fastpath && dit_.weights().summary().tier1_partial_pin) {
          (void)dit_.rebudget(vram_budget_, stream);
          throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
        }
      }
      if (loras_changed) {
        try {
          dit_.set_loras(plan.loras, stream);
        } catch (...) {
          if (did_rebudget) (void)dit_.rebudget(vram_budget_, stream);
          throw;
        }
      }
      if (plan.text_encoder_path != text_encoder_path_ || plan.tokenizer_path != tokenizer_path_ ||
          plan.device != device_ || plan.vram_budget != vram_budget_) {
        if (text_enc_) text_enc_->evict();
        text_enc_.reset();
      }
      dit_.set_cuda_graph(plan.cuda_graph);
      dit_.set_cancel_flag(cancel_flag_);
    }

    device_ = plan.device;
    ckpt_path_ = std::move(plan.ckpt_path);
    text_encoder_path_ = std::move(plan.text_encoder_path);
    tokenizer_path_ = std::move(plan.tokenizer_path);
    extras_ = std::move(plan.extras);
    loras_ = std::move(plan.loras);
    vram_budget_ = plan.vram_budget;
    host_pin_budget_ = plan.host_pin_budget;
    cuda_graph_ = plan.cuda_graph;
    strict_fastpath_ = plan.strict_fastpath;
    is_decode_ = plan.is_decode;
    default_steps_ = plan.default_steps;
    profile_ = plan.profile;
    cfg_ = plan.cfg;
    is_parked_ = false;
    is_ready_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    TELA_CHECK(is_ready_ && dit_.is_loaded(), "magi2: render called before configure");
    throw_if_cancelled(cancel_flag_);
    if ((in.guides != nullptr && in.guide_count > 0) || (in.guide != nullptr && in.guide_frames > 0)) {
      throw parse::ValidationError(
          "magi2: video references (--guide / video --ref) are not yet supported; use --ref <image> for R2V or "
          "--first-frame <image> for I2V",
          "ref");
    }
    if ((in.audio_refs != nullptr && in.audio_ref_count > 0) || (in.audio != nullptr && in.audio_samples > 0)) {
      throw parse::ValidationError("magi2: audio references (--audio <file>) are not yet supported", "audio");
    }
    const gpu::DeviceGuard dg(device_);

    const auto t_restore0 = Clock::now();
    if (is_parked_) {
      (void)dit_.rebudget(vram_budget_, stream);
      if (strict_fastpath_ && dit_.weights().summary().tier1_partial_pin) {
        throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover on restore");
      }
      if (!loras_.empty()) dit_.set_loras(loras_, stream);
      is_parked_ = false;
    }
    const double restore_ms = elapsed_ms(t_restore0);

    RequestOptions req{};
    req.fps = extras_.fps;
    req.seconds = extras_.seconds;
    req.shift = extras_.shift;
    req.audio_shift = extras_.audio_shift;
    req.steps = default_steps_;
    req.seed = in.seed;
    if (in.width > 0 && in.height > 0) {
      req.width = in.width;
      req.height = in.height;
    } else if (!extras_.resolution.empty() || !extras_.aspect_ratio.empty()) {
      const auto wh = lookup_preset_size(extras_.resolution.empty() ? "540p" : extras_.resolution,
                                         extras_.aspect_ratio.empty() ? "16:9" : extras_.aspect_ratio);
      req.width = wh->first;
      req.height = wh->second;
    } else {
      req.width = 896;
      req.height = 512;
    }
    if (in.frames > 0 && !extras_.has_explicit_seconds) {
      req.seconds = static_cast<float>(in.frames) / req.fps;
    }
    validate_request(req);

    const LatentLengths len = latent_lengths(req.seconds, req.fps);
    const int lat_t = len.video_t;
    const int lat_h = req.height / k_vae_spatial_stride;
    const int lat_w = req.width / k_vae_spatial_stride;
    const int n_video = lat_t * lat_h * lat_w;
    const int n_audio = len.audio_a;

    if (text_encoder_path_.empty()) {
      throw parse::ValidationError("magi2: --text-encoder is required for render", "text_encoder");
    }
    engine::check_file(text_encoder_path_, "text-encoder");
    if (is_decode_) {
      if (!extras_.turbo_vae.empty()) engine::check_file(extras_.turbo_vae, "turbo-vae");
      if (!extras_.audio_vae.empty()) engine::check_file(extras_.audio_vae, "audio-vae");
      if (!extras_.audio_latent_stats.empty()) {
        engine::check_file(extras_.audio_latent_stats, "audio-latent-stats");
      }
    }

    const auto t_enc0 = Clock::now();
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, 1);

    constexpr int k_max_ref_images = 50;
    std::vector<tela_picture> ref_pics;
    if (in.sheets != nullptr && in.sheet_count > 0) {
      if (in.sheet_count > k_max_ref_images) {
        throw parse::ValidationError(
            "magi2: supports at most " + std::to_string(k_max_ref_images) + " reference images, got " +
                std::to_string(in.sheet_count),
            "ref");
      }
      ref_pics.reserve(static_cast<std::size_t>(in.sheet_count));
      for (int i = 0; i < in.sheet_count; ++i) {
        const tela_picture& pic = in.sheets[i];
        TELA_CHECK(pic.rgb != nullptr && pic.width > 0 && pic.height > 0,
                   "magi2: invalid reference image at slot " + std::to_string(i));
        ref_pics.push_back(pic);
      }
    }

    engine::Picture first_frame_file_pic{};
    const std::uint8_t* i2v_rgb = nullptr;
    int i2v_w = 0;
    int i2v_h = 0;
    if (!extras_.first_frame.empty()) {
      engine::check_file(extras_.first_frame, "first_frame");
      first_frame_file_pic = engine::read_picture(extras_.first_frame);
      i2v_rgb = first_frame_file_pic.rgb.data();
      i2v_w = first_frame_file_pic.width;
      i2v_h = first_frame_file_pic.height;
    } else if (in.sheet_count == 0 && in.sheet != nullptr && in.sheet_width > 0 && in.sheet_height > 0) {
      i2v_rgb = in.sheet;
      i2v_w = in.sheet_width;
      i2v_h = in.sheet_height;
    }
    const bool has_i2v = (i2v_rgb != nullptr && i2v_w > 0 && i2v_h > 0);
    const bool has_refs = !ref_pics.empty();
    if (has_i2v || has_refs) {
      if (extras_.video_vae.empty()) {
        throw parse::ValidationError(
            has_refs ? "magi2: R2V --ref requires --video-vae for reference image encoding"
                     : "magi2: I2V requires --video-vae for first-frame encoding",
            "video-vae");
      }
      engine::check_file(extras_.video_vae, "video-vae");
    }

    std::vector<__nv_bfloat16> text_feats_h;
    int l_text = 0;
    {
      if (!text_enc_) {
        qwen35::OpenOptions qopts{};
        qopts.device = device_;
        if (vram_budget_.has_value()) qopts.vram_budget_bytes = *vram_budget_;
        text_enc_ = qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
      }
      TELA_CHECK(text_enc_->tokenizer() != nullptr, "magi2: Qwen3.5 encoder has no tokenizer");
      const std::string raw_prompt = in.prompt ? std::string(in.prompt) : std::string{};
      const std::string formatted = format_text(raw_prompt);
      const int tap_layer = std::min(k_qwen35_feature_layer, text_enc_->default_feature_layer());
      const std::array<int, 1> taps = {tap_layer};
      qwen35::EncodeRequest er{};
      er.tap_layers = taps;
      er.apply_final_norm = false;

      TokenizedPrompt tok{};
      std::vector<qwen35::ImageRef> qimgs;
      if (has_refs) {
        if (!text_enc_->has_vision()) {
          throw parse::ValidationError(
              "magi2: --ref image references require a Qwen3.5 safetensors checkpoint containing model.visual.* "
              "weights (e.g. qwen3.5_27b_w4a8_int.safetensors); the loaded text encoder has no vision tower",
              "text_encoder");
        }
        const qwen35::VisionConfig& vc = text_enc_->config().vision;
        std::vector<RefSlot> ref_slots;
        ref_slots.reserve(ref_pics.size());
        for (const tela_picture& pic : ref_pics) {
          const auto [hb, wb] = vae::smart_resize_pixels(pic.height, pic.width, vc.patch_size, vc.spatial_merge);
          ref_slots.push_back(RefSlot{RefKind::image, hb / vc.patch_size, wb / vc.patch_size});
        }
        tok = tokenize_multimodal_prompt(*text_enc_->tokenizer(), formatted, ref_slots, vc.spatial_merge);
        qimgs.reserve(tok.vision_spans.size());
        for (const VisionSpan& sp : tok.vision_spans) {
          const tela_picture& pic = ref_pics[static_cast<std::size_t>(sp.image_index)];
          qimgs.push_back(qwen35::ImageRef{pic.rgb, pic.width, pic.height, sp.token_offset, sp.grid_h, sp.grid_w});
        }
        er.ids = tok.ids;
        er.images = qimgs;
        er.pos_t = tok.pos_t;
        er.pos_h = tok.pos_h;
        er.pos_w = tok.pos_w;
      } else {
        tok = tokenize_prompt(*text_enc_->tokenizer(), formatted);
        er.ids = tok.ids;
      }

      const qwen35::EncodeResult enc_res = text_enc_->encode(er, stream);
      TELA_CHECK(!enc_res.taps.empty() && enc_res.hidden == cfg_.text_in_channels,
                 "magi2: unexpected Qwen3.5 feature hidden dimension");
      const std::size_t start = std::min(tok.prompt_start, static_cast<std::size_t>(enc_res.tokens));
      l_text = enc_res.tokens - static_cast<int>(start);
      text_feats_h.assign(enc_res.taps[0].begin() + static_cast<std::ptrdiff_t>(start * std::size_t(enc_res.hidden)),
                          enc_res.taps[0].end());
      text_enc_->evict();
    }

    std::vector<float> first_frame_lat_h;
    std::vector<float> ref_vid_rows_h;
    RefCoordSpecs ref_specs{};
    if (has_i2v || has_refs) {
      if (extras_.video_vae.empty()) {
        throw parse::ValidationError(
            has_refs ? "magi2: R2V --ref requires --video-vae for reference image encoding"
                     : "magi2: I2V requires --video-vae for first-frame encoding",
            "video-vae");
      }
      auto enc_vae = wan_vae::Encoder::load(extras_.video_vae, stream);
      struct VaeEncCleanup {
        wan_vae::Encoder* vae = nullptr;
        Arena* arena = nullptr;
        cudaStream_t stream = nullptr;
        ~VaeEncCleanup() noexcept {
          if (stream != nullptr) gpu::drain_teardown(stream);
          if (vae != nullptr) {
            try { vae->free_vram(stream); } catch (...) {}
          }
          if (arena != nullptr) arena->release();
        }
      } vae_cleanup{enc_vae.get(), &codec_arena_, stream};
      PinnedUploader stage("magi2_vae_enc_stage");

      auto encode_one_frame = [&](const std::vector<float>& rgb_chw, int h, int w) -> std::vector<float> {
        const int enc_tile = std::max(h, w);
        const std::size_t rgb_bytes = rgb_chw.size() * sizeof(float);
        const std::size_t lh = static_cast<std::size_t>(h / k_vae_spatial_stride);
        const std::size_t lw = static_cast<std::size_t>(w / k_vae_spatial_stride);
        const std::size_t lat1_elems = static_cast<std::size_t>(cfg_.video_in_channels) * lh * lw;
        const std::size_t lat1_bytes = lat1_elems * sizeof(float);
        const std::size_t vae_ws = enc_vae->frame_scratch_bytes(h, w, enc_tile);
        const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
        const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat1_bytes, 256u));
        prepare_arena(codec_arena_, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
        auto* d_rgb = reinterpret_cast<float*>(codec_arena_.at(0));
        auto* d_lat1 = reinterpret_cast<float*>(codec_arena_.at(o_lat));
        void* d_ws = codec_arena_.at(o_ws);
        stage.upload(d_rgb, rgb_chw.data(), rgb_bytes, stream);
        nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
        enc_vae->encode_frame(vctx, d_rgb, h, w, d_lat1, stream, enc_tile);
        std::vector<float> out(lat1_elems);
        stage.download(out.data(), d_lat1, lat1_bytes, stream);
        return out;
      };

      if (has_i2v) {
        const std::vector<std::uint8_t> fitted = vae::fit_cover(i2v_rgb, i2v_w, i2v_h, req.width, req.height);
        const std::size_t hw = static_cast<std::size_t>(req.width) * static_cast<std::size_t>(req.height);
        std::vector<float> rgb_chw(3u * hw);
        for (std::size_t i = 0; i < hw; ++i) {
          for (int ch = 0; ch < 3; ++ch) {
            const float norm_v =
                2.0f * (static_cast<float>(fitted[i * 3u + static_cast<std::size_t>(ch)]) / 255.0f) - 1.0f;
            rgb_chw[static_cast<std::size_t>(ch) * hw + i] = bf16::to_f32(bf16::from_f32(norm_v));
          }
        }
        first_frame_lat_h = encode_one_frame(rgb_chw, req.height, req.width);
      }

      if (has_refs) {
        ref_specs.image_hw.reserve(ref_pics.size());
        for (const tela_picture& pic : ref_pics) {
          const vae::PreparedRefImage prep = vae::prepare_reference_image(pic.rgb, pic.width, pic.height);
          const std::size_t hw = static_cast<std::size_t>(prep.width) * static_cast<std::size_t>(prep.height);
          std::vector<float> rgb_chw(3u * hw);
          for (std::size_t i = 0; i < hw; ++i) {
            for (int ch = 0; ch < 3; ++ch) {
              rgb_chw[static_cast<std::size_t>(ch) * hw + i] =
                  static_cast<float>(prep.rgb[i * 3u + static_cast<std::size_t>(ch)]) / 127.5f - 1.0f;
            }
          }
          const std::vector<float> lat_chw = encode_one_frame(rgb_chw, prep.height, prep.width);
          const int ref_h = prep.height / k_vae_spatial_stride;
          const int ref_w = prep.width / k_vae_spatial_stride;
          const std::size_t ref_hw = static_cast<std::size_t>(ref_h) * static_cast<std::size_t>(ref_w);
          const int c_dim = cfg_.video_in_channels;
          const std::size_t base_row = ref_vid_rows_h.size();
          ref_vid_rows_h.resize(base_row + ref_hw * static_cast<std::size_t>(c_dim));
          for (std::size_t p = 0; p < ref_hw; ++p) {
            float* dst_row = ref_vid_rows_h.data() + base_row + p * static_cast<std::size_t>(c_dim);
            for (int ch = 0; ch < c_dim; ++ch) {
              dst_row[ch] = lat_chw[static_cast<std::size_t>(ch) * ref_hw + p];
            }
          }
          ref_specs.image_hw.push_back({ref_h, ref_w});
        }
      }
    }

    const double encode_ms = elapsed_ms(t_enc0);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 1, 1);

    const auto t_sample0 = Clock::now();
    const int n_ref_video =
        static_cast<int>(ref_vid_rows_h.size() / static_cast<std::size_t>(cfg_.video_in_channels));
    const ModalityPerm mperm = build_modality_perm(n_video, n_audio, l_text, 0, n_ref_video);
    const int total_rows = mperm.total_rows;
    const std::array<int, 3> sizes = mperm.sizes;

    const std::vector<RopeCoord> coords_h =
        build_multimodal_coords({lat_t, lat_h, lat_w}, req.fps, n_audio, l_text, ref_specs);
    TELA_CHECK(static_cast<int>(coords_h.size()) == total_rows, "magi2: multimodal coords row count mismatch");

    const std::size_t vid_elems = static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video);
    const std::size_t vid_all_elems =
        static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video + n_ref_video);
    const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    const std::vector<float> init_vid_h = sample_standard_normal(vid_elems, stream_seed(req.seed, "base_video"));
    const std::vector<float> init_aud_h = sample_standard_normal(aud_elems, stream_seed(req.seed, "base_audio"));

    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> std::size_t {
      off = checked::round_up(off, 256u);
      const std::size_t cur = off;
      off = checked::add(off, bytes);
      return cur;
    };
    const std::size_t o_vid_lat = take(vid_elems * sizeof(float));
    const std::size_t o_vid_rows = take(vid_all_elems * sizeof(float));
    const std::size_t o_v_vid_rows = take(vid_all_elems * sizeof(float));
    const std::size_t o_v_vid_lat = take(vid_elems * sizeof(float));
    const std::size_t o_aud_lat = take(aud_elems * sizeof(float));
    const std::size_t o_v_aud = take(aud_elems * sizeof(float));
    const std::size_t o_text = take(text_feats_h.size() * sizeof(__nv_bfloat16));
    const std::size_t o_coords = take(coords_h.size() * sizeof(RopeCoord));
    const std::size_t o_raw_t = take(static_cast<std::size_t>(total_rows) * sizeof(float));
    const std::size_t o_perm = take(mperm.perm.size() * sizeof(std::int32_t));
    const std::size_t o_inv_perm = take(mperm.inv_perm.size() * sizeof(std::int32_t));
    const std::size_t o_first = take(has_i2v ? (first_frame_lat_h.size() * sizeof(float)) : 0u);
    prepare_arena(step_arena_, checked::round_up(off, 256u));

    auto* d_vid_lat = reinterpret_cast<float*>(step_arena_.at(o_vid_lat));
    auto* d_vid_rows = reinterpret_cast<float*>(step_arena_.at(o_vid_rows));
    auto* d_v_vid_rows = reinterpret_cast<float*>(step_arena_.at(o_v_vid_rows));
    auto* d_v_vid_lat = reinterpret_cast<float*>(step_arena_.at(o_v_vid_lat));
    auto* d_aud_lat = reinterpret_cast<float*>(step_arena_.at(o_aud_lat));
    auto* d_v_aud = reinterpret_cast<float*>(step_arena_.at(o_v_aud));
    auto* d_text = reinterpret_cast<__nv_bfloat16*>(step_arena_.at(o_text));
    auto* d_coords = reinterpret_cast<float*>(step_arena_.at(o_coords));
    auto* d_raw_t = reinterpret_cast<float*>(step_arena_.at(o_raw_t));
    auto* d_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(o_perm));
    auto* d_inv_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(o_inv_perm));
    auto* d_first = has_i2v ? reinterpret_cast<float*>(step_arena_.at(o_first)) : nullptr;

    PinnedUploader stage("magi2_step_stage");
    stage.upload(d_vid_lat, init_vid_h.data(), vid_elems * sizeof(float), stream);
    stage.upload(d_aud_lat, init_aud_h.data(), aud_elems * sizeof(float), stream);
    if (!ref_vid_rows_h.empty()) {
      stage.upload(d_vid_rows + vid_elems, ref_vid_rows_h.data(), ref_vid_rows_h.size() * sizeof(float), stream);
    }
    if (!text_feats_h.empty()) {
      stage.upload(d_text, text_feats_h.data(), text_feats_h.size() * sizeof(__nv_bfloat16), stream);
    }
    stage.upload(d_coords, coords_h.data(), coords_h.size() * sizeof(RopeCoord), stream);
    stage.upload(d_perm, mperm.perm.data(), mperm.perm.size() * sizeof(std::int32_t), stream);
    stage.upload(d_inv_perm, mperm.inv_perm.data(), mperm.inv_perm.size() * sizeof(std::int32_t), stream);
    if (has_i2v) {
      stage.upload(d_first, first_frame_lat_h.data(), first_frame_lat_h.size() * sizeof(float), stream);
    }

    auto hold_first_frame = [&] {
      if (!has_i2v) return;
      const std::size_t hw_elems = static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
      const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * hw_elems;
      for (int c = 0; c < cfg_.video_in_channels; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_vid_lat + static_cast<std::size_t>(c) * ch_stride,
                                   d_first + static_cast<std::size_t>(c) * hw_elems, hw_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    };

    const bool want_spark = extras_.spark && extras_.spark_topk > 0.0f && extras_.spark_topk < 1.0f;
    constexpr std::size_t k_work_headroom = std::size_t(512) << 20;
    for (int attempt = 0; attempt < 2; ++attempt) {
      const std::size_t delta_need = dit_.workspace_growth_bytes(total_rows, total_rows, sizes, want_spark);
      if (delta_need == 0u) break;
      const auto vinfo = cuda::try_device_vram_info(device_);
      const std::size_t cur_w = dit_.weights().summary().vram_bytes;
      if (!vinfo.has_value() || cur_w == 0u) break;
      const std::size_t required_free = checked::add(delta_need, k_work_headroom);
      if (vinfo->free_bytes >= required_free) break;
      const std::size_t deficit = required_free - vinfo->free_bytes;
      const std::size_t target = (cur_w > deficit) ? (cur_w - deficit) : 0u;
      if (!dit_.rebudget(target, stream)) break;
      if (strict_fastpath_ && dit_.weights().summary().tier1_partial_pin) {
        (void)dit_.rebudget(vram_budget_, stream);
        throw std::runtime_error(
            "magi2: --strict-fastpath rejected Tier-1 partial-pin spillover during workspace auto-rebudget");
      }
    }

    dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark);
    const Schedule sched = dual_shift_steps(req.steps, req.shift, req.audio_shift);
    std::vector<float> raw_t_h(static_cast<std::size_t>(total_rows), 0.0f);
    std::vector<double> step_ms;
    step_ms.reserve(static_cast<std::size_t>(req.steps));

    ForwardInput fwd{};
    fwd.video_rows_f32 = d_vid_rows;
    fwd.audio_rows_f32 = d_aud_lat;
    fwd.text_rows_bf16 = d_text;
    fwd.coords_f32 = d_coords;
    fwd.raw_t_f32 = d_raw_t;
    fwd.perm = d_perm;
    fwd.inv_perm = d_inv_perm;
    fwd.video_out_f32 = d_v_vid_rows;
    fwd.audio_out_f32 = d_v_aud;
    fwd.total_rows = total_rows;
    fwd.valid_rows = total_rows;
    fwd.main_video_rows = n_video;
    fwd.sizes = sizes;
    fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
    fwd.spark_enabled = extras_.spark;
    fwd.spark_topk = extras_.spark_topk;

    for (int step = 0; step < req.steps; ++step) {
      throw_if_cancelled(cancel_flag_);
      const auto ts0 = Clock::now();
      hold_first_frame();

      const std::vector<float> vt = step_video_times(sched.video_ts[static_cast<std::size_t>(step)], lat_t, has_i2v);
      const int hw = lat_h * lat_w;
      for (int t = 0; t < lat_t; ++t) {
        std::fill_n(raw_t_h.data() + static_cast<std::size_t>(t) * hw, hw, vt[static_cast<std::size_t>(t)]);
      }
      std::fill_n(raw_t_h.data() + n_video, n_audio, sched.audio_ts[static_cast<std::size_t>(step)]);
      std::fill_n(raw_t_h.data() + n_video + n_audio, total_rows - n_video - n_audio, 0.0f);
      stage.upload(d_raw_t, raw_t_h.data(), raw_t_h.size() * sizeof(float), stream);

      tela::magi2::ops::patchify_video(d_vid_lat, d_vid_rows, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                       cfg_.video_in_channels, stream);
      fwd.sigma = sched.video_ts[static_cast<std::size_t>(step)];
      dit_.forward(fwd, stream);
      tela::magi2::ops::unpatchify_video(d_v_vid_rows, d_v_vid_lat, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                         cfg_.video_in_channels, stream);

      const float dt_v = sched.video_ts[static_cast<std::size_t>(step)] - sched.video_ts[static_cast<std::size_t>(step + 1)];
      const float dt_a = sched.audio_ts[static_cast<std::size_t>(step)] - sched.audio_ts[static_cast<std::size_t>(step + 1)];
      tela::magi2::ops::euler_step_f32(d_vid_lat, d_v_vid_lat, dt_v, vid_elems, stream);
      tela::magi2::ops::euler_step_f32(d_aud_lat, d_v_aud, dt_a, aud_elems, stream);
      hold_first_frame();

      gpu::sync_setup(stream);
      step_ms.push_back(elapsed_ms(ts0));
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, step + 1, req.steps, cfg_.num_layers, cfg_.num_layers, req.width,
                    req.height, lat_t);
    }

    const double sample_ms = elapsed_ms(t_sample0);

    engine::RenderResult res{};
    res.width = req.width;
    res.height = req.height;
    res.fps = req.fps;
    res.latent_c = cfg_.video_in_channels;
    res.latent_t = lat_t;
    res.latent_h = lat_h;
    res.latent_w = lat_w;
    res.latent.resize(vid_elems);
    res.audio_latent.resize(aud_elems);
    res.audio_latent_shape = {1, n_audio, cfg_.audio_in_channels, 0};
    res.audio_latent_ndim = 3;
    stage.download(res.latent.data(), d_vid_lat, vid_elems * sizeof(float), stream);
    stage.download(res.audio_latent.data(), d_aud_lat, aud_elems * sizeof(float), stream);

    const auto t_dec0 = Clock::now();
    if (is_decode_) {
      emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 0, 1);
      const bool need_video_dec = !extras_.turbo_vae.empty();
      const bool need_audio_dec = !extras_.audio_vae.empty() && !extras_.audio_latent_stats.empty();
      if (need_video_dec || need_audio_dec) {
        constexpr std::size_t k_decode_headroom_bytes = std::size_t(5) << 30;
        std::size_t decode_need = k_decode_headroom_bytes;
        if (need_video_dec) {
          const int dec_frames = tela::magi2::TurboVAED::output_frames(lat_t);
          const std::size_t est_out_bytes =
              checked::mul(checked::mul(static_cast<std::size_t>(dec_frames) * 3u,
                                        static_cast<std::size_t>(req.height) * static_cast<std::size_t>(req.width)),
                           sizeof(float));
          decode_need = std::max(decode_need, checked::mul(est_out_bytes, std::size_t(4)));
        }
        const auto vinfo = cuda::try_device_vram_info(device_);
        if (vram_budget_.has_value() || !vinfo.has_value() || vinfo->free_bytes < decode_need) {
          dit_.free_vram(stream);
          is_parked_ = true;
        }
      }

      if (need_video_dec) {
        if (!turbo_vae_) turbo_vae_ = tela::magi2::TurboVAED::load(extras_.turbo_vae, stream);
        DecodedVideo vid =
            decode_video_latent(*turbo_vae_, d_vid_lat, lat_t, lat_h, lat_w, len.tail, codec_arena_, stage, stream);
        res.frame_count = vid.frame_count;
        res.frames = std::move(vid.frames);
        turbo_vae_->free_vram(stream);
        turbo_vae_.reset();
        codec_arena_.release();
      }

      if (need_audio_dec) {
        if (!audio_vae_) {
          audio_vae_ = tela::magi2::AudioVae::load(extras_.audio_vae, extras_.audio_latent_stats, stream);
        }
        res.audio_rate = tela::magi2::AudioVae::k_sample_rate;
        res.audio = decode_audio_latent(*audio_vae_, d_aud_lat, n_audio, codec_arena_, stage, stream);
        audio_vae_->free_vram(stream);
        audio_vae_.reset();
        codec_arena_.release();
      }
      emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, 1, 1);
    }

    res.encode_ms = encode_ms;
    res.sample_ms = sample_ms;
    res.decode_ms = elapsed_ms(t_dec0);
    res.restore_ms = restore_ms;
    res.step_ms = std::move(step_ms);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    const gpu::DeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    if (text_enc_) text_enc_->evict();
    if (turbo_vae_) {
      turbo_vae_->free_vram(stream);
      turbo_vae_.reset();
    }
    if (audio_vae_) {
      audio_vae_->free_vram(stream);
      audio_vae_.reset();
    }
    step_arena_.release();
    codec_arena_.release();
    if (dit_.is_loaded()) {
      dit_.free_vram(stream);
      is_parked_ = true;
    }
  }

  void release_vram(cudaStream_t stream) noexcept override { release_vram_impl(stream); }

 private:
  void release_vram_impl(cudaStream_t stream) noexcept {
    const gpu::NothrowDeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    if (text_enc_) {
      text_enc_->evict();
      text_enc_.reset();
    }
    if (turbo_vae_) {
      try { turbo_vae_->free_vram(stream); } catch (...) {}
      turbo_vae_.reset();
    }
    if (audio_vae_) {
      try { audio_vae_->free_vram(stream); } catch (...) {}
      audio_vae_.reset();
    }
    step_arena_.release();
    codec_arena_.release();
    dit_.release_vram(stream);
    is_parked_ = false;
    is_ready_ = false;
  }

  int device_ = 0;
  fs::path ckpt_path_;
  fs::path text_encoder_path_;
  fs::path tokenizer_path_;
  FamilyExtras extras_{};
  std::vector<lora::File> loras_;
  std::optional<std::size_t> vram_budget_;
  std::optional<std::size_t> host_pin_budget_;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool strict_fastpath_ = false;
  bool is_decode_ = true;
  int default_steps_ = 16;
  gpu::Profile profile_{};
  Config cfg_{};
  bool is_ready_ = false;
  bool is_parked_ = false;

  Dit dit_;
  Arena step_arena_;
  Arena codec_arena_;
  std::unique_ptr<qwen35::Encoder> text_enc_;
  std::unique_ptr<tela::magi2::TurboVAED> turbo_vae_;
  std::unique_ptr<tela::magi2::AudioVae> audio_vae_;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  engine::ProgressBands* progress_bands_ = nullptr;
};

}  // namespace

engine::Family family() {
  engine::Family f{};
  f.name = "magi2";
  f.probe = &probe_st;
  f.probe_any = &probe_any_meta;
  f.options = +[]() noexcept -> std::span<const engine::OptionDef> { return k_family_options; };
  f.validate = &validate_options;
  f.create = +[]() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Magi2Pipeline>(); };
  f.quantize = &run_quantize;
  f.decode_latents = &decode_latents;
  return f;
}

}  // namespace tela::models::magi2

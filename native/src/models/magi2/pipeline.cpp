#include "models/magi2/pipeline.h"

#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "lora/lora.h"
#include "models/common/blob_store.h"
#include "models/common/cache.h"
#include "models/common/checkpoint.h"
#include "models/common/fit.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
#include "models/magi2/dit.h"
#include "models/magi2/encode_cache.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/quant_policy.h"
#include "models/magi2/quantize.h"
#include "models/magi2/ref_media.h"
#include "models/magi2/schedule.h"
#include "models/magi2/turbo_vaed.h"
#include "models/qwen35/qwen35.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"
#include "plan/cache.h"
#include "plan/plan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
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

constexpr std::array<engine::OptionDef, 26> k_family_options = {{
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
    {"spark-warmup", engine::OptionKind::number, engine::HttpMode::allow},
    {"spark-min-rows", engine::OptionKind::integer, engine::HttpMode::allow},
    {"spark-topk", engine::OptionKind::number, engine::HttpMode::allow},
    {"step-cache", engine::OptionKind::text, engine::HttpMode::allow},
    {"step-cache-thresh", engine::OptionKind::number, engine::HttpMode::allow},
    {"step-cache-alpha", engine::OptionKind::number, engine::HttpMode::allow},
    {"qkv-chunk", engine::OptionKind::text, engine::HttpMode::deny},
    {"reuse-schedule", engine::OptionKind::text, engine::HttpMode::allow},
    {"reuse", engine::OptionKind::flag, engine::HttpMode::allow},
    {"reuse-blocks", engine::OptionKind::integer, engine::HttpMode::allow},
    {"reuse-anchor", engine::OptionKind::integer, engine::HttpMode::allow},
    {"ref-cache", engine::OptionKind::text, engine::HttpMode::allow},
}};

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
  bool is_cache = true;
  int default_steps = 16;
  gpu::Profile profile{};
  Config cfg{};
};

template <class Codec>
struct CodecEncCleanup {
  Codec* codec = nullptr;
  Arena* arena = nullptr;
  cudaStream_t stream = nullptr;
  ~CodecEncCleanup() noexcept {
    if (stream != nullptr) gpu::drain_teardown(stream);
    if (codec != nullptr) {
      try { codec->free_vram(stream); } catch (...) {}
    }
    if (arena != nullptr) arena->release();
  }
};

void prepare_arena(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
}

struct TextEvictGuard {
  qwen35::Encoder* enc = nullptr;
  ~TextEvictGuard() noexcept {
    if (enc != nullptr) {
      try { enc->evict(); } catch (...) {}
    }
  }
};

struct ExtractedRefs {
  std::vector<tela_picture> pics;
  std::vector<tela_video> vids;
  std::vector<PreparedRefAudio> prepared_audios;
  std::vector<int> audio_parents;
  int standalone_audio_count = 0;
  engine::Picture first_frame_pic{};
  const std::uint8_t* i2v_rgb = nullptr;
  int i2v_w = 0;
  int i2v_h = 0;

  bool has_i2v() const noexcept { return i2v_rgb != nullptr && i2v_w > 0 && i2v_h > 0; }
  bool has_visual() const noexcept { return !pics.empty() || !vids.empty(); }
  bool has_audio() const noexcept { return !prepared_audios.empty(); }
};

ExtractedRefs extract_and_validate_refs(const tela_inputs& in, const FamilyExtras& extras) {
  ExtractedRefs refs{};
  if (in.sheet_count > 0) {
    if (in.sheets == nullptr) throw parse::ValidationError("magi2: null reference images pointer", "ref");
    refs.pics.reserve(static_cast<std::size_t>(in.sheet_count));
    for (int i = 0; i < in.sheet_count; ++i) {
      const tela_picture& pic = in.sheets[i];
      if (pic.rgb == nullptr || pic.width <= 0 || pic.height <= 0) {
        throw parse::ValidationError("magi2: invalid reference image at slot " + std::to_string(i), "ref");
      }
      refs.pics.push_back(pic);
    }
  }

  if (in.guide_count > 0) {
    if (in.guides == nullptr) throw parse::ValidationError("magi2: null reference videos pointer", "ref");
    refs.vids.reserve(static_cast<std::size_t>(in.guide_count));
    for (int i = 0; i < in.guide_count; ++i) {
      const tela_video& vid = in.guides[i];
      if (vid.rgb == nullptr || vid.frames <= 0 || vid.width <= 0 || vid.height <= 0 || !std::isfinite(vid.fps) ||
          vid.fps <= 0.0f) {
        throw parse::ValidationError("magi2: invalid reference video at slot " + std::to_string(i), "ref");
      }
      refs.vids.push_back(vid);
    }
  } else if (in.guide != nullptr && in.guide_frames > 0) {
    if (in.guide_width <= 0 || in.guide_height <= 0 || !std::isfinite(in.guide_fps) || in.guide_fps <= 0.0f) {
      throw parse::ValidationError("magi2: invalid reference video dimensions or fps", "ref");
    }
    refs.vids.push_back(tela_video{in.guide, in.guide_frames, in.guide_width, in.guide_height, in.guide_fps, 0.0,
                                   nullptr, 0, 0, 0, 0});
  }

  struct RawAudio {
    const float* pcm = nullptr;
    int samples = 0;
    int rate = 0;
    int channels = 0;
    int parent_video = -1;
  };
  std::vector<RawAudio> raw_audios;
  for (std::size_t v = 0; v < refs.vids.size(); ++v) {
    const tela_video& vid = refs.vids[v];
    if (vid.audio != nullptr && vid.audio_samples > 0) {
      if (vid.audio_rate <= 0 || (vid.audio_channels != 1 && vid.audio_channels != 2)) {
        throw parse::ValidationError("magi2: invalid paired audio on reference video " + std::to_string(v), "audio");
      }
      raw_audios.push_back(
          RawAudio{vid.audio, vid.audio_samples, vid.audio_rate, vid.audio_channels, static_cast<int>(v)});
    }
  }
  if (in.audio_ref_count > 0) {
    if (in.audio_refs == nullptr) throw parse::ValidationError("magi2: null reference audio pointer", "audio");
    for (int i = 0; i < in.audio_ref_count; ++i) {
      const tela_audio_ref& a = in.audio_refs[i];
      if (a.pcm == nullptr || a.samples <= 0 || a.rate <= 0 || (a.channels != 1 && a.channels != 2)) {
        throw parse::ValidationError("magi2: invalid reference audio at slot " + std::to_string(i), "audio");
      }
      raw_audios.push_back(RawAudio{a.pcm, a.samples, a.rate, a.channels, -1});
      ++refs.standalone_audio_count;
    }
  } else if (in.audio != nullptr && in.audio_samples > 0) {
    const bool aliased_guide_audio =
        std::any_of(refs.vids.begin(), refs.vids.end(), [&](const tela_video& v) { return v.audio == in.audio; });
    if (!aliased_guide_audio) {
      if (in.audio_rate <= 0 || (in.audio_channels != 1 && in.audio_channels != 2)) {
        throw parse::ValidationError("magi2: invalid reference audio rate or channels", "audio");
      }
      raw_audios.push_back(RawAudio{in.audio, in.audio_samples, in.audio_rate, in.audio_channels, -1});
      ++refs.standalone_audio_count;
    }
  }

  if (!refs.pics.empty() || !refs.vids.empty() || !raw_audios.empty()) {
    std::vector<double> vid_secs;
    vid_secs.reserve(refs.vids.size());
    for (const tela_video& v : refs.vids) vid_secs.push_back(static_cast<double>(v.frames) / static_cast<double>(v.fps));
    std::vector<double> sa_secs;
    std::vector<double> all_a_secs;
    all_a_secs.reserve(raw_audios.size());
    for (const RawAudio& a : raw_audios) {
      const double sec = static_cast<double>(a.samples) / static_cast<double>(a.rate);
      all_a_secs.push_back(sec);
      if (a.parent_video == -1) sa_secs.push_back(sec);
    }
    validate_ref_limits(RefLimitsInput{static_cast<int>(refs.pics.size()), vid_secs, sa_secs, all_a_secs});
  }

  if (!extras.first_frame.empty()) {
    engine::check_file(extras.first_frame, "first_frame");
    refs.first_frame_pic = engine::read_picture(extras.first_frame);
    refs.i2v_rgb = refs.first_frame_pic.rgb.data();
    refs.i2v_w = refs.first_frame_pic.width;
    refs.i2v_h = refs.first_frame_pic.height;
  } else if (in.sheet_count == 0 && in.sheet != nullptr && in.sheet_width > 0 && in.sheet_height > 0) {
    refs.i2v_rgb = in.sheet;
    refs.i2v_w = in.sheet_width;
    refs.i2v_h = in.sheet_height;
  }

  if (refs.has_i2v() || refs.has_visual()) {
    if (extras.video_vae.empty()) {
      throw parse::ValidationError(
          refs.has_visual() ? "magi2: R2V --ref requires --video-vae for reference image/video encoding"
                            : "magi2: I2V requires --video-vae for first-frame encoding",
          "video-vae");
    }
    engine::check_file(extras.video_vae, "video-vae");
  }
  if (!raw_audios.empty()) {
    if (extras.audio_vae.empty() || extras.audio_latent_stats.empty()) {
      throw parse::ValidationError(
          "magi2: audio references require --audio-vae and --audio-latent-stats for EAR-VAE encoding",
          extras.audio_vae.empty() ? "audio-vae" : "audio-latent-stats");
    }
    engine::check_file(extras.audio_vae, "audio-vae");
    engine::check_file(extras.audio_latent_stats, "audio-latent-stats");
    refs.prepared_audios.reserve(raw_audios.size());
    refs.audio_parents.reserve(raw_audios.size());
    for (const RawAudio& a : raw_audios) {
      refs.prepared_audios.push_back(prepare_reference_audio(a.pcm, a.samples, a.channels, a.rate));
      refs.audio_parents.push_back(a.parent_video);
    }
  }
  return refs;
}

void encode_visual_refs(const ExtractedRefs& refs, const RequestOptions& req, const Config& cfg,
                        const fs::path& video_vae_path, Arena& codec_arena, std::vector<float>& first_frame_lat_h,
                        std::vector<float>& ref_vid_rows_h, RefCoordSpecs& ref_specs, cudaStream_t stream) {
  auto enc_vae = wan_vae::Encoder::load(video_vae_path, stream);
  CodecEncCleanup<wan_vae::Encoder> vae_cleanup{enc_vae.get(), &codec_arena, stream};
  PinnedUploader stage("magi2_vae_enc_stage");

  auto encode_one_frame = [&](const std::vector<float>& rgb_chw, int h, int w) -> std::vector<float> {
    const int enc_tile = std::max(h, w);
    const std::size_t rgb_bytes = rgb_chw.size() * sizeof(float);
    const std::size_t lh = static_cast<std::size_t>(h / k_vae_spatial_stride);
    const std::size_t lw = static_cast<std::size_t>(w / k_vae_spatial_stride);
    const std::size_t lat1_elems = static_cast<std::size_t>(cfg.video_in_channels) * lh * lw;
    const std::size_t lat1_bytes = lat1_elems * sizeof(float);
    const std::size_t vae_ws = enc_vae->frame_scratch_bytes(h, w, enc_tile);
    const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
    const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat1_bytes, 256u));
    prepare_arena(codec_arena, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
    auto* d_rgb = reinterpret_cast<float*>(codec_arena.at(0));
    auto* d_lat1 = reinterpret_cast<float*>(codec_arena.at(o_lat));
    void* d_ws = codec_arena.at(o_ws);
    stage.upload(d_rgb, rgb_chw.data(), rgb_bytes, stream);
    nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
    enc_vae->encode_frame(vctx, d_rgb, h, w, d_lat1, stream, enc_tile);
    std::vector<float> out(lat1_elems);
    stage.download(out.data(), d_lat1, lat1_bytes, stream);
    return out;
  };

  auto append_lat_tokens = [&](const std::vector<float>& lat_cthw, int rt, int rh, int rw) {
    const std::size_t thw = checked::mul(checked::mul(std::size_t(rt), std::size_t(rh)), std::size_t(rw));
    const int c_dim = cfg.video_in_channels;
    const std::size_t base_row = ref_vid_rows_h.size();
    ref_vid_rows_h.resize(base_row + thw * static_cast<std::size_t>(c_dim));
    for (std::size_t p = 0; p < thw; ++p) {
      float* dst_row = ref_vid_rows_h.data() + base_row + p * static_cast<std::size_t>(c_dim);
      for (int ch = 0; ch < c_dim; ++ch) {
        dst_row[ch] = lat_cthw[static_cast<std::size_t>(ch) * thw + p];
      }
    }
  };

  if (refs.has_i2v()) {
    const std::vector<std::uint8_t> fitted = vae::fit_cover(refs.i2v_rgb, refs.i2v_w, refs.i2v_h, req.width, req.height);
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

  if (!refs.pics.empty()) {
    ref_specs.image_hw.reserve(refs.pics.size());
    for (const tela_picture& pic : refs.pics) {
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
      append_lat_tokens(lat_chw, 1, ref_h, ref_w);
      ref_specs.image_hw.push_back({ref_h, ref_w});
    }
  }

  if (!refs.vids.empty()) {
    ref_specs.video_thw.reserve(refs.vids.size());
    for (const tela_video& vid : refs.vids) {
      const PreparedRefVideo pv =
          prepare_reference_video(vid.rgb, vid.frames, vid.width, vid.height, static_cast<double>(vid.fps));
      const std::size_t hw = checked::mul(std::size_t(pv.width), std::size_t(pv.height));
      std::vector<float> rgb_tchw(checked::mul(std::size_t(pv.frames), checked::mul(std::size_t(3), hw)));
      for (int f = 0; f < pv.frames; ++f) {
        const std::uint8_t* src_f = pv.rgb.data() + static_cast<std::size_t>(f) * hw * 3u;
        float* dst_f = rgb_tchw.data() + static_cast<std::size_t>(f) * 3u * hw;
        for (std::size_t i = 0; i < hw; ++i) {
          for (int ch = 0; ch < 3; ++ch) {
            dst_f[static_cast<std::size_t>(ch) * hw + i] =
                static_cast<float>(src_f[i * 3u + static_cast<std::size_t>(ch)]) / 127.5f - 1.0f;
          }
        }
      }
      const int ref_t = 1 + (pv.frames - 1) / k_vae_temporal_stride;
      const int ref_h = pv.height / k_vae_spatial_stride;
      const int ref_w = pv.width / k_vae_spatial_stride;
      const int enc_tile = std::max(pv.height, pv.width);
      const std::size_t rgb_bytes = rgb_tchw.size() * sizeof(float);
      const std::size_t lat_elems =
          checked::mul(std::size_t(cfg.video_in_channels),
                       checked::mul(std::size_t(ref_t), checked::mul(std::size_t(ref_h), std::size_t(ref_w))));
      const std::size_t lat_bytes = lat_elems * sizeof(float);
      const std::size_t vae_ws = enc_vae->scratch_bytes(pv.frames, pv.height, pv.width, false, enc_tile);
      const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
      const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
      prepare_arena(codec_arena, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
      auto* d_rgb = reinterpret_cast<float*>(codec_arena.at(0));
      auto* d_lat = reinterpret_cast<float*>(codec_arena.at(o_lat));
      void* d_ws = codec_arena.at(o_ws);
      stage.upload(d_rgb, rgb_tchw.data(), rgb_bytes, stream);
      nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
      enc_vae->encode(vctx, d_rgb, pv.frames, pv.height, pv.width, d_lat, nullptr, stream, enc_tile);
      std::vector<float> lat_cthw(lat_elems);
      stage.download(lat_cthw.data(), d_lat, lat_bytes, stream);
      append_lat_tokens(lat_cthw, ref_t, ref_h, ref_w);
      ref_specs.video_thw.push_back({ref_t, ref_h, ref_w});
    }
  }
}

void encode_audio_refs(const ExtractedRefs& refs, const Config& cfg, const fs::path& audio_vae_path,
                       const fs::path& audio_stats_path, Arena& codec_arena, std::vector<float>& ref_aud_rows_h,
                       RefCoordSpecs& ref_specs, cudaStream_t stream) {
  auto enc_audio = tela::magi2::AudioVae::load_encoder(audio_vae_path, audio_stats_path, stream);
  CodecEncCleanup<tela::magi2::AudioVae> audio_cleanup{enc_audio.get(), &codec_arena, stream};
  PinnedUploader stage("magi2_audio_enc_stage");

  ref_specs.audio_lengths.reserve(refs.prepared_audios.size());
  ref_specs.audio_parents.reserve(refs.prepared_audios.size());
  for (std::size_t idx = 0; idx < refs.prepared_audios.size(); ++idx) {
    const PreparedRefAudio& pa = refs.prepared_audios[idx];
    const int a_steps = enc_audio->config().encode_steps(pa.sample_frames);
    TELA_CHECK(a_steps > 0 && enc_audio->config().latent_dim == cfg.audio_in_channels,
               "magi2: invalid EAR-VAE encoder latent steps or dim");
    const std::size_t pcm_bytes = pa.stereo_s2.size() * sizeof(float);
    const std::size_t lat_elems =
        checked::mul(static_cast<std::size_t>(a_steps), static_cast<std::size_t>(cfg.audio_in_channels));
    const std::size_t lat_bytes = lat_elems * sizeof(float);
    const std::size_t enc_ws = enc_audio->encode_scratch_bytes(pa.sample_frames);
    const std::size_t o_lat = checked::round_up(pcm_bytes, 256u);
    const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
    prepare_arena(codec_arena, checked::add(o_ws, checked::round_up(enc_ws, 256u)));
    auto* d_pcm = reinterpret_cast<float*>(codec_arena.at(0));
    auto* d_lat = reinterpret_cast<float*>(codec_arena.at(o_lat));
    void* d_ws = codec_arena.at(o_ws);
    stage.upload(d_pcm, pa.stereo_s2.data(), pcm_bytes, stream);
    nn::Ctx actx = nn::Ctx::over(d_ws, enc_ws, stream);
    enc_audio->encode(actx, d_pcm, pa.sample_frames, d_lat, stream);
    const std::size_t base = ref_aud_rows_h.size();
    ref_aud_rows_h.resize(base + lat_elems);
    stage.download(ref_aud_rows_h.data() + base, d_lat, lat_bytes, stream);
    ref_specs.audio_lengths.push_back(a_steps);
    ref_specs.audio_parents.push_back(refs.audio_parents[idx]);
  }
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
      case WeightFormat::w3a8_int8: m.quant = "w3a8"; break;
      case WeightFormat::convrot_w4a4: m.quant = "w4a4"; break;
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
    if (plan_resources_.cache) st.host_resident_bytes += plan_resources_.cache->host_bytes();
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
    plan.extras = parse_extras(opts, 0, false);
    plan.loras = opts.loras;
    plan.vram_budget = resolve_optional_budget(opts.vram_budget_bytes);
    plan.host_pin_budget = resolve_optional_budget(opts.ram_budget_bytes);
    plan.cuda_graph = opts.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.strict_fastpath = opts.is_strict_fastpath || perf::strict_fastpath();
    plan.is_decode = opts.is_decode;
    plan.is_cache = opts.is_cache;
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
    plan.extras = parse_extras(opts, plan.cfg.num_layers, true);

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

    const bool need_clear_encode_cache =
        (plan.action == WeightAction::reload || plan.action == WeightAction::rebudget ||
         plan.text_encoder_path != text_encoder_path_ || plan.tokenizer_path != tokenizer_path_ ||
         plan.extras.video_vae != extras_.video_vae);
    const bool need_reopen_plan =
        (plan.action == WeightAction::reload || plan.device != device_ || plan.extras.attention != extras_.attention);
    plan::Resources next_plan_resources;
    if (need_reopen_plan) {
      const gpu::DeviceGuard dg(plan.device);
      next_plan_resources = plan::open(reuse_only_settings(plan.extras.attention));
    }
    const fs::path next_store_dir = parse::default_cache_dir() / "prompts";
    std::unique_ptr<BlobStore> next_store;
    if (!encode_store_ || encode_store_dir_ != next_store_dir) {
      next_store = std::make_unique<BlobStore>(next_store_dir, k_encode_blob_version);
    }

    if (need_clear_encode_cache) clear_encode_cache();
    if (need_reopen_plan) {
      const gpu::DeviceGuard old_dg(device_);
      plan::release_caches(plan_resources_);
      plan::close(plan_resources_);
      plan_resources_ = std::move(next_plan_resources);
    }
    if (next_store) {
      encode_store_ = std::move(next_store);
      encode_store_dir_ = next_store_dir;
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
    is_cache_ = plan.is_cache;
    default_steps_ = plan.default_steps;
    profile_ = plan.profile;
    cfg_ = plan.cfg;
    is_parked_ = false;
    is_ready_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    TELA_CHECK(is_ready_ && dit_.is_loaded(), "magi2: render called before configure");
    throw_if_cancelled(cancel_flag_);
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

    const ExtractedRefs refs = extract_and_validate_refs(in, extras_);
    const bool has_i2v = refs.has_i2v();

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

    const bool has_video_or_audio_refs = !refs.vids.empty() || refs.has_audio();
    const bool can_cache_prompt = is_cache_ && refs.vids.empty() && refs.standalone_audio_count == 0;
    const bool can_cache_visual_refs = is_cache_ && !has_video_or_audio_refs;
    const bool has_i2v_file = has_i2v && !extras_.first_frame.empty();
    const std::string raw_prompt = in.prompt ? std::string(in.prompt) : std::string{};

    std::vector<PictureView> ref_pic_views;
    ref_pic_views.reserve(refs.pics.size());
    for (const tela_picture& pic : refs.pics) {
      ref_pic_views.push_back(PictureView{pic.rgb, pic.width, pic.height});
    }

    std::array<cache::Digest, k_encode_piece_count> wanted{};
    wanted[k_piece_prompt] = prompt_cache_digest({
        .text_encoder = text_encoder_path_,
        .tokenizer = tokenizer_path_,
        .prompt = raw_prompt,
        .tap_layer = k_qwen35_feature_layer,
        .text_in_channels = cfg_.text_in_channels,
        .ref_pics = ref_pic_views,
    });
    wanted[k_piece_first_frame] = first_frame_cache_digest({
        .enabled = has_i2v,
        .video_vae = extras_.video_vae,
        .first_frame_path = has_i2v_file ? extras_.first_frame : fs::path{},
        .inline_rgb = (!has_i2v_file && has_i2v) ? PictureView{refs.i2v_rgb, refs.i2v_w, refs.i2v_h} : PictureView{},
        .width = req.width,
        .height = req.height,
        .video_in_channels = cfg_.video_in_channels,
    });
    wanted[k_piece_ref_images] = ref_images_cache_digest({
        .video_vae = extras_.video_vae,
        .video_in_channels = cfg_.video_in_channels,
        .ref_pics = ref_pic_views,
    });

    const auto enc_dec = encode_track_.check(wanted, !is_cache_);
    if (!is_cache_) encode_track_.invalidate_all();

    if (!can_cache_prompt || enc_dec.miss[k_piece_prompt]) {
      encode_track_.invalidate(k_piece_prompt);
      PromptBlob staged{};
      const std::string key_hex = Sha256::hex_of(wanted[k_piece_prompt]);
      std::vector<std::byte> disk_blob;
      if (can_cache_prompt && encode_store_ && encode_store_->load(key_hex, disk_blob) &&
          unpack_prompt_blob(disk_blob, cfg_.text_in_channels, staged)) {
        log("magi2", "prompt_cache=hit");
      } else {
        std::vector<__nv_bfloat16> live_text;
        int live_tokens = 0;
        encode_text_features(refs, in.prompt, live_text, live_tokens, stream);
        staged.tokens = live_tokens;
        staged.hidden = cfg_.text_in_channels;
        staged.bf16_bits.resize(live_text.size());
        if (!live_text.empty()) {
          std::memcpy(staged.bf16_bits.data(), live_text.data(), live_text.size() * sizeof(std::uint16_t));
        }
        if (can_cache_prompt && encode_store_) encode_store_->store(key_hex, pack_prompt_blob(staged));
      }
      cached_prompt_ = std::move(staged);
      if (can_cache_prompt) encode_track_.commit(k_piece_prompt, wanted[k_piece_prompt]);
    }
    const int l_text = cached_prompt_.tokens;

    std::vector<float> ref_aud_rows_h;
    RefCoordSpecs ref_specs{};
    std::vector<float> live_first_frame_lat;
    std::vector<float> live_ref_vid_rows;
    const std::vector<float>* first_frame_ptr = &cached_first_frame_.latents;
    const std::vector<float>* ref_vid_ptr = &cached_ref_images_.rows;

    if (can_cache_visual_refs) {
      bool need_vae_first = false;
      bool need_vae_refs = false;
      const std::string first_key_hex = Sha256::hex_of(wanted[k_piece_first_frame]);
      const std::string refs_key_hex = Sha256::hex_of(wanted[k_piece_ref_images]);

      if (enc_dec.miss[k_piece_first_frame]) {
        encode_track_.invalidate(k_piece_first_frame);
        if (!has_i2v) {
          cached_first_frame_ = {};
          encode_track_.commit(k_piece_first_frame, wanted[k_piece_first_frame]);
        } else {
          FirstFrameBlob staged{};
          std::vector<std::byte> disk_blob;
          if (encode_store_ && encode_store_->load(first_key_hex, disk_blob) &&
              unpack_first_frame_blob(disk_blob, cfg_.video_in_channels, lat_h, lat_w, staged)) {
            cached_first_frame_ = std::move(staged);
            encode_track_.commit(k_piece_first_frame, wanted[k_piece_first_frame]);
          } else {
            need_vae_first = true;
          }
        }
      }

      if (enc_dec.miss[k_piece_ref_images]) {
        encode_track_.invalidate(k_piece_ref_images);
        if (refs.pics.empty()) {
          cached_ref_images_ = {};
          encode_track_.commit(k_piece_ref_images, wanted[k_piece_ref_images]);
        } else {
          RefImagesBlob staged{};
          std::vector<std::byte> disk_blob;
          if (encode_store_ && encode_store_->load(refs_key_hex, disk_blob) &&
              unpack_ref_images_blob(disk_blob, cfg_.video_in_channels, refs.pics.size(), staged)) {
            cached_ref_images_ = std::move(staged);
            encode_track_.commit(k_piece_ref_images, wanted[k_piece_ref_images]);
          } else {
            need_vae_refs = true;
          }
        }
      }

      if (need_vae_first || need_vae_refs) {
        ExtractedRefs sub_refs{};
        if (need_vae_first) {
          sub_refs.i2v_rgb = refs.i2v_rgb;
          sub_refs.i2v_w = refs.i2v_w;
          sub_refs.i2v_h = refs.i2v_h;
        }
        if (need_vae_refs) sub_refs.pics = refs.pics;
        std::vector<float> ff_out;
        std::vector<float> rv_out;
        RefCoordSpecs sub_specs{};
        encode_visual_refs(sub_refs, req, cfg_, extras_.video_vae, codec_arena_, ff_out, rv_out, sub_specs, stream);
        if (need_vae_first) {
          FirstFrameBlob staged{cfg_.video_in_channels, lat_h, lat_w, std::move(ff_out)};
          if (encode_store_) encode_store_->store(first_key_hex, pack_first_frame_blob(staged));
          cached_first_frame_ = std::move(staged);
          encode_track_.commit(k_piece_first_frame, wanted[k_piece_first_frame]);
        }
        if (need_vae_refs) {
          RefImagesBlob staged{cfg_.video_in_channels, std::move(sub_specs.image_hw), std::move(rv_out)};
          if (encode_store_) encode_store_->store(refs_key_hex, pack_ref_images_blob(staged));
          cached_ref_images_ = std::move(staged);
          encode_track_.commit(k_piece_ref_images, wanted[k_piece_ref_images]);
        }
      }
      ref_specs.image_hw = cached_ref_images_.image_hw;
    } else {
      encode_track_.invalidate(k_piece_first_frame);
      encode_track_.invalidate(k_piece_ref_images);
      if (has_i2v || refs.has_visual()) {
        encode_visual_refs(refs, req, cfg_, extras_.video_vae, codec_arena_, live_first_frame_lat, live_ref_vid_rows,
                           ref_specs, stream);
      }
      if (refs.has_audio()) {
        encode_audio_refs(refs, cfg_, extras_.audio_vae, extras_.audio_latent_stats, codec_arena_, ref_aud_rows_h,
                          ref_specs, stream);
      }
      first_frame_ptr = &live_first_frame_lat;
      ref_vid_ptr = &live_ref_vid_rows;
    }

    const std::vector<float>& first_frame_lat_h = *first_frame_ptr;
    const std::vector<float>& ref_vid_rows_h = *ref_vid_ptr;
    const int n_ref_video =
        static_cast<int>(ref_vid_rows_h.size() / static_cast<std::size_t>(cfg_.video_in_channels));
    const int n_ref_audio =
        static_cast<int>(ref_aud_rows_h.size() / static_cast<std::size_t>(cfg_.audio_in_channels));

    wanted[k_piece_coords] = coords_cache_digest({
        .lat_t = lat_t,
        .lat_h = lat_h,
        .lat_w = lat_w,
        .fps = static_cast<double>(req.fps),
        .n_audio = n_audio,
        .l_text = l_text,
        .ref_specs = &ref_specs,
    });
    if (encode_track_.check(wanted, !is_cache_).miss[k_piece_coords]) {
      encode_track_.invalidate(k_piece_coords);
      ModalityPerm staged_perm = build_modality_perm(n_video, n_audio, l_text, n_ref_audio, n_ref_video);
      std::vector<RopeCoord> staged_coords =
          build_multimodal_coords({lat_t, lat_h, lat_w}, req.fps, n_audio, l_text, ref_specs);
      TELA_CHECK(static_cast<int>(staged_coords.size()) == staged_perm.total_rows,
                 "magi2: multimodal coords row count mismatch");
      cached_mperm_ = std::move(staged_perm);
      cached_coords_ = std::move(staged_coords);
      if (is_cache_) encode_track_.commit(k_piece_coords, wanted[k_piece_coords]);
    }

    const double encode_ms = elapsed_ms(t_enc0);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 1, 1);

    const auto t_sample0 = Clock::now();
    const ModalityPerm& mperm = cached_mperm_;
    const int total_rows = mperm.total_rows;
    const std::array<int, 3> sizes = mperm.sizes;
    const std::vector<RopeCoord>& coords_h = cached_coords_;

    const std::size_t vid_elems = static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video);
    const std::size_t vid_all_elems =
        static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video + n_ref_video);
    const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    const std::size_t aud_all_elems =
        static_cast<std::size_t>(n_audio + n_ref_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    const std::vector<float> init_vid_h = sample_standard_normal(vid_elems, stream_seed(req.seed, "base_video"));
    const std::vector<float> init_aud_h = sample_standard_normal(aud_elems, stream_seed(req.seed, "base_audio"));

    const int active_rows = n_video + n_audio;
    const plan::Layout plan_layout = make_plan_layout(total_rows, active_rows);
    const plan::Settings reuse_cfg = reuse_only_settings(extras_.attention);
    const plan::ModelDims plan_dims{
        .blocks = cfg_.num_layers,
        .heads = cfg_.q_heads,
        .head_dim = cfg_.head_dim,
        .hidden = cfg_.hidden,
        .kv_heads = cfg_.kv_heads,
        .boundary_dim = cfg_.mhc_dim(),
    };
    const bool want_reuse =
        (plan::reuse_max_blocks(reuse_cfg, plan_layout, cfg_.num_layers) > 0 && active_rows > 0 &&
         active_rows < total_rows);
    const std::size_t plan_state_b = want_reuse ? plan::state_bytes(reuse_cfg, plan_layout, plan_dims) : 0u;
    const bool use_tea = (extras_.attention.step_cache == plan::StepCache::tea);
    const bool use_taylor = (extras_.attention.step_cache == plan::StepCache::taylor);
    const bool step_cache_active = use_tea || use_taylor;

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
    const std::size_t o_aud_lat = take(aud_all_elems * sizeof(float));
    const std::size_t o_v_aud = take(aud_all_elems * sizeof(float));
    const std::size_t o_text = take(cached_prompt_.bf16_bits.size() * sizeof(std::uint16_t));
    const std::size_t o_coords = take(coords_h.size() * sizeof(RopeCoord));
    const std::size_t o_raw_t = take(static_cast<std::size_t>(total_rows) * sizeof(float));
    const std::size_t o_perm = take(mperm.perm.size() * sizeof(std::int32_t));
    const std::size_t o_inv_perm = take(mperm.inv_perm.size() * sizeof(std::int32_t));
    const std::size_t o_first = take(has_i2v ? (first_frame_lat_h.size() * sizeof(float)) : 0u);
    const std::size_t o_plan_state = take(plan_state_b);
    const std::size_t o_prev_vid = take(step_cache_active ? (vid_elems * sizeof(float)) : 0u);
    const std::size_t o_prev_aud = take(step_cache_active ? (aud_elems * sizeof(float)) : 0u);
    const std::size_t o_prev2_vid = take(use_taylor ? (vid_elems * sizeof(float)) : 0u);
    const std::size_t o_prev2_aud = take(use_taylor ? (aud_elems * sizeof(float)) : 0u);
    const std::size_t o_sums = take(step_cache_active ? (4u * sizeof(double)) : 0u);
    if (plan_resources_.cache) plan::sync(plan_resources_);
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
    void* d_plan_state = (plan_state_b > 0u) ? step_arena_.at(o_plan_state) : nullptr;
    auto* prev_v_vid = step_cache_active ? reinterpret_cast<float*>(step_arena_.at(o_prev_vid)) : nullptr;
    auto* prev_v_aud = step_cache_active ? reinterpret_cast<float*>(step_arena_.at(o_prev_aud)) : nullptr;
    auto* prev2_v_vid = use_taylor ? reinterpret_cast<float*>(step_arena_.at(o_prev2_vid)) : nullptr;
    auto* prev2_v_aud = use_taylor ? reinterpret_cast<float*>(step_arena_.at(o_prev2_aud)) : nullptr;
    auto* sums_dev = step_cache_active ? reinterpret_cast<double*>(step_arena_.at(o_sums)) : nullptr;

    PinnedUploader stage("magi2_step_stage");
    stage.upload(d_vid_lat, init_vid_h.data(), vid_elems * sizeof(float), stream);
    stage.upload(d_aud_lat, init_aud_h.data(), aud_elems * sizeof(float), stream);
    if (!ref_aud_rows_h.empty()) {
      stage.upload(d_aud_lat + aud_elems, ref_aud_rows_h.data(), ref_aud_rows_h.size() * sizeof(float), stream);
    }
    if (!ref_vid_rows_h.empty()) {
      stage.upload(d_vid_rows + vid_elems, ref_vid_rows_h.data(), ref_vid_rows_h.size() * sizeof(float), stream);
    }
    if (!cached_prompt_.bf16_bits.empty()) {
      stage.upload(d_text, cached_prompt_.bf16_bits.data(),
                   cached_prompt_.bf16_bits.size() * sizeof(std::uint16_t), stream);
    }
    stage.upload(d_coords, coords_h.data(), coords_h.size() * sizeof(RopeCoord), stream);
    stage.upload(d_perm, mperm.perm.data(), mperm.perm.size() * sizeof(std::int32_t), stream);
    stage.upload(d_inv_perm, mperm.inv_perm.data(), mperm.inv_perm.size() * sizeof(std::int32_t), stream);
    if (has_i2v) {
      stage.upload(d_first, first_frame_lat_h.data(), first_frame_lat_h.size() * sizeof(float), stream);
    }

    struct PlanSyncGuard {
      const plan::Resources* resources = nullptr;
      ~PlanSyncGuard() noexcept {
        if (resources && resources->cache) {
          try {
            plan::sync(*resources);
          } catch (...) {
          }
        }
      }
    };
    PlanSyncGuard plan_sync_guard{want_reuse ? &plan_resources_ : nullptr};
    if (want_reuse) {
      if (!plan_resources_.cache) plan_resources_ = plan::open(reuse_cfg);
      plan::begin(reuse_cfg, plan_layout, plan_dims, plan_resources_, d_plan_state, stream, false);
      plan::record_ref_cache_perf(reuse_cfg, plan_layout, req.steps, plan_resources_);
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

    const bool want_spark =
        (extras_.attention.variant == plan::Variant::spark && extras_.attention.topk > 0.0f &&
         extras_.attention.topk < 1.0f && total_rows >= extras_.attention.min_rows);
    const int qkv_chunk_rows = resolve_qkv_chunk_rows(extras_.attention, 0);
    const int reuse_tail_rows =
        (want_reuse && (n_ref_video > 0 || n_ref_audio > 0)) ? ((total_rows - active_rows) + n_audio) : 0;
    constexpr std::size_t k_work_headroom = std::size_t(512) << 20;
    for (int attempt = 0; attempt < 2; ++attempt) {
      const std::size_t delta_need =
          dit_.workspace_growth_bytes(total_rows, total_rows, sizes, want_spark, reuse_tail_rows, qkv_chunk_rows);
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

    dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark, reuse_tail_rows, qkv_chunk_rows);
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
    fwd.main_audio_rows = n_audio;
    fwd.sizes = sizes;
    fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
    fwd.spark_topk = extras_.attention.topk;
    fwd.qkv_chunk = qkv_chunk_rows;
    if (want_reuse) {
      fwd.plan_settings = &extras_.attention;
      fwd.plan_layout = &plan_layout;
      fwd.plan_resources = &plan_resources_;
      fwd.plan_state = d_plan_state;
    }

    bool have_prev = false;
    bool have_prev2 = false;
    bool have_metric = false;
    bool pending_metric = false;
    int consec_skips = 0;
    float last_v_rel_l1 = 0.0f;
    float last_a_rel_l1 = 0.0f;
    double h_sums[4] = {};

    for (int step = 0; step < req.steps; ++step) {
      throw_if_cancelled(cancel_flag_);
      const auto ts0 = Clock::now();
      hold_first_frame();

      const bool skip_step =
          step_cache_active &&
          plan::should_skip_step(extras_.attention, step, req.steps, last_v_rel_l1, have_metric, have_prev2,
                                 consec_skips, last_a_rel_l1, aud_elems > 0u);
      if (skip_step) {
        if (use_tea) {
          CUDA_CHECK(
              cudaMemcpyAsync(d_v_vid_lat, prev_v_vid, vid_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          if (aud_elems > 0u) {
            CUDA_CHECK(
                cudaMemcpyAsync(d_v_aud, prev_v_aud, aud_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
        } else {
          plan::forecast_x0_gpu(prev_v_vid, prev2_v_vid, d_v_vid_lat, vid_elems, extras_.attention.taylor_alpha,
                                stream);
          if (aud_elems > 0u) {
            plan::forecast_x0_gpu(prev_v_aud, prev2_v_aud, d_v_aud, aud_elems, extras_.attention.taylor_alpha, stream);
          }
        }
        ++consec_skips;
      } else {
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
        fwd.step = step;
        fwd.steps = req.steps;
        fwd.spark_enabled = spark_active_for_step(extras_.attention, step, req.steps, total_rows);
        dit_.forward(fwd, stream);
        tela::magi2::ops::unpatchify_video(d_v_vid_rows, d_v_vid_lat, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                           cfg_.video_in_channels, stream);
        consec_skips = 0;

        if (step_cache_active) {
          if (have_prev) {
            plan::rel_l1_accum_gpu(d_v_vid_lat, prev_v_vid, vid_elems, sums_dev, stream);
            if (aud_elems > 0u) {
              plan::rel_l1_accum_gpu(d_v_aud, prev_v_aud, aud_elems, sums_dev + 2, stream);
            }
            pending_metric = true;
            if (use_taylor) {
              std::swap(prev_v_vid, prev2_v_vid);
              std::swap(prev_v_aud, prev2_v_aud);
              have_prev2 = true;
            }
          } else {
            have_prev = true;
          }
          CUDA_CHECK(
              cudaMemcpyAsync(prev_v_vid, d_v_vid_lat, vid_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          if (aud_elems > 0u) {
            CUDA_CHECK(
                cudaMemcpyAsync(prev_v_aud, d_v_aud, aud_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
        }
      }

      const float dt_v = sched.video_ts[static_cast<std::size_t>(step)] - sched.video_ts[static_cast<std::size_t>(step + 1)];
      const float dt_a = sched.audio_ts[static_cast<std::size_t>(step)] - sched.audio_ts[static_cast<std::size_t>(step + 1)];
      tela::magi2::ops::euler_step_f32(d_vid_lat, d_v_vid_lat, dt_v, vid_elems, stream);
      tela::magi2::ops::euler_step_f32(d_aud_lat, d_v_aud, dt_a, aud_elems, stream);
      hold_first_frame();

      if (pending_metric) {
        stage.download(h_sums, sums_dev, (aud_elems > 0u ? 4u : 2u) * sizeof(double), stream);
        last_v_rel_l1 = static_cast<float>(h_sums[0] / (h_sums[1] + 1e-8));
        if (aud_elems > 0u) last_a_rel_l1 = static_cast<float>(h_sums[2] / (h_sums[3] + 1e-8));
        have_metric = true;
        pending_metric = false;
      } else {
        gpu::sync_setup(stream);
      }
      const double this_step_ms = elapsed_ms(ts0);
      if (step_cache_active) {
        if (skip_step) {
          log("step_cache",
              use_tea ? std::format("step={}/{} mode=tea action=skip rel_l1={:.4f} thresh={:.4f} ms={:.2f}", step,
                                    req.steps, last_v_rel_l1, extras_.attention.tea_threshold, this_step_ms)
                      : std::format("step={}/{} mode=taylor action=forecast alpha={:.3f} ms={:.2f}", step, req.steps,
                                    extras_.attention.taylor_alpha, this_step_ms));
        } else if (have_metric && step + 1 < req.steps) {
          log("step_cache",
              std::format("step={}/{} mode={} action=compute v_l1={:.4f} a_l1={:.4f} thresh={:.4f} ms={:.1f}", step,
                          req.steps, use_tea ? "tea" : "taylor", last_v_rel_l1, last_a_rel_l1,
                          extras_.attention.tea_threshold, this_step_ms));
        }
      }
      step_ms.push_back(this_step_ms);
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, step + 1, req.steps, cfg_.num_layers, cfg_.num_layers, req.width,
                    req.height, lat_t);
    }
    if (want_reuse && plan_resources_.cache) {
      plan::sync(plan_resources_);
      plan_sync_guard.resources = nullptr;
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
      decode_outputs(req, len, stage, d_vid_lat, d_aud_lat, res, stream);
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
    plan::release_caches(plan_resources_);
    clear_encode_cache();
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
  void clear_encode_cache() noexcept {
    encode_track_.invalidate_all();
    cached_prompt_ = {};
    cached_first_frame_ = {};
    cached_ref_images_ = {};
    cached_mperm_ = {};
    cached_coords_.clear();
  }

  void encode_text_features(const ExtractedRefs& refs, const char* prompt, std::vector<__nv_bfloat16>& text_feats_h,
                            int& l_text, cudaStream_t stream) {
    if (!text_enc_) {
      qwen35::OpenOptions qopts{};
      qopts.device = device_;
      if (vram_budget_.has_value()) qopts.vram_budget_bytes = *vram_budget_;
      text_enc_ = qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
    }
    TextEvictGuard evict_guard{text_enc_.get()};
    TELA_CHECK(text_enc_->tokenizer() != nullptr, "magi2: Qwen3.5 encoder has no tokenizer");
    const std::string raw_prompt = prompt ? std::string(prompt) : std::string{};
    const std::string formatted = format_text(raw_prompt);
    const int tap_layer = std::min(k_qwen35_feature_layer, text_enc_->default_feature_layer());
    const std::array<int, 1> taps = {tap_layer};
    qwen35::EncodeRequest er{};
    er.tap_layers = taps;
    er.apply_final_norm = false;

    TokenizedPrompt tok{};
    std::vector<qwen35::ImageRef> qimgs;
    std::vector<PreparedQwenVideo> qwen_vids;
    if (refs.has_visual()) {
      if (!text_enc_->has_vision()) {
        throw parse::ValidationError(
            "magi2: --ref image/video references require a Qwen3.5 safetensors checkpoint containing model.visual.* "
            "weights (e.g. qwen3.5_27b_w4a8_int.safetensors); the loaded text encoder has no vision tower",
            "text_encoder");
      }
      const qwen35::VisionConfig& vc = text_enc_->config().vision;
      std::vector<RefSlot> ref_slots;
      ref_slots.reserve(refs.pics.size() + refs.vids.size() + static_cast<std::size_t>(refs.standalone_audio_count));
      for (const tela_picture& pic : refs.pics) {
        const auto [hb, wb] = vae::smart_resize_pixels(pic.height, pic.width, vc.patch_size, vc.spatial_merge);
        ref_slots.push_back(RefSlot{RefKind::image, hb / vc.patch_size, wb / vc.patch_size, {}});
      }
      qwen_vids.reserve(refs.vids.size());
      for (const tela_video& vid : refs.vids) {
        PreparedQwenVideo qv = prepare_qwen_video(vid.rgb, vid.frames, vid.width, vid.height,
                                                  static_cast<double>(vid.fps), vc.patch_size, vc.temporal_patch,
                                                  vc.spatial_merge);
        ref_slots.push_back(RefSlot{RefKind::video, qv.grid_h, qv.grid_w, qv.pair_timestamps});
        qwen_vids.push_back(std::move(qv));
      }
      for (int a = 0; a < refs.standalone_audio_count; ++a) {
        ref_slots.push_back(RefSlot{RefKind::audio, 0, 0, {}});
      }

      tok = tokenize_multimodal_prompt(*text_enc_->tokenizer(), formatted, ref_slots, vc.spatial_merge);
      qimgs.reserve(tok.vision_spans.size());
      for (const VisionSpan& sp : tok.vision_spans) {
        if (sp.kind == RefKind::image) {
          const tela_picture& pic = refs.pics[static_cast<std::size_t>(sp.image_index)];
          qimgs.push_back(
              qwen35::ImageRef{pic.rgb, pic.width, pic.height, sp.token_offset, sp.grid_h, sp.grid_w, nullptr});
        } else {
          const PreparedQwenVideo& qv = qwen_vids[static_cast<std::size_t>(sp.image_index)];
          const int f0 = sp.pair_index * vc.temporal_patch;
          const int f1 = std::min(f0 + vc.temporal_patch - 1, qv.frames - 1);
          const std::size_t fb = checked::mul(checked::mul(std::size_t(qv.width), std::size_t(qv.height)), 3u);
          qimgs.push_back(qwen35::ImageRef{qv.rgb.data() + static_cast<std::size_t>(f0) * fb, qv.width, qv.height,
                                           sp.token_offset, sp.grid_h, sp.grid_w,
                                           qv.rgb.data() + static_cast<std::size_t>(f1) * fb});
        }
      }
      er.ids = tok.ids;
      er.images = qimgs;
      er.pos_t = tok.pos_t;
      er.pos_h = tok.pos_h;
      er.pos_w = tok.pos_w;
    } else if (refs.standalone_audio_count > 0) {
      const std::vector<RefKind> aud_refs(static_cast<std::size_t>(refs.standalone_audio_count), RefKind::audio);
      tok = tokenize_prompt(*text_enc_->tokenizer(), formatted, aud_refs);
      er.ids = tok.ids;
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
  }

  void decode_outputs(const RequestOptions& req, const LatentLengths& len, PinnedUploader& stage,
                      const float* d_vid_lat, const float* d_aud_lat, engine::RenderResult& res, cudaStream_t stream) {
    const int lat_t = len.video_t;
    const int lat_h = req.height / k_vae_spatial_stride;
    const int lat_w = req.width / k_vae_spatial_stride;
    const int n_audio = len.audio_a;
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

    decode::VaeCleanup decode_guard{stream, &turbo_vae_, &audio_vae_, &codec_arena_, nullptr};

    if (need_video_dec) {
      if (!turbo_vae_) turbo_vae_ = tela::magi2::TurboVAED::load(extras_.turbo_vae, stream);
      decode::VideoFrames vid =
          decode::video_latent(*turbo_vae_, d_vid_lat, lat_t, lat_h, lat_w, len.tail, codec_arena_, stage, stream);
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
      res.audio = decode::audio_latent(*audio_vae_, d_aud_lat, n_audio, codec_arena_, stage, stream);
      audio_vae_->free_vram(stream);
      audio_vae_.reset();
      codec_arena_.release();
    }
    decode_guard.dismiss();
  }
  void release_vram_impl(cudaStream_t stream) noexcept {
    const gpu::NothrowDeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    try {
      plan::release_caches(plan_resources_);
      plan::close(plan_resources_);
    } catch (...) {
    }
    clear_encode_cache();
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
  bool is_cache_ = true;
  int default_steps_ = 16;
  gpu::Profile profile_{};
  Config cfg_{};
  bool is_ready_ = false;
  bool is_parked_ = false;

  Dit dit_;
  Arena step_arena_;
  Arena codec_arena_;
  plan::Resources plan_resources_;
  cache::PieceTrack<k_encode_piece_count> encode_track_;
  fs::path encode_store_dir_;
  std::unique_ptr<BlobStore> encode_store_;
  PromptBlob cached_prompt_{};
  FirstFrameBlob cached_first_frame_{};
  RefImagesBlob cached_ref_images_{};
  ModalityPerm cached_mperm_{};
  std::vector<RopeCoord> cached_coords_;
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
  f.decode_latents = &decode::latents;
  return f;
}

}  // namespace tela::models::magi2

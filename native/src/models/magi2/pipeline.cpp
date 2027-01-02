#include "models/magi2/pipeline.h"

#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/scope_guard.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/memory_plan.h"
#include "lora/lora.h"
#include "models/common/blob_store.h"
#include "models/common/cache.h"
#include "models/common/checkpoint.h"
#include "models/common/fit.h"
#include "models/common/observer.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/cond_media.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
#include "models/magi2/dit.h"
#include "models/magi2/encode_cache.h"
#include "models/magi2/hessian_capture.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/quant_plan.h"
#include "models/magi2/quantize.h"
#include "models/magi2/ref_media.h"
#include "models/magi2/stitch.h"
#include "models/magi2/resume.h"
#include "models/magi2/sampling.h"
#include "models/magi2/schedule.h"
#include "models/magi2/turbo_vaed.h"
#include "models/magi2/vram_plan.h"
#include "models/magi2/windowed.h"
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
#include <numeric>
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

constexpr std::array<engine::OptionDef, 47> k_family_options = {{
    {"video-vae", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"turbo-vae", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"audio-vae", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"audio-latent-stats", engine::OptionKind::model_asset, engine::HttpMode::deny, engine::OptionRole::none, "vae"},
    {"dit-config", engine::OptionKind::host_path, engine::HttpMode::deny},
    {"first-frame", engine::OptionKind::media_input, engine::HttpMode::upload_only, engine::OptionRole::first_frame},
    {"last-frame", engine::OptionKind::media_input, engine::HttpMode::upload_only, engine::OptionRole::last_frame},
    {"dub", engine::OptionKind::media_input, engine::HttpMode::upload_only},
    {"canvas", engine::OptionKind::media_input, engine::HttpMode::upload_only},
    {"extend", engine::OptionKind::media_input, engine::HttpMode::upload_only},
    {"audio", engine::OptionKind::text, engine::HttpMode::allow},
    {"pins", engine::OptionKind::text, engine::HttpMode::allow},
    {"ref", engine::OptionKind::text, engine::HttpMode::allow},
    {"refmod", engine::OptionKind::model_asset, engine::HttpMode::bare_model_id, engine::OptionRole::none, "refmods",
     true},
    {"knots", engine::OptionKind::text, engine::HttpMode::allow},
    {"denoise", engine::OptionKind::number, engine::HttpMode::allow},
    {"guidance", engine::OptionKind::text, engine::HttpMode::allow},
    {"slg", engine::OptionKind::text, engine::HttpMode::allow},
    {"shift", engine::OptionKind::text, engine::HttpMode::allow},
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
    {"window-frames", engine::OptionKind::integer, engine::HttpMode::allow},
    {"window-overlap", engine::OptionKind::integer, engine::HttpMode::allow},
    {"window-rope", engine::OptionKind::text, engine::HttpMode::allow},
    {"window-blend", engine::OptionKind::text, engine::HttpMode::allow},
    {"prefix-noise-aug", engine::OptionKind::number, engine::HttpMode::allow},
    {"stop-after-step", engine::OptionKind::integer, engine::HttpMode::deny, engine::OptionRole::latent_only},
    {"stop-preview", engine::OptionKind::flag, engine::HttpMode::deny, engine::OptionRole::latent_only},
    {"resume", engine::OptionKind::host_path, engine::HttpMode::deny},
    {"resume-dir", engine::OptionKind::host_path, engine::HttpMode::deny},
}};

engine::ModelSpec make_model_spec(const Config& cfg) noexcept {
  engine::ModelSpec s{};
  s.family = "magi2";
  s.total_blocks = cfg.num_layers;
  s.spatial_multiple = k_vae_spatial_stride;
  s.latent_channels = cfg.video_in_channels;
  s.default_fps = 25.0f;
  s.guide_target_fps = 0.f;
  s.supports_video = true;
  s.supports_audio = true;
  s.requires_prompt = true;
  s.is_upscaler = false;
  s.supports_image = true;
  s.supports_controlnet = false;
  s.supports_dials = false;
  s.supports_prompt_refs = true;
  s.supports_spectral_trace = false;
  s.bare_audio_is_forced = true;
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
  (void)parse_extras(opts, 0, !opts.checkpoint.empty());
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

std::size_t checkpoint_file_bytes(const fs::path& p) noexcept {
  if (p.empty()) return 0u;
  std::error_code ec;
  if (fs::is_regular_file(p, ec)) {
    const auto sz = fs::file_size(p, ec);
    return ec ? 0u : static_cast<std::size_t>(sz);
  }
  if (!fs::is_directory(p, ec)) return 0u;
  std::size_t total = 0u;
  for (const auto& ent : fs::directory_iterator(p, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const std::string ext = parse::ascii_lower(parse::utf8_from_path(ent.path().extension()));
    if (ext == ".safetensors" || ext == ".gguf") {
      const auto sz = ent.file_size(ec);
      if (!ec) total = vram::sat_add(total, static_cast<std::size_t>(sz));
    }
  }
  return total;
}

const char* hud_quant_label(WeightFormat fmt) noexcept {
  switch (fmt) {
    case WeightFormat::bf16: return "BF16";
    case WeightFormat::int8_convrot: return "INT8";
    case WeightFormat::asym_w4a8_int8: return "W4A8";
    case WeightFormat::w3a8_int8: return "W3A8";
    case WeightFormat::convrot_w4a4: return "W4A4";
    case WeightFormat::nvfp4: return "NVFP4";
    case WeightFormat::fp8_e4m3: return "FP8";
    case WeightFormat::exl3: return "EXL3";
  }
  return "BF16";
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path models_dir;
  fs::path text_encoder_path;
  fs::path tokenizer_path;
  fs::path capture_hessians;
  engine::PreviewMode preview_mode = engine::PreviewMode::auto_;
  FamilyExtras extras{};
  std::vector<lora::File> loras;
  WeightBudgetConfig budget_cfg{};
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool strict_fastpath = false;
  bool is_decode = true;
  bool is_cache = true;
  bool is_oneshot = false;
  int default_steps = 16;
  gpu::Profile profile{};
  Config cfg{};
  QuantSummary quant{};
};

class Magi2StepObserver final : public model::StepObserver {
 public:
  struct Params {
    const std::atomic<bool>* cancel = nullptr;
    tela_progress_fn fn = nullptr;
    void* ctx = nullptr;
    PinnedUploader* stage = nullptr;
    std::vector<double>* step_ms = nullptr;
    fs::path resume_dir;
    ResumeMetadata base_meta{};
    std::array<std::int64_t, 4> video_shape{};
    std::array<std::int64_t, 2> audio_shape{};
    std::size_t vid_elems = 0;
    std::size_t aud_elems = 0;
    int width = 0;
    int height = 0;
    int num_layers = 0;
    int stop_after_step = 0;
    engine::PreviewMode preview_mode = engine::PreviewMode::auto_;
    tela_progress_event base_progress{};
  };

  explicit Magi2StepObserver(Params p) : p_(std::move(p)) {}

  bool should_cancel() const noexcept override {
    return p_.cancel != nullptr && p_.cancel->load(std::memory_order_acquire);
  }

  void on_block(const model::BlockEvent& ev) override {
    if (should_cancel()) throw model::CancelledError("render cancelled");
    if (!p_.fn) return;
    tela_progress_event progress = p_.base_progress;
    progress.stage = TELA_STAGE_BLOCK;
    progress.step = ev.step;
    progress.steps = ev.total_steps;
    progress.block = ev.block;
    progress.blocks = ev.total_blocks;
    progress.width = p_.width;
    progress.height = p_.height;
    progress.dit_ms = dit_ms_;
    progress.cuda_stream = ev.cuda_stream;
    p_.fn(p_.ctx, &progress);
  }

  model::StepAction on_step_x0(const model::StepEvent& ev) override {
    if (should_cancel()) return model::StepAction::abort;
    if (p_.step_ms != nullptr) p_.step_ms->push_back(ev.step_ms);
    dit_ms_ = (dit_ms_ < 0.0 ? 0.0 : dit_ms_) + ev.step_ms;

    auto* stream = static_cast<cudaStream_t>(ev.cuda_stream);
    if (!p_.resume_dir.empty() && ev.step < ev.total_steps && p_.stage != nullptr && ev.video_xt != nullptr) {
      std::vector<float> h_vid_xt(p_.vid_elems);
      p_.stage->download(h_vid_xt.data(), ev.video_xt, p_.vid_elems * sizeof(float), stream);
      std::vector<float> h_aud_xt;
      if (p_.aud_elems > 0u && ev.audio_xt != nullptr) {
        h_aud_xt.resize(p_.aud_elems);
        p_.stage->download(h_aud_xt.data(), ev.audio_xt, p_.aud_elems * sizeof(float), stream);
      }
      std::vector<float> h_prev_v;
      if (ev.prev_x0_video != nullptr) {
        h_prev_v.resize(p_.vid_elems);
        p_.stage->download(h_prev_v.data(), ev.prev_x0_video, p_.vid_elems * sizeof(float), stream);
      }
      std::vector<float> h_prev_a;
      if (p_.aud_elems > 0u && ev.prev_x0_audio != nullptr) {
        h_prev_a.resize(p_.aud_elems);
        p_.stage->download(h_prev_a.data(), ev.prev_x0_audio, p_.aud_elems * sizeof(float), stream);
      }
      ResumeMetadata md = p_.base_meta;
      md.step = ev.step;
      md.total_steps = ev.total_steps;
      md.sigma_v = ev.sigma;
      md.sigma_a = ev.sigma_audio;
      const fs::path dst = p_.resume_dir / std::format("step_{:02d}.safetensors", ev.step);
      save_step_checkpoint(dst, md, h_vid_xt, p_.video_shape, h_aud_xt, p_.audio_shape, h_prev_v, h_prev_a);
    }

    if (p_.fn) {
      tela_progress_event progress = p_.base_progress;
      progress.stage = TELA_STAGE_STEP_X0;
      progress.step = std::max(0, ev.step - 1);
      progress.steps = ev.total_steps;
      progress.block = p_.num_layers;
      progress.blocks = p_.num_layers;
      progress.width = p_.width;
      progress.height = p_.height;
      progress.video_t = ev.video_t;
      progress.video_h = ev.video_h;
      progress.video_w = ev.video_w;
      progress.latent_channels = ev.channels;
      progress.denoised = (p_.preview_mode != engine::PreviewMode::off) ? ev.video_x0 : nullptr;
      progress.is_device = ev.is_device ? 1 : 0;
      progress.stage_ms = ev.step_ms;
      progress.dit_ms = dit_ms_;
      progress.cuda_stream = ev.cuda_stream;
      p_.fn(p_.ctx, &progress);
    }

    if (p_.stop_after_step > 0 && ev.step >= p_.stop_after_step) {
      return model::StepAction::early_stop;
    }
    return model::StepAction::continue_;
  }

 private:
  Params p_;
  double dit_ms_ = -1.0;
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

ExtractedRefs extract_and_validate_refs(const tela_inputs& in, const FamilyExtras& extras,
                                        std::span<const engine::Picture> extra_ref_pics, bool has_forced_audio,
                                        bool has_last_frame, bool has_dub, bool has_canvas) {
  ExtractedRefs refs{};
  refs.pics.reserve(static_cast<std::size_t>(std::max(0, in.sheet_count)) + extra_ref_pics.size());
  if (in.sheet_count > 0) {
    if (in.sheets == nullptr) throw parse::ValidationError("magi2: null reference images pointer", "ref");
    for (int i = 0; i < in.sheet_count; ++i) {
      const tela_picture& pic = in.sheets[i];
      if (pic.rgb == nullptr || pic.width <= 0 || pic.height <= 0) {
        throw parse::ValidationError("magi2: invalid reference image at slot " + std::to_string(i), "ref");
      }
      refs.pics.push_back(pic);
    }
  }
  for (std::size_t ri = 0; ri < extra_ref_pics.size(); ++ri) {
    const engine::Picture& ep = extra_ref_pics[ri];
    tela_picture tp{};
    tp.rgb = ep.rgb.data();
    tp.width = ep.width;
    tp.height = ep.height;
    tp.window_mask = extras.refs[ri].window_mask;
    refs.pics.push_back(tp);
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
  } else if (!has_forced_audio && in.audio != nullptr && in.audio_samples > 0) {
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

  if (refs.has_i2v() || refs.has_visual() || has_last_frame || has_dub || has_canvas) {
    if (extras.video_vae.empty()) {
      throw parse::ValidationError(
          "magi2: --video-vae is required for I2V, --last-frame, --pins, --ref, --canvas, or --dub encoding",
          "video-vae");
    }
    engine::check_file(extras.video_vae, "video-vae");
  }
  if (!raw_audios.empty() || has_forced_audio) {
    if (extras.audio_vae.empty() || extras.audio_latent_stats.empty()) {
      throw parse::ValidationError(
          "magi2: audio references and forced --audio require --audio-vae and --audio-latent-stats for EAR-VAE encoding",
          extras.audio_vae.empty() ? "audio-vae" : "audio-latent-stats");
    }
    engine::check_file(extras.audio_vae, "audio-vae");
    engine::check_file(extras.audio_latent_stats, "audio-latent-stats");
    if (!raw_audios.empty()) {
      refs.prepared_audios.reserve(raw_audios.size());
      refs.audio_parents.reserve(raw_audios.size());
      for (const RawAudio& a : raw_audios) {
        refs.prepared_audios.push_back(prepare_reference_audio(a.pcm, a.samples, a.channels, a.rate));
        refs.audio_parents.push_back(a.parent_video);
      }
    }
  }
  return refs;
}

void encode_audio_refs(const ExtractedRefs& refs, const Config& cfg, const fs::path& audio_vae_path,
                       const fs::path& audio_stats_path, Arena& codec_arena, PinnedUploader& stage,
                       std::vector<float>& ref_aud_rows_h, RefCoordSpecs& ref_specs, cudaStream_t stream) {
  auto enc_audio = tela::magi2::AudioVae::load_encoder(audio_vae_path, audio_stats_path, stream);
  CodecCleanup<tela::magi2::AudioVae> audio_cleanup{enc_audio.get(), &codec_arena, stream};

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
    codec_arena.ensure(checked::add(o_ws, checked::round_up(enc_ws, 256u)));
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

std::size_t wan_encode_bytes(const fs::path& vae_path, int frames, int height, int width,
                             std::size_t lat_elems) noexcept {
  constexpr int k_t = wan_vae::k_temporal_ratio;
  constexpr int k_s = wan_vae::k_spatial_ratio;
  const int raw_f = std::max(1, frames);
  const int f = (raw_f == 1) ? 1 : 1 + ((raw_f - 1 + k_t - 1) / k_t) * k_t;
  const int h = ((std::max(k_s, height) + k_s - 1) / k_s) * k_s;
  const int w = ((std::max(k_s, width) + k_s - 1) / k_s) * k_s;
  const std::size_t rgb_b = static_cast<std::size_t>(f) * 3u * static_cast<std::size_t>(h) *
                            static_cast<std::size_t>(w) * sizeof(float);
  const std::size_t lat_b = lat_elems * sizeof(float);
  const std::size_t io_b = vram::sat_add(rgb_b, lat_b);
  wan_vae::Config vcfg{};
  if (!vae_path.empty()) {
    try {
      vcfg = wan_vae::Config::load(Safetensors(vae_path));
    } catch (...) {
    }
  }
  try {
    const int min_tile = wan_vae::k_spatial_tile_candidates.back();
    const std::size_t vae_vram = wan_vae::Encoder::estimate_vram_bytes(vcfg, f, h, w, f == 1, min_tile);
    return vram::sat_add(vae_vram, io_b);
  } catch (...) {
    return vram::sat_add(checkpoint_file_bytes(vae_path), io_b);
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
    switch (dit_.is_loaded() ? dit_.weights().quant_summary().moe_w13_format : probed_quant_.moe_w13_format) {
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
    std::size_t total = dit_.vram_bytes() + step_arena_.capacity() + sampler_arena_.capacity() +
                        codec_arena_.capacity() + plan::vram_bytes(plan_resources_);
    if (text_enc_) total += text_enc_->vram_bytes();
    if (turbo_vae_) total += turbo_vae_->vram_bytes();
    if (audio_vae_) total += audio_vae_->vram_bytes();
    return total;
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    st.host_resident_bytes = plan::host_bytes(plan_resources_);
    if (io_stage_) st.host_resident_bytes += io_stage_->pinned_bytes();
    if (!dit_.is_loaded()) return st;
    const PieceSummary ps = dit_.weights().summary();
    st.host_resident_bytes += ps.tier1_bytes;
    if (const PinnedUploader* up = dit_.weights().uploader()) st.host_resident_bytes += up->pinned_bytes();
    st.spill_bytes = 0u;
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
    plan.models_dir = opts.has_explicit_models ? opts.models : fs::path{};
    plan.text_encoder_path = opts.text_encoder;
    plan.tokenizer_path = opts.tokenizer;
    plan.capture_hessians = opts.capture_hessians;
    plan.preview_mode = opts.preview;
    plan.extras = parse_extras(opts, 0, false);
    plan.loras = opts.loras;
    plan.budget_cfg.vram_cap_bytes = opts.vram_budget_bytes;
    plan.budget_cfg.allow_resident_weights = opts.allow_resident_weights();
    plan.budget_cfg.host_pin_budget_bytes = resolve_optional_budget(opts.ram_budget_bytes);
    plan.cuda_graph = opts.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.strict_fastpath = opts.is_strict_fastpath || perf::strict_fastpath();
    plan.is_decode = opts.is_decode;
    plan.is_cache = opts.is_cache;
    plan.is_oneshot = opts.is_oneshot;
    plan.default_steps = (opts.steps > 0) ? opts.steps : 16;
    plan.profile = profile;

    if (plan.ckpt_path.empty()) {
      throw parse::ValidationError("magi2: checkpoint path is required", "checkpoint");
    }
    if (plan.is_decode || plan.extras.stop_preview) {
      if (!plan.extras.turbo_vae.empty()) engine::check_file(plan.extras.turbo_vae, "turbo-vae");
      if (!plan.extras.audio_vae.empty()) engine::check_file(plan.extras.audio_vae, "audio-vae");
      if (!plan.extras.audio_latent_stats.empty()) {
        engine::check_file(plan.extras.audio_latent_stats, "audio-latent-stats");
      }
    }

    const checkpoint::Meta probed = checkpoint::probe(plan.ckpt_path);
    if (const Safetensors* st = checkpoint::as_safetensors(probed)) {
      plan.cfg = Config::load(*st, &plan.quant, plan.extras.dit_config);
    } else {
      plan.cfg = plan.extras.dit_config.empty() ? Config::magi2_482b() : Config::load_json(plan.extras.dit_config);
      validate(plan.cfg);
    }
    plan.extras = parse_extras(opts, plan.cfg.num_layers, true);
    plan.budget_cfg.enable_tier1 = plan.extras.enable_tier1;
    const bool has_extra_init =
        !plan.extras.canvas.empty() || !plan.extras.first_frame.empty() || !plan.extras.dub_video.empty();
    validate_conditioning(plan.extras, has_extra_init, plan.cfg.num_layers);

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
        is_ready_ && dit_.has_layout() && plan.ckpt_path == ckpt_path_ && plan.device == device_ &&
        plan.extras.dit_config == extras_.dit_config;
    const bool same_budget = (plan.budget_cfg == budget_cfg_) && !is_parked_;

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
      WeightLoadOptions lo{};
      lo.device = plan.device;
      lo.budget = plan.budget_cfg;
      lo.config_json = plan.extras.dit_config;
      dit_.prepare_layout(plan.ckpt_path, lo, plan.profile, plan.loras);
      dit_.set_cuda_graph(plan.cuda_graph);
      dit_.set_cancel_flag(cancel_flag_);
    } else {
      if (dit_.is_loaded()) {
        ScopeGuard park_on_err([&] {
          dit_.park_unpinned(stream);
          is_parked_ = true;
        });
        if (plan.action == WeightAction::rebudget) {
          const std::size_t target =
              plan.budget_cfg.allow_resident_weights
                  ? vram::usable_bytes(plan.device, dit_.vram_bytes(), plan.budget_cfg.vram_cap_bytes, 0)
                  : 0u;
          (void)dit_.rebudget(target, plan.budget_cfg, stream);
          if (plan.strict_fastpath && dit_.weights().summary().tier1_partial_pin) {
            throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
          }
        }
        if (loras_changed) {
          dit_.set_loras(plan.loras, stream);
        }
        park_on_err.dismiss();
      } else if (loras_changed) {
        dit_.set_planned_loras(plan.loras);
      }
      if (plan.text_encoder_path != text_encoder_path_ || plan.tokenizer_path != tokenizer_path_ ||
          plan.device != device_ || plan.budget_cfg.vram_cap_bytes != budget_cfg_.vram_cap_bytes) {
        if (text_enc_) text_enc_->evict();
        text_enc_.reset();
        text_pin_bytes_ = 0u;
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
    checkpoint_hash_ = compute_checkpoint_hash(ckpt_path_);
    models_dir_ = std::move(plan.models_dir);
    text_encoder_path_ = std::move(plan.text_encoder_path);
    tokenizer_path_ = std::move(plan.tokenizer_path);
    capture_hessians_ = std::move(plan.capture_hessians);
    preview_mode_ = plan.preview_mode;
    extras_ = std::move(plan.extras);
    loras_ = std::move(plan.loras);
    budget_cfg_ = plan.budget_cfg;
    cuda_graph_ = plan.cuda_graph;
    strict_fastpath_ = plan.strict_fastpath;
    is_decode_ = plan.is_decode;
    is_cache_ = plan.is_cache;
    is_oneshot_ = plan.is_oneshot;
    default_steps_ = plan.default_steps;
    profile_ = plan.profile;
    cfg_ = plan.cfg;
    probed_quant_ = plan.quant;
    is_parked_ = !dit_.is_loaded();
    is_ready_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    const auto t_total0 = Clock::now();
    TELA_CHECK(is_ready_ && dit_.has_layout(), "magi2: render called before configure");
    throw_if_cancelled(cancel_flag_);
    const gpu::DeviceGuard dg(device_);
    ScopeGuard scratch_guard([&] {
      release_scratch(stream);
      codec_arena_.release();
    });
    const bool has_dub = !extras_.dub_video.empty();
    const bool has_forced_audio = (extras_.audio_mode == AudioInputMode::forced);
    const bool audio_disabled = (extras_.audio_mode == AudioInputMode::none);
    if (has_dub && (has_forced_audio || audio_disabled)) {
      throw parse::ValidationError("magi2: --dub cannot be combined with --audio none or forced --audio", "dub");
    }

    double restore_ms = 0.0;

    std::vector<engine::Picture> extra_ref_pics;
    extra_ref_pics.reserve(extras_.refs.size());
    for (const RefSpec& rs : extras_.refs) {
      engine::check_file(rs.path, "ref");
      extra_ref_pics.push_back(engine::read_picture(rs.path));
    }

    RequestOptions req{};
    req.fps = extras_.fps;
    req.seconds = extras_.seconds;
    req.shift = extras_.shift;
    req.audio_shift = extras_.audio_shift;
    req.steps = extras_.knots.empty() ? default_steps_ : (static_cast<int>(extras_.knots.size()) - 1);
    req.seed = in.seed;
    if (in.width > 0 && in.height > 0) {
      req.width = in.width;
      req.height = in.height;
    } else if (!extras_.resolution.empty() || !extras_.aspect_ratio.empty()) {
      const auto wh = lookup_preset_size(extras_.resolution.empty() ? "540p" : extras_.resolution,
                                         extras_.aspect_ratio.empty() ? "16:9" : extras_.aspect_ratio);
      req.width = wh->first;
      req.height = wh->second;
    } else if (!extras_.refs.empty() && extras_.refs[0].fit_mode != RefFitMode::none) {
      const auto [fw, fh] = fit_ref_size(extra_ref_pics[0].width, extra_ref_pics[0].height, extras_.refs[0].fit_mode,
                                         extras_.refs[0].megapixels, 896, 512);
      req.width = fw;
      req.height = fh;
    } else if (in.sheets != nullptr && in.sheet_count > 0 && in.sheets[0].width > 0 && in.sheets[0].height > 0 &&
               in.sheets[0].megapixels > 0.0) {
      const auto [fw, fh] = fit_ref_size(in.sheets[0].width, in.sheets[0].height, RefFitMode::mp,
                                         in.sheets[0].megapixels, 896, 512);
      req.width = fw;
      req.height = fh;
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
    const int n_audio = audio_disabled ? 0 : len.audio_a;
    const int total_video_frames = 1 + k_vae_temporal_stride * (lat_t - 1) + len.tail;

    const bool has_last_frame = !extras_.last_frame.empty();
    const bool has_canvas = !extras_.canvas.empty();
    const ExtractedRefs refs = extract_and_validate_refs(in, extras_, extra_ref_pics, has_forced_audio,
                                                         has_last_frame, has_dub, has_canvas);
    const LoadedRefMods refmods = load_refmods(extras_.refmods, k_magi2_refmod_schema, models_dir_);
    if (refs.pics.size() + refmods.images.size() > static_cast<std::size_t>(k_max_ref_images)) {
      throw parse::ValidationError(
          "magi2: total reference images (live + refmod) exceed limit of " + std::to_string(k_max_ref_images),
          "refmod");
    }
    if (refs.vids.size() + refmods.videos.size() > static_cast<std::size_t>(k_max_ref_videos)) {
      throw parse::ValidationError(
          "magi2: total reference videos (live + refmod) exceed limit of " + std::to_string(k_max_ref_videos),
          "refmod");
    }
    if (static_cast<std::size_t>(refs.standalone_audio_count) + refmods.audios.size() >
        static_cast<std::size_t>(k_max_ref_audios)) {
      throw parse::ValidationError(
          "magi2: total standalone reference audios (live + refmod) exceed limit of " +
              std::to_string(k_max_ref_audios),
          "refmod");
    }
    const bool has_i2v = refs.has_i2v();
    const bool has_init_latent = has_i2v || has_canvas || has_dub;
    validate_conditioning(extras_, has_init_latent, cfg_.num_layers);
    if (!has_dub) {
      validate_pin_sources(extras_.pins, refs.pics.size(), has_i2v);
    }
    const std::vector<std::uint8_t> pinned_lat_frames =
        has_dub ? std::vector<std::uint8_t>(static_cast<std::size_t>(lat_t), 1u)
                : resolve_pin_mask(extras_.pins, total_video_frames, lat_t, has_i2v, has_last_frame);
    const float eff_cfg_scale = resolve_effective_cfg(in.cfg_scale, extras_.cfg_scale, extras_.guidance);
    const std::string eff_prompt_neg =
        (in.prompt_neg != nullptr && *in.prompt_neg != '\0') ? std::string(in.prompt_neg) : extras_.prompt_neg;
    const bool need_uncond = eff_cfg_scale > 1.0f;

    engine::Picture last_frame_pic{};
    if (has_last_frame) {
      engine::check_file(extras_.last_frame, "last_frame");
      last_frame_pic = engine::read_picture(extras_.last_frame);
    }

    if (text_encoder_path_.empty()) {
      throw parse::ValidationError("magi2: --text-encoder is required for render", "text_encoder");
    }
    engine::check_file(text_encoder_path_, "text-encoder");
    if (is_decode_ || extras_.stop_preview) {
      if (!extras_.turbo_vae.empty()) engine::check_file(extras_.turbo_vae, "turbo-vae");
      if (!extras_.audio_vae.empty()) engine::check_file(extras_.audio_vae, "audio-vae");
      if (!extras_.audio_latent_stats.empty()) {
        engine::check_file(extras_.audio_latent_stats, "audio-latent-stats");
      }
    }

    const int out_frames = std::max(1, (lat_t - 1) * k_vae_temporal_stride + 1 + len.tail);
    const std::string gpu_name = gpu::device_name(device_);
    tela_progress_event hud_base{};
    hud_base.gpu_name = gpu_name.empty() ? nullptr : gpu_name.c_str();
    hud_base.quant = hud_quant_label(
        dit_.is_loaded() ? dit_.weights().quant_summary().moe_w13_format : probed_quant_.moe_w13_format);
    hud_base.cc = profile_.facts.cc;
    hud_base.frames = out_frames;
    hud_base.width = req.width;
    hud_base.height = req.height;
    hud_base.steps = req.steps;
    hud_base.blocks = cfg_.num_layers;
    hud_base.total_blocks = cfg_.num_layers;
    hud_base.video_t = lat_t;
    hud_base.video_h = lat_h;
    hud_base.video_w = lat_w;
    hud_base.latent_channels = cfg_.video_in_channels;
    hud_base.vram_budget = budget_cfg_.vram_cap_bytes;
    hud_base.cuda_stream = stream;
    hud_base.encode_ms = -1.0;
    hud_base.dit_ms = -1.0;
    hud_base.decode_ms = -1.0;
    auto sync_dit_hud = [&] {
      if (!dit_.is_loaded()) return;
      const PieceSummary ps = dit_.weights().summary();
      hud_base.quant = hud_quant_label(dit_.weights().quant_summary().moe_w13_format);
      hud_base.resident_blocks = ps.vram_pieces;
      hud_base.total_blocks = ps.vram_pieces + ps.tier1_pieces + ps.tier2_pieces;
      hud_base.stream_bytes = ps.tier1_bytes + ps.tier2_bytes;
    };
    auto attach_res_mid_frame = [](tela_progress_event& ev, const engine::RenderResult& r) {
      if (r.frames.empty() || r.frame_count <= 0 || r.width <= 0 || r.height <= 0) return;
      const std::size_t fbytes = std::size_t(r.width) * std::size_t(r.height) * 3u;
      if (r.frames.size() < std::size_t(r.frame_count) * fbytes) return;
      ev.decoded_rgb = r.frames.data() + std::size_t(r.frame_count / 2) * fbytes;
      ev.decoded_w = r.width;
      ev.decoded_h = r.height;
    };
    auto emit_hud = [&](tela_stage stage, double stage_ms = -1.0) {
      if (!fn) return;
      tela_progress_event ev = hud_base;
      ev.stage = stage;
      ev.stage_ms = stage_ms;
      fn(ctx, &ev);
    };

    const auto t_enc0 = Clock::now();
    emit_hud(TELA_STAGE_ENCODE_START);

    const std::size_t vid_elems = static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video);
    const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    const bool has_video_or_audio_refs = !refs.vids.empty() || refs.has_audio();
    const bool has_refmods = refmods.has_visual() || !refmods.audios.empty();
    const bool can_cache_prompt =
        is_cache_ && !need_uncond && refs.vids.empty() && refs.standalone_audio_count == 0 && !has_refmods;
    const bool can_cache_visual_refs = is_cache_ && !has_video_or_audio_refs && !has_last_frame && !has_dub &&
                                       !has_canvas && extras_.pins.empty() && extras_.denoise >= 1.0f;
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

    CondVideoResult cond_vid{};
    std::vector<float> ref_aud_rows_h;
    const std::vector<float>* ref_vid_ptr = &cond_vid.ref_vid_rows;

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
        const std::size_t lat1_elems =
            static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(lat_h) *
            static_cast<std::size_t>(lat_w);
        ensure_phase_budget(gpu::Phase::encode,
                            wan_encode_bytes(extras_.video_vae, 1, req.height, req.width, lat1_elems),
                            io_stage_need_pin_bytes(), stream);
        CondVideoRequest sub_cvr{};
        sub_cvr.extras = &extras_;
        sub_cvr.cfg = &cfg_;
        sub_cvr.width = req.width;
        sub_cvr.height = req.height;
        sub_cvr.fps = req.fps;
        sub_cvr.lat_t = lat_t;
        sub_cvr.lat_h = lat_h;
        sub_cvr.lat_w = lat_w;
        sub_cvr.vram_cap_bytes = budget_cfg_.vram_cap_bytes;
        if (need_vae_first) {
          sub_cvr.i2v_rgb = refs.i2v_rgb;
          sub_cvr.i2v_w = refs.i2v_w;
          sub_cvr.i2v_h = refs.i2v_h;
          sub_cvr.pinned_lat_frames = pinned_lat_frames;
        }
        if (need_vae_refs) sub_cvr.ref_pics = refs.pics;
        CondVideoResult sub_res = encode_conditioning_video(sub_cvr, codec_arena_, io_stage(), stream);
        if (need_vae_first) {
          const std::size_t hw = static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
          const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * hw;
          std::vector<float> ff_out(static_cast<std::size_t>(cfg_.video_in_channels) * hw);
          for (int c = 0; c < cfg_.video_in_channels; ++c) {
            std::copy_n(sub_res.clean_vid.data() + static_cast<std::size_t>(c) * ch_stride, hw,
                        ff_out.data() + static_cast<std::size_t>(c) * hw);
          }
          FirstFrameBlob staged{cfg_.video_in_channels, lat_h, lat_w, std::move(ff_out)};
          if (encode_store_) encode_store_->store(first_key_hex, pack_first_frame_blob(staged));
          cached_first_frame_ = std::move(staged);
          encode_track_.commit(k_piece_first_frame, wanted[k_piece_first_frame]);
        }
        if (need_vae_refs) {
          RefImagesBlob staged{cfg_.video_in_channels, std::move(sub_res.ref_specs.image_hw),
                               std::move(sub_res.ref_vid_rows)};
          if (encode_store_) encode_store_->store(refs_key_hex, pack_ref_images_blob(staged));
          cached_ref_images_ = std::move(staged);
          encode_track_.commit(k_piece_ref_images, wanted[k_piece_ref_images]);
        }
      }

      if (has_i2v) {
        const std::size_t hw = static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
        const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * hw;
        cond_vid.clean_vid.assign(vid_elems, 0.0f);
        cond_vid.mask_vid.assign(vid_elems, 1.0f);
        for (int c = 0; c < cfg_.video_in_channels; ++c) {
          std::copy_n(cached_first_frame_.latents.data() + static_cast<std::size_t>(c) * hw, hw,
                      cond_vid.clean_vid.data() + static_cast<std::size_t>(c) * ch_stride);
          std::fill_n(cond_vid.mask_vid.data() + static_cast<std::size_t>(c) * ch_stride, hw, 0.0f);
        }
      }
      cond_vid.ref_specs.image_hw = cached_ref_images_.image_hw;
      ref_vid_ptr = &cached_ref_images_.rows;
    } else {
      encode_track_.invalidate(k_piece_first_frame);
      encode_track_.invalidate(k_piece_ref_images);
      if (has_i2v || has_last_frame || refs.has_visual() || has_dub || has_canvas) {
        const int enc_frames = (has_dub || has_canvas || !refs.vids.empty())
                                   ? (1 + std::max(0, lat_t - 1) * k_vae_temporal_stride)
                                   : 1;
        ensure_phase_budget(gpu::Phase::encode,
                            wan_encode_bytes(extras_.video_vae, enc_frames, req.height, req.width, vid_elems),
                            io_stage_need_pin_bytes(), stream);
        CondVideoRequest cvr{};
        cvr.extras = &extras_;
        cvr.cfg = &cfg_;
        cvr.width = req.width;
        cvr.height = req.height;
        cvr.fps = req.fps;
        cvr.lat_t = lat_t;
        cvr.lat_h = lat_h;
        cvr.lat_w = lat_w;
        cvr.vram_cap_bytes = budget_cfg_.vram_cap_bytes;
        cvr.i2v_rgb = refs.i2v_rgb;
        cvr.i2v_w = refs.i2v_w;
        cvr.i2v_h = refs.i2v_h;
        cvr.last_frame_pic = has_last_frame ? &last_frame_pic : nullptr;
        cvr.ref_pics = refs.pics;
        cvr.ref_vids = refs.vids;
        cvr.pinned_lat_frames = pinned_lat_frames;
        cvr.has_dub = has_dub;
        cvr.has_canvas = has_canvas;
        cond_vid = encode_conditioning_video(cvr, codec_arena_, io_stage(), stream);
      }
      if (refs.has_audio()) {
        ensure_phase_budget(gpu::Phase::encode, checkpoint_file_bytes(extras_.audio_vae),
                            io_stage_need_pin_bytes(), stream);
        encode_audio_refs(refs, cfg_, extras_.audio_vae, extras_.audio_latent_stats, codec_arena_, io_stage(),
                          ref_aud_rows_h, cond_vid.ref_specs, stream);
      }
      ref_vid_ptr = &cond_vid.ref_vid_rows;
    }

    const std::vector<float>& clean_vid_h = cond_vid.clean_vid;
    const std::vector<float>& mask_vid_h = cond_vid.mask_vid;
    const std::vector<float>& init_clean_vid_h = cond_vid.init_clean_vid;
    RefCoordSpecs ref_specs = std::move(cond_vid.ref_specs);
    std::vector<float> ref_vid_merged_h;
    const std::vector<float>* merged_ref_vid_ptr = ref_vid_ptr;
    if (refmods.has_visual()) {
      const std::vector<float>& live_vid = *ref_vid_ptr;
      std::size_t live_img_floats = 0;
      for (const auto& [ih, iw] : ref_specs.image_hw) {
        live_img_floats = checked::add(
            live_img_floats,
            checked::mul(checked::mul(static_cast<std::size_t>(ih), static_cast<std::size_t>(iw)),
                         static_cast<std::size_t>(cfg_.video_in_channels)));
      }
      TELA_CHECK(live_img_floats <= live_vid.size(), "magi2: live reference image rows out of bounds");
      std::size_t total_ref_vid_floats = live_vid.size();
      for (const LoadedRefModVisual& rm : refmods.images) {
        total_ref_vid_floats = checked::add(total_ref_vid_floats, rm.rows.size());
      }
      for (const LoadedRefModVisual& rm : refmods.videos) {
        total_ref_vid_floats = checked::add(total_ref_vid_floats, rm.rows.size());
      }
      ref_vid_merged_h.reserve(total_ref_vid_floats);
      ref_vid_merged_h.insert(ref_vid_merged_h.end(), live_vid.begin(),
                              live_vid.begin() + static_cast<std::ptrdiff_t>(live_img_floats));
      for (const LoadedRefModVisual& rm : refmods.images) {
        ref_vid_merged_h.insert(ref_vid_merged_h.end(), rm.rows.begin(), rm.rows.end());
        ref_specs.image_hw.push_back({rm.h, rm.w});
      }
      ref_vid_merged_h.insert(ref_vid_merged_h.end(),
                              live_vid.begin() + static_cast<std::ptrdiff_t>(live_img_floats), live_vid.end());
      for (const LoadedRefModVisual& rm : refmods.videos) {
        ref_vid_merged_h.insert(ref_vid_merged_h.end(), rm.rows.begin(), rm.rows.end());
        ref_specs.video_thw.push_back({rm.t, rm.h, rm.w});
      }
      merged_ref_vid_ptr = &ref_vid_merged_h;
    }
    for (const LoadedRefModAudio& rm : refmods.audios) {
      ref_aud_rows_h.insert(ref_aud_rows_h.end(), rm.rows.begin(), rm.rows.end());
      ref_specs.audio_lengths.push_back(rm.t);
      ref_specs.audio_parents.push_back(-1);
    }
    const std::vector<float>& ref_vid_rows_h = *merged_ref_vid_ptr;
    const int n_ref_video =
        static_cast<int>(ref_vid_rows_h.size() / static_cast<std::size_t>(cfg_.video_in_channels));
    const int n_ref_audio =
        static_cast<int>(ref_aud_rows_h.size() / static_cast<std::size_t>(cfg_.audio_in_channels));

    ForcedAudioResult forced_aud{};
    if (has_forced_audio && n_audio > 0) {
      ensure_phase_budget(gpu::Phase::encode, checkpoint_file_bytes(extras_.audio_vae),
                          io_stage_need_pin_bytes(), stream);
      forced_aud = encode_forced_audio(extras_, in, n_audio, cfg_.audio_in_channels, codec_arena_, io_stage(), stream);
    }
    const std::vector<float>& clean_aud_h = forced_aud.clean_aud;
    const std::vector<float>& mask_aud_h = forced_aud.mask_aud;
    std::vector<float>& passthrough_audio_pcm = forced_aud.passthrough_pcm;
    const int passthrough_audio_rate = forced_aud.passthrough_rate;

    const bool has_sigma_lora = std::any_of(loras_.begin(), loras_.end(), [](const lora::File& f) {
      return f.strength != 0.0f && f.sigma.active();
    });
    const EffectiveAttention eff_attn_res =
        resolve_effective_attention(extras_.attention, extras_.sampler, has_sigma_lora);
    if (eff_attn_res.disabled_reuse_for_sigma_lora) {
      log("plan", "sigma_lora disables ref_cache and reuse");
      perf::state().note("dynamic_layout_cache_disable", "sigma_lora disables ref_cache and reuse");
    }
    if (eff_attn_res.disabled_step_cache_for_multistage) {
      log("step_cache", "res_2s 2-stage RK disables tea/taylor step-cache");
      perf::state().note("step_cache_off", "res_2s 2-stage RK disables tea/taylor step-cache");
    }
    const plan::Settings& eff_attention = eff_attn_res.settings;

    const bool want_spark_any =
        (eff_attention.variant == plan::Variant::spark && eff_attention.topk > 0.0f &&
         eff_attention.topk < 1.0f);
    const int qkv_chunk_rows = resolve_qkv_chunk_rows(eff_attention, 0);
    const Schedule sched = build_schedule(req.steps, extras_.knots, req.shift, req.audio_shift, extras_.denoise);
    const int eff_steps = static_cast<int>(sched.video_ts.size()) - 1;
    const window::Quantum win_q = window_quantum(static_cast<double>(req.fps));
    const window::Schedule win_sched =
        window::resolve_schedule(extras_.window_blend, win_q, eff_steps, has_dub || has_canvas);
    const plan::Settings reuse_cfg = reuse_only_settings(eff_attention);
    const plan::ModelDims plan_dims{
        .blocks = cfg_.num_layers,
        .heads = cfg_.q_heads,
        .head_dim = cfg_.head_dim,
        .hidden = cfg_.hidden,
        .kv_heads = cfg_.kv_heads,
        .boundary_dim = cfg_.mhc_dim(),
    };

    bool prompt_cached_on_probe = false;
    bool prompt_cache_hit = false;
    int probed_text_tokens = -1;
    int probed_uncond_tokens = 0;
    const auto resolve_probe_text_tokens = [&]() -> int {
      if (probed_text_tokens >= 0) return probed_text_tokens;
      if (can_cache_prompt && !enc_dec.miss[k_piece_prompt] && cached_prompt_.tokens > 0) {
        prompt_cache_hit = true;
        probed_text_tokens = cached_prompt_.tokens;
        return probed_text_tokens;
      }
      if (can_cache_prompt && enc_dec.miss[k_piece_prompt] && encode_store_) {
        PromptBlob staged{};
        const std::string key_hex = Sha256::hex_of(wanted[k_piece_prompt]);
        std::vector<std::byte> disk_blob;
        if (encode_store_->load(key_hex, disk_blob) && unpack_prompt_blob(disk_blob, cfg_.text_in_channels, staged)) {
          log("magi2", "prompt_cache=hit");
          cached_prompt_ = std::move(staged);
          encode_track_.commit(k_piece_prompt, wanted[k_piece_prompt]);
          prompt_cached_on_probe = true;
          prompt_cache_hit = true;
          probed_text_tokens = cached_prompt_.tokens;
          return probed_text_tokens;
        }
      }
      ensure_text_encoder();
      const TokenizedPrompt tok = tokenize_for_prompt(refs, refmods, raw_prompt, true, nullptr);
      probed_text_tokens = static_cast<int>(tok.ids.size() - std::min(tok.prompt_start, tok.ids.size()));
      if (need_uncond) {
        const TokenizedPrompt utok = tokenize_for_prompt(refs, refmods, eff_prompt_neg, false, nullptr);
        probed_uncond_tokens = static_cast<int>(utok.ids.size() - std::min(utok.prompt_start, utok.ids.size()));
      }
      return probed_text_tokens;
    };

    const auto probe_win_fit = [&](int cand_t) -> window::Fit {
      const int cand_nv = checked::narrow<int>(checked::mul(
          static_cast<std::size_t>(cand_t),
          checked::mul(static_cast<std::size_t>(lat_h), static_cast<std::size_t>(lat_w))));
      const int cand_na = audio_disabled ? 0 : std::min(n_audio, win_q.audio_ticks(cand_t));
      const int est_text_tokens = resolve_probe_text_tokens();
      const ModalityPerm mp = build_modality_perm(cand_nv, cand_na, est_text_tokens, n_ref_audio, n_ref_video);
      const bool is_windowed_cand = cand_t < lat_t;
      const ModalityPerm mp_uncond =
          need_uncond ? build_modality_perm(cand_nv, cand_na, probed_uncond_tokens, 0, 0) : ModalityPerm{};
      const int cand_max_rows = need_uncond ? std::max(mp.total_rows, mp_uncond.total_rows) : mp.total_rows;
      const int cand_active_rows = cand_nv + cand_na;
      const plan::Layout cand_layout = make_plan_layout(mp.total_rows, cand_active_rows);
      const bool cand_reuse = !is_windowed_cand && capture_hessians_.empty() && extras_.resume_path.empty() &&
                              plan::reuse_max_blocks(reuse_cfg, cand_layout, cfg_.num_layers) > 0 &&
                              cand_active_rows > 0 && cand_active_rows < mp.total_rows;
      const std::size_t cand_plan_state_b = cand_reuse ? plan::state_bytes(reuse_cfg, cand_layout, plan_dims) : 0u;
      const int cand_reuse_tail =
          (cand_reuse && (n_ref_video > 0 || n_ref_audio > 0)) ? ((mp.total_rows - cand_active_rows) + cand_na) : 0;
      const bool cand_spark = want_spark_any && cand_max_rows >= eff_attention.min_rows;
      const std::size_t cand_ve =
          checked::mul(static_cast<std::size_t>(cfg_.video_in_channels), static_cast<std::size_t>(cand_nv));
      const std::size_t cand_ae =
          checked::mul(static_cast<std::size_t>(cand_na), static_cast<std::size_t>(cfg_.audio_in_channels));
      const StepArenaSpec cand_spec = build_step_arena_spec(StepArenaParams{
          .vid_elems = cand_ve,
          .vid_all_elems = checked::mul(static_cast<std::size_t>(cfg_.video_in_channels),
                                        static_cast<std::size_t>(cand_nv + n_ref_video)),
          .aud_elems = cand_ae,
          .aud_all_elems = (is_windowed_cand || n_ref_audio > 0)
                               ? checked::mul(static_cast<std::size_t>(cand_na + n_ref_audio),
                                              static_cast<std::size_t>(cfg_.audio_in_channels))
                               : 0u,
          .text_bf16_elems = checked::mul(static_cast<std::size_t>(est_text_tokens),
                                          static_cast<std::size_t>(cfg_.text_in_channels)),
          .cond_rows = static_cast<std::size_t>(mp.total_rows),
          .max_total_rows = static_cast<std::size_t>(cand_max_rows),
          .plan_state_bytes = cand_plan_state_b,
          .is_windowed = is_windowed_cand,
          .need_prefix_aug = (win_sched.seq_steps > 0 && extras_.prefix_noise_aug > 0.0f),
          .need_uncond = need_uncond,
          .uncond_text_bf16_elems = checked::mul(static_cast<std::size_t>(probed_uncond_tokens),
                                                 static_cast<std::size_t>(cfg_.text_in_channels)),
          .uncond_rows = static_cast<std::size_t>(mp_uncond.total_rows),
          .need_v_mask = !clean_vid_h.empty() || (is_windowed_cand && win_sched.seq_steps > 0),
          .need_init_clean_vid = !init_clean_vid_h.empty(),
          .need_a_mask = cand_na > 0 && (!clean_aud_h.empty() || (is_windowed_cand && win_sched.seq_steps > 0)),
      });
      const std::size_t cand_step_b = plan_step_arena(cand_spec).total_bytes;
      const plan::StepCache cand_sc =
          (!is_windowed_cand && capture_hessians_.empty()) || (is_windowed_cand && win_sched.seq_steps == eff_steps)
              ? eff_attention.step_cache
              : plan::StepCache::off;
      const std::size_t cand_sampler_b = sampler_arena_bytes(SamplerArenaSpec{
          .vid_elems = cand_ve,
          .aud_elems = cand_ae,
          .sampler = extras_.sampler,
          .cfg_scale = eff_cfg_scale,
          .guidance = extras_.guidance,
          .step_cache = cand_sc,
      });
      const std::size_t hessian_est =
          (!is_windowed_cand && !capture_hessians_.empty()) ? HessianCapture::required_vram_bytes(cfg_) : 0u;
      WorkloadShape cand_wl{};
      cand_wl.total_rows = mp.total_rows;
      cand_wl.valid_rows = mp.total_rows;
      cand_wl.sizes = mp.sizes;
      cand_wl.spark_enabled = cand_spark;
      cand_wl.reuse_tail_rows = cand_reuse_tail;
      cand_wl.qkv_chunk = qkv_chunk_rows;
      cand_wl.capturing_hessian = !is_windowed_cand && !capture_hessians_.empty();
      if (need_uncond) {
        cand_wl.uncond_total_rows = mp_uncond.total_rows;
        cand_wl.uncond_sizes = mp_uncond.sizes;
      }
      const std::size_t extra_fixed = checked::add(checked::add(cand_step_b, cand_sampler_b), hessian_est);
      const VramPlan vp = dit_.make_vram_plan(cand_wl, extra_fixed, vram_mapped_bytes(), budget_cfg_);
      return window::Fit{vp.fits, vp.fits ? vp.peak_bytes : vp.min_required_bytes};
    };

    window::Plan win_plan =
        window::plan(win_q, lat_t, n_audio, 0, extras_.window_frames, extras_.window_overlap, probe_win_fit,
                     window::NoFit{});
    validate_window_compat(extras_, eff_cfg_scale, win_plan, win_sched, eff_steps);
    if (win_plan.is_windowed() && !capture_hessians_.empty()) {
      throw parse::ValidationError("magi2: --capture-hessians is not supported with multi-window sampling",
                                   "capture-hessians");
    }
    {
      const window::Fit chosen_fit = probe_win_fit(win_plan.window_t);
      if (!chosen_fit.fits) {
        int max_fit_frames = 0;
        if (extras_.window_frames > 0) {
          const window::Plan auto_probe =
              window::plan(win_q, lat_t, n_audio, 0, 0, extras_.window_overlap, probe_win_fit, window::NoFit{});
          if (probe_win_fit(auto_probe.window_t).fits) {
            max_fit_frames = win_q.pixel_frames(auto_probe.window_t);
          }
        }
        throw std::runtime_error(format_vram_budget_error(VramBudgetFailure{
            .required_bytes = chosen_fit.peak_bytes,
            .usable_bytes = vram::usable_bytes(device_, vram_mapped_bytes(), budget_cfg_.vram_cap_bytes, 0),
            .cap_bytes = budget_cfg_.vram_cap_bytes,
            .window_t = win_plan.window_t,
            .window_frames = win_q.pixel_frames(win_plan.window_t),
            .max_fit_window_frames = max_fit_frames,
            .explicit_window = extras_.window_frames > 0,
        }));
      }
    }

    if (win_plan.is_windowed()) {
      prompt_cache_hit = false;
      if (win_sched.seq_steps < eff_steps) {
        static std::atomic<std::uint64_t> step_cache_note_epoch{0};
        perf::state().note_once(step_cache_note_epoch, "magi2_window_step_cache_off", "blended_multi_window");
      }

      std::vector<std::uint64_t> pic_masks;
      pic_masks.reserve(refs.pics.size() + refmods.images.size());
      for (const tela_picture& p : refs.pics) pic_masks.push_back(p.window_mask);
      pic_masks.resize(refs.pics.size() + refmods.images.size(), 0ULL);
      std::vector<std::uint64_t> vid_masks;
      vid_masks.reserve(refs.vids.size() + refmods.videos.size());
      for (const tela_video& v : refs.vids) vid_masks.push_back(v.window_mask);
      vid_masks.resize(refs.vids.size() + refmods.videos.size(), 0ULL);

      std::vector<WindowInputs> win_inputs;
      WorkloadShape win_wl{};
      VramPlan win_vp{};
      for (int attempt = 0; attempt < 2; ++attempt) {
        if (win_plan.auto_windowed) {
          log("window", std::format("auto-windowed total_t={} -> win_t={} windows={} est_single_mb={:.1f}", lat_t,
                                    win_plan.window_t, win_plan.windows.size(),
                                    static_cast<double>(win_plan.est_single_pass_bytes) / (1024.0 * 1024.0)));
        }

        const window::PromptBeats beats =
            split_json_timeline(raw_prompt, win_plan, win_q, static_cast<double>(req.fps), extras_.is_window_rope_global);
        std::vector<WindowRefSlice> slices =
            slice_window_refs(win_plan.windows.size(), pic_masks, vid_masks, ref_specs, ref_vid_rows_h, ref_aud_rows_h,
                              cfg_.video_in_channels, cfg_.audio_in_channels);

        win_inputs.assign(win_plan.windows.size(), WindowInputs{});
        {
          ensure_text_budget(stream);
          ensure_text_encoder();
          TextEvictGuard evict_guard{text_enc_.get()};

          std::vector<__nv_bfloat16> shared_uncond_feats;
          int shared_uncond_tokens = 0;
          if (need_uncond) {
            encode_one_prompt(refs, refmods, eff_prompt_neg, false, shared_uncond_feats, shared_uncond_tokens, stream);
          }

          struct TextCacheKey {
            std::string prompt;
            std::vector<std::size_t> pic_indices;
            std::vector<std::size_t> vid_indices;
            int standalone_audio_count = 0;
            bool operator==(const TextCacheKey&) const = default;
          };
          std::vector<std::pair<TextCacheKey, std::size_t>> encoded_keys;
          encoded_keys.reserve(win_plan.windows.size());

          for (std::size_t wi = 0; wi < win_plan.windows.size(); ++wi) {
            WindowInputs& dst = win_inputs[wi];
            WindowRefSlice& sl = slices[wi];
            dst.ref_vid_rows = std::move(sl.ref_vid_rows);
            dst.ref_aud_rows = std::move(sl.ref_aud_rows);
            dst.ref_specs = std::move(sl.ref_specs);
            if (need_uncond) {
              dst.uncond_text_feats = shared_uncond_feats;
              dst.l_text_uncond = shared_uncond_tokens;
            }

            const std::string& wprompt = (beats.split_active && wi < beats.texts.size()) ? beats.texts[wi] : raw_prompt;
            TextCacheKey key{wprompt, sl.pic_indices, sl.vid_indices, refs.standalone_audio_count};
            const auto hit = std::find_if(encoded_keys.begin(), encoded_keys.end(),
                                          [&](const auto& kv) { return kv.first == key; });
            if (hit != encoded_keys.end()) {
              dst.text_feats = win_inputs[hit->second].text_feats;
              dst.l_text = win_inputs[hit->second].l_text;
              continue;
            }

            ExtractedRefs wrefs{};
            wrefs.standalone_audio_count = refs.standalone_audio_count;
            wrefs.pics.reserve(sl.pic_indices.size());
            for (std::size_t idx : sl.pic_indices) {
              if (idx < refs.pics.size()) wrefs.pics.push_back(refs.pics[idx]);
            }
            wrefs.vids.reserve(sl.vid_indices.size());
            for (std::size_t idx : sl.vid_indices) {
              if (idx < refs.vids.size()) wrefs.vids.push_back(refs.vids[idx]);
            }
            encode_one_prompt(wrefs, refmods, wprompt, true, dst.text_feats, dst.l_text, stream);
            encoded_keys.emplace_back(std::move(key), wi);
          }
        }

        const int win_t = win_plan.windows[0].video_len;
        const int win_a = win_plan.windows[0].audio_len;
        const int win_nv = checked::narrow<int>(checked::mul(
            static_cast<std::size_t>(win_t),
            checked::mul(static_cast<std::size_t>(lat_h), static_cast<std::size_t>(lat_w))));
        const std::size_t win_ve =
            checked::mul(static_cast<std::size_t>(cfg_.video_in_channels), static_cast<std::size_t>(win_nv));
        const std::size_t win_ae =
            checked::mul(static_cast<std::size_t>(win_a), static_cast<std::size_t>(cfg_.audio_in_channels));
        win_wl = WorkloadShape{};
        win_wl.qkv_chunk = qkv_chunk_rows;
        std::size_t max_win_vid_all = win_ve;
        std::size_t max_win_aud_all = win_ae;
        std::size_t max_win_text_elems = 0u;
        std::size_t win_uncond_text = 0u;
        for (const WindowInputs& wi_in : win_inputs) {
          const int rv = static_cast<int>(wi_in.ref_vid_rows.size() / static_cast<std::size_t>(cfg_.video_in_channels));
          const int ra = static_cast<int>(wi_in.ref_aud_rows.size() / static_cast<std::size_t>(cfg_.audio_in_channels));
          const ModalityPerm mp = build_modality_perm(win_nv, win_a, wi_in.l_text, ra, rv);
          if (mp.total_rows > win_wl.total_rows) {
            win_wl.total_rows = mp.total_rows;
            win_wl.valid_rows = mp.total_rows;
            win_wl.sizes = mp.sizes;
          }
          max_win_vid_all = std::max(
              max_win_vid_all,
              checked::mul(static_cast<std::size_t>(cfg_.video_in_channels), static_cast<std::size_t>(win_nv + rv)));
          max_win_aud_all = std::max(
              max_win_aud_all,
              checked::mul(static_cast<std::size_t>(win_a + ra), static_cast<std::size_t>(cfg_.audio_in_channels)));
          max_win_text_elems = std::max(max_win_text_elems, wi_in.text_feats.size());
          if (need_uncond) {
            const ModalityPerm mpu = build_modality_perm(win_nv, win_a, wi_in.l_text_uncond, 0, 0);
            if (mpu.total_rows > win_wl.uncond_total_rows) {
              win_wl.uncond_total_rows = mpu.total_rows;
              win_wl.uncond_sizes = mpu.sizes;
            }
            win_uncond_text = std::max(win_uncond_text, wi_in.uncond_text_feats.size());
          }
        }
        const int max_w_rows = std::max(win_wl.total_rows, win_wl.uncond_total_rows);
        win_wl.spark_enabled = want_spark_any && max_w_rows >= eff_attention.min_rows;
        const StepArenaSpec win_step_spec = build_step_arena_spec(StepArenaParams{
            .vid_elems = win_ve,
            .vid_all_elems = max_win_vid_all,
            .aud_elems = win_ae,
            .aud_all_elems = max_win_aud_all,
            .text_bf16_elems = max_win_text_elems,
            .cond_rows = static_cast<std::size_t>(max_w_rows),
            .max_total_rows = static_cast<std::size_t>(max_w_rows),
            .is_windowed = true,
            .need_prefix_aug = (win_sched.seq_steps > 0 && extras_.prefix_noise_aug > 0.0f),
            .need_uncond = need_uncond,
            .uncond_text_bf16_elems = win_uncond_text,
            .uncond_rows = static_cast<std::size_t>(max_w_rows),
            .need_v_mask = (win_sched.seq_steps > 0 || !clean_vid_h.empty()),
            .need_a_mask = (win_a > 0 && (win_sched.seq_steps > 0 || !clean_aud_h.empty())),
        });
        const std::size_t win_sampler_b = sampler_arena_bytes(SamplerArenaSpec{
            .vid_elems = win_ve,
            .aud_elems = win_ae,
            .sampler = extras_.sampler,
            .cfg_scale = eff_cfg_scale,
            .guidance = extras_.guidance,
            .step_cache = (win_sched.seq_steps == eff_steps) ? eff_attention.step_cache : plan::StepCache::off,
        });
        win_vp = dit_.make_vram_plan(
            win_wl, checked::add(plan_step_arena(win_step_spec).total_bytes, win_sampler_b), vram_mapped_bytes(),
            budget_cfg_);
        if (win_vp.fits) break;

        if (attempt == 0 && extras_.window_frames == 0 && win_plan.window_t > win_q.min_window_tokens) {
          for (const WindowInputs& wi_in : win_inputs) {
            probed_text_tokens = std::max(probed_text_tokens, wi_in.l_text);
            probed_uncond_tokens = std::max(probed_uncond_tokens, wi_in.l_text_uncond);
          }
          const int prev_win_t = win_plan.window_t;
          win_plan = window::plan(win_q, lat_t, n_audio, 0, 0, extras_.window_overlap, probe_win_fit, window::NoFit{});
          if (win_plan.window_t >= prev_win_t) {
            const int shrunk_t = std::max(win_q.min_window_tokens, prev_win_t - win_q.stride_tokens);
            win_plan = window::plan_fixed(win_q, lat_t, n_audio, 0, shrunk_t, extras_.window_overlap, true, false,
                                          win_plan.est_single_pass_bytes);
          }
          validate_window_compat(extras_, eff_cfg_scale, win_plan, win_sched, eff_steps);
          continue;
        }

        throw std::runtime_error(format_vram_budget_error(VramBudgetFailure{
            .required_bytes = win_vp.min_required_bytes,
            .usable_bytes = vram::usable_bytes(device_, vram_mapped_bytes(), budget_cfg_.vram_cap_bytes, 0),
            .cap_bytes = budget_cfg_.vram_cap_bytes,
            .window_t = win_plan.window_t,
            .window_frames = win_q.pixel_frames(win_plan.window_t),
            .max_fit_window_frames = 0,
            .explicit_window = extras_.window_frames > 0,
        }));
      }
      if (is_oneshot_ && text_enc_) {
        text_enc_->evict();
        text_enc_.reset();
      }

      const double encode_ms = elapsed_ms(t_enc0);
      hud_base.encode_ms = encode_ms;
      hud_base.steps = eff_steps;
      hud_base.is_spark = want_spark_any ? 1 : 0;
      hud_base.spark_topk = eff_attention.topk;
      emit_hud(TELA_STAGE_ENCODE_DONE, encode_ms);

      WeightBudgetConfig win_budget = budget_cfg_;
      win_budget.host_pin_reserve_bytes = checked::add(win_budget.host_pin_reserve_bytes, io_stage_need_pin_bytes());
      prepare_dit(win_vp, win_budget, restore_ms, stream);

      const auto t_sample0 = Clock::now();
      const std::vector<float> init_vid_h = sample_standard_normal(vid_elems, stream_seed(req.seed, "base_video"));
      const std::vector<float> init_aud_h =
          (aud_elems > 0u) ? sample_standard_normal(aud_elems, stream_seed(req.seed, "base_audio"))
                           : std::vector<float>{};

      WindowedSamplingRequest wreq{};
      wreq.dit = &dit_;
      wreq.cfg = &cfg_;
      wreq.plan = &win_plan;
      wreq.quantum = &win_q;
      wreq.win_sched = win_sched;
      wreq.sched = sched;
      wreq.lat_t = lat_t;
      wreq.lat_h = lat_h;
      wreq.lat_w = lat_w;
      wreq.n_audio = n_audio;
      wreq.fps = req.fps;
      wreq.shift = req.shift;
      wreq.audio_shift = req.audio_shift;
      wreq.denoise = extras_.denoise;
      wreq.cfg_scale = eff_cfg_scale;
      wreq.prefix_noise_aug = extras_.prefix_noise_aug;
      wreq.is_window_rope_global = extras_.is_window_rope_global;
      wreq.attention = eff_attention;
      wreq.has_dub = has_dub;
      wreq.has_forced_audio = has_forced_audio;
      wreq.sampler = extras_.sampler;
      wreq.guidance = extras_.guidance;
      wreq.init_vid_noise = init_vid_h;
      wreq.init_aud_noise = init_aud_h;
      wreq.clean_vid = clean_vid_h;
      wreq.mask_vid = mask_vid_h;
      wreq.init_clean_vid = init_clean_vid_h;
      wreq.clean_aud = clean_aud_h;
      wreq.mask_aud = mask_aud_h;
      wreq.pinned_lat_frames = pinned_lat_frames;
      wreq.windows = win_inputs;
      wreq.workspace_plan = win_vp.workspace_plan();
      wreq.cancel_flag = cancel_flag_;

      auto on_wstep = [&](int step, int total_steps, double step_ms_val) {
        if (!fn) return;
        hud_base.dit_ms = (hud_base.dit_ms < 0.0 ? 0.0 : hud_base.dit_ms) + step_ms_val;
        tela_progress_event ev = hud_base;
        ev.stage = TELA_STAGE_STEP_X0;
        ev.step = step;
        ev.steps = total_steps;
        ev.block = cfg_.num_layers;
        ev.blocks = cfg_.num_layers;
        ev.stage_ms = step_ms_val;
        fn(ctx, &ev);
      };
      sync_dit_hud();
      hud_base.packed_rows = win_wl.total_rows;
      emit_hud(TELA_STAGE_SAMPLE_START);
      if (plan_resources_.cache) plan::sync(plan_resources_);
      WindowedSamplingResult wres =
          run_windowed_sampling(wreq, step_arena_, sampler_arena_, io_stage(), on_wstep, stream);
      const double sample_ms = elapsed_ms(t_sample0);
      hud_base.dit_ms = sample_ms;
      const PieceSummary dit_ps = dit_.is_loaded() ? dit_.weights().summary() : PieceSummary{};
      std::size_t peak_vram = vram_mapped_bytes();

      engine::RenderResult res{};
      res.width = req.width;
      res.height = req.height;
      res.fps = req.fps;
      res.latent_c = cfg_.video_in_channels;
      res.latent_t = lat_t;
      res.latent_h = lat_h;
      res.latent_w = lat_w;
      res.latent = std::move(wres.video);
      if (aud_elems > 0u) {
        res.audio_latent = std::move(wres.audio);
        res.audio_latent_shape = {1, n_audio, cfg_.audio_in_channels, 0};
        res.audio_latent_ndim = 3;
      }

      const auto t_dec0 = Clock::now();
      if (is_decode_) {
        release_scratch(stream);
        emit_hud(TELA_STAGE_DECODE_START);
        decode_outputs(req, len, n_audio, has_dub, audio_disabled, has_forced_audio, passthrough_audio_pcm,
                       passthrough_audio_rate, res, stream);
        peak_vram = std::max(peak_vram, vram_mapped_bytes());
        hud_base.decode_ms = elapsed_ms(t_dec0);
        attach_res_mid_frame(hud_base, res);
        emit_hud(TELA_STAGE_DECODE_DONE, hud_base.decode_ms);
      }
      res.encode_ms = encode_ms;
      res.sample_ms = sample_ms;
      res.decode_ms = elapsed_ms(t_dec0);
      res.restore_ms = restore_ms;
      res.peak_bytes = peak_vram;
      res.is_cache_hit = prompt_cache_hit ? 1 : 0;
      res.step_ms = std::move(wres.step_ms);
      const double total_ms = elapsed_ms(t_total0);
      emit_hud(TELA_STAGE_DONE, total_ms);
      emit_render_perf(dit_ps, res, total_ms);
      return res;
    }

    std::vector<__nv_bfloat16> uncond_text_feats_h;
    int l_text_uncond = 0;
    if (!prompt_cached_on_probe) {
      if (!can_cache_prompt || enc_dec.miss[k_piece_prompt]) {
        encode_track_.invalidate(k_piece_prompt);
        PromptBlob staged{};
        const std::string key_hex = Sha256::hex_of(wanted[k_piece_prompt]);
        std::vector<std::byte> disk_blob;
        if (can_cache_prompt && encode_store_ && encode_store_->load(key_hex, disk_blob) &&
            unpack_prompt_blob(disk_blob, cfg_.text_in_channels, staged)) {
          prompt_cache_hit = true;
          log("magi2", "prompt_cache=hit");
        } else {
          std::vector<__nv_bfloat16> live_text;
          int live_tokens = 0;
          encode_text_features(refs, refmods, in.prompt, need_uncond, eff_prompt_neg, live_text, live_tokens,
                               uncond_text_feats_h, l_text_uncond, stream);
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
      } else {
        prompt_cache_hit = true;
      }
    }
    if (is_oneshot_ && text_enc_) {
      text_enc_->evict();
      text_enc_.reset();
    }
    const int l_text = cached_prompt_.tokens;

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
    hud_base.encode_ms = encode_ms;
    hud_base.steps = eff_steps;
    emit_hud(TELA_STAGE_ENCODE_DONE, encode_ms);

    const ModalityPerm& mperm = cached_mperm_;
    const int total_rows = mperm.total_rows;
    const std::array<int, 3> sizes = mperm.sizes;
    const std::vector<RopeCoord>& coords_h = cached_coords_;

    ModalityPerm mperm_uncond{};
    std::vector<RopeCoord> coords_uncond_h;
    if (need_uncond) {
      mperm_uncond = build_modality_perm(n_video, n_audio, l_text_uncond, 0, 0);
      coords_uncond_h = build_multimodal_coords({lat_t, lat_h, lat_w}, req.fps, n_audio, l_text_uncond, {});
    }

    if (extras_.stop_after_step > 0 && extras_.stop_after_step >= eff_steps) {
      throw parse::ValidationError(
          std::format("magi2: stop-after-step={} must be < total steps ({})", extras_.stop_after_step, eff_steps),
          "stop-after-step");
    }

    std::optional<ResumeState> resumed;
    if (!extras_.resume_path.empty()) {
      if (eff_cfg_scale > 1.0f && extras_.guidance.mode == model::CfgMode::apg &&
          extras_.guidance.apg_momentum != 0.0f) {
        throw parse::ValidationError(
            "magi2: --resume is unsupported with stateful APG momentum (apg_momentum != 0); "
            "pass apg_momentum=0 or render without --resume",
            "resume");
      }
      ResumeExpectation rexp{};
      rexp.checkpoint_hash = checkpoint_hash_;
      rexp.total_steps = eff_steps;
      rexp.sampler = extras_.sampler;
      rexp.seed = req.seed;
      rexp.shift_v = req.shift;
      rexp.shift_a = req.audio_shift;
      rexp.fps = req.fps;
      rexp.width = req.width;
      rexp.height = req.height;
      rexp.vid_channels = cfg_.video_in_channels;
      rexp.lat_t = lat_t;
      rexp.lat_h = lat_h;
      rexp.lat_w = lat_w;
      rexp.n_audio = n_audio;
      rexp.aud_channels = cfg_.audio_in_channels;
      rexp.expected_video_ts = sched.video_ts;
      rexp.expected_audio_ts = sched.audio_ts;
      resumed = load_step_checkpoint(extras_.resume_path, rexp);
      if (extras_.stop_after_step > 0 && extras_.stop_after_step <= resumed->meta.step) {
        throw parse::ValidationError(
            std::format("magi2: stop-after-step={} must be > resumed step ({})", extras_.stop_after_step,
                        resumed->meta.step),
            "stop-after-step");
      }
    }

    const bool has_resumed_prev = resumed.has_value() && !resumed->prev_x0_video.empty();
    const std::size_t vid_all_elems =
        static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video + n_ref_video);
    const std::size_t aud_all_elems =
        static_cast<std::size_t>(n_audio + n_ref_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    const std::vector<float> init_vid_h =
        resumed.has_value() ? resumed->video_xt : sample_standard_normal(vid_elems, stream_seed(req.seed, "base_video"));
    const std::vector<float> init_aud_h =
        (aud_elems > 0u)
            ? (resumed.has_value() ? resumed->audio_xt
                                   : sample_standard_normal(aud_elems, stream_seed(req.seed, "base_audio")))
            : std::vector<float>{};

    const int active_rows = n_video + n_audio;
    const plan::Layout plan_layout = make_plan_layout(total_rows, active_rows);
    const bool want_reuse =
        (capture_hessians_.empty() && !resumed.has_value() &&
         plan::reuse_max_blocks(reuse_cfg, plan_layout, cfg_.num_layers) > 0 && active_rows > 0 &&
         active_rows < total_rows);
    const std::size_t plan_state_b = want_reuse ? plan::state_bytes(reuse_cfg, plan_layout, plan_dims) : 0u;
    const int max_total_rows = need_uncond ? std::max(total_rows, mperm_uncond.total_rows) : total_rows;
    const bool want_spark = want_spark_any && max_total_rows >= eff_attention.min_rows;
    if (want_spark_any && !want_spark) {
      log("plan", "spark_skipped=dense rows=" + std::to_string(max_total_rows) +
                      " min_rows=" + std::to_string(eff_attention.min_rows));
    }
    const int reuse_tail_rows =
        (want_reuse && (n_ref_video > 0 || n_ref_audio > 0)) ? ((total_rows - active_rows) + n_audio) : 0;

    const StepArenaSpec step_spec = build_step_arena_spec(StepArenaParams{
        .vid_elems = vid_elems,
        .vid_all_elems = vid_all_elems,
        .aud_elems = aud_elems,
        .aud_all_elems = (n_ref_audio > 0) ? aud_all_elems : 0u,
        .text_bf16_elems = cached_prompt_.bf16_bits.size(),
        .cond_rows = coords_h.size(),
        .max_total_rows = static_cast<std::size_t>(max_total_rows),
        .plan_state_bytes = plan_state_b,
        .is_windowed = false,
        .need_uncond = need_uncond,
        .uncond_text_bf16_elems = uncond_text_feats_h.size(),
        .uncond_rows = coords_uncond_h.size(),
        .need_v_mask = !clean_vid_h.empty(),
        .need_init_clean_vid = !init_clean_vid_h.empty(),
        .need_init_prev_vid = has_resumed_prev,
        .need_a_mask = !clean_aud_h.empty(),
        .need_init_prev_aud = has_resumed_prev && aud_elems > 0u && !resumed->prev_x0_audio.empty(),
    });
    const StepArenaLayout lay = plan_step_arena(step_spec);
    const std::size_t sampler_bytes = sampler_arena_bytes(SamplerArenaSpec{
        .vid_elems = vid_elems,
        .aud_elems = aud_elems,
        .sampler = extras_.sampler,
        .cfg_scale = eff_cfg_scale,
        .guidance = extras_.guidance,
        .step_cache = capture_hessians_.empty() ? eff_attention.step_cache : plan::StepCache::off,
    });
    const std::size_t hessian_vram = capture_hessians_.empty() ? 0u : HessianCapture::required_vram_bytes(cfg_);

    WorkloadShape wl{};
    wl.total_rows = total_rows;
    wl.valid_rows = total_rows;
    wl.sizes = sizes;
    wl.spark_enabled = want_spark;
    wl.reuse_tail_rows = reuse_tail_rows;
    wl.qkv_chunk = qkv_chunk_rows;
    wl.capturing_hessian = !capture_hessians_.empty();
    if (need_uncond) {
      wl.uncond_total_rows = mperm_uncond.total_rows;
      wl.uncond_sizes = mperm_uncond.sizes;
    }

    WeightBudgetConfig run_budget = budget_cfg_;
    run_budget.host_pin_reserve_bytes = checked::add(run_budget.host_pin_reserve_bytes, io_stage_need_pin_bytes());
    if (want_reuse) {
      run_budget.host_pin_reserve_bytes = checked::add(
          run_budget.host_pin_reserve_bytes, plan::reuse_pin_bytes(reuse_cfg, plan_layout, plan_dims));
    }
    const VramPlan vp = dit_.make_vram_plan(
        wl, checked::add(checked::add(lay.total_bytes, sampler_bytes), hessian_vram), vram_mapped_bytes(), run_budget);
    if (!vp.fits) {
      throw std::runtime_error(format_vram_budget_error(VramBudgetFailure{
          .required_bytes = vp.min_required_bytes,
          .usable_bytes = vram::usable_bytes(device_, vram_mapped_bytes(), run_budget.vram_cap_bytes, 0),
          .cap_bytes = run_budget.vram_cap_bytes,
          .window_t = lat_t,
          .window_frames = win_q.pixel_frames(lat_t),
          .max_fit_window_frames = 0,
          .explicit_window = extras_.window_frames > 0,
      }));
    }
    prepare_dit(vp, run_budget, restore_ms, stream);

    if (plan_resources_.cache) plan::sync(plan_resources_);
    step_arena_.ensure(lay.total_bytes);

    auto* d_vid_lat = reinterpret_cast<float*>(step_arena_.at(lay.vid_lat));
    auto* d_vid_rows = reinterpret_cast<float*>(step_arena_.at(lay.vid_rows));
    auto* d_v_vid_rows = reinterpret_cast<float*>(step_arena_.at(lay.v_vid_rows));
    auto* d_aud_lat = aud_elems > 0u ? reinterpret_cast<float*>(step_arena_.at(lay.aud_lat)) : nullptr;
    auto* d_aud_rows = (n_ref_audio > 0) ? reinterpret_cast<float*>(step_arena_.at(lay.aud_rows)) : nullptr;
    auto* d_v_aud_rows = (n_ref_audio > 0) ? reinterpret_cast<float*>(step_arena_.at(lay.v_aud_rows)) : nullptr;
    auto* d_init_prev_vid = has_resumed_prev ? reinterpret_cast<float*>(step_arena_.at(lay.init_prev_vid)) : nullptr;
    auto* d_init_prev_aud = (has_resumed_prev && aud_elems > 0u && !resumed->prev_x0_audio.empty())
                                ? reinterpret_cast<float*>(step_arena_.at(lay.init_prev_aud))
                                : nullptr;
    auto* d_text = reinterpret_cast<__nv_bfloat16*>(step_arena_.at(lay.text));
    auto* d_coords = reinterpret_cast<float*>(step_arena_.at(lay.coords));
    auto* d_raw_t = reinterpret_cast<float*>(step_arena_.at(lay.raw_t));
    auto* d_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(lay.perm));
    auto* d_inv_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(lay.inv_perm));
    void* d_plan_state = (plan_state_b > 0u) ? step_arena_.at(lay.plan_state) : nullptr;
    auto* d_uncond_text = (need_uncond && !uncond_text_feats_h.empty())
                              ? reinterpret_cast<__nv_bfloat16*>(step_arena_.at(lay.uncond_text))
                              : nullptr;
    auto* d_uncond_coords = need_uncond ? reinterpret_cast<float*>(step_arena_.at(lay.uncond_coords)) : nullptr;
    auto* d_uncond_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena_.at(lay.uncond_perm)) : nullptr;
    auto* d_uncond_inv_perm =
        need_uncond ? reinterpret_cast<std::int32_t*>(step_arena_.at(lay.uncond_inv_perm)) : nullptr;
    auto* d_clean_vid = !clean_vid_h.empty() ? reinterpret_cast<float*>(step_arena_.at(lay.clean_vid)) : nullptr;
    auto* d_mask_vid = !mask_vid_h.empty() ? reinterpret_cast<float*>(step_arena_.at(lay.mask_vid)) : nullptr;
    auto* d_init_clean_vid =
        !init_clean_vid_h.empty() ? reinterpret_cast<float*>(step_arena_.at(lay.init_clean_vid)) : nullptr;
    auto* d_clean_aud = !clean_aud_h.empty() ? reinterpret_cast<float*>(step_arena_.at(lay.clean_aud)) : nullptr;
    auto* d_mask_aud = !mask_aud_h.empty() ? reinterpret_cast<float*>(step_arena_.at(lay.mask_aud)) : nullptr;

    PinnedUploader& stage = io_stage();
    stage.upload(d_vid_lat, init_vid_h.data(), vid_elems * sizeof(float), stream);
    if (aud_elems > 0u) stage.upload(d_aud_lat, init_aud_h.data(), aud_elems * sizeof(float), stream);
    if (d_init_prev_vid != nullptr) {
      stage.upload(d_init_prev_vid, resumed->prev_x0_video.data(), vid_elems * sizeof(float), stream);
    }
    if (d_init_prev_aud != nullptr) {
      stage.upload(d_init_prev_aud, resumed->prev_x0_audio.data(), aud_elems * sizeof(float), stream);
    }
    if (!ref_aud_rows_h.empty()) {
      stage.upload(d_aud_rows + aud_elems, ref_aud_rows_h.data(), ref_aud_rows_h.size() * sizeof(float), stream);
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
    if (need_uncond) {
      if (!uncond_text_feats_h.empty()) {
        stage.upload(d_uncond_text, uncond_text_feats_h.data(), uncond_text_feats_h.size() * sizeof(__nv_bfloat16),
                     stream);
      }
      stage.upload(d_uncond_coords, coords_uncond_h.data(), coords_uncond_h.size() * sizeof(RopeCoord), stream);
      stage.upload(d_uncond_perm, mperm_uncond.perm.data(), mperm_uncond.perm.size() * sizeof(std::int32_t), stream);
      stage.upload(d_uncond_inv_perm, mperm_uncond.inv_perm.data(), mperm_uncond.inv_perm.size() * sizeof(std::int32_t),
                   stream);
    }
    if (d_clean_vid != nullptr) stage.upload(d_clean_vid, clean_vid_h.data(), vid_elems * sizeof(float), stream);
    if (d_mask_vid != nullptr) stage.upload(d_mask_vid, mask_vid_h.data(), vid_elems * sizeof(float), stream);
    if (d_init_clean_vid != nullptr) {
      stage.upload(d_init_clean_vid, init_clean_vid_h.data(), vid_elems * sizeof(float), stream);
    }
    if (d_clean_aud != nullptr) stage.upload(d_clean_aud, clean_aud_h.data(), aud_elems * sizeof(float), stream);
    if (d_mask_aud != nullptr) stage.upload(d_mask_aud, mask_aud_h.data(), aud_elems * sizeof(float), stream);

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
      plan::record_ref_cache_perf(reuse_cfg, plan_layout, eff_steps, plan_resources_);
    }

    if (!need_uncond) {
      dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark, reuse_tail_rows, qkv_chunk_rows,
                             vp.workspace_plan());
    } else if (total_rows >= mperm_uncond.total_rows) {
      dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark, reuse_tail_rows, qkv_chunk_rows,
                             vp.workspace_plan());
      dit_.prepare_workspace(mperm_uncond.total_rows, mperm_uncond.total_rows, mperm_uncond.sizes, want_spark, 0,
                             qkv_chunk_rows,
                             WorkspacePlan{dit_.moe_token_chunk(), dit_.ring_slots(), dit_.allow_w2_hoist()});
    } else {
      dit_.prepare_workspace(mperm_uncond.total_rows, mperm_uncond.total_rows, mperm_uncond.sizes, want_spark, 0,
                             qkv_chunk_rows, vp.workspace_plan());
      dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark, reuse_tail_rows, qkv_chunk_rows,
                             WorkspacePlan{dit_.moe_token_chunk(), dit_.ring_slots(), dit_.allow_w2_hoist()});
    }

    std::vector<float> raw_t_h(static_cast<std::size_t>(max_total_rows), 0.0f);
    std::vector<double> step_ms;
    step_ms.reserve(static_cast<std::size_t>(eff_steps));

    std::unique_ptr<HessianCapture> hessian_cap;
    if (!capture_hessians_.empty()) {
      HessianCaptureConfig hcfg{};
      hcfg.device = device_;
      hcfg.out_dir = capture_hessians_;
      hcfg.model_cfg = cfg_;
      hcfg.checkpoint_hash = checkpoint_hash_;
      hcfg.capture_steps = select_stratified_steps(eff_steps, 6);
      hcfg.provenance.dataset_repo = std::string(k_calib_dataset_repo);
      hcfg.provenance.family_path = std::string(k_calib_family_path);
      hcfg.provenance.dataset_rev = std::string(k_calib_dataset_rev);
      hcfg.vram_cap_bytes = budget_cfg_.vram_cap_bytes;
      hessian_cap = std::make_unique<HessianCapture>(hcfg);
      dit_.set_hessian_capture(hessian_cap.get());
      log("hessian", std::format("capturing MAGI-2 Hessians -> {} (vram={:.1f} MiB)",
                                 parse::utf8_from_path(capture_hessians_),
                                 double(hessian_cap->vram_bytes()) / (1024.0 * 1024.0)));
    }
    ScopeGuard detach_hessian{[&] { dit_.set_hessian_capture(nullptr); }};

    Magi2StepObserver::Params obs_params{};
    obs_params.cancel = cancel_flag_;
    obs_params.fn = fn;
    obs_params.ctx = ctx;
    obs_params.stage = &stage;
    obs_params.step_ms = &step_ms;
    obs_params.resume_dir = extras_.resume_dir;
    obs_params.base_meta = ResumeMetadata{
        .family = "magi2",
        .checkpoint_hash = checkpoint_hash_,
        .step = 0,
        .total_steps = eff_steps,
        .sampler = std::string(sampler_tag(extras_.sampler)),
        .seed = req.seed,
        .shift_v = req.shift,
        .shift_a = req.audio_shift,
        .fps = req.fps,
        .width = req.width,
        .height = req.height,
        .sigma_v = 0.0f,
        .sigma_a = 0.0f,
    };
    obs_params.video_shape = {cfg_.video_in_channels, lat_t, lat_h, lat_w};
    obs_params.audio_shape = {n_audio, cfg_.audio_in_channels};
    obs_params.vid_elems = vid_elems;
    obs_params.aud_elems = aud_elems;
    obs_params.width = req.width;
    obs_params.height = req.height;
    sync_dit_hud();
    hud_base.packed_rows = total_rows;
    hud_base.is_spark = want_spark ? 1 : 0;
    hud_base.spark_topk = eff_attention.topk;
    obs_params.num_layers = cfg_.num_layers;
    obs_params.stop_after_step = extras_.stop_after_step;
    obs_params.preview_mode = preview_mode_;
    obs_params.base_progress = hud_base;
    Magi2StepObserver step_observer(std::move(obs_params));
    dit_.set_observer(&step_observer);
    ScopeGuard detach_observer{[&] { dit_.set_observer(nullptr); }};

    emit_hud(TELA_STAGE_SAMPLE_START);
    const auto t_loop0 = Clock::now();

    auto eval_velocity = [&](const VelocityEval& ev) {
      dit_.set_step_context(ev.step, ev.steps);
      if (hessian_cap) {
        hessian_cap->begin_step((ev.branch == EvalBranch::cond && !ev.is_substep) ? ev.step : -1);
      }
      const bool is_uncond = (ev.branch == EvalBranch::uncond);
      const int cur_total_rows = is_uncond ? mperm_uncond.total_rows : total_rows;
      const std::array<int, 3> cur_sizes = is_uncond ? mperm_uncond.sizes : sizes;
      const std::vector<float> vt = step_video_times_masked(ev.sigma_v, lat_t, pinned_lat_frames);
      const int hw = lat_h * lat_w;
      for (int t = 0; t < lat_t; ++t) {
        std::fill_n(raw_t_h.data() + static_cast<std::size_t>(t) * hw, hw, vt[static_cast<std::size_t>(t)]);
      }
      if (n_audio > 0) {
        std::fill_n(raw_t_h.data() + n_video, n_audio, has_forced_audio ? 0.0f : ev.sigma_a);
      }
      std::fill_n(raw_t_h.data() + n_video + n_audio, cur_total_rows - n_video - n_audio, 0.0f);
      stage.upload(d_raw_t, raw_t_h.data(), static_cast<std::size_t>(cur_total_rows) * sizeof(float), stream);

      tela::magi2::ops::patchify_video(ev.x_vid, d_vid_rows, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                       cfg_.video_in_channels, stream);
      const bool use_ref_aud = !is_uncond && n_ref_audio > 0;
      if (use_ref_aud && aud_elems > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(d_aud_rows, ev.x_aud, aud_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      ForwardInput fwd{};
      fwd.video_rows_f32 = d_vid_rows;
      fwd.audio_rows_f32 = use_ref_aud ? d_aud_rows : ev.x_aud;
      fwd.text_rows_bf16 = is_uncond ? d_uncond_text : d_text;
      fwd.coords_f32 = is_uncond ? d_uncond_coords : d_coords;
      fwd.raw_t_f32 = d_raw_t;
      fwd.perm = is_uncond ? d_uncond_perm : d_perm;
      fwd.inv_perm = is_uncond ? d_uncond_inv_perm : d_inv_perm;
      fwd.video_out_f32 = d_v_vid_rows;
      fwd.audio_out_f32 = use_ref_aud ? d_v_aud_rows : ev.v_aud_out;
      fwd.total_rows = cur_total_rows;
      fwd.valid_rows = cur_total_rows;
      fwd.main_video_rows = n_video;
      fwd.main_audio_rows = n_audio;
      fwd.sizes = cur_sizes;
      fwd.video_grid = {lat_t, lat_h, lat_w};
      fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
      fwd.sigma = ev.sigma_v;
      fwd.step = ev.step;
      fwd.steps = ev.steps;
      fwd.spark_enabled = spark_active_for_step(eff_attention, ev.step, ev.steps, cur_total_rows);
      fwd.spark_topk = eff_attention.topk;
      fwd.qkv_chunk = qkv_chunk_rows;
      fwd.skip_layer_mask = ev.skip_layer_mask;
      if (want_reuse && ev.branch == EvalBranch::cond && !ev.is_substep && ev.skip_layer_mask == 0u) {
        fwd.plan_settings = &eff_attention;
        fwd.plan_layout = &plan_layout;
        fwd.plan_resources = &plan_resources_;
        fwd.plan_state = d_plan_state;
      }
      dit_.forward(fwd, stream);
      tela::magi2::ops::unpatchify_video(d_v_vid_rows, ev.v_vid_out, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                         cfg_.video_in_channels, stream);
      if (use_ref_aud && aud_elems > 0u) {
        CUDA_CHECK(
            cudaMemcpyAsync(ev.v_aud_out, d_v_aud_rows, aud_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
    };

    auto on_step = [](int, int, double) {};

    SamplingRequest sreq{};
    sreq.d_vid = d_vid_lat;
    sreq.d_aud = d_aud_lat;
    sreq.d_clean_vid = d_clean_vid;
    sreq.d_mask_vid = d_mask_vid;
    sreq.d_clean_aud = d_clean_aud;
    sreq.d_mask_aud = d_mask_aud;
    sreq.d_init_vid = d_init_clean_vid;
    sreq.d_init_prev_vid = d_init_prev_vid;
    sreq.d_init_prev_aud = d_init_prev_aud;
    sreq.vid_channels = cfg_.video_in_channels;
    sreq.vid_spatial = static_cast<std::size_t>(n_video);
    sreq.video_t = lat_t;
    sreq.video_h = lat_h;
    sreq.video_w = lat_w;
    sreq.aud_channels = cfg_.audio_in_channels;
    sreq.aud_spatial = static_cast<std::size_t>(n_audio);
    sreq.start_step = resumed.has_value() ? resumed->meta.step : 0;
    sreq.video_all_locked = has_dub;
    sreq.audio_all_locked = has_forced_audio;
    sreq.mix_initial_latent = (!resumed.has_value() && extras_.denoise < 1.0f && d_init_clean_vid != nullptr);
    sreq.sched = sched;
    sreq.sampler = extras_.sampler;
    sreq.cfg_scale = eff_cfg_scale;
    sreq.guidance = extras_.guidance;
    sreq.video_shift = req.shift;
    sreq.audio_shift = req.audio_shift;
    sreq.step_cache = eff_attention;
    if (!capture_hessians_.empty()) sreq.step_cache.step_cache = plan::StepCache::off;
    sreq.cancel_flag = cancel_flag_;
    sreq.observer = &step_observer;

    run_sampling_loop(sreq, sampler_arena_, eval_velocity, on_step, stream);
    if (want_reuse && plan_resources_.cache) {
      plan::sync(plan_resources_);
      plan_sync_guard.resources = nullptr;
    }
    if (hessian_cap) {
      gpu::sync_download(stream);
      hessian_cap->finalize(stream);
      log("hessian", std::format("finalized MAGI-2 Hessians in {}", parse::utf8_from_path(capture_hessians_)));
    }
    const double sample_ms = elapsed_ms(t_loop0);
    const PieceSummary dit_ps = dit_.is_loaded() ? dit_.weights().summary() : PieceSummary{};
    std::size_t peak_vram = vram_mapped_bytes();

    engine::RenderResult res{};
    res.width = req.width;
    res.height = req.height;
    res.fps = req.fps;
    res.latent_c = cfg_.video_in_channels;
    res.latent_t = lat_t;
    res.latent_h = lat_h;
    res.latent_w = lat_w;
    res.latent.resize(vid_elems);
    stage.download(res.latent.data(), d_vid_lat, vid_elems * sizeof(float), stream);
    if (aud_elems > 0u) {
      res.audio_latent.resize(aud_elems);
      res.audio_latent_shape = {1, n_audio, cfg_.audio_in_channels, 0};
      res.audio_latent_ndim = 3;
      stage.download(res.audio_latent.data(), d_aud_lat, aud_elems * sizeof(float), stream);
    }
    stage.release_gpu();
    stage.release_staging();

    const auto t_dec0 = Clock::now();
    hud_base.dit_ms = sample_ms;
    if (is_decode_ || extras_.stop_preview) {
      release_scratch(stream);
      emit_hud(TELA_STAGE_DECODE_START);
      decode_outputs(req, len, n_audio, has_dub, audio_disabled, has_forced_audio, passthrough_audio_pcm,
                     passthrough_audio_rate, res, stream);
      peak_vram = std::max(peak_vram, vram_mapped_bytes());
      hud_base.decode_ms = elapsed_ms(t_dec0);
      attach_res_mid_frame(hud_base, res);
      emit_hud(TELA_STAGE_DECODE_DONE, hud_base.decode_ms);
    }

    res.encode_ms = encode_ms;
    res.sample_ms = sample_ms;
    res.decode_ms = elapsed_ms(t_dec0);
    res.restore_ms = restore_ms;
    res.peak_bytes = peak_vram;
    res.is_cache_hit = prompt_cache_hit ? 1 : 0;
    res.step_ms = std::move(step_ms);
    const double total_ms = elapsed_ms(t_total0);
    emit_hud(TELA_STAGE_DONE, total_ms);
    emit_render_perf(dit_ps, res, total_ms);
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
    sampler_arena_.release();
    codec_arena_.release();
    release_io_stage();
    dit_.park_unpinned(stream);
    is_parked_ = true;
  }

  void release_vram(cudaStream_t stream) noexcept override { release_vram_impl(stream); }

 private:
  PinnedUploader& io_stage() {
    if (!io_stage_) io_stage_ = std::make_unique<PinnedUploader>("magi2_io_stage", PinnedUploader::k_min_slot_bytes);
    return *io_stage_;
  }

  std::size_t io_stage_need_pin_bytes() const noexcept {
    const std::size_t need = PinnedUploader::staging_pin_bytes(PinnedUploader::k_min_slot_bytes);
    const std::size_t owned = io_stage_ ? io_stage_->pinned_bytes() : 0u;
    return vram::sat_sub(need, owned);
  }

  void release_io_stage() noexcept {
    if (!io_stage_) return;
    io_stage_->drain();
    io_stage_->release_gpu();
    io_stage_->release_staging();
    io_stage_.reset();
  }

  void release_scratch(cudaStream_t stream) noexcept {
    if (stream) gpu::drain_teardown(stream);
    plan::release_caches(plan_resources_);
    release_io_stage();
    step_arena_.release();
    sampler_arena_.release();
    dit_.release_phase_scratch(stream);
  }

  void ensure_phase_budget(gpu::Phase phase, std::size_t need_vram, std::size_t need_host_pin, cudaStream_t stream) {
    const std::size_t plan_v = plan::vram_bytes(plan_resources_);
    const std::size_t plan_pin = plan::host_bytes(plan_resources_);
    const std::size_t io_stage_pin = io_stage_ ? io_stage_->pinned_bytes() : 0u;
    if (!dit_.is_loaded() && !text_enc_ && step_arena_.capacity() == 0u && sampler_arena_.capacity() == 0u &&
        plan_v == 0u && plan_pin == 0u && io_stage_pin == 0u) {
      return;
    }
    const std::size_t all_owned_vram = vram_mapped_bytes();
    const std::size_t floor_v = vram::steady_floor_bytes(profile_.facts.is_wddm, profile_.facts.vram);
    const std::size_t usable_v = vram::usable_bytes(device_, all_owned_vram, budget_cfg_.vram_cap_bytes, 0);
    const os::HostBudget hb = cuda::probe_host_budget(device_);
    const gpu::Snapshot snap = gpu::make_phase_snapshot({
        .device = device_,
        .is_integrated = profile_.facts.is_integrated,
        .all_owned_vram = all_owned_vram,
        .floor_vram = floor_v,
        .usable_vram = usable_v,
        .host_cap = os::host_capacity(),
        .process_rss_bytes = os::process_private_rss_bytes(),
        .pinned_now_bytes = os::currently_pinned_bytes(),
        .allow_pin = hb.allow_pin,
        .pin_free_bytes = hb.pin_free_bytes,
    });

    const std::size_t dit_scratch_v =
        dit_.phase_scratch_bytes() + step_arena_.capacity() + sampler_arena_.capacity() + plan_v;
    const std::size_t ra_pin =
        (dit_.is_loaded() && dit_.weights().uploader()) ? dit_.weights().uploader()->ra_pin_bytes() : 0u;
    const std::size_t stage_pin =
        (dit_.is_loaded() && dit_.weights().uploader()) ? dit_.weights().uploader()->stage_pin_bytes() : 0u;
    const std::size_t dit_scratch_pin = plan_pin + ra_pin + io_stage_pin;
    const std::size_t dit_weights_v =
        dit_.is_loaded() ? vram::sat_sub(dit_.vram_bytes(), dit_.phase_scratch_bytes()) : 0u;
    const std::size_t dit_weights_pin =
        dit_.is_loaded() ? (dit_.weights().tier1_pinned_bytes() + stage_pin) : 0u;
    const std::size_t text_v = text_enc_ ? text_enc_->vram_bytes() : 0u;

    const std::array<gpu::EvictableStage, 3> stages{{
        {.stage_id = 0u, .role = gpu::StageRole::scratch, .vram_bytes = dit_scratch_v, .host_bytes = dit_scratch_pin,
         .reload_cost_ms = 0.0, .pinned_required = false, .pin_bytes = dit_scratch_pin},
        {.stage_id = 1u, .role = gpu::StageRole::aux_encoder, .vram_bytes = text_v, .host_bytes = 0u,
         .reload_cost_ms = 50.0, .pinned_required = false, .pin_bytes = 0u},
        {.stage_id = 2u, .role = gpu::StageRole::backbone_resident, .vram_bytes = dit_weights_v,
         .host_bytes = dit_weights_pin, .reload_cost_ms = 500.0, .pinned_required = false,
         .pin_bytes = dit_weights_pin},
    }};
    const auto has_limit = [&](gpu::ResourceKind rk) {
      return std::ranges::find(snap.limits, gpu::Resource{rk, 0}, &gpu::Limit::resource) != snap.limits.end();
    };
    std::vector<gpu::PhaseCost> incoming;
    if (need_vram > 0u) incoming.push_back({phase, 0, {gpu::ResourceKind::device, device_}, need_vram, 0});
    if (need_host_pin > 0u) {
      incoming.push_back({phase, 1, {gpu::ResourceKind::pin, 0}, need_host_pin, 0});
      if (has_limit(gpu::ResourceKind::ram)) incoming.push_back({phase, 2, {gpu::ResourceKind::ram, 0}, need_host_pin, 0});
      if (has_limit(gpu::ResourceKind::commit)) {
        incoming.push_back({phase, 3, {gpu::ResourceKind::commit, 0}, need_host_pin, 0});
      }
    }
    const gpu::EvictionPlan ep = gpu::pick_evictions(snap, stages, incoming, device_);
    const auto picked = [&](std::uint32_t id) { return std::ranges::find(ep.stage_ids, id) != ep.stage_ids.end(); };
    if (picked(0u)) release_scratch(stream);
    if (picked(1u) && text_enc_) text_enc_->evict();
    if (picked(2u) && dit_.is_loaded()) {
      dit_.park_unpinned(stream);
      is_parked_ = true;
    }
  }

  void ensure_text_budget(cudaStream_t stream) {
    const std::size_t qwen_file_b = checkpoint_file_bytes(text_encoder_path_);
    const std::size_t qwen_vram = (text_enc_ && text_enc_->vram_bytes() > 0u) ? 0u : qwen_file_b;
    std::size_t qwen_pin = PinnedUploader::staging_pin_bytes();
    if (text_enc_) {
      qwen_pin = text_enc_->pin_bytes();
    } else {
      if (text_pin_bytes_ == 0u && !text_encoder_path_.empty()) {
        try {
          text_pin_bytes_ = qwen35::Encoder::estimate_pin_bytes(text_encoder_path_);
        } catch (...) {
          text_pin_bytes_ = PinnedUploader::staging_pin_bytes();
        }
      }
      if (text_pin_bytes_ > 0u) qwen_pin = text_pin_bytes_;
    }
    ensure_phase_budget(gpu::Phase::encode, qwen_vram, qwen_pin, stream);
  }

  void prepare_dit(const VramPlan& vp, const WeightBudgetConfig& run_budget, double& restore_ms,
                   cudaStream_t stream) {
    const auto t_load0 = Clock::now();
    ScopeGuard park_on_err([&] {
      dit_.park_unpinned(stream);
      is_parked_ = true;
    });
    if (!dit_.is_loaded()) {
      dit_.realize_plan(vp, run_budget, stream, loras_);
      if (strict_fastpath_ && dit_.weights().summary().tier1_partial_pin) {
        throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
      }
      dit_.set_cuda_graph(cuda_graph_);
      dit_.set_cancel_flag(cancel_flag_);
      restore_ms += elapsed_ms(t_load0);
    } else {
      const std::size_t cur_resident = dit_.weights().summary().vram_bytes;
      const WeightBudgetConfig& cur = dit_.weights().options().budget;
      const bool structural_changed =
          cur.vram_cap_bytes != run_budget.vram_cap_bytes ||
          cur.allow_resident_weights != run_budget.allow_resident_weights ||
          cur.host_pin_budget_bytes != run_budget.host_pin_budget_bytes ||
          cur.enable_tier1 != run_budget.enable_tier1;
      const bool has_offloaded =
          dit_.weights().tier1_pinned_bytes() > 0u || dit_.weights().summary().tier2_bytes > 0u;
      const bool reserve_grew =
          has_offloaded && run_budget.host_pin_reserve_bytes > cur.host_pin_reserve_bytes;
      if (cur_resident > vp.weight_vram_target || structural_changed || reserve_grew) {
        (void)dit_.rebudget(vp.weight_vram_target, run_budget, stream);
        if (strict_fastpath_ && dit_.weights().summary().tier1_partial_pin) {
          throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover during rebudget");
        }
        restore_ms += elapsed_ms(t_load0);
      }
    }
    is_parked_ = false;
    park_on_err.dismiss();
  }

  void emit_render_perf(const PieceSummary& dit_ps, const engine::RenderResult& res, double total_ms) const {
    perf::state().set_field("tiers", std::format("vram:{},tier1:{},tier2:{}", dit_ps.vram_pieces, dit_ps.tier1_pieces,
                                                 dit_ps.tier2_pieces));
    perf::state().set_field("dit_realizes", std::to_string(dit_.weights().realize_count()));
    perf::state().emit({
        .streamed_blocks = dit_ps.tier1_pieces + dit_ps.tier2_pieces,
        .total_blocks = dit_ps.total_pieces,
        .cc = profile_.facts.cc,
        .enc_ms = res.encode_ms,
        .dit_ms = res.sample_ms,
        .vae_ms = res.decode_ms,
        .total_ms = total_ms,
        .load_ms = res.restore_ms,
        .peak_vram_bytes = res.peak_bytes,
    });
  }

  void clear_encode_cache() noexcept {
    encode_track_.invalidate_all();
    cached_prompt_ = {};
    cached_first_frame_ = {};
    cached_ref_images_ = {};
    cached_mperm_ = {};
    cached_coords_.clear();
  }

  void ensure_text_encoder() {
    if (!text_enc_) {
      qwen35::OpenOptions qopts{};
      qopts.device = device_;
      qopts.vram_budget_bytes = budget_cfg_.vram_cap_bytes;
      qopts.max_layers = k_qwen35_feature_layer + 1;
      text_enc_ = qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
    }
    TELA_CHECK(text_enc_->tokenizer() != nullptr, "magi2: Qwen3.5 encoder has no tokenizer");
  }

  void encode_text_features(const ExtractedRefs& refs, const LoadedRefMods& refmods, const char* prompt,
                            bool need_uncond, const std::string& prompt_neg, std::vector<__nv_bfloat16>& text_feats_h,
                            int& l_text, std::vector<__nv_bfloat16>& uncond_text_feats_h, int& l_text_uncond,
                            cudaStream_t stream) {
    ensure_text_budget(stream);
    ensure_text_encoder();
    TextEvictGuard evict_guard{text_enc_.get()};
    const std::string raw_prompt = prompt ? std::string(prompt) : std::string{};
    encode_one_prompt(refs, refmods, raw_prompt, true, text_feats_h, l_text, stream);
    if (need_uncond) {
      encode_one_prompt(refs, refmods, prompt_neg, false, uncond_text_feats_h, l_text_uncond, stream);
    }
  }

  TokenizedPrompt tokenize_for_prompt(const ExtractedRefs& refs, const LoadedRefMods& refmods,
                                      const std::string& raw_prompt, bool attach_refs,
                                      std::vector<PreparedQwenVideo>* out_qwen_vids) const {
    const bool has_any_visual = refs.has_visual() || refmods.has_visual();
    const int total_standalone_audio = refs.standalone_audio_count + static_cast<int>(refmods.audios.size());
    const std::string formatted = format_text(raw_prompt);
    if (attach_refs && has_any_visual) {
      if (refs.has_visual() && !text_enc_->has_vision()) {
        if (text_enc_->config().is_gguf) {
          throw parse::ValidationError(
              "magi2: --ref image/video references on a GGUF text encoder require embedded vision weights or a "
              "compatible sidecar mmproj GGUF (e.g. mmproj-BF16.gguf with out_hidden=" +
                  std::to_string(text_enc_->config().hidden) + " placed alongside the GGUF checkpoint)",
              "text_encoder");
        }
        throw parse::ValidationError(
            "magi2: --ref image/video references require a Qwen3.5 safetensors checkpoint containing model.visual.* "
            "weights (e.g. qwen3.5_27b_w4a8_int.safetensors); the loaded text encoder has no vision tower",
            "text_encoder");
      }
      const int spatial_merge = text_enc_->has_vision() ? text_enc_->config().vision.spatial_merge : 2;
      if (refmods.has_visual() && spatial_merge != 2) {
        throw parse::ValidationError("magi2 refmod: loaded vision encoder spatial_merge " +
                                         std::to_string(spatial_merge) + " != 2 required by " +
                                         std::string(k_magi2_vision_encoder_id),
                                     "refmod");
      }
      const qwen35::VisionConfig& vc = text_enc_->config().vision;
      std::vector<RefImageDim> img_dims;
      img_dims.reserve(refs.pics.size());
      for (const tela_picture& pic : refs.pics) img_dims.push_back(RefImageDim{pic.width, pic.height});
      std::vector<RefVideoDim> vid_dims;
      vid_dims.reserve(refs.vids.size());
      for (const tela_video& vid : refs.vids) {
        vid_dims.push_back(RefVideoDim{vid.frames, vid.width, vid.height, static_cast<double>(vid.fps)});
      }
      const std::vector<RefSlot> ref_slots = build_ref_slots(RefSlotSpec{
          .images = img_dims,
          .refmod_images = refmods.images,
          .videos = vid_dims,
          .refmod_videos = refmods.videos,
          .standalone_audio_count = total_standalone_audio,
          .patch_size = vc.patch_size,
          .temporal_patch = vc.temporal_patch,
          .spatial_merge = spatial_merge,
      });
      if (out_qwen_vids != nullptr) {
        out_qwen_vids->clear();
        out_qwen_vids->reserve(refs.vids.size());
        for (const tela_video& vid : refs.vids) {
          out_qwen_vids->push_back(prepare_qwen_video(vid.rgb, vid.frames, vid.width, vid.height,
                                                      static_cast<double>(vid.fps), vc.patch_size, vc.temporal_patch,
                                                      vc.spatial_merge));
        }
      }
      return tokenize_multimodal_prompt(*text_enc_->tokenizer(), formatted, ref_slots, spatial_merge);
    }
    if (attach_refs && total_standalone_audio > 0) {
      const std::vector<RefKind> aud_refs(static_cast<std::size_t>(total_standalone_audio), RefKind::audio);
      return tokenize_prompt(*text_enc_->tokenizer(), formatted, aud_refs);
    }
    return tokenize_prompt(*text_enc_->tokenizer(), formatted);
  }

  void encode_one_prompt(const ExtractedRefs& refs, const LoadedRefMods& refmods, const std::string& raw_prompt,
                         bool attach_refs, std::vector<__nv_bfloat16>& out_feats, int& out_tokens,
                         cudaStream_t stream) {
    const int tap_layer = std::min(k_qwen35_feature_layer, text_enc_->default_feature_layer());
    const std::array<int, 1> taps = {tap_layer};
    const bool has_any_visual = refs.has_visual() || refmods.has_visual();
    qwen35::EncodeRequest er{};
    er.tap_layers = taps;
    er.apply_final_norm = false;

    std::vector<qwen35::ImageRef> qimgs;
    std::vector<qwen35::VisionTokenSpan> pre_vtokens;
    std::vector<PreparedQwenVideo> qwen_vids;
    const TokenizedPrompt tok = tokenize_for_prompt(refs, refmods, raw_prompt, attach_refs, &qwen_vids);
    if (attach_refs && has_any_visual) {
      const int spatial_merge = text_enc_->has_vision() ? text_enc_->config().vision.spatial_merge : 2;
      const qwen35::VisionConfig& vc = text_enc_->config().vision;
      const int live_img_count = static_cast<int>(refs.pics.size());
      const int live_vid_count = static_cast<int>(refs.vids.size());
      qimgs.reserve(tok.vision_spans.size());
      pre_vtokens.reserve(tok.vision_spans.size());
      for (const VisionSpan& sp : tok.vision_spans) {
        if (sp.kind == RefKind::image) {
          if (sp.image_index < live_img_count) {
            const tela_picture& pic = refs.pics[static_cast<std::size_t>(sp.image_index)];
            qimgs.push_back(
                qwen35::ImageRef{pic.rgb, pic.width, pic.height, sp.token_offset, sp.grid_h, sp.grid_w, nullptr});
          } else {
            const LoadedRefModVisual& rm = refmods.images[static_cast<std::size_t>(sp.image_index - live_img_count)];
            TELA_CHECK((sp.grid_h % spatial_merge) == 0 && (sp.grid_w % spatial_merge) == 0,
                       "magi2 refmod: image vision grid must be divisible by spatial_merge");
            const int span_rows = (sp.grid_h / spatial_merge) * (sp.grid_w / spatial_merge);
            TELA_CHECK(span_rows == rm.vision_rows,
                       "magi2 refmod: image vision span rows mismatch (span_rows != rm.vision_rows)");
            static_assert(sizeof(__nv_bfloat16) == sizeof(std::uint16_t));
            const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(rm.vision_tokens_bf16.data());
            pre_vtokens.push_back(
                qwen35::VisionTokenSpan{sp.token_offset, rm.vision_rows,
                                        std::span<const __nv_bfloat16>(ptr, rm.vision_tokens_bf16.size())});
          }
        } else {
          if (sp.image_index < live_vid_count) {
            const PreparedQwenVideo& qv = qwen_vids[static_cast<std::size_t>(sp.image_index)];
            const int f0 = sp.pair_index * vc.temporal_patch;
            const int f1 = std::min(f0 + vc.temporal_patch - 1, qv.frames - 1);
            const std::size_t fb = checked::mul(checked::mul(std::size_t(qv.width), std::size_t(qv.height)), 3u);
            qimgs.push_back(qwen35::ImageRef{qv.rgb.data() + static_cast<std::size_t>(f0) * fb, qv.width, qv.height,
                                             sp.token_offset, sp.grid_h, sp.grid_w,
                                             qv.rgb.data() + static_cast<std::size_t>(f1) * fb});
          } else {
            const LoadedRefModVisual& rm = refmods.videos[static_cast<std::size_t>(sp.image_index - live_vid_count)];
            TELA_CHECK((sp.grid_h % spatial_merge) == 0 && (sp.grid_w % spatial_merge) == 0,
                       "magi2 refmod: video vision grid must be divisible by spatial_merge");
            const int rows_per_pair = (sp.grid_h / spatial_merge) * (sp.grid_w / spatial_merge);
            const std::size_t pair_elems =
                checked::mul(static_cast<std::size_t>(rows_per_pair), static_cast<std::size_t>(rm.vision_dim));
            const std::size_t elem_off = checked::mul(static_cast<std::size_t>(sp.pair_index), pair_elems);
            TELA_CHECK(elem_off + pair_elems <= rm.vision_tokens_bf16.size(),
                       "magi2 refmod: video vision_tokens slice out of range");
            static_assert(sizeof(__nv_bfloat16) == sizeof(std::uint16_t));
            const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(rm.vision_tokens_bf16.data() + elem_off);
            pre_vtokens.push_back(qwen35::VisionTokenSpan{sp.token_offset, rows_per_pair,
                                                          std::span<const __nv_bfloat16>(ptr, pair_elems)});
          }
        }
      }
      er.ids = tok.ids;
      er.images = qimgs;
      er.vision_tokens = pre_vtokens;
      er.pos_t = tok.pos_t;
      er.pos_h = tok.pos_h;
      er.pos_w = tok.pos_w;
    } else {
      er.ids = tok.ids;
    }

    const qwen35::EncodeResult enc_res = text_enc_->encode(er, stream);
    TELA_CHECK(!enc_res.taps.empty() && enc_res.hidden == cfg_.text_in_channels,
               "magi2: unexpected Qwen3.5 feature hidden dimension");
    const std::size_t start = std::min(tok.prompt_start, static_cast<std::size_t>(enc_res.tokens));
    out_tokens = enc_res.tokens - static_cast<int>(start);
    out_feats.assign(enc_res.taps[0].begin() + static_cast<std::ptrdiff_t>(start * std::size_t(enc_res.hidden)),
                     enc_res.taps[0].end());
  }

  void decode_outputs(const RequestOptions& req, const LatentLengths& len, int n_audio, bool has_dub,
                      bool audio_disabled, bool has_forced_audio, std::vector<float>& passthrough_audio_pcm,
                      int passthrough_audio_rate, engine::RenderResult& res, cudaStream_t stream) {
    throw_if_cancelled(cancel_flag_);
    const int lat_t = len.video_t;
    const int lat_h = req.height / k_vae_spatial_stride;
    const int lat_w = req.width / k_vae_spatial_stride;
    const bool need_video_dec = !has_dub && !extras_.turbo_vae.empty();
    const bool need_audio_dec = !audio_disabled && !has_forced_audio && n_audio > 0 && !extras_.audio_vae.empty() &&
                                !extras_.audio_latent_stats.empty();

    const std::size_t vid_bytes = need_video_dec ? checked::mul(res.latent.size(), sizeof(float)) : 0u;
    const std::size_t aud_bytes = need_audio_dec ? checked::mul(res.audio_latent.size(), sizeof(float)) : 0u;
    const std::size_t o_aud = checked::round_up(vid_bytes, k_vram_align_bytes);
    const std::size_t lat_vram_bytes = checked::add(o_aud, checked::round_up(aud_bytes, k_vram_align_bytes));

    if (need_video_dec || need_audio_dec) {
      if (is_oneshot_) {
        if (dit_.is_loaded()) {
          dit_.park_unpinned(stream);
          is_parked_ = true;
        }
      } else {
        std::size_t decode_need = 0u;
        if (need_video_dec) {
          decode_need = std::max(
              decode_need, tela::magi2::TurboVAED::estimate_streaming_vram_bytes(extras_.turbo_vae, lat_h, lat_w));
        }
        if (need_audio_dec) {
          decode_need = std::max(decode_need, tela::magi2::AudioVae::estimate_decode_vram_bytes(
                                                  extras_.audio_vae, extras_.audio_latent_stats, n_audio));
        }
        ensure_phase_budget(gpu::Phase::decode, checked::add(decode_need, lat_vram_bytes),
                            io_stage_need_pin_bytes(), stream);
      }
    }

    decode::VaeCleanup decode_guard{stream, &turbo_vae_, &audio_vae_, &codec_arena_, &step_arena_};
    PinnedUploader& dec_stage = io_stage();
    float* d_vid_lat = nullptr;
    float* d_aud_lat = nullptr;
    if (lat_vram_bytes > 0u) {
      step_arena_.ensure(lat_vram_bytes);
      if (vid_bytes > 0u) {
        d_vid_lat = reinterpret_cast<float*>(step_arena_.at(0));
        dec_stage.upload(d_vid_lat, res.latent.data(), vid_bytes, stream);
      }
      if (aud_bytes > 0u) {
        d_aud_lat = reinterpret_cast<float*>(step_arena_.at(o_aud));
        dec_stage.upload(d_aud_lat, res.audio_latent.data(), aud_bytes, stream);
      }
    }

    if (need_video_dec) {
      throw_if_cancelled(cancel_flag_);
      if (!turbo_vae_) turbo_vae_ = tela::magi2::TurboVAED::load(extras_.turbo_vae, stream);
      decode::VideoFrames vid = decode::video_latent(*turbo_vae_, d_vid_lat, lat_t, lat_h, lat_w, len.tail,
                                                     codec_arena_, dec_stage, stream, cancel_flag_, 0,
                                                     budget_cfg_.vram_cap_bytes);
      res.frame_count = vid.frame_count;
      res.frames = std::move(vid.frames);
      turbo_vae_->free_vram(stream);
      turbo_vae_.reset();
      codec_arena_.release();
    }

    if (has_forced_audio && !passthrough_audio_pcm.empty()) {
      res.audio_rate = passthrough_audio_rate;
      res.audio = std::move(passthrough_audio_pcm);
    } else if (need_audio_dec) {
      throw_if_cancelled(cancel_flag_);
      if (!audio_vae_) {
        audio_vae_ = tela::magi2::AudioVae::load(extras_.audio_vae, extras_.audio_latent_stats, stream);
      }
      res.audio_rate = tela::magi2::AudioVae::k_sample_rate;
      res.audio = decode::audio_latent(*audio_vae_, d_aud_lat, n_audio, codec_arena_, dec_stage, stream, cancel_flag_,
                                       budget_cfg_.vram_cap_bytes);
      audio_vae_->free_vram(stream);
      audio_vae_.reset();
      codec_arena_.release();
    }
    step_arena_.release();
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
    text_pin_bytes_ = 0u;
    if (turbo_vae_) {
      try { turbo_vae_->free_vram(stream); } catch (...) {}
      turbo_vae_.reset();
    }
    if (audio_vae_) {
      try { audio_vae_->free_vram(stream); } catch (...) {}
      audio_vae_.reset();
    }
    step_arena_.release();
    sampler_arena_.release();
    codec_arena_.release();
    release_io_stage();
    dit_.release_vram(stream);
    is_parked_ = false;
    is_ready_ = false;
  }

  int device_ = 0;
  fs::path ckpt_path_;
  std::string checkpoint_hash_;
  fs::path models_dir_;
  fs::path text_encoder_path_;
  fs::path tokenizer_path_;
  fs::path capture_hessians_;
  engine::PreviewMode preview_mode_ = engine::PreviewMode::auto_;
  FamilyExtras extras_{};
  std::vector<lora::File> loras_;
  WeightBudgetConfig budget_cfg_{};
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool strict_fastpath_ = false;
  bool is_decode_ = true;
  bool is_cache_ = true;
  bool is_oneshot_ = false;
  int default_steps_ = 16;
  gpu::Profile profile_{};
  Config cfg_{};
  QuantSummary probed_quant_{};
  bool is_ready_ = false;
  bool is_parked_ = false;

  Dit dit_;
  Arena step_arena_;
  Arena sampler_arena_;
  Arena codec_arena_;
  std::unique_ptr<PinnedUploader> io_stage_;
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
  std::size_t text_pin_bytes_ = 0;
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
  f.decode_spec.supported = true;
  f.decode_spec.max_segments = static_cast<std::size_t>(k_max_stitch_segments);
  f.decode_spec.default_fps = 25.0;
  f.decode_spec.allowed_fps = {12.5, 25.0};
  f.decode_spec.allowed_fps_count = 2;
  f.build_refmod = &build_refmod;
  return f;
}

}  // namespace tela::models::magi2

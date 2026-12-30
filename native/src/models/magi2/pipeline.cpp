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
#include "models/common/checkpoint.h"
#include "models/common/fit.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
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

constexpr std::array<engine::OptionDef, 26> k_family_options = {{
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
    {"spark-topk", engine::OptionKind::number, engine::HttpMode::allow},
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
  int default_steps = 16;
  gpu::Profile profile{};
  Config cfg{};
};

void prepare_arena(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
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
    std::size_t total =
        dit_.vram_bytes() + step_arena_.capacity() + sampler_arena_.capacity() + codec_arena_.capacity();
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
          "magi2: video references (--guide / video --ref) are not yet supported; use --ref <image> for R2V, "
          "--first-frame <image> for I2V, or --dub <video> for video-locked audio dubbing",
          "ref");
    }
    if (in.audio_refs != nullptr && in.audio_ref_count > 0) {
      throw parse::ValidationError("magi2: --audio-ref multi-clip audio references are not yet supported; use --audio <path>",
                                   "audio");
    }
    const bool has_dub = !extras_.dub_video.empty();
    const bool has_forced_audio =
        (extras_.audio_mode == AudioInputMode::forced) || (in.audio != nullptr && in.audio_samples > 0);
    const bool audio_disabled = (extras_.audio_mode == AudioInputMode::none);
    if (has_dub && (has_forced_audio || audio_disabled)) {
      throw parse::ValidationError("magi2: --dub cannot be combined with --audio none or forced --audio", "dub");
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
      ref_pics.reserve(static_cast<std::size_t>(in.sheet_count) + extra_ref_pics.size());
      for (int i = 0; i < in.sheet_count; ++i) {
        const tela_picture& pic = in.sheets[i];
        TELA_CHECK(pic.rgb != nullptr && pic.width > 0 && pic.height > 0,
                   "magi2: invalid reference image at slot " + std::to_string(i));
        ref_pics.push_back(pic);
      }
    }
    for (const engine::Picture& ep : extra_ref_pics) {
      tela_picture tp{};
      tp.rgb = ep.rgb.data();
      tp.width = ep.width;
      tp.height = ep.height;
      ref_pics.push_back(tp);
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

    engine::Picture last_frame_pic{};
    const bool has_last_frame = !extras_.last_frame.empty();
    if (has_last_frame) {
      engine::check_file(extras_.last_frame, "last_frame");
      last_frame_pic = engine::read_picture(extras_.last_frame);
    }

    const bool has_i2v = (i2v_rgb != nullptr && i2v_w > 0 && i2v_h > 0);
    const bool has_canvas = !extras_.canvas.empty();
    const bool has_refs = !ref_pics.empty();
    const bool has_init_latent = has_i2v || has_canvas || has_dub;
    validate_conditioning(extras_, has_init_latent, cfg_.num_layers);

    std::vector<std::uint8_t> pinned_lat_frames =
        has_dub ? std::vector<std::uint8_t>(static_cast<std::size_t>(lat_t), 1u)
                : resolve_pin_mask(extras_.pins, total_video_frames, lat_t, has_i2v, has_last_frame);
    const bool any_video_pinned =
        std::any_of(pinned_lat_frames.begin(), pinned_lat_frames.end(), [](std::uint8_t v) { return v != 0u; });

    if (has_i2v || has_last_frame || has_refs || has_dub || has_canvas) {
      if (extras_.video_vae.empty()) {
        throw parse::ValidationError(
            "magi2: --video-vae is required for I2V, --last-frame, --pins, --ref, --canvas, or --dub encoding",
            "video-vae");
      }
      engine::check_file(extras_.video_vae, "video-vae");
    }
    if (has_forced_audio) {
      if (extras_.audio_vae.empty() || extras_.audio_latent_stats.empty()) {
        throw parse::ValidationError(
            "magi2: forced --audio requires --audio-vae and --audio-latent-stats for EAR-VAE audio encoding",
            "audio-vae");
      }
      engine::check_file(extras_.audio_vae, "audio-vae");
      engine::check_file(extras_.audio_latent_stats, "audio-latent-stats");
    }

    const float eff_cfg_scale = (in.cfg_scale > 1.0f) ? in.cfg_scale : extras_.cfg_scale;
    const std::string eff_prompt_neg =
        (in.prompt_neg != nullptr && *in.prompt_neg != '\0') ? std::string(in.prompt_neg) : extras_.prompt_neg;
    const bool need_uncond = eff_cfg_scale > 1.0f;

    std::vector<__nv_bfloat16> text_feats_h;
    std::vector<__nv_bfloat16> uncond_text_feats_h;
    int l_text = 0;
    int l_text_uncond = 0;
    {
      if (!text_enc_) {
        qwen35::OpenOptions qopts{};
        qopts.device = device_;
        if (vram_budget_.has_value()) qopts.vram_budget_bytes = *vram_budget_;
        text_enc_ = qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
      }
      TELA_CHECK(text_enc_->tokenizer() != nullptr, "magi2: Qwen3.5 encoder has no tokenizer");
      const int tap_layer = std::min(k_qwen35_feature_layer, text_enc_->default_feature_layer());
      const std::array<int, 1> taps = {tap_layer};

      auto encode_one_prompt = [&](const std::string& raw_prompt, bool attach_refs, int& out_tokens) {
        const std::string formatted = format_text(raw_prompt);
        qwen35::EncodeRequest er{};
        er.tap_layers = taps;
        er.apply_final_norm = false;

        TokenizedPrompt tok{};
        std::vector<qwen35::ImageRef> qimgs;
        if (attach_refs && has_refs) {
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
        out_tokens = enc_res.tokens - static_cast<int>(start);
        return std::vector<__nv_bfloat16>(
            enc_res.taps[0].begin() + static_cast<std::ptrdiff_t>(start * std::size_t(enc_res.hidden)),
            enc_res.taps[0].end());
      };

      const std::string raw_prompt = in.prompt ? std::string(in.prompt) : std::string{};
      text_feats_h = encode_one_prompt(raw_prompt, true, l_text);
      if (need_uncond) {
        uncond_text_feats_h = encode_one_prompt(eff_prompt_neg, false, l_text_uncond);
      }
      text_enc_->evict();
    }

    const std::size_t vid_elems = static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video);
    const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    std::vector<float> clean_vid_h;
    std::vector<float> mask_vid_h;
    std::vector<float> init_clean_vid_h;
    std::vector<float> ref_vid_rows_h;
    RefCoordSpecs ref_specs{};
    if (has_i2v || has_last_frame || has_refs || has_dub || has_canvas) {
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

      auto encode_rgb_clip = [&](const std::uint8_t* rgb_frames, int n_frames, int h, int w) -> std::vector<float> {
        const int enc_tile = std::max(h, w);
        const std::size_t hw = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
        const std::size_t rgb_elems = static_cast<std::size_t>(n_frames) * 3u * hw;
        std::vector<float> rgb_tchw(rgb_elems);
        for (int f = 0; f < n_frames; ++f) {
          const std::uint8_t* src_f = rgb_frames + static_cast<std::size_t>(f) * hw * 3u;
          float* dst_f = rgb_tchw.data() + static_cast<std::size_t>(f) * 3u * hw;
          for (std::size_t i = 0; i < hw; ++i) {
            for (int ch = 0; ch < 3; ++ch) {
              const float v = 2.0f * (static_cast<float>(src_f[i * 3u + static_cast<std::size_t>(ch)]) / 255.0f) - 1.0f;
              dst_f[static_cast<std::size_t>(ch) * hw + i] = bf16::to_f32(bf16::from_f32(v));
            }
          }
        }
        const std::size_t rgb_bytes = rgb_elems * sizeof(float);
        const std::size_t lat_bytes = vid_elems * sizeof(float);
        const std::size_t vae_ws = enc_vae->scratch_bytes(n_frames, h, w, false, enc_tile);
        const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
        const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
        prepare_arena(codec_arena_, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
        auto* d_rgb = reinterpret_cast<float*>(codec_arena_.at(0));
        auto* d_lat = reinterpret_cast<float*>(codec_arena_.at(o_lat));
        void* d_ws = codec_arena_.at(o_ws);
        stage.upload(d_rgb, rgb_tchw.data(), rgb_bytes, stream);
        nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
        enc_vae->encode(vctx, d_rgb, n_frames, h, w, d_lat, nullptr, stream, enc_tile);
        std::vector<float> out(vid_elems);
        stage.download(out.data(), d_lat, lat_bytes, stream);
        return out;
      };

      auto encode_fitted_frame = [&](const std::uint8_t* rgb, int w, int h) -> std::vector<float> {
        const std::vector<std::uint8_t> fitted = vae::fit_cover(rgb, w, h, req.width, req.height);
        const std::size_t hw = static_cast<std::size_t>(req.width) * static_cast<std::size_t>(req.height);
        std::vector<float> rgb_chw(3u * hw);
        for (std::size_t i = 0; i < hw; ++i) {
          for (int ch = 0; ch < 3; ++ch) {
            const float norm_v =
                2.0f * (static_cast<float>(fitted[i * 3u + static_cast<std::size_t>(ch)]) / 255.0f) - 1.0f;
            rgb_chw[static_cast<std::size_t>(ch) * hw + i] = bf16::to_f32(bf16::from_f32(norm_v));
          }
        }
        return encode_one_frame(rgb_chw, req.height, req.width);
      };

      auto write_lat_slice = [&](std::vector<float>& dst_cthw, int t_idx, const std::vector<float>& lat1_chw) {
        const std::size_t hw = static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
        const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * hw;
        for (int c = 0; c < cfg_.video_in_channels; ++c) {
          std::copy_n(lat1_chw.data() + static_cast<std::size_t>(c) * hw, hw,
                      dst_cthw.data() + static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t_idx) * hw);
        }
      };

      if (any_video_pinned) {
        clean_vid_h.assign(vid_elems, 0.0f);
        mask_vid_h.assign(vid_elems, 1.0f);
        const std::size_t hw = static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
        const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * hw;
        for (int t = 0; t < lat_t; ++t) {
          if (pinned_lat_frames[static_cast<std::size_t>(t)] == 0u) continue;
          for (int c = 0; c < cfg_.video_in_channels; ++c) {
            std::fill_n(mask_vid_h.data() + static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t) * hw,
                        hw, 0.0f);
          }
        }
      }

      if (has_dub) {
        engine::check_file(extras_.dub_video, "dub");
        const int target_f = 1 + k_vae_temporal_stride * (lat_t - 1);
        const engine::ClipScale sc{.mode = engine::ClipScaleMode::cover, .width = req.width, .height = req.height};
        const engine::Clip clip = engine::read_clip(extras_.dub_video, target_f, req.fps, {}, sc);
        const engine::ControlFrames cf =
            engine::fit_control_frames(clip.frames.data(), clip.count, clip.width, clip.height, target_f, req.width,
                                       req.height);
        clean_vid_h = encode_rgb_clip(cf.rgb.data(), target_f, req.height, req.width);
      } else {
        if (has_canvas) {
          engine::check_file(extras_.canvas, "canvas");
          const std::string ext = parse::ascii_lower(parse::utf8_from_path(extras_.canvas.extension()));
          const bool is_img = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp");
          if (is_img) {
            const engine::Picture pic = engine::read_picture(extras_.canvas);
            const std::vector<float> lat1 = encode_fitted_frame(pic.rgb.data(), pic.width, pic.height);
            init_clean_vid_h.assign(vid_elems, 0.0f);
            for (int t = 0; t < lat_t; ++t) write_lat_slice(init_clean_vid_h, t, lat1);
          } else {
            const int target_f = 1 + k_vae_temporal_stride * (lat_t - 1);
            const engine::ClipScale sc{.mode = engine::ClipScaleMode::cover, .width = req.width, .height = req.height};
            const engine::Clip clip = engine::read_clip(extras_.canvas, target_f, req.fps, {}, sc);
            const engine::ControlFrames cf =
                engine::fit_control_frames(clip.frames.data(), clip.count, clip.width, clip.height, target_f,
                                           req.width, req.height);
            init_clean_vid_h = encode_rgb_clip(cf.rgb.data(), target_f, req.height, req.width);
          }
        }
        if (has_i2v) {
          const std::vector<float> lat0 = encode_fitted_frame(i2v_rgb, i2v_w, i2v_h);
          write_lat_slice(clean_vid_h, 0, lat0);
          if (init_clean_vid_h.empty() && extras_.denoise < 1.0f) {
            init_clean_vid_h.assign(vid_elems, 0.0f);
            for (int t = 0; t < lat_t; ++t) write_lat_slice(init_clean_vid_h, t, lat0);
          }
        }
        if (has_last_frame) {
          const std::vector<float> lat_last =
              encode_fitted_frame(last_frame_pic.rgb.data(), last_frame_pic.width, last_frame_pic.height);
          write_lat_slice(clean_vid_h, lat_t - 1, lat_last);
        }
        for (std::size_t pi = 0; pi < extras_.pins.size(); ++pi) {
          const int p = extras_.pins[pi];
          if (p < 0) continue;
          const int lt = p / k_vae_temporal_stride;
          if (pi < ref_pics.size()) {
            const tela_picture& rp = ref_pics[pi];
            write_lat_slice(clean_vid_h, lt, encode_fitted_frame(rp.rgb, rp.width, rp.height));
          } else if (has_i2v) {
            write_lat_slice(clean_vid_h, lt, encode_fitted_frame(i2v_rgb, i2v_w, i2v_h));
          }
        }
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

    std::vector<float> clean_aud_h;
    std::vector<float> mask_aud_h;
    std::vector<float> passthrough_audio_pcm;
    int passthrough_audio_rate = 0;
    if (has_forced_audio && n_audio > 0) {
      std::vector<float> stereo_interleaved;
      int src_samples = 0;
      int src_rate = tela::magi2::AudioVae::k_sample_rate;
      if (!extras_.audio_path.empty()) {
        engine::check_file(extras_.audio_path, "audio");
        const engine::Pcm pcm = engine::read_pcm(extras_.audio_path);
        stereo_interleaved = pcm.samples;
        src_samples = pcm.count;
        src_rate = pcm.rate > 0 ? pcm.rate : tela::magi2::AudioVae::k_sample_rate;
      } else {
        TELA_CHECK(in.audio != nullptr && in.audio_samples > 0, "magi2: forced audio requires PCM input");
        src_samples = in.audio_samples;
        src_rate = in.audio_rate > 0 ? in.audio_rate : tela::magi2::AudioVae::k_sample_rate;
        stereo_interleaved.resize(static_cast<std::size_t>(src_samples) * 2u);
        if (in.audio_channels == 1) {
          for (int i = 0; i < src_samples; ++i) {
            stereo_interleaved[static_cast<std::size_t>(i) * 2u] = in.audio[i];
            stereo_interleaved[static_cast<std::size_t>(i) * 2u + 1u] = in.audio[i];
          }
        } else {
          std::copy_n(in.audio, static_cast<std::size_t>(src_samples) * 2u, stereo_interleaved.data());
        }
      }
      const int target_samples = n_audio * tela::magi2::AudioVaeConfig{}.hop_length;
      std::vector<float> planar(static_cast<std::size_t>(target_samples) * 2u, 0.0f);
      passthrough_audio_pcm.assign(static_cast<std::size_t>(target_samples) * 2u, 0.0f);
      const int copy_samples = std::min(src_samples, target_samples);
      for (int i = 0; i < copy_samples; ++i) {
        const float l = stereo_interleaved[static_cast<std::size_t>(i) * 2u];
        const float r = stereo_interleaved[static_cast<std::size_t>(i) * 2u + 1u];
        planar[static_cast<std::size_t>(i)] = l;
        planar[static_cast<std::size_t>(target_samples) + static_cast<std::size_t>(i)] = r;
        passthrough_audio_pcm[static_cast<std::size_t>(i) * 2u] = l;
        passthrough_audio_pcm[static_cast<std::size_t>(i) * 2u + 1u] = r;
      }
      passthrough_audio_rate = src_rate;

      auto enc_avae = tela::magi2::AudioVae::load(extras_.audio_vae, extras_.audio_latent_stats, stream);
      struct AudioEncCleanup {
        tela::magi2::AudioVae* vae = nullptr;
        Arena* arena = nullptr;
        cudaStream_t stream = nullptr;
        ~AudioEncCleanup() noexcept {
          if (stream != nullptr) gpu::drain_teardown(stream);
          if (vae != nullptr) {
            try { vae->free_vram(stream); } catch (...) {}
          }
          if (arena != nullptr) arena->release();
        }
      } aud_cleanup{enc_avae.get(), &codec_arena_, stream};
      PinnedUploader stage("magi2_audio_enc_stage");
      const std::size_t pcm_bytes = planar.size() * sizeof(float);
      const std::size_t lat_bytes = aud_elems * sizeof(float);
      const std::size_t ws_bytes = enc_avae->encode_scratch_bytes(n_audio);
      const std::size_t o_lat = checked::round_up(pcm_bytes, 256u);
      const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
      prepare_arena(codec_arena_, checked::add(o_ws, checked::round_up(ws_bytes, 256u)));
      auto* d_pcm = reinterpret_cast<float*>(codec_arena_.at(0));
      auto* d_lat = reinterpret_cast<float*>(codec_arena_.at(o_lat));
      void* d_ws = codec_arena_.at(o_ws);
      stage.upload(d_pcm, planar.data(), pcm_bytes, stream);
      nn::Ctx actx = nn::Ctx::over(d_ws, ws_bytes, stream);
      enc_avae->encode(actx, d_pcm, n_audio, d_lat, stream);
      clean_aud_h.resize(aud_elems);
      stage.download(clean_aud_h.data(), d_lat, lat_bytes, stream);
      mask_aud_h.assign(aud_elems, 0.0f);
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

    ModalityPerm mperm_uncond{};
    std::vector<RopeCoord> coords_uncond_h;
    if (need_uncond) {
      mperm_uncond = build_modality_perm(n_video, n_audio, l_text_uncond, 0, 0);
      coords_uncond_h = build_multimodal_coords({lat_t, lat_h, lat_w}, req.fps, n_audio, l_text_uncond, {});
    }

    const std::size_t vid_all_elems =
        static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video + n_ref_video);
    const std::vector<float> init_vid_h = sample_standard_normal(vid_elems, stream_seed(req.seed, "base_video"));
    const std::vector<float> init_aud_h =
        (aud_elems > 0u) ? sample_standard_normal(aud_elems, stream_seed(req.seed, "base_audio")) : std::vector<float>{};

    const int max_total_rows = need_uncond ? std::max(total_rows, mperm_uncond.total_rows) : total_rows;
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
    const std::size_t o_aud_lat = take(aud_elems * sizeof(float));
    const std::size_t o_text = take(text_feats_h.size() * sizeof(__nv_bfloat16));
    const std::size_t o_coords = take(coords_h.size() * sizeof(RopeCoord));
    const std::size_t o_raw_t = take(static_cast<std::size_t>(max_total_rows) * sizeof(float));
    const std::size_t o_perm = take(mperm.perm.size() * sizeof(std::int32_t));
    const std::size_t o_inv_perm = take(mperm.inv_perm.size() * sizeof(std::int32_t));
    const std::size_t o_uncond_text = need_uncond ? take(uncond_text_feats_h.size() * sizeof(__nv_bfloat16)) : 0u;
    const std::size_t o_uncond_coords = need_uncond ? take(coords_uncond_h.size() * sizeof(RopeCoord)) : 0u;
    const std::size_t o_uncond_perm = need_uncond ? take(mperm_uncond.perm.size() * sizeof(std::int32_t)) : 0u;
    const std::size_t o_uncond_inv_perm = need_uncond ? take(mperm_uncond.inv_perm.size() * sizeof(std::int32_t)) : 0u;
    const std::size_t o_clean_vid = !clean_vid_h.empty() ? take(vid_elems * sizeof(float)) : 0u;
    const std::size_t o_mask_vid = !mask_vid_h.empty() ? take(vid_elems * sizeof(float)) : 0u;
    const std::size_t o_init_clean_vid = !init_clean_vid_h.empty() ? take(vid_elems * sizeof(float)) : 0u;
    const std::size_t o_clean_aud = !clean_aud_h.empty() ? take(aud_elems * sizeof(float)) : 0u;
    const std::size_t o_mask_aud = !mask_aud_h.empty() ? take(aud_elems * sizeof(float)) : 0u;
    prepare_arena(step_arena_, checked::round_up(off, 256u));

    auto* d_vid_lat = reinterpret_cast<float*>(step_arena_.at(o_vid_lat));
    auto* d_vid_rows = reinterpret_cast<float*>(step_arena_.at(o_vid_rows));
    auto* d_v_vid_rows = reinterpret_cast<float*>(step_arena_.at(o_v_vid_rows));
    auto* d_aud_lat = aud_elems > 0u ? reinterpret_cast<float*>(step_arena_.at(o_aud_lat)) : nullptr;
    auto* d_text = reinterpret_cast<__nv_bfloat16*>(step_arena_.at(o_text));
    auto* d_coords = reinterpret_cast<float*>(step_arena_.at(o_coords));
    auto* d_raw_t = reinterpret_cast<float*>(step_arena_.at(o_raw_t));
    auto* d_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(o_perm));
    auto* d_inv_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(o_inv_perm));
    auto* d_uncond_text =
        (need_uncond && !uncond_text_feats_h.empty()) ? reinterpret_cast<__nv_bfloat16*>(step_arena_.at(o_uncond_text)) : nullptr;
    auto* d_uncond_coords = need_uncond ? reinterpret_cast<float*>(step_arena_.at(o_uncond_coords)) : nullptr;
    auto* d_uncond_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena_.at(o_uncond_perm)) : nullptr;
    auto* d_uncond_inv_perm = need_uncond ? reinterpret_cast<std::int32_t*>(step_arena_.at(o_uncond_inv_perm)) : nullptr;
    auto* d_clean_vid = !clean_vid_h.empty() ? reinterpret_cast<float*>(step_arena_.at(o_clean_vid)) : nullptr;
    auto* d_mask_vid = !mask_vid_h.empty() ? reinterpret_cast<float*>(step_arena_.at(o_mask_vid)) : nullptr;
    auto* d_init_clean_vid =
        !init_clean_vid_h.empty() ? reinterpret_cast<float*>(step_arena_.at(o_init_clean_vid)) : nullptr;
    auto* d_clean_aud = !clean_aud_h.empty() ? reinterpret_cast<float*>(step_arena_.at(o_clean_aud)) : nullptr;
    auto* d_mask_aud = !mask_aud_h.empty() ? reinterpret_cast<float*>(step_arena_.at(o_mask_aud)) : nullptr;

    PinnedUploader stage("magi2_step_stage");
    stage.upload(d_vid_lat, init_vid_h.data(), vid_elems * sizeof(float), stream);
    if (aud_elems > 0u) stage.upload(d_aud_lat, init_aud_h.data(), aud_elems * sizeof(float), stream);
    if (!ref_vid_rows_h.empty()) {
      stage.upload(d_vid_rows + vid_elems, ref_vid_rows_h.data(), ref_vid_rows_h.size() * sizeof(float), stream);
    }
    if (!text_feats_h.empty()) {
      stage.upload(d_text, text_feats_h.data(), text_feats_h.size() * sizeof(__nv_bfloat16), stream);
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
    if (need_uncond && mperm_uncond.total_rows > total_rows) {
      dit_.prepare_workspace(mperm_uncond.total_rows, mperm_uncond.total_rows, mperm_uncond.sizes, want_spark);
    }

    const Schedule sched = build_schedule(req.steps, extras_.knots, req.shift, req.audio_shift, extras_.denoise);
    const int eff_steps = static_cast<int>(sched.video_ts.size()) - 1;
    std::vector<float> raw_t_h(static_cast<std::size_t>(max_total_rows), 0.0f);
    std::vector<double> step_ms;
    step_ms.reserve(static_cast<std::size_t>(eff_steps));

    auto eval_velocity = [&](const VelocityEval& ev) {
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
      ForwardInput fwd{};
      fwd.video_rows_f32 = d_vid_rows;
      fwd.audio_rows_f32 = ev.x_aud;
      fwd.text_rows_bf16 = is_uncond ? d_uncond_text : d_text;
      fwd.coords_f32 = is_uncond ? d_uncond_coords : d_coords;
      fwd.raw_t_f32 = d_raw_t;
      fwd.perm = is_uncond ? d_uncond_perm : d_perm;
      fwd.inv_perm = is_uncond ? d_uncond_inv_perm : d_inv_perm;
      fwd.video_out_f32 = d_v_vid_rows;
      fwd.audio_out_f32 = ev.v_aud_out;
      fwd.total_rows = cur_total_rows;
      fwd.valid_rows = cur_total_rows;
      fwd.main_video_rows = n_video;
      fwd.sizes = cur_sizes;
      fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
      fwd.sigma = ev.sigma_v;
      fwd.spark_enabled = extras_.spark;
      fwd.spark_topk = extras_.spark_topk;
      fwd.skip_layer_mask = ev.skip_layer_mask;
      dit_.forward(fwd, stream);
      tela::magi2::ops::unpatchify_video(d_v_vid_rows, ev.v_vid_out, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                         cfg_.video_in_channels, stream);
    };

    auto on_step = [&](int step, int total_steps, double) {
      gpu::sync_setup(stream);
      step_ms.push_back(elapsed_ms(t_sample0) -
                        std::accumulate(step_ms.begin(), step_ms.end(), 0.0));
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, step + 1, total_steps, cfg_.num_layers, cfg_.num_layers, req.width,
                    req.height, lat_t);
    };

    SamplingRequest sreq{};
    sreq.d_vid = d_vid_lat;
    sreq.d_aud = d_aud_lat;
    sreq.d_clean_vid = d_clean_vid;
    sreq.d_mask_vid = d_mask_vid;
    sreq.d_clean_aud = d_clean_aud;
    sreq.d_mask_aud = d_mask_aud;
    sreq.d_init_vid = d_init_clean_vid;
    sreq.vid_channels = cfg_.video_in_channels;
    sreq.vid_spatial = static_cast<std::size_t>(n_video);
    sreq.aud_channels = cfg_.audio_in_channels;
    sreq.aud_spatial = static_cast<std::size_t>(n_audio);
    sreq.video_all_locked = has_dub;
    sreq.audio_all_locked = has_forced_audio;
    sreq.mix_initial_latent = (extras_.denoise < 1.0f && d_init_clean_vid != nullptr);
    sreq.sched = sched;
    sreq.sampler = extras_.sampler;
    sreq.cfg_scale = eff_cfg_scale;
    sreq.guidance = extras_.guidance;
    sreq.video_shift = req.shift;
    sreq.audio_shift = req.audio_shift;
    sreq.cancel_flag = cancel_flag_;

    run_sampling_loop(sreq, sampler_arena_, eval_velocity, on_step, stream);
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
    stage.download(res.latent.data(), d_vid_lat, vid_elems * sizeof(float), stream);
    if (aud_elems > 0u) {
      res.audio_latent.resize(aud_elems);
      res.audio_latent_shape = {1, n_audio, cfg_.audio_in_channels, 0};
      res.audio_latent_ndim = 3;
      stage.download(res.audio_latent.data(), d_aud_lat, aud_elems * sizeof(float), stream);
    }

    const auto t_dec0 = Clock::now();
    if (is_decode_) {
      emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 0, 1);
      const bool need_video_dec = !has_dub && !extras_.turbo_vae.empty();
      const bool need_audio_dec =
          !audio_disabled && !has_forced_audio && n_audio > 0 && !extras_.audio_vae.empty() &&
          !extras_.audio_latent_stats.empty();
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

      if (has_forced_audio && !passthrough_audio_pcm.empty()) {
        res.audio_rate = passthrough_audio_rate;
        res.audio = std::move(passthrough_audio_pcm);
      } else if (need_audio_dec) {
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
    sampler_arena_.release();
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
    sampler_arena_.release();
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
  Arena sampler_arena_;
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
  f.decode_latents = &decode::latents;
  return f;
}

}  // namespace tela::models::magi2

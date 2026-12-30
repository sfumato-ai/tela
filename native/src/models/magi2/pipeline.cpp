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
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "lora/lora.h"
#include "models/common/checkpoint.h"
#include "models/common/fit.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/cond_media.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
#include "models/magi2/dit.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/quant_policy.h"
#include "models/magi2/quantize.h"
#include "models/magi2/ref_media.h"
#include "models/magi2/sampling.h"
#include "models/magi2/schedule.h"
#include "models/magi2/turbo_vaed.h"
#include "models/magi2/windowed.h"
#include "models/qwen35/qwen35.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

constexpr std::array<engine::OptionDef, 31> k_family_options = {{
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
    {"window-frames", engine::OptionKind::number, engine::HttpMode::allow},
    {"window-overlap", engine::OptionKind::number, engine::HttpMode::allow},
    {"window-rope", engine::OptionKind::text, engine::HttpMode::allow},
    {"window-blend", engine::OptionKind::text, engine::HttpMode::allow},
    {"prefix-noise-aug", engine::OptionKind::number, engine::HttpMode::allow},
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
    const bool has_dub = !extras_.dub_video.empty();
    const bool has_forced_audio = (extras_.audio_mode == AudioInputMode::forced);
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

    const bool has_last_frame = !extras_.last_frame.empty();
    const bool has_canvas = !extras_.canvas.empty();
    const ExtractedRefs refs = extract_and_validate_refs(in, extras_, extra_ref_pics, has_forced_audio,
                                                         has_last_frame, has_dub, has_canvas);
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
    if (is_decode_) {
      if (!extras_.turbo_vae.empty()) engine::check_file(extras_.turbo_vae, "turbo-vae");
      if (!extras_.audio_vae.empty()) engine::check_file(extras_.audio_vae, "audio-vae");
      if (!extras_.audio_latent_stats.empty()) {
        engine::check_file(extras_.audio_latent_stats, "audio-latent-stats");
      }
    }

    const auto t_enc0 = Clock::now();
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, 1);

    const std::size_t vid_elems = static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video);
    const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    CondVideoResult cond_vid{};
    if (has_i2v || has_last_frame || refs.has_visual() || has_dub || has_canvas) {
      CondVideoRequest cvr{};
      cvr.extras = &extras_;
      cvr.cfg = &cfg_;
      cvr.width = req.width;
      cvr.height = req.height;
      cvr.fps = req.fps;
      cvr.lat_t = lat_t;
      cvr.lat_h = lat_h;
      cvr.lat_w = lat_w;
      cvr.i2v_rgb = refs.i2v_rgb;
      cvr.i2v_w = refs.i2v_w;
      cvr.i2v_h = refs.i2v_h;
      cvr.last_frame_pic = has_last_frame ? &last_frame_pic : nullptr;
      cvr.ref_pics = refs.pics;
      cvr.ref_vids = refs.vids;
      cvr.pinned_lat_frames = pinned_lat_frames;
      cvr.has_dub = has_dub;
      cvr.has_canvas = has_canvas;
      cond_vid = encode_conditioning_video(cvr, codec_arena_, stream);
    }
    const std::vector<float>& clean_vid_h = cond_vid.clean_vid;
    const std::vector<float>& mask_vid_h = cond_vid.mask_vid;
    const std::vector<float>& init_clean_vid_h = cond_vid.init_clean_vid;
    const std::vector<float>& ref_vid_rows_h = cond_vid.ref_vid_rows;
    RefCoordSpecs ref_specs = std::move(cond_vid.ref_specs);

    std::vector<float> ref_aud_rows_h;
    if (refs.has_audio()) {
      encode_audio_refs(refs, cfg_, extras_.audio_vae, extras_.audio_latent_stats, codec_arena_, ref_aud_rows_h,
                        ref_specs, stream);
    }

    ForcedAudioResult forced_aud{};
    if (has_forced_audio && n_audio > 0) {
      forced_aud = encode_forced_audio(extras_, in, n_audio, cfg_.audio_in_channels, codec_arena_, stream);
    }
    const std::vector<float>& clean_aud_h = forced_aud.clean_aud;
    const std::vector<float>& mask_aud_h = forced_aud.mask_aud;
    std::vector<float>& passthrough_audio_pcm = forced_aud.passthrough_pcm;
    const int passthrough_audio_rate = forced_aud.passthrough_rate;

    const int n_ref_video =
        static_cast<int>(ref_vid_rows_h.size() / static_cast<std::size_t>(cfg_.video_in_channels));
    const int n_ref_audio =
        static_cast<int>(ref_aud_rows_h.size() / static_cast<std::size_t>(cfg_.audio_in_channels));
    const bool want_spark = extras_.spark && extras_.spark_topk > 0.0f && extras_.spark_topk < 1.0f;
    const Schedule sched = build_schedule(req.steps, extras_.knots, req.shift, req.audio_shift, extras_.denoise);
    const int eff_steps = static_cast<int>(sched.video_ts.size()) - 1;
    const window::Quantum win_q = window_quantum(static_cast<double>(req.fps));

    const auto probe_win_fit = [&](int cand_t) -> window::Fit {
      const int cand_nv = cand_t * lat_h * lat_w;
      const int cand_na = audio_disabled ? 0 : std::min(n_audio, win_q.audio_ticks(cand_t));
      constexpr int k_est_text_tokens = 256;
      const ModalityPerm mp = build_modality_perm(cand_nv, cand_na, k_est_text_tokens, n_ref_audio, n_ref_video);
      const std::size_t dit_ws = dit_.scratch_bytes(mp.total_rows, mp.total_rows, mp.sizes, want_spark);
      const std::size_t cand_ve =
          checked::mul(static_cast<std::size_t>(cfg_.video_in_channels), static_cast<std::size_t>(cand_nv));
      const std::size_t cand_ae =
          checked::mul(static_cast<std::size_t>(cand_na), static_cast<std::size_t>(cfg_.audio_in_channels));
      const std::size_t step_est =
          checked::mul(checked::add(cand_ve, cand_ae), std::size_t(6) * sizeof(float)) +
          checked::mul(static_cast<std::size_t>(mp.total_rows), sizeof(RopeCoord) + 3u * sizeof(float));
      const std::size_t peak = checked::add(checked::add(dit_.weights().summary().vram_bytes, dit_.ring_bytes()),
                                            checked::add(dit_ws, step_est));
      if (vram_budget_.has_value()) {
        return window::Fit{peak <= *vram_budget_, peak};
      }
      const auto vinfo = cuda::try_device_vram_info(device_);
      if (!vinfo.has_value()) return window::Fit{true, peak};
      const std::size_t growth = dit_.workspace_growth_bytes(mp.total_rows, mp.total_rows, mp.sizes, want_spark);
      const std::size_t avail = checked::add(vinfo->free_bytes, dit_.weights().summary().vram_bytes);
      constexpr std::size_t k_headroom = std::size_t(512) << 20;
      const std::size_t need = checked::add(checked::add(growth, step_est), k_headroom);
      return window::Fit{need <= avail, peak};
    };

    const window::Plan win_plan =
        window::plan(win_q, lat_t, n_audio, 0, extras_.window_frames, extras_.window_overlap, probe_win_fit,
                     probe_win_fit);
    const window::Schedule win_sched = window::resolve_schedule(extras_.window_blend, win_q, eff_steps, !refs.vids.empty());
    validate_window_compat(extras_, eff_cfg_scale, win_plan, win_sched, eff_steps);

    if (win_plan.is_windowed()) {
      if (win_plan.auto_windowed) {
        log("window", std::format("auto-windowed total_t={} -> win_t={} windows={} est_single_mb={:.1f}", lat_t,
                                  win_plan.window_t, win_plan.windows.size(),
                                  static_cast<double>(win_plan.est_single_pass_bytes) / (1024.0 * 1024.0)));
      }
      if (win_sched.seq_steps < eff_steps || win_plan.dropped_step_cache) {
        log("perf", "magi2: step-cache disabled on blended multi-window phase");
      }

      const std::string raw_prompt = in.prompt ? std::string(in.prompt) : std::string{};
      const window::PromptBeats beats =
          split_json_timeline(raw_prompt, win_plan, win_q, static_cast<double>(req.fps), extras_.is_window_rope_global);

      std::vector<std::size_t> pic_offsets(refs.pics.size(), 0u);
      std::vector<std::size_t> pic_sizes(refs.pics.size(), 0u);
      std::size_t cur_v_off = 0u;
      for (std::size_t i = 0; i < refs.pics.size(); ++i) {
        pic_offsets[i] = cur_v_off;
        const std::size_t sz = checked::mul(
            checked::mul(static_cast<std::size_t>(ref_specs.image_hw[i][0]),
                         static_cast<std::size_t>(ref_specs.image_hw[i][1])),
            static_cast<std::size_t>(cfg_.video_in_channels));
        pic_sizes[i] = sz;
        cur_v_off += sz;
      }
      std::vector<std::size_t> vid_offsets(refs.vids.size(), 0u);
      std::vector<std::size_t> vid_sizes(refs.vids.size(), 0u);
      for (std::size_t i = 0; i < refs.vids.size(); ++i) {
        vid_offsets[i] = cur_v_off;
        const std::size_t sz = checked::mul(
            checked::mul(static_cast<std::size_t>(ref_specs.video_thw[i][0]),
                         checked::mul(static_cast<std::size_t>(ref_specs.video_thw[i][1]),
                                      static_cast<std::size_t>(ref_specs.video_thw[i][2]))),
            static_cast<std::size_t>(cfg_.video_in_channels));
        vid_sizes[i] = sz;
        cur_v_off += sz;
      }
      std::vector<std::size_t> aud_offsets(ref_specs.audio_lengths.size(), 0u);
      std::vector<std::size_t> aud_sizes(ref_specs.audio_lengths.size(), 0u);
      std::size_t cur_a_off = 0u;
      for (std::size_t i = 0; i < ref_specs.audio_lengths.size(); ++i) {
        aud_offsets[i] = cur_a_off;
        const std::size_t sz = checked::mul(static_cast<std::size_t>(ref_specs.audio_lengths[i]),
                                            static_cast<std::size_t>(cfg_.audio_in_channels));
        aud_sizes[i] = sz;
        cur_a_off += sz;
      }

      std::vector<WindowInputs> win_inputs(win_plan.windows.size());
      for (std::size_t wi = 0; wi < win_plan.windows.size(); ++wi) {
        const int wi_i = static_cast<int>(wi);
        ExtractedRefs wrefs{};
        wrefs.standalone_audio_count = refs.standalone_audio_count;
        std::vector<int> vid_remap(refs.vids.size(), -1);
        WindowInputs& dst = win_inputs[wi];

        for (std::size_t i = 0; i < refs.pics.size(); ++i) {
          if (!window::scope_includes(refs.pics[i].window_mask, wi_i)) continue;
          wrefs.pics.push_back(refs.pics[i]);
          dst.ref_specs.image_hw.push_back(ref_specs.image_hw[i]);
          dst.ref_vid_rows.insert(dst.ref_vid_rows.end(),
                                  ref_vid_rows_h.begin() + static_cast<std::ptrdiff_t>(pic_offsets[i]),
                                  ref_vid_rows_h.begin() + static_cast<std::ptrdiff_t>(pic_offsets[i] + pic_sizes[i]));
        }
        for (std::size_t i = 0; i < refs.vids.size(); ++i) {
          if (!window::scope_includes(refs.vids[i].window_mask, wi_i)) continue;
          vid_remap[i] = static_cast<int>(wrefs.vids.size());
          wrefs.vids.push_back(refs.vids[i]);
          dst.ref_specs.video_thw.push_back(ref_specs.video_thw[i]);
          dst.ref_vid_rows.insert(dst.ref_vid_rows.end(),
                                  ref_vid_rows_h.begin() + static_cast<std::ptrdiff_t>(vid_offsets[i]),
                                  ref_vid_rows_h.begin() + static_cast<std::ptrdiff_t>(vid_offsets[i] + vid_sizes[i]));
        }
        for (std::size_t i = 0; i < ref_specs.audio_lengths.size(); ++i) {
          const int parent = ref_specs.audio_parents[i];
          if (parent >= 0 && vid_remap[static_cast<std::size_t>(parent)] < 0) continue;
          dst.ref_specs.audio_lengths.push_back(ref_specs.audio_lengths[i]);
          dst.ref_specs.audio_parents.push_back(parent >= 0 ? vid_remap[static_cast<std::size_t>(parent)] : -1);
          dst.ref_aud_rows.insert(dst.ref_aud_rows.end(),
                                  ref_aud_rows_h.begin() + static_cast<std::ptrdiff_t>(aud_offsets[i]),
                                  ref_aud_rows_h.begin() + static_cast<std::ptrdiff_t>(aud_offsets[i] + aud_sizes[i]));
        }

        const std::string& wprompt = (beats.split_active && wi < beats.texts.size()) ? beats.texts[wi] : raw_prompt;
        encode_text_features(wrefs, wprompt.c_str(), need_uncond, eff_prompt_neg, dst.text_feats, dst.l_text,
                             dst.uncond_text_feats, dst.l_text_uncond, stream);
      }

      const double encode_ms = elapsed_ms(t_enc0);
      emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 1, 1);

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
      wreq.spark = extras_.spark;
      wreq.spark_topk = extras_.spark_topk;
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
      wreq.cancel_flag = cancel_flag_;

      auto on_wstep = [&](int step, int total_steps, double) {
        emit_progress(fn, ctx, TELA_STAGE_STEP_X0, step + 1, total_steps, cfg_.num_layers, cfg_.num_layers, req.width,
                      req.height, lat_t);
      };
      WindowedSamplingResult wres = run_windowed_sampling(wreq, step_arena_, sampler_arena_, on_wstep, stream);
      const double sample_ms = elapsed_ms(t_sample0);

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
        emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 0, 1);
        const std::size_t vb = res.latent.size() * sizeof(float);
        const std::size_t ab = res.audio_latent.size() * sizeof(float);
        const std::size_t o_a = checked::round_up(vb, 256u);
        prepare_arena(step_arena_, checked::add(o_a, checked::round_up(ab, 256u)));
        auto* d_v = reinterpret_cast<float*>(step_arena_.at(0));
        auto* d_a = ab > 0u ? reinterpret_cast<float*>(step_arena_.at(o_a)) : nullptr;
        PinnedUploader dec_stage("magi2_window_dec_stage");
        dec_stage.upload(d_v, res.latent.data(), vb, stream);
        if (ab > 0u) dec_stage.upload(d_a, res.audio_latent.data(), ab, stream);
        decode_outputs(req, len, n_audio, has_dub, audio_disabled, has_forced_audio, passthrough_audio_pcm,
                       passthrough_audio_rate, dec_stage, d_v, d_a, res, stream);
        emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, 1, 1);
      }
      res.encode_ms = encode_ms;
      res.sample_ms = sample_ms;
      res.decode_ms = elapsed_ms(t_dec0);
      res.restore_ms = restore_ms;
      res.step_ms = std::move(wres.step_ms);
      return res;
    }

    if (win_plan.dropped_step_cache) {
      log("perf", "magi2: step-cache disabled to fit single-pass VRAM budget");
    }

    std::vector<__nv_bfloat16> text_feats_h;
    std::vector<__nv_bfloat16> uncond_text_feats_h;
    int l_text = 0;
    int l_text_uncond = 0;
    encode_text_features(refs, in.prompt, need_uncond, eff_prompt_neg, text_feats_h, l_text, uncond_text_feats_h,
                         l_text_uncond, stream);

    const double encode_ms = elapsed_ms(t_enc0);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 1, 1);

    const auto t_sample0 = Clock::now();
    const ModalityPerm mperm = build_modality_perm(n_video, n_audio, l_text, n_ref_audio, n_ref_video);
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
    const std::size_t aud_all_elems =
        static_cast<std::size_t>(n_audio + n_ref_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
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
    const std::size_t o_aud_rows = (n_ref_audio > 0) ? take(aud_all_elems * sizeof(float)) : 0u;
    const std::size_t o_v_aud_rows = (n_ref_audio > 0) ? take(aud_all_elems * sizeof(float)) : 0u;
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
    auto* d_aud_rows = (n_ref_audio > 0) ? reinterpret_cast<float*>(step_arena_.at(o_aud_rows)) : nullptr;
    auto* d_v_aud_rows = (n_ref_audio > 0) ? reinterpret_cast<float*>(step_arena_.at(o_v_aud_rows)) : nullptr;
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
    if (!ref_aud_rows_h.empty()) {
      stage.upload(d_aud_rows + aud_elems, ref_aud_rows_h.data(), ref_aud_rows_h.size() * sizeof(float), stream);
    }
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

    const std::array<int, 3> max_ws_sizes =
        (need_uncond && mperm_uncond.total_rows > total_rows) ? mperm_uncond.sizes : sizes;
    constexpr std::size_t k_work_headroom = std::size_t(512) << 20;
    for (int attempt = 0; attempt < 2; ++attempt) {
      std::size_t delta_need = dit_.workspace_growth_bytes(total_rows, total_rows, sizes, want_spark);
      if (need_uncond) {
        delta_need = std::max(delta_need, dit_.workspace_growth_bytes(mperm_uncond.total_rows, mperm_uncond.total_rows,
                                                                      mperm_uncond.sizes, want_spark));
      }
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

    dit_.prepare_workspace(max_total_rows, max_total_rows, max_ws_sizes, want_spark);
    if (need_uncond && mperm_uncond.total_rows != max_total_rows) {
      dit_.prepare_workspace(mperm_uncond.total_rows, mperm_uncond.total_rows, mperm_uncond.sizes, want_spark);
    }
    if (total_rows != max_total_rows) {
      dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark);
    }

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
      fwd.sizes = cur_sizes;
      fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
      fwd.sigma = ev.sigma_v;
      fwd.spark_enabled = extras_.spark;
      fwd.spark_topk = extras_.spark_topk;
      fwd.skip_layer_mask = ev.skip_layer_mask;
      dit_.forward(fwd, stream);
      tela::magi2::ops::unpatchify_video(d_v_vid_rows, ev.v_vid_out, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                         cfg_.video_in_channels, stream);
      if (use_ref_aud && aud_elems > 0u) {
        CUDA_CHECK(
            cudaMemcpyAsync(ev.v_aud_out, d_v_aud_rows, aud_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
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
      decode_outputs(req, len, n_audio, has_dub, audio_disabled, has_forced_audio, passthrough_audio_pcm,
                     passthrough_audio_rate, stage, d_vid_lat, d_aud_lat, res, stream);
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
  void encode_text_features(const ExtractedRefs& refs, const char* prompt, bool need_uncond,
                            const std::string& prompt_neg, std::vector<__nv_bfloat16>& text_feats_h, int& l_text,
                            std::vector<__nv_bfloat16>& uncond_text_feats_h, int& l_text_uncond, cudaStream_t stream) {
    if (!text_enc_) {
      qwen35::OpenOptions qopts{};
      qopts.device = device_;
      if (vram_budget_.has_value()) qopts.vram_budget_bytes = *vram_budget_;
      text_enc_ = qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
    }
    TextEvictGuard evict_guard{text_enc_.get()};
    TELA_CHECK(text_enc_->tokenizer() != nullptr, "magi2: Qwen3.5 encoder has no tokenizer");
    const int tap_layer = std::min(k_qwen35_feature_layer, text_enc_->default_feature_layer());
    const std::array<int, 1> taps = {tap_layer};

    auto run_one = [&](const std::string& raw_prompt, bool attach_refs, std::vector<__nv_bfloat16>& out_feats,
                       int& out_tokens) {
      const std::string formatted = format_text(raw_prompt);
      qwen35::EncodeRequest er{};
      er.tap_layers = taps;
      er.apply_final_norm = false;

      TokenizedPrompt tok{};
      std::vector<qwen35::ImageRef> qimgs;
      std::vector<PreparedQwenVideo> qwen_vids;
      if (attach_refs && refs.has_visual()) {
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
      } else if (attach_refs && refs.standalone_audio_count > 0) {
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
      out_tokens = enc_res.tokens - static_cast<int>(start);
      out_feats.assign(enc_res.taps[0].begin() + static_cast<std::ptrdiff_t>(start * std::size_t(enc_res.hidden)),
                       enc_res.taps[0].end());
    };

    const std::string raw_prompt = prompt ? std::string(prompt) : std::string{};
    run_one(raw_prompt, true, text_feats_h, l_text);
    if (need_uncond) {
      run_one(prompt_neg, false, uncond_text_feats_h, l_text_uncond);
    }
  }

  void decode_outputs(const RequestOptions& req, const LatentLengths& len, int n_audio, bool has_dub,
                      bool audio_disabled, bool has_forced_audio, std::vector<float>& passthrough_audio_pcm,
                      int passthrough_audio_rate, PinnedUploader& stage, const float* d_vid_lat, const float* d_aud_lat,
                      engine::RenderResult& res, cudaStream_t stream) {
    const int lat_t = len.video_t;
    const int lat_h = req.height / k_vae_spatial_stride;
    const int lat_w = req.width / k_vae_spatial_stride;
    const bool need_video_dec = !has_dub && !extras_.turbo_vae.empty();
    const bool need_audio_dec = !audio_disabled && !has_forced_audio && n_audio > 0 && !extras_.audio_vae.empty() &&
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
  }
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

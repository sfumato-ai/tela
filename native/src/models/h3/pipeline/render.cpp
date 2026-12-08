#include "models/h3/pipeline.h"
#include "models/h3/pipeline/internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/banner.h"
#include "models/h3/dit_graph.h"
#include "models/h3/hessian_h3.h"
#include "models/h3/request.h"
#include "models/h3/video_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::models::h3 {
namespace {

namespace fs = std::filesystem;

std::string meta_quant_name(const gpu::Precision& p) {
  return p.weights == linear::Format::int8 ? "int8" : parse::ascii_lower(model::quant_label(p));
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies)
    for (const Copy& c : copies) total += c.bytes;
  return total;
}

void check_audio_fields(const float* audio, int samples, int rate, int channels) {
  if (audio && (samples <= 0 || rate <= 0 || channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
}

void check_inputs(const h3_inputs& in) {
  if (in.request) return;
  const std::vector<h3_video> guides = engine::input_guides(in);
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const h3_video& g = guides[i];
    if (!g.rgb || g.frames <= 0 || g.width <= 0 || g.height <= 0)
      throw std::runtime_error(guides.size() == 1 ? "inputs: the guide is missing or empty"
                                                  : "inputs: guide " + std::to_string(i + 1) + " is missing or empty");
    check_audio_fields(g.audio, g.audio_samples, g.audio_rate, g.audio_channels);
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<h3_picture> sheets = engine::input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  const std::vector<h3_audio_ref> audios = engine::input_audios(in);
  for (std::size_t i = 0; i < audios.size(); ++i) {
    const h3_audio_ref& a = audios[i];
    if (!a.pcm || a.samples <= 0 || a.rate <= 0 || a.channels <= 0)
      throw std::runtime_error(audios.size() == 1
                                   ? "inputs: the audio has no samples, rate or channels"
                                   : "inputs: audio ref " + std::to_string(i + 1) + " has no samples, rate or channels");
  }
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

bool has_any_key(const Safetensors& st, std::initializer_list<std::string_view> keys) {
  return std::any_of(keys.begin(), keys.end(), [&](std::string_view k) { return st.has(k); });
}

void attach_dit_progress(model::Model& model, RenderState& s, model::Progress& dit_progress, int packed_rows, int steps) {
  if (!s.relay.fn && !s.relay.cancel) return;
  auto& b = s.relay.base;
  b.steps = steps, b.frames = vae::Decoder::output_frames(s.request.video_t);
  b.width = s.request.video_w * 16, b.height = s.request.video_h * 16;
  b.video_t = s.request.video_t, b.video_h = s.request.video_h, b.video_w = s.request.video_w;
  b.packed_rows = packed_rows, b.resident_blocks = model.resident_blocks, b.stream_bytes = streamed_bytes(model);
  s.relay.emit(H3_STAGE_SAMPLE_START);
  dit_progress.ctx = &s.relay;
  dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t st) {
    auto* r = static_cast<ProgressRelay*>(ctx);
    if (r->cancel && r->cancel->load(std::memory_order_acquire))
      throw std::runtime_error("render cancelled");
    if (!r->fn) return;
    h3_progress_event ev = r->base;
    ev.stage = H3_STAGE_BLOCK, ev.step = step, ev.steps = steps_, ev.block = block, ev.blocks = blocks, ev.cuda_stream = st;
    r->fn(r->ctx, &ev);
  };
  dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                               int vt, int vh, int vw, double step_ms, cudaStream_t st) {
    auto* r = static_cast<ProgressRelay*>(ctx);
    if (r->cancel && r->cancel->load(std::memory_order_acquire))
      throw std::runtime_error("render cancelled");
    if (!r->fn) return;
    r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
    h3_progress_event ev = r->base;
    ev.stage = H3_STAGE_STEP_X0, ev.step = step, ev.steps = steps_, ev.video_t = vt, ev.video_h = vh, ev.video_w = vw;
    ev.stage_ms = step_ms, ev.denoised = denoised, ev.is_device = is_device ? 1 : 0, ev.cuda_stream = st;
    r->fn(r->ctx, &ev);
  };
  model.progress = &dit_progress;
}

void emit_summary(const model::Model& model, const h3_inputs& in, RenderState& s, const engine::Decoded& decoded,
                  const engine::RenderResult& out, double dit_ms, double total_ms) {
  if (!in.request && !s.relay.fn) {
    log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} keyframe_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                              "restore_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f}",
                              s.prompt_ms, s.sheet_ms, s.keyframe_ms, s.guide_ms, s.sound_ms, out.pack_ms,
                              out.restore_ms, out.sample_ms, out.decode_ms));
  }
  if (s.relay.fn) {
    s.relay.base.dit_ms = dit_ms;
    s.relay.emit(H3_STAGE_DONE, total_ms);
  }
  const int frames = vae::Decoder::output_frames(s.request.video_t);
  engine::RenderLine line{.name = s.name,
                          .output_s = frames <= 1 ? 0.0 : frames / 24.0,
                          .megapixels = double(s.request.video_h) * 16 * s.request.video_w * 16 / (1024.0 * 1024.0),
                          .total_s = total_ms / 1000.0,
                          .dit_s = dit_ms / 1000.0,
                          .frames = frames};
  if (!in.request) line.encode_s = out.encode_ms / 1000.0, line.decode_s = out.decode_ms / 1000.0, line.vae = decoded.vae_label;
  write_text(engine::render_line(line));
  perf::state().emit(model::block_count - model.resident_blocks, model::block_count,
                     in.request ? 0.0 : out.encode_ms, dit_ms, in.request ? 0.0 : out.decode_ms, total_ms);
}

}

Pipeline::~Pipeline() {
  if (configured_) {
    if (cudaSetDevice(options_.device) != cudaSuccess) (void)cudaGetLastError();
  }
  release_resources(nullptr);
}

engine::ModelSpec Pipeline::spec() const {
  const bool has_audio = model_.weights.has_audio;
  return {"h3", model::block_count, 32, model::latent_channels, has_audio ? 24.f : 0.f, has_audio, has_audio};
}

engine::RenderMeta Pipeline::meta() const {
  engine::RenderMeta m;
  m.family = "h3";
  if (!options_.checkpoint.empty()) m.model = options_.checkpoint.stem().string();
  m.quant = meta_quant_name(model_.profile.precision);
  return m;
}

void Pipeline::check_cancelled() const {
  if (cancel_flag_ && cancel_flag_->load(std::memory_order_acquire))
    throw std::runtime_error("render cancelled");
}

void Pipeline::free_vram(cudaStream_t stream) {
  if (stream) gpu::sync_setup(stream);
  model_.graph_cache.reset();
  park_heaps(model_, stream);
  codecs_.reset();
  if (stream) gpu::sync_setup(stream);
}

void Pipeline::write_banner(double ready_s) const {
  const engine::PackSettings& pack = options_.pack;
  write_text(engine::banner({.model = options_.checkpoint.stem().string(),
                             .ready_s = ready_s,
                             .gpu = gpu_name_,
                             .profile = model_.profile,
                             .power_limit_w = {},
                             .loras = options_.loras,
                             .attention = options_.attention,
                             .dense_steps = pack.knots.empty() ? 0 : plan::warmup_steps(options_.attention, int(pack.knots.size()) - 1),
                             .weights_bytes = model_.heap.used(),
                             .arena_bytes = model_.arena.capacity(),
                             .peak_bytes = model_.heap.mapped() + model_.branch_heap.mapped() + model_.arena.capacity(),
                             .vram_bytes = model_.profile.facts.vram,
                             .is_colour = engine::has_colour(2),
                             .resident_blocks = model_.resident_blocks,
                             .total_blocks = model::block_count}));
}

model::Result Pipeline::run_dit(RenderState& s, const h3_inputs& in, cudaStream_t stream, engine::RenderResult& out) {
  auto mark = Clock::now();
  model::Progress dit_progress{};
  ScopeGuard detach_progress{[&] { model_.progress = nullptr; }};
  std::unique_ptr<model::hessian::Capture> hessian_cap;
  if (!options_.capture_hessians.empty()) {
    model::hessian::CaptureConfig hcfg{
        .out_dir = options_.capture_hessians,
        .layers = model::default_dit_layers(model::block_count),
        .group_names = model::hessian::av_group_names(),
        .max_dim = model::ffn,
        .scales_filename = "h3-act-scales.safetensors",
    };
    hessian_cap = std::make_unique<model::hessian::Capture>(hcfg);
    model_.hessian_capture = hessian_cap.get();
    log("hessian", std::format("capturing 200 DiT layers -> {} (vram={:.0f} MiB)", options_.capture_hessians.string(),
                               double(hessian_cap->vram_bytes()) / (1024.0 * 1024.0)));
  }
  ScopeGuard detach_hessian{[&] { model_.hessian_capture = nullptr; }};

  const plan::Settings win_attn = s.wplan.is_windowed() ? model::windowed_attention(s.eff_attn) : s.eff_attn;
  if (s.wplan.is_windowed() && !(win_attn == s.eff_attn))
    log("[tela:perf]", "event=windowed_cache_disable reason=windowed impact=reuse_ref_and_step_cache_off");
  const std::size_t stage_bytes =
      (s.wplan.is_windowed() || in.request || !s.request.dwd_adapter.empty())
          ? 0
          : ensure_codecs().decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w,
                                                 s.request.audio_t, s.eff_pack.audio_mode);
  if (!s.wplan.is_windowed()) {
    model::prepare(model_, s.request, s.eff_attn, stage_bytes, stream);
  } else {
    model::prepare(model_, model::make_window_request(s.wpacked.base_request, s.ctx_windows, s.window_schedule.seq_steps),
                   win_attn, 0, stream);
  }
  gpu::sync_setup(stream);
  out.restore_ms = since_ms(mark);
  const auto& base_sigmas = s.wplan.is_windowed() ? s.wpacked.base_request.sigmas : s.request.sigmas;
  const int base_steps = std::max(1, int(base_sigmas.size()) - 1);
  attach_dit_progress(model_, s, dit_progress, s.wplan.is_windowed() ? s.ctx_windows[0].layout.rows : s.request.layout.rows,
                      s.wplan.is_windowed() ? int(s.ctx_windows.size()) * base_steps : base_steps);
  mark = Clock::now();
  model::Result dit_res =
      s.wplan.is_windowed()
          ? model::render_windowed(model_, s.wpacked.base_request, s.ctx_windows, win_attn, stream,
                                   s.window_schedule.seq_steps)
          : model::render(model_, s.request, s.eff_attn, stream);
  out.sample_ms = since_ms(mark);
  if (hessian_cap) {
    gpu::sync_download(stream);
    hessian_cap->finalize();
    log("hessian", std::format("finalized Hessians in {}", options_.capture_hessians.string()));
  }
  s.dit_peak_bytes = model_.heap.mapped() + model_.branch_heap.mapped() + model_.arena.capacity();
  return dit_res;
}

engine::Decoded Pipeline::decode_outputs(RenderState& s, const model::Result& dit_res, cudaStream_t stream,
                                         engine::RenderResult& out) {
  engine::Codecs& codecs = ensure_codecs();
  ScopeGuard finish_decode{[&] { codecs.finish_decode(); }};
  const std::size_t decode_scratch =
      dit_res.dwd_frames.empty()
          ? codecs.decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w, s.request.audio_t,
                                        s.eff_pack.audio_mode)
          : ((s.eff_pack.audio_mode == engine::AudioMode::generate && s.request.audio_t > 0) ? (std::size_t(512) << 20)
                                                                                             : 0);
  if (decode_scratch > model_.arena.capacity()) {
    const std::size_t budget = effective_budget_bytes(model_, options_.device, options_.vram_budget_bytes);
    const std::size_t mapped = model_.heap.mapped() + model_.branch_heap.mapped();
    const bool needs_evict = mapped + decode_scratch + (std::size_t(256) << 20) > budget;
    if (options_.is_oneshot && needs_evict) {
      if (stream) gpu::sync_setup(stream);
      model_.graph_cache.reset();
      plan::release_caches(model_.plan);
      model_.arena.release();
      model_.branch_heap.release();
      model_.heap.release();
      is_ready_ = false;
    } else {
      ensure_vram(model_, options_.device, options_.vram_budget_bytes, stream, decode_scratch, std::size_t(256) << 20,
                  "decode_vram");
    }
  }
  release_dit_host_pins(model_, stream);
  if (s.relay.fn) {
    s.relay.base.dit_ms = dit_res.refiner_ms + std::accumulate(dit_res.step_ms.begin(), dit_res.step_ms.end(), 0.0);
    s.relay.emit(H3_STAGE_DECODE_START);
  }
  const auto mark = Clock::now();
  engine::Decoded decoded;
  {
    perf::Range nvtx_vae("vae_decode");
    decoded = codecs.decode(dit_res, s.request, s.eff, s.geometry, model_.arena, stream, s.eff_pack.audio_mode);
  }
  composite_canvas(s.canvas, options_.mask, decoded);
  out.decode_ms = since_ms(mark);
  if (s.relay.fn) {
    s.relay.base.decode_ms = out.decode_ms;
    if (!decoded.frames.empty() && decoded.frame_count > 0 && decoded.width > 0 && decoded.height > 0) {
      const int idx = decoded.frame_count / 2;
      const std::size_t fbytes = std::size_t(decoded.width) * std::size_t(decoded.height) * 3;
      if (std::size_t(idx + 1) * fbytes <= decoded.frames.size()) {
        s.relay.base.decoded_rgb = decoded.frames.data() + std::size_t(idx) * fbytes;
        s.relay.base.decoded_w = decoded.width, s.relay.base.decoded_h = decoded.height;
      }
    }
    s.relay.emit(H3_STAGE_DECODE_DONE, out.decode_ms);
  }
  return decoded;
}

engine::RenderResult Pipeline::render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) {
  if (!is_ready_)
    throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
  check_inputs(in);
  const auto start = Clock::now();
  engine::RenderResult out;
  check_cancelled();

  RenderState s;
  s.eff = in;
  s.relay.cancel = cancel_flag_;
  s.eff_pack = options_.pack;
  s.eff_attn = effective_attention(options_);
  if (s.eff.frames == 0 && !model_.weights.has_audio) s.eff.frames = 1;
  if (!model_.weights.has_audio && s.eff.frames > 1)
    throw std::runtime_error("inputs: image-only checkpoint only supports single-frame rendering (--frames 1)");
  if (s.eff.cfg_scale <= 0.f && options_.cfg_scale > 0.f) s.eff.cfg_scale = options_.cfg_scale;
  if (!s.eff.prompt_neg && !options_.prompt_neg.empty()) s.eff.prompt_neg = options_.prompt_neg.c_str();
  if (fn) {
    s.relay.fn = fn, s.relay.ctx = ctx;
    auto& b = s.relay.base;
    b.steps = options_.pack.knots.size() > 1 ? int(options_.pack.knots.size()) - 1 : 6;
    b.blocks = b.total_blocks = model::block_count, b.resident_blocks = model_.resident_blocks;
    b.is_spark = s.eff_attn.variant == plan::Variant::spark ? 1 : 0, b.spark_topk = s.eff_attn.topk;
    b.cc = model_.profile.facts.cc, b.gpu_name = gpu_name_.c_str(), b.quant = model::quant_label(model_.profile.precision);
    b.vram_budget = options_.vram_budget_bytes, b.encode_ms = b.dit_ms = b.decode_ms = -1.0, b.cuda_stream = stream;
  }

  {
    perf::Range nvtx_encode("encode");
    if (s.eff.request) {
      s.request = engine::request::read(s.eff.request);
      s.name = fs::path(s.eff.request).parent_path().filename().string();
    } else {
      resolve_inputs(options_, model_, s);
      engine::Codecs& codecs = ensure_codecs(stream);
      stop_text_prefault();
      run_conditioning_and_pack(options_, model_, codecs, cache_, stream, s, out);
    }
  }

  engine::Codecs::PrefetchGuard prep_guard;
  if (!in.request) {
    std::vector<engine::Stage> stages;
    if (s.request.dwd_adapter.empty() && options_.dwd_adapter.empty()) {
      stages.push_back((s.request.video_t == 1 && !options_.image_vae.empty()) ? engine::Stage::image_dec
                                                                              : engine::Stage::video_dec);
    }
    if (s.eff_pack.audio_mode == engine::AudioMode::generate && s.request.audio_t > 0)
      stages.push_back(engine::Stage::audio_dec);
    if (!stages.empty()) {
      const bool dit_streaming = model_.resident_blocks < model::block_count;
      prep_guard = ensure_codecs().prefetch(stages, dit_streaming ? 2 : 4);
    }
  }

  model::Result dit_result = run_dit(s, in, stream, out);
  engine::Decoded decoded;
  if (!in.request) decoded = decode_outputs(s, dit_result, stream, out);

  out.peak_bytes = std::max(s.dit_peak_bytes, model_.heap.mapped() + model_.branch_heap.mapped() + model_.arena.capacity());
  if (!options_.is_oneshot && model_.profile.residency == gpu::Residency::park) park_heaps(model_, stream);

  out.frames = std::move(decoded.frames), out.frame_count = decoded.frame_count;
  out.width = decoded.width, out.height = decoded.height;
  out.fps = (out.frame_count > 1 || model_.weights.has_audio) ? 24.f : 0.f;
  out.audio = std::move(decoded.audio), out.audio_rate = decoded.audio_rate;
  out.latent = std::move(dit_result.video), out.latent_c = model::latent_channels;
  out.latent_t = s.request.video_t, out.latent_h = s.request.video_h, out.latent_w = s.request.video_w;
  out.step_ms = std::move(dit_result.step_ms);

  const double dit_ms = dit_result.refiner_ms + std::accumulate(out.step_ms.begin(), out.step_ms.end(), 0.0);
  emit_summary(model_, in, s, decoded, out, dit_ms, since_ms(start));
  return out;
}

const engine::Family& family() {
  static const engine::Family k_h3_family{
      .name = "h3",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        if (!has_any_key(st, {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
                              "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight",
                              "diffusion_model.blocks.0.attn.qkv_proj.weight",
                              "diffusion_model.blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.weight",
                              "blocks.0.attn.qkv_proj.q_weight", "transformer_blocks.0.attn.to_qkv.weight",
                              "transformer.transformer_blocks.0.attn.to_qkv.weight"}))
          return std::nullopt;
        const bool has_audio =
            has_any_key(st, {"model.diffusion_model.audio_patch_proj.weight", "diffusion_model.audio_patch_proj.weight",
                             "audio_patch_proj.weight", "transformer.audio_proj_in.weight", "audio_proj_in.weight",
                             "model.diffusion_model.audio_proj_in.weight"});
        return engine::ModelSpec{"h3", model::block_count, 32, model::latent_channels,
                                 has_audio ? 24.f : 0.f, has_audio, has_audio};
      },
      .options = &model::option_defs,
      .validate = &validate_options,
      .find_default_ckpt = [](std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
        return model::find_default_checkpoint(roots, prefer_nvfp4);
      },
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Pipeline>(); },
      .quantize = &quantize_model,
  };
  return k_h3_family;
}

}

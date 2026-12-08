#include "models/h3/pipeline/internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/media.h"
#include "engine/options.h"
#include "lora/ref_branch.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dwd_head.h"
#include "models/h3/lora_policy.h"
#include "models/h3/refmod.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <utility>

namespace h3 {
namespace {

namespace fs = std::filesystem;

std::vector<lora::File> effective_loras(const model::Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit && std::none_of(files.begin(), files.end(),
                                  [&](const lora::File& f) { return models::h3::same_file_path(f.path, options.dwd_adapter); })) {
    files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  }
  return files;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& f : all)
    if (f.apply == apply) files.push_back(f);
  return files;
}

bool same_loras(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

bool same_codecs(const model::Options& a, const model::Options& b) {
  return a.text_encoder == b.text_encoder && a.video_vae == b.video_vae && a.video_vae_decode == b.video_vae_decode &&
         a.image_vae == b.image_vae && a.audio_vae == b.audio_vae && a.tokenizer == b.tokenizer &&
         a.is_vae_encode_int8 == b.is_vae_encode_int8 && a.vae_decode_precision == b.vae_decode_precision &&
         a.text_precision == b.text_precision && a.vram_budget_bytes == b.vram_budget_bytes &&
         a.ram_budget_bytes == b.ram_budget_bytes && a.spill_dir == b.spill_dir;
}

void check_files(const model::Options& opts, bool check_render_inputs = false) {
  engine::check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& f : opts.loras) engine::check_file(f.path, "LoRA");
  if (!opts.dwd_adapter.empty()) {
    engine::check_file(opts.dwd_adapter, "DWD adapter");
    model::SolH3DWDHead::validate(opts.dwd_adapter);
  }
  if (!check_render_inputs) return;
  if (!opts.codec_opsd.lora.empty()) engine::check_file(opts.codec_opsd.lora, "Ref LoRA");
  if (!opts.codec_opsd.ref_mask.empty()) engine::check_file(opts.codec_opsd.ref_mask, "ref_mask");
  if (!opts.first_frame.empty()) engine::check_file(opts.first_frame, "first_frame");
  if (!opts.last_frame.empty()) engine::check_file(opts.last_frame, "last_frame");
  for (const refmod::Spec& rm : opts.refmods) engine::check_file(rm.path, "RefMod");
  models::h3::check_canvas_options(opts);
}

model::W4A4LoadOptions make_w4a4_opts(const model::Options& o, const fs::path& overlay,
                                      model::CalibrateProgress on_cal = {}) {
  return {.act_scales = o.act_scales,
          .hessians_dir = o.hessians,
          .adapter_overlay = overlay,
          .explicit_models_dir = o.has_explicit_models ? o.models : fs::path{},
          .spill_dir = o.spill_dir,
          .vram_budget = o.vram_budget_bytes,
          .nvfp4_hadamard = o.is_nvfp4_hadamard,
          .on_calibrate = std::move(on_cal)};
}

void build_default_knots(model::Options& options, const char* head_source = nullptr) {
  const char* source = head_source ? head_source : "explicit --knots";
  if (options.pack.knots.empty()) {
    if (options.pack.sampler == model::Sampler::piflow) {
      source = "--steps + --shift";
      options.pack.knots = model::shifted_schedule(options.steps > 0 ? options.steps : 4, options.pack.shift_video);
    } else if (options.steps > 0) {
      source = "--steps + --shift";
      options.pack.knots.reserve(std::size_t(options.steps) + 1);
      const float s = options.pack.shift_video;
      for (int i = 0; i < options.steps; ++i) {
        const float t = 1.f - float(i) / float(options.steps);
        options.pack.knots.push_back((s * t) / (1.f + (s - 1.f) * t));
      }
      options.pack.knots.push_back(0.f);
    } else {
      source = "default";
      options.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    }
  }
  if (options.pack.knots.size() >= 2) {
    const float sv = options.pack.shift_video, sa = options.pack.shift_audio;
    const float s0 = options.pack.knots[0], s1 = options.pack.knots[1];
    log("schedule", std::format("source={} steps={} shift={:g}/{:g} s0=({:.4f},{:.4f}) s1=({:.4f},{:.4f})",
                                source, options.pack.knots.size() - 1, sv, sa,
                                s0, model::shift_sigma(s0, sv, sa), s1, model::shift_sigma(s1, sv, sa)));
  }
}

model::Options resolve_options(model::Options options, bool query_gpu = true) {
  engine::apply_env_defaults(options);
  const auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : fs::path{});
  const bool has_fp4 = query_gpu ? gpu::has_fp4_device(options.device) : false;
  if (options.checkpoint.empty() && !options.pack.is_remake)
    options.checkpoint = model::find_default_checkpoint(roots, has_fp4);
  if (options.checkpoint.empty())
    throw std::runtime_error(options.pack.is_remake
                                 ? "remake mode requires an explicit --checkpoint (e.g. viggle_remake_swap_*)"
                                 : "the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = parse::resolve_model(options.checkpoint, "diffusion_models", roots, "checkpoint");
  if (!options.has_explicit_text_encoder) {
    if (!options.has_explicit_text_precision) {
      options.text_encoder = model::find_default_text_encoder(roots, has_fp4);
    } else if (text_encoder::is_nvfp4_precision(options.text_precision)) {
      std::error_code ec;
      if (!fs::is_regular_file(parse::resolve_model(options.text_encoder, "text_encoders", roots, "text_encoder", false), ec)) {
        const fs::path awq = parse::resolve_model(model::k_text_nvfp4_awq_file, "text_encoders", roots, "text_encoder", false);
        if (fs::is_regular_file(awq, ec)) options.text_encoder = awq;
      }
    }
  }
  options.text_encoder = parse::resolve_model(options.text_encoder, "text_encoders", roots, "text_encoder", false);
  options.text_precision = model::resolve_text_precision(options, has_fp4);
  model::resolve_vae_paths(options, roots, true);
  if (!options.tokenizer.empty())
    options.tokenizer = parse::resolve_model(options.tokenizer, "text_encoders", roots, "tokenizer");
  if (!options.dwd_adapter.empty()) {
    const fs::path dm = parse::resolve_model(options.dwd_adapter, "diffusion_models", roots, "dwd_adapter",
                                             !parse::is_bare_filename(options.dwd_adapter));
    std::error_code ec;
    options.dwd_adapter = (!parse::is_bare_filename(options.dwd_adapter) || (fs::exists(dm, ec) && !ec))
                              ? dm
                              : parse::resolve_model(options.dwd_adapter, "loras", roots, "dwd_adapter");
  }
  for (lora::File& file : options.loras) file.path = parse::resolve_model(file.path, "loras", roots, "lora");
  engine::dedupe_auto_preset_loras(options.loras, options.auto_preset_lora_count);
  if (options.auto_preset_lora_count > 0 && options.auto_preset_lora_count <= options.loras.size()) {
    bool user_has_basis = false;
    for (std::size_t i = options.auto_preset_lora_count; i < options.loras.size(); ++i) {
      if (options.loras[i].strength != 0.f && model::has_h3_basis_head(options.loras[i].path)) {
        user_has_basis = true;
        break;
      }
    }
    if (user_has_basis) {
      options.loras.erase(options.loras.begin(),
                          options.loras.begin() + static_cast<std::ptrdiff_t>(options.auto_preset_lora_count));
      if (!options.has_explicit_knots) options.pack.knots.clear();
      options.auto_preset_lora_count = 0;
      log("anyflow2", "replaced implicit default preset LoRA with AnyFlow 2.0 adapter");
    }
  }
  for (refmod::Spec& rm : options.refmods) rm.path = refmod::resolve_path(rm.path.string(), roots);
  if (options.codec_opsd.mode == engine::RefTokensMode::codec &&
      (options.codec_opsd.lora.empty() || options.codec_opsd.lora_strength <= 0.f))
    throw std::runtime_error(
        "--ref-tokens codec needs the CodecOPSD :ref LoRA. Download it once: huggingface-cli download "
        "HikariDawn/CodecOPSD-H3-Ref2VA codecopsd_minimax_h3_ref2va.safetensors --local-dir \"$TELA_MODELS/loras\" "
        "then add --lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref");
  if (!options.codec_opsd.lora.empty())
    options.codec_opsd.lora = parse::resolve_model(options.codec_opsd.lora, "loras", roots, "ref_lora");
  return options;
}

model::CalibrateProgress make_calibrate_cb(h3_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           const char* quant, std::size_t vram_budget, cudaStream_t stream,
                                           std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), quant, vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    h3_progress_event ev{};
    ev.stage = H3_STAGE_CALIBRATE, ev.block = done, ev.blocks = ev.total_blocks = total, ev.cc = cc;
    ev.gpu_name = gpu_name.c_str(), ev.quant = quant, ev.vram_budget = vram_budget, ev.stage_ms = elapsed_ms;
    ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0, ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

std::unique_ptr<lora::RefBranch> open_ref_lora(const model::Options& options) {
  if (options.codec_opsd.lora.empty()) return nullptr;
  engine::check_file(options.codec_opsd.lora, "Ref LoRA");
  std::unique_ptr<lora::RefBranch> ref = lora::RefBranch::open(
      options.codec_opsd.lora, {model::block_count, model::hidden, model::ffn, model::heads, model::head_dim},
      options.codec_opsd.lora_strength);
  log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", options.codec_opsd.lora.filename().string(),
                                double(ref->host_bytes()) / (1024.0 * 1024.0)));
  return ref;
}

void log_head_config(const models::h3::ConfigurePlan& plan, const model::Options& opts, const model::Weights& weights) {
  if (weights.head.kind == model::HeadKind::pdd && plan.reloads_weights()) {
    log("pdd", std::format("active config: steps={} sampler={} cfg={:.1f} mp={:.2f} audio={} image_vae={}",
                           opts.pack.knots.size() > 1 ? int(opts.pack.knots.size()) - 1 : 0, opts.sampler_name,
                           opts.cfg_scale, opts.pack.megapixels,
                           opts.pack.audio_mode == engine::AudioMode::none ? "none" : "on",
                           opts.image_vae.empty() ? "off" : opts.image_vae.filename().string()));
    if (!weights.has_audio && opts.image_vae.empty() && !opts.has_explicit_image_vae) {
      models::h3::write_text("tela: hint: no 2D Image VAE found in models/vae/ (falling back to 3D video VAE); "
                 "download minimax_h3_image_vae_fp16.safetensors from Comfy-Org/MiniMax-H3-Image "
                 "(vae/minimax_h3_image_vae_fp16.safetensors)");
    }
  } else if (weights.head.kind == model::HeadKind::horizon_basis &&
             (plan.reloads_weights() || plan.weights == models::h3::WeightAction::rebranch)) {
    log("anyflow2", std::format("active config: steps={} sampler={} cfg={:.1f} shift={:g}/{:g} final_step={:g}",
                                opts.pack.knots.size() > 1 ? int(opts.pack.knots.size()) - 1 : 0, opts.sampler_name,
                                opts.cfg_scale, opts.pack.shift_video, opts.pack.shift_audio,
                                weights.head.default_final_step_scale));
  }
}

std::string identity_of(const model::Options& o) {
  std::string id = o.checkpoint.string() + "|" + o.models.string() + "|" + o.text_encoder.string() + "|" +
                   o.video_vae.string() + "|" + o.video_vae_decode.string() + "|" + o.image_vae.string() + "|" +
                   o.audio_vae.string() + "|" + o.tokenizer.string();
  if (o.is_vae_encode_int8) id += "|vae_enc_int8=1";
  if (o.vae_decode_precision == vae::DecodePrecision::int4) id += "|vae_dec=int4";
  else if (o.vae_decode_precision == vae::DecodePrecision::int8_bf16) id += "|vae_dec=int8_bf16";
  static constexpr const char* k_text_tags[] = {"", "|text_int4=1", "|text=w4a8", "|text=nvfp4", "|text=nvfp4a8", "|text=bf16"};
  id += k_text_tags[static_cast<std::size_t>(o.text_precision)];
  if (o.window_frames != 0) id += "|wf=" + std::to_string(o.window_frames);
  if (o.window_overlap != 0) id += "|wo=" + std::to_string(o.window_overlap);
  if (!o.codec_opsd.ref_mask.empty()) id += "|ref_mask=" + o.codec_opsd.ref_mask.string();
  if (o.codec_opsd.mode == engine::RefTokensMode::pcrg) id += "|pcrg=1";
  else if (o.codec_opsd.is_enabled) {
    id += "|codec_opsd=" + (o.codec_opsd.video_drop ? std::to_string(*o.codec_opsd.video_drop) : std::string("threshold")) +
          (o.codec_opsd.is_vlm_drop ? "|vlm=1" : "|vlm=0");
  }
  if (o.pack.is_remake) id += "|remake=1";
  return id;
}

void clear_model_state(model::Model& model, bool release_va) noexcept {
  model.graph_cache.reset();
  if (release_va) plan::close(model.plan);
  else plan::release_caches(model.plan);
  model.arena.release();
  if (release_va) model.branch_heap.release_va();
  else model.branch_heap.reset();
  model.ref_lora.reset();
  model.refiner_pinned.reset();
  if (release_va) model.heap.release_va();
  else model.heap.reset();
  model.stream_pieces = {};
  model.weights = {};
  model.buffers = {};
  model.resident_blocks = 0;
}

std::unique_ptr<engine::Codecs> make_codecs(const model::Options& opts, bool preload) {
  engine::CodecPaths paths = model::make_codec_paths(opts);
  paths.is_preload_codecs = preload;
  return std::make_unique<engine::Codecs>(paths);
}

}

namespace models::h3 {

struct Pipeline::ConfigureStage {
  model::Options next_options;
  gpu::Profile next_profile;
  std::string next_gpu_name;
  std::optional<plan::Resources> next_plan;
  std::optional<lora::Stack> lora_stack;
  std::optional<std::unique_ptr<lora::RefBranch>> next_ref_lora;
  std::optional<std::unique_ptr<engine::Codecs>> next_codecs;
  std::optional<engine::Cache> next_cache;
};

void write_text(const std::string& text) {
  const std::string line = text + "\n";
  std::fwrite(line.data(), 1, line.size(), stderr);
}

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

plan::Settings effective_attention(const model::Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == engine::RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse;
    s.reuse_blocks = model::block_count;
    s.reuse_anchor = 0;
    s.reuse_adaptive = false;
  }
  return s;
}

ConfigurePlan plan_configure(const ConfigureState& cur, const model::Options& next, const gpu::Precision& next_precision,
                             std::span<const lora::File> next_eff) {
  ConfigurePlan plan;
  plan.first_configure = !cur.configured;
  const std::vector<lora::File> cur_branches =
      cur.configured ? loras_with(cur.effective_loras, lora::Apply::branch) : std::vector<lora::File>{};
  const std::vector<lora::File> next_eff_vec(next_eff.begin(), next_eff.end());
  plan.had_prev_branches = !cur_branches.empty();

  if (cur.configured && next.device != cur.options.device) {
    plan.weights = WeightAction::reload_new_device;
  } else if (!cur.configured || model::needs_weight_reload(cur.is_ready, cur.options, next, cur.precision,
                                                           next_precision, cur.effective_loras, next_eff_vec)) {
    plan.weights = WeightAction::reload_same_device;
  } else if (!same_loras(loras_with(next_eff, lora::Apply::branch), cur_branches)) {
    plan.weights = WeightAction::rebranch;
  }

  model::Options normalized = next;
  if (plan.weights == WeightAction::keep && !cur.has_audio && cur.head_kind == model::HeadKind::pdd &&
      !normalized.has_explicit_image_vae && normalized.image_vae == "auto") {
    normalized.image_vae = cur.options.image_vae;
  }
  plan.effective_image_vae = normalized.image_vae;

  if (!cur.configured || !cur.is_ready || plan.weights == WeightAction::reload_new_device ||
      !(effective_attention(normalized) == effective_attention(cur.options))) {
    plan.attention_plan = PlanAction::reopen;
  }
  if (cur.configured && (plan.weights == WeightAction::reload_new_device || !same_codecs(normalized, cur.options))) {
    plan.codecs = CodecAction::reset;
  } else if (cur.configured && normalized.is_preload_codecs != cur.options.is_preload_codecs) {
    plan.codecs = CodecAction::reconfigure_preload;
  }
  const bool ref_lora_changed =
      cur.configured && (normalized.codec_opsd.is_enabled != cur.options.codec_opsd.is_enabled ||
                         normalized.codec_opsd.lora != cur.options.codec_opsd.lora ||
                         normalized.codec_opsd.lora_strength != cur.options.codec_opsd.lora_strength);
  if (plan.reloads_weights() || ref_lora_changed) plan.ref_lora = RefLoraAction::reload;
  if (!cur.configured || plan.reloads_weights() || plan.codecs == CodecAction::reset ||
      identity_of(normalized) != identity_of(cur.options)) {
    plan.cache = CacheAction::reset;
  }
  return plan;
}

std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes) {
  const std::size_t owned = model.arena.capacity() + model.heap.mapped() + model.branch_heap.mapped();
  return vram::usable_bytes(device, owned, vram_budget_bytes);
}

void release_dit_host_pins(model::Model& model, cudaStream_t stream) {
  if (stream) gpu::sync_setup(stream);
  plan::release_caches(model.plan);
  model.heap.unpin_host();
  model.branch_heap.unpin_host();
}

void park_heaps(model::Model& model, cudaStream_t stream, const char* reason) {
  if (stream) gpu::sync_setup(stream);
  plan::release_caches(model.plan);
  model.arena.release();
  bool parked = false;
  if (model.heap.used() > 0 && !model.heap.is_parked()) {
    model.heap.park(stream, HostPin::unpinned);
    parked = true;
  }
  if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked()) {
    model.branch_heap.park(stream, HostPin::unpinned);
    parked = true;
  }
  model.heap.unpin_host();
  model.branch_heap.unpin_host();
  if (parked && reason) perf::state().record_heap_park(reason);
}

void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason) {
  const std::size_t budget = effective_budget_bytes(model, device, vram_budget_bytes);
  const std::size_t mapped = model.heap.mapped() + model.branch_heap.mapped();
  if (mapped + need_bytes + headroom_bytes <= budget) {
    if (model.arena.capacity() > need_bytes) model.arena.release();
    return;
  }
  model.arena.release();
  const std::size_t keep_budget_bytes = budget > need_bytes + headroom_bytes ? budget - need_bytes - headroom_bytes : 0;
  bool evicted = false;
  if (model.branch_heap.mapped() > 0 && mapped > keep_budget_bytes && !model.branch_heap.is_parked()) {
    model.branch_heap.park(stream, HostPin::unpinned);
    evicted = true;
  }
  const std::size_t branch_mapped = model.branch_heap.mapped();
  const std::size_t heap_budget_bytes = keep_budget_bytes > branch_mapped ? keep_budget_bytes - branch_mapped : 0;
  if (model.heap.mapped() <= heap_budget_bytes) {
    if (evicted && reason) perf::state().record_heap_park(reason);
    return;
  }
  const auto& w = model.weights;
  std::size_t keep_bytes = 0;
  if (heap_budget_bytes > 0 && model.heap.used() > 0) {
    for (int r = model::block_count - 1; r >= 1; --r) {
      if (w.block_offset[r] > 0 && w.block_offset[r] <= heap_budget_bytes) {
        keep_bytes = w.block_offset[r];
        break;
      }
    }
    if (keep_bytes == 0 && w.non_block_bytes > 0 && w.non_block_bytes <= heap_budget_bytes)
      keep_bytes = w.non_block_bytes;
  }
  model.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
  if (reason) perf::state().record_heap_park(reason);
}

void Pipeline::release_resources(cudaStream_t stream) noexcept {
  stop_text_prefault();
  if (stream) gpu::drain_teardown(stream);
  cache_ = engine::Cache{};
  codecs_.reset();
  clear_model_state(model_, true);
  is_ready_ = false;
}

void Pipeline::stop_text_prefault() noexcept {
  text_prefaulter_.stop();
  prefault_text_.reset();
}

void Pipeline::start_text_prefault(const fs::path& text_encoder) {
  stop_text_prefault();
  if (text_encoder.empty()) return;
  std::error_code ec;
  if (!fs::is_regular_file(text_encoder, ec) || ec) return;
  try {
    Safetensors st(text_encoder);
    const std::size_t total = st.total_bytes();
    const os::HostMemInfo mem = os::host_mem_info();
    constexpr std::size_t k_headroom = std::size_t(4) << 30;
    if (total == 0 || (mem.total_bytes > 0 && mem.effective_available_bytes() < total + k_headroom)) return;
    std::vector<os::PrefaultRange> ranges;
    ranges.reserve(st.shard_count());
    for (std::size_t i = 0; i < st.shard_count(); ++i) {
      const os::MappedFile& shard = st.shard(i);
      if (!shard.empty() && !shard.is_cached(0, shard.size())) ranges.push_back({shard.data(), shard.size()});
    }
    if (ranges.empty()) return;
    prefault_text_.emplace(std::move(st));
    text_prefaulter_.start(std::move(ranges));
  } catch (...) {
    stop_text_prefault();
  }
}

bool Pipeline::can_preload_codecs(const model::Options& opts) const {
  return engine::allows_resident_codecs(opts.is_preload_codecs, opts.vram_budget_bytes,
                                        effective_budget_bytes(model_, opts.device, opts.vram_budget_bytes));
}

engine::Codecs& Pipeline::ensure_codecs(cudaStream_t stream) {
  if (!codecs_) {
    const bool preload = can_preload_codecs(options_);
    if (preload && stream)
      ensure_vram(model_, options_.device, options_.vram_budget_bytes, stream, engine::k_codec_preload_vram_bytes,
                  std::size_t(512) << 20, "preload_codecs");
    codecs_ = make_codecs(options_, preload);
  }
  return *codecs_;
}

void Pipeline::stage_weights(const ConfigurePlan& plan, const fs::path& overlay, std::span<const lora::File> next_eff,
                             ConfigureStage& stage, cudaStream_t stream, h3_progress_fn fn, void* ctx,
                             bool& weights_released, bool& rebranch_started) {
  switch (plan.weights) {
    case WeightAction::keep:
      return;
    case WeightAction::rebranch:
      rebranch_started = true;
      model::attach_branches(model_, *stage.lora_stack, stream);
      return;
    case WeightAction::reload_new_device:
    case WeightAction::reload_same_device: {
      const model::Options& next = stage.next_options;
      const bool dwd_has_dit = model::has_dit_adapter_tensors(next.dwd_adapter);
      model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(next, overlay);
      if (dwd_has_dit) {
        log("dwd_adapter",
            std::format("folding DiT adapter overlay + LoRA from {}", next.dwd_adapter.filename().string()));
      } else if (!overlay.empty()) {
        log("adapter_overlay", std::format("folding DiT adapter overlay + LoRA from {}{}", overlay.filename().string(),
                                           next.dwd_adapter.empty() ? " (Video VAE mode)" : ""));
      }
      if (fn) {
        w4a4_opts.on_calibrate = make_calibrate_cb(fn, ctx, stage.next_profile.facts.cc, stage.next_gpu_name,
                                                   model::quant_label(stage.next_profile.precision),
                                                   next.vram_budget_bytes, stream, {});
        w4a4_opts.on_calibrate(0, model::block_count, 0.0, "load:" + next.checkpoint.filename().string());
      }
      weights_released = true;
      if (plan.weights == WeightAction::reload_new_device) {
        release_resources(stream);
      } else {
        stop_text_prefault();
        if (stream) gpu::sync_setup(stream);
        if (plan.codecs == CodecAction::reset) codecs_.reset();
        clear_model_state(model_, false);
        is_ready_ = false;
      }
      model_.profile = stage.next_profile;
      model_.vram_budget = next.vram_budget_bytes;
      model_.heap.set_spill_dir(next.spill_dir);
      model_.branch_heap.set_spill_dir(next.spill_dir);
      if (!codecs_) start_text_prefault(next.text_encoder);
      model::load(model_, next.checkpoint, *stage.lora_stack, stream, w4a4_opts);
      if (!loras_with(next_eff, lora::Apply::branch).empty()) model::attach_branches(model_, *stage.lora_stack, stream);
      else model_.branch_heap.reset();
      return;
    }
  }
}

void Pipeline::stage_codecs(const ConfigurePlan& plan, ConfigureStage& stage, cudaStream_t stream) {
  const model::Options& next = stage.next_options;
  if (plan.codecs == CodecAction::reset) codecs_.reset();
  const bool preload = can_preload_codecs(next);
  auto prep_vram = [&] {
    if (preload && stream)
      ensure_vram(model_, next.device, next.vram_budget_bytes, stream, engine::k_codec_preload_vram_bytes,
                  std::size_t(512) << 20, "preload_codecs");
  };
  switch (plan.codecs) {
    case CodecAction::reset:
      if (preload) {
        prep_vram();
        stage.next_codecs = make_codecs(next, true);
      }
      return;
    case CodecAction::reconfigure_preload:
      prep_vram();
      if (codecs_) codecs_->configure(next.vram_budget_bytes, preload);
      else if (preload) stage.next_codecs = make_codecs(next, true);
      return;
    case CodecAction::keep:
      if ((plan.first_configure || (plan.reloads_weights() && !codecs_)) && preload) {
        prep_vram();
        stage.next_codecs = make_codecs(next, true);
      }
      return;
  }
}

void Pipeline::commit_configure(const ConfigurePlan& plan, ConfigureStage& stage) noexcept {
  options_ = std::move(stage.next_options);
  model_.profile = stage.next_profile;
  model_.vram_budget = options_.vram_budget_bytes;
  gpu_name_ = std::move(stage.next_gpu_name);
  if (stage.next_plan) model_.plan = std::move(*stage.next_plan);
  if (stage.next_ref_lora) model_.ref_lora = std::move(*stage.next_ref_lora);
  if (stage.next_codecs) codecs_ = std::move(*stage.next_codecs);
  else if (plan.codecs == CodecAction::reset) codecs_.reset();
  if (stage.next_cache) cache_ = std::move(*stage.next_cache);
  configured_ = true;
  is_ready_ = true;
}

void Pipeline::configure(const engine::Options& common, const gpu::Profile&, cudaStream_t stream, h3_progress_fn fn,
                         void* ctx) {
  const auto start = Clock::now();
  model::Options next = resolve_options(model::parse(common));
  const gpu::Profile profile = model::pick_profile(gpu::read(next.device), next);
  const std::vector<lora::File> next_eff = effective_loras(next, model::has_dit_adapter_tensors(next.dwd_adapter));
  const std::vector<lora::File> cur_eff =
      configured_ ? effective_loras(options_, model::has_dit_adapter_tensors(options_.dwd_adapter))
                  : std::vector<lora::File>{};
  const fs::path next_overlay = model::resolve_adapter_overlay(next);
  check_files(next);
  model::validate_head_compat(next.checkpoint, next_eff, next.dwd_adapter, next_overlay);

  const ConfigureState cur{
      .configured = configured_,
      .is_ready = is_ready_,
      .has_audio = model_.weights.has_audio,
      .head_kind = model_.weights.head.kind,
      .options = options_,
      .precision = model_.profile.precision,
      .effective_loras = cur_eff,
  };
  const ConfigurePlan plan = plan_configure(cur, next, profile.precision, next_eff);
  next.image_vae = plan.effective_image_vae;

  const int next_device = next.device;
  ConfigureStage stage{
      .next_options = std::move(next),
      .next_profile = profile,
      .next_gpu_name = gpu::device_name(next_device),
  };
  if (plan.attention_plan == PlanAction::reopen)
    stage.next_plan.emplace(plan::open(effective_attention(stage.next_options)));
  if (plan.weights != WeightAction::keep)
    stage.lora_stack.emplace(lora::open(next_eff, model::linears(), model::lora_policy()));
  if (plan.ref_lora == RefLoraAction::reload)
    stage.next_ref_lora.emplace(open_ref_lora(stage.next_options));

  const gpu::Profile prev_profile = model_.profile;
  const std::size_t prev_vram_budget = model_.vram_budget;
  bool committed = false, weights_released = false, rebranch_started = false;
  ScopeGuard on_abort{[&] {
    if (committed) return;
    if (weights_released) {
      release_resources(stream);
      model_.profile = prev_profile;
      model_.vram_budget = prev_vram_budget;
    } else if (rebranch_started) {
      model::clear_branches(model_, true);
      if (plan.had_prev_branches) is_ready_ = false;
    }
  }};

  stage_weights(plan, next_overlay, next_eff, stage, stream, fn, ctx, weights_released, rebranch_started);
  const char* head_src = model::apply_head_defaults(stage.next_options, model_.weights.head, model_.weights.has_audio);
  build_default_knots(stage.next_options, head_src);
  log_head_config(plan, stage.next_options, model_.weights);
  if (plan.cache == CacheAction::reset) stage.next_cache.emplace(identity_of(stage.next_options));
  stage_codecs(plan, stage, stream);

  commit_configure(plan, stage);
  committed = true;
  if (plan.first_configure && options_.preview != engine::PreviewMode::on && !fn)
    write_banner(since_ms(start) / 1000.0);
}

void validate_options(const engine::Options& common) {
  const model::Options parsed = model::parse(common);
  if (parsed.checkpoint.empty()) {
    check_canvas_options(parsed);
    return;
  }
  const model::Options opts = resolve_options(parsed, false);
  check_files(opts, true);
  std::error_code ec;
  if (fs::file_size(opts.checkpoint, ec) >= 8 && !ec) {
    const bool dwd_has_dit = model::has_dit_adapter_tensors(opts.dwd_adapter);
    const fs::path overlay = model::resolve_adapter_overlay(opts);
    const std::vector<lora::File> eff_loras = effective_loras(opts, dwd_has_dit);
    model::validate_head_compat(opts.checkpoint, eff_loras, opts.dwd_adapter, overlay);
  }
}

void quantize_model(const engine::Options& common, const fs::path& out_path, cudaStream_t stream, h3_progress_fn fn,
                    void* ctx) {
  const model::Options opts = resolve_options(model::parse(common));
  check_files(opts);

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  const bool dwd_has_dit = model::has_dit_adapter_tensors(opts.dwd_adapter);
  const fs::path overlay = model::resolve_adapter_overlay(opts);
  const std::vector<lora::File> eff_loras = effective_loras(opts, dwd_has_dit);
  model::validate_head_compat(opts.checkpoint, eff_loras, opts.dwd_adapter, overlay);
  for (const lora::File& lf : eff_loras) {
    if (lf.apply == lora::Apply::branch) {
      throw std::runtime_error("tela quantize folds LoRAs into exported weights; drop :branch from --lora " +
                               lf.path.filename().string());
    }
  }
  const lora::Stack stack = lora::open(eff_loras, model::linears(), model::lora_policy());
  const model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(
      opts, overlay,
      make_calibrate_cb(fn, ctx, prop.major * 10 + prop.minor, parse::clean_gpu_name(prop.name),
                        opts.quantize_format == linear::Format::nvfp4 ? "NVFP4" : "W4A4",
                        opts.vram_budget_bytes, stream, out_path.filename().string()));
  if (opts.quantize_format == linear::Format::nvfp4)
    model::export_self_contained_nvfp4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  else
    model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
}

}

namespace model {

const char* quant_label(const gpu::Precision& p) noexcept {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::bf16: return "BF16";
    case linear::Format::nvfp4: return p.linear == linear::Path::w4a8 ? "NVFP4A8" : "NVFP4";
  }
  return "W4A4";
}

std::filesystem::path resolve_adapter_overlay(const Options& options) {
  std::filesystem::path overlay;
  if (has_dit_overlay_tensors(options.dwd_adapter)) overlay = options.dwd_adapter;
  for (const lora::File& f : options.loras) {
    if (!has_dit_overlay_tensors(f.path)) continue;
    if (!overlay.empty() && models::h3::same_file_path(overlay, f.path)) continue;
    if (f.apply != lora::Apply::fold) {
      throw std::runtime_error(f.path.filename().string() +
                               ": contains DiT adapter weight overrides (such as pi-H3) and requires :fold on an INT8/BF16 base checkpoint");
    }
    if (!overlay.empty()) {
      throw std::runtime_error("conflicting DiT adapter overlays: " + overlay.filename().string() + " and " +
                               f.path.filename().string());
    }
    overlay = f.path;
  }
  return overlay;
}

bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff) {
  return !is_ready || next.checkpoint != cur.checkpoint || next.device != cur.device ||
         next.dwd_adapter != cur.dwd_adapter || resolve_adapter_overlay(next) != resolve_adapter_overlay(cur) ||
         next.vram_budget_bytes != cur.vram_budget_bytes || next.ram_budget_bytes != cur.ram_budget_bytes ||
         next.spill_dir != cur.spill_dir || next.act_scales != cur.act_scales ||
         next.hessians != cur.hessians || next.is_nvfp4_hadamard != cur.is_nvfp4_hadamard ||
         next_precision.weights != cur_precision.weights ||
         !same_loras(loras_with(next_eff, lora::Apply::fold), loras_with(cur_eff, lora::Apply::fold));
}

}
}

#include "models/qwenimage/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/common/quantize.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/dit.h"
#include "models/qwenimage/dit_weights.h"
#include "models/qwenimage/kernels/qi_ops.h"
#include "models/qwenimage/qi_sampler.h"
#include "models/qwenimage/vae.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::qwenimage {
namespace {

namespace fs = std::filesystem;

// Comfy-Org release naming convention: the three single-file
// artifacts live side by side under one of the usual model-root subfolders. The exact-name list is
// tried first; a substring scan is the fallback so renamed forks still land.
constexpr std::array<std::string_view, 3> k_asset_folders{"diffusion_models", "unet", "."};

std::filesystem::path find_asset(std::span<const parse::ModelRoot> roots, const char* exact_name,
                                 std::string_view substr_a, std::string_view substr_b) {
  const std::string_view preferred[] = {std::string_view{exact_name}};
  const std::filesystem::path named = quant::find_matching_safetensors(roots, k_asset_folders, preferred, "", "");
  if (!named.empty()) return named;
  return quant::find_matching_safetensors(roots, k_asset_folders, {}, substr_a, substr_b);
}

bool has_file(const fs::path& p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}
bool has_dir(const fs::path& p) {
  std::error_code ec;
  return fs::is_directory(p, ec);
}

// ---- prompt template transcription (pipeline_qwenimage21.py :215-221, E-MOSS-style gate verbatim) ----
const char* k_sys_prompt = "Comprehend and analyze the provided prompt.";

std::string t2i_prompt(const std::string& user_text) {
  return std::string("<|im_start|>system\n") + k_sys_prompt + "<|im_end|>\n" +
         "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
}

// The reference derives _drop_idx from apply_chat_template over a system-only message list;
// chat_template.jinja :22-34 renders exactly "<|im_start|>system\n{content}<|im_end|>\n" there
// (add_generation_prompt unset -> falsy), so tokenizing that string standalone reproduces it.
std::string sys_drop_string() {
  return std::string("<|im_start|>system\n") + k_sys_prompt + "<|im_end|>\n";
}

// RGBA f32 CHW [-1,1] (decode_z64 contract) -> interleaved u8 RGB24 over a WHITE background.
// Written-out composite rule (engine-wide frames contract is RGB24, tela/engine.h :81 -- alpha
// cannot ride along): each plane maps linearly ((v+1)*0.5 clamped -> round(v'*255)); then, with `a`
// the u8 alpha plane, out_c = round(c*a/255 + (255 - a)) -- i.e. standard diffusers
// postprocess_image alpha-over-white. Alpha carries near-opaque values on this family (post-fix
// reading in the T3-C commit), so the composite is close to verbatim-channel storage; the probe's
// ct=6 RGBA PNG face remains the test-side writer choice and is NOT mirrored here.
std::vector<std::uint8_t> rgba_chw_white_composite_rgb(int w, int h, const float* chw) {
  const std::size_t hw = static_cast<std::size_t>(w) * h;
  std::vector<std::uint8_t> planes(hw * 4);
  for (std::size_t px = 0; px < hw; ++px) {
    for (int c = 0; c < 4; ++c) {
      const float v = (chw[static_cast<std::size_t>(c) * hw + px] + 1.0f) * 0.5f;
      planes[px * 4 + c] =
          static_cast<std::uint8_t>(std::lround(std::max(0.0f, std::min(1.0f, v)) * 255.0f));
    }
  }
  std::vector<std::uint8_t> rgb(hw * 3);
  for (std::size_t px = 0; px < hw; ++px) {
    const double a = planes[px * 4 + 3];
    for (int c = 0; c < 3; ++c)
      rgb[px * 3 + c] = static_cast<std::uint8_t>(std::lround(double(planes[px * 4 + c]) * (a / 255.0) +
                                                              (255.0 - a)));
  }
  return rgb;
}

}  // namespace

std::filesystem::path find_default_checkpoint(std::span<const parse::ModelRoot> roots, bool /*prefer_nvfp4*/) {
  // DiT trunk slot of the Family face: the int8_convrot transformer file.
  return find_asset(roots, "qwen_image_2.1_int8_convrot.safetensors", "qwen_image_2.1", "int8");
}

std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots) {
  return find_asset(roots, "qwen3vl_8b_int8_convrot.safetensors", "qwen3vl", "int8");
}

std::filesystem::path find_default_vae(std::span<const parse::ModelRoot> roots) {
  return find_asset(roots, "qwen_image_2.1_vae_bf16.safetensors", "qwen_image_2.1", "vae");
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const std::optional<QiDitArch> arch = probe_arch(st);
  if (!arch.has_value()) return std::nullopt;
  engine::ModelSpec spec{};
  spec.family = "qwenimage";
  spec.total_blocks = arch->layers;
  spec.spatial_multiple = k_vae_spatial_scale;  // latent grid -> pixel ratio on the decode side
  spec.latent_channels = arch->latent_in;       // z_dim 64 straight through patch_size 1
  spec.default_fps = 0.f;
  spec.supports_video = false;
  spec.requires_prompt = true;
  spec.is_upscaler = false;
  spec.supports_image = true;
  return spec;
}

// ---- Engine Pipeline face ------------------------------------------------------------------------------

RenderPipeline::~RenderPipeline() { release_impl(); }

engine::ModelSpec RenderPipeline::spec() const {
  engine::ModelSpec s{};
  s.family = "qwenimage";
  s.total_blocks = k_dit_layers;
  s.spatial_multiple = k_vae_spatial_scale;
  s.latent_channels = k_dit_latent_in;
  s.default_fps = 0.f;
  s.requires_prompt = true;
  s.is_upscaler = false;
  s.supports_image = true;
  return s;
}

engine::RenderMeta RenderPipeline::meta() const {
  return engine::RenderMeta{.family = "qwenimage", .model = "qwen_image_2.1", .quant = "int8_convrot"};
}

void RenderPipeline::configure(const engine::Options& opts, const gpu::Profile&, cudaStream_t stream,
                               tela_progress_fn fn, void* ctx) {
  progress_fn_ = fn;
  progress_ctx_ = ctx;
  device_ = opts.device;
  gpu::DeviceGuard dg(device_);
  stream_ = stream;
  validate(opts);

  steps_ = opts.steps > 0 ? opts.steps : k_default_steps;
  if (steps_ < 1) throw parse::ValidationError("qwenimage: --steps must be >= 1", "steps");

  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});

  if (opts.checkpoint.empty())
    throw parse::ValidationError("qwenimage: --model <transformer.safetensors> is required", "checkpoint");
  dit_st_ = std::make_shared<const Safetensors>(opts.checkpoint);
  const auto arch = probe_arch(*dit_st_);
  if (!arch)
    throw parse::ValidationError(
        std::string(opts.checkpoint.string()) + ": not a QwenImage-2.1 int8_convrot checkpoint (fingerprint gate failed)",
        "checkpoint");

  te_path_ = !opts.text_encoder.empty()
                 ? opts.text_encoder
                 : find_default_text_encoder(roots);
  if (te_path_.empty() || !has_file(te_path_))
    throw parse::ValidationError("qwenimage: text encoder safetensors not found under the model roots; pass "
                                 "--text-encoder <qwen3vl_8b...safetensors>",
                                 "text-encoder");

  vae_path_.clear();
  for (const std::string& e : opts.extra) {
    const auto kv = parse::split_pair(e, true);
    if (kv.has_eq && kv.key == "vae") vae_path_ = fs::path(std::string(kv.value));
  }
  if (vae_path_.empty()) vae_path_ = find_default_vae(roots);
  if (vae_path_.empty() || !has_file(vae_path_))
    throw parse::ValidationError("qwenimage: VAE safetensors not found under the model roots; pass vae=<path>",
                                 "vae");

  tok_path_ = opts.tokenizer;
  if (tok_path_.empty()) {
    // Narrow honest heuristic: the tokenizer dir typically sits beside the DiT tree under a
    // processor/ or tokenizer/ subfolder of the model root; naming beyond these two conventions is
    // unverified. The tokenizer load itself fails loudly on junk.
    for (const parse::ModelRoot& rt : roots) {
      for (const char* sub : {"processor", "tokenizer"}) {
        const fs::path cand = rt.dir / sub;
        if (has_dir(cand) && has_file(cand / "tokenizer.json")) {
          tok_path_ = cand;
          break;
        }
      }
      if (!tok_path_.empty()) break;
    }
  }
  if (tok_path_.empty() || !(has_dir(tok_path_) && has_file(tok_path_ / "tokenizer.json")))
    throw parse::ValidationError("qwenimage: tokenizer directory not found; pass an explicit tokenizer path",
                                 "tokenizer");

  dit_.load(dit_st_, device_, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  dit_ready_ = true;
  ready_ = true;
}

engine::RenderResult RenderPipeline::render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn,
                                            void* ctx) {
  TELA_CHECK(ready_, "qwenimage: pipeline not configured");
  progress_fn_ = fn;
  progress_ctx_ = ctx;
  stream_ = stream;
  gpu::DeviceGuard dg(device_);
  if (!in.prompt || !*in.prompt) throw parse::ValidationError("qwenimage: prompt is required", "prompt");
  if (std::isfinite(in.cfg_scale) && in.cfg_scale > 1.0f)
    throw parse::ValidationError("qwenimage: --cfg above 1 is not supported yet (CFG path pending)", "cfg");

  const int width = in.width > 0 ? in.width : 1024;
  const int height = in.height > 0 ? in.height : 1024;
  const int mult = k_vae_spatial_scale;
  if (width <= 0 || height <= 0 || (width % mult) != 0 || (height % mult) != 0 || width > 4096 || height > 4096)
    throw parse::ValidationError(
        std::string("qwenimage: output ") + std::to_string(width) + "x" + std::to_string(height) +
            " must be positive multiples of " + std::to_string(mult) + " within 4096",
        "size");

  const auto t_all_start = std::chrono::steady_clock::now();
  emit(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps_);

  // ---- phase 1: TE encode through the production face, FULLY RELEASED before DiT sampling ----
  // (serial single-shot memory discipline transcribed from qwenimage_e2e_probe: the ~8 GiB TE leg
  // must not stay resident next to the DiT trunk.)
  const auto t_enc = std::chrono::steady_clock::now();
  std::vector<__nv_bfloat16> kept;
  int text_rows = 0;
  {
    text_encoder::OpenOptions te_opts{};
    te_opts.load_vision = false;  // T2I conditioning is text-only
    auto enc = text_encoder::open(te_path_, tok_path_, te_opts);
    if (!enc) throw std::runtime_error("qwenimage: TE open failed on the resolved checkpoint");
    const text_encoder::Tokenizer& tok = text_encoder::tokenizer(*enc);
    const std::vector<std::int32_t> drop_ids = tok.encode(sys_drop_string());
    if (drop_ids.empty()) throw parse::ValidationError("qwenimage: system drop segment tokenized to zero rows", "prompt");
    const std::string full = t2i_prompt(in.prompt);
    const std::vector<std::int32_t> ids = tok.encode(full);
    if (ids.size() <= drop_ids.size())
      throw parse::ValidationError("qwenimage: prompt shorter than system prefix", "prompt");
    text_encoder::TokenBatch batch{.ids = std::span<const std::int32_t>(ids)};
    batch.apply_final_norm = false;  // ref hooks out the tower's final RMSNorm (:303-313)
    const std::vector<__nv_bfloat16> states = text_encoder::encode(*enc, batch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (states.size() != ids.size() * static_cast<std::size_t>(k_dit_ctx_dim))
      throw std::runtime_error("qwenimage: TE hidden element count != rows*ctx_dim");
    // The state vector is flat [rows][4096]: the _drop_idx slice advances drop ROWS.
    kept.assign(states.begin() + static_cast<std::ptrdiff_t>(drop_ids.size()) * k_dit_ctx_dim, states.end());
    text_rows = static_cast<int>(kept.size()) / k_dit_ctx_dim;
    if (text_rows <= 0) throw std::runtime_error("qwenimage: kept-row arithmetic broke");
    text_encoder::release_vram(*enc);
    enc.reset();
  }
  const double encode_ms = engine::elapsed_ms(t_enc);

  __nv_bfloat16* ctx_dev = nullptr;
  float* z_dev = nullptr;
  float* v_dev = nullptr;          // f32 velocity carrier (values sit exactly on the bf16 grid)
  __nv_bfloat16* v_bf = nullptr;   // scheduler-side model_output (bf16 tensor in the reference)
  void* arena = nullptr;
  std::size_t peak_bytes = 0;
  auto cleanup_render = [&] {
    if (arena) {
      (void)cudaFree(arena);
      arena = nullptr;
    }
    auto free_if = [](auto*& p) {
      if (p) {
        (void)cudaFree(static_cast<void*>(p));
        p = nullptr;
      }
    };
    free_if(ctx_dev);
    free_if(z_dev);
    free_if(v_dev);
    free_if(v_bf);
  };

  try {
    // ---- schedule + seeded latent state (distribution identity only -- config.h note) ----
    const int lat_h = height / mult, lat_w = width / mult;
    const int lat_tokens = lat_h * lat_w;
    const std::size_t z_elems = static_cast<std::size_t>(lat_tokens) * k_dit_latent_in;
    QiFlowSchedule sched = QiFlowSchedule::build(lat_tokens, steps_);
    if (!std::isfinite(sched.mu())) throw std::runtime_error("qwenimage: schedule mu non-finite");

    std::mt19937 rng(in.seed != 0 ? static_cast<std::uint32_t>(in.seed & 0xffffffffull)
                                  : static_cast<std::uint32_t>(k_default_seed));
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::vector<float> z_host(z_elems);
    for (float& v : z_host) v = ndist(rng);

    CUDA_CHECK(cudaMalloc(&ctx_dev, kept.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(ctx_dev, kept.data(), kept.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&z_dev, z_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v_dev, z_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v_bf, z_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(z_dev, z_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice));

    const std::size_t scratch_bytes = QiDit::scratch_bytes(text_rows, lat_tokens);
    CUDA_CHECK(cudaMalloc(&arena, scratch_bytes));
    nn::Ctx c = nn::Ctx::over(arena, scratch_bytes, stream);

    emit(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps_);
    const auto t_sample_start = std::chrono::steady_clock::now();
    std::vector<double> step_ms;
    step_ms.reserve(static_cast<std::size_t>(steps_));
    for (int i = 0; i < steps_; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      QiFwdArgs args{};
      args.z_chw = z_dev;
      args.lat_h = lat_h;
      args.lat_w = lat_w;
      args.ctx = ctx_dev;
      args.text_rows = text_rows;
      args.timestep = sched.timesteps()[static_cast<std::size_t>(i)];
      dit_.forward(args, v_dev, c, stream);
      // Scheduler consumes model_output as a bf16 tensor; our carrier widened losslessly from bf16
      // inside forward, so this round-trip is exact by construction (:495-530 of the reference).
      qi_ops::convert_f32_to_bf16(v_bf, v_dev, z_elems, stream);
      const float dt = sched.sigmas()[static_cast<std::size_t>(i) + 1] - sched.sigmas()[static_cast<std::size_t>(i)];
      qi_ops::euler_update_bf16_round(z_dev, v_bf, dt, z_elems, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      step_ms.push_back(engine::elapsed_ms(t0));
      emit(fn, ctx, TELA_STAGE_STEP_X0, i, steps_);
    }
    peak_bytes = c.peak_bytes;

    CUDA_CHECK(cudaStreamSynchronize(stream));
    engine::RenderResult out;
    out.latent.resize(z_elems);
    CUDA_CHECK(cudaMemcpy(out.latent.data(), z_dev, z_elems * sizeof(float), cudaMemcpyDeviceToHost));
    for (const float v : out.latent)
      if (!std::isfinite(v)) throw std::runtime_error("qwenimage: sampled latents carry non-finite values");
    out.latent_c = k_dit_latent_in;
    out.latent_t = 1;
    out.latent_h = lat_h;
    out.latent_w = lat_w;
    out.encode_ms = encode_ms;
    out.sample_ms = engine::elapsed_ms(t_sample_start);
    out.step_ms = std::move(step_ms);

    // ---- phase 3: VAE decode + alpha-white composite (loaded AFTER sampling like the gate) ----
    emit(fn, ctx, TELA_STAGE_DECODE_START, steps_, steps_);
    const auto t_dec = std::chrono::steady_clock::now();
    std::vector<std::uint8_t> frames;
    {
      auto vae = VaeDecoder::load(vae_path_, stream);
      if (!vae || !vae->is_loaded()) throw std::runtime_error("qwenimage: VAE load failed");
      // +64 MiB slack mirrors the green qwenimage_vae_probe sizing precedent.
      const std::size_t vae_scratch = vae->scratch_bytes(lat_h, lat_w) + (64ull << 20);
      void* vae_arena = nullptr;
      CUDA_CHECK(cudaMalloc(&vae_arena, vae_scratch));
      nn::Ctx vc = nn::Ctx::over(vae_arena, vae_scratch, stream);
      float* rgb_dev = nullptr;  // DEVICE destination contract (head kernels write planes there)
      const std::size_t rgb_elems = static_cast<std::size_t>(k_vae_out_channels) * width * height;
      CUDA_CHECK(cudaMalloc(&rgb_dev, rgb_elems * sizeof(float)));
      vae->decode_z64(vc, z_dev, lat_h, lat_w, rgb_dev, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<float> rgb(rgb_elems);
      CUDA_CHECK(cudaMemcpy(rgb.data(), rgb_dev, rgb_elems * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaFree(rgb_dev));
      CUDA_CHECK(cudaFree(vae_arena));
      peak_bytes = std::max(peak_bytes, vc.peak_bytes);
      frames = rgba_chw_white_composite_rgb(width, height, rgb.data());
      vae.reset();
    }
    out.frames = std::move(frames);
    out.frame_count = 1;
    out.width = width;
    out.height = height;
    out.decode_ms = engine::elapsed_ms(t_dec);
    out.peak_bytes = peak_bytes;
    emit(fn, ctx, TELA_STAGE_DECODE_DONE, steps_, steps_);
    emit(fn, ctx, TELA_STAGE_DONE, steps_, steps_);
    cleanup_render();
    return out;
  } catch (...) {
    cleanup_render();
    throw;
  }
}

void RenderPipeline::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  stream_ = stream;
  release_impl();
}

void RenderPipeline::release_vram(cudaStream_t stream) noexcept {
  try {
    free_vram(stream);
  } catch (...) {
  }
}

void RenderPipeline::emit(tela_progress_fn fn, void* ctx, tela_stage stage, int step, int steps) const {
  engine::ProgressMeta meta;
  meta.quant = "int8_convrot";
  engine::emit_progress(fn, ctx, stage, step, steps, 0, 0, 0, 0, 1, meta);
}

void RenderPipeline::release_impl() {
  if (dit_ready_) {
    dit_.release(stream_);
    dit_ready_ = false;
  }
  dit_st_.reset();
  ready_ = false;
}

// ---- Family option surface ---------------------------------------------------------------------------------

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
  };
  return k_defs;
}

void validate(const engine::Options& opts) {
  if (opts.cfg_scale > 1.0f)
    throw parse::ValidationError("qwenimage: --cfg above 1 is not supported yet (CFG path pending)", "cfg");
  // Unknown-extra rejection: same closed list as mossimage (family-owned "vae" plus engine-core's
  // leaked quant sub-forms); everything else lands here unrecognized and gets rejected loudly.
  static constexpr std::array<std::string_view, 2> k_allowed_extra{"vae", "quant"};
  for (const std::string& e : opts.extra) {
    const auto kv = parse::split_pair(e, true);
    bool allowed = false;
    for (const std::string_view a : k_allowed_extra)
      if (kv.key == a) allowed = true;
    if (!allowed)
      throw parse::ValidationError("qwenimage: unsupported option '" + kv.key + "' (family extras: vae=<path>)",
                                   kv.key);
  }
}

engine::Family family() {
  engine::Family f{};
  f.name = "qwenimage";
  f.probe = &probe_model_spec;
  f.options = &option_defs;   // engine-bound option face mounted
  f.validate = &validate;     // unknown-extra + pending-CFG guard
  f.find_default_ckpt = &find_default_checkpoint;
  f.create = []() -> std::unique_ptr<engine::Pipeline> {
    return std::unique_ptr<engine::Pipeline>(new tela::models::qwenimage::RenderPipeline());
  };
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}  // namespace tela::models::qwenimage
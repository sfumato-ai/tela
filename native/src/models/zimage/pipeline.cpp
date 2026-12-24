#include "models/zimage/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/pinned_uploader.h"
#include "models/common/quantize.h"
#include "models/common/tokenizer.h"
#include "models/ideogram4/vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/zimage/dit.h"
#include "models/zimage/kernels/ops.h"
#include "models/zimage/options.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::zimage {
namespace {

namespace fs = std::filesystem;

constexpr int k_te_tap_layer = 34;
constexpr int k_cap_len_max = 4096;
// The text encoder is plain Qwen3-4B: its own rotary base is 1e6 (HF Qwen3 config;
// corroborated by stable-diffusion.cpp src/model/te/llm.hpp default rope_thetas
// {1000000.f} — the pure-text QWEN3 branch does not override it, only QWEN3_VL does).
// Do NOT reuse the DiT's k_rope_theta (=256) here: an earlier edit wired that value in
// and corrupted positional encoding in all 35 decoder layers, yielding bounded but
// content-free caption taps.
constexpr double k_te_rope_theta = 1.0e6;

}

class ZImagePipeline final : public engine::Pipeline {
 public:
  ~ZImagePipeline() override { release_impl(); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec s{};
    s.family = "zimage";
    if (arch_.dim != 0) {
      s.total_blocks = arch_.depth + 2 * arch_.refiner_layers;
      s.latent_channels = arch_.in_channels;
      s.min_vram_bytes = estimate_weight_bytes(arch_);
    } else {
      s.latent_channels = k_latent_channels;
    }
    s.spatial_multiple = k_latent_stride * k_patch_size;
    s.requires_prompt = true;
    s.supports_image = true;
    return s;
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "zimage";
    m.model = model_name_;
    m.quant = "bf16";
    return m;
  }

  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)profile;
    progress_fn_ = fn;
    progress_ctx_ = ctx;
    device_ = opts.device;
    gpu::DeviceGuard dg(device_);
    stream_ = stream;
    validate(opts);

    if (opts.checkpoint.empty())
      throw parse::ValidationError("zimage: --model <transformer.safetensors> is required", "zimage");
    auto st = std::make_shared<const Safetensors>(opts.checkpoint);
    const auto arch = probe_arch(*st);
    if (!arch)
      throw parse::ValidationError(
          std::format("{}: not a Z-Image transformer checkpoint (fingerprint gate failed)", opts.checkpoint.string()),
          "zimage");
    arch_ = *arch;
    model_name_ = opts.checkpoint.stem().string();
    cfg_ = parse(opts);

    const fs::path te_path = resolve_text_encoder_path(opts, cfg_, true);
    const fs::path tok_path = resolve_tokenizer_path(opts);
    text_encoder::OpenOptions te_opts;
    te_opts.precision = text_encoder::WeightPrecision::int8;
    te_opts.load_vision = false;
    te_opts.rope_theta_override = float(k_te_rope_theta);
    text_enc_ = text_encoder::open(te_path, tok_path, te_opts);
    const text_encoder::Config& te_cfg = text_encoder::config(*text_enc_);
    if (te_cfg.layers <= k_te_tap_layer)
      throw parse::ValidationError(std::format("zimage: text encoder has {} layers but tap layer {} is required",
                                               te_cfg.layers, k_te_tap_layer),
                                   "text-encoder");
    cap_dim_ = te_cfg.hidden;

    const fs::path vae_path = resolve_vae_path(opts, cfg_, true);
    const Safetensors vae_st(vae_path);
    vae_.set_device(device_);
    vae_.load_decoder(vae_st, stream_);
    // Contract guard: the DiT emits 16-channel latents; a silently-resolved
    // sheet with a different z count would decode garbage instead of failing.
    if (vae_.config().z_channels != k_latent_channels)
      throw parse::ValidationError(
          std::format("zimage: VAE {} has {} latent channels but the DiT contract requires {}",
                      vae_path.string(), vae_.config().z_channels, k_latent_channels),
          "vae");

    dit_.load(st, arch_, device_, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    ready_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    TELA_CHECK(ready_, "zimage: pipeline not configured");
    progress_fn_ = fn;
    progress_ctx_ = ctx;
    gpu::DeviceGuard dg(device_);
    if (!in.prompt || !*in.prompt) throw parse::ValidationError("zimage: prompt is required", "prompt");
    const int width = in.width > 0 ? in.width : 1024;
    const int height = in.height > 0 ? in.height : 1024;
    const int mult = k_latent_stride * k_patch_size;
    if ((width % mult) != 0 || (height % mult) != 0 || width <= 0 || height <= 0 || width > 4096 || height > 4096)
      throw parse::ValidationError(
          std::format("zimage: output {}x{} must be positive multiples of {}", width, height, mult), "size");

    const auto t_all_start = std::chrono::steady_clock::now();
    emit(fn, ctx, TELA_STAGE_ENCODE_START, 0, cfg_.steps);

    const std::string formatted = format_prompt(in.prompt);
    const std::vector<std::int32_t> ids = text_encoder::tokenizer(*text_enc_).encode(formatted);
    if (ids.empty() || static_cast<int>(ids.size()) > k_cap_len_max)
      throw parse::ValidationError(std::format("zimage: prompt tokenized to {} tokens (bounds 1..{})", ids.size(),
                                               k_cap_len_max),
                                   "prompt");
    text_encoder::TapBatch taps;
    taps.ids = ids;
    taps.tap_layers = std::span<const int>(&k_te_tap_layer, 1);
    taps.apply_final_norm_on_last = false;
    const std::vector<__nv_bfloat16> cap_feats = text_encoder::encode_taps(*text_enc_, taps, stream);
    const int cap_len = static_cast<int>(cap_feats.size()) / cap_dim_;
    if (cap_len <= 0 || static_cast<std::size_t>(cap_len) * cap_dim_ != cap_feats.size())
      throw parse::ValidationError("zimage: text encoder tap output length mismatch", "text-encoder");

    __nv_bfloat16* cap_dev = nullptr;
    const std::size_t cap_bytes = cap_feats.size() * sizeof(__nv_bfloat16);
    const auto guard_cap = [&] {
      if (cap_dev) {
        (void)cudaFree(cap_dev);
        cap_dev = nullptr;
      }
    };
    CUDA_CHECK(cudaMalloc(&cap_dev, cap_bytes));
    {
      PinnedUploader up("zimage_cap_upload");
      up.upload(cap_dev, cap_feats.data(), cap_bytes, stream);
      up.drain();
    }

    const Geometry g{height / k_latent_stride, width / k_latent_stride, cap_len};
    dit_.prepare(g, device_, stream);

    release_scratch();
    const std::size_t scratch_bytes = dit_.measure_render(g);
    CUDA_CHECK(cudaMalloc(&scratch_mem_, scratch_bytes));
    scratch_ = nn::Ctx::over(scratch_mem_, scratch_bytes, stream);
    dit_.embed_caption(scratch_, cap_dev, g, stream);
    peak_seen_ = scratch_.peak_bytes;

    emit(fn, ctx, TELA_STAGE_SAMPLE_START, 0, cfg_.steps);
    // Diagnostic knob (same pattern as TELA_ZIMAGE_QKV): HF base config declares
    // shift=6.0 while the working stable-diffusion.cpp integration samples this very
    // sheet with 3.0 — bisect empirically until env-dark default is settled.
    float shift = k_flow_shift;
    if (const char* shift_raw = std::getenv("TELA_ZIMAGE_SHIFT")) shift = static_cast<float>(std::atof(shift_raw));
    const std::vector<float> sigmas = flow_sigmas(cfg_.steps, shift);
    const int lh = g.latent_h;
    const int lw = g.latent_w;
    const std::size_t z_count = std::size_t(k_latent_channels) * lh * lw;
    float* z_dev = nullptr;
    float* v_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&z_dev, z_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v_dev, z_count * sizeof(float)));
    const auto guard_z = [&] {
      if (z_dev) {
        (void)cudaFree(z_dev);
        z_dev = nullptr;
      }
      if (v_dev) {
        (void)cudaFree(v_dev);
        v_dev = nullptr;
      }
    };
    const std::uint64_t seed = in.seed != 0 ? in.seed : 0x5eed'abcd'0000ull;
    ops::fill_normal_philox(z_dev, z_count, seed, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // TEMP DIAGNOSTIC: env-gated per-step numeric trace of the
    // sampling trajectory. Remove or keep env-dark; never changes default behaviour.
    const bool dbg_stats = std::getenv("TELA_ZIMAGE_DEBUG_STATS") != nullptr;
    auto dump_stats = [&](const char* tag, const float* dev_ptr, std::size_t n) {
      if (!dbg_stats) return;
      std::vector<float> host(n);
      CUDA_CHECK(cudaMemcpy(host.data(), dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
      double s = 0, s2 = 0, mn = 1e30, mx = -1e30;
      std::size_t nan_ct = 0;
      for (float f : host) {
        if (std::isnan(f)) { ++nan_ct; continue; }
        s += f; s2 += double(f) * f;
        if (f < mn) mn = f;
        if (f > mx) mx = f;
      }
      const std::size_t okc = n - nan_ct;
      const double mean = okc ? s / okc : 0.0;
      const double var = okc ? std::max(0.0, s2 / okc - mean * mean) : 0.0;
      std::fprintf(stderr, "[zdiag] %s n=%zu mean=%.6g std=%.6g min=%.6g max=%.6g nan=%zu\n", tag, n, mean,
                   std::sqrt(var), mn == 1e30 ? 0.0 : mn, mx == -1e30 ? 0.0 : mx, nan_ct);
    };
    dump_stats("z_init", z_dev, z_count);

    std::vector<double> step_ms;
    step_ms.reserve(static_cast<std::size_t>(cfg_.steps));
    for (int i = 0; i < cfg_.steps; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      StepArgs args;
      args.z_chw_dev = z_dev;
      args.t_value = (1.0f - sigmas[static_cast<std::size_t>(i)]) * k_t_scale;
      args.v_chw_out_dev = v_dev;
      if (dbg_stats)
        std::fprintf(stderr, "[zdiag] step=%d sigma=%.6g->%.6g t_value=%.4g\n", i, sigmas[i], sigmas[i + 1],
                     args.t_value);
      dit_.run_step(scratch_, g, args, stream);
      // Sign algebra vs the reference: official sets noise_pred = -model_out and
      // steps with dt = sigma_next - sigma_current (< 0), i.e.
      //   prev = z + dt*(-v) = z + (sigma_i - sigma_{i+1}) * v .
      // So the RAW DiT output combines with a POSITIVE delta here; the two negations
      // cancel. (An earlier edit flipped this once as a spurious "missing negation" —
      // it reversed the ODE and changed the artifact signature without fixing anything.)
      const float delta = sigmas[static_cast<std::size_t>(i)] - sigmas[static_cast<std::size_t>(i) + 1];
      ops::euler_step_f32(z_dev, v_dev, delta, z_count, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (dbg_stats) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "v_step%d", i);
        dump_stats(tag, v_dev, z_count);
        std::snprintf(tag, sizeof(tag), "z_after%d", i);
        dump_stats(tag, z_dev, z_count);
      }
      step_ms.push_back(engine::elapsed_ms(t0));
      emit(fn, ctx, TELA_STAGE_STEP_X0, i, cfg_.steps);
    }
    if (!scratch_.is_measuring()) peak_seen_ = std::max(peak_seen_, scratch_.peak_bytes);

    std::vector<float> z_host(z_count);
    CUDA_CHECK(cudaMemcpy(z_host.data(), z_dev, z_count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float& v : z_host) v = v / k_vae_scaling_factor + k_vae_shift_factor;
    guard_z();
    guard_cap();

    emit(fn, ctx, TELA_STAGE_DECODE_START, cfg_.steps, cfg_.steps);
    const auto t_dec = std::chrono::steady_clock::now();
    std::vector<std::uint8_t> rgb =
        vae_.decode(z_host.data(), lh, lw, flux2_vae::AutoEncoder::decode_working_bytes(height, width, 128), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double decode_ms = engine::elapsed_ms(t_dec);
    emit(fn, ctx, TELA_STAGE_DECODE_DONE, cfg_.steps, cfg_.steps);

    engine::RenderResult out;
    out.frames = std::move(rgb);
    out.frame_count = 1;
    out.width = width;
    out.height = height;
    out.sample_ms = engine::elapsed_ms(t_all_start) - decode_ms;
    out.decode_ms = decode_ms;
    out.step_ms = std::move(step_ms);
    out.peak_bytes = peak_seen_;
    emit(fn, ctx, TELA_STAGE_DONE, cfg_.steps, cfg_.steps);
    return out;
  }

  void free_vram(cudaStream_t stream) override {
    gpu::DeviceGuard dg(device_);
    stream_ = stream;
    release_impl();
  }

  void release_vram(cudaStream_t stream) noexcept override {
    try {
      free_vram(stream);
    } catch (...) {
    }
  }

 private:
  void emit(tela_progress_fn fn, void* ctx, tela_stage stage, int step, int steps) const {
    engine::ProgressMeta meta;
    meta.quant = "bf16";
    engine::emit_progress(fn, ctx, stage, step, steps, 0, 0, 0, 0, 1, meta);
  }

  void release_scratch() {
    if (scratch_mem_) {
      (void)cudaFree(scratch_mem_);
      scratch_mem_ = nullptr;
    }
    scratch_ = nn::Ctx{};
  }

  void release_impl() {
    release_scratch();
    if (stream_) dit_.release_vram(stream_);
    if (stream_) vae_.release_decoder();
    text_enc_.reset();
    ready_ = false;
  }

  int device_ = 0;
  cudaStream_t stream_ = nullptr;
  tela_progress_fn progress_fn_ = nullptr;
  void* progress_ctx_ = nullptr;
  bool ready_ = false;
  std::string model_name_ = "zimage";
  ArchConfig arch_{};
  Options cfg_{};
  int cap_dim_ = k_cap_feat_dim;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text_enc_;
  flux2_vae::AutoEncoder vae_;
  ZImageDit dit_;
  nn::Ctx scratch_{};
  void* scratch_mem_ = nullptr;
  std::size_t peak_seen_ = 0;
};

engine::Family family() {
  engine::Family f{};
  f.name = "zimage";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> {
    return std::unique_ptr<engine::Pipeline>(new tela::models::zimage::ZImagePipeline());
  };
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}
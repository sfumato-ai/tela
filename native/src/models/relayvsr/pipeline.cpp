#include "models/relayvsr/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/common/fit.h"
#include "models/common/vram.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/flash_vae.h"
#include "models/relayvsr/kernels/ops.h"
#include "models/relayvsr/options.h"
#include "models/relayvsr/schedule.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::models::relayvsr {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) noexcept {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void emit_progress(h3_progress_fn fn, void* ctx, h3_stage stage, int step = 0, int steps = 0, int block = 0,
                   int blocks = 0, int width = 0, int height = 0, int frames = 0) noexcept {
  if (!fn) return;
  h3_progress_event ev{};
  ev.stage = stage;
  ev.step = step;
  ev.steps = steps;
  ev.block = block;
  ev.blocks = blocks;
  ev.width = width;
  ev.height = height;
  ev.frames = frames;
  fn(ctx, &ev);
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path vae_path;
  fs::path spill_dir;
  ArchConfig arch{};
  linear::Format target_format = linear::Format::int8;
  Options opts{};
  std::size_t vram_budget_bytes = 0;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool is_oneshot = false;
};

class RelayVsrPipeline final : public engine::Pipeline {
 public:
  RelayVsrPipeline() = default;
  ~RelayVsrPipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec ms;
    ms.family = "relayvsr";
    ms.total_blocks = arch_.depth;
    ms.spatial_multiple = 16;
    ms.latent_channels = arch_.in_channels;
    ms.default_fps = 0.f;
    ms.supports_video = true;
    ms.supports_audio = false;
    ms.requires_prompt = false;
    ms.is_upscaler = true;
    ms.supports_image = true;
    return ms;
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "relayvsr";
    m.model = ckpt_path_.empty() ? "relayvsr" : ckpt_path_.filename().string();
    m.quant = (target_format_ == linear::Format::int8) ? "int8" : "bf16";
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, h3_progress_fn fn,
                 void* ctx) override {
    (void)profile;
    (void)fn;
    (void)ctx;

    ConfigurePlan plan;
    plan.device = base.device;
    plan.ckpt_path = base.checkpoint;
    plan.opts = parse(base);
    plan.spill_dir = base.has_explicit_spill_dir ? base.spill_dir : parse::default_spill_dir();
    plan.vram_budget_bytes = base.vram_budget_bytes;
    plan.cuda_graph = base.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.is_oneshot = base.is_oneshot;

    if (plan.ckpt_path.empty()) throw parse::ValidationError("relayvsr: checkpoint path is empty", "upscaler");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt) throw parse::ValidationError(plan.ckpt_path.string() + ": not a RelayVSR checkpoint", "upscaler");
    plan.arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan.arch, plan.opts);

    if (plan.opts.scale && std::fabs(*plan.opts.scale - float(plan.arch.upscale_factor)) > 1e-3f) {
      throw parse::ValidationError(
          "relayvsr: requested scale x" + std::to_string(*plan.opts.scale) +
              " does not match checkpoint upscale_factor x" + std::to_string(plan.arch.upscale_factor),
          "upscaler");
    }

    plan.vae_path = resolve_vae_path(base, plan.opts, plan.arch.upscale_factor);
    if (plan.vae_path.empty()) {
      throw parse::ValidationError("relayvsr: Flash VAE not found (pass :vae=<path>)", "upscaler");
    }
    const Safetensors vae_st(plan.vae_path);
    (void)probe_flash_config(vae_st, plan.arch.upscale_factor);

    if (configured_ && plan.device == device_ && plan.ckpt_path == ckpt_path_ && plan.vae_path == vae_path_ &&
        plan.arch == arch_ && plan.target_format == target_format_) {
      plan.action = (plan.vram_budget_bytes == vram_budget_bytes_) ? WeightAction::keep : WeightAction::rebudget;
    } else {
      plan.action = WeightAction::reload;
    }

    gpu::DeviceGuard dg(plan.device);
    if (plan.action == WeightAction::keep) {
      opts_ = plan.opts;
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      spill_dir_ = plan.spill_dir;
      return;
    }
    if (plan.action == WeightAction::rebudget) {
      if (dit_.is_loaded()) dit_.rebudget(plan.vram_budget_bytes, stream);
      vram_budget_bytes_ = plan.vram_budget_bytes;
      opts_ = plan.opts;
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      spill_dir_ = plan.spill_dir;
      return;
    }

    release_vram_impl();
    configured_ = false;
    bool committed = false;
    ScopeGuard rollback([&] {
      if (!committed) {
        release_vram_impl();
        configured_ = false;
      }
    });

    device_ = plan.device;
    dit_.set_device(device_);
    vae_.set_device(device_);
    dit_.set_cancel_flag(cancel_flag_);
    vae_.set_cancel_flag(cancel_flag_);

    const std::size_t usable = vram::usable_bytes_or_fallback(device_, 0, plan.vram_budget_bytes);
    const std::size_t elem_bytes = (plan.target_format == linear::Format::int8) ? 1u : 2u;
    const std::size_t per_blk =
        (8u * std::size_t(plan.arch.dim) * plan.arch.dim + 2u * std::size_t(plan.arch.dim) * plan.arch.ffn_dim) *
        elem_bytes;
    const std::size_t est_dit_bytes = std::size_t(plan.arch.depth) * per_blk + (std::size_t(600) << 20);
    const bool eager_dit = !plan.is_oneshot && usable >= est_dit_bytes + (std::size_t(1024) << 20);
    if (eager_dit) {
      dit_.load(dit_st, plan.arch, plan.target_format, plan.vram_budget_bytes, plan.spill_dir, stream);
    }

    ckpt_path_ = std::move(plan.ckpt_path);
    vae_path_ = std::move(plan.vae_path);
    spill_dir_ = std::move(plan.spill_dir);
    arch_ = plan.arch;
    target_format_ = plan.target_format;
    opts_ = plan.opts;
    vram_budget_bytes_ = plan.vram_budget_bytes;
    cuda_graph_ = plan.cuda_graph;
    is_oneshot_ = plan.is_oneshot;
    configured_ = true;
    committed = true;
  }

  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override {
    if (!configured_) throw std::runtime_error("relayvsr: pipeline is not configured");
    gpu::DeviceGuard dg(device_);
    check_cancelled();

    const std::uint8_t* src_rgb = nullptr;
    int t_in = 0, h_in = 0, w_in = 0;
    float in_fps = 0.f;
    if (in.guide && in.guide_frames > 0 && in.guide_width > 0 && in.guide_height > 0) {
      src_rgb = in.guide;
      t_in = in.guide_frames;
      h_in = in.guide_height;
      w_in = in.guide_width;
      in_fps = in.guide_fps;
    } else if (in.sheet && in.sheet_width > 0 && in.sheet_height > 0) {
      src_rgb = in.sheet;
      t_in = 1;
      h_in = in.sheet_height;
      w_in = in.sheet_width;
    } else {
      throw parse::ValidationError("relayvsr: requires -i / --ref <image|video> input");
    }

    const int native_h = h_in * arch_.upscale_factor;
    const int native_w = w_in * arch_.upscale_factor;
    const int req_h = (in.height > 0) ? in.height : native_h;
    const int req_w = (in.width > 0) ? in.width : native_w;
    const int out_h = (t_in > 1) ? (req_h & ~1) : req_h;
    const int out_w = (t_in > 1) ? (req_w & ~1) : req_w;
    if (out_h < 2 || out_w < 2) throw parse::ValidationError("relayvsr: target dimensions must be at least 2x2");

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] {
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b)
        peak_vram = std::max(peak_vram, total_b - free_b);
    };

    emit_progress(fn, ctx, H3_STAGE_ENCODE_START, 0, 1, 0, arch_.depth, out_w, out_h, t_in);
    const auto t_enc0 = Clock::now();
    const std::vector<int> keyframes = relay_keyframes(t_in, opts_.interval);
    const int k_frames = int(keyframes.size());
    const auto [h_lat, w_lat] = relay_latent_size(h_in, w_in, arch_.latent_stride);

    const std::size_t in_frame_bytes = std::size_t(h_in) * w_in * 3;
    std::vector<std::uint8_t> kf_host(std::size_t(k_frames) * in_frame_bytes);
    for (int i = 0; i < k_frames; ++i) {
      std::memcpy(kf_host.data() + std::size_t(i) * in_frame_bytes,
                  src_rgb + std::size_t(keyframes[static_cast<std::size_t>(i)]) * in_frame_bytes, in_frame_bytes);
    }
    res.encode_ms = elapsed_ms(t_enc0);
    emit_progress(fn, ctx, H3_STAGE_ENCODE_DONE, 0, 1, 0, arch_.depth, out_w, out_h, t_in);

    check_cancelled();
    const auto t_samp0 = Clock::now();
    emit_progress(fn, ctx, H3_STAGE_SAMPLE_START, 0, 1, 0, arch_.depth, out_w, out_h, t_in);

    const bool tight_budget = (vram_budget_bytes_ > 0 && vram_budget_bytes_ <= (std::size_t(7) << 30)) || is_oneshot_;
    if (tight_budget && vae_.is_loaded()) vae_.release_vram();
    if (!dit_.is_loaded()) {
      auto dit_st = std::make_shared<const Safetensors>(ckpt_path_);
      dit_.load(std::move(dit_st), arch_, target_format_, vram_budget_bytes_, spill_dir_, stream);
    }
    const int streamed_blocks = arch_.depth - dit_.resident_blocks();

    const std::size_t z0_elems = std::size_t(k_frames) * h_lat * w_lat * arch_.out_channels;
    std::vector<__nv_bfloat16> z0_host(z0_elems);
    {
      Bump mb{};
      (void)mb.alloc<std::uint8_t>(kf_host.size());
      (void)mb.alloc<float>(z0_elems);
      (void)mb.alloc<__nv_bfloat16>(z0_elems);
      Arena io_arena;
      io_arena.resize(mb.bytes());
      Bump rb = Bump::over(io_arena.at(0), io_arena.capacity());
      auto* kf_dev = rb.alloc<std::uint8_t>(kf_host.size());
      float* x1_dev = rb.alloc<float>(z0_elems);
      auto* z0_dev = rb.alloc<__nv_bfloat16>(z0_elems);

      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(kf_dev, kf_host.data(), kf_host.size(), cudaMemcpyHostToDevice, stream));
      }
      const std::uint64_t seed = opts_.seed.value_or(in.seed);
      ops::fill_normal_f32(x1_dev, z0_elems, seed, stream);

      struct BlockCb {
        h3_progress_fn fn;
        void* ctx;
        int w, h, f;
      } bcb{fn, ctx, out_w, out_h, t_in};
      auto on_blk = [](void* raw, int blk, int tot) {
        auto* b = static_cast<BlockCb*>(raw);
        emit_progress(b->fn, b->ctx, H3_STAGE_BLOCK, 0, 1, blk, tot, b->w, b->h, b->f);
      };

      const auto t_step0 = Clock::now();
      dit_.forward(kf_dev, x1_dev, z0_dev, nullptr, k_frames, h_in, w_in, k_flow_timestep, cuda_graph_,
                   vram_budget_bytes_, stream, fn ? +on_blk : nullptr, &bcb);
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(z0_host.data(), z0_dev, z0_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                                   stream));
      }
      sample_peak();
      res.step_ms.push_back(elapsed_ms(t_step0));
      emit_progress(fn, ctx, H3_STAGE_STEP_X0, 0, 1, arch_.depth, arch_.depth, out_w, out_h, t_in);
    }

    if (tight_budget) {
      dit_.release_vram();
    } else if (vram::usable_bytes_or_fallback(device_, 0, vram_budget_bytes_) < (std::size_t(1) << 30)) {
      dit_.free_vram(stream);
    }
    res.sample_ms = elapsed_ms(t_samp0);

    check_cancelled();
    const auto t_dec0 = Clock::now();
    emit_progress(fn, ctx, H3_STAGE_DECODE_START, 1, 1, 0, arch_.depth, out_w, out_h, t_in);

    if (!vae_.is_loaded()) {
      const Safetensors vae_st(vae_path_);
      vae_.load(vae_st, arch_.upscale_factor, stream);
    }

    std::vector<std::uint8_t> native_out(std::size_t(t_in) * native_h * native_w * 3);
    vae_.decode(z0_host.data(), src_rgb, t_in, h_in, w_in, keyframes, opts_.detail, cuda_graph_, native_out.data(),
                stream);
    sample_peak();
    if (tight_budget) vae_.release_vram();

    if (out_h == native_h && out_w == native_w) {
      res.frames = std::move(native_out);
    } else {
      res.frames = h3::vae::fit_frames(native_out.data(), t_in, native_w, native_h, out_w, out_h);
    }

    res.decode_ms = elapsed_ms(t_dec0);
    res.frame_count = t_in;
    res.width = out_w;
    res.height = out_h;
    res.fps = in_fps;
    res.peak_bytes = peak_vram;

    perf::state().emit(streamed_blocks, arch_.depth, res.encode_ms, res.sample_ms, res.decode_ms,
                       elapsed_ms(t_total0));

    emit_progress(fn, ctx, H3_STAGE_DECODE_DONE, 1, 1, arch_.depth, arch_.depth, out_w, out_h, t_in);
    emit_progress(fn, ctx, H3_STAGE_DONE, 1, 1, arch_.depth, arch_.depth, out_w, out_h, t_in);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    gpu::DeviceGuard dg(device_);
    dit_.free_vram(stream);
    vae_.release_vram();
  }

  void release_vram(cudaStream_t stream) noexcept override {
    (void)stream;
    release_vram_impl();
  }

 private:
  void check_cancelled() const {
    if (cancel_flag_ && cancel_flag_->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
  }

  void release_vram_impl() noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    dit_.release_vram();
    vae_.release_vram();
  }

  int device_ = 0;
  bool configured_ = false;
  fs::path ckpt_path_;
  fs::path vae_path_;
  fs::path spill_dir_;
  ArchConfig arch_{};
  linear::Format target_format_ = linear::Format::int8;
  Options opts_{};
  std::size_t vram_budget_bytes_ = 0;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool is_oneshot_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  RelayDit dit_;
  RelayFlashVae vae_;
};

}

engine::Family family() {
  engine::Family f{};
  f.name = "relayvsr";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<RelayVsrPipeline>(); };
  f.quantize = nullptr;
  f.resolve_alias = &resolve_alias;
  return f;
}

}

#include "models/seedvr2/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/capacity_host.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/scope_guard.h"
#include "engine/media.h"
#include "engine/upscaler_lifecycle.h"
#include "gpu/memory_plan.h"
#include "gpu/pinned.h"
#include "gpu/profile.h"
#include "models/common/fit.h"
#include "models/common/sampler.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/dit.h"
#include "models/seedvr2/kernels/color_fix.h"
#include "models/seedvr2/kernels/ops.h"
#include "models/seedvr2/kernels/vae_ops.h"
#include "models/seedvr2/latents.h"
#include "models/seedvr2/options.h"
#include "models/seedvr2/vae.h"
#include "models/seedvr2/window.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

namespace upscaler = engine::upscaler;

std::size_t query_host_headroom() noexcept {
  const os::HostCapacity cap = cuda::refresh_host_capacity();
  const std::size_t reserve_base =
      cap.budget_cap_bytes > 0 ? std::min(cap.memory.total_bytes, cap.budget_cap_bytes) : cap.memory.total_bytes;
  const std::size_t reserve = os::host_reserve_bytes(reserve_base);
  std::size_t headroom = admission::available_ram_above_floor(&cuda::memory_ledger(), cap.memory, reserve);
  if (cap.budget_cap_bytes > 0) {
    headroom = std::min(headroom, vram::sat_sub(vram::sat_sub(cap.budget_cap_bytes, reserve),
                                                os::process_private_rss_bytes()));
  }
  return headroom;
}

class SeedVr2Pipeline final : public engine::Pipeline {
 public:
  SeedVr2Pipeline() = default;
  ~SeedVr2Pipeline() noexcept override { upscaler::release_stage_vram(state_.cfg.device, dit_, vae_, nullptr); }

  engine::ModelSpec spec() const override { return probe_model_spec(arch_); }

  engine::RenderMeta meta() const override { return upscaler::build_render_meta("seedvr2", state_); }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;

    upscaler::Config plan = upscaler::make_config(base, linear::Format::bf16);
    const Options plan_opts = parse(base);
    plan.vae_path = resolve_vae_path(base, plan_opts);

    if (plan.ckpt_path.empty()) throw parse::ValidationError("seedvr2: checkpoint path is empty", "upscaler");
    if (plan.vae_path.empty())
      throw parse::ValidationError("seedvr2: EMA VAE not found (pass :vae=<path>)", "upscaler");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt)
      throw parse::ValidationError(parse::utf8_from_path(plan.ckpt_path) + ": not a SeedVR2 checkpoint", "upscaler");
    const ArchConfig plan_arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan_arch, plan_opts);

    const Safetensors vae_st(plan.vae_path);
    if (!vae_st.has("encoder.conv_in.weight") || !vae_st.has("decoder.conv_out.weight"))
      throw parse::ValidationError(parse::utf8_from_path(plan.vae_path) + ": not a valid SeedVR2 EMA VAE checkpoint",
                                   "upscaler");

    const std::size_t elem_bytes = (plan.target_format == linear::Format::int8) ? 1u : 2u;
    const std::size_t mlp_mult = (plan_arch.mlp_kind == MlpKind::swiglu) ? 3u : 2u;
    const std::size_t per_blk =
        2u * (4u * std::size_t(plan_arch.dim) * plan_arch.dim +
              mlp_mult * std::size_t(plan_arch.dim) * plan_arch.mlp_hidden) *
        elem_bytes;
    const std::size_t eager_need = std::size_t(plan_arch.depth) * per_blk + (std::size_t(2048) << 20);
    upscaler::apply_configure(state_, arch_, opts_, dit_, vae_, cancel_flag_, dit_st, plan, plan_arch, plan_opts,
                              eager_need, profile, stream);
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    return upscale(in, {}, stream, fn, ctx);
  }

  engine::RenderResult render_stream(const tela_inputs& in, const engine::RenderIO& io, cudaStream_t stream,
                                     tela_progress_fn fn, void* ctx) override {
    return upscale(in, io, stream, fn, ctx);
  }

  void free_vram(cudaStream_t stream) override { upscaler::park_stage_vram(state_.cfg.device, dit_, vae_, stream); }

  void release_vram(cudaStream_t stream) noexcept override {
    upscaler::release_stage_vram(state_.cfg.device, dit_, vae_, stream);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.encoder_weight_bytes() + vae_.decoder_weight_bytes() + vae_.scratch_bytes();
  }

  engine::ResidencyStatus residency_status() const noexcept override { return upscaler::dit_residency_status(dit_); }

 private:
  engine::RenderResult upscale(const tela_inputs& in, const engine::RenderIO& io, cudaStream_t stream,
                               tela_progress_fn fn, void* ctx) {
    if (!state_.configured) throw std::runtime_error("seedvr2: pipeline is not configured");
    gpu::DeviceGuard dg(state_.cfg.device);
    throw_if_cancelled(cancel_flag_);

    const std::uint8_t* src_rgb = nullptr;
    int t_in = 0;
    int h_in = 0;
    int w_in = 0;
    float in_fps = 0.f;
    int fps_num = 0;
    int fps_den = 0;
    int init_frames_hint = 0;

    if (io.source != nullptr) {
      h_in = io.source->height();
      w_in = io.source->width();
      in_fps = static_cast<float>(io.source->fps());
      fps_num = io.source->fps_num();
      fps_den = io.source->fps_den();
      init_frames_hint = io.source->frame_count();
      if (h_in <= 0 || w_in <= 0) throw parse::ValidationError("seedvr2: invalid streaming source dimensions");
    } else {
      const engine::MediaInputView media = engine::require_media_input(in, "seedvr2");
      src_rgb = media.rgb;
      t_in = media.frames;
      h_in = media.height;
      w_in = media.width;
      in_fps = media.fps;
      init_frames_hint = t_in;
    }

    const auto [target_h, target_w] = upscaler::resolve_target_dims(
        in.height, in.width, std::max(2, static_cast<int>(std::llround(double(h_in) * opts_.scale))),
        std::max(2, static_cast<int>(std::llround(double(w_in) * opts_.scale))), "seedvr2");
    const auto [h_pad, w_pad] = pad_spatial_dims(target_h, target_w, 16);
    const int h_lat = h_pad / 8;
    const int w_lat = w_pad / 8;

    const int progress_frames_hint = std::max(1, init_frames_hint);
    const auto [init_out_h, init_out_w] = upscaler::round_output_dims(target_h, target_w, progress_frames_hint, "seedvr2");

    const std::size_t init_headroom = query_host_headroom();
    const int init_t_lat = (init_frames_hint > 0) ? ((pad_temporal_frames(init_frames_hint) - 1) / 4 + 1) : 0;
    const StreamBudgetPlan init_plan = plan_stream_budget(StreamBudgetInput{
        .t_lat = init_t_lat,
        .t_out = init_frames_hint,
        .h_pad = h_pad,
        .w_pad = w_pad,
        .target_h = target_h,
        .target_w = target_w,
        .out_h = init_out_h,
        .out_w = init_out_w,
        .channels = k_latent_channels,
        .headroom_bytes = init_headroom,
        .is_tiled_decode = false,
        .is_streamed_sink = (io.sink != nullptr),
    });
    gpu::require_host_memory(init_plan.peak_host_bytes, "seedvr2 streaming pipeline");

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] { peak_vram = std::max(peak_vram, engine::current_vram_used_bytes(state_.cfg.device)); };

    engine::ProgressMeta pm =
        upscaler::make_progress_meta(state_, dit_.is_loaded() ? dit_.resident_blocks() : arch_.depth, arch_.depth);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, opts_.steps, 0, arch_.depth, init_out_w, init_out_h,
                  progress_frames_hint, pm);

    std::optional<engine::MemoryFrameSource> mem_src;
    engine::FrameSource* active_src =
        upscaler::source_or_memory(io.source, mem_src, src_rgb, t_in, w_in, h_in, double(in_fps), fps_num, fps_den);
    const bool need_input_resize = (w_in != target_w || h_in != target_h);
    const std::size_t in_frame_bytes = os::checked_rgb_bytes(1, h_in, w_in);
    const std::size_t target_frame_bytes = os::checked_rgb_bytes(1, target_h, target_w);

    const Safetensors vae_st(state_.cfg.vae_path);
    const std::size_t enc_need = vram::sat_add(vae_st.total_bytes(), std::size_t(1) << 30);
    upscaler::evict_or_park_dit_for_vae(dit_, state_, enc_need, stream);
    if (vae_.has_decoder() &&
        (state_.cfg.is_oneshot || vram::usable_bytes(state_.cfg.device, 0, state_.cfg.vram_budget_bytes) < enc_need)) {
      vae_.release_decoder();
    }

    LatentStore z_cond(k_latent_channels, h_lat, w_lat, init_plan.latent_ram_budget_bytes / 2, state_.cfg.spill_dir);
    const auto t_enc0 = Clock::now();
    {
      bool enc_phase_ok = false;
      ScopeGuard enc_vae_guard([&] {
        gpu::drain_teardown(stream);
        if (!enc_phase_ok || state_.cfg.is_oneshot ||
            vram::usable_bytes(state_.cfg.device, 0, state_.cfg.vram_budget_bytes) <
                vram::sat_add(dit_.host_bytes(), std::size_t(512) << 20)) {
          vae_.release_vram();
        } else {
          vae_.release_encoder();
          vae_.release_scratch();
        }
      });

      vae_.load_encoder(vae_st, stream);
      std::vector<std::uint8_t> raw_batch;
      auto read_resized_batch = [&](int max_frames, std::uint8_t* dst_rgb) -> int {
        if (!need_input_resize) {
          int got = 0;
          while (got < max_frames) {
            throw_if_cancelled(cancel_flag_);
            if (!active_src->read_frame(dst_rgb + std::size_t(got) * target_frame_bytes)) break;
            ++got;
          }
          return got;
        }
        raw_batch.resize(std::size_t(max_frames) * in_frame_bytes);
        int got = 0;
        while (got < max_frames) {
          throw_if_cancelled(cancel_flag_);
          if (!active_src->read_frame(raw_batch.data() + std::size_t(got) * in_frame_bytes)) break;
          ++got;
        }
        if (got <= 0) return 0;
        const std::vector<std::uint8_t> fitted =
            tela::vae::fit_frames(raw_batch.data(), got, w_in, h_in, target_w, target_h);
        std::memcpy(dst_rgb, fitted.data(), std::size_t(got) * target_frame_bytes);
        return got;
      };
      auto reset_source = [&] { active_src->reset(); };

      bool enc_tiled = false;
      t_in = vae_.encode(
          EncodeStreamConfig{
              .frame_count_hint = init_frames_hint,
              .height = target_h,
              .width = target_w,
              .tile_px = opts_.tile_size,
              .tile_overlap_px = opts_.tile_overlap,
              .vram_budget_bytes = state_.cfg.vram_budget_bytes,
              .latent_ram_budget_bytes = init_plan.latent_ram_budget_bytes / 2,
              .spill_dir = state_.cfg.spill_dir,
          },
          read_resized_batch, reset_source, z_cond, stream, &enc_tiled);
      sample_peak();
      enc_phase_ok = true;
    }

    if (t_in <= 0) throw parse::ValidationError("seedvr2: input video has 0 frames");
    const int t_lat = z_cond.frame_count();
    TELA_CHECK(t_lat == (pad_temporal_frames(t_in) - 1) / 4 + 1, "seedvr2: encoded latent frame count mismatch");

    const auto [out_h, out_w] = upscaler::round_output_dims(target_h, target_w, t_in, "seedvr2");
    const std::size_t out_bytes = os::checked_rgb_bytes(t_in, out_h, out_w);
    if (io.sink == nullptr) {
      gpu::require_host_memory(out_bytes, "seedvr2 output frames");
    }

    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    pm.stage_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    throw_if_cancelled(cancel_flag_);
    if (upscaler::ensure_dit_loaded(dit_, state_, arch_, res.restore_ms, stream)) sample_peak();
    pm.resident_blocks = dit_.resident_blocks();
    const int streamed_blocks = arch_.depth - dit_.resident_blocks();

    const auto t_samp0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    const std::size_t dit_headroom = query_host_headroom();
    const StreamBudgetPlan dit_plan = plan_stream_budget(StreamBudgetInput{
        .t_lat = t_lat,
        .t_out = t_in,
        .h_pad = h_pad,
        .w_pad = w_pad,
        .target_h = target_h,
        .target_w = target_w,
        .out_h = out_h,
        .out_w = out_w,
        .channels = k_latent_channels,
        .headroom_bytes = dit_headroom,
        .is_tiled_decode = false,
        .is_streamed_sink = (io.sink != nullptr),
    });

    const std::size_t dit_avail = vram::usable_bytes(state_.cfg.device, 0, state_.cfg.vram_budget_bytes);
    const int eff_batch =
        (opts_.batch_frames > 0)
            ? opts_.batch_frames
            : plan_auto_batch_frames(t_lat, h_lat, w_lat, arch_.dim, dit_avail, dit_plan.dit_chunk_host_budget_bytes);
    int eff_overlap = 0;
    const std::vector<TemporalChunk> chunks =
        make_temporal_chunks(t_lat, eff_batch, opts_.temporal_overlap, eff_overlap);
    if (chunks.size() > 1) {
      const std::string msg = std::format("SeedVR2 DiT split {} latent frames into {} temporal chunks (overlap={})",
                                          t_lat, chunks.size(), eff_overlap);
      perf::state().note("seedvr2_temporal_chunked", msg.c_str());
    }

    const std::uint64_t base_seed = opts_.seed.value_or(in.seed);
    const std::size_t hw_l = std::size_t(h_lat) * w_lat;
    LatentStore z_merged(k_latent_channels, h_lat, w_lat, dit_plan.latent_ram_budget_bytes / 2, state_.cfg.spill_dir);
    OverlapTail overlap_tail(k_latent_channels, h_lat, w_lat, eff_overlap);
    auto emit_merged_frame = [&](const float* frame_chw) { z_merged.append_frame_chw(frame_chw); };

    {
      Arena chunk_arena;
      gpu::StreamSyncGuard chunk_arena_sync(stream);
      std::vector<float> cond_host;
      std::vector<float> chunk_out;
      for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
        throw_if_cancelled(cancel_flag_);
        const TemporalChunk& ch = chunks[ci];
        const std::size_t chunk_elems = std::size_t(k_latent_channels) * ch.len * hw_l;
        const bool do_cfg = (opts_.cfg > 1.0f);
        Bump cb{};
        (void)cb.alloc<float>(chunk_elems);
        (void)cb.alloc<float>(chunk_elems);
        (void)cb.alloc<float>(chunk_elems);
        if (do_cfg) (void)cb.alloc<float>(chunk_elems);
        chunk_arena.resize(cb.bytes());

        Bump rb = Bump::over(chunk_arena.at(0), chunk_arena.capacity());
        float* x_dev = rb.alloc<float>(chunk_elems);
        float* cond_dev = rb.alloc<float>(chunk_elems);
        float* v_dev = rb.alloc<float>(chunk_elems);
        float* v_neg_dev = do_cfg ? rb.alloc<float>(chunk_elems) : nullptr;

        cond_host.resize(chunk_elems);
        z_cond.read_chunk_cthw(ch.start, ch.len, cond_host.data());
        {
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(cond_dev, cond_host.data(), chunk_elems * sizeof(float), cudaMemcpyHostToDevice,
                                     stream));
        }

        ops::fill_normal(x_dev, chunk_elems, base_seed + ci, opts_.noise_scale, stream);

        const int steps = std::max(1, opts_.steps);
        for (int k = 0; k < steps; ++k) {
          throw_if_cancelled(cancel_flag_);
          const auto t_step0 = Clock::now();
          const float sigma = float(steps - k) / float(steps);
          const float sigma_next = float(steps - k - 1) / float(steps);
          const float dt = sigma_next - sigma;

          upscaler::BlockProgress bcb{fn, ctx, k, steps, out_w, out_h, t_in, &pm, stream};

          int same_len_chunks = 0;
          for (const TemporalChunk& other : chunks) same_len_chunks += (other.len == ch.len) ? 1 : 0;
          const int shape_calls = same_len_chunks * steps * (do_cfg ? 2 : 1);
          dit_.forward(x_dev, cond_dev, v_dev, ch.len, h_lat, w_lat, sigma * 1000.0f, false, state_.cfg.cuda_graph,
                       state_.cfg.vram_budget_bytes, stream, fn ? &upscaler::BlockProgress::on_block : nullptr, &bcb,
                       shape_calls);
          if (do_cfg) {
            dit_.forward(x_dev, cond_dev, v_neg_dev, ch.len, h_lat, w_lat, sigma * 1000.0f, true, state_.cfg.cuda_graph,
                         state_.cfg.vram_budget_bytes, stream, nullptr, nullptr, shape_calls);
            model::steps::cfg_combine(v_dev, v_neg_dev, opts_.cfg, chunk_elems, stream);
          }
          model::steps::linear(x_dev, v_dev, nullptr, nullptr, nullptr, chunk_elems, {1.0f, dt, 0.f, 0.f, 0.f}, stream);
          gpu::sync_download(stream);
          sample_peak();
          const double step_elapsed = elapsed_ms(t_step0);
          res.step_ms.push_back(step_elapsed);
          pm.dit_ms = (pm.dit_ms < 0.0 ? 0.0 : pm.dit_ms) + step_elapsed;
          pm.stage_ms = step_elapsed;
          emit_progress(fn, ctx, TELA_STAGE_STEP_X0, k, steps, arch_.depth, arch_.depth, out_w, out_h, t_in, pm);
        }

        chunk_out.resize(chunk_elems);
        {
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(chunk_out.data(), x_dev, chunk_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                     stream));
        }

        const int next_start = (ci + 1 < chunks.size()) ? chunks[ci + 1].start : (ch.start + ch.len);
        overlap_tail.push(ch, chunk_out.data(), next_start, emit_merged_frame);
      }
      overlap_tail.finish(emit_merged_frame);
      TELA_CHECK(overlap_tail.buffered_frames() == 0, "seedvr2: overlap tail not drained");
      chunk_arena_sync.dismiss();
    }
    z_cond.clear();
    TELA_CHECK(z_merged.frame_count() == t_lat, "seedvr2: merged latent frame count mismatch");

    res.sample_ms = elapsed_ms(t_samp0);
    pm.dit_ms = res.sample_ms;

    const std::size_t dec_need = vram::sat_add(vae_st.total_bytes(), std::size_t(1536) << 20);
    upscaler::evict_or_park_dit_for_vae(dit_, state_, dec_need, stream);

    throw_if_cancelled(cancel_flag_);
    const auto t_dec0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, opts_.steps, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    std::optional<engine::MemoryFrameSink> mem_sink;
    engine::FrameSink* active_sink = upscaler::sink_or_memory(io.sink, mem_sink);
    const double eff_fps = double(in_fps > 0.f ? in_fps : 24.f);

    {
      bool dec_phase_ok = false;
      ScopeGuard dec_vae_guard([&] {
        gpu::drain_teardown(stream);
        if (!dec_phase_ok || state_.cfg.is_oneshot) {
          vae_.release_vram();
        } else {
          vae_.release_scratch();
        }
      });

      vae_.load_decoder(vae_st, stream);

      active_sink->open(out_w, out_h, t_in, eff_fps, {}, fps_num, fps_den);
      const bool use_gpu_sink = active_sink->supports_gpu_frame();
      const bool do_color_fix = (opts_.color_fix != ColorFixKind::off);

      const std::size_t target_frame_elems = std::size_t(target_h) * target_w * 3u;
      const std::size_t out_frame_bytes = std::size_t(out_h) * out_w * 3u;
      const std::size_t content_bytes = target_frame_elems * sizeof(float);
      const std::size_t cf_ws = do_color_fix ? color_fix::workspace_bytes(target_h, target_w, opts_.color_fix) : 0u;

      Bump cf_m{};
      (void)cf_m.alloc<float>(target_frame_elems);
      (void)cf_m.alloc<std::uint8_t>(out_frame_bytes);
      if (do_color_fix) {
        (void)cf_m.alloc<float>(target_frame_elems);
        (void)cf_m.alloc<float>(target_frame_elems);
        (void)cf_m.alloc<std::uint8_t>(target_frame_elems);
        if (cf_ws > 0) (void)cf_m.alloc<std::byte>(cf_ws);
      }

      int frames_emitted = 0;
      {
        Arena cf_arena;
        cf_arena.resize(cf_m.bytes());

        Bump cf_b = Bump::over(cf_arena.at(0), cf_arena.capacity());
        float* content_dev = cf_b.alloc<float>(target_frame_elems);
        auto* u8_dev = cf_b.alloc<std::uint8_t>(out_frame_bytes);
        float* style_dev = do_color_fix ? cf_b.alloc<float>(target_frame_elems) : nullptr;
        float* fixed_dev = do_color_fix ? cf_b.alloc<float>(target_frame_elems) : nullptr;
        auto* style_u8_dev = do_color_fix ? cf_b.alloc<std::uint8_t>(target_frame_elems) : nullptr;
        void* ws_dev = (do_color_fix && cf_ws > 0) ? cf_b.alloc<std::byte>(cf_ws) : nullptr;

        const std::size_t content_slot = round_up(content_bytes, std::size_t(256));
        const std::size_t style_slot = do_color_fix ? round_up(target_frame_elems, std::size_t(256)) : 0u;
        const std::size_t out_slot = use_gpu_sink ? 0u : round_up(out_frame_bytes, std::size_t(256));
        const std::size_t cf_stage_bytes = content_slot + style_slot + out_slot;
        std::unique_ptr<Pinned> cf_stage =
            gpu::pin_or_unpinned(cf_stage_bytes, os::host_pin_headroom_bytes(), "seedvr2_cf_stage");
        gpu::StreamSyncGuard cf_sync(stream);

        auto* content_pin = reinterpret_cast<float*>(cf_stage->data());
        auto* style_u8_pin = do_color_fix ? reinterpret_cast<std::uint8_t*>(cf_stage->data() + content_slot) : nullptr;
        auto* out_u8_pin =
            use_gpu_sink ? nullptr : reinterpret_cast<std::uint8_t*>(cf_stage->data() + content_slot + style_slot);

        std::vector<std::uint8_t> raw_ref_frame;
        if (do_color_fix) {
          active_src->reset();
          if (need_input_resize) raw_ref_frame.resize(in_frame_bytes);
        }

        gpu::Event h2d_done = gpu::Event::create();
        bool h2d_pending = false;

        auto read_merged_latents = [&](int lat_start, int lat_count, float* dst_cthw) {
          z_merged.read_chunk_cthw(lat_start, lat_count, dst_cthw);
        };

        auto on_decoded_frame = [&](int frame_idx, const DecodedFrameView& view) {
          throw_if_cancelled(cancel_flag_);
          TELA_CHECK(frame_idx == frames_emitted && frame_idx < t_in, "seedvr2: decoded frame index out of order");
          if (h2d_pending) {
            gpu::sync_stage(h2d_done);
            h2d_pending = false;
          }

          const float* content_gpu_ptr = nullptr;
          bool did_h2d = false;
          if (view.is_device) {
            content_gpu_ptr = view.rgb;
          } else {
            if (view.row_stride_pixels == view.width) {
              std::memcpy(content_pin, view.rgb, content_bytes);
            } else {
              const std::size_t row_elems = std::size_t(view.width) * 3u;
              const std::size_t stride_elems = std::size_t(view.row_stride_pixels) * 3u;
              for (int y = 0; y < view.height; ++y) {
                std::memcpy(content_pin + std::size_t(y) * row_elems, view.rgb + std::size_t(y) * stride_elems,
                            row_elems * sizeof(float));
              }
            }
            CUDA_CHECK(cudaMemcpyAsync(content_dev, content_pin, content_bytes, cudaMemcpyHostToDevice, stream));
            content_gpu_ptr = content_dev;
            did_h2d = true;
          }

          const float* final_f32_dev = content_gpu_ptr;
          if (do_color_fix) {
            if (!need_input_resize) {
              if (!active_src->read_frame(style_u8_pin)) {
                throw std::runtime_error("seedvr2: Pass-3 source ended early (expected " + std::to_string(t_in) +
                                         " frames, got " + std::to_string(frame_idx) + ")");
              }
            } else {
              if (!active_src->read_frame(raw_ref_frame.data())) {
                throw std::runtime_error("seedvr2: Pass-3 source ended early (expected " + std::to_string(t_in) +
                                         " frames, got " + std::to_string(frame_idx) + ")");
              }
              const std::vector<std::uint8_t> fitted =
                  tela::vae::fit_frames(raw_ref_frame.data(), 1, w_in, h_in, target_w, target_h);
              std::memcpy(style_u8_pin, fitted.data(), target_frame_elems);
            }
            CUDA_CHECK(cudaMemcpyAsync(style_u8_dev, style_u8_pin, target_frame_elems, cudaMemcpyHostToDevice, stream));
            did_h2d = true;
            if (use_gpu_sink) {
              h2d_done.record(stream);
              h2d_pending = true;
            }
            vae_ops::rgb_u8_to_f32_norm(style_u8_dev, style_dev, target_frame_elems, stream);
            color_fix::apply(content_gpu_ptr, style_dev, fixed_dev, ws_dev, cf_ws, target_h, target_w, opts_.color_fix,
                             stream);
            final_f32_dev = fixed_dev;
          } else if (did_h2d && use_gpu_sink) {
            h2d_done.record(stream);
            h2d_pending = true;
          }

          vae_ops::f32_to_rgb_u8(final_f32_dev, u8_dev, 1, target_h, target_w, out_h, out_w, stream);

          if (use_gpu_sink) {
            active_sink->write_frame_gpu(engine::GpuFrameView{
                reinterpret_cast<std::uintptr_t>(u8_dev),
                out_w,
                out_h,
                out_w * 3,
                state_.cfg.device,
                stream,
            });
          } else {
            CUDA_CHECK(cudaMemcpyAsync(out_u8_pin, u8_dev, out_frame_bytes, cudaMemcpyDeviceToHost, stream));
            gpu::sync_download(stream);
            active_sink->write_frame(out_u8_pin);
          }
          ++frames_emitted;
        };

        const std::size_t dec_headroom = query_host_headroom();
        bool dec_tiled = false;
        vae_.decode(
            DecodeStreamConfig{
                .t_lat = t_lat,
                .h_lat = h_lat,
                .w_lat = w_lat,
                .t_out = t_in,
                .target_h = target_h,
                .target_w = target_w,
                .tile_px = opts_.tile_size,
                .tile_overlap_px = opts_.tile_overlap,
                .vram_budget_bytes = state_.cfg.vram_budget_bytes,
                .host_headroom_bytes = dec_headroom,
                .is_streamed_sink = (io.sink != nullptr),
            },
            read_merged_latents, on_decoded_frame, stream, &dec_tiled);
      }

      TELA_CHECK(frames_emitted == t_in, "seedvr2: decoded frame count mismatch (expected " + std::to_string(t_in) +
                                             ", got " + std::to_string(frames_emitted) + ")");
      sample_peak();
      dec_phase_ok = true;
    }

    z_merged.clear();
    upscaler::finish_stream_output(io.source, io.sink, active_sink, mem_sink, res);
    upscaler::finalize_render(res, pm, fn, ctx, t_total0, t_dec0, opts_.steps, arch_.depth, streamed_blocks, state_.cc,
                              out_w, out_h, t_in, in_fps, peak_vram);
    return res;
  }

  upscaler::RuntimeState state_{};
  ArchConfig arch_{};
  Options opts_{};
  const std::atomic<bool>* cancel_flag_ = nullptr;
  SeedVr2Dit dit_;
  SeedVr2Vae vae_;
};

}

engine::Family family() {
  engine::Family f{};
  f.name = "seedvr2";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<SeedVr2Pipeline>(); };
  f.quantize = nullptr;
  f.resolve_alias = &resolve_alias;
  return f;
}

}

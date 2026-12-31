#include "models/magi2/sampling.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/os.h"
#include "core/ring.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/vram_plan.h"
#include "plan/cache.h"
#include "plan/plan.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <utility>

namespace tela::models::magi2 {

void run_sampling_loop(const SamplingRequest& req, Arena& scratch_arena,
                       FunctionRef<void(const VelocityEval&)> eval_velocity,
                       FunctionRef<void(int step, int steps, double step_ms)> on_step, cudaStream_t stream) {
  TELA_CHECK(static_cast<bool>(eval_velocity), "magi2 sampler: eval_velocity callback is null");
  TELA_CHECK(req.sched.video_ts.size() >= 2u && req.sched.audio_ts.size() == req.sched.video_ts.size(),
             "magi2 sampler: invalid dual-shift schedule");
  TELA_CHECK(req.vid_channels > 0 && req.vid_spatial > 0, "magi2 sampler: vid_channels and vid_spatial must be positive");
  if (req.aud_spatial > 0u) {
    TELA_CHECK(req.aud_channels > 0, "magi2 sampler: aud_channels must be positive when audio is active");
  }
  const std::size_t vid_elems = checked::mul(static_cast<std::size_t>(req.vid_channels), req.vid_spatial);
  const std::size_t aud_elems =
      (req.aud_spatial > 0u) ? checked::mul(static_cast<std::size_t>(req.aud_channels), req.aud_spatial) : 0u;
  TELA_CHECK(vid_elems > 0u && req.d_vid != nullptr, "magi2 sampler: video latent buffer required");
  if (aud_elems > 0u) TELA_CHECK(req.d_aud != nullptr, "magi2 sampler: audio latent buffer required");
  if (req.d_mask_vid != nullptr) TELA_CHECK(req.d_clean_vid != nullptr, "magi2 sampler: video mask requires clean");
  if (req.d_mask_aud != nullptr) TELA_CHECK(req.d_clean_aud != nullptr, "magi2 sampler: audio mask requires clean");

  const model::Sampler sampler = req.sampler;
  const model::GuidanceConfig& gcfg = req.guidance;
  const int steps = static_cast<int>(req.sched.video_ts.size()) - 1;
  TELA_CHECK(req.start_step >= 0 && req.start_step < steps, "magi2 sampler: start_step out of range");
  const bool need_cfg = req.cfg_scale > 1.0f;
  const bool need_slg = gcfg.has_slg();
  const bool need_uncond = need_cfg;
  const bool need_saved = (need_cfg && gcfg.cfg_norm_strength > 0.0f) || need_slg;
  const bool need_apg_mom = need_cfg && gcfg.mode == model::CfgMode::apg && gcfg.apg_momentum != 0.0f;
  TELA_CHECK(!(req.start_step > 0 && need_apg_mom),
             "magi2 sampler: resume is unsupported when stateful APG momentum (apg_momentum != 0) is active");
  const int hist_count = model::history_count(sampler);
  const bool need_hist = hist_count > 0;
  const bool need_hist2 = hist_count > 1;
  TELA_CHECK(!(req.start_step > 0 && need_hist2),
             "magi2 sampler: resume is unsupported for 2-history samplers (unipc)");
  const bool need_sub = model::stage_count(sampler) > 1;
  const bool need_g_scratch = need_cfg || need_slg;
  const bool use_tea = (req.step_cache.step_cache == plan::StepCache::tea);
  const bool use_taylor = (req.step_cache.step_cache == plan::StepCache::taylor);
  const bool step_cache_active = use_tea || use_taylor;

  const std::size_t vb = vid_elems * sizeof(float);
  const std::size_t ab = aud_elems * sizeof(float);
  const SamplerArenaLayout lay = plan_sampler_arena(SamplerArenaSpec{
      .vid_elems = vid_elems,
      .aud_elems = aud_elems,
      .sampler = sampler,
      .cfg_scale = req.cfg_scale,
      .guidance = gcfg,
      .step_cache = req.step_cache.step_cache,
  });
  scratch_arena.ensure(lay.total_bytes);

  auto ptr_f32 = [&](std::size_t at, std::size_t bytes) -> float* {
    return bytes > 0u ? reinterpret_cast<float*>(scratch_arena.at(at)) : nullptr;
  };
  auto* d_x0_v = ptr_f32(lay.x0_v, vb);
  auto* d_x0_a = ptr_f32(lay.x0_a, ab);
  auto* d_uncond_v = need_uncond ? ptr_f32(lay.uncond_v, vb) : nullptr;
  auto* d_uncond_a = need_uncond ? ptr_f32(lay.uncond_a, ab) : nullptr;
  auto* d_slg_v = need_slg ? ptr_f32(lay.slg_v, vb) : nullptr;
  auto* d_slg_a = need_slg ? ptr_f32(lay.slg_a, ab) : nullptr;
  auto* d_saved_v = need_saved ? ptr_f32(lay.saved_v, vb) : nullptr;
  auto* d_saved_a = need_saved ? ptr_f32(lay.saved_a, ab) : nullptr;
  auto* d_prev_v = need_hist ? ptr_f32(lay.prev_v, vb) : nullptr;
  auto* d_prev_a = need_hist ? ptr_f32(lay.prev_a, ab) : nullptr;
  auto* d_prev2_v = need_hist2 ? ptr_f32(lay.prev2_v, vb) : nullptr;
  auto* d_prev2_a = need_hist2 ? ptr_f32(lay.prev2_a, ab) : nullptr;
  auto* d_mid_x_v = need_sub ? ptr_f32(lay.mid_x_v, vb) : nullptr;
  auto* d_mid_x_a = need_sub ? ptr_f32(lay.mid_x_a, ab) : nullptr;
  auto* d_mid_d_v = need_sub ? ptr_f32(lay.mid_d_v, vb) : nullptr;
  auto* d_mid_d_a = need_sub ? ptr_f32(lay.mid_d_a, ab) : nullptr;
  auto* sc_prev_v = step_cache_active ? ptr_f32(lay.sc_prev_v, vb) : nullptr;
  auto* sc_prev_a = step_cache_active ? ptr_f32(lay.sc_prev_a, ab) : nullptr;
  auto* sc_prev2_v = use_taylor ? ptr_f32(lay.sc_prev2_v, vb) : nullptr;
  auto* sc_prev2_a = use_taylor ? ptr_f32(lay.sc_prev2_a, ab) : nullptr;
  auto* sc_sums_dev = step_cache_active ? reinterpret_cast<double*>(scratch_arena.at(lay.sc_sums)) : nullptr;
  auto* sc_bad_dev = step_cache_active ? reinterpret_cast<std::int32_t*>(scratch_arena.at(lay.sc_bad_flag)) : nullptr;

  model::guidance::Workspace ws_v{};
  model::guidance::Workspace ws_a{};
  if (need_g_scratch) {
    ws_v.scratch = reinterpret_cast<double*>(scratch_arena.at(lay.g_scratch_v));
    ws_a.scratch = reinterpret_cast<double*>(scratch_arena.at(lay.g_scratch_a));
  }
  if (need_apg_mom) {
    ws_v.apg_momentum = ptr_f32(lay.mom_v, vb);
    ws_a.apg_momentum = ptr_f32(lay.mom_a, ab);
  }

  const bool video_active_for_guidance = !req.video_all_locked && vid_elems > 0u;
  const bool audio_active_for_guidance = !req.audio_all_locked && aud_elems > 0u;
  const std::array<model::guidance::StreamLayout, 1> vid_stream = {{
      {.offset = 0u,
       .count = vid_elems,
       .channels = req.vid_channels,
       .spatial = req.vid_spatial,
       .channels_last = false},
  }};
  const std::array<model::guidance::StreamLayout, 1> aud_stream = {{
      {.offset = 0u,
       .count = aud_elems,
       .channels = req.aud_channels,
       .spatial = req.aud_spatial,
       .channels_last = true},
  }};

  auto rehold_locked = [&](float* v_buf, float* a_buf) {
    if (req.d_mask_vid != nullptr && v_buf != nullptr) {
      model::steps::mask_output(req.d_clean_vid, req.d_mask_vid, v_buf, vid_elems, stream);
    }
    if (req.d_mask_aud != nullptr && a_buf != nullptr && aud_elems > 0u) {
      model::steps::mask_output(req.d_clean_aud, req.d_mask_aud, a_buf, aud_elems, stream);
    }
  };

  if (req.mix_initial_latent && req.start_step == 0) {
    if (req.d_init_vid != nullptr && !req.video_all_locked) {
      const float s0_v = req.sched.video_ts[0];
      model::steps::linear(req.d_vid, req.d_init_vid, nullptr, nullptr, nullptr, vid_elems,
                           {.c_x = s0_v, .w0 = 1.0f - s0_v}, stream);
    }
    if (req.d_init_aud != nullptr && aud_elems > 0u && !req.audio_all_locked) {
      const float s0_a = req.sched.audio_ts[0];
      model::steps::linear(req.d_aud, req.d_init_aud, nullptr, nullptr, nullptr, aud_elems,
                           {.c_x = s0_a, .w0 = 1.0f - s0_a}, stream);
    }
  }
  rehold_locked(req.d_vid, req.d_aud);

  auto check_cancel = [&] {
    if ((req.cancel_flag != nullptr && req.cancel_flag->load(std::memory_order_acquire)) ||
        (req.observer != nullptr && req.observer->should_cancel())) {
      throw model::CancelledError("cancelled");
    }
  };

  auto eval_branch_x0 = [&](const float* x_v, const float* x_a, float sigma_v, float sigma_a, int step_idx,
                            bool is_substep, EvalBranch branch, std::uint64_t skip_mask, float* out_v, float* out_a) {
    const VelocityEval ev{
        .x_vid = x_v,
        .x_aud = x_a,
        .v_vid_out = out_v,
        .v_aud_out = out_a,
        .sigma_v = sigma_v,
        .sigma_a = sigma_a,
        .step = step_idx,
        .steps = steps,
        .is_substep = is_substep,
        .branch = branch,
        .skip_layer_mask = skip_mask,
    };
    eval_velocity(ev);
    model::steps::velocity_to_x0(x_v, out_v, req.d_clean_vid, req.d_mask_vid, vid_elems, sigma_v, stream);
    if (aud_elems > 0u) {
      model::steps::velocity_to_x0(x_a, out_a, req.d_clean_aud, req.d_mask_aud, aud_elems, sigma_a, stream);
    }
  };

  auto eval_x0 = [&](const float* x_v, const float* x_a, float sigma_v, float sigma_a, int step_idx, bool is_substep,
                     bool first_eval, float* out_v, float* out_a) {
    const bool slg_on = gcfg.slg_active(sigma_v, req.video_shift);
    const EvalPassKind pass = pick_eval_pass(req.cfg_scale, slg_on);
    switch (pass) {
      case EvalPassKind::cond_only:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::cond, 0u, out_v, out_a);
        break;
      case EvalPassKind::cond_and_uncond: {
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::cond, 0u, out_v, out_a);
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::uncond, 0u, d_uncond_v,
                       d_uncond_a);
        float* const save_v = (gcfg.cfg_norm_strength > 0.0f) ? d_saved_v : nullptr;
        float* const save_a = (gcfg.cfg_norm_strength > 0.0f) ? d_saved_a : nullptr;
        if (video_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_v, out_v, d_uncond_v, save_v, req.cfg_scale, first_eval,
                                              vid_stream, ws_v, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_a, out_a, d_uncond_a, save_a, req.cfg_scale, first_eval,
                                              aud_stream, ws_a, stream);
        }
        rehold_locked(out_v, out_a);
        break;
      }
      case EvalPassKind::cond_and_slg:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::cond, 0u, out_v, out_a);
        if (video_active_for_guidance) {
          CUDA_CHECK(cudaMemcpyAsync(d_saved_v, out_v, vb, cudaMemcpyDeviceToDevice, stream));
        }
        if (audio_active_for_guidance) {
          CUDA_CHECK(cudaMemcpyAsync(d_saved_a, out_a, ab, cudaMemcpyDeviceToDevice, stream));
        }
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::slg, gcfg.slg_block_mask, d_slg_v,
                       d_slg_a);
        if (video_active_for_guidance) {
          model::guidance::slg_combine(d_saved_v, d_slg_v, out_v, gcfg.slg_scale, gcfg.slg_rescale, 0u, vid_elems,
                                       ws_v.scratch, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::slg_combine(d_saved_a, d_slg_a, out_a, gcfg.slg_scale, gcfg.slg_rescale, 0u, aud_elems,
                                       ws_a.scratch, stream);
        }
        rehold_locked(out_v, out_a);
        break;
      case EvalPassKind::cond_uncond_slg:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::cond, 0u, out_v, out_a);
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::uncond, 0u, d_uncond_v,
                       d_uncond_a);
        if (video_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_v, out_v, d_uncond_v, d_saved_v, req.cfg_scale, first_eval,
                                              vid_stream, ws_v, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_a, out_a, d_uncond_a, d_saved_a, req.cfg_scale, first_eval,
                                              aud_stream, ws_a, stream);
        }
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, step_idx, is_substep, EvalBranch::slg, gcfg.slg_block_mask, d_slg_v,
                       d_slg_a);
        if (video_active_for_guidance) {
          model::guidance::slg_combine(d_saved_v, d_slg_v, out_v, gcfg.slg_scale, gcfg.slg_rescale, 0u, vid_elems,
                                       ws_v.scratch, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::slg_combine(d_saved_a, d_slg_a, out_a, gcfg.slg_scale, gcfg.slg_rescale, 0u, aud_elems,
                                       ws_a.scratch, stream);
        }
        rehold_locked(out_v, out_a);
        break;
    }
  };

  std::unique_ptr<Pinned> sc_stage_pin;
  if (step_cache_active) sc_stage_pin = try_pin(k_vram_align_bytes, os::host_pin_headroom_bytes());
  const bool sc_check_audio = audio_active_for_guidance;
  bool sc_have_prev = false;
  bool sc_have_prev2 = false;
  bool sc_have_metric = false;
  bool sc_pending_metric = false;
  bool sc_pending_finite = false;
  int sc_consec_skips = 0;
  float sc_last_v_l1 = 0.0f;
  float sc_last_a_l1 = 0.0f;
  double sc_h_sums[4] = {};

  int hist_len = 0;
  bool first_eval = (req.start_step == 0);
  if (req.start_step > 0 && need_hist) {
    TELA_CHECK(req.d_init_prev_vid != nullptr, "magi2 sampler: dpmpp_2m resume requires prev_x0_video");
    CUDA_CHECK(cudaMemcpyAsync(d_prev_v, req.d_init_prev_vid, vb, cudaMemcpyDeviceToDevice, stream));
    if (aud_elems > 0u) {
      TELA_CHECK(req.d_init_prev_aud != nullptr, "magi2 sampler: dpmpp_2m resume requires prev_x0_audio");
      CUDA_CHECK(cudaMemcpyAsync(d_prev_a, req.d_init_prev_aud, ab, cudaMemcpyDeviceToDevice, stream));
    }
    hist_len = 1;
  }

  for (int step = req.start_step; step < steps; ++step) {
    check_cancel();
    const auto ts0 = std::chrono::steady_clock::now();

    const float sv = req.sched.video_ts[static_cast<std::size_t>(step)];
    const float sa = req.sched.audio_ts[static_cast<std::size_t>(step)];
    const bool skip_step =
        step_cache_active &&
        plan::should_skip_step(req.step_cache, step, steps, sc_last_v_l1, sc_have_metric, sc_have_prev2,
                               sc_consec_skips, sc_last_a_l1,
                               sc_check_audio ? plan::AudioSkipMode::all_runs : plan::AudioSkipMode::off);

    if (skip_step) {
      if (use_tea) {
        CUDA_CHECK(cudaMemcpyAsync(d_x0_v, sc_prev_v, vb, cudaMemcpyDeviceToDevice, stream));
        if (aud_elems > 0u) CUDA_CHECK(cudaMemcpyAsync(d_x0_a, sc_prev_a, ab, cudaMemcpyDeviceToDevice, stream));
      } else {
        plan::forecast_x0_gpu(sc_prev_v, sc_prev2_v, d_x0_v, vid_elems, req.step_cache.taylor_alpha, stream);
        if (aud_elems > 0u) {
          plan::forecast_x0_gpu(sc_prev_a, sc_prev2_a, d_x0_a, aud_elems, req.step_cache.taylor_alpha, stream);
        }
      }
      rehold_locked(d_x0_v, d_x0_a);
      ++sc_consec_skips;

      const bool sub_v = model::has_substep(sampler, req.sched.video_ts, step);
      const bool sub_a = (aud_elems > 0u) && model::has_substep(sampler, req.sched.audio_ts, step);
      const model::StepCoeffs cv = model::step_coeffs(sampler, req.sched.video_ts, step, req.video_shift);
      model::steps::linear(req.d_vid, d_x0_v, sub_v ? d_x0_v : (hist_len >= 1 ? d_prev_v : nullptr),
                           sub_v ? nullptr : (hist_len >= 2 ? d_prev2_v : nullptr), nullptr, vid_elems, cv, stream);
      if (aud_elems > 0u) {
        const model::StepCoeffs ca = model::step_coeffs(sampler, req.sched.audio_ts, step, req.audio_shift);
        model::steps::linear(req.d_aud, d_x0_a, sub_a ? d_x0_a : (hist_len >= 1 ? d_prev_a : nullptr),
                             sub_a ? nullptr : (hist_len >= 2 ? d_prev2_a : nullptr), nullptr, aud_elems, ca, stream);
      }
    } else {
      eval_x0(req.d_vid, req.d_aud, sv, sa, step, false, first_eval, d_x0_v, d_x0_a);
      first_eval = false;
      sc_consec_skips = 0;

      if (step_cache_active) {
        CUDA_CHECK(cudaMemsetAsync(sc_bad_dev, 0, sizeof(std::int32_t), stream));
        tela::magi2::ops::check_all_finite_f32(d_x0_v, vid_elems, sc_bad_dev, stream);
        if (aud_elems > 0u) tela::magi2::ops::check_all_finite_f32(d_x0_a, aud_elems, sc_bad_dev, stream);
        sc_pending_finite = true;
        if (sc_have_prev) {
          plan::rel_l1_accum_gpu(d_x0_v, sc_prev_v, vid_elems, sc_sums_dev, stream);
          if (sc_check_audio) {
            plan::rel_l1_accum_gpu(d_x0_a, sc_prev_a, aud_elems, sc_sums_dev + 2, stream);
          }
          sc_pending_metric = true;
          if (use_taylor) {
            std::swap(sc_prev_v, sc_prev2_v);
            std::swap(sc_prev_a, sc_prev2_a);
            sc_have_prev2 = true;
          }
        } else {
          sc_have_prev = true;
        }
        CUDA_CHECK(cudaMemcpyAsync(sc_prev_v, d_x0_v, vb, cudaMemcpyDeviceToDevice, stream));
        if (aud_elems > 0u) CUDA_CHECK(cudaMemcpyAsync(sc_prev_a, d_x0_a, ab, cudaMemcpyDeviceToDevice, stream));
      }

      const bool sub_v = model::has_substep(sampler, req.sched.video_ts, step);
      const bool sub_a = (aud_elems > 0u) && model::has_substep(sampler, req.sched.audio_ts, step);
      if (sub_v || sub_a) {
        const float sm_v = sub_v ? model::substep_sigma(sampler, req.sched.video_ts, step) : sv;
        const float sm_a = sub_a ? model::substep_sigma(sampler, req.sched.audio_ts, step) : sa;
        CUDA_CHECK(cudaMemcpyAsync(d_mid_x_v, req.d_vid, vb, cudaMemcpyDeviceToDevice, stream));
        if (sub_v) {
          const model::StepCoeffs sc_v = model::substep_coeffs(sampler, req.sched.video_ts, step);
          model::steps::linear(d_mid_x_v, d_x0_v, nullptr, nullptr, nullptr, vid_elems, sc_v, stream);
        }
        if (aud_elems > 0u) {
          CUDA_CHECK(cudaMemcpyAsync(d_mid_x_a, req.d_aud, ab, cudaMemcpyDeviceToDevice, stream));
          if (sub_a) {
            const model::StepCoeffs sc_a = model::substep_coeffs(sampler, req.sched.audio_ts, step);
            model::steps::linear(d_mid_x_a, d_x0_a, nullptr, nullptr, nullptr, aud_elems, sc_a, stream);
          }
        }
        rehold_locked(d_mid_x_v, d_mid_x_a);

        eval_x0(d_mid_x_v, d_mid_x_a, sm_v, sm_a, step, true, false, d_mid_d_v, d_mid_d_a);

        const model::StepCoeffs cv = model::step_coeffs(sampler, req.sched.video_ts, step, req.video_shift);
        model::steps::linear(req.d_vid, sub_v ? d_mid_d_v : d_x0_v, sub_v ? d_x0_v : nullptr, nullptr, nullptr,
                             vid_elems, cv, stream);
        if (aud_elems > 0u) {
          const model::StepCoeffs ca = model::step_coeffs(sampler, req.sched.audio_ts, step, req.audio_shift);
          model::steps::linear(req.d_aud, sub_a ? d_mid_d_a : d_x0_a, sub_a ? d_x0_a : nullptr, nullptr, nullptr,
                               aud_elems, ca, stream);
        }
      } else {
        const model::StepCoeffs cv = model::step_coeffs(sampler, req.sched.video_ts, step, req.video_shift);
        model::steps::linear(req.d_vid, d_x0_v, hist_len >= 1 ? d_prev_v : nullptr,
                             hist_len >= 2 ? d_prev2_v : nullptr, nullptr, vid_elems, cv, stream);
        if (aud_elems > 0u) {
          const model::StepCoeffs ca = model::step_coeffs(sampler, req.sched.audio_ts, step, req.audio_shift);
          model::steps::linear(req.d_aud, d_x0_a, hist_len >= 1 ? d_prev_a : nullptr,
                               hist_len >= 2 ? d_prev2_a : nullptr, nullptr, aud_elems, ca, stream);
        }
      }
    }

    rehold_locked(req.d_vid, req.d_aud);

    if (need_hist && step + 1 < steps) {
      if (need_hist2) {
        std::swap(d_prev_v, d_prev2_v);
        if (aud_elems > 0u) std::swap(d_prev_a, d_prev2_a);
      }
      CUDA_CHECK(cudaMemcpyAsync(d_prev_v, d_x0_v, vb, cudaMemcpyDeviceToDevice, stream));
      if (aud_elems > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(d_prev_a, d_x0_a, ab, cudaMemcpyDeviceToDevice, stream));
      }
      hist_len = std::min(hist_len + 1, hist_count);
    }

    if (sc_pending_metric || sc_pending_finite) {
      constexpr std::size_t k_bad_pin_off = 4u * sizeof(double);
      const std::size_t sc_bytes = (sc_check_audio ? 4u : 2u) * sizeof(double);
      std::int32_t bad_flag = 0;
      std::byte* pin_base = (sc_stage_pin && sc_stage_pin->data() != nullptr) ? sc_stage_pin->data() : nullptr;
      if (sc_pending_metric) {
        void* dst = pin_base ? static_cast<void*>(pin_base) : static_cast<void*>(sc_h_sums);
        CUDA_CHECK(cudaMemcpyAsync(dst, sc_sums_dev, sc_bytes, cudaMemcpyDeviceToHost, stream));
      }
      if (sc_pending_finite) {
        void* dst = pin_base ? static_cast<void*>(pin_base + k_bad_pin_off) : static_cast<void*>(&bad_flag);
        CUDA_CHECK(cudaMemcpyAsync(dst, sc_bad_dev, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
      }
      gpu::sync_download(stream);
      if (sc_pending_finite) {
        if (pin_base != nullptr) std::memcpy(&bad_flag, pin_base + k_bad_pin_off, sizeof(std::int32_t));
        sc_pending_finite = false;
        TELA_CHECK(bad_flag == 0,
                   "magi2 sampler: non-finite x0 before step_cache update at step " + std::to_string(step));
      }
      if (sc_pending_metric) {
        if (pin_base != nullptr) std::memcpy(sc_h_sums, pin_base, sc_bytes);
        sc_last_v_l1 = static_cast<float>(sc_h_sums[0] / (sc_h_sums[1] + 1e-8));
        if (sc_check_audio) sc_last_a_l1 = static_cast<float>(sc_h_sums[2] / (sc_h_sums[3] + 1e-8));
        sc_have_metric = true;
        sc_pending_metric = false;
      }
    } else if (on_step || req.observer != nullptr) {
      gpu::sync_setup(stream);
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    if (step_cache_active) {
      if (skip_step) {
        log("step_cache",
            use_tea ? std::format("step={}/{} mode=tea action=skip rel_l1={:.4f} thresh={:.4f} ms={:.2f}", step,
                                  steps, sc_last_v_l1, req.step_cache.tea_threshold, ms)
                    : std::format("step={}/{} mode=taylor action=forecast alpha={:.3f} ms={:.2f}", step, steps,
                                  req.step_cache.taylor_alpha, ms));
      } else if (sc_have_metric && step + 1 < steps) {
        log("step_cache",
            std::format("step={}/{} mode={} action=compute v_l1={:.4f} a_l1={:.4f} thresh={:.4f} ms={:.1f}", step,
                        steps, use_tea ? "tea" : "taylor", sc_last_v_l1, sc_last_a_l1, req.step_cache.tea_threshold,
                        ms));
      }
    }
    if (on_step) on_step(step, steps, ms);

    if (req.observer != nullptr) {
      const model::StepEvent ev{
          .step = step + 1,
          .total_steps = steps,
          .video_x0 = d_x0_v,
          .audio_x0 = (aud_elems > 0u) ? d_x0_a : nullptr,
          .video_xt = req.d_vid,
          .audio_xt = (aud_elems > 0u) ? req.d_aud : nullptr,
          .prev_x0_video = (need_hist && hist_len >= 1) ? d_prev_v : nullptr,
          .prev_x0_audio = (need_hist && hist_len >= 1 && aud_elems > 0u) ? d_prev_a : nullptr,
          .channels = req.vid_channels,
          .video_t = req.video_t,
          .video_h = req.video_h,
          .video_w = req.video_w,
          .audio_t = static_cast<int>(req.aud_spatial),
          .audio_channels = req.aud_channels,
          .sigma = sv,
          .sigma_audio = sa,
          .step_ms = ms,
          .is_device = true,
          .audio_channels_last = true,
          .cuda_stream = stream,
      };
      switch (req.observer->on_step_x0(ev)) {
        case model::StepAction::continue_:
          break;
        case model::StepAction::early_stop:
          CUDA_CHECK(cudaMemcpyAsync(req.d_vid, d_x0_v, vb, cudaMemcpyDeviceToDevice, stream));
          if (aud_elems > 0u) {
            CUDA_CHECK(cudaMemcpyAsync(req.d_aud, d_x0_a, ab, cudaMemcpyDeviceToDevice, stream));
          }
          rehold_locked(req.d_vid, req.d_aud);
          return;
        case model::StepAction::abort:
          throw model::CancelledError("render aborted by observer");
      }
    }
  }
}

}  // namespace tela::models::magi2

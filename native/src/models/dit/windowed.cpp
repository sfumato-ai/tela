// Overlapping MultiDiffusion windowed rendering: per-step O(1)-VRAM window evaluation, double-buffered pinned H2D/D2H,
// pyramid blending, and global LCM/Euler stepping.
#include "models/dit/sampler_internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/embed/embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace h3::model {

namespace {

// Slice [C=24, total_t, H, W] -> [24, win_t, H, W] starting at begin_t.
void slice_video_window(const float* src, int total_t, int hw, int begin_t, int win_t, float* dst) {
  const std::size_t frame_f = std::size_t(hw);
  const std::size_t win_ch_f = std::size_t(win_t) * frame_f;
  const std::size_t tot_ch_f = std::size_t(total_t) * frame_f;
  for (int c = 0; c < latent_channels; ++c) {
    const float* from = src + std::size_t(c) * tot_ch_f + std::size_t(begin_t) * frame_f;
    std::memcpy(dst + std::size_t(c) * win_ch_f, from, win_ch_f * sizeof(float));
  }
}

// Slice [32, 2, total_t] -> [32, 2, win_t] starting at begin_t.
void slice_audio_window(const float* src, int total_t, int begin_t, int win_t, float* dst) {
  if (win_t <= 0) return;
  constexpr int lanes = audio_in * audio_streams;
  for (int lane = 0; lane < lanes; ++lane) {
    std::memcpy(dst + std::size_t(lane) * win_t, src + std::size_t(lane) * total_t + begin_t,
                std::size_t(win_t) * sizeof(float));
  }
}

void accum_video_window(const float* win, int win_t, int hw, int begin_t, std::span<const float> weights,
                        float* acc, int total_t) {
  const std::size_t frame_f = std::size_t(hw);
  const std::size_t win_ch_f = std::size_t(win_t) * frame_f;
  const std::size_t tot_ch_f = std::size_t(total_t) * frame_f;
  for (int c = 0; c < latent_channels; ++c) {
    const float* src_c = win + std::size_t(c) * win_ch_f;
    float* dst_c = acc + std::size_t(c) * tot_ch_f;
    for (int j = 0; j < win_t; ++j) {
      const float wt = weights[j];
      const float* src_f = src_c + std::size_t(j) * frame_f;
      float* dst_f = dst_c + std::size_t(begin_t + j) * frame_f;
      for (std::size_t i = 0; i < frame_f; ++i) dst_f[i] += wt * src_f[i];
    }
  }
}

void accum_audio_window(const float* win, int win_t, int begin_t, std::span<const float> weights,
                        float* acc, int total_t) {
  if (win_t <= 0) return;
  constexpr int lanes = audio_in * audio_streams;
  for (int lane = 0; lane < lanes; ++lane) {
    const float* src = win + std::size_t(lane) * win_t;
    float* dst = acc + std::size_t(lane) * total_t + begin_t;
    for (int j = 0; j < win_t; ++j) dst[j] += weights[j] * src[j];
  }
}

double overlap_rel_l1(const float* prev_win, int prev_begin, int prev_len,
                      const float* curr_win, int curr_begin, int curr_len, int hw) {
  const int ov_begin = std::max(prev_begin, curr_begin);
  const int ov_end = std::min(prev_begin + prev_len, curr_begin + curr_len);
  if (ov_end <= ov_begin) return 0.0;
  const int ov_len = ov_end - ov_begin;
  const int prev_off = ov_begin - prev_begin;
  const int curr_off = ov_begin - curr_begin;
  const std::size_t frame_f = std::size_t(hw);
  double diff = 0.0, mag = 0.0;
  for (int c = 0; c < latent_channels; ++c) {
    const float* a_c = prev_win + (std::size_t(c) * prev_len + prev_off) * frame_f;
    const float* b_c = curr_win + (std::size_t(c) * curr_len + curr_off) * frame_f;
    const std::size_t n = std::size_t(ov_len) * frame_f;
    for (std::size_t i = 0; i < n; ++i) {
      diff += std::abs(double(a_c[i]) - double(b_c[i]));
      mag += 0.5 * (std::abs(double(a_c[i])) + std::abs(double(b_c[i])));
    }
  }
  return mag > 1e-12 ? diff / mag : 0.0;
}

// Non-FMA float32 blend matching sampler.cu's __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)).
float blend_f32(float a, float p, float b, float q) {
  const volatile float t0 = a * p;
  const volatile float t1 = b * q;
  return float(t0) + float(t1);
}

std::size_t shared_prefix_len(const std::vector<float>& ref, std::span<const ContextWindow> windows,
                              const std::vector<float>& (*pick)(const ContextWindow&)) {
  std::size_t shared = ref.size();
  for (std::size_t wi = 1; wi < windows.size(); ++wi) {
    const auto& cur = pick(windows[wi]);
    std::size_t k = 0;
    while (k < shared && cur[k] == ref[k]) ++k;
    shared = k;
  }
  return shared;
}

}  // namespace

Request make_window_request(const Request& base, const ContextWindow& win) {
  Request r;
  r.layout = win.layout;
  r.text = win.text.empty() ? base.text : win.text;
  r.cond_video = win.cond_video;
  r.cond_audio = win.cond_audio;
  r.visual_aug = base.visual_aug;
  r.audio_aug = base.audio_aug;
  r.video_t = win.video_len;
  r.video_h = base.video_h;
  r.video_w = base.video_w;
  r.audio_t = win.audio_len;
  r.audio_scale = base.audio_scale;
  const std::size_t v_floats = std::size_t(latent_channels) * r.video_t * r.video_h * r.video_w;
  const std::size_t a_floats = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.video.assign(v_floats, 0.f);
  r.audio.assign(a_floats, 0.f);
  r.noise_video.assign(v_floats, 0.f);
  r.noise_audio.assign(a_floats, 0.f);
  r.clean_video.assign(v_floats, 0.f);
  r.clean_audio.assign(a_floats, 0.f);
  const bool audio_forced = !base.mask_audio.empty() && detail::is_all(base.mask_audio, 0.f);
  if (audio_forced) {
    r.mask_audio.assign(a_floats, 0.f);
  } else if (win.pin_audio_t > 0 && win.pin_audio_t < r.audio_t) {
    r.mask_audio.assign(a_floats, 1.f);
    for (int lane = 0; lane < audio_in * audio_streams; ++lane)
      std::fill_n(r.mask_audio.data() + std::size_t(lane) * r.audio_t, win.pin_audio_t, 0.f);
  } else if (!base.mask_audio.empty()) {
    r.mask_audio.assign(a_floats, 1.f);
  }
  if (win.pin_video_t > 0 && win.pin_video_t < r.video_t) {
    const std::size_t hw = std::size_t(r.video_h) * r.video_w;
    r.mask_video.assign(v_floats, 1.f);
    for (int c = 0; c < latent_channels; ++c)
      for (int t = 0; t < win.pin_video_t; ++t)
        std::fill_n(r.mask_video.data() + (std::size_t(c) * r.video_t + t) * hw, hw, 0.f);
  } else if (!base.mask_video.empty()) {
    r.mask_video.assign(v_floats, 1.f);
  }
  r.sigmas = base.sigmas;
  r.sampler = base.sampler;
  r.shift_video = base.shift_video;
  r.shift_audio = base.shift_audio;
  return r;
}

Request make_window_request(const Request& base, std::span<const ContextWindow> windows) {
  if (windows.empty()) throw std::runtime_error("sampler: make_window_request requires at least one window");
  std::size_t best = 0;
  int max_pin_v = 0, max_pin_a = 0;
  for (std::size_t i = 0; i < windows.size(); ++i) {
    if (windows[i].layout.rows > windows[best].layout.rows) best = i;
    max_pin_v = std::max(max_pin_v, windows[i].pin_video_t);
    max_pin_a = std::max(max_pin_a, windows[i].pin_audio_t);
  }
  ContextWindow tmpl = windows[best];
  if (max_pin_v > 0 && tmpl.pin_video_t == 0) tmpl.pin_video_t = std::min(max_pin_v, std::max(0, tmpl.video_len - 1));
  if (max_pin_a > 0 && tmpl.pin_audio_t == 0) tmpl.pin_audio_t = std::min(max_pin_a, std::max(0, tmpl.audio_len - 1));
  return make_window_request(base, tmpl);
}

Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream) {
  using detail::upload;
  if (windows.empty()) throw std::runtime_error("sampler: render_windowed requires at least one window");
  if (base.cfg_scale > 1.0f)
    throw std::runtime_error("sampler: render_windowed does not support CFG (--cfg > 1.0); use --cfg 1.0 or increase --window-frames");
  if (!base.dwd_adapter.empty())
    throw std::runtime_error("sampler: render_windowed does not support --dwd-adapter; disable --dwd-adapter or increase --window-frames");
  const int steps = int(base.sigmas.size()) - 1;
  if (steps < 1) throw std::runtime_error("sampler: render_windowed needs at least 2 sigmas");

  const ContextWindow& w0 = windows[0];
  const int win_t = w0.video_len, win_audio_t = w0.audio_len;
  const int hw = base.video_h * base.video_w;
  const std::size_t win_v_floats = std::size_t(latent_channels) * win_t * hw;
  const std::size_t win_a_floats = std::size_t(audio_in) * audio_streams * win_audio_t;
  const std::size_t win_floats = win_v_floats + win_a_floats;

  const Buffers& b = model.buffers;
  model.buffers.qkv_stats_valid.fill(false);
  model.buffers.qkv_cfg_branch = 0;
  if (b.latents.video_floats != win_v_floats || b.latents.floats != win_floats)
    throw std::runtime_error("sampler: arena was not prepared for this window shape");

  bool is_shared_rope = true;
  bool has_per_win_text = false;
  bool has_chain = false;
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    const ContextWindow& w = windows[wi];
    if (w.video_len != win_t || w.audio_len != win_audio_t ||
        w.cond_video.size() != w0.cond_video.size() || w.cond_audio.size() != w0.cond_audio.size())
      throw std::runtime_error("sampler: all context windows must have identical video/audio/cond dimensions");
    if (int(w.video_weights.size()) != win_t || int(w.audio_weights.size()) != win_audio_t)
      throw std::runtime_error("sampler: context window weight length mismatch");
    if (!w.text.empty()) has_per_win_text = true;
    if (w.pin_video_t > 0 || w.pin_audio_t > 0) has_chain = true;
    if (wi > 0 && (w.layout.rows != w0.layout.rows || w.layout.positions != w0.layout.positions)) is_shared_rope = false;
  }

  // Preserve single-window ReblockCache and isolate per-window host ReblockCaches (0 extra GPU VRAM).
  struct RestoreReblock {
    std::unique_ptr<plan::ReblockCache>& slot;
    std::unique_ptr<plan::ReblockCache> saved;
    std::vector<std::unique_ptr<plan::ReblockCache>> per_win;
    cudaStream_t sync_stream = nullptr;
    ~RestoreReblock() {
      if (sync_stream) cudaStreamSynchronize(sync_stream);
      if (slot) slot->sync();
      for (auto& c : per_win)
        if (c) c->sync();
      per_win.clear();
      slot = std::move(saved);
    }
  } restore_reblock{model.plan.reblock_cache, std::move(model.plan.reblock_cache), {}, stream};

  plan::Settings win_attn = attention;
  win_attn.reuse_blocks = 0;
  win_attn.reuse_adaptive = false;
  if (win_attn.step_cache == plan::StepCache::reuse) win_attn.step_cache = plan::StepCache::off;

  const bool audio_forced = !base.mask_audio.empty() && detail::is_all(base.mask_audio, 0.f);
  std::vector<Request> win_reqs;
  win_reqs.reserve(windows.size());
  for (std::size_t wi = 0; wi < windows.size(); ++wi) win_reqs.push_back(make_window_request(base, windows[wi]));

  // Precompute per-window modulation tables (tiny host buffers) when windows have distinct layouts or pinning masks.
  const bool need_per_win_tables = has_per_win_text || has_chain || !is_shared_rope;
  std::vector<std::vector<float>> win_curve_t;
  std::vector<std::vector<norm::Range>> win_ranges;
  if (need_per_win_tables) {
    win_curve_t.resize(windows.size());
    win_ranges.resize(windows.size());
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      win_curve_t[wi].assign(std::size_t(steps) * b.timesteps, 0.f);
      win_ranges[wi].resize(std::size_t(steps) * b.range_count);
      for (int step = 0; step < steps; ++step) {
        const Modulation mod = assign_modulation(win_reqs[wi], base.sigmas[step]);
        std::copy(mod.timesteps.begin(), mod.timesteps.end(), win_curve_t[wi].begin() + std::size_t(step) * b.timesteps);
        std::copy(mod.ranges.begin(), mod.ranges.end(), win_ranges[wi].begin() + std::size_t(step) * b.range_count);
      }
    }
  }

  if (b.latents.mask != nullptr) {
    upload(b.latents.mask, std::vector<float>(win_v_floats, 1.f), stream);
    upload(b.latents.mask + win_v_floats, std::vector<float>(win_a_floats, audio_forced ? 0.f : 1.f), stream);
    CUDA_CHECK(cudaMemsetAsync(b.latents.clean, 0, win_floats * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(b.latents.noise, 0, win_floats * sizeof(float), stream));
  }
  detail::init_render_tables(model, win_reqs[0], win_attn, stream);

  std::unique_ptr<plan::ReblockCache> begin_reblock = std::move(model.plan.reblock_cache);
  if (win_attn.variant == plan::Variant::spark && steps >= 4) {
    const int sparse = plan::spark_sparse_rows(w0.layout);
    const std::size_t per_win_bytes =
        std::size_t(block_count) * round_up(std::size_t(heads) * sparse * sizeof(std::int32_t), std::size_t(256));
    constexpr std::size_t k_reblock_host_cap = std::size_t(4) << 30;
    if (per_win_bytes > 0 && windows.size() * per_win_bytes <= k_reblock_host_cap) {
      restore_reblock.per_win.resize(windows.size());
      restore_reblock.per_win[0] = std::move(begin_reblock);
      for (std::size_t wi = 1; wi < windows.size(); ++wi) {
        restore_reblock.per_win[wi] = std::make_unique<plan::ReblockCache>();
        restore_reblock.per_win[wi]->prepare(block_count, sparse, heads, /*use_stage=*/false);
      }
    }
  }
  begin_reblock.reset();

  // Detect identical leading conditioning prefix across windows (e.g. <Picture 1> ref_img) and upload once.
  const std::size_t shared_cond_v =
      shared_prefix_len(w0.cond_video, windows, [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_video; });
  const std::size_t shared_cond_a =
      shared_prefix_len(w0.cond_audio, windows, [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_audio; });
  if (shared_cond_v > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_video, w0.cond_video.data(), shared_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (shared_cond_a > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_audio, w0.cond_audio.data(), shared_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
  const std::size_t tail_cond_v = w0.cond_video.size() - shared_cond_v;
  const std::size_t tail_cond_a = w0.cond_audio.size() - shared_cond_a;

  Result result;
  std::vector<std::vector<__nv_bfloat16>> win_refined_text;
  {
    const auto t0 = std::chrono::steady_clock::now();
    if (!has_per_win_text) {
      const int text = detail::text_rows(base);
      upload(b.text_states, base.text, stream);
      run_refiner(model, b.text_states, text, b.text, stream);
    } else {
      win_refined_text.resize(windows.size());
      for (std::size_t wi = 0; wi < windows.size(); ++wi) {
        const auto& src_text = win_reqs[wi].text;
        const int t_rows = detail::text_rows(win_reqs[wi]);
        upload(b.text_states, src_text, stream);
        CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(t_rows) * 3 * sizeof(double), stream));
        embed::build_rope(b.positions, t_rows, model.weights.inv_freq, b.text_rope, stream);
        std::vector<std::int32_t> order(std::size_t(heads) * t_rows);
        for (int head = 0; head < heads; ++head)
          std::iota(order.begin() + std::size_t(head) * t_rows, order.begin() + std::size_t(head + 1) * t_rows, 0);
        upload(b.text_order, order, stream);
        upload(b.text_range, std::vector<norm::Range>{{0, t_rows, 0}}, stream);
        run_refiner(model, b.text_states, t_rows, b.text, stream);
        win_refined_text[wi].resize(std::size_t(t_rows) * hidden);
        CUDA_CHECK(cudaMemcpyAsync(win_refined_text[wi].data(), b.text,
                                   win_refined_text[wi].size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      // Restore window 0's positions/RoPE after text_rope reused b.positions.
      upload(b.positions, w0.layout.positions, stream);
      embed::build_rope(b.positions, w0.layout.rows, model.weights.inv_freq, b.rope, stream);
      upload(b.text, win_refined_text[0], stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    result.refiner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  const std::size_t total_v_floats = base.video.size();
  const std::size_t total_a_floats = base.audio.size();
  std::vector<float> x_video = base.video;
  std::vector<float> x_audio = base.audio;
  std::vector<float> acc_video(total_v_floats, 0.f);
  std::vector<float> acc_audio(total_a_floats, 0.f);
  std::vector<float> w_video(base.video_t, 0.f);
  std::vector<float> w_audio(base.audio_t, 0.f);

  const std::size_t clean_a_slot = (audio_forced && b.latents.mask != nullptr) ? win_a_floats : 0;
  const std::size_t den_a_slot = (!audio_forced) ? win_a_floats : 0;
  const std::size_t slot_floats =
      round_up(win_v_floats + win_a_floats + clean_a_slot + tail_cond_v + tail_cond_a + win_v_floats + den_a_slot,
               std::size_t(64));
  Pinned win_pinned(2 * slot_floats * sizeof(float));
  struct WinSlot {
    float *x_v = nullptr, *x_a = nullptr, *clean_a = nullptr, *cond_v = nullptr, *cond_a = nullptr;
    float *den_v = nullptr, *den_a = nullptr;
    cudaEvent_t h2d_ev = nullptr, d2h_ev = nullptr;
    bool h2d_busy = false;
  };
  struct WinSlotsGuard {
    std::array<WinSlot, 2> s{};
    WinSlotsGuard() {
      for (auto& sl : s) {
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.h2d_ev, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.d2h_ev, cudaEventDisableTiming));
      }
    }
    ~WinSlotsGuard() {
      for (auto& sl : s) {
        if (sl.h2d_ev) cudaEventDestroy(sl.h2d_ev);
        if (sl.d2h_ev) cudaEventDestroy(sl.d2h_ev);
      }
    }
  } slots_guard;
  for (int si = 0; si < 2; ++si) {
    float* p = reinterpret_cast<float*>(win_pinned.data()) + std::size_t(si) * slot_floats;
    WinSlot& sl = slots_guard.s[si];
    sl.x_v = p; p += win_v_floats;
    sl.x_a = p; p += win_a_floats;
    sl.clean_a = p; p += clean_a_slot;
    sl.cond_v = p; p += tail_cond_v;
    sl.cond_a = p; p += tail_cond_a;
    sl.den_v = p; p += win_v_floats;
    sl.den_a = p; p += den_a_slot;
  }
  std::vector<float> prev_den_v(win_v_floats);
  std::vector<float> chain_clean_v(has_chain ? win_v_floats : 0, 0.f);
  std::vector<float> chain_clean_a(has_chain && !audio_forced ? win_a_floats : 0, 0.f);
  std::vector<float> chain_noise_v(has_chain ? win_v_floats : 0, 0.f);
  std::vector<float> chain_noise_a(has_chain && !audio_forced ? win_a_floats : 0, 0.f);

  int active_win_idx = 0;

  if (has_chain) {
    // True autoregressive sequential pinning: denoise each window across ALL steps to final clean latents before
    // pinning its overlap tail (mask = 0, t = 1.0) into the next window's clean history. Avoids conditioning
    // Window k+1 on blurry intermediate predictions (which caused audio latent discontinuities at the splice).
    std::vector<float> win_x_v(win_v_floats), win_x_a(win_a_floats);
    std::vector<float> win_den_v(win_v_floats), win_den_a(win_a_floats);
    std::vector<float> out_v(total_v_floats, 0.f), out_a(total_a_floats, 0.f);
    std::vector<float> step_nv(win_v_floats), step_na(win_a_floats);
    const StepKind win_kind = detail::step_kind_of(base.sampler);

    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      model.buffers.qkv_stats_valid.fill(false);
      const ContextWindow& win = windows[wi];
      if (tail_cond_v > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.cond_video + shared_cond_v, win.cond_video.data() + shared_cond_v,
                                   tail_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (tail_cond_a > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.cond_audio + shared_cond_a, win.cond_audio.data() + shared_cond_a,
                                   tail_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));

      if (need_per_win_tables && int(wi) != active_win_idx) {
        if (has_per_win_text) upload(b.text, win_refined_text[wi], stream);
        upload(b.positions, win.layout.positions, stream);
        embed::build_rope(b.positions, win.layout.rows, model.weights.inv_freq, b.rope, stream);
        upload(b.curve_t, win_curve_t[wi], stream);
        embed::sample_curve(model.weights.curve_table, b.curve_t, int(win_curve_t[wi].size()), b.curve, stream);
        upload(b.ranges, win_ranges[wi], stream);
        if (win.layout.rows != windows[active_win_idx].layout.rows)
          plan::begin(win_attn, win.layout, heads, model.plan, b.plan_state, stream);
        active_win_idx = int(wi);
      }

      if (b.latents.mask != nullptr) {
        upload(b.latents.mask,
               win_reqs[wi].mask_video.empty() ? std::vector<float>(win_v_floats, 1.f) : win_reqs[wi].mask_video, stream);
        if (win_a_floats > 0)
          upload(b.latents.mask + win_v_floats,
                 win_reqs[wi].mask_audio.empty() ? std::vector<float>(win_a_floats, audio_forced ? 0.f : 1.f)
                                                 : win_reqs[wi].mask_audio,
                 stream);

        std::fill(chain_clean_v.begin(), chain_clean_v.end(), 0.f);
        if (win.pin_video_t > 0) {
          for (int c = 0; c < latent_channels; ++c) {
            const float* src_c = out_v.data() + (std::size_t(c) * base.video_t + win.video_begin) * hw;
            float* dst_c = chain_clean_v.data() + std::size_t(c) * win_t * hw;
            std::memcpy(dst_c, src_c, std::size_t(win.pin_video_t) * hw * sizeof(float));
          }
        }
        upload(b.latents.clean, chain_clean_v, stream);
        slice_video_window(base.noise_video.data(), base.video_t, hw, win.video_begin, win_t, chain_noise_v.data());
        upload(b.latents.noise, chain_noise_v, stream);

        if (win_a_floats > 0) {
          if (audio_forced) {
            slice_audio_window(base.clean_audio.data(), base.audio_t, win.audio_begin, win_audio_t, chain_clean_a.data());
          } else {
            std::fill(chain_clean_a.begin(), chain_clean_a.end(), 0.f);
            if (win.pin_audio_t > 0) {
              for (int lane = 0; lane < audio_in * audio_streams; ++lane)
                std::memcpy(chain_clean_a.data() + std::size_t(lane) * win_audio_t,
                            out_a.data() + std::size_t(lane) * base.audio_t + win.audio_begin,
                            std::size_t(win.pin_audio_t) * sizeof(float));
            }
          }
          upload(b.latents.clean + win_v_floats, chain_clean_a, stream);
          slice_audio_window(base.noise_audio.data(), base.audio_t, win.audio_begin, win_audio_t, chain_noise_a.data());
          upload(b.latents.noise + win_v_floats, chain_noise_a, stream);
        }
      }

      slice_video_window(base.video.data(), base.video_t, hw, win.video_begin, win_t, win_x_v.data());
      if (win_a_floats > 0) slice_audio_window(base.audio.data(), base.audio_t, win.audio_begin, win_audio_t, win_x_a.data());
      if (!restore_reblock.per_win.empty()) model.plan.reblock_cache = std::move(restore_reblock.per_win[wi]);

      for (int step = 0; step < steps; ++step) {
        perf::Range nvtx_step("dit_step");
        const auto step_t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpyAsync(b.x, win_x_v.data(), win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (win_a_floats > 0)
          CUDA_CHECK(cudaMemcpyAsync(b.x + win_v_floats, win_x_a.data(), win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));

        mask_input(win_reqs[wi], b.latents, step, b.x, b.x_in, stream);
        evaluate(model, win_reqs[wi], step, win_attn, b.x_in, b.denoised, stream);

        CUDA_CHECK(cudaMemcpyAsync(win_den_v.data(), b.denoised, win_v_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (!audio_forced && win_a_floats > 0)
          CUDA_CHECK(cudaMemcpyAsync(win_den_a.data(), b.denoised + win_v_floats, win_a_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const float sigma_cur = base.sigmas[step];
        const float sigma_next = base.sigmas[step + 1];
        if (sigma_next <= 0.f) {
          win_x_v = win_den_v;
          if (!audio_forced && win_a_floats > 0) win_x_a = win_den_a;
        } else if (win_kind == StepKind::lcm) {
          slice_video_window(base.step_noise_video[step].data(), base.video_t, hw, win.video_begin, win_t, step_nv.data());
          for (std::size_t i = 0; i < win_v_floats; ++i)
            win_x_v[i] = blend_f32(sigma_next, step_nv[i], 1.f - sigma_next, win_den_v[i]);
          if (!audio_forced && win_a_floats > 0) {
            slice_audio_window(base.step_noise_audio[step].data(), base.audio_t, win.audio_begin, win_audio_t, step_na.data());
            for (std::size_t i = 0; i < win_a_floats; ++i)
              win_x_a[i] = blend_f32(sigma_next, step_na[i], 1.f - sigma_next, win_den_a[i]);
          }
        } else {
          if (!(sigma_cur > 0.f))
            throw std::runtime_error("sampler: render_windowed requires positive sigma_cur for Euler/piFlow step");
          const float dt = sigma_next - sigma_cur;
          for (std::size_t i = 0; i < win_v_floats; ++i)
            win_x_v[i] = win_x_v[i] + dt * ((win_x_v[i] - win_den_v[i]) / sigma_cur);
          if (!audio_forced && win_a_floats > 0) {
            for (std::size_t i = 0; i < win_a_floats; ++i)
              win_x_a[i] = win_x_a[i] + dt * ((win_x_a[i] - win_den_a[i]) / sigma_cur);
          }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
        result.step_ms.push_back(ms);
        if (model.progress && model.progress->on_step_x0) {
          model.progress->on_step_x0(model.progress->ctx, int(wi) * steps + step, int(windows.size()) * steps,
                                     win_den_v.data(), false, win_t, base.video_h, base.video_w, ms, stream);
        }
        log("window_step", std::format("window={}/{} step={}/{} ms={:.1f} mode=pin",
                                       wi + 1, windows.size(), step + 1, steps, ms));
      }

      if (!restore_reblock.per_win.empty()) {
        if (model.plan.reblock_cache) model.plan.reblock_cache->wait_d2h(stream);
        restore_reblock.per_win[wi] = std::move(model.plan.reblock_cache);
      }

      // Commit this window's newly generated frames [pin .. end) into the final global latents.
      const int v_start = std::clamp(win.pin_video_t, 0, win_t);
      const int v_count = win_t - v_start;
      for (int c = 0; c < latent_channels; ++c) {
        const float* src_c = win_x_v.data() + (std::size_t(c) * win_t + v_start) * hw;
        float* dst_c = out_v.data() + (std::size_t(c) * base.video_t + win.video_begin + v_start) * hw;
        std::memcpy(dst_c, src_c, std::size_t(v_count) * hw * sizeof(float));
      }
      if (!audio_forced && win_a_floats > 0) {
        const int a_start = std::clamp(win.pin_audio_t, 0, win_audio_t);
        const int a_count = win_audio_t - a_start;
        for (int lane = 0; lane < audio_in * audio_streams; ++lane) {
          const float* src_l = win_x_a.data() + std::size_t(lane) * win_audio_t + a_start;
          float* dst_l = out_a.data() + std::size_t(lane) * base.audio_t + win.audio_begin + a_start;
          std::memcpy(dst_l, src_l, std::size_t(a_count) * sizeof(float));
        }
      }
    }

    plan::sync(model.plan);
    if (model.ref_lora) model.ref_lora->sync();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    result.video = std::move(out_v);
    result.audio = audio_forced ? base.clean_audio : std::move(out_a);
    return result;
  }

  for (int step = 0; step < steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const auto step_t0 = std::chrono::steady_clock::now();
    std::fill(acc_video.begin(), acc_video.end(), 0.f);
    std::fill(w_video.begin(), w_video.end(), 0.f);
    if (!audio_forced && total_a_floats > 0) {
      std::fill(acc_audio.begin(), acc_audio.end(), 0.f);
      std::fill(w_audio.begin(), w_audio.end(), 0.f);
    }

    double seam_sum = 0.0, seam_max = 0.0;
    int seam_pairs = 0;

    auto retire_window = [&](std::size_t r_wi, int r_slot) {
      const ContextWindow& rwin = windows[r_wi];
      WinSlot& rsl = slots_guard.s[r_slot];
      CUDA_CHECK(cudaEventSynchronize(rsl.d2h_ev));
      if (r_wi > 0) {
        const double l1 = overlap_rel_l1(prev_den_v.data(), windows[r_wi - 1].video_begin, win_t,
                                         rsl.den_v, rwin.video_begin, win_t, hw);
        seam_sum += l1;
        seam_max = std::max(seam_max, l1);
        ++seam_pairs;
      }
      accum_video_window(rsl.den_v, win_t, hw, rwin.video_begin, rwin.video_weights, acc_video.data(), base.video_t);
      for (int j = 0; j < win_t; ++j) w_video[rwin.video_begin + j] += rwin.video_weights[j];
      if (!audio_forced && win_a_floats > 0) {
        accum_audio_window(rsl.den_a, win_audio_t, rwin.audio_begin, rwin.audio_weights, acc_audio.data(), base.audio_t);
        for (int j = 0; j < win_audio_t; ++j) w_audio[rwin.audio_begin + j] += rwin.audio_weights[j];
      }
      if (r_wi + 1 < windows.size()) std::memcpy(prev_den_v.data(), rsl.den_v, win_v_floats * sizeof(float));
    };

    bool has_pending = false;
    std::size_t pending_wi = 0;
    int pending_slot = 0;

    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      model.buffers.qkv_stats_valid.fill(false);
      const ContextWindow& win = windows[wi];
      const int slot = int(wi & 1);
      WinSlot& sl = slots_guard.s[slot];

      if (sl.h2d_busy) CUDA_CHECK(cudaEventSynchronize(sl.h2d_ev));
      slice_video_window(x_video.data(), base.video_t, hw, win.video_begin, win_t, sl.x_v);
      slice_audio_window(x_audio.data(), base.audio_t, win.audio_begin, win_audio_t, sl.x_a);
      if (clean_a_slot > 0)
        slice_audio_window(base.clean_audio.data(), base.audio_t, win.audio_begin, win_audio_t, sl.clean_a);
      if (tail_cond_v > 0)
        std::memcpy(sl.cond_v, win.cond_video.data() + shared_cond_v, tail_cond_v * sizeof(float));
      if (tail_cond_a > 0)
        std::memcpy(sl.cond_a, win.cond_audio.data() + shared_cond_a, tail_cond_a * sizeof(float));

      CUDA_CHECK(cudaMemcpyAsync(b.x, sl.x_v, win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (win_a_floats > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.x + win_v_floats, sl.x_a, win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (clean_a_slot > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.latents.clean + win_v_floats, sl.clean_a, clean_a_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (tail_cond_v > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.cond_video + shared_cond_v, sl.cond_v, tail_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (tail_cond_a > 0)
        CUDA_CHECK(cudaMemcpyAsync(b.cond_audio + shared_cond_a, sl.cond_a, tail_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaEventRecord(sl.h2d_ev, stream));
      sl.h2d_busy = true;

      if (!restore_reblock.per_win.empty()) model.plan.reblock_cache = std::move(restore_reblock.per_win[wi]);

      if (need_per_win_tables && int(wi) != active_win_idx) {
        if (has_per_win_text) upload(b.text, win_refined_text[wi], stream);
        upload(b.positions, win.layout.positions, stream);
        embed::build_rope(b.positions, win.layout.rows, model.weights.inv_freq, b.rope, stream);
        upload(b.curve_t, win_curve_t[wi], stream);
        embed::sample_curve(model.weights.curve_table, b.curve_t, int(win_curve_t[wi].size()), b.curve, stream);
        upload(b.ranges, win_ranges[wi], stream);
        if (win.layout.rows != windows[active_win_idx].layout.rows) {
          plan::begin(win_attn, win.layout, heads, model.plan, b.plan_state, stream);
        }
        active_win_idx = int(wi);
      }

      mask_input(win_reqs[wi], b.latents, step, b.x, b.x_in, stream);
      evaluate(model, win_reqs[wi], step, win_attn, b.x_in, b.denoised, stream);
      if (!restore_reblock.per_win.empty()) {
        if (model.plan.reblock_cache) model.plan.reblock_cache->wait_d2h(stream);
        restore_reblock.per_win[wi] = std::move(model.plan.reblock_cache);
      }

      CUDA_CHECK(cudaMemcpyAsync(sl.den_v, b.denoised, win_v_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
      if (den_a_slot > 0)
        CUDA_CHECK(cudaMemcpyAsync(sl.den_a, b.denoised + win_v_floats, den_a_slot * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaEventRecord(sl.d2h_ev, stream));

      if (has_pending) retire_window(pending_wi, pending_slot);
      has_pending = true;
      pending_wi = wi;
      pending_slot = slot;
    }
    if (has_pending) retire_window(pending_wi, pending_slot);

    const std::size_t frame_f = std::size_t(hw);
    for (int c = 0; c < latent_channels; ++c) {
      float* ch = acc_video.data() + std::size_t(c) * base.video_t * frame_f;
      for (int t = 0; t < base.video_t; ++t) {
        const float inv = 1.f / w_video[t];
        float* f = ch + std::size_t(t) * frame_f;
        for (std::size_t i = 0; i < frame_f; ++i) f[i] *= inv;
      }
    }

    if (audio_forced) {
      acc_audio = base.clean_audio;
    } else if (total_a_floats > 0) {
      constexpr int lanes = audio_in * audio_streams;
      for (int lane = 0; lane < lanes; ++lane) {
        float* row = acc_audio.data() + std::size_t(lane) * base.audio_t;
        for (int t = 0; t < base.audio_t; ++t) row[t] /= w_audio[t];
      }
    }

    const float sigma_cur = base.sigmas[step];
    const float sigma_next = base.sigmas[step + 1];
    const StepKind win_kind = detail::step_kind_of(base.sampler);
    if (sigma_next <= 0.f) {
      x_video = acc_video;
      x_audio = acc_audio;
    } else if (win_kind == StepKind::lcm) {
      const std::vector<float>& nv = base.step_noise_video[step];
      for (std::size_t i = 0; i < total_v_floats; ++i)
        x_video[i] = blend_f32(sigma_next, nv[i], 1.f - sigma_next, acc_video[i]);
      if (total_a_floats > 0) {
        const std::vector<float>& na = base.step_noise_audio[step];
        for (std::size_t i = 0; i < total_a_floats; ++i)
          x_audio[i] = blend_f32(sigma_next, na[i], 1.f - sigma_next, acc_audio[i]);
      }
    } else {
      if (!(sigma_cur > 0.f))
        throw std::runtime_error("sampler: render_windowed requires positive sigma_cur for Euler/piFlow step");
      const float dt = sigma_next - sigma_cur;
      for (std::size_t i = 0; i < total_v_floats; ++i)
        x_video[i] = x_video[i] + dt * ((x_video[i] - acc_video[i]) / sigma_cur);
      for (std::size_t i = 0; i < total_a_floats; ++i)
        x_audio[i] = x_audio[i] + dt * ((x_audio[i] - acc_audio[i]) / sigma_cur);
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
    result.step_ms.push_back(ms);
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, step, steps, acc_video.data(), false,
                                 base.video_t, base.video_h, base.video_w, result.step_ms.back(), stream);
    }
    log("window_step",
        std::format("step={}/{} windows={} ms={:.1f} seam_l1_mean={:.4f} seam_l1_max={:.4f}",
                    step + 1, steps, windows.size(), ms, seam_pairs ? seam_sum / seam_pairs : 0.0, seam_max));
  }

  plan::sync(model.plan);
  if (model.ref_lora) model.ref_lora->sync();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  result.video = std::move(x_video);
  result.audio = std::move(x_audio);
  return result;
}

}  // namespace h3::model

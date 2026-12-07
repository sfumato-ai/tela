#include "models/h3/dit_sampler_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "models/common/sampler.h"
#include "models/h3/dit_graph.h"
#include "models/h3/kernels/dit_embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace h3::model {

namespace detail {

int text_rows(const Request& request) { return int(request.text.size() / text_dim); }

bool is_all(const std::vector<float>& values, float value) {
  return std::all_of(values.begin(), values.end(), [&](float v) { return v == value; });
}

void init_text_tables(Model& model, int n_text, cudaStream_t stream) {
  Buffers& b = model.buffers;
  CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(n_text) * 3 * sizeof(double), stream));
  embed::build_rope(b.positions, n_text, model.weights.inv_freq, b.text_rope, stream);
  std::vector<std::int32_t> order(std::size_t(heads) * n_text);
  for (int head = 0; head < heads; ++head)
    std::iota(order.begin() + std::size_t(head) * n_text, order.begin() + std::size_t(head + 1) * n_text, 0);
  upload(b.text_order, order, stream);
  upload(b.text_range, std::vector<norm::Range>{{0, n_text, 0}}, stream);
}

void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const layout::Layout& layout = request.active_layout(request.sigmas.front());
  const int steps = int(request.sigmas.size()) - 1;
  Buffers& b = model.buffers;

  upload(b.positions, layout.positions, stream);
  embed::build_rope(b.positions, layout.rows, model.weights.inv_freq, b.rope, stream);
  init_text_tables(model, text_rows(request), stream);

  std::vector<float> t(std::size_t(steps) * b.timesteps, 0.f);
  std::vector<norm::Range> ranges(std::size_t(steps) * b.range_count);
  std::vector<std::int32_t> row_mod(b.row_mod ? std::size_t(steps) * b.row_mod_stride : 0, 0);
  std::vector<std::int32_t> video_head_t(b.video_head_t ? std::size_t(steps) * b.video_head_stride : 0, 0);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step], diff_threshold_for_step(request, step));
    std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin() + std::size_t(step) * b.timesteps);
    std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin() + std::size_t(step) * b.range_count);
    if (b.row_mod)
      std::copy(mod.row_mod.begin(), mod.row_mod.end(), row_mod.begin() + std::size_t(step) * b.row_mod_stride);
    if (b.video_head_t) {
      auto dst = video_head_t.begin() + std::size_t(step) * b.video_head_stride;
      if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), dst);
      else std::fill_n(dst, b.video_head_stride, mod.video_t);
    }
  }
  upload(b.curve_t, t, stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(t.size()), b.curve, stream);
  upload(b.ranges, ranges, stream);
  if (b.row_mod) upload(b.row_mod, row_mod, stream);
  if (b.video_head_t) upload(b.video_head_t, video_head_t, stream);
  CUDA_CHECK(cudaMemsetAsync(b.zeros, 0, hidden * sizeof(float), stream));
  upload(b.ones, std::vector<float>(hidden, 1.f), stream);
  plan::begin(attention, layout.plan, k_plan_dims, model.plan, b.plan_state, stream);
  plan::record_ref_cache_perf(attention, layout.plan, steps, model.plan);
}

}

int noise_count(Sampler sampler, int steps) {
  if (steps < 1) throw std::runtime_error("sampler: steps must be at least 1, got " + std::to_string(steps));
  switch (sampler) {
    case Sampler::lcm: return steps - 1;
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::res_multistep: return 0;
  }
  throw std::runtime_error("sampler: unknown sampler");
}

namespace {

float sigma_at(const Request& request, int index) {
  if (index < 0 || std::size_t(index) >= request.sigmas.size())
    throw std::runtime_error("sampler: no sigma " + std::to_string(index) + " (the request has " +
                             std::to_string(request.sigmas.size()) + ")");
  return request.sigmas[index];
}

template <class Fn>
auto max_over_layouts(const Request& r, bool include_uncond, Fn&& fn) {
  auto best = fn(r.layout);
  if (r.layout_no_kf.rows > 0) best = std::max(best, fn(r.layout_no_kf));
  for (const layout::Layout& extra : r.extra_layouts)
    if (extra.rows > 0) best = std::max(best, fn(extra));
  if (include_uncond) {
    best = std::max(best, fn(r.layout_uncond));
    if (r.layout_uncond_no_kf.rows > 0) best = std::max(best, fn(r.layout_uncond_no_kf));
  }
  return best;
}

bool has_request_cfg(const Request& req) {
  return req.cfg_scale > 1.0f && !req.text_uncond.empty() && req.layout_uncond.rows > 0;
}

plan::Settings effective_step_attention(const Request& request, const plan::Settings& attention, bool log_disable) {
  if (request.layout_no_kf.rows <= 0) return attention;
  plan::Settings out = attention;
  const bool dropped = out.ref_cache != plan::RefCache::off || out.reuse_blocks > 0 || out.step_cache == plan::StepCache::reuse;
  out.ref_cache = plan::RefCache::off;
  out.ref_cache_mask = 0;
  out.reuse_blocks = 0;
  out.reuse_adaptive = false;
  if (out.step_cache == plan::StepCache::reuse) out.step_cache = plan::StepCache::off;
  if (log_disable && dropped)
    log("[tela:perf]", "event=dynamic_layout_cache_disable reason=keyframe_until impact=ref_cache_and_reuse_off");
  return out;
}

void run_step(const Request& request, const Latents& latents, int step, const float* denoised,
              const float* prev_denoised, float* x, cudaStream_t stream) {
  switch (request.sampler) {
    case Sampler::lcm: step_lcm(request, latents, step, denoised, x, stream); return;
    case Sampler::euler:
    case Sampler::piflow: step_euler(request, latents, step, denoised, x, stream); return;
    case Sampler::res_multistep:
      step_res_multistep(request, latents, step, denoised, prev_denoised, x, stream);
      return;
  }
}

enum Phase : int { setup, inputs, attention_in, attend, attention_out, mlp, head };

class Slots {
 public:
  template <class T>
  void add(T*& pointer, std::size_t count, Phase first, Phase last) {
    slots_.push_back({count * sizeof(std::conditional_t<std::is_void_v<T>, std::byte, T>), first, last});
    targets_.push_back([&pointer](std::byte* at) { pointer = static_cast<T*>(static_cast<void*>(at)); });
  }
  std::size_t peak() const { return arena::pack_slots(slots_).peak; }
  void place_into(Arena& arena, std::size_t floor) const {
    const Placement placement = arena::pack_slots(slots_);
    arena.resize(std::max(placement.peak, floor));
    for (std::size_t i = 0; i < slots_.size(); ++i) targets_[i](arena.at(placement.offsets[i]));
  }

 private:
  std::vector<Slot> slots_;
  std::vector<std::function<void(std::byte*)>> targets_;
};

int video_segment_rows(const layout::Layout& layout) {
  const auto it = std::find_if(layout.segments.begin(), layout.segments.end(),
                               [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  return it != layout.segments.end() ? (it->end - it->begin) : 0;
}

std::size_t dwd_capture_bytes(const layout::Layout& layout, bool enabled) {
  if (!enabled) return 0;
  const int v_rows = video_segment_rows(layout);
  if (v_rows <= 0) return 0;
  Bump dm = Bump::measure();
  dm.alloc<__nv_bfloat16>(std::size_t(v_rows) * hidden, 256);
  dm.alloc<float>(curve_dim, 256);
  return dm.bytes();
}

struct TimerEvents {
  gpu::Event begin = gpu::Event::create(0);
  gpu::Event end = gpu::Event::create(0);

  template <class Fn>
  double elapsed_ms(cudaStream_t stream, Fn&& work) const {
    begin.record(stream);
    work();
    end.record(stream);
    end.sync();
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return double(ms);
  }
};

struct CfgGraphGuard {
  Model& model;
  bool active = false;
  CfgGraphGuard(Model& m, bool a) noexcept : model(m), active(a) {}
  ~CfgGraphGuard() noexcept {
    if (active && model.graph_cache) model.graph_cache->evict_branch(1);
  }
  CfgGraphGuard(const CfgGraphGuard&) = delete;
  CfgGraphGuard& operator=(const CfgGraphGuard&) = delete;
};

struct CfgState {
  Arena arena;
  plan::Resources plan;
  bool plan_open = false;
  float* denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  norm::Range* ranges = nullptr;
  std::int32_t* row_mod = nullptr;
  void* plan_state = nullptr;
  int range_count = 0;
  int row_mod_stride = 0;
  Request req;

  ~CfgState() {
    if (plan_open) plan::close(plan);
  }
};

struct CfgSwapGuard {
  Model& model;
  CfgState& cfg;
  void swap_all() const noexcept {
    Buffers& b = model.buffers;
    std::swap(b.text, cfg.text);
    std::swap(b.rope, cfg.rope);
    std::swap(b.ranges, cfg.ranges);
    std::swap(b.range_count, cfg.range_count);
    std::swap(b.row_mod, cfg.row_mod);
    std::swap(b.row_mod_stride, cfg.row_mod_stride);
    std::swap(b.plan_state, cfg.plan_state);
    std::swap(model.plan, cfg.plan);
  }
  CfgSwapGuard(Model& m, CfgState& c) noexcept : model(m), cfg(c) {
    swap_all();
    model.buffers.qkv_cfg_branch = 1;
  }
  ~CfgSwapGuard() noexcept {
    model.buffers.qkv_cfg_branch = 0;
    swap_all();
  }
};

void carve_cfg_arena(Bump& b, CfgState& cfg, std::size_t floats, int text_u, int u_rows, int steps,
                     std::size_t plan_state_bytes) {
  cfg.denoised = b.alloc<float>(floats, 256);
  cfg.text = b.alloc<__nv_bfloat16>(std::size_t(text_u) * hidden, 256);
  cfg.rope = b.alloc<__nv_bfloat16>(std::size_t(u_rows) * 3 * rope_freqs * 4, 256);
  cfg.ranges = b.alloc<norm::Range>(std::size_t(steps) * cfg.range_count, 256);
  cfg.row_mod = cfg.row_mod_stride > 0 ? b.alloc<std::int32_t>(std::size_t(steps) * cfg.row_mod_stride, 256) : nullptr;
  cfg.plan_state = b.alloc<std::byte>(plan_state_bytes, 256);
}

std::size_t measure_cfg_arena(const Request& u_req, const plan::Settings& attention, int steps, int text_u,
                              std::size_t floats, int& range_count_out, int& row_mod_stride_out,
                              std::size_t& state_bytes_out) {
  range_count_out = 0;
  bool use_row_mod = false;
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(u_req, u_req.sigmas[step], diff_threshold_for_step(u_req, step));
    range_count_out = std::max(range_count_out, int(mod.ranges.size()));
    use_row_mod = use_row_mod || mod.use_row_mod;
  }
  state_bytes_out = max_over_layouts(u_req, false, [&](const layout::Layout& l) { return plan::state_bytes(attention, l.plan, k_plan_dims); });
  const int u_rows = std::max(u_req.layout.rows, u_req.layout_no_kf.rows);
  row_mod_stride_out = use_row_mod ? u_rows : 0;
  CfgState probe;
  probe.range_count = range_count_out;
  probe.row_mod_stride = row_mod_stride_out;
  Bump cm = Bump::measure();
  carve_cfg_arena(cm, probe, floats, text_u, u_rows, steps, state_bytes_out);
  return cm.bytes();
}

std::size_t cfg_vram_bytes(const Request& request, const plan::Settings& attention, int steps, std::size_t floats) {
  if (!has_request_cfg(request)) return 0;
  Request u_req = request;
  u_req.layout = request.layout_uncond;
  u_req.layout_no_kf = request.layout_uncond_no_kf;
  int range_count = 0, row_mod_stride = 0;
  std::size_t u_state = 0;
  const std::size_t arena_b =
      measure_cfg_arena(u_req, attention, steps, int(request.text_uncond.size() / text_dim), floats, range_count,
                        row_mod_stride, u_state);
  const std::size_t u_reblock_stage = max_over_layouts(u_req, false, [&](const layout::Layout& lay) {
    return (attention.variant == plan::Variant::spark && plan::scratch_bytes(attention, lay.plan, heads) > 0)
               ? std::size_t(heads) * plan::spark::sparse_rows(lay.plan) * sizeof(std::int32_t)
               : std::size_t(0);
  });
  return arena_b + u_reblock_stage;
}

void prepare_cfg_state(Model& model, const Request& request, const plan::Settings& attention, int steps, int text_u,
                       std::size_t floats, CfgState& cfg, cudaStream_t stream) {
  using detail::upload;
  cfg.req = request;
  cfg.req.layout = request.layout_uncond;
  cfg.req.layout_no_kf = request.layout_uncond_no_kf;
  cfg.req.text = request.text_uncond;
  const layout::Layout& u_layout = cfg.req.active_layout(request.sigmas.front());

  std::size_t u_plan_state_bytes = 0;
  cfg.arena.resize(measure_cfg_arena(cfg.req, attention, steps, text_u, floats, cfg.range_count, cfg.row_mod_stride,
                                     u_plan_state_bytes));
  Bump ca = Bump::over(cfg.arena.at(0), cfg.arena.capacity());
  carve_cfg_arena(ca, cfg, floats, text_u, std::max(cfg.req.layout.rows, cfg.req.layout_no_kf.rows), steps,
                  u_plan_state_bytes);

  upload(model.buffers.positions, u_layout.positions, stream);
  embed::build_rope(model.buffers.positions, u_layout.rows, model.weights.inv_freq, cfg.rope, stream);
  std::vector<norm::Range> u_ranges(std::size_t(steps) * cfg.range_count);
  std::vector<std::int32_t> u_row_mod(cfg.row_mod ? std::size_t(steps) * cfg.row_mod_stride : 0, 0);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(cfg.req, request.sigmas[step], diff_threshold_for_step(cfg.req, step));
    std::copy(mod.ranges.begin(), mod.ranges.end(), u_ranges.begin() + std::size_t(step) * cfg.range_count);
    if (cfg.row_mod)
      std::copy(mod.row_mod.begin(), mod.row_mod.end(), u_row_mod.begin() + std::size_t(step) * cfg.row_mod_stride);
  }
  upload(cfg.ranges, u_ranges, stream);
  if (cfg.row_mod) upload(cfg.row_mod, u_row_mod, stream);
  cfg.plan = plan::open(attention);
  cfg.plan_open = true;
  plan::begin(attention, u_layout.plan, k_plan_dims, cfg.plan, cfg.plan_state, stream);
}

void upload_request_inputs(Model& model, const Request& request, int steps, cudaStream_t stream) {
  using detail::upload;
  Buffers& b = model.buffers;
  const Latents& latents = b.latents;
  const std::size_t video_floats = latents.video_floats, floats = latents.floats;
  auto upload_va = [&](float* dst, const std::vector<float>& v, const std::vector<float>& a) {
    upload(dst, v, stream);
    if (floats > video_floats) upload(dst + video_floats, a, stream);
  };
  upload_va(b.x, request.video, request.audio);
  upload_va(latents.noise, request.noise_video, request.noise_audio);
  upload_va(latents.clean, request.clean_video, request.clean_audio);
  if (latents.mask != nullptr) {
    upload_va(latents.mask,
              request.mask_video.empty() ? std::vector<float>(video_floats, 1.f) : request.mask_video,
              request.mask_audio.empty() ? std::vector<float>(floats - video_floats, 1.f) : request.mask_audio);
  }
  const int needed_noises = noise_count(request.sampler, steps);
  for (int i = 0; i < needed_noises && std::size_t(i) < request.step_noise_video.size(); ++i) {
    const std::vector<float> empty_a;
    upload_va(latents.step_noise + std::size_t(i) * floats, request.step_noise_video[i],
              std::size_t(i) < request.step_noise_audio.size() ? request.step_noise_audio[i] : empty_a);
  }
  upload(b.text_states, request.text, stream);
  upload(b.cond_video, request.cond_video, stream);
  upload(b.cond_audio, request.cond_audio, stream);
}

struct StepCacheRunner {
  bool use_tea = false, use_taylor = false, active = false, cache_audio = false;
  float* prev_dev = nullptr;
  float* prev2_dev = nullptr;
  double* sums_dev = nullptr;
  double h_sums[4] = {};
  std::size_t video_floats = 0, audio_floats = 0, active_floats = 0;
  bool have_prev = false, have_prev2 = false, have_metric = false, pending_metric = false;
  int consec_skips = 0;
  float last_rel_l1 = std::numeric_limits<float>::infinity();
  float last_audio_rel_l1 = 0.f;

  void init(const Model& model, const Request& request, const plan::Settings& attention) {
    use_tea = attention.step_cache == plan::StepCache::tea;
    use_taylor = attention.step_cache == plan::StepCache::taylor;
    active = use_tea || use_taylor;
    if (!active) return;

    video_floats = model.buffers.latents.video_floats;
    const std::size_t total_floats = model.buffers.latents.floats;
    audio_floats = total_floats - video_floats;
    prev_dev = model.plan.step_cache.prev_denoised;
    prev2_dev = use_taylor ? model.plan.step_cache.prev2_denoised : nullptr;
    if (!prev_dev || model.plan.step_cache.video_floats != video_floats)
      throw std::runtime_error("sampler: step_cache device buffer was not prepared");
    if (use_taylor && !prev2_dev)
      throw std::runtime_error("sampler: taylor prev2 device buffer was not prepared");

    sums_dev = reinterpret_cast<double*>(prev_dev + round_up(total_floats, std::size_t(2)));
    const bool audio_forced = !request.mask_audio.empty() && detail::is_all(request.mask_audio, 0.f);
    cache_audio = !audio_forced && audio_floats > 0;
    active_floats = cache_audio ? total_floats : video_floats;
  }

  bool should_skip(const plan::Settings& attention, int step, int steps) const {
    return active && plan::should_skip_step(attention, step, steps, last_rel_l1, have_metric, have_prev2,
                                            consec_skips, last_audio_rel_l1, cache_audio);
  }

  void run_cached_step(const plan::Settings& attention, const Request& request, Buffers& b, int step,
                       cudaStream_t stream) {
    if (use_tea) {
      CUDA_CHECK(cudaMemcpyAsync(b.denoised, prev_dev, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
      plan::forecast_x0_gpu(prev_dev, prev2_dev, b.denoised, active_floats, attention.taylor_alpha, stream);
    }
    mask_output(request, b.latents, step, b.denoised, stream);
    run_step(request, b.latents, step, b.denoised, step > 0 ? b.res_prev : nullptr, b.x, stream);
    if (b.res_prev != nullptr)
      CUDA_CHECK(cudaMemcpyAsync(b.res_prev, b.denoised, b.latents.floats * sizeof(float), cudaMemcpyDeviceToDevice,
                                 stream));
    ++consec_skips;
  }

  void snapshot(const Buffers& b, cudaStream_t stream) {
    if (!active) return;
    if (have_prev) {
      plan::rel_l1_accum_gpu(b.denoised, prev_dev, video_floats, sums_dev, stream);
      if (cache_audio)
        plan::rel_l1_accum_gpu(b.denoised + video_floats, prev_dev + video_floats, audio_floats, sums_dev + 2, stream);
      CUDA_CHECK(cudaMemcpyAsync(h_sums, sums_dev, (cache_audio ? 4 : 2) * sizeof(double), cudaMemcpyDeviceToHost, stream));
      pending_metric = true;
      if (use_taylor) {
        std::swap(prev_dev, prev2_dev);
        have_prev2 = true;
      }
    } else {
      have_prev = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(prev_dev, b.denoised, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  void finish_snapshot() {
    if (!pending_metric) return;
    last_rel_l1 = float(h_sums[0] / (h_sums[1] + 1e-8));
    if (cache_audio) last_audio_rel_l1 = float(h_sums[2] / (h_sums[3] + 1e-8));
    have_metric = true;
    pending_metric = false;
  }

  void log_step(const plan::Settings& attention, int step, int steps, bool skip, double ms) const {
    if (!active) return;
    if (skip) {
      log("step_cache",
          use_tea ? std::format("step={}/{} mode=tea action=skip rel_l1={:.4f} thresh={:.4f} ms={:.2f}",
                                step, steps, last_rel_l1, attention.tea_threshold, ms)
                  : std::format("step={}/{} mode=taylor action=forecast alpha={:.3f} ms={:.2f}",
                                step, steps, attention.taylor_alpha, ms));
    } else if (have_metric && step + 1 < steps) {
      log("step_cache",
          std::format("step={}/{} mode={} action=compute v_l1={:.4f} a_l1={:.4f} thresh={:.4f} ms={:.1f}",
                      step, steps, use_tea ? "tea" : "taylor", last_rel_l1, last_audio_rel_l1,
                      attention.tea_threshold, ms));
    }
  }
};

void run_dwd_head(Model& model, const Request& request, const DwdCapture& capture, CfgState& cfg, Result& result,
                  cudaStream_t stream) {
  if (model.graph_cache) model.graph_cache->clear();
  cfg.arena.release();
  model.arena.release();
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const bool tight_dwd =
      (model.vram_budget > 0 && model.vram_budget <= (std::size_t(12) << 30)) || (free_b < (std::size_t(4) << 30));
  if (tight_dwd) {
    bool parked = false;
    if (model.heap.used() > 0 && !model.heap.is_parked()) { model.heap.park(stream, HostPin::unpinned); parked = true; }
    if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked()) { model.branch_heap.park(stream, HostPin::unpinned); parked = true; }
    if (parked) perf::state().record_heap_park("dwd_vram");
  }
  const std::unique_ptr<SolH3DWDHead> head = SolH3DWDHead::open(request.dwd_adapter, stream);
  DwdOutput dwd = head->decode(capture.video_h, capture.t_emb, request.video_t, request.video_h, request.video_w,
                               model.arena, stream);
  result.dwd_frames = std::move(dwd.frames);
  result.dwd_frame_count = dwd.frame_count;
  result.dwd_width = dwd.width;
  result.dwd_height = dwd.height;
}

struct PreparedLayout {
  std::size_t ref_stage_bytes = 0, floats = 0;
  int steps = 0;
  bool has_mask = false;
};

PreparedLayout size_dit_buffers(Model& model, const Request& request, const plan::Settings& attention, Slots& slots) {
  const layout::Layout& layout = request.layout;
  const bool req_cfg = has_request_cfg(request);
  const int rows = max_over_layouts(request, req_cfg, [](const layout::Layout& l) { return l.rows; });
  const int text = req_cfg ? std::max(detail::text_rows(request), int(request.text_uncond.size() / text_dim))
                           : detail::text_rows(request);
  const int steps = int(request.sigmas.size()) - 1;
  const std::size_t video_floats = request.video.size(), floats = video_floats + request.audio.size();
  if (request.video_h % 2 || request.video_w % 2)
    throw std::runtime_error("request: the video latent's h and w must be even");

  int timesteps = request.min_timesteps, range_count = request.min_ranges;
  bool use_row_mod = request.force_row_mod, has_video_head_t = request.force_video_head_t;
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step], diff_threshold_for_step(request, step));
    timesteps = std::max(timesteps, int(mod.timesteps.size()));
    range_count = std::max(range_count, int(mod.ranges.size()));
    use_row_mod = use_row_mod || mod.use_row_mod;
    has_video_head_t = has_video_head_t || !mod.video_head_t.empty();
  }
  int step_ranges_cap = range_count;
  if (req_cfg) {
    Request u_req = request;
    u_req.layout = request.layout_uncond;
    u_req.layout_no_kf = request.layout_uncond_no_kf;
    for (int step = 0; step < steps; ++step) {
      const Modulation u_mod = assign_modulation(u_req, request.sigmas[step], diff_threshold_for_step(u_req, step));
      step_ranges_cap = std::max(step_ranges_cap, int(u_mod.ranges.size()));
      use_row_mod = use_row_mod || u_mod.use_row_mod;
    }
  }

  const int ref_rows = std::max(0, max_over_layouts(request, req_cfg, [](const layout::Layout& l) {
                                  return l.ref_video_end - l.ref_video_begin;
                                }));
  const int max_sparse_rows = max_over_layouts(request, req_cfg, [](const layout::Layout& l) {
    return plan::spark::sparse_rows(l.plan);
  });
  const detail::DitScratchBytes sc =
      detail::measure_dit_scratch(model, rows, text, ref_rows, attention, max_sparse_rows);

  const int inner = heads * head_dim;
  Buffers& b = model.buffers;
  b = {};
  b.timesteps = timesteps;
  b.range_count = range_count;
  b.step_ranges_cap = step_ranges_cap;
  b.swiglu_chunk = sc.swiglu_chunk;
  b.qkv_chunk = sc.qkv_chunk;
  b.attn_scratch_bytes = sc.attn_scratch;
  b.out_scratch_bytes = sc.out_scratch;
  b.mlp_scratch_bytes = sc.mlp_scratch;
  b.attn_ws_bytes = sc.attn_ws;
  b.latents.video_floats = video_floats;
  b.latents.floats = floats;

  const bool has_mask = !request.mask_audio.empty() || !request.mask_video.empty();
  slots.add(b.latents.noise, floats, setup, head);
  slots.add(b.latents.clean, floats, setup, head);
  slots.add(b.latents.mask, has_mask ? floats : 0, setup, head);
  slots.add(b.latents.step_noise, std::size_t(noise_count(request.sampler, steps)) * floats, setup, head);
  slots.add(b.text_states, std::size_t(text) * text_dim, setup, inputs);
  slots.add(b.cond_video, request.cond_video.size(), setup, head);
  slots.add(b.cond_audio, request.cond_audio.size(), setup, head);
  const bool has_dyn_layout = request.layout_no_kf.rows > 0;
  slots.add(b.positions, std::size_t(rows) * 3, setup, has_dyn_layout ? head : setup);
  slots.add(b.curve_t, std::size_t(steps) * timesteps, setup, setup);
  slots.add(b.x, floats, setup, head);
  slots.add(b.x_in, floats, setup, head);
  slots.add(b.denoised, floats, setup, head);
  slots.add(b.res_prev, request.sampler == Sampler::res_multistep ? floats : 0, setup, head);
  slots.add(b.text, std::size_t(text) * hidden, setup, head);
  slots.add(b.rope, std::size_t(rows) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.curve, std::size_t(steps) * timesteps * curve_dim, setup, head);
  slots.add(b.ranges, std::size_t(steps) * range_count, setup, head);
  slots.add(b.step_curve, std::size_t(timesteps) * curve_dim, setup, head);
  slots.add(b.step_ranges, std::size_t(step_ranges_cap), setup, head);
  if (use_row_mod) {
    b.row_mod_stride = rows;
    slots.add(b.row_mod, std::size_t(steps) * rows, setup, head);
    slots.add(b.step_row_mod, std::size_t(rows), setup, head);
  }
  if (has_video_head_t) {
    const int v_rows = video_segment_rows(layout);
    if (v_rows > 0) {
      b.video_head_stride = v_rows;
      slots.add(b.video_head_t, std::size_t(steps) * v_rows, setup, head);
    }
  }
  const std::size_t plan_state_n =
      max_over_layouts(request, false, [&](const layout::Layout& l) { return plan::state_bytes(attention, l.plan, k_plan_dims); });
  slots.add(b.plan_state, plan_state_n, setup, head);
  slots.add(b.text_rope, std::size_t(text) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.text_order, std::size_t(heads) * text, setup, head);
  slots.add(b.text_range, 1, setup, head);
  slots.add(b.zeros, hidden, setup, head);
  slots.add(b.ones, hidden, setup, head);
  if (b.qkv_chunk > 0) {
    slots.add(b.qkv_stats, std::size_t(block_count * 2) * attn::chunked::stats_floats_per_slot(heads), setup, head);
    slots.add(b.qkv_v_peak_next, std::size_t(heads) * attn::head_dim, attention_in, attend);
  }

  model.plan.step_cache = {};
  if (attention.step_cache == plan::StepCache::tea || attention.step_cache == plan::StepCache::taylor) {
    slots.add(model.plan.step_cache.prev_denoised, round_up(floats, std::size_t(2)) + 8, setup, head);
    if (attention.step_cache == plan::StepCache::taylor)
      slots.add(model.plan.step_cache.prev2_denoised, floats, setup, head);
    model.plan.step_cache.video_floats = video_floats;
  }

  slots.add(b.h, std::size_t(rows) * hidden, inputs, head);
  slots.add(b.video_rows, std::size_t(video_floats), inputs, inputs);
  slots.add(b.audio_rows, request.audio.size(), inputs, inputs);
  slots.add(b.adaln, std::size_t(timesteps) * modalities * 6 * hidden, attention_in, mlp);
  const std::size_t plan_scratch_n =
      max_over_layouts(request, req_cfg, [&](const layout::Layout& l) { return plan::scratch_bytes(attention, l.plan, heads); });
  slots.add(b.plan_scratch, plan_scratch_n, attention_in, attend);
  slots.add(b.attn, std::size_t(rows) * inner, attend, attention_out);
  slots.add(b.y, std::size_t(sc.needs_full_y ? rows : text) * hidden, attention_out, mlp);
  slots.add(b.attn_scratch, b.attn_scratch_bytes, inputs, attend);
  slots.add(b.out_scratch, b.out_scratch_bytes, attention_out, attention_out);
  slots.add(b.mlp_scratch, b.mlp_scratch_bytes, mlp, mlp);
  slots.add(b.ref_branch_scratch, model.ref_lora ? model.ref_lora->scratch_bytes(ref_rows) : 0, attention_in, mlp);
  slots.add(b.head_adaln, std::size_t(timesteps) * 2 * hidden, head, head);
  slots.add(b.head_rows, std::max(std::size_t(video_floats), request.audio.size()), head, head);
  const std::size_t ref_stage_b = model.refiner_pinned ? detail::refiner_stage_layout(model.weights).bytes_for(text) : 0;
  return {ref_stage_b, floats, steps, has_mask};
}

void allocate_dit_heap(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
                       const PreparedLayout& pl, Slots& slots, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const std::size_t dit_peak = slots.peak() + round_up(pl.ref_stage_bytes, std::size_t(256));
  const std::size_t extra_vram =
      cfg_vram_bytes(request, attention, pl.steps, pl.floats) + dwd_capture_bytes(request.layout, !request.dwd_adapter.empty());
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const std::size_t hw_budget_bytes = free_vram + model.arena.capacity() + model.heap.mapped();
  constexpr std::size_t ctx_overhead = std::size_t(450) << 20;
  const std::size_t fixed_vram = ctx_overhead + model.branch_heap.mapped();
  const std::size_t cap = model.vram_budget > fixed_vram ? model.vram_budget - fixed_vram : 0;
  const std::size_t raw_budget_bytes = model.vram_budget > 0 ? std::min(hw_budget_bytes, cap) : hw_budget_bytes;
  const std::size_t budget_bytes = raw_budget_bytes > extra_vram ? raw_budget_bytes - extra_vram : 0;
  constexpr std::size_t safety_bytes = std::size_t(512) << 20;
  const std::size_t heap_used = model.heap.used();

  auto commit_resident = [&](std::size_t keep_bytes, std::size_t floor_bytes) {
    const std::size_t need_arena = std::max(slots.peak(), floor_bytes);
    const bool residency_changed =
        (keep_bytes == heap_used) ? (model.heap.mapped() < heap_used) : (model.heap.mapped() != keep_bytes);
    if (model.graph_cache && (residency_changed || model.arena.capacity() != need_arena)) {
      model.graph_cache->clear();
    }
    if (residency_changed) {
      model.arena.release();
      model.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
      gpu::sync_setup(stream);
    }
    model.heap.pin_host_tail(keep_bytes);
    slots.place_into(model.arena, floor_bytes);
  };
  const bool fits_with_stage = heap_used == 0 || heap_used + std::max(dit_peak, stage_bytes) + safety_bytes <= budget_bytes;
  if (fits_with_stage || heap_used + dit_peak + safety_bytes <= budget_bytes) {
    model.resident_blocks = block_count;
    model.stream_pieces = {};
    if (pl.ref_stage_bytes > 0) {
      const std::size_t slot_b = round_up(pl.ref_stage_bytes, std::size_t(512)) / 2;
      slots.add(b.stream_ring, 2 * slot_b, setup, head);
      model.stream_pieces.slot_bytes = slot_b;
    }
    commit_resident(heap_used, fits_with_stage ? stage_bytes : 0);
  } else {
    const Weights& w = model.weights;
    std::size_t max_block = 0;
    for (int i = 0; i < block_count; ++i) max_block = std::max(max_block, w.block_bytes[i]);
    const std::size_t slot_bytes = std::max(round_up(max_block, std::size_t(256)), round_up(pl.ref_stage_bytes, std::size_t(512)) / 2);
    const std::size_t ring_bytes = 2 * slot_bytes;
    slots.add(b.stream_ring, ring_bytes, setup, head);
    const std::size_t arena_bytes = slots.peak();

    int resident = 0;
    for (int r = block_count - 1; r >= 0; --r) {
      const std::size_t keep = r > 0 ? w.block_offset[r] : w.non_block_bytes;
      if (keep + arena_bytes + safety_bytes <= budget_bytes) { resident = r; break; }
    }
    const std::size_t keep_bytes = resident > 0 ? w.block_offset[resident] : w.non_block_bytes;
    if (keep_bytes + arena_bytes + safety_bytes > budget_bytes) {
      log("dit_stream",
          std::format("warning: tight VRAM even at resident=0 (keep_mib={:.1f} arena_mib={:.1f} safety_mib={:.1f} budget_mib={:.1f})",
                      double(keep_bytes) / (1024.0 * 1024.0), double(arena_bytes) / (1024.0 * 1024.0),
                      double(safety_bytes) / (1024.0 * 1024.0), double(budget_bytes) / (1024.0 * 1024.0)));
    }
    model.resident_blocks = resident;
    commit_resident(keep_bytes, 0);

    model.stream_pieces.slot_bytes = slot_bytes;
    model.stream_pieces.copies.clear();
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int blk = resident; blk < block_count; ++blk)
      model.stream_pieces.copies.push_back(model.heap.host_copies(w.block_offset[blk], w.block_bytes[blk]));
    log("dit_stream",
        std::format("resident={}/{} streamed={} ring_mib={:.1f} arena_mib={:.1f} heap_mib={:.1f}",
                    resident, block_count, block_count - resident, double(ring_bytes) / (1024.0 * 1024.0),
                    double(model.arena.capacity()) / (1024.0 * 1024.0), double(model.heap.mapped()) / (1024.0 * 1024.0)));
  }
  if (!pl.has_mask) b.latents.mask = nullptr;
}

void run_denoise_loop(Model& model, const Request& request, const plan::Settings& attention, bool has_cfg, bool has_dwd,
                      CfgState& cfg, Arena& dwd_cap_arena, DwdCapture& dwd_capture, Result& result,
                      const TimerEvents& timer, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const int steps = int(request.sigmas.size()) - 1;
  const int dwd_video_rows = video_segment_rows(request.layout);
  const std::size_t floats = b.latents.floats;

  StepCacheRunner cache;
  cache.init(model, request, attention);

  auto run_one_step = [&](int step, bool skip) {
    if (step > 0 && request.use_no_kf_layout(request.sigmas[step]) != request.use_no_kf_layout(request.sigmas[step - 1])) {
      auto rebind = [&](const layout::Layout& lay, __nv_bfloat16* rope, plan::Resources& res, void* state) {
        detail::upload(b.positions, lay.positions, stream);
        embed::build_rope(b.positions, lay.rows, model.weights.inv_freq, rope, stream);
        plan::release_caches(res);
        plan::begin(attention, lay.plan, k_plan_dims, res, state, stream);
      };
      if (has_cfg && cfg.req.layout_no_kf.rows > 0)
        rebind(cfg.req.active_layout(request.sigmas[step]), cfg.rope, cfg.plan, cfg.plan_state);
      rebind(request.active_layout(request.sigmas[step]), b.rope, model.plan, b.plan_state);
      b.qkv_stats_valid.fill(false);
    }
    if (skip) {
      cache.run_cached_step(attention, request, b, step, stream);
      return;
    }
    mask_input(request, b.latents, step, b.x, b.x_in, stream);
    const DwdCapture* cap_ptr = nullptr;
    if (has_dwd && step == steps - 1 && dwd_video_rows > 0) {
      dwd_cap_arena.resize(dwd_capture_bytes(request.layout, true));
      Bump da = Bump::over(dwd_cap_arena.at(0), dwd_cap_arena.capacity());
      dwd_capture.video_h = da.alloc<__nv_bfloat16>(std::size_t(dwd_video_rows) * hidden, 256);
      dwd_capture.t_emb = da.alloc<float>(curve_dim, 256);
      cap_ptr = &dwd_capture;
    }
    evaluate_with_capture(model, request, step, attention, b.x_in, b.denoised, cap_ptr, stream);
    if (has_cfg) {
      {
        CfgSwapGuard guard(model, cfg);
        evaluate(model, cfg.req, step, attention, b.x_in, cfg.denoised, stream);
      }
      steps::cfg_combine(b.denoised, cfg.denoised, request.cfg_scale, floats, stream);
    }
    mask_output(request, b.latents, step, b.denoised, stream);
    if (step + 1 < steps) cache.snapshot(b, stream);
    run_step(request, b.latents, step, b.denoised, step > 0 ? b.res_prev : nullptr, b.x, stream);
    if (b.res_prev != nullptr)
      CUDA_CHECK(cudaMemcpyAsync(b.res_prev, b.denoised, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    cache.consec_skips = 0;
  };

  const bool defer_sync = steps > 1 && !cache.active && request.layout_no_kf.rows == 0 &&
                          !(model.progress && model.progress->on_step_x0) && !gpu::is_paced();
  if (defer_sync) {
    std::vector<gpu::Event> marks;
    marks.reserve(std::size_t(steps + 1));
    for (int i = 0; i <= steps; ++i) marks.push_back(gpu::Event::create(0));
    marks[0].record(stream);
    for (int step = 0; step < steps; ++step) {
      perf::Range nvtx_step("dit_step");
      run_one_step(step, false);
      marks[std::size_t(step + 1)].record(stream);
    }
    marks[std::size_t(steps)].sync();
    result.step_ms.reserve(std::size_t(steps));
    for (int step = 0; step < steps; ++step) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, marks[std::size_t(step)], marks[std::size_t(step + 1)]));
      result.step_ms.push_back(double(ms));
    }
    return;
  }

  for (int step = 0; step < steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const bool skip = cache.should_skip(attention, step, steps);
    result.step_ms.push_back(timer.elapsed_ms(stream, [&] { run_one_step(step, skip); }));
    cache.finish_snapshot();
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, step, steps, b.denoised, true,
                                 request.video_t, request.video_h, request.video_w, result.step_ms.back(), stream);
    }
    cache.log_step(attention, step, steps, skip, result.step_ms.back());
  }
}

}

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in,
                cudaStream_t stream) {
  float audio_factor = 1.f;
  if (latents.mask != nullptr) {
    const float sigma = sigma_at(request, step);
    if (request.audio_scale != 1.f) {
      const float sigma_v = std::max(sigma, 1e-6f);
      audio_factor = (sigma_v / shift_sigma(sigma_v, request.shift_video, request.shift_audio)) / request.audio_scale;
    }
  }
  steps::mask_input(x, latents.noise, latents.clean, latents.mask, x_in, latents.video_floats, latents.floats,
                    request.visual_aug, audio_factor, stream, diff_threshold_for_step(request, step, false));
}

void mask_output(const Latents& latents, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream);
}

void mask_output(const Request& request, const Latents& latents, int step, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream,
                     diff_threshold_for_step(request, step, true), latents.video_floats);
}

void step_lcm(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
              cudaStream_t stream) {
  const float sigma_next = sigma_at(request, step + 1);
  if (sigma_next <= 0.f) {
    steps::lcm(denoised, nullptr, x, latents.floats, sigma_next, stream);
    return;
  }
  if (step < 0 || std::size_t(step) >= request.step_noise_video.size())
    throw std::runtime_error("step_lcm: step " + std::to_string(step) + " has no step noise (the request has " +
                             std::to_string(request.step_noise_video.size()) + ")");
  steps::lcm(denoised, latents.step_noise + std::size_t(step) * latents.floats, x, latents.floats, sigma_next, stream);
}

void step_euler(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
                cudaStream_t stream) {
  const float sigma = sigma_at(request, step);
  const float sigma_next = sigma_at(request, step + 1);
  steps::euler(denoised, x, latents.floats, sigma, sigma_next, stream);
}

void step_res_multistep(const Request& request, const Latents& latents, int step, const float* denoised,
                        const float* prev_denoised, float* x, cudaStream_t stream) {
  const float sigma = sigma_at(request, step);
  const float sigma_next = sigma_at(request, step + 1);
  const float sigma_prev = step > 0 ? sigma_at(request, step - 1) : sigma;
  if (step > 0 && prev_denoised == nullptr)
    throw std::runtime_error("step_res_multistep: previous denoised buffer is missing");
  steps::res_multistep(denoised, prev_denoised, x, latents.floats, sigma, sigma_next, sigma_prev, stream);
}

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream) {
  const plan::Settings eff_attn = effective_step_attention(request, attention, false);
  Slots slots;
  const PreparedLayout pl = size_dit_buffers(model, request, eff_attn, slots);
  allocate_dit_heap(model, request, eff_attn, stage_bytes, pl, slots, stream);
}

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const plan::Settings eff_attn = effective_step_attention(request, attention, true);
  const int text = detail::text_rows(request);
  const int steps = int(request.sigmas.size()) - 1;
  const bool has_cfg = has_request_cfg(request);
  const int text_u = has_cfg ? int(request.text_uncond.size() / text_dim) : 0;
  const bool has_dwd = !request.dwd_adapter.empty();

  CfgState cfg;
  CfgGraphGuard cfg_graph_guard{model, has_cfg};
  Buffers& b = model.buffers;
  b.qkv_stats_valid.fill(false);
  b.qkv_cfg_branch = 0;
  upload_request_inputs(model, request, steps, stream);
  detail::init_render_tables(model, request, eff_attn, stream);
  if (has_cfg) prepare_cfg_state(model, request, eff_attn, steps, text_u, b.latents.floats, cfg, stream);

  const std::size_t video_floats = b.latents.video_floats, floats = b.latents.floats;
  Result result;
  TimerEvents timer;
  result.refiner_ms = timer.elapsed_ms(stream, [&] {
    run_refiner(model, b.text_states, text, b.text, stream);
    if (has_cfg) {
      if (text_u != text) detail::init_text_tables(model, text_u, stream);
      CUDA_CHECK(cudaMemcpyAsync(b.text_states, request.text_uncond.data(),
                                 request.text_uncond.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      run_refiner(model, b.text_states, text_u, cfg.text, stream);
    }
  });

  Arena dwd_cap_arena;
  DwdCapture dwd_capture{};
  run_denoise_loop(model, request, eff_attn, has_cfg, has_dwd, cfg, dwd_cap_arena, dwd_capture, result, timer, stream);

  result.video.resize(video_floats);
  result.audio.resize(floats - video_floats);
  {
    gpu::StreamSyncGuard d2h_guard{stream};
    CUDA_CHECK(cudaMemcpyAsync(result.video.data(), b.x, video_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (!result.audio.empty())
      CUDA_CHECK(cudaMemcpyAsync(result.audio.data(), b.x + video_floats, result.audio.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    plan::sync(model.plan);
    if (model.ref_lora) model.ref_lora->sync();
    gpu::sync_download(stream);
    d2h_guard.dismiss();
  }

  if (has_dwd && dwd_capture.video_h != nullptr)
    run_dwd_head(model, request, dwd_capture, cfg, result, stream);
  return result;
}

}

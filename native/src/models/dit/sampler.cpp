// The sampler's step noise count, arena placement, and single-window render loop (step kernels: sampler.cu;
// overlapping MultiDiffusion: windowed.cpp).
#include "models/dit/sampler_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/embed/embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace h3::model {

int noise_count_for(StepKind kind, int steps) {
  if (steps < 1) throw std::runtime_error("sampler: steps must be at least 1, got " + std::to_string(steps));
  switch (kind) {
    case StepKind::lcm: return steps - 1;  // the last sigma is 0: that step draws no noise
    case StepKind::euler:
    case StepKind::piflow: return 0;       // deterministic FlowMatch ODE: draws no step noise
  }
  throw std::runtime_error("sampler: unknown step kind");
}

namespace detail {

StepKind step_kind_of(Sampler sampler) {
  switch (sampler) {
    case Sampler::lcm: return StepKind::lcm;
    case Sampler::euler: return StepKind::euler;
    case Sampler::piflow: return StepKind::piflow;
  }
  throw std::runtime_error("sampler: unknown sampler");
}

int text_rows(const Request& request) { return int(request.text.size() / text_dim); }

bool is_all(const std::vector<float>& values, float value) {
  return std::all_of(values.begin(), values.end(), [&](float v) { return v == value; });
}

void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const int text = text_rows(request);
  const int steps = int(request.sigmas.size()) - 1;
  Buffers& b = model.buffers;

  upload(b.positions, layout.positions, stream);
  embed::build_rope(b.positions, layout.rows, model.weights.inv_freq, b.rope, stream);
  CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(text) * 3 * sizeof(double), stream));
  embed::build_rope(b.positions, text, model.weights.inv_freq, b.text_rope, stream);

  std::vector<float> t(std::size_t(steps) * b.timesteps, 0.f);
  std::vector<norm::Range> ranges(std::size_t(steps) * b.range_count);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step]);
    std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin() + std::size_t(step) * b.timesteps);
    std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin() + std::size_t(step) * b.range_count);
  }
  upload(b.curve_t, t, stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(t.size()), b.curve, stream);
  upload(b.ranges, ranges, stream);

  std::vector<std::int32_t> order(std::size_t(heads) * text);
  for (int head = 0; head < heads; ++head)
    std::iota(order.begin() + std::size_t(head) * text, order.begin() + std::size_t(head + 1) * text, 0);
  upload(b.text_order, order, stream);
  upload(b.text_range, std::vector<norm::Range>{{0, text, 0}}, stream);
  CUDA_CHECK(cudaMemsetAsync(b.zeros, 0, hidden * sizeof(float), stream));
  upload(b.ones, std::vector<float>(hidden, 1.f), stream);
  plan::begin(attention, layout, heads, model.plan, b.plan_state, stream);
}

}  // namespace detail

int noise_count(Sampler sampler, int steps) { return noise_count_for(detail::step_kind_of(sampler), steps); }

namespace {

bool has_request_cfg(const Request& req) {
  return req.cfg_scale > 1.0f && !req.text_uncond.empty() && req.layout_uncond.rows > 0;
}

void run_step(StepKind kind, const Request& request, const Latents& latents, int step, const float* denoised,
              float* x, cudaStream_t stream) {
  switch (kind) {
    case StepKind::lcm: step_lcm(request, latents, step, denoised, x, stream); return;
    case StepKind::euler:
    case StepKind::piflow: step_euler(request, latents, step, denoised, x, stream); return;
  }
}

// The render's phases in order. Every step runs inputs -> (attention_in, attend, attention_out, mlp) per block -> head;
// the refiner runs inputs -> the block phases once before step 0.
enum Phase : int { setup, inputs, attention_in, attend, attention_out, mlp, head };

// Each buffer is declared once, with its size, its phases and the pointer it fills, so its size and where it
// lands can never disagree; place() packs them by lifetime and the pointers are set from the offsets.
class Slots {
 public:
  template <class T>
  void add(T*& pointer, std::size_t count, Phase first, Phase last) {
    slots_.push_back({count * sizeof(std::conditional_t<std::is_void_v<T>, std::byte, T>), first, last});
    targets_.push_back([&pointer](std::byte* at) { pointer = static_cast<T*>(static_cast<void*>(at)); });
  }
  std::size_t peak() const { return place(slots_).peak; }
  void place_into(Arena& arena, std::size_t floor) const {
    const Placement placement = place(slots_);
    arena.resize(std::max(placement.peak, floor));
    for (std::size_t i = 0; i < slots_.size(); ++i) targets_[i](arena.at(placement.offsets[i]));
  }

 private:
  std::vector<Slot> slots_;
  std::vector<std::function<void(std::byte*)>> targets_;
};

// The largest branch scratch any linear asks for, at the rows it runs on (qkv and out on every row, the MLP per chunk).
std::size_t branch_bytes(const Weights& w, int rows, int text) {
  const int chunk = std::min(mlp_rows, rows);
  std::size_t bytes = 0;
  auto need = [&](std::span<const lora::Factors> branch, int n) {
    if (!branch.empty()) bytes = std::max(bytes, lora::branch_scratch_bytes(branch, n));
  };
  need(w.condition_branch, text);
  for (const Block& block : w.blocks)
    for (int i = 0; i < 4; ++i) need(block.branch[i], i < 2 ? rows : chunk);
  for (const RefinerBlock& block : w.refiner)
    for (int i = 0; i < 4; ++i) need(block.branch[i], i < 2 ? text : chunk);
  return bytes;
}

struct EventPair {
  cudaEvent_t marks[2] = {nullptr, nullptr};
  EventPair() {
    try {
      for (cudaEvent_t& mark : marks) CUDA_CHECK(cudaEventCreate(&mark));
    } catch (...) {
      for (cudaEvent_t mark : marks)
        if (mark) cudaEventDestroy(mark);
      throw;
    }
  }
  ~EventPair() {
    for (cudaEvent_t mark : marks)
      if (mark) cudaEventDestroy(mark);
  }
  EventPair(const EventPair&) = delete;
  EventPair& operator=(const EventPair&) = delete;
};

struct CfgState {
  Arena arena;
  plan::Resources plan;
  bool plan_open = false;
  float* denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  norm::Range* ranges = nullptr;
  void* plan_state = nullptr;
  int range_count = 0;
  Request req;

  ~CfgState() {
    if (plan_open) plan::close(plan);
  }
};

struct CfgSwapGuard {
  Model& model;
  CfgState& cfg;
  void swap_all() const {
    Buffers& b = model.buffers;
    std::swap(b.text, cfg.text);
    std::swap(b.rope, cfg.rope);
    std::swap(b.ranges, cfg.ranges);
    std::swap(b.range_count, cfg.range_count);
    std::swap(b.plan_state, cfg.plan_state);
    std::swap(model.plan, cfg.plan);
  }
  CfgSwapGuard(Model& m, CfgState& c) : model(m), cfg(c) {
    swap_all();
    model.buffers.qkv_cfg_branch = 1;
  }
  ~CfgSwapGuard() {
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
  cfg.plan_state = b.alloc<std::byte>(plan_state_bytes, 256);
}

void prepare_cfg_state(Model& model, const Request& request, const RenderExtra& extra, const plan::Settings& attention,
                       int steps, int text_u, std::size_t floats, CfgState& cfg, cudaStream_t stream) {
  using detail::upload;
  cfg.req = request;
  cfg.req.layout = *extra.layout_uncond;
  cfg.req.text.assign(extra.text_uncond.begin(), extra.text_uncond.end());
  const layout::Layout& u_layout = cfg.req.layout;

  for (int step = 0; step < steps; ++step)
    cfg.range_count = std::max(cfg.range_count, int(assign_modulation(cfg.req, request.sigmas[step]).ranges.size()));

  const std::size_t u_plan_state_bytes = plan::state_bytes(attention, u_layout, heads);
  Bump cm = Bump::measure();
  carve_cfg_arena(cm, cfg, floats, text_u, u_layout.rows, steps, u_plan_state_bytes);
  cfg.arena.resize(cm.bytes());
  Bump ca = Bump::over(cfg.arena.at(0), cfg.arena.capacity());
  carve_cfg_arena(ca, cfg, floats, text_u, u_layout.rows, steps, u_plan_state_bytes);

  upload(model.buffers.positions, u_layout.positions, stream);
  embed::build_rope(model.buffers.positions, u_layout.rows, model.weights.inv_freq, cfg.rope, stream);
  std::vector<norm::Range> u_ranges(std::size_t(steps) * cfg.range_count);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(cfg.req, request.sigmas[step]);
    std::copy(mod.ranges.begin(), mod.ranges.end(), u_ranges.begin() + std::size_t(step) * cfg.range_count);
  }
  upload(cfg.ranges, u_ranges, stream);
  cfg.plan = plan::open(attention);
  cfg.plan_open = true;
  plan::begin(attention, u_layout, heads, cfg.plan, cfg.plan_state, stream);
}

void upload_request_inputs(Model& model, const Request& request, StepKind step_kind, int steps, cudaStream_t stream) {
  using detail::upload;
  Buffers& b = model.buffers;
  const Latents& latents = b.latents;
  const std::size_t video_floats = latents.video_floats, floats = latents.floats;
  upload(b.x, request.video, stream);
  if (floats > video_floats) upload(b.x + video_floats, request.audio, stream);
  upload(latents.noise, request.noise_video, stream);
  if (floats > video_floats) upload(latents.noise + video_floats, request.noise_audio, stream);
  upload(latents.clean, request.clean_video, stream);
  if (floats > video_floats) upload(latents.clean + video_floats, request.clean_audio, stream);
  if (latents.mask != nullptr) {
    upload(latents.mask, request.mask_video.empty() ? std::vector<float>(video_floats, 1.f) : request.mask_video, stream);
    if (floats > video_floats) {
      upload(latents.mask + video_floats,
             request.mask_audio.empty() ? std::vector<float>(floats - video_floats, 1.f) : request.mask_audio, stream);
    }
  }
  const int needed_noises = noise_count_for(step_kind, steps);
  for (int i = 0; i < needed_noises && std::size_t(i) < request.step_noise_video.size(); ++i) {
    upload(latents.step_noise + std::size_t(i) * floats, request.step_noise_video[i], stream);
    if (floats > video_floats && std::size_t(i) < request.step_noise_audio.size())
      upload(latents.step_noise + std::size_t(i) * floats + video_floats, request.step_noise_audio[i], stream);
  }
  upload(b.text_states, request.text, stream);
  upload(b.cond_video, request.cond_video, stream);
  upload(b.cond_audio, request.cond_audio, stream);
}

struct StepCacheRunner {
  bool use_tea = false, use_taylor = false, active = false, cache_audio = false;
  float* prev_dev = nullptr;
  float* prev2_dev = nullptr;
  std::size_t video_floats = 0, audio_floats = 0, video_bytes = 0;
  std::vector<float> h_curr, h_prev, h_prev2, h_audio_prev, h_audio_prev2, h_audio_curr;
  bool have_prev = false, have_prev2 = false, have_metric = false;
  int consec_skips = 0;
  float last_rel_l1 = std::numeric_limits<float>::infinity();
  float last_audio_rel_l1 = 0.f;

  void init(const Model& model, const Request& request, const plan::Settings& attention) {
    use_tea = attention.step_cache == plan::StepCache::tea;
    use_taylor = attention.step_cache == plan::StepCache::taylor;
    active = use_tea || use_taylor;
    if (!active) return;

    video_floats = model.buffers.latents.video_floats;
    audio_floats = model.buffers.latents.floats - video_floats;
    video_bytes = video_floats * sizeof(float);
    prev_dev = model.plan.step_cache.prev_denoised;
    prev2_dev = use_taylor ? model.plan.step_cache.prev2_denoised : nullptr;
    if (!prev_dev || model.plan.step_cache.video_floats != video_floats)
      throw std::runtime_error("sampler: step_cache device buffer was not prepared");
    if (use_taylor && !prev2_dev)
      throw std::runtime_error("sampler: taylor prev2 device buffer was not prepared");

    h_curr.resize(video_floats);
    h_prev.resize(video_floats);
    if (use_taylor) h_prev2.resize(video_floats);
    const bool audio_forced = !request.mask_audio.empty() && detail::is_all(request.mask_audio, 0.f);
    cache_audio = !audio_forced && audio_floats > 0;
    if (cache_audio) {
      h_audio_prev.resize(audio_floats);
      h_audio_prev2.resize(audio_floats);
      h_audio_curr.resize(audio_floats);
    }
  }

  bool should_skip(const plan::Settings& attention, int step, int steps) const {
    return active && plan::should_skip_step(attention, step, steps, last_rel_l1, have_metric, have_prev2,
                                            consec_skips, last_audio_rel_l1, cache_audio);
  }

  void run_cached_step(const plan::Settings& attention, StepKind step_kind, const Request& request, Buffers& b,
                       int step, cudaStream_t stream) {
    if (use_tea) {
      CUDA_CHECK(cudaMemcpyAsync(b.denoised, prev_dev, video_bytes, cudaMemcpyDeviceToDevice, stream));
      if (cache_audio)
        CUDA_CHECK(cudaMemcpyAsync(b.denoised + video_floats, h_audio_prev.data(), audio_floats * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(h_prev.data(), prev_dev, video_bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_prev2.data(), prev2_dev, video_bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      plan::forecast_x0(h_prev.data(), h_prev2.data(), h_curr.data(), video_floats, attention.taylor_alpha);
      CUDA_CHECK(cudaMemcpyAsync(b.denoised, h_curr.data(), video_bytes, cudaMemcpyHostToDevice, stream));
      if (cache_audio) {
        plan::forecast_x0(h_audio_prev.data(), h_audio_prev2.data(), h_audio_curr.data(), audio_floats, attention.taylor_alpha);
        CUDA_CHECK(cudaMemcpyAsync(b.denoised + video_floats, h_audio_curr.data(), audio_floats * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      }
    }
    mask_output(b.latents, b.denoised, stream);
    run_step(step_kind, request, b.latents, step, b.denoised, b.x, stream);
    ++consec_skips;
  }

  void snapshot(const Buffers& b, cudaStream_t stream) {
    if (!active) return;
    if (cache_audio) {
      auto& adst = have_prev ? h_audio_curr : h_audio_prev;
      CUDA_CHECK(cudaMemcpyAsync(adst.data(), b.denoised + video_floats, audio_floats * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (have_prev) {
        last_audio_rel_l1 = plan::rel_l1_distance(h_audio_curr.data(), h_audio_prev.data(), audio_floats);
        if (use_taylor) h_audio_prev2 = h_audio_prev;
        h_audio_prev.swap(h_audio_curr);
      }
    }
    auto& dst = have_prev ? h_curr : h_prev;
    CUDA_CHECK(cudaMemcpyAsync(dst.data(), b.denoised, video_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (use_tea) {
      CUDA_CHECK(cudaMemcpyAsync(prev_dev, b.denoised, video_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
      if (have_prev) {
        std::swap(prev_dev, prev2_dev);
        have_prev2 = true;
      }
      CUDA_CHECK(cudaMemcpyAsync(prev_dev, b.denoised, video_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    if (have_prev) {
      last_rel_l1 = plan::rel_l1_distance(h_curr.data(), h_prev.data(), video_floats);
      have_metric = true;
      h_prev.swap(h_curr);
    } else {
      have_prev = true;
    }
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

void run_dwd_head(Model& model, const Request& request, const RenderExtra& extra, const DwdCapture& capture,
                  CfgState& cfg, Result& result, cudaStream_t stream) {
  cfg.arena.release();
  model.arena.release();
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const bool tight_dwd =
      (model.vram_budget > 0 && model.vram_budget <= (std::size_t(12) << 30)) || (free_b < (std::size_t(4) << 30));
  if (tight_dwd) {
    bool parked = false;
    if (model.heap.used() > 0 && !model.heap.is_parked()) { model.heap.park(stream); parked = true; }
    if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked()) { model.branch_heap.park(stream); parked = true; }
    if (parked) perf::state().record_heap_park("dwd_vram");
  }
  std::unique_ptr<SolH3DWDHead> owned_head;
  const SolH3DWDHead* head = extra.dwd_head;
  if (!head) {
    owned_head = SolH3DWDHead::open(extra.dwd_adapter, stream);
    head = owned_head.get();
  }
  DwdOutput dwd = head->decode(capture.video_h, capture.t_emb, request.video_t, request.video_h, request.video_w,
                               model.arena, stream);
  if (extra.dwd_out) {
    *extra.dwd_out = std::move(dwd);
  } else {
    result.dwd_frames = std::move(dwd.frames);
    result.dwd_frame_count = dwd.frame_count;
    result.dwd_width = dwd.width;
    result.dwd_height = dwd.height;
  }
}

}  // namespace

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const bool req_cfg = has_request_cfg(request);
  const int rows = req_cfg ? std::max(layout.rows, request.layout_uncond.rows) : layout.rows;
  const int text = req_cfg ? std::max(detail::text_rows(request), int(request.text_uncond.size() / text_dim))
                           : detail::text_rows(request);
  const int steps = int(request.sigmas.size()) - 1;
  const std::size_t video_floats = request.video.size(), floats = video_floats + request.audio.size();
  if (request.video_h % 2 || request.video_w % 2) throw std::runtime_error("request: the video latent's h and w must be even");

  int timesteps = 0, range_count = 0;
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step]);
    timesteps = std::max(timesteps, int(mod.timesteps.size()));
    range_count = std::max(range_count, int(mod.ranges.size()));
  }

  const linear::Format format = model.profile.precision.weights, bf16 = linear::Format::bf16;
  const linear::Input plain = linear::Input::plain, swiglu = linear::Input::swiglu;
  const int chunk = std::min(mlp_rows, rows), inner = heads * head_dim;
  const int swiglu_chunk = (format == linear::Format::int8 || format == linear::Format::int4)
      ? std::min(rows, model.profile.facts.l2 >= (32ull << 20) ? 6144 : 8192)
      : chunk;
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  b = {};
  b.timesteps = timesteps, b.range_count = range_count, b.swiglu_chunk = swiglu_chunk;
  b.latents.video_floats = video_floats, b.latents.floats = floats;

  bool can_chunk_qkv = linear::is_quantized(format);
  for (const Block& blk : model.weights.blocks) {
    if (!blk.branch[0].empty()) can_chunk_qkv = false;
  }
  const int qkv_chunk = can_chunk_qkv ? plan::resolve_qkv_chunk(attention, rows, model.profile.facts.l2) : 0;
  b.qkv_chunk = qkv_chunk;
  b.qkv_cfg_branch = 0;
  b.qkv_stats_valid.fill(false);

  // One combined attention scratch holds [prefix | tail].
  // Unchunked: prefix holds h1 + codes_qkv (before attend) and dense/Spark operands (during attend); tail holds full qkv.
  // Chunked:   prefix holds dense/Spark operands (kept live across chunks!); tail holds tiny chunked [h1 | codes_qkv | qkv].
  const int qkv_rows = qkv_chunk > 0 ? std::max(qkv_chunk, text) : rows;
  const std::size_t qkv_bytes = std::size_t(qkv_rows) * 3 * inner * sizeof(__nv_bfloat16);
  const std::size_t h1_bytes = round_up(std::size_t(qkv_rows) * hidden * sizeof(__nv_bfloat16), 256);
  const std::size_t codes_qkv_bytes =
      round_up(std::max({linear::coded_bytes(format, plain, qkv_rows, hidden, precision.linear),
                         linear::coded_bytes(bf16, plain, text, hidden),
                         linear::coded_bytes(bf16, plain, text, text_dim)}),
               256);
  std::size_t attn_prefix = 0;
  if (qkv_chunk > 0) {
    attn_prefix = attn::chunked::dense_workspace_bytes(precision.dense, rows, heads);
    if (attention.variant == plan::Variant::spark) {
      const int sparse_n = req_cfg ? std::max(plan::spark_sparse_rows(layout), plan::spark_sparse_rows(request.layout_uncond))
                                   : plan::spark_sparse_rows(layout);
      attn_prefix = std::max(attn_prefix, attn::chunked::spark_workspace_bytes(rows, sparse_n, heads));
    }
    attn_prefix = round_up(attn_prefix, 256);
    b.attn_workspace_bytes = attn_prefix + h1_bytes + codes_qkv_bytes + qkv_bytes;
  } else {
    attn_prefix = std::max(attn::workspace_bytes(precision.dense, rows, heads), h1_bytes + codes_qkv_bytes);
    if (attention.variant == plan::Variant::spark)
      attn_prefix = std::max(attn_prefix, attn::workspace_bytes(precision.sparse, rows, heads));
    attn_prefix = round_up(attn_prefix, 256);
    b.attn_workspace_bytes = attn_prefix + qkv_bytes;
  }
  const bool has_mask = !request.mask_audio.empty() || !request.mask_video.empty();

  Slots slots;
  slots.add(b.latents.noise, floats, setup, head);
  slots.add(b.latents.clean, floats, setup, head);
  slots.add(b.latents.mask, has_mask ? floats : 0, setup, head);
  slots.add(b.latents.step_noise, std::size_t(noise_count(request.sampler, steps)) * floats, setup, head);
  slots.add(b.text_states, std::size_t(text) * text_dim, setup, inputs);
  slots.add(b.cond_video, request.cond_video.size(), setup, head);
  slots.add(b.cond_audio, request.cond_audio.size(), setup, head);
  slots.add(b.positions, std::size_t(rows) * 3, setup, setup);
  slots.add(b.curve_t, std::size_t(steps) * timesteps, setup, setup);
  slots.add(b.x, floats, setup, head);
  slots.add(b.x_in, floats, setup, head);
  slots.add(b.denoised, floats, setup, head);
  slots.add(b.text, std::size_t(text) * hidden, setup, head);
  slots.add(b.rope, std::size_t(rows) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.curve, std::size_t(steps) * timesteps * curve_dim, setup, head);
  slots.add(b.ranges, std::size_t(steps) * range_count, setup, head);
  slots.add(b.plan_state, plan::state_bytes(attention, layout, heads), setup, head);
  slots.add(b.text_rope, std::size_t(text) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.text_order, std::size_t(heads) * text, setup, head);
  slots.add(b.text_range, 1, setup, head);
  slots.add(b.zeros, hidden, setup, head);
  slots.add(b.ones, hidden, setup, head);
  if (qkv_chunk > 0) {
    slots.add(b.qkv_stats, std::size_t(block_count * 2) * attn::chunked::stats_floats_per_slot(heads), setup, head);
    slots.add(b.qkv_v_peak_next, std::size_t(heads) * attn::head_dim, attention_in, attend);
  }

  model.plan.step_cache = {};
  if (attention.step_cache == plan::StepCache::tea || attention.step_cache == plan::StepCache::taylor) {
    slots.add(model.plan.step_cache.prev_denoised, video_floats, setup, head);
    if (attention.step_cache == plan::StepCache::taylor)
      slots.add(model.plan.step_cache.prev2_denoised, video_floats, setup, head);
    model.plan.step_cache.video_floats = video_floats;
  }

  slots.add(b.h, std::size_t(rows) * hidden, inputs, head);
  slots.add(b.video_rows, std::size_t(video_floats), inputs, inputs);
  slots.add(b.audio_rows, request.audio.size(), inputs, inputs);
  slots.add(b.adaln, std::size_t(timesteps) * modalities * 6 * hidden, attention_in, mlp);
  const std::size_t plan_scratch_n = req_cfg
      ? std::max(plan::scratch_bytes(attention, layout, heads), plan::scratch_bytes(attention, request.layout_uncond, heads))
      : plan::scratch_bytes(attention, layout, heads);
  slots.add(b.plan_scratch, plan_scratch_n, attention_in, attend);
  slots.add(b.attn, std::size_t(rows) * inner, attend, attention_out);
  slots.add(b.attn_workspace, b.attn_workspace_bytes, inputs, attend);
  slots.add(b.codes_out,
            std::max(linear::coded_bytes(format, plain, rows, inner, precision.linear),
                     linear::coded_bytes(bf16, plain, text, inner)),
            attention_out, attention_out);

  const bool large_l2 = model.profile.facts.l2 >= (32ull << 20);
  bool needs_full_y = !large_l2 || (format != linear::Format::int8 && format != linear::Format::int4) || model.ref_lora != nullptr;
  bool needs_full_h2 = (format != linear::Format::int8 && format != linear::Format::int4);
  for (const Block& block : model.weights.blocks) {
    if (!block.branch[1].empty() || !block.branch[2].empty() || !block.branch[3].empty()) needs_full_y = true;
    if (!block.branch[2].empty()) needs_full_h2 = true;
    if (format == linear::Format::int4 &&
        !(((block.fc1.group_size == 256 && block.fc1.rank == 32) ||
           (precision.linear != linear::Path::w4a8 && block.fc1.group_size == 128 && block.fc1.rank == 64)) &&
          block.fc1.lora_down != nullptr))
      needs_full_h2 = true;
  }
  slots.add(b.y, std::size_t(needs_full_y ? rows : text) * hidden, attention_out, mlp);
  slots.add(b.h2, std::size_t(needs_full_h2 ? rows : text) * hidden, mlp, mlp);
  slots.add(b.codes_fc1,
            std::max(linear::coded_bytes(format, plain, swiglu_chunk, hidden, precision.linear),
                     linear::coded_bytes(bf16, plain, chunk, hidden)),
            mlp, mlp);
  slots.add(b.fc1, std::max(std::size_t(chunk) * 2 * ffn, std::size_t(swiglu_chunk) * ffn), mlp, mlp);
  slots.add(b.codes_fc2,
            std::max(linear::coded_bytes(format, swiglu, swiglu_chunk, ffn, precision.linear),
                     linear::coded_bytes(bf16, swiglu, chunk, ffn)),
            mlp, mlp);
  slots.add(b.branch_scratch, branch_bytes(model.weights, rows, text), attention_in, mlp);
  const int ref_rows = std::max(0, req_cfg
      ? std::max(layout.ref_video_end - layout.ref_video_begin,
                 request.layout_uncond.ref_video_end - request.layout_uncond.ref_video_begin)
      : layout.ref_video_end - layout.ref_video_begin);
  slots.add(b.ref_branch_scratch, model.ref_lora ? model.ref_lora->scratch_bytes(ref_rows) : 0, attention_in, mlp);
  slots.add(b.head_adaln, std::size_t(timesteps) * 2 * hidden, head, head);
  slots.add(b.head_rows, std::max(std::size_t(video_floats), request.audio.size()), head, head);

  // Decide full-resident vs partial-streaming by real free VRAM: short clips keep all 50 blocks resident;
  // tight-budget or long clips evict tail blocks [R..49] and stream them through a 2-slot Ring.
  const std::size_t dit_peak = slots.peak();
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const std::size_t hw_budget = free_vram + model.arena.capacity() + model.heap.mapped();
  constexpr std::size_t ctx_overhead = std::size_t(450) << 20;
  const std::size_t fixed_vram = ctx_overhead + model.branch_heap.mapped();
  const std::size_t cap = model.vram_budget > fixed_vram ? model.vram_budget - fixed_vram : 0;
  const std::size_t budget = model.vram_budget > 0 ? std::min(hw_budget, cap) : hw_budget;
  constexpr std::size_t safety = std::size_t(512) << 20;
  const std::size_t heap_used = model.heap.used();

  const bool fits_with_stage = heap_used == 0 || heap_used + std::max(dit_peak, stage_bytes) + safety <= budget;
  if (fits_with_stage || heap_used + dit_peak + safety <= budget) {
    model.resident_blocks = block_count;
    model.stream_pieces = {};
    if (model.heap.mapped() < heap_used) {
      model.arena.release();
      model.heap.set_resident(heap_used, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    slots.place_into(model.arena, fits_with_stage ? stage_bytes : 0);
  } else {
    const Weights& w = model.weights;
    std::size_t max_block = 0;
    for (int i = 0; i < block_count; ++i) max_block = std::max(max_block, w.block_bytes[i]);
    const std::size_t slot_bytes = round_up(max_block, 256);
    const std::size_t ring_bytes = 2 * slot_bytes;
    slots.add(b.stream_ring, ring_bytes, setup, head);
    const std::size_t arena_bytes = slots.peak();

    int resident = 0;
    for (int r = block_count - 1; r >= 0; --r) {
      const std::size_t keep = r > 0 ? w.block_offset[r] : w.non_block_bytes;
      if (keep + arena_bytes + safety <= budget) { resident = r; break; }
    }
    const std::size_t keep_bytes = resident > 0 ? w.block_offset[resident] : w.non_block_bytes;
    if (keep_bytes + arena_bytes + safety > budget) {
      log("dit_stream",
          std::format("warning: tight VRAM even at resident=0 (keep_mib={:.1f} arena_mib={:.1f} safety_mib={:.1f} budget_mib={:.1f})",
                      double(keep_bytes) / (1024.0 * 1024.0), double(arena_bytes) / (1024.0 * 1024.0),
                      double(safety) / (1024.0 * 1024.0), double(budget) / (1024.0 * 1024.0)));
    }
    model.resident_blocks = resident;
    model.arena.release();
    model.heap.set_resident(keep_bytes, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slots.place_into(model.arena, 0);

    model.stream_pieces.slot_bytes = slot_bytes;
    model.stream_pieces.copies.clear();
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int blk = resident; blk < block_count; ++blk)
      model.stream_pieces.copies.push_back({Copy{.host = model.heap.host_at(w.block_offset[blk]), .offset = 0, .bytes = w.block_bytes[blk]}});
    log("dit_stream",
        std::format("resident={}/{} streamed={} ring_mib={:.1f} arena_mib={:.1f} heap_mib={:.1f}",
                    resident, block_count, block_count - resident, double(ring_bytes) / (1024.0 * 1024.0),
                    double(model.arena.capacity()) / (1024.0 * 1024.0), double(model.heap.mapped()) / (1024.0 * 1024.0)));
  }
  auto* ws = static_cast<std::byte*>(b.attn_workspace);
  if (qkv_chunk > 0) {
    b.h1 = reinterpret_cast<__nv_bfloat16*>(ws + attn_prefix);
    b.codes_qkv = ws + attn_prefix + h1_bytes;
    b.qkv = reinterpret_cast<__nv_bfloat16*>(ws + attn_prefix + h1_bytes + codes_qkv_bytes);
  } else {
    b.h1 = reinterpret_cast<__nv_bfloat16*>(ws);
    b.codes_qkv = ws + h1_bytes;
    b.qkv = reinterpret_cast<__nv_bfloat16*>(ws + attn_prefix);
  }
  if (!has_mask) b.latents.mask = nullptr;
}

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  RenderExtra extra;
  if (has_request_cfg(request)) {
    extra.text_uncond = request.text_uncond;
    extra.layout_uncond = &request.layout_uncond;
    extra.cfg_scale = request.cfg_scale;
  }
  if (!request.dwd_adapter.empty()) extra.dwd_adapter = request.dwd_adapter;
  return render_ext(model, request, attention, extra, stream);
}

Result render_ext(Model& model, const Request& request, const plan::Settings& attention, const RenderExtra& extra,
                  cudaStream_t stream) {
  using detail::upload;
  const layout::Layout& layout = request.layout;
  const int text = detail::text_rows(request), steps = int(request.sigmas.size()) - 1;
  const StepKind step_kind = extra.step_override.value_or(detail::step_kind_of(request.sampler));
  const bool has_cfg =
      extra.cfg_scale > 1.0f && !extra.text_uncond.empty() && extra.layout_uncond != nullptr && extra.layout_uncond->rows > 0;
  const int text_u = has_cfg ? int(extra.text_uncond.size() / text_dim) : 0;
  const bool has_dwd = extra.dwd_head != nullptr || !extra.dwd_adapter.empty();

  // Re-prepare for max(layout, u_layout) whenever render_ext receives CFG fields not already sized by prepare().
  const bool cfg_unsized = has_cfg && (!has_request_cfg(request) ||
                                       request.layout_uncond.rows != extra.layout_uncond->rows ||
                                       int(request.text_uncond.size() / text_dim) != text_u);
  if (cfg_unsized) {
    Request sized = request;
    sized.cfg_scale = extra.cfg_scale;
    sized.layout_uncond = *extra.layout_uncond;
    sized.text_uncond.assign(extra.text_uncond.begin(), extra.text_uncond.end());
    prepare(model, sized, attention, 0, stream);
  }

  Buffers& b = model.buffers;
  b.qkv_stats_valid.fill(false);
  b.qkv_cfg_branch = 0;
  const std::size_t video_floats = b.latents.video_floats, floats = b.latents.floats;
  upload_request_inputs(model, request, step_kind, steps, stream);
  detail::init_render_tables(model, request, attention, stream);

  Result result;
  EventPair events;
  auto elapsed = [&](auto&& work) {
    CUDA_CHECK(cudaEventRecord(events.marks[0], stream));
    work();
    CUDA_CHECK(cudaEventRecord(events.marks[1], stream));
    CUDA_CHECK(cudaEventSynchronize(events.marks[1]));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, events.marks[0], events.marks[1]));
    return double(ms);
  };

  CfgState cfg;
  if (has_cfg) prepare_cfg_state(model, request, extra, attention, steps, text_u, floats, cfg, stream);

  result.refiner_ms = elapsed([&] {
    run_refiner(model, b.text_states, text, b.text, stream);
    if (has_cfg) {
      if (text_u != text) {
        CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(text_u) * 3 * sizeof(double), stream));
        embed::build_rope(b.positions, text_u, model.weights.inv_freq, b.text_rope, stream);
        std::vector<std::int32_t> order_u(std::size_t(heads) * text_u);
        for (int head = 0; head < heads; ++head)
          std::iota(order_u.begin() + std::size_t(head) * text_u, order_u.begin() + std::size_t(head + 1) * text_u, 0);
        upload(b.text_order, order_u, stream);
        upload(b.text_range, std::vector<norm::Range>{{0, text_u, 0}}, stream);
      }
      CUDA_CHECK(cudaMemcpyAsync(b.text_states, extra.text_uncond.data(),
                                 extra.text_uncond.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      run_refiner(model, b.text_states, text_u, cfg.text, stream);
    }
  });

  Arena dwd_cap_arena;
  DwdCapture dwd_capture{};
  const auto vid_seg = std::find_if(layout.segments.begin(), layout.segments.end(),
                                    [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  const int dwd_video_rows = (vid_seg != layout.segments.end()) ? (vid_seg->end - vid_seg->begin) : 0;

  StepCacheRunner cache;
  cache.init(model, request, attention);

  for (int step = 0; step < steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const bool skip = cache.should_skip(attention, step, steps);
    result.step_ms.push_back(elapsed([&] {
      if (skip) {
        cache.run_cached_step(attention, step_kind, request, b, step, stream);
        return;
      }
      mask_input(request, b.latents, step, b.x, b.x_in, stream);
      const DwdCapture* cap_ptr = nullptr;
      if (has_dwd && step == steps - 1 && dwd_video_rows > 0) {
        Bump dm = Bump::measure();
        dm.alloc<__nv_bfloat16>(std::size_t(dwd_video_rows) * hidden, 256);
        dm.alloc<float>(curve_dim, 256);
        dwd_cap_arena.resize(dm.bytes());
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
        cfg_combine(b.denoised, cfg.denoised, extra.cfg_scale, floats, stream);
      }
      mask_output(b.latents, b.denoised, stream);
      if (step + 1 < steps) cache.snapshot(b, stream);
      run_step(step_kind, request, b.latents, step, b.denoised, b.x, stream);
      cache.consec_skips = 0;
    }));
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, step, steps, b.denoised, true,
                                 request.video_t, request.video_h, request.video_w, result.step_ms.back(), stream);
    }
    cache.log_step(attention, step, steps, skip, result.step_ms.back());
  }

  result.video.resize(video_floats);
  result.audio.resize(floats - video_floats);
  CUDA_CHECK(cudaMemcpyAsync(result.video.data(), b.x, video_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
  if (!result.audio.empty())
    CUDA_CHECK(cudaMemcpyAsync(result.audio.data(), b.x + video_floats, result.audio.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  plan::sync(model.plan);
  if (model.ref_lora) model.ref_lora->sync();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  if (has_dwd && dwd_capture.video_h != nullptr)
    run_dwd_head(model, request, extra, dwd_capture, cfg, result, stream);
  return result;
}

}  // namespace h3::model

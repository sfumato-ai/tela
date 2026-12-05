#include "plan/plan.h"

#include "core/check.h"
#include "core/config.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::plan {

struct AdaptiveBoundary {
  std::unique_ptr<Pinned> h24, h30;
  std::size_t bytes = 0;

  void release() noexcept {
    h24.reset();
    h30.reset();
    bytes = 0;
  }

  void prepare(std::size_t boundary_bytes, std::size_t copy_bytes) {
    bytes = 0;
    if (boundary_bytes == 0) return;
    const std::size_t owned = (h24 ? h24->size() : 0) + (h30 ? h30->size() : 0);
    if (2 * boundary_bytes > host_pin_budget_bytes(owned)) {
      release();
      return;
    }
    const std::size_t headroom = os::host_pin_headroom_bytes();
    if (!h24 || h24->size() < boundary_bytes) h24 = try_pin(boundary_bytes, headroom);
    if (!h30 || h30->size() < boundary_bytes) h30 = try_pin(boundary_bytes, headroom);
    bytes = copy_bytes;
  }
};

namespace {

using parse::fail;
using parse::number;

constexpr int default_reuse_blocks = 30;
constexpr int adaptive_step1_blocks = 24;
constexpr int adaptive_step2_blocks = 30;
constexpr int adaptive_max_blocks = 36;
constexpr int spark_min_sparse_rows = 17 * attn::tile;
constexpr int spark_max_sparse_rows = 16 * 8192;
constexpr double k_ref_cache_auto_ratio = 0.35;

bool spark_rows_in_range(const layout::Layout& layout) {
  const int sparse = spark_sparse_rows(layout);
  return sparse >= spark_min_sparse_rows && sparse <= spark_max_sparse_rows;
}

void log_spark_fallback(const layout::Layout& layout) {
  log("plan", "spark_fallback=dense sparse_rows=" + std::to_string(spark_sparse_rows(layout)) +
                  " valid=[" + std::to_string(spark_min_sparse_rows) + "," + std::to_string(spark_max_sparse_rows) + "]");
}

int cached_reuse_blocks(const ReuseCache* cache, int reusable, int heads, int max_blocks) {
  if (!cache || reusable <= 0 || max_blocks <= 0) return 0;
  const std::size_t host = cache->host_bytes(), b_bytes = ReuseCache::boundary_bytes(reusable),
                    s_bytes = ReuseCache::slot_bytes(reusable, heads);
  return (host >= b_bytes && s_bytes > 0) ? std::min(max_blocks, int((host - b_bytes) / s_bytes)) : 0;
}

bool parse_on_off(std::string_view key, std::string_view value) {
  if (value.empty() || value == "on" || value == "1") return true;
  if (value == "off" || value == "0") return false;
  fail(key, value, "on or off");
}

void parse_ref_cache(Settings& settings, std::string_view key, std::string_view value) {
  const std::string low = parse::ascii_lower(value);
  settings.has_explicit_ref_cache = true;
  if (low == "off" || low == "false") {
    settings.ref_cache = RefCache::off;
    settings.ref_cache_mask = 0;
    return;
  }
  if (low.empty() || low == "dna" || low == "on" || low == "true") {
    settings.ref_cache = RefCache::on;
    settings.ref_cache_mask = 0;
    return;
  }
  if (low == "auto") {
    settings.ref_cache = RefCache::auto_;
    settings.ref_cache_mask = 0;
    return;
  }
  std::string_view steps_sv = low;
  if (steps_sv.starts_with("dna:")) steps_sv.remove_prefix(4);
  if (steps_sv.empty()) fail(key, value, "off, auto, dna, or dna:<steps> (e.g. dna:0,3)");
  std::uint64_t mask = 1ULL;
  for (std::size_t from = 0;;) {
    const std::size_t comma = steps_sv.find(',', from);
    const std::string_view part = steps_sv.substr(from, comma == std::string_view::npos ? comma : comma - from);
    if (part.empty()) fail(key, value, "off, auto, dna, or dna:<steps> (e.g. dna:0,3)");
    const int step = number<int>(key, value, part);
    if (step < 0 || step >= 64) fail(key, value, "step index must be in [0, 63]");
    mask |= (std::uint64_t(1) << step);
    if (comma == std::string_view::npos) break;
    from = comma + 1;
  }
  settings.ref_cache = RefCache::steps;
  settings.ref_cache_mask = mask;
}

}

Resources::Resources() = default;
Resources::~Resources() = default;
Resources::Resources(Resources&&) noexcept = default;
Resources& Resources::operator=(Resources&&) noexcept = default;

int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t) {
  if (settings.qkv_chunk == 0) return 0;
  if (settings.qkv_chunk > 0) return rows > settings.qkv_chunk ? settings.qkv_chunk : 0;
  return rows > 32768 ? 4096 : 0;
}

bool is_dense_step(const Settings& settings, const Position& at) {
  if (settings.variant == Variant::dense || at.step < warmup_steps(settings, at.steps) || at.layout->rows < settings.min_rows)
    return true;
  if (!spark_rows_in_range(*at.layout)) {
    if (at.block == 0 && at.step == warmup_steps(settings, at.steps)) log_spark_fallback(*at.layout);
    return true;
  }
  return false;
}

std::size_t dense_state_bytes(const layout::Layout& layout, int heads) {
  return 2 * std::size_t(heads) * layout.rows * sizeof(std::int32_t);
}

int warmup_steps(const Settings& settings, int steps) { return int(std::ceil(float(steps) * settings.warmup)); }

int reusable_begin(const layout::Layout& layout) {
  int tail = layout.reusable_begin;
  for (const layout::Segment& s : layout.segments)
    if (s.kind == layout::Kind::cond || s.kind == layout::Kind::cond_audio) return tail;
  for (const layout::Segment& s : layout.segments)
    if (s.kind == layout::Kind::ref_img && s.t > 1) tail = std::min(tail, int(layout.engine_row[s.begin]));
  return tail;
}

bool ref_cache_active(const Settings& settings, const layout::Layout& layout) {
  if (settings.ref_cache == RefCache::off || layout.rows <= 0) return false;
  const int reusable = layout.rows - reusable_begin(layout);
  if (reusable <= 0) return false;
  if (settings.ref_cache == RefCache::auto_)
    return double(reusable) / double(layout.rows) >= k_ref_cache_auto_ratio;
  return true;
}

bool ref_cache_is_full_step(const Settings& settings, int step, int steps) {
  if (settings.ref_cache == RefCache::off) return false;
  if (step == 0) return true;
  if (settings.ref_cache == RefCache::steps)
    return step > 0 && step < 64 && ((settings.ref_cache_mask >> step) & 1ULL) != 0;
  return steps > 8 && step == steps / 2;
}

std::string ref_cache_steps_label(const Settings& settings, int steps) {
  if (settings.ref_cache == RefCache::off) return {};
  if (settings.ref_cache != RefCache::steps)
    return steps > 8 ? ("0," + std::to_string(steps / 2)) : std::string("0");
  const int limit = std::min(64, std::max(1, steps));
  std::string out = "0";
  for (int s = 1; s < limit; ++s)
    if ((settings.ref_cache_mask >> s) & 1ULL) out += "," + std::to_string(s);
  return out;
}

std::string ref_cache_mode_label(const Settings& settings) {
  if (settings.ref_cache == RefCache::off) return "off";
  if (settings.ref_cache == RefCache::on) return "dna";
  if (settings.ref_cache == RefCache::auto_) return "auto";
  std::string out = "dna:0";
  for (int s = 1; s < 64; ++s)
    if ((settings.ref_cache_mask >> s) & 1ULL) out += "," + std::to_string(s);
  return out;
}

void record_ref_cache_perf(const Settings& settings, const layout::Layout& layout, int steps,
                           const Resources& resources) {
  if (!ref_cache_active(settings, layout) || !resources.cache || resources.cache->host_bytes() == 0) return;
  const int reusable = layout.rows - reusable_begin(layout);
  const int ref_pct = int(std::lround(100.0 * double(reusable) / std::max(1, layout.rows)));
  perf::state().ref_cache = {.active = true, .steps = ref_cache_steps_label(settings, steps), .ref_pct = ref_pct};
}

int reuse_max_blocks(const Settings& settings) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return model::block_count;
  if (settings.reuse_blocks <= 0) return 0;
  return settings.reuse_adaptive ? std::min(adaptive_max_blocks, model::block_count) : settings.reuse_blocks;
}

int reuse_max_blocks(const Settings& settings, const layout::Layout& layout) {
  if (ref_cache_active(settings, layout)) return model::block_count;
  if (settings.reuse_blocks <= 0) return 0;
  return settings.reuse_adaptive ? std::min(adaptive_max_blocks, model::block_count) : settings.reuse_blocks;
}

int reuse_blocks_for_step(const Settings& settings, int step, int) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return model::block_count;
  if (settings.reuse_blocks <= 0 || step < settings.reuse_anchor) return 0;
  if (!settings.reuse_adaptive) return settings.reuse_blocks;
  const int rel = step - settings.reuse_anchor;
  if (rel == 1) return std::min(adaptive_step1_blocks, model::block_count);
  if (rel == 2) return std::min(adaptive_step2_blocks, model::block_count);
  return reuse_max_blocks(settings);
}

int reuse_blocks_for_step(const Settings& settings, const Position& at) {
  if (at.layout && ref_cache_active(settings, *at.layout)) return model::block_count;
  return reuse_blocks_for_step(settings, at.step, at.steps);
}

attn::Rows decide_rows(const Settings& settings, const Position& at) {
  const layout::Layout& layout = *at.layout;
  const int tail = reusable_begin(layout);
  if (ref_cache_active(settings, layout)) {
    if (at.block >= model::block_count || tail >= layout.rows) return {layout.rows, attn::Reuse::none};
    return ref_cache_is_full_step(settings, at.step, at.steps) ? attn::Rows{layout.rows, attn::Reuse::store}
                                                               : attn::Rows{tail, attn::Reuse::load};
  }
  const int depth = reuse_blocks_for_step(settings, at.step, at.steps);
  if (depth <= 0 || at.block >= depth || tail >= layout.rows || at.step < settings.reuse_anchor)
    return {layout.rows, attn::Reuse::none};
  return at.step == settings.reuse_anchor ? attn::Rows{layout.rows, attn::Reuse::store}
                                          : attn::Rows{tail, attn::Reuse::load};
}

float rel_l1_distance(const float* curr, const float* prev, std::size_t count) {
  double diff = 0.0, ref = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    diff += std::abs(double(curr[i]) - double(prev[i]));
    ref += std::abs(double(prev[i]));
  }
  return float(diff / (ref + 1e-8));
}

void forecast_x0(const float* prev, const float* prev2, float* out, std::size_t count, float alpha) {
  const double w1 = 1.0 + double(alpha), w2 = -double(alpha);
  for (std::size_t i = 0; i < count; ++i) out[i] = float(w1 * double(prev[i]) + w2 * double(prev2[i]));
}

bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1, bool check_audio) {
  if (steps < 5) return false;
  if (steps >= 12) {
    const int warmup = int(std::lround(0.24 * steps)), cooldown = int(std::lround(0.20 * steps));
    if (step < warmup || step >= steps - cooldown || consec_skips >= 2 || !have_metric) return false;
    if (settings.step_cache == StepCache::taylor && !have_prev2) return false;
    if (settings.step_cache != StepCache::tea && settings.step_cache != StepCache::taylor) return false;
    return last_rel_l1 <= settings.tea_threshold && (!check_audio || last_audio_rel_l1 <= settings.tea_threshold);
  }
  if (step < 3 || step >= steps - 1 || consec_skips > 0) return false;
  if (settings.step_cache == StepCache::tea) return have_metric && last_rel_l1 <= settings.tea_threshold;
  if (settings.step_cache == StepCache::taylor) return have_prev2 && step == steps - 2;
  return false;
}

Resources open(const Settings& settings) {
  Resources resources;
  if (settings.variant == Variant::spark) resources.reblock_cache = std::make_unique<ReblockCache>();
  if (reuse_max_blocks(settings) > 0 || settings.ref_cache != RefCache::off) {
    resources.cache = std::make_unique<ReuseCache>();
    if (settings.reuse_adaptive) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
  }
  return resources;
}

void close(Resources& resources) {
  resources.cache.reset();
  resources.adaptive_boundaries.reset();
  resources.reblock_cache.reset();
  resources.step_cache = {};
}

void release_caches(Resources& resources) {
  sync(resources);
  if (resources.cache) resources.cache->release();
  if (resources.reblock_cache) resources.reblock_cache->release();
  if (resources.adaptive_boundaries) resources.adaptive_boundaries->release();
}

void sync(const Resources& resources) {
  if (resources.cache) gpu::sync_download(resources.cache->copy_stream());
  if (resources.reblock_cache) resources.reblock_cache->sync();
}

std::size_t state_bytes(const Settings& settings, const layout::Layout& layout, int heads) {
  const bool use_spark = settings.variant == Variant::spark && spark_rows_in_range(layout);
  std::size_t bytes = dense_state_bytes(layout, heads) + (use_spark ? spark_state_bytes(layout, heads) : 0);
  if (reuse_max_blocks(settings, layout) > 0) {
    const int reusable = layout.rows - reusable_begin(layout);
    if (reusable > 0) bytes = round_up(bytes, 256) + ReuseCache::slot_bytes(reusable, heads);
  }
  return bytes;
}

std::size_t scratch_bytes(const Settings& settings, const layout::Layout& layout, int heads) {
  return (settings.variant == Variant::spark && spark_rows_in_range(layout)) ? spark_scratch_bytes(layout, heads) : 0;
}

void begin(const Settings& settings, const layout::Layout& layout, int heads, Resources& resources, void* state,
           cudaStream_t stream) {
  const std::vector<std::int32_t> tables = dense_order(layout, heads);
  CUDA_CHECK(cudaMemcpyAsync(state, tables.data(), tables.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  std::size_t used = dense_state_bytes(layout, heads);
  const bool ref_active = ref_cache_active(settings, layout);
  if (settings.variant == Variant::spark) {
    if (spark_rows_in_range(layout)) {
      begin_spark(layout, heads, static_cast<char*>(state) + used, stream, ref_active);
      if (!resources.reblock_cache) resources.reblock_cache = std::make_unique<ReblockCache>();
      resources.reblock_cache->prepare(model::block_count, spark_sparse_rows(layout), heads);
      used += spark_state_bytes(layout, heads);
    } else {
      log_spark_fallback(layout);
    }
  }
  const int max_blocks = reuse_max_blocks(settings, layout);
  const int reusable = max_blocks > 0 ? layout.rows - reusable_begin(layout) : 0;
  if (reusable <= 0) return;
  if (!resources.cache) throw std::runtime_error("plan::begin: reuse enabled without an open ReuseCache");
  resources.cache->prepare(max_blocks, reusable, heads, static_cast<char*>(state) + round_up(used, 256), stream);
  const int eff_max = cached_reuse_blocks(resources.cache.get(), reusable, heads, max_blocks);
  if (!ref_active && settings.reuse_adaptive && eff_max > adaptive_step1_blocks) {
    if (!resources.adaptive_boundaries) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
    resources.adaptive_boundaries->prepare(ReuseCache::boundary_bytes(reusable),
                                           std::size_t(reusable) * model::hidden * sizeof(__nv_bfloat16));
  } else if (resources.adaptive_boundaries) {
    resources.adaptive_boundaries->bytes = 0;
  }
}

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void*, __nv_bfloat16* h,
                       cudaStream_t stream) {
  attn::Rows rows = decide_rows(settings, at);
  const bool ref_active = ref_cache_active(settings, *at.layout);
  const int max_blocks = reuse_max_blocks(settings, *at.layout);
  if (max_blocks <= 0 || !resources.cache) return rows;
  const int tail = reusable_begin(*at.layout), reusable = at.layout->rows - tail;
  if (reusable <= 0) return rows;

  const int eff_max = cached_reuse_blocks(resources.cache.get(), reusable, model::heads, max_blocks);
  const auto& ab = resources.adaptive_boundaries;
  const bool use_ab = !ref_active && settings.reuse_adaptive;
  const bool have_ab = use_ab && ab && ab->bytes > 0;
  int depth = std::min(reuse_blocks_for_step(settings, at), eff_max);
  if (use_ab && !have_ab && depth > 0) depth = eff_max;
  if (eff_max <= 0 || depth <= 0 || at.block >= depth) rows = {at.layout->rows, attn::Reuse::none};
  if (eff_max <= 0) return rows;

  __nv_bfloat16* h_tail = h ? h + std::size_t(tail) * model::hidden : nullptr;
  auto boundary_buf = [&](int b) -> void* {
    if (!have_ab || b >= eff_max) return nullptr;
    return b == adaptive_step1_blocks ? ab->h24->data() : (b == adaptive_step2_blocks ? ab->h30->data() : nullptr);
  };
  const bool is_store_step =
      ref_active ? ref_cache_is_full_step(settings, at.step, at.steps) : (at.step == settings.reuse_anchor);
  const bool is_load_step =
      ref_active ? (!is_store_step && depth > 0) : (at.step > settings.reuse_anchor && depth > 0);
  if (is_store_step && h_tail) {
    if (void* dst = boundary_buf(at.block))
      CUDA_CHECK(cudaMemcpyAsync(dst, h_tail, ab->bytes, cudaMemcpyDeviceToHost, stream));
    if (at.block == eff_max) resources.cache->store_boundary(h_tail, stream);
  } else if (is_load_step) {
    if (at.block == 0) {
      resources.cache->begin_load_step(stream);
    } else if (at.block == depth && h_tail) {
      if (void* src = boundary_buf(depth))
        CUDA_CHECK(cudaMemcpyAsync(h_tail, src, ab->bytes, cudaMemcpyHostToDevice, stream));
      else if (depth == eff_max)
        resources.cache->load_boundary(h_tail, stream);
    }
  }
  return rows;
}

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream) {
  if (rows.reuse == attn::Reuse::store) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse store without an open ReuseCache");
    __nv_bfloat16* slot = resources.cache->acquire_store(at.block, stream);
    attn::extract_reuse_kv(attn::source(args, args.rows), reusable_begin(*at.layout), args.rows, args.heads, slot, stream);
    resources.cache->commit_store(at.block, stream);
  } else if (rows.reuse == attn::Reuse::load) {
    if (!resources.cache) throw std::runtime_error("plan::make: reuse load without an open ReuseCache");
    const int reusable = at.layout->rows - reusable_begin(*at.layout);
    const int eff_depth = std::min(reuse_blocks_for_step(settings, at),
                                   cached_reuse_blocks(resources.cache.get(), reusable, args.heads,
                                                       reuse_max_blocks(settings, *at.layout)));
    const __nv_bfloat16* slot = resources.cache->acquire_load(at.block, stream);
    attn::fill_reuse_qkv(attn::source(args, rows.active_rows), rows.active_rows, args.rows, args.heads, slot,
                         const_cast<__nv_bfloat16*>(args.qkv), stream);
    resources.cache->release_load(at.block, stream, at.block + 1 < eff_depth);
  }
  attn::Plan plan = is_dense_step(settings, at)
                        ? make_dense(at, args, state)
                        : make_spark(settings, at, rows, args, resources.reblock_cache.get(),
                                     static_cast<char*>(state) + dense_state_bytes(*at.layout, args.heads), scratch,
                                     stream);
  plan.rows = rows;
  return plan;
}

void finish(const Settings&, const Position&, const attn::Plan&, Resources& resources, void*, __nv_bfloat16*,
            cudaStream_t stream) {
  if (resources.reblock_cache) resources.reblock_cache->wait_d2h(stream);
}

bool set(Settings& settings, std::string_view key, std::string_view value) {
  std::string k(key);
  std::replace(k.begin(), k.end(), '_', '-');
  auto set_default_reuse = [&](bool enable_adaptive) {
    if (settings.reuse_explicit) return;
    settings.reuse_blocks = enable_adaptive ? default_reuse_blocks : 0;
    settings.reuse_adaptive = enable_adaptive;
  };
  if (k == "spark") {
    settings.variant = parse_on_off(key, value) ? Variant::spark : Variant::dense;
  } else if (k == "spark-warmup") {
    const float v = number<float>(key, value, value);
    if (!(v >= 0.f && v <= 1.f)) fail(key, value, "must be in [0, 1]");
    settings.warmup = v;
  } else if (k == "spark-min-rows") {
    const int v = number<int>(key, value, value);
    if (v < 0) fail(key, value, "must be 0 or more");
    settings.min_rows = v;
  } else if (k == "spark-topk") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && v < 1.f)) fail(key, value, "must be in (0, 1)");
    settings.topk = v;
  } else if (k == "spark-tau") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && v < std::numeric_limits<float>::infinity())) fail(key, value, "must be positive and finite");
    settings.tau = v;
  } else if (k == "step-cache") {
    if (value == "off") {
      settings.step_cache = StepCache::off;
      settings.reuse_blocks = 0;
      settings.reuse_adaptive = settings.reuse_explicit = false;
    } else if (value == "reuse") {
      settings.step_cache = StepCache::reuse;
      set_default_reuse(true);
    } else if (value == "tea" || value == "reuse+tea") {
      settings.step_cache = StepCache::tea;
      set_default_reuse(value == "reuse+tea");
    } else if (value == "taylor" || value == "reuse+taylor") {
      settings.step_cache = StepCache::taylor;
      set_default_reuse(value == "reuse+taylor");
    } else {
      fail(key, value, "off, reuse, tea, taylor, reuse+tea or reuse+taylor");
    }
  } else if (k == "step-cache-thresh") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && std::isfinite(v))) fail(key, value, "must be positive and finite");
    settings.tea_threshold = v;
  } else if (k == "step-cache-alpha") {
    const float v = number<float>(key, value, value);
    if (!(std::isfinite(v) && v >= -1.f && v <= 2.f)) fail(key, value, "must be finite and in [-1, 2]");
    settings.taylor_alpha = v;
  } else if (k == "qkv-chunk") {
    if (value == "auto") settings.qkv_chunk = -1;
    else if (value == "off" || value == "0" || value == "false") settings.qkv_chunk = 0;
    else {
      const int n = number<int>(key, value, value);
      if (n < 64 || (n % 64) != 0) fail(key, value, "must be auto, off, or a positive multiple of 64");
      settings.qkv_chunk = n;
    }
  } else if (k == "reuse-schedule") {
    if (value != "adaptive" && value != "flat") fail(key, value, "adaptive or flat");
    const bool adaptive = (value == "adaptive");
    settings.reuse_adaptive = adaptive;
    settings.reuse_explicit = !adaptive;
    settings.reuse_blocks = (!adaptive && settings.reuse_blocks > 0) ? settings.reuse_blocks : default_reuse_blocks;
    if (settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
  } else if (k == "reuse") {
    const bool on = parse_on_off(key, value);
    settings.reuse_explicit = on;
    settings.reuse_adaptive = false;
    settings.reuse_blocks = on ? (settings.reuse_blocks > 0 ? settings.reuse_blocks : default_reuse_blocks) : 0;
    if (on && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (!on && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (k == "reuse-blocks") {
    const int n = number<int>(key, value, value);
    if (n < 0 || n > model::block_count) fail(key, value, "must be in [0, " + std::to_string(model::block_count) + "]");
    settings.reuse_blocks = n;
    settings.reuse_adaptive = false;
    settings.reuse_explicit = n > 0;
    if (n > 0 && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (n == 0 && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (k == "reuse-anchor") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 or more");
    settings.reuse_anchor = n;
  } else if (k == "cuda-graph") {
    const std::string v = parse::ascii_lower(value);
    if (v.empty() || v == "on" || v == "1" || v == "true") settings.cuda_graph = CudaGraph::on;
    else if (v == "off" || v == "0" || v == "false") settings.cuda_graph = CudaGraph::off;
    else if (v == "auto") settings.cuda_graph = CudaGraph::auto_;
    else fail(key, value, "off, on, or auto");
  } else if (k == "ref-cache") {
    parse_ref_cache(settings, key, value);
  } else {
    return false;
  }
  return true;
}

}

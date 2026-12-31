#include "plan/plan.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/scope_guard.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela::plan {

struct AdaptiveBoundary {
  std::unique_ptr<Pinned> h_step1, h_step2;
  std::size_t bytes = 0;

  std::size_t host_bytes() const noexcept {
    return (h_step1 ? h_step1->size() : 0u) + (h_step2 ? h_step2->size() : 0u);
  }

  void release() noexcept {
    h_step1.reset();
    h_step2.reset();
    bytes = 0;
  }

  void release_synced(int device, cudaStream_t compute) noexcept {
    if (compute && (h_step1 || h_step2)) {
      const gpu::NothrowDeviceGuard dg(device);
      gpu::drain_teardown(compute);
    }
    release();
  }

  void prepare(std::size_t boundary_bytes, std::size_t copy_bytes, int device, cudaStream_t compute) {
    bytes = 0;
    if (boundary_bytes == 0) {
      release_synced(device, compute);
      return;
    }
    const std::size_t owned = (h_step1 ? h_step1->size() : 0) + (h_step2 ? h_step2->size() : 0);
    if (2 * boundary_bytes > host_pin_budget_bytes(owned, device)) {
      release_synced(device, compute);
      return;
    }
    const bool need_h1 = !h_step1 || h_step1->size() < boundary_bytes;
    const bool need_h2 = !h_step2 || h_step2->size() < boundary_bytes;
    if (need_h1 || need_h2) {
      if (compute && (h_step1 || h_step2)) {
        const gpu::DeviceGuard dg(device);
        gpu::sync_setup(compute);
      }
      if (need_h1) h_step1.reset();
      if (need_h2) h_step2.reset();
      const std::size_t headroom = os::host_pin_headroom_bytes();
      if (need_h1) h_step1 = try_pin(boundary_bytes, headroom);
      if (need_h2) h_step2 = try_pin(boundary_bytes, headroom);
    }
    if (!h_step1 || !h_step2) {
      release();
      return;
    }
    bytes = copy_bytes;
  }
};

struct TableStage {
  std::unique_ptr<Pinned> buf;
  gpu::Event done;
  int device = -1;
  mutable bool in_flight = false;

  ~TableStage() noexcept { release(); }

  std::size_t host_bytes() const noexcept { return (buf && buf->is_pinned()) ? buf->size() : 0u; }

  void wait() const noexcept {
    if (!in_flight || !done) return;
    const gpu::NothrowDeviceGuard dg(device);
    gpu::drain_teardown(done);
    in_flight = false;
  }

  void release() noexcept {
    wait();
    const gpu::NothrowDeviceGuard dg(device);
    done.reset();
    buf.reset();
    device = -1;
  }

  void upload(void* dst, const void* src, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (in_flight && done) {
      const gpu::DeviceGuard dg(device);
      gpu::sync_stage(done);
      in_flight = false;
    }
    if (device != dev) {
      release();
      device = dev;
    }
    if (!buf || buf->size() < bytes) {
      buf.reset();
      buf = try_pin(bytes, os::host_pin_headroom_bytes());
      if (buf && !buf->is_pinned()) buf.reset();
    }
    if (buf && buf->is_pinned()) {
      std::memcpy(buf->data(), src, bytes);
      if (!done) done = gpu::Event::create();
      CUDA_CHECK(cudaMemcpyAsync(dst, buf->data(), bytes, cudaMemcpyHostToDevice, stream));
      ScopeGuard drain_on_err([stream] { gpu::drain_teardown(stream); });
      done.record(stream);
      in_flight = true;
      drain_on_err.dismiss();
      return;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
  }
};

namespace {

bool spark_rows_in_range(const plan::Layout& layout) {
  return spark::sparse_rows(layout) >= attn::k_spark_min_sparse_rows &&
         layout.rows <= attn::k_spark_max_rows;
}

bool spark_eligible(const Settings& settings, const plan::Layout& layout) {
  return settings.variant == Variant::spark && layout.rows >= settings.min_rows && spark_rows_in_range(layout);
}

bool use_active_spark_samples(const Settings& settings, const plan::Layout& layout, int blocks) {
  return ref_cache_active(settings, layout) || reuse_max_blocks(settings, layout, blocks) > 0;
}

void log_spark_fallback(const plan::Layout& layout) {
  log("plan", "spark_fallback=dense sparse_rows=" + std::to_string(spark::sparse_rows(layout)) +
                  " rows=" + std::to_string(layout.rows) +
                  " valid_sparse>=" + std::to_string(attn::k_spark_min_sparse_rows) +
                  " max_rows=" + std::to_string(attn::k_spark_max_rows));
}

int cached_reuse_blocks(const ReuseCache* cache, int reusable, int max_blocks) noexcept {
  if (!cache || reusable <= 0 || max_blocks <= 0 || cache->reusable_rows() != reusable || cache->blocks() <= 0)
    return 0;
  return std::min(max_blocks, cache->blocks());
}

bool ref_cache_is_full_step(const Settings& settings, int step, int steps) {
  if (settings.ref_cache == RefCache::off) return false;
  if (step == 0) return true;
  if (settings.ref_cache == RefCache::steps)
    return step > 0 && step < 64 && ((settings.ref_cache_mask >> step) & 1ULL) != 0;
  return steps > 8 && step == steps / 2;
}

int step_reuse_max_blocks(const Settings& settings, int blocks) {
  if (settings.reuse_blocks == 0 || blocks <= 0) return 0;
  if (settings.reuse_adaptive) return scaled_blocks(k_adaptive_max_ratio, blocks);
  const int base = settings.reuse_blocks < 0 ? scaled_blocks(k_default_reuse_ratio, blocks) : settings.reuse_blocks;
  return std::min(base, blocks);
}

struct ReusePlan {
  int eff_max = 0, depth = 0;
  bool have_ab = false, is_store = false, is_load = false;
};

ReusePlan resolve_reuse(const Settings& settings, const Position& at, const ReuseCache* cache,
                        const AdaptiveBoundary* ab) {
  const int reusable = at.layout ? (at.layout->rows - reusable_begin(*at.layout)) : 0;
  const int max_blocks = at.layout ? reuse_max_blocks(settings, *at.layout, at.blocks) : 0;
  if (reusable <= 0 || max_blocks <= 0) return {};
  const bool ref_active = ref_cache_active(settings, *at.layout);
  const int eff_max = cache ? cached_reuse_blocks(cache, reusable, max_blocks) : max_blocks;
  const bool have_ab =
      !cache || (!ref_active && settings.reuse_adaptive && ab && ab->bytes > 0 && ab->h_step1 && ab->h_step2);
  const int depth = effective_reuse_depth(settings, at, eff_max, have_ab);
  const bool is_store =
      ref_active ? ref_cache_is_full_step(settings, at.step, at.steps) : (at.step == settings.reuse_anchor);
  const bool is_load = depth > 0 && (ref_active ? !is_store : (at.step > settings.reuse_anchor));
  return {eff_max, depth, have_ab, is_store, is_load};
}

attn::Rows rows_for(const plan::Layout& layout, int block, const ReusePlan& p) {
  if (p.depth <= 0 || block >= p.depth) return {layout.rows, attn::Reuse::none};
  if (p.is_store) return {layout.rows, attn::Reuse::store};
  if (p.is_load) return {reusable_begin(layout), attn::Reuse::load};
  return {layout.rows, attn::Reuse::none};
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
  return !spark_eligible(settings, *at.layout) || at.step < warmup_steps(settings, at.steps);
}

std::vector<std::int32_t> spark_samples(const Settings& settings, const plan::Layout& layout, int blocks) {
  return spark::samples(layout, use_active_spark_samples(settings, layout, blocks));
}

std::size_t dense_state_bytes(const plan::Layout& layout, int heads) {
  return 2 * std::size_t(heads) * layout.rows * sizeof(std::int32_t);
}

int warmup_steps(const Settings& settings, int steps) { return int(std::ceil(float(steps) * settings.warmup)); }

int reusable_begin(const plan::Layout& layout) { return layout.reusable_begin; }

bool ref_cache_active(const Settings& settings, const plan::Layout& layout) {
  if (settings.ref_cache == RefCache::off || layout.rows <= 0) return false;
  const int reusable = layout.rows - reusable_begin(layout);
  if (reusable <= 0) return false;
  if (settings.ref_cache == RefCache::auto_)
    return double(reusable) / double(layout.rows) >= k_ref_cache_auto_ratio;
  return true;
}

std::string ref_cache_steps_label(const Settings& settings, int steps) {
  if (settings.ref_cache == RefCache::off) return {};
  if (settings.ref_cache != RefCache::steps)
    return steps > 8 ? ("0," + std::to_string(steps / 2)) : std::string("0");
  return detail::format_step_mask(settings.ref_cache_mask, std::min(64, std::max(1, steps)));
}

void record_ref_cache_perf(const Settings& settings, const plan::Layout& layout, int steps,
                           const Resources& resources) {
  if (!ref_cache_active(settings, layout) || !resources.cache || resources.cache->host_bytes() == 0) return;
  const int reusable = layout.rows - reusable_begin(layout);
  const int ref_pct = int(std::lround(100.0 * double(reusable) / std::max(1, layout.rows)));
  perf::state().set_field("ref_cache", std::format("ON(steps={},ref={}%)", ref_cache_steps_label(settings, steps), ref_pct));
}

int reuse_max_blocks(const Settings& settings, int blocks) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return blocks;
  return step_reuse_max_blocks(settings, blocks);
}

int reuse_max_blocks(const Settings& settings, const plan::Layout& layout, int blocks) {
  if (ref_cache_active(settings, layout)) return blocks;
  return step_reuse_max_blocks(settings, blocks);
}

int reuse_blocks_for_step(const Settings& settings, int step, int, int blocks) {
  if (settings.ref_cache == RefCache::on || settings.ref_cache == RefCache::steps) return blocks;
  if (settings.reuse_blocks == 0 || step < settings.reuse_anchor || blocks <= 0) return 0;
  if (!settings.reuse_adaptive) {
    const int base = settings.reuse_blocks < 0 ? scaled_blocks(k_default_reuse_ratio, blocks) : settings.reuse_blocks;
    return std::min(base, blocks);
  }
  const int rel = step - settings.reuse_anchor;
  if (rel == 1) return scaled_blocks(k_adaptive_step1_ratio, blocks);
  if (rel == 2) return scaled_blocks(k_adaptive_step2_ratio, blocks);
  return reuse_max_blocks(settings, blocks);
}

int reuse_blocks_for_step(const Settings& settings, const Position& at) {
  if (at.layout && ref_cache_active(settings, *at.layout)) return at.blocks;
  return reuse_blocks_for_step(settings, at.step, at.steps, at.blocks);
}

int effective_reuse_depth(const Settings& settings, const Position& at, int cached_blocks, bool have_ab) {
  if (!at.layout || cached_blocks <= 0 || at.layout->rows <= reusable_begin(*at.layout)) return 0;
  int depth = std::min(reuse_blocks_for_step(settings, at), cached_blocks);
  if (!ref_cache_active(settings, *at.layout) && settings.reuse_adaptive && !have_ab && depth > 0)
    depth = cached_blocks;
  return depth;
}

attn::Rows decide_rows(const Settings& settings, const Position& at) {
  return rows_for(*at.layout, at.block, resolve_reuse(settings, at, nullptr, nullptr));
}

bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1, AudioSkipMode audio_mode) {
  if (steps < 5) return false;
  if (settings.reuse_blocks != 0 && step == settings.reuse_anchor) return false;
  if (ref_cache_is_full_step(settings, step, steps)) return false;
  if (steps >= 12) {
    const int warmup = int(std::lround(0.24 * steps)), cooldown = int(std::lround(0.20 * steps));
    if (step < warmup || step >= steps - cooldown || consec_skips >= 2 || !have_metric) return false;
    if (settings.step_cache == StepCache::taylor && !have_prev2) return false;
    if (settings.step_cache != StepCache::tea && settings.step_cache != StepCache::taylor) return false;
    const bool check_long = (audio_mode != AudioSkipMode::off);
    return last_rel_l1 <= settings.tea_threshold && (!check_long || last_audio_rel_l1 <= settings.tea_threshold);
  }
  if (step < 3 || step >= steps - 1 || consec_skips > 0) return false;
  const bool check_short = (audio_mode == AudioSkipMode::all_runs);
  if (settings.step_cache == StepCache::tea)
    return have_metric && last_rel_l1 <= settings.tea_threshold &&
           (!check_short || last_audio_rel_l1 <= settings.tea_threshold);
  if (settings.step_cache == StepCache::taylor)
    return have_prev2 && step == steps - 2 &&
           (!check_short || (have_metric && last_audio_rel_l1 <= settings.tea_threshold));
  return false;
}

bool wants_reblock_cache(const Settings& settings) noexcept {
  return settings.variant == Variant::spark && settings.reblock_reuse;
}

Resources open(const Settings& settings) {
  Resources resources;
  if (wants_reblock_cache(settings)) resources.reblock_cache = std::make_unique<ReblockCache>();
  if (settings.reuse_blocks != 0 || settings.ref_cache != RefCache::off) {
    resources.cache = std::make_unique<ReuseCache>();
    if (settings.reuse_adaptive) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
  }
  return resources;
}

void close(Resources& resources) {
  resources.cache.reset();
  resources.adaptive_boundaries.reset();
  resources.reblock_cache.reset();
  resources.table_stage.reset();
  resources.step_cache = {};
}

void release_caches(Resources& resources) {
  sync(resources);
  if (resources.cache) resources.cache->release();
  if (resources.reblock_cache) resources.reblock_cache->release();
  if (resources.adaptive_boundaries) resources.adaptive_boundaries->release();
  if (resources.table_stage) resources.table_stage->release();
}

void sync(const Resources& resources) {
  if (resources.cache) resources.cache->sync();
  if (resources.reblock_cache) resources.reblock_cache->sync();
  if (resources.table_stage) resources.table_stage->wait();
}

std::size_t host_bytes(const Resources& resources) noexcept {
  std::size_t total = 0;
  if (resources.cache) total += resources.cache->host_bytes();
  if (resources.adaptive_boundaries) total += resources.adaptive_boundaries->host_bytes();
  if (resources.reblock_cache) total += resources.reblock_cache->host_bytes();
  if (resources.table_stage) total += resources.table_stage->host_bytes();
  return total;
}

std::size_t vram_bytes(const Resources& resources) noexcept {
  return resources.reblock_cache ? resources.reblock_cache->vram_bytes() : 0u;
}

std::size_t state_bytes(const Settings& settings, const plan::Layout& layout, const ModelDims& dims) {
  const bool use_spark = spark_eligible(settings, layout);
  std::size_t bytes = dense_state_bytes(layout, dims.heads) + (use_spark ? spark::state_bytes(layout, dims.heads) : 0);
  if (reuse_max_blocks(settings, layout, dims.blocks) > 0) {
    const int reusable = layout.rows - reusable_begin(layout);
    if (reusable > 0)
      bytes = round_up(bytes, 256) + ReuseCache::slot_bytes(reusable, dims.effective_kv_heads(), dims.head_dim);
  }
  return bytes;
}

std::size_t scratch_bytes(const Settings& settings, const plan::Layout& layout, int heads) {
  return spark_eligible(settings, layout) ? spark::scratch_bytes(layout, heads) : 0;
}

bool check_spark_eligible(const Settings& settings, const plan::Layout& layout) {
  if (settings.variant != Variant::spark) return false;
  if (spark_eligible(settings, layout)) return true;
  if (layout.rows >= settings.min_rows) {
    log_spark_fallback(layout);
    perf::state().note("spark_fallback", "dense");
  } else {
    log("plan", "spark_skipped=dense rows=" + std::to_string(layout.rows) +
                    " min_rows=" + std::to_string(settings.min_rows));
  }
  return false;
}

void begin(const Settings& settings, const plan::Layout& layout, const ModelDims& dims, Resources& resources,
           void* state, cudaStream_t stream, bool prepare_reblock) {
  if (dims.heads <= 0 || dims.kv_heads < 0 || dims.boundary_dim < 0)
    throw std::runtime_error("plan::begin: heads must be positive and kv_heads/boundary_dim non-negative");
  const int eff_kv_heads = dims.effective_kv_heads();
  const int eff_boundary_dim = dims.effective_boundary_dim();
  if ((dims.heads % eff_kv_heads) != 0)
    throw std::runtime_error("plan::begin: heads must be divisible by kv_heads");
  if (eff_kv_heads != dims.heads && !is_identity_engine_row(layout))
    throw std::runtime_error("plan::begin: GQA requires identity layout.engine_row");
  const int max_blocks = reuse_max_blocks(settings, layout, dims.blocks);
  const int reusable = max_blocks > 0 ? layout.rows - reusable_begin(layout) : 0;
  if (reusable > 0 && dims.head_dim != attn::k_head_dim)
    throw std::runtime_error("plan::begin: reuse requires head_dim == 128, got " + std::to_string(dims.head_dim));
  const std::vector<std::int32_t> tables = dense::order(layout, dims.heads);
  if (!tables.empty()) {
    if (!resources.table_stage) resources.table_stage = std::make_unique<TableStage>();
    resources.table_stage->upload(state, tables.data(), tables.size() * sizeof(std::int32_t), stream);
  }
  std::size_t used = dense_state_bytes(layout, dims.heads);
  const bool ref_active = ref_cache_active(settings, layout);
  const bool active_samples_only = use_active_spark_samples(settings, layout, dims.blocks);
  if (check_spark_eligible(settings, layout)) {
    spark::begin(layout, dims.heads, static_cast<char*>(state) + used, stream, active_samples_only);
    if (prepare_reblock && settings.reblock_reuse) {
      if (!resources.reblock_cache) resources.reblock_cache = std::make_unique<ReblockCache>();
      resources.reblock_cache->prepare(dims.blocks, spark::sparse_rows(layout), dims.heads);
    }
    used += spark::state_bytes(layout, dims.heads);
  }
  if (reusable <= 0) {
    if (resources.adaptive_boundaries) {
      resources.adaptive_boundaries->release_synced(resources.cache ? resources.cache->device() : 0, stream);
    }
    return;
  }
  if (!resources.cache) throw std::runtime_error("plan::begin: reuse enabled without an open ReuseCache");
  resources.cache->prepare(max_blocks, reusable, eff_kv_heads, dims.head_dim, eff_boundary_dim,
                           static_cast<char*>(state) + round_up(used, 256), stream);
  const int eff_max = cached_reuse_blocks(resources.cache.get(), reusable, max_blocks);
  if (!ref_active && settings.reuse_adaptive && eff_max > scaled_blocks(k_adaptive_step1_ratio, dims.blocks)) {
    if (!resources.adaptive_boundaries) resources.adaptive_boundaries = std::make_unique<AdaptiveBoundary>();
    resources.adaptive_boundaries->prepare(
        ReuseCache::boundary_bytes(reusable, eff_boundary_dim),
        std::size_t(reusable) * std::size_t(eff_boundary_dim) * sizeof(__nv_bfloat16), resources.cache->device(),
        stream);
  } else if (resources.adaptive_boundaries) {
    resources.adaptive_boundaries->release_synced(resources.cache->device(), stream);
  }
}

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void*, __nv_bfloat16* h,
                       cudaStream_t stream, bool h_is_tail_only) {
  const ReusePlan p = resolve_reuse(settings, at, resources.cache.get(), resources.adaptive_boundaries.get());
  const attn::Rows rows = rows_for(*at.layout, at.block, p);
  if (!resources.cache || p.eff_max <= 0) return rows;

  const auto& ab = resources.adaptive_boundaries;
  __nv_bfloat16* h_tail =
      h ? (h_is_tail_only ? h : h + std::size_t(reusable_begin(*at.layout)) * std::size_t(resources.cache->hidden()))
        : nullptr;
  const int b_step1 = scaled_blocks(k_adaptive_step1_ratio, at.blocks);
  const int b_step2 = scaled_blocks(k_adaptive_step2_ratio, at.blocks);
  auto boundary_buf = [&](int b) -> void* {
    if (!p.have_ab || b >= p.eff_max) return nullptr;
    return b == b_step1 ? ab->h_step1->data() : (b == b_step2 ? ab->h_step2->data() : nullptr);
  };
  if (p.is_store && h_tail) {
    if (void* dst = boundary_buf(at.block)) {
      const gpu::DeviceGuard dg(resources.cache->device());
      CUDA_CHECK(cudaMemcpyAsync(dst, h_tail, ab->bytes, cudaMemcpyDeviceToHost, stream));
    }
    if (at.block == p.eff_max) resources.cache->store_boundary(h_tail, stream);
  } else if (p.is_load) {
    if (at.block == 0) {
      resources.cache->begin_load_step(stream);
    } else if (at.block == p.depth && h_tail) {
      if (void* src = boundary_buf(p.depth)) {
        const gpu::DeviceGuard dg(resources.cache->device());
        CUDA_CHECK(cudaMemcpyAsync(h_tail, src, ab->bytes, cudaMemcpyHostToDevice, stream));
      } else if (p.depth == p.eff_max) {
        resources.cache->load_boundary(h_tail, stream);
      }
    }
  }
  return rows;
}

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream) {
  if (!at.layout) throw std::runtime_error("plan::make: null layout");
  if (args.rows != at.layout->rows)
    throw std::runtime_error("plan::make: attention has " + std::to_string(args.rows) + " rows, the layout " +
                             std::to_string(at.layout->rows));
  if (args.kv_rows != 0 && args.kv_rows != args.rows)
    throw std::runtime_error("plan::make: kv_rows (" + std::to_string(args.kv_rows) + ") must be 0 or equal to rows (" +
                             std::to_string(args.rows) + ")");
  if (args.heads <= 0 || args.kv_heads < 0)
    throw std::runtime_error("plan::make: heads must be positive and kv_heads non-negative");
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  if ((args.heads % eff_kv_heads) != 0)
    throw std::runtime_error("plan::make: heads must be divisible by kv_heads");
  if (args.q_row_stride < 0 || args.kv_row_stride < 0)
    throw std::runtime_error("plan::make: negative row stride");
  const bool separate = (args.q != nullptr || args.k != nullptr || args.v != nullptr);
  if (separate && (args.q == nullptr || args.k == nullptr || args.v == nullptr))
    throw std::runtime_error("plan::make: separate q, k, v pointers must all be non-null");
  if (rows.reuse != attn::Reuse::none) {
    const int rbegin = reusable_begin(*at.layout);
    const int reusable = args.rows - rbegin;
    if (!resources.cache) throw std::runtime_error("plan::make: reuse without an open ReuseCache");
    if (resources.cache->heads() != eff_kv_heads)
      throw std::runtime_error("plan::make: reuse cache heads " + std::to_string(resources.cache->heads()) +
                               " != effective kv_heads " + std::to_string(eff_kv_heads));
    if (resources.cache->head_dim() != attn::k_head_dim)
      throw std::runtime_error("plan::make: reuse cache head_dim " + std::to_string(resources.cache->head_dim()) +
                               " != 128");
    if (resources.cache->reusable_rows() != reusable)
      throw std::runtime_error("plan::make: reuse cache reusable_rows " +
                               std::to_string(resources.cache->reusable_rows()) + " != " + std::to_string(reusable));
    if (!separate && args.qkv == nullptr) throw std::runtime_error("plan::make: qkv pointer must be non-null");
    if (!separate && eff_kv_heads != args.heads)
      throw std::runtime_error("plan::make: packed qkv reuse does not support GQA (pass split q/k/v)");
    if (rows.reuse == attn::Reuse::store) {
      __nv_bfloat16* slot = resources.cache->acquire_store(at.block, stream);
      attn::extract_reuse_kv(attn::source(args, args.rows), rbegin, args.rows, eff_kv_heads, slot, stream);
      resources.cache->commit_store(at.block, stream);
    } else if (rows.reuse == attn::Reuse::load) {
      if (rows.active_rows != rbegin)
        throw std::runtime_error("plan::make: reuse load active_rows " + std::to_string(rows.active_rows) +
                                 " != reusable_begin " + std::to_string(rbegin));
      const int depth = resolve_reuse(settings, at, resources.cache.get(), resources.adaptive_boundaries.get()).depth;
      const __nv_bfloat16* slot = resources.cache->acquire_load(at.block, stream);
      if (separate) {
        const attn::ReuseDst dst{
            .layout = attn::ReuseLayout::split_kv,
            .k = const_cast<__nv_bfloat16*>(args.k),
            .v = const_cast<__nv_bfloat16*>(args.v),
            .kv_row_stride = args.kv_row_stride,
            .head_dim = resources.cache->head_dim(),
        };
        attn::fill_reuse_kv(dst, rows.active_rows, args.rows, eff_kv_heads, slot, stream);
      } else {
        const attn::ReuseDst dst{
            .layout = attn::ReuseLayout::packed_qkv,
            .qkv = const_cast<__nv_bfloat16*>(args.qkv),
            .head_dim = resources.cache->head_dim(),
        };
        attn::fill_reuse_kv(dst, rows.active_rows, args.rows, eff_kv_heads, slot, stream);
      }
      resources.cache->release_load(at.block, stream, at.block + 1 < depth);
    }
  }
  attn::Plan plan = is_dense_step(settings, at)
                        ? dense::make(at, args, state)
                        : spark::make(settings, at, rows, args, resources.reblock_cache.get(),
                                      static_cast<char*>(state) + dense_state_bytes(*at.layout, args.heads), scratch,
                                      stream);
  plan.rows = rows;
  return plan;
}

void finish(const Settings&, const Position&, const attn::Plan&, Resources& resources, void*, __nv_bfloat16*,
            cudaStream_t stream) {
  if (resources.reblock_cache) resources.reblock_cache->wait_d2h(stream);
}

}  // namespace tela::plan

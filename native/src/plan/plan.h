#pragma once

#include "kernels/attn/attn.h"
#include "layout/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace h3::plan {

class ReuseCache;
class ReblockCache;
struct AdaptiveBoundary;

enum class Variant : std::uint8_t { dense, spark };
enum class StepCache : std::uint8_t { off, reuse, tea, taylor };
enum class CudaGraph : std::uint8_t { off, on, auto_ };
enum class RefCache : std::uint8_t { off, on, auto_, steps };

struct Settings {
  Variant variant = Variant::dense;
  float warmup = 0.2f;
  int min_rows = 12288;
  float topk = 0.2f;
  float tau = 1.f;
  StepCache step_cache = StepCache::off;
  int reuse_blocks = 0;
  int reuse_anchor = 0;
  bool reuse_adaptive = false;
  bool reuse_explicit = false;
  float tea_threshold = 0.22f;
  float taylor_alpha = -0.15f;
  int qkv_chunk = -1;
  CudaGraph cuda_graph = CudaGraph::off;
  RefCache ref_cache = RefCache::off;
  std::uint64_t ref_cache_mask = 0;
  bool has_explicit_ref_cache = false;
  bool operator==(const Settings&) const = default;
};

int resolve_qkv_chunk(const Settings& settings, int rows, std::size_t l2_bytes);

struct Position {
  int step = 0, steps = 0, block = 0;
  const layout::Layout* layout = nullptr;
};

struct StepCacheState {
  float* prev_denoised = nullptr;
  float* prev2_denoised = nullptr;
  std::size_t video_floats = 0;
};

struct Resources {
  std::unique_ptr<ReuseCache> cache;
  std::unique_ptr<AdaptiveBoundary> adaptive_boundaries;
  std::unique_ptr<ReblockCache> reblock_cache;
  StepCacheState step_cache;

  Resources();
  ~Resources();
  Resources(Resources&&) noexcept;
  Resources& operator=(Resources&&) noexcept;
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;
};

Resources open(const Settings& settings);
void close(Resources& resources);
void release_caches(Resources& resources);
void sync(const Resources& resources);

int reusable_begin(const layout::Layout& layout);

bool ref_cache_active(const Settings& settings, const layout::Layout& layout);
bool ref_cache_is_full_step(const Settings& settings, int step, int steps);
std::string ref_cache_steps_label(const Settings& settings, int steps);
std::string ref_cache_mode_label(const Settings& settings);
void record_ref_cache_perf(const Settings& settings, const layout::Layout& layout, int steps,
                           const Resources& resources);

int reuse_max_blocks(const Settings& settings);
int reuse_max_blocks(const Settings& settings, const layout::Layout& layout);

int reuse_blocks_for_step(const Settings& settings, int step, int steps);
int reuse_blocks_for_step(const Settings& settings, const Position& at);

attn::Rows decide_rows(const Settings& settings, const Position& at);

float rel_l1_distance(const float* curr, const float* prev, std::size_t count);
void forecast_x0(const float* prev, const float* prev2, float* out, std::size_t count, float alpha);
bool should_skip_step(const Settings& settings, int step, int steps, float last_rel_l1, bool have_metric,
                      bool have_prev2, int consec_skips, float last_audio_rel_l1 = 0.f, bool check_audio = false);

std::size_t state_bytes(const Settings& settings, const layout::Layout& layout, int heads);
std::size_t scratch_bytes(const Settings& settings, const layout::Layout& layout, int heads);

void begin(const Settings& settings, const layout::Layout& layout, int heads, Resources& resources, void* state,
           cudaStream_t stream);

attn::Rows begin_block(const Settings& settings, const Position& at, Resources& resources, void* state,
                       __nv_bfloat16* h, cudaStream_t stream);

attn::Plan make(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                Resources& resources, void* state, void* scratch, cudaStream_t stream);

void finish(const Settings& settings, const Position& at, const attn::Plan& plan, Resources& resources, void* state,
            __nv_bfloat16* out, cudaStream_t stream);

bool set(Settings& settings, std::string_view key, std::string_view value);

int warmup_steps(const Settings& settings, int steps);

std::vector<std::int32_t> dense_order(const layout::Layout& layout, int heads);
attn::Plan make_dense(const Position& at, const attn::Args& args, void* state);
int spark_sparse_rows(const layout::Layout& layout);
attn::Plan make_spark(const Settings& settings, const Position& at, const attn::Rows& rows, const attn::Args& args,
                      ReblockCache* reblock_cache, void* state, void* scratch, cudaStream_t stream);

struct SparkOrder {
  std::vector<std::int32_t> rows;
  int sparse_rows = 0;
};
SparkOrder spark_order(const layout::Layout& layout);

std::size_t spark_state_bytes(const layout::Layout& layout, int heads);
std::size_t spark_scratch_bytes(const layout::Layout& layout, int heads);
void begin_spark(const layout::Layout& layout, int heads, void* state, cudaStream_t stream,
                 bool active_samples_only = false);
struct SparkTables {
  const std::int32_t* order = nullptr;
  const std::int32_t* q_samples = nullptr;
  const std::int32_t* sample_slot = nullptr;
  int sparse_rows = 0, sample_count = 0;
};
SparkTables spark_tables(const layout::Layout& layout, int heads, const void* spark_state);
bool is_dense_step(const Settings& settings, const Position& at);
std::size_t dense_state_bytes(const layout::Layout& layout, int heads);

}

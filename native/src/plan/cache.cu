#include "plan/cache.h"

#include "core/check.h"
#include "core/config.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3::plan {
namespace {

constexpr double k_max_host_pin_fraction = 0.35;

std::size_t raw_kv_bytes(int reusable_rows, int heads) {
  return std::size_t(reusable_rows) * std::size_t(heads) *
         (2 * model::head_dim * sizeof(std::int8_t) + 2 * sizeof(float));
}

void destroy_events(std::initializer_list<cudaEvent_t> events) {
  for (cudaEvent_t e : events)
    if (e) cudaEventDestroy(e);
}

__global__ void rel_l1_accum_kernel(const float* curr, const float* prev, std::size_t count, double* out_pair) {
  __shared__ double s_diff[256], s_ref[256];
  double d = 0.0, r = 0.0;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const double p = double(prev[i]);
    d += fabs(double(curr[i]) - p);
    r += fabs(p);
  }
  s_diff[threadIdx.x] = d;
  s_ref[threadIdx.x] = r;
  __syncthreads();
  for (int w = 128; w > 0; w >>= 1) {
    if (threadIdx.x < w) s_diff[threadIdx.x] += s_diff[threadIdx.x + w], s_ref[threadIdx.x] += s_ref[threadIdx.x + w];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out_pair, s_diff[0]), atomicAdd(out_pair + 1, s_ref[0]);
}

__global__ void forecast_x0_kernel(const float* prev, const float* prev2, float* out, std::size_t count, double w1, double w2) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = float(w1 * double(prev[i]) + w2 * double(prev2[i]));
}

struct PddWeights {
  float w[64];
  int count;
};

template <class T>
__global__ void blend_pdd_kernel(const T* bank, std::size_t stride, int start, PddWeights pw, T* out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= stride) return;
  float acc = 0.f;
  for (int k = 0; k < pw.count; ++k) {
    const T v = bank[std::size_t(start + k) * stride + i];
    acc += pw.w[k] * (std::is_same_v<T, __nv_bfloat16> ? __bfloat162float(v) : float(v));
  }
  if constexpr (std::is_same_v<T, __nv_bfloat16>) out[i] = __float2bfloat16_rn(acc);
  else out[i] = acc;
}

}

std::size_t host_pin_budget_bytes(std::size_t current_owned_bytes) noexcept {
  const os::HostMemInfo mem = os::host_mem_info();
  if (mem.total_bytes == 0) return std::numeric_limits<std::size_t>::max();
  const std::size_t avail = mem.effective_available_bytes();
  constexpr std::size_t k_min_headroom_bytes = std::size_t(2) << 30;
  const std::size_t pool = avail + current_owned_bytes;
  if (pool <= k_min_headroom_bytes) return 0;
  return std::min(pool - k_min_headroom_bytes, std::size_t(double(pool) * k_max_host_pin_fraction));
}

void rel_l1_accum_gpu(const float* curr, const float* prev, std::size_t count, double* out_pair, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(out_pair, 0, 2 * sizeof(double), stream));
  if (count == 0) return;
  rel_l1_accum_kernel<<<std::min<unsigned>(256u, blocks_for(count, 256)), 256, 0, stream>>>(curr, prev, count, out_pair);
  CUDA_CHECK(cudaGetLastError());
}

void forecast_x0_gpu(const float* prev, const float* prev2, float* out, std::size_t count, float alpha, cudaStream_t stream) {
  if (count == 0) return;
  forecast_x0_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(prev, prev2, out, count, 1.0 + double(alpha), -double(alpha));
  CUDA_CHECK(cudaGetLastError());
}

void blend_pdd_head_gpu(const __nv_bfloat16* head_bank, const float* bias_bank, std::size_t one_w, std::size_t one_b,
                        int start, int count, const float* host_weights, __nv_bfloat16* out_w, float* out_b,
                        cudaStream_t stream) {
  if (count <= 0 || count > 64) throw std::runtime_error("blend_pdd_head_gpu: span count out of range [1, 64]");
  PddWeights pw{};
  pw.count = count;
  for (int k = 0; k < count; ++k) pw.w[k] = host_weights[k];
  blend_pdd_kernel<<<blocks_for(one_w, 256), 256, 0, stream>>>(head_bank, one_w, start, pw, out_w);
  CUDA_CHECK(cudaGetLastError());
  blend_pdd_kernel<<<blocks_for(one_b, 256), 256, 0, stream>>>(bias_bank, one_b, start, pw, out_b);
  CUDA_CHECK(cudaGetLastError());
}

ReuseCache::ReuseCache() {
  try {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    for (cudaEvent_t* e : {&ready_, &done_, &step_sync_, &h_ready_, &h_done_})
      CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
  } catch (...) {
    destroy_events({ready_, done_, step_sync_, h_ready_, h_done_});
    if (copy_) cudaStreamDestroy(copy_);
    throw;
  }
}

ReuseCache::~ReuseCache() {
  release();
  destroy_events({ready_, done_, step_sync_, h_ready_, h_done_});
  if (copy_) cudaStreamDestroy(copy_);
}

void ReuseCache::release() noexcept {
  gpu::drain_teardown(copy_);
  pinned_.reset();
  blocks_ = 0;
  slot_ = nullptr;
  copy_bytes_ = slot_bytes_ = h_bytes_ = 0;
}

std::size_t ReuseCache::slot_bytes(int reusable_rows, int heads) {
  return (reusable_rows > 0 && heads > 0) ? round_up(raw_kv_bytes(reusable_rows, heads), 256) : 0;
}

std::size_t ReuseCache::boundary_bytes(int reusable_rows) {
  return reusable_rows > 0 ? round_up(std::size_t(reusable_rows) * model::hidden * sizeof(__nv_bfloat16), 256) : 0;
}

void ReuseCache::prepare(int blocks, int reusable_rows, int heads, void* ring_device, cudaStream_t compute) {
  if (blocks <= 0 || reusable_rows <= 0 || heads <= 0) {
    blocks_ = 0;
    slot_ = nullptr;
    return;
  }
  if (!ring_device) throw std::runtime_error("reuse cache: null device staging buffer");
  copy_bytes_ = raw_kv_bytes(reusable_rows, heads);
  slot_bytes_ = slot_bytes(reusable_rows, heads);
  h_bytes_ = std::size_t(reusable_rows) * model::hidden * sizeof(__nv_bfloat16);
  const std::size_t b_bytes = boundary_bytes(reusable_rows);
  std::size_t need = std::size_t(blocks) * slot_bytes_ + b_bytes;
  const std::size_t cap = host_pin_budget_bytes(pinned_ ? pinned_->size() : 0);
  bool capped = false;
  if (need > cap) {
    const int fit = (cap > b_bytes && slot_bytes_ > 0) ? std::min(blocks, int((cap - b_bytes) / slot_bytes_)) : 0;
    log("reuse_cache", std::format("capped blocks={}/{} need_gib={:.2f} cap_gib={:.2f}", fit, blocks,
                                   double(need) / (1024.0 * 1024.0 * 1024.0), double(cap) / (1024.0 * 1024.0 * 1024.0)));
    if (fit == 0) {
      gpu::sync_setup(copy_);
      pinned_.reset();
      blocks_ = 0, slot_ = nullptr, copy_bytes_ = slot_bytes_ = h_bytes_ = 0;
      return;
    }
    blocks = fit;
    need = std::size_t(blocks) * slot_bytes_ + b_bytes;
    capped = true;
  }
  if (!pinned_ || (capped ? pinned_->size() != need : pinned_->size() < need)) {
    gpu::sync_setup(copy_);
    pinned_ = try_pin(need, os::host_pin_headroom_bytes());
  }
  blocks_ = blocks;
  slot_ = static_cast<std::byte*>(ring_device);
  CUDA_CHECK(cudaEventRecord(step_sync_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, step_sync_));
}

__nv_bfloat16* ReuseCache::acquire_store(int block, cudaStream_t compute) {
  if (block < 0 || block >= blocks_)
    throw std::out_of_range("reuse cache: store block " + std::to_string(block) + " out of range");
  if (block == 0) {
    CUDA_CHECK(cudaEventRecord(step_sync_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(copy_, step_sync_));
  } else {
    CUDA_CHECK(cudaStreamWaitEvent(compute, done_));
  }
  return reinterpret_cast<__nv_bfloat16*>(slot_);
}

void ReuseCache::commit_store(int block, cudaStream_t compute) {
  CUDA_CHECK(cudaEventRecord(ready_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
  CUDA_CHECK(cudaMemcpyAsync(host_slot(block), slot_, copy_bytes_, cudaMemcpyDeviceToHost, copy_));
  CUDA_CHECK(cudaEventRecord(done_, copy_));
}

void ReuseCache::store_boundary(const __nv_bfloat16* h_tail, cudaStream_t compute) {
  if (h_bytes_ == 0 || !h_tail) return;
  CUDA_CHECK(cudaEventRecord(h_ready_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, h_ready_));
  CUDA_CHECK(cudaMemcpyAsync(host_h(), h_tail, h_bytes_, cudaMemcpyDeviceToHost, copy_));
  CUDA_CHECK(cudaEventRecord(h_done_, copy_));
}

void ReuseCache::load_boundary(__nv_bfloat16* h_tail, cudaStream_t compute) {
  if (h_bytes_ == 0 || !h_tail) return;
  CUDA_CHECK(cudaStreamWaitEvent(compute, h_done_));
  CUDA_CHECK(cudaMemcpyAsync(h_tail, host_h(), h_bytes_, cudaMemcpyHostToDevice, compute));
}

void ReuseCache::issue_prefetch(int block) {
  CUDA_CHECK(cudaMemcpyAsync(slot_, host_slot(block), copy_bytes_, cudaMemcpyHostToDevice, copy_));
  CUDA_CHECK(cudaEventRecord(done_, copy_));
}

void ReuseCache::begin_load_step(cudaStream_t compute) {
  if (blocks_ <= 0) return;
  CUDA_CHECK(cudaEventRecord(step_sync_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, step_sync_));
  issue_prefetch(0);
}

const __nv_bfloat16* ReuseCache::acquire_load(int block, cudaStream_t compute) {
  if (block < 0 || block >= blocks_)
    throw std::out_of_range("reuse cache: load block " + std::to_string(block) + " out of range");
  CUDA_CHECK(cudaStreamWaitEvent(compute, done_));
  return reinterpret_cast<const __nv_bfloat16*>(slot_);
}

void ReuseCache::release_load(int block, cudaStream_t compute, bool prefetch_next) {
  CUDA_CHECK(cudaEventRecord(ready_, compute));
  if (prefetch_next && block + 1 < blocks_) {
    CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
    issue_prefetch(block + 1);
  }
}

ReblockCache::ReblockCache() {
  try {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    for (cudaEvent_t* e : {&ready_, &done_, &d2h_done_})
      CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
  } catch (...) {
    destroy_events({ready_, done_, d2h_done_});
    if (copy_) cudaStreamDestroy(copy_);
    throw;
  }
}

ReblockCache::~ReblockCache() {
  release();
  destroy_events({ready_, done_, d2h_done_});
  if (copy_) cudaStreamDestroy(copy_);
}

void ReblockCache::release() noexcept {
  gpu::drain_teardown(copy_);
  pinned_.reset();
  dev_stage_.release();
  blocks_ = sparse_ = heads_ = 0;
  cached_step_.clear();
  prefetched_block_ = -1;
  d2h_pending_ = false;
}

void ReblockCache::prepare(int blocks, int sparse, int heads, bool use_stage) {
  gpu::sync_setup(copy_);
  perm_bytes_ = std::size_t(heads) * sparse * sizeof(std::int32_t);
  slot_stride_ = round_up(perm_bytes_, 256);
  const std::size_t need = std::size_t(blocks) * slot_stride_;
  const std::size_t cap = host_pin_budget_bytes(pinned_ ? pinned_->size() : 0);
  if (need > cap) {
    log("reblock_cache", std::format("disabled need_gib={:.2f} cap_gib={:.2f}",
                                     double(need) / (1024.0 * 1024.0 * 1024.0), double(cap) / (1024.0 * 1024.0 * 1024.0)));
    pinned_.reset();
    dev_stage_.release();
    blocks_ = sparse_ = heads_ = 0, cached_step_.clear(), prefetched_block_ = -1, d2h_pending_ = false;
    return;
  }
  if (need > 0 && (!pinned_ || pinned_->size() < need))
    pinned_ = try_pin(need, os::host_pin_headroom_bytes());
  if (!use_stage) {
    dev_stage_.release();
  } else if (perm_bytes_ > dev_stage_.capacity()) {
    if (dev_stage_.try_resize(perm_bytes_)) {
      logged_stage_oom_ = false;
    } else if (!logged_stage_oom_) {
      logged_stage_oom_ = true;
      perf::state().note("reblock_stage_fallback", "vram_oom; direct_h2d");
    }
  }
  blocks_ = blocks, sparse_ = sparse, heads_ = heads;
  cached_step_.assign(blocks, -1);
  prefetched_block_ = -1, d2h_pending_ = false;
}

void ReblockCache::wait_d2h(cudaStream_t compute) {
  if (d2h_pending_) {
    CUDA_CHECK(cudaStreamWaitEvent(compute, d2h_done_));
    d2h_pending_ = false;
  }
}

bool ReblockCache::can_reuse(int block, int step, int sparse, int heads) const {
  return sparse == sparse_ && heads == heads_ && block >= 0 && block < int(cached_step_.size()) &&
         cached_step_[block] == step - 1;
}

void ReblockCache::issue_prefetch_unlocked(int block) {
  CUDA_CHECK(cudaMemcpyAsync(dev_stage_.at(0), slot(block), perm_bytes_, cudaMemcpyHostToDevice, copy_));
  CUDA_CHECK(cudaEventRecord(done_, copy_));
  prefetched_block_ = block;
}

void ReblockCache::store_async(int block, int step, const std::int32_t* dev_perm, cudaStream_t compute) {
  if (block < 0 || block >= int(cached_step_.size()) || perm_bytes_ == 0) return;
  CUDA_CHECK(cudaEventRecord(ready_, compute));
  CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
  CUDA_CHECK(cudaMemcpyAsync(slot(block), dev_perm, perm_bytes_, cudaMemcpyDeviceToHost, copy_));
  cached_step_[block] = step, prefetched_block_ = -1;
  CUDA_CHECK(cudaEventRecord(d2h_done_, copy_));
  d2h_pending_ = true;
  if (dev_stage_.capacity() > 0 && block == blocks_ - 1 && blocks_ > 0 && cached_step_[0] == step)
    issue_prefetch_unlocked(0);
}

void ReblockCache::load_async(int block, int step, std::int32_t* dev_perm, cudaStream_t compute) {
  if (dev_stage_.capacity() > 0 && prefetched_block_ == block) {
    CUDA_CHECK(cudaStreamWaitEvent(compute, done_));
    CUDA_CHECK(cudaMemcpyAsync(dev_perm, dev_stage_.at(0), perm_bytes_, cudaMemcpyDeviceToDevice, compute));
    prefetched_block_ = -1;
  } else {
    CUDA_CHECK(cudaMemcpyAsync(dev_perm, slot(block), perm_bytes_, cudaMemcpyHostToDevice, compute));
  }
  if (dev_stage_.capacity() > 0 && step >= 0 && block + 1 < blocks_ && can_reuse(block + 1, step, sparse_, heads_)) {
    CUDA_CHECK(cudaEventRecord(ready_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(copy_, ready_));
    issue_prefetch_unlocked(block + 1);
  }
}

void ReblockCache::load_async(int block, std::int32_t* dev_perm, cudaStream_t compute) {
  load_async(block, -1, dev_perm, compute);
}

void ReblockCache::sync() const {
  if (copy_) gpu::sync_download(copy_);
}

}

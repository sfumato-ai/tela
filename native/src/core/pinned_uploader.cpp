#include "core/pinned_uploader.h"

#include "core/check.h"
#include "core/os.h"
#include "core/perf.h"

#include <algorithm>
#include <cstring>
#include <exception>

namespace h3 {

PinnedUploader::PinnedUploader(const char* note_tag, std::size_t slot_bytes, int threads)
    : slot_bytes_(slot_bytes > 0 ? slot_bytes : k_default_slot_bytes),
      threads_(threads > 0 ? threads : 1) {
  const char* tag = note_tag ? note_tag : "uploader_unpinned";
  const std::size_t avail_bytes = os::host_mem_available_bytes();
  if (avail_bytes > 0 && 2 * slot_bytes_ + k_headroom_bytes > avail_bytes) {
    perf::state().note(tag, "low_host_ram");
    return;
  }
  try {
    for (int i = 0; i < 2; ++i) {
      buf_[i] = std::make_unique<Pinned>(slot_bytes_);
      if (!buf_[i]->is_pinned()) {
        perf::state().note(tag, "pinned_alloc_failed");
        release();
        return;
      }
      done_[i] = gpu::Event::create(cudaEventDisableTiming);
    }
  } catch (const std::exception&) {
    perf::state().note(tag, "pinned_alloc_failed");
    release();
    return;
  }
  try {
    for (int t = 1; t < threads_; ++t) workers_.emplace_back([this, t] { worker_loop(t); });
  } catch (const std::exception&) {
    release();
    perf::state().note(tag, "worker_thread_failed");
    return;
  }
  ready_ = true;
}

PinnedUploader::~PinnedUploader() noexcept { release(); }

void PinnedUploader::upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!ready_ || bytes < k_min_chunk_bytes) {
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream));
    return;
  }
  const auto* src = static_cast<const std::byte*>(src_host);
  auto* dst = static_cast<std::byte*>(dst_dev);
  std::size_t off = 0;
  while (off < bytes) {
    const std::size_t chunk = std::min(slot_bytes_, bytes - off);
    if (in_flight_[slot_]) done_[slot_].sync();
    copy_fast(buf_[slot_]->data(), src + off, chunk);
    CUDA_CHECK(cudaMemcpyAsync(dst + off, buf_[slot_]->data(), chunk, cudaMemcpyHostToDevice, stream));
    done_[slot_].record(stream);
    in_flight_[slot_] = true;
    slot_ ^= 1;
    off += chunk;
  }
}

void PinnedUploader::drain() noexcept {
  for (int i = 0; i < 2; ++i) {
    if (in_flight_[i] && done_[i]) {
      done_[i].sync_nothrow();
      in_flight_[i] = false;
    }
  }
}

void PinnedUploader::copy_fast(std::byte* dst, const std::byte* src, std::size_t bytes) {
  if (bytes < k_parallel_min_bytes || workers_.empty()) {
    std::memcpy(dst, src, bytes);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    job_dst_ = dst;
    job_src_ = src;
    job_bytes_ = bytes;
    pending_ = threads_ - 1;
    ++gen_;
  }
  cv_.notify_all();
  const std::size_t slice = bytes / std::size_t(threads_);
  std::memcpy(dst, src, slice);
  std::unique_lock<std::mutex> lock(mu_);
  done_cv_.wait(lock, [this] { return pending_ == 0; });
}

void PinnedUploader::worker_loop(int tid) {
  std::uint64_t seen = 0;
  for (;;) {
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t bytes = 0;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      dst = job_dst_;
      src = job_src_;
      bytes = job_bytes_;
    }
    const std::size_t begin = (bytes * std::size_t(tid)) / std::size_t(threads_);
    const std::size_t end = (tid + 1 == threads_) ? bytes : (bytes * std::size_t(tid + 1)) / std::size_t(threads_);
    std::memcpy(dst + begin, src + begin, end - begin);
    std::lock_guard<std::mutex> lock(mu_);
    if (--pending_ == 0) done_cv_.notify_one();
  }
}

void PinnedUploader::release() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& w : workers_)
    if (w.joinable()) w.join();
  workers_.clear();
  drain();
  for (int i = 0; i < 2; ++i) {
    done_[i].reset();
    buf_[i].reset();
  }
  ready_ = false;
}

}

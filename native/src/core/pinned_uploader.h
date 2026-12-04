#pragma once

#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace h3 {

struct DevCopy {
  void* dst_dev = nullptr;
  ByteSource src;
};

struct HostCopy {
  void* dst_host = nullptr;
  ByteSource src;
};

class PinnedUploader {
 public:
  static constexpr std::size_t k_default_slot_bytes = std::size_t(64) << 20;
  static constexpr std::size_t k_min_chunk_bytes = std::size_t(256) << 10;
  static constexpr std::size_t k_parallel_min_bytes = std::size_t(4) << 20;
  static constexpr std::size_t k_headroom_bytes = std::size_t(512) << 20;
  static constexpr std::size_t k_direct_align = 4096;
  static constexpr std::size_t k_coalesce_gap_bytes = std::size_t(64) << 10;
  static constexpr std::size_t k_host_bounce_bytes = std::size_t(8) << 20;
  static constexpr int k_default_threads = 4;

  explicit PinnedUploader(const char* note_tag = "uploader_unpinned",
                          std::size_t slot_bytes = k_default_slot_bytes,
                          int threads = k_default_threads);
  ~PinnedUploader() noexcept;
  PinnedUploader(const PinnedUploader&) = delete;
  PinnedUploader& operator=(const PinnedUploader&) = delete;

  void upload(void* dst_dev, const ByteSource& src, cudaStream_t stream);
  void upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream) {
    upload(dst_dev, ByteSource{static_cast<const std::byte*>(src_host), bytes, nullptr, 0}, stream);
  }
  void upload_batch(std::span<const DevCopy> copies, cudaStream_t stream);
  void read_host(void* dst_host, const ByteSource& src);
  void read_host_batch(std::span<const HostCopy> copies);
  void drain() noexcept;
  bool ready() const noexcept { return ready_; }

 private:
  enum class JobKind : std::uint8_t { copy_warm, read_direct };

  bool ensure_gpu();
  std::byte* ensure_host_bounce();
  std::byte* acquire_slot();
  void submit_slot(cudaStream_t stream);
  std::size_t fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                             std::size_t span_bytes, std::size_t align);
  void run_job(JobKind kind, std::byte* dst, const std::byte* src, const os::MappedFile* file,
               std::size_t file_off, std::size_t bytes, std::size_t align);
  void worker_loop(int tid);
  void release_gpu() noexcept;
  void release() noexcept;

  std::string note_tag_;
  std::size_t slot_bytes_ = k_default_slot_bytes;
  int threads_ = k_default_threads;
  std::unique_ptr<Pinned> buf_[2];
  gpu::Event done_[2];
  bool in_flight_[2] = {false, false};
  int slot_ = 0;
  bool gpu_init_attempted_ = false;
  bool ready_ = false;
  std::byte* host_bounce_ = nullptr;
  std::size_t host_bounce_alloc_bytes_ = 0;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  JobKind job_kind_ = JobKind::copy_warm;
  std::byte* job_dst_ = nullptr;
  const std::byte* job_src_ = nullptr;
  const os::MappedFile* job_file_ = nullptr;
  std::size_t job_file_off_ = 0;
  std::size_t job_bytes_ = 0;
  std::size_t job_align_ = 64;
  std::exception_ptr job_err_;
  std::uint64_t gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

}

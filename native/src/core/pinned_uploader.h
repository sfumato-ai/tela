#pragma once

#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace tela {

struct DevCopy {
  void* dst_dev = nullptr;
  ByteSource src;
};

class PinnedUploader {
 public:
  struct StagingOption {
    int slots = 0;
    std::size_t slot_bytes = 0;
  };
  struct PinRetryState {
    std::size_t pin_owned = 0;
    std::size_t ram_owned = 0;
    std::size_t ram_budget = 0;
    std::size_t pin_limit = 0;
  };

  static constexpr int k_ring_slots = 4;
  static constexpr int k_max_readahead_slots = 8;
  static constexpr std::size_t k_default_slot_bytes = std::size_t(32) << 20;
  static constexpr std::size_t k_min_slot_bytes = std::size_t(4) << 20;
  static constexpr std::size_t k_min_chunk_bytes = std::size_t(256) << 10;
  static constexpr std::size_t k_parallel_min_bytes = std::size_t(4) << 20;
  static constexpr std::size_t k_direct_align_bytes = 4096;
  static constexpr std::size_t k_coalesce_gap_bytes = std::size_t(64) << 10;
  static constexpr std::size_t k_host_bounce_bytes = std::size_t(16) << 20;
  static constexpr int k_default_threads = 0;

  static constexpr std::size_t align_slot_bytes(std::size_t slot_bytes) noexcept {
    const std::size_t base = slot_bytes > 0 ? slot_bytes : k_default_slot_bytes;
    return (base + k_direct_align_bytes - 1) & ~(k_direct_align_bytes - 1);
  }
  static constexpr std::size_t slot_alloc_bytes(std::size_t slot_bytes) noexcept {
    return align_slot_bytes(slot_bytes) + 2 * k_direct_align_bytes;
  }
  static constexpr std::size_t staging_pin_bytes(std::size_t slot_bytes = k_default_slot_bytes,
                                                 int slots = k_ring_slots) noexcept {
    return static_cast<std::size_t>(slots > 0 ? slots : k_ring_slots) * slot_alloc_bytes(slot_bytes);
  }
  static std::vector<StagingOption> plan_staging_options(std::size_t requested_slot_bytes) noexcept;
  static bool should_retry_pin(const PinRetryState& cur, const PinRetryState& last_fail,
                               std::size_t min_ring_bytes) noexcept;
  static int plan_ra_slots(std::size_t piece_bytes, std::size_t tier2_piece_count,
                                  std::size_t avail_ram_bytes, std::size_t headroom_bytes,
                                  std::optional<std::size_t> ram_cap_rem = std::nullopt) noexcept;
  static int default_io_threads(std::size_t slot_bytes = k_default_slot_bytes) noexcept;

  class DrainGuard {
   public:
    explicit DrainGuard(PinnedUploader& up, gpu::Stream* copy_stream = nullptr) noexcept
        : up_(&up), copy_(copy_stream) {}
    ~DrainGuard() noexcept {
      if (up_) up_->drain();
      if (copy_ && *copy_) gpu::drain_teardown(*copy_);
    }
    DrainGuard(const DrainGuard&) = delete;
    DrainGuard& operator=(const DrainGuard&) = delete;

   private:
    PinnedUploader* up_ = nullptr;
    gpu::Stream* copy_ = nullptr;
  };

  class ReadaheadGuard {
   public:
    explicit ReadaheadGuard(PinnedUploader* uploader, const Pieces* pieces = nullptr)
        : uploader_(uploader) {
      if (uploader_ && pieces) uploader_->start_readahead(*pieces);
    }
    ~ReadaheadGuard() noexcept {
      if (uploader_) uploader_->stop_readahead();
    }
    ReadaheadGuard(const ReadaheadGuard&) = delete;
    ReadaheadGuard& operator=(const ReadaheadGuard&) = delete;

   private:
    PinnedUploader* uploader_ = nullptr;
  };

  explicit PinnedUploader(const char* note_tag = "uploader_unpinned",
                          std::size_t slot_bytes = k_default_slot_bytes,
                          int threads = k_default_threads);
  ~PinnedUploader() noexcept;
  PinnedUploader(const PinnedUploader&) = delete;
  PinnedUploader& operator=(const PinnedUploader&) = delete;

  bool prepare_gpu();
  void start_readahead(const Pieces& pieces);
  void stop_readahead() noexcept;
  void clear_ra_slots() noexcept;
  void upload(void* dst_dev, const ByteSource& src, cudaStream_t stream);
  void upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream) {
    upload(dst_dev, ByteSource{static_cast<const std::byte*>(src_host), bytes, nullptr, 0}, stream);
  }
  void upload_streamed(void* dst_dev, const Copy& copy, cudaStream_t stream);
  void upload_batch(std::span<const DevCopy> copies, cudaStream_t stream, bool bypass_page_cache = false);
  using DownloadChunkFn = void (*)(void* ctx, const std::byte* aligned_data, std::size_t bytes);
  void download(void* dst_host, const void* src_dev, std::size_t bytes, cudaStream_t stream);
  void download_chunks(const void* src_dev, std::size_t bytes, cudaStream_t stream,
                       DownloadChunkFn on_chunk, void* ctx);
  void read_host(void* dst_host, const ByteSource& src, bool bypass_page_cache = false);
  void read_host_batch(std::span<const HostCopy> copies, bool bypass_page_cache = false);
  void drain() noexcept;
  void release_gpu() noexcept;
  void release_staging() noexcept;
  bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }
  int active_slots() const noexcept { return active_slots_.load(std::memory_order_acquire); }
  std::size_t active_slot_bytes() const noexcept { return active_slot_bytes_.load(std::memory_order_acquire); }
  std::size_t stage_pin_bytes() const noexcept { return stage_pin_bytes_.load(std::memory_order_acquire); }
  std::size_t ra_pin_bytes() const noexcept { return ra_pin_bytes_.load(std::memory_order_acquire); }
  std::size_t pinned_bytes() const noexcept { return pinned_bytes_.load(std::memory_order_acquire); }
  int readahead_slots() const noexcept { return ra_active_slots_.load(std::memory_order_acquire); }  // dead-wiring-ok: test-api
  bool readahead_is_pinned() const noexcept { return ra_pinned_.load(std::memory_order_acquire); }  // dead-wiring-ok: test-api
  std::size_t readahead_hits() const noexcept { return ra_hits_.load(std::memory_order_acquire); }  // dead-wiring-ok: test-api
  std::size_t readahead_pinned_hits() const noexcept { return ra_pin_hits_.load(std::memory_order_acquire); }  // dead-wiring-ok: test-api
  int threads() const noexcept { return threads_; }

 private:
  enum class JobKind : std::uint8_t { copy_warm, read_direct, read_cached };
  struct FilePlan {
    JobKind kind = JobKind::copy_warm;
    std::size_t align = 0;
  };
  struct Job {
    JobKind kind = JobKind::copy_warm;
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    const os::MappedFile* file = nullptr;
    std::size_t file_off = 0;
    std::size_t bytes = 0;
    std::size_t align = 64;
  };
  struct ReadaheadSpan {
    const os::MappedFile* file = nullptr;
    std::size_t span_start = 0;
    std::size_t span_end = 0;
    std::size_t aligned_off = 0;
    std::size_t read_len = 0;
    std::size_t buf_off = 0;
    std::size_t align = 16;
    JobKind kind = JobKind::read_cached;
  };
  struct ReadaheadPiece {
    std::vector<ReadaheadSpan> spans;
    std::size_t buf_bytes = 0;
    std::size_t total_file_bytes = 0;
  };
  struct ReadaheadSlot {
    std::unique_ptr<Pinned> buf;
    gpu::Event dma_done;
    bool dma_in_flight = false;
    int piece_idx = -1;
    bool ready = false;
    bool failed = false;
  };
  struct ReadaheadPin {
    const std::byte* base = nullptr;
    const ReadaheadPiece* piece = nullptr;
    int slot_index = -1;
    int piece_idx = -1;
    bool is_pinned = false;
  };
  struct SlicePool {
    int threads = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    Job job{};
    int job_threads = 1;
    std::exception_ptr err;
    std::uint64_t gen = 0;
    int pending = 0;
    bool stop = false;

    void start(int num_threads);
    void stop_all() noexcept;
    void run(const Job& j);
    void worker_loop(int tid);
  };

  static FilePlan plan_read(const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                            bool bypass_page_cache = false) noexcept;
  bool ensure_gpu();
  std::size_t host_bounce_limit() const noexcept;
  std::byte* ensure_host_bounce();
  std::byte* acquire_slot();
  void submit_slot(cudaStream_t stream);
  void record_or_sync_slot(cudaStream_t stream) noexcept;
  std::size_t fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                             std::size_t span_bytes, FilePlan plan);
  void read_host_chunk(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                       FilePlan plan);
  void upload_staged(void* dst_dev, const ByteSource& src, cudaStream_t stream, bool bypass_page_cache = false);
  void upload_bounce(void* dst_dev, const os::MappedFile* file, std::size_t file_offset, std::size_t bytes,
                     cudaStream_t stream, bool bypass_page_cache = false);
  void run_copy(std::byte* dst, const std::byte* src, std::size_t bytes);
  void run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                  std::size_t align);
  void run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes);
  static void run_slice(const Job& j, int tid, int nthreads);
  void ra_loop();
  bool ra_piece_covers(const ReadaheadPiece& piece, std::span<const DevCopy> copies,
                              const std::vector<std::size_t>& order) const noexcept;
  const std::byte* find_ra_ptr(const ReadaheadPin& pin, const os::MappedFile* file,
                                      std::size_t file_off, std::size_t bytes) const noexcept;
  ReadaheadPin acquire_ra(std::span<const DevCopy> copies, const std::vector<std::size_t>& order);
  void record_ra_dma(const ReadaheadPin& pin, cudaStream_t stream);
  void release_ra(ReadaheadPin& pin) noexcept;
  static void destroy_ra_slots(std::vector<ReadaheadSlot>& dead) noexcept;
  void clear_ra_slots_locked() noexcept;
  void stop_ra_threads() noexcept;
  void drain_locked() noexcept;
  void release_gpu_locked() noexcept;
  void release_staging_locked() noexcept;
  void clear_gpu_buffers() noexcept;
  void update_pinned_bytes() noexcept;
  void release() noexcept;

  std::string note_tag_;
  std::size_t slot_bytes_ = k_default_slot_bytes;
  int threads_ = 1;
  std::array<std::unique_ptr<Pinned>, k_ring_slots> buf_{};
  std::array<gpu::Event, k_ring_slots> done_{};
  std::array<bool, k_ring_slots> in_flight_{};
  int slot_ = 0;
  std::atomic<std::size_t> stage_pin_bytes_{0};
  std::atomic<std::size_t> ra_pin_bytes_{0};
  std::atomic<int> active_slots_{0};
  std::atomic<std::size_t> active_slot_bytes_{0};
  std::atomic<std::size_t> pinned_bytes_{0};
  std::atomic<int> ra_active_slots_{0};
  std::atomic<bool> ra_pinned_{false};
  std::atomic<std::size_t> ra_hits_{0};
  std::atomic<std::size_t> ra_pin_hits_{0};
  bool init_failed_ = false;
  bool unpinned_noted_ = false;
  bool ra_pageable_logged_ = false;
  bool ra_pin_failed_ = false;
  bool ra_pageable_failed_ = false;
  PinRetryState last_fail_{};
  PinRetryState ra_last_pin_fail_{};
  PinRetryState ra_last_pageable_fail_{};
  std::atomic<bool> ready_{false};
  std::unique_ptr<Pinned> host_bounce_;
  std::size_t host_bounce_payload_bytes_ = 0;
  std::mutex op_mu_;
  SlicePool io_pool_;

  std::mutex ra_mu_;
  std::condition_variable ra_cv_prod_;
  std::condition_variable ra_cv_cons_;
  std::condition_variable ra_cv_stop_;
  std::vector<ReadaheadPiece> ra_plan_;
  std::vector<ReadaheadSlot> ra_slots_;
  std::size_t ra_slot_cap_bytes_ = 0;
  bool ra_slots_pinned_ = false;
  int ra_num_slots_ = 0;
  int ra_head_ = 0;
  int ra_tail_ = 0;
  int ra_readers_ = 0;
  bool ra_active_ = false;
  bool ra_in_flight_ = false;
  bool ra_stop_req_ = false;
  bool ra_shutdown_ = false;
  std::thread ra_thread_;
  SlicePool ra_pool_;
};

}

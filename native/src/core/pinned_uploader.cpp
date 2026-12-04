#include "core/pinned_uploader.h"

#include "core/check.h"
#include "core/perf.h"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace h3 {
namespace {

const std::byte* source_ptr(const ByteSource& src) noexcept {
  if (src.data) return src.data;
  if (src.file && src.offset_bytes <= src.file->size()) return src.file->data() + src.offset_bytes;
  return nullptr;
}

bool is_aligned_val(std::size_t v, std::size_t align) noexcept { return (v & (align - 1)) == 0; }

bool is_aligned_ptr(const void* p, std::size_t align) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & (align - 1)) == 0;
}

std::size_t usable_direct_align(const os::MappedFile* file, std::size_t file_off, std::size_t bytes) noexcept {
  if (!file || bytes == 0) return 0;
  const std::size_t align = file->direct_align_bytes();
  if (align == 0 || align > PinnedUploader::k_direct_align || (align & (align - 1)) != 0) return 0;
  if (file->is_cached(file_off, bytes)) return 0;
  return align;
}

template <class CopyT>
std::vector<std::size_t> sort_indices(std::span<const CopyT> copies) {
  std::vector<std::size_t> order;
  order.reserve(copies.size());
  for (std::size_t i = 0; i < copies.size(); ++i) {
    if (copies[i].src.bytes > 0) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    const auto& sa = copies[a].src;
    const auto& sb = copies[b].src;
    if (sa.file != sb.file) return reinterpret_cast<std::uintptr_t>(sa.file) < reinterpret_cast<std::uintptr_t>(sb.file);
    return sa.offset_bytes < sb.offset_bytes;
  });
  return order;
}

template <class CopyT>
std::size_t coalesce_span(std::span<const CopyT> copies, const std::vector<std::size_t>& order, std::size_t start_idx,
                          std::size_t max_span_bytes, std::size_t& span_start, std::size_t& span_end) noexcept {
  const auto& first = copies[order[start_idx]].src;
  span_start = first.offset_bytes;
  span_end = first.offset_bytes + first.bytes;
  std::size_t j = start_idx + 1;
  while (j < order.size()) {
    const auto& next = copies[order[j]].src;
    if (next.file != first.file) break;
    if (next.offset_bytes > span_end + PinnedUploader::k_coalesce_gap_bytes) break;
    const std::size_t cand_end = std::max(span_end, next.offset_bytes + next.bytes);
    if (cand_end - span_start > max_span_bytes) break;
    span_end = cand_end;
    ++j;
  }
  return j;
}

void run_slice(bool direct, std::byte* dst, const std::byte* src, const os::MappedFile* file, std::size_t file_off,
               std::size_t bytes, std::size_t align, int tid, int nthreads) {
  const std::size_t t = static_cast<std::size_t>(tid);
  const std::size_t nt = static_cast<std::size_t>(nthreads);
  if (direct) {
    const std::size_t units = bytes / align;
    const std::size_t begin = ((units * t) / nt) * align;
    const std::size_t end = (tid + 1 == nthreads) ? bytes : ((units * (t + 1)) / nt) * align;
    if (end > begin && file_off + begin < file->size()) file->read_direct(file_off + begin, dst + begin, end - begin);
    return;
  }
  constexpr std::size_t k_line = 64;
  const std::size_t units = (bytes + k_line - 1) / k_line;
  const std::size_t begin = std::min(bytes, ((units * t) / nt) * k_line);
  const std::size_t end = (tid + 1 == nthreads) ? bytes : std::min(bytes, ((units * (t + 1)) / nt) * k_line);
  if (end > begin) os::copy_stream(dst + begin, src + begin, end - begin);
}

}

PinnedUploader::PinnedUploader(const char* note_tag, std::size_t slot_bytes, int threads)
    : note_tag_(note_tag ? note_tag : "uploader_unpinned"),
      slot_bytes_(((slot_bytes > 0 ? slot_bytes : k_default_slot_bytes) + k_direct_align - 1) & ~(k_direct_align - 1)),
      threads_(threads > 0 ? threads : 1) {
  try {
    for (int t = 1; t < threads_; ++t) workers_.emplace_back([this, t] { worker_loop(t); });
  } catch (const std::exception&) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_)
      if (w.joinable()) w.join();
    workers_.clear();
    threads_ = 1;
    stop_ = false;
    perf::state().note(note_tag_.c_str(), "worker_thread_failed");
  }
}

PinnedUploader::~PinnedUploader() noexcept { release(); }

bool PinnedUploader::ensure_gpu() {
  if (gpu_init_attempted_) return ready_;
  gpu_init_attempted_ = true;
  const std::size_t alloc_bytes = slot_bytes_ + 2 * k_direct_align;
  const std::size_t avail_bytes = os::host_mem_available_bytes();
  if (avail_bytes > 0 && 2 * alloc_bytes + k_headroom_bytes > avail_bytes) {
    perf::state().note(note_tag_.c_str(), "low_host_ram");
    return false;
  }
  try {
    for (int i = 0; i < 2; ++i) {
      buf_[i] = std::make_unique<Pinned>(alloc_bytes);
      if (!buf_[i]->is_pinned()) {
        perf::state().note(note_tag_.c_str(), "pinned_alloc_failed");
        release_gpu();
        return false;
      }
      done_[i] = gpu::Event::create(cudaEventDisableTiming);
    }
  } catch (const std::exception&) {
    perf::state().note(note_tag_.c_str(), "pinned_alloc_failed");
    release_gpu();
    return false;
  }
  ready_ = true;
  return true;
}

std::byte* PinnedUploader::ensure_host_bounce() {
  if (!host_bounce_) {
    host_bounce_alloc_bytes_ = k_host_bounce_bytes + 2 * k_direct_align;
    host_bounce_ = static_cast<std::byte*>(os::alloc_host(host_bounce_alloc_bytes_));
  }
  return host_bounce_;
}

std::byte* PinnedUploader::acquire_slot() {
  if (in_flight_[slot_]) done_[slot_].sync();
  return buf_[slot_]->data();
}

void PinnedUploader::submit_slot(cudaStream_t stream) {
  done_[slot_].record(stream);
  in_flight_[slot_] = true;
  slot_ ^= 1;
}

std::size_t PinnedUploader::fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                                           std::size_t span_bytes, std::size_t align) {
  if (align > 0) {
    const std::size_t aligned_off = span_start & ~(align - 1);
    const std::size_t head_pad = span_start - aligned_off;
    const std::size_t read_len = (head_pad + span_bytes + align - 1) & ~(align - 1);
    run_job(JobKind::read_direct, dst, nullptr, file, aligned_off, read_len, align);
    return aligned_off;
  }
  run_job(JobKind::copy_warm, dst, file->data() + span_start, nullptr, 0, span_bytes, 64);
  return span_start;
}

void PinnedUploader::upload(void* dst_dev, const ByteSource& src, cudaStream_t stream) {
  if (src.bytes == 0) return;
  const DevCopy item{dst_dev, src};
  upload_batch(std::span<const DevCopy>(&item, 1), stream);
}

void PinnedUploader::upload_batch(std::span<const DevCopy> copies, cudaStream_t stream) {
  if (copies.empty()) return;
  if (!ensure_gpu()) {
    for (const DevCopy& c : copies) {
      if (c.src.bytes == 0) continue;
      CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, source_ptr(c.src), c.src.bytes, cudaMemcpyHostToDevice, stream));
    }
    return;
  }

  const std::vector<std::size_t> order = sort_indices(copies);
  for (std::size_t i = 0; i < order.size();) {
    const DevCopy& first = copies[order[i]];
    if (!first.src.file) {
      auto* dst = static_cast<std::byte*>(first.dst_dev);
      const std::byte* src = first.src.data;
      if (first.src.bytes < k_min_chunk_bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, first.src.bytes, cudaMemcpyHostToDevice, stream));
      } else {
        for (std::size_t off = 0; off < first.src.bytes;) {
          const std::size_t chunk = std::min(slot_bytes_, first.src.bytes - off);
          std::byte* slot_buf = acquire_slot();
          run_job(JobKind::copy_warm, slot_buf, src + off, nullptr, 0, chunk, 64);
          CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf, chunk, cudaMemcpyHostToDevice, stream));
          submit_slot(stream);
          off += chunk;
        }
      }
      ++i;
      continue;
    }

    if (first.src.bytes > slot_bytes_) {
      auto* dst = static_cast<std::byte*>(first.dst_dev);
      const os::MappedFile* file = first.src.file;
      for (std::size_t off = 0; off < first.src.bytes;) {
        const std::size_t chunk = std::min(slot_bytes_, first.src.bytes - off);
        const std::size_t file_off = first.src.offset_bytes + off;
        const std::size_t align = usable_direct_align(file, file_off, chunk);
        std::byte* slot_buf = acquire_slot();
        const std::size_t base_off = fill_from_file(slot_buf, file, file_off, chunk, align);
        CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf + (file_off - base_off), chunk, cudaMemcpyHostToDevice, stream));
        submit_slot(stream);
        off += chunk;
      }
      ++i;
      continue;
    }

    std::size_t span_start = 0, span_end = 0;
    const std::size_t j = coalesce_span(copies, order, i, slot_bytes_, span_start, span_end);
    const std::size_t span_bytes = span_end - span_start;
    const os::MappedFile* file = first.src.file;
    const std::size_t align = usable_direct_align(file, span_start, span_bytes);
    if (align == 0 && span_bytes < k_min_chunk_bytes) {
      for (std::size_t k = i; k < j; ++k) {
        const DevCopy& item = copies[order[k]];
        CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, source_ptr(item.src), item.src.bytes, cudaMemcpyHostToDevice, stream));
      }
    } else {
      std::byte* slot_buf = acquire_slot();
      const std::size_t base_off = fill_from_file(slot_buf, file, span_start, span_bytes, align);
      for (std::size_t k = i; k < j; ++k) {
        const DevCopy& item = copies[order[k]];
        CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + (item.src.offset_bytes - base_off), item.src.bytes,
                                   cudaMemcpyHostToDevice, stream));
      }
      submit_slot(stream);
    }
    i = j;
  }
}

void PinnedUploader::read_host(void* dst_host, const ByteSource& src) {
  if (src.bytes == 0) return;
  const HostCopy item{dst_host, src};
  read_host_batch(std::span<const HostCopy>(&item, 1));
}

void PinnedUploader::read_host_batch(std::span<const HostCopy> copies) {
  if (copies.empty()) return;
  const std::vector<std::size_t> order = sort_indices(copies);
  for (std::size_t i = 0; i < order.size();) {
    const HostCopy& first = copies[order[i]];
    if (!first.src.file) {
      run_job(JobKind::copy_warm, static_cast<std::byte*>(first.dst_host), first.src.data, nullptr, 0, first.src.bytes,
              64);
      ++i;
      continue;
    }

    if (first.src.bytes > k_host_bounce_bytes) {
      auto* dst = static_cast<std::byte*>(first.dst_host);
      const os::MappedFile* file = first.src.file;
      const std::size_t align = usable_direct_align(file, first.src.offset_bytes, first.src.bytes);
      if (align == 0) {
        run_job(JobKind::copy_warm, dst, source_ptr(first.src), nullptr, 0, first.src.bytes, 64);
      } else if (is_aligned_ptr(dst, align) && is_aligned_val(first.src.offset_bytes, align) &&
                 is_aligned_val(first.src.bytes, align)) {
        run_job(JobKind::read_direct, dst, nullptr, file, first.src.offset_bytes, first.src.bytes, align);
      } else {
        std::byte* bounce = ensure_host_bounce();
        for (std::size_t off = 0; off < first.src.bytes;) {
          const std::size_t chunk = std::min(k_host_bounce_bytes, first.src.bytes - off);
          const std::size_t file_off = first.src.offset_bytes + off;
          const std::size_t base_off = fill_from_file(bounce, file, file_off, chunk, align);
          run_job(JobKind::copy_warm, dst + off, bounce + (file_off - base_off), nullptr, 0, chunk, 64);
          off += chunk;
        }
      }
      ++i;
      continue;
    }

    std::size_t span_start = 0, span_end = 0;
    const std::size_t j = coalesce_span(copies, order, i, k_host_bounce_bytes, span_start, span_end);
    const std::size_t span_bytes = span_end - span_start;
    const os::MappedFile* file = first.src.file;
    const std::size_t align = usable_direct_align(file, span_start, span_bytes);
    if (align == 0) {
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_job(JobKind::copy_warm, static_cast<std::byte*>(item.dst_host), source_ptr(item.src), nullptr, 0,
                item.src.bytes, 64);
      }
    } else if (j == i + 1 && is_aligned_ptr(first.dst_host, align) && is_aligned_val(first.src.offset_bytes, align) &&
               is_aligned_val(first.src.bytes, align)) {
      run_job(JobKind::read_direct, static_cast<std::byte*>(first.dst_host), nullptr, file, first.src.offset_bytes,
              first.src.bytes, align);
    } else {
      std::byte* bounce = ensure_host_bounce();
      const std::size_t base_off = fill_from_file(bounce, file, span_start, span_bytes, align);
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_job(JobKind::copy_warm, static_cast<std::byte*>(item.dst_host),
                bounce + (item.src.offset_bytes - base_off), nullptr, 0, item.src.bytes, 64);
      }
    }
    i = j;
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

void PinnedUploader::run_job(JobKind kind, std::byte* dst, const std::byte* src, const os::MappedFile* file,
                             std::size_t file_off, std::size_t bytes, std::size_t align) {
  if (bytes == 0) return;
  const bool direct = (kind == JobKind::read_direct);
  const std::size_t min_parallel = direct ? k_min_chunk_bytes : k_parallel_min_bytes;
  if (bytes < min_parallel || workers_.empty()) {
    run_slice(direct, dst, src, file, file_off, bytes, align, 0, 1);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    job_kind_ = kind;
    job_dst_ = dst;
    job_src_ = src;
    job_file_ = file;
    job_file_off_ = file_off;
    job_bytes_ = bytes;
    job_align_ = align;
    job_err_ = nullptr;
    pending_ = threads_ - 1;
    ++gen_;
  }
  cv_.notify_all();
  std::exception_ptr main_err;
  try {
    run_slice(direct, dst, src, file, file_off, bytes, align, 0, threads_);
  } catch (...) {
    main_err = std::current_exception();
  }
  std::exception_ptr worker_err;
  {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    worker_err = std::exchange(job_err_, nullptr);
  }
  if (main_err) std::rethrow_exception(main_err);
  if (worker_err) std::rethrow_exception(worker_err);
}

void PinnedUploader::worker_loop(int tid) {
  std::uint64_t seen = 0;
  for (;;) {
    JobKind kind = JobKind::copy_warm;
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    const os::MappedFile* file = nullptr;
    std::size_t file_off = 0, bytes = 0, align = 64;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      kind = job_kind_;
      dst = job_dst_;
      src = job_src_;
      file = job_file_;
      file_off = job_file_off_;
      bytes = job_bytes_;
      align = job_align_;
    }
    std::exception_ptr err;
    try {
      run_slice(kind == JobKind::read_direct, dst, src, file, file_off, bytes, align, tid, threads_);
    } catch (...) {
      err = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (err && !job_err_) job_err_ = err;
    if (--pending_ == 0) done_cv_.notify_one();
  }
}

void PinnedUploader::release_gpu() noexcept {
  drain();
  for (int i = 0; i < 2; ++i) {
    done_[i].reset();
    buf_[i].reset();
  }
  ready_ = false;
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
  release_gpu();
  if (host_bounce_) {
    os::free_host(host_bounce_, host_bounce_alloc_bytes_);
    host_bounce_ = nullptr;
    host_bounce_alloc_bytes_ = 0;
  }
}

}

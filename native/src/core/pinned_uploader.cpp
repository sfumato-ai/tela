#include "core/pinned_uploader.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tela {
namespace {

struct DirectSpan {
  std::size_t aligned_off = 0;
  std::size_t read_len = 0;
};

DirectSpan direct_span(std::size_t span_start, std::size_t span_bytes, std::size_t align) {
  const std::size_t aligned_off = span_start & ~(align - 1);
  const std::size_t read_len = checked::round_up(checked::add(span_start - aligned_off, span_bytes), align);
  return {aligned_off, read_len};
}

bool can_direct_into(const void* dst, std::size_t off, std::size_t bytes, std::size_t align) noexcept {
  const std::size_t mask = align - 1;
  return ((reinterpret_cast<std::uintptr_t>(dst) | off | bytes) & mask) == 0;
}

std::size_t current_ram_owned_bytes() noexcept {
  const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0});
  return lim ? lim->account.owned_bytes + lim->account.pending_owned_bytes : 0;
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

}

std::vector<PinnedUploader::StagingOption> PinnedUploader::plan_staging_options(
    std::size_t requested_slot_bytes) noexcept {
  std::vector<StagingOption> opts;
  const std::size_t req = align_slot_bytes(requested_slot_bytes);
  opts.push_back(StagingOption{k_ring_slots, req});
  std::size_t cur = req;
  while (cur > k_min_slot_bytes) {
    const std::size_t next = std::max(k_min_slot_bytes, align_slot_bytes(cur / 2));
    if (next >= cur) break;
    opts.push_back(StagingOption{k_ring_slots, next});
    cur = next;
  }
  const std::size_t min_slot = std::min(req, k_min_slot_bytes);
  if constexpr (k_ring_slots > 2) opts.push_back(StagingOption{2, min_slot});
  return opts;
}

bool PinnedUploader::should_retry_pin(const PinRetryState& cur, const PinRetryState& last_fail,
                                      std::size_t min_ring_bytes) noexcept {
  if (cur.ram_budget != last_fail.ram_budget || cur.pin_limit != last_fail.pin_limit) return true;
  if (last_fail.pin_owned >= min_ring_bytes && cur.pin_owned <= last_fail.pin_owned - min_ring_bytes) return true;
  if (last_fail.ram_owned >= min_ring_bytes && cur.ram_owned <= last_fail.ram_owned - min_ring_bytes) return true;
  return false;
}

int PinnedUploader::plan_ra_slots(std::size_t piece_bytes, std::size_t tier2_piece_count,
                                         std::size_t avail_ram_bytes, std::size_t headroom_bytes,
                                         std::optional<std::size_t> ram_cap_rem) noexcept {
  if (piece_bytes == 0 || tier2_piece_count < 2u) return 0;
  const std::size_t raw = ram_cap_rem.has_value()
                              ? std::min(avail_ram_bytes, *ram_cap_rem)
                              : avail_ram_bytes;
  const std::size_t budget = vram::sat_sub(raw, headroom_bytes);
  const std::size_t slot_stride = align_slot_bytes(piece_bytes);
  if (slot_stride == 0u) return 0;
  const std::size_t slots = std::min<std::size_t>(
      {static_cast<std::size_t>(k_max_readahead_slots), tier2_piece_count, budget / slot_stride});
  return slots >= 2u ? static_cast<int>(slots) : 0;
}

int PinnedUploader::default_io_threads(std::size_t slot_bytes) noexcept {
  return os::plan_io_threads(os::effective_cpu_count(), os::probe_host_budget(), staging_pin_bytes(slot_bytes));
}

PinnedUploader::PinnedUploader(const char* note_tag, std::size_t slot_bytes, int threads)
    : note_tag_(note_tag ? note_tag : "uploader_unpinned"),
      slot_bytes_(align_slot_bytes(slot_bytes)),
      threads_(threads > 0 ? threads : default_io_threads(slot_bytes_)) {
  try {
    io_pool_.start(threads_);
  } catch (const std::exception&) {
    io_pool_.stop_all();
    threads_ = 1;
    const std::string detail = note_tag_ + ": worker_thread_failed";
    perf::state().note("uploader_worker_thread_failed", detail.c_str());
  }
}

PinnedUploader::~PinnedUploader() noexcept { release(); }

bool PinnedUploader::prepare_gpu() {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  return ensure_gpu();
}

bool PinnedUploader::ensure_gpu() {
  if (ready_.load(std::memory_order_acquire)) return true;
  const std::vector<StagingOption> options = plan_staging_options(slot_bytes_);
  const std::size_t min_ring_bytes = staging_pin_bytes(options.back().slot_bytes, options.back().slots);
  const os::HostCapacity cap = os::host_capacity();
  const PinRetryState cur{
      os::currently_pinned_bytes(),
      current_ram_owned_bytes(),
      os::host_ram_budget_bytes(),
      cap.pin_limit_bytes,
  };
  if (init_failed_ && !should_retry_pin(cur, last_fail_, min_ring_bytes)) {
    return false;
  }

  const std::size_t headroom_bytes = cap.pin_headroom_bytes;
  for (const StagingOption& opt : options) {
    const std::size_t alloc_bytes = slot_alloc_bytes(opt.slot_bytes);
    bool ok = true;
    try {
      for (int i = 0; i < opt.slots; ++i) {
        buf_[static_cast<std::size_t>(i)] = Pinned::try_pin_only(alloc_bytes, headroom_bytes, "host_pin_pageable");
        if (!buf_[static_cast<std::size_t>(i)] || !buf_[static_cast<std::size_t>(i)]->is_pinned()) {
          ok = false;
          break;
        }
        done_[static_cast<std::size_t>(i)] = gpu::Event::create(cudaEventDisableTiming);
      }
    } catch (const std::exception&) {
      ok = false;
    }
    if (ok) {
      slot_ = 0;
      active_slots_.store(opt.slots, std::memory_order_release);
      active_slot_bytes_.store(opt.slot_bytes, std::memory_order_release);
      stage_pin_bytes_.store(staging_pin_bytes(opt.slot_bytes, opt.slots), std::memory_order_release);
      update_pinned_bytes();
      init_failed_ = false;
      ready_.store(true, std::memory_order_release);
      if (active_slots() < k_ring_slots || active_slot_bytes() < slot_bytes_) {
        const std::string detail = note_tag_ + ": slots=" + std::to_string(active_slots()) +
                                   " slot_mib=" + std::to_string(active_slot_bytes() >> 20);
        perf::state().note("uploader_staging_degraded", detail.c_str());
      }
      return true;
    }
    clear_gpu_buffers();
  }

  init_failed_ = true;
  last_fail_ = PinRetryState{
      os::currently_pinned_bytes(),
      current_ram_owned_bytes(),
      os::host_ram_budget_bytes(),
      os::host_capacity().pin_limit_bytes,
  };
  if (!unpinned_noted_) {
    unpinned_noted_ = true;
    const std::string detail = note_tag_ + ": pinned_alloc_failed";
    perf::state().note("uploader_unpinned", detail.c_str());
  }
  return false;
}

std::size_t PinnedUploader::host_bounce_limit() const noexcept {
  if (host_bounce_) return host_bounce_payload_bytes_;
  std::size_t payload = std::min(k_host_bounce_bytes, slot_bytes_);
  std::size_t ram_floor = 0;
  try {
    ram_floor = cuda::refresh_host_memory();
  } catch (...) {
    ram_floor = os::host_pin_headroom_bytes();
  }
  const std::size_t rem =
      admission::available_ram_above_floor(&cuda::memory_ledger(), os::host_mem_info(), ram_floor);
  if (rem > 2 * k_direct_align_bytes) {
    const std::size_t max_pay = ((rem - 2 * k_direct_align_bytes) / k_direct_align_bytes) * k_direct_align_bytes;
    if (max_pay < payload) payload = max_pay;
  } else {
    payload = k_direct_align_bytes;
  }
  return std::max(payload, k_direct_align_bytes);
}

std::byte* PinnedUploader::ensure_host_bounce() {
  if (!host_bounce_) {
    const std::size_t payload = host_bounce_limit();
    host_bounce_ = Pinned::unpinned(payload + 2 * k_direct_align_bytes);
    host_bounce_payload_bytes_ = payload;
  }
  return host_bounce_->data();
}

std::byte* PinnedUploader::acquire_slot() {
  const auto idx = static_cast<std::size_t>(slot_);
  if (in_flight_[idx]) {
    done_[idx].sync();
    in_flight_[idx] = false;
  }
  return buf_[idx]->data();
}

void PinnedUploader::record_or_sync_slot(cudaStream_t stream) noexcept {
  const auto idx = static_cast<std::size_t>(slot_);
  const int n = std::max(1, active_slots_.load(std::memory_order_relaxed));
  try {
    done_[idx].record(stream);
    in_flight_[idx] = true;
    slot_ = (slot_ + 1) % n;
  } catch (...) {
    gpu::drain_stream(stream);
    in_flight_[idx] = false;
  }
}

void PinnedUploader::submit_slot(cudaStream_t stream) {
  const auto idx = static_cast<std::size_t>(slot_);
  const int n = std::max(1, active_slots_.load(std::memory_order_relaxed));
  try {
    done_[idx].record(stream);
  } catch (...) {
    gpu::drain_stream(stream);
    in_flight_[idx] = false;
    throw;
  }
  in_flight_[idx] = true;
  slot_ = (slot_ + 1) % n;
}

void PinnedUploader::run_copy(std::byte* dst, const std::byte* src, std::size_t bytes) {
  io_pool_.run({JobKind::copy_warm, dst, src, nullptr, 0, bytes, 64});
}

void PinnedUploader::run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                                std::size_t align) {
  io_pool_.run({JobKind::read_direct, dst, nullptr, file, file_off, bytes, align});
}

void PinnedUploader::run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes) {
  io_pool_.run({JobKind::read_cached, dst, nullptr, file, file_off, bytes, 64});
}

PinnedUploader::FilePlan PinnedUploader::plan_read(const os::MappedFile* file, std::size_t file_off,
                                                   std::size_t bytes, bool bypass_page_cache) noexcept {
  if (!file || bytes == 0) return {};
  if (!bypass_page_cache && file->prefers_cached_read() && file->prefers_cached_read_cold()) {
    return {JobKind::read_cached, 0};
  }
  if (!bypass_page_cache && file->is_cached(file_off, bytes)) {
    return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
  }
  if (!bypass_page_cache && file->prefers_cached_read_cold()) {
    return {JobKind::read_cached, 0};
  }
  const std::size_t align = file->direct_align_bytes();
  if (align > 0 && align <= k_direct_align_bytes && is_pow2(align)) {
    return {JobKind::read_direct, align};
  }
  return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
}

std::size_t PinnedUploader::fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                                           std::size_t span_bytes, FilePlan plan) {
  if (plan.kind == JobKind::read_direct) {
    const DirectSpan ds = direct_span(span_start, span_bytes, plan.align);
    run_direct(dst, file, ds.aligned_off, ds.read_len, plan.align);
    return ds.aligned_off;
  }
  if (plan.kind == JobKind::read_cached) {
    run_cached(dst, file, span_start, span_bytes);
    return span_start;
  }
  run_copy(dst, file->data() + span_start, span_bytes);
  return span_start;
}

void PinnedUploader::read_host_chunk(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                                     std::size_t bytes, FilePlan plan) {
  if (plan.kind == JobKind::copy_warm) {
    run_copy(dst, file->data() + file_off, bytes);
  } else if (plan.kind == JobKind::read_cached) {
    run_cached(dst, file, file_off, bytes);
  } else if (can_direct_into(dst, file_off, bytes, plan.align)) {
    run_direct(dst, file, file_off, bytes, plan.align);
  } else {
    std::byte* bounce = ensure_host_bounce();
    const std::size_t base_off = fill_from_file(bounce, file, file_off, bytes, plan);
    run_copy(dst, bounce + (file_off - base_off), bytes);
  }
}

void PinnedUploader::upload(void* dst_dev, const ByteSource& src, cudaStream_t stream) {
  if (src.bytes == 0) return;
  const DevCopy item{dst_dev, src};
  upload_batch(std::span<const DevCopy>(&item, 1), stream);
}

void PinnedUploader::upload_streamed(void* dst_dev, const Copy& copy, cudaStream_t stream) {
  if (copy.bytes == 0) return;
  if (!copy.file || !copy.file->prefers_cached_read()) {
    upload(dst_dev, copy.host, copy.bytes, stream);
    return;
  }
  const auto offset = copy.file->offset_of(copy.host, copy.bytes);
  if (!offset) throw std::invalid_argument("upload_streamed: source outside checkpoint");
  if (ra_active_slots_.load(std::memory_order_acquire) > 0) {
    const DevCopy item{dst_dev, {copy.host, copy.bytes, copy.file, *offset}};
    upload_batch(std::span<const DevCopy>(&item, 1), stream);
    return;
  }
  std::lock_guard<std::mutex> op_lock(op_mu_);
  if (ensure_gpu()) {
    upload_staged(dst_dev, {copy.host, copy.bytes, copy.file, *offset}, stream);
    return;
  }

  upload_bounce(dst_dev, copy.file, *offset, copy.bytes, stream);
}

void PinnedUploader::upload_bounce(void* dst_dev, const os::MappedFile* file, std::size_t file_offset,
                                   std::size_t bytes, cudaStream_t stream, bool bypass_page_cache) {
  auto* dst = static_cast<std::byte*>(dst_dev);
  std::byte* bounce = ensure_host_bounce();
  for (std::size_t off = 0; off < bytes;) {
    const std::size_t chunk = std::min(host_bounce_payload_bytes_, bytes - off);
    const std::size_t file_off = file_offset + off;
    const FilePlan plan = plan_read(file, file_off, chunk, bypass_page_cache);
    const std::size_t base_off = fill_from_file(bounce, file, file_off, chunk, plan);
    CUDA_CHECK(cudaMemcpyAsync(dst + off, bounce + (file_off - base_off), chunk, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    off += chunk;
  }
}

void PinnedUploader::upload_staged(void* dst_dev, const ByteSource& src, cudaStream_t stream, bool bypass_page_cache) {
  if (!dst_dev && src.bytes > 0) throw std::invalid_argument("PinnedUploader::upload_staged: null device pointer");
  if (!src.file && src.bytes > 0 && !src.data)
    throw std::invalid_argument("PinnedUploader::upload_staged: null host pointer");
  auto* dst = static_cast<std::byte*>(dst_dev);
  const std::size_t cap = active_slot_bytes_.load(std::memory_order_relaxed);
  for (std::size_t off = 0; off < src.bytes;) {
    const std::size_t chunk = std::min(cap, src.bytes - off);
    std::byte* slot_buf = acquire_slot();
    std::size_t delta = 0;
    if (src.file) {
      const std::size_t file_off = src.offset_bytes + off;
      const FilePlan plan = plan_read(src.file, file_off, chunk, bypass_page_cache);
      const std::size_t base_off = fill_from_file(slot_buf, src.file, file_off, chunk, plan);
      delta = file_off - base_off;
    } else {
      run_copy(slot_buf, src.data + off, chunk);
    }
    CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf + delta, chunk, cudaMemcpyHostToDevice, stream));
    submit_slot(stream);
    off += chunk;
  }
}

void PinnedUploader::upload_batch(std::span<const DevCopy> copies, cudaStream_t stream, bool bypass_page_cache) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const std::vector<std::size_t> order = sort_indices(copies);
  if (order.empty()) return;
  for (std::size_t idx : order) {
    const DevCopy& c = copies[idx];
    if (!c.dst_dev) throw std::invalid_argument("PinnedUploader::upload_batch: null device pointer");
    if (!c.src.file && !c.src.data) throw std::invalid_argument("PinnedUploader::upload_batch: null host pointer");
  }
  if (!ensure_gpu()) {
    bool needs_sync = false;
    for (std::size_t idx : order) {
      const DevCopy& c = copies[idx];
      if (c.src.file && (bypass_page_cache || c.src.file->prefers_cached_read())) {
        upload_bounce(c.dst_dev, c.src.file, c.src.offset_bytes, c.src.bytes, stream, bypass_page_cache);
        continue;
      }
      needs_sync = true;
      CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, c.src.ptr(), c.src.bytes, cudaMemcpyHostToDevice, stream));
    }
    if (needs_sync) gpu::sync_setup(stream);
    return;
  }

  const std::size_t cap = active_slot_bytes_.load(std::memory_order_relaxed);
  auto stage_host_batch = [&](std::size_t& i, auto&& can_take, auto&& resolve_ptr) {
    const DevCopy& first = copies[order[i]];
    if (first.src.bytes > cap) {
      upload_staged(first.dst_dev, ByteSource{resolve_ptr(first), first.src.bytes, nullptr, 0}, stream);
      ++i;
      return;
    }
    std::byte* slot_buf = acquire_slot();
    std::size_t used = 0;
    bool queued = false;
    try {
      while (i < order.size()) {
        const DevCopy& item = copies[order[i]];
        if (!can_take(item) || item.src.bytes > cap) break;
        const std::size_t aligned_used = round_up(used, std::size_t(16));
        if (aligned_used + item.src.bytes > cap) break;
        run_copy(slot_buf + aligned_used, resolve_ptr(item), item.src.bytes);
        CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used, item.src.bytes,
                                   cudaMemcpyHostToDevice, stream));
        used = aligned_used + item.src.bytes;
        queued = true;
        ++i;
      }
    } catch (...) {
      if (queued) record_or_sync_slot(stream);
      throw;
    }
    if (queued) submit_slot(stream);
  };

  if (ra_active_slots_.load(std::memory_order_acquire) > 0) {
    ReadaheadPin pin = acquire_ra(copies, order);
    if (pin.base != nullptr) {
      struct PinReleaseGuard {
        PinnedUploader* uploader;
        ReadaheadPin* pin;
        ~PinReleaseGuard() noexcept { uploader->release_ra(*pin); }
      } guard{this, &pin};
      if (pin.is_pinned) {
        bool issued_pinned = false;
        try {
          for (std::size_t i = 0; i < order.size();) {
            const DevCopy& item = copies[order[i]];
            if (item.src.file) {
              const std::byte* ra_ptr = find_ra_ptr(pin, item.src.file, item.src.offset_bytes, item.src.bytes);
              CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, ra_ptr, item.src.bytes, cudaMemcpyHostToDevice, stream));
              issued_pinned = true;
              ++i;
            } else {
              stage_host_batch(
                  i, [](const DevCopy& c) noexcept { return c.src.file == nullptr; },
                  [](const DevCopy& c) noexcept { return c.src.data; });
            }
          }
          if (issued_pinned) record_ra_dma(pin, stream);
        } catch (...) {
          if (issued_pinned) gpu::drain_stream(stream);
          throw;
        }
        return;
      }
      auto resolve_ra = [&](const DevCopy& item) noexcept -> const std::byte* {
        return item.src.file ? find_ra_ptr(pin, item.src.file, item.src.offset_bytes, item.src.bytes)
                             : item.src.data;
      };
      for (std::size_t i = 0; i < order.size();) {
        stage_host_batch(i, [](const DevCopy&) noexcept { return true; }, resolve_ra);
      }
      return;
    }
  }

  for (std::size_t i = 0; i < order.size();) {
    const DevCopy& first = copies[order[i]];
    if (!first.src.file) {
      stage_host_batch(
          i, [](const DevCopy& item) noexcept { return item.src.file == nullptr; },
          [](const DevCopy& item) noexcept { return item.src.data; });
      continue;
    }

    if (first.src.bytes > cap) {
      upload_staged(first.dst_dev, first.src, stream, bypass_page_cache);
      ++i;
      continue;
    }

    std::byte* slot_buf = acquire_slot();
    std::size_t used = 0;
    bool queued = false;
    try {
      while (i < order.size()) {
        const DevCopy& cur = copies[order[i]];
        if (!cur.src.file || cur.src.bytes > cap) break;
        std::size_t span_start = 0, span_end = 0;
        const std::size_t j = coalesce_span(copies, order, i, cap, span_start, span_end);
        const std::size_t span_bytes = span_end - span_start;
        const FilePlan plan = plan_read(cur.src.file, span_start, span_bytes, bypass_page_cache);
        const std::size_t align = (plan.kind == JobKind::read_direct) ? plan.align : std::size_t(16);
        const std::size_t aligned_used = round_up(used, align);
        const std::size_t read_len =
            (plan.kind == JobKind::read_direct) ? direct_span(span_start, span_bytes, plan.align).read_len : span_bytes;
        if (queued && aligned_used + read_len > cap) break;
        const std::size_t base_off = fill_from_file(slot_buf + aligned_used, cur.src.file, span_start, span_bytes, plan);
        for (std::size_t k = i; k < j; ++k) {
          const DevCopy& item = copies[order[k]];
          CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used + (item.src.offset_bytes - base_off),
                                     item.src.bytes, cudaMemcpyHostToDevice, stream));
          queued = true;
        }
        used = aligned_used + read_len;
        i = j;
      }
    } catch (...) {
      if (queued) record_or_sync_slot(stream);
      throw;
    }
    if (queued) submit_slot(stream);
  }
}

void PinnedUploader::download_chunks(const void* src_dev, std::size_t bytes, cudaStream_t stream,
                                     DownloadChunkFn on_chunk, void* ctx) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  if (bytes == 0) return;
  if (!src_dev || !on_chunk) throw std::invalid_argument("PinnedUploader::download_chunks: null argument");
  const auto* src = static_cast<const std::byte*>(src_dev);
  if (!ensure_gpu()) {
    std::byte* bounce = ensure_host_bounce();
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t chunk = std::min(host_bounce_payload_bytes_, bytes - off);
      CUDA_CHECK(cudaMemcpyAsync(bounce, src + off, chunk, cudaMemcpyDeviceToHost, stream));
      gpu::sync_setup(stream);
      on_chunk(ctx, bounce, chunk);
      off += chunk;
    }
    return;
  }
  drain_locked();
  const int nslots = std::max(1, active_slots_.load(std::memory_order_relaxed));
  const std::size_t cap = active_slot_bytes_.load(std::memory_order_relaxed);
  std::array<std::size_t, k_ring_slots> pending{};
  auto flush_slot = [&](int s) {
    const auto idx = static_cast<std::size_t>(s);
    if (!in_flight_[idx]) return;
    done_[idx].sync();
    in_flight_[idx] = false;
    const std::size_t n = std::exchange(pending[idx], 0);
    if (n > 0) on_chunk(ctx, buf_[idx]->data(), n);
  };
  try {
    for (std::size_t off = 0; off < bytes;) {
      const int s = slot_;
      flush_slot(s);
      const std::size_t chunk = std::min(cap, bytes - off);
      CUDA_CHECK(cudaMemcpyAsync(buf_[static_cast<std::size_t>(s)]->data(), src + off, chunk,
                                 cudaMemcpyDeviceToHost, stream));
      pending[static_cast<std::size_t>(s)] = chunk;
      submit_slot(stream);
      off += chunk;
    }
    for (int k = 0; k < nslots; ++k) {
      flush_slot((slot_ + k) % nslots);
    }
  } catch (...) {
    drain_locked();
    throw;
  }
}

void PinnedUploader::download(void* dst_host, const void* src_dev, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!dst_host || !src_dev) throw std::invalid_argument("PinnedUploader::download: null pointer");
  struct CopyCtx {
    PinnedUploader* self;
    std::byte* dst;
    std::size_t off;
  } ctx{this, static_cast<std::byte*>(dst_host), 0};
  download_chunks(
      src_dev, bytes, stream,
      [](void* raw, const std::byte* data, std::size_t n) {
        auto* c = static_cast<CopyCtx*>(raw);
        c->self->run_copy(c->dst + c->off, data, n);
        c->off += n;
      },
      &ctx);
}

void PinnedUploader::read_host(void* dst_host, const ByteSource& src, bool bypass_page_cache) {
  if (src.bytes == 0) return;
  const HostCopy item{dst_host, src};
  read_host_batch(std::span<const HostCopy>(&item, 1), bypass_page_cache);
}

void PinnedUploader::read_host_batch(std::span<const HostCopy> copies, bool bypass_page_cache) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const std::vector<std::size_t> order = sort_indices(copies);
  if (order.empty()) return;
  for (std::size_t idx : order) {
    const HostCopy& c = copies[idx];
    if (!c.dst_host) throw std::invalid_argument("PinnedUploader::read_host_batch: null host destination");
    if (!c.src.file && !c.src.data) throw std::invalid_argument("PinnedUploader::read_host_batch: null host pointer");
  }
  for (std::size_t i = 0; i < order.size();) {
    const HostCopy& first = copies[order[i]];
    if (!first.src.file) {
      run_copy(static_cast<std::byte*>(first.dst_host), first.src.data, first.src.bytes);
      ++i;
      continue;
    }

    const std::size_t bounce_cap = host_bounce_limit();
    if (first.src.bytes > bounce_cap) {
      auto* dst = static_cast<std::byte*>(first.dst_host);
      const os::MappedFile* file = first.src.file;
      const FilePlan full_plan = plan_read(file, first.src.offset_bytes, first.src.bytes, bypass_page_cache);
      if (full_plan.kind == JobKind::read_direct &&
          can_direct_into(dst, first.src.offset_bytes, first.src.bytes, full_plan.align)) {
        run_direct(dst, file, first.src.offset_bytes, first.src.bytes, full_plan.align);
      } else {
        for (std::size_t off = 0; off < first.src.bytes;) {
          const std::size_t chunk = std::min(bounce_cap, first.src.bytes - off);
          const std::size_t file_off = first.src.offset_bytes + off;
          read_host_chunk(dst + off, file, file_off, chunk, plan_read(file, file_off, chunk, bypass_page_cache));
          off += chunk;
        }
      }
      ++i;
      continue;
    }

    std::size_t span_start = 0, span_end = 0;
    const std::size_t j = coalesce_span(copies, order, i, bounce_cap, span_start, span_end);
    const std::size_t span_bytes = span_end - span_start;
    const os::MappedFile* file = first.src.file;
    const FilePlan plan = plan_read(file, span_start, span_bytes, bypass_page_cache);
    if (j == i + 1) {
      read_host_chunk(static_cast<std::byte*>(first.dst_host), file, first.src.offset_bytes, first.src.bytes, plan);
    } else if (plan.kind == JobKind::copy_warm) {
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_copy(static_cast<std::byte*>(item.dst_host), item.src.ptr(), item.src.bytes);
      }
    } else {
      std::byte* bounce = ensure_host_bounce();
      const std::size_t base_off = fill_from_file(bounce, file, span_start, span_bytes, plan);
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_copy(static_cast<std::byte*>(item.dst_host), bounce + (item.src.offset_bytes - base_off), item.src.bytes);
      }
    }
    i = j;
  }
}

void PinnedUploader::drain_locked() noexcept {
  for (std::size_t i = 0; i < buf_.size(); ++i) {
    if (in_flight_[i] && done_[i]) {
      done_[i].sync_nothrow();
      in_flight_[i] = false;
    }
  }
  std::array<const gpu::Event*, k_max_readahead_slots> ra_events{};
  std::size_t ra_count = 0;
  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    for (const ReadaheadSlot& s : ra_slots_) {
      if (s.dma_in_flight && s.dma_done && ra_count < ra_events.size()) {
        ra_events[ra_count++] = &s.dma_done;
      }
    }
  }
  for (std::size_t i = 0; i < ra_count; ++i) {
    ra_events[i]->sync_nothrow();
  }
}

void PinnedUploader::drain() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  drain_locked();
}

void PinnedUploader::run_slice(const Job& j, int tid, int nthreads) {
  const std::size_t t = static_cast<std::size_t>(tid);
  const std::size_t nt = static_cast<std::size_t>(nthreads);
  if (j.kind == JobKind::read_direct) {
    const std::size_t units = j.bytes / j.align;
    const std::size_t begin = ((units * t) / nt) * j.align;
    const std::size_t end = (tid + 1 == nthreads) ? j.bytes : ((units * (t + 1)) / nt) * j.align;
    if (end > begin) j.file->read_direct(j.file_off + begin, j.dst + begin, end - begin);
    return;
  }
  constexpr std::size_t k_line = 64;
  const std::size_t units = (j.bytes + k_line - 1) / k_line;
  const std::size_t begin = std::min(j.bytes, ((units * t) / nt) * k_line);
  const std::size_t end = (tid + 1 == nthreads) ? j.bytes : std::min(j.bytes, ((units * (t + 1)) / nt) * k_line);
  if (end <= begin) return;
  if (j.kind == JobKind::read_cached) j.file->read_cached(j.file_off + begin, j.dst + begin, end - begin);
  else os::copy_stream(j.dst + begin, j.src + begin, end - begin);
}

void PinnedUploader::SlicePool::start(int num_threads) {
  stop_all();
  threads = std::max(1, num_threads);
  stop = false;
  try {
    for (int t = 1; t < threads; ++t) {
      workers.emplace_back([this, t] { worker_loop(t); });
    }
  } catch (...) {
    stop_all();
    throw;
  }
}

void PinnedUploader::SlicePool::stop_all() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu);
    stop = true;
  }
  cv.notify_all();
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }
  workers.clear();
  threads = 1;
}

void PinnedUploader::SlicePool::run(const Job& j) {
  if (j.bytes == 0) return;
  int active_threads = threads;
  if (j.kind == JobKind::read_direct) {
    if (!os::prefers_parallel_direct()) {
      run_slice(j, 0, 1);
      return;
    }
    const std::size_t max_slices = j.bytes / k_parallel_min_bytes;
    if (max_slices < 2u || workers.empty()) {
      run_slice(j, 0, 1);
      return;
    }
    active_threads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(threads), max_slices));
  } else {
    const std::size_t min_parallel = (j.kind == JobKind::copy_warm) ? k_parallel_min_bytes : k_min_chunk_bytes;
    if (j.bytes < min_parallel || workers.empty()) {
      run_slice(j, 0, 1);
      return;
    }
  }
  {
    std::lock_guard<std::mutex> lock(mu);
    job = j;
    job_threads = active_threads;
    err = nullptr;
    pending = active_threads - 1;
    ++gen;
  }
  cv.notify_all();
  std::exception_ptr main_err;
  try {
    run_slice(j, 0, active_threads);
  } catch (...) {
    main_err = std::current_exception();
  }
  std::exception_ptr worker_err;
  {
    std::unique_lock<std::mutex> lock(mu);
    done_cv.wait(lock, [this] { return pending == 0; });
    worker_err = std::exchange(err, nullptr);
  }
  if (main_err) std::rethrow_exception(main_err);
  if (worker_err) std::rethrow_exception(worker_err);
}

void PinnedUploader::SlicePool::worker_loop(int tid) {
  std::uint64_t seen = 0;
  for (;;) {
    Job j{};
    int active_t = 1;
    {
      std::unique_lock<std::mutex> lock(mu);
      cv.wait(lock, [&] { return stop || gen != seen; });
      if (stop) return;
      seen = gen;
      j = job;
      active_t = job_threads;
    }
    if (tid >= active_t) continue;
    std::exception_ptr slice_err;
    try {
      run_slice(j, tid, active_t);
    } catch (...) {
      slice_err = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(mu);
    if (slice_err && !err) err = slice_err;
    if (--pending == 0) done_cv.notify_one();
  }
}

void PinnedUploader::destroy_ra_slots(std::vector<ReadaheadSlot>& dead) noexcept {
  for (ReadaheadSlot& s : dead) {
    if (s.dma_in_flight && s.dma_done) {
      s.dma_done.sync_nothrow();
      s.dma_in_flight = false;
    }
    s.dma_done.reset();
    s.buf.reset();
  }
  dead.clear();
}

void PinnedUploader::update_pinned_bytes() noexcept {
  const std::size_t total =
      stage_pin_bytes_.load(std::memory_order_relaxed) + ra_pin_bytes_.load(std::memory_order_relaxed);
  pinned_bytes_.store(total, std::memory_order_release);
}

void PinnedUploader::clear_ra_slots_locked() noexcept {
  stop_readahead();
  std::vector<ReadaheadSlot> dead;
  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    dead.swap(ra_slots_);
    ra_slot_cap_bytes_ = 0;
    ra_slots_pinned_ = false;
  }
  ra_pin_bytes_.store(0u, std::memory_order_release);
  update_pinned_bytes();
  destroy_ra_slots(dead);
}

void PinnedUploader::clear_ra_slots() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  clear_ra_slots_locked();
}

void PinnedUploader::start_readahead(const Pieces& pieces) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  stop_readahead();
  if (pieces.copies.size() < 2u) {
    clear_ra_slots_locked();
    return;
  }

  std::size_t total_tier2_bytes = 0;
  for (const auto& piece_copies : pieces.copies) {
    for (const Copy& copy : piece_copies) {
      if (copy.file && copy.bytes > 0) total_tier2_bytes = checked::add(total_tier2_bytes, copy.bytes);
    }
  }
  if (total_tier2_bytes == 0) {
    clear_ra_slots_locked();
    return;
  }

  const os::HostCapacity cap = os::host_capacity();
  const os::HostBudget hb = cuda::probe_host_budget();
  const std::size_t avail_ram_bytes = cap.memory.effective_available_bytes();
  const bool bypass_page_cache = (total_tier2_bytes > avail_ram_bytes);

  std::vector<ReadaheadPiece> plan;
  plan.reserve(pieces.copies.size());
  std::size_t max_buf_bytes = 0;
  for (const auto& piece_copies : pieces.copies) {
    std::vector<DevCopy> file_items;
    file_items.reserve(piece_copies.size());
    std::size_t piece_file_bytes = 0;
    for (const Copy& copy : piece_copies) {
      if (!copy.file || copy.bytes == 0) continue;
      const auto offset = copy.file->offset_of(copy.host, copy.bytes);
      if (!offset) continue;
      piece_file_bytes = checked::add(piece_file_bytes, copy.bytes);
      file_items.push_back(DevCopy{nullptr, ByteSource{copy.host, copy.bytes, copy.file, *offset}});
    }
    if (file_items.empty()) continue;

    const std::vector<std::size_t> order = sort_indices(std::span<const DevCopy>(file_items));
    ReadaheadPiece rp{};
    rp.total_file_bytes = piece_file_bytes;
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < order.size();) {
      std::size_t span_start = 0;
      std::size_t span_end = 0;
      const std::size_t next_i = coalesce_span(std::span<const DevCopy>(file_items), order, i,
                                               std::numeric_limits<std::size_t>::max(), span_start, span_end);
      const os::MappedFile* file = file_items[order[i]].src.file;
      const std::size_t span_bytes = span_end - span_start;
      const FilePlan fp = plan_read(file, span_start, span_bytes, bypass_page_cache);
      const std::size_t align = (fp.kind == JobKind::read_direct) ? fp.align : std::size_t(16);
      const DirectSpan ds =
          (fp.kind == JobKind::read_direct) ? direct_span(span_start, span_bytes, align) : DirectSpan{span_start, span_bytes};
      const std::size_t buf_off = checked::round_up(cursor, align);
      cursor = checked::add(buf_off, ds.read_len);
      rp.spans.push_back(ReadaheadSpan{file, span_start, span_end, ds.aligned_off, ds.read_len, buf_off, align, fp.kind});
      i = next_i;
    }
    rp.buf_bytes = cursor;
    max_buf_bytes = std::max(max_buf_bytes, rp.buf_bytes);
    plan.push_back(std::move(rp));
  }

  if (plan.size() < 2u || max_buf_bytes == 0) {
    clear_ra_slots_locked();
    return;
  }

  std::size_t cur_ra_bytes = 0;
  std::size_t cur_ra_pin_bytes = 0;
  std::size_t cur_slot_count = 0;
  std::size_t cur_slot_cap = 0;
  bool cur_pinned = false;
  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    cur_slot_count = ra_slots_.size();
    cur_slot_cap = ra_slot_cap_bytes_;
    cur_pinned = ra_slots_pinned_;
    for (const ReadaheadSlot& s : ra_slots_) {
      if (s.buf) {
        cur_ra_bytes = checked::add(cur_ra_bytes, s.buf->size());
        if (s.buf->is_pinned()) cur_ra_pin_bytes = checked::add(cur_ra_pin_bytes, s.buf->size());
      }
    }
  }

  std::optional<std::size_t> ram_cap_rem;
  if (const auto ram = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0});
      ram && ram->account.cap_bytes) {
    const std::size_t used = ram->account.owned_bytes + ram->account.pending_owned_bytes;
    ram_cap_rem = vram::sat_add(vram::sat_sub(*ram->account.cap_bytes, used), cur_ra_bytes);
  }
  const std::size_t alloc_bytes = align_slot_bytes(max_buf_bytes);
  const std::size_t min_ra_pin_bytes = checked::mul(std::size_t{2}, alloc_bytes);
  const auto capture_retry_state = [&]() noexcept {
    return PinRetryState{
        os::currently_pinned_bytes(),
        current_ram_owned_bytes(),
        os::host_ram_budget_bytes(),
        os::host_capacity().pin_limit_bytes,
    };
  };
  const PinRetryState ra_cur{
      os::currently_pinned_bytes(),
      current_ram_owned_bytes(),
      os::host_ram_budget_bytes(),
      cap.pin_limit_bytes,
  };
  const std::size_t eff_avail_ram = vram::sat_add(avail_ram_bytes, cur_ra_bytes);
  const int raw_pageable_target =
      plan_ra_slots(max_buf_bytes, plan.size(), eff_avail_ram, cap.pin_headroom_bytes, ram_cap_rem);
  const bool have_usable_slots = cur_slot_count >= 2u && cur_slot_cap >= alloc_bytes;
  int pageable_target = raw_pageable_target;
  if (ra_pageable_failed_ && !should_retry_pin(ra_cur, ra_last_pageable_fail_, min_ra_pin_bytes)) {
    pageable_target = (!cur_pinned && have_usable_slots)
                          ? std::min(raw_pageable_target, static_cast<int>(cur_slot_count))
                          : 0;
  }
  int pinned_target = 0;
  if (ready_.load(std::memory_order_acquire) && hb.allow_pin && raw_pageable_target >= 2) {
    const bool pin_retry_ok = !ra_pin_failed_ || should_retry_pin(ra_cur, ra_last_pin_fail_, min_ra_pin_bytes);
    if (pin_retry_ok || (cur_pinned && have_usable_slots)) {
      const std::size_t pin_avail = vram::sat_add(hb.pin_free_bytes, cur_ra_pin_bytes);
      const int by_pin = plan_ra_slots(max_buf_bytes, plan.size(), pin_avail, 0u);
      pinned_target = std::min(raw_pageable_target, by_pin);
      if (!pin_retry_ok) pinned_target = std::min(pinned_target, static_cast<int>(cur_slot_count));
    }
  }

  bool want_pinned = (pinned_target >= 2);
  int target_slots = want_pinned ? pinned_target : pageable_target;
  if (target_slots < 2) {
    clear_ra_slots_locked();
    return;
  }

  auto make_slot = [&](bool pinned, std::size_t bytes) -> ReadaheadSlot {
    ReadaheadSlot slot{};
    if (pinned) {
      slot.buf = Pinned::try_pin_only(bytes, cap.pin_headroom_bytes, "host_pin_pageable");
      if (!slot.buf || !slot.buf->is_pinned()) {
        slot.buf.reset();
        return slot;
      }
      slot.dma_done = gpu::Event::create(cudaEventDisableTiming);
    } else {
      slot.buf = Pinned::try_unpinned(bytes, cap.pin_headroom_bytes);
    }
    return slot;
  };

  const std::size_t target_n = static_cast<std::size_t>(target_slots);
  auto recompute_ra_pinned = [this]() noexcept {
    std::size_t bytes = 0;
    for (const ReadaheadSlot& s : ra_slots_) {
      if (s.buf && s.buf->is_pinned()) bytes += s.buf->size();
    }
    return bytes;
  };
  const bool need_rebuild =
      (cur_slot_cap != alloc_bytes && (cur_slot_cap < alloc_bytes || cur_slot_count < target_n)) ||
      (cur_pinned != want_pinned);
  if (need_rebuild) {
    clear_ra_slots_locked();
    std::vector<ReadaheadSlot> fresh;
    fresh.reserve(target_n);
    bool alloc_short = false;
    try {
      for (std::size_t i = 0; i < target_n; ++i) {
        ReadaheadSlot slot = make_slot(want_pinned, alloc_bytes);
        if (!slot.buf) {
          alloc_short = true;
          break;
        }
        fresh.push_back(std::move(slot));
      }
    } catch (...) {
      alloc_short = true;
    }
    if (want_pinned && alloc_short) {
      ra_pin_failed_ = true;
      ra_last_pin_fail_ = capture_retry_state();
    }
    if (want_pinned && fresh.size() < 2u) {
      destroy_ra_slots(fresh);
      want_pinned = false;
      target_slots = pageable_target;
      if (target_slots < 2) return;
      alloc_short = false;
      fresh.reserve(static_cast<std::size_t>(target_slots));
      try {
        for (int i = 0; i < target_slots; ++i) {
          ReadaheadSlot slot = make_slot(false, alloc_bytes);
          if (!slot.buf) {
            alloc_short = true;
            break;
          }
          fresh.push_back(std::move(slot));
        }
      } catch (...) {
        alloc_short = true;
      }
    }
    if (!want_pinned && alloc_short) {
      ra_pageable_failed_ = true;
      ra_last_pageable_fail_ = capture_retry_state();
    }
    if (fresh.size() < 2u) {
      destroy_ra_slots(fresh);
      return;
    }
    if (want_pinned && !alloc_short) {
      ra_pin_failed_ = false;
      ra_last_pin_fail_ = {};
    } else if (!want_pinned && !alloc_short) {
      ra_pageable_failed_ = false;
      ra_last_pageable_fail_ = {};
    }
    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      ra_slots_ = std::move(fresh);
      ra_slot_cap_bytes_ = alloc_bytes;
      ra_slots_pinned_ = want_pinned;
      cur_slot_count = ra_slots_.size();
      ra_pin_bytes_.store(recompute_ra_pinned(), std::memory_order_release);
    }
    update_pinned_bytes();
  } else if (cur_slot_count < target_n) {
    std::vector<ReadaheadSlot> extra;
    extra.reserve(target_n - cur_slot_count);
    bool grow_short = false;
    try {
      for (std::size_t i = cur_slot_count; i < target_n; ++i) {
        ReadaheadSlot slot = make_slot(cur_pinned, cur_slot_cap);
        if (!slot.buf) {
          grow_short = true;
          break;
        }
        extra.push_back(std::move(slot));
      }
    } catch (...) {
      grow_short = true;
    }
    if (grow_short) {
      if (cur_pinned) {
        ra_pin_failed_ = true;
        ra_last_pin_fail_ = capture_retry_state();
      } else {
        ra_pageable_failed_ = true;
        ra_last_pageable_fail_ = capture_retry_state();
      }
    } else {
      if (cur_pinned) {
        ra_pin_failed_ = false;
        ra_last_pin_fail_ = {};
      } else {
        ra_pageable_failed_ = false;
        ra_last_pageable_fail_ = {};
      }
    }
    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      for (auto& s : extra) ra_slots_.push_back(std::move(s));
      cur_slot_count = ra_slots_.size();
      ra_pin_bytes_.store(recompute_ra_pinned(), std::memory_order_release);
    }
    update_pinned_bytes();
  } else if (cur_slot_count > target_n) {
    std::vector<ReadaheadSlot> trimmed;
    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      if (ra_slots_.size() > target_n) {
        trimmed.reserve(ra_slots_.size() - target_n);
        for (std::size_t i = target_n; i < ra_slots_.size(); ++i) trimmed.push_back(std::move(ra_slots_[i]));
        ra_slots_.resize(target_n);
      }
      cur_slot_count = ra_slots_.size();
      ra_pin_bytes_.store(recompute_ra_pinned(), std::memory_order_release);
    }
    update_pinned_bytes();
    destroy_ra_slots(trimmed);
  }

  const int usable_slots = std::min(target_slots, static_cast<int>(cur_slot_count));
  if (usable_slots < 2) {
    clear_ra_slots_locked();
    return;
  }

  if (!ra_thread_.joinable()) {
    try {
      ra_pool_.start(std::min(4, std::max(1, threads_)));
      {
        std::lock_guard<std::mutex> lock(ra_mu_);
        ra_shutdown_ = false;
      }
      ra_thread_ = std::thread([this] { ra_loop(); });
    } catch (const std::exception&) {
      stop_ra_threads();
      clear_ra_slots_locked();
      return;
    }
  }

  bool active_pinned = false;
  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    ra_plan_ = std::move(plan);
    ra_num_slots_ = usable_slots;
    ra_head_ = 0;
    ra_tail_ = 0;
    ra_stop_req_ = false;
    ra_active_ = true;
    active_pinned = ra_slots_pinned_;
    for (ReadaheadSlot& s : ra_slots_) {
      s.piece_idx = -1;
      s.ready = false;
      s.failed = false;
    }
  }
  ra_pinned_.store(active_pinned, std::memory_order_release);
  ra_active_slots_.store(usable_slots, std::memory_order_release);
  if (!active_pinned && ready_.load(std::memory_order_acquire) && hb.allow_pin && !ra_pageable_logged_) {
    ra_pageable_logged_ = true;
    const std::string detail = note_tag_ + ": slots=" + std::to_string(usable_slots) +
                               " slot_mib=" + std::to_string(alloc_bytes >> 20);
    perf::state().note("readahead_pageable_fallback", detail.c_str());
  }
  ra_cv_prod_.notify_one();
}

void PinnedUploader::stop_readahead() noexcept {
  ra_active_slots_.store(0, std::memory_order_release);
  ra_pinned_.store(false, std::memory_order_release);
  std::unique_lock<std::mutex> lock(ra_mu_);
  ra_stop_req_ = true;
  ra_active_ = false;
  ra_cv_prod_.notify_all();
  ra_cv_cons_.notify_all();
  ra_cv_stop_.wait(lock, [this] { return !ra_in_flight_ && ra_readers_ == 0; });
  ra_head_ = 0;
  ra_tail_ = 0;
  ra_num_slots_ = 0;
  ra_plan_.clear();
  for (ReadaheadSlot& s : ra_slots_) {
    s.piece_idx = -1;
    s.ready = false;
    s.failed = false;
  }
  ra_stop_req_ = false;
}

void PinnedUploader::ra_loop() {
  constexpr std::size_t k_ra_chunk_bytes = std::size_t(128) << 20;
  for (;;) {
    int piece_idx = -1;
    int slot_idx = -1;
    std::byte* slot_base = nullptr;
    gpu::Event* wait_dma = nullptr;
    const ReadaheadPiece* piece = nullptr;
    {
      std::unique_lock<std::mutex> lock(ra_mu_);
      ra_cv_prod_.wait(lock, [this] {
        if (ra_shutdown_) return true;
        if (!ra_active_ || ra_stop_req_ || ra_num_slots_ < 2) return false;
        if (ra_tail_ >= static_cast<int>(ra_plan_.size())) return false;
        if ((ra_tail_ - ra_head_) >= ra_num_slots_) return false;
        const int cand_slot = ra_tail_ % ra_num_slots_;
        return ra_slots_[static_cast<std::size_t>(cand_slot)].piece_idx == -1;
      });
      if (ra_shutdown_) return;
      piece_idx = ra_tail_;
      slot_idx = piece_idx % ra_num_slots_;
      ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
      s.piece_idx = piece_idx;
      s.ready = false;
      s.failed = false;
      if (s.dma_in_flight && s.dma_done) {
        wait_dma = &s.dma_done;
        s.dma_in_flight = false;
      }
      slot_base = s.buf->data();
      piece = &ra_plan_[static_cast<std::size_t>(piece_idx)];
      ++ra_tail_;
      ra_in_flight_ = true;
    }

    bool failed = false;
    bool cancelled = false;
    try {
      if (wait_dma != nullptr) wait_dma->sync();
      for (const ReadaheadSpan& span : piece->spans) {
        if (ra_active_slots_.load(std::memory_order_acquire) == 0) {
          cancelled = true;
          break;
        }
        std::size_t off = 0;
        while (off < span.read_len) {
          if (ra_active_slots_.load(std::memory_order_acquire) == 0) {
            cancelled = true;
            break;
          }
          const std::size_t chunk = std::min(k_ra_chunk_bytes, span.read_len - off);
          std::byte* dst = slot_base + span.buf_off + off;
          if (span.kind == JobKind::read_direct) {
            ra_pool_.run({JobKind::read_direct, dst, nullptr, span.file, span.aligned_off + off, chunk, span.align});
          } else if (span.kind == JobKind::read_cached) {
            ra_pool_.run({JobKind::read_cached, dst, nullptr, span.file, span.aligned_off + off, chunk, 64});
          } else {
            ra_pool_.run({JobKind::copy_warm, dst, span.file->data() + span.aligned_off + off, nullptr, 0, chunk, 64});
          }
          off += chunk;
        }
        if (cancelled) break;
      }
    } catch (...) {
      failed = true;
    }

    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      if (!cancelled && slot_idx >= 0 && static_cast<std::size_t>(slot_idx) < ra_slots_.size()) {
        ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
        if (s.piece_idx == piece_idx) {
          if (piece_idx < ra_head_) {
            s.piece_idx = -1;
            s.ready = false;
            s.failed = false;
          } else {
            s.ready = !failed;
            s.failed = failed;
          }
        }
      }
      ra_in_flight_ = false;
    }
    ra_cv_cons_.notify_all();
    ra_cv_stop_.notify_all();
  }
}

bool PinnedUploader::ra_piece_covers(const ReadaheadPiece& piece, std::span<const DevCopy> copies,
                                            const std::vector<std::size_t>& order) const noexcept {
  std::size_t matched_bytes = 0;
  for (std::size_t idx : order) {
    const ByteSource& src = copies[idx].src;
    if (!src.file) continue;
    const std::size_t end = src.offset_bytes + src.bytes;
    bool covered = false;
    for (const ReadaheadSpan& span : piece.spans) {
      if (span.file == src.file && src.offset_bytes >= span.span_start && end <= span.span_end) {
        covered = true;
        break;
      }
    }
    if (!covered) return false;
    if (src.bytes > piece.total_file_bytes - matched_bytes) return false;
    matched_bytes += src.bytes;
  }
  return matched_bytes > 0u && matched_bytes == piece.total_file_bytes;
}

const std::byte* PinnedUploader::find_ra_ptr(const ReadaheadPin& pin, const os::MappedFile* file,
                                                    std::size_t file_off, std::size_t bytes) const noexcept {
  const std::size_t end = file_off + bytes;
  for (const ReadaheadSpan& span : pin.piece->spans) {
    if (span.file == file && file_off >= span.span_start && end <= span.span_end) {
      return pin.base + span.buf_off + (file_off - span.aligned_off);
    }
  }
  return nullptr;
}

PinnedUploader::ReadaheadPin PinnedUploader::acquire_ra(std::span<const DevCopy> copies,
                                                                   const std::vector<std::size_t>& order) {
  std::unique_lock<std::mutex> lock(ra_mu_);
  if (!ra_active_ || ra_stop_req_ || ra_num_slots_ < 2) return {};

  const int plan_size = static_cast<int>(ra_plan_.size());
  const int search_end = std::min(plan_size, ra_head_ + ra_num_slots_ + 2);
  int matched = -1;
  for (int k = ra_head_; k < search_end; ++k) {
    if (ra_piece_covers(ra_plan_[static_cast<std::size_t>(k)], copies, order)) {
      matched = k;
      break;
    }
  }
  if (matched < 0) return {};

  if (matched > ra_head_) {
    for (int skip = ra_head_; skip < matched; ++skip) {
      ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(skip % ra_num_slots_)];
      if (s.piece_idx == skip && (s.ready || s.failed)) {
        s.piece_idx = -1;
        s.ready = false;
        s.failed = false;
      }
    }
    ra_head_ = matched;
    if (ra_tail_ < matched) ra_tail_ = matched;
    ra_cv_prod_.notify_one();
  }

  const int slot_idx = matched % ra_num_slots_;
  ra_cv_cons_.wait(lock, [&] {
    if (!ra_active_ || ra_stop_req_) return true;
    const ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
    return s.piece_idx == matched && (s.ready || s.failed);
  });
  if (!ra_active_ || ra_stop_req_) return {};
  const ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
  if (s.piece_idx != matched || !s.ready || s.failed) {
    if (s.piece_idx == matched) {
      ra_slots_[static_cast<std::size_t>(slot_idx)].piece_idx = -1;
      ra_slots_[static_cast<std::size_t>(slot_idx)].ready = false;
      ra_slots_[static_cast<std::size_t>(slot_idx)].failed = false;
      if (ra_head_ == matched) ++ra_head_;
      ra_cv_prod_.notify_one();
    }
    return {};
  }

  ++ra_readers_;
  const bool pinned_hit = ra_slots_pinned_ && s.buf && s.buf->is_pinned() && static_cast<bool>(s.dma_done);
  ra_hits_.fetch_add(1u, std::memory_order_relaxed);
  if (pinned_hit) ra_pin_hits_.fetch_add(1u, std::memory_order_relaxed);
  return ReadaheadPin{s.buf->data(), &ra_plan_[static_cast<std::size_t>(matched)], slot_idx, matched, pinned_hit};
}

void PinnedUploader::record_ra_dma(const ReadaheadPin& pin, cudaStream_t stream) {
  if (!pin.is_pinned || pin.slot_index < 0) return;
  std::lock_guard<std::mutex> lock(ra_mu_);
  if (static_cast<std::size_t>(pin.slot_index) < ra_slots_.size()) {
    ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(pin.slot_index)];
    if (s.piece_idx == pin.piece_idx && s.dma_done) {
      s.dma_done.record(stream);
      s.dma_in_flight = true;
    }
  }
}

void PinnedUploader::release_ra(ReadaheadPin& pin) noexcept {
  if (pin.slot_index < 0) return;
  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    if (static_cast<std::size_t>(pin.slot_index) < ra_slots_.size()) {
      ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(pin.slot_index)];
      if (s.piece_idx == pin.piece_idx) {
        s.piece_idx = -1;
        s.ready = false;
        s.failed = false;
      }
    }
    if (ra_head_ == pin.piece_idx) ++ra_head_;
    --ra_readers_;
  }
  pin = {};
  ra_cv_prod_.notify_one();
  ra_cv_stop_.notify_all();
}

void PinnedUploader::stop_ra_threads() noexcept {
  stop_readahead();
  if (ra_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      ra_shutdown_ = true;
    }
    ra_cv_prod_.notify_all();
    ra_thread_.join();
  }
  ra_pool_.stop_all();
}

void PinnedUploader::clear_gpu_buffers() noexcept {
  drain_locked();
  for (std::size_t i = 0; i < buf_.size(); ++i) {
    done_[i].reset();
    buf_[i].reset();
  }
  slot_ = 0;
  active_slots_.store(0, std::memory_order_release);
  active_slot_bytes_.store(0, std::memory_order_release);
  stage_pin_bytes_.store(0u, std::memory_order_release);
  update_pinned_bytes();
  ready_.store(false, std::memory_order_release);
}

void PinnedUploader::release_gpu_locked() noexcept {
  clear_ra_slots_locked();
  clear_gpu_buffers();
  init_failed_ = false;
  unpinned_noted_ = false;
  ra_pageable_logged_ = false;
  ra_pin_failed_ = false;
  ra_pageable_failed_ = false;
  last_fail_ = {};
  ra_last_pin_fail_ = {};
  ra_last_pageable_fail_ = {};
}

void PinnedUploader::release_gpu() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  release_gpu_locked();
}

void PinnedUploader::release_staging_locked() noexcept {
  release_gpu_locked();
  host_bounce_.reset();
  host_bounce_payload_bytes_ = 0;
}

void PinnedUploader::release_staging() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  release_staging_locked();
}

void PinnedUploader::release() noexcept {
  stop_ra_threads();
  std::lock_guard<std::mutex> op_lock(op_mu_);
  io_pool_.stop_all();
  release_staging_locked();
}

}

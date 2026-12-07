#include "core/heap.h"

#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"

namespace h3 {
namespace {

template <class T>
void reserve_one(std::vector<T>& table) {
  if (table.size() == table.capacity()) table.reserve(std::max<std::size_t>(1, 2 * table.size()));
}

constexpr std::size_t k_bounce_min_bytes = std::size_t(4) << 20;

struct Driver {
  CUresult(CUDAAPI* get_error_name)(CUresult, const char**) = nullptr;
  CUresult(CUDAAPI* mem_create)(CUmemGenericAllocationHandle*, std::size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
  CUresult(CUDAAPI* mem_map)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
  CUresult(CUDAAPI* mem_release)(CUmemGenericAllocationHandle) = nullptr;
  CUresult(CUDAAPI* mem_set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_unmap)(CUdeviceptr, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_address_free)(CUdeviceptr, std::size_t) = nullptr;
  CUresult(CUDAAPI* mem_get_granularity)(std::size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
  CUresult(CUDAAPI* mem_address_reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr, unsigned long long) = nullptr;
};

const Driver& driver() {
  static const Driver api = [] {
    const char* lib_name = os::cuda_driver_library_name();
    void* lib = os::load_library(lib_name);
    if (!lib) throw std::runtime_error(std::string("Heap: cannot load ") + lib_name);
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(os::load_symbol(lib, sym));
      if (!fn) throw std::runtime_error(std::string("Heap: missing CUDA driver symbol ") + sym);
    };
    Driver d;
    load(d.get_error_name, "cuGetErrorName");
    load(d.mem_create, "cuMemCreate");
    load(d.mem_map, "cuMemMap");
    load(d.mem_release, "cuMemRelease");
    load(d.mem_set_access, "cuMemSetAccess");
    load(d.mem_unmap, "cuMemUnmap");
    load(d.mem_address_free, "cuMemAddressFree");
    load(d.mem_get_granularity, "cuMemGetAllocationGranularity");
    load(d.mem_address_reserve, "cuMemAddressReserve");
    return d;
  }();
  return api;
}

void check_driver(CUresult result, const char* what, int device = -1) {
  if (result == CUDA_SUCCESS) return;
  if (result == CUDA_ERROR_OUT_OF_MEMORY) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
    throw std::runtime_error(oom_message(dev, std::string("Heap: ") + what));
  }
  const char* name = "unknown error";
  driver().get_error_name(result, &name);
  throw std::runtime_error(std::string("Heap: ") + what + " failed: " + name);
}

CUmemAllocationProp device_prop(int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

CUmemGenericAllocationHandle map_pages(std::uintptr_t address, std::size_t size, int device) {
  const Driver& cu = driver();
  const CUmemAllocationProp prop = device_prop(device);
  CUmemGenericAllocationHandle handle = 0;
  check_driver(cu.mem_create(&handle, size, &prop, 0), "physical allocation", device);
  CUresult result = cu.mem_map(CUdeviceptr(address), size, 0, handle, 0);
  if (result != CUDA_SUCCESS) { cu.mem_release(handle); check_driver(result, "map"); }
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  result = cu.mem_set_access(CUdeviceptr(address), size, &access, 1);
  if (result != CUDA_SUCCESS) {
    cu.mem_unmap(CUdeviceptr(address), size);
    cu.mem_release(handle);
    check_driver(result, "access");
  }
  return handle;
}

}

Heap::~Heap() noexcept { release(); }

Heap::Heap(Heap&& other) noexcept
    : borrowed_(std::move(other.borrowed_)),
      uploader_(std::move(other.uploader_)),
      base_(std::exchange(other.base_, 0)),
      reserved_(std::exchange(other.reserved_, 0)),
      mapped_(std::exchange(other.mapped_, 0)),
      virtual_mapped_(std::exchange(other.virtual_mapped_, 0)),
      used_(std::exchange(other.used_, 0)),
      granularity_(std::exchange(other.granularity_, 0)),
      tail_start_(std::exchange(other.tail_start_, k_no_tail)),
      host_valid_from_(std::exchange(other.host_valid_from_, k_no_tail)),
      host_reserved_(std::exchange(other.host_reserved_, 0)),
      host_pin_from_(std::exchange(other.host_pin_from_, k_no_tail)),
      host_pin_end_(std::exchange(other.host_pin_end_, 0)),
      host_pin_failed_span_(std::exchange(other.host_pin_failed_span_, k_no_tail)),
      device_(std::exchange(other.device_, -1)),
      handles_(std::move(other.handles_)),
      sizes_(std::move(other.sizes_)),
      host_(std::move(other.host_)),
      is_parked_(std::exchange(other.is_parked_, false)),
      host_defer_pin_(std::exchange(other.host_defer_pin_, false)) {}

Heap& Heap::operator=(Heap&& other) noexcept {
  if (this != &other) {
    release();
    borrowed_ = std::move(other.borrowed_);
    uploader_ = std::move(other.uploader_);
    base_ = std::exchange(other.base_, 0);
    reserved_ = std::exchange(other.reserved_, 0);
    mapped_ = std::exchange(other.mapped_, 0);
    virtual_mapped_ = std::exchange(other.virtual_mapped_, 0);
    used_ = std::exchange(other.used_, 0);
    granularity_ = std::exchange(other.granularity_, 0);
    tail_start_ = std::exchange(other.tail_start_, k_no_tail);
    host_valid_from_ = std::exchange(other.host_valid_from_, k_no_tail);
    host_reserved_ = std::exchange(other.host_reserved_, 0);
    host_pin_from_ = std::exchange(other.host_pin_from_, k_no_tail);
    host_pin_end_ = std::exchange(other.host_pin_end_, 0);
    host_pin_failed_span_ = std::exchange(other.host_pin_failed_span_, k_no_tail);
    device_ = std::exchange(other.device_, -1);
    handles_ = std::move(other.handles_);
    sizes_ = std::move(other.sizes_);
    host_ = std::move(other.host_);
    is_parked_ = std::exchange(other.is_parked_, false);
    host_defer_pin_ = std::exchange(other.host_defer_pin_, false);
  }
  return *this;
}

void Heap::clear_allocations() noexcept {
  sizes_.clear();
  mapped_ = virtual_mapped_ = used_ = 0;
  tail_start_ = k_no_tail;
  host_valid_from_ = k_no_tail;
  uploader_.reset();
  borrowed_.clear();
  host_.reset();
  host_reserved_ = 0;
  unpin_shadow();
  is_parked_ = false;
  host_defer_pin_ = false;
}

void Heap::release() noexcept {
  if (!handles_.empty()) {
    int prev_device = -1;
    const bool switched = (device_ >= 0 && cudaGetDevice(&prev_device) == cudaSuccess && prev_device != device_);
    if (switched) (void)cudaSetDevice(device_);
    unmap_from(0, true);
    if (switched) (void)cudaSetDevice(prev_device);
    (void)cudaGetLastError();
  }
  clear_allocations();
  if (base_ != 0) {
    (void)driver().mem_address_free(CUdeviceptr(base_), reserved_);
    base_ = 0;
    reserved_ = 0;
    granularity_ = 0;
  }
  device_ = -1;
}

void Heap::unmap_from(std::size_t keep_chunks, bool is_nothrow) {
  if (keep_chunks >= handles_.size()) return;
  const Driver& cu = driver();
  const cudaError_t sync_err = cudaDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before cuMemUnmap
  if (!is_nothrow) CUDA_CHECK(sync_err);

  std::size_t offset = 0;
  for (std::size_t i = 0; i < keep_chunks; ++i) offset += sizes_[i];
  std::size_t cursor = offset;
  for (std::size_t i = keep_chunks; i < handles_.size(); ++i) {
    (void)cu.mem_unmap(CUdeviceptr(base_ + cursor), sizes_[i]);
    (void)cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
    cursor += sizes_[i];
  }
  handles_.resize(keep_chunks);
  if (tail_start_ == k_no_tail) {
    sizes_.resize(keep_chunks);
    virtual_mapped_ = offset;
  }
  mapped_ = offset;
}

void Heap::unmap_range(std::size_t from_chunk, std::size_t from_offset) noexcept {
  if (from_chunk >= handles_.size()) return;
  const Driver& cu = driver();
  std::size_t at = from_offset;
  for (std::size_t i = from_chunk; i < handles_.size(); ++i) {
    cu.mem_unmap(CUdeviceptr(base_ + at), sizes_[i]);
    cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
    at += sizes_[i];
  }
  handles_.resize(from_chunk);
}

void Heap::reserve(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("Heap::reserve: bytes must be nonzero");
  if (base_ != 0) {
    if (used_ == 0 && handles_.empty()) {
      int cur = -1;
      if (cudaGetDevice(&cur) != cudaSuccess) (void)cudaGetLastError();
      else if (cur != device_) release();
    }
    if (base_ != 0) {
      if (bytes <= reserved_) return;
      throw std::logic_error("Heap::reserve: already reserved with smaller VA range");
    }
  }
  const Driver& cu = driver();
  int dev = -1;
  CUDA_CHECK(cudaGetDevice(&dev));
  const CUmemAllocationProp prop = device_prop(dev);
  std::size_t gran = 0;
  check_driver(cu.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity", dev);
  const std::size_t res = round_up(bytes, gran);
  CUdeviceptr address = 0;
  check_driver(cu.mem_address_reserve(&address, res, gran, 0, 0), "address reserve", dev);
  device_ = dev;
  granularity_ = gran;
  reserved_ = res;
  base_ = std::uintptr_t(address);
}

void Heap::ensure_reserved() {
  if (base_ != 0) {
    if (used_ == 0 && handles_.empty()) {
      int cur = -1;
      if (cudaGetDevice(&cur) != cudaSuccess) (void)cudaGetLastError();
      else if (cur != device_) release();
    }
    if (base_ != 0) return;
  }
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  reserve(total + os::host_mem_info().total_bytes);
}

void Heap::grow(std::size_t target_bytes, std::size_t chunk_bytes) {
  if (target_bytes == 0) return;
  if (is_parked_ || handles_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap::grow while parked or partially unmapped");
  ensure_reserved();
  const std::size_t aligned_target = round_up(target_bytes, granularity_);
  if (aligned_target > reserved_) throw std::bad_alloc();
  if (aligned_target <= mapped_) return;
  const std::size_t step =
      chunk_bytes > 0 ? round_up(chunk_bytes, granularity_) : (aligned_target - mapped_);
  const std::size_t prev_chunks = handles_.size();
  const std::size_t extra_chunks = div_up(aligned_target - mapped_, step);
  handles_.reserve(prev_chunks + extra_chunks);
  sizes_.reserve(prev_chunks + extra_chunks);
  try {
    while (mapped_ < aligned_target) {
      const std::size_t delta = std::min(step, aligned_target - mapped_);
      const CUmemGenericAllocationHandle h = map_pages(base_ + mapped_, delta, device_);
      handles_.push_back(static_cast<unsigned long long>(h));
      sizes_.push_back(delta);
      mapped_ += delta;
      virtual_mapped_ = mapped_;
    }
  } catch (...) {
    unmap_from(prev_chunks, true);
    throw;
  }
}

void Heap::shrink(std::size_t target_bytes) {
  if (handles_.empty()) return;
  if (is_parked_ || handles_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap::shrink while parked or partially unmapped");
  const std::size_t keep_bytes = std::max(target_bytes, used_);
  std::size_t keep_chunks = 0;
  std::size_t covered = 0;
  while (keep_chunks < sizes_.size() && covered < keep_bytes) {
    covered += sizes_[keep_chunks++];
  }
  unmap_from(keep_chunks, false);
}

void Heap::trim() { shrink(used_); }

void Heap::apply_pin_tail(std::size_t from_bytes, std::size_t end) {
  if (!borrowed_.empty() && borrowed_.back().offset + borrowed_.back().bytes > from_bytes) {
    unpin_shadow();
    return;
  }
  const bool ok = host_->pin(from_bytes, end - from_bytes, 0, "heap_host_pageable");
  host_pin_from_ = from_bytes;
  host_pin_end_ = end;
  host_pin_failed_span_ = ok ? k_no_tail : std::min(host_pin_failed_span_, end - from_bytes);
}

void Heap::unpin_host() noexcept {
  if (uploader_) uploader_->release_staging();
  unpin_shadow();
}

void Heap::unpin_shadow() noexcept {
  if (host_) host_->unpin();
  host_pin_from_ = k_no_tail;
  host_pin_end_ = 0;
  host_pin_failed_span_ = k_no_tail;
}

void Heap::ensure_host(std::size_t bytes, std::size_t pin_from_bytes,
                       std::size_t commit_from, std::size_t commit_bytes) {
  std::unique_ptr<Pinned> replacement;
  if (!host_ || bytes > host_->size()) {
    replacement = Pinned::reserved(bytes);
    if (host_) {
      const std::size_t from = std::min(host_valid_from_, used_);
      for (const Copy& copy : sources(from, used_ - from)) {
        if (copy.file) continue;
        replacement->commit(from + copy.offset, copy.bytes);
        std::memcpy(replacement->data() + from + copy.offset, copy.host, copy.bytes);
      }
    }
  }
  (replacement ? replacement : host_)->commit(commit_from, commit_bytes);
  const bool replacing = bool(replacement);
  if (replacing) {
    unpin_shadow();
    host_.swap(replacement);
  }

  const std::size_t reserved = std::max(host_reserved_, bytes);
  const std::size_t end = std::max(used_, reserved);
  if (pin_from_bytes != k_no_tail) {
    if (pin_from_bytes >= end) {
      unpin_shadow();
    } else if (host_pin_from_ != pin_from_bytes ||
               (host_pin_end_ < end && (host_->is_pinned() || end - pin_from_bytes < host_pin_failed_span_))) {
      try {
        apply_pin_tail(pin_from_bytes, end);
      } catch (...) {
        unpin_shadow();
        if (replacing) host_.swap(replacement);
        throw;
      }
    }
  }
  host_reserved_ = reserved;
}

void Heap::reserve_host(std::size_t bytes, std::size_t pin_from_bytes) {
  host_defer_pin_ = (pin_from_bytes == k_no_tail);
  if (bytes > 0) ensure_host(bytes, pin_from_bytes);
}

void Heap::pin_host_tail(std::size_t from_bytes) {
  host_defer_pin_ = false;
  if (!host_) {
    unpin_shadow();
    return;
  }
  const std::size_t end = used_ > 0 ? used_ : host_reserved_;
  if (from_bytes >= end) {
    unpin_shadow();
    return;
  }
  if (host_->is_pinned() && host_pin_from_ == from_bytes && host_pin_end_ >= end &&
      host_pin_end_ - end <= granularity_) {
    return;
  }
  host_pin_failed_span_ = k_no_tail;
  apply_pin_tail(from_bytes, end);
}

void* Heap::bump_alloc(std::size_t bytes, std::size_t align, bool commit, const char* op) {
  if (bytes == 0) throw std::invalid_argument(std::string("Heap::") + op + ": allocation must be nonzero");
  if (!is_pow2(align)) throw std::invalid_argument(std::string("Heap::") + op + ": alignment must be a power of two");
  if (is_parked_ || handles_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error(std::string("Heap::") + op + " while parked or partially unmapped");
  ensure_reserved();

  const std::size_t offset = round_up(base_ + used_, align) - base_;
  if (bytes > reserved_ || offset > reserved_ - bytes) throw std::bad_alloc();
  const std::size_t end = offset + bytes;
  if (commit) grow(end);
  used_ = end;
  host_valid_from_ = k_no_tail;
  return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc(std::size_t bytes, std::size_t align) { return bump_alloc(bytes, align, true, "alloc"); }

void* Heap::reserve_slice(std::size_t bytes, std::size_t align) {
  return bump_alloc(bytes, align, false, "reserve_slice");
}

void* Heap::alloc_unmapped(std::size_t bytes, std::size_t align, std::shared_ptr<const os::MappedFile> file,
                           std::size_t file_offset) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (!is_pow2(align)) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (file && (file_offset > file->size() || bytes > file->size() - file_offset))
    throw std::out_of_range("Heap: borrowed span exceeds its file mapping");
  if (is_parked_) throw std::logic_error("Heap: alloc_unmapped while parked");
  ensure_reserved();
  const bool starting_tail = (tail_start_ == k_no_tail);
  if (starting_tail && handles_.size() < sizes_.size())
    throw std::logic_error("Heap: alloc_unmapped on partially unmapped heap");
  const std::size_t cur_used = starting_tail ? mapped_ : used_;
  const std::size_t pad = (align - ((base_ + cur_used) & (align - 1))) & (align - 1);
  if (pad > reserved_ - cur_used || bytes > reserved_ - cur_used - pad) throw std::bad_alloc();
  const std::size_t offset = cur_used + pad, end = offset + bytes;

  std::unique_ptr<PinnedUploader> first_uploader;
  if (end > virtual_mapped_) reserve_one(sizes_);
  if (file) {
    reserve_one(borrowed_);
    if (!uploader_) first_uploader = std::make_unique<PinnedUploader>("heap_borrowed");
  }
  const std::size_t pin_from = (file || host_defer_pin_) ? k_no_tail : (starting_tail ? mapped_ : tail_start_);
  ensure_host(end, pin_from, cur_used, file ? pad : end - cur_used);

  if (file) {
    if (first_uploader) uploader_ = std::move(first_uploader);
    unpin_shadow();
    host_->decommit(offset, bytes);
    borrowed_.push_back({offset, bytes, std::move(file), file_offset});
  }
  if (starting_tail) {
    tail_start_ = mapped_;
    host_valid_from_ = std::min(host_valid_from_, tail_start_);
  }
  if (end > virtual_mapped_) {
    const std::size_t size = round_up(end - virtual_mapped_, granularity_);
    sizes_.push_back(size);
    virtual_mapped_ += size;
  }
  used_ = end;
  return reinterpret_cast<void*>(base_ + offset);
}

void Heap::align_granularity() {
  if (is_parked_) throw std::logic_error("Heap: align_granularity while parked");
  if (handles_.size() < sizes_.size() && tail_start_ == k_no_tail)
    throw std::logic_error("Heap: align_granularity while partially unmapped");
  if (used_ == 0) return;

  if (tail_start_ != k_no_tail && virtual_mapped_ > used_) {
    ensure_host(virtual_mapped_, k_no_tail);
    host_->commit(used_, virtual_mapped_ - used_);
  }
  used_ = virtual_mapped_;
  if (tail_start_ == k_no_tail) host_valid_from_ = k_no_tail;
}

void Heap::reset() {
  int cur_device = -1;
  const bool has_cur = (cudaGetDevice(&cur_device) == cudaSuccess);
  if (!has_cur) (void)cudaGetLastError();
  if (base_ != 0 && has_cur && cur_device != device_) {
    release();
    return;
  }
  if (!handles_.empty()) {
    CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: cold VMM teardown before cuMemUnmap
    unmap_range(0, 0);
  }
  clear_allocations();
}

std::size_t Heap::borrowed_bytes() const noexcept {
  std::size_t bytes = 0;
  for (const Borrowed& span : borrowed_) bytes += span.bytes;
  return bytes;
}

std::vector<Copy> Heap::sources(std::size_t offset, std::size_t bytes) const {
  std::vector<Copy> copies;
  const std::size_t end = offset + bytes;
  std::size_t cursor = offset;
  for (const Borrowed& span : borrowed_) {
    if (span.offset >= end) break;
    const std::size_t from = std::max(cursor, span.offset);
    const std::size_t to = std::min(end, span.offset + span.bytes);
    if (from >= to) continue;
    if (cursor < from) copies.push_back({host_->data() + cursor, cursor - offset, from - cursor});
    copies.push_back({span.file->data() + span.file_offset + (from - span.offset), from - offset, to - from,
                      span.file.get()});
    cursor = to;
  }
  if (cursor < end) copies.push_back({host_->data() + cursor, cursor - offset, end - cursor});
  return copies;
}

std::vector<Copy> Heap::host_copies(std::size_t offset, std::size_t bytes) const {
  if (!host_ || offset > used_ || bytes > used_ - offset || offset < host_valid_from_)
    throw std::logic_error("Heap: host_copies requires a valid host range");
  return sources(offset, bytes);
}

std::byte* Heap::host_mut_at(std::size_t offset) {
  if (!host_ || offset > host_->size() || offset < tail_start_)
    throw std::logic_error("Heap: host_mut_at requires an offset inside the unmapped host tail");
  for (const Borrowed& span : borrowed_) {
    if (span.offset > offset) break;
    if (offset - span.offset < span.bytes) throw std::logic_error("Heap: borrowed bytes are read-only");
  }
  return host_->data() + offset;
}

void Heap::set_resident(std::size_t keep_bytes, cudaStream_t stream, HostPin pin) {
  if (used_ == 0) {
    is_parked_ = false;
    return;
  }
  const std::size_t target = std::min(used_, keep_bytes);
  std::size_t keep_chunks = 0, target_mapped = 0;
  while (keep_chunks < sizes_.size() && target_mapped < target) target_mapped += sizes_[keep_chunks++];
  const std::size_t cur = handles_.size();
  if (cur == keep_chunks) {
    if (pin == HostPin::unpinned && host_ && host_->is_pinned()) {
      gpu::sync_setup(stream);
      unpin_shadow();
    }
  } else if (keep_chunks < cur) {
    const std::size_t snap_end = std::min({mapped_, used_, host_valid_from_});
    if (target_mapped < snap_end) {
      if (cur < sizes_.size() && host_valid_from_ > mapped_)
        throw std::logic_error("Heap: cannot snapshot partially unmapped heap");
      if (host_ != nullptr && host_->is_pinned()) gpu::sync_setup(stream);
      ensure_host(used_, k_no_tail);
      const std::size_t snap_bytes = snap_end - target_mapped;
      const std::vector<Copy> copies = sources(target_mapped, snap_bytes);
      bool need_bounce = false;
      if (!host_->is_pinned()) {
        for (const Copy& copy : copies) {
          if (!copy.file && copy.bytes >= k_bounce_min_bytes) {
            need_bounce = true;
            break;
          }
        }
      }
      PinnedUploader* d2h_up = uploader_.get();
      std::unique_ptr<PinnedUploader> temp_up;
      if (need_bounce && !d2h_up) {
        temp_up = std::make_unique<PinnedUploader>("heap_evict", PinnedUploader::k_default_slot_bytes);
        d2h_up = temp_up.get();
      }
      for (const Copy& copy : copies) {
        if (copy.file) continue;
        const std::size_t abs_off = target_mapped + copy.offset;
        host_->commit(abs_off, copy.bytes);
        if (d2h_up && !host_->is_pinned() && copy.bytes >= k_bounce_min_bytes) {
          d2h_up->download(host_->data() + abs_off, reinterpret_cast<const void*>(base_ + abs_off), copy.bytes, stream);
        } else {
          CUDA_CHECK(cudaMemcpyAsync(host_->data() + abs_off, reinterpret_cast<const void*>(base_ + abs_off),
                                     copy.bytes, cudaMemcpyDeviceToHost, stream));
        }
      }
    }

    gpu::sync_setup(stream);
    host_valid_from_ = std::min(host_valid_from_, target_mapped);
    unmap_range(keep_chunks, target_mapped);
    mapped_ = target_mapped;
    if (pin == HostPin::tail) pin_host_tail(mapped_);
    else unpin_shadow();
  } else {
    const std::size_t old_mapped = mapped_;
    if (!host_ || old_mapped < host_valid_from_)
      throw std::logic_error("Heap: cannot restore without a valid host snapshot");
    const std::size_t copy_end = std::min(target_mapped, used_);
    const std::size_t copy_bytes = copy_end - old_mapped;
    const bool need_unpin =
        host_->is_pinned() && (target_mapped >= used_ || pin == HostPin::unpinned || host_pin_from_ < target_mapped);
    std::size_t at = old_mapped;
    try {
      handles_.reserve(keep_chunks);
      for (std::size_t i = cur; i < keep_chunks; ++i) {
        handles_.push_back(map_pages(base_ + at, sizes_[i], device_));
        at += sizes_[i];
      }
      if (copy_bytes > 0) {
        if (uploader_) {
          for (const Copy& copy : sources(old_mapped, copy_bytes))
            uploader_->upload_streamed(reinterpret_cast<void*>(base_ + old_mapped + copy.offset), copy, stream);
        } else if (!host_->is_pinned() && copy_bytes >= k_bounce_min_bytes) {
          PinnedUploader uploader("heap_restore", PinnedUploader::k_default_slot_bytes);
          uploader.upload(reinterpret_cast<void*>(base_ + old_mapped), host_->data() + old_mapped, copy_bytes, stream);
          uploader.drain();
        } else {
          CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + old_mapped), host_->data() + old_mapped, copy_bytes,
                                     cudaMemcpyHostToDevice, stream));
        }
      }
      if (need_unpin || copy_bytes > 0) gpu::sync_setup(stream);
    } catch (...) {
      gpu::drain_stream(stream);
      unmap_range(cur, old_mapped);
      if (uploader_) uploader_->release_staging();
      throw;
    }
    mapped_ = at;
    if (need_unpin) unpin_shadow();
    if (copy_bytes > 0) {
      host_->decommit(0, mapped_ >= used_ ? host_->size() : copy_end);
      host_valid_from_ = (mapped_ < used_) ? mapped_ : k_no_tail;
      tail_start_ = (mapped_ < used_) ? mapped_ : k_no_tail;
    }
    if (mapped_ >= used_ || pin == HostPin::unpinned) {
      unpin_shadow();
    } else {
      pin_host_tail(mapped_);
    }
  }
  is_parked_ = (mapped_ == 0 && used_ > 0);
  if (uploader_ && (is_parked_ || mapped_ >= used_ || pin == HostPin::unpinned)) uploader_->release_staging();
}

void Heap::park(cudaStream_t stream, HostPin pin) { set_resident(0, stream, pin); }

void Heap::restore(cudaStream_t stream) { set_resident(used_, stream); }

}

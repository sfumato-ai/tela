// Engine-lifetime device memory: reserve, map, park, restore.
#include "core/heap.h"

#include <cuda.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

#include "core/check.h"
#include "core/math.h"

namespace h3 {
namespace {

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

// Lazy-load the CUDA driver library at runtime so binaries run without libcuda.so.1 / nvcuda.dll on CPU-only machines.
const Driver& driver() {
  static const Driver api = [] {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    if (!lib) throw std::runtime_error("Heap: cannot load nvcuda.dll");
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(lib, sym));
      if (!fn) throw std::runtime_error(std::string("Heap: missing CUDA driver symbol ") + sym);
    };
#else
    void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) throw std::runtime_error("Heap: cannot load libcuda.so.1");
    auto load = [&](auto& fn, const char* sym) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(lib, sym));
      if (!fn) throw std::runtime_error(std::string("Heap: missing CUDA driver symbol ") + sym);
    };
#endif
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

void check_driver(CUresult result, const char* what) {
  if (result == CUDA_SUCCESS) return;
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

// Maps `size` physical device pages read-write at `address`, rolling back on failure.
CUmemGenericAllocationHandle map_pages(std::uintptr_t address, std::size_t size, int device) {
  const Driver& cu = driver();
  const CUmemAllocationProp prop = device_prop(device);
  CUmemGenericAllocationHandle handle = 0;
  check_driver(cu.mem_create(&handle, size, &prop, 0), "physical allocation");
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

void unmap_pages(std::uintptr_t base, std::vector<unsigned long long>& handles, const std::vector<std::size_t>& sizes) {
  if (handles.empty()) return;
  const Driver& cu = driver();
  cudaDeviceSynchronize();
  std::size_t at = 0;
  for (std::size_t i = 0; i < handles.size(); ++i) {
    cu.mem_unmap(CUdeviceptr(base + at), sizes[i]);
    cu.mem_release(CUmemGenericAllocationHandle(handles[i]));
    at += sizes[i];
  }
  handles.clear();
}

}  // namespace

Heap::~Heap() {
  reset();
  if (base_ != 0) driver().mem_address_free(CUdeviceptr(base_), reserved_);
}

void Heap::ensure_reserved() {
  if (base_ != 0) return;
  const Driver& cu = driver();
  CUDA_CHECK(cudaGetDevice(&device_));
  const CUmemAllocationProp prop = device_prop(device_);
  check_driver(cu.mem_get_granularity(&granularity_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  // Virtual address space only (zero physical VRAM until mapped): reserve at least 48 GiB so 8/12/16 GB GPUs
  // can assign contiguous VAs to host-backed weight tails (up to 39 GiB BF16) for Ring pointer rebasing.
  constexpr std::size_t min_va = std::size_t(48) << 30;
  reserved_ = round_up(std::max(total, min_va), granularity_);
  CUdeviceptr address = 0;
  check_driver(cu.mem_address_reserve(&address, reserved_, granularity_, 0, 0), "address reserve");
  base_ = std::uintptr_t(address);
}

// Back host_ with 2 MiB-aligned hugepage Pinned memory rather than cudaMallocHost: avoids 4 KiB page-table
// fragmentation and eliminates PCIe IOTLB thrashing.
void Heap::ensure_host(std::size_t bytes) {
  if (host_ && bytes <= host_->size()) return;
  auto next = std::make_unique<Pinned>(bytes);
  if (host_) {
    if (host_valid_ && used_ > 0) {
      std::memcpy(next->data(), host_->data(), used_);
    } else if (tail_start_ < used_) {
      std::memcpy(next->data() + tail_start_, host_->data() + tail_start_, used_ - tail_start_);
    }
  }
  host_ = std::move(next);
}

void Heap::reserve_host(std::size_t bytes) {
  if (bytes > 0) ensure_host(bytes);
}

void* Heap::alloc(std::size_t bytes, std::size_t align) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (is_parked_ || handles_.size() < sizes_.size() || tail_start_ != k_no_tail)
    throw std::logic_error("Heap: alloc while parked or partially unmapped");
  ensure_reserved();
  // Align the address itself, not just the offset, so an alignment above the granularity still holds.
  const std::size_t offset = round_up(base_ + used_, align) - base_, end = offset + bytes;
  if (end > reserved_) throw std::bad_alloc();
  if (end > mapped_) {
    const std::size_t size = round_up(end - mapped_, granularity_);
    handles_.push_back(map_pages(base_ + mapped_, size, device_));
    sizes_.push_back(size);
    mapped_ += size;
    virtual_mapped_ += size;
  }
  used_ = end;
  host_valid_ = false;
  return reinterpret_cast<void*>(base_ + offset);
}

// Advances VA offsets and VMM chunk records without mapping physical GPU pages, backing [tail_start_, used_)
// directly in hugepage pinned host memory so low-VRAM loads never touch GPU memory for streamed blocks.
void* Heap::alloc_unmapped(std::size_t bytes, std::size_t align) {
  if (bytes == 0) throw std::invalid_argument("Heap: allocation must be nonzero");
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("Heap: alignment must be a power of two");
  if (is_parked_) throw std::logic_error("Heap: alloc_unmapped while parked");
  ensure_reserved();
  const bool starting_tail = (tail_start_ == k_no_tail);
  if (starting_tail && handles_.size() < sizes_.size())
    throw std::logic_error("Heap: alloc_unmapped on partially unmapped heap");
  const std::size_t cur_used = starting_tail ? mapped_ : used_;
  const std::size_t offset = round_up(base_ + cur_used, align) - base_, end = offset + bytes;
  if (end > reserved_) throw std::bad_alloc();
  ensure_host(end);
  if (starting_tail) tail_start_ = mapped_;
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
  // Every alloc/alloc_unmapped records chunks in multiples of granularity_, so setting used_ = virtual_mapped_
  // guarantees the next block starts a fresh VMM chunk at an exact index boundary in handles_/sizes_.
  used_ = virtual_mapped_;
  if (tail_start_ == k_no_tail) host_valid_ = false;
}

void Heap::reset() {
  unmap_pages(base_, handles_, sizes_);
  handles_.clear(), sizes_.clear();
  mapped_ = virtual_mapped_ = used_ = 0;
  tail_start_ = k_no_tail;
  is_parked_ = false;
  host_valid_ = false;
}

const std::byte* Heap::host_at(std::size_t offset) const {
  if (!host_ || offset > used_ || (!host_valid_ && offset < tail_start_))
    throw std::logic_error("Heap: host_at requires a valid host snapshot");
  return host_->data() + offset;
}

std::byte* Heap::host_mut_at(std::size_t offset) {
  if (!host_ || offset > host_->size() || offset < tail_start_)
    throw std::logic_error("Heap: host_mut_at requires an offset inside the unmapped host tail");
  return host_->data() + offset;
}

// Maps or unmaps whole tail VMM chunks so [0, keep_bytes) stays resident; snapshots [0, mapped_) once on first shrink.
void Heap::set_resident(std::size_t keep_bytes, cudaStream_t stream) {
  if (used_ == 0) {
    is_parked_ = false;
    return;
  }
  const std::size_t target = std::min(used_, keep_bytes);
  std::size_t keep_chunks = 0, target_mapped = 0;
  while (keep_chunks < sizes_.size() && target_mapped < target) target_mapped += sizes_[keep_chunks++];
  const std::size_t cur = handles_.size();
  if (cur == keep_chunks) {
    is_parked_ = (mapped_ == 0 && used_ > 0);
    return;
  }
  const Driver& cu = driver();
  if (keep_chunks < cur) {
    if (!host_valid_) {
      if (cur < sizes_.size() && tail_start_ > mapped_)
        throw std::logic_error("Heap: cannot snapshot partially unmapped heap");
      ensure_host(used_);
      const std::size_t snap_bytes = std::min(mapped_, used_);
      if (snap_bytes > 0)
        CUDA_CHECK(cudaMemcpyAsync(host_->data(), reinterpret_cast<void*>(base_), snap_bytes, cudaMemcpyDeviceToHost, stream));
      host_valid_ = true;
    }
    // Wait for `stream` (both pending kernels reading `base_` and the optional D2H snapshot) without stalling other streams.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::size_t at = target_mapped;
    for (std::size_t i = keep_chunks; i < cur; ++i) {
      cu.mem_unmap(CUdeviceptr(base_ + at), sizes_[i]);
      cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
      at += sizes_[i];
    }
    handles_.resize(keep_chunks);
    mapped_ = target_mapped;
  } else {
    const std::size_t old_mapped = mapped_;
    if (!host_ || (!host_valid_ && old_mapped < tail_start_))
      throw std::logic_error("Heap: cannot restore without a valid host snapshot");
    std::size_t at = old_mapped;
    try {
      for (std::size_t i = cur; i < keep_chunks; ++i) {
        handles_.push_back(map_pages(base_ + at, sizes_[i], device_));
        at += sizes_[i];
      }
    } catch (...) {
      std::size_t undo = old_mapped;
      for (std::size_t i = cur; i < handles_.size(); ++i) {
        cu.mem_unmap(CUdeviceptr(base_ + undo), sizes_[i]);
        cu.mem_release(CUmemGenericAllocationHandle(handles_[i]));
        undo += sizes_[i];
      }
      handles_.resize(cur);
      throw;
    }
    mapped_ = at;
    const std::size_t copy_end = std::min(mapped_, used_);
    if (copy_end > old_mapped) {
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + old_mapped),
                                 host_->data() + old_mapped, copy_end - old_mapped,
                                 cudaMemcpyHostToDevice, stream));
    }
  }
  is_parked_ = (mapped_ == 0 && used_ > 0);
}

void Heap::park(cudaStream_t stream) { set_resident(0, stream); }

void Heap::restore(cudaStream_t stream) { set_resident(used_, stream); }

}  // namespace h3

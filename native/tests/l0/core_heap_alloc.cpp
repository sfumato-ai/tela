#include "check.h"
#include "core/heap.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>

// Only this small test executable replaces new. Inject on the caller thread,
// leaving CUDA and uploader workers alone and never consuming system memory.
namespace {
thread_local int fail_after = -1;
}

void* operator new(std::size_t bytes) {
  if (fail_after >= 0 && fail_after-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  return check::run("core_heap_alloc", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    const auto path = check::scratch("heap_alloc_retry.bin");
    {
      std::ofstream out(path, std::ios::binary);
      out.put('a').put('b');
      check::require(out.good(), "write heap retry fixture");
    }
    auto file = std::make_shared<h3::os::MappedFile>(path);
    int failures = 0;
    for (;; ++failures) {
      h3::Heap heap;
      heap.alloc(256);
      heap.align_granularity();
      const std::size_t start = heap.used();
      heap.reserve_host(start + heap.granularity());
      heap.alloc_unmapped(1, 256, file);
      heap.alloc_unmapped(1);
      *heap.host_mut_at(start + 256) = std::byte{0x37};
      heap.align_granularity();
      const auto used = heap.used();
      const auto mapped = heap.mapped();
      const auto owned = heap.host_mut_at(start + 256);
      const auto refs = file.use_count();
      void* result = nullptr;
      // The next byte grows both the sparse shadow and its metadata. Exercise
      // every throwing allocation in sequence; retry each failure on the same heap.
      fail_after = failures;
      try {
        result = heap.alloc_unmapped(1, 256, file, 1);
      } catch (const std::bad_alloc&) {
        // Disarm before assertions allocate their own strings.
      }
      fail_after = -1;
      if (result) break;
      check::require(heap.used() == used && heap.mapped() == mapped && heap.borrowed_bytes() == 1 &&
                         file.use_count() == refs && heap.host_mut_at(start + 256) == owned && *owned == std::byte{0x37},
                     "failed append changed the heap, owner count, or prior shadow address");
      result = heap.alloc_unmapped(1, 256, file, 1);
      check::require(reinterpret_cast<std::uintptr_t>(result) == heap.base_address() + used &&
                         heap.borrowed_bytes() == 2 && heap.used() == used + 1,
                     "retry must append exactly once at the original offset");
      const auto copies = heap.host_copies(used, 1);
      check::require(copies.size() == 1 && copies.front().file == file.get() && *copies.front().host == std::byte{'b'},
                     "retry lost the file or its offset");
    }
    check::require(failures >= 2, "fault injection must reach metadata and shadow allocation");
    file.reset();
    std::filesystem::remove(path);
  });
}

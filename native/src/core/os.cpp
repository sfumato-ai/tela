#include "core/os.h"

#include "core/math.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#  if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#  endif
#endif

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <dlfcn.h>
#  include <fstream>
#  include <fcntl.h>
#  include <spawn.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/wait.h>
#  include <unistd.h>
extern char** environ;
#endif

namespace h3::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_stream_min_bytes = std::size_t(256) << 10;
constexpr std::size_t k_direct_align_min_bytes = 4096;
constexpr std::size_t k_huge_page_bytes = std::size_t(2) << 20;

std::optional<std::size_t> parse_env_mb_bytes(const char* name) noexcept {
  const std::string env = env_var(name);
  if (env.empty()) return std::nullopt;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str() || *end != 0) return std::nullopt;
  if (mb <= 0) return std::size_t(0);
  constexpr std::size_t k_max_mb = std::numeric_limits<std::size_t>::max() >> 20;
  if (static_cast<std::size_t>(mb) >= k_max_mb) return std::numeric_limits<std::size_t>::max();
  return static_cast<std::size_t>(mb) << 20;
}

std::size_t host_mem_override_bytes() noexcept {
  const auto parsed = parse_env_mb_bytes("H3_HOST_RAM_MB");
  return parsed && *parsed > 0 ? *parsed : 0;
}

#if defined(__x86_64__) || defined(_M_X64)
bool detect_avx2() noexcept {
#  if defined(_MSC_VER) && !defined(__clang__)
  int regs[4] = {};
  __cpuid(regs, 0);
  if (regs[0] < 7) return false;
  __cpuid(regs, 1);
  const bool osxsave = (regs[2] & (1 << 27)) != 0;
  const bool avx = (regs[2] & (1 << 28)) != 0;
  if (!osxsave || !avx) return false;
  if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
  __cpuidex(regs, 7, 0);
  return (regs[1] & (1 << 5)) != 0;
#  else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") != 0;
#  endif
}

#  if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#  else
[[gnu::noinline, gnu::target("avx2")]]
#  endif
void copy_nt_avx2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
  const std::size_t head = (32u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 31u)) & 31u;
  if (head > 0) {
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
  }
  while (n >= 128) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
    d += 128;
    s += 128;
    n -= 128;
  }
  while (n >= 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
    d += 32;
    s += 32;
    n -= 32;
  }
  if (n > 0) std::memcpy(d, s, n);
  // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
  _mm_sfence();
}

void copy_nt_sse2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
  const std::size_t head = (16u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 15u)) & 15u;
  if (head > 0) {
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
  }
  while (n >= 64) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
    _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
    d += 64;
    s += 64;
    n -= 64;
  }
  while (n >= 16) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    _mm_stream_si128(reinterpret_cast<__m128i*>(d), v);
    d += 16;
    s += 16;
    n -= 16;
  }
  if (n > 0) std::memcpy(d, s, n);
  // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
  _mm_sfence();
}
#endif

#ifndef _WIN32
std::size_t round_up_page(std::size_t bytes) noexcept {
  const std::size_t pg = page_size_bytes();
  return (bytes + pg - 1) / pg * pg;
}

std::size_t round_up_page_checked(std::size_t bytes) {
  const std::size_t pg = page_size_bytes();
  if (bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
  return (bytes + pg - 1) / pg * pg;
}

struct LinuxMemInfo {
  std::size_t total = 0;
  std::size_t available = 0;
};

LinuxMemInfo read_proc_meminfo() noexcept {
  LinuxMemInfo info;
  try {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("MemTotal:", 0) == 0) info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
      else if (line.rfind("MemAvailable:", 0) == 0) info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
      if (info.total > 0 && info.available > 0) break;
    }
  } catch (...) {
  }
  return info;
}

#if defined(__linux__) && defined(MADV_HUGEPAGE)
std::size_t free_huge_buddy_bytes() noexcept {
  const std::size_t pg = page_size_bytes();
  if (pg == 0 || pg > k_huge_page_bytes) return 0;
  std::size_t huge_order = 0;
  while ((pg << huge_order) < k_huge_page_bytes) ++huge_order;
  std::size_t total = 0;
  try {
    std::ifstream in("/proc/buddyinfo");
    for (std::string line; std::getline(in, line);) {
      const std::size_t z = line.find("zone");
      if (z == std::string::npos) continue;
      const char* p = line.c_str() + z + 4;
      while (*p == ' ' || *p == '\t') ++p;
      if (std::strncmp(p, "DMA", 3) == 0 && (p[3] == ' ' || p[3] == '\t')) continue;
      while (*p && *p != ' ' && *p != '\t') ++p;
      for (std::size_t order = 0; *p; ++order) {
        char* end = nullptr;
        const unsigned long long cnt = std::strtoull(p, &end, 10);
        if (end == p) break;
        if (order >= huge_order && cnt > 0) {
          if (order >= sizeof(std::size_t) * 8 || pg > (std::numeric_limits<std::size_t>::max() >> order))
            return std::numeric_limits<std::size_t>::max();
          const std::size_t blk = pg << order;
          if (static_cast<std::size_t>(cnt) > (std::numeric_limits<std::size_t>::max() - total) / blk)
            return std::numeric_limits<std::size_t>::max();
          total += static_cast<std::size_t>(cnt) * blk;
        }
        p = end;
      }
    }
  } catch (...) {
  }
  return total;
}
#endif

bool make_cloexec_pipe(int fds[2]) noexcept {
  if (::pipe(fds) != 0) return false;
  if (::fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
    ::close(fds[0]);
    ::close(fds[1]);
    fds[0] = fds[1] = -1;
    return false;
  }
  return true;
}

void ignore_sigpipe_once() noexcept {
  static std::once_flag once;
  std::call_once(once, [] { std::signal(SIGPIPE, SIG_IGN); });
}
#else
// NT ProcessVmCounters (3) VM_COUNTERS_EX2 ABI layout (x64 sizeof == 112).
struct VmCountersEx2 {
  SIZE_T peak_virtual_size;
  SIZE_T virtual_size;
  ULONG page_fault_count;
  SIZE_T peak_working_set_size;
  SIZE_T working_set_size;
  SIZE_T quota_peak_paged_pool_usage;
  SIZE_T quota_paged_pool_usage;
  SIZE_T quota_peak_non_paged_pool_usage;
  SIZE_T quota_non_paged_pool_usage;
  SIZE_T pagefile_usage;
  SIZE_T peak_pagefile_usage;
  SIZE_T private_usage;
  SIZE_T private_working_set_size;
  ULONGLONG shared_commit_usage;
};
#  if defined(_M_X64) || defined(__x86_64__)
static_assert(sizeof(VmCountersEx2) == 112);
static_assert(offsetof(VmCountersEx2, working_set_size) == 32);
static_assert(offsetof(VmCountersEx2, private_working_set_size) == 96);
#  endif

struct ProcessMemoryCountersEx {
  DWORD cb;
  DWORD page_fault_count;
  SIZE_T peak_working_set_size;
  SIZE_T working_set_size;
  SIZE_T quota_peak_paged_pool_usage;
  SIZE_T quota_paged_pool_usage;
  SIZE_T quota_peak_non_paged_pool_usage;
  SIZE_T quota_non_paged_pool_usage;
  SIZE_T pagefile_usage;
  SIZE_T peak_pagefile_usage;
  SIZE_T private_usage;
};

std::size_t query_reclaimable_ws_bytes() noexcept {
  constexpr std::size_t k_dll_allowance_bytes = std::size_t(64) << 20;
  auto reclaim_above = [](std::size_t ws, std::size_t priv) noexcept -> std::size_t {
    const std::size_t shared = ws > priv ? (ws - priv) : 0;
    return shared > k_dll_allowance_bytes ? (shared - k_dll_allowance_bytes) : 0;
  };
  using NtQueryInfoProcFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
  static const NtQueryInfoProcFn nt_query = []() noexcept -> NtQueryInfoProcFn {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    return ntdll ? reinterpret_cast<NtQueryInfoProcFn>(GetProcAddress(ntdll, "NtQueryInformationProcess")) : nullptr;
  }();
  if (nt_query) {
    VmCountersEx2 vm{};
    ULONG ret_len = 0;
    const LONG status = nt_query(GetCurrentProcess(), 3UL, &vm, static_cast<ULONG>(sizeof(vm)), &ret_len);
    if (status >= 0 && ret_len >= offsetof(VmCountersEx2, private_working_set_size) + sizeof(SIZE_T))
      return reclaim_above(vm.working_set_size, vm.private_working_set_size);
  }
  using K32GetMemInfoFn = BOOL(WINAPI*)(HANDLE, void*, DWORD);
  static const K32GetMemInfoFn k32_mem = []() noexcept -> K32GetMemInfoFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<K32GetMemInfoFn>(GetProcAddress(k32, "K32GetProcessMemoryInfo")) : nullptr;
  }();
  if (k32_mem) {
    ProcessMemoryCountersEx pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (k32_mem(GetCurrentProcess(), &pmc, pmc.cb)) return reclaim_above(pmc.working_set_size, pmc.private_usage);
  }
  return 0;
}

// PSAPI_WORKING_SET_EX_INFORMATION ABI layout (x64 sizeof == 16, attributes bit 0 = Valid).
struct WorkingSetExInfo {
  PVOID virtual_address;
  ULONG_PTR attributes;
};
#  if defined(_M_X64) || defined(__x86_64__)
static_assert(sizeof(WorkingSetExInfo) == 16);
#  endif

HostRangeResidency query_win_range_residency(std::uintptr_t lo, std::uintptr_t hi, std::size_t pg) noexcept {
  HostRangeResidency out{};
  using QueryWsExFn = BOOL(WINAPI*)(HANDLE, PVOID, DWORD);
  static const QueryWsExFn query_ws_ex = []() noexcept -> QueryWsExFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<QueryWsExFn>(GetProcAddress(k32, "K32QueryWorkingSetEx")) : nullptr;
  }();
  constexpr std::size_t k_chunk_pages = 1024;
  WorkingSetExInfo batch[k_chunk_pages];
  const std::uintptr_t mask = static_cast<std::uintptr_t>(pg) - 1u;
  HANDLE proc = GetCurrentProcess();
  for (std::uintptr_t cur = lo; cur < hi;) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(reinterpret_cast<LPCVOID>(cur), &mbi, sizeof(mbi)) == 0 || mbi.RegionSize == 0) break;
    const auto reg_base = reinterpret_cast<std::uintptr_t>(mbi.BaseAddress);
    const std::uintptr_t reg_end =
        (mbi.RegionSize > std::numeric_limits<std::uintptr_t>::max() - reg_base)
            ? std::numeric_limits<std::uintptr_t>::max()
            : (reg_base + mbi.RegionSize);
    const std::uintptr_t step_end = std::min(hi, reg_end) & ~mask;
    if (step_end <= cur) break;
    if (mbi.State == MEM_COMMIT) {
      out.committed_bytes += static_cast<std::size_t>(step_end - cur);
      if (query_ws_ex) {
        for (std::uintptr_t p = cur; p < step_end;) {
          const std::size_t n = std::min(static_cast<std::size_t>((step_end - p) / pg), k_chunk_pages);
          for (std::size_t i = 0; i < n; ++i) {
            batch[i].virtual_address = reinterpret_cast<PVOID>(p + i * pg);
            batch[i].attributes = 0;
          }
          if (!query_ws_ex(proc, batch, static_cast<DWORD>(n * sizeof(WorkingSetExInfo)))) break;
          for (std::size_t i = 0; i < n; ++i) {
            if ((batch[i].attributes & ULONG_PTR(1)) != 0) out.resident_bytes += pg;
          }
          p += n * pg;
        }
      }
    }
    cur = step_end;
  }
  return out;
}

std::string win_alloc_error(const char* fn, std::size_t bytes) {
  const DWORD err = GetLastError();
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  const std::uint64_t avail_commit = GlobalMemoryStatusEx(&st) ? static_cast<std::uint64_t>(st.ullAvailPageFile) : 0;
  return std::string(fn) + ": VirtualAlloc of " + std::to_string(bytes) + " bytes failed (win32 error " +
         std::to_string(err) + ", avail_commit=" + std::to_string(avail_commit) + ")";
}

HANDLE thread_overlapped_event() {
  struct ThreadEvent {
    HANDLE handle = nullptr;
    ~ThreadEvent() noexcept {
      if (handle) CloseHandle(handle);
    }
  };
  thread_local ThreadEvent ev{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
  if (!ev.handle) ev.handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  return ev.handle;
}

std::size_t read_overlapped(HANDLE h, const fs::path& path, const char* tag, std::size_t offset_bytes, void* dst,
                            std::size_t req_bytes, std::size_t expected_bytes, std::size_t align,
                            bool* invalid_param_out) {
  HANDLE ev = thread_overlapped_event();
  if (!ev) throw std::runtime_error(path.string() + ": CreateEventW failed");
  constexpr std::size_t k_max_win_read_bytes = std::size_t(64) << 20;
  std::size_t done = 0;
  while (done < expected_bytes) {
    const std::size_t req = std::min(req_bytes - done, k_max_win_read_bytes);
    ResetEvent(ev);
    OVERLAPPED ov{};
    const std::uint64_t pos = static_cast<std::uint64_t>(offset_bytes + done);
    ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
    ov.hEvent = ev;
    DWORD got = 0;
    // Win32 async OVERLAPPED: lpNumberOfBytesRead must be nullptr (UB on pending I/O).
    const BOOL ok = ReadFile(h, static_cast<std::byte*>(dst) + done, static_cast<DWORD>(req), nullptr, &ov);
    DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    if (ok || err == ERROR_IO_PENDING) {
      err = GetOverlappedResult(h, &ov, &got, TRUE) ? ERROR_SUCCESS : GetLastError();
    }
    if (err != ERROR_SUCCESS) {
      if (err == ERROR_HANDLE_EOF && done + got >= expected_bytes) {
        done += got;
        break;
      }
      if (err == ERROR_INVALID_PARAMETER && invalid_param_out) {
        *invalid_param_out = true;
        return done;
      }
      throw std::runtime_error(path.string() + ": ReadFile " + tag + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) throw std::runtime_error(path.string() + ": unexpected short read in " + tag);
    done += got;
    if (align > 0 && done < expected_bytes && (done & (align - 1)) != 0) return done;
  }
  return done;
}

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) throw std::runtime_error("os: MultiByteToWideChar failed");
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

std::wstring quote_win_arg(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring out = L"\"";
  for (std::size_t i = 0; i < arg.size();) {
    std::size_t slashes = 0;
    while (i < arg.size() && arg[i] == L'\\') ++slashes, ++i;
    if (i == arg.size()) {
      out.append(slashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      out.append(slashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(slashes, L'\\');
      out.push_back(arg[i]);
    }
    ++i;
  }
  out.push_back(L'"');
  return out;
}
#endif

void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept {
  if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
  struct WinMemRange {
    PVOID virtual_address;
    SIZE_T number_of_bytes;
  };
  using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, WinMemRange*, ULONG);
  static const PrefetchFn prefetch_vm = []() noexcept -> PrefetchFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
  }();
  if (prefetch_vm) {
    WinMemRange entry{const_cast<std::byte*>(ptr), bytes};
    (void)prefetch_vm(GetCurrentProcess(), 1, &entry, 0);
  }
#else
  const std::size_t pg = page_size_bytes();
  const auto raw = reinterpret_cast<std::uintptr_t>(ptr);
  const std::uintptr_t aligned = raw & ~(static_cast<std::uintptr_t>(pg) - 1u);
  const std::size_t len = bytes + static_cast<std::size_t>(raw - aligned);
  (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
#endif
}

}

struct MappedFile::DirectState {
  std::once_flag open_once;
  std::atomic<std::size_t> align_bytes{0};
#ifdef _WIN32
  std::once_flag cached_open_once;
  void* direct_handle = nullptr;
  void* cached_handle = nullptr;
  std::once_flag cache_once;
  bool warm_cached = false;
#else
  int direct_fd = -1;
#  ifdef __linux__
  std::once_flag cached_open_once;
  int cached_fd = -1;
  std::once_flag cache_fit_once;
  bool cold_use_cached = false;
#  endif
#endif
  ~DirectState() noexcept {
#ifdef _WIN32
    if (direct_handle && direct_handle != INVALID_HANDLE_VALUE) CloseHandle(static_cast<HANDLE>(direct_handle));
    if (cached_handle && cached_handle != INVALID_HANDLE_VALUE) CloseHandle(static_cast<HANDLE>(cached_handle));
#else
    if (direct_fd >= 0) ::close(direct_fd);
#  ifdef __linux__
    if (cached_fd >= 0) ::close(cached_fd);
#  endif
#endif
  }
};

MappedFile::MappedFile() noexcept = default;

MappedFile::MappedFile(const fs::path& path) : path_(path) {
  auto direct = std::make_unique<DirectState>();
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_OVERLAPPED, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    throw std::runtime_error(path.string() + ": cannot open (win32 error " + std::to_string(GetLastError()) + ")");
  BY_HANDLE_FILE_INFORMATION info{};
  if (!GetFileInformationByHandle(file, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
      GetFileType(file) != FILE_TYPE_DISK) {
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": not a regular file");
  }
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": cannot stat (win32 error " + std::to_string(err) + ")");
  }
  size_ = static_cast<std::size_t>(li.QuadPart);
  if (size_ == 0) {
    CloseHandle(file);
    return;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": CreateFileMappingW failed (win32 error " + std::to_string(err) + ")");
  }
  void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    const DWORD err = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": MapViewOfFile failed (win32 error " + std::to_string(err) + ")");
  }
  data_ = static_cast<const std::byte*>(view);
  file_handle_ = file;
  map_handle_ = map;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error(path.string() + ": cannot open: " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error(path.string() + ": not a regular file");
  }
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    return;
  }
  void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);
  if (view == MAP_FAILED) {
    size_ = 0;
    throw std::runtime_error(path.string() + ": cannot map: " + std::strerror(err));
  }
  data_ = static_cast<const std::byte*>(view);
#endif
  direct_ = std::move(direct);
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)),
#endif
      direct_(std::move(other.direct_)) {
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  close();
  path_ = std::move(other.path_);
  data_ = std::exchange(other.data_, nullptr);
  size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
  file_handle_ = std::exchange(other.file_handle_, nullptr);
  map_handle_ = std::exchange(other.map_handle_, nullptr);
#endif
  direct_ = std::move(other.direct_);
  return *this;
}

void MappedFile::close() noexcept {
  direct_.reset();
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_) {
    ::munmap(const_cast<std::byte*>(data_), size_);
    data_ = nullptr;
  }
#endif
  size_ = 0;
  path_.clear();
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
  if (offset == 0 && bytes == 0) trim_working_set(std::size_t(256) << 20);
#else
  if (!data_ || size_ == 0 || offset >= size_) return;
  const std::size_t pg = page_size_bytes();
  const std::size_t begin = (offset + pg - 1) / pg * pg;
  const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
  if (begin < end) {
    ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#ifdef __linux__
    if (direct_ && !path_.empty()) {
      std::call_once(direct_->cached_open_once, [&] {
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
          (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
          direct_->cached_fd = fd;
        }
      });
      if (direct_->cached_fd >= 0) {
        (void)::posix_fadvise(direct_->cached_fd, static_cast<off_t>(begin), static_cast<off_t>(end - begin),
                              POSIX_FADV_DONTNEED);
      }
    }
#endif
  }
#endif
}

struct AsyncPrefaulter::State {
  std::atomic<bool> stop{false};
  std::atomic<bool> finished{false};
  std::atomic<std::size_t> active_workers{0};
  std::atomic<std::size_t> prefaulted_bytes{0};
  std::vector<std::thread> workers;

  ~State() noexcept {
    stop.store(true, std::memory_order_release);
    for (std::thread& t : workers) {
      if (t.joinable()) t.join();
    }
  }
};

AsyncPrefaulter::AsyncPrefaulter() noexcept = default;
AsyncPrefaulter::~AsyncPrefaulter() noexcept { stop(); }
AsyncPrefaulter::AsyncPrefaulter(AsyncPrefaulter&& other) noexcept = default;

AsyncPrefaulter& AsyncPrefaulter::operator=(AsyncPrefaulter&& other) noexcept {
  if (this != &other) {
    stop();
    state_ = std::move(other.state_);
  }
  return *this;
}

void AsyncPrefaulter::stop() noexcept { state_.reset(); }

bool AsyncPrefaulter::active() const noexcept {
  return state_ != nullptr && !state_->finished.load(std::memory_order_acquire) &&
         !state_->stop.load(std::memory_order_acquire);
}

bool AsyncPrefaulter::finished() const noexcept {
  return state_ != nullptr && state_->finished.load(std::memory_order_acquire);
}

std::size_t AsyncPrefaulter::prefaulted_bytes() const noexcept {
  return state_ != nullptr ? state_->prefaulted_bytes.load(std::memory_order_relaxed) : 0;
}

void AsyncPrefaulter::start(std::vector<PrefaultRange> ranges) {
  stop();
  std::vector<PrefaultRange> valid;
  valid.reserve(ranges.size());
  std::size_t total_bytes = 0;
  for (const PrefaultRange& r : ranges) {
    if (r.data != nullptr && r.bytes > 0) {
      valid.push_back(r);
      total_bytes += r.bytes;
    }
  }
  if (valid.empty()) return;

  auto st = std::make_unique<State>();
  constexpr std::size_t k_parallel_min_bytes = std::size_t{256} << 20;
  const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
  const std::size_t n_workers =
      total_bytes >= k_parallel_min_bytes ? std::clamp<std::size_t>(hw / 4, 1, 4) : 1;
  const std::size_t pg = page_size_bytes();

  std::vector<std::vector<PrefaultRange>> shards(n_workers);
  const std::size_t stripe_bytes = round_up(div_up(total_bytes, n_workers), pg);
  std::size_t worker_idx = 0;
  std::size_t worker_rem = stripe_bytes;
  for (const PrefaultRange& r : valid) {
    std::size_t off = 0;
    while (off < r.bytes) {
      if (worker_rem == 0 && worker_idx + 1 < n_workers) {
        ++worker_idx;
        worker_rem = stripe_bytes;
      }
      const std::size_t take = (worker_idx + 1 < n_workers)
                                   ? std::min(r.bytes - off, worker_rem)
                                   : (r.bytes - off);
      shards[worker_idx].push_back(PrefaultRange{r.data + off, take});
      off += take;
      worker_rem = take <= worker_rem ? (worker_rem - take) : 0;
    }
  }

  std::size_t launched = 0;
  for (const auto& s : shards) {
    if (!s.empty()) ++launched;
  }
  st->active_workers.store(launched, std::memory_order_release);
  st->workers.reserve(launched);

  State* const raw_st = st.get();
  for (std::size_t w = 0; w < n_workers; ++w) {
    if (shards[w].empty()) continue;
    st->workers.emplace_back([raw_st, pg, work = std::move(shards[w])]() noexcept {
      constexpr std::size_t k_chunk = std::size_t{16} << 20;
      volatile std::uint8_t sink = 0;
      std::uint8_t acc = 0;
      for (const PrefaultRange& r : work) {
        if (raw_st->stop.load(std::memory_order_acquire)) break;
        for (std::size_t off = 0; off < r.bytes; off += k_chunk) {
          if (raw_st->stop.load(std::memory_order_acquire)) break;
          const std::size_t len = std::min(k_chunk, r.bytes - off);
          if (off == 0) advise_willneed_ptr(r.data, len);
          if (off + len < r.bytes) {
            const std::size_t next_len = std::min(k_chunk, r.bytes - (off + len));
            advise_willneed_ptr(r.data + off + len, next_len);
          }
          const auto* base = reinterpret_cast<const volatile std::uint8_t*>(r.data + off);
          std::size_t touched = 0;
          std::size_t pages_since_check = 0;
          for (std::size_t p = 0; p < len; p += pg) {
            acc ^= base[p];
            touched += std::min(pg, len - p);
            if (++pages_since_check >= 256) {
              pages_since_check = 0;
              raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
              touched = 0;
              if (raw_st->stop.load(std::memory_order_relaxed)) break;
            }
          }
          if (touched > 0) {
            raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
          }
        }
      }
      sink = acc;
      (void)sink;
      if (raw_st->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
          !raw_st->stop.load(std::memory_order_acquire)) {
        raw_st->finished.store(true, std::memory_order_release);
      }
    });
  }
  state_ = std::move(st);
}

std::optional<std::size_t> MappedFile::offset_of(const void* ptr, std::size_t bytes) const noexcept {
  if (!data_ || size_ == 0 || !ptr) return std::nullopt;
  const auto base = reinterpret_cast<std::uintptr_t>(data_);
  const auto p = reinterpret_cast<std::uintptr_t>(ptr);
  if (p < base) return std::nullopt;
  const std::size_t off = static_cast<std::size_t>(p - base);
  if (off > size_ || bytes > size_ - off) return std::nullopt;
  return off;
}

bool MappedFile::is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept {
  if (!data_ || size_ == 0 || offset_bytes >= size_) return false;
#ifdef _WIN32
  (void)offset_bytes;
  (void)bytes;
  if (!direct_) return false;
  if (size_ < k_stream_min_bytes) return true;
  std::call_once(direct_->cache_once, [&] {
    try {
      const std::size_t probe_off = size_ / 2;
      const std::size_t probe_bytes = std::min<std::size_t>(std::size_t(1) << 20, size_ - probe_off);
      std::vector<std::byte> scratch(probe_bytes);
      const auto t0 = std::chrono::steady_clock::now();
      std::memcpy(scratch.data(), data_ + probe_off, probe_bytes);
      volatile std::uint64_t sink = 0;
      std::uint64_t acc = 0;
      for (std::size_t i = 0; i < probe_bytes; i += 4096) acc ^= static_cast<std::uint64_t>(scratch[i]);
      sink = acc;
      (void)sink;
      const auto elapsed_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
      direct_->warm_cached = elapsed_ns * (std::size_t(1) << 20) < 250000ULL * probe_bytes;
    } catch (...) {
      direct_->warm_cached = false;
    }
  });
  return direct_->warm_cached;
#elif defined(__linux__)
  const std::size_t len = (bytes == 0 || bytes > size_ - offset_bytes) ? (size_ - offset_bytes) : bytes;
  const std::size_t pg = page_size_bytes();
  const std::size_t first_pg = offset_bytes / pg;
  const std::size_t last_pg = (offset_bytes + len - 1) / pg;
  const std::size_t total_pgs = last_pg - first_pg + 1;
  constexpr std::size_t k_samples = 16;
  if (total_pgs <= k_samples) {
    unsigned char vec[k_samples] = {};
    if (::mincore(const_cast<std::byte*>(data_) + first_pg * pg, total_pgs * pg, vec) != 0) return true;
    std::size_t resident = 0;
    for (std::size_t i = 0; i < total_pgs; ++i) resident += (vec[i] & 1u);
    return resident * 2 >= total_pgs;
  }
  std::size_t resident = 0;
  for (std::size_t i = 0; i < k_samples; ++i) {
    const std::size_t p = first_pg + (i * (total_pgs - 1)) / (k_samples - 1);
    unsigned char v = 0;
    if (::mincore(const_cast<std::byte*>(data_) + p * pg, pg, &v) != 0) return true;
    resident += (v & 1u);
  }
  return resident * 2 >= k_samples;
#else
  (void)offset_bytes;
  (void)bytes;
  return true;
#endif
}

std::size_t MappedFile::direct_align_bytes() const noexcept {
  if (!direct_ || size_ == 0 || path_.empty()) return 0;
  std::call_once(direct_->open_once, [&] {
#ifdef _WIN32
    HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      std::size_t align = k_direct_align_min_bytes;
      FILE_STORAGE_INFO storage{};
      if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
          storage.LogicalBytesPerSector > align) {
        const std::size_t sector = static_cast<std::size_t>(storage.LogicalBytesPerSector);
        if ((sector & (sector - 1)) == 0) align = sector;
      }
      direct_->direct_handle = h;
      direct_->align_bytes.store(align, std::memory_order_release);
    }
#elif defined(O_DIRECT)
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd >= 0) {
      direct_->direct_fd = fd;
      direct_->align_bytes.store(k_direct_align_min_bytes, std::memory_order_release);
    }
#endif
  });
  return direct_->align_bytes.load(std::memory_order_acquire);
}

void MappedFile::read_direct(std::size_t aligned_offset_bytes, void* aligned_dst, std::size_t aligned_bytes) const {
  if (aligned_bytes == 0) return;
  if (!aligned_dst) throw std::invalid_argument("MappedFile::read_direct: null dst");
  if (!data_ || size_ == 0 || aligned_offset_bytes >= size_)
    throw std::out_of_range("MappedFile::read_direct: offset past end");

  const std::size_t expected = std::min(aligned_bytes, size_ - aligned_offset_bytes);
  auto fallback_copy = [&](std::size_t done) {
    if (done < expected) {
      copy_stream(static_cast<std::byte*>(aligned_dst) + done, data_ + aligned_offset_bytes + done, expected - done);
    }
  };

  const std::size_t align = direct_align_bytes();
  if (align == 0 || (aligned_offset_bytes & (align - 1)) != 0 || (aligned_bytes & (align - 1)) != 0 ||
      (reinterpret_cast<std::uintptr_t>(aligned_dst) & (align - 1)) != 0) {
    fallback_copy(0);
    return;
  }

#ifdef _WIN32
  HANDLE h = static_cast<HANDLE>(direct_->direct_handle);
  if (!h || h == INVALID_HANDLE_VALUE) {
    fallback_copy(0);
    return;
  }
  bool invalid_param = false;
  const std::size_t done = read_overlapped(h, path_, "NO_BUFFERING", aligned_offset_bytes, aligned_dst, aligned_bytes,
                                           expected, align, &invalid_param);
  if (invalid_param) direct_->align_bytes.store(0, std::memory_order_release);
  if (invalid_param || done < expected) fallback_copy(done);
#else
  const int fd = direct_->direct_fd;
  if (fd < 0) {
    fallback_copy(0);
    return;
  }
  const std::size_t max_req = std::size_t(0x7ffff000ULL) & ~(align - 1);
  std::size_t done = 0;
  while (done < expected) {
    const std::size_t req = std::min(aligned_bytes - done, max_req);
    const ssize_t n =
        ::pread(fd, static_cast<std::byte*>(aligned_dst) + done, req, static_cast<off_t>(aligned_offset_bytes + done));
    if (n > 0) {
      done += static_cast<std::size_t>(n);
      if (done < expected && (done & (align - 1)) != 0) {
        fallback_copy(done);
        return;
      }
      continue;
    }
    if (n == 0) throw std::runtime_error(path_.string() + ": unexpected EOF in read_direct");
    if (errno == EINTR) continue;
    if (errno == EINVAL) {
      direct_->align_bytes.store(0, std::memory_order_release);
      fallback_copy(done);
      return;
    }
    throw std::runtime_error(path_.string() + ": pread O_DIRECT failed: " + std::strerror(errno));
  }
#endif
}

bool MappedFile::prefers_file_backed_tail() noexcept {
#ifdef _WIN32
  return true;
#else
  return false;
#endif
}

bool MappedFile::prefers_cached_read() const noexcept {
#if defined(_WIN32) || defined(__linux__)
  return direct_ && size_ > 0 && !path_.empty();
#else
  return false;
#endif
}

bool MappedFile::prefers_cached_read_cold() const noexcept {
#ifdef __linux__
  if (!direct_ || size_ == 0 || path_.empty()) return false;
  std::call_once(direct_->cache_fit_once, [&] {
    const HostMemInfo mem = host_mem_info();
    if (mem.total_bytes == 0) {
      direct_->cold_use_cached = false;
      return;
    }
    const std::size_t headroom = std::clamp(mem.total_bytes / 8, std::size_t(2) << 30, std::size_t(8) << 30);
    const std::size_t avail = mem.effective_available_bytes();
    direct_->cold_use_cached = avail > headroom && size_ <= (avail - headroom);
  });
  return direct_->cold_use_cached;
#else
  return false;
#endif
}

void MappedFile::read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const {
  if (bytes == 0) return;
  if (!dst) throw std::invalid_argument("MappedFile::read_cached: null dst");
  if (!data_ || size_ == 0 || offset_bytes > size_ || bytes > size_ - offset_bytes)
    throw std::out_of_range("MappedFile::read_cached: range past end");
#ifdef _WIN32
  std::call_once(direct_->cached_open_once, [&] {
    HANDLE h = ReOpenFile(file_handle_, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN);
    if (h != INVALID_HANDLE_VALUE) direct_->cached_handle = h;
  });
  HANDLE h = direct_->cached_handle ? direct_->cached_handle : file_handle_;
  (void)read_overlapped(h, path_, "cached", offset_bytes, dst, bytes, bytes, 0, nullptr);
#else
#ifdef __linux__
  if (direct_ && !path_.empty()) {
    std::call_once(direct_->cached_open_once, [&] {
      const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        direct_->cached_fd = fd;
      }
    });
    const int fd = direct_->cached_fd;
    if (fd >= 0) {
      auto* out = static_cast<std::byte*>(dst);
      std::size_t rem = bytes;
      std::size_t off = offset_bytes;
      while (rem > 0) {
        const std::size_t want = std::min<std::size_t>(rem, std::size_t(1) << 30);
        const ssize_t got = ::pread(fd, out, want, static_cast<off_t>(off));
        if (got < 0) {
          if (errno == EINTR) continue;
          throw std::runtime_error(path_.string() + ": pread cached failed: " + std::strerror(errno));
        }
        if (got == 0) throw std::runtime_error(path_.string() + ": unexpected EOF in read_cached");
        out += got;
        off += static_cast<std::size_t>(got);
        rem -= static_cast<std::size_t>(got);
      }
      return;
    }
  }
#endif
  copy_stream(dst, data_ + offset_bytes, bytes);
#endif
}

Process::Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr) {
  if (args.empty()) throw std::invalid_argument("os::Process: empty args");
  name_ = args[0];
#ifdef _WIN32
  std::wstring cmdline;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(L' ');
    cmdline += quote_win_arg(utf8_to_wide(args[i]));
  }
  SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE in_rd = nullptr, in_wr = nullptr, out_rd = nullptr, out_wr = nullptr;
  auto close_all = [&] {
    for (HANDLE h : {in_rd, in_wr, out_rd, out_wr})
      if (h) CloseHandle(h);
  };
  if (pipe_stdin) {
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) throw std::runtime_error(name_ + ": CreatePipe(stdin) failed");
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
  }
  if (pipe_stdout) {
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
      close_all();
      throw std::runtime_error(name_ + ": CreatePipe(stdout) failed");
    }
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = pipe_stdin ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = pipe_stdout ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = (pipe_stdout && merge_stderr) ? out_wr : GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  if (in_rd) CloseHandle(in_rd), in_rd = nullptr;
  if (out_wr) CloseHandle(out_wr), out_wr = nullptr;
  if (!ok) {
    const DWORD err = GetLastError();
    close_all();
    throw std::runtime_error(name_ + ": CreateProcessW failed (win32 error " + std::to_string(err) + ")");
  }
  CloseHandle(pi.hThread);
  process_ = pi.hProcess;
  in_ = in_wr;
  out_ = out_rd;
#else
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  auto close_pipes = [&] {
    for (int fd : {in[0], in[1], out[0], out[1]})
      if (fd >= 0) ::close(fd);
  };
  if ((pipe_stdin && !make_cloexec_pipe(in)) || (pipe_stdout && !make_cloexec_pipe(out))) {
    close_pipes();
    throw std::runtime_error(name_ + ": pipe failed");
  }
  std::vector<char*> c_args;
  c_args.reserve(args.size() + 1);
  for (const std::string& a : args) c_args.push_back(const_cast<char*>(a.c_str()));
  c_args.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawn_file_actions_init failed");
  }
  if (pipe_stdin) {
    posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&actions, in[0]);
    posix_spawn_file_actions_addclose(&actions, in[1]);
  }
  if (pipe_stdout) {
    posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
    if (merge_stderr) posix_spawn_file_actions_adddup2(&actions, out[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, out[0]);
    posix_spawn_file_actions_addclose(&actions, out[1]);
  }
  pid_t child = -1;
  const int rc = ::posix_spawnp(&child, c_args[0], &actions, nullptr, c_args.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (rc != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawnp failed: " + std::string(std::strerror(rc)));
  }
  pid_ = static_cast<std::int64_t>(child);
  if (pipe_stdin) {
    ::close(in[0]);
    in_ = in[1];
    ignore_sigpipe_once();
  }
  if (pipe_stdout) {
    ::close(out[1]);
    out_ = out[0];
  }
#endif
}

Process::~Process() {
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_));
  if (out_) CloseHandle(static_cast<HANDLE>(out_));
  if (process_) {
    WaitForSingleObject(static_cast<HANDLE>(process_), INFINITE);
    CloseHandle(static_cast<HANDLE>(process_));
  }
#else
  if (in_ >= 0) ::close(in_);
  if (out_ >= 0) ::close(out_);
  while (pid_ > 0 && ::waitpid(static_cast<pid_t>(pid_), nullptr, 0) < 0 && errno == EINTR) {}
#endif
}

void Process::write_all(const void* data, std::size_t bytes) const {
  if (bytes == 0) return;
  if (!data) throw std::invalid_argument(name_ + ": null write buffer");
  const auto* p = static_cast<const std::uint8_t*>(data);
#ifdef _WIN32
  if (!in_) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - sent, std::size_t(64) << 20));
    DWORD wrote = 0;
    if (!WriteFile(static_cast<HANDLE>(in_), p + sent, chunk, &wrote, nullptr) || wrote == 0)
      throw std::runtime_error(name_ + ": WriteFile failed (win32 error " + std::to_string(GetLastError()) + ")");
    sent += wrote;
  }
#else
  if (in_ < 0) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    const ssize_t n = ::write(in_, p + sent, bytes - sent);
    if (n > 0) sent += static_cast<std::size_t>(n);
    else if (n < 0 && errno == EINTR) continue;
    else throw std::runtime_error(name_ + " stopped reading its input");
  }
#endif
}

std::vector<std::uint8_t> Process::read_all() const {
  std::vector<std::uint8_t> out;
  std::uint8_t chunk[1 << 16];
#ifdef _WIN32
  if (!out_) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    DWORD got = 0;
    const BOOL ok = ReadFile(static_cast<HANDLE>(out_), chunk, sizeof(chunk), &got, nullptr);
    if (got > 0) out.insert(out.end(), chunk, chunk + got);
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) break;
      throw std::runtime_error("reading " + name_ + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) break;
  }
#else
  if (out_ < 0) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    const ssize_t n = ::read(out_, chunk, sizeof(chunk));
    if (n == 0) break;
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("reading " + name_ + " failed");
    }
    out.insert(out.end(), chunk, chunk + n);
  }
#endif
  return out;
}

int Process::finish() {
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_)), in_ = nullptr;
  if (!process_) return -1;
  WaitForSingleObject(static_cast<HANDLE>(process_), INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(static_cast<HANDLE>(process_), &code);
  CloseHandle(static_cast<HANDLE>(process_));
  process_ = nullptr;
  if (out_) CloseHandle(static_cast<HANDLE>(out_)), out_ = nullptr;
  return static_cast<int>(code);
#else
  if (in_ >= 0) ::close(in_), in_ = -1;
  if (pid_ <= 0) return -1;
  int status = 0;
  pid_t rc = -1;
  do {
    rc = ::waitpid(static_cast<pid_t>(pid_), &status, 0);
  } while (rc < 0 && errno == EINTR);
  pid_ = 0;
  if (out_ >= 0) ::close(out_), out_ = -1;
  if (rc < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void* alloc_host(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_host: size must be nonzero");
#ifdef _WIN32
  void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!ptr) throw std::runtime_error(win_alloc_error("alloc_host", bytes));
  return ptr;
#else
  const std::size_t mapped = round_up_page_checked(bytes);
  void* ptr = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (ptr == MAP_FAILED) throw std::runtime_error("alloc_host: mmap of " + std::to_string(mapped) + " bytes failed");
#  ifdef MADV_NOHUGEPAGE
  // Explicit opt-out prevents Linux THP compaction stalls under [madvise] and [always].
  ::madvise(ptr, mapped, MADV_NOHUGEPAGE);
#  endif
  return ptr;
#endif
}

void* alloc_host_huge(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_host_huge: size must be nonzero");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  const std::size_t mapped = round_up_page_checked(bytes);
  if (mapped < k_huge_page_bytes || mapped > std::numeric_limits<std::size_t>::max() - k_huge_page_bytes)
    return alloc_host(mapped);
  const std::size_t span = mapped + k_huge_page_bytes;
  void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) return alloc_host(mapped);
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + k_huge_page_bytes - 1) & ~(std::uintptr_t(k_huge_page_bytes) - 1);
  if (start > base) ::munmap(raw, start - base);
  if (base + span > start + mapped)
    ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
  void* ptr = reinterpret_cast<void*>(start);
  // Gate MADV_HUGEPAGE on free >=2 MiB buddy blocks so THP defrag=[madvise] never stalls.
  constexpr std::size_t k_buddy_headroom_bytes = std::size_t(512) << 20;
  const bool use_huge =
      mapped <= std::numeric_limits<std::size_t>::max() - k_buddy_headroom_bytes &&
      free_huge_buddy_bytes() >= mapped + k_buddy_headroom_bytes;
#ifdef MADV_NOHUGEPAGE
  ::madvise(ptr, mapped, use_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
  if (use_huge) ::madvise(ptr, mapped, MADV_HUGEPAGE);
#endif
  return ptr;
#else
  return alloc_host(bytes);
#endif
}

void free_host(void* ptr, std::size_t bytes) noexcept {
  if (!ptr) return;
#ifdef _WIN32
  (void)bytes;
  VirtualFree(ptr, 0, MEM_RELEASE);
#else
  if (bytes == 0) return;
  ::munmap(ptr, round_up_page(bytes));
#endif
}

void* reserve_host(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("reserve_host: size must be nonzero");
#ifdef _WIN32
  void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
  if (!ptr) throw std::runtime_error(win_alloc_error("reserve_host", bytes));
  return ptr;
#else
  return alloc_host(bytes);
#endif
}

void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes) {
  if (!base || bytes == 0) return;
#ifdef _WIN32
  const std::size_t pg = page_size_bytes();
  const std::size_t start = (offset_bytes / pg) * pg;
  if (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes) throw std::bad_alloc();
  const std::size_t raw_end = offset_bytes + bytes;
  if (raw_end > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
  const std::size_t end = ((raw_end + pg - 1) / pg) * pg;
  if (!VirtualAlloc(static_cast<std::byte*>(base) + start, end - start, MEM_COMMIT, PAGE_READWRITE))
    throw std::runtime_error(win_alloc_error("commit_host", end - start));
#else
  (void)base;
  (void)offset_bytes;
  (void)bytes;
#endif
}

void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept {
  if (!base || bytes == 0) return;
  const std::size_t pg = page_size_bytes();
  if (offset_bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) return;
  const std::size_t begin = ((offset_bytes + pg - 1) / pg) * pg;
  const std::size_t raw_end = (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes)
                                  ? std::numeric_limits<std::size_t>::max()
                                  : (offset_bytes + bytes);
  const std::size_t end = (raw_end / pg) * pg;
  if (begin >= end) return;
#ifdef _WIN32
  (void)VirtualFree(static_cast<std::byte*>(base) + begin, end - begin, MEM_DECOMMIT);
#else
  (void)::madvise(static_cast<std::byte*>(base) + begin, end - begin, MADV_DONTNEED);
#endif
}

void release_host(void* ptr, std::size_t bytes) noexcept { free_host(ptr, bytes); }

void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept {
  if (bytes == 0 || dst == src) return;
  if (bytes < k_stream_min_bytes) {
    std::memcpy(dst, src, bytes);
    return;
  }
#if defined(__x86_64__) || defined(_M_X64)
  static const bool has_avx2 = detect_avx2();
  auto* d = static_cast<std::byte*>(dst);
  const auto* s = static_cast<const std::byte*>(src);
  if (has_avx2) copy_nt_avx2(d, s, bytes);
  else copy_nt_sse2(d, s, bytes);
#else
  std::memcpy(dst, src, bytes);
#endif
}

std::size_t page_size_bytes() noexcept {
  static const std::size_t page = [] {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize > 0 ? static_cast<std::size_t>(info.dwPageSize) : std::size_t(4096);
#else
    const long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t(4096);
#endif
  }();
  return page;
}

HostMemInfo host_mem_info() noexcept {
  HostMemInfo info{};
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) {
    info.total_bytes = static_cast<std::size_t>(st.ullTotalPhys);
    info.commit_available_bytes = static_cast<std::size_t>(st.ullAvailPageFile);
    const std::size_t raw_avail = static_cast<std::size_t>(st.ullAvailPhys);
    const std::size_t reclaim = query_reclaimable_ws_bytes();
    const std::size_t capped_reclaim =
        info.total_bytes > raw_avail ? std::min(reclaim, info.total_bytes - raw_avail) : 0;
    info.reclaimable_ws_bytes = capped_reclaim;
    info.available_bytes = raw_avail + capped_reclaim;
  }
#else
  const LinuxMemInfo lm = read_proc_meminfo();
  info.total_bytes = lm.total;
  info.available_bytes = lm.available;
  info.commit_available_bytes = lm.available;
  info.reclaimable_ws_bytes = 0;
#endif
  if (const std::size_t over = host_mem_override_bytes(); over > 0) {
    info.total_bytes = over;
    info.available_bytes = info.available_bytes > 0 ? std::min(info.available_bytes, over) : over;
    info.commit_available_bytes = info.commit_available_bytes > 0 ? std::min(info.commit_available_bytes, over) : over;
    info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
  }
  return info;
}

HostRangeResidency host_range_residency(const void* ptr, std::size_t bytes) noexcept {
  HostRangeResidency out{};
  if (!ptr || bytes == 0) return out;
  const std::size_t pg = page_size_bytes();
  const auto raw_start = reinterpret_cast<std::uintptr_t>(ptr);
  const std::uintptr_t mask = static_cast<std::uintptr_t>(pg) - 1u;
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - raw_start) return out;
  const std::uintptr_t raw_end = raw_start + bytes;
  if (raw_start > std::numeric_limits<std::uintptr_t>::max() - mask) return out;
  const std::uintptr_t lo = (raw_start + mask) & ~mask;
  const std::uintptr_t hi = raw_end & ~mask;
  if (hi <= lo) return out;
#ifdef _WIN32
  return query_win_range_residency(lo, hi, pg);
#elif defined(__linux__)
  constexpr std::size_t k_chunk_pages = 4096;
  unsigned char vec[k_chunk_pages];
  std::size_t resident_pages = 0;
  for (std::uintptr_t cur = lo; cur < hi;) {
    const std::size_t n = std::min(static_cast<std::size_t>((hi - cur) / pg), k_chunk_pages);
    if (::mincore(reinterpret_cast<void*>(cur), n * pg, vec) != 0) break;
    for (std::size_t i = 0; i < n; ++i) resident_pages += (vec[i] & 1u);
    cur += n * pg;
  }
  out.resident_bytes = resident_pages * pg;
  out.committed_bytes = out.resident_bytes;
  return out;
#else
  return out;
#endif
}

std::size_t host_mem_total_bytes() noexcept { return host_mem_info().total_bytes; }

std::size_t host_mem_available_bytes() noexcept { return host_mem_info().available_bytes; }

std::size_t host_pin_limit_bytes() noexcept {
  if (const auto parsed = parse_env_mb_bytes("H3_HOST_PIN_LIMIT_MB")) return *parsed;
  const std::size_t total = host_mem_total_bytes();
  if (total == 0) return std::numeric_limits<std::size_t>::max();
  constexpr std::size_t k_os_reserve_bytes = std::size_t(4) << 30;
#ifdef _WIN32
  // WDDM pins share the 50% physical RAM non-paged / GPU lock ceiling.
  return total > k_os_reserve_bytes ? std::min(total / 2, total - k_os_reserve_bytes) : total / 2;
#else
  return total > k_os_reserve_bytes ? std::min((total / 4) * 3, total - k_os_reserve_bytes) : total / 2;
#endif
}

std::size_t host_pin_headroom_bytes() noexcept {
  const std::size_t total = host_mem_total_bytes();
  if (total == 0) return 0;
  constexpr std::size_t k_small_host_bytes = std::size_t(4) << 30;
  if (total < k_small_host_bytes) return total / 4;
#ifdef _WIN32
  return std::clamp(total / 8, std::size_t(2) << 30, std::size_t(4) << 30);
#else
  return std::clamp(total / 16, std::size_t(1) << 30, std::size_t(2) << 30);
#endif
}

void trim_working_set(std::size_t min_reclaimable_bytes) noexcept {
#ifdef _WIN32
  if (min_reclaimable_bytes > 0 && query_reclaimable_ws_bytes() < min_reclaimable_bytes) return;
  (void)::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#else
  (void)min_reclaimable_bytes;
#endif
}

std::FILE* open_file_write(const fs::path& path) noexcept {
#ifdef _WIN32
  return ::_wfopen(path.c_str(), L"wb");
#else
  return std::fopen(path.c_str(), "wb");
#endif
}

void sync_file(std::FILE* fp, const fs::path& path) {
  if (!fp) throw std::runtime_error(path.string() + ": null file handle");
#ifdef _WIN32
  const int fd = ::_fileno(fp);
  if (fd < 0 || ::_commit(fd) != 0) throw std::runtime_error(path.string() + ": _commit failed");
#else
  const int fd = ::fileno(fp);
  if (fd < 0 || ::fsync(fd) != 0) throw std::runtime_error(path.string() + ": fsync failed");
#endif
}

void atomic_replace(const fs::path& tmp, const fs::path& final_path, bool accept_existing_on_race) {
#ifdef _WIN32
  DWORD err = ERROR_SUCCESS;
  for (int attempt = 0; attempt < 4; ++attempt) {
    if (::MoveFileExW(tmp.c_str(), final_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return;
    err = ::GetLastError();
    if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
    if (attempt + 1 < 4) ::Sleep(static_cast<DWORD>(25 * (attempt + 1)));
  }
  std::error_code ec;
  const bool race_err = err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION || err == ERROR_ALREADY_EXISTS;
  if (accept_existing_on_race && race_err && fs::is_regular_file(final_path, ec) &&
      fs::file_size(final_path, ec) >= 8 && !ec) {
    fs::remove(tmp, ec);
    return;
  }
  throw std::runtime_error(tmp.string() + ": MoveFileExW failed (win32 error " + std::to_string(err) + ")");
#else
  (void)accept_existing_on_race;
  std::error_code ec;
  fs::rename(tmp, final_path, ec);
  if (ec) throw std::runtime_error(tmp.string() + ": rename failed: " + ec.message());
#endif
}

const char* cuda_driver_library_name() noexcept {
#ifdef _WIN32
  return "nvcuda.dll";
#else
  return "libcuda.so.1";
#endif
}

void* load_library(const char* name) noexcept {
  if (!name || !*name) return nullptr;
#ifdef _WIN32
  return static_cast<void*>(LoadLibraryA(name));
#else
  return ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

void* load_symbol(void* lib, const char* name) noexcept {
  if (!lib || !name || !*name) return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return ::dlsym(lib, name);
#endif
}

bool is_tty(int fd) noexcept {
  if (fd < 0) return false;
#ifdef _WIN32
  return ::_isatty(fd) != 0;
#else
  return ::isatty(fd) != 0;
#endif
}

fs::path executable_dir() {
#ifdef _WIN32
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size()) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#else
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return (!ec && !exe.empty()) ? exe.parent_path() : fs::path{};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
  if (const std::string p = env_var("USERPROFILE"); !p.empty()) return fs::path(p);
  const std::string drive = env_var("HOMEDRIVE"), path = env_var("HOMEPATH");
  if (!drive.empty() && !path.empty()) return fs::path(drive + path);
  return {};
#else
  const std::string p = env_var("HOME");
  return p.empty() ? fs::path{} : fs::path(p);
#endif
}

std::string env_var(const char* name) {
  if (!name || !*name) return {};
#ifdef _WIN32
  char* buf = nullptr;
  std::size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
  std::string out(buf);
  std::free(buf);
  return out;
#else
  const char* val = std::getenv(name);
  return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
  if (!name || !*name) return;
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) ::setenv(name, value, 1);
  else ::unsetenv(name);
#endif
}

void unset_env(const char* name) {
  if (!name || !*name) return;
#ifdef _WIN32
  _putenv_s(name, "");
#else
  ::unsetenv(name);
#endif
}

std::uint64_t process_id() noexcept {
#ifdef _WIN32
  return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

bool is_process_alive(std::uint64_t pid) noexcept {
  if (pid == 0 || pid == process_id()) return true;
#ifdef _WIN32
  if (pid > std::numeric_limits<DWORD>::max()) return false;
  HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (!h) return ::GetLastError() == ERROR_ACCESS_DENIED;
  DWORD code = 0;
  const bool alive = ::GetExitCodeProcess(h, &code) != 0 && code == STILL_ACTIVE;
  ::CloseHandle(h);
  return alive;
#else
  if (pid > static_cast<std::uint64_t>(std::numeric_limits<pid_t>::max())) return false;
  return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH;
#endif
}

bool is_executable(const fs::path& path) noexcept {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec)) return false;
#ifdef _WIN32
  return true;
#else
  return ::access(path.c_str(), X_OK) == 0;
#endif
}

std::FILE* popen_cmd(const char* cmd, const char* mode) noexcept {
  if (!cmd || !mode) return nullptr;
#ifdef _WIN32
  return ::_popen(cmd, mode);
#else
  return ::popen(cmd, mode);
#endif
}

int pclose_cmd(std::FILE* pipe) noexcept {
  if (!pipe) return -1;
#ifdef _WIN32
  return ::_pclose(pipe);
#else
  const int status = ::pclose(pipe);
  if (status < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes) {
  if (stdin_bytes > 0 && !stdin_data) throw std::invalid_argument("run_subprocess_stdin: null stdin_data");
  Process proc(args, true, false);
  if (stdin_bytes > 0) proc.write_all(stdin_data, stdin_bytes);
  return proc.finish();
}

}

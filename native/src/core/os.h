#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tela::os {

#ifdef _WIN32
inline constexpr bool k_is_windows = true;
#define TELA_NVENC_API __stdcall
#else
inline constexpr bool k_is_windows = false;
#define TELA_NVENC_API
#endif

#if defined(__linux__)
inline constexpr bool k_is_linux = true;
#else
inline constexpr bool k_is_linux = false;
#endif

bool is_wsl() noexcept;
inline bool is_wddm_host() noexcept { return k_is_windows || is_wsl(); }
bool supports_vmm_ram_parking() noexcept;
bool has_translating_gpu_iommu() noexcept;

struct HostMemInfo {
  std::size_t total_bytes = 0;
  std::size_t available_bytes = 0;
  std::size_t commit_available_bytes = 0;
  std::size_t reclaimable_ws_bytes = 0;

  std::size_t effective_available_bytes() const noexcept {
    return total_bytes > 0 ? std::min(available_bytes, commit_available_bytes) : 0;
  }
};
static_assert(std::is_trivially_copyable_v<HostMemInfo>);

struct HostRangeResidency {
  std::size_t resident_bytes = 0;
  std::size_t committed_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<HostRangeResidency>);

struct CpuTopology {
  int logical_cpus = 0;
  int usable_physical_cores = 0;
  int cgroup_cpu_quota = 0;
};
static_assert(std::is_trivially_copyable_v<CpuTopology>);

CpuTopology probe_cpu_topology() noexcept;

inline int effective_cpu_count() noexcept {
  const CpuTopology topo = probe_cpu_topology();
  return std::max(1, topo.usable_physical_cores > 0 ? topo.usable_physical_cores : topo.logical_cpus);
}

using PerfNoteSink = void (*)(const char* tag, const char* reason);
void set_perf_note_sink(PerfNoteSink sink) noexcept;
void emit_perf_note(const char* tag, const char* reason) noexcept;

class MappedFile {
 public:
  MappedFile() noexcept;
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  const std::filesystem::path& path() const noexcept { return path_; }
  void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
  std::optional<std::size_t> offset_of(const void* ptr, std::size_t bytes) const noexcept;
  bool is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept;
  static bool prefers_file_backed_tail(std::size_t need_bytes) noexcept;
  bool prefers_cached_read() const noexcept;
  bool prefers_cached_read_cold() const noexcept;
  void set_group_bytes(std::size_t total_bytes) noexcept;
  std::size_t direct_align_bytes() const noexcept;
  void read_direct(std::size_t aligned_offset_bytes, void* aligned_dst, std::size_t aligned_bytes) const;
  void read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const;

 private:
  struct DirectState;
  void close() noexcept;

  std::filesystem::path path_;
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#endif
  std::unique_ptr<DirectState> direct_;
};

struct PrefaultRange {
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
};

class AsyncPrefaulter {
 public:
  AsyncPrefaulter() noexcept;
  ~AsyncPrefaulter() noexcept;

  AsyncPrefaulter(const AsyncPrefaulter&) = delete;
  AsyncPrefaulter& operator=(const AsyncPrefaulter&) = delete;
  AsyncPrefaulter(AsyncPrefaulter&& other) noexcept;
  AsyncPrefaulter& operator=(AsyncPrefaulter&& other) noexcept;

  void start(std::vector<PrefaultRange> ranges);
  void stop() noexcept;
  bool active() const noexcept;
  bool finished() const noexcept;
  std::size_t prefaulted_bytes() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

class Process {
 public:
  static constexpr std::size_t k_max_stderr_bytes = std::size_t(64) << 10;

  Process() noexcept;
  Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr = false,
          bool capture_stderr = false);
  ~Process() noexcept;
  Process(const Process&) = delete;
  Process& operator=(const Process&) = delete;
  Process(Process&& other) noexcept;
  Process& operator=(Process&& other) noexcept;

  void write_all(const void* data, std::size_t bytes, const std::atomic<bool>* cancel = nullptr) const;
  bool read_exact(void* dst, std::size_t bytes, const std::atomic<bool>* cancel = nullptr) const;
  void close_stdin() noexcept;
  std::vector<std::uint8_t> read_all(int timeout_ms = 0) const;
  int finish(int timeout_ms = 0, const std::atomic<bool>* cancel = nullptr);
  void terminate() noexcept;
  std::string stderr_tail() const;

 private:
  struct StderrState;
  std::string name_;
#ifdef _WIN32
  void* process_ = nullptr;
  void* in_ = nullptr;
  void* out_ = nullptr;
#else
  std::int64_t pid_ = 0;
  int in_ = -1;
  int out_ = -1;
#endif
  std::shared_ptr<StderrState> err_;
};

void* alloc_host(std::size_t bytes);
void* alloc_host_huge(std::size_t bytes);
void free_host(void* ptr, std::size_t bytes) noexcept;
void* reserve_host(std::size_t bytes);
void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes);
void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept;
void release_host(void* ptr, std::size_t bytes) noexcept;
void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept;
std::size_t page_size_bytes() noexcept;

enum class HostTier : std::uint8_t {
  none,
  host_pinned,
  host_pageable,
  disk,
};
inline constexpr std::size_t k_host_tier_count = static_cast<std::size_t>(HostTier::disk) + 1;
static_assert(k_host_tier_count == 4 && static_cast<std::size_t>(HostTier::none) == 0);

struct HostBudget {
  std::size_t total_bytes = 0;
  std::size_t avail_bytes = 0;
  std::size_t pin_free_bytes = 0;
  bool allow_pin = true;
  std::size_t budget_cap_bytes = 0;
};

struct HostCapacity {
  HostMemInfo memory;
  std::optional<std::size_t> cgroup_available_bytes;
  std::size_t budget_cap_bytes = 0;
  std::size_t pin_limit_bytes = 0;
  std::size_t pin_headroom_bytes = 0;
};

constexpr std::size_t k_win_commit_guard_bytes = std::size_t(4352) << 20;
constexpr std::size_t k_win_commit_guard_min_total_bytes = std::size_t(8) << 30;

constexpr bool resolve_is_wddm(bool is_windows, bool is_wsl_env, bool is_integrated, int tcc_driver) noexcept {
  return !is_integrated && (is_wsl_env || (is_windows && tcc_driver == 0));
}

namespace detail {
bool is_wsl_osrelease(std::string_view osrelease) noexcept;
constexpr bool supports_vmm_ram_parking(bool is_linux, bool is_wsl_env) noexcept { return is_linux && !is_wsl_env; }
constexpr void apply_ram_budget_cap(HostMemInfo& info, std::size_t cap_avail) noexcept {
  info.available_bytes = info.total_bytes > 0 ? std::min(info.available_bytes, cap_avail) : cap_avail;
  info.commit_available_bytes = info.total_bytes > 0 ? std::min(info.commit_available_bytes, cap_avail) : cap_avail;
  info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
}
inline constexpr std::size_t k_cma_free_adjust_threshold_bytes = std::size_t(256) << 20;
struct CmaMemInfo {
  std::size_t total_bytes = 0;
  std::size_t free_bytes = 0;
  bool has_total = false;
};
CmaMemInfo parse_proc_meminfo_cma_bytes(std::string_view meminfo) noexcept;
constexpr std::size_t effective_linux_cma_free_bytes(const CmaMemInfo& cma) noexcept {
  return cma.has_total ? std::min(cma.free_bytes, cma.total_bytes) : cma.free_bytes;
}
constexpr std::size_t apply_linux_cma_free_adjustment(std::size_t avail_bytes, std::size_t cma_free_bytes) noexcept {
  return cma_free_bytes < k_cma_free_adjust_threshold_bytes ? avail_bytes
                                                            : (avail_bytes > cma_free_bytes ? avail_bytes - cma_free_bytes : 0);
}
constexpr std::size_t apply_linux_cma_free_adjustment(std::size_t avail_bytes, const CmaMemInfo& cma) noexcept {
  return apply_linux_cma_free_adjustment(avail_bytes, effective_linux_cma_free_bytes(cma));
}
constexpr std::size_t pin_limit_base_bytes(std::size_t total_bytes, std::size_t cma_total_bytes) noexcept {
  return total_bytes > cma_total_bytes ? total_bytes - cma_total_bytes : std::size_t{0};
}
constexpr std::size_t windows_commit_available_bytes(std::size_t avail_pagefile_bytes,
                                                     std::size_t growth_bytes) noexcept {
  return growth_bytes > std::numeric_limits<std::size_t>::max() - avail_pagefile_bytes
             ? std::numeric_limits<std::size_t>::max()
             : avail_pagefile_bytes + growth_bytes;
}
inline constexpr std::size_t k_pagefile_reserve_bytes = std::size_t(4) << 30;
struct Pagefile { std::size_t size_bytes = 0, max_bytes = 0, drive_free_bytes = 0; wchar_t drive = 0; };
std::optional<wchar_t> pagefile_drive(std::wstring_view nt_path) noexcept;
std::size_t pagefile_growth_bytes(std::span<const Pagefile> files) noexcept;
bool is_translating_iommu_type(std::string_view type) noexcept;
bool sysfs_gpu_iommu_is_translating(const std::filesystem::path& sysfs_pci_root) noexcept;
}

constexpr std::size_t host_reserve_bytes(std::size_t total_bytes) noexcept {
  if (total_bytes == 0) return 0;
  return std::min(total_bytes / 4, std::clamp(total_bytes / 8, std::size_t(512) << 20, std::size_t(4) << 30));
}

constexpr std::size_t host_alloc_headroom_bytes(const HostMemInfo& mem,
                                                std::size_t budget_cap_bytes = 0) noexcept {
  if (mem.total_bytes == 0) return std::numeric_limits<std::size_t>::max();
  const std::size_t avail = mem.effective_available_bytes();
  const std::size_t reserve_base =
      budget_cap_bytes > 0 ? std::min(mem.total_bytes, budget_cap_bytes) : mem.total_bytes;
  const std::size_t reserve = host_reserve_bytes(reserve_base);
  return avail > reserve ? (avail - reserve) : 0;
}

struct PinBudgetInput {
  std::size_t total_ram_bytes = 0;
  std::size_t available_ram_bytes = 0;
  std::size_t effective_available_ram_bytes = 0;
  std::size_t commit_available_bytes = 0;
  std::size_t pinned_bytes = 0;
  std::size_t pin_limit_bytes = 0;
  std::size_t pin_headroom_bytes = 0;
  bool has_pin_limit_override = false;
  bool is_windows = false;
  bool is_wddm_host = false;
  bool is_unified_memory = false;
  std::size_t platform_pin_budget_bytes = 0;
  bool has_platform_pin_budget = false;
};

struct HostPinBudget {
  std::size_t avail_headroom_bytes = 0;
  std::size_t commit_headroom_bytes = 0;
  std::size_t usable_bytes = 0;
  std::size_t effective_cap_bytes = 0;
};

constexpr std::size_t pin_headroom_bytes(std::size_t total_ram_bytes, std::size_t min_headroom_bytes,
                                         bool is_wddm_host) noexcept {
  if (total_ram_bytes == 0) return 0;
  constexpr std::size_t k_small_host = std::size_t(4) << 30;
  if (total_ram_bytes < k_small_host) {
    return std::max(min_headroom_bytes, total_ram_bytes / 4);
  }
  if (is_wddm_host) {
    constexpr std::size_t k_wddm_min = std::size_t(2) << 30;
    constexpr std::size_t k_wddm_max = std::size_t(4) << 30;
    return std::max(min_headroom_bytes, std::clamp(total_ram_bytes / 8, k_wddm_min, k_wddm_max));
  }
  constexpr std::size_t k_linux_min = std::size_t(1) << 30;
  constexpr std::size_t k_linux_max = std::size_t(2) << 30;
  return std::max(min_headroom_bytes, std::clamp(total_ram_bytes / 16, k_linux_min, k_linux_max));
}

constexpr HostPinBudget compute_pin_budget(PinBudgetInput in) noexcept {
  HostPinBudget out{};
  if (in.is_unified_memory) return out;
  const auto sat_sub = [](std::size_t a, std::size_t b) noexcept { return a > b ? a - b : std::size_t{0}; };
  const auto sat_add = [](std::size_t a, std::size_t b) noexcept {
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    return b > k_max - a ? k_max : a + b;
  };
  out.avail_headroom_bytes = pin_headroom_bytes(in.total_ram_bytes, in.pin_headroom_bytes, in.is_wddm_host);
  const std::size_t pin_rem = sat_sub(in.pin_limit_bytes, in.pinned_bytes);
  std::size_t cap = 0;
  if (in.is_windows) {
    out.commit_headroom_bytes = std::min(k_win_commit_guard_bytes, in.total_ram_bytes / 4);
    const std::size_t avail_cap = std::min(sat_sub(in.available_ram_bytes, out.avail_headroom_bytes),
                                           sat_sub(in.commit_available_bytes, out.commit_headroom_bytes));
    cap = std::min(avail_cap, pin_rem);
  } else {
    cap = std::min(pin_rem, sat_sub(in.effective_available_ram_bytes, out.avail_headroom_bytes));
  }
  if (!in.has_pin_limit_override && in.has_platform_pin_budget) {
    cap = std::min(cap, in.platform_pin_budget_bytes);
  }
  out.usable_bytes = cap;
  out.effective_cap_bytes = std::min(in.pin_limit_bytes, sat_add(in.pinned_bytes, cap));
  return out;
}

constexpr std::size_t host_pin_limit_for_total(std::size_t total_bytes, bool is_wddm_host_env = k_is_windows) noexcept {
  if (total_bytes == 0) return std::numeric_limits<std::size_t>::max();
  constexpr std::size_t k_os_reserve_bytes = std::size_t(4) << 30;
  if (is_wddm_host_env) {
    constexpr std::size_t k_wddm_pool_min_total_bytes = std::size_t(8) << 30;
    if (total_bytes >= k_wddm_pool_min_total_bytes) {
      const std::size_t pool_reserve = std::clamp(total_bytes / 16, std::size_t(1) << 30, std::size_t(2) << 30);
      const std::size_t half = total_bytes / 2;
      return half > pool_reserve ? half - pool_reserve : std::size_t{0};
    }
    const std::size_t frac_bytes = total_bytes / 2;
    return total_bytes > k_os_reserve_bytes ? std::min(frac_bytes, total_bytes - k_os_reserve_bytes) : frac_bytes;
  }
  const std::size_t frac_bytes =
      total_bytes > k_os_reserve_bytes ? ((total_bytes / 4) * 3 + ((total_bytes % 4) * 3) / 4) : (total_bytes / 2);
  return total_bytes > k_os_reserve_bytes ? std::min(frac_bytes, total_bytes - k_os_reserve_bytes) : frac_bytes;
}

constexpr std::size_t host_pin_free_bytes(
    const HostMemInfo& mem, std::size_t already_pinned_bytes,
    std::optional<std::size_t> explicit_pin_limit = std::nullopt, bool is_windows = k_is_windows,
    bool is_wsl_env = false, std::optional<std::size_t> platform_pin_budget_bytes = std::nullopt) noexcept {
  const auto sat_sub = [](std::size_t a, std::size_t b) noexcept { return a > b ? a - b : std::size_t{0}; };
  if (explicit_pin_limit.has_value()) return sat_sub(*explicit_pin_limit, already_pinned_bytes);
  if (mem.total_bytes == 0) return sat_sub(std::numeric_limits<std::size_t>::max(), already_pinned_bytes);
  const bool wddm_host = is_windows || is_wsl_env;
  PinBudgetInput in{};
  in.total_ram_bytes = mem.total_bytes;
  in.available_ram_bytes = mem.available_bytes;
  in.effective_available_ram_bytes = mem.effective_available_bytes();
  in.commit_available_bytes = mem.commit_available_bytes;
  in.pinned_bytes = already_pinned_bytes;
  in.pin_limit_bytes = host_pin_limit_for_total(mem.total_bytes, wddm_host);
  in.pin_headroom_bytes = 0;
  in.has_pin_limit_override = false;
  in.is_windows = is_windows;
  in.is_wddm_host = wddm_host;
  in.is_unified_memory = false;
  in.platform_pin_budget_bytes = platform_pin_budget_bytes.value_or(0);
  in.has_platform_pin_budget = platform_pin_budget_bytes.has_value();
  return compute_pin_budget(in).usable_bytes;
}

inline HostTier plan_host_tier(std::size_t extra_ram_bytes, std::size_t extra_pin_bytes,
                               const HostBudget& b) noexcept {
  if (b.total_bytes == 0) return b.allow_pin ? HostTier::host_pinned : HostTier::host_pageable;
  const HostMemInfo mem{b.total_bytes, b.avail_bytes, b.avail_bytes, 0};
  const std::size_t headroom = host_alloc_headroom_bytes(mem, b.budget_cap_bytes);
  if (headroom == 0 || extra_ram_bytes > headroom) return HostTier::disk;
  if (b.allow_pin && extra_pin_bytes <= b.pin_free_bytes) return HostTier::host_pinned;
  return HostTier::host_pageable;
}

inline int plan_io_threads(int effective_cpus, const HostBudget& budget, std::size_t staging_bytes) noexcept {
  const int base = std::clamp(effective_cpus / 2, 2, 8);
  if (budget.total_bytes > 0 && plan_host_tier(staging_bytes, staging_bytes, budget) != HostTier::host_pinned) {
    return 2;
  }
  return base;
}

inline const char* tier_name(HostTier t) noexcept {
  switch (t) {
    case HostTier::none: return "none";
    case HostTier::host_pinned: return "host_pinned";
    case HostTier::host_pageable: return "host_pageable";
    case HostTier::disk: return "disk";
  }
  return "disk";
}

HostCapacity host_capacity() noexcept;
HostMemInfo host_mem_info() noexcept;
std::optional<std::size_t> windows_dxgi_non_local_budget_bytes(const std::array<char, 8>& luid,
                                                               std::uint32_t node_mask) noexcept;
std::size_t process_private_rss_bytes() noexcept;
std::size_t currently_pinned_bytes() noexcept;
HostBudget probe_host_budget(bool allow_pin = true,
                             std::optional<std::size_t> dxgi_non_local_budget_bytes = std::nullopt) noexcept;
HostRangeResidency host_range_residency(const void* ptr, std::size_t bytes) noexcept;
std::size_t host_ram_env_bytes() noexcept;
std::size_t host_ram_budget_bytes() noexcept;
std::optional<std::size_t> explicit_host_ram_budget_bytes() noexcept;
void set_host_ram_budget_bytes(std::size_t bytes) noexcept;
void clear_host_ram_budget_bytes() noexcept;

class ScopedRamBudget {
 public:
  ScopedRamBudget() noexcept = default;
  explicit ScopedRamBudget(std::optional<std::size_t> next_bytes, bool apply = true) noexcept;
  void commit() noexcept;
  ~ScopedRamBudget() noexcept;
  ScopedRamBudget(const ScopedRamBudget&) = delete;
  ScopedRamBudget& operator=(const ScopedRamBudget&) = delete;

 private:
  std::uint64_t token_ = 0;
};
std::size_t checked_rgb_bytes(int frames, int height, int width);
bool prefers_nvme_spill(std::size_t need_bytes) noexcept;
bool prefers_parallel_direct() noexcept;

namespace detail {
struct CgroupMemCap {
  std::size_t limit = std::numeric_limits<std::size_t>::max();
  std::size_t available = std::numeric_limits<std::size_t>::max();
};
CgroupMemCap read_cgroup_v2_mem_at(const std::filesystem::path& proc_cgroup_path,
                                   const std::filesystem::path& cgroup_root) noexcept;
CgroupMemCap read_cgroup_v1_mem_at(const std::filesystem::path& proc_cgroup_path,
                                   const std::filesystem::path& cgroup_root,
                                   std::size_t host_total_bytes = std::numeric_limits<std::size_t>::max()) noexcept;
HostCapacity finalize_host_capacity(HostMemInfo info, const CgroupMemCap& cg, std::size_t cma_total_bytes,
                                    std::size_t budget_cap_bytes, std::size_t process_rss_bytes,
                                    std::optional<std::size_t> pin_limit_override_bytes, bool live,
                                    bool wddm_host) noexcept;
int parse_cgroup_cpu_quota(std::string_view cpu_max_line) noexcept;
int parse_cgroup_v1_cpu_quota(std::string_view quota_us_text, std::string_view period_us_text) noexcept;
int read_cgroup_cpu_quota_at(const std::filesystem::path& proc_cgroup_path,
                             const std::filesystem::path& cgroup_root) noexcept;
}
bool has_host_pin_limit_override() noexcept;
std::size_t host_pin_headroom_bytes() noexcept;
void trim_working_set(std::size_t min_reclaimable_bytes = 0) noexcept;

std::FILE* open_file_write(const std::filesystem::path& path) noexcept;
void sync_file(std::FILE* fp, const std::filesystem::path& path);
std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag = "nvfp4") noexcept;

class FileReader {
 public:
  FileReader() noexcept = default;
  explicit FileReader(const std::filesystem::path& path);
  ~FileReader() noexcept;
  FileReader(const FileReader&) = delete;
  FileReader& operator=(const FileReader&) = delete;
  FileReader(FileReader&& other) noexcept;
  FileReader& operator=(FileReader&& other) noexcept;

  std::size_t read_some(std::span<std::byte> dst);
  std::size_t size_bytes() const noexcept { return size_bytes_; }
  bool is_open() const noexcept {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
  }
  explicit operator bool() const noexcept { return is_open(); }
  void close() noexcept;

 private:
  std::filesystem::path path_;
#ifdef _WIN32
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
  std::size_t size_bytes_ = 0;
};

std::string read_file_bounded(const std::filesystem::path& path, std::size_t max_bytes, std::string_view label);

class DirectWriter {
 public:
  static constexpr std::size_t k_align_bytes = 4096;

  DirectWriter() noexcept = default;
  DirectWriter(const std::filesystem::path& path, std::size_t preallocate_bytes, bool allow_sparse = true);
  ~DirectWriter() noexcept;
  DirectWriter(const DirectWriter&) = delete;
  DirectWriter& operator=(const DirectWriter&) = delete;
  DirectWriter(DirectWriter&& other) noexcept;
  DirectWriter& operator=(DirectWriter&& other) noexcept;

  void write_at(std::size_t aligned_offset, const void* src, std::size_t bytes);
  void flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept;
  void close() noexcept;
  bool is_direct() const noexcept { return is_direct_.load(std::memory_order_acquire); }
  bool is_sparse() const noexcept { return is_sparse_; }

 private:
  void pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf, std::size_t aligned_bytes);

  std::filesystem::path path_;
#ifdef _WIN32
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
  std::size_t capacity_bytes_ = 0;
  std::atomic<bool> is_direct_{false};
  bool is_sparse_ = false;
};
void atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& final_path, bool accept_existing_on_race = false);
const char* cuda_driver_library_name() noexcept;
std::span<const char* const> nvenc_library_names() noexcept;
bool has_cuda_driver() noexcept;
void* load_nvml_library() noexcept;
void* load_library(const char* name) noexcept;
void* load_symbol(void* lib, const char* name) noexcept;

bool is_tty(int fd) noexcept;
void init_console_utf8() noexcept;
std::string system_acp_to_utf8(std::string_view raw) noexcept;
std::vector<std::string> command_line_args(int argc, char** argv);
std::filesystem::path executable_dir();
std::filesystem::path home_dir();
std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);
std::uint64_t process_id() noexcept;
bool is_process_alive(std::uint64_t pid) noexcept;
bool is_executable(const std::filesystem::path& path) noexcept;

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes,
                         const std::atomic<bool>* cancel = nullptr);

}

namespace tela {

struct ByteSource {
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
  const os::MappedFile* file = nullptr;
  std::size_t offset_bytes = 0;

  const std::byte* ptr() const noexcept {
    if (data) return data;
    return (file && offset_bytes <= file->size()) ? file->data() + offset_bytes : nullptr;
  }
};

struct HostCopy {
  void* dst_host = nullptr;
  ByteSource src;
};

}

#include "check.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#  include <fcntl.h>
#  include <unistd.h>
#endif

using check::require;
namespace fs = std::filesystem;
namespace os = h3::os;

namespace {

void evict_file_cache(const fs::path& path) {
#if defined(__linux__)
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

void test_mapped_file() {
  const fs::path file = check::scratch("core_os_mapped.bin");
  std::string payload;
  payload.reserve(16384);
  for (int i = 0; i < 16384; ++i) payload.push_back(static_cast<char>((i * 131 + 17) & 0xff));
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(out), "write scratch file");
  }

  os::MappedFile mf(file);
  require(!mf.empty() && mf.size() == payload.size(), "MappedFile size matches");
  require(mf.data() != nullptr && std::memcmp(mf.data(), payload.data(), payload.size()) == 0, "MappedFile bytes match");
  require(mf.offset_of(mf.data(), 16) == std::optional<std::size_t>(0), "offset_of base");
  require(mf.offset_of(mf.data() + 123, 456) == std::optional<std::size_t>(123), "offset_of interior");
  require(!mf.offset_of(mf.data() + payload.size() - 8, 16).has_value(), "offset_of past end");
  require(!mf.offset_of(nullptr, 1).has_value(), "offset_of nullptr");
  mf.advise_dontneed(0, 4096);
  mf.advise_dontneed();

  os::MappedFile moved(std::move(mf));
  require(mf.empty() && mf.data() == nullptr, "moved-from MappedFile is empty");
  require(moved.size() == payload.size() && std::memcmp(moved.data(), payload.data(), payload.size()) == 0,
          "moved-to MappedFile retains data");
  os::MappedFile assigned;
  assigned = std::move(moved);
  require(moved.empty() && assigned.size() == payload.size(), "move-assigned MappedFile retains size");

  const fs::path empty_file = check::scratch("core_os_empty.bin");
  { std::ofstream out(empty_file, std::ios::binary | std::ios::trunc); }
  os::MappedFile empty_mf(empty_file);
  require(empty_mf.empty() && empty_mf.size() == 0 && empty_mf.data() == nullptr, "empty file maps cleanly");
  require(empty_mf.direct_align_bytes() == 0, "empty file direct align is 0");

  require(!check::error_of([] { os::MappedFile bad("/no/such/core_os_file.bin"); }).empty(), "missing file throws");
  require(!check::error_of([&] { os::MappedFile dir(file.parent_path()); }).empty(), "directory throws");

  std::error_code ec;
  fs::remove(file, ec);
  fs::remove(empty_file, ec);
}

void test_alloc_host() {
  const std::size_t pg = os::page_size_bytes();
  for (std::size_t sz : {std::size_t(4096), std::size_t(4) << 20, (std::size_t(3) << 20) + 123}) {
    void* ptr = os::alloc_host(sz);
    require(ptr != nullptr, "alloc_host non-null");
    require(reinterpret_cast<std::uintptr_t>(ptr) % pg == 0, "alloc_host page aligned");
    auto* bytes = static_cast<std::uint8_t*>(ptr);
    bytes[0] = 0x5a;
    bytes[sz - 1] = 0xa5;
    require(bytes[0] == 0x5a && bytes[sz - 1] == 0xa5, "alloc_host readable/writable");
    os::free_host(ptr, sz);
  }
  os::free_host(nullptr, 0);
  require(!check::error_of([] { (void)os::alloc_host(0); }).empty(), "alloc_host(0) throws");

  constexpr std::size_t k_2m = std::size_t(2) << 20;
  for (std::size_t sz : {std::size_t(4096), k_2m, k_2m + pg, (std::size_t(4) << 20) + 123}) {
    void* ptr = os::alloc_host_huge(sz);
    require(ptr != nullptr, "alloc_host_huge non-null");
#if defined(__linux__)
    const std::size_t expected_align = sz >= k_2m ? k_2m : pg;
#else
    const std::size_t expected_align = pg;
#endif
    require(reinterpret_cast<std::uintptr_t>(ptr) % expected_align == 0, "alloc_host_huge aligned");
    auto* bytes = static_cast<std::uint8_t*>(ptr);
    bytes[0] = 0x55;
    bytes[sz - 1] = 0xaa;
    require(bytes[0] == 0x55 && bytes[sz - 1] == 0xaa, "alloc_host_huge readable/writable");
    os::free_host(ptr, sz);
  }
  require(!check::error_of([] { (void)os::alloc_host_huge(0); }).empty(), "alloc_host_huge(0) throws");
}

void test_copy_stream() {
  constexpr std::size_t k_max = (std::size_t(8) << 20) + 128;
  std::vector<std::uint8_t> src(k_max);
  std::vector<std::uint8_t> dst(k_max);
  for (std::size_t i = 0; i < k_max; ++i) src[i] = static_cast<std::uint8_t>((i * 251 + 13) & 0xff);

  const std::size_t sizes[] = {1, 31, 32, (std::size_t(256) << 10) - 1, std::size_t(256) << 10,
                               (std::size_t(256) << 10) + 7, std::size_t(8) << 20};
  const std::size_t offsets[] = {0, 1, 7, 15, 16, 31, 32, 33};
  for (std::size_t sz : sizes) {
    for (std::size_t dst_off : offsets) {
      for (std::size_t src_off : {std::size_t(0), std::size_t(1), std::size_t(17), std::size_t(33)}) {
        if (sz >= (std::size_t(8) << 20) && (dst_off > 1 || src_off > 1)) continue;
        std::memset(dst.data() + dst_off, 0xcc, sz + 16);
        os::copy_stream(dst.data() + dst_off, src.data() + src_off, sz);
        require(std::memcmp(dst.data() + dst_off, src.data() + src_off, sz) == 0,
                "copy_stream mismatch size=" + std::to_string(sz) + " dst_off=" + std::to_string(dst_off) +
                    " src_off=" + std::to_string(src_off));
        require(dst[dst_off + sz] == 0xcc, "copy_stream overwrote sentinel");
      }
    }
  }
}

void verify_direct_file(const fs::path& dir, const char* label, bool expect_direct_possible) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return;
  const fs::path file = dir / ("tela_core_os_direct_" + std::to_string(os::process_id()) + "_" + label + ".bin");
  constexpr std::size_t k_file_bytes = (std::size_t(2) << 20) + 137;
  std::vector<std::uint8_t> payload(k_file_bytes);
  for (std::size_t i = 0; i < k_file_bytes; ++i) payload[i] = static_cast<std::uint8_t>((i * 73 + 9) & 0xff);
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(out), std::string("write direct file ") + label);
  }

  evict_file_cache(file);
  os::MappedFile mf(file);
  const std::size_t align = mf.direct_align_bytes();
  if (expect_direct_possible && align > 0) {
    require(align >= 4096 && (align & (align - 1)) == 0, "direct_align_bytes power of two >= 4096");
  }

  const std::size_t read_bytes = (k_file_bytes + 4095) & ~std::size_t(4095);
  void* dst = os::alloc_host(read_bytes);
  std::memset(dst, 0xaa, read_bytes);
  mf.read_direct(0, dst, read_bytes);
  require(std::memcmp(dst, payload.data(), k_file_bytes) == 0, std::string("read_direct full match ") + label);

  std::memset(dst, 0xbb, read_bytes);
  mf.read_direct(4096, dst, read_bytes - 4096);
  require(std::memcmp(dst, payload.data() + 4096, k_file_bytes - 4096) == 0,
          std::string("read_direct offset+EOF match ") + label);
  os::free_host(dst, read_bytes);

  volatile std::uint8_t touch = 0;
  for (std::size_t i = 0; i < k_file_bytes; i += 4096) touch = static_cast<std::uint8_t>(touch ^ static_cast<std::uint8_t>(mf.data()[i]));
  (void)touch;
#ifndef _WIN32
  require(mf.is_cached(0, k_file_bytes), std::string("is_cached warm after touch ") + label);
#else
  (void)mf.is_cached(0, k_file_bytes);
#endif

  fs::remove(file, ec);
}

void test_direct_io() {
  verify_direct_file(fs::temp_directory_path(), "tmp", false);
#ifndef _WIN32
  verify_direct_file("/var/tmp", "vartmp", true);
  verify_direct_file("/dev/shm", "shm", false);
#endif
}

void test_perf_notes_uaf() {
  h3::perf::state().reset();
  const std::string expected_tag = std::string(64, 'k') + "_tag";
  const std::string expected_reason = std::string(64, 'r') + "_reason";
  {
    std::string tag = expected_tag;
    std::string reason = expected_reason;
    h3::perf::state().note(tag.c_str(), reason.c_str());
    h3::perf::state().note(tag.c_str(), "second_reason_ignored");
    std::fill(tag.begin(), tag.end(), 'X');
    std::fill(reason.begin(), reason.end(), 'Y');
  }
  std::vector<std::string> churn(32, std::string(72, 'Z'));
  h3::perf::state().note(nullptr, nullptr);
  {
    std::lock_guard<std::mutex> lk(h3::perf::state().notes_mu);
    const auto it = h3::perf::state().notes.find(expected_tag);
    require(it != h3::perf::state().notes.end(), "perf::State::notes preserved owned key after tag freed");
    require(it->second.first == 2, "perf::State::notes counted repeated note");
    require(it->second.second == expected_reason, "perf::State::notes preserved owned reason after reason freed");
    const auto unk = h3::perf::state().notes.find("unknown");
    require(unk != h3::perf::state().notes.end() && unk->second.first == 1 && unk->second.second.empty(),
            "perf::State::note(nullptr, nullptr) recorded under unknown with empty reason");
  }
  (void)churn;
  h3::perf::state().reset();
}

void test_write_safetensors_roundtrip() {
  const fs::path path = check::scratch("core_os_st_roundtrip.safetensors");
  std::error_code ec;
  fs::remove(path, ec);

  const std::vector<float> seed_f32 = {99.0f};
  const std::vector<std::pair<std::string, h3::TensorView>> initial = {
      {"old", {h3::Dtype::f32, {1}, reinterpret_cast<const std::byte*>(seed_f32.data()), sizeof(float)}}};
  h3::write_safetensors(path, initial);

  const std::vector<float> f32_vals = {1.25f, -2.5f, 3.75f, 0.0f};
  const std::vector<std::int8_t> i8_vals = {10, -20, 30, -40, 50};
  const std::vector<std::int32_t> i32_vals = {100000, -200000, 300000};
  const std::vector<std::pair<std::string, h3::TensorView>> tensors = {
      {"b_i8", {h3::Dtype::i8, {5}, reinterpret_cast<const std::byte*>(i8_vals.data()), i8_vals.size()}},
      {"a_f32", {h3::Dtype::f32, {2, 2}, reinterpret_cast<const std::byte*>(f32_vals.data()), f32_vals.size() * sizeof(float)}},
      {"c_i32", {h3::Dtype::i32, {3}, reinterpret_cast<const std::byte*>(i32_vals.data()), i32_vals.size() * sizeof(std::int32_t)}},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {{"format", "pt"}, {"tag", "atomic"}};
  h3::write_safetensors(path, tensors, meta);

  const h3::Safetensors st(path);
  require(!st.has("old"), "atomic write_safetensors replaced prior file");
  require(st.has("a_f32") && st.has("b_i8") && st.has("c_i32"), "round-trip tensor names present");
  require(st.metadata().at("format") == "pt" && st.metadata().at("tag") == "atomic", "round-trip metadata intact");

  std::vector<float> got_f32(f32_vals.size(), 0.f);
  h3::read_into(st, "a_f32", got_f32.data(), got_f32.size());
  require(got_f32 == f32_vals, "round-trip f32 values match");
  const h3::TensorView& got_i8 = st.at("b_i8");
  require(got_i8.dtype == h3::Dtype::i8 && got_i8.bytes == i8_vals.size() &&
              std::memcmp(got_i8.data, i8_vals.data(), i8_vals.size()) == 0,
          "round-trip i8 bytes match");
  const h3::TensorView& got_i32 = st.at("c_i32");
  require(got_i32.dtype == h3::Dtype::i32 && got_i32.bytes == i32_vals.size() * sizeof(std::int32_t) &&
              std::memcmp(got_i32.data, i32_vals.data(), got_i32.bytes) == 0,
          "round-trip i32 bytes match");

  fs::remove(path, ec);
}

void test_host_memory() {
  const std::size_t pg = os::page_size_bytes();
  require(pg >= 4096 && (pg & (pg - 1)) == 0, "page_size_bytes >= 4096 and power of two");

  check::EnvGuard guard("H3_HOST_RAM_MB");
  const std::size_t total = os::host_mem_total_bytes();
  const std::size_t avail = os::host_mem_available_bytes();
  require(total > (std::size_t(64) << 20), "host_mem_total_bytes > 64 MiB");
  require(avail > 0 && avail <= total, "0 < host_mem_available_bytes <= total");

  const os::HostMemInfo raw_info = os::host_mem_info();
  require(raw_info.total_bytes == total, "host_mem_info().total_bytes matches total");
  require(raw_info.available_bytes > 0 && raw_info.available_bytes <= raw_info.total_bytes,
          "host_mem_info().available_bytes within total");
  require(raw_info.commit_available_bytes > 0, "host_mem_info().commit_available_bytes > 0");

  check::EnvGuard pin_guard("H3_HOST_PIN_LIMIT_MB");
  os::set_env("H3_HOST_RAM_MB", "4096");
  constexpr std::size_t kOverride = std::size_t(4096) << 20;
  require(os::host_mem_total_bytes() == kOverride, "H3_HOST_RAM_MB overrides total");
  require(os::host_mem_available_bytes() > 0 && os::host_mem_available_bytes() <= kOverride,
          "H3_HOST_RAM_MB caps available");
  const std::size_t capped_commit = os::host_mem_info().commit_available_bytes;
  require(capped_commit > 0 && capped_commit <= kOverride, "H3_HOST_RAM_MB caps commit_available");
  require(os::host_pin_limit_bytes() > 0 && os::host_pin_limit_bytes() <= kOverride,
          "host_pin_limit_bytes bounded by total");
  require(os::host_pin_headroom_bytes() > 0 && os::host_pin_headroom_bytes() < kOverride,
          "host_pin_headroom_bytes positive and below total");

  os::set_env("H3_HOST_RAM_MB", "10");
  require(os::host_pin_limit_bytes() == (std::size_t(5) << 20), "small host pin limit scales to total / 2");
  require(os::host_pin_headroom_bytes() == (std::size_t(10) << 20) / 4, "small host pin headroom scales to total / 4");

  os::set_env("H3_HOST_PIN_LIMIT_MB", "128");
  require(os::host_pin_limit_bytes() == (std::size_t(128) << 20), "H3_HOST_PIN_LIMIT_MB overrides pin limit");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "0");
  require(os::host_pin_limit_bytes() == 0, "H3_HOST_PIN_LIMIT_MB=0 sets pin limit to 0");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "128abc");
  require(os::host_pin_limit_bytes() == (std::size_t(5) << 20), "trailing garbage in H3_HOST_PIN_LIMIT_MB ignored");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "99999999999999999999");
  require(os::host_pin_limit_bytes() == std::numeric_limits<std::size_t>::max(), "H3_HOST_PIN_LIMIT_MB overflow clamps");
  os::unset_env("H3_HOST_PIN_LIMIT_MB");
  os::set_env("H3_HOST_RAM_MB", "4096xyz");
  require(os::host_mem_total_bytes() == total, "trailing garbage in H3_HOST_RAM_MB ignored");
  os::trim_working_set(std::size_t(256) << 20);
}

void test_reserved_host_va() {
  constexpr std::size_t k_bytes = std::size_t(4) << 20;
  const std::size_t pg = os::page_size_bytes();
  void* base = os::reserve_host(k_bytes);
  require(base != nullptr, "reserve_host non-null");
  require(reinterpret_cast<std::uintptr_t>(base) % pg == 0, "reserve_host page aligned");

  const os::HostRangeResidency empty_res = os::host_range_residency(nullptr, 0);
  require(empty_res.resident_bytes == 0 && empty_res.committed_bytes == 0, "null residency is zero");
  const os::HostRangeResidency init_res = os::host_range_residency(base, k_bytes);
  require(init_res.resident_bytes == 0 && init_res.committed_bytes == 0, "fresh reserve_host has zero residency");

  os::commit_host(base, std::size_t(1) << 20, std::size_t(2) << 20);
  auto* p = static_cast<std::uint8_t*>(base);
  std::memset(p + (std::size_t(1) << 20), 0x3c, std::size_t(2) << 20);
  require(p[std::size_t(1) << 20] == 0x3c && p[(std::size_t(3) << 20) - 1] == 0x3c, "committed range writable");
#if defined(__linux__) || defined(_WIN32)
  const os::HostRangeResidency touched_res = os::host_range_residency(p + (std::size_t(1) << 20), std::size_t(2) << 20);
  require(touched_res.committed_bytes == (std::size_t(2) << 20), "touched range reported committed");
  require(touched_res.resident_bytes == (std::size_t(2) << 20), "touched range reported resident");
  const os::HostRangeResidency head_res = os::host_range_residency(base, std::size_t(1) << 20);
  require(head_res.resident_bytes == 0 && head_res.committed_bytes == 0, "untouched prefix stays non-resident");
#endif

  os::decommit_host(base, std::size_t(1) << 20, std::size_t(1) << 20);
  require(p[std::size_t(2) << 20] == 0x3c && p[(std::size_t(3) << 20) - 1] == 0x3c,
          "decommit preserves untouched neighbor range");
#if defined(__linux__) || defined(_WIN32)
  const os::HostRangeResidency decommitted_res =
      os::host_range_residency(p + (std::size_t(1) << 20), std::size_t(1) << 20);
  require(decommitted_res.resident_bytes == 0 && decommitted_res.committed_bytes == 0,
          "decommit clears residency and commit");
  const os::HostRangeResidency kept_res = os::host_range_residency(p + (std::size_t(2) << 20), std::size_t(1) << 20);
  require(kept_res.resident_bytes == (std::size_t(1) << 20) && kept_res.committed_bytes == (std::size_t(1) << 20),
          "neighbor remains resident after decommit");
#endif
  os::commit_host(base, std::size_t(1) << 20, std::size_t(1) << 20);
  p[std::size_t(1) << 20] = 0x7e;
  require(p[std::size_t(1) << 20] == 0x7e, "recommitted range writable");
  os::release_host(base, k_bytes);
  os::release_host(nullptr, 0);
  require(!check::error_of([] { (void)os::reserve_host(0); }).empty(), "reserve_host(0) throws");
}

void test_read_cached_and_atomic_replace() {
  const fs::path dst = check::scratch("core_os_atomic_dst.bin");
  const fs::path tmp = check::scratch("core_os_atomic_tmp.bin");
  std::error_code ec;
  fs::remove(dst, ec);
  fs::remove(tmp, ec);

  auto write_checked = [](const fs::path& path, const std::vector<std::uint8_t>& data) {
    std::FILE* fp = os::open_file_write(path);
    require(fp != nullptr, "open_file_write succeeded");
    require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite payload");
    require(std::fflush(fp) == 0, "fflush payload");
    os::sync_file(fp, path);
    require(std::fclose(fp) == 0, "fclose payload");
  };

  std::vector<std::uint8_t> old_payload(65536, 0x11);
  write_checked(dst, old_payload);

  std::vector<std::uint8_t> new_payload((std::size_t(1) << 20) + 333);
  for (std::size_t i = 0; i < new_payload.size(); ++i)
    new_payload[i] = static_cast<std::uint8_t>((i * 197 + 23) & 0xff);
  write_checked(tmp, new_payload);

  os::atomic_replace(tmp, dst);
  require(!fs::exists(tmp, ec) && fs::exists(dst, ec), "atomic_replace moved tmp onto existing dst");

  os::MappedFile mf(dst);
  require(mf.size() == new_payload.size(), "atomic_replace target size matches new payload");
#if defined(_WIN32) || defined(__linux__)
  require(mf.prefers_cached_read(), "prefers_cached_read enabled on Win32 and Linux");
#endif
#if defined(__linux__)
  if (os::host_mem_available_bytes() > (std::size_t(8) << 30)) {
    require(mf.prefers_cached_read_cold(), "small file prefers_cached_read_cold on Linux with RAM headroom");
  }
  {
    check::EnvGuard guard("H3_HOST_RAM_MB", "512");
    os::MappedFile mf_tight(dst);
    require(!mf_tight.prefers_cached_read_cold(), "tight RAM disables prefers_cached_read_cold");
  }
#endif
  std::vector<std::uint8_t> got(new_payload.size(), 0);
  mf.read_cached(0, got.data(), got.size());
  require(std::memcmp(got.data(), new_payload.data(), new_payload.size()) == 0, "read_cached full match");

  std::vector<std::uint8_t> sub(13579, 0);
  mf.read_cached(4123, sub.data(), sub.size());
  require(std::memcmp(sub.data(), new_payload.data() + 4123, sub.size()) == 0, "read_cached unaligned slice match");
  require(!check::error_of([&] { mf.read_cached(mf.size() - 4, sub.data(), 8); }).empty(),
          "read_cached past EOF throws");

  fs::remove(dst, ec);
  fs::remove(tmp, ec);
}

void test_paths_env_tty() {
  const fs::path exe_dir = os::executable_dir();
  require(!exe_dir.empty() && fs::is_directory(exe_dir), "executable_dir is an existing directory");

  check::EnvGuard env_guard("H3_CORE_OS_TEST_VAR", "sfumato-v0.1");
  require(os::env_var("H3_CORE_OS_TEST_VAR") == "sfumato-v0.1", "env_var returns set value");
  os::unset_env("H3_CORE_OS_TEST_VAR");
  require(os::env_var("H3_CORE_OS_TEST_VAR").empty(), "unset_env clears value");
  require(os::env_var("H3_DEFINITELY_UNSET_VAR_987654").empty(), "env_var returns empty for unset");
  require(os::env_var(nullptr).empty(), "env_var(nullptr) returns empty");

  const fs::path home = os::home_dir();
  require(!home.empty(), "home_dir is non-empty");
  require(os::process_id() > 0, "process_id > 0");

  require(!os::is_tty(-1), "is_tty(-1) is false");

#ifndef _WIN32
  require(os::is_executable("/bin/sh"), "is_executable(/bin/sh) is true");
  require(!os::is_executable("/no/such/binary"), "is_executable(missing) is false");
#endif
}

void test_subprocess() {
  std::FILE* pipe = os::popen_cmd("echo tela_os_popen_ok", "r");
  require(pipe != nullptr, "popen_cmd succeeded");
  char buf[128] = {};
  const std::size_t got = std::fread(buf, 1, sizeof(buf) - 1, pipe);
  const int rc = os::pclose_cmd(pipe);
  require(rc == 0, "pclose_cmd returned 0, got " + std::to_string(rc));
  require(std::string(buf, got).find("tela_os_popen_ok") != std::string::npos, "popen_cmd captured output");
  require(os::pclose_cmd(nullptr) == -1, "pclose_cmd(nullptr) returns -1");

  const std::string token = "sfumato-stdin-check\n";
#ifdef _WIN32
  const std::vector<std::string> ok_cmd = {"findstr.exe", "/C:sfumato-stdin-check"};
#else
  const std::vector<std::string> ok_cmd = {"/bin/sh", "-c", "read line && [ \"$line\" = sfumato-stdin-check ]"};
#endif
  require(os::run_subprocess_stdin(ok_cmd, token.data(), token.size()) == 0, "run_subprocess_stdin matched stdin");
  const std::string wrong = "wrong-token\n";
  require(os::run_subprocess_stdin(ok_cmd, wrong.data(), wrong.size()) != 0, "run_subprocess_stdin reports non-zero");
  require(!check::error_of([] { (void)os::run_subprocess_stdin({}, nullptr, 0); }).empty(), "empty argv throws");

#ifdef _WIN32
  const std::vector<std::string> out_cmd = {"cmd.exe", "/c", "echo tela_os_proc_ok && echo tela_os_err_ok 1>&2"};
#else
  const std::vector<std::string> out_cmd = {"/bin/sh", "-c", "echo tela_os_proc_ok; echo tela_os_err_ok >&2"};
#endif
  os::Process proc(out_cmd, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  require(proc.finish() == 0, "os::Process exited 0");
  const std::string text(raw.begin(), raw.end());
  require(text.find("tela_os_proc_ok") != std::string::npos && text.find("tela_os_err_ok") != std::string::npos,
          "os::Process captured stdout+stderr: " + text);
}

void test_async_prefaulter() {
  const fs::path file = check::scratch("core_os_prefault.bin");
  constexpr std::size_t k_bytes = std::size_t(3) << 20;
  std::vector<std::uint8_t> payload(k_bytes);
  for (std::size_t i = 0; i < k_bytes; ++i) payload[i] = static_cast<std::uint8_t>((i * 29 + 7) & 0xff);
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(out), "write prefault test file");
  }
  evict_file_cache(file);
  os::MappedFile mf(file);

  os::AsyncPrefaulter empty_pf;
  empty_pf.start({});
  require(!empty_pf.active() && !empty_pf.finished() && empty_pf.prefaulted_bytes() == 0,
          "empty AsyncPrefaulter stays idle");

  os::AsyncPrefaulter pf;
  pf.start({{mf.data(), mf.size()}});
  os::AsyncPrefaulter moved(std::move(pf));
  moved.stop();
  require(!moved.active() && !moved.finished(), "AsyncPrefaulter stopped cleanly");
  require(moved.prefaulted_bytes() == 0, "stopped AsyncPrefaulter resets state");

  os::AsyncPrefaulter pf2;
  pf2.start({{mf.data(), std::size_t(1) << 20}, {mf.data() + (std::size_t(1) << 20), mf.size() - (std::size_t(1) << 20)}});
  while (!pf2.finished()) {}
  require(pf2.prefaulted_bytes() == mf.size(), "AsyncPrefaulter completed full prefault");
  pf2.stop();

  std::error_code ec;
  fs::remove(file, ec);
}

}

int main() {
  return check::run("core_os", [] {
    test_mapped_file();
    test_alloc_host();
    test_copy_stream();
    test_direct_io();
    test_perf_notes_uaf();
    test_write_safetensors_roundtrip();
    test_host_memory();
    test_reserved_host_va();
    test_read_cached_and_atomic_replace();
    test_paths_env_tty();
    test_subprocess();
    test_async_prefaulter();
  });
}

// Cross-platform core/os primitives: MappedFile, 2 MiB hugepage RAM, host RAM + override, paths/env, TTY, subprocess.
#include "check.h"
#include "core/os.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using check::require;
namespace fs = std::filesystem;
namespace os = h3::os;

namespace {

struct EnvRestore {
  std::string key;
  std::string prev;
  bool had = false;
  explicit EnvRestore(const char* k) : key(k) {
    const std::string v = os::env_var(k);
    if (!v.empty()) {
      prev = v;
      had = true;
    }
  }
  ~EnvRestore() {
    if (had) os::set_env(key.c_str(), prev.c_str());
    else os::unset_env(key.c_str());
  }
};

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
  mf.advise_sequential();
  mf.advise_dontneed(0, 4096);
  mf.advise_dontneed();

  // Move construction and assignment transfer mapping cleanly.
  os::MappedFile moved(std::move(mf));
  require(mf.empty() && mf.data() == nullptr, "moved-from MappedFile is empty");
  require(moved.size() == payload.size() && std::memcmp(moved.data(), payload.data(), payload.size()) == 0,
          "moved-to MappedFile retains data");
  os::MappedFile assigned;
  assigned = std::move(moved);
  require(moved.empty() && assigned.size() == payload.size(), "move-assigned MappedFile retains size");

  // 0-byte file maps as empty without throwing.
  const fs::path empty_file = check::scratch("core_os_empty.bin");
  { std::ofstream out(empty_file, std::ios::binary | std::ios::trunc); }
  os::MappedFile empty_mf(empty_file);
  require(empty_mf.empty() && empty_mf.size() == 0 && empty_mf.data() == nullptr, "empty file maps cleanly");

  // Missing file and directory throw.
  require(!check::error_of([] { os::MappedFile bad("/no/such/core_os_file.bin"); }).empty(), "missing file throws");
  require(!check::error_of([&] { os::MappedFile dir(file.parent_path()); }).empty(), "directory throws");

  std::error_code ec;
  fs::remove(file, ec);
  fs::remove(empty_file, ec);
}

void test_hugepage() {
  constexpr std::size_t kHugePage = std::size_t(2) << 20;
  for (std::size_t sz : {std::size_t(4096), std::size_t(4) << 20, (std::size_t(3) << 20) + 123}) {
    void* ptr = os::alloc_hugepage(sz);
    require(ptr != nullptr, "alloc_hugepage non-null");
    require(reinterpret_cast<std::uintptr_t>(ptr) % kHugePage == 0, "alloc_hugepage 2 MiB aligned");
    auto* bytes = static_cast<std::uint8_t*>(ptr);
    bytes[0] = 0x5a;
    bytes[sz - 1] = 0xa5;
    require(bytes[0] == 0x5a && bytes[sz - 1] == 0xa5, "alloc_hugepage readable/writable");
    os::free_hugepage(ptr, sz);
  }
  os::free_hugepage(nullptr, 0);
  require(!check::error_of([] { (void)os::alloc_hugepage(0); }).empty(), "alloc_hugepage(0) throws");
}

void test_host_memory() {
  const std::size_t pg = os::page_size_bytes();
  require(pg >= 4096 && (pg & (pg - 1)) == 0, "page_size_bytes >= 4096 and power of two");

  EnvRestore guard("H3_HOST_RAM_MB");
  os::unset_env("H3_HOST_RAM_MB");
  const std::size_t total = os::host_mem_total_bytes();
  const std::size_t avail = os::host_mem_available_bytes();
  require(total > (std::size_t(64) << 20), "host_mem_total_bytes > 64 MiB");
  require(avail > 0 && avail <= total, "0 < host_mem_available_bytes <= total");

  os::set_env("H3_HOST_RAM_MB", "4096");
  constexpr std::size_t kOverride = std::size_t(4096) << 20;
  require(os::host_mem_total_bytes() == kOverride, "H3_HOST_RAM_MB overrides total");
  require(os::host_mem_available_bytes() > 0 && os::host_mem_available_bytes() <= kOverride,
          "H3_HOST_RAM_MB caps available");
}

void test_paths_env_tty() {
  const fs::path exe_dir = os::executable_dir();
  require(!exe_dir.empty() && fs::is_directory(exe_dir), "executable_dir is an existing directory");

  EnvRestore env_guard("H3_CORE_OS_TEST_VAR");
  os::set_env("H3_CORE_OS_TEST_VAR", "sfumato-v0.1");
  require(os::env_var("H3_CORE_OS_TEST_VAR") == "sfumato-v0.1", "env_var returns set value");
  os::unset_env("H3_CORE_OS_TEST_VAR");
  require(os::env_var("H3_CORE_OS_TEST_VAR").empty(), "unset_env clears value");
  require(os::env_var("H3_DEFINITELY_UNSET_VAR_987654").empty(), "env_var returns empty for unset");
  require(os::env_var(nullptr).empty(), "env_var(nullptr) returns empty");

  const fs::path home = os::home_dir();
  require(!home.empty(), "home_dir is non-empty");
  require(os::process_id() > 0, "process_id > 0");

  require(!os::is_tty(-1), "is_tty(-1) is false");
  require(os::terminal_cols(-1) == 0, "terminal_cols(-1) is 0");
  require(os::terminal_cols(1) >= 0, "terminal_cols(1) is non-negative");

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

}  // namespace

int main() {
  return check::run("core_os", [] {
    test_mapped_file();
    test_hugepage();
    test_host_memory();
    test_paths_env_tty();
    test_subprocess();
  });
}

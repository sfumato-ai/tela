#pragma once

#include "core/os.h"
#include "core/parse.h"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace check {

struct Skip {
  std::string reason;
};

inline void require(bool is_ok, const std::string& message) {
  if (!is_ok) throw std::runtime_error(message);
}

inline std::string error_of(auto&& call) {
  try {
    call();
  } catch (const std::exception& error) {
    return error.what();
  }
  return "";
}

struct SplitMix64 {
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;

  explicit constexpr SplitMix64(std::uint64_t seed = 0x9e3779b97f4a7c15ULL) noexcept : state(seed) {}

  constexpr std::uint64_t next_u64() noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  double uniform() noexcept { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }

  double gaussian() noexcept {
    const double u1 = std::max(uniform(), 1e-12);
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }
};

class EnvGuard {
 public:
  explicit EnvGuard(const char* name, std::string value = "") : name_(name) {
    prev_ = tela::os::env_var(name);
    had_prev_ = !prev_.empty();
    if (value.empty()) tela::os::unset_env(name);
    else tela::os::set_env(name, value.c_str());
  }
  EnvGuard(const char* name, const char* value) : EnvGuard(name, value ? std::string(value) : std::string{}) {}
  ~EnvGuard() noexcept {
    if (had_prev_) tela::os::set_env(name_.c_str(), prev_.c_str());
    else tela::os::unset_env(name_.c_str());
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;

 private:
  std::string name_;
  std::string prev_;
  bool had_prev_ = false;
};

inline std::filesystem::path data_root() {
  const std::string root = tela::os::env_var("H3_DATA");
  return root.empty() ? std::filesystem::path{} : std::filesystem::path(root);
}

inline std::filesystem::path data(const std::filesystem::path& relative) {
  const std::filesystem::path root = data_root();
  if (root.empty()) throw Skip{"H3_DATA is not set (needed " + relative.string() + ")"};
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

inline std::filesystem::path repo(const std::filesystem::path& relative) {
  return std::filesystem::weakly_canonical(std::filesystem::path(__FILE__))
             .parent_path()
             .parent_path()
             .parent_path()
             .parent_path() /
         relative;
}

inline std::filesystem::path models_dir() {
  if (const std::string env = tela::os::env_var("TELA_MODELS"); !env.empty()) return std::filesystem::path(env);
  if (const std::string env = tela::os::env_var("H3_MODELS"); !env.empty()) return std::filesystem::path(env);
  return tela::parse::resolve_models_dir();
}

inline std::filesystem::path model(const std::filesystem::path& relative) {
  const std::filesystem::path root = models_dir();
  if (root.empty()) {
    throw Skip{"models dir not found (set TELA_MODELS / H3_MODELS or populate ~/.tela/models; needed " +
               relative.string() + ")"};
  }
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

inline void write_text(const std::filesystem::path& path, std::string_view content) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  std::FILE* fp = tela::os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed: " + path.string());
  require(content.empty() || std::fwrite(content.data(), 1, content.size(), fp) == content.size(),
          "fwrite failed: " + path.string());
  require(std::fclose(fp) == 0, "fclose failed: " + path.string());
}

inline std::pair<int, std::string> run_cli_subprocess(const std::filesystem::path& bin,
                                                      const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(tela::parse::utf8_from_path(bin));
  argv.insert(argv.end(), args.begin(), args.end());
  tela::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

template <class Fn>
inline std::string capture_stderr(const std::filesystem::path& log_file, Fn&& fn) {
  auto defer = [](auto f) {
    struct ScopeExit {
      decltype(f) cleanup;
      ~ScopeExit() noexcept { cleanup(); }
    };
    return ScopeExit{std::move(f)};
  };
  if (!log_file.parent_path().empty()) std::filesystem::create_directories(log_file.parent_path());
#ifdef _WIN32
  auto fd_dup = _dup;
  auto fd_dup2 = _dup2;
  auto fd_close = _close;
  auto fd_fileno = _fileno;
#else
  auto fd_dup = ::dup;
  auto fd_dup2 = ::dup2;
  auto fd_close = ::close;
  auto fd_fileno = ::fileno;
#endif
  const auto remove_file = defer([&] {
    std::error_code ec;
    std::filesystem::remove(log_file, ec);
  });
  {
    std::fflush(stderr);
    const int saved = fd_dup(2);
    require(saved >= 0, "stderr dup(2) failed");
    const auto close_saved = defer([&] { fd_close(saved); });
    std::FILE* out = tela::os::open_file_write(log_file);
    require(out != nullptr, "stderr capture open: " + log_file.string());
    const auto close_out = defer([&] { std::fclose(out); });
    require(fd_dup2(fd_fileno(out), 2) >= 0, "stderr dup2 failed");
    const auto restore_fd = defer([&] {
      std::fflush(stderr);
      fd_dup2(saved, 2);
    });
    fn();
  }
  std::ifstream in(log_file, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

inline std::filesystem::path scratch(const std::string& name) {
  const std::filesystem::path root = data_root();
  const std::filesystem::path dir = root.empty() ? (std::filesystem::temp_directory_path() / "tela-test") : (root / "tmp");
  std::filesystem::create_directories(dir);
  return dir / (std::to_string(tela::os::process_id()) + "-" + name);
}

inline std::filesystem::path disk_scratch(const std::string& name) {
  std::error_code ec;
  if (std::filesystem::is_directory("/var/tmp", ec)) {
    const std::filesystem::path dir = std::filesystem::path("/var/tmp/tela-test");
    std::filesystem::create_directories(dir, ec);
    if (!ec) return dir / (std::to_string(tela::os::process_id()) + "-" + name);
  }
  return scratch(name);
}

class TempDir {
 public:
  std::filesystem::path dir;

  explicit TempDir(std::string_view prefix = "tela_test", const std::filesystem::path& base_dir = {}) {
    static std::atomic<std::uint64_t> seq{0};
    const std::uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path root = base_dir.empty() ? std::filesystem::temp_directory_path() : base_dir;
    dir = root / (std::string(prefix) + "_" + std::to_string(tela::os::process_id()) + "_" + std::to_string(id));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    if (!dir.empty()) std::filesystem::remove_all(dir, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  const std::filesystem::path& path() const noexcept { return dir; }
  std::filesystem::path child(std::string_view name) const { return dir / name; }
};

class ScratchDir {
 public:
  std::filesystem::path dir;

  explicit ScratchDir(const std::string& suffix) {
    static std::atomic<std::uint64_t> seq{0};
    const std::uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    dir = scratch(suffix + "-" + std::to_string(id));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
  }
  ~ScratchDir() noexcept {
    std::error_code ec;
    if (!dir.empty()) std::filesystem::remove_all(dir, ec);
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;

  const std::filesystem::path& path() const noexcept { return dir; }
  std::filesystem::path child(std::string_view name) const { return dir / name; }
};

inline std::filesystem::path checkpoint() {
  if (const std::string env = tela::os::env_var("H3_CHECKPOINT"); !env.empty()) {
    const std::filesystem::path file(env);
    if (!std::filesystem::exists(file)) throw Skip{"no checkpoint at " + file.string()};
    return file;
  }
  return model("diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors");
}

template <class Body>
int run(const char* name, Body&& body) {
  try {
    body();
    std::printf("%s ok\n", name);
    return 0;
  } catch (const Skip& skip) {
    std::printf("%s skipped: %s\n", name, skip.reason.c_str());
    return 77;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s FAILED: %s\n", name, error.what());
    return 1;
  }
}

}  // namespace check

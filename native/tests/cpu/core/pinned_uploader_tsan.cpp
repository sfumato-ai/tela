#include "common/test_support.h"
#include "core/os.h"
#include "core/pinned_uploader.h"

#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using check::EnvGuard;
using check::require;
using namespace tela;

constexpr std::size_t MiB = std::size_t(1) << 20;

std::byte pattern_byte(std::size_t idx) noexcept {
  return static_cast<std::byte>((idx * 131u + (idx >> 8) * 17u + 0x5Au) & 0xFFu);
}

void write_fixture(const std::filesystem::path& path, std::size_t bytes) {
  std::vector<std::byte> buf(bytes);
  for (std::size_t i = 0; i < bytes; ++i) buf[i] = pattern_byte(i);
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "open fixture file");
  const std::size_t written = std::fwrite(buf.data(), 1, buf.size(), fp);
  const int closed = std::fclose(fp);
  require(written == buf.size() && closed == 0, "write fixture file");
}

void test_default_io_threads_and_budget_caps() {
  const int def_t = PinnedUploader::default_io_threads();
  require(def_t >= 2 && def_t <= 8, "default_io_threads bounded in [2, 8]");
  PinnedUploader auto_up("tsan_auto", std::size_t(1) << 20);
  require(auto_up.threads() == PinnedUploader::default_io_threads(std::size_t(1) << 20),
          "default ctor uses default_io_threads(slot_bytes)");
  PinnedUploader explicit_up("tsan_explicit", std::size_t(1) << 20, 3);
  require(explicit_up.threads() == 3, "explicit thread count preserved");

  {
    EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");
    os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
    require(PinnedUploader::default_io_threads() == 2, "0 pin headroom caps default_io_threads to 2");
  }
  {
    os::ScopedRamBudget cap_128m(128 * MiB);
    require(PinnedUploader::default_io_threads() == 2, "tight 128 MiB ram budget caps default_io_threads to 2");
  }
}

void test_mt_unaligned_eof_direct_and_exception_unwind() {
  constexpr std::size_t k_file_bytes = 5 * MiB + 137;
  const auto path = check::scratch("pinned_uploader_tsan_fixture.bin");
  write_fixture(path, k_file_bytes);

  struct RemoveGuard {
    std::filesystem::path p;
    ~RemoveGuard() noexcept {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{path};

  os::MappedFile mf(path);
  PinnedUploader uploader("tsan_mt", std::size_t(2) << 20);
  require(uploader.threads() >= 2 && uploader.threads() <= 8, "MT uploader threads in [2, 8]");

  constexpr int k_callers = 8;
  std::barrier start_phase1(k_callers);
  std::barrier start_phase2(k_callers);
  std::atomic<int> failures{0};
  std::atomic<int> caught_errors{0};
  std::vector<std::thread> callers;
  callers.reserve(k_callers);

  for (int c = 0; c < k_callers; ++c) {
    callers.emplace_back([&, c] {
      try {
        start_phase1.arrive_and_wait();
        for (int iter = 0; iter < 3; ++iter) {
          if (iter == 0 && c == 0) mf.advise_dontneed();
          const std::size_t tail_off = ((static_cast<std::size_t>(c) * 4099u + static_cast<std::size_t>(iter) * 173u) %
                                        (1 * MiB));
          const std::size_t tail_len = k_file_bytes - tail_off;
          std::vector<std::byte> got(tail_len);
          const std::size_t split = tail_len / 2 + 19;
          const HostCopy batch[2] = {
              {got.data(), ByteSource{nullptr, split, &mf, tail_off}},
              {got.data() + split, ByteSource{nullptr, tail_len - split, &mf, tail_off + split}},
          };
          uploader.read_host_batch(batch);
          for (std::size_t i = 0; i < tail_len; ++i) {
            if (got[i] != pattern_byte(tail_off + i)) {
              failures.fetch_add(1, std::memory_order_relaxed);
              break;
            }
          }
        }

        start_phase2.arrive_and_wait();
        for (int iter = 0; iter < 4; ++iter) {
          if ((c & 1) == 0) {
            bool threw = false;
            try {
              std::vector<std::byte> scratch(512 * 1024);
              const HostCopy bad{scratch.data(), ByteSource{nullptr, scratch.size(), &mf, k_file_bytes + 8192}};
              uploader.read_host_batch(std::span<const HostCopy>(&bad, 1));
            } catch (const std::exception&) {
              threw = true;
            }
            if (threw) caught_errors.fetch_add(1, std::memory_order_relaxed);
            else failures.fetch_add(1, std::memory_order_relaxed);
            uploader.release_staging();
          } else {
            constexpr std::size_t k_sub_off = 4096 + 77;
            constexpr std::size_t k_sub_len = k_file_bytes - k_sub_off;
            std::vector<std::byte> got(k_sub_len);
            uploader.read_host(got.data(), ByteSource{nullptr, k_sub_len, &mf, k_sub_off});
            if (got.front() != pattern_byte(k_sub_off) || got.back() != pattern_byte(k_file_bytes - 1)) {
              failures.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& t : callers) t.join();
  require(failures.load() == 0, "concurrent unaligned EOF + exception unwind passed with 0 errors");
  require(caught_errors.load() == (k_callers / 2) * 4, "every injected bad read threw cleanly");

  mf.advise_dontneed();
  std::vector<std::byte> final_buf(k_file_bytes);
  uploader.read_host(final_buf.data(), ByteSource{nullptr, k_file_bytes, &mf, 0});
  for (std::size_t i = 0; i < k_file_bytes; ++i) {
    require(final_buf[i] == pattern_byte(i), "post-unwind full-file EOF parity exact");
  }
}

}  // namespace

int main() {
  return check::run("pinned_uploader_tsan", [] {
    test_default_io_threads_and_budget_caps();
    test_mt_unaligned_eof_direct_and_exception_unwind();
  });
}

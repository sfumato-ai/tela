#include "common/test_support.h"
#include "core/capacity.h"
#include "core/os.h"
#include "core/perf.h"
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

void test_staging_ring_plan_and_retry_logic() {
  require(PinnedUploader::k_ring_slots == 4, "4-slot pipelined staging ring");
  require(PinnedUploader::k_default_slot_bytes == 32 * MiB, "32 MiB default slot");
  require(PinnedUploader::align_slot_bytes(0) == 32 * MiB, "align_slot_bytes(0) uses default");
  require(PinnedUploader::align_slot_bytes(5000) == 8192, "align_slot_bytes rounds to 4 KiB");
  require(PinnedUploader::slot_alloc_bytes(32 * MiB) == 32 * MiB + 2 * 4096, "slot_alloc_bytes adds direct guard");
  require(PinnedUploader::staging_pin_bytes() == 4 * (32 * MiB + 2 * 4096), "default staging_pin_bytes exact");

  const auto opts32 = PinnedUploader::plan_staging_options(32 * MiB);
  require(opts32.size() == 5u, "32 MiB staging ladder has 5 strictly decreasing options");
  require(opts32[0].slots == 4 && opts32[0].slot_bytes == 32 * MiB, "step 0: 4x32 MiB");
  require(opts32[1].slots == 4 && opts32[1].slot_bytes == 16 * MiB, "step 1: 4x16 MiB");
  require(opts32[2].slots == 4 && opts32[2].slot_bytes == 8 * MiB, "step 2: 4x8 MiB");
  require(opts32[3].slots == 4 && opts32[3].slot_bytes == 4 * MiB, "step 3: 4x4 MiB");
  require(opts32[4].slots == 2 && opts32[4].slot_bytes == 4 * MiB, "step 4: 2x4 MiB");
  for (std::size_t i = 1; i < opts32.size(); ++i) {
    require(PinnedUploader::staging_pin_bytes(opts32[i].slot_bytes, opts32[i].slots) <
                PinnedUploader::staging_pin_bytes(opts32[i - 1].slot_bytes, opts32[i - 1].slots),
            "staging options strictly decrease in pinned bytes");
  }

  const auto opts2 = PinnedUploader::plan_staging_options(2 * MiB);
  require(opts2.size() == 2u && opts2[0].slots == 4 && opts2[0].slot_bytes == 2 * MiB && opts2[1].slots == 2 &&
              opts2[1].slot_bytes == 2 * MiB,
          "small requested slot_bytes never upscales above request");

  constexpr std::size_t k_min_ring = 8 * MiB;
  const PinnedUploader::PinRetryState base{100 * MiB, 200 * MiB, 0, 512 * MiB};
  require(!PinnedUploader::should_retry_pin(base, base, k_min_ring),
          "no retry when pin, ram, budget, and pin_limit are unchanged");
  require(!PinnedUploader::should_retry_pin({96 * MiB, 200 * MiB, 0, 512 * MiB}, base, k_min_ring),
          "no retry when freed pin < min_ring");
  require(PinnedUploader::should_retry_pin({92 * MiB, 200 * MiB, 0, 512 * MiB}, base, k_min_ring),
          "retry immediately when freed pin >= min_ring");
  require(PinnedUploader::should_retry_pin({100 * MiB, 192 * MiB, 0, 512 * MiB}, base, k_min_ring),
          "retry immediately when freed ram >= min_ring");
  require(PinnedUploader::should_retry_pin({100 * MiB, 200 * MiB, 64 * MiB, 512 * MiB}, base, k_min_ring),
          "retry immediately when ram budget changes");
  require(PinnedUploader::should_retry_pin({100 * MiB, 200 * MiB, 0, 1024 * MiB}, base, k_min_ring),
          "retry immediately when pin_limit changes");
  require(!PinnedUploader::should_retry_pin({0, 0, 0, 512 * MiB}, {4 * MiB, 4 * MiB, 0, 512 * MiB}, k_min_ring),
          "safe against underflow when last_fail < min_ring");

  {
    EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");
    os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
    perf::state().reset();
    PinnedUploader zero_pin("tsan_zero_pin");
    require(!zero_pin.ready() && zero_pin.active_slots() == 0 && zero_pin.active_slot_bytes() == 0 &&
                zero_pin.pinned_bytes() == 0,
            "fresh uploader has 0 active slots and 0 pinned bytes");
    require(!zero_pin.prepare_gpu() && !zero_pin.ready() && zero_pin.pinned_bytes() == 0,
            "prepare_gpu returns false cleanly under 0 pin limit");
    require(!zero_pin.prepare_gpu(), "repeat prepare_gpu stays fast-path false when unchanged");
    require(perf::state().snapshot().note_count("uploader_unpinned") == 1u,
            "uploader_unpinned perf note latched once across repeated calls");
  }
}

void test_mt_parallel_direct_large_chunks() {
  constexpr std::size_t k_large_bytes = 17 * MiB + 313;
  const auto path = check::scratch("pinned_uploader_parallel_direct.bin");
  write_fixture(path, k_large_bytes);

  struct RemoveGuard {
    std::filesystem::path p;
    ~RemoveGuard() noexcept {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{path};

  os::MappedFile mf(path);
  mf.advise_dontneed();
  PinnedUploader uploader("tsan_parallel_direct", 16 * MiB, 4);
  require(uploader.threads() == 4, "4-thread direct uploader");

  std::vector<std::byte> full(k_large_bytes);
  uploader.read_host(full.data(), ByteSource{nullptr, k_large_bytes, &mf, 0});
  for (std::size_t i = 0; i < k_large_bytes; ++i) {
    require(full[i] == pattern_byte(i), "17 MiB + 313B parallel direct full read bit-exact");
  }

  mf.advise_dontneed();
  constexpr std::size_t k_off = 4096 + 91;
  constexpr std::size_t k_len = k_large_bytes - k_off;
  std::vector<std::byte> unaligned(k_len);
  uploader.read_host(unaligned.data(), ByteSource{nullptr, k_len, &mf, k_off});
  for (std::size_t i = 0; i < k_len; ++i) {
    require(unaligned[i] == pattern_byte(k_off + i), "17 MiB unaligned parallel direct read bit-exact");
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

void test_readahead_planner_and_lifecycle() {
  constexpr std::size_t k_piece = 400 * MiB;
  require(PinnedUploader::plan_ra_slots(0, 10, 32768 * MiB, 1024 * MiB) == 0,
          "0 piece bytes disables readahead");
  require(PinnedUploader::plan_ra_slots(k_piece, 1, 32768 * MiB, 1024 * MiB) == 0,
          "single piece disables readahead");
  require(PinnedUploader::plan_ra_slots(k_piece, 10, 1024 * MiB, 1024 * MiB) == 0,
          "zero usable RAM disables readahead");
  require(PinnedUploader::plan_ra_slots(k_piece, 10, 810 * MiB, 0) == 2,
          "tight RAM scales down to 2 readahead slots");
  require(PinnedUploader::plan_ra_slots(k_piece, 10, 40960 * MiB, 2048 * MiB) ==
              PinnedUploader::k_max_readahead_slots,
          "plenty of RAM caps at k_max_readahead_slots");
  require(PinnedUploader::plan_ra_slots(k_piece, 5, 40960 * MiB, 2048 * MiB) == 5,
          "piece count caps readahead slots");
  require(PinnedUploader::plan_ra_slots(k_piece, 10, 40960 * MiB, 2048 * MiB, 2860 * MiB) == 2,
          "ram ledger cap bounds readahead slots");
  require(PinnedUploader::plan_ra_slots(k_piece, 10, 40960 * MiB, 2048 * MiB, std::size_t{0}) == 0,
          "exhausted ram ledger cap disables readahead");

  check::TempDir dir("pinned_uploader_readahead");
  const auto path = dir.path() / "fixture_ra.bin";
  constexpr std::size_t k_piece_bytes = 2 * MiB + 137;
  constexpr int k_pieces = 6;
  write_fixture(path, k_piece_bytes * k_pieces);
  const os::MappedFile mf(path);

  Pieces pieces_full{};
  pieces_full.slot_bytes = k_piece_bytes;
  for (int p = 0; p < k_pieces; ++p) {
    const std::size_t off = static_cast<std::size_t>(p) * k_piece_bytes;
    pieces_full.copies.push_back({Copy{mf.data() + off, 0, k_piece_bytes, &mf}});
  }
  Pieces pieces_small{};
  pieces_small.slot_bytes = k_piece_bytes;
  for (int p = 0; p < 3; ++p) {
    const std::size_t off = static_cast<std::size_t>(p) * k_piece_bytes;
    pieces_small.copies.push_back({Copy{mf.data() + off, 0, k_piece_bytes, &mf}});
  }

  auto ram_owned = []() noexcept -> std::size_t {
    const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0});
    return lim ? lim->account.owned_bytes : 0;
  };

  PinnedUploader uploader("tsan_readahead", 1 * MiB, 4);
  const std::size_t ram_base = ram_owned();
  {
    PinnedUploader::ReadaheadGuard guard(&uploader, &pieces_full);
    require(uploader.readahead_slots() == k_pieces, "readahead activated with all 6 slots");
  }
  require(uploader.readahead_slots() == 0, "ReadaheadGuard stops readahead cleanly on scope exit");
  const std::size_t ram_6 = ram_owned();
  require(ram_6 >= ram_base + static_cast<std::size_t>(k_pieces) * k_piece_bytes,
          "readahead slots accounted in RAM ledger");
  {
    PinnedUploader::ReadaheadGuard guard(&uploader, &pieces_small);
    require(uploader.readahead_slots() == 3, "readahead trims excess slots when piece count shrinks");
  }
  const std::size_t ram_3 = ram_owned();
  require(ram_3 < ram_6, "shrinking target_slots trims excess ra_slots_ RAM");

  Pieces pieces_large2{};
  constexpr std::size_t k_large_bytes = 5 * MiB;
  pieces_large2.slot_bytes = k_large_bytes;
  for (int p = 0; p < 2; ++p) {
    pieces_large2.copies.push_back({Copy{mf.data() + static_cast<std::size_t>(p) * k_large_bytes, 0, k_large_bytes, &mf}});
  }
  Pieces pieces_small6{};
  constexpr std::size_t k_small_bytes = std::size_t(512) << 10;
  pieces_small6.slot_bytes = k_small_bytes;
  for (int p = 0; p < 6; ++p) {
    pieces_small6.copies.push_back({Copy{mf.data() + static_cast<std::size_t>(p) * k_small_bytes, 0, k_small_bytes, &mf}});
  }
  {
    PinnedUploader::ReadaheadGuard guard(&uploader, &pieces_large2);
    require(uploader.readahead_slots() == 2, "large 2-piece readahead activated");
  }
  const std::size_t ram_large2 = ram_owned();
  {
    PinnedUploader::ReadaheadGuard guard(&uploader, &pieces_small6);
    require(uploader.readahead_slots() == 6, "growing from 2 large to 6 small pieces activates all 6 slots");
  }
  const std::size_t ram_small6 = ram_owned();
  require(ram_small6 < ram_large2,
          "growing slot count for smaller pieces rebuilds to smaller slots instead of overshooting with oversized slots");

  Pieces pieces_single{};
  pieces_single.slot_bytes = k_piece_bytes;
  pieces_single.copies.push_back({Copy{mf.data(), 0, k_piece_bytes, &mf}});
  uploader.start_readahead(pieces_single);
  require(uploader.readahead_slots() == 0 && ram_owned() == ram_base,
          "<2-piece start_readahead clears stale readahead slots");

  {
    PinnedUploader::ReadaheadGuard guard(&uploader, &pieces_small6);
    require(uploader.readahead_slots() == 6, "re-arm readahead before host-only clear test");
  }
  Pieces pieces_host_only{};
  pieces_host_only.slot_bytes = k_small_bytes;
  pieces_host_only.copies.push_back({Copy{mf.data(), 0, k_small_bytes, nullptr}});
  pieces_host_only.copies.push_back({Copy{mf.data() + k_small_bytes, 0, k_small_bytes, nullptr}});
  uploader.start_readahead(pieces_host_only);
  require(uploader.readahead_slots() == 0 && ram_owned() == ram_base,
          "zero-Tier2 start_readahead clears stale readahead slots");

  uploader.release_gpu();
  require(uploader.readahead_slots() == 0 && ram_owned() == ram_base,
          "release_gpu reclaims 100% of readahead RAM ledger");

  constexpr int k_threads = 4;
  std::barrier sync_point(k_threads);
  std::atomic<bool> failed{false};
  std::vector<std::thread> racers;
  racers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    racers.emplace_back([&, t] {
      try {
        sync_point.arrive_and_wait();
        std::vector<std::byte> read_dst(64 * 1024);
        for (int it = 0; it < 20; ++it) {
          switch ((t + it) & 3) {
            case 0:
              uploader.start_readahead((it & 1) ? pieces_full : pieces_small);
              break;
            case 1:
              uploader.stop_readahead();
              break;
            case 2:
              if (it & 1) uploader.release_gpu();
              else uploader.release_staging();
              break;
            default:
              uploader.read_host(read_dst.data(), ByteSource{mf.data() + 123, read_dst.size(), &mf, 123});
              for (std::size_t b = 0; b < read_dst.size(); b += 997) {
                if (read_dst[b] != pattern_byte(123 + b)) failed.store(true, std::memory_order_relaxed);
              }
              break;
          }
        }
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
      }
    });
  }
  for (auto& th : racers) th.join();
  require(!failed.load(), "concurrent start/stop/release_gpu/release_staging/read_host barrier stress clean");
  uploader.release_staging();
  require(uploader.readahead_slots() == 0 && ram_owned() == ram_base,
          "final release_staging leaves 0 readahead slots and 0 RAM leak");
}

}  // namespace

int main() {
  return check::run("pinned_uploader_tsan", [] {
    test_default_io_threads_and_budget_caps();
    test_staging_ring_plan_and_retry_logic();
    test_mt_parallel_direct_large_chunks();
    test_mt_unaligned_eof_direct_and_exception_unwind();
    test_readahead_planner_and_lifecycle();
  });
}

#include "common/test_support.h"

#include "core/perf.h"
#include "core/scope_guard.h"
#include "models/seedvr2/latents.h"

#include <atomic>
#include <barrier>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::require;
using check::TempDir;
using namespace tela;
using namespace tela::models::seedvr2;

std::size_t count_entries(const fs::path& dir) {
  std::size_t n = 0;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return 0;
  for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
    (void)entry;
    ++n;
  }
  return n;
}

void test_concurrent_latent_stores_tsan() {
  TempDir td("seedvr2_latents_tsan");
  const fs::path shared_spill_dir = td.dir / "spill";
  fs::create_directories(shared_spill_dir);

  constexpr int k_threads = 12;
  constexpr int C = 16, H = 4, W = 4;
  constexpr std::size_t hw = std::size_t(H) * W;
  constexpr std::size_t frame_elems = std::size_t(C) * hw;
  constexpr std::size_t frame_bytes = frame_elems * sizeof(float);
  constexpr int k_frames = 8;

  perf::RunScope perf_scope;
  std::atomic<bool> cancel_flag{false};
  std::atomic<int> failures{0};
  std::barrier start_gate(k_threads);

  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    workers.emplace_back([&, tid] {
      try {
        start_gate.arrive_and_wait();
        const std::size_t ram_cap = (tid % 2 == 0) ? (frame_bytes * 2) : 0u;
        LatentStore store(C, H, W, ram_cap, shared_spill_dir);
        std::vector<float> frame(frame_elems);
        for (int f = 0; f < k_frames; ++f) {
          throw_if_cancelled(&cancel_flag);
          for (std::size_t i = 0; i < frame_elems; ++i) {
            frame[i] = static_cast<float>(tid * 10000 + f * 256 + int(i));
          }
          store.append_frame_chw(frame.data());
        }
        if (!store.is_spilled() || store.frame_count() != k_frames) {
          failures.fetch_add(1, std::memory_order_relaxed);
          return;
        }
        std::vector<float> chunk(std::size_t(C) * 4 * hw);
        store.read_chunk_cthw(2, 4, chunk.data());
        for (int fi = 0; fi < 4; ++fi) {
          const int f = 2 + fi;
          for (int c = 0; c < C; ++c) {
            const float* got = chunk.data() + (std::size_t(c) * 4 + fi) * hw;
            for (std::size_t p = 0; p < hw; ++p) {
              const float expected = static_cast<float>(tid * 10000 + f * 256 + int(std::size_t(c) * hw + p));
              if (got[p] != expected) {
                failures.fetch_add(1, std::memory_order_relaxed);
                return;
              }
            }
          }
        }
        store.clear();
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& w : workers) w.join();

  require(failures.load(std::memory_order_acquire) == 0, "all 12 concurrent LatentStore threads succeeded");
  require(perf::state().snapshot().note_count("seedvr2_latent_spilled") == 1,
          "concurrent spills latched perf note exactly once");
  require(count_entries(shared_spill_dir) == 0, "0 leftover spill files after concurrent clear");
}

}

int main() {
  return check::run("seedvr2_latents_tsan", [] { test_concurrent_latent_stores_tsan(); });
}

#include "common/test_support.h"
#include "models/qwen35/prepack_feeder.h"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using check::require;
using namespace tela::qwen35::detail;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

void test_pick_stream_mode() {
  const StreamBudgetInput base{
      .total_layer_bytes = 18 * GiB,
      .max_layer_bytes = 300 * MiB,
      .final_norm_bytes = 1 * MiB,
      .usable_vram_bytes = 20 * GiB,
      .loaded_layers = 64,
      .can_double_pin_host = true,
  };
  require(pick_stream_mode(base) == StreamMode::resident, "all layers fit -> resident");

  StreamBudgetInput db = base;
  db.usable_vram_bytes = 8 * GiB;
  require(pick_stream_mode(db) == StreamMode::async_double_buffer,
          "fits 2 slots + double pin -> async_double_buffer");

  StreamBudgetInput exact_db = base;
  exact_db.usable_vram_bytes = 601 * MiB;
  require(pick_stream_mode(exact_db) == StreamMode::async_double_buffer,
          "exact 2*max_layer + final_norm fits -> async_double_buffer");

  StreamBudgetInput tight_vram = base;
  tight_vram.usable_vram_bytes = 600 * MiB;
  require(pick_stream_mode(tight_vram) == StreamMode::sync_single_slot,
          "1 MiB below 2-slot need -> sync_single_slot");

  StreamBudgetInput no_pin = db;
  no_pin.can_double_pin_host = false;
  require(pick_stream_mode(no_pin) == StreamMode::sync_single_slot,
          "single host pin -> sync_single_slot");

  StreamBudgetInput one_layer = db;
  one_layer.loaded_layers = 1;
  require(pick_stream_mode(one_layer) == StreamMode::sync_single_slot,
          "single layer -> sync_single_slot");
}

void test_prepack_feeder_overlap_and_data_integrity() {
  constexpr int k_layers = 16;
  constexpr std::size_t k_slot_bytes = 4096;
  std::array<std::vector<std::byte>, 2> bufs = {
      std::vector<std::byte>(k_slot_bytes, std::byte{0}),
      std::vector<std::byte>(k_slot_bytes, std::byte{0}),
  };

  auto expected_byte = [](int layer, std::size_t idx) -> std::byte {
    return static_cast<std::byte>(((static_cast<std::size_t>(layer) * 37u) ^ (idx * 131u) ^ 0xA5u) & 0xFFu);
  };

  std::atomic<int> produced{0};
  PrepackFeeder feeder(
      k_layers, {bufs[0].data(), bufs[1].data()},
      [&](int layer, std::byte* dst) {
        for (std::size_t i = 0; i < k_slot_bytes; ++i) dst[i] = expected_byte(layer, i);
        produced.fetch_add(1, std::memory_order_relaxed);
      });

  for (int l = 0; l < k_layers; ++l) {
    std::byte* ptr = feeder.acquire_packed(l);
    require(ptr == bufs[static_cast<std::size_t>(l & 1)].data(), "slot alternates evenly");
    for (std::size_t i = 0; i < k_slot_bytes; ++i) {
      require(ptr[i] == expected_byte(l, i), "packed byte intact before release");
    }
    feeder.release_host_slot(l & 1);
  }
  feeder.stop();
  require(produced.load() == k_layers, "all layers packed exactly once");
}

void test_prepack_feeder_cancel_and_exception_unwind() {
  {
    std::array<std::vector<std::byte>, 2> bufs = {
        std::vector<std::byte>(256, std::byte{0}),
        std::vector<std::byte>(256, std::byte{0}),
    };
    std::atomic<bool> cancel{false};
    std::barrier mid_flight(2);
    PrepackFeeder feeder(
        8, {bufs[0].data(), bufs[1].data()},
        [&](int layer, std::byte* dst) {
          std::memset(dst, layer + 1, 256);
          if (layer == 1) {
            mid_flight.arrive_and_wait();
          }
        },
        &cancel);
    std::byte* p0 = feeder.acquire_packed(0);
    require(p0[0] == std::byte{1}, "layer 0 packed cleanly before mid-flight cancel");
    cancel.store(true, std::memory_order_release);
    mid_flight.arrive_and_wait();
    feeder.stop();
  }

  {
    std::array<std::vector<std::byte>, 2> bufs = {
        std::vector<std::byte>(256, std::byte{0}),
        std::vector<std::byte>(256, std::byte{0}),
    };
    PrepackFeeder feeder(
        8, {bufs[0].data(), bufs[1].data()},
        [](int layer, std::byte* dst) {
          if (layer == 3) throw std::runtime_error("injected_stage_error_layer3");
          std::memset(dst, layer + 1, 256);
        });
    for (int l = 0; l < 3; ++l) {
      std::byte* p = feeder.acquire_packed(l);
      require(p[0] == static_cast<std::byte>(l + 1), "layers 0..2 intact before layer 3 error");
      feeder.release_host_slot(l & 1);
    }
    bool caught = false;
    try {
      (void)feeder.acquire_packed(3);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()).find("injected_stage_error_layer3") != std::string::npos;
    }
    require(caught, "stage_fn exception propagated cleanly on acquire_packed(3)");
    feeder.stop();
  }
}

void test_prepack_feeder_concurrent_mt() {
  constexpr int k_workers = 8;
  std::barrier start_gate(k_workers);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(k_workers);

  for (int w = 0; w < k_workers; ++w) {
    threads.emplace_back([&, w] {
      try {
        start_gate.arrive_and_wait();
        std::array<std::vector<std::byte>, 2> bufs = {
            std::vector<std::byte>(512, std::byte{0}),
            std::vector<std::byte>(512, std::byte{0}),
        };
        for (int pass = 0; pass < 4; ++pass) {
          PrepackFeeder feeder(
              10, {bufs[0].data(), bufs[1].data()},
              [w, pass](int layer, std::byte* dst) {
                const auto val = static_cast<std::byte>((w * 17 + pass * 7 + layer) & 0xFF);
                std::memset(dst, static_cast<int>(val), 512);
              });
          for (int l = 0; l < 10; ++l) {
            std::byte* p = feeder.acquire_packed(l);
            const auto want = static_cast<std::byte>((w * 17 + pass * 7 + l) & 0xFF);
            if (p[0] != want || p[511] != want) failures.fetch_add(1, std::memory_order_relaxed);
            feeder.release_host_slot(l & 1);
          }
          feeder.stop();
        }
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& t : threads) t.join();
  require(failures.load() == 0, "8-thread concurrent PrepackFeeder stress passed with 0 races");
}

}  // namespace

int main() {
  return check::run("qwen35_prepack_feeder_tsan", [] {
    test_pick_stream_mode();
    test_prepack_feeder_overlap_and_data_integrity();
    test_prepack_feeder_cancel_and_exception_unwind();
    test_prepack_feeder_concurrent_mt();
  });
}

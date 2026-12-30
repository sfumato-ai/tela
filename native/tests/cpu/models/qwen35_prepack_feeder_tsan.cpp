#include "common/test_support.h"
#include "models/qwen35/prepack_feeder.h"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

  StreamBudgetInput zero_layers = db;
  zero_layers.loaded_layers = 0;
  require(pick_stream_mode(zero_layers) == StreamMode::sync_single_slot,
          "zero layers when resident does not fit -> sync_single_slot");

  StreamBudgetInput zero_vram = db;
  zero_vram.usable_vram_bytes = 0;
  require(pick_stream_mode(zero_vram) == StreamMode::sync_single_slot,
          "usable_vram_bytes == 0 -> sync_single_slot");

  constexpr std::size_t k_max_sz = std::numeric_limits<std::size_t>::max();
  const StreamBudgetInput overflow_resident{
      .total_layer_bytes = k_max_sz,
      .max_layer_bytes = 300 * MiB,
      .final_norm_bytes = 4096,
      .usable_vram_bytes = k_max_sz - 1,
      .loaded_layers = 64,
      .can_double_pin_host = false,
  };
  require(pick_stream_mode(overflow_resident) == StreamMode::sync_single_slot,
          "resident sat_add overflow must not wrap into resident");

  const StreamBudgetInput overflow_double{
      .total_layer_bytes = k_max_sz,
      .max_layer_bytes = (k_max_sz / 2) + 1024,
      .final_norm_bytes = 4096,
      .usable_vram_bytes = k_max_sz - 1,
      .loaded_layers = 64,
      .can_double_pin_host = true,
  };
  require(pick_stream_mode(overflow_double) == StreamMode::sync_single_slot,
          "double_need sat_add overflow must not wrap into async_double_buffer");
}

void test_prepack_feeder_bounds_and_release_guards() {
  std::array<std::vector<std::byte>, 2> bufs = {
      std::vector<std::byte>(64, std::byte{0}),
      std::vector<std::byte>(64, std::byte{0}),
  };
  auto noop_stage = [](int, std::byte*) {};

  auto expect_invalid_arg = [](auto&& fn, const char* label) {
    bool caught = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      caught = true;
    }
    require(caught, label);
  };
  auto expect_out_of_range = [](auto&& fn, const char* label) {
    bool caught = false;
    try {
      fn();
    } catch (const std::out_of_range&) {
      caught = true;
    }
    require(caught, label);
  };

  expect_invalid_arg([&] { PrepackFeeder f(-1, {bufs[0].data(), bufs[1].data()}, noop_stage); },
                     "layer_count < 0 throws invalid_argument");
  expect_invalid_arg([&] { PrepackFeeder f(2, {nullptr, bufs[1].data()}, noop_stage); },
                     "null slot 0 throws invalid_argument");
  expect_invalid_arg([&] { PrepackFeeder f(2, {bufs[0].data(), nullptr}, noop_stage); },
                     "null slot 1 throws invalid_argument");
  expect_invalid_arg([&] { PrepackFeeder f(2, {bufs[0].data(), bufs[1].data()}, PrepackFeeder::StageFn{}); },
                     "empty StageFn throws invalid_argument");

  {
    PrepackFeeder empty(0, {bufs[0].data(), bufs[1].data()}, noop_stage);
    expect_out_of_range([&] { (void)empty.acquire_packed(0); }, "layer_count == 0 acquire_packed(0) throws");
    empty.release_host_slot(0);
    empty.stop();
  }

  {
    PrepackFeeder feeder(4, {bufs[0].data(), bufs[1].data()},
                         [](int layer, std::byte* dst) { std::memset(dst, layer + 1, 64); });
    expect_out_of_range([&] { (void)feeder.acquire_packed(-1); }, "acquire_packed(-1) throws out_of_range");
    expect_out_of_range([&] { (void)feeder.acquire_packed(4); }, "acquire_packed(layer_count) throws out_of_range");
    std::byte* p0 = feeder.acquire_packed(0);
    require(p0[0] == std::byte{1}, "layer 0 valid after out-of-range checks");
    feeder.release_host_slot(0);
    feeder.release_host_slot(0);
    feeder.stop();
  }

  {
    std::barrier entered_layer1(2);
    std::barrier resume_layer1(2);
    PrepackFeeder feeder(4, {bufs[0].data(), bufs[1].data()}, [&](int layer, std::byte* dst) {
      if (layer == 1) {
        entered_layer1.arrive_and_wait();
        resume_layer1.arrive_and_wait();
      }
      std::memset(dst, layer + 1, 64);
    });
    entered_layer1.arrive_and_wait();
    feeder.release_host_slot(1);
    resume_layer1.arrive_and_wait();
    for (int l = 0; l < 4; ++l) {
      std::byte* p = feeder.acquire_packed(l);
      require(p[0] == static_cast<std::byte>(l + 1), "release during packing did not corrupt slot");
      feeder.release_host_slot(l & 1);
    }
    feeder.stop();
  }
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
    std::barrier entered_layer1(2);
    std::barrier resume_layer1(2);
    PrepackFeeder feeder(
        8, {bufs[0].data(), bufs[1].data()},
        [&](int layer, std::byte* dst) {
          std::memset(dst, layer + 1, 256);
          if (layer == 1) {
            entered_layer1.arrive_and_wait();
            resume_layer1.arrive_and_wait();
          }
        },
        &cancel);
    std::byte* p0 = feeder.acquire_packed(0);
    require(p0[0] == std::byte{1}, "layer 0 packed cleanly before mid-flight cancel");
    entered_layer1.arrive_and_wait();
    cancel.store(true, std::memory_order_release);
    resume_layer1.arrive_and_wait();
    feeder.release_host_slot(0);
    std::byte* p1 = feeder.acquire_packed(1);
    require(p1[0] == std::byte{2}, "in-flight layer 1 completes cleanly after mid-flight cancel");
    feeder.release_host_slot(1);
    bool caught_cancel = false;
    try {
      (void)feeder.acquire_packed(2);
    } catch (const std::runtime_error& e) {
      caught_cancel = std::string(e.what()).find("cancelled") != std::string::npos;
    }
    require(caught_cancel, "acquire_packed(2) throws cancelled after mid-flight cancel");
    feeder.stop();
  }

  {
    std::array<std::vector<std::byte>, 2> bufs = {
        std::vector<std::byte>(256, std::byte{0}),
        std::vector<std::byte>(256, std::byte{0}),
    };
    std::barrier layer3_entered(2);
    PrepackFeeder feeder(
        8, {bufs[0].data(), bufs[1].data()},
        [&](int layer, std::byte* dst) {
          if (layer == 3) {
            layer3_entered.arrive_and_wait();
            throw std::runtime_error("injected_stage_error_layer3");
          }
          std::memset(dst, layer + 1, 256);
        });
    for (int l = 0; l < 2; ++l) {
      std::byte* p = feeder.acquire_packed(l);
      require(p[0] == static_cast<std::byte>(l + 1), "layers 0..1 intact before layer 3 error");
      feeder.release_host_slot(l & 1);
    }
    layer3_entered.arrive_and_wait();
    std::byte* p2 = feeder.acquire_packed(2);
    require(p2[0] == std::byte{3}, "already-ready layer 2 returned cleanly even as layer 3 throws");
    feeder.release_host_slot(0);
    bool caught = false;
    try {
      (void)feeder.acquire_packed(3);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()).find("injected_stage_error_layer3") != std::string::npos;
    }
    require(caught, "stage_fn exception propagated cleanly on acquire_packed(3)");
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
    for (int l = 0; l < 2; ++l) {
      std::byte* p = feeder.acquire_packed(l);
      require(p[0] == static_cast<std::byte>(l + 1), "layers 0..1 intact");
      feeder.release_host_slot(l & 1);
    }
    bool caught_layer3 = false;
    try {
      (void)feeder.acquire_packed(3);
    } catch (const std::runtime_error& e) {
      caught_layer3 = std::string(e.what()).find("injected_stage_error_layer3") != std::string::npos;
    }
    require(caught_layer3, "acquire_packed(3) guarantees error_ is committed before acquire_packed(2)");
    std::byte* p2 = feeder.acquire_packed(2);
    require(p2[0] == std::byte{3}, "ready layer 2 still delivered cleanly when error_ is already set");
    feeder.release_host_slot(0);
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
    test_prepack_feeder_bounds_and_release_guards();
    test_prepack_feeder_overlap_and_data_integrity();
    test_prepack_feeder_cancel_and_exception_unwind();
    test_prepack_feeder_concurrent_mt();
  });
}

#include "common/test_support.h"
#include "engine/pipeline_types.h"
#include "models/common/observer.h"

#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::span<const tela::engine::Family> g_test_families{};

bool gazer_always_false() { return false; }

std::atomic<bool> g_dynamic_gazer{false};
bool gazer_dynamic() { return g_dynamic_gazer.load(std::memory_order_acquire); }

}  // namespace

namespace tela::engine {

std::span<const Family> families() { return g_test_families; }

}  // namespace tela::engine

namespace {

using namespace tela;
using check::require;

class RecordingObserver final : public model::StepObserver {
 public:
  std::vector<model::BlockEvent> blocks;
  std::vector<model::StepEvent> steps;
  model::StepAction next_action = model::StepAction::continue_;
  bool throw_on_block = false;
  bool throw_on_step = false;
  std::atomic<bool> cancelled{false};

  void on_block(const model::BlockEvent& event) override {
    blocks.push_back(event);
    if (throw_on_block) throw std::runtime_error("block_unwind_sentinel");
  }

  model::StepAction on_step_x0(const model::StepEvent& event) override {
    steps.push_back(event);
    if (throw_on_step) throw std::runtime_error("step_unwind_sentinel");
    return next_action;
  }

  bool should_cancel() const noexcept override { return cancelled.load(std::memory_order_acquire); }
};

void test_default_noop_and_actions() {
  model::StepObserver base;
  require(!base.should_cancel(), "default StepObserver::should_cancel must be false");
  base.on_block({.step = 1, .total_steps = 4, .block = 5, .total_blocks = 50});
  require(base.on_step_x0({}) == model::StepAction::continue_,
          "default StepObserver::on_step_x0 must return continue_");

  RecordingObserver observer;
  const float video_x0 = 1.f;
  const float audio_x0 = 2.f;
  const float video_xt = 3.f;
  const float audio_xt = 4.f;
  const float prev_v = 5.f;
  const float prev_a = 6.f;
  int stream_token = 7;

  const model::StepEvent event{
      .step = 2,
      .total_steps = 8,
      .video_x0 = &video_x0,
      .audio_x0 = &audio_x0,
      .video_xt = &video_xt,
      .audio_xt = &audio_xt,
      .prev_x0_video = &prev_v,
      .prev_x0_audio = &prev_a,
      .channels = 24,
      .video_t = 7,
      .video_h = 32,
      .video_w = 48,
      .audio_t = 16,
      .audio_channels = 64,
      .sigma = 0.5f,
      .sigma_audio = 0.25f,
      .step_ms = 12.5,
      .is_device = false,
      .audio_channels_last = true,
      .cuda_stream = &stream_token,
  };

  observer.next_action = model::StepAction::continue_;
  require(observer.on_step_x0(event) == model::StepAction::continue_, "continue_ action returned");
  observer.next_action = model::StepAction::early_stop;
  require(observer.on_step_x0(event) == model::StepAction::early_stop, "early_stop action returned");
  observer.next_action = model::StepAction::abort;
  require(observer.on_step_x0(event) == model::StepAction::abort, "abort action returned");

  require(observer.steps.size() == 3, "three step events recorded");
  const model::StepEvent& got = observer.steps.front();
  require(got.video_x0 == &video_x0 && got.audio_x0 == &audio_x0 && got.video_xt == &video_xt &&
              got.audio_xt == &audio_xt && got.prev_x0_video == &prev_v && got.prev_x0_audio == &prev_a &&
              got.channels == 24 && got.video_t == 7 && got.video_h == 32 && got.video_w == 48 &&
              got.audio_t == 16 && got.audio_channels == 64 && got.sigma == 0.5f && got.sigma_audio == 0.25f &&
              got.step_ms == 12.5 && !got.is_device && got.audio_channels_last && got.cuda_stream == &stream_token,
          "StepEvent POD fields preserved verbatim");
}

void test_window_observer_remapping_and_raii() {
  {
    model::StepObserver* slot = nullptr;
    {
      model::WindowObserver window(&slot, 12);
      require(slot == nullptr, "null inner must leave slot nullptr");
      require(!window.has_inner(), "null WindowObserver reports has_inner=false");
      require(!window.should_cancel(), "null WindowObserver should_cancel=false");
      window.set_active_unit(3);
      window.on_block({.step = 0, .total_steps = 4, .block = 5, .total_blocks = 50});
      require(window.on_step_x0({}) == model::StepAction::continue_, "null WindowObserver returns continue_");
    }
    require(slot == nullptr, "null slot stays nullptr after RAII exit");
  }

  RecordingObserver root;
  model::StepObserver* slot = &root;
  int stream_token = 42;
  const float x0_buf = 9.f;
  {
    model::WindowObserver window(&slot, 24);
    require(slot == &window, "RAII slot constructor installs WindowObserver");
    require(window.has_inner(), "WindowObserver tracks inner");

    window.set_active_unit(11);
    slot->on_block({.step = 1, .total_steps = 6, .block = 15, .total_blocks = 50, .cuda_stream = &stream_token});
    require(root.blocks.size() == 1, "block forwarded to inner observer");
    require(root.blocks[0].step == 11 && root.blocks[0].total_steps == 24 && root.blocks[0].block == 15 &&
                root.blocks[0].total_blocks == 50 && root.blocks[0].cuda_stream == &stream_token,
            "WindowObserver remaps step/total_steps and preserves block metadata");

    root.next_action = model::StepAction::early_stop;
    window.set_active_unit(17);
    const model::StepAction act = slot->on_step_x0({
        .step = 2,
        .total_steps = 6,
        .video_x0 = &x0_buf,
        .video_t = 5,
        .video_h = 16,
        .video_w = 24,
        .step_ms = 3.25,
        .is_device = false,
        .audio_channels_last = true,
        .cuda_stream = &stream_token,
    });
    require(act == model::StepAction::early_stop, "WindowObserver propagates StepAction::early_stop");
    require(root.steps.size() == 1 && root.steps[0].step == 17 && root.steps[0].total_steps == 24 &&
                root.steps[0].video_x0 == &x0_buf && root.steps[0].audio_channels_last &&
                root.steps[0].cuda_stream == &stream_token,
            "WindowObserver remaps StepEvent step/total_steps cleanly");

    root.cancelled.store(true, std::memory_order_release);
    require(slot->should_cancel(), "WindowObserver forwards should_cancel()");
    root.cancelled.store(false, std::memory_order_release);
    require(!slot->should_cancel(), "WindowObserver reflects cleared cancel flag");
  }
  require(slot == &root, "RAII destructor restores original observer pointer");

  root.throw_on_block = true;
  bool caught_block = false;
  try {
    model::WindowObserver window(&slot, 10);
    require(slot == &window, "slot installed before throw");
    slot->on_block({.block = 5, .total_blocks = 50});
  } catch (const std::runtime_error&) {
    caught_block = true;
  }
  require(caught_block && slot == &root, "RAII restores slot on on_block exception unwind");

  root.throw_on_block = false;
  root.throw_on_step = true;
  bool caught_step = false;
  try {
    model::WindowObserver window(&slot, 10);
    (void)slot->on_step_x0({});
  } catch (const std::runtime_error&) {
    caught_step = true;
  }
  require(caught_step && slot == &root, "RAII restores slot on on_step_x0 exception unwind");
}

void test_engine_gazer_dispatch_and_registry_hygiene() {
  g_test_families = {};
  require(!engine::codec_gazer_available(), "empty family list reports gazer unavailable");

  const engine::Family no_hook_families[] = {
      {.name = "alpha", .gazer_available = nullptr},
      {.name = "beta", .gazer_available = &gazer_always_false},
  };
  g_test_families = no_hook_families;
  require(!engine::codec_gazer_available(), "families with null/false gazer hooks report unavailable");

  const engine::Family dynamic_families[] = {
      {.name = "alpha", .gazer_available = nullptr},
      {.name = "beta", .gazer_available = &gazer_always_false},
      {.name = "gamma", .gazer_available = &gazer_dynamic},
  };
  g_test_families = dynamic_families;
  g_dynamic_gazer.store(false, std::memory_order_release);
  require(!engine::codec_gazer_available(), "dynamic gazer false reports unavailable");
  g_dynamic_gazer.store(true, std::memory_order_release);
  require(engine::codec_gazer_available(), "dynamic gazer true reports available");
  g_dynamic_gazer.store(false, std::memory_order_release);
  require(!engine::codec_gazer_available(), "dynamic gazer re-probes without stale cache");
  g_test_families = {};

#ifdef TELA_SOURCE_DIR
  const std::filesystem::path registry_path = std::filesystem::path(TELA_SOURCE_DIR) / "src/engine/registry.cpp";
  std::ifstream in(registry_path);
  require(bool(in), "failed to open src/engine/registry.cpp");
  std::ostringstream buf;
  buf << in.rdbuf();
  const std::string content = buf.str();
  require(content.find("codecopsd") == std::string::npos,
          "engine/registry.cpp must not include models/h3/codecopsd.h");
  require(content.find("has_codec_gazer") == std::string::npos,
          "engine/registry.cpp must not call has_codec_gazer() directly");
#endif
}

void test_tsan_concurrent_cancel_and_window_forwarding() {
  constexpr int k_poll_threads = 10;
  constexpr int k_total_threads = k_poll_threads + 2;
  constexpr int k_rounds = 64;

  for (int round = 0; round < k_rounds; ++round) {
    RecordingObserver root;
    model::StepObserver* slot = &root;
    model::WindowObserver window(&slot, 32);

    std::barrier phase_start(k_total_threads);
    std::atomic<int> active_pollers{0};
    std::atomic<int> observed_cancel{0};
    std::atomic<int> failures{0};

    std::vector<std::thread> threads;
    threads.reserve(k_total_threads);

    for (int i = 0; i < k_poll_threads; ++i) {
      threads.emplace_back([&, i] {
        phase_start.arrive_and_wait();
        active_pollers.fetch_add(1, std::memory_order_release);
        for (;;) {
          const bool cancelled = (i % 2 == 0) ? window.should_cancel() : root.should_cancel();
          if (cancelled) break;
          std::this_thread::yield();
        }
        observed_cancel.fetch_add(1, std::memory_order_relaxed);
      });
    }

    threads.emplace_back([&] {
      phase_start.arrive_and_wait();
      for (int unit = 0; unit < 8; ++unit) {
        window.set_active_unit(unit);
        window.on_block({.step = unit, .total_steps = 8, .block = (unit + 1) * 5, .total_blocks = 50});
        const model::StepAction action = window.on_step_x0({.step = unit, .total_steps = 8});
        if (action != model::StepAction::continue_) failures.fetch_add(1, std::memory_order_relaxed);
      }
      while (!window.should_cancel()) {
        std::this_thread::yield();
      }
    });

    threads.emplace_back([&] {
      phase_start.arrive_and_wait();
      while (active_pollers.load(std::memory_order_acquire) < k_poll_threads) {
        std::this_thread::yield();
      }
      root.cancelled.store(true, std::memory_order_release);
    });

    for (auto& thread : threads) thread.join();
    require(failures.load(std::memory_order_acquire) == 0, "concurrent cancel/WindowObserver race or visibility error");
    require(observed_cancel.load(std::memory_order_acquire) == k_poll_threads,
            "all polling threads must observe atomic cancel");
    require(root.blocks.size() == 8 && root.steps.size() == 8, "all WindowObserver callbacks delivered");
    require(root.blocks.back().step == 7 && root.blocks.back().total_steps == 32 &&
                root.steps.back().step == 7 && root.steps.back().total_steps == 32,
            "WindowObserver remapped final unit cleanly");
  }
  std::printf("PASS common_observer: %d rounds x %dT concurrent cancel + WindowObserver forwarding ok\n",
              k_rounds, k_total_threads);
}

}  // namespace

int main() {
  return check::run("common_observer", [] {
    test_default_noop_and_actions();
    test_window_observer_remapping_and_raii();
    test_engine_gazer_dispatch_and_registry_hygiene();
    test_tsan_concurrent_cancel_and_window_forwarding();
  });
}

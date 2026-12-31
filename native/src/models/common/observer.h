#pragma once

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace tela::model {

enum class StepAction : std::uint8_t {
  continue_,
  early_stop,
  abort,
};

struct CancelledError final : std::runtime_error {
  using std::runtime_error::runtime_error;
  explicit CancelledError() : std::runtime_error("cancelled") {}
};

struct BlockEvent {
  int step = 0;
  int total_steps = 0;
  int block = 0;
  int total_blocks = 0;
  void* cuda_stream = nullptr;
};
static_assert(std::is_trivially_copyable_v<BlockEvent>);

struct StepEvent {
  int step = 0;
  int total_steps = 0;
  const float* video_x0 = nullptr;
  const float* audio_x0 = nullptr;
  const float* video_xt = nullptr;
  const float* audio_xt = nullptr;
  const float* prev_x0_video = nullptr;
  const float* prev_x0_audio = nullptr;
  int channels = 0;
  int video_t = 0;
  int video_h = 0;
  int video_w = 0;
  int audio_t = 0;
  int audio_channels = 0;
  float sigma = 0.0f;
  float sigma_audio = 0.0f;
  double step_ms = 0.0;
  bool is_device = true;
  bool audio_channels_last = false;
  void* cuda_stream = nullptr;
};
static_assert(std::is_trivially_copyable_v<StepEvent>);

class StepObserver {
 public:
  virtual ~StepObserver() = default;
  virtual void on_block(const BlockEvent& event) { (void)event; }
  virtual StepAction on_step_x0(const StepEvent& event) {
    (void)event;
    return StepAction::continue_;
  }
  virtual bool should_cancel() const noexcept { return false; }
};

class WindowObserver final : public StepObserver {
 public:
  WindowObserver(StepObserver** slot, int total_units) noexcept
      : slot_(slot), inner_(slot ? *slot : nullptr), total_units_(total_units) {
    if (slot_ && inner_) *slot_ = this;
  }

  ~WindowObserver() noexcept override {
    if (slot_ && inner_) *slot_ = inner_;
  }

  WindowObserver(const WindowObserver&) = delete;
  WindowObserver& operator=(const WindowObserver&) = delete;

  void set_active_unit(int unit) noexcept { active_unit_ = unit; }
  bool has_inner() const noexcept { return inner_ != nullptr; }

  void on_block(const BlockEvent& event) override {
    if (!inner_) return;
    BlockEvent remapped = event;
    remapped.step = active_unit_;
    remapped.total_steps = total_units_;
    inner_->on_block(remapped);
  }

  StepAction on_step_x0(const StepEvent& event) override {
    if (!inner_) return StepAction::continue_;
    StepEvent remapped = event;
    remapped.step = active_unit_;
    remapped.total_steps = total_units_;
    return inner_->on_step_x0(remapped);
  }

  bool should_cancel() const noexcept override {
    return inner_ != nullptr && inner_->should_cancel();
  }

 private:
  StepObserver** slot_ = nullptr;
  StepObserver* inner_ = nullptr;
  int active_unit_ = 0;
  int total_units_ = 0;
};

}  // namespace tela::model

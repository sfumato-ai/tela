#pragma once

#include "serve.h"
#include "tela/engine.h"

#include <functional>
#include <memory>

namespace tela::cli {

class LivePreviewCapture {
 public:
  LivePreviewCapture(tela_engine* engine, std::function<void(PreviewUpdate)> sink);
  ~LivePreviewCapture() noexcept;
  LivePreviewCapture(const LivePreviewCapture&) = delete;
  LivePreviewCapture& operator=(const LivePreviewCapture&) = delete;
  LivePreviewCapture(LivePreviewCapture&&) = delete;
  LivePreviewCapture& operator=(LivePreviewCapture&&) = delete;

  void submit(const tela_progress_event& event) noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace tela::cli

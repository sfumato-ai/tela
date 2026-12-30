#pragma once

#include <cuda_runtime.h>

namespace seppia::cuda {

class CaptureModeScope {
 public:
  explicit CaptureModeScope(cudaStreamCaptureMode mode) noexcept : prev_(mode) {
    active_ = (cudaThreadExchangeStreamCaptureMode(&prev_) == cudaSuccess);
  }
  ~CaptureModeScope() noexcept {
    if (active_) (void)cudaThreadExchangeStreamCaptureMode(&prev_);
  }
  CaptureModeScope(const CaptureModeScope&) = delete;
  CaptureModeScope& operator=(const CaptureModeScope&) = delete;

 private:
  cudaStreamCaptureMode prev_{cudaStreamCaptureModeGlobal};
  bool active_ = false;
};

}  // namespace seppia::cuda

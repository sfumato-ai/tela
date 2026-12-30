#pragma once

#include "../../include/seppia/types.h"

#include <cuda_runtime.h>

#include <string>

namespace seppia::cuda {

inline void check(cudaError_t error, const char* expr, const char* file, int line) {
  if (error != cudaSuccess) {
    throw ::seppia::DeviceError(
        static_cast<int>(error), false,
        std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " +
            cudaGetErrorName(error) + ": " + cudaGetErrorString(error));
  }
}

}  // namespace seppia::cuda

#ifndef CUDA_CHECK
#define CUDA_CHECK(expr) ::seppia::cuda::check((expr), #expr, __FILE__, __LINE__)
#endif

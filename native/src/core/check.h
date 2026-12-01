#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace h3 {

inline void check(cudaError_t error, const char* expr, const char* file, int line) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " + cudaGetErrorString(error));
}

}

#define CUDA_CHECK(expr) ::h3::check((expr), #expr, __FILE__, __LINE__)

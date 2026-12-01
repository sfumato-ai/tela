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

namespace h3::gpu {

inline void sync_download(cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
inline void sync_setup(cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
inline void sync_diagnostic(cudaStream_t stream) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
inline void drain_teardown(cudaStream_t stream) noexcept {
  if (stream) cudaStreamSynchronize(stream);
}

}

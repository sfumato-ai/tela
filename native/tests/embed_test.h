#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "core/check.h"
#include "core/safetensors.h"

namespace embed_test {

using h3::Dtype;
using h3::TensorView;

inline std::vector<double> values(const TensorView& view) {
  std::size_t count = 1;
  for (const std::int64_t d : view.shape) count *= std::size_t(d);
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (view.dtype == Dtype::f64) std::memcpy(&out[i], view.data + i * 8, 8);
    if (view.dtype == Dtype::f32) {
      float v;
      std::memcpy(&v, view.data + i * 4, 4);
      out[i] = v;
    }
    if (view.dtype == Dtype::i32) {
      std::int32_t v;
      std::memcpy(&v, view.data + i * 4, 4);
      out[i] = v;
    }
    if (view.dtype == Dtype::f16) {
      __half v;
      std::memcpy(&v, view.data + i * 2, 2);
      out[i] = __half2float(v);
    }
    if (view.dtype == Dtype::bf16) {
      std::uint16_t bits;
      std::memcpy(&bits, view.data + i * 2, 2);
      out[i] = std::bit_cast<float>(std::uint32_t(bits) << 16);
    }
  }
  return out;
}

inline float scalar(const TensorView& view) { return float(values(view)[0]); }

template <class T>
struct Device {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit Device(std::size_t n) : count(n) { CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
  explicit Device(const TensorView& view) : Device(view.bytes / sizeof(T)) {
    CUDA_CHECK(cudaMemcpy(ptr, view.data, view.bytes, cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  std::vector<double> download(std::vector<unsigned char>& raw) const {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    const auto* bytes = reinterpret_cast<const unsigned char*>(host.data());
    raw.insert(raw.end(), bytes, bytes + count * sizeof(T));
    std::vector<double> out(count);
    for (std::size_t i = 0; i < count; ++i) {
      if constexpr (std::is_same_v<T, __nv_bfloat16>) out[i] = __bfloat162float(host[i]);
      else out[i] = host[i];
    }
    return out;
  }
};

inline double rel_l2(const std::vector<double>& got, const std::vector<double>& oracle) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i) {
    diff += (got[i] - oracle[i]) * (got[i] - oracle[i]);
    norm += oracle[i] * oracle[i];
  }
  return std::sqrt(diff / norm);
}

inline double max_abs(const std::vector<double>& got, const std::vector<double>& oracle) {
  double worst = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i) worst = std::fmax(worst, std::fabs(got[i] - oracle[i]));
  return worst;
}

}  // namespace embed_test

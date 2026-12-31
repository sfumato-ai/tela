#pragma once

#include "common/l0_harness.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::test::l0 {

inline void fill_wide_range(std::span<float> dst, std::uint64_t seed) {
  Rng rng(seed);
  const std::size_t n = dst.size();
  const std::size_t spike_stride = std::max<std::size_t>(1u, n / 17u);
  for (std::size_t i = 0; i < n; ++i) {
    const double u = rng.uniform(0.0, 1.0);
    const double sign = (rng.next() & 1ull) ? 1.0 : -1.0;
    double val = sign * std::pow(10.0, -5.0 + 9.0 * u);
    if (i % spike_stride == 0u) val = sign * 1.0e4;
    dst[i] = static_cast<float>(val);
  }
}

inline void fill_wide_range(std::span<__nv_bfloat16> dst, std::uint64_t seed) {
  std::vector<float> tmp(dst.size());
  fill_wide_range(std::span<float>(tmp), seed);
  for (std::size_t i = 0; i < dst.size(); ++i) dst[i] = __float2bfloat16_rn(tmp[i]);
}

template <class T>
inline void fill_zero_rows(std::span<T> dst, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  const std::size_t row_elems = static_cast<std::size_t>(cols);
  check::require(dst.size() >= static_cast<std::size_t>(rows) * row_elems, "fill_zero_rows: span too small");
  const int targets[3] = {0, rows / 2, rows - 1};
  for (int r : targets) {
    const std::size_t off = static_cast<std::size_t>(r) * row_elems;
    std::memset(dst.data() + off, 0, row_elems * sizeof(T));
  }
}

inline void fill_masked_nonfinite(std::span<float> dst, std::span<const std::uint8_t> valid_mask) {
  check::require(dst.size() == valid_mask.size(), "fill_masked_nonfinite: size mismatch");
  const float bad[3] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()};
  std::size_t k = 0;
  for (std::size_t i = 0; i < dst.size(); ++i) {
    if (valid_mask[i] == 0u) dst[i] = bad[k++ % 3u];
  }
}

inline void fill_masked_nonfinite(std::span<__nv_bfloat16> dst, std::span<const std::uint8_t> valid_mask) {
  check::require(dst.size() == valid_mask.size(), "fill_masked_nonfinite: size mismatch");
  const __nv_bfloat16 bad[3] = {__float2bfloat16_rn(std::numeric_limits<float>::infinity()),
                                __float2bfloat16_rn(-std::numeric_limits<float>::infinity()),
                                __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN())};
  std::size_t k = 0;
  for (std::size_t i = 0; i < dst.size(); ++i) {
    if (valid_mask[i] == 0u) dst[i] = bad[k++ % 3u];
  }
}

// Captures launch_fn(stream, false) -> replays on out_a -> rebinds via cudaGraphExecUpdate to
// launch_fn(stream, true) -> replays on out_b, asserting bitwise parity against eager on both buffers.
template <class T, class LaunchFn>
inline void check_graph_rebind(cudaStream_t stream, LaunchFn&& launch_fn, T* out_a, T* out_b, std::size_t elems,
                               const char* tag, bool allow_reinstantiate = false) {
  check::require(out_a != nullptr && out_b != nullptr && elems > 0u, "check_graph_rebind: invalid output");
  const std::size_t bytes = elems * sizeof(T);
  std::vector<T> eager_a(elems), eager_b(elems), graph_a(elems), graph_b(elems);

  CUDA_CHECK(cudaMemsetAsync(out_a, 0x7F, bytes, stream));
  launch_fn(stream, false);
  CUDA_CHECK(cudaMemcpyAsync(eager_a.data(), out_a, bytes, cudaMemcpyDeviceToHost, stream));

  CUDA_CHECK(cudaMemsetAsync(out_b, 0x7F, bytes, stream));
  launch_fn(stream, true);
  CUDA_CHECK(cudaMemcpyAsync(eager_b.data(), out_b, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  cudaGraph_t g_a = nullptr;
  cudaGraph_t g_b = nullptr;
  cudaGraphExec_t exec = nullptr;
  struct GraphGuard {
    cudaGraph_t* a;
    cudaGraph_t* b;
    cudaGraphExec_t* e;
    ~GraphGuard() {
      if (*e) cudaGraphExecDestroy(*e);
      if (*a) cudaGraphDestroy(*a);
      if (*b) cudaGraphDestroy(*b);
    }
  } guard{&g_a, &g_b, &exec};

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch_fn(stream, false);
  CUDA_CHECK(cudaStreamEndCapture(stream, &g_a));
  CUDA_CHECK(cudaGraphInstantiate(&exec, g_a, 0));

  CUDA_CHECK(cudaMemsetAsync(out_a, 0x7F, bytes, stream));
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaMemcpyAsync(graph_a.data(), out_a, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check::require(std::memcmp(eager_a.data(), graph_a.data(), bytes) == 0,
                 std::string(tag) + ": graph replay A bitwise mismatch vs eager");

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch_fn(stream, true);
  CUDA_CHECK(cudaStreamEndCapture(stream, &g_b));
  cudaGraphExecUpdateResultInfo info{};
  const cudaError_t upd = cudaGraphExecUpdate(exec, g_b, &info);
  if (upd != cudaSuccess || info.result != cudaGraphExecUpdateSuccess) {
    check::require(allow_reinstantiate,
                   std::string(tag) + ": cudaGraphExecUpdate failed (err=" + std::to_string(int(upd)) +
                       ", result=" + std::to_string(int(info.result)) + ")");
    cudaGetLastError();
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, g_b, 0));
  }

  CUDA_CHECK(cudaMemsetAsync(out_b, 0x7F, bytes, stream));
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaMemcpyAsync(graph_b.data(), out_b, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check::require(std::memcmp(eager_b.data(), graph_b.data(), bytes) == 0,
                 std::string(tag) + ": graph rebind B bitwise mismatch vs eager");
}

}  // namespace tela::test::l0

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"

#include <stdexcept>
#include <string>

namespace h3::linear {
namespace {

constexpr int block = 256;
constexpr std::uint32_t alignment = 16;

__global__ void swiglu_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < std::size_t(rows) * cols) out[i] = __float2bfloat16_rn(read_input(Input::swiglu, x, int(i / cols), int(i % cols), cols));
}

__global__ void round_kernel(const float* w, __nv_bfloat16* out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(w[i]);
}

__global__ void widen_kernel(const __nv_bfloat16* w, float* out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i < n) out[i] = __bfloat162float(w[i]);
}

void require_aligned(const void* pointer, const char* what) {
  if (reinterpret_cast<std::uintptr_t>(pointer) % alignment != 0)
    throw std::invalid_argument(std::string("bf16 multiply: ") + what + " is not 16-byte aligned");
}

}

namespace bf16 {

std::size_t coded_bytes(Input input, int rows, int cols) {
  return input == Input::plain ? 0 : std::size_t(rows) * cols * sizeof(__nv_bfloat16);
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  if (input == Input::plain) return {x, nullptr, rows, cols};
  auto* out = static_cast<__nv_bfloat16*>(memory);
  swiglu_kernel<<<blocks_for(std::size_t(rows) * cols, block), block, 0, stream>>>(x, out, rows, cols);
  CUDA_CHECK(cudaGetLastError());
  return {out, nullptr, rows, cols};
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols)
    throw std::invalid_argument("bf16 multiply: x has " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (x.rows == 0) return;
  require_aligned(x.codes, "x");
  require_aligned(w.codes, "the weight");
  require_aligned(y, "y");
  if (w.bias) require_aligned(w.bias, "the bias");
  dense_gemm({.w = w.codes, .x = x.codes, .y = y, .bias = w.bias, .m = x.rows, .n = w.rows, .k = w.cols,
              .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F, .min_align = alignment},
             stream);
}

void quantize_weight(const float* w, const Weight& out, cudaStream_t stream) {
  const std::size_t n = std::size_t(out.rows) * out.cols;
  round_kernel<<<blocks_for(n, block), block, 0, stream>>>(w, static_cast<__nv_bfloat16*>(out.codes), n);
  CUDA_CHECK(cudaGetLastError());
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(w.rows) * w.cols;
  widen_kernel<<<blocks_for(n, block), block, 0, stream>>>(static_cast<const __nv_bfloat16*>(w.codes), out, n);
  CUDA_CHECK(cudaGetLastError());
}

}
}

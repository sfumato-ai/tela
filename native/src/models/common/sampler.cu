#include "models/common/sampler.h"

#include "core/check.h"
#include "core/math.h"

namespace h3::model {
namespace {

constexpr int k_threads = 256;

__device__ float blend(float a, float p, float b, float q) { return __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)); }

__device__ __forceinline__ float effective_mask(float m, std::size_t i, std::size_t video_floats, float diff_threshold) {
  if (diff_threshold >= 0.f && i < video_floats) return (m > 1e-6f && m > diff_threshold) ? 1.f : 0.f;
  return m;
}

__global__ void mask_input_kernel(const float* __restrict__ x, const float* __restrict__ noise,
                                  const float* __restrict__ clean, const float* __restrict__ mask,
                                  float* __restrict__ x_in, std::size_t video_floats, std::size_t floats, float aug,
                                  float audio_factor, float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
  const float injected =
      i < video_floats ? blend(aug, clean[i], 1.f - aug, noise[i]) : __fmul_rn(clean[i], audio_factor);
  x_in[i] = blend(x[i], m, injected, 1.f - m);
}

__global__ void mask_output_kernel(const float* __restrict__ clean, const float* __restrict__ mask,
                                   float* __restrict__ denoised, std::size_t video_floats, std::size_t floats,
                                   float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
    denoised[i] = blend(denoised[i], m, clean[i], 1.f - m);
  }
}

__global__ void step_lcm_kernel(const float* __restrict__ denoised, const float* __restrict__ noise,
                                float* __restrict__ x, std::size_t floats, float sigma_next) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) x[i] = blend(sigma_next, noise[i], 1.f - sigma_next, denoised[i]);
}

__global__ void step_euler_kernel(const float* __restrict__ denoised, float* __restrict__ x, std::size_t floats,
                                  float sigma, float dt) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float v = __fdiv_rn(__fsub_rn(x[i], denoised[i]), sigma);
    x[i] = __fadd_rn(x[i], __fmul_rn(dt, v));
  }
}

__global__ void cfg_combine_kernel(float* __restrict__ cond, const float* __restrict__ uncond, float cfg_scale,
                                   std::size_t floats) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float diff = __fsub_rn(cond[i], uncond[i]);
    cond[i] = __fadd_rn(uncond[i], __fmul_rn(cfg_scale, diff));
  }
}

void copy_floats(const float* from, float* to, std::size_t floats, cudaStream_t stream) {
  if (from != to && floats > 0)
    CUDA_CHECK(cudaMemcpyAsync(to, from, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

}

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold) {
  if (mask == nullptr) return copy_floats(x, x_in, floats, stream);
  if (floats == 0) return;
  mask_input_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      x, noise, clean, mask, x_in, video_floats, floats, aug, audio_factor, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold, std::size_t video_floats) {
  if (mask == nullptr || floats == 0) return;
  mask_output_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      clean, mask, denoised, video_floats, floats, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void lcm(const float* denoised, const float* step_noise, float* x, std::size_t floats, float sigma_next,
         cudaStream_t stream) {
  if (sigma_next <= 0.f) return copy_floats(denoised, x, floats, stream);
  if (floats == 0) return;
  step_lcm_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(denoised, step_noise, x, floats, sigma_next);
  CUDA_CHECK(cudaGetLastError());
}

void euler(const float* denoised, float* x, std::size_t floats, float sigma, float sigma_next, cudaStream_t stream) {
  if (sigma_next <= 0.f || sigma <= 0.f) return copy_floats(denoised, x, floats, stream);
  if (floats == 0) return;
  const float dt = sigma_next - sigma;
  step_euler_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(denoised, x, floats, sigma, dt);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream) {
  if (floats == 0 || cfg_scale <= 1.f) return;
  cfg_combine_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(cond_in_out, uncond, cfg_scale, floats);
  CUDA_CHECK(cudaGetLastError());
}

}

}

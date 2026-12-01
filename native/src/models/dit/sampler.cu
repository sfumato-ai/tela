#include "core/check.h"
#include "core/math.h"
#include "models/dit/sampler.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace h3::model {
namespace {

constexpr int threads = 256;

__device__ float blend(float a, float p, float b, float q) { return __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)); }

__global__ void mask_input_kernel(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                                  std::size_t video_floats, std::size_t floats, float aug, float audio_factor) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  const float injected = i < video_floats ? blend(aug, clean[i], 1.f - aug, noise[i]) : __fmul_rn(clean[i], audio_factor);
  x_in[i] = blend(x[i], mask[i], injected, 1.f - mask[i]);
}

__global__ void mask_output_kernel(const float* clean, const float* mask, float* denoised, std::size_t floats) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) denoised[i] = blend(denoised[i], mask[i], clean[i], 1.f - mask[i]);
}

__global__ void step_lcm_kernel(const float* denoised, const float* noise, float* x, std::size_t floats, float sigma_next) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) x[i] = blend(sigma_next, noise[i], 1.f - sigma_next, denoised[i]);
}

__global__ void step_euler_kernel(const float* denoised, float* x, std::size_t floats, float sigma, float dt) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float v = __fdiv_rn(__fsub_rn(x[i], denoised[i]), sigma);
    x[i] = __fadd_rn(x[i], __fmul_rn(dt, v));
  }
}

__global__ void cfg_combine_kernel(float* cond, const float* uncond, float cfg_scale, std::size_t floats) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float diff = __fsub_rn(cond[i], uncond[i]);
    cond[i] = __fadd_rn(uncond[i], __fmul_rn(cfg_scale, diff));
  }
}

float sigma_at(const Request& request, int index) {
  if (index < 0 || std::size_t(index) >= request.sigmas.size())
    throw std::runtime_error("sampler: no sigma " + std::to_string(index) + " (the request has " +
                             std::to_string(request.sigmas.size()) + ")");
  return request.sigmas[index];
}

void copy_floats(const float* from, float* to, std::size_t floats, cudaStream_t stream) {
  if (from != to) CUDA_CHECK(cudaMemcpyAsync(to, from, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

}

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in, cudaStream_t stream) {
  if (latents.mask == nullptr) return copy_floats(x, x_in, latents.floats, stream);
  const float sigma = sigma_at(request, step);

  float audio_factor = 1.f;
  if (request.audio_scale != 1.f) {
    const float sigma_v = std::max(sigma, 1e-6f);
    audio_factor = (sigma_v / shift_sigma(sigma_v, request.shift_video, request.shift_audio)) / request.audio_scale;
  }
  mask_input_kernel<<<blocks_for(latents.floats, threads), threads, 0, stream>>>(x, latents.noise, latents.clean, latents.mask, x_in,
                                                                    latents.video_floats, latents.floats, request.visual_aug,
                                                                    audio_factor);
  CUDA_CHECK(cudaGetLastError());
}

void mask_output(const Latents& latents, float* denoised, cudaStream_t stream) {
  if (latents.mask == nullptr) return;
  mask_output_kernel<<<blocks_for(latents.floats, threads), threads, 0, stream>>>(latents.clean, latents.mask, denoised, latents.floats);
  CUDA_CHECK(cudaGetLastError());
}

void step_lcm(const Request& request, const Latents& latents, int step, const float* denoised, float* x, cudaStream_t stream) {
  const float sigma_next = sigma_at(request, step + 1);

  if (sigma_next <= 0.f) return copy_floats(denoised, x, latents.floats, stream);
  if (step < 0 || std::size_t(step) >= request.step_noise_video.size())
    throw std::runtime_error("step_lcm: step " + std::to_string(step) + " has no step noise (the request has " +
                             std::to_string(request.step_noise_video.size()) + ")");
  step_lcm_kernel<<<blocks_for(latents.floats, threads), threads, 0, stream>>>(denoised, latents.step_noise + std::size_t(step) * latents.floats,
                                                                  x, latents.floats, sigma_next);
  CUDA_CHECK(cudaGetLastError());
}

void step_euler(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
                cudaStream_t stream) {
  const float sigma = sigma_at(request, step);
  const float sigma_next = sigma_at(request, step + 1);
  if (sigma_next <= 0.f || sigma <= 0.f) return copy_floats(denoised, x, latents.floats, stream);
  const float dt = sigma_next - sigma;
  step_euler_kernel<<<blocks_for(latents.floats, threads), threads, 0, stream>>>(denoised, x, latents.floats, sigma, dt);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream) {
  if (floats == 0 || cfg_scale <= 1.f) return;
  cfg_combine_kernel<<<blocks_for(floats, threads), threads, 0, stream>>>(cond_in_out, uncond, cfg_scale, floats);
  CUDA_CHECK(cudaGetLastError());
}

}

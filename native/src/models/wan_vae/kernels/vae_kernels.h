#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::wan_vae::kernels {

void rms_scale(const __half* x, int pixels, int channels, int in_stride, const __half* gamma, bool silu,
               int out_stride, __half* out, cudaStream_t stream);

void avg_down(const __half* x, int height, int width, int in_channels, int in_stride, int out_channels,
              int out_stride, int factor_s, int factor_t, __half* out, cudaStream_t stream);

void dup_up(const __half* x, int height, int width, int in_channels, int in_stride, int out_channels,
            int out_stride, int factor_s, int factor_t, __half* out, cudaStream_t stream);

void upsample2x(const __half* x, int height, int width, int channels, int in_stride, int out_stride,
                __half* out, cudaStream_t stream);

void add(const __half* residual, int pixels, int channels, int residual_stride, int out_stride, __half* out,
         cudaStream_t stream);

void softmax(float* scores, int rows, int cols, cudaStream_t stream);

void narrow(const float* x, std::size_t count, __half* out, cudaStream_t stream);

void pack_image(const std::uint8_t* rgb, int pixels, int channels, int stride, __half* out,
                cudaStream_t stream);

void unpack_image(const __half* x, int pixels, int stride, std::uint8_t* rgb, cudaStream_t stream);

void latent_out(const __half* moments, int pixels, int z_dim, int stride, const float* mean, const float* inv_std,
                float* latent, cudaStream_t stream);

void latent_in(const float* latent, int pixels, int z_dim, const float* mean, const float* std, int stride,
               __half* out, cudaStream_t stream);

}

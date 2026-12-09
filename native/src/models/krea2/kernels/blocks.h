#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::krea2 {

namespace modulation {

void widen_block(const __nv_bfloat16* shared, const __nv_bfloat16* table, int hidden, float* out,
                 cudaStream_t stream);

void widen_final(const __nv_bfloat16* temb, const __nv_bfloat16* table, int hidden, float* out,
                 cudaStream_t stream);

}

namespace attn {

void gate_sigmoid(__nv_bfloat16* x, const __nv_bfloat16* g, std::size_t count, cudaStream_t stream);

}

namespace bias {

void add(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);

}

namespace text {

void project_layers(const __nv_bfloat16* tapped, const __nv_bfloat16* weight, int tokens, int layers,
                    int dim, __nv_bfloat16* out, cudaStream_t stream);

void layer_segments(int tokens, int layers, std::int32_t* out, cudaStream_t stream);

}

namespace latent {

void renoise(float* state, const float* clean, std::size_t count, float sigma, cudaStream_t stream);

struct Masked {
  const float* mask = nullptr; // [grid_h * patch][grid_w * patch], 1 repaints and 0 keeps
  int grid_w = 0;              // tokens across
  int patch = 0;
  int channels = 0;
};

void renoise_masked(float* state, const float* clean, const float* noise, const Masked& m,
                    std::size_t count, float sigma, cudaStream_t stream);

void hold_outside(float* velocity, const float* state, const float* clean, const Masked& m,
                  std::size_t count, float sigma, cudaStream_t stream);

}

namespace patch {

void fold(const float* latent, int channels, int patch, int height, int width, __nv_bfloat16* tokens,
          cudaStream_t stream);
void fold(const float* latent, int channels, int patch, int height, int width, float* tokens,
          cudaStream_t stream);
void unfold(const float* tokens, int channels, int patch, int height, int width, float* latent,
            cudaStream_t stream);

}

}

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::norm {

struct Range {
  int begin = 0, end = 0, mod = 0;
};

void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream);

void modulate(const __nv_bfloat16* x, const __nv_bfloat16* weight, float eps, const float* shift, const float* scale, int stride,
              const Range* ranges, int count, int width, __nv_bfloat16* out, cudaStream_t stream);

void gate(__nv_bfloat16* x, const __nv_bfloat16* y, const float* gate, int stride, const Range* ranges, int count, int width,
          cudaStream_t stream);

}

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace tela::qwen35::ops {

void split_q_gate(const __nv_bfloat16* qg, __nv_bfloat16* q, __nv_bfloat16* gate, int tokens, int q_heads,
                  int head_dim, cudaStream_t stream);

void mul_sigmoid_inplace(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream);

void silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
              cudaStream_t stream);

void qk_norm_rope_neox(__nv_bfloat16* x, const float* norm_w, int tokens, int heads, int head_dim, int rotary_dim,
                       float eps, float rope_theta, int pos0, cudaStream_t stream);

}  // namespace tela::qwen35::ops

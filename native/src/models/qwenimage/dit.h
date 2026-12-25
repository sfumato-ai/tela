#pragma once

#include "models/qwenimage/kv_cache.h"
#include "models/qwenimage/layout.h"
#include "models/qwenimage/weights.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <vector>

namespace tela::qwenimage {

using Cache = kv::Cache;

std::vector<__nv_bfloat16> time_embedding(float timestep);

std::size_t scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout, bool decode);

std::size_t pack_scratch_bytes(const Config& cfg, const Weights& w, int text_rows, int latent_rows);

void pack(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
          nn::Tensor<const __nv_bfloat16> text, nn::Tensor<const __nv_bfloat16> latents,
          const std::int32_t* source, bool decode, nn::Tensor<__nv_bfloat16> joint);

void forward(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
             const __nv_bfloat16* time_emb, nn::Tensor<const __nv_bfloat16> joint, const float2* rope,
             const norm::Range* mod_ranges, Cache& cache, bool decode, nn::Tensor<__nv_bfloat16> out);

}

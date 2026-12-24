#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/zimage/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace tela::models::zimage {

struct BlockW {
  const __nv_bfloat16* adaln_w = nullptr;
  const __nv_bfloat16* adaln_b = nullptr;
  const __nv_bfloat16* qkv_w = nullptr;
  const __nv_bfloat16* out_w = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* attn_norm1 = nullptr;
  const __nv_bfloat16* attn_norm2 = nullptr;
  const __nv_bfloat16* ffn_norm1 = nullptr;
  const __nv_bfloat16* ffn_norm2 = nullptr;
  const __nv_bfloat16* w1 = nullptr;
  const __nv_bfloat16* w2 = nullptr;
  const __nv_bfloat16* w3 = nullptr;
};

struct FixedW {
  const __nv_bfloat16* cap_norm = nullptr;
  const __nv_bfloat16* cap_lin_w = nullptr;
  const __nv_bfloat16* cap_lin_b = nullptr;
  const __nv_bfloat16* x_emb_w = nullptr;
  const __nv_bfloat16* x_emb_b = nullptr;
  const __nv_bfloat16* t_in_w = nullptr;
  const __nv_bfloat16* t_in_b = nullptr;
  const __nv_bfloat16* t_out_w = nullptr;
  const __nv_bfloat16* t_out_b = nullptr;
  const __nv_bfloat16* final_adaln_w = nullptr;
  const __nv_bfloat16* final_adaln_b = nullptr;
  const __nv_bfloat16* final_lin_w = nullptr;
  const __nv_bfloat16* final_lin_b = nullptr;
  const __nv_bfloat16* x_pad_token = nullptr;
  const __nv_bfloat16* cap_pad_token = nullptr;
};

struct Weights {
  Arena arena;
  FixedW fixed{};
  std::vector<BlockW> blocks;
  std::size_t bytes = 0;

  const BlockW& block(int idx) const noexcept { return blocks[static_cast<std::size_t>(idx)]; }
};

void load_weights(Weights& out, std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, int device,
                  cudaStream_t stream);

}
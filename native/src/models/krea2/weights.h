#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/krea2/config.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace tela::krea2 {

struct Biased {
  nn::Linear w;
  const __nv_bfloat16* bias = nullptr;
};

struct Attn {
  nn::Linear wq, wk, wv, gate, wo;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
};

struct Swiglu {
  nn::Linear gate_up;
  nn::Linear gate, up;
  nn::Linear down;
};

struct Block {
  Attn attn;
  Swiglu mlp;
  const __nv_bfloat16* prenorm = nullptr;
  const __nv_bfloat16* postnorm = nullptr;
  const __nv_bfloat16* mod = nullptr;
};

struct TextBlock {
  Attn attn;
  Swiglu mlp;
  const __nv_bfloat16* prenorm = nullptr;
  const __nv_bfloat16* postnorm = nullptr;
};

struct Weights {
  Biased first;      // packed latent patches -> hidden
  Biased time_1;     // sinusoidal flow time -> hidden
  Biased time_2;
  Biased time_mod;   // hidden -> 6 * hidden, shared by every block

  nn::Linear projector;  // collapses the tapped text-encoder layers, [1, text_layers]
  const __nv_bfloat16* txt_norm = nullptr;
  Biased txt_1;      // fused text features -> hidden
  Biased txt_2;

  Biased last;       // hidden -> packed latent patches
  const __nv_bfloat16* last_norm = nullptr;
  const __nv_bfloat16* last_mod = nullptr;  // [2, hidden]: scale and shift, no gate

  std::vector<Block> blocks;
  std::vector<TextBlock> layerwise;
  std::vector<TextBlock> refiner;
};

std::vector<lora::Linear> linears(const Config& cfg);

std::size_t vram_bytes(const Config& cfg);

Weights load(const Safetensors& st, const Config& cfg, const lora::Stack& stack, Heap& heap,
             PinnedUploader& uploader, cudaStream_t stream);

}

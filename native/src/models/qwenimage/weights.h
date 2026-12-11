#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/qwenimage/config.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace tela::qwenimage {

struct Block {
  nn::Linear to_q, to_k, to_v, to_out;
  nn::Linear gate_up, gate, up;
  nn::Linear mlp_out;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
};

struct Weights {
  nn::Linear img_in, proj_out;
  nn::Linear txt_in, txt_out, norm_out;
  nn::Linear time_1, time_2;
  nn::Linear modulation;
  const __nv_bfloat16* txt_norm = nullptr;
  std::vector<Block> blocks;
};

std::vector<lora::Linear> linears(const Config& cfg);

Weights load(const Safetensors& st, const Config& cfg, const lora::Stack& stack, Heap& heap,
             PinnedUploader& uploader, cudaStream_t stream);

}

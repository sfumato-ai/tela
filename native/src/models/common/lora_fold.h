#pragma once

#include "core/arena.h"
#include "lora/lora.h"
#include "nn/linear.h"

#include <cuda_runtime.h>

#include <string>
#include <string_view>

namespace tela::fold {

struct Ref {
  std::string key; // the checkpoint's own name, without `.weight`
  int rows = 0;
  int cols = 0;
  int rope_head_dim = 0;
  const nn::Linear* at = nullptr;
};

std::size_t fold_values_bytes(const Ref& ref);

void patch(const lora::Stack& stack, const Ref& ref, Arena& values, Arena& factors,
           cudaStream_t stream);

void check(std::string_view who, const Ref& ref);

}

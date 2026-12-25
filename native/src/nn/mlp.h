#pragma once

#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cstdint>
#include <type_traits>

namespace tela::nn {

enum class Activation : std::uint8_t { swiglu, gelu_tanh, gelu_exact, silu };

struct DeviceCaps {
  int cc = 0;
  std::size_t smem_optin_bytes = 0;
  bool has_fp4 = false;
};

enum class EpilogueKind : std::uint8_t { plain, swiglu, gelu_tanh, adaln, branch_lora };

enum class DispatchPath : std::uint8_t {
  unsupported,
  bf16_plain,
  bf16_split_swiglu,
  bf16_split_gelu_tanh,
  bf16_split_adaln,
  bf16_branch_split,
  int8_plain,
  int8_swiglu_quant,
  int8_gelu_tanh,
  int8_adaln_qnorm,
  int8_branch_swiglu_quant,
  w4a8_plain,
  w4a8_swiglu_quant,
  w4a8_split_gelu_tanh,
  w4a8_adaln_qnorm,
  w4a8_branch_swiglu_quant,
  nvfp4_plain,
  nvfp4_swiglu,
  nvfp4_split_gelu_tanh,
  nvfp4_adaln_qnorm,
  nvfp4_branch_swiglu,
  nvfp4a8_plain,
  nvfp4a8_swiglu,
  nvfp4a8_split_gelu_tanh,
  nvfp4a8_adaln_qnorm,
  nvfp4a8_branch_swiglu,
};

DispatchPath pick_dispatch_path(const DeviceCaps& caps, linear::Format format, linear::Path path,
                                EpilogueKind epilogue, int rows, int hidden_dim, int ffn_dim,
                                int group_size = 256, int rank = 32) noexcept;

inline bool supports_dispatch(const DeviceCaps& caps, linear::Format format, linear::Path path,
                              EpilogueKind epilogue, int rows, int hidden_dim, int ffn_dim,
                              int group_size = 256, int rank = 32) noexcept {
  return pick_dispatch_path(caps, format, path, epilogue, rows, hidden_dim, ffn_dim, group_size, rank) !=
         DispatchPath::unsupported;
}

struct MlpHooks {
  int tap_fc1_slot = 0;
  PostChunkFn post_fc1_pre_act = nullptr;
  PostChunkFn post_fc2 = nullptr;
  void* post_ctx = nullptr;
  int post_begin = 0;
  int post_end = 0;
  bool post_fc1_needs_input = false;
};

struct Mlp {
  Linear fc1{};
  Linear fc2{};
  Activation act = Activation::swiglu;
  int chunk_rows = 4096;
  int fused_chunk_rows = 0;
  bool swiglu_quant = true;

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x,
                                   const MlpHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, fc2.out_features());
    forward(c, x, y, hooks);
    return y;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
               const MlpHooks& hooks = {}) const;

  void forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
               const MlpHooks& hooks = {}) const;

  void add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h,
              const MlpHooks& hooks = {}) const;

  void add_to(Ctx& c, const AdaNorm& norm, const Gate& gate,
              const MlpHooks& hooks = {}) const;
};

static_assert(std::is_trivially_copyable_v<Mlp>);

}

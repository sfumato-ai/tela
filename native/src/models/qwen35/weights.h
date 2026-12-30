#pragma once

#include "models/qwen35/qwen35.h"

#include "core/bump.h"
#include "core/heap.h"
#include "kernels/linear/ext.h"
#include "seppia_shim/dense.h"
#include "seppia_shim/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tela::qwen35::detail {

struct MatrixPlan {
  std::string name;
  std::string scale_name;
  std::string zero_name;
  std::string codebook_name;
  std::string s_channel_name;
  std::string s_rel_name;
  int rows = 0;
  int cols = 0;
  seppia::weights::QuantFormat format = seppia::weights::QuantFormat::bf16;
  seppia::weights::Storage src_storage = seppia::weights::Storage::bf16;
  std::uint8_t exl3_bits = 0;
  float global_scale = 1.0f;
  bool is_asym_w4a8 = false;
  int group_size = 0;
  int convrot_groupsize = 0;
  bool convert_to_bf16 = false;
  bool broadcast_scalar_scale = false;
  std::size_t data_bytes = 0;
  std::size_t scale_bytes = 0;
  std::size_t zero_bytes = 0;
  std::size_t codebook_bytes = 0;
  std::size_t s_channel_bytes = 0;
  std::size_t s_rel_bytes = 0;
  std::size_t data_offset = 0;
  std::size_t scale_offset = 0;
  std::size_t zero_offset = 0;
  std::size_t codebook_offset = 0;
  std::size_t s_channel_offset = 0;
  std::size_t s_rel_offset = 0;
};

struct VecPlan {
  std::string name;
  std::size_t count = 0;
  bool add_one = false;
  std::size_t offset = 0;
};

struct LayerPlan {
  int index = 0;
  LayerKind kind = LayerKind::gdn;
  std::size_t total_bytes = 0;

  VecPlan input_norm;
  VecPlan post_norm;

  MatrixPlan qkv;
  MatrixPlan z;
  MatrixPlan a;
  MatrixPlan b;
  MatrixPlan ba;
  MatrixPlan gdn_out;
  VecPlan conv_w;
  VecPlan a_log;
  VecPlan dt_bias;
  VecPlan gdn_norm;
  bool qkv_has_z = false;
  bool a_is_neg_exp = false;
  seppia::kernels::gdn::HeadMap head_map = seppia::kernels::gdn::HeadMap::grouped;

  MatrixPlan q_proj;
  MatrixPlan k_proj;
  MatrixPlan v_proj;
  MatrixPlan o_proj;
  VecPlan q_norm;
  VecPlan k_norm;

  MatrixPlan mlp_gate;
  MatrixPlan mlp_up;
  MatrixPlan mlp_down;
};

struct LayerDevice {
  const float* input_norm = nullptr;
  const float* post_norm = nullptr;

  linear::ext::Weight qkv{};
  linear::ext::Weight z{};
  linear::ext::Weight a{};
  linear::ext::Weight b{};
  linear::ext::Weight ba{};
  linear::ext::Weight gdn_out{};
  const float* conv_w = nullptr;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const float* gdn_norm = nullptr;
  bool qkv_has_z = false;
  bool a_is_neg_exp = false;
  seppia::kernels::gdn::HeadMap head_map = seppia::kernels::gdn::HeadMap::grouped;

  linear::ext::Weight q_proj{};
  linear::ext::Weight k_proj{};
  linear::ext::Weight v_proj{};
  linear::ext::Weight o_proj{};
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;

  linear::ext::Weight mlp_gate{};
  linear::ext::Weight mlp_up{};
  linear::ext::Weight mlp_down{};
};

struct EmbedPlan {
  std::string name;
  std::string scale_name;
  int vocab = 0;
  int hidden = 0;
  seppia::weights::QuantFormat format = seppia::weights::QuantFormat::bf16;
  seppia::weights::Storage src_storage = seppia::weights::Storage::bf16;
  std::size_t row_bytes = 0;
  bool has_row_scales = false;
  bool convert_to_bf16 = false;
};

struct ModelPlan {
  EmbedPlan embed;
  VecPlan final_norm;
  bool has_final_norm = false;
  std::vector<LayerPlan> layers;
  std::size_t total_layer_bytes = 0;
  std::size_t max_layer_bytes = 0;
};

ModelPlan build_model_plan(const checkpoint::Meta& meta, const Config& cfg, int loaded_layers);

void stage_layer_host(const checkpoint::Meta& meta, const LayerPlan& plan, std::byte* host_dst);

void stage_vec_host(const checkpoint::Meta& meta, const VecPlan& plan, float* dst);

LayerDevice bind_layer_device(const LayerPlan& plan, const std::byte* dev_base) noexcept;

void stage_embed_rows_host(const checkpoint::Meta& meta, const EmbedPlan& plan, std::span<const std::int32_t> ids,
                           std::byte* data_dst, float* scale_dst);

}  // namespace tela::qwen35::detail

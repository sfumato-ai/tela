#pragma once

#include "models/qwen35/qwen35.h"

#include "core/bump.h"
#include "core/heap.h"
#include "core/os.h"
#include "kernels/linear/ext.h"
#include "seppia_shim/dense.h"
#include "seppia_shim/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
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

struct Bf16VecPlan {
  std::string name;
  std::size_t count = 0;
  std::size_t offset = 0;
};

struct VisionLinearPlan {
  MatrixPlan weight;
  Bf16VecPlan bias;
};

struct VisionBlockPlan {
  Bf16VecPlan norm1_w;
  Bf16VecPlan norm1_b;
  Bf16VecPlan norm2_w;
  Bf16VecPlan norm2_b;
  VisionLinearPlan qkv;
  VisionLinearPlan proj;
  VisionLinearPlan fc1;
  VisionLinearPlan fc2;
};

struct VisionPlan {
  bool present = false;
  bool is_gguf = false;
  std::string patch_proj_t1_name;
  int patch_size = 16;
  std::size_t total_bytes = 0;
  VisionLinearPlan patch_proj;
  Bf16VecPlan pos_embed;
  std::vector<VisionBlockPlan> blocks;
  Bf16VecPlan merger_norm_w;
  Bf16VecPlan merger_norm_b;
  VisionLinearPlan merger_fc1;
  VisionLinearPlan merger_fc2;
};

struct VisionLinearDevice {
  linear::ext::Weight weight{};
  const __nv_bfloat16* bias = nullptr;
};

struct VisionBlockDevice {
  const __nv_bfloat16* norm1_w = nullptr;
  const __nv_bfloat16* norm1_b = nullptr;
  const __nv_bfloat16* norm2_w = nullptr;
  const __nv_bfloat16* norm2_b = nullptr;
  VisionLinearDevice qkv{};
  VisionLinearDevice proj{};
  VisionLinearDevice fc1{};
  VisionLinearDevice fc2{};
};

struct VisionDevice {
  VisionLinearDevice patch_proj{};
  const __nv_bfloat16* pos_embed = nullptr;
  std::vector<VisionBlockDevice> blocks;
  const __nv_bfloat16* merger_norm_w = nullptr;
  const __nv_bfloat16* merger_norm_b = nullptr;
  VisionLinearDevice merger_fc1{};
  VisionLinearDevice merger_fc2{};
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
  VisionPlan vision;
};

struct RawCopy {
  std::size_t dst_offset = 0;
  ByteSource src;
};

struct ConvCopy {
  std::size_t dst_offset = 0;
  std::size_t host_offset = 0;
  std::size_t bytes = 0;
};

struct StagedCopies {
  std::vector<RawCopy> raw;
  std::vector<ConvCopy> conv;
  std::vector<std::byte> conv_data;
};

bool has_gguf_vision(const seppia::weights::gguf::File& file) noexcept;

void require_vision_present(const Config& cfg, const VisionPlan& plan);

std::optional<seppia::weights::gguf::File> resolve_vision_gguf(const checkpoint::Meta& meta, const Config& cfg,
                                                               const std::filesystem::path& mmproj_path = {});

ModelPlan build_model_plan(const checkpoint::Meta& meta, const Config& cfg, int loaded_layers,
                           const seppia::weights::gguf::File* vision_gguf = nullptr);

void collect_vec_copies(const checkpoint::Meta& meta, const os::MappedFile* gguf_file, const VecPlan& plan,
                        std::size_t base_offset, StagedCopies& out);

void collect_layer_copies(const checkpoint::Meta& meta, const os::MappedFile* gguf_file, const LayerPlan& plan,
                          std::size_t base_offset, StagedCopies& out);

void collect_vision_copies(const checkpoint::Meta& meta, const VisionPlan& plan, std::size_t base_offset,
                           StagedCopies& out, const seppia::weights::gguf::File* vision_gguf = nullptr,
                           const os::MappedFile* vision_file = nullptr);

void stage_layer_host(const checkpoint::Meta& meta, const LayerPlan& plan, std::byte* host_dst);

void stage_vec_host(const checkpoint::Meta& meta, const VecPlan& plan, float* dst);

LayerDevice bind_layer_device(const LayerPlan& plan, const std::byte* dev_base) noexcept;

VisionDevice bind_vision_device(const VisionPlan& plan, const std::byte* dev_base);

void stage_embed_rows_host(const checkpoint::Meta& meta, const EmbedPlan& plan, std::span<const std::int32_t> ids,
                           std::byte* data_dst, float* scale_dst);

}  // namespace tela::qwen35::detail

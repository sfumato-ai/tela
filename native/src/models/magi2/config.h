#pragma once

#include "core/safetensors.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace tela::models::magi2 {

enum class WeightFormat : std::uint8_t {
  bf16,
  int8_convrot,
  asym_w4a8_int8,
  w3a8_int8,
  convrot_w4a4,
  nvfp4,
  fp8_e4m3,
  exl3,
};

struct PartitionedNvfp4Info {
  int num_parts = 0;
  int heads_per_part = 0;
  float global_gain = 1024.0f;
};

struct QuantSummary {
  WeightFormat dense_format = WeightFormat::bf16;
  WeightFormat moe_w13_format = WeightFormat::bf16;
  WeightFormat moe_w2_format = WeightFormat::bf16;
  int convrot_groupsize = 0;
};

struct Config {
  int num_layers = 40;
  int hidden = 6144;
  int head_dim = 128;
  int q_heads = 64;
  int kv_heads = 8;
  int video_in_channels = 48;
  int audio_in_channels = 64;
  int text_in_channels = 5120;
  int intermediate_size = 16384;
  std::array<int, 4> mm_layers = {0, 1, 38, 39};
  int mm_layer_count = 4;
  bool use_multimodal_rope = true;
  int mhc_streams = 4;
  int moe_experts = 256;
  int moe_top_k = 8;
  float moe_route_scale = 5.16f;
  int moe_heads = 16;
  int moe_first_layer = 2;
  int moe_last_layer = 37;
  int expert_intermediate = 2048;
  int shared_intermediate = 2048;
  int modality_intermediate = 2048;
  int split_merge_intermediate = 8192;

  constexpr int q_dim() const noexcept { return q_heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr int qkv_rows() const noexcept { return (q_heads + 2 * kv_heads) * head_dim; }
  constexpr int mhc_dim() const noexcept { return mhc_streams * hidden; }
  constexpr int rope_dim() const noexcept { return q_heads > 0 ? (hidden / q_heads) : 0; }
  constexpr int rope_bands() const noexcept { return rope_dim() / 8; }
  constexpr int moe_d_head() const noexcept { return moe_heads > 0 ? (split_merge_intermediate / moe_heads) : 0; }
  constexpr int moe_total_experts() const noexcept { return moe_heads * moe_experts; }

  constexpr bool is_mm_layer(int layer) const noexcept {
    for (int i = 0; i < mm_layer_count; ++i) {
      if (mm_layers[static_cast<std::size_t>(i)] == layer) return true;
    }
    return false;
  }

  constexpr bool is_moe_layer(int layer) const noexcept {
    return moe_experts > 0 && layer >= moe_first_layer && layer <= moe_last_layer;
  }

  constexpr int attn_modalities(int layer) const noexcept { return is_mm_layer(layer) ? 3 : 1; }

  static constexpr Config magi2_482b() noexcept { return Config{}; }

  // dead-wiring-ok: 114b
  static constexpr Config magi2_114b() noexcept {
    Config c{};
    c.moe_experts = 64;
    return c;
  }

  static Config load_json(const std::filesystem::path& config_json);
  static Config load(const Safetensors& st, QuantSummary* quant_out = nullptr,
                     const std::filesystem::path& config_json_override = {});
};

bool is_magi2_checkpoint(const Safetensors& st) noexcept;
std::optional<PartitionedNvfp4Info> probe_partitioned_nvfp4_moe(const Safetensors& st, std::string_view prefix,
                                                                int total_heads, int experts_per_head,
                                                                int expected_rows, int expected_cols);
void validate(const Config& cfg);
void validate_quant_metadata(const Safetensors& st, const Config& cfg, QuantSummary* quant_out = nullptr);
void validate_index_shards(const std::filesystem::path& index_json);

}  // namespace tela::models::magi2

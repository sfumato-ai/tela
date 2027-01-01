#pragma once

#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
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

inline constexpr int k_moe_token_chunk_align = 1024;
inline constexpr int k_min_moe_token_chunk = k_moe_token_chunk_align;
inline constexpr int k_stream_moe_chunk = 4096;
inline constexpr int k_max_moe_token_chunk = 32768;
inline constexpr int k_max_router_token_chunk = 16384;
inline constexpr std::size_t k_moe_tile_args_bytes = 16u;
inline constexpr std::size_t k_stream_moe_expand_min_vram = std::size_t(20) << 30;
inline constexpr std::size_t k_stream_moe_max_extra_bytes = std::size_t(2) << 30;
inline constexpr std::size_t k_stream_moe_extra_vram_divisor = 40u;

constexpr std::size_t moe_scratch_bytes_per_token(const Config& cfg, bool has_non_asym_convrot) noexcept {
  const std::size_t d_head = static_cast<std::size_t>(cfg.moe_d_head());
  const std::size_t e_inter = static_cast<std::size_t>(cfg.expert_intermediate);
  const std::size_t top_k = static_cast<std::size_t>(cfg.moe_top_k);
  constexpr std::size_t k_bf16_bytes = 2u;
  const std::size_t persistent =
      2u * top_k * sizeof(std::int32_t) + d_head * k_bf16_bytes + top_k * e_inter * k_bf16_bytes;
  const std::size_t down_peak =
      top_k * d_head * k_bf16_bytes + d_head * k_bf16_bytes + top_k * (e_inter + sizeof(float)) +
      (has_non_asym_convrot ? (top_k * e_inter * k_bf16_bytes) : 0u);
  const std::size_t tile_overhead = std::max<std::size_t>(1u, top_k / 32u) * k_moe_tile_args_bytes;
  return persistent + down_peak + tile_overhead;
}

constexpr int pick_moe_token_chunk(int total_rows, std::size_t bytes_per_token,
                                   std::size_t scratch_budget_bytes) noexcept {
  if (total_rows <= k_min_moe_token_chunk || bytes_per_token == 0u) return k_min_moe_token_chunk;
  const std::size_t raw = scratch_budget_bytes / bytes_per_token;
  const std::size_t aligned = (raw / static_cast<std::size_t>(k_moe_token_chunk_align)) *
                              static_cast<std::size_t>(k_moe_token_chunk_align);
  const int capped = static_cast<int>(std::clamp<std::size_t>(
      aligned, static_cast<std::size_t>(k_min_moe_token_chunk), static_cast<std::size_t>(k_max_moe_token_chunk)));
  return std::max(k_min_moe_token_chunk, std::min(total_rows, capped));
}

constexpr int pick_moe_token_chunk(int total_rows, const Config& cfg, std::size_t scratch_budget_bytes,
                                   bool has_non_asym_convrot) noexcept {
  return pick_moe_token_chunk(total_rows, moe_scratch_bytes_per_token(cfg, has_non_asym_convrot), scratch_budget_bytes);
}

constexpr int pick_stream_moe_chunk(int total_rows, std::size_t bytes_per_token, std::size_t total_usable_bytes,
                                    std::size_t avail_for_moe_scratch,
                                    std::size_t headroom_above_base_chunk) noexcept {
  const int fit = pick_moe_token_chunk(total_rows, bytes_per_token, avail_for_moe_scratch);
  const int base_pref = std::clamp(total_rows, k_min_moe_token_chunk, k_stream_moe_chunk);
  const int base_aligned =
      std::max(k_min_moe_token_chunk, (base_pref / k_moe_token_chunk_align) * k_moe_token_chunk_align);
  if (total_usable_bytes < k_stream_moe_expand_min_vram || bytes_per_token == 0u ||
      total_rows <= k_stream_moe_chunk) {
    return std::min(base_aligned, fit);
  }
  const std::size_t extra_cap = std::min(
      std::min(k_stream_moe_max_extra_bytes, total_usable_bytes / k_stream_moe_extra_vram_divisor),
      headroom_above_base_chunk / 4u);
  const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  if (static_cast<std::size_t>(k_stream_moe_chunk) > max_sz / bytes_per_token) return std::min(base_aligned, fit);
  const std::size_t base_bytes = bytes_per_token * static_cast<std::size_t>(k_stream_moe_chunk);
  int best_cap = k_stream_moe_chunk;
  for (int cand = k_stream_moe_chunk * 2; cand <= k_max_moe_token_chunk; cand *= 2) {
    const std::size_t cand_rows = static_cast<std::size_t>(std::min(total_rows, cand));
    if (cand_rows > max_sz / bytes_per_token) break;
    const std::size_t cand_bytes = bytes_per_token * cand_rows;
    if (cand_bytes >= base_bytes && (cand_bytes - base_bytes) <= extra_cap) {
      best_cap = cand;
    } else {
      break;
    }
  }
  return std::min(best_cap, fit);
}

constexpr int pick_router_token_chunk(int eff_s, int moe_chunk, int moe_heads, int d_head, int n_exp,
                                      std::size_t moe_bytes_per_tok, std::size_t l2_bytes = 0u,
                                      int max_chunk = k_max_router_token_chunk) noexcept {
  if (eff_s <= 0) return 0;
  const int eff_moe = std::max(1, std::min(eff_s, moe_chunk > 0 ? moe_chunk : eff_s));
  const int base_cap = std::max(1, std::min(eff_moe, max_chunk > 0 ? max_chunk : eff_moe));
  if (moe_heads <= 0 || d_head <= 0 || n_exp <= 0) return base_cap;
  const std::size_t rt_per_tok =
      static_cast<std::size_t>(moe_heads) * (static_cast<std::size_t>(d_head) + static_cast<std::size_t>(n_exp)) *
      sizeof(float);
  std::size_t cap_rows = static_cast<std::size_t>(base_cap);
  if (moe_bytes_per_tok > 0u && rt_per_tok > 0u) {
    const std::size_t moe_budget = static_cast<std::size_t>(eff_moe) * moe_bytes_per_tok;
    cap_rows = std::min(cap_rows, std::max<std::size_t>(1u, moe_budget / rt_per_tok));
  }
  if (l2_bytes > 0u && rt_per_tok > 0u) {
    const std::size_t l2_rows = ((l2_bytes * 3u) / 4u) / rt_per_tok;
    const std::size_t l2_aligned = std::max<std::size_t>(
        static_cast<std::size_t>(k_min_moe_token_chunk),
        (l2_rows / static_cast<std::size_t>(k_moe_token_chunk_align)) *
            static_cast<std::size_t>(k_moe_token_chunk_align));
    cap_rows = std::min(cap_rows, l2_aligned);
  }
  return static_cast<int>(std::clamp<std::size_t>(cap_rows, std::size_t{1}, static_cast<std::size_t>(base_cap)));
}

inline constexpr int k_qkv_chunk_off = -1;

constexpr int pick_dense_token_chunk(int total_rows, int hidden, std::size_t l2_bytes, int sm_count,
                                     int explicit_chunk = 0) noexcept {
  if (total_rows <= 0) return 1;
  if (explicit_chunk < 0) return total_rows;
  if (explicit_chunk > 0) return std::min(total_rows, explicit_chunk);
  const std::size_t row_bytes = (hidden > 0) ? (static_cast<std::size_t>(hidden) * 4u) : std::size_t{1};
  const std::size_t l2_rows = (l2_bytes > 0u) ? (l2_bytes / row_bytes) : static_cast<std::size_t>(total_rows);
  const std::size_t sm_floor = static_cast<std::size_t>(std::max(1, sm_count)) * 16u;
  constexpr std::size_t k_align_rows = 256u;
  const std::size_t target = std::max(l2_rows, sm_floor);
  const std::size_t aligned = std::max(k_align_rows, (target / k_align_rows) * k_align_rows);
  return static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(total_rows), aligned));
}

constexpr std::size_t derive_piece_soft_cap_bytes(std::size_t usable_vram_bytes, std::size_t slab_max_bytes,
                                                  int min_ring_slots = 2) noexcept {
  const std::size_t ceil_bytes = (slab_max_bytes > 0u) ? slab_max_bytes : (std::size_t(2) << 30);
  if (usable_vram_bytes == 0u) return ceil_bytes;
  const std::size_t denom = static_cast<std::size_t>(std::max(1, min_ring_slots) + 1);
  return std::min(ceil_bytes, std::max<std::size_t>(1u, usable_vram_bytes / denom));
}

bool is_magi2_checkpoint(const Safetensors& st) noexcept;
std::optional<PartitionedNvfp4Info> probe_partitioned_nvfp4_moe(const Safetensors& st, std::string_view prefix,
                                                                int total_heads, int experts_per_head,
                                                                int expected_rows, int expected_cols);
void validate(const Config& cfg);
void validate_quant_metadata(const Safetensors& st, const Config& cfg, QuantSummary* quant_out = nullptr);
void validate_index_shards(const std::filesystem::path& index_json);

}  // namespace tela::models::magi2

#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/tier_plan.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "models/common/checkpoint.h"
#include "models/magi2/config.h"
#include "models/magi2/vram_plan.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace tela::models::magi2 {

struct AdapterWeights {
  const float* video_w = nullptr;
  const float* video_b = nullptr;
  const float* audio_w = nullptr;
  const float* audio_b = nullptr;
  const float* text_w = nullptr;
  const float* text_b = nullptr;
  const float* final_video_w = nullptr;
  const float* final_audio_w = nullptr;
};

struct LayerAttnWeights {
  const float* pre_norm = nullptr;
  const float* linear_g = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* sinks = nullptr;
  const float* mhc_attn_proj = nullptr;
  const float* mhc_attn_bias = nullptr;
  const float* mhc_mlp_proj = nullptr;
  const float* mhc_mlp_bias = nullptr;
  linear::ext::Weight linear_qkv{};
  linear::ext::Weight linear_proj{};
};

struct LayerDenseMlpWeights {
  const float* pre_norm = nullptr;
  linear::ext::Weight gate_up_proj{};
  linear::ext::Weight down_proj{};
  linear::ext::Weight split_linear{};
  linear::ext::Weight merge_linear{};
  linear::ext::Weight shared_gate_up_proj{};
  linear::ext::Weight shared_down_proj{};
  linear::ext::Weight modality_gate_up_proj{};
  linear::ext::Weight modality_down_proj{};
  const float* router_weight = nullptr;
  const float* router_expert_bias = nullptr;
};

struct MoeHeadWeights {
  kernels::moe::AllQuantExpert expert{};
  int w13_convrot_groupsize = 0;
  int w2_convrot_groupsize = 0;
};

struct PieceSpan {
  std::size_t offset_bytes = 0;
  std::size_t bytes = 0;
};

struct LayerPieces {
  int attn_piece = -1;
  int mlp_piece = -1;
  int mlp_down_piece = -1;
  int first_moe_piece = -1;
  int moe_pieces_per_head = 0;

  constexpr int moe_w13_piece(int head) const noexcept {
    return (first_moe_piece >= 0 && moe_pieces_per_head > 0) ? (first_moe_piece + head * moe_pieces_per_head) : -1;
  }

  constexpr int moe_w2_piece(int head) const noexcept {
    if (first_moe_piece < 0 || moe_pieces_per_head <= 0) return -1;
    return first_moe_piece + head * moe_pieces_per_head + (moe_pieces_per_head > 1 ? 1 : 0);
  }
};

struct PieceSummary {
  int total_pieces = 0;
  int vram_pieces = 0;
  int tier1_pieces = 0;
  int tier2_pieces = 0;
  std::size_t max_piece_bytes = 0;
  std::size_t max_streamed_piece_bytes = 0;
  std::size_t vram_bytes = 0;
  std::size_t tier1_bytes = 0;
  std::size_t tier2_bytes = 0;
  int tier1_slabs = 0;
  bool tier1_partial_pin = false;
};

struct WeightLoadOptions {
  int device = 0;
  WeightBudgetConfig budget{};
  std::size_t slab_max_bytes = cuda::k_pin_slice_bytes;
  std::size_t max_slabs = cuda::k_pin_max_slices;
  std::size_t pin_headroom_bytes = 0;
  std::size_t piece_soft_cap_bytes = 0;
  core::PlacementOrder placement_order = core::PlacementOrder::interleaved;
  std::filesystem::path config_json;
};

class DitWeights {
 public:
  DitWeights();
  ~DitWeights() noexcept;
  DitWeights(DitWeights&&) noexcept;
  DitWeights& operator=(DitWeights&&) noexcept;
  DitWeights(const DitWeights&) = delete;
  DitWeights& operator=(const DitWeights&) = delete;

  static DitWeights prepare_layout(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts);
  static DitWeights load(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
                         cudaStream_t stream);
  static DitWeights load(const std::filesystem::path& checkpoint_path, cudaStream_t stream);

  int min_ring_slots() const noexcept;
  std::span<const std::size_t> piece_bytes_table() const noexcept { return piece_bytes_table_; }
  std::size_t max_piece_bytes() const noexcept { return max_piece_bytes_; }
  std::size_t upload_scratch_bytes() const noexcept { return upload_scratch_bytes_; }
  std::uint64_t realize_count() const noexcept { return realize_count_; }

  void realize(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream);
  bool rebudget(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream);
  void release_vram() noexcept;
  void release_all() noexcept;

  const Config& config() const noexcept { return cfg_; }
  const WeightLoadOptions& options() const noexcept { return opts_; }
  const QuantSummary& quant_summary() const noexcept { return quant_; }
  const core::TierPlan& tier_plan() const noexcept { return plan_; }  // dead-wiring-ok: L0 tier-residency test inspection accessor
  PieceSummary summary() const noexcept;
  std::uint64_t weights_hash() const noexcept { return weights_hash_; }
  std::uint64_t tier_layout_hash() const noexcept { return tier_layout_hash_; }

  int piece_count() const noexcept;
  int adapter_piece() const noexcept { return 0; }
  const LayerPieces& layer_pieces(int layer) const;
  std::size_t piece_bytes(int piece) const;
  core::ResidencyTier piece_tier(int piece) const;
  const std::byte* resident_ptr(int piece) const noexcept;
  const Pieces& stream_pieces() const noexcept { return stream_pieces_; }
  std::size_t post_upload_scratch_bytes() const noexcept { return post_upload_scratch_bytes_; }
  const RingPostUpload* post_upload() const noexcept;
  int stream_index(int piece) const noexcept;
  PinnedUploader* uploader() const noexcept { return uploader_.get(); }

  std::size_t tier1_pinned_bytes() const noexcept;
  std::size_t tier2_converted_bytes() const noexcept;
  std::size_t vram_mapped_bytes() const noexcept { return vram_heap_.mapped_bytes(); }

  AdapterWeights bind_adapters(const std::byte* adapter_dev) const;
  LayerAttnWeights bind_layer_attn(int layer, const std::byte* attn_dev) const;
  LayerDenseMlpWeights bind_layer_mlp(int layer, const std::byte* mlp_dev, const std::byte* down_dev = nullptr) const;
  PieceSpan merge_linear_span(int layer) const;
  linear::ext::Weight bind_layer_merge_linear(int layer, const std::byte* merge_span_base) const;
  MoeHeadWeights bind_moe_head(int layer, int head, const std::byte* w13_dev, const std::byte* w2_dev = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Config cfg_{};
  QuantSummary quant_{};
  WeightLoadOptions opts_{};
  core::TierPlan plan_{};
  std::vector<LayerPieces> layers_;
  std::vector<std::size_t> piece_bytes_table_;
  std::size_t max_piece_bytes_ = 0;
  std::size_t upload_scratch_bytes_ = 0;
  std::vector<std::size_t> vram_offsets_;
  std::vector<int> stream_indices_;
  Heap vram_heap_;
  std::vector<std::unique_ptr<Pinned>> tier1_slabs_;
  std::vector<std::vector<std::byte>> tier2_converted_;
  Pieces stream_pieces_;
  std::size_t post_upload_scratch_bytes_ = 0;
  std::size_t last_vram_budget_ = 0;
  std::unique_ptr<PinnedUploader> uploader_;
  std::uint64_t weights_hash_ = 0;
  std::uint64_t tier_layout_hash_ = 0;
  std::uint64_t realize_count_ = 0;
  bool tier1_partial_pin_ = false;
  bool has_post_upload_ = false;

  void build_layout();
  void realize_tiers(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream);
  bool try_incremental_demote(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream);
  void ensure_uploader_pinned_or_spill_tier1(bool already_pinned);
  void rebuild_stream_metadata();
  void compute_tier_layout_hash() noexcept;
};

}  // namespace tela::models::magi2

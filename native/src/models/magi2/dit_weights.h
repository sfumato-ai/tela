#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/tier_plan.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "models/common/checkpoint.h"
#include "models/magi2/config.h"
#include "models/magi2/options.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace tela::models::magi2 {

void set_thread_checkpoint_meta(std::shared_ptr<const checkpoint::Meta> meta) noexcept;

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

struct LayerPieces {
  int attn_piece = -1;
  int mlp_piece = -1;
  int mlp_down_piece = -1;
  int first_moe_piece = -1;
  int moe_pieces_per_head = 0;
  int moe_head_begin = 0;
  int moe_head_count = 0;

  constexpr int moe_w13_piece(int head) const noexcept {
    if (first_moe_piece < 0 || moe_pieces_per_head <= 0 || head < moe_head_begin ||
        head >= moe_head_begin + moe_head_count) return -1;
    return first_moe_piece + (head - moe_head_begin) * moe_pieces_per_head;
  }

  constexpr int moe_w2_piece(int head) const noexcept {
    const int w13 = moe_w13_piece(head);
    if (w13 < 0) return -1;
    return w13 + (moe_pieces_per_head > 1 ? 1 : 0);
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

class SharedResidentStage {
 public:
  class Participant {
   public:
    Participant(SharedResidentStage& stage, int rank);
    ~Participant() noexcept;
    Participant(const Participant&) = delete;
    Participant& operator=(const Participant&) = delete;

   private:
    SharedResidentStage* stage_ = nullptr;
    SharedResidentStage* previous_ = nullptr;
    int rank_ = -1;
    int uncaught_ = 0;
  };

  explicit SharedResidentStage(int participants);
  ~SharedResidentStage() noexcept;
  SharedResidentStage(const SharedResidentStage&) = delete;
  SharedResidentStage& operator=(const SharedResidentStage&) = delete;

  void prepare(std::size_t bytes);
  std::vector<std::size_t> register_plan(int rank, std::vector<std::size_t> shared_pieces);
  using StageFn = std::function<void(std::byte*)>;
  void upload(std::size_t seq, std::size_t bytes, const StageFn& stage_fn, void* dst_dev, cudaStream_t stream);
  static SharedResidentStage* current() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  void enter() noexcept;
  void leave(int rank, bool failed) noexcept;
};

struct WeightLoadOptions {
  int device = 0;
  int moe_shard_rank = 0;
  int moe_shard_count = 1;
  std::optional<std::size_t> vram_budget_bytes;
  std::size_t vram_work_reserve_bytes = 0;
  std::optional<std::size_t> host_pin_budget_bytes;
  std::size_t slab_max_bytes = cuda::k_pin_slice_bytes;
  std::size_t max_slabs = cuda::k_pin_max_slices;
  std::size_t pin_headroom_bytes = 0;
  std::size_t piece_soft_cap_bytes = std::size_t(1536) << 20;
  HostWeights host_weights = HostWeights::pinned;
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

  static DitWeights load(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
                         cudaStream_t stream);
  static DitWeights load(const std::filesystem::path& checkpoint_path, cudaStream_t stream);

  bool rebudget(std::optional<std::size_t> new_vram_budget_bytes, cudaStream_t stream);
  void release_vram() noexcept;
  void release_all() noexcept;

  const Config& config() const noexcept { return cfg_; }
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
  int stream_index(int piece) const noexcept;
  PinnedUploader* uploader() const noexcept { return uploader_.get(); }

  std::size_t tier1_pinned_bytes() const noexcept;
  std::size_t vram_mapped_bytes() const noexcept { return vram_heap_.mapped_bytes(); }

  AdapterWeights bind_adapters(const std::byte* adapter_dev) const;
  LayerAttnWeights bind_layer_attn(int layer, const std::byte* attn_dev) const;
  LayerDenseMlpWeights bind_layer_mlp(int layer, const std::byte* mlp_dev, const std::byte* down_dev = nullptr) const;
  MoeHeadWeights bind_moe_head(int layer, int head, const std::byte* w13_dev, const std::byte* w2_dev = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Config cfg_{};
  QuantSummary quant_{};
  WeightLoadOptions opts_{};
  core::TierPlan plan_{};
  std::vector<LayerPieces> layers_;
  std::vector<std::size_t> vram_offsets_;
  std::vector<int> stream_indices_;
  Heap vram_heap_;
  std::vector<std::unique_ptr<Pinned>> tier1_slabs_;
  std::vector<std::vector<std::byte>> tier2_converted_;
  Pieces stream_pieces_;
  std::unique_ptr<PinnedUploader> uploader_;
  std::uint64_t weights_hash_ = 0;
  std::uint64_t tier_layout_hash_ = 0;
  bool tier1_partial_pin_ = false;
  bool is_parked_ = false;

  void build_layout();
  bool upload_resident(cudaStream_t stream, bool retain_host, SharedResidentStage* shared_stage = nullptr);
  void realize_tiers(std::optional<std::size_t> explicit_vram_budget, cudaStream_t stream,
                     SharedResidentStage* shared_stage = nullptr);
  void stage_piece_into_host(int piece_idx, std::byte* dst) const;
  std::vector<Copy> build_tier2_copies(int piece_idx);
  void compute_tier_layout_hash() noexcept;
};

}  // namespace tela::models::magi2

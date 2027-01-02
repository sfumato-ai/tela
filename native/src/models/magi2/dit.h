#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "lora/lora.h"
#include "models/common/observer.h"
#include "models/magi2/config.h"
#include "models/magi2/dit_weights.h"
#include "nn/ctx.h"
#include "plan/plan.h"
#include "plan/types.h"

#include <seppia/gpu_facts.h>
#include <seppia_shim/moe.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace tela::models::magi2 {

class HessianCapture;

struct ForwardInput {
  const float* video_rows_f32 = nullptr;
  const float* audio_rows_f32 = nullptr;
  const __nv_bfloat16* text_rows_bf16 = nullptr;
  const float* coords_f32 = nullptr;
  const float* raw_t_f32 = nullptr;
  const std::int32_t* perm = nullptr;
  const std::int32_t* inv_perm = nullptr;
  float* video_out_f32 = nullptr;
  float* audio_out_f32 = nullptr;
  int total_rows = 0;
  int valid_rows = 0;
  int main_video_rows = 0;
  int main_audio_rows = 0;
  std::array<int, 3> sizes{};
  std::array<int, 3> video_grid{};
  int fps_mode = 0;
  float sigma = 1.0f;
  bool spark_enabled = false;
  float spark_topk = 0.25f;
  int qkv_chunk = 0;
  const plan::Settings* plan_settings = nullptr;
  const plan::Layout* plan_layout = nullptr;
  plan::Resources* plan_resources = nullptr;
  void* plan_state = nullptr;
  int step = 0;
  int steps = 1;
  std::uint64_t skip_layer_mask = 0;
  bool is_window_rope_global = false;
  double window_rope_origin = 0.0;
  int pin_video_begin = 0;
  int pin_video_end = 0;
  int pin_audio_begin = 0;
  int pin_audio_end = 0;
};

struct GraphKey {
  int device = -1;
  int s = 0;
  int valid = 0;
  int main_video_rows = 0;
  int main_audio_rows = 0;
  int l_video = 0;
  int l_audio = 0;
  int l_text = 0;
  int fps_mode = 0;
  WeightFormat w13_format = WeightFormat::bf16;
  WeightFormat w2_format = WeightFormat::bf16;
  std::uint64_t weights_hash = 0;
  std::uint64_t lora_generation = 0;
  std::uintptr_t sigma_slot_ptr = 0;
  std::uintptr_t sinks_ptr = 0;
  bool spark_enabled = false;
  float spark_topk = 0.0f;
  std::uintptr_t spark_perm_ptr = 0;
  std::array<int, 3> spark_video_grid{};
  int qkv_chunk = 0;
  int active_rows = 0;
  attn::Reuse reuse_mode = attn::Reuse::none;
  int reuse_depth = 0;
  std::uint64_t tier_layout_hash = 0;
  std::uintptr_t video_in_ptr = 0;
  std::uintptr_t audio_in_ptr = 0;
  std::uintptr_t text_in_ptr = 0;
  std::uintptr_t coords_ptr = 0;
  std::uintptr_t raw_t_ptr = 0;
  std::uintptr_t perm_ptr = 0;
  std::uintptr_t inv_perm_ptr = 0;
  std::uintptr_t video_out_ptr = 0;
  std::uintptr_t audio_out_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  int moe_token_chunk = 0;
  bool allow_w2_hoist = true;
  std::uintptr_t stream_ptr = 0;
  std::uint64_t skip_layer_mask = 0;
  bool is_window_rope_global = false;
  std::uint64_t window_rope_origin_bits = 0;
  int pin_video_begin = 0;
  int pin_video_end = 0;
  int pin_audio_begin = 0;
  int pin_audio_end = 0;

  bool operator==(const GraphKey&) const noexcept = default;
};

enum class ResidencyMode : std::uint8_t { live, all_resident, all_streamed };

struct ScratchConfig {
  int moe_chunk = k_min_moe_token_chunk;
  int reuse_tail_rows = 0;
  ResidencyMode residency = ResidencyMode::live;
  bool allow_w2_hoist = true;
  bool capturing_hessian = false;
};

struct WorkloadShape {
  int total_rows = 0;
  int valid_rows = 0;
  std::array<int, 3> sizes{};
  bool spark_enabled = false;
  int reuse_tail_rows = 0;
  int qkv_chunk = 0;
  int uncond_total_rows = 0;
  std::array<int, 3> uncond_sizes{};
  bool capturing_hessian = false;
};

class Dit {
 public:
  Dit() = default;
  ~Dit() noexcept;
  Dit(Dit&&) noexcept;
  Dit& operator=(Dit&&) noexcept;
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  void prepare_layout(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
                      const gpu::Profile& profile, std::span<const lora::File> loras = {});
  void set_planned_loras(std::span<const lora::File> files);
  void realize_plan(const VramPlan& vp, const WeightBudgetConfig& budget, cudaStream_t stream,
                    std::span<const lora::File> loras = {});
  void load(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
            const gpu::Profile& profile, cudaStream_t stream, const WorkloadShape* workload = nullptr,
            std::span<const lora::File> loras = {});
  void set_loras(std::span<const lora::File> files, cudaStream_t stream);
  void set_cuda_graph(plan::CudaGraph mode) noexcept;
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }
  void set_observer(model::StepObserver* obs) noexcept { observer_ = obs; }
  void set_step_context(int step, int total_steps) noexcept {
    cur_step_ = step;
    total_steps_ = total_steps;
  }
  void set_hessian_capture(HessianCapture* cap) noexcept { hessian_capture_ = cap; }

  bool rebudget(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream);
  void release_phase_scratch(cudaStream_t stream) noexcept;
  void park_unpinned(cudaStream_t stream) noexcept;
  void free_vram(cudaStream_t stream) noexcept { park_unpinned(stream); }
  void release_vram(cudaStream_t stream) noexcept;
  void release_all() noexcept;

  std::size_t moe_bytes_per_token() const noexcept;
  std::size_t base_scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled = false,
                                 int qkv_chunk = 0, const ScratchConfig& scratch = {}) const;
  std::size_t planned_perm_bytes(int total_rows, bool spark_enabled, bool reuse_active = false) const;
  std::size_t fixed_vram_bytes() const noexcept;
  std::size_t phase_scratch_bytes() const noexcept;
  VramPlan make_vram_plan(const WorkloadShape& wl, std::size_t extra_fixed_bytes, std::size_t owned_vram_bytes,
                          const WeightBudgetConfig& budget) const;

  std::size_t measure_scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled,
                                    int qkv_chunk, const ScratchConfig& scratch) const;
  std::size_t scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled = false,
                            int reuse_tail_rows = 0, int qkv_chunk = 0) const;
  std::size_t ring_bytes() const noexcept;
  void prepare_workspace(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled = false,
                         int reuse_tail_rows = 0, int qkv_chunk = 0, WorkspacePlan plan = {});
  void forward(const ForwardInput& in, cudaStream_t stream);

  bool is_loaded() const noexcept { return loaded_; }
  bool has_layout() const noexcept { return has_layout_; }
  const Config& config() const noexcept { return weights_.config(); }
  const DitWeights& weights() const noexcept { return weights_; }
  std::size_t vram_bytes() const noexcept;
  std::uint64_t lora_generation() const noexcept { return lora_generation_; }
  int graph_captures() const noexcept { return graph_captures_; }  // dead-wiring-ok: L0 graph test inspection accessor
  int graph_replays() const noexcept { return graph_replays_; }  // dead-wiring-ok: L0 graph test inspection accessor
  const std::optional<GraphKey>& last_graph_key() const noexcept { return graph_key_; }  // dead-wiring-ok: L0 graph test inspection accessor
  int moe_token_chunk() const noexcept { return moe_token_chunk_; }
  int ring_slots() const noexcept { return ring_slots_; }
  bool allow_w2_hoist() const noexcept { return allow_w2_hoist_; }

 private:
  struct LayerLoras {
    std::array<std::vector<lora::Factors>, 3> qkv;
    std::array<std::vector<lora::Factors>, 3> proj;
    std::array<std::vector<lora::Factors>, 3> mm_gu;
    std::array<std::vector<lora::Factors>, 3> mm_dn;
    std::vector<lora::Factors> split;
    std::vector<lora::Factors> merge;
    std::vector<lora::Factors> shared_gu;
    std::vector<lora::Factors> shared_dn;
    std::array<std::vector<lora::Factors>, 3> mod_gu;
    std::array<std::vector<lora::Factors>, 3> mod_dn;
  };

  struct RingKey {
    std::uintptr_t pieces_ptr = 0;
    std::uintptr_t arena_ptr = 0;
    int slots = 0;
    std::size_t slot_bytes = 0;
    std::size_t piece_count = 0;
    std::uint64_t tier_layout_hash = 0;
    std::uintptr_t uploader_ptr = 0;
    std::uintptr_t stream_ptr = 0;
    std::size_t post_scratch_bytes = 0;
    std::uintptr_t post_upload_ptr = 0;

    bool operator==(const RingKey&) const noexcept = default;
  };

  bool is_cancelled() const noexcept {
    return (cancel_flag_ != nullptr && cancel_flag_->load(std::memory_order_acquire)) ||
           (observer_ != nullptr && observer_->should_cancel());
  }
  void clear_graph() noexcept;
  void clear_ring() noexcept;
  void release_arenas() noexcept;
  void ensure_sigma_slot();
  void ensure_spark_perm(int sparse_rows, std::array<int, 3> video_grid, cudaStream_t stream);
  void ensure_active_perm(int active_rows, cudaStream_t stream);
  void populate_scratch_plan_input(VramPlanInput& pin, const WorkloadShape& wl, ResidencyMode mode,
                                   bool capturing_hessian) const;
  GraphKey make_graph_key(const ForwardInput& in, cudaStream_t stream) const noexcept;
  void execute_forward(nn::Ctx& c, const ForwardInput& in, Ring* ring, cudaStream_t stream,
                       const ScratchConfig& scratch) const;

  DitWeights weights_;
  bool has_layout_ = false;
  bool loaded_ = false;
  int device_ = 0;
  gpu::Profile profile_{};
  seppia::gpu::Facts seppia_facts_{};
  seppia::kernels::moe::LaunchConfig moe_cfg_{};
  attn::Device attn_dev_{};
  attn::Path attn_path_ = attn::Path::mma_int8;
  attn::Path spark_path_ = attn::Path::mma_int8;
  plan::CudaGraph cuda_graph_mode_ = plan::CudaGraph::auto_;

  Arena scratch_arena_;
  Arena ring_arena_;
  Arena lora_arena_;
  Arena sigma_arena_;
  Arena spark_perm_arena_;
  Arena active_perm_arena_;
  int spark_perm_rows_ = 0;
  std::array<int, 3> spark_perm_grid_{};
  std::size_t spark_key_perm_off_ = 0;
  std::size_t spark_samples_off_ = 0;
  int active_perm_rows_ = 0;
  int ring_slots_ = 0;
  int moe_token_chunk_ = k_min_moe_token_chunk;
  bool allow_w2_hoist_ = true;
  std::unique_ptr<Ring> ring_;
  std::optional<RingKey> ring_key_;
  std::vector<LayerLoras> layer_loras_;
  std::size_t planned_lora_bytes_ = 0;
  std::uint64_t lora_generation_ = 0;

  cudaGraphExec_t graph_exec_ = nullptr;
  std::optional<GraphKey> graph_key_;
  int graph_captures_ = 0;
  int graph_replays_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  model::StepObserver* observer_ = nullptr;
  HessianCapture* hessian_capture_ = nullptr;
  int cur_step_ = 0;
  int total_steps_ = 0;
};

}  // namespace tela::models::magi2

#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/function_ref.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "lora/lora.h"
#include "models/magi2/config.h"
#include "models/magi2/dit_weights.h"
#include "models/magi2/options.h"
#include "models/magi2/schedule.h"
#include "nn/ctx.h"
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
  std::array<int, 3> sizes{};
  int fps_mode = 0;
  float sigma = 1.0f;
  bool spark_enabled = false;
  float spark_topk = 0.25f;
  std::uint64_t skip_layer_mask = 0;
};

enum class EvalBranch : std::uint8_t {
  cond,
  uncond,
  slg,
};

struct VelocityEval {
  const float* x_vid = nullptr;
  const float* x_aud = nullptr;
  float* v_vid_out = nullptr;
  float* v_aud_out = nullptr;
  float sigma_v = 0.0f;
  float sigma_a = 0.0f;
  EvalBranch branch = EvalBranch::cond;
  std::uint64_t skip_layer_mask = 0;
};

struct SamplingRequest {
  float* d_vid = nullptr;
  float* d_aud = nullptr;
  const float* d_clean_vid = nullptr;
  const float* d_mask_vid = nullptr;
  const float* d_clean_aud = nullptr;
  const float* d_mask_aud = nullptr;
  const float* d_init_vid = nullptr;
  const float* d_init_aud = nullptr;
  int vid_channels = 48;
  std::size_t vid_spatial = 0;
  int aud_channels = 64;
  std::size_t aud_spatial = 0;
  bool video_all_locked = false;
  bool audio_all_locked = false;
  bool mix_initial_latent = false;
  Schedule sched{};
  SamplerKind sampler = SamplerKind::euler;
  float cfg_scale = 1.0f;
  GuidanceSpec guidance{};
  float video_shift = 7.0f;
  float audio_shift = 3.0f;
  const std::atomic<bool>* cancel_flag = nullptr;
};

void run_sampling_loop(const SamplingRequest& req, Arena& scratch_arena,
                       FunctionRef<void(const VelocityEval&)> eval_velocity,
                       FunctionRef<void(int step, int steps, double step_ms)> on_step, cudaStream_t stream);

struct GraphKey {
  int device = -1;
  int s = 0;
  int valid = 0;
  int main_video_rows = 0;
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
  std::uintptr_t stream_ptr = 0;
  std::uint64_t skip_layer_mask = 0;

  bool operator==(const GraphKey&) const noexcept = default;
};

class Dit {
 public:
  Dit() = default;
  ~Dit() noexcept;
  Dit(Dit&&) noexcept;
  Dit& operator=(Dit&&) noexcept;
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  void load(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
            const gpu::Profile& profile, cudaStream_t stream);
  void set_loras(std::span<const lora::File> files, cudaStream_t stream);
  void set_cuda_graph(plan::CudaGraph mode) noexcept;
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  bool rebudget(std::optional<std::size_t> new_vram_budget_bytes, cudaStream_t stream);
  void free_vram(cudaStream_t stream);
  void release_vram(cudaStream_t stream) noexcept;
  void release_all() noexcept;

  std::size_t scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes,
                            bool spark_enabled = false) const;
  std::size_t ring_bytes() const noexcept;
  std::size_t workspace_growth_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes,
                                     bool spark_enabled = false) const;
  void prepare_workspace(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled = false);
  void forward(const ForwardInput& in, cudaStream_t stream);

  bool is_loaded() const noexcept { return loaded_; }
  const Config& config() const noexcept { return weights_.config(); }
  const DitWeights& weights() const noexcept { return weights_; }
  std::size_t vram_bytes() const noexcept;
  std::uint64_t lora_generation() const noexcept { return lora_generation_; }
  int graph_captures() const noexcept { return graph_captures_; }  // dead-wiring-ok: L0 graph test inspection accessor
  int graph_replays() const noexcept { return graph_replays_; }  // dead-wiring-ok: L0 graph test inspection accessor
  const std::optional<GraphKey>& last_graph_key() const noexcept { return graph_key_; }  // dead-wiring-ok: L0 graph test inspection accessor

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

    bool operator==(const RingKey&) const noexcept = default;
  };

  void clear_graph() noexcept;
  void clear_ring() noexcept;
  void release_arenas() noexcept;
  void ensure_sigma_slot();
  void ensure_spark_perm(int sparse_rows, cudaStream_t stream);
  GraphKey make_graph_key(const ForwardInput& in, cudaStream_t stream) const noexcept;
  void execute_forward(nn::Ctx& c, const ForwardInput& in, Ring* ring, cudaStream_t stream) const;

  DitWeights weights_;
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
  int spark_perm_rows_ = 0;
  int ring_slots_ = 0;
  std::unique_ptr<Ring> ring_;
  std::optional<RingKey> ring_key_;
  std::vector<LayerLoras> layer_loras_;
  std::uint64_t lora_generation_ = 0;

  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
  std::optional<GraphKey> graph_key_;
  int graph_captures_ = 0;
  int graph_replays_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
};

}  // namespace tela::models::magi2

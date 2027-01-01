#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "gpu/device_mesh.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "lora/lora.h"
#include "models/magi2/config.h"
#include "models/magi2/dit_weights.h"
#include "nn/ctx.h"
#include "plan/types.h"

#include <seppia/gpu_facts.h>
#include <seppia_shim/moe.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::magi2 {

class MeshBarrier {
 public:
  explicit MeshBarrier(int ranks) : ranks_(ranks) {}

  void wait() {
    std::unique_lock<std::mutex> lock(mu_);
    if (failed_) throw std::runtime_error(message_.empty() ? "magi2 mesh: peer rank failed" : message_);
    const int generation = generation_;
    if (++arrived_ == ranks_) {
      arrived_ = 0;
      ++generation_;
      cv_.notify_all();
      return;
    }
    cv_.wait(lock, [&] { return generation_ != generation || failed_; });
    if (failed_) throw std::runtime_error(message_.empty() ? "magi2 mesh: peer rank failed" : message_);
  }

  void fail(std::string message) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!failed_) {
      failed_ = true;
      message_ = std::move(message);
    }
    cv_.notify_all();
  }

 private:
  int ranks_ = 0;
  int arrived_ = 0;
  int generation_ = 0;
  bool failed_ = false;
  std::string message_;
  std::mutex mu_;
  std::condition_variable cv_;
};

struct MeshForward {
  const gpu::DeviceMesh* mesh = nullptr;
  int rank = 0;
  int total_rows = 0;
  std::array<int, 3> full_sizes{};
  int full_main_video_rows = 0;
  int row_start = 0;
  int row_count = 0;
  const std::vector<int>* row_starts = nullptr;
  const std::vector<int>* row_counts = nullptr;
  __nv_bfloat16* buf0 = nullptr;
  __nv_bfloat16* buf1 = nullptr;
  __nv_bfloat16* buf2 = nullptr;
  __nv_bfloat16* buf3 = nullptr;
  __nv_bfloat16* k_pack = nullptr;
  __nv_bfloat16* v_pack = nullptr;
  __nv_bfloat16* k_full = nullptr;
  __nv_bfloat16* v_full = nullptr;
  float* anchor_partial = nullptr;
  float* anchor_exchange = nullptr;
  float* anchor = nullptr;
  const std::vector<__nv_bfloat16*>* buf0_all = nullptr;
  const std::vector<__nv_bfloat16*>* buf1_all = nullptr;
  const std::vector<__nv_bfloat16*>* buf2_all = nullptr;
  const std::vector<__nv_bfloat16*>* buf3_all = nullptr;
  const std::vector<__nv_bfloat16*>* k_pack_all = nullptr;
  const std::vector<__nv_bfloat16*>* v_pack_all = nullptr;
  const std::vector<float*>* anchor_partial_all = nullptr;
  cudaStream_t p2p_stream = nullptr;
  cudaStream_t p2p_stream2 = nullptr;
  cudaStream_t p2p_stream3 = nullptr;
  cudaStream_t p2p_stream4 = nullptr;
  cudaEvent_t p2p_pull_done = nullptr;
  cudaEvent_t* p2p_input_ready = nullptr;
  cudaEvent_t p2p_pack_done = nullptr;
  cudaEvent_t* p2p_pack_done_all = nullptr;
  cudaEvent_t p2p_output_join = nullptr;
  cudaEvent_t p2p_output_done = nullptr;
  cudaEvent_t* p2p_output_done_all = nullptr;
  MeshBarrier* barrier = nullptr;
};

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
  int kv_rows = 0;
  int mesh_rank = 0;
  int mesh_ranks = 1;
  int mesh_total_rows = 0;
  int dense_rows = 0;
  const MeshForward* mesh = nullptr;
};

struct GraphKey {
  int device = -1;
  int s = 0;
  int kv_rows = 0;
  int valid = 0;
  int main_video_rows = 0;
  int l_video = 0;
  int l_audio = 0;
  int l_text = 0;
  int fps_mode = 0;
  int mesh_rank = 0;
  int mesh_ranks = 1;
  int mesh_total_rows = 0;
  int dense_rows = 0;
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
                            bool spark_enabled = false, int kv_rows = 0, int mesh_ranks = 1,
                            int mesh_rank = 0, int mesh_total_rows = 0, int dense_rows = 0) const;
  std::size_t ring_bytes() const noexcept;
  std::size_t workspace_growth_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes,
                                     bool spark_enabled = false, int kv_rows = 0, int mesh_ranks = 1,
                                     int mesh_rank = 0, int mesh_total_rows = 0, int dense_rows = 0) const;
  void prepare_workspace(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled = false,
                         int kv_rows = 0, int mesh_ranks = 1, int mesh_rank = 0, int mesh_total_rows = 0,
                         int dense_rows = 0);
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
    std::vector<lora::Factors> shared_gu;
    std::vector<lora::Factors> shared_dn;
    std::array<std::vector<lora::Factors>, 3> mod_gu;
    std::array<std::vector<lora::Factors>, 3> mod_dn;
  };

  void clear_graph() noexcept;
  void release_arenas() noexcept;
  void ensure_sigma_slot();
  void ensure_spark_perm(int sparse_rows, cudaStream_t stream);
  GraphKey make_graph_key(const ForwardInput& in, cudaStream_t stream) const noexcept;
  void execute_forward(nn::Ctx& c, const ForwardInput& in, std::unique_ptr<Ring>* ring_owner,
                       cudaStream_t stream) const;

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

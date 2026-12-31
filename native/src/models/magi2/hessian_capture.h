#pragma once

#include "core/admission.h"
#include "core/arena.h"
#include "models/common/hessian.h"
#include "models/magi2/config.h"
#include "models/magi2/quant_plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace tela::models::magi2 {

struct HessianCaptureConfig {
  int device = 0;
  std::filesystem::path out_dir;
  Config model_cfg{};
  std::string checkpoint_hash;
  std::vector<int> capture_steps;
  HessianProvenance provenance{};
  std::size_t vram_cap_bytes = 0;
};

class HessianCapture {
 public:
  explicit HessianCapture(const HessianCaptureConfig& cfg);
  ~HessianCapture() noexcept;
  HessianCapture(const HessianCapture&) = delete;
  HessianCapture& operator=(const HessianCapture&) = delete;

  void begin_step(int step);
  bool is_recording_active() const noexcept { return active_; }
  std::size_t vram_bytes() const noexcept;
  static std::size_t required_vram_bytes(const Config& cfg);

  void record_qkv(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset, const std::array<int, 3>& sizes,
                  cudaStream_t stream);
  void record_proj(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset, const std::array<int, 3>& sizes,
                   cudaStream_t stream);
  void record_mm_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                         const std::array<int, 3>& sizes, cudaStream_t stream);
  void record_mm_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset, const std::array<int, 3>& sizes,
                      cudaStream_t stream);
  void record_split(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset, const std::array<int, 3>& sizes,
                    cudaStream_t stream);
  void record_shared_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                             const std::array<int, 3>& sizes, cudaStream_t stream);
  void record_shared_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                          const std::array<int, 3>& sizes, cudaStream_t stream);
  void record_modality_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                               const std::array<int, 3>& sizes, cudaStream_t stream);
  void record_modality_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                            const std::array<int, 3>& sizes, cudaStream_t stream);
  void record_merge(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset, const std::array<int, 3>& sizes,
                    cudaStream_t stream);
  void record_moe_w13(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream);
  void record_moe_w2(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream);

  void flush_layer(int layer, cudaStream_t stream);
  void finalize(cudaStream_t stream);

 private:
  struct DenseSlot {
    std::string tag;
    int dim = 0;
    int blk = 0;
    int nblk = 0;
    std::size_t tri_len = 0;
    std::array<std::size_t, 2> dev_off_floats = {0, 0};
    std::array<std::uint64_t, 2> tokens = {0, 0};
  };

  struct LayerDenseSlots {
    std::vector<DenseSlot> slots;
    int qkv = -1;
    int proj = -1;
    int mm_gu = -1;
    int mm_dn = -1;
    int split = -1;
    int shared_gu = -1;
    int shared_dn = -1;
    int modality_gu = -1;
    int modality_dn = -1;
    int merge = -1;
  };

  void check_finite_async(const __nv_bfloat16* x_dev, std::size_t elems, cudaStream_t stream);
  void verify_and_reset_finite(cudaStream_t stream);
  void record_dense(int layer, int slot_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                    const std::array<int, 3>& sizes, cudaStream_t stream);
  int moe_w13_index(int layer, int head) const noexcept;
  int moe_w2_index(int layer, int head) const noexcept;
  void flush_dense_layer(int layer, cudaStream_t stream);
  void export_moe_htri();
  void write_manifest();

  HessianCaptureConfig cfg_;
  admission::Ledger::Grant disk_grant_;
  Arena work_arena_;
  std::int32_t* d_bad_flag_ = nullptr;
  float* d_gram_ws_ = nullptr;
  std::byte* d_blas_ws_ = nullptr;
  float* d_layer_tri_ = nullptr;
  std::size_t layer_tri_floats_ = 0;
  std::vector<float> h_layer_tri_;
  std::unique_ptr<model::hessian::Capture> moe_cap_;
  std::vector<LayerDenseSlots> layer_dense_;
  std::vector<int> moe_w13_idx_;
  std::vector<int> moe_w2_idx_;
  std::vector<int> recorded_steps_;
  bool active_ = false;
  bool any_finite_checked_ = false;
  bool finalized_ = false;
};

}  // namespace tela::models::magi2

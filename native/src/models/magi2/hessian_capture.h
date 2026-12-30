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
  std::filesystem::path out_dir;
  Config model_cfg{};
  std::string checkpoint_hash;
  std::vector<int> capture_steps;
  HessianProvenance provenance{};
};

class HessianCapture {
 public:
  explicit HessianCapture(const HessianCaptureConfig& cfg);
  ~HessianCapture() = default;
  HessianCapture(const HessianCapture&) = delete;
  HessianCapture& operator=(const HessianCapture&) = delete;

  void begin_step(int step) noexcept;
  bool is_recording_active() const noexcept { return active_; }
  std::size_t vram_bytes() const noexcept;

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
  void record_merge(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset, const std::array<int, 3>& sizes,
                    cudaStream_t stream);
  void record_moe_w13(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream);
  void record_moe_w2(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream);

  void flush_layer(cudaStream_t stream);
  void finalize(cudaStream_t stream);

 private:
  struct DenseLayerIndices {
    int qkv = -1;
    int proj = -1;
    int mm_gu = -1;
    int mm_dn = -1;
    int split = -1;
    int shared_gu = -1;
    int shared_dn = -1;
    int merge = -1;
  };

  void check_finite(const __nv_bfloat16* x_dev, std::size_t elems, const char* label, cudaStream_t stream);
  void record_dense(int idx, int dim, const __nv_bfloat16* x_dev, int rows, int row_offset,
                    const std::array<int, 3>& sizes, const char* label, cudaStream_t stream);
  int moe_w13_index(int layer, int head) const noexcept;
  int moe_w2_index(int layer, int head) const noexcept;
  void export_moe_htri();
  void write_manifest();

  HessianCaptureConfig cfg_;
  admission::Ledger::Grant disk_grant_;
  Arena flag_arena_;
  std::int32_t* d_bad_flag_ = nullptr;
  std::unique_ptr<model::hessian::Capture> dense_cap_;
  std::unique_ptr<model::hessian::Capture> moe_cap_;
  std::vector<DenseLayerIndices> dense_idx_;
  std::vector<int> moe_w13_idx_;
  std::vector<int> moe_w2_idx_;
  std::vector<int> recorded_steps_;
  bool active_ = false;
  bool finalized_ = false;
};

}  // namespace tela::models::magi2

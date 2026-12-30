#pragma once

#include "core/arena.h"
#include "models/magi2/config.h"
#include "models/magi2/quant_policy.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tela::models::magi2 {

struct QuantizeOptions {
  QuantProfile profile = QuantProfile::int8_convrot;
  int device = 0;
  std::size_t max_shard_bytes = std::size_t(8) << 30;
  bool search_4over6 = true;
  std::filesystem::path config_json;
};

struct QuantizeReport {
  std::size_t shard_count = 0;
  std::size_t total_tensors = 0;
  std::size_t bf16_passthrough_tensors = 0;
  std::size_t int8_convrot_tensors = 0;
  std::size_t nvfp4_tensors = 0;
  std::size_t total_output_bytes = 0;
  std::filesystem::path index_path;
};

QuantizeReport quantize_checkpoint(const std::filesystem::path& src_checkpoint,
                                   const std::filesystem::path& out_dir, const QuantizeOptions& opts,
                                   cudaStream_t stream);

class MoeHessianCapture {
 public:
  explicit MoeHessianCapture(const Config& cfg, int device = 0);

  std::size_t estimated_bytes() const noexcept { return estimated_bytes_; }
  int moe_layer_count() const noexcept { return moe_layers_; }  // dead-wiring-ok: Wave M4 Hessian capture inspection API

  void record_head(int layer, int head, bool is_down, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream);
  void record_expert_rms(int layer, int head, int expert, bool is_down, std::span<const float> sum_sq,
                         std::uint64_t tokens);

  std::uint64_t head_tokens(int layer, int head, bool is_down) const;
  std::vector<double> solve_cholesky_f64(int layer, int head, bool is_down, double delta = 0.01,
                                         double min_diag_floor = 1e-6) const;
  std::vector<float> expert_rms(int layer, int head, int expert, bool is_down) const;
  void save_atomic(const std::filesystem::path& out_path) const;

 private:
  struct HeadGram {
    std::vector<float> upper_tri;
    std::uint64_t tokens = 0;
  };
  struct ExpertDiag {
    std::vector<float> sum_sq;
    std::uint64_t tokens = 0;
  };

  std::size_t head_slot(int layer, int head) const;
  std::size_t expert_slot(int layer, int head, int expert) const;

  Config cfg_{};
  int device_ = 0;
  int moe_layers_ = 0;
  std::size_t estimated_bytes_ = 0;
  std::vector<HeadGram> gram_up_;
  std::vector<HeadGram> gram_down_;
  std::vector<ExpertDiag> diag_up_;
  std::vector<ExpertDiag> diag_down_;
  Arena dev_scratch_;
};

}  // namespace tela::models::magi2

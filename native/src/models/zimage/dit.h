#pragma once

#include "core/safetensors.h"
#include "models/zimage/config.h"
#include "models/zimage/dit_weights.h"
#include "nn/ctx.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace tela::models::zimage {

struct Geometry {
  int latent_h = 0;
  int latent_w = 0;
  int cap_len_raw = 0;
  int token_h() const noexcept { return latent_h / k_patch_size; }
  int token_w() const noexcept { return latent_w / k_patch_size; }
  int x_ori() const noexcept { return token_h() * token_w(); }
  int x_padded() const noexcept {
    const int n = x_ori();
    return ((n + k_seq_multi_of - 1) / k_seq_multi_of) * k_seq_multi_of;
  }
  int cap_padded() const noexcept {
    const int n = cap_len_raw;
    return ((n + k_seq_multi_of - 1) / k_seq_multi_of) * k_seq_multi_of;
  }
  int seq_len() const noexcept { return x_padded() + cap_padded(); }
};

struct StepArgs {
  const float* z_chw_dev = nullptr;
  float t_value = 0.0f;
  float* v_chw_out_dev = nullptr;
};

class ZImageDit {
 public:
  ZImageDit() noexcept = default;
  ~ZImageDit() noexcept;
  ZImageDit(const ZImageDit&) = delete;
  ZImageDit& operator=(const ZImageDit&) = delete;

  void load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, int device, cudaStream_t stream);
  void release_vram(cudaStream_t stream);
  bool loaded() const noexcept { return weights_.bytes != 0; }
  const ArchConfig& arch() const noexcept { return arch_; }
  std::size_t weight_bytes() const noexcept { return weights_.bytes; }

  void prepare(const Geometry& geo, int device, cudaStream_t stream);
  void embed_caption(nn::Ctx& c, const __nv_bfloat16* cap_feats_dev, const Geometry& geo, cudaStream_t stream);

  std::size_t measure_render(const Geometry& geo);
  void run_step(nn::Ctx& c, const Geometry& geo, const StepArgs& args, cudaStream_t stream);

 private:
  void release_buffers() noexcept;
  void run_embed_core(nn::Ctx& c, const Geometry& geo, const __nv_bfloat16* cap_feats_dev, cudaStream_t stream);
  void run_core(nn::Ctx& c, const Geometry& geo, const StepArgs& args, cudaStream_t stream, bool execute);
  nn::Linear make_linear(const __nv_bfloat16* w, const __nv_bfloat16* bias, int rows, int cols) const noexcept;
  void run_block(nn::Ctx& c, const BlockW& bw, const Geometry& geo, int row_begin, int row_count,
                 const float* scale_msa, const float* gate_msa, const float* scale_mlp, const float* gate_mlp,
                 cudaStream_t stream, bool deep_dump = false);

  ArchConfig arch_{};
  Weights weights_;
  int device_ = 0;

  // Hidden-state device buffer: rows of dim bfloat16 values, addressed row-wise below.
  __nv_bfloat16* h_seq_dev_ = nullptr;
  std::size_t h_seq_bytes_ = 0;
  std::int32_t* coords_dev_ = nullptr;
  std::size_t coords_bytes_ = 0;
  float* freqs_dev_ = nullptr;
  // Refined-caption-span snapshot: TE features are fixed across diffusion steps, so the
  // official pipeline rebuilds the identical caption segment every forward; our h_seq tail
  // gets MUTATED by the joint blocks, hence we stash the pristine post-refine rows here and
  // restore them at the start of every step (otherwise step N+1 feeds joint blocks the
  // already-transformed state and values compound geometrically across steps).
  __nv_bfloat16* cap_cache_dev_ = nullptr;
  std::size_t cap_cache_bytes_ = 0;

  // Segment order (q, k, v slots as indices into the fused [row, 3*dim] qkv projection output).
  // Diagnostic knob: the released checkpoint's fused attention.qkv column-block order is not documented;
  // TELA_ZIMAGE_QKV accepts "abc"/"acb"/"bac"/etc. to bisect it empirically. Production default stays 0,1,2
  // until empirical bisection settles the true order.
  int qkv_order_[3] = {0, 1, 2};
};

}
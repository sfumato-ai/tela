#pragma once

#include "models/moss/config.h"
#include "models/moss/dit_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace tela::nn {
struct Ctx;
}

namespace tela::models::moss {

// ---- Host reference builders (precision domains per the pipeline's discipline notes) ----

// Time-embedding sinusoid (:234-238): freq table built in float64, phase = t(double)*freq,
// cos|sin concatenated then narrowed to fp32. Base fixed at 10000 by the reference regardless
// of rope_base. Returns freq_dim floats laid out [cos(freq_dim/2) | sin(freq_dim/2)].
std::vector<float> time_sinusoid_f32(double timestep, int freq_dim);

// _RoPE._default_bands (:158-161): exponent_i = fp32(i)/fp32(num_bands), band_i = fp32(1/base**exp)
// mirroring torch's CPU fp32 construction path. Probes cross-check against checkpoint rope.bands.
std::vector<float> rope_bands_f32(int num_bands, double base);

// Full RoPE table for one branch (:174-186). Sequence order = image tokens then text tokens.
// Image token (r,c) carries coords (0, text_len, r-(H-1)/2, c-(W-1)/2); text token i carries
// (0, i, 0, 0). Phase outer-products the 4 coords against the num_bands frequencies in fp32;
// row layout = [sin(4*num_bands) | cos(4*num_bands)] == head_dim wide, narrowed to bf16 (the
// pipeline casts the table to the activation dtype before attention, :250).
void build_rope_table_bf16(int height, int width, int text_len, const std::vector<float>& bands,
                           std::vector<__nv_bfloat16>& out);

// Per-branch diffusion-step state owned by the caller (sampler / probe). h_seq rows are laid
// out [video_tokens + text_len] and carried in FP32 (dtype-flow decision recorded during
// Note: the reference residual stream is effectively fp32 from block 0's exit
// onward; bf16-valued entries entering block 0 are exactly representable in fp32 storage).
struct BranchState {
  float* h_dev = nullptr;           // [seq_len, dim] fp32 residual stream
  __nv_bfloat16* rope_dev = nullptr;      // [seq_len, head_dim] bf16 rope table
  __nv_bfloat16* ctx_in_dev = nullptr;    // [text_len, text_dim] TE encoder features (input)
  __nv_bfloat16* txt_dev = nullptr;       // [text_len, dim] post-text-projection working state
  int video_tokens = 0;
  int text_len = 0;
  int seq_len() const noexcept { return video_tokens + text_len; }
};

class MossDit {
 public:
  MossDit() noexcept = default;
  ~MossDit();
  MossDit(const MossDit&) = delete;
  MossDit& operator=(const MossDit&) = delete;

  // Inventory (strict key contract) + resident/slot placement.
  void load(std::shared_ptr<const Safetensors> st_owner, const MossArch& arch, int device, cudaStream_t stream);
  void release_vram(cudaStream_t stream);
  bool loaded() const noexcept { return weights_.loaded(); }
  const MossArch& arch() const noexcept { return weights_.arch(); }
  const ResidentW& resident() const noexcept { return weights_.resident(); }
  DitWeights& weights() noexcept { return weights_; }

  // Time/modulation chain (:232-241) for ONE timestep shared by both CFG branches.
  // Writes mod (bf16 [6*dim], unbind order shift_a,scale_a,gate_a,shift_f,scale_f,gate_f) and
  // head (bf16 [2*dim], order shift,scale) into caller-owned device buffers.
  void compute_modulations(nn::Ctx& c, double timestep, __nv_bfloat16* mod_dev, __nv_bfloat16* head_dev,
                           cudaStream_t stream);

  // Video embed leg (:247-248): z CHW fp32 -> token rows bf16 -> Linear(latent->dim,+bias) ->
  // fp32 widen into h_dev rows [0, video_tokens).
  void embed_video(nn::Ctx& c, const float* z_chw_dev, int height, int width, float* h_dev, cudaStream_t stream);

  // Text projection leg (_TextProjection :113-123): proj(+bias) on the true-length context,
  // then both _TextBlocks with rope on the text-tail rows only. Result lands in br.txt_dev AND
  // is widened into h_dev rows [video_tokens, seq_len) so the joint blocks consume it.
  void embed_text_branch(nn::Ctx& c, const BranchState& br, cudaStream_t stream);

  // One _TextBlock over a single branch (streams weight set `block_idx` first).
  void run_text_block_one(nn::Ctx& c, int block_idx, const BranchState& br, cudaStream_t stream);
  // Both CFG branches alternate on one streamed weight set (uploads happen once per unit).
  void run_text_block_pair(nn::Ctx& c, int block_idx, const BranchState& pos, const BranchState& neg,
                           cudaStream_t stream);

  // One main DiT block (:126-148) over an entire branch sequence, streaming layer `idx` first.
  // round_pre_mod inside is derived from idx==0 (per the reference dtype flow). The neg
  // branch may be null (e.g. skipped layers in the negative path); when given, both share the
  // freshly-streamed slot.
  void run_main_block_one(nn::Ctx& c, int idx, const BranchState& br, const __nv_bfloat16* mod_dev,
                          cudaStream_t stream);
  void run_main_block_pair(nn::Ctx& c, int idx, const BranchState& pos, const BranchState& neg,
                           const __nv_bfloat16* mod_dev, cudaStream_t stream);

  // Head leg (:256-259): final RMSNorm over the video-token span (explicit cast-in rounding),
  // head modulation, Linear(dim->latent,no bias), token->CHW fp32 velocity output.
  void run_head(nn::Ctx& c, const BranchState& br, const __nv_bfloat16* head_dev, int height, int width,
                float* v_chw_dev, cudaStream_t stream);

 private:
  void run_block_core(nn::Ctx& c, const BlockW& bw, const BranchState& br, const __nv_bfloat16* mod_dev,
                      bool round_pre_mod, cudaStream_t stream);
  void run_text_block_core(nn::Ctx& c, const TextBlockW& tw, const BranchState& br, cudaStream_t stream);
  DitWeights weights_;
  int device_ = 0;
};

}
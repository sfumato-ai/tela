#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/moss/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "core/pinned_uploader.h"

namespace tela::models::moss {

// Device-view structs. Resident tensors point into a small device arena allocated at load
// (~170MB for the released arch); block/text-block tensors get one dedicated device
// allocation each and are re-uploaded right before their layer executes (VRAM-budget
// decision; mathematically transparent because
// uploads are stream-ordered). Per-piece allocations rather than one shared slot buffer:
// this driver stack rejects cudaMemcpy H2D into large interior offsets of the slot region
// with cudaErrorInvalidValue while base-offset copies always succeed (measured in S1 debug).

struct ResidentW {
  // video_embedder Linear(latent -> dim) (:201)
  const __nv_bfloat16* video_emb_w = nullptr;
  const __nv_bfloat16* video_emb_b = nullptr;
  // text_embedder.proj Linear(text_dim -> dim) (:116)
  const __nv_bfloat16* text_proj_w = nullptr;
  const __nv_bfloat16* text_proj_b = nullptr;
  // time_embedding Sequential(Linear(freq,dim), SiLU, Linear(dim,dim)) (:204)
  const __nv_bfloat16* time_in_w = nullptr;
  const __nv_bfloat16* time_in_b = nullptr;
  const __nv_bfloat16* time_out_w = nullptr;
  const __nv_bfloat16* time_out_b = nullptr;
  // shared_block_modulation Linear(dim -> 6*dim) (:205) -- SINGLE shared Linear, NOT per-layer
  // (deliberately different from Z-Image's per-layer adaLN; do not confuse the two families).
  const __nv_bfloat16* mod_w = nullptr;
  const __nv_bfloat16* mod_b = nullptr;
  // video_head_modulation Linear(dim -> 2*dim) (:209)
  const __nv_bfloat16* head_w = nullptr;
  const __nv_bfloat16* head_b = nullptr;
  // final_norm_video _RMSNorm(:207) + final_linear_video Linear(dim->latent,no bias)(:208)
  const __nv_bfloat16* final_norm_w = nullptr;
  const __nv_bfloat16* final_lin_w = nullptr;
};

// One main DiT block (_Block :126-148): ten checkpoint keys, all weights without bias.
struct BlockW {
  const __nv_bfloat16* norm1 = nullptr;
  const __nv_bfloat16* norm2 = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* proj_q = nullptr;
  const __nv_bfloat16* proj_k = nullptr;
  const __nv_bfloat16* proj_v = nullptr;
  const __nv_bfloat16* proj_o = nullptr;      // ModuleDict name 'o' (:133)
  const __nv_bfloat16* ffn_up_gate = nullptr; // fused Linear(dim, 2*ffn) (:135)
  const __nv_bfloat16* ffn_down = nullptr;    // Linear(ffn, dim) (:136)
};

// One _TextBlock (_TextBlock :93-110): fourteen keys -- norms + FUSED qkv with bias + o-proj
// named plain 'proj' (NOT 'o'; this projection IS the attention output projection) + separate
// biased ffn_gate / ffn_up / ffn_down Linears (contrast with the main blocks' fused unbiased
// ffn_up_gate). The asymmetry is verbatim from the reference class bodies.
struct TextBlockW {
  const __nv_bfloat16* norm1 = nullptr;
  const __nv_bfloat16* norm2 = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* qkv_w = nullptr;
  const __nv_bfloat16* qkv_b = nullptr;
  const __nv_bfloat16* proj_w = nullptr;  // attention output projection (:108)
  const __nv_bfloat16* proj_b = nullptr;
  const __nv_bfloat16* ffn_gate_w = nullptr;
  const __nv_bfloat16* ffn_gate_b = nullptr;
  const __nv_bfloat16* ffn_up_w = nullptr;
  const __nv_bfloat16* ffn_up_b = nullptr;
  const __nv_bfloat16* ffn_down_w = nullptr;
  const __nv_bfloat16* ffn_down_b = nullptr;
};

class DitWeights {
 public:
  DitWeights() noexcept = default;
  ~DitWeights();
  DitWeights(const DitWeights&) = delete;
  DitWeights& operator=(const DitWeights&) = delete;

  // Full inventory pass against the safetensors owner: presence + dtype(BF16) + shape for EVERY
  // expected key, plus strict coverage (no unexpected tensor left behind -- equivalent to
  // load_state_dict(strict=True) semantics, :211-217). Throws listing offenders otherwise.
  // Also records host pointers of every piece for later streaming.
  void inventory(std::shared_ptr<const Safetensors> st_owner, const MossArch& arch);

  // Allocate and fill the resident device arena (small non-streamed tensors) plus every
  // streamed piece's dedicated device allocation. Call after inventory(). Keeps st_owner
  // alive: layer streaming re-reads the mmap'd shards on demand.
  void place_resident(int device, cudaStream_t stream);

  // Upload one unit's pieces and expose their device views. Same-stream ordering
  // guarantees the copies complete before dependent kernels read them -- no explicit sync.
  void stream_block(int idx, cudaStream_t stream);
  void stream_text_block(int idx, cudaStream_t stream);
  const BlockW& block_view() const noexcept { return block_; }
  const TextBlockW& text_block_view() const noexcept { return text_block_; }

  const ResidentW& resident() const noexcept { return resident_; }
  const MossArch& arch() const noexcept { return arch_; }
  bool loaded() const noexcept { return !keys_.empty() && resident_.video_emb_w != nullptr; }

  // Explicit teardown of device placements and mappings (idempotent).
  void clear() noexcept { release(); }

 private:
  struct Piece {
    std::string key;
    std::size_t elems = 0;
    void* dev = nullptr;  // dedicated per-piece device allocation (streamed pieces only)
  };

  void release() noexcept;

  // Persistent pinned-staging uploader shared by resident fill and per-layer streaming.
  tela::PinnedUploader& ensure_uploader();

  MossArch arch_{};
  std::shared_ptr<const Safetensors> st_;
  Arena resident_arena_;
  ResidentW resident_{};

  std::vector<std::vector<Piece>> block_pieces_;    // one entry per main block, layout order fixed
  std::vector<std::vector<Piece>> textblock_pieces_;  // one entry per _TextBlock
  int n_blocks_ = 0;
  int n_text_blocks_ = 0;
  std::vector<std::string> keys_;     // full expected-key list (canonical order), for diagnostics
  BlockW block_{};
  TextBlockW text_block_{};
  std::unique_ptr<tela::PinnedUploader> uploader_;
};

}
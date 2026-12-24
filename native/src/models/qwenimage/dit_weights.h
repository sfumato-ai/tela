#pragma once

// QwenImage-2.1 DiT load face.
//
// Format facts, all cross-checked against the released safetensors file header (649-key census):
//   - per block (single signature x layers): 6 int8 convrot trunks x 3-tensor bundle
//     (<stem>.weight I8[rows,cols] + <stem>.weight_scale F32[rows,1] + <stem>.comfy_quant U8 JSON
//     {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}) plus norm_q/norm_k BF16[128];
//   - root level: 9 BF16 tensors (patch-in / adaLN modulation / final-norm linear / proj-out /
//     timestep embedder pair / txt_in trio);
//   - the fused gate_up trunk [2*ffn, dim] mounts WHOLE-SLOT as a single piece. The split order
//     hypothesis (rows[0:ffn]=gate) belongs to the numeric ticket (O-3) -- this face never splits.
//
// Contract reuse: every quantized trunk passes through models/common/quantize.cpp's closed decision
// set (verify_convrot_256 covers comfy_quant dtype/rank/size, JSON format, groupsize power-of-four
// divisibility), exactly like h3's check_linear does for its own checkpoints. Zero common-code edits.

#include "models/qwenimage/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::models::qwenimage {

struct QiDitArch;  // config.h

// Fingerprint probe: claims ONLY the Comfy-Org int8_convrot QwenImage-2.1 DiT layout. Returns
// nullopt (never throws) on foreign / subset / contract-violating inputs.
std::optional<QiDitArch> probe_arch(const Safetensors& st);

// One int8 convrot trunk ready for consumption by kernels/linear (codes are rotated: consuming GEMM
// paths must apply the matching activation-side rotation; dequantize_weight inverts both legs).
struct QuantTrunk {
  const std::int8_t* codes = nullptr;
  const float* scale = nullptr;  // per-row F32[rows]
  int rows = 0;
  int cols = 0;
};

struct BlockWeights {
  QuantTrunk q{};      // attn.to_q
  QuantTrunk k{};      // attn.to_k
  QuantTrunk v{};      // attn.to_v
  QuantTrunk o{};      // attn.to_out.0
  QuantTrunk gate_up{};  // img_mlp.gate_up fused [2*ffn, dim] whole-slot
  QuantTrunk down{};     // img_mlp.out [dim, ffn]
  const __nv_bfloat16* norm_q = nullptr;  // [head_dim]
  const __nv_bfloat16* norm_k = nullptr;
};

struct RootWeights {
  const __nv_bfloat16* img_in = nullptr;             // [dim, latent_in]
  const __nv_bfloat16* modulation = nullptr;         // [modulation_rows, dim]
  const __nv_bfloat16* norm_out_linear = nullptr;    // [dim, dim]
  const __nv_bfloat16* proj_out = nullptr;           // [latent_in, dim]
  const __nv_bfloat16* timestep_embedder_l1 = nullptr;  // [dim, timestep_dim]
  const __nv_bfloat16* timestep_embedder_l2 = nullptr;  // [dim, dim]
  const __nv_bfloat16* txt_in_layer = nullptr;       // [ctx_dim, ctx_dim]
  const __nv_bfloat16* txt_out_layer = nullptr;      // [ctx_dim, ctx_dim]
  const __nv_bfloat16* txt_norm = nullptr;           // [ctx_dim]
};

class DitWeights {
 public:
  DitWeights() noexcept = default;
  ~DitWeights();
  DitWeights(const DitWeights&) = delete;
  DitWeights& operator=(const DitWeights&) = delete;

  // Strict metadata verification over the ENTIRE expected universe (layers*20+9 keys): bidirectional
  // coverage (missing/unexpected lists in the thrown diagnostic), dtype+shape checks, and per-trunk
  // comfy_quant contract verification via quant::verify_convrot_256. Zero-throw == L1 "all tensors
  // accounted, zero missing, zero extra" at the header level.
  void inventory(std::shared_ptr<const Safetensors> st_owner, const QiDitArch& arch);

  // Full device fill: uploads every inventoried tensor once (root BF16 + all block trunks' i8 codes
  // and f32 scales) into dedicated device allocations; loaded_bytes() then accounts the exact byte
  // total against the file-side computation. Serializes internally on `stream`.
  void place(cudaStream_t stream);

  bool placed() const noexcept { return placed_; }
  std::size_t loaded_bytes() const noexcept { return loaded_bytes_; }
  std::size_t verified_keys() const noexcept { return verified_keys_; }
  const QiDitArch& arch() const noexcept { return arch_; }
  const RootWeights& root() const noexcept { return root_; }
  BlockWeights block(int idx) const;  // value semantics: assembled from piece offsets on demand
  const std::string& checkpoint_path() const noexcept { return path_; }

  void release() noexcept;

 private:
  struct Piece {
    std::string key;
    std::size_t bytes = 0;
    void* dev = nullptr;
    bool upload = true;  // comfy_quant U8 payload pieces are metadata: accounted, not transferred
  };

  std::shared_ptr<const Safetensors> st_;
  QiDitArch arch_{};
  std::string path_;
  std::vector<Piece> pieces_;              // one allocation per tensor, moss-style interior-offset-free
  std::vector<std::size_t> block_offsets_;  // piece index base of each block (blocks contiguous)
  std::size_t root_base_ = 0;               // first 9 pieces are the roots, in k_root_keys order
  std::size_t block_piece_count_ = 0;       // pieces per block (constant signature)
  std::size_t loaded_bytes_ = 0;
  std::size_t verified_keys_ = 0;
  bool placed_ = false;
  RootWeights root_{};
};

}  // namespace tela::models::qwenimage
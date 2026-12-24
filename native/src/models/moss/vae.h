#pragma once

#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela {
class Safetensors;

namespace nn {
struct Ctx;
}

// FLUX.2 (MOSS-Image) VAE decode face. Numeric ground truth: the reference MOSS pipeline
// source :431-438 -- packed-latent BN denorm (:434), patch
// shuffle to [B,32,H/8,W/8] (:436), AutoencoderKLFlux2.decode = post_quant_conv -> decoder
// (:437 via official _decode), clamp(-1,1) (:437), then VaeImageProcessor denormalize +
// numpy_to_pil byte path (:438). Component order per the diffusers graph: Flux2Decoder =
// conv_in -> MidBlock(resnet, attn, resnet) -> UpDecoderBlock2D x4 (resnets BEFORE upsamplers)
// -> GroupNorm(32g, eps=1e-6) -> SiLU -> conv_out; ResnetBlock2D = GN->SiLU->conv3x3 ->
// GN->SiLU->conv3x3 (+ optional 1x1 conv shortcut when channels change); Upsample2D =
// F.interpolate(nearest, scale=2) -> conv3x3 pad1 (the im2col gather fuses both legs).
//
// Precision contract: EVERYTHING stays fp32 (config force_upcast=true; the reference pipeline
// pins vae_dtype=float32 at :310). Weights are held resident (~190 MB fp32 for the whole
// decoder leg of this checkpoint); encoder-side tensors (encoder.*, quant_conv) exist in the
// checkpoint but are deliberately NOT loaded -- this face only decodes.
namespace models::moss {

inline constexpr int k_vae_groups = 32;      // norm_num_groups (VAE config.json)
inline constexpr float k_vae_gn_eps = 1e-6f; // ResnetBlock2D default eps (diffusers raw source)
inline constexpr float k_vae_bn_eps = 1e-4f; // batch_norm_eps (VAE config.json, :433 usage)

struct Flux2VaeResnet {
  // affine GroupNorm parameters (channels fixed by structure)
  const float* norm1_w = nullptr;
  const float* norm1_b = nullptr;
  const float* norm2_w = nullptr;
  const float* norm2_b = nullptr;
  // conv weights pre-packed to row-major [cout][cin*k*k] so one dense_gemm consumes them
  // exactly like the proven bf16 route (trans_w=true); bias kept separate (fp32 add kernel).
  const float* conv1_w = nullptr;  // [cout1][cin*9]
  const float* conv1_b = nullptr;  // [cout1]
  int cout1 = 0;                   // cin implied from context (norm1 length)
  const float* conv2_w = nullptr;  // [cout1][cout1*9]
  const float* conv2_b = nullptr;  // [cout1]
  const float* shortcut_w = nullptr;  // [cout1][cin] when cin != cout1 (conv_shortcut 1x1)
  const float* shortcut_b = nullptr;
};

struct Flux2VaeAttn {
  const float* norm_w = nullptr;  // group_norm affine
  const float* norm_b = nullptr;
  const float* q_w = nullptr;     // [C][C] row-major Linear weight (native layout)
  const float* q_b = nullptr;
  const float* k_w = nullptr;
  const float* k_b = nullptr;
  const float* v_w = nullptr;
  const float* v_b = nullptr;
  const float* out_w = nullptr;   // to_out.0 Linear
  const float* out_b = nullptr;
};

struct Flux2VaeUpLevel {
  Flux2VaeResnet resnets[3];  // layers_per_block=2 => 3 resnets per block in this family
  bool has_upsampler = false;
  const float* up_w = nullptr;  // upsamplers.0.conv packed [cout][cin*9]
  const float* up_b = nullptr;
};

// Decoder-only weight pack. Ownership: every pointer above lives inside `arena_bytes` and is
// invalidated by the destructor / reset(). Load is strict against the released checkpoint key
// set (missing or wrong-shape keys throw; the ignored encoder side is a documented decision,
// not silent tolerance).
class Flux2VaeDecoder {
 public:
  Flux2VaeDecoder() noexcept = default;
  ~Flux2VaeDecoder() noexcept;
  Flux2VaeDecoder(const Flux2VaeDecoder&) = delete;
  Flux2VaeDecoder& operator=(const Flux2VaeDecoder&) = delete;

  // Loads bn running stats + post_quant_conv + the full decoder graph as fp32 into one device
  // arena. Structural probe: packed channel count comes from bn.running_mean length; latent
  // channels / base dim / transition points come from conv_in and up_blocks shapes. Throws on any
  // missing tensor, dtype != F32, or shape that violates the FLUX.2 family invariants.
  void load(const Safetensors& st, cudaStream_t stream);
  void reset() noexcept;

  bool loaded() const noexcept { return arena_.capacity() > 0; }
  std::size_t arena_bytes() const noexcept { return arena_bytes_; }

  const float* bn_mean() const noexcept { return bn_mean_; }
  const float* bn_var() const noexcept { return bn_var_; }
  const float* post_quant_w() const noexcept { return post_quant_w_; }  // [C][C] OIHW native
  const float* post_quant_b() const noexcept { return post_quant_b_; }

  const Flux2VaeResnet& mid_resnet(int idx) const noexcept { return mid_resnets_[idx]; }
  const Flux2VaeAttn& mid_attn() const noexcept { return mid_attn_; }
  const Flux2VaeResnet& conv_in() const noexcept { return conv_in_; }
  const Flux2VaeUpLevel& up(int lvl) const noexcept { return up_levels_[lvl]; }
  const float* final_norm_w() const noexcept { return final_norm_w_; }
  const float* final_norm_b() const noexcept { return final_norm_b_; }
  const float* conv_out_w() const noexcept { return conv_out_w_; }  // [3][base*9] packed
  const float* conv_out_b() const noexcept { return conv_out_b_; }

  // Structural dimensions recovered at load time.
  int packed_channels() const noexcept { return packed_channels_; }  // bn dim == DiT latent width
  int latent_channels() const noexcept { return latent_channels_; }  // == packed/4 (shuffle target)
  int base_dim() const noexcept { return base_dim_; }                // conv_in output width
  constexpr static int levels() noexcept { return 4; }

 private:
  Arena arena_;
  std::size_t arena_bytes_ = 0;
  int packed_channels_ = 0;
  int latent_channels_ = 0;
  int base_dim_ = 0;
  const float* bn_mean_ = nullptr;
  const float* bn_var_ = nullptr;
  const float* post_quant_w_ = nullptr;
  const float* post_quant_b_ = nullptr;
  Flux2VaeResnet conv_in_{};
  Flux2VaeResnet mid_resnets_[2]{};
  Flux2VaeAttn mid_attn_{};
  Flux2VaeUpLevel up_levels_[4]{};
  const float* final_norm_w_ = nullptr;
  const float* final_norm_b_ = nullptr;
  const float* conv_out_w_ = nullptr;
  const float* conv_out_b_ = nullptr;
};

// Full decode leg for batch-1 fp32 latents straight out of sample_moss:
//   z_packed_chw_dev [packed_c, latent_h, latent_w] CHW fp32 on device -> PNG-ready interleaved
//   RGB uint8 with pixel extent (16*latent_h) x (16*latent_w): shuffle doubles the packed grid,
//   the four upsampler legs multiply by another 8x. Scratch management is INTERNAL: a two-phase
//   measure-then-run protocol against a process-wide device pool that grows to the measured peak
//   once and stays resident. Calls are serialized internally (one decode at a time per process).
//   decode_working_bytes() remains a host-side budget HINT only -- never required for correctness.
std::vector<std::uint8_t> decode_flux2_rgb(const Flux2VaeDecoder& vae, const float* z_packed_chw_dev, int latent_h,
                                           int latent_w, int packed_c, cudaStream_t stream);

// Host-side estimate of scratch bytes for one untiled decode of the given packed grid. The
// formula mirrors the assembler's peak-buffer reasoning (largest ping-pong plane dominates, plus
// an im2col band cap and the attention S-band buffer).
std::size_t decode_working_bytes(int latent_h, int latent_w, int packed_c) noexcept;

}
}  // namespace tela
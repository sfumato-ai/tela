#pragma once

// QI-VAE decoder-only load face (AutoencoderKLQwenImage21).
//
// Contract highlights (evidence: safetensors header census of the released checkpoint):
//   - Tensor universe is EXACTLY the 136 non-encoder keys of the shipped checkpoint
//     (root conv1/conv2 + decoder.conv1/middle/head + upsamples stages 0..4); every key must be
//     BF16 with the measured shape. Bidirectional set equality: missing OR unexpected -> throw
//     with merged diagnostics. encoder.* keys are excluded by design (decode-only face).
//   - Structural facts hard-measured from the file (see config.h tables): resample at stages
//     0..3, time_conv at stages 0..2 only, shortcut convs at stages 2..4 (width transitions).
//     root conv1 [128,128] belongs to the encoder-side post path; it is loaded and accounted but
//     not consumed by decode_z64 (documented exception, no silent drop).
//   - Compute reuse: all heavy math goes through the exported wan_vae detail runners / ops
//     (run_conv1x1, run_conv2d, run_attn_block, rms_norm_3d, dup_up_3d). No wan_vae source is
//     modified. The three micro kernels live in kernels/qi_ops.*.
//   - kt==1 image degeneration: frames is fixed to 1, every causal/time leg is inert; time_conv
//     weights are packed for inventory completeness but unconsumed on this path (numeric
//     fidelity verified separately).
//   - Upsample skip wiring (source-confirmed vs diffusers
//     autoencoder_kl_qwenimage21.py ResidualUpBlock/DupUp3D): x += DupUp3D(STAGE INPUT), never the
//     post-resnet output; factor_t = 2 at temporal-upsample stages (time_conv observed at 0..2),
//     1 elsewhere; factor_s = 2; in_c is the stage-input width (mid / previous level) so the width
//     transitions at stages 2..3 take the generic index path flat=((co*ft+dt)*fs+dh)*fs+dw,
//     ci = flat/repeats. Single-frame decode keeps one frame after the first-chunk time slice.
//   - Latent stats k_vae_latent_mean/std are release-pinned constants (config.json transcription,
//     wan_vae precedent); denormalization z*std+mean happens inside decode_z64.

#include "models/qwenimage/config.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>

namespace tela::nn {
struct Ctx;
}

namespace tela::models::qwenimage {

// Number of tensors the strict VAE loader accepts for cfg (shipped config: 136).
std::size_t vae_expected_key_count(const QiVaeConfig& cfg) noexcept;

class VaeDecoder {
 public:
  // Loads and packs the whole universe into a device arena. Throws on any contract violation
  // (missing / unexpected / dtype / shape mismatch). stream may be null (defaults internally).
  static std::unique_ptr<VaeDecoder> load(const std::filesystem::path& safetensors_file, cudaStream_t stream = nullptr);
  ~VaeDecoder() noexcept;
  VaeDecoder(const VaeDecoder&) = delete;
  VaeDecoder& operator=(const VaeDecoder&) = delete;

  bool is_loaded() const noexcept;
  const QiVaeConfig& config() const noexcept;  // defined in vae.cpp (Impl is pimpl-incomplete here)
  std::size_t weight_bytes() const noexcept;          // device arena occupancy
  std::size_t loaded_tensor_count() const noexcept;   // packed tensor count (universe size)

  // Peak activation scratch (bytes) for a latent grid lat_h x lat_w, mirroring the wan_vae
  // scratch_bytes convention (measure-mode dry run, no I/O pointers required).
  std::size_t scratch_bytes(int lat_h, int lat_w) const;

  // Decode one image frame.
  //   latent_chw : raw latent, float [z_dim][lat_h][lat_w]  (NOT denormalized)
  //   rgb_chw    : caller buffer, float [out_channels][lat_h*16][lat_w*16]
  // ctx must be a live nn::Ctx (allocates activation scratch); stream may be null.
  void decode_z64(tela::nn::Ctx& ctx, const float* latent_chw, int lat_h, int lat_w, float* rgb_chw,
                  cudaStream_t stream = nullptr) const;

 private:
  struct Impl;
  explicit VaeDecoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

} // namespace tela::models::qwenimage
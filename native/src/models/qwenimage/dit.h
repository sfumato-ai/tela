#pragma once

// QwenImage-2.1 DiT forward face -- single-stream joint transformer over
// [text(S) | target(T)] rows with adaLN-single modulation, interleaved 3-axis RoPE, block-causal
// attention, SwiGLU MLP and the scale-only adaptive final norm. One velocity prediction per call:
// input latent CHW (f32 state carrier) + text context -> output velocity CHW.
//
// Semantics source-of-truth (transcribed from the HF diffusers reference package):
//   models/transformers/transformer_qwenimage21.py -- forward (:908-1032), block (:618-653),
//     _modulate (:607-616), rope (:655-713), timestep embed (:136-185), txt_in (:188-201),
//     norm_out (:215-235), selection (_select_modulation_rows :238-256).
//   pipelines/qwenimage21/pipeline_qwenimage21.py -- denoise loop timestep handoff (:782-798).
// Verified equivalences this face bakes in:
//   - Pure-T2I joint layout == concat[text, zeros(T/4)].repeat_interleave x4 with latents scattered
//     into the appended slots (:925-933); no condition-image blocks exist on the T2I path, so
//     img_mask carries False on every VLM slot and the block-causal mask reduces EXACTLY to
//     "text rows: top-left causal over [0,S)" + "target rows: full over [0,R)". The two flash
//     calls below realize that decomposition (mask builder :257-307, segment split :505-545).
//   - gate_up fused trunk order rows[0:F]=gate, rows[F:2F]=proj (verified empirically against
//     the reference layout).
//   - convrot int8 trunks are consumed via linear::dequantize_weight (inverse rotation applied
//     inside), landing plain bf16 weights in per-block slots.
// Numerics contract (registered deviation set):
//   - activations ride bf16 exactly where the reference materializes a bf16 tensor; every elementwise
//     op computes fp32 and rounds once at materialization (torch CUDA semantics mirror).
//   - the denoising STATE stays f32 between scheduler steps (moss precedent) but each Euler result
//     lands on the bf16 grid once per step (scheduler terminal cast :527).
//   - host-built rope phases / sinusoid freqs use float-precision std lib functions against torch's
//     CUDA/CPU kernels: ULP-level phase differences are accepted; visual quality is gated by E.

#include "models/qwenimage/config.h"
#include "models/qwenimage/dit_weights.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace tela {
class Safetensors;
}

namespace tela::models::qwenimage {

struct QiFwdArgs {
  const float* z_chw = nullptr;        // [latent_in][lat_h][lat_w] f32 latent state (device)
  int lat_h = 0;
  int lat_w = 0;
  const __nv_bfloat16* ctx = nullptr;  // [text_rows][ctx_dim] TE last-layer hidden (device, bf16)
  int text_rows = 0;                   // S >= 1 (post drop_idx valid token count)
  float timestep = 0.f;                // timesteps[i] as the pipeline hands it (fp32 sigma*1000 value)
};

class QiDit {
 public:
  // Dequant slot arena layout (defined in dit.cpp). Public-incomplete only so file-local helpers
  // can take references; construction stays entirely inside load()/release().
  struct SlotArena;

  QiDit() noexcept = default;
  ~QiDit();
  QiDit(const QiDit&) = delete;
  QiDit& operator=(const QiDit&) = delete;

  // Claims the comfy int8_convrot layout via probe_arch (throws when foreign), inventories the
  // full key universe, places device tensors, then allocates the dequant slot arena (~0.85 GB for
  // the released arch) used by every forward pass.
  void load(std::shared_ptr<const Safetensors> st_owner, int device, cudaStream_t stream);
  bool loaded() const noexcept { return weights_.placed(); }
  const QiDitArch& arch() const noexcept { return weights_.arch(); }
  void release(cudaStream_t stream);

  // Peak Ctx arena bytes for one forward at the given geometry. Callers size their Bump via
  // Ctx::measure()/total accounting or simply add slack over this figure.
  static std::size_t scratch_bytes(int text_rows, int lat_tokens);

  // Full 32-block velocity prediction. v_out receives [latent_in][lat_h][lat_w] f32 values that sit
  // on the bf16 grid (mirrors noise_pred dtype before the scheduler consumes them). `c` must have
  // been sized from scratch_bytes(); the call is stream-serialized and allocation-free outside c.
  // Each call opens a Ctx scope and rewinds on exit -- one arena serves every denoise step.
  void forward(const QiFwdArgs& args, float* v_out, nn::Ctx& c, cudaStream_t stream);

 private:
  // Raw ownership (NOT unique_ptr): the nested type is intentionally incomplete at header level,
  // which libstdc++ tolerates for unique_ptr but MSVC <memory> instantiates deleters against.
  SlotArena* slots_ = nullptr;
  DitWeights weights_;
  int device_ = 0;
};

}  // namespace tela::models::qwenimage
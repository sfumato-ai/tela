#pragma once

// QwenImage-2.1 family registration + engine entry surface.
//
// Family face fields: name="qwenimage", probe=&probe_model_spec, find_default_ckpt wired to the
// Comfy-Org three-artifact naming convention (DiT trunk returned through the single Family slot;
// the text encoder and VAE companions resolve through the helpers below). The OptionDef span
// mirrors the zimage convention; validate rejects unknown extra keys loudly plus the CFG-pending
// guard. quantize/resolve_alias stay honestly null.
//
// configure resolves the artifact trio and loads the DiT resident; render runs per prompt:
// lazy TE open -> chat-template encode with system-drop slice -> TE release ->
// QiFlowSchedule Euler loop over the int8 ConvRot DiT -> decode_z64 -> alpha-white-composite u8
// RGB24 frames (engine-wide RGB24 contract, tela/engine.h :81; the probe's verbatim-RGBA PNG face
// is a TEST-side writer choice and does not apply here). The serial-release memory posture
// mirrors qwenimage_e2e_probe exactly.

#include "core/parse.h"
#include "engine/options.h"  // complete engine::Options for the configure/validate faces below
#include "engine/pipeline.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/dit.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

namespace tela {
class Safetensors;
}

namespace tela::models::qwenimage {

// Fingerprint -> ModelSpec for engine probing. Claims ONLY Comfy-Org int8_convrot QwenImage-2.1
// DiT checkpoints; foreign/subset inputs yield nullopt (same posture as zimage::probe_model_spec).
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

engine::Family family();

// Companion artifact resolvers (Comfy-Org release filenames; empty path when absent).
std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots);
std::filesystem::path find_default_vae(std::span<const parse::ModelRoot> roots);

// Engine-bound option surface: the family owns one extra key ("vae=" asset
// override, zimage convention); everything unrecognized landing in Options::extra is rejected by
// validate together with the pending-CFG guard. Same consumption sites as every other family
// (engine.cpp rethrow_if_extra_invalid / target->validate).
std::span<const engine::OptionDef> option_defs() noexcept;
void validate(const engine::Options& opts);

// Engine-facing Pipeline face (see header note above).
class RenderPipeline final : public engine::Pipeline {
 public:
  RenderPipeline() = default;
  ~RenderPipeline() override;
  engine::ModelSpec spec() const override;
  engine::RenderMeta meta() const override;
  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                 tela_progress_fn fn, void* ctx) override;
  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override;
  void free_vram(cudaStream_t stream) override;
  void release_vram(cudaStream_t stream) noexcept override;

 private:
  void emit(tela_progress_fn fn, void* ctx, tela_stage stage, int step, int steps) const;
  void release_impl();

  int device_ = 0;
  cudaStream_t stream_ = nullptr;
  tela_progress_fn progress_fn_ = nullptr;
  void* progress_ctx_ = nullptr;
  bool ready_ = false;
  bool dit_ready_ = false;
  int steps_ = k_default_steps;

  std::shared_ptr<const Safetensors> dit_st_;
  QiDit dit_;
  std::filesystem::path te_path_;
  std::filesystem::path vae_path_;
  std::filesystem::path tok_path_;
};

}  // namespace tela::models::qwenimage
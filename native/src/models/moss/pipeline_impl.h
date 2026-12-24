#pragma once

// MOSS-Image engine entry wiring.
//
// Two faces live here:
//   1. The sunk shared generation chain -- chat template wrapping, tokenization, the 32-layer TE
//      tower streaming pass and the final-norm kernel application -- transcribed VERBATIM from the
//      E-MOSS-E2E probe (tests/cpu/moss_e2e_image_probe.cpp) so that the probe and MossPipeline
//      consume ONE implementation;
//      its observable behavior (skip conditions, console lines, PNG bytes, env-gated debug faces)
//      is required to stay bit-identical (W1 gate proves path convergence numerically).
//   2. MossPipeline -- the engine::Pipeline product face for family "mossimage": configure maps
//      engine Options onto the released parameter plane (steps/guidance/schedule defaults per
//      scheduler_config.json + pipeline __call__ :339-344), render runs
//      TE encode -> sample_moss -> Flux2 VAE decode -> RGB24 frames. Output channel contract:
//      interleaved RGB u8 [height][width] x3 -- both what the MOSS Flux2 decoder natively emits
//      and what the engine-wide tela_outputs RGB24 contract expects (tela/engine.h :81); NO alpha
//      expansion happens on this family (the QI white-composite precedent does not apply: the MOSS
//      decoder produces 3-channel output).
//
// Honesty posture: find_default_ckpt stays nullptr -- the released artifact is a sharded HF index
// layout whose production-root naming is unverified; no guessy resolver is fabricated.

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/common/tokenizer.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/pipeline.h"  // SampleRequest / PromptFeatures / StepTrace / sample_moss face
#include "models/moss/scheduler.h"
#include "models/moss/vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela {
namespace nn {
struct Ctx;
}
}

namespace tela::models::moss {

// ---- Sunk prompt/template faces (verbatim from the E-MOSS-E2E probe) --------------------------------

// Chat template, user-only path transcribed from the released chat_template.jinja with
// enable_thinking=True: the trailing "<think>\n" opens the reasoning block generation continues into.
std::string chat_wrap(std::string_view prompt);

// Encode a full chat-wrapped string directly: the tokenizer's added-token scan maps
// <|im_start|>/<|im_end|> onto whole ids like the HF fast tokenizer (tokenizer.cpp :592-608), so
// no manual id splicing is needed. M-Rope positions follow the pure-text layout: temporal axis
// advances, both spatial axes pin at zero. Throws when the token count leaves 1..max_rows.
text_encoder::Tokens encode_chat(const text_encoder::Tokenizer& tok, std::string_view wrapped_text, int max_rows,
                                 const char* label);

// Diagnostic writer faces moved verbatim from the probe (env gates: DUMP_CTX / CTX_STATS are read
// by the CALLER or internally exactly as the probe did; behavior identical when env-dark).
void maybe_dump_ctx(const char* dir, const char* label, std::span<const std::int32_t> ids,
                    const __nv_bfloat16* dev, int rows, int hidden, cudaStream_t stream);
void dump_ctx_stats(const char* label, const __nv_bfloat16* dev, int rows, int hidden, const __nv_bfloat16* other,
                    int other_rows, const char* pair_label, cudaStream_t stream);

// One encoded prompt: device bf16 context [rows, hidden] plus row count. Ownership of ctx_dev
// transfers to the caller (release with cudaFree on the current device). `ids` rides along for
// the env-gated debug dump faces only (probe parity: maybe_dump_ctx writes the token list).
struct EncodedPrompt {
  __nv_bfloat16* ctx_dev = nullptr;
  int rows = 0;
  std::vector<std::int32_t> ids;
};

// Released max_sequence_length cap (:345) used for the work budget and bounds checks.
inline constexpr int k_te_max_rows = 4096;

// Full 32-layer TE tower session: config + host weight pieces + tokenizer + measured scratch
// budget + device buffers (slot/work/h/rope/final-norm). Mirrors the probe's provisioning
// sequence exactly so both consumption paths agree bit-for-bit.
class MossTextEncoder final {
 public:
  MossTextEncoder() noexcept = default;
  ~MossTextEncoder();
  MossTextEncoder(const MossTextEncoder&) = delete;
  MossTextEncoder& operator=(const MossTextEncoder&) = delete;

  // Loads the released tower contract (moss_hybrid && layers==32 && has_final_norm -- loud throws
  // otherwise), stages host pieces (no pinning, matching allow_pin=false), measures the exact
  // work budget over BOTH layer kinds at k_te_max_rows, allocates all device buffers and uploads
  // the final-norm weights. `te` accepts a directory tree or a single safetensors file;
  // `tokenizer_dir` must hold tokenizer.json (+ config/chat template siblings).
  void open(const std::filesystem::path& te, const std::filesystem::path& tokenizer_dir, cudaStream_t stream);
  bool opened() const noexcept { return cfg_.has_value(); }
  const text_encoder::Config& config() const noexcept { return *cfg_; }
  std::size_t slot_bytes() const noexcept { return slot_bytes_; }

  // One full tower pass over chat_wrap(user_text): rope table + embedding-gather seed + streamed
  // cfg.layers, then RMSNorm final norm fp32->bf16 into a FRESH device buffer whose ownership
  // moves to the returned EncodedPrompt. `label` tags console lines / debug dumps only.
  // Env TELA_MOSS_E2E_DUMP_LAYERS=<dir|- > still snaps per-layer hidden states here (probe face,
  // env-dark default keeps production behavior unchanged).
  EncodedPrompt encode(std::string_view user_text, const char* label, cudaStream_t stream);

  // Frees every device buffer (host pieces drop with the object). Safe to call twice.
  void close(cudaStream_t stream);

 private:
  std::optional<text_encoder::Config> cfg_;
  // The tower session keeps the checkpoint alive: the embedding-gather seed reads embed_tokens
  // straight out of its mapping every encode (probe held st_te on its stack for the same reason).
  std::shared_ptr<const Safetensors> st_te_;
  std::unique_ptr<text_encoder::Host> host_;
  std::optional<text_encoder::Tokenizer> tok_;
  std::byte* d_slot_ = nullptr;
  std::byte* d_work_ = nullptr;
  float* d_h_ = nullptr;
  float2* d_rope_ = nullptr;
  __nv_bfloat16* d_fnorm_ = nullptr;
  std::size_t slot_bytes_ = 0;
  std::size_t work_bytes_ = 0;
};

// ---- Engine product face -------------------------------------------------------------------------------

class MossPipeline final : public engine::Pipeline {
 public:
  MossPipeline() = default;
  ~MossPipeline() override;
  engine::ModelSpec spec() const override;
  engine::RenderMeta meta() const override;
  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override;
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
  std::string model_name_ = "mossimage";

  int steps_ = k_default_steps;             // resolved at configure (opts.steps or released default)
  int max_sequence_length_ = k_te_max_rows; // released cap (:345)

  MossArch arch_{};
  MossTextEncoder te_;
  MossDit dit_;
  Flux2VaeDecoder vae_;
  void* scratch_mem_ = nullptr;   // sampling arena (provisioned once, generously sized -- see S1 note)
  std::size_t scratch_bytes_ = 0;
  EncodedPrompt neg_ctx_{};       // cached negative branch across renders (released default: empty string)
  std::string neg_text_;          // prompt_neg the cache was built from (recomputed when it changes)
};

// ---- CFG guidance resolution (pure decision face, unit-testable without GPU) -------------------------------
// Engine contract "cfg <= 1 disables CFG (default 0)" meets the released MOSS default (empty-string
// negative, guidance 3.0 per pipeline __call__ :340). Resolved three-way:
// unset/0 -> released default ENABLED; (0,1] -> explicitly disabled;
// >1 -> used as the guidance scale. Non-finite input falls back to the default-enabled branch.
struct GuidanceResolution {
  float guidance = k_guidance_scale;
  bool cfg_enabled = true;
};
GuidanceResolution resolve_guidance(float cfg_scale) noexcept;

// ---- Family option surface (S1) ---------------------------------------------------------------------------
// Engine-core keys (steps/cfg/prompt-neg/...) are bound globally and never reach Options::extra;
// what lands there is everything unrecognized plus family-owned overrides. The mossimage face owns
// exactly one extra key ("vae=" asset override, same convention as zimage options.cpp) and its
// validate rejects every other extra key loudly (W2a-style negative contract; engine consumption
// sites: engine.cpp rethrow_if_extra_invalid / target->validate).
std::span<const engine::OptionDef> option_defs() noexcept;
void validate(const engine::Options& opts);

}  // namespace tela::models::moss
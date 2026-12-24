// Terminal gate E-MOSS-E2E: end-to-end MOSS-Image generation on REAL weights.
//
// Criterion: one Chinese and one English prompt (chat-template wrapped) run
// through the FULL production chain -- Tokenizer -> 32-layer TE tower (per-layer slot streaming)
// -> RMSNorm final norm to bf16 -> MossDit + flow-match CFG sampling (sample_moss released
// defaults: 50 steps, guidance 3.0, uncond skip layer 22, empty-string negative per pipeline
// __call__ :340) -> fp32 packed latents [128, 64, 64] -> Flux2 VAE decode -> engine::write_image
// PNG under the scratch output dir. Zero crashes; the images are the human-inspection artifact.
//
// Refactor note: the TE-tower leg and the prompt/template faces live in
// models/moss/pipeline_impl.{h,cpp} so the product face MossPipeline and this probe consume ONE
// implementation (W1 alignment gate proves path convergence numerically). The observable behavior
// of this probe is required to stay BIT-IDENTICAL across that move: same skip conditions, same
// console lines, same PNG bytes, same env-gated debug faces (TELA_MOSS_E2E_DUMP_LAYERS /
// _DUMP_CTX / _CTX_STATS / _GUIDANCE / _E2E_CTX_ONLY all keep their exact semantics -- the
// DUMP_LAYERS knob now lives inside the sunk encoder tower pass, verbatim).
//
// Honesty notes (J4):
//   * The TE tower (~17 GiB) streams host->device per layer over PCIe -- transfer-dominated, four
//     tower passes total (one shared empty-negative pass + one positive per prompt). DiT (~10 GB
//     bf16) loads resident once. Skips cleanly when any real tree or CUDA device is absent.
//   * sample_moss exposes no public sizing entry point; its arena is provisioned generously
//     (8 GiB, matching the sunk k_sample_scratch constant) for batch-1 1024^2. A bump overflow
//     would surface as a hard throw, never corruption.
#include "check.h"
#include "core/check.h"
#include "engine/media.h"
#include "models/common/tokenizer.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/pipeline.h"
#include "models/moss/pipeline_impl.h"
#include "models/moss/vae.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

constexpr int k_max_rows = moss::k_te_max_rows;  // released max_sequence_length cap (:345)

// Diagnostic orchestration kept HERE (test-side policy): the writer faces themselves live in the
// sunk library; only the env gating around the CTX dump calls stayed with the probe exactly where
// it was before the sink.
void dump_neg_ctx(const moss::EncodedPrompt& neg, int hidden, cudaStream_t stream) {
  moss::dump_ctx_stats("neg(empty)", neg.ctx_dev, neg.rows, hidden, nullptr, 0, nullptr, stream);
  if (std::getenv("TELA_MOSS_E2E_DUMP_CTX")) {
    const std::string dump_dir = getenv("TELA_MOSS_E2E_DUMP_CTX");
    fs::create_directories(dump_dir);
    moss::maybe_dump_ctx(dump_dir.c_str(), "neg_empty", neg.ids, neg.ctx_dev, neg.rows, hidden, stream);
  }
}

}  // namespace

int main() {
  return check::run("moss_e2e_image_probe", [] {
    const fs::path repo = check::repo(".");
    const fs::path te_dir = repo / ".scratch/T2A/moss/text_encoder";
    const fs::path tok_dir = repo / ".scratch/T2A/moss/tokenizer";
    const fs::path tr_dir = repo / ".scratch/T2A/moss/transformer";
    const fs::path vae_file = repo / ".scratch/T2A/moss/vae/diffusion_pytorch_model.safetensors";
    if (!fs::is_directory(te_dir)) throw check::Skip{"missing " + te_dir.string()};
    if (!fs::is_directory(tok_dir)) throw check::Skip{"missing " + tok_dir.string()};
    if (!fs::exists(vae_file)) throw check::Skip{"missing " + vae_file.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const fs::path out_dir = repo / ".scratch/T2D/out";
    fs::create_directories(out_dir);

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      // ---- text encoder session: config/host/tokenizer/work-budget/buffers all inside the sunk
      // MossTextEncoder (open sequence mirrors the pre-sink provisioning order step for step). ----
      moss::MossTextEncoder enc;
      enc.open(te_dir, tok_dir, stream);
      const int hidden = static_cast<int>(enc.config().hidden);

      // ---- shared negative branch: released default negative_prompt='' through the same template
      const moss::EncodedPrompt neg = enc.encode("", "neg(empty)", stream);
      dump_neg_ctx(neg, hidden, stream);

      // ---- DiT resident once; VAE decode face loaded from the real tree ----
      if (!fs::is_directory(tr_dir)) throw check::Skip{"missing " + tr_dir.string()};
      const auto st_tr_shared = std::make_shared<Safetensors>(Safetensors::resolve_checkpoint_path(tr_dir));
      auto arch = moss::probe_arch(*st_tr_shared);
      check::require(arch.has_value(), "DiT arch probe failed on the real transformer tree");
      // The reference chain feeds TE hidden states straight into the transformer's text embedder
      // (:381 -> :411): widths MUST agree or the released pipeline itself could not run.
      check::require(hidden == arch->text_dim,
                     "TE hidden != transformer text_dim -- chain wiring assumption broken");
      moss::MossDit dit;
      dit.load(st_tr_shared, *arch, 0, stream);
      check::require(dit.loaded(), "DiT failed to load");
      std::printf("dit loaded: dim=%d layers=%d latent_c=%d text_dim=%d\n", arch->dim, arch->layers,
                  arch->latent_channels, arch->text_dim);

      moss::Flux2VaeDecoder vae;
      const auto st_vae = std::make_shared<Safetensors>(vae_file);
      vae.load(*st_vae, stream);
      check::require(vae.loaded() && vae.packed_channels() == 128, "VAE load/geometry unexpected");

      // Sampling arena provisioned generously for batch-1 1024^2 (same constant as the product face).
      constexpr std::size_t k_sample_scratch = 8ull << 30;
      void* d_sample_scratch = nullptr;
      CUDA_OK(cudaMalloc(&d_sample_scratch, k_sample_scratch));

      struct Prompt {
        const char* label;
        std::string text;  // UTF-8 source strings kept as byte literals to survive any shell locale
      };
      const Prompt prompts[] = {
          {"en", "A cat wearing a wizard hat"},
          {"zh", "\xe4\xb8\x80\xe5\x8f\xaa\xe6\x88\xb4\xe5\xb8\x88\xe5\xb8\xbd\xe7\x9a\x84\xe7\x8c\xab"},
      };

      for (const Prompt& p : prompts) {
        const auto t0 = std::chrono::steady_clock::now();
        std::printf("[prompt %s] chain start ...\n", p.label);
        std::fflush(stdout);

        const moss::EncodedPrompt pos = enc.encode(p.text, p.label, stream);
        moss::dump_ctx_stats(p.label, pos.ctx_dev, pos.rows, hidden, neg.ctx_dev, neg.rows, "neg(empty)", stream);
        const bool ctx_only = std::getenv("TELA_MOSS_E2E_CTX_ONLY") != nullptr;
        if (ctx_only && std::getenv("TELA_MOSS_E2E_DUMP_CTX")) {
          const std::string dump_dir = getenv("TELA_MOSS_E2E_DUMP_CTX");
          fs::create_directories(dump_dir);
          moss::maybe_dump_ctx(dump_dir.c_str(), p.label, pos.ids, pos.ctx_dev, pos.rows, hidden, stream);
          CUDA_OK(cudaFree(pos.ctx_dev));
          if (ctx_only) continue;  // triage fast path: skip sampling/decode legs entirely
        }

        moss::SampleRequest req{};  // released defaults: 1024^2, 50 steps, guidance 3.0, seed constant
        // Diagnostic face (env-gated, behaviour-neutral by default): TELA_MOSS_E2E_GUIDANCE overrides
        // the CFG scale to ablate the negative branch cheaply during defect triage.
        if (const char* g_env = std::getenv("TELA_MOSS_E2E_GUIDANCE"))
          req.guidance_scale = static_cast<float>(std::strtod(g_env, nullptr));
        nn::Ctx ctx = nn::Ctx::over(d_sample_scratch, k_sample_scratch, stream);
        const moss::SampleResult res =
            moss::sample_moss(ctx, dit, req, {.ctx_dev = pos.ctx_dev, .text_len = pos.rows},
                              {.ctx_dev = neg.ctx_dev, .text_len = neg.rows}, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaFree(pos.ctx_dev));

        check::require(res.latents_chw_f32.size() ==
                           std::size_t(arch->latent_channels) * (1024 / 16) * (1024 / 16),
                       "sample result latent geometry unexpected");
        bool finite = true;
        for (const float v : res.latents_chw_f32) {
          if (!std::isfinite(v)) finite = false;
        }
        check::require(finite, "sampled latents carry non-finite values");

        // VAE decode: packed [128, 64, 64] CHW fp32 device -> 1024^2 interleaved RGB bytes.
        void* z_dev = nullptr;
        CUDA_OK(cudaMalloc(&z_dev, res.latents_chw_f32.size() * sizeof(float)));
        CUDA_OK(cudaMemcpyAsync(z_dev, res.latents_chw_f32.data(), res.latents_chw_f32.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
        const auto rgb = moss::decode_flux2_rgb(vae, static_cast<const float*>(z_dev), 1024 / 16, 1024 / 16, 128,
                                                stream);
        CUDA_OK(cudaFree(z_dev));
        check::require(rgb.size() == static_cast<std::size_t>(1024) * 1024 * 3, "decoded PNG byte count wrong");

        const fs::path png = out_dir / (std::string("moss_e2e_") + p.label + ".png");
        tela_outputs out{};
        out.frames = rgb.data();
        out.frame_count = 1;
        out.width = 1024;
        out.height = 1024;
        engine::write_image(out, png);
        check::require(fs::exists(png), "write_image produced no file");

        const auto t1 = std::chrono::steady_clock::now();
        std::printf("[prompt %s] steps=%d image=%s (%zu B) elapsed=%.1fs\n", p.label, res.executed_steps,
                    png.string().c_str(), rgb.size(), std::chrono::duration<double>(t1 - t0).count());
        std::fflush(stdout);
      }

      enc.close(stream);
      CUDA_OK(cudaFree(neg.ctx_dev));
      CUDA_OK(cudaFree(d_sample_scratch));
      cudaStreamDestroy(stream);
      std::printf("moss_e2e_image_probe ok\n");
      return 0;
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
  });
}
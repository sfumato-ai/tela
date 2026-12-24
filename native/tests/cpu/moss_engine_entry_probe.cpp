// Convergence gate W1: MOSS engine-entry alignment. Same prompt, same seed, same parameters,
// TWO consumption paths of the sunk chain must converge on ONE artifact family:
//   phase A -- probe posture: MossTextEncoder + sample_moss + decode_flux2_rgb driven directly
//              (exactly what the refactored moss_e2e_image_probe does for its en prompt);
//   phase B -- product posture: family().create() -> MossPipeline::configure/render through the
//              engine Options/tela_inputs faces.
// Determinism contract: the whole chain (philox noise leg, bf16 kernels, fp32 integration, VAE
// decode) has been demonstrated arena-independent and deterministic across repeated in-process
// stack, so both phases must agree EXACTLY -- latent elements bitwise, RGB bytes bitwise. Any
// divergence prints a measurement line first ([w1] readings) and then fails loudly.
// Sequential single-process layout keeps peak VRAM at one-path levels (phase A fully released
// before phase B loads). Skips cleanly when any real tree or CUDA device is absent.
#include "check.h"
#include "core/check.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/pipeline.h"
#include "models/moss/pipeline_impl.h"
#include "models/moss/vae.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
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

constexpr const char* k_prompt = "A cat wearing a wizard hat";  // same en prompt both phases
constexpr std::size_t k_sample_scratch = 8ull << 30;            // same arena constant as the product face

}  // namespace

int main() {
  return check::run("moss_engine_entry_probe", [] {
    // [anchor] CPU-side guidance anchors (lead-mandated: pin the 0/1/3 semantic
    // points of resolve_guidance before any CUDA work): cfg<=0 -> family default
    // 3.0 enabled; 0<cfg<=1 -> CFG disabled (guidance collapsed to 1); cfg>1 ->
    // explicit scale. Pure-function assertions, no asset/GPU dependency.
    {
      auto g0 = moss::resolve_guidance(0.0f);
      check::require(g0.cfg_enabled && g0.guidance == moss::k_guidance_scale,
                     "anchor: cfg==0 must resolve to family default 3.0 enabled");
      auto g1 = moss::resolve_guidance(1.0f);
      check::require(!g1.cfg_enabled && g1.guidance == 1.0f,
                     "anchor: cfg==1 must disable CFG (guidance 1.0, single pass)");
      auto g3 = moss::resolve_guidance(3.0f);
      check::require(g3.cfg_enabled && g3.guidance == 3.0f,
                     "anchor: cfg==3 must pass through as explicit guidance 3.0");
      auto gn = moss::resolve_guidance(std::numeric_limits<float>::quiet_NaN());
      check::require(gn.cfg_enabled && gn.guidance == moss::k_guidance_scale,
                     "anchor: NaN cfg must fall back to family default enabled");
    }

    const fs::path repo = check::repo(".");
    const fs::path te_dir = repo / ".scratch/T2A/moss/text_encoder";
    const fs::path tok_dir = repo / ".scratch/T2A/moss/tokenizer";
    const fs::path tr_dir = repo / ".scratch/T2A/moss/transformer";
    const fs::path vae_file = repo / ".scratch/T2A/moss/vae/diffusion_pytorch_model.safetensors";
    if (!fs::is_directory(te_dir)) throw check::Skip{"missing " + te_dir.string()};
    if (!fs::is_directory(tok_dir)) throw check::Skip{"missing " + tok_dir.string()};
    if (!fs::exists(vae_file)) throw check::Skip{"missing " + vae_file.string()};
    if (!fs::is_directory(tr_dir)) throw check::Skip{"missing " + tr_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    try {
      // ---- phase A: probe posture over the sunk faces ------------------------------------------------
      std::vector<float> lat_a;
      std::vector<std::uint8_t> rgb_a;
      {
        moss::MossTextEncoder enc;
        enc.open(te_dir, tok_dir, stream);
        const moss::EncodedPrompt neg = enc.encode("", "w1-neg", stream);
        const moss::EncodedPrompt pos = enc.encode(k_prompt, "w1-pos", stream);

        const auto st_tr_shared = std::make_shared<Safetensors>(Safetensors::resolve_checkpoint_path(tr_dir));
        const auto arch = moss::probe_arch(*st_tr_shared);
        check::require(arch.has_value(), "DiT arch probe failed on the real transformer tree");
        moss::MossDit dit;
        dit.load(st_tr_shared, *arch, 0, stream);
        check::require(dit.loaded(), "DiT failed to load");
        moss::Flux2VaeDecoder vae;
        const auto st_vae = std::make_shared<Safetensors>(vae_file);
        vae.load(*st_vae, stream);
        check::require(vae.loaded() && vae.packed_channels() == 128, "VAE load/geometry unexpected");

        void* d_scratch = nullptr;
        CUDA_OK(cudaMalloc(&d_scratch, k_sample_scratch));
        nn::Ctx ctx = nn::Ctx::over(d_scratch, k_sample_scratch, stream);
        moss::SampleRequest req{};  // released defaults: 50 steps, guidance 3.0, seed constant
        const moss::SampleResult res =
            moss::sample_moss(ctx, dit, req, {.ctx_dev = pos.ctx_dev, .text_len = pos.rows},
                              {.ctx_dev = neg.ctx_dev, .text_len = neg.rows}, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        lat_a = res.latents_chw_f32;

        void* z_dev = nullptr;
        CUDA_OK(cudaMalloc(&z_dev, lat_a.size() * sizeof(float)));
        CUDA_OK(cudaMemcpyAsync(z_dev, lat_a.data(), lat_a.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        rgb_a = moss::decode_flux2_rgb(vae, static_cast<const float*>(z_dev), 1024 / 16, 1024 / 16, 128, stream);
        CUDA_OK(cudaFree(z_dev));
        CUDA_OK(cudaFree(d_scratch));
        CUDA_OK(cudaFree(pos.ctx_dev));
        CUDA_OK(cudaFree(neg.ctx_dev));
        enc.close(stream);
        check::require(rgb_a.size() == static_cast<std::size_t>(1024) * 1024 * 3, "phase A pixel count wrong");
        std::printf("[w1] phase A captured (%zu latent elems, %zu rgb bytes)\n", lat_a.size(), rgb_a.size());
      }

      // ---- phase B: product posture through family().create()/configure/render ------------------------
      engine::RenderResult res_b;
      {
        const engine::Family fam = moss::family();
        check::require(fam.create != nullptr, "mossimage family must provide create()");
        std::unique_ptr<engine::Pipeline> pipe = fam.create();
        check::require(pipe != nullptr, "family().create() returned null");

        engine::Options opts;
        opts.device = 0;
        opts.checkpoint = tr_dir;     // sharded HF tree directory resolved inside configure
        opts.text_encoder = te_dir;
        opts.tokenizer = tok_dir;
        opts.extra.push_back("vae=" + vae_file.string());
        // Unknown-key negative contract (validate): a bogus extra must be rejected loudly here and
        // never reach load. Cheap in-process assertion riding along with the alignment gate.
        {
          engine::Options bad = opts;
          bad.extra.push_back("bogus_key=1");
          bool threw = false;
          try {
            moss::validate(bad);
          } catch (const parse::ValidationError&) {
            threw = true;
          }
          check::require(threw, "mossimage validate accepted an unknown extra key");
        }

        gpu::Profile profile{};
        pipe->configure(opts, profile, stream, nullptr, nullptr);

        tela_inputs in{};
        in.prompt = k_prompt;
        in.width = 1024;
        in.height = 1024;
        in.seed = 0;         // falls back to the shared default seed constant -> phase-identical draw
        in.cfg_scale = 0.f;  // unset -> released default guidance 3.0 -> CFG enabled both phases
        res_b = pipe->render(in, stream, nullptr, nullptr);
        pipe->free_vram(stream);
        std::printf("[w1] phase B rendered (%d latent elems, %zu frame bytes)\n", int(res_b.latent.size()),
                    res_b.frames.size());
      }

      // ---- convergence readings -----------------------------------------------------------------------
      check::require(res_b.latent.size() == lat_a.size(), "latent element counts diverged across paths");
      std::size_t lat_mismatch = 0;
      double lat_max_abs = 0.0;
      for (std::size_t i = 0; i < lat_a.size(); ++i) {
        if (res_b.latent[i] != lat_a[i]) ++lat_mismatch;
        const double d = std::fabs(double(res_b.latent[i]) - double(lat_a[i]));
        if (d > lat_max_abs) lat_max_abs = d;
      }
      check::require(res_b.frames.size() == rgb_a.size(), "pixel byte counts diverged across paths");
      std::size_t px_mismatch = 0;
      int px_max_abs = 0;
      for (std::size_t i = 0; i < rgb_a.size(); ++i) {
        const int d = int(res_b.frames[i]) - int(rgb_a[i]);
        if (d != 0) ++px_mismatch;
        if (std::abs(d) > px_max_abs) px_max_abs = std::abs(d);
      }
      std::printf(
          "[w1] CONVERGENCE: latent %zu/%zu mismatch max_abs=%.6e | pixels %zu/%zu mismatch max_abs=%d | "
          "encode_ms=%.1f sample_ms=%.1f decode_ms=%.1f\n",
          lat_mismatch, lat_a.size(), lat_max_abs, px_mismatch, rgb_a.size(), px_max_abs, res_b.encode_ms,
          res_b.sample_ms, res_b.decode_ms);
      check::require(lat_mismatch == 0, "W1: engine-path latents diverge from probe-path latents");
      check::require(px_mismatch == 0, "W1: engine-path pixels diverge from probe-path pixels");

      cudaStreamDestroy(stream);
      std::printf("moss_engine_entry_probe ok\n");
      return 0;
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
  });
}
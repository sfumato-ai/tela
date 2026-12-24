// QwenImage engine-entry smoke gate -- ONE prompt through the product face
// family().create() -> RenderPipeline::configure/render, reading the RGB24 frames contract
// directly (no probe-local PNG machinery): frame count/geometry, band sanity (non-degenerate std),
// latent geometry + finiteness, and a PNG materialization under the scratch output dir via the
// engine's own writer for downstream visual inspection. Also carries the qwenimage validate
// unknown-extra-key negative assertion (W2a companion to the options mounting).
// Skips cleanly when any real artifact or CUDA device is absent. Serial single-shot GPU discipline.
#include "check.h"
#include "core/check.h"
#include "engine/media.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/pipeline.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace qi = tela::models::qwenimage;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

constexpr const char* k_prompt = "A cat wearing a wizard hat";

}  // namespace

int main() {
  return check::run("qwenimage_engine_entry_probe", [] {
    const fs::path repo = check::repo(".");
    const fs::path dit_ckpt = repo / ".scratch/T3A/comfy-org/qwen_image_2.1_int8_convrot.safetensors";
    const fs::path te_ckpt = repo / ".scratch/T3A/comfy-org/qwen3vl_8b_int8_convrot.safetensors";
    const fs::path vae_ckpt = repo / ".scratch/T3A/comfy-org/qwen_image_2.1_vae_bf16.safetensors";
    const fs::path tok_dir = repo / ".scratch/T3A/qwen-image-2.1/processor";
    for (const auto& p : {dit_ckpt, te_ckpt, vae_ckpt})
      if (!fs::exists(p)) throw check::Skip{"missing " + p.string()};
    if (!fs::is_directory(tok_dir)) throw check::Skip{"missing " + tok_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    try {
      const engine::Family fam = qi::family();
      check::require(fam.options != nullptr && fam.validate != nullptr && fam.create != nullptr,
                     "qwenimage engine entry slots (options/validate/create) must be mounted");
      std::unique_ptr<engine::Pipeline> pipe = fam.create();
      check::require(pipe != nullptr, "family().create() returned null");

      engine::Options opts;
      opts.device = 0;
      opts.checkpoint = dit_ckpt;
      opts.text_encoder = te_ckpt;
      opts.tokenizer = tok_dir;
      opts.extra.push_back("vae=" + vae_ckpt.string());
      // Unknown-key negative contract: a bogus extra must be rejected loudly by the family validate.
      {
        engine::Options bad = opts;
        bad.extra.push_back("bogus_key=1");
        bool threw = false;
        try {
          qi::validate(bad);
        } catch (const parse::ValidationError&) {
          threw = true;
        }
        check::require(threw, "qwenimage validate accepted an unknown extra key");
      }
      // Pending-CFG guard: cfg above 1 must be refused at configure time too.
      {
        engine::Options bad = opts;
        bad.cfg_scale = 4.0f;
        bool threw = false;
        try {
          qi::validate(bad);
        } catch (const parse::ValidationError&) {
          threw = true;
        }
        check::require(threw, "qwenimage validate accepted cfg above 1 (CFG pending)");
      }

      gpu::Profile profile{};
      pipe->configure(opts, profile, stream, nullptr, nullptr);

      tela_inputs in{};
      in.prompt = k_prompt;
      in.width = 1024;
      in.height = 1024;
      in.seed = 0;         // falls back to the family default seed constant
      in.cfg_scale = 0.f;  // unset; CFG stays out of this family until a future ticket
      const engine::RenderResult res = pipe->render(in, stream, nullptr, nullptr);

      check::require(res.frame_count == 1 && res.width == 1024 && res.height == 1024,
                     "frame geometry != requested 1024x1024 single frame");
      check::require(res.frames.size() == static_cast<std::size_t>(1024) * 1024 * 3,
                     "frames byte count != W*H*3 RGB24 contract");
      double sum = 0, sumsq = 0;
      for (std::uint8_t b : res.frames) {
        sum += b;
        sumsq += double(b) * b;
      }
      const double mean = sum / res.frames.size();
      const double sd = std::sqrt(std::max(0.0, sumsq / res.frames.size() - mean * mean));
      std::printf("[w2b] u8 RGB all-plane mean=%.2f std=%.2f | latent %dx%dx%d | encode_ms=%.1f sample_ms=%.1f "
                  "decode_ms=%.1f peak=%.3f GiB\n",
                  mean, sd, res.latent_c, res.latent_h, res.latent_w, res.encode_ms, res.sample_ms, res.decode_ms,
                  double(res.peak_bytes) / double(1ull << 30));
      check::require(sd >= 1.0, "image is degenerate flat grey (std<1)");
      check::require(res.latent_c == qi::k_dit_latent_in && res.latent_h == 64 && res.latent_w == 64 &&
                         res.latent_t == 1 && res.latent.size() == std::size_t(qi::k_dit_latent_in) * 64 * 64,
                     "latent geometry != [64][64][64] CHW");
      for (const float v : res.latent)
        check::require(std::isfinite(v), "rendered latents carry non-finite values");

      const fs::path out_dir = repo / ".scratch/T4WIRE/out";
      fs::create_directories(out_dir);
      const fs::path png = out_dir / "qwenimage_engine_entry_en.png";
      tela_outputs out{};
      out.frames = res.frames.data();
      out.frame_count = 1;
      out.width = res.width;
      out.height = res.height;
      engine::write_image(out, png);
      check::require(fs::exists(png) && fs::file_size(png) > 50000, "engine write_image produced no plausible PNG");

      pipe->free_vram(stream);
      CUDA_OK(cudaStreamDestroy(stream));
      std::printf("qwenimage_engine_entry_probe ok\n");
      return 0;
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
  });
}
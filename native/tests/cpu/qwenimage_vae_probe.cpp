// QwenImage decoder-only VAE load-face gate (dedicated QI face).
//
// Legs:
//   A (hermetic, skips without CUDA): a synthetic checkpoint replicating the MEASURED structure
//     tables (resample stages 0..3, time_conv stages 0..2, shortcut at width transitions 2..4) is
//     written to scratch -- full-size channel widths are pinned constants of this family, so the
//     fixture weighs ~0.4 GB. Positive: load zero-throw, universe 136 tensors, scratch estimate,
//     composite decode over a 2x2 latent produces finite 4x32x32 output and two runs agree.
//     Negatives: missing key / unexpected extra key / foreign-shape attack (same-name tensor with
//     another family's dtype+shape) must all throw with their diagnostic channels.
//   B (real tree): the released VAE bf16 safetensors file loads zero-throw
//     with exactly the 136-key universe hit (encoder.* excluded by design); composite decode is
//     finite again. This gate checks loading, dimensionality and finiteness only.
#include "check.h"
#include "core/check.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/vae.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <utility>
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

// ---- synthetic fixture writer -------------------------------------------------------------

struct FixtureView {
  std::string key;
  TensorView view;
  std::vector<unsigned char> storage;
};

unsigned short bf_bits(float v) { return static_cast<__nv_bfloat16_raw>(__float2bfloat16(v)).x; }

FixtureView make_tensor(const std::string& key, const std::vector<std::int64_t>& shape, float amp) {
  FixtureView fv;
  fv.key = key;
  fv.storage.resize(shape.size() ? std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<>()) * 2 : 2,
                    0);
  const std::size_t n = fv.storage.size() / 2;
  // Deterministic bounded pattern: gammas land near 1.0, weights/biases scaled by amp.
  const float base = key.find(".gamma") != std::string::npos ? 1.0f : 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    const float v = base + amp * float(int((i * 7919) % 101) - 50) / 2048.0f;
    const unsigned short bits = bf_bits(v);
    fv.storage[2 * i] = static_cast<unsigned char>(bits & 0xff);
    fv.storage[2 * i + 1] = static_cast<unsigned char>(bits >> 8);
  }
  fv.view = TensorView{Dtype::bf16, shape, reinterpret_cast<const std::byte*>(fv.storage.data()),
                       fv.storage.size(), 0};
  return fv;
}

// Structure walk mirroring the measured tables INDEPENDENTLY of the product-side builder: if the
// two diverge, the strict loader refuses one of them loudly rather than either drifting silently.
std::vector<FixtureView> gen_fixture(const qi::QiVaeConfig& cfg) {
  std::vector<FixtureView> out;
  const auto add = [&out](const std::string& k, std::vector<std::int64_t> sh, float amp) {
    out.push_back(make_tensor(k, std::move(sh), amp));
  };
  auto resblock = [&add](const std::string& p, int in_c, int out_c) {
    add(p + ".residual.0.gamma", {in_c, 1, 1, 1}, 0.02f);
    add(p + ".residual.2.weight", {out_c, in_c, 1, 3, 3}, 0.02f);
    add(p + ".residual.2.bias", {out_c}, 0.02f);
    add(p + ".residual.3.gamma", {out_c, 1, 1, 1}, 0.02f);
    add(p + ".residual.6.weight", {out_c, out_c, 1, 3, 3}, 0.02f);
    add(p + ".residual.6.bias", {out_c}, 0.02f);
  };
  const int z = cfg.z_dim;
  const int mid = cfg.mid_channels();
  add("conv1.weight", {128, 128, 1, 1, 1}, 0.02f);
  add("conv1.bias", {128}, 0.02f);
  add("conv2.weight", {z, z, 1, 1, 1}, 0.02f);
  add("conv2.bias", {z}, 0.02f);
  add("decoder.conv1.weight", {mid, z, 1, 3, 3}, 0.02f);
  add("decoder.conv1.bias", {mid}, 0.02f);
  resblock("decoder.middle.0", mid, mid);
  add("decoder.middle.1.norm.gamma", {mid, 1, 1}, 0.02f);
  add("decoder.middle.1.to_qkv.weight", {3 * mid, mid, 1, 1}, 0.02f);
  add("decoder.middle.1.to_qkv.bias", {3 * mid}, 0.02f);
  add("decoder.middle.1.proj.weight", {mid, mid, 1, 1}, 0.02f);
  add("decoder.middle.1.proj.bias", {mid}, 0.02f);
  resblock("decoder.middle.2", mid, mid);
  for (int s = 0; s < cfg.levels; ++s) {
    const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
    const int c_s = cfg.level_channels(s);
    const int prev = s == 0 ? mid : cfg.level_channels(s - 1);
    resblock(sp + "0", prev, c_s);
    if (prev != c_s) {
      add(sp + "0.shortcut.weight", {c_s, prev, 1, 1, 1}, 0.02f);
      add(sp + "0.shortcut.bias", {c_s}, 0.02f);
    }
    resblock(sp + "1", c_s, c_s);
    resblock(sp + "2", c_s, c_s);
    if (cfg.has_resample[s]) {
      add(sp + "3.resample.1.weight", {c_s, c_s, 3, 3}, 0.02f);
      add(sp + "3.resample.1.bias", {c_s}, 0.02f);
    }
    if (cfg.has_time_conv[s]) {
      add(sp + "3.time_conv.weight", {2 * c_s, c_s, 1, 1, 1}, 0.02f);
      add(sp + "3.time_conv.bias", {2 * c_s}, 0.02f);
    }
  }
  const int head_c = cfg.level_channels(cfg.levels - 1);
  add("decoder.head.0.gamma", {head_c, 1, 1, 1}, 0.02f);
  add("decoder.head.2.weight", {cfg.out_channels, head_c, 1, 3, 3}, 0.02f);
  add("decoder.head.2.bias", {cfg.out_channels}, 0.02f);
  return out;
}

void write_fixture(const fs::path& file, std::vector<FixtureView>& views) {
  std::vector<std::pair<std::string, TensorView>> tv;
  tv.reserve(views.size());
  for (auto& v : views) tv.emplace_back(v.key, v.view);
  write_safetensors(file, tv);
}

// ---- decode leg ------------------------------------------------------------------------------

struct DecodeRun {
  std::vector<float> rgb;
};

DecodeRun run_decode(qi::VaeDecoder& dec, int lat_h, int lat_w, cudaStream_t stream, const float* z_chw) {
  const std::size_t z_elems = std::size_t(dec.config().z_dim) * lat_h * lat_w;
  const int out_h = lat_h * qi::k_vae_spatial_scale, out_w = lat_w * qi::k_vae_spatial_scale;
  const std::size_t out_elems = std::size_t(qi::k_vae_out_channels) * out_h * out_w;

  std::vector<float> z_host(z_elems);
  if (z_chw) {
    std::copy(z_chw, z_chw + z_elems, z_host.begin());
  } else {
    std::mt19937 rng(0x5A17Au);  // fixed seed: determinism legs compare like-for-like
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : z_host) v = dist(rng);
  }
  std::byte* d_mem = nullptr;
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_mem), dec.scratch_bytes(lat_h, lat_w) + (64ull << 20)));
  float* d_z = nullptr;
  float* d_rgb = nullptr;
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_z), z_elems * sizeof(float)));
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_rgb), out_elems * sizeof(float)));
  CUDA_OK(cudaMemcpyAsync(d_z, z_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  DecodeRun run;
  try {
    nn::Ctx ctx = nn::Ctx::over(d_mem, dec.scratch_bytes(lat_h, lat_w) + (64ull << 20), stream);
    dec.decode_z64(ctx, d_z, lat_h, lat_w, d_rgb, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    run.rgb.resize(out_elems);
    CUDA_OK(cudaMemcpyAsync(run.rgb.data(), d_rgb, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
  } catch (...) {
    cudaFree(d_mem);
    cudaFree(d_z);
    cudaFree(d_rgb);
    throw;
  }
  cudaFree(d_mem);
  cudaFree(d_z);
  cudaFree(d_rgb);
  return run;
}

bool all_finite(const std::vector<float>& v) {
  for (const float f : v)
    if (!std::isfinite(f)) return false;
  return true;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  check::require(a.size() == b.size(), "diff size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
  return m;
}

}  // namespace

int main() {
  return check::run("qwenimage_vae_probe", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    qi::QiVaeConfig cfg{};
    check::require(cfg.valid(), "shipped VAE config constants failed self-validation");
    check::require(qi::vae_expected_key_count(cfg) == 136, "universe must be exactly 136 tensors");
    std::printf("[vae] universe count = %zu; level channels:", qi::vae_expected_key_count(cfg));
    for (int s = 0; s < cfg.levels; ++s) std::printf(" %d", cfg.level_channels(s));
    std::printf("\n");

    // ---- leg A: hermetic synthetic ------------------------------------------------------------
    const char* root = std::getenv("QI_VAE_DIR");
    const fs::path dir = root ? fs::path(root) : check::scratch("qi_vae_synth");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
      auto views = gen_fixture(cfg);
      write_fixture(dir / "mini.safetensors", views);

      auto dec = qi::VaeDecoder::load(dir / "mini.safetensors", stream);
      check::require(dec->is_loaded(), "synthetic VAE reported not-loaded");
      check::require(dec->loaded_tensor_count() == 136, "packed tensor count != 136");
      check::require(dec->weight_bytes() > 0, "device arena empty after pack");
      std::printf("[vae-hermetic] packed %zu tensors into %zu bytes\n", dec->loaded_tensor_count(),
                  dec->weight_bytes());

      // Composite decode over a 2x2 latent -> 4x32x32 finite + deterministic.
      const DecodeRun r1 = run_decode(*dec, 2, 2, stream, nullptr);
      check::require(all_finite(r1.rgb), "synthetic decode produced non-finite values");
      const DecodeRun r2 = run_decode(*dec, 2, 2, stream, nullptr);
      const double md = max_abs_diff(r1.rgb, r2.rgb);
      std::printf("[vae-hermetic] decode 2x2 -> %dx%d finite=1 determinism max|Δ|=%.3e\n", 32, 32, md);
      check::require(md <= 1e-6, "decode is not deterministic across identical runs");

      // Negative A: missing key.
      {
        // Deep-copy minus the target: `views` itself must stay fully populated for the later
        // negative legs (a moved-out element would leave a dead view.data behind).
        std::vector<FixtureView> drop;
        for (auto& v : views)
          if (v.key != "decoder.head.2.bias") drop.push_back(v);
        write_fixture(dir / "missing.safetensors", drop);
        bool threw = false;
        try {
          qi::VaeDecoder::load(dir / "missing.safetensors", stream);
        } catch (const std::exception&) {
          threw = true;
        }
        check::require(threw, "loader accepted a checkpoint missing decoder.head.2.bias");
      }
      // Negative B: unexpected extra key (z-image vocabulary).
      {
        auto extra = views;
        extra.push_back(make_tensor("x_embedder.proj.weight", {8, 4}, 0.02f));
        write_fixture(dir / "extra.safetensors", extra);
        bool threw = false;
        try {
          qi::VaeDecoder::load(dir / "extra.safetensors", stream);
        } catch (const std::exception&) {
          threw = true;
        }
        check::require(threw, "loader accepted an unexpected foreign-family tensor");
      }
      // Negative C: same-name foreign-shape attack (wan/moss-style kt=3 geometry on conv2).
      {
        // Consistent-but-foreign geometry: rank-6 wan/moss-style kt=3 conv2 view backed by
        // right-sized storage so the FILE WRITER accepts it (the writer refuses shape/bytes
        // disagreement) -- then the strict LOADER must be the one that refuses.
        auto mutated = views;
        for (auto& v : mutated)
          if (v.key == "conv2.weight") {
            const std::vector<std::int64_t> foreign{64, 64, 1, 3, 3, 3};
            v.storage.assign(
                static_cast<std::size_t>(std::accumulate(foreign.begin(), foreign.end(), int64_t(1), std::multiplies<>())) * 2,
                0);
            v.view = TensorView{Dtype::bf16, foreign, reinterpret_cast<const std::byte*>(v.storage.data()),
                                v.storage.size(), 0};
          }
        write_fixture(dir / "shapeattack.safetensors", mutated);
        bool threw = false;
        try {
          qi::VaeDecoder::load(dir / "shapeattack.safetensors", stream);
        } catch (const std::exception&) {
          threw = true;
        }
        check::require(threw, "loader accepted a same-name tensor with another family's shape");
      }
      std::printf("[vae-hermetic] three negative classes rejected\n");
    }

    // ---- leg B: real tree ----------------------------------------------------------------------
    {
      const fs::path ckpt = check::repo(".scratch/T3A/comfy-org/qwen_image_2.1_vae_bf16.safetensors");
      if (!fs::exists(ckpt)) {
        std::printf("[vae-real] skipped: missing %s\n", ckpt.string().c_str());
      } else {
        auto dec = qi::VaeDecoder::load(ckpt, stream);
        check::require(dec->loaded_tensor_count() == 136, "real file universe must hit exactly 136 tensors");
        std::printf("[vae-real] zero-throw load over the 136-key universe; weights %zu bytes\n", dec->weight_bytes());
        const DecodeRun r1 = run_decode(*dec, 2, 2, stream, nullptr);
        check::require(all_finite(r1.rgb), "real-weight decode produced non-finite values");
        const DecodeRun r2 = run_decode(*dec, 2, 2, stream, nullptr);
        const double md = max_abs_diff(r1.rgb, r2.rgb);
        std::printf("[vae-real] decode 2x2 finite=1 determinism max|Δ|=%.3e\n", md);
        check::require(md <= 1e-6, "real-weight decode is not deterministic");
      }
    }

    cudaStreamDestroy(stream);
    std::printf("qwenimage_vae_probe ok\n");
    return 0;
  });
}
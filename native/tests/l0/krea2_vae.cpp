#include "common/test_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/krea2/vae.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

std::vector<float> read_floats(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<float> out(count);
  read_into(st, name, out.data(), count);
  return out;
}

struct Err {
  double rel_l2 = 0.0;
  double worst = 0.0;
};

// The reference keeps activations planar as `[C, H, W]`; the engine keeps them NHWC with channels
// padded out to eight, so the comparison walks both indexings rather than reshaping either.
Err compare_planar(const std::vector<__half>& got, int stride, const std::vector<float>& want, int height,
                   int width, int channels) {
  const std::size_t pixels = std::size_t(height) * std::size_t(width);
  double num = 0.0, den = 0.0, worst = 0.0;
  for (int c = 0; c < channels; ++c) {
    for (std::size_t p = 0; p < pixels; ++p) {
      const double g = double(__half2float(got[p * std::size_t(stride) + std::size_t(c)]));
      const double t = double(want[std::size_t(c) * pixels + p]);
      num += (g - t) * (g - t);
      den += t * t;
      worst = std::max(worst, std::abs(g - t));
    }
  }
  return {den > 0.0 ? std::sqrt(num / den) : 0.0, worst};
}

// Half-precision activations through a thirty-convolution stack drift; what matters is that every
// stage stays at that level rather than one of them being wrong.
constexpr double k_tolerance = 2e-2;

struct Oracle {
  const Safetensors* st = nullptr;
  cudaStream_t stream = nullptr;
  int checked = 0;
};

void compare_tap(void* user, const char* name, const __half* data, int height, int width, int channels,
                 int stride) {
  auto* oracle = static_cast<Oracle*>(user);
  const std::string key = std::string("stage.") + name;
  if (!oracle->st->has(key)) return;

  const std::vector<float> want = read_floats(*oracle->st, key);
  require(want.size() == std::size_t(channels) * std::size_t(height) * std::size_t(width),
          key + " is the shape the reference produced at that point, " + std::to_string(channels) + "x" +
              std::to_string(height) + "x" + std::to_string(width));

  std::vector<__half> got(std::size_t(height) * std::size_t(width) * std::size_t(stride));
  CUDA_CHECK(cudaStreamSynchronize(oracle->stream));
  CUDA_CHECK(cudaMemcpy(got.data(), data, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));

  const Err err = compare_planar(got, stride, want, height, width, channels);
  std::printf("  %-16s %4d x %-4d x %-4d rel_l2=%.3e worst=%.3e\n", name, height, width, channels,
              err.rel_l2, err.worst);
  require(std::isfinite(err.rel_l2) && err.rel_l2 < k_tolerance,
          key + " matches the reference (rel_l2 " + std::to_string(err.rel_l2) + ")");
  ++oracle->checked;
}

void warm_up_cublas() {
  void *x = nullptr, *w = nullptr, *y = nullptr;
  CUDA_CHECK(cudaMalloc(&x, 16u * 16 * 2));
  CUDA_CHECK(cudaMalloc(&w, 16u * 16 * 2));
  CUDA_CHECK(cudaMalloc(&y, 16u * 16 * 2));
  CUDA_CHECK(cudaMemset(x, 0, 16u * 16 * 2));
  CUDA_CHECK(cudaMemset(w, 0, 16u * 16 * 2));
  linear::bf16::multiply({.codes = x, .rows = 16, .cols = 16}, {.codes = w, .rows = 16, .cols = 16},
                         static_cast<__nv_bfloat16*>(y), nullptr);
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(w));
  CUDA_CHECK(cudaFree(y));
}

void test_vae_matches_reference(const std::filesystem::path& vae, const std::filesystem::path& fixture) {
  warm_up_cublas();
  const Safetensors weights_file(vae);
  const Safetensors st(fixture);
  const krea2::vae::Config cfg = krea2::vae::Config::load(weights_file);

  const std::vector<std::int64_t>& latent_shape = st.at("input.latent").shape;
  require(latent_shape.size() == 4, "the fixture's latent is [1, C, H, W]");
  require(int(latent_shape[1]) == cfg.z_dim, "the latent has the checkpoint's channel count");
  const int latent_h = int(latent_shape[2]), latent_w = int(latent_shape[3]);
  const int height = latent_h * krea2::vae::k_spatial_ratio;
  const int width = latent_w * krea2::vae::k_spatial_ratio;
  std::printf("  %dx%d image, %dx%d latent, z=%d base=%d stages=%d res_blocks=%d\n", width, height, latent_w,
              latent_h, cfg.z_dim, cfg.base_dim, cfg.stages(), cfg.res_blocks);

  // The stage widths the reference walks, which is the one thing a flat block list makes easy to
  // get wrong.
  for (int s = 0; s < cfg.stages(); ++s)
    std::printf("  stage %d: down %d -> %d, up %d -> %d\n", s, cfg.down_in(s), cfg.down_out(s), cfg.up_in(s),
                cfg.up_out(s));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  Heap heap;
  const krea2::vae::Weights w = krea2::vae::load(weights_file, cfg, heap, stream);
  std::printf("  weights = %.2f MiB\n", double(krea2::vae::vram_bytes(cfg)) / double(1u << 20));

  // Encode first: the reference's image in, its latent out, with every stage compared on the way.
  {
    const std::vector<std::int64_t>& rgb_shape = st.at("input.rgb").shape;
    require(rgb_shape.size() == 4 && int(rgb_shape[1]) == cfg.image_channels,
            "the fixture's image is [1, C, H, W]");
    require(int(rgb_shape[2]) == height && int(rgb_shape[3]) == width,
            "the fixture's image is the size its latent encodes from");
    const std::size_t pixels = std::size_t(height) * std::size_t(width);

    // The fixture keeps the image planar; `pack_image` reads it interleaved.
    const auto* planar = reinterpret_cast<const std::uint8_t*>(st.at("input.rgb").data);
    std::vector<std::uint8_t> interleaved(pixels * std::size_t(cfg.image_channels));
    for (std::size_t p = 0; p < pixels; ++p)
      for (int c = 0; c < cfg.image_channels; ++c)
        interleaved[p * std::size_t(cfg.image_channels) + std::size_t(c)] =
            planar[std::size_t(c) * pixels + p];

    auto* rgb_in = static_cast<std::uint8_t*>(heap.alloc(interleaved.size(), 256));
    CUDA_CHECK(cudaMemcpyAsync(rgb_in, interleaved.data(), interleaved.size(), cudaMemcpyHostToDevice,
                               stream));
    const std::size_t floats = std::size_t(cfg.z_dim) * std::size_t(latent_h) * std::size_t(latent_w);
    auto* out_dev = static_cast<float*>(heap.alloc(floats * sizeof(float), 256));

    const std::size_t bytes = krea2::vae::encode_scratch_bytes(cfg, height, width);
    std::printf("  encode scratch = %.2f MiB\n", double(bytes) / double(1u << 20));
    void* mem = heap.alloc(bytes, 256);

    Oracle oracle{&st, stream, 0};
    krea2::vae::encode(cfg, w, rgb_in, height, width, mem, bytes, out_dev, stream, compare_tap, &oracle);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(oracle.checked >= 4 + cfg.stages(),
            "every encoder stage the fixture captured was compared, got " + std::to_string(oracle.checked));

    std::vector<float> got(floats);
    CUDA_CHECK(cudaMemcpy(got.data(), out_dev, floats * sizeof(float), cudaMemcpyDeviceToHost));
    const std::vector<float> want = read_floats(st, "output.latent");
    require(want.size() == floats, "the fixture's latent is the size the image encodes to");

    double num = 0.0, den = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < floats; ++i) {
      const double d = double(got[i]) - double(want[i]);
      num += d * d;
      den += double(want[i]) * double(want[i]);
      worst = std::max(worst, std::abs(d));
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    std::printf("  latent: rel_l2=%.3e worst=%.3e\n", rel, worst);
    require(std::isfinite(rel) && rel < k_tolerance,
            "the encoded latent matches the reference (rel_l2 " + std::to_string(rel) + ")");
  }

  const std::vector<float> latent_host = read_floats(st, "input.latent");
  auto* latent_dev = static_cast<float*>(heap.alloc(latent_host.size() * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(latent_dev, latent_host.data(), latent_host.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));

  const std::size_t rgb_bytes = std::size_t(height) * std::size_t(width) * 3;
  auto* rgb_dev = static_cast<std::uint8_t*>(heap.alloc(rgb_bytes, 256));

  const std::size_t scratch_bytes = krea2::vae::decode_scratch_bytes(cfg, height, width);
  std::printf("  decode scratch = %.2f MiB\n", double(scratch_bytes) / double(1u << 20));
  void* scratch = heap.alloc(scratch_bytes, 256);

  Oracle oracle{&st, stream, 0};
  krea2::vae::decode(cfg, w, latent_dev, height, width, scratch, scratch_bytes, rgb_dev, stream,
                     compare_tap, &oracle);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(oracle.checked >= 3 + cfg.stages(),
          "every stage the fixture captured was compared, got " + std::to_string(oracle.checked));

  std::vector<std::uint8_t> got(rgb_bytes);
  CUDA_CHECK(cudaMemcpy(got.data(), rgb_dev, rgb_bytes, cudaMemcpyDeviceToHost));

  // The reference's bytes, planar, against the engine's interleaved ones.
  const TensorView& want_view = st.at("output.rgb");
  require(want_view.bytes == rgb_bytes, "the fixture's image is the size the latent decodes to");
  const auto* want = reinterpret_cast<const std::uint8_t*>(want_view.data);
  const std::size_t pixels = std::size_t(height) * std::size_t(width);

  std::size_t off_by_one = 0, worse = 0;
  int worst = 0;
  for (std::size_t p = 0; p < pixels; ++p) {
    for (int c = 0; c < 3; ++c) {
      const int diff = std::abs(int(got[p * 3 + std::size_t(c)]) - int(want[std::size_t(c) * pixels + p]));
      if (diff == 1) ++off_by_one;
      if (diff > 1) ++worse;
      worst = std::max(worst, diff);
    }
  }
  std::printf("  rgb bytes: %zu of %zu off by one, %zu off by more (worst %d)\n", off_by_one, 3 * pixels,
              worse, worst);
  // Half precision rounds a byte either way at the quantisation boundary; a stage that was wrong
  // would miss by far more than a couple of levels.
  require(worse * 100 < 3 * pixels, "the decoded bytes land on the reference's");
  require(worst <= 4, "no byte is off by more than rounding can explain, worst " + std::to_string(worst));

  CUDA_CHECK(cudaStreamDestroy(stream));
}

}

int main() {
  return check::run("krea2_vae", [] {
    test_vae_matches_reference(check::data("krea2/vae/qwen_image_vae.safetensors"),
                               check::data("krea2/parity/krea2_vae_fixture.safetensors"));
  });
}

#include "common/test_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/safetensors.h"

#include "kernels/linear/linear.h"

#include "models/qwenimage/vae.h"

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

// The reference keeps activations as [1, C, 1, H, W]; the engine keeps them NHWC with channels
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

// Half-precision activations through a 30-convolution stack drift; what matters is that every stage
// stays at that level rather than one of them being wrong.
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
          key + " is the shape the driver produced at that point");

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

// The first cuBLASLt handle a process creates can fail to allocate on CUDA 13, and a handle made
// after that reports no algorithm for shapes that work; one warm-up GEMM settles the library.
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

void test_round_trip_matches_reference(const std::filesystem::path& fixture) {
  warm_up_cublas();
  const Safetensors st(fixture);
  const qwenimage::vae::Config cfg = qwenimage::vae::Config::load(st);
  const std::vector<std::int64_t>& image_shape = st.at("input.image").shape;
  require(image_shape.size() == 5, "the fixture's image is [1, C, 1, H, W]");
  const int height = int(image_shape[3]), width = int(image_shape[4]);
  const int latent_h = height / qwenimage::vae::k_spatial_ratio;
  const int latent_w = width / qwenimage::vae::k_spatial_ratio;
  std::printf("  %dx%d image, %dx%d latent, z=%d base=%d/%d stages=%d\n", width, height, latent_w, latent_h,
              cfg.z_dim, cfg.base_dim, cfg.decoder_base_dim, cfg.stages());

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  Heap heap;
  const qwenimage::vae::Weights w = qwenimage::vae::load(st, cfg, heap, stream);
  std::printf("  weights = %.2f MiB\n", double(qwenimage::vae::vram_bytes(cfg)) / double(1u << 20));

  const TensorView& rgb_view = st.at("input.rgb");
  const std::size_t rgb_bytes = std::size_t(height) * std::size_t(width) * 3;
  require(rgb_view.bytes == rgb_bytes, "the fixture carries the image as the bytes a render would");
  auto* rgb_dev = static_cast<std::uint8_t*>(heap.alloc(rgb_bytes, 256));
  CUDA_CHECK(cudaMemcpyAsync(rgb_dev, rgb_view.data, rgb_bytes, cudaMemcpyHostToDevice, stream));

  const std::size_t latent_count =
      std::size_t(cfg.z_dim) * std::size_t(latent_h) * std::size_t(latent_w);
  auto* latent_dev = static_cast<float*>(heap.alloc(latent_count * sizeof(float), 256));

  const std::size_t encode_bytes = qwenimage::vae::encode_scratch_bytes(cfg, height, width);
  const std::size_t decode_bytes = qwenimage::vae::decode_scratch_bytes(cfg, height, width);
  std::printf("  encode scratch = %.2f MiB, decode scratch = %.2f MiB\n",
              double(encode_bytes) / double(1u << 20), double(decode_bytes) / double(1u << 20));
  void* scratch = heap.alloc(std::max(encode_bytes, decode_bytes), 256);

  Oracle oracle{&st, stream, 0};
  std::printf("  -- encode --\n");
  qwenimage::vae::encode(cfg, w, rgb_dev, height, width, scratch, encode_bytes, latent_dev, stream,
                         compare_tap, &oracle);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // `encode` hands back the DiT's own space, which is the distribution's mode shifted and scaled.
  std::vector<float> latent(latent_count);
  CUDA_CHECK(cudaMemcpy(latent.data(), latent_dev, latent_count * sizeof(float), cudaMemcpyDeviceToHost));
  const std::vector<float> want_latent = read_floats(st, "output.scaled");
  require(want_latent.size() == latent_count, "the scaled latent is the size the config implies");
  double num = 0.0, den = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < latent_count; ++i) {
    const double d = double(latent[i]) - double(want_latent[i]);
    num += d * d;
    den += double(want_latent[i]) * double(want_latent[i]);
    worst = std::max(worst, std::abs(d));
  }
  const double latent_rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
  std::printf("  latent (DiT space)      rel_l2=%.3e worst=%.3e\n", latent_rel, worst);
  require(std::isfinite(latent_rel) && latent_rel < k_tolerance,
          "the scaled latent matches the reference (rel_l2 " + std::to_string(latent_rel) + ")");

  // Decoding the reference's own latent keeps the two halves independent: a drifting encoder cannot
  // hide a broken decoder, or the other way round.
  CUDA_CHECK(cudaMemcpyAsync(latent_dev, want_latent.data(), latent_count * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  auto* out_dev = static_cast<std::uint8_t*>(heap.alloc(rgb_bytes, 256));
  std::printf("  -- decode --\n");
  qwenimage::vae::decode(cfg, w, latent_dev, height, width, scratch, decode_bytes, out_dev, stream,
                         compare_tap, &oracle);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::uint8_t> got_rgb(rgb_bytes);
  CUDA_CHECK(cudaMemcpy(got_rgb.data(), out_dev, rgb_bytes, cudaMemcpyDeviceToHost));

  // The reference clamps outside the decoder, so this also checks the clamp and the byte conversion.
  const std::vector<float> decoded = read_floats(st, "output.decoded");
  const std::size_t pixels = std::size_t(height) * std::size_t(width);
  std::size_t off_by_one = 0, worse = 0;
  for (int c = 0; c < 3; ++c) {
    for (std::size_t p = 0; p < pixels; ++p) {
      const double v = std::clamp(double(decoded[std::size_t(c) * pixels + p]), -1.0, 1.0);
      const int want_byte = int(std::lround((v + 1.0) * 255.0 / 2.0));
      const int diff = std::abs(int(got_rgb[p * 3 + std::size_t(c)]) - want_byte);
      if (diff == 1) ++off_by_one;
      if (diff > 1) ++worse;
    }
  }
  std::printf("  rgb bytes: %zu of %zu off by one, %zu off by more\n", off_by_one, pixels * 3, worse);
  // A byte is 1/127 of the model's range, so fp16 rounding reaches the neighbouring value; landing
  // two away would mean the arithmetic, not the quantisation, is off.
  require(worse == 0, "every decoded byte is within one step of the reference");
  require(off_by_one * 20 < pixels * 3, "the bulk of the decoded bytes are exact");

  require(oracle.checked == 2 * cfg.stages() + 8,
          "every stage the fixture taps was compared (" + std::to_string(oracle.checked) + ")");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

}

int main() {
  return check::run("qwenimage_vae", [] {
    test_round_trip_matches_reference(check::data("qwen_image21/parity/qi21_vae_fixture.safetensors"));
  });
}

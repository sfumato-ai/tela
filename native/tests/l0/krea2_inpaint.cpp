#include "common/test_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "models/krea2/kernels/blocks.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace latent = tela::krea2::latent;

constexpr int k_grid_h = 3, k_grid_w = 5, k_patch = 2, k_channels = 4;
constexpr int k_cells_h = k_grid_h * k_patch, k_cells_w = k_grid_w * k_patch;
constexpr int k_per_token = k_channels * k_patch * k_patch;
constexpr std::size_t k_count = std::size_t(k_grid_h) * k_grid_w * k_per_token;

float* upload(Heap& heap, const std::vector<float>& host, cudaStream_t stream) {
  auto* dev = static_cast<float*>(heap.alloc(host.size() * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  return dev;
}

std::vector<float> download(const float* dev, std::size_t count, cudaStream_t stream) {
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return host;
}

// The same `(token, element) -> cell` walk the kernels do, written out the long way. A kernel that
// agreed with a clever closed form of its own would agree with its own mistake.
std::size_t cell_of(std::size_t element) {
  const int within = int(element % std::size_t(k_per_token));
  const std::size_t token = element / std::size_t(k_per_token);
  const int square = within % (k_patch * k_patch);
  const int row = int(token / k_grid_w) * k_patch + square / k_patch;
  const int col = int(token % k_grid_w) * k_patch + square % k_patch;
  return std::size_t(row) * k_cells_w + std::size_t(col);
}

std::vector<float> graded_mask() {
  std::vector<float> mask(std::size_t(k_cells_h) * k_cells_w);
  for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = float(i) / float(mask.size() - 1);
  return mask;
}

std::vector<float> ramp(std::size_t count, float from, float step) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = from + step * float(i);
  return out;
}

float worst_gap(const std::vector<float>& got, const std::vector<float>& want) {
  float worst = 0.f;
  for (std::size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
  return worst;
}

void test_the_kept_region_follows_the_original(cudaStream_t stream, Heap& heap) {
  const float sigma = 0.42f;
  const std::vector<float> mask = graded_mask();
  const std::vector<float> clean = ramp(k_count, -1.f, 0.013f);
  const std::vector<float> noise = ramp(k_count, 2.f, -0.007f);
  const std::vector<float> start = ramp(k_count, 0.5f, 0.019f);

  float* state = upload(heap, start, stream);
  const latent::Masked m{upload(heap, mask, stream), k_grid_w, k_patch, k_channels};
  latent::renoise_masked(state, upload(heap, clean, stream), upload(heap, noise, stream), m, k_count,
                         sigma, stream);

  std::vector<float> want(k_count);
  for (std::size_t i = 0; i < k_count; ++i) {
    const float keep = 1.f - mask[cell_of(i)];
    const float forward = clean[i] + sigma * (noise[i] - clean[i]);
    want[i] = start[i] + keep * (forward - start[i]);
  }
  const float gap = worst_gap(download(state, k_count, stream), want);
  std::printf("  renoise_masked : worst=%.3e\n", gap);
  require(gap < 1e-5f, "the kept region is pulled onto the forward process (worst " + std::to_string(gap) + ")");
}

void test_holding_the_velocity_lands_on_the_original(cudaStream_t stream, Heap& heap) {
  const float sigma = 0.3f;
  const std::vector<float> mask = graded_mask();
  const std::vector<float> clean = ramp(k_count, 0.25f, -0.011f);
  const std::vector<float> state = ramp(k_count, -0.75f, 0.017f);
  const std::vector<float> predicted = ramp(k_count, 1.5f, -0.023f);

  float* velocity = upload(heap, predicted, stream);
  const latent::Masked m{upload(heap, mask, stream), k_grid_w, k_patch, k_channels};
  latent::hold_outside(velocity, upload(heap, state, stream), upload(heap, clean, stream), m, k_count,
                       sigma, stream);
  const std::vector<float> got = download(velocity, k_count, stream);

  std::vector<float> want(k_count);
  for (std::size_t i = 0; i < k_count; ++i) {
    const float keep = 1.f - mask[cell_of(i)];
    want[i] = predicted[i] + keep * ((state[i] - clean[i]) / sigma - predicted[i]);
  }
  const float gap = worst_gap(got, want);
  std::printf("  hold_outside   : worst=%.3e\n", gap);
  require(gap < 1e-5f, "the held velocity matches (worst " + std::to_string(gap) + ")");

  // The point of holding it: a last step of `x += -sigma * velocity` has to land on the original
  // wherever the mask keeps it, and that is what a reader of this code needs to be able to trust.
  float drift = 0.f;
  for (std::size_t i = 0; i < k_count; ++i) {
    if (mask[cell_of(i)] > 1e-6f) continue;
    drift = std::max(drift, std::fabs((state[i] - sigma * got[i]) - clean[i]));
  }
  std::printf("  lands on clean : worst=%.3e\n", drift);
  require(drift < 1e-5f, "a fully kept cell lands on the original exactly (worst " + std::to_string(drift) + ")");
}

// A mask the sampler never reads is the one failure this family of bugs likes: everything runs,
// nothing is held, and the picture looks plausible. Pinning the no-op case makes that visible.
void test_a_mask_of_ones_changes_nothing(cudaStream_t stream, Heap& heap) {
  const std::vector<float> all_repaint(std::size_t(k_cells_h) * k_cells_w, 1.f);
  const std::vector<float> clean = ramp(k_count, 3.f, 0.005f);
  const std::vector<float> predicted = ramp(k_count, -2.f, 0.009f);

  float* velocity = upload(heap, predicted, stream);
  const latent::Masked m{upload(heap, all_repaint, stream), k_grid_w, k_patch, k_channels};
  latent::hold_outside(velocity, upload(heap, clean, stream), upload(heap, clean, stream), m, k_count,
                       0.5f, stream);
  const float gap = worst_gap(download(velocity, k_count, stream), predicted);
  require(gap < 1e-6f, "a mask that repaints everything leaves the velocity alone");

  const std::vector<float> all_keep(std::size_t(k_cells_h) * k_cells_w, 0.f);
  float* again = upload(heap, predicted, stream);
  const latent::Masked keep{upload(heap, all_keep, stream), k_grid_w, k_patch, k_channels};
  latent::hold_outside(again, upload(heap, clean, stream), upload(heap, clean, stream), keep, k_count,
                       0.5f, stream);
  const std::vector<float> held = download(again, k_count, stream);
  float moved = 0.f;
  for (std::size_t i = 0; i < k_count; ++i) moved = std::max(moved, std::fabs(held[i]));
  require(moved < 1e-6f, "a mask that keeps everything stops the sample moving at all");
}

}

int main() {
  cudaStream_t stream{};
  CUDA_CHECK(cudaStreamCreate(&stream));
  Heap heap;

  std::printf("krea2_inpaint: grid=%dx%d patch=%d channels=%d cells=%dx%d\n", k_grid_h, k_grid_w,
              k_patch, k_channels, k_cells_h, k_cells_w);
  test_the_kept_region_follows_the_original(stream, heap);
  test_holding_the_velocity_lands_on_the_original(stream, heap);
  test_a_mask_of_ones_changes_nothing(stream, heap);

  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("krea2_inpaint ok\n");
  return 0;
}

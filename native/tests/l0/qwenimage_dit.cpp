#include "common/test_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include "kernels/linear/linear.h"


#include "models/qwenimage/dit.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

// Matches scripts/qwenimage_parity_fixture.py: one 8x8 condition image then one 8x8 target.
constexpr int k_side = 8;

template <class T>
std::vector<T> read_raw(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::vector<T> out(v.bytes / sizeof(T));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

std::vector<float> read_floats(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<float> out(count);
  read_into(st, name, out.data(), count);
  return out;
}

template <class T>
T* upload(Heap& heap, const std::vector<T>& host, cudaStream_t stream) {
  void* dev = heap.alloc(host.size() * sizeof(T), 256);
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return static_cast<T*>(dev);
}

struct Err {
  double rel_l2 = 0.0;
  double worst = 0.0;
};

Err compare(const std::vector<__nv_bfloat16>& got, const std::vector<float>& want) {
  double num = 0.0, den = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double g = double(__bfloat162float(got[i]));
    const double d = g - double(want[i]);
    num += d * d;
    den += double(want[i]) * double(want[i]);
    worst = std::max(worst, std::abs(d));
  }
  return {den > 0.0 ? std::sqrt(num / den) : 0.0, worst};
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

void test_forward_matches_reference(const std::filesystem::path& fixture) {
  warm_up_cublas();
  const Safetensors st(fixture);
  const qwenimage::Config cfg = qwenimage::Config::load(st);
  std::printf("  blocks=%d hidden=%d heads=%d ffn=%d latent=%d context=%d\n", cfg.blocks, cfg.hidden,
              cfg.heads, cfg.ffn, cfg.latent_channels, cfg.context_dim);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  Heap heap;
  PinnedUploader uploader("qwenimage_dit_test");
  // No adapters here: this fixture pins the forward, and a fold would move what it compares.
  const qwenimage::Weights w = qwenimage::load(st, cfg, lora::Stack{}, heap, uploader, stream);
  uploader.drain();

  const std::vector<qwenimage::Extent> images = {{1, k_side, k_side}, {1, k_side, k_side}};
  const qwenimage::Layout layout = qwenimage::Layout::plan(read_raw<std::uint8_t>(st, "input.img_mask"), images);

  // The raw encoder states and latents, which `pack` turns into the joint sequence.
  const std::vector<float> text_host = read_floats(st, "input.encoder_hidden_states");
  const std::vector<float> latent_host = read_floats(st, "input.hidden_states");
  const int text_rows = int(text_host.size() / std::size_t(cfg.context_dim));
  const int latent_rows = int(latent_host.size() / std::size_t(cfg.patch_elems()));
  require(text_rows * cfg.context_dim == int(text_host.size()), "the encoder states divide into rows");
  require(latent_rows * cfg.patch_elems() == int(latent_host.size()), "the latents divide into rows");
  std::vector<__nv_bfloat16> text_bf16(text_host.size()), latent_bf16(latent_host.size());
  for (std::size_t i = 0; i < text_host.size(); ++i) text_bf16[i] = __float2bfloat16_rn(text_host[i]);
  for (std::size_t i = 0; i < latent_host.size(); ++i) latent_bf16[i] = __float2bfloat16_rn(latent_host[i]);

  const std::vector<float> timestep = read_floats(st, "input.timestep");
  require(timestep.size() == 1, "one sampled timestep");

  const std::vector<float2> rope_host = qwenimage::rope_table(cfg, layout, images);
  const std::vector<__nv_bfloat16> time_host = qwenimage::time_embedding(timestep[0]);

  __nv_bfloat16* text_dev = upload(heap, text_bf16, stream);
  __nv_bfloat16* latent_dev = upload(heap, latent_bf16, stream);
  std::int32_t* source_dev = upload(heap, layout.source, stream);
  float2* rope_dev = upload(heap, rope_host, stream);
  __nv_bfloat16* time_dev = upload(heap, time_host, stream);
  norm::Range* ranges_dev = upload(heap, layout.mod_ranges, stream);

  // Packing is what turns the encoder's own output into the sequence the blocks read, so the test
  // starts where a render does rather than from a pre-packed fixture tap.
  auto* joint_dev = static_cast<__nv_bfloat16*>(
      heap.alloc(std::size_t(layout.rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  const std::size_t pack_scratch = qwenimage::pack_scratch_bytes(cfg, w, text_rows, latent_rows);
  {
    void* pack_mem = heap.alloc(pack_scratch, 256);
    nn::Ctx pc = nn::Ctx::over(pack_mem, pack_scratch, stream);
    qwenimage::pack(pc, cfg, w, layout, {text_dev, text_rows, cfg.context_dim},
                    {latent_dev, latent_rows, cfg.patch_elems()}, source_dev, false,
                    {joint_dev, layout.rows, cfg.hidden});
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  std::vector<__nv_bfloat16> got_joint(std::size_t(layout.rows) * std::size_t(cfg.hidden));
  CUDA_CHECK(cudaMemcpy(got_joint.data(), joint_dev, got_joint.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToHost));
  const std::vector<float> want_joint = read_floats(st, "stage.joint_in");
  require(want_joint.size() == got_joint.size(), "the packed sequence matches the planned layout");
  const Err packed = compare(got_joint, want_joint);
  std::printf("  pack          : rel_l2=%.4e worst=%.4e (scratch %.2f MiB)\n", packed.rel_l2, packed.worst,
              double(pack_scratch) / double(1u << 20));
  require(std::isfinite(packed.rel_l2) && packed.rel_l2 < 2e-2,
          "pack reproduces the reference's joint sequence (rel_l2 " + std::to_string(packed.rel_l2) + ")");

  qwenimage::Cache cache{};
  cache.rows = layout.rows;
  cache.prefix_rows = layout.prefix_rows;
  cache.kv = static_cast<__nv_bfloat16*>(
      heap.alloc(kv::bytes(cfg.blocks, cfg.heads, cfg.head_dim, layout.rows), 256));

  const std::size_t scratch = qwenimage::scratch_bytes(cfg, w, layout, false);
  std::printf("  prefill scratch = %.2f MiB, kv cache = %.2f MiB\n", double(scratch) / double(1u << 20),
              double(kv::bytes(cfg.blocks, cfg.heads, cfg.head_dim, layout.rows)) / double(1u << 20));
  void* scratch_dev = heap.alloc(scratch, 256);
  auto* out_dev = static_cast<__nv_bfloat16*>(
      heap.alloc(std::size_t(layout.rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  nn::Ctx c = nn::Ctx::over(scratch_dev, scratch, stream);
  qwenimage::forward(c, cfg, w, layout, time_dev, {joint_dev, layout.rows, cfg.hidden}, rope_dev, ranges_dev,
                     cache, false, {out_dev, layout.rows, cfg.patch_elems()});
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<__nv_bfloat16> got(std::size_t(layout.rows) * std::size_t(cfg.patch_elems()));
  CUDA_CHECK(cudaMemcpy(got.data(), out_dev, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  const std::vector<float> want = read_floats(st, "output.sample");
  require(want.size() == got.size(), "output shape matches the reference");

  const Err all = compare(got, want);
  // Only the target image's rows are what a render consumes; the reference leaves the prefix rows
  // in the output too, so both are reported.
  std::vector<__nv_bfloat16> got_target(got.begin() + std::size_t(layout.prefix_rows) * cfg.patch_elems(),
                                        got.end());
  std::vector<float> want_target(want.begin() + std::size_t(layout.prefix_rows) * cfg.patch_elems(),
                                 want.end());
  const Err target = compare(got_target, want_target);

  std::printf("  whole sequence: rel_l2=%.4e worst=%.4e\n", all.rel_l2, all.worst);
  std::printf("  target rows   : rel_l2=%.4e worst=%.4e\n", target.rel_l2, target.worst);

  // The reference runs in fp32 while this path is bf16 throughout, so the bar is bf16's own
  // accumulated error over two blocks, not an implementation tolerance.
  require(std::isfinite(target.rel_l2) && target.rel_l2 < 2e-2,
          "target rows match the fp32 reference (rel_l2 " + std::to_string(target.rel_l2) + ")");
  require(std::isfinite(all.rel_l2) && all.rel_l2 < 2e-2,
          "the whole joint sequence matches (rel_l2 " + std::to_string(all.rel_l2) + ")");

  // Decode replays the target rows against the keys and values prefill left behind. The maths is
  // the same, so it has to reproduce prefill's target rows -- that is what makes caching sound.
  const int target_rows = layout.target_rows();
  auto* decoded = static_cast<__nv_bfloat16*>(
      heap.alloc(std::size_t(target_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));
  const std::size_t decode_scratch = qwenimage::scratch_bytes(cfg, w, layout, true);
  void* decode_mem = heap.alloc(decode_scratch, 256);
  nn::Ctx dc = nn::Ctx::over(decode_mem, decode_scratch, stream);
  qwenimage::forward(dc, cfg, w, layout, time_dev,
                     {joint_dev + std::size_t(layout.prefix_rows) * cfg.hidden, target_rows, cfg.hidden},
                     rope_dev, ranges_dev, cache, true, {decoded, target_rows, cfg.patch_elems()});
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<__nv_bfloat16> got_decode(std::size_t(target_rows) * std::size_t(cfg.patch_elems()));
  CUDA_CHECK(cudaMemcpy(got_decode.data(), decoded, got_decode.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToHost));
  const Err replay = compare(got_decode, want_target);
  // The same rows two ways, so they agree far closer than either agrees with the reference: looser
  // hides a cache read at the wrong offset, which looks almost right for one block of thirty-two.
  std::vector<float> prefill_target;
  prefill_target.reserve(got_decode.size());
  for (std::size_t i = std::size_t(layout.prefix_rows) * std::size_t(cfg.patch_elems()); i < got.size(); ++i)
    prefill_target.push_back(__bfloat162float(got[i]));
  const Err against_prefill = compare(got_decode, prefill_target);
  std::printf("  decode vs prefill: rel_l2=%.4e worst=%.4e\n", against_prefill.rel_l2, against_prefill.worst);
  require(against_prefill.rel_l2 < 1e-3, "the cached decode reproduces what prefill computed for the same rows");
  std::printf("  decode replay : rel_l2=%.4e worst=%.4e (scratch %.2f MiB)\n", replay.rel_l2, replay.worst,
              double(decode_scratch) / double(1u << 20));
  require(std::isfinite(replay.rel_l2) && replay.rel_l2 < 2e-2,
          "decode reproduces the reference from the cached prefix (rel_l2 " +
              std::to_string(replay.rel_l2) + ")");
}

}

int main() {
  return check::run("qwenimage_dit", [] {
    test_forward_matches_reference(check::data("qwen_image21/parity/qi21_block_fixture.safetensors"));
  });
}

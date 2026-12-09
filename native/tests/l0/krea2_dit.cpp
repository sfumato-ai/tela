#include "common/test_support.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/common/kv_cache.h"
#include "models/krea2/dit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

constexpr int k_grid_h = 4;
constexpr int k_grid_w = 6;

std::vector<float> read_floats(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<float> out(count);
  read_into(st, name, out.data(), count);
  return out;
}

std::vector<__nv_bfloat16> narrow(const std::vector<float>& host) {
  std::vector<__nv_bfloat16> out(host.size());
  for (std::size_t i = 0; i < host.size(); ++i) out[i] = __float2bfloat16_rn(host[i]);
  return out;
}

template <class T>
T* upload(Heap& heap, const std::vector<T>& host, cudaStream_t stream) {
  void* dev = heap.alloc(host.size() * sizeof(T), 256);
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return static_cast<T*>(dev);
}

std::vector<__nv_bfloat16> download(const __nv_bfloat16* dev, std::size_t count) {
  std::vector<__nv_bfloat16> out(count);
  CUDA_CHECK(cudaMemcpy(out.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  return out;
}

struct Err {
  double rel_l2 = 0.0;
  double worst = 0.0;
};

Err compare(const std::vector<__nv_bfloat16>& got, const std::vector<float>& want) {
  double num = 0.0, den = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = double(__bfloat162float(got[i])) - double(want[i]);
    num += d * d;
    den += double(want[i]) * double(want[i]);
    worst = std::max(worst, std::abs(d));
  }
  return {den > 0.0 ? std::sqrt(num / den) : 0.0, worst};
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

void test_reference_span(const Safetensors& st, const krea2::Config& cfg, const krea2::Weights& w,
                         Heap& heap, const nn::Tensor<__nv_bfloat16>& text, int text_rows,
                         const krea2::Grid& target_grid, const __nv_bfloat16* time_dev,
                         cudaStream_t stream) {
  const std::vector<float> ids = read_floats(st, "ref.input.position_ids");
  require(ids.size() % 3 == 0, "the fixture's position ids are (row, 3)");
  const std::size_t rows = ids.size() / 3;

  // Every row whose frame index is `f > 0` belongs to reference `f - 1`; its grid is the extent of
  // the row and column that row carries.
  std::vector<krea2::Grid> ref_grids;
  for (std::size_t r = 0; r < rows; ++r) {
    const int frame = int(ids[r * 3 + 0]);
    if (frame <= 0) continue;
    if (int(ref_grids.size()) < frame) ref_grids.resize(std::size_t(frame));
    krea2::Grid& g = ref_grids[std::size_t(frame - 1)];
    g.height = std::max(g.height, int(ids[r * 3 + 1]) + 1);
    g.width = std::max(g.width, int(ids[r * 3 + 2]) + 1);
  }
  require(!ref_grids.empty(), "the fixture carries a reference span");

  const krea2::Layout layout = krea2::Layout::plan(text_rows, target_grid, ref_grids);
  std::printf("  refs          : %zu grids, %d reference rows, joint %d\n", ref_grids.size(),
              layout.ref_rows(), layout.rows());
  require(layout.rows() == int(rows), "the layout's joint length matches the fixture's ids");

  // The target's latents and the references' go through the same projection, so they arrive as one
  // run of rows with the references after the target.
  const int image_rows = target_grid.tokens();
  std::vector<__nv_bfloat16> image = narrow(read_floats(st, "input.hidden_states"));
  const std::vector<__nv_bfloat16> refs = narrow(read_floats(st, "ref.input.ref_tokens"));
  image.insert(image.end(), refs.begin(), refs.end());
  __nv_bfloat16* image_dev = upload(heap, image, stream);

  auto* joint_dev = static_cast<__nv_bfloat16*>(
      heap.alloc(std::size_t(layout.rows()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  const std::size_t pack_scratch = std::max<std::size_t>(krea2::pack_scratch_bytes(cfg, w, layout), 256);
  void* pack_mem = heap.alloc(pack_scratch, 256);
  nn::Ctx pc = nn::Ctx::over(pack_mem, pack_scratch, stream);
  krea2::pack(pc, cfg, w, layout, {text.data, text_rows, cfg.hidden},
              {image_dev, image_rows + layout.ref_rows(), cfg.patch_elems()},
              {joint_dev, layout.rows(), cfg.hidden});

  const std::vector<__nv_bfloat16> zero_host = krea2::time_embedding(cfg, 0.f);
  __nv_bfloat16* zero_dev = upload(heap, zero_host, stream);
  const std::vector<float2> rope_host = krea2::rope_table(cfg, layout);
  float2* rope_dev = upload(heap, rope_host, stream);
  const auto mod_ranges_host = layout.mod_ranges();
  const std::vector<norm::Range> mod_ranges_vec(mod_ranges_host.begin(), mod_ranges_host.end());
  norm::Range* mod_ranges_dev = upload(heap, mod_ranges_vec, stream);

  const std::size_t scratch = krea2::scratch_bytes(cfg, w, layout);
  void* scratch_dev = heap.alloc(scratch, 256);
  auto* out_dev = static_cast<__nv_bfloat16*>(heap.alloc(
      std::size_t(image_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  nn::Ctx c = nn::Ctx::over(scratch_dev, scratch, stream);
  krea2::forward(c, cfg, w, layout, time_dev, zero_dev, {joint_dev, layout.rows(), cfg.hidden}, rope_dev,
                 mod_ranges_dev, {}, krea2::Boost{}, {out_dev, image_rows, cfg.patch_elems()});
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<float> want = read_floats(st, "ref.output.sample");
  const std::vector<__nv_bfloat16> got =
      download(out_dev, std::size_t(image_rows) * std::size_t(cfg.patch_elems()));
  require(want.size() == got.size(), "the edit output is the target's shape, not the joint one");

  const Err all = compare(got, want);
  std::printf("  forward+refs  : rel_l2=%.4e worst=%.4e (scratch %.2f MiB)\n", all.rel_l2, all.worst,
              double(scratch) / double(1u << 20));
  require(std::isfinite(all.rel_l2) && all.rel_l2 < 2e-2,
          "the edit velocity matches the fp32 reference (rel_l2 " + std::to_string(all.rel_l2) + ")");

  {
    const std::vector<float> weights = layout.boost_weights(2.5f, 0.4f, false);
    require(weights.size() == std::size_t(layout.rows()), "one weight per key of the joint sequence");
    float* weights_dev = upload(heap, weights, stream);

    auto* boosted_dev = static_cast<__nv_bfloat16*>(heap.alloc(
        std::size_t(image_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));
    nn::Ctx bc = nn::Ctx::over(scratch_dev, scratch, stream);
    krea2::forward(bc, cfg, w, layout, time_dev, zero_dev, {joint_dev, layout.rows(), cfg.hidden},
                   rope_dev, mod_ranges_dev, {}, {weights_dev, text_rows, layout.split()},
                   {boosted_dev, image_rows, cfg.patch_elems()});
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const std::vector<float> want_boost = read_floats(st, "boosted.output.sample");
    const std::vector<__nv_bfloat16> got_boost =
        download(boosted_dev, std::size_t(image_rows) * std::size_t(cfg.patch_elems()));
    const Err be = compare(got_boost, want_boost);
    std::printf("  refs weighted : rel_l2=%.4e worst=%.4e\n", be.rel_l2, be.worst);
    require(std::isfinite(be.rel_l2) && be.rel_l2 < 2e-2,
            "the weighted edit velocity matches the fp32 reference (rel_l2 " + std::to_string(be.rel_l2) + ")");

    const Err against_plain = compare(got_boost, want);
    std::printf("  vs unweighted : rel_l2=%.4e (%.1fx the match error)\n", against_plain.rel_l2,
                against_plain.rel_l2 / be.rel_l2);
    require(against_plain.rel_l2 > 4.0 * be.rel_l2,
            "weighting the references moved the velocity clear of the unweighted run (" +
                std::to_string(against_plain.rel_l2) + " vs " + std::to_string(be.rel_l2) + ")");
  }

  // Placement: the scene kept on the target's grid and the subject moved beside it. The rotation is
  // the only thing that changes, so this is really a check that the layout puts a `beside` reference
  // where the reference implementation puts it -- off by one column and the velocity is wrong
  // everywhere, which is why the positions are compared directly as well as the output.
  {
    krea2::Layout placed = layout;
    placed.refs.back().place = krea2::Place::beside;

    const std::vector<float> want_ids = read_floats(st, "placed.input.position_ids");
    const std::vector<float2> placed_rope = krea2::rope_table(cfg, placed);
    require(want_ids.size() == std::size_t(placed.rows()) * 3, "the fixture's placed ids cover the sequence");

    const std::size_t subject0 = std::size_t(placed.split() + placed.refs.front().tokens());
    require(int(want_ids[subject0 * 3 + 2]) == layout.grid.width,
            "the reference starts the subject at the target's width");
    require(int(want_ids[std::size_t(placed.split()) * 3 + 2]) == 0, "and leaves the scene at zero");

    float2* placed_rope_dev = upload(heap, placed_rope, stream);
  const auto placed_ranges_host = placed.mod_ranges();
  const std::vector<norm::Range> placed_ranges_vec(placed_ranges_host.begin(), placed_ranges_host.end());
  norm::Range* placed_ranges_dev = upload(heap, placed_ranges_vec, stream);
    auto* placed_out = static_cast<__nv_bfloat16*>(heap.alloc(
        std::size_t(image_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));
    nn::Ctx qc = nn::Ctx::over(scratch_dev, scratch, stream);
    krea2::forward(qc, cfg, w, placed, time_dev, zero_dev, {joint_dev, placed.rows(), cfg.hidden},
                   placed_rope_dev, placed_ranges_dev, {}, krea2::Boost{},
                   {placed_out, image_rows, cfg.patch_elems()});
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const std::vector<float> want_placed = read_floats(st, "placed.output.sample");
    const Err pe = compare(download(placed_out, std::size_t(image_rows) * std::size_t(cfg.patch_elems())),
                           want_placed);
    std::printf("  refs beside   : rel_l2=%.4e worst=%.4e\n", pe.rel_l2, pe.worst);
    require(std::isfinite(pe.rel_l2) && pe.rel_l2 < 2e-2,
            "the beside placement matches the fp32 reference (rel_l2 " + std::to_string(pe.rel_l2) + ")");
  }

  kv::Cache cache{};
  cache.kv = static_cast<__nv_bfloat16*>(
      heap.alloc(krea2::ref_cache_bytes(cfg, layout), 256));
  const std::size_t fill_scratch =
      std::max<std::size_t>(krea2::ref_cache_scratch_bytes(cfg, w, layout), 256);
  void* fill_mem = heap.alloc(fill_scratch, 256);

  auto* ref_joint = static_cast<__nv_bfloat16*>(heap.alloc(
      std::size_t(layout.ref_rows()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  nn::Ctx fc = nn::Ctx::over(fill_mem, fill_scratch, stream);
  const nn::Tensor<const __nv_bfloat16> ref_latents{
      image_dev + std::size_t(image_rows) * std::size_t(cfg.patch_elems()), layout.ref_rows(),
      cfg.patch_elems()};
  krea2::project_latents(fc, cfg, w, ref_latents, {ref_joint, layout.ref_rows(), cfg.hidden});
  krea2::fill_ref_cache(fc, cfg, w, layout, zero_dev, {ref_joint, layout.ref_rows(), cfg.hidden},
                        rope_dev + std::size_t(layout.split()) * std::size_t(cfg.head_dim / 2), cache);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<float> want_kv = read_floats(st, "cached.ref_kv");
  const std::vector<__nv_bfloat16> got_kv = download(cache.kv, want_kv.size());
  require(want_kv.size() ==
              kv::bytes(cfg.blocks, cfg.kv_heads, cfg.head_dim, layout.ref_rows()) / sizeof(__nv_bfloat16),
          "the cache is the reference's shape");
  const Err keys = compare(got_kv, want_kv);
  std::printf("  ref_kv_cache  : rel_l2=%.4e worst=%.4e (%.2f MiB)\n", keys.rel_l2, keys.worst,
              double(krea2::ref_cache_bytes(cfg, layout)) / double(1u << 20));
  require(std::isfinite(keys.rel_l2) && keys.rel_l2 < 2e-2,
          "the cached keys and values match the reference (rel_l2 " + std::to_string(keys.rel_l2) + ")");

  // And the sampling pass that reads them back: text and target only, no reference rows.
  auto* step_joint = static_cast<__nv_bfloat16*>(heap.alloc(
      std::size_t(layout.split()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  nn::Ctx spc = nn::Ctx::over(pack_mem, pack_scratch, stream);
  krea2::pack(spc, cfg, w, layout, {text.data, text_rows, cfg.hidden},
              {image_dev, image_rows, cfg.patch_elems()}, {step_joint, layout.split(), cfg.hidden});

  const std::size_t cached_scratch = krea2::scratch_bytes(cfg, w, layout, true);
  void* cached_mem = heap.alloc(cached_scratch, 256);
  auto* cached_out = static_cast<__nv_bfloat16*>(heap.alloc(
      std::size_t(image_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));
  nn::Ctx cc = nn::Ctx::over(cached_mem, cached_scratch, stream);
  krea2::forward(cc, cfg, w, layout, time_dev, nullptr, {step_joint, layout.split(), cfg.hidden},
                 rope_dev, mod_ranges_dev, cache, krea2::Boost{},
                 {cached_out, image_rows, cfg.patch_elems()});
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const Err through = compare(download(cached_out, got.size()), read_floats(st, "cached.output.sample"));
  std::printf("  forward+cache : rel_l2=%.4e worst=%.4e (scratch %.2f MiB)\n", through.rel_l2,
              through.worst, double(cached_scratch) / double(1u << 20));
  require(std::isfinite(through.rel_l2) && through.rel_l2 < 2e-2,
          "the cached edit velocity matches the fp32 reference (rel_l2 " +
              std::to_string(through.rel_l2) + ")");

  // A reference span that changed nothing would let a port that ignored it pass this.
  const Err moved = compare(got, read_floats(st, "nopad.output.sample"));
  require(moved.rel_l2 > 1e-2,
          "the reference span moved the output away from the plain forward (rel_l2 " +
              std::to_string(moved.rel_l2) + ")");
}

void test_forward_matches_reference(const std::filesystem::path& fixture) {
  warm_up_cublas();
  const Safetensors st(fixture);
  const krea2::Config cfg = krea2::Config::load(st);
  std::printf("  blocks=%d hidden=%d heads=%d/%d x %d ffn=%d latent=%d text=%dx%d\n", cfg.blocks,
              cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ffn, cfg.latent_channels,
              cfg.text_layers, cfg.text_dim);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  Heap heap;
  PinnedUploader uploader("krea2_dit_test");
  const lora::Stack stack{};
  const krea2::Weights w = krea2::load(st, cfg, stack, heap, uploader, stream);
  uploader.drain();

  // The tapped encoder states arrive as [tokens, layers, dim], which is [tokens * layers, dim] once
  // flattened -- layer-major within a token, the axis the layerwise blocks attend across.
  const std::vector<float> tapped_host = read_floats(st, "nopad.input.encoder_hidden_states");
  const int text_rows =
      int(tapped_host.size() / (std::size_t(cfg.text_layers) * std::size_t(cfg.text_dim)));
  require(text_rows * cfg.text_layers * cfg.text_dim == int(tapped_host.size()),
          "the tapped states divide into tokens");

  const krea2::Layout layout = krea2::Layout::plan(text_rows, {k_grid_h, k_grid_w});
  std::printf("  text_rows=%d grid=%dx%d joint=%d\n", layout.text_rows, layout.grid.height,
              layout.grid.width, layout.rows());

  const std::vector<__nv_bfloat16> tapped_bf16 = narrow(tapped_host);
  __nv_bfloat16* tapped_dev = upload(heap, tapped_bf16, stream);

  const std::size_t text_scratch = krea2::text_scratch_bytes(cfg, w, text_rows);
  void* text_mem = heap.alloc(text_scratch, 256);
  nn::Ctx tc = nn::Ctx::over(text_mem, text_scratch, stream);
  const nn::Tensor<__nv_bfloat16> text =
      krea2::encode_text(tc, cfg, w, {tapped_dev, text_rows * cfg.text_layers, cfg.text_dim}, text_rows);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<float> want_text = read_floats(st, "nopad.stage.txt_in");
  const std::vector<__nv_bfloat16> got_text = download(text.data, text.numel());
  require(want_text.size() == got_text.size(), "the encoded text matches the reference's shape");
  const Err encoded = compare(got_text, want_text);
  std::printf("  encode_text   : rel_l2=%.4e worst=%.4e (scratch %.2f MiB)\n", encoded.rel_l2,
              encoded.worst, double(text_scratch) / double(1u << 20));
  require(std::isfinite(encoded.rel_l2) && encoded.rel_l2 < 2e-2,
          "the text tower reproduces the reference (rel_l2 " + std::to_string(encoded.rel_l2) + ")");

  // Packing projects the latents and lays them after the text, so the test starts from the latents
  // a render has rather than from a pre-packed fixture tap.
  const std::vector<__nv_bfloat16> latents_bf16 = narrow(read_floats(st, "input.hidden_states"));
  __nv_bfloat16* latents_dev = upload(heap, latents_bf16, stream);
  auto* joint_dev = static_cast<__nv_bfloat16*>(
      heap.alloc(std::size_t(layout.rows()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));

  // Packing writes straight into the joint sequence, so it may want no scratch at all; a render
  // sizes one arena for every stage and never sees a zero.
  const std::size_t pack_scratch = std::max<std::size_t>(krea2::pack_scratch_bytes(cfg, w, layout), 256);
  void* pack_mem = heap.alloc(pack_scratch, 256);
  nn::Ctx pc = nn::Ctx::over(pack_mem, pack_scratch, stream);
  krea2::pack(pc, cfg, w, layout, {text.data, text_rows, cfg.hidden},
              {latents_dev, layout.grid.tokens(), cfg.patch_elems()},
              {joint_dev, layout.rows(), cfg.hidden});
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<float> want_image = read_floats(st, "nopad.stage.img_in");
  const std::vector<__nv_bfloat16> got_image =
      download(joint_dev + std::size_t(layout.text_rows) * std::size_t(cfg.hidden), want_image.size());
  const Err packed = compare(got_image, want_image);
  std::printf("  pack          : rel_l2=%.4e worst=%.4e\n", packed.rel_l2, packed.worst);
  require(std::isfinite(packed.rel_l2) && packed.rel_l2 < 2e-2,
          "the image projection matches the reference (rel_l2 " + std::to_string(packed.rel_l2) + ")");

  const std::vector<float> timestep = read_floats(st, "input.timestep");
  require(timestep.size() == 1, "one sampled timestep");
  const std::vector<__nv_bfloat16> time_host = krea2::time_embedding(cfg, timestep[0]);
  __nv_bfloat16* time_dev = upload(heap, time_host, stream);

  // The rotary table is built here rather than read from the fixture, so a drift in the axis tiling
  // fails this test too and not only the cpu one.
  const std::vector<float2> rope_host = krea2::rope_table(cfg, layout);
  float2* rope_dev = upload(heap, rope_host, stream);
  const auto mod_ranges_host = layout.mod_ranges();
  const std::vector<norm::Range> mod_ranges_vec(mod_ranges_host.begin(), mod_ranges_host.end());
  norm::Range* mod_ranges_dev = upload(heap, mod_ranges_vec, stream);

  const std::size_t scratch = krea2::scratch_bytes(cfg, w, layout);
  void* scratch_dev = heap.alloc(scratch, 256);
  auto* out_dev = static_cast<__nv_bfloat16*>(heap.alloc(
      std::size_t(layout.grid.tokens()) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  nn::Ctx c = nn::Ctx::over(scratch_dev, scratch, stream);
  krea2::forward(c, cfg, w, layout, time_dev, nullptr, {joint_dev, layout.rows(), cfg.hidden}, rope_dev,
                 mod_ranges_dev, {}, krea2::Boost{}, {out_dev, layout.grid.tokens(), cfg.patch_elems()});
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const std::vector<float> want = read_floats(st, "nopad.output.sample");
  const std::vector<__nv_bfloat16> got =
      download(out_dev, std::size_t(layout.grid.tokens()) * std::size_t(cfg.patch_elems()));
  require(want.size() == got.size(), "the output shape matches the reference");

  const Err all = compare(got, want);
  std::printf("  forward       : rel_l2=%.4e worst=%.4e (scratch %.2f MiB)\n", all.rel_l2, all.worst,
              double(scratch) / double(1u << 20));
  // The reference runs in fp32 while this path is bf16 throughout, so the bar is bf16's own
  // accumulated error over four blocks, not an implementation tolerance.
  require(std::isfinite(all.rel_l2) && all.rel_l2 < 2e-2,
          "the velocity matches the fp32 reference (rel_l2 " + std::to_string(all.rel_l2) + ")");

  test_reference_span(st, cfg, w, heap, text, text_rows, layout.grid, time_dev, stream);

  CUDA_CHECK(cudaStreamDestroy(stream));
}

}

int main() {
  return check::run("krea2_dit", [] {
    test_forward_matches_reference(check::data("krea2/parity/krea2_block_fixture.safetensors"));
  });
}

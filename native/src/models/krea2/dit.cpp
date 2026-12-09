#include "models/krea2/dit.h"

#include "models/common/kv_cache.h"

#include "core/check.h"
#include "kernels/flash/flash.h"
#include "kernels/norm/norm.h"
#include "models/krea2/kernels/blocks.h"
#include "nn/mlp.h"

#include <array>
#include <cstdint>

#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::krea2 {
namespace {

enum Part : int {
  pre_scale = 0,
  pre_shift = 1,
  pre_gate = 2,
  post_scale = 3,
  post_shift = 4,
  post_gate = 5,
};

enum Final : int { final_scale = 0, final_shift = 1 };

const float* part(const float* parts, int which, int hidden) {
  return parts + std::size_t(which) * std::size_t(hidden);
}

nn::Tensor<__nv_bfloat16> biased(nn::Ctx& c, const Biased& lin, nn::Tensor<const __nv_bfloat16> x) {
  auto y = c.alloc<__nv_bfloat16>(x.rows, lin.w.out_features());
  lin.w.forward(c, x, y);
  if (!c.is_measuring()) bias::add(y.data, lin.bias, y.rows, y.cols, c.stream);
  return y;
}

struct Mod {
  nn::Tensor<__nv_bfloat16> temb{};  // [1, hidden]
  nn::Tensor<float> blocks{};        // [blocks * spans * 6, hidden]
  nn::Tensor<float> final_parts{};   // [2, hidden]
  int spans = 1;

  const float* of(int index, int mod_rows) const {
    return blocks.data + std::size_t(index) * std::size_t(spans) * std::size_t(mod_rows);
  }
};

Mod make_mod(nn::Ctx& c, const Config& cfg, const Weights& w, const __nv_bfloat16* time_emb,
             const __nv_bfloat16* zero_emb, int spans) {
  Mod mod{};
  mod.spans = spans;

  const auto widen_all = [&](const __nv_bfloat16* emb, int span) {
    auto first = biased(c, w.time_1, {emb, 1, cfg.timestep_dim});
    if (!c.is_measuring()) norm::gelu_tanh(first.data, first.numel(), c.stream);
    auto temb = biased(c, w.time_2, first);

    auto activated = c.alloc<__nv_bfloat16>(1, cfg.hidden);
    if (!c.is_measuring()) {
      CUDA_CHECK(cudaMemcpyAsync(activated.data, temb.data, activated.bytes(), cudaMemcpyDeviceToDevice,
                                 c.stream));
      norm::gelu_tanh(activated.data, activated.numel(), c.stream);
    }
    auto projected = biased(c, w.time_mod, activated);
    if (!c.is_measuring()) {
      for (int index = 0; index < cfg.blocks; ++index)
        modulation::widen_block(
            projected.data, w.blocks[std::size_t(index)].mod, cfg.hidden,
            mod.blocks.data + std::size_t(index) * std::size_t(mod.spans) * std::size_t(cfg.mod_rows()) +
                std::size_t(span) * std::size_t(cfg.mod_rows()),
            c.stream);
    }
    return temb;
  };

  mod.blocks = c.alloc<float>(cfg.blocks * mod.spans * k_mod_parts, cfg.hidden);
  mod.final_parts = c.alloc<float>(k_final_mod_parts, cfg.hidden);
  mod.temb = widen_all(time_emb, 0);
  if (mod.spans > 1) (void)widen_all(zero_emb, 1);
  if (!c.is_measuring())
    modulation::widen_final(mod.temb.data, w.last_mod, cfg.hidden, mod.final_parts.data, c.stream);
  return mod;
}

void project_into(nn::Ctx& c, const nn::Linear& lin, nn::Tensor<const __nv_bfloat16> x,
                  __nv_bfloat16* dst, int ldy) {
  nn::dense_gemm(c, {.w = lin.w.codes,
                     .x = x.data,
                     .y = dst,
                     .m = x.rows,
                     .n = lin.out_features(),
                     .k = lin.in_features(),
                     .ab_type = CUDA_R_16BF,
                     .cd_type = CUDA_R_16BF,
                     .compute = CUBLAS_COMPUTE_32F,
                     .ldx = x.cols,
                     .ldy = ldy,
                     .ldw = lin.in_features()});
}

struct Slot {
  const __nv_bfloat16* in = nullptr;
  int in_rows = 0;
  __nv_bfloat16* out = nullptr;
  const float* bias = nullptr;
  int bias_row0 = 0, bias_row1 = 0;
};

nn::Tensor<__nv_bfloat16> attend(nn::Ctx& c, const Attn& a, int q_heads, int kv_heads, int head_dim,
                                 int width, float eps, nn::Tensor<const __nv_bfloat16> x,
                                 const float2* rope, const std::int32_t* segments, int segment_count,
                                 Slot slot = {}) {
  const int rows = x.rows;
  const int stride = (q_heads + 2 * kv_heads) * head_dim;
  auto qkv = c.alloc<__nv_bfloat16>(rows, stride);
  project_into(c, a.wq, x, qkv.data, stride);
  project_into(c, a.wk, x, qkv.data + std::size_t(q_heads) * std::size_t(head_dim), stride);
  project_into(c, a.wv, x, qkv.data + std::size_t(q_heads + kv_heads) * std::size_t(head_dim), stride);
  auto gate = a.gate(c, x);

  auto attended = c.alloc<__nv_bfloat16>(rows, q_heads * head_dim);
  if (!c.is_measuring()) {
    flash::Args args{};
    args.q = qkv.data;
    args.k = qkv.data + std::size_t(q_heads) * std::size_t(head_dim);
    args.v = qkv.data + std::size_t(q_heads + kv_heads) * std::size_t(head_dim);
    args.row_stride = stride;
    args.head_stride = head_dim;
    args.rows = rows;
    args.q_heads = q_heads;
    args.kv_heads = kv_heads;
    args.head_dim = head_dim;
    args.out = attended.data;
    args.qk_norm(a.q_norm, a.k_norm, eps);
    args.full();
    if (rope != nullptr) {
      args.rope = rope;
      args.rope_pairs = head_dim / 2;
    }
    if (segments != nullptr) args.with_segments(segments, segment_count);
    if (slot.in != nullptr) args.prefix_kv(slot.in, slot.in_rows);
    if (slot.out != nullptr) args.write_kv(slot.out);
    if (slot.bias != nullptr) args.logit_bias(slot.bias, slot.bias_row0, slot.bias_row1);
    flash::attend(args, c.stream);
    attn::gate_sigmoid(attended.data, gate.data, attended.numel(), c.stream);
  }

  auto projected = c.alloc<__nv_bfloat16>(rows, width);
  a.wo.forward(c, attended, projected);
  return projected;
}

void run_text_block(nn::Ctx& c, const Config& cfg, const TextBlock& b, nn::Tensor<__nv_bfloat16> h,
                    const std::int32_t* segments, int segment_count) {
  nn::Ctx::Scope scope(&c, c.scratch.offset);
  const nn::RmsNorm<__nv_bfloat16> pre{b.prenorm, cfg.eps};
  auto attended = attend(c, b.attn, cfg.text_heads, cfg.text_kv_heads, cfg.text_head_dim, cfg.text_dim,
                         cfg.eps, pre(c, h), nullptr, segments, segment_count);
  if (!c.is_measuring()) nn::add_inplace(c, h, attended);

  const nn::RmsNorm<__nv_bfloat16> post{b.postnorm, cfg.eps};
  const nn::Mlp mlp{b.mlp.gate_up, b.mlp.down, nn::Activation::swiglu};
  mlp.add_to(c, post, h);
}

enum class RefKv { none, fill, read };

struct Carried {
  const __nv_bfloat16* y = nullptr;
  const float* gate = nullptr;
};

Carried run_blocks(nn::Ctx& c, const Config& cfg, const Weights& w, const Mod& mod,
                   nn::Tensor<__nv_bfloat16> h, const float2* rope, const norm::Range* ranges_dev,
                   int span_count, const kv::Cache& refs, RefKv side, const Boost& boost) {
  const int hidden = cfg.hidden, rows = h.rows;
  const int span_stride = cfg.mod_rows();

  auto carried = c.alloc<__nv_bfloat16>(rows, hidden);
  const __nv_bfloat16* res_y = nullptr;
  const float* res_gate = nullptr;

  for (int index = 0; index < cfg.blocks; ++index) {
    const Block& b = w.blocks[std::size_t(index)];
    const float* parts = mod.of(index, span_stride);
    nn::Ctx::Scope block_scope(&c, c.scratch.offset);

    auto normed = c.alloc<__nv_bfloat16>(rows, hidden);
    if (!c.is_measuring())
      norm::ada_norm_slice(h.data, res_y, res_gate, b.prenorm, cfg.eps, part(parts, pre_shift, hidden),
                           part(parts, pre_scale, hidden), span_stride, ranges_dev, span_count, 0, rows,
                           hidden, false, normed.data, c.stream);

    Slot slot{};
    if (side == RefKv::fill) slot.out = kv::block(refs, cfg.kv_heads, cfg.head_dim, index);
    if (side == RefKv::read) {
      slot.in = kv::block(refs, cfg.kv_heads, cfg.head_dim, index);
      slot.in_rows = refs.prefix_rows;
    }
    slot.bias = boost.key_bias;
    slot.bias_row0 = boost.row0;
    slot.bias_row1 = boost.row1;
    auto projected = attend(c, b.attn, cfg.heads, cfg.kv_heads, cfg.head_dim, hidden, cfg.eps, normed,
                            rope, nullptr, 0, slot);

    auto mlp_in = c.alloc<__nv_bfloat16>(rows, hidden);
    if (!c.is_measuring())
      norm::ada_norm_slice(h.data, projected.data, part(parts, pre_gate, hidden), b.postnorm, cfg.eps,
                           part(parts, post_shift, hidden), part(parts, post_scale, hidden), span_stride,
                           ranges_dev, span_count, 0, rows, hidden, false, mlp_in.data, c.stream);

    const nn::Mlp mlp{b.mlp.gate_up, b.mlp.down, nn::Activation::swiglu};
    mlp.forward(c, mlp_in, carried);

    res_y = carried.data;
    res_gate = part(parts, post_gate, hidden);
  }
  return {res_y, res_gate};
}

void finish(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout, const Mod& mod,
            nn::Tensor<__nv_bfloat16> h, Carried carried, nn::Tensor<__nv_bfloat16> out) {
  const int hidden = cfg.hidden;
  const __nv_bfloat16* res_y = carried.y;
  const float* res_gate = carried.gate;
  const int image_rows = layout.grid.tokens();
  auto tail = c.alloc<__nv_bfloat16>(image_rows, hidden);
  if (!c.is_measuring())
    norm::ada_norm_slice(h.data, res_y, res_gate, w.last_norm, cfg.eps,
                         part(mod.final_parts.data, final_shift, hidden),
                         part(mod.final_parts.data, final_scale, hidden), 0, nullptr, 0, layout.text_rows,
                         image_rows, hidden, false, tail.data, c.stream);
  w.last.w.forward(c, tail, out);
  if (!c.is_measuring()) bias::add(out.data, w.last.bias, out.rows, out.cols, c.stream);
}

}

std::vector<__nv_bfloat16> time_embedding(const Config& cfg, float timestep) {
  constexpr double k_time_factor = 1000.0;
  constexpr double k_max_period = 10000.0;
  const int half = cfg.timestep_dim / 2;

  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(cfg.timestep_dim));
  const double scaled = k_time_factor * double(timestep);
  for (int i = 0; i < half; ++i) {
    const double angle = scaled * std::exp(-std::log(k_max_period) * double(i) / double(half));
    out[std::size_t(i)] = __float2bfloat16_rn(float(std::cos(angle)));
    out[std::size_t(half + i)] = __float2bfloat16_rn(float(std::sin(angle)));
  }
  return out;
}

nn::Tensor<__nv_bfloat16> encode_text(nn::Ctx& c, const Config& cfg, const Weights& w,
                                      nn::Tensor<const __nv_bfloat16> tapped, int text_rows) {
  const int layers = cfg.text_layers;
  if (tapped.rows != text_rows * layers || tapped.cols != cfg.text_dim)
    throw std::runtime_error("krea2::encode_text: tapped is " + std::to_string(tapped.rows) + "x" +
                             std::to_string(tapped.cols) + ", wanted " +
                             std::to_string(text_rows * layers) + "x" + std::to_string(cfg.text_dim));

  auto segments = c.alloc<std::int32_t>(1, text_rows + 1);
  auto stacked = c.alloc<__nv_bfloat16>(tapped.rows, cfg.text_dim);
  if (!c.is_measuring()) {
    text::layer_segments(text_rows, layers, segments.data, c.stream);
    CUDA_CHECK(cudaMemcpyAsync(stacked.data, tapped.data, stacked.bytes(), cudaMemcpyDeviceToDevice,
                               c.stream));
  }
  for (const TextBlock& b : w.layerwise) run_text_block(c, cfg, b, stacked, segments.data, text_rows);

  auto fused = c.alloc<__nv_bfloat16>(text_rows, cfg.text_dim);
  if (!c.is_measuring())
    text::project_layers(stacked.data, static_cast<const __nv_bfloat16*>(w.projector.w.codes), text_rows,
                         layers, cfg.text_dim, fused.data, c.stream);
  for (const TextBlock& b : w.refiner) run_text_block(c, cfg, b, fused, nullptr, 0);

  auto normed = c.alloc<__nv_bfloat16>(text_rows, cfg.text_dim);
  if (!c.is_measuring())
    norm::rms_norm(fused.data, w.txt_norm, text_rows, cfg.text_dim, cfg.eps, normed.data, c.stream);
  auto wide = biased(c, w.txt_1, normed);
  if (!c.is_measuring()) norm::gelu_tanh(wide.data, wide.numel(), c.stream);
  return biased(c, w.txt_2, wide);
}

void pack(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
          nn::Tensor<const __nv_bfloat16> text, nn::Tensor<const __nv_bfloat16> latents,
          nn::Tensor<__nv_bfloat16> joint) {
  if (text.rows != layout.text_rows || text.cols != cfg.hidden)
    throw std::runtime_error("krea2::pack: the text is " + std::to_string(text.rows) + "x" +
                             std::to_string(text.cols) + ", wanted " + std::to_string(layout.text_rows) +
                             "x" + std::to_string(cfg.hidden));
  if (latents.cols != cfg.patch_elems())
    throw std::runtime_error("krea2::pack: the latents are " + std::to_string(latents.cols) +
                             " wide, wanted " + std::to_string(cfg.patch_elems()));
  if (joint.rows != layout.text_rows + latents.rows || joint.cols != cfg.hidden)
    throw std::runtime_error("krea2::pack: the joint is " + std::to_string(joint.rows) + "x" +
                             std::to_string(joint.cols) + ", wanted " +
                             std::to_string(layout.text_rows + latents.rows) + "x" +
                             std::to_string(cfg.hidden));

  nn::Tensor<__nv_bfloat16> image{joint.data + std::size_t(layout.text_rows) * std::size_t(cfg.hidden),
                                  latents.rows, cfg.hidden};
  project_latents(c, cfg, w, latents, image);
  if (!c.is_measuring())
    CUDA_CHECK(cudaMemcpyAsync(joint.data, text.data, text.bytes(), cudaMemcpyDeviceToDevice, c.stream));
}

void project_latents(nn::Ctx& c, const Config& cfg, const Weights& w,
                     nn::Tensor<const __nv_bfloat16> latents, nn::Tensor<__nv_bfloat16> out) {
  w.first.w.forward(c, latents, out);
  if (!c.is_measuring()) bias::add(out.data, w.first.bias, out.rows, out.cols, c.stream);
}

void forward(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
             const __nv_bfloat16* time_emb, const __nv_bfloat16* zero_emb,
             nn::Tensor<const __nv_bfloat16> joint, const float2* rope, const kv::Cache& refs,
             const Boost& boost, nn::Tensor<__nv_bfloat16> out) {
  const bool cached = !refs.empty();
  const int want_rows = cached ? layout.split() : layout.rows();
  if (joint.rows != want_rows || joint.cols != cfg.hidden)
    throw std::runtime_error("krea2::forward: joint is " + std::to_string(joint.rows) + "x" +
                             std::to_string(joint.cols) + ", wanted " + std::to_string(want_rows) + "x" +
                             std::to_string(cfg.hidden));
  if (int(w.blocks.size()) != cfg.blocks)
    throw std::runtime_error("krea2::forward: the weights hold " + std::to_string(w.blocks.size()) +
                             " blocks but the config says " + std::to_string(cfg.blocks));

  const int spans = (!cached && layout.ref_rows() > 0) ? 2 : 1;
  if (!c.is_measuring() && (spans > 1) != (zero_emb != nullptr))
    throw std::runtime_error("krea2::forward: a reference span needs the zero timestep embedding, and "
                             "a sequence without one has nothing to condition at zero");
  const Mod mod = make_mod(c, cfg, w, time_emb, zero_emb, spans);

  const std::array<norm::Range, 2> ranges{norm::Range{0, layout.split(), 0},
                                          norm::Range{layout.split(), layout.rows(), 1}};
  const int span_count = spans > 1 ? int(ranges.size()) : 0;
  auto* ranges_dev =
      span_count > 0 ? static_cast<norm::Range*>(c.alloc<norm::Range>(span_count, 1).data) : nullptr;
  if (ranges_dev != nullptr && !c.is_measuring())
    CUDA_CHECK(cudaMemcpyAsync(ranges_dev, ranges.data(), sizeof(norm::Range) * std::size_t(span_count),
                               cudaMemcpyHostToDevice, c.stream));

  auto h = c.alloc<__nv_bfloat16>(joint.rows, cfg.hidden);
  if (!c.is_measuring())
    CUDA_CHECK(cudaMemcpyAsync(h.data, joint.data, h.bytes(), cudaMemcpyDeviceToDevice, c.stream));

  const Carried carried = run_blocks(c, cfg, w, mod, h, rope, ranges_dev, span_count, refs,
                                     cached ? RefKv::read : RefKv::none, boost);
  finish(c, cfg, w, layout, mod, h, carried, out);
}

void fill_ref_cache(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
                    const __nv_bfloat16* zero_emb, nn::Tensor<const __nv_bfloat16> refs,
                    const float2* rope, kv::Cache& cache) {
  const int rows = layout.ref_rows();
  if (rows <= 0) throw std::runtime_error("krea2::fill_ref_cache: the layout carries no references");
  if (refs.rows != rows || refs.cols != cfg.hidden)
    throw std::runtime_error("krea2::fill_ref_cache: the references are " + std::to_string(refs.rows) +
                             "x" + std::to_string(refs.cols) + ", wanted " + std::to_string(rows) + "x" +
                             std::to_string(cfg.hidden));
  cache.rows = rows;
  cache.prefix_rows = rows;

  const Mod mod = make_mod(c, cfg, w, zero_emb, nullptr, 1);
  auto h = c.alloc<__nv_bfloat16>(rows, cfg.hidden);
  if (!c.is_measuring())
    CUDA_CHECK(cudaMemcpyAsync(h.data, refs.data, h.bytes(), cudaMemcpyDeviceToDevice, c.stream));
  run_blocks(c, cfg, w, mod, h, rope, nullptr, 0, cache, RefKv::fill, Boost{});
}

std::size_t pack_scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout) {
  nn::Ctx c = nn::Ctx::measure();
  const int image_rows = layout.grid.tokens() + layout.ref_rows();
  pack(c, cfg, w, layout, {nullptr, layout.text_rows, cfg.hidden},
       {nullptr, image_rows, cfg.patch_elems()}, {nullptr, layout.text_rows + image_rows, cfg.hidden});
  return c.total_bytes();
}

std::size_t text_scratch_bytes(const Config& cfg, const Weights& w, int text_rows) {
  nn::Ctx c = nn::Ctx::measure();
  (void)encode_text(c, cfg, w, {nullptr, text_rows * cfg.text_layers, cfg.text_dim}, text_rows);
  return c.total_bytes();
}

std::size_t scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout, bool cached_refs) {
  nn::Ctx c = nn::Ctx::measure();
  auto out = c.alloc<__nv_bfloat16>(layout.grid.tokens(), cfg.patch_elems());
  const kv::Cache refs =
      cached_refs ? kv::Cache{nullptr, layout.ref_rows(), layout.ref_rows()} : kv::Cache{};
  const int rows = cached_refs ? layout.split() : layout.rows();
  forward(c, cfg, w, layout, nullptr, nullptr, {nullptr, rows, cfg.hidden}, nullptr, nullptr, refs, Boost{},
          out);
  return c.total_bytes();
}

std::size_t ref_cache_bytes(const Config& cfg, const Layout& layout) {
  return kv::bytes(cfg.blocks, cfg.kv_heads, cfg.head_dim, layout.ref_rows());
}

std::size_t ref_cache_scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout) {
  nn::Ctx c = nn::Ctx::measure();
  kv::Cache cache{nullptr, layout.ref_rows(), layout.ref_rows()};
  fill_ref_cache(c, cfg, w, layout, nullptr, {nullptr, layout.ref_rows(), cfg.hidden}, nullptr, cache);
  return c.total_bytes();
}

}

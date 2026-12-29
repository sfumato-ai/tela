#include "models/qwenimage/dit.h"

#include "core/check.h"
#include "kernels/flash/flash.h"
#include "kernels/norm/norm.h"
#include "models/qwenimage/kernels/joint.h"
#include "models/qwenimage/kernels/modulation.h"
#include "nn/mlp.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::qwenimage {

namespace {

struct Mod {
  nn::Tensor<float> block{};  // [2, 4 * hidden]
  nn::Tensor<float> out{};    // [2, hidden] for the final norm

  const float* part(Part which, int hidden) const noexcept {
    return block.data + std::size_t(int(which)) * std::size_t(hidden);
  }
};

Mod make_mod(nn::Ctx& c, const Config& cfg, const Weights& w, const __nv_bfloat16* time_emb) {
  const int hidden = cfg.hidden;
  auto projected = c.alloc<__nv_bfloat16>(2, hidden);
  auto temb = c.alloc<__nv_bfloat16>(2, hidden);
  auto block = c.alloc<__nv_bfloat16>(2, k_mod_parts * hidden);
  auto tail = c.alloc<__nv_bfloat16>(2, hidden);

  Mod mod{};
  mod.block = c.alloc<float>(2, k_mod_parts * hidden);
  mod.out = c.alloc<float>(2, hidden);

  w.time_1.forward(c, {time_emb, 2, k_timestep_dim}, projected);
  if (!c.is_measuring()) norm::silu(projected.data, projected.numel(), c.stream);
  w.time_2.forward(c, projected, temb);

  if (!c.is_measuring()) norm::silu(temb.data, temb.numel(), c.stream);
  w.modulation.forward(c, temb, block);
  w.norm_out.forward(c, temb, tail);
  if (!c.is_measuring())
    modulation::widen(block.data, tail.data, hidden, mod.block.data, mod.out.data, c.stream);
  return mod;
}

flash::Args base_args(const Config& cfg, const Block& b, nn::Tensor<__nv_bfloat16> qkv,
                      nn::Tensor<__nv_bfloat16> out, int rows) {
  const int inner = cfg.q_dim();
  flash::Args a{};
  a.q = qkv.data;
  a.k = qkv.data + std::size_t(rows) * std::size_t(inner);
  a.v = qkv.data + std::size_t(2) * std::size_t(rows) * std::size_t(inner);
  a.row_stride = inner;
  a.head_stride = cfg.head_dim;
  a.rows = rows;
  a.q_heads = cfg.heads;
  a.kv_heads = cfg.heads;
  a.head_dim = cfg.head_dim;
  a.out = out.data;
  a.qk_norm(b.q_norm, b.k_norm, cfg.eps);
  return a;
}

void attend_prefill(const Config& cfg, const Layout& layout, const Block& b,
                    nn::Tensor<__nv_bfloat16> qkv, nn::Tensor<__nv_bfloat16> out,
                    const float2* rope, __nv_bfloat16* cache, cudaStream_t stream) {
  const int inner = cfg.q_dim();
  flash::Args prep = base_args(cfg, b, qkv, out, layout.rows);
  prep.rope = rope;
  prep.rope_pairs = cfg.head_dim / 2;
  prep.write_kv(cache);
  prep.prepare_only = true;
  flash::attend(prep, stream);

  flash::Args seg = prep;
  seg.prepare_only = false;
  seg.norm = flash::Norm::none;
  seg.q_norm = seg.k_norm = nullptr;
  seg.rope = nullptr;
  seg.rope_pairs = 0;
  seg.kv_out = nullptr;
  seg.prefix_stride = layout.rows;

  for (int r = 0; r < layout.runs(); ++r) {
    const int start = layout.bounds[std::size_t(r)];
    const int end = layout.bounds[std::size_t(r) + 1];
    const std::size_t skip = std::size_t(start) * std::size_t(inner);
    seg.q = prep.q + skip;
    seg.k = prep.k + skip;
    seg.v = prep.v + skip;
    seg.out = prep.out + skip;
    seg.rows = end - start;
    seg.prefix = start > 0 ? cache : nullptr;
    seg.prefix_rows = start;
    seg.mask = layout.text_run[std::size_t(r)] ? flash::Mask::causal : flash::Mask::full;
    flash::attend(seg, stream);
  }
}

void attend_decode(const Config& cfg, const Layout& layout, const Block& b,
                   nn::Tensor<__nv_bfloat16> qkv, nn::Tensor<__nv_bfloat16> out,
                   const float2* rope, const Cache& cache, int index, cudaStream_t stream) {
  flash::Args a = base_args(cfg, b, qkv, out, layout.target_rows());
  a.rope = rope + std::size_t(layout.prefix_rows) * std::size_t(cfg.head_dim / 2);
  a.rope_pairs = cfg.head_dim / 2;
  a.mask = flash::Mask::full;
  a.prefix = kv::block(cache, cfg.heads, cfg.head_dim, index);
  a.prefix_rows = cache.prefix_rows;
  a.prefix_stride = cache.rows;
  flash::attend(a, stream);
}

void run_blocks(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout, const Mod& mod,
                nn::Tensor<__nv_bfloat16> h, const float2* rope, const norm::Range* ranges, Cache& cache,
                bool decode, nn::Tensor<__nv_bfloat16> out) {
  const int hidden = cfg.hidden;
  const int rows = h.rows;
  const int mod_stride = k_mod_parts * hidden;
  const norm::Range* mod_at = decode ? nullptr : ranges;
  const int range_count = decode ? 0 : int(layout.mod_ranges.size());

  auto carried = c.alloc<__nv_bfloat16>(rows, hidden);
  const __nv_bfloat16* res_y = nullptr;
  const float* res_gate = nullptr;

  for (int index = 0; index < cfg.blocks; ++index) {
    const Block& b = w.blocks[std::size_t(index)];
    nn::Ctx::Scope block_scope(&c, c.scratch.offset);

    auto normed = c.alloc<__nv_bfloat16>(rows, hidden);
    if (!c.is_measuring())
      norm::ada_norm_slice(h.data, res_y, res_gate, nullptr, cfg.eps, nullptr,
                           mod.part(Part::attn_scale, hidden), mod_stride, mod_at, range_count, 0, rows,
                           hidden, true, normed.data, c.stream);

    auto qkv = c.alloc<__nv_bfloat16>(3 * rows, cfg.q_dim());
    b.to_q.forward(c, normed, qkv.slice(0, rows));
    b.to_k.forward(c, normed, qkv.slice(rows, rows));
    b.to_v.forward(c, normed, qkv.slice(2 * rows, rows));

    auto attended = c.alloc<__nv_bfloat16>(rows, cfg.q_dim());
    if (!c.is_measuring()) {
      if (decode) attend_decode(cfg, layout, b, qkv, attended, rope, cache, index, c.stream);
      else
        attend_prefill(cfg, layout, b, qkv, attended, rope,
                       kv::block(cache, cfg.heads, cfg.head_dim, index), c.stream);
    }

    auto projected = b.to_out(c, attended);

    auto mlp_in = c.alloc<__nv_bfloat16>(rows, hidden);
    if (!c.is_measuring())
      norm::ada_norm_slice(h.data, projected.data, mod.part(Part::attn_gate, hidden), nullptr, cfg.eps,
                           nullptr, mod.part(Part::mlp_scale, hidden), mod_stride, mod_at, range_count, 0,
                           rows, hidden, true, mlp_in.data, c.stream);

    const nn::Mlp mlp{b.gate_up, b.mlp_out, nn::Activation::swiglu};
    mlp.forward(c, mlp_in, carried);

    res_y = carried.data;
    res_gate = mod.part(Part::mlp_gate, hidden);
  }

  auto tail = c.alloc<__nv_bfloat16>(rows, hidden);
  if (!c.is_measuring())
    norm::ada_norm_slice(h.data, res_y, res_gate, nullptr, cfg.eps, nullptr, mod.out.data, hidden,
                         mod_at, range_count, 0, rows, hidden, true, tail.data, c.stream);
  w.proj_out.forward(c, tail, out);
}

}

std::vector<__nv_bfloat16> time_embedding(float timestep) {
  constexpr double k_time_factor = 1000.0;
  constexpr double k_max_period = 10000.0;
  const int half = k_timestep_dim / 2;

  std::vector<__nv_bfloat16> out(std::size_t(2) * std::size_t(k_timestep_dim));
  const double steps[2] = {double(timestep), 0.0};
  for (int r = 0; r < 2; ++r) {
    const double scaled = k_time_factor * steps[r];
    for (int i = 0; i < half; ++i) {
      const double angle = scaled * std::exp(-std::log(k_max_period) * double(i) / double(half));
      out[std::size_t(r) * k_timestep_dim + std::size_t(i)] = __float2bfloat16_rn(float(std::cos(angle)));
      out[std::size_t(r) * k_timestep_dim + std::size_t(half + i)] =
          __float2bfloat16_rn(float(std::sin(angle)));
    }
  }
  return out;
}

void pack(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
          nn::Tensor<const __nv_bfloat16> text, nn::Tensor<const __nv_bfloat16> latents,
          const std::int32_t* source, bool decode, nn::Tensor<__nv_bfloat16> joint) {
  if (decode) {
    w.img_in.forward(c, latents, joint);
    return;
  }
  const int hidden = cfg.hidden;
  auto normed = c.alloc<__nv_bfloat16>(text.rows, cfg.context_dim);
  auto wide = c.alloc<__nv_bfloat16>(text.rows, hidden);
  auto projected = c.alloc<__nv_bfloat16>(text.rows, hidden);
  auto embedded = c.alloc<__nv_bfloat16>(latents.rows, hidden);

  if (!c.is_measuring())
    norm::rms_norm(text.data, w.txt_norm, text.rows, cfg.context_dim, cfg.eps, normed.data, c.stream);
  w.txt_in.forward(c, normed, wide);
  if (!c.is_measuring()) norm::gelu_tanh(wide.data, wide.numel(), c.stream);
  w.txt_out.forward(c, wide, projected);
  w.img_in.forward(c, latents, embedded);

  if (!c.is_measuring())
    joint::gather(projected.data, embedded.data, source, layout.rows, hidden, joint.data, c.stream);
}

std::size_t pack_scratch_bytes(const Config& cfg, const Weights& w, int text_rows, int latent_rows) {
  nn::Ctx c = nn::Ctx::measure();
  Layout layout{};
  layout.rows = 0;  // `gather` is the only consumer and it does not run while measuring
  pack(c, cfg, w, layout, {nullptr, text_rows, cfg.context_dim}, {nullptr, latent_rows, cfg.patch_elems()},
       nullptr, false, {nullptr, 0, cfg.hidden});
  return c.total_bytes();
}

std::size_t scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout, bool decode) {
  nn::Ctx c = nn::Ctx::measure();
  Cache cache{};
  cache.rows = layout.rows;
  cache.prefix_rows = layout.prefix_rows;
  const int rows = decode ? layout.target_rows() : layout.rows;
  auto h = c.alloc<__nv_bfloat16>(rows, cfg.hidden);
  auto out = c.alloc<__nv_bfloat16>(rows, cfg.patch_elems());
  const Mod mod = make_mod(c, cfg, w, nullptr);
  run_blocks(c, cfg, w, layout, mod, h, nullptr, nullptr, cache, decode, out);
  return c.total_bytes();
}

void forward(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
             const __nv_bfloat16* time_emb, nn::Tensor<const __nv_bfloat16> joint, const float2* rope,
             const norm::Range* mod_ranges, Cache& cache, bool decode, nn::Tensor<__nv_bfloat16> out) {
  const int rows = decode ? layout.target_rows() : layout.rows;
  if (joint.rows != rows || joint.cols != cfg.hidden)
    throw std::runtime_error("qwenimage::forward: joint is " + std::to_string(joint.rows) + "x" +
                             std::to_string(joint.cols) + ", wanted " + std::to_string(rows) + "x" +
                             std::to_string(cfg.hidden));
  if (int(w.blocks.size()) != cfg.blocks)
    throw std::runtime_error("qwenimage::forward: the weights hold " + std::to_string(w.blocks.size()) +
                             " blocks but the config says " + std::to_string(cfg.blocks));

  const Mod mod = make_mod(c, cfg, w, time_emb);

  auto h = c.alloc<__nv_bfloat16>(rows, cfg.hidden);
  if (!c.is_measuring())
    CUDA_CHECK(cudaMemcpyAsync(h.data, joint.data, h.bytes(), cudaMemcpyDeviceToDevice, c.stream));

  run_blocks(c, cfg, w, layout, mod, h, rope, mod_ranges, cache, decode, out);
}

}

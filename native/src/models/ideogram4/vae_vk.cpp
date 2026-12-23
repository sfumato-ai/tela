#include "models/ideogram4/vae_vk.h"

#include "nn/vk.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::ideogram4_vae_vk {
namespace {

std::string resolve_key(const Safetensors& st, bool diffusers, const std::string& native_key) {
  if (!diffusers || st.has(native_key)) return native_key;
  if (native_key.starts_with("decoder.post_quant_conv.")) return native_key.substr(8);
  if (native_key == "decoder.norm_out.weight") return "decoder.conv_norm_out.weight";
  if (native_key == "decoder.norm_out.bias") return "decoder.conv_norm_out.bias";
  if (native_key.starts_with("decoder.mid.block_1.")) return "decoder.mid_block.resnets.0." + native_key.substr(20);
  if (native_key.starts_with("decoder.mid.block_2.")) return "decoder.mid_block.resnets.1." + native_key.substr(20);
  if (native_key.starts_with("decoder.mid.attn_1.norm."))
    return "decoder.mid_block.attentions.0.group_norm." + native_key.substr(24);
  if (native_key.starts_with("decoder.mid.attn_1.q."))
    return "decoder.mid_block.attentions.0.to_q." + native_key.substr(21);
  if (native_key.starts_with("decoder.mid.attn_1.k."))
    return "decoder.mid_block.attentions.0.to_k." + native_key.substr(21);
  if (native_key.starts_with("decoder.mid.attn_1.v."))
    return "decoder.mid_block.attentions.0.to_v." + native_key.substr(21);
  if (native_key.starts_with("decoder.mid.attn_1.proj_out."))
    return "decoder.mid_block.attentions.0.to_out.0." + native_key.substr(28);
  if (native_key.starts_with("decoder.up.")) {
    const std::string rest = native_key.substr(11);
    const std::size_t dot = rest.find('.');
    const int lvl = std::stoi(rest.substr(0, dot));
    const std::string after = rest.substr(dot + 1);
    const int dlvl = 3 - lvl;
    if (after.starts_with("block.")) {
      const std::size_t d2 = after.find('.', 6);
      const std::string idx = after.substr(6, d2 - 6);
      return "decoder.up_blocks." + std::to_string(dlvl) + ".resnets." + idx + "." + after.substr(d2 + 1);
    }
    if (after.starts_with("upsample.conv.")) {
      return "decoder.up_blocks." + std::to_string(dlvl) + ".upsamplers.0.conv." + after.substr(14);
    }
  }
  return native_key;
}

ConvW load_conv(vk::Context& ctx, const Safetensors& st, bool diff, const std::string& pfx) {
  const std::string wk = resolve_key(st, diff, pfx + ".weight");
  const std::string bk = resolve_key(st, diff, pfx + ".bias");
  const auto& tv = st.at(wk);
  ConvW c;
  c.out_c = static_cast<int>(tv.shape[0]);
  c.in_c = static_cast<int>(tv.shape[1]);
  c.k = tv.shape.size() >= 3 ? static_cast<int>(tv.shape[2]) : 1;
  c.w = vk_nn::upload_bf16(ctx, st, wk);
  c.b = vk_nn::maybe_upload_bf16(ctx, st, bk);
  return c;
}

NormW load_norm(vk::Context& ctx, const Safetensors& st, bool diff, const std::string& pfx) {
  const std::string wk = resolve_key(st, diff, pfx + ".weight");
  const std::string bk = resolve_key(st, diff, pfx + ".bias");
  NormW n;
  n.channels = static_cast<int>(st.at(wk).shape[0]);
  n.w = vk_nn::upload_bf16(ctx, st, wk);
  n.b = vk_nn::upload_bf16(ctx, st, bk);
  return n;
}

ResnetW load_res(vk::Context& ctx, const Safetensors& st, bool diff, const std::string& pfx) {
  ResnetW r;
  r.norm1 = load_norm(ctx, st, diff, pfx + ".norm1");
  r.conv1 = load_conv(ctx, st, diff, pfx + ".conv1");
  r.norm2 = load_norm(ctx, st, diff, pfx + ".norm2");
  r.conv2 = load_conv(ctx, st, diff, pfx + ".conv2");
  const std::string nk = pfx + ".nin_shortcut.weight";
  const std::string dk = resolve_key(st, diff, nk);
  if (st.has(dk)) {
    r.has_shortcut = true;
    r.shortcut = load_conv(ctx, st, diff, pfx + ".nin_shortcut");
  }
  return r;
}

void rec_conv(vk::Batch& b, vk_ops::Kernels& ops, const vk::BufferBinding& in, const ConvW& cw,
              const vk::BufferBinding& out, int h, int w) {
  const auto bb = vk_ops::whole(cw.b);
  ops.record_conv2d(b, vk_ops::slice(in, 0u, std::size_t(cw.in_c) * h * w * sizeof(float)), vk_ops::whole(cw.w),
                    cw.b.valid() ? &bb : nullptr,
                    vk_ops::slice(out, 0u, std::size_t(cw.out_c) * h * w * sizeof(float)),
                    {1, cw.in_c, h, w, cw.out_c, cw.k, cw.k, 1, cw.k / 2, false});
}

void rec_norm(vk::Batch& b, vk_ops::Kernels& ops, const vk::BufferBinding& in, const NormW& nw,
              const vk::BufferBinding& out, int h, int w, float eps, bool silu) {
  const std::size_t bytes = std::size_t(nw.channels) * h * w * sizeof(float);
  const auto wb = vk_ops::whole(nw.w), bb = vk_ops::whole(nw.b);
  ops.record_groupnorm(b, vk_ops::slice(in, 0u, bytes), &wb, &bb, vk_ops::slice(out, 0u, bytes),
                       {1, nw.channels, h, w, vk_nn::pick_groups(nw.channels), eps, silu});
}

void rec_res(vk::Batch& b, vk_ops::Kernels& ops, vk::BufferBinding& cur, vk::BufferBinding& tmp0,
             vk::BufferBinding& tmp1, const ResnetW& r, int h, int w, float eps) {
  rec_norm(b, ops, cur, r.norm1, tmp0, h, w, eps, true);
  b.barrier();
  rec_conv(b, ops, tmp0, r.conv1, tmp1, h, w);
  b.barrier();
  rec_norm(b, ops, tmp1, r.norm2, tmp0, h, w, eps, true);
  b.barrier();
  rec_conv(b, ops, tmp0, r.conv2, tmp1, h, w);
  b.barrier();

  const std::size_t out_elems = std::size_t(r.conv2.out_c) * h * w;
  const std::size_t out_bytes = out_elems * sizeof(float);
  if (r.has_shortcut) {
    rec_conv(b, ops, cur, r.shortcut, tmp0, h, w);
    b.barrier();
    const auto sb = vk_ops::slice(tmp0, 0u, out_bytes);
    const auto tb = vk_ops::slice(tmp1, 0u, out_bytes);
    ops.record_sampler_step(b, vk_ops::slice(cur, 0u, out_bytes), &sb, &tb, out_elems, 0.0f, 1.0f, 1.0f);
    b.barrier();
  } else {
    const auto sb = vk_ops::slice(cur, 0u, out_bytes);
    const auto tb = vk_ops::slice(tmp1, 0u, out_bytes);
    ops.record_sampler_step(b, vk_ops::slice(tmp0, 0u, out_bytes), &sb, &tb, out_elems, 0.0f, 1.0f, 1.0f);
    b.barrier();
    std::swap(cur, tmp0);
  }
}

void rec_mid_attn(vk::Batch& b, vk_ops::Kernels& ops, vk::BufferBinding& cur, vk::BufferBinding& tmp0,
                  vk::BufferBinding& tmp1, const vk::BufferBinding& mid_q, const vk::BufferBinding& mid_v,
                  const MidAttnW& a, int h, int w, float eps) {
  if (!a.valid()) return;
  const int c = a.norm.channels;
  const int hw = h * w;
  const std::size_t elems = std::size_t(c) * hw;
  const std::size_t bytes = elems * sizeof(float);

  rec_norm(b, ops, cur, a.norm, tmp0, h, w, eps, false);
  b.barrier();
  rec_conv(b, ops, tmp0, a.q, mid_q, h, w);
  rec_conv(b, ops, tmp0, a.k, tmp1, h, w);
  rec_conv(b, ops, tmp0, a.v, mid_v, h, w);
  b.barrier();
  ops.record_mid_attn_f32(b, vk_ops::slice(mid_q, 0u, bytes), vk_ops::slice(tmp1, 0u, bytes),
                          vk_ops::slice(mid_v, 0u, bytes), vk_ops::slice(tmp0, 0u, bytes), c, hw);
  b.barrier();
  rec_conv(b, ops, tmp0, a.proj_out, tmp1, h, w);
  b.barrier();
  const auto xb = vk_ops::slice(cur, 0u, bytes);
  const auto pb = vk_ops::slice(tmp1, 0u, bytes);
  ops.record_sampler_step(b, vk_ops::slice(tmp0, 0u, bytes), &xb, &pb, elems, 0.0f, 1.0f, 1.0f);
  b.barrier();
  std::swap(cur, tmp0);
}

}

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("decoder.up.0.block.0.conv1.weight") || st.has("decoder.up_blocks.0.resnets.0.conv1.weight");
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not a Flux.2/Ideogram4 VAE checkpoint");
  Config c;
  c.diffusers_keys = !st.has("decoder.up.0.block.0.conv1.weight");
  const auto& cin = st.at("decoder.conv_in.weight");
  c.z_channels = static_cast<int>(cin.shape[1]);
  const std::string out_k = c.diffusers_keys ? "decoder.up_blocks.3.resnets.0.conv2.weight" : "decoder.up.0.block.0.conv2.weight";
  c.ch = static_cast<int>(st.at(out_k).shape[0]);
  c.groups = vk_nn::pick_groups(c.ch);
  return c;
}

Decoder Decoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

Decoder Decoder::load(vk::Context& ctx, const Safetensors& st) {
  Decoder d;
  d.cfg_ = Config::probe(st);
  const bool diff = d.cfg_.diffusers_keys;
  auto up = ctx.batch_uploads();
  const std::string pq = resolve_key(st, diff, "decoder.post_quant_conv.weight");
  if (st.has(pq)) d.post_quant_conv_ = load_conv(ctx, st, diff, "decoder.post_quant_conv");
  d.conv_in_ = load_conv(ctx, st, diff, "decoder.conv_in");
  d.mid1_ = load_res(ctx, st, diff, "decoder.mid.block_1");
  const std::string aq = resolve_key(st, diff, "decoder.mid.attn_1.q.weight");
  if (st.has(aq)) {
    d.mid_attn_.norm = load_norm(ctx, st, diff, "decoder.mid.attn_1.norm");
    d.mid_attn_.q = load_conv(ctx, st, diff, "decoder.mid.attn_1.q");
    d.mid_attn_.k = load_conv(ctx, st, diff, "decoder.mid.attn_1.k");
    d.mid_attn_.v = load_conv(ctx, st, diff, "decoder.mid.attn_1.v");
    d.mid_attn_.proj_out = load_conv(ctx, st, diff, "decoder.mid.attn_1.proj_out");
  }
  d.mid2_ = load_res(ctx, st, diff, "decoder.mid.block_2");
  for (int lvl = 3; lvl >= 0; --lvl) {
    const std::string p = "decoder.up." + std::to_string(lvl);
    auto& stg = d.up_[static_cast<std::size_t>(lvl)];
    for (int bi = 0; bi < 3; ++bi) {
      stg.blocks[static_cast<std::size_t>(bi)] = load_res(ctx, st, diff, p + ".block." + std::to_string(bi));
    }
    stg.has_upsample = (lvl != 0);
    if (stg.has_upsample) stg.upsample = load_conv(ctx, st, diff, p + ".upsample.conv");
  }
  d.norm_out_ = load_norm(ctx, st, diff, "decoder.norm_out");
  d.conv_out_ = load_conv(ctx, st, diff, "decoder.conv_out");
  return d;
}

std::vector<std::uint8_t> Decoder::decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops,
                                                const std::vector<float>& lat_chw, int lat_h, int lat_w) const {
  if (lat_h <= 0 || lat_w <= 0 || lat_chw.size() != std::size_t(cfg_.z_channels) * lat_h * lat_w) {
    throw std::invalid_argument("ideogram4_vae_vk: latent shape mismatch");
  }

  std::size_t max_slot_bytes = std::size_t(cfg_.z_channels) * lat_h * lat_w * sizeof(float);
  auto bump = [&](int c, int hh, int ww) {
    max_slot_bytes = std::max(max_slot_bytes, std::size_t(c) * hh * ww * sizeof(float));
  };
  if (post_quant_conv_.w.valid()) bump(post_quant_conv_.out_c, lat_h, lat_w);
  bump(conv_in_.out_c, lat_h, lat_w);
  bump(mid1_.conv1.out_c, lat_h, lat_w);
  bump(mid1_.conv2.out_c, lat_h, lat_w);
  bump(mid2_.conv1.out_c, lat_h, lat_w);
  bump(mid2_.conv2.out_c, lat_h, lat_w);
  int sim_h = lat_h, sim_w = lat_w;
  for (int lvl = 3; lvl >= 0; --lvl) {
    const auto& stg = up_[static_cast<std::size_t>(lvl)];
    for (int bi = 0; bi < 3; ++bi) {
      const auto& r = stg.blocks[static_cast<std::size_t>(bi)];
      bump(r.norm1.channels, sim_h, sim_w);
      bump(r.conv1.out_c, sim_h, sim_w);
      bump(r.conv2.out_c, sim_h, sim_w);
    }
    if (stg.has_upsample) {
      sim_h *= 2;
      sim_w *= 2;
      bump(stg.upsample.in_c, sim_h, sim_w);
      bump(stg.upsample.out_c, sim_h, sim_w);
    }
  }
  bump(norm_out_.channels, sim_h, sim_w);
  bump(conv_out_.out_c, sim_h, sim_w);

  const std::size_t mid_bytes =
      mid_attn_.valid() ? std::size_t(mid_attn_.norm.channels) * lat_h * lat_w * sizeof(float) : 0u;
  const std::size_t align = std::max<std::size_t>(ctx.info().min_storage_buffer_align, 256u);
  auto align_up = [&](std::size_t n) { return (n + align - 1u) & ~(align - 1u); };
  const std::size_t arena_bytes =
      align_up(max_slot_bytes) * 3u + align_up(mid_bytes) * 2u + align * 8u;

  const vk::Buffer d_in = vk_nn::upload_f32_vec(ctx, lat_chw);
  vk::Arena arena(ctx, arena_bytes, vk::MemoryUsage::device_local);
  vk::BufferBinding cur = arena.alloc(max_slot_bytes);
  vk::BufferBinding tmp0 = arena.alloc(max_slot_bytes);
  vk::BufferBinding tmp1 = arena.alloc(max_slot_bytes);
  const vk::BufferBinding mid_q = mid_bytes > 0u ? arena.alloc(mid_bytes) : vk::BufferBinding{};
  const vk::BufferBinding mid_v = mid_bytes > 0u ? arena.alloc(mid_bytes) : vk::BufferBinding{};

  const std::size_t pixels = std::size_t(sim_h) * sim_w;
  vk::Buffer d_rgba(ctx, pixels * sizeof(std::uint32_t), vk::MemoryUsage::device_local);

  int h = lat_h, w = lat_w;
  {
    vk::Batch b(ctx);
    if (post_quant_conv_.w.valid()) {
      rec_conv(b, ops, vk_ops::whole(d_in), post_quant_conv_, tmp0, h, w);
      b.barrier();
      rec_conv(b, ops, tmp0, conv_in_, cur, h, w);
      b.barrier();
    } else {
      rec_conv(b, ops, vk_ops::whole(d_in), conv_in_, cur, h, w);
      b.barrier();
    }
    rec_res(b, ops, cur, tmp0, tmp1, mid1_, h, w, cfg_.eps);
    if (mid_attn_.valid()) rec_mid_attn(b, ops, cur, tmp0, tmp1, mid_q, mid_v, mid_attn_, h, w, cfg_.eps);
    rec_res(b, ops, cur, tmp0, tmp1, mid2_, h, w, cfg_.eps);
    for (int lvl = 3; lvl >= 0; --lvl) {
      const auto& stg = up_[static_cast<std::size_t>(lvl)];
      for (int bi = 0; bi < 3; ++bi) {
        rec_res(b, ops, cur, tmp0, tmp1, stg.blocks[static_cast<std::size_t>(bi)], h, w, cfg_.eps);
      }
      if (stg.has_upsample) {
        const std::size_t in_bytes = std::size_t(stg.upsample.in_c) * h * w * sizeof(float);
        const std::size_t up_bytes = in_bytes * 4u;
        ops.record_upsample2x(b, vk_ops::slice(cur, 0u, in_bytes), vk_ops::slice(tmp0, 0u, up_bytes), 1,
                              stg.upsample.in_c, h, w);
        b.barrier();
        h *= 2;
        w *= 2;
        rec_conv(b, ops, tmp0, stg.upsample, tmp1, h, w);
        b.barrier();
        std::swap(cur, tmp1);
      }
    }
    rec_norm(b, ops, cur, norm_out_, tmp0, h, w, cfg_.eps, true);
    b.barrier();
    rec_conv(b, ops, tmp0, conv_out_, tmp1, h, w);
    b.barrier();
    ops.record_latent_to_rgba(b, vk_ops::slice(tmp1, 0u, std::size_t(conv_out_.out_c) * h * w * sizeof(float)),
                              vk_ops::whole(d_rgba), 1, h, w, 0);
    b.submit();
  }

  std::vector<std::uint32_t> rgba(pixels);
  d_rgba.download(ctx, rgba.data(), rgba.size() * sizeof(std::uint32_t));
  std::vector<std::uint8_t> rgb(pixels * 3u);
  for (std::size_t i = 0; i < pixels; ++i) {
    rgb[i * 3u + 0u] = static_cast<std::uint8_t>(rgba[i] & 0xFFu);
    rgb[i * 3u + 1u] = static_cast<std::uint8_t>((rgba[i] >> 8u) & 0xFFu);
    rgb[i * 3u + 2u] = static_cast<std::uint8_t>((rgba[i] >> 16u) & 0xFFu);
  }
  return rgb;
}

}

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

vk::Buffer run_conv(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& in, const ConvW& cw, int h, int w) {
  vk::Buffer out(ctx, std::size_t(cw.out_c) * h * w * sizeof(float), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto bb = vk_ops::whole(cw.b);
  ops.record_conv2d(b, vk_ops::whole(in), vk_ops::whole(cw.w), cw.b.valid() ? &bb : nullptr, vk_ops::whole(out),
                    {1, cw.in_c, h, w, cw.out_c, cw.k, cw.k, 1, cw.k / 2, false});
  b.submit();
  return out;
}

vk::Buffer run_norm(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& in, const NormW& nw, int h, int w,
                    float eps, bool silu) {
  vk::Buffer out(ctx, in.size_bytes(), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto wb = vk_ops::whole(nw.w), bb = vk_ops::whole(nw.b);
  ops.record_groupnorm(b, vk_ops::whole(in), &wb, &bb, vk_ops::whole(out),
                       {1, nw.channels, h, w, vk_nn::pick_groups(nw.channels), eps, silu});
  b.submit();
  return out;
}

vk::Buffer run_res(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& x, const ResnetW& r, int h, int w,
                   float eps) {
  vk::Buffer t = run_norm(ctx, ops, x, r.norm1, h, w, eps, true);
  t = run_conv(ctx, ops, t, r.conv1, h, w);
  t = run_norm(ctx, ops, t, r.norm2, h, w, eps, true);
  t = run_conv(ctx, ops, t, r.conv2, h, w);
  vk::Buffer skip_buf;
  const vk::Buffer* skip = &x;
  if (r.has_shortcut) {
    skip_buf = run_conv(ctx, ops, x, r.shortcut, h, w);
    skip = &skip_buf;
  }
  vk::Buffer out(ctx, t.size_bytes(), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto sb = vk_ops::whole(*skip);
  const auto tb = vk_ops::whole(t);
  ops.record_sampler_step(b, vk_ops::whole(out), &sb, &tb, t.size_bytes() / sizeof(float), 0.0f, 1.0f, 1.0f);
  b.submit();
  return out;
}

vk::Buffer run_mid_attn(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& x, const MidAttnW& a, int h, int w,
                        float eps) {
  if (!a.valid()) return vk::Buffer{};
  const int c = a.norm.channels;
  const int hw = h * w;
  vk::Buffer xn = run_norm(ctx, ops, x, a.norm, h, w, eps, false);
  vk::Buffer qb = run_conv(ctx, ops, xn, a.q, h, w);
  vk::Buffer kb = run_conv(ctx, ops, xn, a.k, h, w);
  vk::Buffer vb = run_conv(ctx, ops, xn, a.v, h, w);
  std::vector<float> qh(std::size_t(c) * hw), kh(qh.size()), vh(qh.size());
  qb.download(ctx, qh.data(), qh.size() * sizeof(float));
  kb.download(ctx, kh.data(), kh.size() * sizeof(float));
  vb.download(ctx, vh.data(), vh.size() * sizeof(float));
  const double scale = 1.0 / std::sqrt(double(c));
  std::vector<float> ah(qh.size(), 0.0f);
  std::vector<double> scores(static_cast<std::size_t>(hw));
  for (int i = 0; i < hw; ++i) {
    double mx = -1e30;
    for (int j = 0; j < hw; ++j) {
      double dot = 0.0;
      for (int ch = 0; ch < c; ++ch) dot += double(qh[std::size_t(ch) * hw + i]) * double(kh[std::size_t(ch) * hw + j]);
      scores[std::size_t(j)] = dot * scale;
      mx = std::max(mx, scores[std::size_t(j)]);
    }
    double denom = 0.0;
    for (double& s : scores) {
      s = std::exp(s - mx);
      denom += s;
    }
    const double inv = 1.0 / std::max(denom, 1e-12);
    for (int ch = 0; ch < c; ++ch) {
      double sum = 0.0;
      const float* vrow = vh.data() + std::size_t(ch) * hw;
      for (int j = 0; j < hw; ++j) sum += (scores[std::size_t(j)] * inv) * double(vrow[j]);
      ah[std::size_t(ch) * hw + i] = float(sum);
    }
  }
  vk::Buffer ab = vk_nn::upload_f32_vec(ctx, ah);
  vk::Buffer proj = run_conv(ctx, ops, ab, a.proj_out, h, w);
  vk::Buffer out(ctx, proj.size_bytes(), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto xb = vk_ops::whole(x), pb = vk_ops::whole(proj);
  ops.record_sampler_step(b, vk_ops::whole(out), &xb, &pb, proj.size_bytes() / sizeof(float), 0.0f, 1.0f, 1.0f);
  b.submit();
  return out;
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
  int h = lat_h, w = lat_w;
  vk::Buffer cur = vk_nn::upload_f32_vec(ctx, lat_chw);
  if (post_quant_conv_.w.valid()) cur = run_conv(ctx, ops, cur, post_quant_conv_, h, w);
  cur = run_conv(ctx, ops, cur, conv_in_, h, w);
  cur = run_res(ctx, ops, cur, mid1_, h, w, cfg_.eps);
  if (mid_attn_.valid()) cur = run_mid_attn(ctx, ops, cur, mid_attn_, h, w, cfg_.eps);
  cur = run_res(ctx, ops, cur, mid2_, h, w, cfg_.eps);
  for (int lvl = 3; lvl >= 0; --lvl) {
    const auto& stg = up_[static_cast<std::size_t>(lvl)];
    for (int bi = 0; bi < 3; ++bi) cur = run_res(ctx, ops, cur, stg.blocks[static_cast<std::size_t>(bi)], h, w, cfg_.eps);
    if (stg.has_upsample) {
      vk::Buffer up_b(ctx, cur.size_bytes() * 4u, vk::MemoryUsage::device_local);
      vk::Batch b(ctx);
      ops.record_upsample2x(b, vk_ops::whole(cur), vk_ops::whole(up_b), 1, stg.upsample.in_c, h, w);
      b.submit();
      h *= 2;
      w *= 2;
      cur = run_conv(ctx, ops, up_b, stg.upsample, h, w);
    }
  }
  cur = run_norm(ctx, ops, cur, norm_out_, h, w, cfg_.eps, true);
  cur = run_conv(ctx, ops, cur, conv_out_, h, w);

  const std::size_t pixels = std::size_t(h) * w;
  vk::Buffer d_rgba(ctx, pixels * sizeof(std::uint32_t), vk::MemoryUsage::device_local);
  {
    vk::Batch b(ctx);
    ops.record_latent_to_rgba(b, vk_ops::whole(cur), vk_ops::whole(d_rgba), 1, h, w);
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

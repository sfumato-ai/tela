#include "models/seedvr2/vae_vk.h"

#include "nn/vk.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::seedvr2_vae_vk {
namespace {

int pick_groups(int c) noexcept {
  for (int g : {32, 16, 8, 4, 2, 1}) {
    if ((c % g) == 0) return g;
  }
  return 1;
}

Conv3W load_conv3(vk::Context& ctx, const Safetensors& st, const std::string& pfx) {
  const std::string wk = pfx + ".weight";
  const std::string bk = pfx + ".bias";
  const auto& tv = st.at(wk);
  Conv3W c;
  c.out_c = static_cast<int>(tv.shape[0]);
  c.in_c = static_cast<int>(tv.shape[1]);
  if (tv.shape.size() == 5) {
    c.kt = static_cast<int>(tv.shape[2]);
    c.kh = static_cast<int>(tv.shape[3]);
    c.kw = static_cast<int>(tv.shape[4]);
  } else {
    c.kt = 1;
    c.kh = static_cast<int>(tv.shape[2]);
    c.kw = static_cast<int>(tv.shape[3]);
  }
  c.w = vk_nn::upload_bf16(ctx, st, wk);
  c.b = vk_nn::maybe_upload_bf16(ctx, st, bk);
  return c;
}

NormW load_norm(vk::Context& ctx, const Safetensors& st, const std::string& pfx) {
  const std::string wk = pfx + ".weight";
  NormW n;
  n.channels = static_cast<int>(st.at(wk).shape[0]);
  n.w = vk_nn::upload_bf16(ctx, st, wk);
  n.b = vk_nn::upload_bf16(ctx, st, pfx + ".bias");
  return n;
}

Res3W load_res3(vk::Context& ctx, const Safetensors& st, const std::string& pfx) {
  Res3W r;
  r.norm1 = load_norm(ctx, st, pfx + ".norm1");
  r.conv1 = load_conv3(ctx, st, pfx + ".conv1");
  r.norm2 = load_norm(ctx, st, pfx + ".norm2");
  r.conv2 = load_conv3(ctx, st, pfx + ".conv2");
  if (st.has(pfx + ".conv_shortcut.weight")) {
    r.has_shortcut = true;
    r.shortcut = load_conv3(ctx, st, pfx + ".conv_shortcut");
  }
  return r;
}

vk::Buffer run_conv3(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& in, const Conv3W& cw, int t, int h,
                     int w) {
  vk::Buffer out(ctx, std::size_t(cw.out_c) * t * h * w * sizeof(float), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto bb = vk_ops::whole(cw.b);
  ops.record_conv3d(b, vk_ops::whole(in), vk_ops::whole(cw.w), cw.b.valid() ? &bb : nullptr, vk_ops::whole(out),
                    {cw.in_c, t, h, w, cw.out_c, cw.kt, cw.kh, cw.kw, cw.kh / 2, true, false});
  b.submit();
  return out;
}

vk::Buffer run_norm_cthw(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& in, const NormW& nw, int t, int h,
                         int w, float eps, bool silu) {
  vk::Buffer out(ctx, in.size_bytes(), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto wb = vk_ops::whole(nw.w), bb = vk_ops::whole(nw.b);
  ops.record_groupnorm(b, vk_ops::whole(in), &wb, &bb, vk_ops::whole(out),
                       {1, nw.channels, t * h, w, pick_groups(nw.channels), eps, silu});
  b.submit();
  return out;
}

vk::Buffer run_res3(vk::Context& ctx, vk_ops::Kernels& ops, const vk::Buffer& x, const Res3W& r, int t, int h, int w,
                    float eps) {
  vk::Buffer u = run_norm_cthw(ctx, ops, x, r.norm1, t, h, w, eps, true);
  u = run_conv3(ctx, ops, u, r.conv1, t, h, w);
  u = run_norm_cthw(ctx, ops, u, r.norm2, t, h, w, eps, true);
  u = run_conv3(ctx, ops, u, r.conv2, t, h, w);
  vk::Buffer skip_b;
  const vk::Buffer* skip = &x;
  if (r.has_shortcut) {
    skip_b = run_conv3(ctx, ops, x, r.shortcut, t, h, w);
    skip = &skip_b;
  }
  vk::Buffer out(ctx, u.size_bytes(), vk::MemoryUsage::device_local);
  vk::Batch b(ctx);
  const auto sb = vk_ops::whole(*skip), ub = vk_ops::whole(u);
  ops.record_sampler_step(b, vk_ops::whole(out), &sb, &ub, u.size_bytes() / sizeof(float), 0.0f, 1.0f, 1.0f);
  b.submit();
  return out;
}

}

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("decoder.conv_in.weight") && st.has("decoder.up_blocks.0.resnets.0.conv1.weight") &&
         st.at("decoder.conv_in.weight").shape.size() == 5;
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not a SeedVR2 3D VAE checkpoint");
  Config c;
  c.z_channels = static_cast<int>(st.at("decoder.conv_in.weight").shape[1]);
  while (st.has("decoder.up_blocks." + std::to_string(c.up_blocks) + ".resnets.0.conv1.weight")) ++c.up_blocks;
  c.groups = pick_groups(static_cast<int>(st.at("decoder.conv_norm_out.weight").shape[0]));
  return c;
}

Decoder Decoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

Decoder Decoder::load(vk::Context& ctx, const Safetensors& st) {
  Decoder d;
  d.cfg_ = Config::probe(st);
  d.conv_in_ = load_conv3(ctx, st, "decoder.conv_in");
  for (int i = 0; i < d.cfg_.up_blocks; ++i) {
    const std::string p = "decoder.up_blocks." + std::to_string(i) + ".resnets.";
    for (int r = 0; st.has(p + std::to_string(r) + ".conv1.weight"); ++r) {
      d.up_res_.push_back(load_res3(ctx, st, p + std::to_string(r)));
    }
  }
  d.norm_out_ = load_norm(ctx, st, "decoder.conv_norm_out");
  d.conv_out_ = load_conv3(ctx, st, "decoder.conv_out");
  return d;
}

std::vector<std::uint8_t> Decoder::decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops,
                                                const std::vector<float>& lat_cthw, int lat_t, int lat_h,
                                                int lat_w) const {
  if (lat_t <= 0 || lat_h <= 0 || lat_w <= 0 || lat_cthw.size() != std::size_t(cfg_.z_channels) * lat_t * lat_h * lat_w) {
    throw std::invalid_argument("seedvr2_vae_vk: latent shape mismatch");
  }
  std::vector<float> scaled(lat_cthw.size());
  for (std::size_t i = 0; i < lat_cthw.size(); ++i) scaled[i] = lat_cthw[i] * cfg_.inv_scale;
  vk::Buffer cur = vk_nn::upload_f32_vec(ctx, scaled);
  cur = run_conv3(ctx, ops, cur, conv_in_, lat_t, lat_h, lat_w);
  for (const auto& r : up_res_) cur = run_res3(ctx, ops, cur, r, lat_t, lat_h, lat_w, cfg_.eps);
  cur = run_norm_cthw(ctx, ops, cur, norm_out_, lat_t, lat_h, lat_w, cfg_.eps, true);
  cur = run_conv3(ctx, ops, cur, conv_out_, lat_t, lat_h, lat_w);

  std::vector<float> rgb_cthw(std::size_t(3) * lat_t * lat_h * lat_w);
  cur.download(ctx, rgb_cthw.data(), rgb_cthw.size() * sizeof(float));
  const std::size_t hw = std::size_t(lat_h) * lat_w;
  std::vector<std::uint8_t> rgb(std::size_t(lat_t) * hw * 3u);
  for (int t = 0; t < lat_t; ++t) {
    for (std::size_t p = 0; p < hw; ++p) {
      for (int ch = 0; ch < 3; ++ch) {
        const float v = rgb_cthw[(std::size_t(ch) * lat_t + t) * hw + p];
        const int u8 = static_cast<int>(std::round(std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
        rgb[(std::size_t(t) * hw + p) * 3u + ch] = static_cast<std::uint8_t>(u8);
      }
    }
  }
  return rgb;
}

}

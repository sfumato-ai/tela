#include "models/seedvr2/vae_vk.h"

#include "nn/vk.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::seedvr2_vae_vk {
namespace {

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

void rec_conv3(vk::Batch& b, vk_ops::Kernels& ops, const vk::BufferBinding& in, const Conv3W& cw,
               const vk::BufferBinding& out, int t, int h, int w) {
  const auto bb = vk_ops::whole(cw.b);
  ops.record_conv3d(b, vk_ops::slice(in, 0u, std::size_t(cw.in_c) * t * h * w * sizeof(float)), vk_ops::whole(cw.w),
                    cw.b.valid() ? &bb : nullptr,
                    vk_ops::slice(out, 0u, std::size_t(cw.out_c) * t * h * w * sizeof(float)),
                    {cw.in_c, t, h, w, cw.out_c, cw.kt, cw.kh, cw.kw, cw.kh / 2, true, false});
}

void rec_norm_cthw(vk::Batch& b, vk_ops::Kernels& ops, const vk::BufferBinding& in, const NormW& nw,
                   const vk::BufferBinding& out, int t, int h, int w, float eps, bool silu) {
  const std::size_t bytes = std::size_t(nw.channels) * t * h * w * sizeof(float);
  const auto wb = vk_ops::whole(nw.w), bb = vk_ops::whole(nw.b);
  ops.record_groupnorm(b, vk_ops::slice(in, 0u, bytes), &wb, &bb, vk_ops::slice(out, 0u, bytes),
                       {1, nw.channels, t * h, w, vk_nn::pick_groups(nw.channels), eps, silu});
}

void rec_res3(vk::Batch& b, vk_ops::Kernels& ops, vk::BufferBinding& cur, vk::BufferBinding& tmp0,
              vk::BufferBinding& tmp1, const Res3W& r, int t, int h, int w, float eps) {
  rec_norm_cthw(b, ops, cur, r.norm1, tmp0, t, h, w, eps, true);
  b.barrier();
  rec_conv3(b, ops, tmp0, r.conv1, tmp1, t, h, w);
  b.barrier();
  rec_norm_cthw(b, ops, tmp1, r.norm2, tmp0, t, h, w, eps, true);
  b.barrier();
  rec_conv3(b, ops, tmp0, r.conv2, tmp1, t, h, w);
  b.barrier();

  const std::size_t out_elems = std::size_t(r.conv2.out_c) * t * h * w;
  const std::size_t out_bytes = out_elems * sizeof(float);
  if (r.has_shortcut) {
    rec_conv3(b, ops, cur, r.shortcut, tmp0, t, h, w);
    b.barrier();
    const auto sb = vk_ops::slice(tmp0, 0u, out_bytes);
    const auto ub = vk_ops::slice(tmp1, 0u, out_bytes);
    ops.record_sampler_step(b, vk_ops::slice(cur, 0u, out_bytes), &sb, &ub, out_elems, 0.0f, 1.0f, 1.0f);
    b.barrier();
  } else {
    const auto sb = vk_ops::slice(cur, 0u, out_bytes);
    const auto ub = vk_ops::slice(tmp1, 0u, out_bytes);
    ops.record_sampler_step(b, vk_ops::slice(tmp0, 0u, out_bytes), &sb, &ub, out_elems, 0.0f, 1.0f, 1.0f);
    b.barrier();
    std::swap(cur, tmp0);
  }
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
  c.groups = vk_nn::pick_groups(static_cast<int>(st.at("decoder.conv_norm_out.weight").shape[0]));
  return c;
}

Decoder Decoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

Decoder Decoder::load(vk::Context& ctx, const Safetensors& st) {
  Decoder d;
  d.cfg_ = Config::probe(st);
  auto up = ctx.batch_uploads();
  d.conv_in_ = load_conv3(ctx, st, "decoder.conv_in");
  for (int r = 0; st.has("decoder.mid_block.resnets." + std::to_string(r) + ".conv1.weight"); ++r) {
    d.mid_res_.push_back(load_res3(ctx, st, "decoder.mid_block.resnets." + std::to_string(r)));
  }
  for (int i = 0; i < d.cfg_.up_blocks; ++i) {
    UpStageW stg;
    const std::string base = "decoder.up_blocks." + std::to_string(i);
    const std::string rp = base + ".resnets.";
    for (int r = 0; st.has(rp + std::to_string(r) + ".conv1.weight"); ++r) {
      stg.resnets.push_back(load_res3(ctx, st, rp + std::to_string(r)));
    }
    const std::string up_k1 = base + ".upsamplers.0.upsample_conv";
    const std::string up_k2 = base + ".upsamplers.0.conv";
    if (st.has(up_k1 + ".weight")) {
      stg.has_upsample = true;
      stg.upsample_conv = load_conv3(ctx, st, up_k1);
      stg.temporal_up = (stg.upsample_conv.out_c == stg.upsample_conv.in_c * 8) ? 2 : 1;
    } else if (st.has(up_k2 + ".weight")) {
      stg.has_upsample = true;
      stg.upsample_conv = load_conv3(ctx, st, up_k2);
      stg.temporal_up = (stg.upsample_conv.out_c == stg.upsample_conv.in_c * 8) ? 2 : 1;
    }
    d.up_stages_.push_back(std::move(stg));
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

  std::size_t max_slot_bytes = std::size_t(cfg_.z_channels) * lat_t * lat_h * lat_w * sizeof(float);
  auto bump = [&](int c, int tt, int hh, int ww) {
    max_slot_bytes = std::max(max_slot_bytes, std::size_t(c) * tt * hh * ww * sizeof(float));
  };
  int sim_t = lat_t, sim_h = lat_h, sim_w = lat_w;
  bump(conv_in_.out_c, sim_t, sim_h, sim_w);
  for (const auto& r : mid_res_) {
    bump(r.norm1.channels, sim_t, sim_h, sim_w);
    bump(r.conv1.out_c, sim_t, sim_h, sim_w);
    bump(r.conv2.out_c, sim_t, sim_h, sim_w);
  }
  for (const auto& stg : up_stages_) {
    for (const auto& r : stg.resnets) {
      bump(r.norm1.channels, sim_t, sim_h, sim_w);
      bump(r.conv1.out_c, sim_t, sim_h, sim_w);
      bump(r.conv2.out_c, sim_t, sim_h, sim_w);
    }
    if (stg.has_upsample) {
      const int c_in = stg.upsample_conv.in_c;
      const int c_out = stg.upsample_conv.out_c;
      if (c_out == c_in * 4 || c_out == c_in * 8) {
        bump(c_out, sim_t, sim_h, sim_w);
        const int rt = stg.temporal_up;
        const bool drop_head = (rt == 2 && sim_t > 1);
        sim_t = rt == 2 ? (drop_head ? sim_t * 2 - 1 : sim_t * 2) : sim_t;
        sim_h *= 2;
        sim_w *= 2;
        bump(c_in, sim_t, sim_h, sim_w);
      } else {
        sim_h *= 2;
        sim_w *= 2;
        bump(c_in, sim_t, sim_h, sim_w);
        bump(c_out, sim_t, sim_h, sim_w);
      }
    }
  }
  bump(norm_out_.channels, sim_t, sim_h, sim_w);
  bump(conv_out_.out_c, sim_t, sim_h, sim_w);

  const std::size_t align = std::max<std::size_t>(ctx.info().min_storage_buffer_align, 256u);
  auto align_up = [&](std::size_t n) { return (n + align - 1u) & ~(align - 1u); };
  const std::size_t arena_bytes = align_up(max_slot_bytes) * 3u + align * 8u;

  const vk::Buffer d_in = vk_nn::upload_f32_vec(ctx, scaled);
  vk::Arena arena(ctx, arena_bytes, vk::MemoryUsage::device_local);
  vk::BufferBinding cur = arena.alloc(max_slot_bytes);
  vk::BufferBinding tmp0 = arena.alloc(max_slot_bytes);
  vk::BufferBinding tmp1 = arena.alloc(max_slot_bytes);

  const std::size_t total_pixels = std::size_t(sim_t) * sim_h * sim_w;
  vk::Buffer d_rgba(ctx, total_pixels * sizeof(std::uint32_t), vk::MemoryUsage::device_local);

  int cur_t = lat_t, cur_h = lat_h, cur_w = lat_w;
  {
    vk::Batch b(ctx);
    rec_conv3(b, ops, vk_ops::whole(d_in), conv_in_, cur, cur_t, cur_h, cur_w);
    b.barrier();
    for (const auto& r : mid_res_) rec_res3(b, ops, cur, tmp0, tmp1, r, cur_t, cur_h, cur_w, cfg_.eps);
    for (const auto& stg : up_stages_) {
      for (const auto& r : stg.resnets) rec_res3(b, ops, cur, tmp0, tmp1, r, cur_t, cur_h, cur_w, cfg_.eps);
      if (stg.has_upsample) {
        const int c_in = stg.upsample_conv.in_c;
        const int c_out = stg.upsample_conv.out_c;
        if (c_out == c_in * 4 || c_out == c_in * 8) {
          rec_conv3(b, ops, cur, stg.upsample_conv, tmp0, cur_t, cur_h, cur_w);
          b.barrier();
          const int rt = stg.temporal_up;
          const bool drop_head = (rt == 2 && cur_t > 1);
          const int out_t = rt == 2 ? (drop_head ? cur_t * 2 - 1 : cur_t * 2) : cur_t;
          const int out_h = cur_h * 2;
          const int out_w = cur_w * 2;
          ops.record_pixel_shuffle(b, vk_ops::slice(tmp0, 0u, std::size_t(c_out) * cur_t * cur_h * cur_w * sizeof(float)),
                                   vk_ops::slice(tmp1, 0u, std::size_t(c_in) * out_t * out_h * out_w * sizeof(float)),
                                   {c_out, cur_t, cur_h, cur_w, rt, 2, 2, drop_head ? 1 : 0});
          b.barrier();
          std::swap(cur, tmp1);
          cur_t = out_t;
          cur_h = out_h;
          cur_w = out_w;
        } else {
          const std::size_t in_bytes = std::size_t(c_in) * cur_t * cur_h * cur_w * sizeof(float);
          const std::size_t up_bytes = in_bytes * 4u;
          ops.record_upsample2x(b, vk_ops::slice(cur, 0u, in_bytes), vk_ops::slice(tmp0, 0u, up_bytes), cur_t, c_in,
                                cur_h, cur_w);
          b.barrier();
          cur_h *= 2;
          cur_w *= 2;
          rec_conv3(b, ops, tmp0, stg.upsample_conv, tmp1, cur_t, cur_h, cur_w);
          b.barrier();
          std::swap(cur, tmp1);
        }
      }
    }
    rec_norm_cthw(b, ops, cur, norm_out_, tmp0, cur_t, cur_h, cur_w, cfg_.eps, true);
    b.barrier();
    rec_conv3(b, ops, tmp0, conv_out_, tmp1, cur_t, cur_h, cur_w);
    b.barrier();
    ops.record_latent_to_rgba(b, vk_ops::slice(tmp1, 0u, std::size_t(3) * cur_t * cur_h * cur_w * sizeof(float)),
                              vk_ops::whole(d_rgba), cur_t, cur_h, cur_w, 1);
    b.submit();
  }

  std::vector<std::uint32_t> rgba(total_pixels);
  d_rgba.download(ctx, rgba.data(), rgba.size() * sizeof(std::uint32_t));
  std::vector<std::uint8_t> rgb(total_pixels * 3u);
  for (std::size_t i = 0; i < total_pixels; ++i) {
    rgb[i * 3u + 0u] = static_cast<std::uint8_t>(rgba[i] & 0xFFu);
    rgb[i * 3u + 1u] = static_cast<std::uint8_t>((rgba[i] >> 8u) & 0xFFu);
    rgb[i * 3u + 2u] = static_cast<std::uint8_t>((rgba[i] >> 16u) & 0xFFu);
  }
  return rgb;
}

}

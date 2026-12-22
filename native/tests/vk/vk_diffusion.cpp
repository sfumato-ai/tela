#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/diffusion_vk.h"
#include "nn/vk.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using tela::BF16;
using tela::host_dtype::bf16_to_float;
using tela::host_dtype::float_to_bf16;

void check_cond(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 1.0f) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

std::vector<BF16> rand_bf16(std::mt19937& rng, std::size_t n, float scale = 0.5f) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<BF16> out(n);
  for (BF16& v : out) v = float_to_bf16(dist(rng));
  return out;
}

template <typename T>
tela::vk::Buffer upload_vec(tela::vk::Context& ctx, const std::vector<T>& vec) {
  tela::vk::Buffer buf(ctx, vec.size() * sizeof(T), tela::vk::MemoryUsage::device_local);
  buf.upload(ctx, vec.data(), vec.size() * sizeof(T));
  return buf;
}

template <typename T>
std::vector<T> download_vec(tela::vk::Context& ctx, const tela::vk::Buffer& buf, std::size_t count) {
  std::vector<T> out(count);
  buf.download(ctx, out.data(), count * sizeof(T));
  return out;
}

void check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double max_tol,
                 double rel_tol) {
  check_cond(got.size() == ref.size(), "size mismatch");
  double max_abs = 0.0, num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::abs(double(got[i]) - ref[i]);
    max_abs = std::max(max_abs, d);
    num += d * d;
    den += ref[i] * ref[i];
  }
  const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
  if (max_abs > max_tol || rel_l2 > rel_tol) {
    std::fprintf(stderr, "FAIL %s: max_abs=%.6g rel_l2=%.6g\n", name, max_abs, rel_l2);
    throw std::runtime_error(name);
  }
  std::printf("  PASS %-32s max_abs=%.6g rel_l2=%.6g\n", name, max_abs, rel_l2);
}

void test_sampler_and_cfg(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr std::size_t n = 1024;
  const auto x0 = rand_f32(rng, n);
  const auto a = rand_f32(rng, n);
  const auto b = rand_f32(rng, n);
  const float c0 = 0.9f, c1 = -0.25f, c2 = 0.1f;

  auto dx = upload_vec(ctx, x0);
  const auto da = upload_vec(ctx, a);
  const auto db = upload_vec(ctx, b);
  {
    tela::vk::Batch batch(ctx);
    const auto ab = tela::vk_ops::whole(da);
    const auto bb = tela::vk_ops::whole(db);
    ops.record_sampler_step(batch, tela::vk_ops::whole(dx), &ab, &bb, n, c0, c1, c2);
    batch.submit();
  }
  std::vector<double> ref(n);
  for (std::size_t i = 0; i < n; ++i) ref[i] = double(c0) * x0[i] + double(c1) * a[i] + double(c2) * b[i];
  check_close("sampler_step vs fp64", download_vec<float>(ctx, dx, n), ref, 1e-5, 1e-6);

  const auto cond = rand_f32(rng, n);
  const auto uncond = rand_f32(rng, n);
  const float scale = 3.5f;
  auto dc = upload_vec(ctx, cond);
  const auto du = upload_vec(ctx, uncond);
  {
    tela::vk::Batch batch(ctx);
    ops.record_cfg_combine(batch, tela::vk_ops::whole(dc), tela::vk_ops::whole(du), n, scale);
    batch.submit();
  }
  for (std::size_t i = 0; i < n; ++i) ref[i] = double(uncond[i]) + double(scale) * (double(cond[i]) - double(uncond[i]));
  check_close("cfg_combine vs fp64", download_vec<float>(ctx, dc, n), ref, 1e-5, 1e-6);
}

void test_conv2d(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int f = 2, ic = 4, ih = 7, iw = 9, oc = 6, kh = 3, kw = 3, stride = 1, pad = 1;
  const int oh = (ih + 2 * pad - kh) / stride + 1;
  const int ow = (iw + 2 * pad - kw) / stride + 1;
  const auto x = rand_f32(rng, std::size_t(f) * ic * ih * iw, 0.5f);
  const auto w = rand_bf16(rng, std::size_t(oc) * ic * kh * kw, 0.3f);
  const auto b = rand_bf16(rng, oc, 0.2f);

  const auto dx = upload_vec(ctx, x);
  const auto dw = upload_vec(ctx, w);
  const auto db = upload_vec(ctx, b);
  tela::vk::Buffer dout(ctx, std::size_t(f) * oc * oh * ow * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    const auto bb = tela::vk_ops::whole(db);
    ops.record_conv2d(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dout),
                      {f, ic, ih, iw, oc, kh, kw, stride, pad, true});
    batch.submit();
  }

  std::vector<double> ref(std::size_t(f) * oc * oh * ow, 0.0);
  for (int fi = 0; fi < f; ++fi) {
    for (int oci = 0; oci < oc; ++oci) {
      for (int y = 0; y < oh; ++y) {
        for (int xx = 0; xx < ow; ++xx) {
          double acc = double(bf16_to_float(b[std::size_t(oci)]));
          for (int ici = 0; ici < ic; ++ici) {
            for (int ky = 0; ky < kh; ++ky) {
              const int iy = y * stride + ky - pad;
              if (iy < 0 || iy >= ih) continue;
              for (int kx = 0; kx < kw; ++kx) {
                const int ix = xx * stride + kx - pad;
                if (ix < 0 || ix >= iw) continue;
                const double xv = x[((std::size_t(fi) * ic + ici) * ih + iy) * iw + ix];
                const double wv = double(bf16_to_float(w[((std::size_t(oci) * ic + ici) * kh + ky) * kw + kx]));
                acc += xv * wv;
              }
            }
          }
          acc = acc / (1.0 + std::exp(-acc));
          ref[((std::size_t(fi) * oc + oci) * oh + y) * ow + xx] = acc;
        }
      }
    }
  }
  check_close("conv2d bias+silu vs fp64", download_vec<float>(ctx, dout, ref.size()), ref, 1e-4, 1e-5);
}

void test_groupnorm(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int f = 2, c = 8, h = 6, w = 5, g = 4;
  constexpr float eps = 1e-6f;
  const std::size_t hw = std::size_t(h) * w;
  const auto x = rand_f32(rng, std::size_t(f) * c * hw, 1.0f);
  const auto wt = rand_bf16(rng, c, 0.7f);
  const auto bs = rand_bf16(rng, c, 0.3f);

  const auto dx = upload_vec(ctx, x);
  const auto dw = upload_vec(ctx, wt);
  const auto db = upload_vec(ctx, bs);
  tela::vk::Buffer dout(ctx, x.size() * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    const auto wb = tela::vk_ops::whole(dw);
    const auto bb = tela::vk_ops::whole(db);
    ops.record_groupnorm(batch, tela::vk_ops::whole(dx), &wb, &bb, tela::vk_ops::whole(dout),
                         {f, c, h, w, g, eps, true});
    batch.submit();
  }

  std::vector<double> ref(x.size(), 0.0);
  const int cpg = c / g;
  for (int fi = 0; fi < f; ++fi) {
    for (int gi = 0; gi < g; ++gi) {
      const std::size_t cs = std::size_t(gi) * cpg;
      const std::size_t elems = std::size_t(cpg) * hw;
      const std::size_t base = (std::size_t(fi) * c + cs) * hw;
      double sum = 0.0, sq = 0.0;
      for (std::size_t i = 0; i < elems; ++i) {
        const double v = x[base + i];
        sum += v;
        sq += v * v;
      }
      const double mean = sum / double(elems);
      const double var = std::max(sq / double(elems) - mean * mean, 0.0);
      const double inv = 1.0 / std::sqrt(var + double(eps));
      for (std::size_t i = 0; i < elems; ++i) {
        const std::size_t ch = cs + i / hw;
        double y = (x[base + i] - mean) * inv;
        y = y * double(bf16_to_float(wt[ch])) + double(bf16_to_float(bs[ch]));
        ref[base + i] = y / (1.0 + std::exp(-y));
      }
    }
  }
  check_close("groupnorm affine+silu vs fp64", download_vec<float>(ctx, dout, ref.size()), ref, 1e-4, 1e-5);
}

void test_patch_upsample_rgb(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int f = 2, c = 4, h = 8, w = 8, p = 2;
  const std::size_t n = std::size_t(f) * c * h * w;
  const auto lat = rand_f32(rng, n, 1.0f);
  const auto dlat = upload_vec(ctx, lat);
  tela::vk::Buffer dtok(ctx, n * sizeof(BF16), tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer drout(ctx, n * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    ops.record_patchify(batch, tela::vk_ops::whole(dlat), tela::vk_ops::whole(dtok), f, c, h, w, p);
    batch.barrier();
    ops.record_unpatchify(batch, tela::vk_ops::whole(dtok), tela::vk_ops::whole(drout), f, c, h, w, p);
    batch.submit();
  }
  std::vector<double> ref(n);
  for (std::size_t i = 0; i < n; ++i) ref[i] = double(bf16_to_float(float_to_bf16(lat[i])));
  check_close("patchify+unpatchify roundtrip", download_vec<float>(ctx, drout, n), ref, 0.0, 0.0);

  // Regression (Bug D): CFHW patchify/unpatchify must index ((c * f + fi) * h + y) * w + x.
  {
    constexpr int cf = 3, cc = 4, ch = 8, cw = 6, cp = 2;
    const std::size_t cn = std::size_t(cf) * cc * ch * cw;
    const auto clat = rand_f32(rng, cn, 1.0f);
    const auto dclat = upload_vec(ctx, clat);
    tela::vk::Buffer dctok(ctx, cn * sizeof(BF16), tela::vk::MemoryUsage::device_local);
    tela::vk::Buffer dcout(ctx, cn * sizeof(float), tela::vk::MemoryUsage::device_local);
    {
      tela::vk::Batch batch(ctx);
      ops.record_patchify(batch, tela::vk_ops::whole(dclat), tela::vk_ops::whole(dctok), cf, cc, ch, cw, cp, true);
      batch.barrier();
      ops.record_unpatchify(batch, tela::vk_ops::whole(dctok), tela::vk_ops::whole(dcout), cf, cc, ch, cw, cp, true);
      batch.submit();
    }
    const int ph = ch / cp, pw = cw / cp, pdim = cc * cp * cp;
    std::vector<double> tok_ref(cn);
    for (int fi = 0; fi < cf; ++fi) {
      for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
          const std::size_t t_idx = (std::size_t(fi) * ph + py) * pw + px;
          for (int ci = 0; ci < cc; ++ci) {
            for (int dy = 0; dy < cp; ++dy) {
              for (int dx = 0; dx < cp; ++dx) {
                const std::size_t d = (std::size_t(ci) * cp + dy) * cp + dx;
                const std::size_t src = ((std::size_t(ci) * cf + fi) * ch + (py * cp + dy)) * cw + (px * cp + dx);
                tok_ref[t_idx * pdim + d] = double(bf16_to_float(float_to_bf16(clat[src])));
              }
            }
          }
        }
      }
    }
    const auto tok_got_bf16 = download_vec<BF16>(ctx, dctok, cn);
    std::vector<float> tok_got(cn);
    for (std::size_t i = 0; i < cn; ++i) tok_got[i] = bf16_to_float(tok_got_bf16[i]);
    check_close("patchify CFHW tokens vs fp64", tok_got, tok_ref, 0.0, 0.0);
    std::vector<double> cref(cn);
    for (std::size_t i = 0; i < cn; ++i) cref[i] = double(bf16_to_float(float_to_bf16(clat[i])));
    check_close("unpatchify CFHW roundtrip", download_vec<float>(ctx, dcout, cn), cref, 0.0, 0.0);
  }

  tela::vk::Buffer dup(ctx, n * 4u * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    ops.record_upsample2x(batch, tela::vk_ops::whole(dlat), tela::vk_ops::whole(dup), f, c, h, w);
    batch.submit();
  }
  std::vector<double> uref(n * 4u);
  const int oh = h * 2, ow = w * 2;
  for (int fi = 0; fi < f; ++fi) {
    for (int ci = 0; ci < c; ++ci) {
      for (int y = 0; y < oh; ++y) {
        for (int xx = 0; xx < ow; ++xx) {
          const std::size_t dst = ((std::size_t(fi) * c + ci) * oh + y) * ow + xx;
          const std::size_t src = ((std::size_t(fi) * c + ci) * h + (y / 2)) * w + (xx / 2);
          uref[dst] = double(lat[src]);
        }
      }
    }
  }
  check_close("upsample2x vs fp64", download_vec<float>(ctx, dup, n * 4u), uref, 0.0, 0.0);

  constexpr int rf = 2, rh = 5, rw = 7;
  const std::size_t hw = std::size_t(rh) * rw;
  const auto rgb = rand_f32(rng, std::size_t(rf) * 3u * hw, 0.8f);
  const auto drgb = upload_vec(ctx, rgb);
  tela::vk::Buffer drgba(ctx, std::size_t(rf) * hw * sizeof(std::uint32_t), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    ops.record_latent_to_rgba(batch, tela::vk_ops::whole(drgb), tela::vk_ops::whole(drgba), rf, rh, rw);
    batch.submit();
  }
  const auto got_rgba = download_vec<std::uint32_t>(ctx, drgba, std::size_t(rf) * hw);
  auto to_u8 = [](float v) -> std::uint32_t {
    const float c01 = std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f;
    return static_cast<std::uint32_t>(std::round(c01));
  };
  for (int fi = 0; fi < rf; ++fi) {
    for (std::size_t px = 0; px < hw; ++px) {
      const std::size_t base = std::size_t(fi) * 3u * hw;
      const std::uint32_t want = to_u8(rgb[base + px]) | (to_u8(rgb[base + hw + px]) << 8u) |
                                 (to_u8(rgb[base + 2u * hw + px]) << 16u) | 0xFF000000u;
      const std::uint32_t got = got_rgba[std::size_t(fi) * hw + px];
      const int dr = std::abs(int(got & 0xFFu) - int(want & 0xFFu));
      const int dg = std::abs(int((got >> 8u) & 0xFFu) - int((want >> 8u) & 0xFFu));
      const int db = std::abs(int((got >> 16u) & 0xFFu) - int((want >> 16u) & 0xFFu));
      check_cond(dr <= 1 && dg <= 1 && db <= 1 && (got >> 24u) == 0xFFu, "latent_to_rgba mismatch");
    }
  }
  std::printf("  PASS %-32s max_u8_err<=1 alpha=255\n", "latent_to_rgba vs fp64");
}

void test_end_to_end_pipeline(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int lat_c = 4, patch = 2, pdim = lat_c * patch * patch;
  constexpr int hidden = 64, inter = 128, qh = 4, kvh = 2, hd = 16, vae_mid = 8, time_dim = 128;

  const auto proj_in_w = rand_bf16(rng, std::size_t(hidden) * pdim, 0.15f);
  const auto proj_in_b = rand_bf16(rng, hidden, 0.05f);
  const auto time_w = rand_bf16(rng, std::size_t(hidden) * time_dim, 0.1f);
  const auto time_b = rand_bf16(rng, hidden, 0.05f);
  const std::vector<BF16> ones_h(hidden, float_to_bf16(1.0f));
  const auto q_w = rand_bf16(rng, std::size_t(qh * hd) * hidden, 0.1f);
  const auto k_w = rand_bf16(rng, std::size_t(kvh * hd) * hidden, 0.1f);
  const auto v_w = rand_bf16(rng, std::size_t(kvh * hd) * hidden, 0.1f);
  const auto o_w = rand_bf16(rng, std::size_t(hidden) * (qh * hd), 0.1f);
  const auto gu_w = rand_bf16(rng, std::size_t(inter * 2) * hidden, 0.1f);
  const auto d_w = rand_bf16(rng, std::size_t(hidden) * inter, 0.1f);
  const auto proj_out_w = rand_bf16(rng, std::size_t(pdim) * hidden, 0.1f);
  const auto proj_out_b = rand_bf16(rng, pdim, 0.05f);

  const auto cin_w = rand_bf16(rng, std::size_t(vae_mid) * lat_c * 3 * 3, 0.2f);
  const auto cin_b = rand_bf16(rng, vae_mid, 0.05f);
  const std::vector<BF16> ones_v(vae_mid, float_to_bf16(1.0f));
  const std::vector<BF16> zeros_v(vae_mid, float_to_bf16(0.0f));
  const auto cmid_w = rand_bf16(rng, std::size_t(vae_mid) * vae_mid * 3 * 3, 0.2f);
  const auto cmid_b = rand_bf16(rng, vae_mid, 0.05f);
  const auto cout_w = rand_bf16(rng, std::size_t(3) * vae_mid * 3 * 3, 0.2f);
  const auto cout_b = rand_bf16(rng, 3, 0.05f);

  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push = [&](std::string name, const std::vector<BF16>& vec, std::vector<std::int64_t> shape) {
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(vec.data()),
                        vec.size() * 2, 0}});
  };
  push("dit.proj_in.weight", proj_in_w, {hidden, pdim});
  push("dit.proj_in.bias", proj_in_b, {hidden});
  push("dit.time_proj.weight", time_w, {hidden, time_dim});
  push("dit.time_proj.bias", time_b, {hidden});
  push("dit.blocks.0.input_layernorm.weight", ones_h, {hidden});
  push("dit.blocks.0.post_attention_layernorm.weight", ones_h, {hidden});
  push("dit.blocks.0.self_attn.q_proj.weight", q_w, {qh * hd, hidden});
  push("dit.blocks.0.self_attn.k_proj.weight", k_w, {kvh * hd, hidden});
  push("dit.blocks.0.self_attn.v_proj.weight", v_w, {kvh * hd, hidden});
  push("dit.blocks.0.self_attn.o_proj.weight", o_w, {hidden, qh * hd});
  push("dit.blocks.0.mlp.gate_up_proj.weight", gu_w, {inter * 2, hidden});
  push("dit.blocks.0.mlp.down_proj.weight", d_w, {hidden, inter});
  push("dit.final_norm.weight", ones_h, {hidden});
  push("dit.proj_out.weight", proj_out_w, {pdim, hidden});
  push("dit.proj_out.bias", proj_out_b, {pdim});

  push("vae.conv_in.weight", cin_w, {vae_mid, lat_c, 3, 3});
  push("vae.conv_in.bias", cin_b, {vae_mid});
  push("vae.norm1.weight", ones_v, {vae_mid});
  push("vae.norm1.bias", zeros_v, {vae_mid});
  push("vae.conv_mid.weight", cmid_w, {vae_mid, vae_mid, 3, 3});
  push("vae.conv_mid.bias", cmid_b, {vae_mid});
  push("vae.norm2.weight", ones_v, {vae_mid});
  push("vae.norm2.bias", zeros_v, {vae_mid});
  push("vae.conv_out.weight", cout_w, {3, vae_mid, 3, 3});
  push("vae.conv_out.bias", cout_b, {3});

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_diffusion_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const std::vector<std::pair<std::string, std::string>> meta = {{"head_dim", std::to_string(hd)}};
  tela::write_safetensors(tmp, entries, meta);
  const auto pipe = tela::diffusion_vk::Pipeline::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto& cfg = pipe.config();
  check_cond(cfg.hidden == hidden && cfg.layers == 1 && cfg.q_heads == qh && cfg.kv_heads == kvh &&
                 cfg.head_dim == hd && cfg.latent_channels == lat_c && cfg.patch_size == patch &&
                 cfg.vae_mid == vae_mid,
             "diffusion_vk config probe mismatch");

  tela::diffusion_vk::RenderRequest img_req;
  img_req.width = 32;
  img_req.height = 32;
  img_req.frames = 1;
  img_req.steps = 3;
  img_req.seed = 42;
  img_req.cfg_scale = 1.0f;
  const auto img1 = pipe.render(ctx, ops, img_req);
  const auto img2 = pipe.render(ctx, ops, img_req);
  check_cond(img1.rgb24.size() == std::size_t(32) * 32 * 3, "image rgb24 size mismatch");
  check_cond(img1.latent.size() == std::size_t(lat_c) * 8 * 8, "image latent size mismatch");
  for (float v : img1.latent) check_cond(std::isfinite(v), "image latent contains NaN/Inf");
  check_cond(img1.latent == img2.latent && img1.rgb24 == img2.rgb24, "image render not deterministic");
  std::printf("  PASS %-32s %dx%dx%d dit=%.2fms vae=%.2fms\n", "image e2e deterministic", img1.width, img1.height,
              img1.frames, img1.dit_ms, img1.vae_ms);

  tela::diffusion_vk::RenderRequest vid_req;
  vid_req.width = 32;
  vid_req.height = 32;
  vid_req.frames = 3;
  vid_req.steps = 2;
  vid_req.seed = 7;
  vid_req.cfg_scale = 1.0f;
  vid_req.cond_bias.assign(hidden, 0.5f);
  vid_req.uncond_bias.assign(hidden, -0.5f);
  const auto vid_nocfg = pipe.render(ctx, ops, vid_req);

  vid_req.cfg_scale = 1.5f;
  const auto vid_cfg = pipe.render(ctx, ops, vid_req);
  check_cond(vid_cfg.rgb24.size() == std::size_t(3) * 32 * 32 * 3, "video rgb24 size mismatch");
  for (float v : vid_cfg.latent) check_cond(std::isfinite(v), "video latent contains NaN/Inf");

  double diff_sq = 0.0;
  for (std::size_t i = 0; i < vid_cfg.latent.size(); ++i) {
    const double d = double(vid_cfg.latent[i]) - double(vid_nocfg.latent[i]);
    diff_sq += d * d;
  }
  check_cond(std::sqrt(diff_sq) > 1e-4, "CFG output did not differ from unguided output");
  std::printf("  PASS %-32s %dx%dx%d cfg_l2=%.5f dit=%.2fms vae=%.2fms\n", "video e2e + CFG", vid_cfg.width,
              vid_cfg.height, vid_cfg.frames, std::sqrt(diff_sq), vid_cfg.dit_ms, vid_cfg.vae_ms);

  tela::diffusion_vk::RenderRequest hi_req;
  hi_req.width = 128;
  hi_req.height = 128;
  hi_req.frames = 1;
  hi_req.steps = 1;
  hi_req.seed = 99;
  hi_req.cfg_scale = 1.0f;
  const auto hi_out = pipe.render(ctx, ops, hi_req);
  check_cond(hi_out.rgb24.size() == std::size_t(128) * 128 * 3, "128x128 (256 tokens) rgb24 size mismatch");
  for (float v : hi_out.latent) check_cond(std::isfinite(v), "128x128 latent contains NaN/Inf");
  std::printf("  PASS %-32s %dx%d (256 tokens)\n", "high-token add_row broadcast", hi_out.width, hi_out.height);
}

}

int main() {
  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_diffusion: Vulkan loader not available (skip)\n");
    return 77;
  }
  if (tela::vk::enumerate_devices().empty()) {
    std::fprintf(stderr, "vk_diffusion: no Vulkan compute devices found (skip)\n");
    return 77;
  }
  tela::vk::Context ctx(0, true);
  tela::vk_ops::Kernels ops(ctx);
  std::mt19937 rng(0xD1FF2026u);
  std::printf("vk_diffusion on %s\n", ctx.info().name.c_str());

  test_sampler_and_cfg(ctx, ops, rng);
  test_conv2d(ctx, ops, rng);
  test_groupnorm(ctx, ops, rng);
  test_patch_upsample_rgb(ctx, ops, rng);
  test_end_to_end_pipeline(ctx, ops, rng);

  std::printf("vk_diffusion OK\n");
  return 0;
}

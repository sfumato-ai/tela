#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/h3/vk.h"
#include "models/ideogram4/vk.h"
#include "models/relayvsr/vk.h"
#include "models/seedvr2/vk.h"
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
using tela::FP16;
using tela::host_dtype::bf16_to_float;
using tela::host_dtype::float_to_bf16;
using tela::host_dtype::float_to_fp16;
using tela::host_dtype::fp16_to_float;

void check_cond(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

std::vector<BF16> rand_bf16(std::mt19937& rng, std::size_t n, float scale = 0.5f) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<BF16> out(n);
  for (BF16& v : out) v = float_to_bf16(dist(rng));
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 1.0f) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

template <typename T>
tela::vk::Buffer upload_vec(tela::vk::Context& ctx, const std::vector<T>& v) {
  const std::size_t bytes = v.size() * sizeof(T);
  const std::size_t alloc = (bytes + 3u) & ~std::size_t(3u);
  tela::vk::Buffer buf(ctx, alloc, tela::vk::MemoryUsage::device_local);
  if (bytes > 0) buf.upload(ctx, v.data(), bytes);
  return buf;
}

template <typename T>
std::vector<T> download_vec(tela::vk::Context& ctx, const tela::vk::Buffer& buf, std::size_t n) {
  std::vector<T> out(n);
  buf.download(ctx, out.data(), n * sizeof(T));
  return out;
}

void check_bf16(const char* name, const std::vector<BF16>& got, const std::vector<double>& ref, double max_tol,
                double rel_tol) {
  check_cond(got.size() == ref.size(), "bf16 size mismatch");
  double max_abs = 0.0, num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::abs(double(bf16_to_float(got[i])) - ref[i]);
    max_abs = std::max(max_abs, d);
    num += d * d;
    den += ref[i] * ref[i];
  }
  const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
  if (max_abs > max_tol || rel_l2 > rel_tol) {
    std::fprintf(stderr, "FAIL %s: max_abs=%.6g rel_l2=%.6g\n", name, max_abs, rel_l2);
    throw std::runtime_error(name);
  }
  std::printf("  PASS %-34s max_abs=%.5f rel_l2=%.5f\n", name, max_abs, rel_l2);
}

void check_f32(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double max_tol,
               double rel_tol) {
  check_cond(got.size() == ref.size(), "f32 size mismatch");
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
  std::printf("  PASS %-34s max_abs=%.6g rel_l2=%.6g\n", name, max_abs, rel_l2);
}

void test_layernorm_and_silu(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int rows = 5, cols = 300;
  constexpr float eps = 1e-5f;
  const auto x = rand_bf16(rng, std::size_t(rows) * cols, 1.0f);
  const auto res = rand_bf16(rng, std::size_t(rows) * cols, 0.5f);
  const auto w = rand_bf16(rng, cols, 0.8f);
  const auto b = rand_bf16(rng, cols, 0.2f);
  const auto sh = rand_f32(rng, cols, 0.3f);
  const auto sc = rand_f32(rng, cols, 0.3f);
  const auto g = rand_f32(rng, cols, 0.5f);

  const auto dx = upload_vec(ctx, x);
  const auto dr = upload_vec(ctx, res);
  const auto dw = upload_vec(ctx, w);
  const auto db = upload_vec(ctx, b);
  const auto dsh = upload_vec(ctx, sh);
  const auto dsc = upload_vec(ctx, sc);
  const auto dg = upload_vec(ctx, g);
  tela::vk::Buffer dout(ctx, x.size() * sizeof(BF16), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    const auto wb = tela::vk_ops::whole(dw), bb = tela::vk_ops::whole(db);
    const auto shb = tela::vk_ops::whole(dsh), scb = tela::vk_ops::whole(dsc);
    const auto rb = tela::vk_ops::whole(dr), gb = tela::vk_ops::whole(dg);
    ops.record_layernorm_bf16(batch, tela::vk_ops::whole(dx), &wb, &bb, &shb, &scb, &rb, &gb,
                              tela::vk_ops::whole(dout), {rows, cols, eps});
    batch.submit();
  }
  std::vector<double> ref(x.size());
  for (int r = 0; r < rows; ++r) {
    double sum = 0.0, sq = 0.0;
    std::vector<double> xr(cols);
    for (int c = 0; c < cols; ++c) {
      const std::size_t idx = std::size_t(r) * cols + c;
      xr[std::size_t(c)] = double(bf16_to_float(x[idx])) + double(bf16_to_float(res[idx])) * double(g[std::size_t(c)]);
      sum += xr[std::size_t(c)];
      sq += xr[std::size_t(c)] * xr[std::size_t(c)];
    }
    const double mean = sum / double(cols);
    const double var = std::max(sq / double(cols) - mean * mean, 0.0);
    const double inv = 1.0 / std::sqrt(var + double(eps));
    for (int c = 0; c < cols; ++c) {
      double y = (xr[std::size_t(c)] - mean) * inv;
      y = y * double(bf16_to_float(w[std::size_t(c)])) + double(bf16_to_float(b[std::size_t(c)]));
      ref[std::size_t(r) * cols + c] = y * (1.0 + double(sc[std::size_t(c)])) + double(sh[std::size_t(c)]);
    }
  }
  check_bf16("layernorm w+b+adaln+res 300", download_vec<BF16>(ctx, dout, x.size()), ref, 0.025, 0.005);

  constexpr std::size_t sn = 513;
  const auto sx = rand_bf16(rng, sn, 1.5f);
  const auto sy = rand_bf16(rng, sn, 0.8f);
  auto dsx = upload_vec(ctx, sx);
  const auto dsy = upload_vec(ctx, sy);
  {
    tela::vk::Batch batch(ctx);
    const auto yb = tela::vk_ops::whole(dsy);
    ops.record_silu_bf16(batch, tela::vk_ops::whole(dsx), &yb, sn);
    batch.submit();
  }
  std::vector<double> sref(sn);
  for (std::size_t i = 0; i < sn; ++i) {
    const double v = double(bf16_to_float(sx[i]));
    sref[i] = (v / (1.0 + std::exp(-v))) * double(bf16_to_float(sy[i]));
  }
  check_bf16("silu_mul_bf16 odd 513", download_vec<BF16>(ctx, dsx, sn), sref, 0.03, 0.005);
}

void test_rope_3d(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int tok = 7, heads = 4, hd = 128, rp = 64;
  const auto x = rand_bf16(rng, std::size_t(tok) * heads * hd, 0.8f);
  const auto ang = rand_f32(rng, std::size_t(tok) * rp, 2.0f);
  std::vector<float> cs(std::size_t(tok) * rp * 2u);
  for (std::size_t i = 0; i < ang.size(); ++i) {
    cs[i * 2u] = std::cos(ang[i]);
    cs[i * 2u + 1u] = std::sin(ang[i]);
  }
  const auto dcs = upload_vec(ctx, cs);

  for (bool split_half : {false, true}) {
    auto dx = upload_vec(ctx, x);
    {
      tela::vk::Batch batch(ctx);
      ops.record_rope_3d_bf16(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dcs),
                              {tok, heads, hd, rp, 0, split_half});
      batch.submit();
    }
    std::vector<double> ref(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) ref[i] = double(bf16_to_float(x[i]));
    for (int t = 0; t < tok; ++t) {
      for (int h = 0; h < heads; ++h) {
        const std::size_t base = (std::size_t(t) * heads + h) * hd;
        for (int p = 0; p < rp; ++p) {
          const double c = double(cs[(std::size_t(t) * rp + p) * 2u]);
          const double s = double(cs[(std::size_t(t) * rp + p) * 2u + 1u]);
          const std::size_t i0 = split_half ? (base + p) : (base + 2 * p);
          const std::size_t i1 = split_half ? (base + p + rp) : (base + 2 * p + 1);
          const double x0 = ref[i0], x1 = ref[i1];
          ref[i0] = x0 * c - x1 * s;
          ref[i1] = x0 * s + x1 * c;
        }
      }
    }
    check_bf16(split_half ? "rope_3d split-half" : "rope_3d interleaved", download_vec<BF16>(ctx, dx, x.size()), ref,
               0.02, 0.005);
  }
}

void fwht_ref(std::vector<double>& v, std::size_t off, int n) {
  for (int step = 1; step < n; step <<= 1) {
    for (int i = 0; i < n; i += step * 2) {
      for (int j = 0; j < step; ++j) {
        const double a = v[off + i + j];
        const double b = v[off + i + j + step];
        v[off + i + j] = a + b;
        v[off + i + j + step] = a - b;
      }
    }
  }
  const double norm = 1.0 / std::sqrt(double(n));
  for (int i = 0; i < n; ++i) v[off + i] *= norm;
}

void test_hadamard_and_w4a4(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int m = 5, n = 16, k = 256, gs = 256, rank = 8;
  const auto x = rand_bf16(rng, std::size_t(m) * k, 0.6f);
  std::vector<BF16> smooth(k);
  std::uniform_real_distribution<float> sm_dist(0.5f, 2.0f);
  for (BF16& v : smooth) v = float_to_bf16(sm_dist(rng));

  const auto dx = upload_vec(ctx, x);
  const auto dsm = upload_vec(ctx, smooth);
  tela::vk::Buffer dxrot(ctx, std::size_t(m) * k * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    const auto smb = tela::vk_ops::whole(dsm);
    ops.record_hadamard_smooth_bf16(batch, tela::vk_ops::whole(dx), &smb, tela::vk_ops::whole(dxrot), m, k, gs);
    batch.submit();
  }
  std::vector<double> xrot_ref(std::size_t(m) * k);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < k; ++c) {
      xrot_ref[std::size_t(r) * k + c] =
          double(bf16_to_float(x[std::size_t(r) * k + c])) / double(bf16_to_float(smooth[std::size_t(c)]));
    }
    fwht_ref(xrot_ref, std::size_t(r) * k, gs);
  }
  check_f32("hadamard_smooth_bf16 g=256", download_vec<float>(ctx, dxrot, xrot_ref.size()), xrot_ref, 1e-4, 1e-5);

  std::uniform_int_distribution<int> q_dist(-8, 7);
  std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2));
  std::vector<std::int8_t> qw_i8(std::size_t(n) * k);
  for (std::size_t i = 0; i < qw.size(); ++i) {
    const int lo = q_dist(rng), hi = q_dist(rng);
    qw_i8[i * 2u] = static_cast<std::int8_t>(lo);
    qw_i8[i * 2u + 1u] = static_cast<std::int8_t>(hi);
    qw[i] = static_cast<std::uint8_t>((lo & 0xF) | ((hi & 0xF) << 4));
  }
  std::vector<FP16> wscale(std::size_t(n) * (k / gs));
  for (FP16& s : wscale) s = float_to_fp16(sm_dist(rng) * 0.05f);
  const auto lora_down = rand_bf16(rng, std::size_t(rank) * k, 0.08f);
  const auto lora_up = rand_bf16(rng, std::size_t(n) * rank, 0.08f);
  const auto bias = rand_bf16(rng, n, 0.2f);

  const auto dqw = upload_vec(ctx, qw);
  const auto dws = upload_vec(ctx, wscale);
  const auto dld = upload_vec(ctx, lora_down);
  const auto dlu = upload_vec(ctx, lora_up);
  const auto db = upload_vec(ctx, bias);
  tela::vk::Buffer dlt(ctx, std::size_t(m) * rank * sizeof(BF16), tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer dout(ctx, std::size_t(m) * n * sizeof(BF16), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    ops.record_gemm_bf16(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dld), nullptr, tela::vk_ops::whole(dlt), m,
                         rank, k);
    batch.barrier();
    const auto ltb = tela::vk_ops::whole(dlt), lub = tela::vk_ops::whole(dlu), bb = tela::vk_ops::whole(db);
    ops.record_gemm_w4a4_bf16(batch, tela::vk_ops::whole(dxrot), tela::vk_ops::whole(dqw), tela::vk_ops::whole(dws),
                              &ltb, &lub, &bb, tela::vk_ops::whole(dout), m, n, k, gs, rank);
    batch.submit();
  }

  std::vector<double> ref(std::size_t(m) * n, 0.0);
  for (int r = 0; r < m; ++r) {
    std::vector<double> lt(rank, 0.0);
    for (int rk = 0; rk < rank; ++rk) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) {
        acc += double(bf16_to_float(x[std::size_t(r) * k + c])) *
               double(bf16_to_float(lora_down[std::size_t(rk) * k + c]));
      }
      lt[std::size_t(rk)] = acc;
    }
    for (int col = 0; col < n; ++col) {
      double acc = double(bf16_to_float(bias[std::size_t(col)]));
      const double sc = double(fp16_to_float(wscale[std::size_t(col)]));
      double gacc = 0.0;
      for (int c = 0; c < k; ++c) {
        gacc += xrot_ref[std::size_t(r) * k + c] * double(qw_i8[std::size_t(col) * k + c]);
      }
      acc += gacc * sc;
      for (int rk = 0; rk < rank; ++rk) {
        acc += lt[std::size_t(rk)] * double(bf16_to_float(lora_up[std::size_t(col) * rank + rk]));
      }
      ref[std::size_t(r) * n + col] = acc;
    }
  }
  check_bf16("gemm_w4a4_bf16+smooth+lora+bias", download_vec<BF16>(ctx, dout, ref.size()), ref, 0.04, 0.005);
}

void test_gated_add(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int rows = 5, cols = 64;
  const auto dst0 = rand_bf16(rng, std::size_t(rows) * cols, 0.7f);
  const auto src = rand_bf16(rng, std::size_t(rows) * cols, 0.6f);
  const auto gate = rand_f32(rng, cols, 1.2f);
  const auto dsrc = upload_vec(ctx, src);
  const auto dg = upload_vec(ctx, gate);
  for (bool use_tanh : {false, true}) {
    auto ddst = upload_vec(ctx, dst0);
    {
      tela::vk::Batch b(ctx);
      ops.record_gated_add_bf16(b, tela::vk_ops::whole(ddst), tela::vk_ops::whole(dsrc), tela::vk_ops::whole(dg), rows,
                                cols, use_tanh);
      b.submit();
    }
    std::vector<double> ref(dst0.size());
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        const std::size_t idx = std::size_t(r) * cols + c;
        const double gv = use_tanh ? std::tanh(double(gate[std::size_t(c)])) : double(gate[std::size_t(c)]);
        ref[idx] = double(bf16_to_float(dst0[idx])) + double(bf16_to_float(src[idx])) * gv;
      }
    }
    check_bf16(use_tanh ? "gated_add_bf16 tanh" : "gated_add_bf16 linear",
               download_vec<BF16>(ctx, ddst, ref.size()), ref, 0.02, 0.005);
  }
}

void check_finite_and_det(const char* name, const std::vector<float>& a, const std::vector<float>& b, std::size_t want) {
  check_cond(a.size() == want && b.size() == want, "family output size mismatch");
  for (float v : a) check_cond(std::isfinite(v), "family output has NaN/Inf");
  check_cond(a == b, "family output not deterministic");
  double rms = 0.0;
  for (float v : a) rms += double(v) * double(v);
  rms = std::sqrt(rms / double(std::max<std::size_t>(1, a.size())));
  std::printf("  PASS %-34s size=%zu rms=%.5f\n", name, a.size(), rms);
}

void test_relayvsr_e2e(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int dim = 64, ffn = 128, c_in = 4, tlen = 4, tdim = 32, fdim = 32, lqh1 = 8, lqh2 = 16;
  std::vector<std::vector<BF16>> keep_b;
  std::vector<std::vector<float>> keep_f;
  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push_b = [&](std::string name, std::vector<std::int64_t> shape, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    keep_b.push_back(rand_bf16(rng, n, s));
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(keep_b.back().data()),
                        n * 2, 0}});
  };
  auto push_f = [&](std::string name, std::vector<std::int64_t> shape, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    keep_f.push_back(rand_f32(rng, n, s));
    entries.push_back({std::move(name),
                       {tela::Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(keep_f.back().data()),
                        n * 4, 0}});
  };
  push_b("positive_conditioning", {tlen, tdim});
  push_b("lq_proj_in.conv1.weight", {lqh1, 192, 1, 1});
  push_b("lq_proj_in.conv2.weight", {lqh2, lqh1, 3, 3});
  push_b("lq_proj_in.linear.weight", {dim, lqh2});
  push_b("lq_proj_in.linear.bias", {dim});
  push_f("patch_embedding.weight", {dim, c_in, 1, 2, 2});
  push_f("patch_embedding.bias", {dim});
  push_b("text_embedding.0.weight", {dim, tdim});
  push_b("text_embedding.0.bias", {dim});
  push_b("text_embedding.2.weight", {dim, dim});
  push_b("text_embedding.2.bias", {dim});
  push_b("time_embedding.0.weight", {dim, fdim});
  push_b("time_embedding.0.bias", {dim});
  push_b("time_embedding.2.weight", {dim, dim});
  push_b("time_embedding.2.bias", {dim});
  push_b("time_projection.1.weight", {6 * dim, dim});
  push_b("time_projection.1.bias", {6 * dim});
  push_b("head.modulation", {2, dim});
  push_b("head.head.weight", {4 * c_in, dim});
  push_b("head.head.bias", {4 * c_in});
  push_b("blocks.0.modulation", {6, dim});
  push_b("blocks.0.self_attn.norm_q.weight", {dim}, 0.5f);
  push_b("blocks.0.self_attn.norm_k.weight", {dim}, 0.5f);
  push_b("blocks.0.cross_attn.norm_q.weight", {dim}, 0.5f);
  push_b("blocks.0.cross_attn.norm_k.weight", {dim}, 0.5f);
  push_b("blocks.0.norm3.weight", {dim}, 0.5f);
  push_b("blocks.0.norm3.bias", {dim}, 0.05f);
  for (const char* st : {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
                         "cross_attn.v", "cross_attn.o"}) {
    push_b(std::string("blocks.0.") + st + ".weight", {dim, dim});
    push_b(std::string("blocks.0.") + st + ".bias", {dim});
  }
  push_b("blocks.0.ffn.0.weight", {ffn, dim});
  push_b("blocks.0.ffn.0.bias", {ffn});
  push_b("blocks.0.ffn.2.weight", {dim, ffn});
  push_b("blocks.0.ffn.2.bias", {dim});

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_relay_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const std::vector<std::pair<std::string, std::string>> meta = {{"head_dim", "32"}};
  tela::write_safetensors(tmp, entries, meta);
  const auto dit = tela::relayvsr_vk::Dit::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto x1 = rand_f32(rng, std::size_t(c_in) * 2 * 4 * 4, 0.5f);
  const auto lq = rand_f32(rng, std::size_t(2 * 2 * 2) * lqh2, 0.2f);
  const auto o1 = dit.forward_latent(ctx, ops, x1, lq, 2, 4, 4, 1000.0f);
  const auto o2 = dit.forward_latent(ctx, ops, x1, lq, 2, 4, 4, 1000.0f);
  check_finite_and_det("relayvsr_vk e2e deterministic", o1, o2, x1.size());
}

void test_seedvr2_e2e(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int dim = 64, hd = 32, mlp = 128, tdim = 32, pdim = 32, out_p = 16, sdim = 32, pt = 3, nt = 2;
  std::vector<std::vector<BF16>> keep_b;
  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push_b = [&](std::string name, std::vector<std::int64_t> shape, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    keep_b.push_back(rand_bf16(rng, n, s));
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(keep_b.back().data()),
                        n * 2, 0}});
  };
  push_b("positive_conditioning", {pt, tdim});
  push_b("negative_conditioning", {nt, tdim});
  push_b("vid_in.proj.weight", {dim, pdim});
  push_b("vid_in.proj.bias", {dim});
  push_b("txt_in.weight", {dim, tdim});
  push_b("txt_in.bias", {dim});
  push_b("emb_in.proj_in.weight", {dim, sdim});
  push_b("emb_in.proj_in.bias", {dim});
  push_b("emb_in.proj_hid.weight", {dim, dim});
  push_b("emb_in.proj_hid.bias", {dim});
  push_b("emb_in.proj_out.weight", {6 * dim, dim});
  push_b("emb_in.proj_out.bias", {6 * dim});
  push_b("vid_out_norm.weight", {dim}, 0.5f);
  push_b("vid_out_ada.out_shift", {dim});
  push_b("vid_out_ada.out_scale", {dim});
  push_b("vid_out.proj.weight", {out_p, dim});
  push_b("vid_out.proj.bias", {out_p});
  for (const char* br : {"vid", "txt"}) {
    const std::string b(br);
    for (const char* a : {"attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate"}) {
      push_b("blocks.0.ada." + b + "." + a, {dim});
    }
    push_b("blocks.0.attn.norm_q." + b + ".weight", {hd}, 0.5f);
    push_b("blocks.0.attn.norm_k." + b + ".weight", {hd}, 0.5f);
    push_b("blocks.0.attn.proj_qkv." + b + ".weight", {3 * dim, dim});
    push_b("blocks.0.attn.proj_out." + b + ".weight", {dim, dim});
    push_b("blocks.0.attn.proj_out." + b + ".bias", {dim});
    push_b("blocks.0.mlp." + b + ".proj_in_gate.weight", {mlp, dim});
    push_b("blocks.0.mlp." + b + ".proj_in.weight", {mlp, dim});
    push_b("blocks.0.mlp." + b + ".proj_out.weight", {dim, mlp});
  }
  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_seedvr2_" + std::to_string(tela::os::process_id()) + ".safetensors");
  tela::write_safetensors(tmp, entries);
  const auto dit = tela::seedvr2_vk::Dit::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto pin = rand_f32(rng, std::size_t(2 * 2 * 2) * pdim, 0.3f);
  const auto o1 = dit.forward_latent(ctx, ops, pin, 2, 4, 4, 1000.0f, false);
  const auto o2 = dit.forward_latent(ctx, ops, pin, 2, 4, 4, 1000.0f, false);
  check_finite_and_det("seedvr2_vk e2e deterministic", o1, o2, std::size_t(2 * 2 * 2) * out_p);
}

void test_ideogram4_e2e(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int dim = 64, hd = 32, inter = 128, adaln = 32, cin = 16, ldim = 32;
  std::vector<std::vector<BF16>> keep_b;
  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push_b = [&](std::string name, std::vector<std::int64_t> shape, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    keep_b.push_back(rand_bf16(rng, n, s));
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(keep_b.back().data()),
                        n * 2, 0}});
  };
  push_b("embed_image_indicator.weight", {2, dim});
  push_b("llm_cond_norm.weight", {ldim}, 0.5f);
  push_b("input_proj.weight", {dim, cin});
  push_b("input_proj.bias", {dim});
  push_b("llm_cond_proj.weight", {dim, ldim});
  push_b("llm_cond_proj.bias", {dim});
  push_b("t_embedding.mlp_in.weight", {dim, dim});
  push_b("t_embedding.mlp_in.bias", {dim});
  push_b("t_embedding.mlp_out.weight", {dim, dim});
  push_b("t_embedding.mlp_out.bias", {dim});
  push_b("adaln_proj.weight", {adaln, dim});
  push_b("adaln_proj.bias", {adaln});
  push_b("final_layer.adaln_modulation.weight", {dim, adaln});
  push_b("final_layer.adaln_modulation.bias", {dim});
  push_b("final_layer.linear.weight", {cin, dim});
  push_b("final_layer.linear.bias", {cin});
  push_b("layers.0.norm1.weight", {dim}, 0.5f);
  push_b("layers.0.norm2.weight", {dim}, 0.5f);
  push_b("layers.0.attention.q_norm.weight", {hd}, 0.5f);
  push_b("layers.0.attention.k_norm.weight", {hd}, 0.5f);
  push_b("layers.0.adaln_modulation.weight", {4 * dim, adaln});
  push_b("layers.0.adaln_modulation.bias", {4 * dim});
  push_b("layers.0.attention.qkv.weight", {3 * dim, dim});
  push_b("layers.0.attention.o.weight", {dim, dim});
  push_b("layers.0.feed_forward.w13.weight", {2 * inter, dim});
  push_b("layers.0.feed_forward.w2.weight", {dim, inter});

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_ideo4_" + std::to_string(tela::os::process_id()) + ".safetensors");
  tela::write_safetensors(tmp, entries);
  const auto dit = tela::ideogram4_vk::Dit::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto z = rand_f32(rng, std::size_t(2 * 2) * cin, 0.3f);
  const auto llm = rand_f32(rng, std::size_t(3) * ldim, 0.3f);
  const auto o1 = dit.forward_latent(ctx, ops, z, llm, 2, 2, 0.5f);
  const auto o2 = dit.forward_latent(ctx, ops, z, llm, 2, 2, 0.5f);
  check_finite_and_det("ideogram4_vk e2e deterministic", o1, o2, z.size());
}

void test_h3_w4a4_e2e(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int d = 64, inner = 64, hd = 32, ffn = 64, vin = 16, tdim = 32, cdim = 8, crows = 17, gs = 64, rank = 8;
  std::vector<std::vector<BF16>> keep_b;
  std::vector<std::vector<float>> keep_f;
  std::vector<std::vector<std::uint8_t>> keep_u8;
  std::vector<std::vector<FP16>> keep_f16;
  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push_b = [&](std::string name, std::vector<std::int64_t> shape, float s = 0.1f) {
    std::size_t n = 1;
    for (auto x : shape) n *= std::size_t(x);
    keep_b.push_back(rand_bf16(rng, n, s));
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(keep_b.back().data()),
                        n * 2, 0}});
  };
  auto push_f = [&](std::string name, std::vector<std::int64_t> shape, float s = 0.1f) {
    std::size_t n = 1;
    for (auto x : shape) n *= std::size_t(x);
    keep_f.push_back(rand_f32(rng, n, s));
    entries.push_back({std::move(name),
                       {tela::Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(keep_f.back().data()),
                        n * 4, 0}});
  };
  auto push_w4 = [&](const std::string& stem, int out_n, int in_k) {
    std::vector<std::uint8_t> qw(std::size_t(out_n) * (in_k / 2), 0x21u);
    std::vector<FP16> ws(std::size_t(out_n) * (in_k / gs), float_to_fp16(0.05f));
    std::vector<BF16> sm(std::size_t(in_k), float_to_bf16(1.0f));
    keep_u8.push_back(std::move(qw));
    keep_f16.push_back(std::move(ws));
    keep_b.push_back(std::move(sm));
    entries.push_back({stem + ".q_weight",
                       {tela::Dtype::u8, {out_n, in_k / 2}, reinterpret_cast<const std::byte*>(keep_u8.back().data()),
                        keep_u8.back().size(), 0}});
    entries.push_back({stem + ".w_scale",
                       {tela::Dtype::f16, {out_n, in_k / gs},
                        reinterpret_cast<const std::byte*>(keep_f16.back().data()), keep_f16.back().size() * 2, 0}});
    entries.push_back({stem + ".smooth_scale",
                       {tela::Dtype::bf16, {in_k}, reinterpret_cast<const std::byte*>(keep_b.back().data()),
                        keep_b.back().size() * 2, 0}});
    push_b(stem + ".lora_down", {rank, in_k}, 0.05f);
    push_b(stem + ".lora_up", {out_n, rank}, 0.05f);
  };
  const std::string dm = "model.diffusion_model.";
  push_f(dm + "adaln_t_table", {crows, cdim}, 0.2f);
  push_f(dm + "rope.inv_freq", {8}, 0.1f);
  push_b(dm + "video_patch_proj.weight", {d, vin});
  push_f(dm + "video_patch_proj.bias", {d});
  push_b(dm + "condition_proj.weight", {d, tdim});
  push_b(dm + "condition_proj.bias", {d});
  push_b(dm + "final_layer.norm.weight", {d}, 0.5f);
  push_b(dm + "final_layer.adaln_proj.linear.weight", {2 * d, cdim});
  push_b(dm + "final_layer.adaln_proj.linear.bias", {2 * d});
  push_b(dm + "final_layer.video_out.weight", {2 * vin, d});
  push_f(dm + "final_layer.video_out.bias", {2 * vin});
  push_b(dm + "blocks.0.norm1.weight", {d}, 0.5f);
  push_b(dm + "blocks.0.norm2.weight", {d}, 0.5f);
  push_b(dm + "blocks.0.attn.q_norm.weight", {hd}, 0.5f);
  push_b(dm + "blocks.0.attn.k_norm.weight", {hd}, 0.5f);
  push_b(dm + "blocks.0.adaln_proj.linear.weight", {18 * d, cdim});
  push_b(dm + "blocks.0.adaln_proj.linear.bias", {18 * d});
  push_w4("blocks.0.attn.qkv_proj", 3 * inner, d);
  push_w4("blocks.0.attn.out_proj", d, inner);
  push_w4("blocks.0.mlp.fc1", 2 * ffn, d);
  push_w4("blocks.0.mlp.fc2", d, ffn);

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_h3_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const std::vector<std::pair<std::string, std::string>> meta = {{"format", "tela_w4a4_v1"}, {"group_size", "64"}};
  tela::write_safetensors(tmp, entries, meta);
  const auto dit = tela::h3_vk::Dit::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  check_cond(dit.config().format == tela::vk_nn::WeightFormat::w4a4 && dit.config().pdd_steps == 2,
             "h3_vk config probe mismatch");
  const auto lat = rand_f32(rng, std::size_t(4) * 1 * 4 * 4, 0.3f);
  const auto txt = rand_f32(rng, std::size_t(2) * tdim, 0.3f);
  const auto o1 = dit.forward_latent(ctx, ops, lat, txt, 1, 4, 4, 1.0f, 0);
  const auto o2 = dit.forward_latent(ctx, ops, lat, txt, 1, 4, 4, 1.0f, 0);
  check_finite_and_det("h3_vk w4a4 e2e deterministic", o1, o2, lat.size());
}

}

int main() {
  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_families: Vulkan loader not available (skip)\n");
    return 77;
  }
  if (tela::vk::enumerate_devices().empty()) {
    std::fprintf(stderr, "vk_families: no Vulkan compute devices found (skip)\n");
    return 77;
  }
  tela::vk::Context ctx(0, true);
  tela::vk_ops::Kernels ops(ctx);
  std::mt19937 rng(0xFA3111E5u);
  std::printf("vk_families on %s\n", ctx.info().name.c_str());

  test_layernorm_and_silu(ctx, ops, rng);
  test_rope_3d(ctx, ops, rng);
  test_hadamard_and_w4a4(ctx, ops, rng);
  test_gated_add(ctx, ops, rng);
  test_relayvsr_e2e(ctx, ops, rng);
  test_seedvr2_e2e(ctx, ops, rng);
  test_ideogram4_e2e(ctx, ops, rng);
  test_h3_w4a4_e2e(ctx, ops, rng);

  std::printf("vk_families OK\n");
  return 0;
}

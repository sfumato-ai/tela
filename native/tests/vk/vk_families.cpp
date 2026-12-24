#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "lora/vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/vae_vk.h"
#include "models/h3/vk.h"
#include "models/ideogram4/vae_vk.h"
#include "models/ideogram4/vk.h"
#include "models/relayvsr/flash_vae_vk.h"
#include "models/relayvsr/vk.h"
#include "models/seedvr2/vae_vk.h"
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
  if (scale <= 0.0f) return std::vector<BF16>(n, float_to_bf16(0.0f));
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<BF16> out(n);
  for (BF16& v : out) v = float_to_bf16(dist(rng));
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 1.0f) {
  if (scale <= 0.0f) return std::vector<float>(n, 0.0f);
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

  // Regression (Bug A): LinearW4A4::load must fold 1/smooth_scale into lora_down
  // so that the low-rank branch evaluates (x / smooth_scale) @ lora_down_raw^T @ lora_up^T.
  {
    const auto p = std::filesystem::temp_directory_path() /
                   ("tela_vk_w4a4_smooth_fold_" + std::to_string(tela::os::process_id()) + ".safetensors");
    const std::string stem = "lin";
    std::vector<std::pair<std::string, tela::TensorView>> entries = {
        {stem + ".q_weight", {tela::Dtype::u8, {n, k / 2}, reinterpret_cast<const std::byte*>(qw.data()), qw.size(), 0}},
        {stem + ".w_scale",
         {tela::Dtype::f16, {n, k / gs}, reinterpret_cast<const std::byte*>(wscale.data()), wscale.size() * 2u, 0}},
        {stem + ".smooth_scale",
         {tela::Dtype::bf16, {k}, reinterpret_cast<const std::byte*>(smooth.data()), smooth.size() * 2u, 0}},
        {stem + ".lora_down",
         {tela::Dtype::bf16, {rank, k}, reinterpret_cast<const std::byte*>(lora_down.data()), lora_down.size() * 2u, 0}},
        {stem + ".lora_up",
         {tela::Dtype::bf16, {n, rank}, reinterpret_cast<const std::byte*>(lora_up.data()), lora_up.size() * 2u, 0}},
        {stem + ".bias", {tela::Dtype::bf16, {n}, reinterpret_cast<const std::byte*>(bias.data()), bias.size() * 2u, 0}},
    };
    tela::write_safetensors(p, entries);
    const auto lin = tela::vk_nn::LinearW4A4::load(ctx, tela::Safetensors(p), stem, gs, stem + ".bias");
    std::error_code ec;
    std::filesystem::remove(p, ec);

    const std::size_t al = ctx.info().min_storage_buffer_align;
    tela::vk::Arena arena(ctx, lin.scratch_bytes(m, al) + al * 4u, tela::vk::MemoryUsage::device_local);
    tela::vk::Buffer dout_folded(ctx, std::size_t(m) * n * sizeof(BF16), tela::vk::MemoryUsage::device_local);
    {
      tela::vk::Batch batch(ctx);
      lin.record(batch, ops, arena, tela::vk_ops::whole(dx), tela::vk_ops::whole(dout_folded), m);
      batch.submit();
    }
    std::vector<double> ref_folded(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      std::vector<double> lt(rank, 0.0);
      for (int rk = 0; rk < rank; ++rk) {
        double acc = 0.0;
        for (int c = 0; c < k; ++c) {
          const double xs =
              double(bf16_to_float(x[std::size_t(r) * k + c])) / double(bf16_to_float(smooth[std::size_t(c)]));
          acc += xs * double(bf16_to_float(lora_down[std::size_t(rk) * k + c]));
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
        ref_folded[std::size_t(r) * n + col] = acc;
      }
    }
    check_bf16("LinearW4A4 smooth_scale lora_down fold", download_vec<BF16>(ctx, dout_folded, ref_folded.size()),
               ref_folded, 0.05, 0.008);
  }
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
  push_b(dm + "audio_patch_proj.weight", {d, 32});
  push_f(dm + "audio_patch_proj.bias", {d});
  push_b(dm + "condition_proj.weight", {d, tdim});
  push_b(dm + "condition_proj.bias", {d});
  push_b(dm + "final_layer.norm.weight", {d}, 0.5f);
  push_b(dm + "final_layer.adaln_proj.linear.weight", {2 * d, cdim});
  push_b(dm + "final_layer.adaln_proj.linear.bias", {2 * d});
  push_b(dm + "final_layer.video_out.weight", {2 * vin, d});
  push_f(dm + "final_layer.video_out.bias", {2 * vin});
  push_b(dm + "final_layer.audio_out.weight", {2 * 32, d});
  push_f(dm + "final_layer.audio_out.bias", {2 * 32});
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

  check_cond(dit.config().format == tela::vk_nn::WeightFormat::w4a4 && dit.config().pdd_steps == 2 &&
                 dit.config().has_audio,
             "h3_vk config probe mismatch");
  const auto lat = rand_f32(rng, std::size_t(4) * 1 * 4 * 4, 0.3f);
  const auto txt = rand_f32(rng, std::size_t(2) * tdim, 0.3f);
  const auto o1 = dit.forward_latent(ctx, ops, lat, txt, 1, 4, 4, 1.0f, 0);
  const auto o2 = dit.forward_latent(ctx, ops, lat, txt, 1, 4, 4, 1.0f, 0);
  check_finite_and_det("h3_vk w4a4 e2e deterministic", o1, o2, lat.size());

  const auto alat = rand_f32(rng, std::size_t(32) * 2 * 3, 0.3f);
  const auto av1 = dit.forward_av(ctx, ops, lat, alat, txt, 1, 4, 4, 3, 1.0f, 0);
  const auto av2 = dit.forward_av(ctx, ops, lat, alat, txt, 1, 4, 4, 3, 1.0f, 0);
  check_finite_and_det("h3_vk av video deterministic", av1.video, av2.video, lat.size());
  check_finite_and_det("h3_vk av audio deterministic", av1.audio, av2.audio, alat.size());

  const std::vector<float> pdd_s = {1.0f, 0.75f, 0.0f};
  const auto sig_pdd = tela::h3_vk::build_video_sigmas(pdd_s, 0, 12.0f);
  check_cond(sig_pdd == pdd_s, "build_video_sigmas must use checkpoint pdd_sigmas when steps omitted");
  const auto sig_def = tela::h3_vk::build_video_sigmas({}, 0, 12.0f);
  check_cond(sig_def.size() == 7 && std::abs(sig_def[0] - 1.0f) < 1e-6f && sig_def.back() == 0.0f,
             "build_video_sigmas default 6-step schedule mismatch");
  const auto sig_exp = tela::h3_vk::build_video_sigmas(pdd_s, 4, 12.0f);
  check_cond(sig_exp.size() == 5 && std::abs(sig_exp[0] - 1.0f) < 1e-6f && sig_exp.back() == 0.0f,
             "build_video_sigmas explicit steps mismatch");
  const auto b_single = tela::h3_vk::plan_pdd_blend(pdd_s, 2, 1.0f, 0.75f, 12.0f, 12.0f);
  check_cond(b_single.start == 0 && b_single.count == 1 && std::abs(b_single.weights[0] - 1.0f) < 1e-5f,
             "plan_pdd_blend single bin mismatch");
  const auto b_multi = tela::h3_vk::plan_pdd_blend(pdd_s, 2, 0.90f, 0.60f, 12.0f, 12.0f);
  check_cond(b_multi.start == 0 && b_multi.count == 2 && std::abs(b_multi.weights[0] - 0.5f) < 1e-4f &&
                 std::abs(b_multi.weights[1] - 0.5f) < 1e-4f,
             "plan_pdd_blend multi-bin 50/50 overlap mismatch");
  const auto b_shift = tela::h3_vk::plan_pdd_blend(pdd_s, 2, 1.0f, 0.75f, 12.0f, 3.0f);
  check_cond(b_shift.start == 0 && b_shift.count >= 1, "plan_pdd_blend shifted audio grid mismatch");
  const auto step_b0 = dit.forward_av_step(ctx, ops, lat, alat, txt, 1, 4, 4, 3, 1.0f, 0.92f, 12.0f, 3.0f);
  const auto step_b1 = dit.forward_av_step(ctx, ops, lat, alat, txt, 1, 4, 4, 3, 0.50f, 0.0f, 12.0f, 3.0f);
  const auto step_mix = dit.forward_av_step(ctx, ops, lat, alat, txt, 1, 4, 4, 3, 1.0f, 0.0f, 12.0f, 3.0f);
  check_cond(step_b0.video.size() == lat.size() && step_b1.video.size() == lat.size() &&
                 step_mix.video.size() == lat.size(),
             "forward_av_step video size mismatch");
  for (float v : step_mix.video) check_cond(std::isfinite(v), "forward_av_step non-finite");
  double mix_vs_b0 = 0.0;
  for (std::size_t i = 0; i < lat.size(); ++i) mix_vs_b0 = std::max(mix_vs_b0, std::abs(double(step_mix.video[i] - step_b0.video[i])));
  check_cond(mix_vs_b0 > 1e-4, "forward_av_step multi-bin PDD blend produced no change vs single bin");
  std::printf("  PASS %-34s mix_delta=%.5f\n", "h3_vk pdd sigmas & blend", mix_vs_b0);

  // Regression (Bug B): H3 3D RoPE coordinates must match CUDA layout::spatial_axis & pack::frame_span.
  {
    constexpr int lt = 3, fr = 6, hl = 8, wl = 12, as = 2, at = 4, rhd = 128, nf = 16;
    std::vector<float> inv_f(nf);
    for (int i = 0; i < nf; ++i) inv_f[std::size_t(i)] = std::pow(10000.0f, -float(i) / float(nf));
    const auto cs = tela::h3_vk::build_rope_cs(lt, fr, hl, wl, as, at, rhd, inv_f);
    const int ph = hl / 2, pw = wl / 2;
    const int l_tot = lt + fr * ph * pw + as * at;
    check_cond(cs.size() == std::size_t(l_tot) * 48u * 2u, "build_rope_cs output size mismatch");
    const double ry = double(hl) / std::sqrt(double(hl) * wl);
    const double rx = double(wl) / std::sqrt(double(hl) * wl);
    auto ax_val = [](int i, int n, double ratio) { return (double(i) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0; };
    // Text token 2: pos = {2, 0, 0} -> Y/X cos=1, sin=0.
    const float* txt2 = cs.data() + std::size_t(2) * 96u;
    check_cond(std::abs(txt2[0] - std::cos(2.0f * inv_f[0])) < 1e-5f &&
                   std::abs(txt2[16 * 2] - 1.0f) < 1e-6f && std::abs(txt2[16 * 2 + 1]) < 1e-6f &&
                   std::abs(txt2[32 * 2] - 1.0f) < 1e-6f && std::abs(txt2[32 * 2 + 1]) < 1e-6f,
               "build_rope_cs text token position mismatch");
    // Video token (t=5, py=2, px=4): span_sum = (1+4+4+4+4) * 5/3 = 85/3.
    const int vid_tok = lt + (5 * ph + 2) * pw + 4;
    const float* v5 = cs.data() + std::size_t(vid_tok) * 96u;
    const float exp_t = float(double(lt) + 17.0 * (5.0 / 3.0)) * inv_f[1];
    const float exp_y = float(ax_val(2, ph, ry)) * inv_f[2];
    const float exp_x = float(ax_val(4, pw, rx)) * inv_f[3];
    check_cond(std::abs(v5[1 * 2] - std::cos(exp_t)) < 1e-4f &&
                   std::abs(v5[(16 + 2) * 2] - std::cos(exp_y)) < 1e-4f &&
                   std::abs(v5[(32 + 3) * 2] - std::cos(exp_x)) < 1e-4f,
               "build_rope_cs video spatial_axis/frame_span mismatch");
    // Audio token (pair=1, step=3): pos = {lt + 3, 0, col_at.back()}.
    const int aud_tok = lt + fr * ph * pw + 1 * at + 3;
    const float* a13 = cs.data() + std::size_t(aud_tok) * 96u;
    const float exp_at = float(lt + 3) * inv_f[0];
    const float exp_aw = float(ax_val(pw - 1, pw, rx)) * inv_f[0];
    check_cond(std::abs(a13[0] - std::cos(exp_at)) < 1e-4f && std::abs(a13[16 * 2] - 1.0f) < 1e-6f &&
                   std::abs(a13[32 * 2] - std::cos(exp_aw)) < 1e-4f,
               "build_rope_cs audio position mismatch");

    // Global --window-rope invariants: time_span, overlap frame alignment, unshifted sheets, shifted guides/targets.
    check_cond(std::abs(tela::h3_vk::time_span(0) - 0.0) < 1e-12 &&
                   std::abs(tela::h3_vk::time_span(1) - (5.0 / 3.0)) < 1e-12 &&
                   std::abs(tela::h3_vk::time_span(5) - (85.0 / 3.0)) < 1e-12 &&
                   std::abs(tela::h3_vk::time_span(15) - 85.0) < 1e-12,
               "h3_vk::time_span mismatch");
    const std::vector<tela::h3_vk::VideoRefLatent> r_vrefs = {
        {{}, 1, 4, 4, 1.0f, true},
        {{}, 2, 4, 4, 1.0f, false},
    };
    const std::vector<tela::h3_vk::AudioRefLatent> r_arefs = {{{}, 3, 1.0f}};
    const double shift5 = tela::h3_vk::time_span(5);
    const auto cs_w0 = tela::h3_vk::build_rope_cs(lt, fr, hl, wl, as, at, rhd, inv_f, 0.0, r_vrefs, r_arefs);
    const auto cs_w1 = tela::h3_vk::build_rope_cs(lt, fr, hl, wl, as, at, rhd, inv_f, shift5, r_vrefs, r_arefs);
    check_cond(cs_w0.size() == cs_w1.size(), "global window rope size mismatch");
    const int tgt_t5_tok = lt + 5 * ph * pw;
    const int tgt_t0_tok = lt;
    for (int j = 0; j < 96; ++j) {
      check_cond(std::abs(cs_w0[std::size_t(tgt_t5_tok) * 96u + j] - cs_w1[std::size_t(tgt_t0_tok) * 96u + j]) < 1e-4f,
                 "global window RoPE overlap temporal coordinate mismatch (w0[t=5] != w1[t=0])");
    }
    const int sheet_tok = lt + fr * ph * pw;
    for (int j = 0; j < 96; ++j) {
      check_cond(std::abs(cs_w0[std::size_t(sheet_tok) * 96u + j] - cs_w1[std::size_t(sheet_tok) * 96u + j]) < 1e-6f,
                 "global window RoPE must keep sheet ref pinned at l_text");
    }
    const int guide_tok = sheet_tok + 1 * (4 / 2) * (4 / 2);
    const float exp_guide_t1 = float(double(lt) + 1.0 + shift5) * inv_f[1];
    check_cond(std::abs(cs_w1[std::size_t(guide_tok) * 96u + 1 * 2] - std::cos(exp_guide_t1)) < 1e-4f,
               "global window RoPE must shift non-sheet video ref by time_origin");
    std::printf("  PASS %-34s rows=%d pairs=48\n", "h3_vk 3D RoPE coords", l_tot);
  }

  // Regression (Bug C): Perturbing modality-1 (text) and modality-2 (audio) AdaLN slots must
  // affect outputs even when modality-0 (video) AdaLN parameters are unchanged.
  {
    const std::string adaln_b_key = dm + "blocks.0.adaln_proj.linear.bias";
    auto entries_m = entries;
    std::vector<BF16> adaln_b_mod(std::size_t(18 * d));
    for (const auto& [k, tv] : entries_m) {
      if (k == adaln_b_key) {
        std::memcpy(adaln_b_mod.data(), tv.data, adaln_b_mod.size() * sizeof(BF16));
      }
    }
    for (int i = 6 * d; i < 18 * d; ++i) {
      const float v = bf16_to_float(adaln_b_mod[std::size_t(i)]) + 1.5f;
      adaln_b_mod[std::size_t(i)] = float_to_bf16(v);
    }
    for (auto& [k, tv] : entries_m) {
      if (k == adaln_b_key) tv.data = reinterpret_cast<const std::byte*>(adaln_b_mod.data());
    }
    const auto tmp_m = std::filesystem::temp_directory_path() /
                       ("tela_vk_h3_mod_" + std::to_string(tela::os::process_id()) + ".safetensors");
    tela::write_safetensors(tmp_m, entries_m, meta);
    const auto dit_m = tela::h3_vk::Dit::load(ctx, tmp_m);
    std::filesystem::remove(tmp_m, ec);

    const auto av_mod = dit_m.forward_av_step(ctx, ops, lat, alat, txt, 1, 4, 4, 3, 1.0f, 0.92f, 12.0f, 3.0f);
    double dv = 0.0, da = 0.0;
    for (std::size_t i = 0; i < lat.size(); ++i) dv = std::max(dv, std::abs(double(av_mod.video[i] - step_b0.video[i])));
    for (std::size_t i = 0; i < alat.size(); ++i) da = std::max(da, std::abs(double(av_mod.audio[i] - step_b0.audio[i])));
    check_cond(dv > 1e-4 && da > 1e-4, "3-modality AdaLN text/audio slots had no effect on output");
    std::printf("  PASS %-34s dv=%.5f da=%.5f\n", "h3_vk 3-modality AdaLN", dv, da);

    // Regression: vision-tagged rows (tag=0) in text_tags must route through modality-0 (video)
    // instead of modality-1 (text), and video_refs must use visual_aug clean timestep + ref RoPE.
    const std::vector<std::uint8_t> tags_text = {1u, 1u};
    const std::vector<std::uint8_t> tags_vis = {1u, 0u};
    tela::h3_vk::ForwardOptions fo_txt{};
    fo_txt.text_tags = tags_text;
    tela::h3_vk::ForwardOptions fo_vis{};
    fo_vis.text_tags = tags_vis;
    const auto out_t = dit_m.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_txt);
    const auto out_v = dit_m.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_vis);
    double dtag = 0.0;
    for (std::size_t i = 0; i < lat.size(); ++i) dtag = std::max(dtag, std::abs(double(out_v.video[i] - out_t.video[i])));
    check_cond(dtag > 1e-4, "h3_vk text_tags=0 vision modality routing had no effect");

    const std::vector<tela::h3_vk::VideoRefLatent> vrefs = {{rand_f32(rng, lat.size(), 0.5f), 1, 4, 4, 1.0f}};
    tela::h3_vk::ForwardOptions fo_clean{};
    fo_clean.video_refs = vrefs;
    fo_clean.visual_aug = 0.999f;
    tela::h3_vk::ForwardOptions fo_noisy{};
    fo_noisy.video_refs = vrefs;
    fo_noisy.visual_aug = 0.0f;
    const auto ref_clean = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_clean);
    const auto ref_noisy = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_noisy);
    double dref_t = 0.0, dref_base = 0.0;
    for (std::size_t i = 0; i < lat.size(); ++i) {
      dref_t = std::max(dref_t, std::abs(double(ref_clean.video[i] - ref_noisy.video[i])));
      dref_base = std::max(dref_base, std::abs(double(ref_clean.video[i] - o1[i])));
    }
    check_cond(dref_t > 1e-4, "h3_vk video_refs visual_aug clean AdaLN timestep had no effect");
    check_cond(dref_base > 1e-4, "h3_vk video_refs did not couple into target output");

    tela::h3_vk::ForwardOptions fo_local{};
    fo_local.rope_time_offset = 0.0;
    std::vector<std::pair<int, int>> block_ticks;
    fo_local.on_block = [](void* raw, int blk, int blks) {
      static_cast<std::vector<std::pair<int, int>>*>(raw)->emplace_back(blk, blks);
    };
    fo_local.on_block_ctx = &block_ticks;
    tela::h3_vk::ForwardOptions fo_global{};
    fo_global.rope_time_offset = tela::h3_vk::time_span(15);
    const auto out_rl0 = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_local);
    check_cond(!block_ticks.empty() && block_ticks.back() == std::pair<int, int>{dit.loaded_blocks(), dit.loaded_blocks()},
               "h3_vk ForwardOptions::on_block must report final block completion");
    fo_local.on_block = nullptr;
    fo_local.on_block_ctx = nullptr;
    const auto out_rg = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_global);
    const auto out_rl1 = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_local);
    double drope = 0.0, drevert = 0.0;
    for (std::size_t i = 0; i < lat.size(); ++i) {
      drope = std::max(drope, std::abs(double(out_rg.video[i] - out_rl0.video[i])));
      drevert = std::max(drevert, std::abs(double(out_rl1.video[i] - out_rl0.video[i])));
    }
    check_cond(drope > 1e-4, "h3_vk rope_time_offset (global window RoPE) had no effect on Dit output");
    check_cond(drevert == 0.0, "h3_vk rope_time_offset cache failed to restore bit-exact local RoPE output");

    const std::vector<tela::h3_vk::VideoRefLatent> vref_sheet = {{vrefs[0].latent_cthw, 1, 4, 4, 1.0f, true}};
    const std::vector<tela::h3_vk::VideoRefLatent> vref_non_sheet = {{vrefs[0].latent_cthw, 1, 4, 4, 1.0f, false}};
    tela::h3_vk::ForwardOptions fo_gs = fo_global;
    fo_gs.video_refs = vref_sheet;
    tela::h3_vk::ForwardOptions fo_gn = fo_global;
    fo_gn.video_refs = vref_non_sheet;
    const auto out_gs = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_gs);
    const auto out_gn = dit.forward_av_step(ctx, ops, lat, {}, txt, 1, 4, 4, 0, 1.0f, 0.92f, 12.0f, 3.0f, fo_gn);
    double dsheet = 0.0;
    for (std::size_t i = 0; i < lat.size(); ++i) {
      dsheet = std::max(dsheet, std::abs(double(out_gs.video[i] - out_gn.video[i])));
    }
    check_cond(dsheet > 1e-4, "h3_vk global window RoPE did not distinguish sheet vs non-sheet ref RoPE");
    std::printf("  PASS %-34s dtag=%.5f dref_t=%.5f dref=%.5f drope=%.5f dsheet=%.5f\n",
                "h3_vk ref AdaLN+tags+RoPE", dtag, dref_t, dref_base, drope, dsheet);
  }
  double av_vdiff = 0.0;
  for (std::size_t i = 0; i < o1.size(); ++i) av_vdiff = std::max(av_vdiff, std::abs(double(av1.video[i] - o1[i])));
  check_cond(av_vdiff > 1e-4, "h3_vk av audio tokens did not couple into joint attention");
  std::printf("  PASS %-34s max_delta=%.5f\n", "h3_vk av joint coupling", av_vdiff);

  std::vector<BF16> ldn = rand_bf16(rng, std::size_t(4) * inner, 0.25f);
  std::vector<BF16> lup = rand_bf16(rng, std::size_t(d) * 4, 0.25f);
  std::vector<std::pair<std::string, tela::TensorView>> lentries = {
      {"diffusion_model.blocks.0.attn.out_proj.lora_down.weight",
       {tela::Dtype::bf16, {4, inner}, reinterpret_cast<const std::byte*>(ldn.data()), ldn.size() * 2, 0}},
      {"diffusion_model.blocks.0.attn.out_proj.lora_up.weight",
       {tela::Dtype::bf16, {d, 4}, reinterpret_cast<const std::byte*>(lup.data()), lup.size() * 2, 0}},
  };
  const auto ltmp = std::filesystem::temp_directory_path() /
                    ("tela_vk_h3_lora_" + std::to_string(tela::os::process_id()) + ".safetensors");
  tela::write_safetensors(tmp, entries, meta);
  tela::write_safetensors(ltmp, lentries);
  const auto lstack = tela::vk_lora::Stack::load({{ltmp, 1.5f, tela::vk_lora::ApplyMode::fold}});
  const auto dit_lora = tela::h3_vk::Dit::load(ctx, tmp, -1, &lstack);
  std::filesystem::remove(tmp, ec);
  std::filesystem::remove(ltmp, ec);
  const auto ol1 = dit_lora.forward_latent(ctx, ops, lat, txt, 1, 4, 4, 1.0f, 0);
  const auto ol2 = dit_lora.forward_latent(ctx, ops, lat, txt, 1, 4, 4, 1.0f, 0);
  check_finite_and_det("h3_vk w4a4+lora branch", ol1, ol2, lat.size());
  double max_diff = 0.0;
  for (std::size_t i = 0; i < o1.size(); ++i) max_diff = std::max(max_diff, std::abs(double(ol1[i] - o1[i])));
  check_cond(max_diff > 1e-4, "h3_vk w4a4+lora produced no change");
  std::printf("  PASS %-34s max_delta=%.5f\n", "h3_vk w4a4+lora delta", max_diff);
}

void test_audio_vae_vk(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int streams = 2, rows = 7, in_c = 4, out_c = 6, taps = 3, stride = 2;
  const auto x = rand_f32(rng, std::size_t(streams) * rows * in_c, 0.5f);
  const auto w_t = rand_f32(rng, std::size_t(in_c) * out_c * taps, 0.3f);
  const auto b = rand_f32(rng, out_c, 0.1f);
  const auto dx = upload_vec(ctx, x), dw = upload_vec(ctx, w_t), db = upload_vec(ctx, b);
  const int out_rows = rows * stride;
  tela::vk::Buffer dout(ctx, std::size_t(streams) * out_rows * out_c * sizeof(float),
                        tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch bat(ctx);
    const auto bb = tela::vk_ops::whole(db);
    ops.record_conv1d_f32(bat, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dout),
                          {streams, rows, in_c, out_rows, out_c, taps, stride, 1, 1, 1, false});
    bat.submit();
  }
  std::vector<double> tref(std::size_t(streams) * out_rows * out_c, 0.0);
  for (int s = 0; s < streams; ++s) {
    for (int t = 0; t < out_rows; ++t) {
      for (int oc = 0; oc < out_c; ++oc) {
        double acc = b[std::size_t(oc)];
        for (int k = 0; k < taps; ++k) {
          const int num = t + 1 - k;
          if (num >= 0 && (num % stride) == 0) {
            const int ti = num / stride;
            if (ti < rows) {
              for (int ic = 0; ic < in_c; ++ic) {
                acc += double(x[(std::size_t(s) * rows + ti) * in_c + ic]) *
                       double(w_t[(std::size_t(ic) * out_c + oc) * taps + k]);
              }
            }
          }
        }
        tref[(std::size_t(s) * out_rows + t) * out_c + oc] = acc;
      }
    }
  }
  check_f32("conv1d_f32 transpose vs fp64", download_vec<float>(ctx, dout, tref.size()), tref, 1e-5, 1e-6);

  const auto sx = rand_f32(rng, std::size_t(streams) * 8 * 4, 0.5f);
  const auto uf = rand_f32(rng, 12, 0.2f);
  const auto df = rand_f32(rng, 12, 0.2f);
  const auto al = rand_f32(rng, 4, 0.3f);
  const auto ib = rand_f32(rng, 4, 0.3f);
  std::vector<float> al_e(4), ib_e(4);
  for (int c = 0; c < 4; ++c) {
    al_e[std::size_t(c)] = std::exp(al[std::size_t(c)]);
    ib_e[std::size_t(c)] = 1.0f / (std::exp(ib[std::size_t(c)]) + 1e-9f);
  }
  const auto dsx = upload_vec(ctx, sx), duf = upload_vec(ctx, uf), ddf = upload_vec(ctx, df);
  const auto dal = upload_vec(ctx, al_e), dib = upload_vec(ctx, ib_e);
  tela::vk::Buffer dsy(ctx, sx.size() * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch bat(ctx);
    ops.record_alias_free_snake_f32(bat, tela::vk_ops::whole(dsx), tela::vk_ops::whole(duf), tela::vk_ops::whole(ddf),
                                    tela::vk_ops::whole(dal), tela::vk_ops::whole(dib), tela::vk_ops::whole(dsy),
                                    streams, 8, 4);
    bat.submit();
  }
  std::vector<double> sref(sx.size(), 0.0);
  for (int s = 0; s < streams; ++s) {
    for (int q = 0; q < 8; ++q) {
      for (int c = 0; c < 4; ++c) {
        double sum = 0.0;
        for (int f = 0; f < 12; ++f) {
          const int u = std::clamp(2 * q - 5 + f, 0, 15);
          const int qi = u >> 1;
          double up = 0.0;
          if ((u & 1) == 0) {
            for (int k = 0; k < 6; ++k) {
              const int fi = 2 * k + 1;
              const int rr = std::clamp(qi + (5 - fi) / 2, 0, 7);
              up += double(sx[(std::size_t(s) * 8 + rr) * 4 + c]) * double(uf[std::size_t(fi)]);
            }
          } else {
            for (int k = 0; k < 6; ++k) {
              const int fi = 2 * k;
              const int rr = std::clamp(qi + 3 - k, 0, 7);
              up += double(sx[(std::size_t(s) * 8 + rr) * 4 + c]) * double(uf[std::size_t(fi)]);
            }
          }
          const double v = up * 2.0;
          const double sn = std::sin(double(al_e[std::size_t(c)]) * v);
          sum += (v + sn * sn * double(ib_e[std::size_t(c)])) * double(df[std::size_t(f)]);
        }
        sref[(std::size_t(s) * 8 + q) * 4 + c] = sum;
      }
    }
  }
  check_f32("alias_free_snake_f32 vs fp64", download_vec<float>(ctx, dsy, sref.size()), sref, 1e-5, 1e-6);

  std::vector<std::vector<float>> keep;
  std::vector<std::pair<std::string, tela::TensorView>> e;
  auto push_f = [&](std::string name, std::vector<std::int64_t> sh, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : sh) n *= std::size_t(d);
    keep.push_back(rand_f32(rng, n, s));
    e.push_back({std::move(name),
                 {tela::Dtype::f32, std::move(sh), reinterpret_cast<const std::byte*>(keep.back().data()), n * 4, 0}});
  };
  constexpr int lc = 4, pre_h = 8, ch0 = 8, ch1 = 4;
  push_f("latents_mean", {lc}, 0.05f);
  keep.push_back(std::vector<float>(lc, 1.0f));
  e.push_back({"latents_std",
               {tela::Dtype::f32, {lc}, reinterpret_cast<const std::byte*>(keep.back().data()), lc * 4, 0}});
  push_f("dec_in_proj.weight", {pre_h, lc, 1});
  push_f("dec_in_proj.bias", {pre_h}, 0.02f);
  push_f("decoder.conv_pre.weight", {ch0, pre_h, 3});
  push_f("decoder.conv_pre.bias", {ch0}, 0.02f);
  push_f("decoder.ups.0.0.weight", {ch0, ch1, 4});
  push_f("decoder.ups.0.0.bias", {ch1}, 0.02f);
  auto push_act = [&](const std::string& pfx, int c) {
    push_f(pfx + ".act.alpha", {c}, 0.1f);
    push_f(pfx + ".act.beta", {c}, 0.1f);
    push_f(pfx + ".upsample.filter", {1, 1, 12}, 0.05f);
    push_f(pfx + ".downsample.lowpass.filter", {1, 1, 12}, 0.05f);
  };
  for (int j = 0; j < 3; ++j) {
    const std::string rb = "decoder.resblocks." + std::to_string(j);
    for (int a = 0; a < 6; ++a) push_act(rb + ".activations." + std::to_string(a), ch1);
    for (int m = 0; m < 3; ++m) {
      push_f(rb + ".convs1." + std::to_string(m) + ".weight", {ch1, ch1, 3});
      push_f(rb + ".convs1." + std::to_string(m) + ".bias", {ch1}, 0.01f);
      push_f(rb + ".convs2." + std::to_string(m) + ".weight", {ch1, ch1, 3});
      push_f(rb + ".convs2." + std::to_string(m) + ".bias", {ch1}, 0.01f);
    }
  }
  push_act("decoder.activation_post", ch1);
  push_f("decoder.conv_post.weight", {1, ch1, 7});

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_avae_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const auto wav_tmp = std::filesystem::temp_directory_path() /
                       ("tela_vk_avae_" + std::to_string(tela::os::process_id()) + ".wav");
  const std::vector<std::pair<std::string, std::string>> meta = {{"up_rates", "2"}};
  tela::write_safetensors(tmp, e, meta);
  const auto dec = tela::h3_audio_vae_vk::Decoder::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto lat = rand_f32(rng, std::size_t(lc) * 2 * 5, 0.3f);
  const auto pcm1 = dec.decode_pcm(ctx, ops, lat, 5);
  const auto pcm2 = dec.decode_pcm(ctx, ops, lat, 5);
  check_finite_and_det("h3_audio_vae_vk e2e deterministic", pcm1, pcm2, std::size_t(5 * 2 * 2));
  for (float v : pcm1) check_cond(v >= -1.0f && v <= 1.0f, "h3_audio_vae_vk pcm out of [-1, 1]");
  tela::h3_audio_vae_vk::write_wav_i16(wav_tmp, pcm1.data(), 5 * 2, 2, 32000);
  const auto fsz = std::filesystem::file_size(wav_tmp, ec);
  std::filesystem::remove(wav_tmp, ec);
  check_cond(!ec && fsz == 44u + pcm1.size() * 2u, "write_wav_i16 unexpected file size");
  std::printf("  PASS %-34s bytes=%zu\n", "write_wav_i16 RIFF/PCM16", std::size_t(fsz));
}

void test_convrot_and_h3_video_vae(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int rows = 3, cols = 256;
  const auto x = rand_bf16(rng, std::size_t(rows) * cols, 0.8f);
  const auto dx = upload_vec(ctx, x);
  tela::vk::Buffer dy(ctx, x.size() * 2u, tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer dz(ctx, x.size() * 2u, tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch b(ctx);
    ops.record_convrot256_bf16(b, tela::vk_ops::whole(dx), tela::vk_ops::whole(dy), rows, cols);
    b.barrier();
    ops.record_convrot256_bf16(b, tela::vk_ops::whole(dy), tela::vk_ops::whole(dz), rows, cols);
    b.submit();
  }
  auto h4 = [](double& a, double& b, double& c, double& d) {
    const double s = (a + b) + (c + d);
    const double na = s - 2.0 * d, nb = s - 2.0 * c, nc = s - 2.0 * b, nd = s - 2.0 * a;
    a = na;
    b = nb;
    c = nc;
    d = nd;
  };
  std::vector<double> ref(x.size()), xref(x.size());
  for (int r = 0; r < rows; ++r) {
    double g[256];
    for (int i = 0; i < 256; ++i) {
      g[i] = double(bf16_to_float(x[std::size_t(r) * 256 + i]));
      xref[std::size_t(r) * 256 + i] = g[i];
    }
    for (int k = 0; k < 64; ++k) h4(g[k], g[k + 64], g[k + 128], g[k + 192]);
    for (int k = 0; k < 64; ++k) {
      const int b0 = (k / 16) * 64 + (k % 16);
      h4(g[b0], g[b0 + 32], g[b0 + 16], g[b0 + 48]);
    }
    for (int k = 0; k < 64; ++k) {
      const int b0 = (k / 4) * 16 + (k % 4);
      h4(g[b0], g[b0 + 4], g[b0 + 8], g[b0 + 12]);
    }
    for (int k = 0; k < 64; ++k) {
      const int b0 = k * 4;
      h4(g[b0], g[b0 + 1], g[b0 + 2], g[b0 + 3]);
    }
    for (int i = 0; i < 256; ++i) ref[std::size_t(r) * 256 + i] = g[i] * 0.0625;
  }
  check_bf16("convrot256_bf16 vs fp64", download_vec<BF16>(ctx, dy, ref.size()), ref, 0.02, 0.005);
  check_bf16("convrot256_bf16 involution", download_vec<BF16>(ctx, dz, xref.size()), xref, 0.03, 0.01);

  check_cond(tela::h3_vae_vk::VideoDecoder::output_frames(1) == 1, "output_frames(1) != 1");
  check_cond(tela::h3_vae_vk::VideoDecoder::output_frames(5) == 17, "output_frames(5) != 17");

  constexpr int lc = 4, d = 256, ff = 256, ps = 4, rt = 4, pdim = 3 * rt * ps * ps;
  std::vector<std::vector<float>> kf;
  std::vector<std::vector<std::int8_t>> ki8;
  std::vector<std::vector<std::uint8_t>> ku8;
  std::vector<std::pair<std::string, tela::TensorView>> e;
  auto push_f = [&](std::string name, std::vector<std::int64_t> sh, float s = 0.1f) {
    std::size_t n = 1;
    for (auto x : sh) n *= std::size_t(x);
    kf.push_back(rand_f32(rng, n, s));
    e.push_back({std::move(name),
                 {tela::Dtype::f32, std::move(sh), reinterpret_cast<const std::byte*>(kf.back().data()), n * 4, 0}});
  };
  auto push_i8 = [&](const std::string& stem, int out_n, int in_k) {
    std::uniform_int_distribution<int> id(-64, 64);
    std::vector<std::int8_t> w(std::size_t(out_n) * in_k);
    for (auto& v : w) v = static_cast<std::int8_t>(id(rng));
    ki8.push_back(std::move(w));
    e.push_back({stem + ".weight",
                 {tela::Dtype::i8, {out_n, in_k}, reinterpret_cast<const std::byte*>(ki8.back().data()),
                  ki8.back().size(), 0}});
    kf.push_back(std::vector<float>(std::size_t(out_n), 0.005f));
    e.push_back({stem + ".weight_scale",
                 {tela::Dtype::f32, {out_n, 1}, reinterpret_cast<const std::byte*>(kf.back().data()),
                  kf.back().size() * 4, 0}});
    push_f(stem + ".bias", {out_n}, 0.02f);
    const std::string cq = "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}";
    ku8.emplace_back(cq.begin(), cq.end());
    e.push_back({stem + ".comfy_quant",
                 {tela::Dtype::u8, {static_cast<std::int64_t>(ku8.back().size())},
                  reinterpret_cast<const std::byte*>(ku8.back().data()), ku8.back().size(), 0}});
  };
  push_f("latents_mean", {lc}, 0.0f);
  kf.push_back(std::vector<float>(lc, 1.0f));
  e.push_back({"latents_std",
               {tela::Dtype::f32, {lc}, reinterpret_cast<const std::byte*>(kf.back().data()), lc * 4, 0}});
  push_f("post_quant_conv.weight", {lc, lc, 1, 1, 1}, 0.1f);
  push_f("post_quant_conv.bias", {lc}, 0.0f);
  push_f("decoder.x_embedder.weight", {d, lc}, 0.1f);
  push_f("decoder.x_embedder.bias", {d}, 0.02f);
  push_f("decoder.register_tokens", {1, 4, d}, 0.1f);
  push_f("decoder.mask_token", {1, 1, d}, 0.0f);
  push_f("decoder.norm_out.weight", {d}, 0.5f);
  push_f("decoder.norm_out.bias", {d}, 0.0f);
  push_f("decoder.proj_out.weight", {pdim, d}, 0.05f);
  push_f("decoder.proj_out.bias", {pdim}, 0.0f);
  push_f("decoder.transformer_blocks.0.norm1.weight", {d}, 0.5f);
  push_f("decoder.transformer_blocks.0.scale1", {d}, 0.5f);
  push_f("decoder.transformer_blocks.0.norm2.weight", {d}, 0.5f);
  push_f("decoder.transformer_blocks.0.scale2", {d}, 0.5f);
  push_i8("decoder.transformer_blocks.0.attn.to_qkv", 3 * d, d);
  push_i8("decoder.transformer_blocks.0.attn.to_out", d, d);
  push_i8("decoder.transformer_blocks.0.ff.w1", 2 * ff, d);
  push_i8("decoder.transformer_blocks.0.ff.w2", d, ff);

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_vvae_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const std::vector<std::pair<std::string, std::string>> meta = {{"patch_size", "4"}, {"ratio_t", "4"},
                                                                 {"head_dim", "64"}};
  tela::write_safetensors(tmp, e, meta);
  const auto vdec = tela::h3_vae_vk::VideoDecoder::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  check_cond(vdec.config().is_int8 && vdec.config().convrot && vdec.config().rope_pairs == 24,
             "h3_vae_vk VideoDecoder config mismatch");
  const auto lat = rand_f32(rng, std::size_t(lc) * 5 * 2 * 2, 0.5f);
  const auto rgb1 = vdec.decode_rgb24(ctx, ops, lat, 5, 2, 2);
  const auto rgb2 = vdec.decode_rgb24(ctx, ops, lat, 5, 2, 2);
  check_cond(rgb1.size() == std::size_t(17) * (2 * ps) * (2 * ps) * 3u && rgb1 == rgb2,
             "h3_vae_vk VideoDecoder output mismatch");
  std::printf("  PASS %-34s frames=17 rgb=%zux3\n", "h3_vae_vk VideoDecoder i8+convrot", rgb1.size() / 3u);
}

void test_attn_spark(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int q_len = 192, kv_len = 192, qh = 4, kvh = 2, hd = 32;
  const auto q = rand_bf16(rng, std::size_t(q_len) * qh * hd, 0.8f);
  const auto k = rand_bf16(rng, std::size_t(kv_len) * kvh * hd, 0.8f);
  const auto v = rand_bf16(rng, std::size_t(kv_len) * kvh * hd, 0.8f);
  const auto dq = upload_vec(ctx, q), dk = upload_vec(ctx, k), dv = upload_vec(ctx, v);
  tela::vk::Buffer d_dense(ctx, q.size() * 2u, tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer d_spark(ctx, q.size() * 2u, tela::vk::MemoryUsage::device_local);

  for (bool causal : {false, true}) {
    const tela::vk_ops::AttnParams ap{q_len, kv_len, qh, kvh, hd, 0.0f, causal};
    {
      tela::vk::Batch b(ctx);
      ops.record_attn_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(d_dense), ap);
      b.submit();
    }
    const auto dense_h = download_vec<BF16>(ctx, d_dense, q.size());
    std::vector<double> dense_ref(dense_h.size());
    for (std::size_t i = 0; i < dense_h.size(); ++i) dense_ref[i] = double(bf16_to_float(dense_h[i]));

    tela::vk_ops::SparkParams bypass{true, 0.0f, 512, 0.35f, 1.0f, true};
    {
      tela::vk::Batch b(ctx);
      ops.record_attn_spark_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                 tela::vk_ops::whole(d_spark), ap, bypass);
      b.submit();
    }
    check_bf16(causal ? "attn_spark min_rows bypass causal" : "attn_spark min_rows bypass",
               download_vec<BF16>(ctx, d_spark, q.size()), dense_ref, 0.0, 0.0);

    tela::vk_ops::SparkParams all_tiles{true, 0.0f, 0, 0.99f, 1.0f, true};
    {
      tela::vk::Batch b(ctx);
      ops.record_attn_spark_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                 tela::vk_ops::whole(d_spark), ap, all_tiles);
      b.submit();
    }
    check_bf16(causal ? "attn_spark full-tile parity causal" : "attn_spark full-tile parity",
               download_vec<BF16>(ctx, d_spark, q.size()), dense_ref, 0.025, 0.005);

    tela::vk_ops::SparkParams sparse{true, 0.0f, 0, 0.34f, 1.0f, true};
    {
      tela::vk::Batch b(ctx);
      ops.record_attn_spark_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                 tela::vk_ops::whole(d_spark), ap, sparse);
      b.submit();
    }
    const auto sp_h = download_vec<BF16>(ctx, d_spark, q.size());
    double max_delta = 0.0;
    for (std::size_t i = 0; i < sp_h.size(); ++i) {
      const float sv = bf16_to_float(sp_h[i]);
      check_cond(std::isfinite(sv), "attn_spark sparse produced NaN/Inf");
      max_delta = std::max(max_delta, std::abs(double(sv) - dense_ref[i]));
    }
    check_cond(max_delta > 1e-4, "attn_spark sparse did not prune any tile");
    std::printf("  PASS %-34s max_delta=%.5f\n",
                causal ? "attn_spark sparse routed causal" : "attn_spark sparse routed", max_delta);
  }
}

void test_lora_vk(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  const auto s1 = tela::vk_lora::parse_spec("foo/bar.safetensors:0.75:branch");
  check_cond(s1.path == std::filesystem::path("foo/bar.safetensors") && std::abs(s1.strength - 0.75f) < 1e-6f &&
                 s1.apply == tela::vk_lora::ApplyMode::branch,
             "parse_spec branch failed");
  const auto s2 = tela::vk_lora::parse_spec("baz.safetensors");
  check_cond(s2.strength == 1.0f && s2.apply == tela::vk_lora::ApplyMode::fold, "parse_spec defaults failed");
  bool threw = false;
  try {
    (void)tela::vk_lora::parse_spec("bad.safetensors:1.0:bogus");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_cond(threw, "parse_spec invalid mode did not throw");

  constexpr int m = 4, n = 32, k = 48, r = 8;
  const auto x = rand_bf16(rng, std::size_t(m) * k, 0.5f);
  const auto w = rand_bf16(rng, std::size_t(n) * k, 0.3f);
  const auto dn = rand_bf16(rng, std::size_t(r) * k, 0.2f);
  const auto up = rand_bf16(rng, std::size_t(n) * r, 0.2f);
  const float alpha = 16.0f;
  const float strength = 0.5f;
  const float scale = strength * (alpha / float(r));

  const auto w_tmp = std::filesystem::temp_directory_path() /
                     ("tela_vk_lora_w_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const auto l_tmp = std::filesystem::temp_directory_path() /
                     ("tela_vk_lora_a_" + std::to_string(tela::os::process_id()) + ".safetensors");
  const std::vector<std::pair<std::string, tela::TensorView>> w_entries = {
      {"model.diffusion_model.blk.proj.weight",
       {tela::Dtype::bf16, {n, k}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2, 0}},
  };
  const std::vector<std::pair<std::string, tela::TensorView>> l_entries = {
      {"transformer.blk.proj.lora_A.weight",
       {tela::Dtype::bf16, {r, k}, reinterpret_cast<const std::byte*>(dn.data()), dn.size() * 2, 0}},
      {"transformer.blk.proj.lora_B.weight",
       {tela::Dtype::bf16, {n, r}, reinterpret_cast<const std::byte*>(up.data()), up.size() * 2, 0}},
      {"transformer.blk.proj.alpha",
       {tela::Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&alpha), 4, 0}},
  };
  tela::write_safetensors(w_tmp, w_entries);
  tela::write_safetensors(l_tmp, l_entries);

  const auto fold_stack = tela::vk_lora::Stack::load({{l_tmp, strength, tela::vk_lora::ApplyMode::fold}});
  const auto br_stack = tela::vk_lora::Stack::load({{l_tmp, strength, tela::vk_lora::ApplyMode::branch}});
  tela::Safetensors wst(w_tmp);
  std::error_code ec;
  std::filesystem::remove(w_tmp, ec);
  std::filesystem::remove(l_tmp, ec);

  auto folded = w;
  check_cond(fold_stack.fold_into_bf16("model.diffusion_model.blk.proj.weight", folded, n, k),
             "fold_into_bf16 did not match key");
  std::vector<double> w_ref(std::size_t(n) * k);
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < k; ++col) {
      double v = double(bf16_to_float(w[std::size_t(row) * k + col]));
      for (int rk = 0; rk < r; ++rk) {
        v += double(scale) * double(bf16_to_float(up[std::size_t(row) * r + rk])) *
             double(bf16_to_float(dn[std::size_t(rk) * k + col]));
      }
      w_ref[std::size_t(row) * k + col] = v;
    }
  }
  check_bf16("lora fold_into_bf16 vs fp64", folded, w_ref, 0.015, 0.005);

  const auto lin_fold = tela::vk_nn::Linear::load_bf16(ctx, wst, "model.diffusion_model.blk.proj.weight", {}, &fold_stack);
  const auto lin_br = tela::vk_nn::Linear::load_bf16(ctx, wst, "model.diffusion_model.blk.proj.weight", {}, &br_stack);
  const auto dx = upload_vec(ctx, x);
  tela::vk::Buffer y_fold(ctx, std::size_t(m) * n * 2u, tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer y_br(ctx, std::size_t(m) * n * 2u, tela::vk::MemoryUsage::device_local);
  const std::size_t al = ctx.info().min_storage_buffer_align;
  tela::vk::Arena arena(ctx, lin_br.lora_scratch_bytes(m, al) + al * 4u, tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch b(ctx);
    lin_fold.record(b, ops, tela::vk_ops::whole(dx), tela::vk_ops::whole(y_fold), m, &arena);
    lin_br.record(b, ops, tela::vk_ops::whole(dx), tela::vk_ops::whole(y_br), m, &arena);
    b.submit();
  }
  const auto yf = download_vec<BF16>(ctx, y_fold, std::size_t(m) * n);
  std::vector<double> yf_ref(yf.size());
  for (std::size_t i = 0; i < yf.size(); ++i) yf_ref[i] = double(bf16_to_float(yf[i]));
  check_bf16("lora branch vs fold GPU parity", download_vec<BF16>(ctx, y_br, std::size_t(m) * n), yf_ref, 0.04, 0.01);
}

void test_conv3d_and_pixel_shuffle(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int ic = 2, it = 3, ih = 4, iw = 5, oc = 3, kt = 2, kh = 3, kw = 3, pad = 1;
  const auto x = rand_f32(rng, std::size_t(ic) * it * ih * iw, 0.5f);
  const auto w = rand_bf16(rng, std::size_t(oc) * ic * kt * kh * kw, 0.3f);
  const auto b = rand_bf16(rng, oc, 0.1f);
  const auto dx = upload_vec(ctx, x), dw = upload_vec(ctx, w), db = upload_vec(ctx, b);
  tela::vk::Buffer dout(ctx, std::size_t(oc) * it * ih * iw * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    const auto bb = tela::vk_ops::whole(db);
    ops.record_conv3d(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dout),
                      {ic, it, ih, iw, oc, kt, kh, kw, pad, true, true});
    batch.submit();
  }
  std::vector<double> ref(std::size_t(oc) * it * ih * iw, 0.0);
  for (int oci = 0; oci < oc; ++oci) {
    for (int ot = 0; ot < it; ++ot) {
      for (int oh = 0; oh < ih; ++oh) {
        for (int ow = 0; ow < iw; ++ow) {
          double acc = double(bf16_to_float(b[static_cast<std::size_t>(oci)]));
          for (int ici = 0; ici < ic; ++ici) {
            for (int dt = 0; dt < kt; ++dt) {
              const int st = std::max(0, ot - (kt - 1 - dt));
              for (int ky = 0; ky < kh; ++ky) {
                const int iy = oh + ky - pad;
                if (iy < 0 || iy >= ih) continue;
                for (int kx = 0; kx < kw; ++kx) {
                  const int ix = ow + kx - pad;
                  if (ix < 0 || ix >= iw) continue;
                  const double xv = x[((std::size_t(ici) * it + st) * ih + iy) * iw + ix];
                  const double wv = double(bf16_to_float(w[(((std::size_t(oci) * ic + ici) * kt + dt) * kh + ky) * kw + kx]));
                  acc += xv * wv;
                }
              }
            }
          }
          ref[((std::size_t(oci) * it + ot) * ih + oh) * iw + ow] = acc / (1.0 + std::exp(-acc));
        }
      }
    }
  }
  check_f32("conv3d causal+bias+silu vs fp64", download_vec<float>(ctx, dout, ref.size()), ref, 1e-4, 1e-5);

  // Regression: H3 VideoEncoder single-frame Conv3D uses temporal zero-padding (causal=false, pad_front=kt-1)
  // and spatial reflect-padding (reflect_hw=true) so prior temporal taps (dt < kt-1) are zeroed, not replicated.
  {
    constexpr int sic = 16, soc = 16, sit = 1, sih = 6, siw = 6, skt = 3, skh = 3, skw = 3;
    const auto sx = rand_f32(rng, std::size_t(sic) * sit * sih * siw, 0.5f);
    auto sw = rand_bf16(rng, std::size_t(soc) * sic * skt * skh * skw, 0.2f);
    for (int oci = 0; oci < soc; ++oci) {
      for (int ici = 0; ici < sic; ++ici) {
        for (int dt = 0; dt < skt - 1; ++dt) {
          for (int ky = 0; ky < skh; ++ky) {
            for (int kx = 0; kx < skw; ++kx) {
              sw[(((std::size_t(oci) * sic + ici) * skt + dt) * skh + ky) * skw + kx] = float_to_bf16(10.0f);
            }
          }
        }
      }
    }
    const auto sb = rand_bf16(rng, soc, 0.1f);
    const auto dsx = upload_vec(ctx, sx), dsw = upload_vec(ctx, sw), dsb = upload_vec(ctx, sb);
    tela::vk::Buffer dsout(ctx, std::size_t(soc) * sit * sih * siw * sizeof(float), tela::vk::MemoryUsage::device_local);
    {
      tela::vk::Batch batch(ctx);
      const auto bb = tela::vk_ops::whole(dsb);
      ops.record_conv3d(batch, tela::vk_ops::whole(dsx), tela::vk_ops::whole(dsw), &bb, tela::vk_ops::whole(dsout),
                        {sic, sit, sih, siw, soc, skt, skh, skw, 0, false, false, 1, 1, skt - 1, 1, 1, 1, 1, false, true});
      batch.submit();
    }
    auto refl = [](int i, int n) { return (n <= 1) ? 0 : (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i)); };
    std::vector<double> sref(std::size_t(soc) * sit * sih * siw, 0.0);
    for (int oci = 0; oci < soc; ++oci) {
      for (int oh = 0; oh < sih; ++oh) {
        for (int ow = 0; ow < siw; ++ow) {
          double acc = double(bf16_to_float(sb[std::size_t(oci)]));
          for (int ici = 0; ici < sic; ++ici) {
            for (int ky = 0; ky < skh; ++ky) {
              const int iy = refl(oh + ky - 1, sih);
              for (int kx = 0; kx < skw; ++kx) {
                const int ix = refl(ow + kx - 1, siw);
                const double xv = sx[(std::size_t(ici) * sih + iy) * siw + ix];
                const double wv =
                    double(bf16_to_float(sw[(((std::size_t(oci) * sic + ici) * skt + (skt - 1)) * skh + ky) * skw + kx]));
                acc += xv * wv;
              }
            }
          }
          sref[(std::size_t(oci) * sih + oh) * siw + ow] = acc;
        }
      }
    }
    check_f32("conv3d t=1 zero-front+reflect_hw", download_vec<float>(ctx, dsout, sref.size()), sref, 5e-3, 1e-3);
  }

  constexpr int pc = 16, pt = 2, ph = 2, pw = 3, rt = 2, rh = 2, rw = 2, drop = 1;
  const auto px = rand_f32(rng, std::size_t(pc) * pt * ph * pw, 1.0f);
  const auto dpx = upload_vec(ctx, px);
  const std::size_t p_out_n = std::size_t(pc / 8) * (pt * rt - drop) * (ph * rh) * (pw * rw);
  tela::vk::Buffer dpo(ctx, p_out_n * sizeof(float), tela::vk::MemoryUsage::device_local);
  {
    tela::vk::Batch batch(ctx);
    ops.record_pixel_shuffle(batch, tela::vk_ops::whole(dpx), tela::vk_ops::whole(dpo),
                             {pc, pt, ph, pw, rt, rh, rw, drop});
    batch.submit();
  }
  std::vector<double> pref(p_out_n);
  const int out_t = pt * rt - drop, out_h = ph * rh, out_w = pw * rw;
  for (int oci = 0; oci < pc / 8; ++oci) {
    for (int t = 0; t < out_t; ++t) {
      const int ft = t + drop, it_i = ft / rt, st_i = ft % rt;
      for (int y = 0; y < out_h; ++y) {
        const int ih_i = y / rh, sh_i = y % rh;
        for (int xx = 0; xx < out_w; ++xx) {
          const int iw_i = xx / rw, sw_i = xx % rw;
          const int ci = ((oci * rt + st_i) * rh + sh_i) * rw + sw_i;
          pref[((std::size_t(oci) * out_t + t) * out_h + y) * out_w + xx] =
              double(px[((std::size_t(ci) * pt + it_i) * ph + ih_i) * pw + iw_i]);
        }
      }
    }
  }
  check_f32("pixel_shuffle_3d drop_head vs fp64", download_vec<float>(ctx, dpo, pref.size()), pref, 0.0, 0.0);
}

void test_standalone_vaes(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  auto save_and_rm = [](const std::string& tag, const std::vector<std::pair<std::string, tela::TensorView>>& e) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("tela_vk_vae_" + tag + "_" + std::to_string(tela::os::process_id()) + ".safetensors");
    tela::write_safetensors(p, e);
    return p;
  };
  auto push_b = [&](std::vector<std::vector<BF16>>& kb, std::vector<std::pair<std::string, tela::TensorView>>& e,
                    std::string name, std::vector<std::int64_t> sh, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : sh) n *= std::size_t(d);
    kb.push_back(rand_bf16(rng, n, s));
    e.push_back({std::move(name),
                 {tela::Dtype::bf16, std::move(sh), reinterpret_cast<const std::byte*>(kb.back().data()), n * 2, 0}});
  };
  auto push_f = [&](std::vector<std::vector<float>>& kf, std::vector<std::pair<std::string, tela::TensorView>>& e,
                    std::string name, std::vector<std::int64_t> sh, float s = 0.1f) {
    std::size_t n = 1;
    for (auto d : sh) n *= std::size_t(d);
    kf.push_back(rand_f32(rng, n, s));
    e.push_back({std::move(name),
                 {tela::Dtype::f32, std::move(sh), reinterpret_cast<const std::byte*>(kf.back().data()), n * 4, 0}});
  };

  {
    std::vector<std::vector<BF16>> kb;
    std::vector<std::vector<float>> kf;
    std::vector<std::pair<std::string, tela::TensorView>> e;
    constexpr int lc = 4, d = 64, ff = 64, ps = 4, pdim = 3 * ps * ps;
    push_b(kb, e, "post_quant_conv.weight", {lc, lc, 1, 1});
    push_b(kb, e, "post_quant_conv.bias", {lc});
    push_b(kb, e, "decoder.x_embedder.weight", {d, lc});
    push_b(kb, e, "decoder.x_embedder.bias", {d});
    push_b(kb, e, "decoder.register_tokens", {1, 2, d});
    push_b(kb, e, "decoder.norm_out.weight", {d}, 0.5f);
    push_b(kb, e, "decoder.norm_out.bias", {d}, 0.0f);
    push_b(kb, e, "decoder.proj_out.weight", {pdim, d});
    push_b(kb, e, "decoder.proj_out.bias", {pdim});
    push_b(kb, e, "decoder.transformer_blocks.0.norm1.weight", {d}, 0.5f);
    push_f(kf, e, "decoder.transformer_blocks.0.scale1", {d}, 0.5f);
    push_b(kb, e, "decoder.transformer_blocks.0.norm2.weight", {d}, 0.5f);
    push_f(kf, e, "decoder.transformer_blocks.0.scale2", {d}, 0.5f);
    push_b(kb, e, "decoder.transformer_blocks.0.attn.to_qkv.weight", {3 * d, d});
    push_b(kb, e, "decoder.transformer_blocks.0.attn.to_qkv.bias", {3 * d});
    push_b(kb, e, "decoder.transformer_blocks.0.attn.to_out.weight", {d, d});
    push_b(kb, e, "decoder.transformer_blocks.0.attn.to_out.bias", {d});
    push_b(kb, e, "decoder.transformer_blocks.0.ff.w1.weight", {2 * ff, d});
    push_b(kb, e, "decoder.transformer_blocks.0.ff.w1.bias", {2 * ff});
    push_b(kb, e, "decoder.transformer_blocks.0.ff.w2.weight", {d, ff});
    push_b(kb, e, "decoder.transformer_blocks.0.ff.w2.bias", {d});
    const auto p = save_and_rm("h3img", e);
    const auto dec = tela::h3_vae_vk::ImageDecoder::load(ctx, p);
    std::error_code ec;
    std::filesystem::remove(p, ec);
    const auto rgb = dec.decode_rgb24(ctx, ops, rand_f32(rng, lc * 2 * 2, 0.5f), 2, 2);
    check_cond(rgb.size() == std::size_t(2 * ps) * (2 * ps) * 3u, "h3_vae_vk rgb size mismatch");
    std::printf("  PASS %-34s rgb=%zux3\n", "h3_vae_vk ImageDecoder", rgb.size() / 3u);
  }

  {
    std::vector<std::vector<BF16>> kb;
    std::vector<std::pair<std::string, tela::TensorView>> e;
    constexpr int lc = 4, c0 = 4;
    auto push_r = [&](const std::string& pfx, int ci, int co) {
      push_b(kb, e, pfx + ".norm1.weight", {ci}, 0.5f);
      push_b(kb, e, pfx + ".norm1.bias", {ci}, 0.0f);
      push_b(kb, e, pfx + ".conv1.weight", {co, ci, 3, 3});
      push_b(kb, e, pfx + ".conv1.bias", {co});
      push_b(kb, e, pfx + ".norm2.weight", {co}, 0.5f);
      push_b(kb, e, pfx + ".norm2.bias", {co}, 0.0f);
      push_b(kb, e, pfx + ".conv2.weight", {co, co, 3, 3});
      push_b(kb, e, pfx + ".conv2.bias", {co});
      if (ci != co) {
        push_b(kb, e, pfx + ".nin_shortcut.weight", {co, ci, 1, 1});
        push_b(kb, e, pfx + ".nin_shortcut.bias", {co});
      }
    };
    const int mult[4] = {1, 2, 4, 4};
    int cin = c0 * mult[3];
    push_b(kb, e, "decoder.conv_in.weight", {cin, lc, 3, 3});
    push_b(kb, e, "decoder.conv_in.bias", {cin});
    push_r("decoder.mid.block_1", cin, cin);
    push_r("decoder.mid.block_2", cin, cin);
    for (int lvl = 3; lvl >= 0; --lvl) {
      const int co = c0 * mult[lvl];
      const std::string lp = "decoder.up." + std::to_string(lvl);
      for (int bi = 0; bi < 3; ++bi) {
        push_r(lp + ".block." + std::to_string(bi), cin, co);
        cin = co;
      }
      if (lvl != 0) {
        push_b(kb, e, lp + ".upsample.conv.weight", {co, co, 3, 3});
        push_b(kb, e, lp + ".upsample.conv.bias", {co});
      }
    }
    push_b(kb, e, "decoder.norm_out.weight", {cin}, 0.5f);
    push_b(kb, e, "decoder.norm_out.bias", {cin}, 0.0f);
    push_b(kb, e, "decoder.conv_out.weight", {3, cin, 3, 3});
    push_b(kb, e, "decoder.conv_out.bias", {3});
    const auto p = save_and_rm("ideo4vae", e);
    const auto dec = tela::ideogram4_vae_vk::Decoder::load(ctx, p);
    std::error_code ec;
    std::filesystem::remove(p, ec);
    const auto rgb = dec.decode_rgb24(ctx, ops, rand_f32(rng, lc * 2 * 2, 0.5f), 2, 2);
    check_cond(rgb.size() == std::size_t(16 * 16) * 3u, "ideogram4_vae_vk rgb size mismatch");
    std::printf("  PASS %-34s rgb=%zux3\n", "ideogram4_vae_vk Decoder", rgb.size() / 3u);
  }

  {
    std::vector<std::vector<BF16>> kb;
    std::vector<std::pair<std::string, tela::TensorView>> e;
    constexpr int lc = 4, cm = 4;
    push_b(kb, e, "decoder.conv_in.weight", {cm, lc, 3, 3, 3});
    push_b(kb, e, "decoder.conv_in.bias", {cm});
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.norm1.weight", {cm}, 0.5f);
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.norm1.bias", {cm}, 0.0f);
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.conv1.weight", {cm, cm, 3, 3, 3});
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.conv1.bias", {cm});
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.norm2.weight", {cm}, 0.5f);
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.norm2.bias", {cm}, 0.0f);
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.conv2.weight", {cm, cm, 3, 3, 3});
    push_b(kb, e, "decoder.up_blocks.0.resnets.0.conv2.bias", {cm});
    push_b(kb, e, "decoder.conv_norm_out.weight", {cm}, 0.5f);
    push_b(kb, e, "decoder.conv_norm_out.bias", {cm}, 0.0f);
    push_b(kb, e, "decoder.conv_out.weight", {3, cm, 3, 3, 3});
    push_b(kb, e, "decoder.conv_out.bias", {3});
    const auto p = save_and_rm("seedvr2vae", e);
    const auto dec = tela::seedvr2_vae_vk::Decoder::load(ctx, p);
    std::error_code ec;
    std::filesystem::remove(p, ec);
    const auto rgb = dec.decode_rgb24(ctx, ops, rand_f32(rng, lc * 2 * 3 * 3, 0.5f), 2, 3, 3);
    check_cond(rgb.size() == std::size_t(2 * 3 * 3) * 3u, "seedvr2_vae_vk rgb size mismatch");
    std::printf("  PASS %-34s rgb=%zux3\n", "seedvr2_vae_vk 3D Decoder", rgb.size() / 3u);
  }

  {
    std::vector<std::vector<BF16>> kb;
    std::vector<std::pair<std::string, tela::TensorView>> e;
    constexpr int d = 64, lc = 16, hd = 32, kvd = 32, ff = 64, shd = 32, rc = 48;
    push_b(kb, e, "condition_encoder.projection.weight", {d, lc, 1, 1});
    push_b(kb, e, "condition_encoder.projection.bias", {d});
    push_b(kb, e, "condition_encoder.norm.weight", {d}, 0.5f);
    push_b(kb, e, "spatial_head.0.weight", {shd, d});
    push_b(kb, e, "spatial_head.0.bias", {shd});
    push_b(kb, e, "residual_projection.weight", {rc, shd});
    push_b(kb, e, "residual_projection.bias", {rc});
    push_b(kb, e, "backbone.blocks.0.attention_norm.weight", {d}, 0.5f);
    push_b(kb, e, "backbone.blocks.0.feed_forward_norm.weight", {d}, 0.5f);
    push_b(kb, e, "backbone.blocks.0.attention.query.weight", {d, d});
    push_b(kb, e, "backbone.blocks.0.attention.query.bias", {d});
    push_b(kb, e, "backbone.blocks.0.attention.condition_key.weight", {kvd, d});
    push_b(kb, e, "backbone.blocks.0.attention.condition_key.bias", {kvd});
    push_b(kb, e, "backbone.blocks.0.attention.condition_value.weight", {kvd, d});
    push_b(kb, e, "backbone.blocks.0.attention.condition_value.bias", {kvd});
    push_b(kb, e, "backbone.blocks.0.attention.output.weight", {d, d});
    push_b(kb, e, "backbone.blocks.0.attention.output.bias", {d});
    push_b(kb, e, "backbone.blocks.0.attention.key_norm.weight", {hd}, 0.5f);
    push_b(kb, e, "backbone.blocks.0.attention.value_norm.weight", {hd}, 0.5f);
    push_b(kb, e, "backbone.blocks.0.feed_forward.gate_up_proj.weight", {2 * ff, d});
    push_b(kb, e, "backbone.blocks.0.feed_forward.down.weight", {d, ff});
    const auto p = save_and_rm("flashvae", e);
    const auto dec = tela::relayvsr_flash_vae_vk::Decoder::load(ctx, p);
    std::error_code ec;
    std::filesystem::remove(p, ec);
    const auto res = dec.decode_residual(ctx, ops, rand_f32(rng, lc * 2 * 2, 0.5f), 2, 2);
    check_cond(res.size() == std::size_t(4) * rc, "relayvsr_flash_vae_vk size mismatch");
    for (float v : res) check_cond(std::isfinite(v), "flash_vae NaN/Inf");
    std::printf("  PASS %-34s size=%zu\n", "relayvsr_flash_vae_vk Decoder", res.size());
  }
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
  test_audio_vae_vk(ctx, ops, rng);
  test_convrot_and_h3_video_vae(ctx, ops, rng);
  test_attn_spark(ctx, ops, rng);
  test_lora_vk(ctx, ops, rng);
  test_conv3d_and_pixel_shuffle(ctx, ops, rng);
  test_standalone_vaes(ctx, ops, rng);

  std::printf("vk_families OK\n");
  return 0;
}

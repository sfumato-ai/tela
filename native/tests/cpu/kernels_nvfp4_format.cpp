#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/dit/model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::error_of;
using check::require;

namespace {

struct Rng {
  std::uint64_t s = 0x9e3779b97f4a7c15ull;
  double uniform() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return double((s * 0x2545F4914F6CDD1Dull) >> 11) * (1.0 / double(1ull << 53));
  }
  double normal() {
    return (uniform() + uniform() + uniform() + uniform() - 2.0) * std::sqrt(3.0);
  }
};

struct Metrics {
  double rel_l2 = 0.0;
  double sqnr_db = 0.0;
};

Metrics measure(const std::vector<double>& ref, const std::vector<double>& got) {
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = got[i] - ref[i];
    err2 += d * d;
    ref2 += ref[i] * ref[i];
  }
  const double rel = std::sqrt(err2 / std::max(ref2, 1e-24));
  const double db = 10.0 * std::log10(std::max(ref2, 1e-24) / std::max(err2, 1e-24));
  return {rel, db};
}

void hadamard_f64(double* x, int n) {
  for (int step = 1; step < n; step <<= 1) {
    for (int i = 0; i < n; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const double a = x[i + j];
        const double b = x[i + j + step];
        x[i + j] = a + b;
        x[i + j + step] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(double(n));
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

void gram_schmidt(std::vector<double>& q, int rows, int cols) {
  for (int c = 0; c < cols; ++c) {
    for (int prev = 0; prev < c; ++prev) {
      double dot = 0.0;
      for (int r = 0; r < rows; ++r) dot += q[std::size_t(r) * cols + prev] * q[std::size_t(r) * cols + c];
      for (int r = 0; r < rows; ++r) q[std::size_t(r) * cols + c] -= dot * q[std::size_t(r) * cols + prev];
    }
    double nrm = 0.0;
    for (int r = 0; r < rows; ++r) nrm += q[std::size_t(r) * cols + c] * q[std::size_t(r) * cols + c];
    const double inv = nrm > 1e-24 ? (1.0 / std::sqrt(nrm)) : 0.0;
    for (int r = 0; r < rows; ++r) q[std::size_t(r) * cols + c] *= inv;
  }
}

std::vector<double> eval_w4a8_g256_r32(const std::vector<float>& x, const std::vector<float>& w, int m, int n, int k) {
  constexpr int grp = 256;
  constexpr int rank = 32;
  const int groups = k / grp;

  std::vector<double> smooth(k, 1.0);
  for (int c = 0; c < k; ++c) {
    double xs2 = 0.0, ws2 = 0.0;
    for (int r = 0; r < m; ++r) {
      const double v = x[std::size_t(r) * k + c];
      xs2 += v * v;
    }
    for (int r = 0; r < n; ++r) {
      const double v = w[std::size_t(r) * k + c];
      ws2 += v * v;
    }
    const double x_rms = std::max(std::sqrt(xs2 / double(m)), 1e-5);
    const double w_rms = std::max(std::sqrt(ws2 / double(n)), 1e-5);
    smooth[c] = std::clamp(std::sqrt(x_rms / w_rms), 1e-3, 1e3);
  }

  std::vector<double> w_sm(std::size_t(n) * k);
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < k; ++c) w_sm[std::size_t(r) * k + c] = double(w[std::size_t(r) * k + c]) * smooth[c];

  Rng rng{0x12345678ull};
  std::vector<double> q(std::size_t(n) * rank, 0.0);
  std::vector<double> omega(std::size_t(k) * rank);
  for (auto& v : omega) v = rng.normal();
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < rank; ++c) {
      double acc = 0.0;
      for (int j = 0; j < k; ++j) acc += w_sm[std::size_t(r) * k + j] * omega[std::size_t(j) * rank + c];
      q[std::size_t(r) * rank + c] = acc;
    }
  gram_schmidt(q, n, rank);
  for (int it = 0; it < 3; ++it) {
    std::vector<double> z(std::size_t(k) * rank, 0.0);
    for (int j = 0; j < k; ++j)
      for (int c = 0; c < rank; ++c) {
        double acc = 0.0;
        for (int r = 0; r < n; ++r) acc += w_sm[std::size_t(r) * k + j] * q[std::size_t(r) * rank + c];
        z[std::size_t(j) * rank + c] = acc;
      }
    gram_schmidt(z, k, rank);
    std::fill(q.begin(), q.end(), 0.0);
    for (int r = 0; r < n; ++r)
      for (int c = 0; c < rank; ++c) {
        double acc = 0.0;
        for (int j = 0; j < k; ++j) acc += w_sm[std::size_t(r) * k + j] * z[std::size_t(j) * rank + c];
        q[std::size_t(r) * rank + c] = acc;
      }
    gram_schmidt(q, n, rank);
  }

  std::vector<double> b_mat(std::size_t(rank) * k, 0.0);
  for (int c = 0; c < rank; ++c)
    for (int j = 0; j < k; ++j) {
      double acc = 0.0;
      for (int r = 0; r < n; ++r) acc += q[std::size_t(r) * rank + c] * w_sm[std::size_t(r) * k + j];
      b_mat[std::size_t(c) * k + j] = acc;
    }

  std::vector<double> res(std::size_t(n) * k);
  for (int r = 0; r < n; ++r)
    for (int j = 0; j < k; ++j) {
      double lr = 0.0;
      for (int c = 0; c < rank; ++c) lr += q[std::size_t(r) * rank + c] * b_mat[std::size_t(c) * k + j];
      res[std::size_t(r) * k + j] = w_sm[std::size_t(r) * k + j] - lr;
    }

  std::vector<int> qw(std::size_t(n) * k);
  std::vector<double> sw(std::size_t(n) * groups);
  for (int r = 0; r < n; ++r) {
    for (int g = 0; g < groups; ++g) {
      double blk[grp];
      for (int j = 0; j < grp; ++j) blk[j] = res[std::size_t(r) * k + g * grp + j];
      hadamard_f64(blk, grp);
      double pmax = 0.0, nmax = 0.0;
      for (int j = 0; j < grp; ++j) {
        pmax = std::max(pmax, blk[j]);
        nmax = std::max(nmax, -blk[j]);
      }
      const double s = std::clamp(std::max(pmax / 7.0, nmax / 8.0) * 0.90, 1e-7, 65504.0);
      sw[std::size_t(r) * groups + g] = s;
      for (int j = 0; j < grp; ++j)
        qw[std::size_t(r) * k + g * grp + j] = int(std::clamp(std::lrint(blk[j] / s), -8L, 7L));
    }
  }

  std::vector<double> y(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi) {
    std::vector<double> xs(k);
    for (int j = 0; j < k; ++j) xs[j] = double(x[std::size_t(mi) * k + j]) / smooth[j];

    std::vector<double> t(rank, 0.0);
    for (int c = 0; c < rank; ++c) {
      double acc = 0.0;
      for (int j = 0; j < k; ++j) acc += xs[j] * b_mat[std::size_t(c) * k + j];
      t[c] = acc;
    }

    std::vector<int> qx(k);
    std::vector<double> sx(groups);
    for (int g = 0; g < groups; ++g) {
      double blk[grp];
      for (int j = 0; j < grp; ++j) blk[j] = xs[g * grp + j];
      hadamard_f64(blk, grp);
      double amax = 0.0;
      for (int j = 0; j < grp; ++j) amax = std::max(amax, std::fabs(blk[j]));
      const double s = std::clamp(amax / 127.0, 1e-7, 65504.0);
      sx[g] = s;
      for (int j = 0; j < grp; ++j) qx[g * grp + j] = int(std::clamp(std::lrint(blk[j] / s), -127L, 127L));
    }

    for (int ni = 0; ni < n; ++ni) {
      double y_q = 0.0;
      for (int g = 0; g < groups; ++g) {
        std::int64_t dot = 0;
        for (int j = 0; j < grp; ++j) dot += std::int64_t(qx[g * grp + j]) * qw[std::size_t(ni) * k + g * grp + j];
        y_q += double(dot) * sx[g] * sw[std::size_t(ni) * groups + g];
      }
      double y_lr = 0.0;
      for (int c = 0; c < rank; ++c) y_lr += t[c] * q[std::size_t(ni) * rank + c];
      y[std::size_t(mi) * n + ni] = y_q + y_lr;
    }
  }
  return y;
}

std::vector<double> eval_nvfp4_g16(const std::vector<float>& x, const std::vector<float>& w, int m, int n, int k,
                                   bool hadamard16 = false, bool search_4over6 = false) {
  std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2));
  std::vector<std::uint8_t> sw(std::size_t(n) * (k / 16));
  float sw2 = 1.0f;
  linear::nvfp4::quantize_host(w.data(), n, k, qw.data(), sw.data(), &sw2, hadamard16, search_4over6);

  std::vector<std::uint8_t> qx(std::size_t(m) * (k / 2));
  std::vector<std::uint8_t> sx(std::size_t(m) * (k / 16));
  std::vector<float> sx2(m);
  linear::nvfp4::quantize_rows_host(x.data(), m, k, qx.data(), sx.data(), sx2.data(), hadamard16, search_4over6);

  std::vector<double> y(std::size_t(m) * n);
  linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw.data(), sw.data(), sw2, m, n, k, y.data());
  return y;
}

void test_e2m1_roundtrip() {
  constexpr std::array<float, 16> expected = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  for (std::uint8_t c = 0; c < 16; ++c) {
    const float v = linear::nvfp4::decode_e2m1(c);
    require(v == expected[c] && std::signbit(v) == std::signbit(expected[c]), "E2M1 decode mismatch");
    require(linear::nvfp4::encode_e2m1(v) == c, "E2M1 encode round-trip mismatch");
  }
  require(linear::nvfp4::encode_e2m1(0.25f) == 0u, "RNE tie 0.25 -> 0.0");
  require(linear::nvfp4::encode_e2m1(0.75f) == 2u, "RNE tie 0.75 -> 1.0");
  require(linear::nvfp4::encode_e2m1(1.25f) == 2u, "RNE tie 1.25 -> 1.0");
  require(linear::nvfp4::encode_e2m1(1.75f) == 4u, "RNE tie 1.75 -> 2.0");
  require(linear::nvfp4::encode_e2m1(2.50f) == 4u, "RNE tie 2.50 -> 2.0");
  require(linear::nvfp4::encode_e2m1(3.50f) == 6u, "RNE tie 3.50 -> 4.0");
  require(linear::nvfp4::encode_e2m1(5.00f) == 6u, "RNE tie 5.00 -> 4.0");
  require(linear::nvfp4::encode_e2m1(999.0f) == 7u, "saturate +inf -> +6");
  require(linear::nvfp4::encode_e2m1(-999.0f) == 15u, "saturate -inf -> -6");
  require(linear::nvfp4::decode_e2m1(linear::nvfp4::encode_e2m1(std::numeric_limits<float>::quiet_NaN())) == 0.0f,
          "NaN encodes to 0");
  require(linear::nvfp4::decode_e2m1(linear::nvfp4::encode_e2m1(-std::numeric_limits<float>::quiet_NaN())) == 0.0f,
          "-NaN encodes to -0");

  for (std::uint8_t lo = 0; lo < 16; ++lo) {
    for (std::uint8_t hi = 0; hi < 16; ++hi) {
      const std::uint8_t p = linear::nvfp4::pack_e2m1_pair(lo, hi);
      require(linear::nvfp4::unpack_e2m1_lo(p) == lo && linear::nvfp4::unpack_e2m1_hi(p) == hi, "E2M1 nibble pack");
    }
  }
}

void test_ue4m3_roundtrip() {
  float prev = -1.0f;
  for (std::uint8_t c = 0; c <= 0x7Eu; ++c) {
    const float v = linear::nvfp4::decode_ue4m3(c);
    require(std::isfinite(v) && v >= 0.0f && v > prev, "UE4M3 strictly increasing finite values");
    require(linear::nvfp4::encode_ue4m3(v) == c, "UE4M3 round-trip mismatch at code " + std::to_string(c));
    prev = v;
  }
  require(linear::nvfp4::decode_ue4m3(0x00u) == 0.0f, "UE4M3 zero");
  require(linear::nvfp4::decode_ue4m3(0x01u) == (1.0f / 512.0f), "UE4M3 min subnormal");
  require(linear::nvfp4::decode_ue4m3(0x08u) == (1.0f / 64.0f), "UE4M3 min normal");
  require(linear::nvfp4::decode_ue4m3(0x38u) == 1.0f, "UE4M3 one");
  require(linear::nvfp4::decode_ue4m3(0x7Eu) == 448.0f, "UE4M3 max 448");
  require(std::isnan(linear::nvfp4::decode_ue4m3(0x7Fu)), "UE4M3 0x7F is NaN");
  require(linear::nvfp4::encode_ue4m3(-5.0f) == 0x00u, "UE4M3 negative clamps to 0");
  require(linear::nvfp4::encode_ue4m3(1000.0f) == 0x7Eu, "UE4M3 overflow clamps to 448 (not NaN)");
  require(linear::nvfp4::encode_ue4m3(7.5f / 512.0f) == 0x08u, "UE4M3 subnormal-to-normal RNE tie");
}

void test_quant_dequant_and_sf_layout() {
  Rng rng{42};
  const int m = 17, n = 32, k = 128;
  std::vector<float> x(std::size_t(m) * k), w(std::size_t(n) * k);
  for (auto& v : x) v = float(rng.normal());
  for (auto& v : w) v = float(rng.normal() * 0.25);

  std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2)), sw(std::size_t(n) * (k / 16));
  float sw2 = 0.0f;
  linear::nvfp4::quantize_host(w.data(), n, k, qw.data(), sw.data(), &sw2);

  std::vector<float> w_deq(w.size());
  linear::nvfp4::dequantize_host(qw.data(), sw.data(), sw2, n, k, w_deq.data());
  std::vector<double> w_ref(w.begin(), w.end()), w_got(w_deq.begin(), w_deq.end());
  const Metrics wm = measure(w_ref, w_got);
  require(wm.rel_l2 < 0.14 && wm.sqnr_db > 17.0,
          "NVFP4 weight quant error too large: rel_l2=" + std::to_string(wm.rel_l2));

  std::vector<std::uint8_t> qx(std::size_t(m) * (k / 2)), sx(std::size_t(m) * (k / 16));
  std::vector<float> sx2(m);
  linear::nvfp4::quantize_rows_host(x.data(), m, k, qx.data(), sx.data(), sx2.data());
  std::vector<double> y_ref(std::size_t(m) * n);
  linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw.data(), sw.data(), sw2, m, n, k,
                                     y_ref.data());

  std::vector<float> x_deq(x.size());
  for (int r = 0; r < m; ++r) {
    linear::nvfp4::dequantize_host(qx.data() + std::size_t(r) * (k / 2), sx.data() + std::size_t(r) * (k / 16), sx2[r],
                                   1, k, x_deq.data() + std::size_t(r) * k);
  }
  std::vector<double> y_deq(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi)
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) acc += double(x_deq[std::size_t(mi) * k + c]) * double(w_deq[std::size_t(ni) * k + c]);
      y_deq[std::size_t(mi) * n + ni] = acc;
    }
  const Metrics gm = measure(y_deq, y_ref);
  require(gm.rel_l2 < 1e-6, "NVFP4 block-dot oracle disagrees with dequantized GEMM");

  std::array<int, 16> a_seen{};
  std::array<int, 8> b_seen{};
  for (int lane = 0; lane < 32; ++lane) {
    const int ar = linear::nvfp4::sf_a_row(lane);
    const int br = linear::nvfp4::sf_b_row(lane);
    require(ar >= 0 && ar < 16 && br >= 0 && br < 8, "SF lane row out of range");
    if ((lane & 2) == 0) a_seen[ar]++;
    if ((lane & 3) == 0) b_seen[br]++;
  }
  for (int c : a_seen) require(c == 1, "tidA=0 must cover each of 16 A rows once");
  for (int c : b_seen) require(c == 1, "tidB=0 must cover each of 8 B rows once");
  require(linear::nvfp4::pack_sf4(0x11, 0x22, 0x33, 0x44) == 0x44332211u, "pack_sf4 little-endian order");

  for (const bool use_h16 : {false, true}) {
    std::vector<std::uint8_t> qw2(std::size_t(n) * (k / 2)), sw2_blk(std::size_t(n) * (k / 16));
    float w_g2 = 0.0f;
    linear::nvfp4::quantize_host(w.data(), n, k, qw2.data(), sw2_blk.data(), &w_g2, use_h16, true);
    std::vector<float> w_deq2(w.size());
    linear::nvfp4::dequantize_host(qw2.data(), sw2_blk.data(), w_g2, n, k, w_deq2.data(), use_h16);
    const Metrics wm2 = measure(w_ref, std::vector<double>(w_deq2.begin(), w_deq2.end()));
    require(wm2.sqnr_db > 17.0, "NVFP4 H16/4over6 weight dequant SQNR too low");
  }

  float a16[16], b16[16], a16_orig[16];
  double dot_before = 0.0;
  for (int j = 0; j < 16; ++j) {
    a16[j] = a16_orig[j] = float(rng.normal());
    b16[j] = float(rng.normal());
    dot_before += double(a16[j]) * double(b16[j]);
  }
  linear::nvfp4::hadamard16(a16);
  linear::nvfp4::hadamard16(b16);
  double dot_after = 0.0;
  for (int j = 0; j < 16; ++j) dot_after += double(a16[j]) * double(b16[j]);
  require(std::fabs(dot_after - dot_before) < 1e-4, "hadamard16 must preserve inner product");
  linear::nvfp4::hadamard16(a16);
  for (int j = 0; j < 16; ++j) require(std::fabs(a16[j] - a16_orig[j]) < 1e-5f, "hadamard16 must be self-inverse");

  for (const auto& [rows_p, cols_p] : std::array<std::pair<int, int>, 2>{{{17, 128}, {13, 80}}}) {
    const int blocks = cols_p / 16;
    std::vector<std::uint8_t> lin(std::size_t(rows_p) * blocks);
    for (std::size_t i = 0; i < lin.size(); ++i) lin[i] = static_cast<std::uint8_t>((i * 37u + 11u) & 0x7Eu);
    const int k64 = linear::nvfp4::scale_k64_count(cols_p);
    const int stride = linear::nvfp4::scale_row_stride(rows_p);
    std::vector<std::uint8_t> packed(std::size_t(k64) * stride * 4, 0x7Fu);
    linear::nvfp4::pack_scales_host(lin.data(), packed.data(), rows_p, cols_p);
    const auto* packed_u32 = reinterpret_cast<const std::uint32_t*>(packed.data());
    for (int kk = 0; kk < k64; ++kk)
      for (int p = rows_p; p < stride; ++p)
        require(packed_u32[std::size_t(kk) * stride + p] == 0u, "pack_scales_host must zero-pad tail rows");
    std::vector<std::uint8_t> unp(lin.size(), 0u);
    linear::nvfp4::unpack_scales_host(packed.data(), unp.data(), rows_p, cols_p);
    require(unp == lin, "pack_scales_host/unpack_scales_host round-trip mismatch");
  }
}

void test_gpu_gating_and_options() {
  auto mk = [](int cc) {
    return gpu::Facts{.cc = cc, .sms = 128, .l2 = 64ull << 20, .smem_per_sm = 100 << 10, .smem = 99 << 10,
                      .vram = 24ull << 30, .has_fp8 = cc >= 89, .has_fp4 = (cc == 120 || cc == 121)};
  };
  const gpu::Facts rtx3090 = mk(86), rtx4090 = mk(89), b200 = mk(100), rtx5090 = mk(120), gb10 = mk(121);
  require(!gpu::supported(linear::Format::nvfp4, rtx3090), "sm_86 must reject nvfp4");
  require(!gpu::supported(linear::Format::nvfp4, rtx4090), "sm_89 must reject nvfp4");
  require(!gpu::supported(linear::Format::nvfp4, b200), "sm_100 (tcgen05) must reject sm_120 mma.sync nvfp4");
  require(gpu::supported(linear::Format::nvfp4, rtx5090), "sm_120 must allow nvfp4");
  require(gpu::supported(linear::Format::nvfp4, gb10), "sm_121 must allow nvfp4");

  gpu::Overrides ov;
  ov.weights = linear::Format::nvfp4;
  require(error_of([&] { gpu::pick(rtx3090, ov); }).find("weights=nvfp4") != std::string::npos, "sm_86 pick throws");
  require(error_of([&] { gpu::pick(rtx4090, ov); }).find("weights=nvfp4") != std::string::npos, "sm_89 pick throws");
  require(error_of([&] { gpu::pick(b200, ov); }).find("weights=nvfp4") != std::string::npos, "sm_100 pick throws");
  require(gpu::pick(rtx5090, ov).precision.weights == linear::Format::nvfp4, "sm_120 pick selects nvfp4");
  require(gpu::pick(gb10, ov).precision.weights == linear::Format::nvfp4, "sm_121 pick selects nvfp4");
  require(!gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, rtx3090), "sm_86 must reject nvfp4a8");
  require(!gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, rtx4090), "sm_89 must reject nvfp4a8");
  require(!gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, b200), "sm_100 must reject nvfp4a8");
  require(gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, rtx5090), "sm_120 must allow nvfp4a8");
  require(gpu::supported(linear::Format::nvfp4, linear::Path::w4a8, gb10), "sm_121 must allow nvfp4a8");
  ov.linear = linear::Path::w4a8;
  const gpu::Profile p_a8 = gpu::pick(rtx5090, ov);
  require(p_a8.precision.weights == linear::Format::nvfp4 && p_a8.precision.linear == linear::Path::w4a8,
          "sm_120 pick selects nvfp4.w4a8");

  const std::vector<std::string_view> q_nv = {"quant=dit=nvfp4", "format=nvfp4"};
  const engine::Options o1 = engine::parse(q_nv);
  require(o1.overrides.weights == linear::Format::nvfp4 && o1.overrides.linear == linear::Path::base &&
              o1.quantize_format == linear::Format::nvfp4 && !o1.is_nvfp4_hadamard,
          "options parse dit=nvfp4, format=nvfp4, default hadamard=false (4/6-only)");
  for (const std::string_view opt : {"quant=dit=nvfp4a8", "quant=dit=fp4a8", "quant=dit=nvfp4-a8"}) {
    const std::vector<std::string_view> q_a8 = {opt};
    const engine::Options oa8 = engine::parse(q_a8);
    require(oa8.overrides.weights == linear::Format::nvfp4 && oa8.overrides.linear == linear::Path::w4a8,
            std::string("options must parse ") + std::string(opt) + " to nvfp4 + w4a8");
  }
  const std::vector<std::string_view> q_noh = {"format=nvfp4", "no_hadamard=on"};
  require(!engine::parse(q_noh).is_nvfp4_hadamard, "no_hadamard=on disables H_16");
  const std::vector<std::string_view> q_hnone = {"format=nvfp4", "hadamard=none"};
  require(!engine::parse(q_hnone).is_nvfp4_hadamard, "hadamard=none disables H_16");
  const std::vector<std::string_view> q_h16 = {"format=nvfp4", "hadamard=16", "lora=pika_ref2va.safetensors:1.0"};
  const engine::Options o_h16 = engine::parse(q_h16);
  require(o_h16.is_nvfp4_hadamard && o_h16.loras.size() == 1 && o_h16.loras[0].apply == lora::Apply::fold &&
              o_h16.loras[0].strength == 1.0f,
          "hadamard=16 and default :fold LoRA parsed cleanly for quantize");
  const std::vector<std::string_view> q_bad = {"format=fp3"};
  require(!error_of([&] { engine::parse(q_bad); }).empty(), "invalid format must throw");
  const std::vector<std::string_view> q_badh = {"hadamard=32"};
  require(!error_of([&] { engine::parse(q_badh); }).empty(), "invalid hadamard must throw");
}

void test_act_scales_option() {
  const std::vector<std::string_view> q_dash = {"format=nvfp4", "act-scales=/tmp/my-scales.safetensors"};
  const engine::Options o_dash = engine::parse(q_dash);
  require(o_dash.act_scales == "/tmp/my-scales.safetensors", "act-scales must populate opts.act_scales");

  const std::vector<std::string_view> q_under = {"format=nvfp4", "act_scales=/tmp/my-scales.safetensors"};
  const engine::Options o_under = engine::parse(q_under);
  require(o_under.act_scales == "/tmp/my-scales.safetensors", "act_scales must populate opts.act_scales");

  const std::vector<std::string_view> q_empty = {"act-scales="};
  require(!error_of([&] { engine::parse(q_empty); }).empty(), "empty act-scales must throw");
}

void test_choose_sf_weighted() {
  auto weighted_mse = [](const float (&v)[16], const float (&a_sq)[16], std::uint8_t sf, float s2) {
    const float eff = linear::nvfp4::decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    double err = 0.0;
    for (int j = 0; j < 16; ++j) {
      const double d = double(linear::nvfp4::decode_e2m1(linear::nvfp4::encode_e2m1(v[j] * inv)) * eff - v[j]);
      err += double(a_sq[j]) * d * d;
    }
    return err;
  };

  float v_det[16] = {5.0f, 6.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                     1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  float a_det[16];
  for (int j = 0; j < 16; ++j) a_det[j] = (j == 0) ? 25.0f : 1.0f;
  const std::uint8_t sf_46_det = linear::nvfp4::choose_sf_4over6(v_det, 6.0f, 1.0f);
  const std::uint8_t sf_w_det = linear::nvfp4::choose_sf_weighted(v_det, a_det, 6.0f, 1.0f);
  const double err_46_det = weighted_mse(v_det, a_det, sf_46_det, 1.0f);
  const double err_w_det = weighted_mse(v_det, a_det, sf_w_det, 1.0f);
  require(sf_w_det != sf_46_det && err_w_det < err_46_det,
          "choose_sf_weighted must strictly beat choose_sf_4over6 when 1 channel has 25x weight");

  Rng rng{2026};
  double sum_46 = 0.0, sum_w = 0.0;
  for (int trial = 0; trial < 64; ++trial) {
    float v[16], a_sq[16];
    float blk_max = 0.0f;
    const int hot = trial % 16;
    for (int j = 0; j < 16; ++j) {
      v[j] = float(rng.normal() * 2.0);
      blk_max = std::max(blk_max, std::fabs(v[j]));
      a_sq[j] = (j == hot) ? 25.0f : 1.0f;
    }
    const float s2 = std::max(blk_max / (6.0f * 16.0f), 1e-6f);
    const std::uint8_t sf_46 = linear::nvfp4::choose_sf_4over6(v, blk_max, s2);
    const std::uint8_t sf_w = linear::nvfp4::choose_sf_weighted(v, a_sq, blk_max, s2);
    const double e_46 = weighted_mse(v, a_sq, sf_46, s2);
    const double e_w = weighted_mse(v, a_sq, sf_w, s2);
    require(e_w <= e_46 + 1e-6, "choose_sf_weighted must never lose to choose_sf_4over6 on weighted MSE");
    sum_46 += e_46;
    sum_w += e_w;
  }
  require(sum_w < sum_46, "choose_sf_weighted aggregate weighted MSE must strictly beat choose_sf_4over6");
}

void test_safetensors_nvfp4_detection() {
  const fs::path dir = fs::temp_directory_path() / "h3_test_nvfp4_ckpt";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);

  std::vector<std::uint8_t> qw(8 * 32, 0x25u);
  std::vector<std::uint8_t> ws(8 * 4, 0x38u);
  float ws2 = 0.0125f;
  std::vector<float> dummy(4, 1.0f);

  const fs::path sidecar = dir / "sidecar.safetensors";
  {
    std::vector<std::pair<std::string, TensorView>> tensors = {
        {"blocks.0.attn.qkv_proj.weight", {Dtype::u8, {8, 32}, reinterpret_cast<const std::byte*>(qw.data()), qw.size()}},
        {"blocks.0.attn.qkv_proj.weight_scale",
         {Dtype::f8_e4m3, {8, 4}, reinterpret_cast<const std::byte*>(ws.data()), ws.size()}},
        {"blocks.0.attn.qkv_proj.weight_scale_2",
         {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&ws2), sizeof(ws2)}},
    };
    const std::vector<std::pair<std::string, std::string>> meta = {{"format", "nvfp4"}, {"block_size", "16"}};
    write_safetensors(sidecar, tensors, meta);
    const Safetensors st(sidecar);
    require(st.metadata().at("format") == "nvfp4", "metadata format == nvfp4");
    require(st.at("blocks.0.attn.qkv_proj.weight_scale").dtype == Dtype::f8_e4m3, "F8_E4M3 dtype parsed");
    require(model::has_nvfp4_blocks(st), "sidecar has_nvfp4_blocks");
    require(!model::is_self_contained_nvfp4(st), "sidecar is not self-contained");
  }

  const fs::path self_p = dir / "self.safetensors";
  {
    std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.diffusion_model.adaln_t_table",
         {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
        {"model.diffusion_model.token_refiner.final_norm.weight",
         {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
        {"model.diffusion_model.condition_proj.weight",
         {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
        {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
         {Dtype::u8, {8, 32}, reinterpret_cast<const std::byte*>(qw.data()), qw.size()}},
        {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
         {Dtype::f8_e4m3, {8, 4}, reinterpret_cast<const std::byte*>(ws.data()), ws.size()}},
        {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale_2",
         {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&ws2), sizeof(ws2)}},
    };
    const std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "nvfp4"}, {"self_contained", "true"}, {"block_size", "16"}, {"scale_dtype", "F8_E4M3"}};
    write_safetensors(self_p, tensors, meta);
    const Safetensors st(self_p);
    require(model::has_nvfp4_blocks(st) && model::is_self_contained_nvfp4(st), "self-contained NVFP4 detected");
    require(!model::has_w4a4_blocks(st), "NVFP4 must not trigger W4A4 detection");
  }
  fs::remove_all(dir, ec);
}

void test_outlier_comparison() {
  const int m = 64, n = 256, k = 512;
  struct Case {
    const char* name;
    bool swiglu_dist;
    float outlier_scale;
    int outlier_cols;
  };
  for (const Case& c : {Case{"gaussian", false, 1.0f, 0}, Case{"swiglu_heavy_tail", true, 1.0f, 0},
                        Case{"swiglu_50x_outliers", false, 50.0f, 6}}) {
    Rng rng{2026};
    std::vector<float> x(std::size_t(m) * k), w(std::size_t(n) * k);
    for (auto& v : x) {
      if (c.swiglu_dist) {
        const double g = rng.normal() * 2.0, u = rng.normal() * 2.0;
        v = float((g / (1.0 + std::exp(-g))) * u);
      } else {
        v = float(rng.normal());
      }
    }
    for (auto& v : w) v = float(rng.normal() * 0.05);
    for (int r = 0; r < m; ++r)
      for (int col = 0; col < c.outlier_cols; ++col) x[std::size_t(r) * k + col * 17] *= c.outlier_scale;

    std::vector<double> y_fp64(std::size_t(m) * n, 0.0);
    for (int mi = 0; mi < m; ++mi)
      for (int ni = 0; ni < n; ++ni) {
        double acc = 0.0;
        for (int j = 0; j < k; ++j) acc += double(x[std::size_t(mi) * k + j]) * double(w[std::size_t(ni) * k + j]);
        y_fp64[std::size_t(mi) * n + ni] = acc;
      }

    const std::vector<double> y_w4a8 = eval_w4a8_g256_r32(x, w, m, n, k);
    const std::vector<double> y_v1 = eval_nvfp4_g16(x, w, m, n, k, false, false);
    const std::vector<double> y_46 = eval_nvfp4_g16(x, w, m, n, k, false, true);
    const std::vector<double> y_v2 = eval_nvfp4_g16(x, w, m, n, k, true, true);
    const Metrics m_w4a8 = measure(y_fp64, y_w4a8);
    const Metrics m_v1 = measure(y_fp64, y_v1);
    const Metrics m_46 = measure(y_fp64, y_46);
    const Metrics m_v2 = measure(y_fp64, y_v2);
    std::printf(
        "  [accuracy %-20s] W4A8: %.2f dB | NVFP4 v1: %.2f dB | NVFP4 4/6: %.2f dB | NVFP4 v2(H16+4/6): %.2f dB (rel_l2=%.5f)\n",
        c.name, m_w4a8.sqnr_db, m_v1.sqnr_db, m_46.sqnr_db, m_v2.sqnr_db, m_v2.rel_l2);
    require(m_w4a8.sqnr_db > 15.0 && m_46.sqnr_db > m_v1.sqnr_db && m_v2.sqnr_db > 17.5,
            std::string("NVFP4 v2 SQNR bar failed on ") + c.name);
    if (c.outlier_cols == 0) {
      require(m_v2.sqnr_db > m_v1.sqnr_db,
              std::string("NVFP4 v2 (H16+4/6) must beat v1 on ") + c.name);
    }
  }
}

void test_mxfp8_and_nvfp4a8_host() {
  for (int c = 0; c <= 0x7E; ++c) {
    const float vp = linear::nvfp4::decode_e4m3(static_cast<std::uint8_t>(c));
    const float vn = linear::nvfp4::decode_e4m3(static_cast<std::uint8_t>(c | 0x80));
    require(vn == -vp, "E4M3 sign symmetry");
    require(linear::nvfp4::encode_e4m3(vp) == static_cast<std::uint8_t>(c), "E4M3 + round-trip");
    if (c > 0) require(linear::nvfp4::encode_e4m3(vn) == static_cast<std::uint8_t>(c | 0x80), "E4M3 - round-trip");
  }
  require(linear::nvfp4::encode_e4m3(-1000.0f) == 0xFEu, "E4M3 negative saturation");
  require(linear::nvfp4::encode_e4m3(1000.0f) == 0x7Eu, "E4M3 positive saturation");

  for (int e = 0; e <= 254; ++e) {
    const float v = linear::nvfp4::decode_ue8m0(static_cast<std::uint8_t>(e));
    const float inv = linear::nvfp4::decode_ue8m0(static_cast<std::uint8_t>(254 - e));
    require(std::isfinite(v) && v > 0.0f, "UE8M0 positive finite");
    require(linear::nvfp4::encode_ue8m0_ceil(v) == static_cast<std::uint8_t>(e), "UE8M0 exact pow2 round-trip");
    if (e >= 1 && e <= 253) require(std::fabs(double(v) * double(inv) - 1.0) < 1e-6, "UE8M0 reciprocal");
  }
  require(linear::nvfp4::encode_ue8m0_ceil(0.0f) == 127u, "UE8M0 zero -> 1.0");
  require(linear::nvfp4::encode_ue8m0_ceil(1.01f) == 128u, "UE8M0 ceil 1.01 -> 2.0");

  Rng rng{777};
  const int m = 32, n = 64, k = 256;
  std::vector<float> x(std::size_t(m) * k), w(std::size_t(n) * k);
  for (auto& v : x) v = float(rng.normal());
  for (auto& v : w) v = float(rng.normal() * 0.1);
  for (int r = 0; r < m; ++r) x[std::size_t(r) * k + 7] *= 50.0f;

  std::vector<double> y_fp64(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi)
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) acc += double(x[std::size_t(mi) * k + c]) * double(w[std::size_t(ni) * k + c]);
      y_fp64[std::size_t(mi) * n + ni] = acc;
    }

  std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2)), sw(std::size_t(n) * (k / 16));
  float sw2 = 1.0f;
  linear::nvfp4::quantize_host(w.data(), n, k, qw.data(), sw.data(), &sw2, false, true);

  std::vector<std::uint8_t> qx_a8(std::size_t(m) * k), sx_a8(std::size_t(m) * (k / 32));
  linear::nvfp4::quantize_mxfp8_rows_host(x.data(), m, k, qx_a8.data(), sx_a8.data(), false);
  std::vector<double> y_a8(std::size_t(m) * n);
  linear::nvfp4::gemm_a8_reference_host(qx_a8.data(), sx_a8.data(), qw.data(), sw.data(), sw2, m, n, k, y_a8.data());

  const std::vector<double> y_a4 = eval_nvfp4_g16(x, w, m, n, k, false, true);
  const Metrics m_a4 = measure(y_fp64, y_a4);
  const Metrics m_a8 = measure(y_fp64, y_a8);
  std::printf("  [nvfp4a8 host 50x-out] NVFP4 W4A4: %.2f dB | NVFP4A8 W4A8-FP: %.2f dB\n", m_a4.sqnr_db, m_a8.sqnr_db);
  require(m_a8.sqnr_db > m_a4.sqnr_db + 2.0 && m_a8.sqnr_db > 19.5,
          "NVFP4A8 host reference must strictly beat NVFP4 W4A4 by >2 dB");
}

}

int main() {
  return check::run("kernels_nvfp4_format", [] {
    test_e2m1_roundtrip();
    test_ue4m3_roundtrip();
    test_quant_dequant_and_sf_layout();
    test_gpu_gating_and_options();
    test_act_scales_option();
    test_choose_sf_weighted();
    test_safetensors_nvfp4_detection();
    test_mxfp8_and_nvfp4a8_host();
    test_outlier_comparison();
  });
}

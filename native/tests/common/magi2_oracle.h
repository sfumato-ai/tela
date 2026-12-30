#pragma once

#include "common/l0_harness.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"

#include <seppia/gpu_facts.h>
#include <seppia/weights.h>
#include <seppia_shim/dense.h>
#include <seppia_shim/moe.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace tela::test::magi2 {

using tela::test::l0::DeviceArray;
using tela::test::l0::Rng;
using tela::test::l0::sz;
using tela::test::l0::to_f64;

inline seppia::gpu::Facts to_seppia_facts(const tela::gpu::Facts& f) noexcept {
  seppia::gpu::Facts out{};
  out.cc_major = f.cc / 10;
  out.cc_minor = f.cc % 10;
  out.sms = f.sms;
  out.smem_per_sm_bytes = static_cast<int>(f.smem_per_sm);
  out.smem_block_optin_bytes = static_cast<int>(f.smem);
  out.l2_bytes = f.l2;
  out.vram_bytes = f.vram;
  out.has_fp8 = f.has_fp8;
  out.has_block_scaled_mma = f.has_fp4;
  out.has_pdl = f.cc >= 90;
  return out;
}

inline seppia::kernels::moe::LaunchConfig to_moe_config(const tela::gpu::Facts& f) noexcept {
  seppia::kernels::moe::LaunchConfig cfg{};
  cfg.cc = f.cc;
  cfg.sms = f.sms;
  cfg.smem_block_optin_bytes = static_cast<int>(f.smem);
  cfg.has_fp8 = f.has_fp8;
  cfg.has_clusters = false;
  cfg.pdl = f.cc >= 90;
  cfg.l2_evict_first = false;
  cfg.block_scaled_mma = f.has_fp4;
  cfg.split_down = true;
  return cfg;
}

inline std::uint16_t f32_to_f16_bits_host(float v) noexcept {
  const __half h = __float2half_rn(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline void convrot256_f64(const double* in, double* out, int rows, int cols,
                           bool flip_sign_mutation = false) {
  TELA_TEST_CHECK(cols > 0 && (cols % 256) == 0);
  const int n_groups = cols / 256;
  std::array<double, 256> buf{};
  constexpr int k_strides[4] = {64, 16, 4, 1};
  for (int r = 0; r < rows; ++r) {
    const double* src = in + sz(r, cols);
    double* dst = out + sz(r, cols);
    for (int g = 0; g < n_groups; ++g) {
      std::memcpy(buf.data(), src + sz(g, 256), 256 * sizeof(double));
      for (int st = 0; st < 4; ++st) {
        const int stride = k_strides[st];
        const int step = stride * 4;
        for (int base = 0; base < 256; base += step) {
          for (int off = 0; off < stride; ++off) {
            const int i0 = base + off;
            const int i1 = i0 + stride;
            const int i2 = i1 + stride;
            const int i3 = i2 + stride;
            const double a0 = buf[static_cast<std::size_t>(i0)];
            const double a1 = buf[static_cast<std::size_t>(i1)];
            const double a2 = buf[static_cast<std::size_t>(i2)];
            const double a3 = buf[static_cast<std::size_t>(i3)];
            const double s = (a0 + a1) + (a2 + a3);
            if (flip_sign_mutation && st == 0) {
              buf[static_cast<std::size_t>(i0)] = 0.5 * (s - 2.0 * a0);
              buf[static_cast<std::size_t>(i1)] = 0.5 * (s - 2.0 * a1);
              buf[static_cast<std::size_t>(i2)] = 0.5 * (s - 2.0 * a2);
              buf[static_cast<std::size_t>(i3)] = 0.5 * (s - 2.0 * a3);
            } else {
              buf[static_cast<std::size_t>(i0)] = 0.5 * (s - 2.0 * a3);
              buf[static_cast<std::size_t>(i1)] = 0.5 * (s - 2.0 * a2);
              buf[static_cast<std::size_t>(i2)] = 0.5 * (s - 2.0 * a1);
              buf[static_cast<std::size_t>(i3)] = 0.5 * (s - 2.0 * a0);
            }
          }
        }
      }
      std::memcpy(dst + sz(g, 256), buf.data(), 256 * sizeof(double));
    }
  }
}

inline std::vector<double> fp64_gemm_f64(const std::vector<double>& x, const std::vector<double>& w,
                                         int m, int n, int k) {
  std::vector<double> y(sz(m, n), 0.0);
  for (int r = 0; r < m; ++r) {
    const double* xr = x.data() + sz(r, k);
    double* yr = y.data() + sz(r, n);
    for (int col = 0; col < n; ++col) {
      const double* wr = w.data() + sz(col, k);
      double acc = 0.0;
      for (int i = 0; i < k; ++i) acc += xr[i] * wr[i];
      yr[col] = acc;
    }
  }
  return y;
}

inline std::vector<double> fp64_gemm(const std::vector<__nv_bfloat16>& x, const std::vector<double>& w,
                                     int m, int n, int k) {
  std::vector<double> xd(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) xd[i] = to_f64(x[i]);
  return fp64_gemm_f64(xd, w, m, n, k);
}

inline double fp64_swiglu7(double gate, double up, bool mutate_drop_u_plus_1 = false,
                           bool mutate_drop_clamp = false) noexcept {
  const double gf = static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(gate))));
  const double uf = static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(up))));
  const double g = mutate_drop_clamp ? gf : std::min(gf, 7.0);
  const double u_clamped = mutate_drop_clamp ? uf : std::clamp(uf, -7.0, 7.0);
  const double u = mutate_drop_u_plus_1 ? u_clamped : (u_clamped + 1.0);
  const double xg = 1.702 * g;
  const double sig = (xg < -50.0) ? 0.0 : (1.0 / (1.0 + std::exp(-xg)));
  return (g * sig) * u;
}

struct TopkOracle {
  std::vector<std::int32_t> idx;
  std::vector<double> probs;
};

inline TopkOracle fp64_moe_topk(const std::vector<float>& logits, const std::vector<float>* bias,
                                int tokens, int experts, int top_k, double route_scale,
                                bool mutate_add_bias_to_probs = false) {
  TopkOracle out;
  out.idx.resize(sz(tokens, top_k));
  out.probs.resize(sz(tokens, top_k));
  std::vector<int> order(static_cast<std::size_t>(experts));
  for (int t = 0; t < tokens; ++t) {
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> sig(static_cast<std::size_t>(experts));
    std::vector<double> score(static_cast<std::size_t>(experts));
    for (int e = 0; e < experts; ++e) {
      const double lg = static_cast<double>(logits[sz(t, experts) + static_cast<std::size_t>(e)]);
      sig[static_cast<std::size_t>(e)] = 1.0 / (1.0 + std::exp(-lg));
      const double b = bias ? static_cast<double>((*bias)[static_cast<std::size_t>(e)]) : 0.0;
      score[static_cast<std::size_t>(e)] = sig[static_cast<std::size_t>(e)] + b;
    }
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
      const double sa = score[static_cast<std::size_t>(a)];
      const double sb = score[static_cast<std::size_t>(b)];
      if (sa != sb) return sa > sb;
      return a < b;
    });
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
      const int e = order[static_cast<std::size_t>(k)];
      out.idx[sz(t, top_k) + static_cast<std::size_t>(k)] = e;
      const double p = mutate_add_bias_to_probs ? score[static_cast<std::size_t>(e)]
                                                : sig[static_cast<std::size_t>(e)];
      out.probs[sz(t, top_k) + static_cast<std::size_t>(k)] = p;
      sum += p;
    }
    const double inv = route_scale / (sum + 1e-12);
    for (int k = 0; k < top_k; ++k) {
      out.probs[sz(t, top_k) + static_cast<std::size_t>(k)] *= inv;
    }
  }
  return out;
}

inline std::vector<double> fp64_moe_oracle(
    const std::vector<__nv_bfloat16>& x, const std::vector<std::int32_t>& idx,
    const std::vector<float>& wts, int tokens, int hidden, int inter, int top_k,
    const std::vector<std::vector<double>>& w13_by_expert,
    const std::vector<std::vector<double>>& w2_by_expert, seppia::weights::GateUpLayout layout,
    int convrot_groupsize = 0, bool mutate_swap_gate_up = false, bool mutate_drop_u_plus_1 = false,
    bool mutate_drop_clamp = false) {
  std::vector<double> x_in(sz(tokens, hidden));
  for (std::size_t i = 0; i < x.size(); ++i) x_in[i] = to_f64(x[i]);
  std::vector<double> x_use = x_in;
  if (convrot_groupsize == 256) {
    convrot256_f64(x_in.data(), x_use.data(), tokens, hidden);
  }

  std::vector<double> out(sz(tokens, hidden), 0.0);
  std::vector<double> act(static_cast<std::size_t>(inter));
  std::vector<double> act_rot(static_cast<std::size_t>(inter));
  for (int t = 0; t < tokens; ++t) {
    const double* xt = x_use.data() + sz(t, hidden);
    double* yt = out.data() + sz(t, hidden);
    for (int k = 0; k < top_k; ++k) {
      const int e = idx[sz(t, top_k) + static_cast<std::size_t>(k)];
      const double wt = static_cast<double>(wts[sz(t, top_k) + static_cast<std::size_t>(k)]);
      const std::vector<double>& w13 = w13_by_expert[static_cast<std::size_t>(e)];
      const std::vector<double>& w2 = w2_by_expert[static_cast<std::size_t>(e)];
      for (int i = 0; i < inter; ++i) {
        const int g_row = (layout == seppia::weights::GateUpLayout::split) ? i : (2 * i);
        const int u_row = (layout == seppia::weights::GateUpLayout::split) ? (inter + i) : (2 * i + 1);
        const double* wg = w13.data() + sz(mutate_swap_gate_up ? u_row : g_row, hidden);
        const double* wu = w13.data() + sz(mutate_swap_gate_up ? g_row : u_row, hidden);
        double gv = 0.0;
        double uv = 0.0;
        for (int c = 0; c < hidden; ++c) {
          gv += xt[c] * wg[c];
          uv += xt[c] * wu[c];
        }
        const double av = fp64_swiglu7(gv, uv, mutate_drop_u_plus_1, mutate_drop_clamp);
        act[static_cast<std::size_t>(i)] =
            static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(av))));
      }
      const double* act_ptr = act.data();
      if (convrot_groupsize == 256) {
        convrot256_f64(act.data(), act_rot.data(), 1, inter);
        act_ptr = act_rot.data();
      }
      for (int h = 0; h < hidden; ++h) {
        const double* w2r = w2.data() + sz(h, inter);
        double acc = 0.0;
        for (int i = 0; i < inter; ++i) acc += act_ptr[i] * w2r[i];
        yt[h] += wt * acc;
      }
    }
  }
  return out;
}

struct AsymW4A8Host {
  std::vector<std::uint8_t> codes;
  std::vector<float> codebook;
  std::vector<float> s_channel;
  std::vector<std::uint8_t> s_rel;
  int rows = 0;
  int cols = 0;
  int group_size = 16;
  int convrot_groupsize = 256;
};

inline AsymW4A8Host make_asym_w4a8_host(Rng& rng, int rows, int cols, int convrot_groupsize,
                                        double scale_mult = 1.0, int group_size = 16,
                                        bool asymmetric_halves = false) {
  static constexpr std::array<float, 16> k_lloyd_max = {
      -118.0f, -84.5f, -63.0f, -46.2f, -31.8f, -19.5f, -9.2f, -1.5f,
      4.5f,    13.2f,  24.0f,  36.8f,  51.5f,  69.0f,  91.0f, 122.0f,
  };
  // Valid positive finite E4M3FN encodings in [0.25, 2.0].
  static constexpr std::array<std::uint8_t, 12> k_e4m3_scales = {
      0x28u, 0x2Cu, 0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3Au, 0x3Cu, 0x3Eu, 0x40u, 0x42u,
  };
  AsymW4A8Host w;
  w.rows = rows;
  w.cols = cols;
  w.group_size = group_size;
  w.convrot_groupsize = convrot_groupsize;
  w.codebook.assign(k_lloyd_max.begin(), k_lloyd_max.end());
  w.codes.resize(sz(rows, cols / 2));
  w.s_channel.resize(static_cast<std::size_t>(rows));
  w.s_rel.resize(sz(rows, cols / group_size));

  const double base_sc = (scale_mult / 60.0) / std::sqrt(static_cast<double>(cols));
  for (int r = 0; r < rows; ++r) {
    const double asym_factor = (asymmetric_halves && r >= rows / 2) ? 1.85 : 0.72;
    w.s_channel[static_cast<std::size_t>(r)] =
        static_cast<float>((0.4 + 0.8 * rng.uniform()) * base_sc * asym_factor);
  }
  for (std::uint8_t& b : w.codes) {
    const std::uint8_t lo = static_cast<std::uint8_t>(rng.next() & 0x0Fu);
    const std::uint8_t hi = static_cast<std::uint8_t>(rng.next() & 0x0Fu);
    b = static_cast<std::uint8_t>(lo | (hi << 4));
  }
  for (std::uint8_t& s : w.s_rel) {
    s = k_e4m3_scales[rng.next() % k_e4m3_scales.size()];
  }
  return w;
}

inline std::vector<double> dequant_asym_w4a8_f64(const AsymW4A8Host& w) {
  std::vector<double> out(sz(w.rows, w.cols));
  const int n_groups = w.cols / w.group_size;
  for (int r = 0; r < w.rows; ++r) {
    const double sc = static_cast<double>(w.s_channel[static_cast<std::size_t>(r)]);
    const std::uint8_t* crow = w.codes.data() + sz(r, w.cols / 2);
    const std::uint8_t* srow = w.s_rel.data() + sz(r, n_groups);
    double* dst = out.data() + sz(r, w.cols);
    for (int k = 0; k < w.cols; ++k) {
      const std::uint8_t byte = crow[k >> 1];
      const std::uint8_t nib = (k & 1) ? static_cast<std::uint8_t>(byte >> 4)
                                       : static_cast<std::uint8_t>(byte & 0x0Fu);
      const float sr = tela::linear::asym_w4a8::decode_e4m3fn_f32(srow[k / w.group_size]);
      const float q_i8 = std::clamp(std::nearbyintf(w.codebook[nib] * sr), -127.0f, 127.0f);
      dst[k] = static_cast<double>(q_i8) * sc;
    }
  }
  return out;
}

struct DenseQuantBuf {
  DeviceArray<std::uint8_t> data;
  DeviceArray<std::uint8_t> scales;
  DeviceArray<std::uint8_t> zeros;
  DeviceArray<std::uint8_t> asym_codes;
  DeviceArray<float> asym_codebook;
  DeviceArray<float> asym_s_channel;
  DeviceArray<std::uint8_t> asym_s_rel;
  tela::linear::ext::Weight weight{};
  std::vector<double> dequant_f64;
};

inline DenseQuantBuf make_dense_bf16(Rng& rng, int rows, int cols) {
  DenseQuantBuf b;
  const double sc = 0.6 / std::sqrt(static_cast<double>(cols));
  const std::vector<__nv_bfloat16> h = tela::test::l0::randn_bf16(rng, sz(rows, cols), sc);
  b.data = DeviceArray<std::uint8_t>(sz(rows, cols) * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpy(b.data.get(), h.data(), b.data.bytes(), cudaMemcpyHostToDevice));
  b.dequant_f64.resize(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) b.dequant_f64[i] = to_f64(h[i]);
  b.weight.dense.data = b.data.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::bf16;
  return b;
}

inline DenseQuantBuf make_dense_int8_2s(Rng& rng, int rows, int cols, int convrot_groupsize) {
  DenseQuantBuf b;
  const double sc = 0.6 / std::sqrt(static_cast<double>(cols));
  std::vector<double> wf(sz(rows, cols));
  for (double& v : wf) v = rng.normal() * sc;
  std::vector<double> w_target = wf;
  if (convrot_groupsize == 256) {
    convrot256_f64(wf.data(), w_target.data(), rows, cols);
  }
  std::vector<std::int8_t> q(sz(rows, cols));
  std::vector<float> scales(static_cast<std::size_t>(rows));
  b.dequant_f64.resize(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    double amax = 0.0;
    for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(w_target[sz(r, cols) + c]));
    const float s = static_cast<float>(std::max(amax, 1e-8) / 127.0);
    scales[static_cast<std::size_t>(r)] = s;
    for (int c = 0; c < cols; ++c) {
      const int qi = std::clamp(static_cast<int>(std::nearbyint(w_target[sz(r, cols) + c] / double(s))), -127, 127);
      q[sz(r, cols) + c] = static_cast<std::int8_t>(qi);
      b.dequant_f64[sz(r, cols) + c] = static_cast<double>(qi) * static_cast<double>(s);
    }
  }
  b.data = DeviceArray<std::uint8_t>(q.size());
  CUDA_CHECK(cudaMemcpy(b.data.get(), q.data(), q.size(), cudaMemcpyHostToDevice));
  b.scales = DeviceArray<std::uint8_t>(scales.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpy(b.scales.get(), scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
  b.weight.dense.data = b.data.get();
  b.weight.dense.scales = b.scales.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::int8;
  b.weight.convrot_groupsize = convrot_groupsize;
  return b;
}

inline std::vector<double> gpu_dequant_dense_f64(const seppia::weights::Dense& w, cudaStream_t stream) {
  auto tmp = DeviceArray<__nv_bfloat16>::uninit(sz(w.rows, w.cols));
  seppia::kernels::dense::dequant_rows(w, tmp.get(), stream);
  tela::gpu::sync_download(stream);
  const std::vector<__nv_bfloat16> h = tmp.download();
  std::vector<double> out(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) out[i] = to_f64(h[i]);
  return out;
}

inline DenseQuantBuf make_dense_q8_0(Rng& rng, int rows, int cols, cudaStream_t stream) {
  DenseQuantBuf b;
  const double sc = 0.6 / std::sqrt(static_cast<double>(cols));
  const auto src_h = tela::test::l0::randn_bf16(rng, sz(rows, cols), sc);
  const DeviceArray<__nv_bfloat16> src_d(src_h);
  const std::size_t n_blocks = sz(rows, cols / 32);
  b.data = DeviceArray<std::uint8_t>::uninit(n_blocks * 34u);
  seppia::kernels::dense::pack_bf16_to_q8_0(src_d.get(), rows, cols, b.data.get(), stream);
  b.weight.dense.data = b.data.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::q8_0;
  b.dequant_f64 = gpu_dequant_dense_f64(b.weight.dense, stream);
  return b;
}

inline DenseQuantBuf make_dense_fp8(Rng& rng, int rows, int cols, cudaStream_t stream) {
  DenseQuantBuf b;
  const double sc = 0.6 / std::sqrt(static_cast<double>(cols));
  const auto src_h = tela::test::l0::randn_bf16(rng, sz(rows, cols), sc);
  const DeviceArray<__nv_bfloat16> src_d(src_h);
  b.data = DeviceArray<std::uint8_t>::uninit(sz(rows, cols));
  b.scales = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(rows) * sizeof(float));
  seppia::kernels::dense::quantize_fp8_rows(src_d.get(), rows, cols, b.data.get(),
                                            reinterpret_cast<float*>(b.scales.get()), stream);
  tela::gpu::sync_download(stream);
  b.weight.dense.data = b.data.get();
  b.weight.dense.scales = b.scales.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::fp8_e4m3;
  b.dequant_f64 = gpu_dequant_dense_f64(b.weight.dense, stream);
  return b;
}

inline DenseQuantBuf make_dense_nvfp4(Rng& rng, int rows, int cols, cudaStream_t stream) {
  static constexpr std::array<std::uint8_t, 8> k_e4m3 = {0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x42u};
  DenseQuantBuf b;
  std::vector<std::uint8_t> codes(sz(rows, cols / 2));
  std::vector<std::uint8_t> scales(sz(rows, cols / 16));
  for (std::uint8_t& c : codes) c = static_cast<std::uint8_t>(rng.next() & 0xFFu);
  for (std::uint8_t& s : scales) s = k_e4m3[rng.next() % k_e4m3.size()];
  b.data = DeviceArray<std::uint8_t>(codes);
  b.scales = DeviceArray<std::uint8_t>(scales);
  b.weight.dense.data = b.data.get();
  b.weight.dense.scales = b.scales.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::nvfp4;
  b.weight.dense.global_scale = static_cast<float>(0.25 / std::sqrt(static_cast<double>(cols)));
  b.dequant_f64 = gpu_dequant_dense_f64(b.weight.dense, stream);
  return b;
}

struct WireBlockMXFP4 {
  std::uint8_t e;
  std::uint8_t qs[16];
};
static_assert(sizeof(WireBlockMXFP4) == seppia::weights::format_spec(seppia::weights::QuantFormat::mxfp4).block_bytes);

struct WireBlockQ2_K {
  std::uint8_t scales[16];
  std::uint8_t qs[64];
  std::uint16_t d;
  std::uint16_t dmin;
};
static_assert(sizeof(WireBlockQ2_K) == seppia::weights::format_spec(seppia::weights::QuantFormat::q2_k).block_bytes);

struct WireBlockQ4_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(WireBlockQ4_K) == seppia::weights::format_spec(seppia::weights::QuantFormat::q4_k).block_bytes);

struct WireBlockIQ2_S {
  std::uint16_t d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t scales[8];
};
static_assert(sizeof(WireBlockIQ2_S) == seppia::weights::format_spec(seppia::weights::QuantFormat::iq2_s).block_bytes);

inline DenseQuantBuf make_dense_q4_k(Rng& rng, int rows, int cols, cudaStream_t stream) {
  DenseQuantBuf b;
  const std::size_t n_blks = sz(rows, cols / 256);
  std::vector<WireBlockQ4_K> blks(n_blks);
  const float base = static_cast<float>(0.015 / std::sqrt(static_cast<double>(cols)));
  for (auto& blk : blks) {
    blk.d = f32_to_f16_bits_host(base * static_cast<float>(0.5 + rng.uniform()));
    blk.dmin = f32_to_f16_bits_host(base * static_cast<float>(0.2 + 0.5 * rng.uniform()));
    for (std::uint8_t& sc : blk.scales) sc = static_cast<std::uint8_t>(1u + (rng.next() % 23u));
    for (std::uint8_t& q : blk.qs) q = static_cast<std::uint8_t>(rng.next() & 0xFFu);
  }
  b.data = DeviceArray<std::uint8_t>(n_blks * sizeof(WireBlockQ4_K));
  CUDA_CHECK(cudaMemcpy(b.data.get(), blks.data(), b.data.bytes(), cudaMemcpyHostToDevice));
  b.weight.dense.data = b.data.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::q4_k;
  b.dequant_f64 = gpu_dequant_dense_f64(b.weight.dense, stream);
  return b;
}

inline DenseQuantBuf make_dense_exl3(Rng& rng, int rows, int cols, int bits, cudaStream_t stream) {
  DenseQuantBuf b;
  const std::size_t n_words = (sz(rows, cols) / 32u) * static_cast<std::size_t>(bits);
  std::vector<std::uint32_t> raw(n_words);
  for (std::uint32_t& w : raw) w = static_cast<std::uint32_t>(rng.next());
  std::vector<__half> suh(static_cast<std::size_t>(cols));
  std::vector<__half> svh(static_cast<std::size_t>(rows));
  const double sc = 0.35 / std::sqrt(static_cast<double>(cols));
  for (__half& v : suh) v = __float2half_rn(static_cast<float>((rng.next() & 1u) ? 1.0 : -1.0));
  for (__half& v : svh) v = __float2half_rn(static_cast<float>((0.4 + 0.8 * rng.uniform()) * sc));

  const DeviceArray<std::uint32_t> raw_d(raw);
  b.data = DeviceArray<std::uint8_t>::uninit(n_words * sizeof(std::uint32_t));
  seppia::kernels::dense::exl3_repack_strips(raw_d.get(), b.data.get(), rows, cols, bits, stream);
  b.scales = DeviceArray<std::uint8_t>(suh.size() * sizeof(__half));
  CUDA_CHECK(cudaMemcpy(b.scales.get(), suh.data(), b.scales.bytes(), cudaMemcpyHostToDevice));
  b.zeros = DeviceArray<std::uint8_t>(svh.size() * sizeof(__half));
  CUDA_CHECK(cudaMemcpy(b.zeros.get(), svh.data(), b.zeros.bytes(), cudaMemcpyHostToDevice));
  tela::gpu::sync_download(stream);

  b.weight.dense.data = b.data.get();
  b.weight.dense.scales = b.scales.get();
  b.weight.dense.zeros = b.zeros.get();
  b.weight.dense.rows = rows;
  b.weight.dense.cols = cols;
  b.weight.dense.format = seppia::weights::QuantFormat::exl3;
  b.weight.dense.exl3_bits = static_cast<std::uint8_t>(bits);
  b.weight.dense.exl3_codebook = static_cast<std::uint8_t>(seppia::weights::Exl3Codebook::mcg);
  b.weight.dense.exl3_flags = seppia::weights::k_exl3_flag_strips;
  b.dequant_f64 = gpu_dequant_dense_f64(b.weight.dense, stream);
  return b;
}

inline DenseQuantBuf make_dense_asym_w4a8(Rng& rng, int rows, int cols, int convrot_groupsize) {
  DenseQuantBuf b;
  const AsymW4A8Host h = make_asym_w4a8_host(rng, rows, cols, convrot_groupsize, 0.5);
  b.asym_codes = DeviceArray<std::uint8_t>(h.codes);
  b.asym_codebook = DeviceArray<float>(h.codebook);
  b.asym_s_channel = DeviceArray<float>(h.s_channel);
  b.asym_s_rel = DeviceArray<std::uint8_t>(h.s_rel);
  b.weight.is_asym_w4a8 = true;
  b.weight.convrot_groupsize = convrot_groupsize;
  b.weight.asym.codes = b.asym_codes.get();
  b.weight.asym.codebook = b.asym_codebook.get();
  b.weight.asym.s_channel = b.asym_s_channel.get();
  b.weight.asym.s_rel = b.asym_s_rel.get();
  b.weight.asym.rows = rows;
  b.weight.asym.cols = cols;
  b.weight.asym.group_size = h.group_size;
  b.weight.asym.convrot_groupsize = convrot_groupsize;
  b.dequant_f64 = dequant_asym_w4a8_f64(h);
  return b;
}

}  // namespace tela::test::magi2

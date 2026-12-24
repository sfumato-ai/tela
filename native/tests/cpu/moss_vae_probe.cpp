// Flux2 (MOSS-Image) VAE decode-face gate.
//
// Numeric ground truth (three-source cross-check): the reference MOSS pipeline source
// :431-438 (BN denorm -> patch shuffle ->
// post_quant_conv -> decoder -> clamp(-1,1) -> denormalize*255 round), HF diffusers raw sources
// (Upsample2D nearest-x2 -> conv3x3 pad1 fused gather; ResnetBlock2D GN(32g, eps=1e-6)+SiLU chain
// + optional 1x1 shortcut; UpDecoderBlock2D resnets-before-upsamplers), and direct checkpoint key
// evidence (unispace autoencoder_flux2.py inventory walk).
//
// Legs:
//   U (hermetic GPU): kernel-unit exact oracles against double host references -- denorm+shuffle
//     index math, GroupNorm partial/combine/apply (E[x^2]-E[x]^2 combine form, SiLU fusion),
//     im2col plain/nearest bounds semantics (zero pad ring on the INTERMEDIATE extent), scatter
//     strip round-trip, scaled row softmax, transpose identities, 1x1 conv+bias, and the byte-leg
//     rounding table (rint half-to-even probed exactly at s==0.5 -> 128, plus a j-grid sweep).
//   S (hermetic GPU): synthetic mini VAE checkpoint -- strict structural probe pass, full-graph
//     decode smoke at latent 2x2 (image 32x32), determinism across repeated calls.
//   N (hermetic GPU): validation negatives -- unloaded decoder, missing tensor, shortcut
//     invariant violation, packed-channel mismatch at decode time.
//   R (real tree, skips cleanly when absent or no CUDA): .scratch/T2A/moss/vae weights loaded and
//     a 4x4 latent decoded end-to-end to 64x64 bytes (finiteness/variance sanity, arena printed).
#include "check.h"
#include "core/safetensors.h"
#include "models/moss/kernels/vae_ops.h"
#include "models/moss/vae.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace vo = moss::vae_ops;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

struct Rng {
  std::mt19937_64 eng{0xF1A6E'C0DEu};
  float uniform(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(eng);
  }
};

struct DevBuf {
  void* ptr = nullptr;
  void alloc(std::size_t bytes) { CUDA_OK(cudaMalloc(&ptr, bytes)); }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
  ~DevBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
};

template <class T>
void upload(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  CUDA_OK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}
template <class T>
std::vector<T> download(const T* src, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_OK(cudaMemcpyAsync(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_OK(cudaStreamSynchronize(stream));
  return out;
}

float silu_f(double v) noexcept { return static_cast<float>(v / (1.0 + std::exp(-v))); }

constexpr double k_close = 3e-3;  // fp32 accumulation slack vs the double oracle

// ---- Leg U: kernel-unit exact oracles ----------------------------------------------------------

void leg_denorm_shuffle(cudaStream_t stream) {
  Rng rng;
  constexpr int pc = 8, h = 2, w = 3;         // packed grid; zl = 2 -> shuffled [2][4][6]
  constexpr int hl = h, wl = w;               // alias for readability
  std::vector<float> z(pc * hl * wl), mean(pc), var(pc);
  for (auto& v : z) v = rng.uniform(-2.0f, 2.0f);
  for (auto& v : mean) v = rng.uniform(-0.5f, 0.5f);
  for (auto& v : var) v = rng.uniform(0.2f, 1.5f);

  DevBuf z_d, m_d, v_d, o_d;
  z_d.alloc(z.size() * sizeof(float));
  m_d.alloc(mean.size() * sizeof(float));
  v_d.alloc(var.size() * sizeof(float));
  const long out_n = (pc / 4) * static_cast<long>(2 * hl) * (2 * wl);
  o_d.alloc(static_cast<std::size_t>(out_n) * sizeof(float));
  upload(z_d.as<float>(), z, stream);
  upload(m_d.as<float>(), mean, stream);
  upload(v_d.as<float>(), var, stream);
  vo::denorm_shuffle_f32(o_d.as<float>(), z_d.as<float>(), m_d.as<float>(), v_d.as<float>(), moss::k_vae_bn_eps, pc,
                         hl, wl, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  const auto got = download(o_d.as<float>(), static_cast<std::size_t>(out_n), stream);

  for (int c2 = 0; c2 < pc / 4; ++c2) {
    for (int yp = 0; yp < 2 * hl; ++yp) {
      for (int xp = 0; xp < 2 * wl; ++xp) {
        const int c = c2 * 4 + (yp % 2) * 2 + (xp % 2);
        const int y = yp / 2, x = xp / 2;
        const double den = static_cast<double>(z[(static_cast<size_t>(c) * hl + y) * wl + x]) *
                               std::sqrt(static_cast<double>(var[c]) + moss::k_vae_bn_eps) +
                           mean[c];
        const double g = got[(static_cast<size_t>(c2) * 2 * hl + yp) * 2 * wl + xp];
        check::require(std::fabs(g - den) < k_close,
                       "denorm_shuffle index/value mismatch at (" + std::to_string(c2) + "," +
                           std::to_string(yp) + "," + std::to_string(xp) + ")");
      }
    }
  }
}

void leg_group_norm(cudaStream_t stream) {
  Rng rng;
  constexpr int ch = 64, groups = moss::k_vae_groups, hw = 5 * 7;  // non-square, below chunk cap
  const int c_per_g = ch / groups;
  std::vector<float> x(static_cast<size_t>(ch) * hw);
  std::vector<float> gw(ch), gb(ch);
  for (auto& v : x) v = rng.uniform(-1.5f, 1.5f);
  for (auto& v : gw) v = rng.uniform(0.5f, 1.5f);
  for (auto& v : gb) v = rng.uniform(-0.3f, 0.3f);

  const long n_chunks = vo::group_norm_chunk_count(hw);
  const std::size_t ws_bytes = vo::group_norm_stats_workspace_bytes(hw, groups);
  DevBuf x_d, w_d, b_d, ws_d, st_d, o_d;
  x_d.alloc(x.size() * sizeof(float));
  w_d.alloc(gw.size() * sizeof(float));
  b_d.alloc(gb.size() * sizeof(float));
  ws_d.alloc(ws_bytes);
  st_d.alloc(static_cast<std::size_t>(groups) * 2 * sizeof(float));
  o_d.alloc(x.size() * sizeof(float));
  upload(x_d.as<float>(), x, stream);
  upload(w_d.as<float>(), gw, stream);
  upload(b_d.as<float>(), gb, stream);

  float* sq = ws_d.as<float>();
  float* sm = sq + static_cast<size_t>(groups) * static_cast<size_t>(n_chunks);
  vo::group_norm_partial_f32(sq, sm, ws_d.ptr, x_d.as<float>(), hw, c_per_g, groups, 0, stream);
  vo::group_norm_combine_f32(st_d.as<float>(), sq, sm, hw, c_per_g, groups, moss::k_vae_gn_eps, stream);
  vo::group_norm_apply_f32(o_d.as<float>(), x_d.as<float>(), st_d.as<float>(), w_d.as<float>(), b_d.as<float>(), hw,
                           c_per_g, groups, /*silu=*/true, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  const auto got = download(o_d.as<float>(), x.size(), stream);

  for (int g = 0; g < groups; ++g) {
    double s = 0, s2 = 0;
    const long base_n = static_cast<long>(g) * c_per_g * hw;
    for (long i = 0; i < static_cast<long>(c_per_g) * hw; ++i) {
      const double v = x[base_n + i];
      s += v;
      s2 += v * v;
    }
    const double n = static_cast<double>(c_per_g) * hw;
    const double mu = s / n;
    const double rstd = 1.0 / std::sqrt(s2 / n - mu * mu + moss::k_vae_gn_eps);
    for (int cc = 0; cc < c_per_g; ++cc) {
      const int channel = g * c_per_g + cc;
      for (int p = 0; p < hw; ++p) {
        const double normed = (x[(static_cast<size_t>(channel) * hw) + p] - mu) * rstd;
        const double want = silu_f(normed * gw[channel] + gb[channel]);
        const double gotv = got[(static_cast<size_t>(channel) * hw) + p];
        check::require(std::fabs(gotv - want) < k_close,
                       "group_norm value mismatch at group " + std::to_string(g) + " px " +
                           std::to_string(p));
      }
    }
  }
}

// im2col: plain pad-1 ring, then the nearest-x2 fused bounds semantics on the INTERMEDIATE extent.
void leg_im2col(cudaStream_t stream) {
  Rng rng;
  constexpr int h_in = 2, w_in = 3, cin = 2;
  std::vector<float> x(cin * h_in * w_in);
  for (auto& v : x) v = rng.uniform(-1.0f, 1.0f);
  DevBuf x_d, col_plain, col_near;
  x_d.alloc(x.size() * sizeof(float));
  upload(x_d.as<float>(), x, stream);

  auto at = [&](int i, int sy, int sx) -> double {
    if (sy < 0 || sy >= h_in || sx < 0 || sx >= w_in) return 0.0;
    return x[(static_cast<size_t>(i) * h_in + sy) * w_in + sx];
  };

  // Plain mode, full height as one band.
  const long plain_n = static_cast<long>(h_in) * w_in * (9 * cin);
  col_plain.alloc(static_cast<std::size_t>(plain_n) * sizeof(float));
  vo::im2col_band_f32(col_plain.as<float>(), x_d.as<float>(), h_in, w_in, cin, 0, h_in, false, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    const auto got = download(col_plain.as<float>(), static_cast<std::size_t>(plain_n), stream);
    for (int y = 0; y < h_in; ++y) {
      for (int xx = 0; xx < w_in; ++xx) {
        for (int i = 0; i < cin; ++i) {
          for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
              const long idx = ((static_cast<long>(y) * w_in + xx) * (9 * cin)) + ((i * 9 + ky * 3 + kx));
              check::require(std::fabs(static_cast<double>(got[idx]) - at(i, y + ky - 1, xx + kx - 1)) < 1e-6,
                             "im2col plain mismatch");
            }
          }
        }
      }
    }
  }

  // Nearest mode over a partial band [1,2): rows of the OUTPUT (intermediate extent 2*h_in = 4).
  const long near_rows = 1;  // single row y=1
  const long near_n = near_rows * (2 * w_in) * (9 * cin);
  col_near.alloc(static_cast<std::size_t>(near_n) * sizeof(float));
  vo::im2col_band_f32(col_near.as<float>(), x_d.as<float>(), h_in, w_in, cin, 1, 2, true, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    const auto got = download(col_near.as<float>(), static_cast<std::size_t>(near_n), stream);
    const int ih = 2 * h_in, iw = 2 * w_in;
    for (long yy = 0; yy < near_rows; ++yy) {
      const int y = 1 + static_cast<int>(yy);  // absolute output row inside the intermediate extent
      for (int xx = 0; xx < iw; ++xx) {
        for (int i = 0; i < cin; ++i) {
          for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
              const int sy = y + ky - 1, sx = xx + kx - 1;
              const double want = (sy >= 0 && sy < ih && sx >= 0 && sx < iw) ? at(i, sy >> 1, sx >> 1) : 0.0;
              const long idx = (yy * iw + xx) * (9 * cin) + (i * 9 + ky * 3 + kx);
              check::require(std::fabs(static_cast<double>(got[idx]) - want) < 1e-6, "im2col nearest mismatch");
            }
          }
        }
      }
    }
  }
}

void leg_scatter_softmax_transpose_conv1x1(cudaStream_t stream) {
  Rng rng;
  // scatter_strip: plane[o*stride + (row0+y)*w_out + x] = strip[(y*w_out+x)*cout + o]
  constexpr int cout_ = 3, w_out = 5, stride = 7 * w_out, row0 = 2, band_px = 2 * w_out;
  std::vector<float> strip(static_cast<size_t>(band_px) * cout_, 0.0f), plane(stride * cout_, -7.0f);
  for (size_t i = 0; i < strip.size(); ++i) strip[i] = static_cast<float>(i % 13) * 0.25f;
  plane.assign(static_cast<size_t>(stride) * cout_, -7.0f);
  DevBuf s_d, p_d;
  s_d.alloc(strip.size() * sizeof(float));
  p_d.alloc(plane.size() * sizeof(float));
  upload(s_d.as<float>(), strip, stream);
  upload(p_d.as<float>(), plane, stream);
  vo::scatter_strip_f32(p_d.as<float>(), s_d.as<float>(), w_out, stride, row0, band_px, cout_, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    const auto got = download(p_d.as<float>(), plane.size(), stream);
    for (int o = 0; o < cout_; ++o) {
      for (int y = 0; y < 2; ++y) {
        for (int xx = 0; xx < w_out; ++xx) {
          const float want = strip[(static_cast<size_t>(y) * w_out + xx) * cout_ + o];
          check::require(got[static_cast<size_t>(o) * stride + (row0 + y) * w_out + xx] == want,
                         "scatter_strip index mismatch");
        }
      }
    }
  }

  // row_softmax_scaled on [2,3], scale=0.5 -- hand-computed probabilities.
  std::vector<float> s = {2.0f, 0.0f, -2.0f, 0.0f, 4.0f, 1.0f};
  DevBuf s2_d;
  s2_d.alloc(s.size() * sizeof(float));
  upload(s2_d.as<float>(), s, stream);
  vo::row_softmax_scaled_f32(s2_d.as<float>(), 2, 3, 0.5f, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    const auto got = download(s2_d.as<float>(), s.size(), stream);
    auto softmax_row = [&](const float* r, double sc) {
      double m = -1e300;
      for (int c = 0; c < 3; ++c) m = std::max(m, r[c] * sc);
      double sum = 0;
      std::vector<double> e(3);
      for (int c = 0; c < 3; ++c) {
        e[c] = std::exp(r[c] * sc - m);
        sum += e[c];
      }
      for (int c = 0; c < 3; ++c) e[c] /= sum;  // normalize -- probabilities, not raw exponentials
      return e;
    };
    auto p0 = softmax_row(&s[0], 0.5), p1 = softmax_row(&s[3], 0.5);
    for (int c = 0; c < 3; ++c) {
      check::require(std::fabs(got[c] - p0[c]) < 1e-5 && std::fabs(got[3 + c] - p1[c]) < 1e-5,
                     "row_softmax_scaled value mismatch");
    }
    check::require(std::fabs(got[0] + got[1] + got[2] - 1.0) < 1e-5, "softmax rows must sum to 1");
  }

  // Transposes: pure data movement both directions (bitwise identity).
  constexpr int px = 9, chn = 5;
  std::vector<float> nchw(static_cast<size_t>(px) * chn);
  for (size_t i = 0; i < nchw.size(); ++i) nchw[i] = static_cast<float>(i) * 0.125f;
  DevBuf a_d, b_d, c_d;
  a_d.alloc(nchw.size() * sizeof(float));
  b_d.alloc(nchw.size() * sizeof(float));
  c_d.alloc(nchw.size() * sizeof(float));
  upload(a_d.as<float>(), nchw, stream);
  vo::transpose_nchw_to_pxc_f32(b_d.as<float>(), a_d.as<float>(), px, chn, stream);
  vo::transpose_pxc_to_nchw_f32(c_d.as<float>(), b_d.as<float>(), px, chn, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    const auto got = download(c_d.as<float>(), nchw.size(), stream);
    const auto mid = download(b_d.as<float>(), nchw.size(), stream);
    for (int p = 0; p < px; ++p) {
      for (int c = 0; c < chn; ++c) {
        check::require(mid[static_cast<size_t>(p) * chn + c] == nchw[static_cast<size_t>(c) * px + p],
                       "nchw->pxc mapping broken");
      }
    }
    check::require(got == nchw, "pxc->nchw round-trip is not the identity");
  }

  // 1x1 conv with bias, tiny deterministic mix.
  constexpr int co = 3, ci = 2, pix = 5;
  std::vector<float> xw(static_cast<size_t>(pix) * ci), ww(static_cast<size_t>(co) * ci), wb(co);
  for (auto& v : xw) v = rng.uniform(-1, 1);
  for (auto& v : ww) v = rng.uniform(-1, 1);
  for (auto& v : wb) v = rng.uniform(-1, 1);
  DevBuf x3_d, w3_d, b3_d, o3_d;
  x3_d.alloc(xw.size() * sizeof(float));
  w3_d.alloc(ww.size() * sizeof(float));
  b3_d.alloc(wb.size() * sizeof(float));
  o3_d.alloc(static_cast<size_t>(pix) * co * sizeof(float));
  upload(x3_d.as<float>(), xw, stream);
  upload(w3_d.as<float>(), ww, stream);  // Conv1x1W carries DEVICE pointers -- kernel derefs them
  upload(b3_d.as<float>(), wb, stream);
  vo::conv1x1_f32(o3_d.as<float>(), x3_d.as<float>(), vo::Conv1x1W{w3_d.as<float>(), b3_d.as<float>()}, pix, ci, co,
                  stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    // Kernel contract mirrors post_quant_conv usage: NCHW-style planes on BOTH sides --
    // out[o*pixels + p] = b[o] + sum_i w[o,i]*x[i*pixels + p].
    const auto got = download(o3_d.as<float>(), static_cast<size_t>(pix) * co, stream);
    for (int p = 0; p < pix; ++p) {
      for (int o = 0; o < co; ++o) {
        double acc = wb[o];
        for (int i = 0; i < ci; ++i) acc += static_cast<double>(ww[o * ci + i]) * xw[i * pix + p];
        check::require(std::fabs(got[o * pix + p] - acc) < k_close, "conv1x1 value mismatch");
      }
    }
  }
}

void leg_clamp_u8(cudaStream_t stream) {
  // Byte-leg rounding table: clamp -> *0.5+0.5 -> clamp -> rint(v*255) half-to-even.
  std::vector<float> vals;
  vals.push_back(-5.0f);   // clamps low  -> 0
  vals.push_back(5.0f);    // clamps high -> 255
  vals.push_back(0.0f);    // s == exactly 0.5 -> 127.5 -> rint even -> 128
  for (int j = 0; j <= 255; ++j) vals.push_back(-1.0f + 2.0f * static_cast<float>(j) / 255.0f);
  Rng rng;
  for (int i = 0; i < 64; ++i) vals.push_back(rng.uniform(-1.2f, 1.2f));

  DevBuf f_d, u_d;
  f_d.alloc(vals.size() * sizeof(float));
  u_d.alloc(vals.size());
  upload(f_d.as<float>(), vals, stream);
  vo::clamp_scale_u8(u_d.as<std::uint8_t>(), f_d.as<float>(), vals.size(), stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  const auto got = download(u_d.as<std::uint8_t>(), vals.size(), stream);

  auto expect = [](float v) -> int {
    const float t = std::min(std::max(v, -1.0f), 1.0f);          // defensive upstream clamp
    float s = t * 0.5f + 0.5f;                                    // denormalize
    s = std::min(std::max(s, 0.0f), 1.0f);                        // VaeImageProcessor.clamp(0,1)
    return static_cast<int>(std::nearbyint(static_cast<double>(s) * 255.0));
  };
  check::require(expect(0.0f) == 128, "probe premise broken: 0.0 must land on the .5 tie");
  // Grid entries land exactly on integers (not ties); deliberate clamp/tie heads demand equality.
  // Random tails get ±1 slack -- fma contraction in the device denormalize can nudge an
  // accidental near-.5 input across the rounding line; anything worse than that is a real bug.
  const size_t exact_head = 3;  // {-5, +5, 0}
  for (size_t i = 0; i < vals.size(); ++i) {
    const int want = expect(vals[i]);
    const bool exact_zone = i < exact_head || (i >= exact_head && i < exact_head + 256);
    if (exact_zone) {
      check::require(got[i] == static_cast<unsigned char>(want),
                     "clamp_scale_u8 exact byte mismatch at index " + std::to_string(i));
    } else {
      check::require(std::abs(int(got[i]) - want) <= 1, "clamp_scale_u8 off-by-more-than-one at index " +
                                                            std::to_string(i));
    }
  }
  check::require(got[2] == 128, "half-to-even tie at 0.0 -> expected 128");
}

// ---- Legs S/N: synthetic checkpoint graph smoke -------------------------------------------------

struct Spec {
  std::string key;
  std::vector<int64_t> shape;
};

Spec mk(const std::string& key, std::initializer_list<int64_t> dims) { return Spec{key, dims}; }

std::vector<Spec> synth_specs() {
  // Minimal family-conformant skeleton: packed=16 (zl=4), base=64, lvl2 r0 transitions 64->32
  // (with its conv_shortcut pair), no upsampler at level 3. GN divisibility holds everywhere.
  std::vector<Spec> sp;
  sp.push_back(mk("bn.running_mean", {16}));
  sp.push_back(mk("bn.running_var", {16}));
  sp.push_back(mk("post_quant_conv.weight", {4, 4, 1, 1}));
  sp.push_back(mk("post_quant_conv.bias", {4}));
  sp.push_back(mk("decoder.conv_in.weight", {64, 4, 3, 3}));
  sp.push_back(mk("decoder.conv_in.bias", {64}));
  auto resnet = [&](const std::string& p, int cin, int co) {
    sp.push_back(mk(p + ".norm1.weight", {cin}));
    sp.push_back(mk(p + ".norm1.bias", {cin}));
    sp.push_back(mk(p + ".conv1.weight", {co, cin, 3, 3}));
    sp.push_back(mk(p + ".conv1.bias", {co}));
    sp.push_back(mk(p + ".norm2.weight", {co}));
    sp.push_back(mk(p + ".norm2.bias", {co}));
    sp.push_back(mk(p + ".conv2.weight", {co, co, 3, 3}));
    sp.push_back(mk(p + ".conv2.bias", {co}));
    if (cin != co) {
      sp.push_back(mk(p + ".conv_shortcut.weight", {co, cin, 1, 1}));
      sp.push_back(mk(p + ".conv_shortcut.bias", {co}));
    }
  };
  resnet("decoder.mid_block.resnets.0", 64, 64);
  resnet("decoder.mid_block.resnets.1", 64, 64);
  for (const std::string& suf : {std::string(".group_norm.weight"), std::string(".group_norm.bias"),
                                 std::string(".to_q.weight"), std::string(".to_q.bias"),
                                 std::string(".to_k.weight"), std::string(".to_k.bias"),
                                 std::string(".to_v.weight"), std::string(".to_v.bias"),
                                 std::string(".to_out.0.weight"), std::string(".to_out.0.bias")}) {
    const std::string k = "decoder.mid_block.attentions.0" + suf;
    const bool linear_weight = suf.find("weight") != std::string::npos &&
                               suf.find(".group_norm.") == std::string::npos;
    sp.push_back(linear_weight ? mk(k, {64, 64}) : mk(k, {64}));
  }
  int running = 64;
  for (int lvl = 0; lvl < 4; ++lvl) {
    for (int r = 0; r < 3; ++r) {
      const int co = (lvl == 2 && r == 0) ? 32 : running;  // the single channel transition
      resnet("decoder.up_blocks." + std::to_string(lvl) + ".resnets." + std::to_string(r), running, co);
      running = co;
    }
    if (lvl < 3) {
      sp.push_back(mk("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.weight",
                      {running, running, 3, 3}));
      sp.push_back(mk("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.bias", {running}));
    }
  }
  sp.push_back(mk("decoder.conv_norm_out.weight", {32}));
  sp.push_back(mk("decoder.conv_norm_out.bias", {32}));
  sp.push_back(mk("decoder.conv_out.weight", {3, 32, 3, 3}));
  sp.push_back(mk("decoder.conv_out.bias", {3}));
  return sp;
}

void emit_synthetic(const fs::path& file, const std::vector<Spec>& specs, const std::string& skip_key = {}) {
  Rng rng;
  std::vector<std::pair<std::string, TensorView>> views;
  std::vector<std::vector<float>> storage;
  for (const Spec& s : specs) {
    if (!skip_key.empty() && s.key == skip_key) continue;
    size_t n = 1;
    for (auto d : s.shape) n *= static_cast<size_t>(d);
    storage.emplace_back(n);
    auto& buf = storage.back();
    const bool vec_w = s.shape.size() > 1 && s.key.find("weight") != std::string::npos;
    const bool bn_var = s.key.find("running_var") != std::string::npos;
    for (size_t i = 0; i < n; ++i) {
      // running_var must stay positive -- denorm takes sqrt(var + eps).
      buf[i] = bn_var   ? rng.uniform(0.2f, 1.5f)
               : vec_w  ? rng.uniform(-0.35f, 0.35f)
                        : rng.uniform(-0.8f, 0.8f);
    }
    views.push_back({s.key, TensorView{Dtype::f32, s.shape, reinterpret_cast<const std::byte*>(buf.data()),
                                       n * sizeof(float), 0}});
  }
  write_safetensors(file, views);
}

template <class F>
bool throws_invalid_arg(F&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}
template <class F>
bool throws_runtime_error(F&& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

void leg_graph_smoke(cudaStream_t stream, const fs::path& dir) {
  emit_synthetic(dir / "vae_mini.safetensors", synth_specs());
  const auto st = std::make_shared<Safetensors>(dir / "vae_mini.safetensors");
  moss::Flux2VaeDecoder vae;
  vae.load(*st, stream);
  check::require(vae.loaded(), "synthetic VAE failed to load");
  check::require(vae.packed_channels() == 16 && vae.latent_channels() == 4, "synthetic channel probe wrong");
  check::require(vae.base_dim() == 64, "synthetic base dim probe wrong");
  check::require(vae.arena_bytes() > 0, "synthetic arena empty");

  // latent 2x2 packed -> image 32x32 after shuffle (x2) and three upsamplers (x8 total).
  Rng rng;
  constexpr int lh = 2, lw = 2, pc = 16;
  std::vector<float> z(static_cast<size_t>(pc) * lh * lw);
  for (auto& v : z) v = rng.uniform(-1.5f, 1.5f);
  DevBuf z_d;
  z_d.alloc(z.size() * sizeof(float));
  upload(z_d.as<float>(), z, stream);

  const auto rgb1 = moss::decode_flux2_rgb(vae, z_d.as<float>(), lh, lw, pc, stream);
  const std::size_t want_px = static_cast<std::size_t>(32 * 32 * 3);
  check::require(rgb1.size() == want_px, "synthetic decode produced wrong byte count");
  const auto rgb2 = moss::decode_flux2_rgb(vae, z_d.as<float>(), lh, lw, pc, stream);
  check::require(rgb1 == rgb2, "decode is not deterministic across calls");

  long long sum = 0;
  int distinct[256] = {0};
  for (unsigned char b : rgb1) {
    sum += b;
    distinct[b] = 1;
  }
  int ndistinct = 0;
  for (int d : distinct) ndistinct += d;
  check::require(ndistinct >= 16, "decoded bytes look degenerate (too few distinct values)");
  const double mean_b = static_cast<double>(sum) / static_cast<double>(want_px);
  check::require(mean_b > 0.0 && mean_b < 255.0, "byte mean out of plausible range");
  std::printf("synthetic graph: %zu bytes, mean %.1f, %d distinct\n", rgb1.size(), mean_b, ndistinct);
}

void leg_negatives(cudaStream_t stream, const fs::path& dir) {
  // Unloaded decoder -> invalid_argument before anything touches device memory.
  {
    moss::Flux2VaeDecoder empty_vae;
    DevBuf z_d;
    z_d.alloc(16 * sizeof(float));
    check::require(throws_invalid_arg([&] {
                     moss::decode_flux2_rgb(empty_vae, z_d.as<float>(), 1, 1, 16, stream);
                   }),
                   "unloaded decoder must throw invalid_argument");
  }
  // Missing tensor key.
  emit_synthetic(dir / "vae_missing.safetensors", synth_specs(), "decoder.mid_block.resnets.1.conv2.bias");
  {
    const auto st = std::make_shared<Safetensors>(dir / "vae_missing.safetensors");
    moss::Flux2VaeDecoder v;
    check::require(throws_runtime_error([&] { v.load(*st, stream); }), "missing tensor key must throw");
  }
  // Shortcut invariant violation: strip the lvl2 r0 shortcut despite the 64->32 transition.
  emit_synthetic(dir / "vae_noscat.safetensors", synth_specs(),
                 "decoder.up_blocks.2.resnets.0.conv_shortcut.weight");
  {
    const auto st = std::make_shared<Safetensors>(dir / "vae_noscat.safetensors");
    moss::Flux2VaeDecoder v;
    check::require(throws_runtime_error([&] { v.load(*st, stream); }),
                   "shortcut/transition invariant must throw");
  }
  // Packed-channel mismatch at decode time.
  emit_synthetic(dir / "vae_ok.safetensors", synth_specs());
  {
    const auto st = std::make_shared<Safetensors>(dir / "vae_ok.safetensors");
    moss::Flux2VaeDecoder vae;
    vae.load(*st, stream);
    DevBuf z_d;
    z_d.alloc(8 * sizeof(float));
    check::require(throws_invalid_arg([&] {
                     moss::decode_flux2_rgb(vae, z_d.as<float>(), 1, 1, 8, stream);
                   }),
                   "packed channel mismatch must throw");
  }
}

// ---- Leg R: real weights sanity -----------------------------------------------------------------

void leg_real_weights(cudaStream_t stream, const fs::path& repo_root) {
  const fs::path file = repo_root / ".scratch/T2A/moss/vae/diffusion_pytorch_model.safetensors";
  if (!fs::exists(file)) {
    std::printf("real-tree leg skipped: %s absent\n", file.string().c_str());
    return;
  }
  const auto st = std::make_shared<Safetensors>(file);
  moss::Flux2VaeDecoder vae;
  vae.load(*st, stream);
  check::require(vae.loaded(), "real VAE failed to load");
  check::require(vae.packed_channels() == 128, "real VAE packed channels != 128");
  check::require(vae.base_dim() == 384, "real VAE base dim != 384");
  std::printf("real VAE loaded: arena %.1f MiB\n", static_cast<double>(vae.arena_bytes()) / (1024.0 * 1024.0));

  // 4x4 latent -> 64x64 image. Tiny but exercises every level end-to-end on released weights.
  constexpr int lh = 4, lw = 4, pc = 128;
  std::vector<float> z(static_cast<size_t>(pc) * lh * lw);
  std::mt19937 eng(0xA11CEull);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  for (auto& v : z) v = d(eng);
  DevBuf z_d;
  z_d.alloc(z.size() * sizeof(float));
  upload(z_d.as<float>(), z, stream);

  const auto rgb = moss::decode_flux2_rgb(vae, z_d.as<float>(), lh, lw, pc, stream);
  check::require(rgb.size() == static_cast<std::size_t>(64 * 64 * 3), "real decode byte count wrong");
  double s = 0, s2 = 0;
  const long n = static_cast<long>(rgb.size());
  unsigned char lo = 255, hi = 0;
  for (unsigned char b : rgb) {
    s += b;
    s2 += static_cast<double>(b) * b;
    lo = std::min(lo, b);
    hi = std::max(hi, b);
  }
  const double mu = s / n;
  const double sd = std::sqrt(std::max(0.0, s2 / n - mu * mu));
  check::require(sd > 0.5, "decoded image is degenerate (near-zero variance)");
  std::printf("real decode 64x64: mean %.1f sd %.1f range [%u,%u]\n", mu, sd, lo, hi);
}

}  // namespace

int main() {
  return check::run("moss_vae_probe", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      std::printf("GPU legs skipped: no CUDA device\n");
      return 0;
    }
    const char* root = std::getenv("TELA_MOSS_PROBE_DIR");
    const fs::path dir = root ? fs::path(root) : check::scratch("moss_vae_synth");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
#define LEG(name, ...)                                                       \
  do {                                                                       \
    std::printf("[leg] %s ...\n", name);                                     \
    __VA_ARGS__;                                                             \
    std::printf("[leg] %s ok\n", name);                                      \
  } while (0)
      LEG("denorm_shuffle", leg_denorm_shuffle(stream));
      LEG("group_norm", leg_group_norm(stream));
      LEG("im2col", leg_im2col(stream));
      LEG("scatter_softmax_transpose_conv1x1", leg_scatter_softmax_transpose_conv1x1(stream));
      LEG("clamp_u8", leg_clamp_u8(stream));
      LEG("graph_smoke", leg_graph_smoke(stream, dir));
      LEG("negatives", leg_negatives(stream, dir));
      LEG("real_weights", leg_real_weights(stream, check::repo(".")));
#undef LEG
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
    cudaStreamDestroy(stream);
    return 0;
  });
}
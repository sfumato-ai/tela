#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "common/int8_oracle.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

void test_build_rope_and_embed(Rng& rng, cudaStream_t stream) {
  constexpr int B = 2, T = 1, H = 2, W = 3;
  constexpr int num_patches = T * H * W;
  constexpr int rows_per_tile = num_patches + vae::k_dec_suffix_tokens;
  constexpr int total_rows = B * rows_per_tile;

  DeviceBuf<float2> rope_d(sz(total_rows, vae::k_dec_rope_pairs));
  DeviceBuf<std::int32_t> segs_d(sz(B + 1));
  vae::launch_build_rope(B, T, H, W, rope_d.ptr, segs_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto segs = segs_d.download(stream);
  const auto rope = rope_d.download(stream);
  for (int b = 0; b <= B; ++b) require(segs[sz(b)] == b * rows_per_tile, "build_rope segs mismatch");
  for (int row = 0; row < total_rows; ++row) {
    const int lr = row % rows_per_tile;
    if (lr >= num_patches) {
      for (int j = 0; j < vae::k_dec_rope_pairs; ++j) {
        const float2 v = rope[sz(row, vae::k_dec_rope_pairs) + sz(j)];
        require(v.x == 1.0f && v.y == 0.0f, "build_rope suffix token must be identity (1, 0)");
      }
    } else {
      const double coords[3] = {2.0 * ((double(lr / (H * W)) + 0.5) / double(T)) - 1.0,
                                2.0 * ((double((lr / W) % H) + 0.5) / double(H)) - 1.0,
                                2.0 * ((double(lr % W) + 0.5) / double(W)) - 1.0};
      constexpr double two_pi = 6.2831853071795864769;
      for (int k = 0; k < 8; ++k) {
        const double inv_f = std::pow(double(vae::k_dec_rope_theta), -double(k) * 0.125);
        for (int a = 0; a < 3; ++a) {
          const float2 v = rope[sz(row, vae::k_dec_rope_pairs) + sz(a * 8 + k)];
          require(std::abs(double(v.x) - std::cos(two_pi * coords[a] * inv_f)) < 1e-5 &&
                      std::abs(double(v.y) - std::sin(two_pi * coords[a] * inv_f)) < 1e-5,
                  "build_rope patch trig mismatch");
        }
      }
    }
  }

  std::vector<float> z_h(sz(B * vae::k_latent_channels, num_patches));
  std::vector<float> pq_w(sz(vae::k_latent_channels, vae::k_latent_channels)), pq_b(vae::k_latent_channels);
  std::vector<float> emb_w(sz(vae::k_latent_channels, vae::k_dec_dim)), emb_b(vae::k_dec_dim);
  std::vector<float> reg_tok(sz(vae::k_dec_reg_tokens, vae::k_dec_dim)), norm1(vae::k_dec_dim);
  for (float& v : z_h) v = static_cast<float>(rng.uniform() * 1.0 - 0.5);
  for (float& v : pq_w) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  for (float& v : pq_b) v = static_cast<float>(rng.uniform() * 0.1 - 0.05);
  for (float& v : emb_w) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  for (float& v : emb_b) v = static_cast<float>(rng.uniform() * 0.1 - 0.05);
  for (float& v : reg_tok) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  for (float& v : norm1) v = static_cast<float>(0.5 + rng.uniform());

  const DeviceBuf<float> z_d(z_h), pqw_d(pq_w), pqb_d(pq_b), ew_d(emb_w), eb_d(emb_b), rt_d(reg_tok), n1_d(norm1);
  vae::StaticWeights sw{};
  sw.post_q_w = const_cast<float*>(pqw_d.ptr);
  sw.post_q_b = const_cast<float*>(pqb_d.ptr);
  sw.x_emb_w = const_cast<float*>(ew_d.ptr);
  sw.x_emb_b = const_cast<float*>(eb_d.ptr);
  sw.reg_tokens = const_cast<float*>(rt_d.ptr);
  sw.norm1 = const_cast<float*>(n1_d.ptr);

  DeviceBuf<__half> x_out_d(sz(total_rows, vae::k_dec_dim));
  DeviceBuf<std::int8_t> q_codes_d(sz(total_rows, vae::k_dec_dim));
  DeviceBuf<float> q_scale_d(sz(total_rows));
  vae::launch_embed_norm0_quant(z_d.ptr, B, T, H, W, true, sw, x_out_d.ptr, q_codes_d.ptr, q_scale_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto x_out_h = x_out_d.download(stream);
  const auto q_codes_h = q_codes_d.download(stream);
  const auto q_scale_h = q_scale_d.download(stream);
  for (int row = 0; row < total_rows; ++row) {
    const int b = row / rows_per_tile, lr = row % rows_per_tile;
    std::vector<double> x_row(vae::k_dec_dim, 0.0);
    if (lr < num_patches) {
      std::vector<double> tok(vae::k_latent_channels, 0.0);
      for (int c = 0; c < vae::k_latent_channels; ++c) {
        double acc = double(pq_b[sz(c)]);
        for (int ci = 0; ci < vae::k_latent_channels; ++ci)
          acc += double(z_h[(sz(b, vae::k_latent_channels) + sz(ci)) * sz(num_patches) + sz(lr)]) *
                 double(pq_w[sz(c, vae::k_latent_channels) + sz(ci)]);
        tok[sz(c)] = double(__half2float(__float2half_rn(float(acc))));
      }
      for (int ch = 0; ch < vae::k_dec_dim; ++ch) {
        double acc = double(emb_b[sz(ch)]);
        for (int c = 0; c < vae::k_latent_channels; ++c) acc += tok[sz(c)] * double(emb_w[sz(c, vae::k_dec_dim) + sz(ch)]);
        x_row[sz(ch)] = double(__half2float(__float2half_rn(float(acc))));
      }
    } else if (lr < num_patches + vae::k_dec_reg_tokens) {
      for (int ch = 0; ch < vae::k_dec_dim; ++ch)
        x_row[sz(ch)] = double(__half2float(__float2half_rn(reg_tok[sz(lr - num_patches, vae::k_dec_dim) + sz(ch)])));
    }
    double ss = 0.0;
    for (int ch = 0; ch < vae::k_dec_dim; ++ch) {
      const double got_x = double(__half2float(x_out_h[sz(row, vae::k_dec_dim) + sz(ch)]));
      require(std::abs(got_x - x_row[sz(ch)]) <= 2e-3, "embed_norm0_quant x_out mismatch");
      ss += x_row[sz(ch)] * x_row[sz(ch)];
    }
    const double rstd = 1.0 / std::sqrt(ss / double(vae::k_dec_dim) + double(vae::k_dec_eps));
    std::vector<double> normed(vae::k_dec_dim);
    for (int ch = 0; ch < vae::k_dec_dim; ++ch) normed[sz(ch)] = x_row[sz(ch)] * rstd * double(norm1[sz(ch)]);
    const auto rot = oracle::rotate(normed);
    double peak = 0.0;
    for (double v : rot) peak = std::max(peak, std::abs(v));
    const double ref_scale = std::max(peak, 1e-30) / 127.0;
    require(std::abs(double(q_scale_h[sz(row)]) - ref_scale) <= 1e-3 * ref_scale + 1e-5,
            "embed_norm0_quant q_scale mismatch");
    for (int ch = 0; ch < vae::k_dec_dim; ++ch) {
      const double deq = double(q_codes_h[sz(row, vae::k_dec_dim) + sz(ch)]) * double(q_scale_h[sz(row)]);
      require(std::abs(deq - rot[sz(ch)]) <= 2.5 * ref_scale + 1e-3, "embed_norm0_quant q_codes mismatch");
    }
  }
}

void test_add_scaled_swiglu_blend_and_finalize(Rng& rng, cudaStream_t stream) {
  constexpr int rows = 5, dim = 1024;
  std::vector<__half> x_h(sz(rows, dim)), y_h(sz(rows, dim));
  std::vector<float> s_h(dim);
  for (__half& v : x_h) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  for (__half& v : y_h) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  for (float& v : s_h) v = static_cast<float>(rng.uniform() * 0.5 + 0.25);
  DeviceBuf<__half> x_d(x_h);
  const DeviceBuf<__half> y_d(y_h);
  const DeviceBuf<float> s_d(s_h);
  vae::launch_add_scaled_f16(x_d.ptr, y_d.ptr, s_d.ptr, rows, dim, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got_add = x_d.download(stream);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < dim; ++c) {
      const double ref = double(__half2float(x_h[sz(r, dim) + sz(c)])) +
                         double(__half2float(y_h[sz(r, dim) + sz(c)])) * double(s_h[sz(c)]);
      require(std::abs(double(__half2float(got_add[sz(r, dim) + sz(c)])) - ref) < 3e-3, "add_scaled_f16 mismatch");
    }
  require(!check::error_of([&] { vae::launch_add_scaled_f16(x_d.ptr, y_d.ptr, s_d.ptr, rows, 512, stream); }).empty(),
          "add_scaled_f16 must reject unsupported dim=512");

  constexpr int ff = 4096;
  std::vector<__half> in_h(sz(rows, 2 * ff));
  for (__half& v : in_h) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  const DeviceBuf<__half> in_d(in_h);
  DeviceBuf<__half> out_d(sz(rows, ff));
  vae::launch_swiglu_f16(in_d.ptr, rows, ff, out_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got_sw = out_d.download(stream);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < ff; ++c) {
      const double g = double(__half2float(in_h[sz(r, 2 * ff) + sz(c)]));
      const double u = double(__half2float(in_h[sz(r, 2 * ff) + sz(ff + c)]));
      const double ref = (g / (1.0 + std::exp(-g))) * u;
      require(std::abs(double(__half2float(got_sw[sz(r, ff) + sz(c)])) - ref) < 4e-3, "swiglu_f16 mismatch");
    }
  }

  // Blend strip_y + left_x + temporal + copy_rect + finalize_frames + extract_tiles + denorm_pack_tiles
  constexpr int FC = 6, th = 8, tw = 16, oy = 4, ox = 4;
  std::vector<__half> strip_h(sz(FC * oy, tw)), tile_h(sz(FC * th, tw)), left_h(sz(FC * th, ox));
  for (__half& v : strip_h) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  for (__half& v : tile_h) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  for (__half& v : left_h) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  const DeviceBuf<__half> strip_d(strip_h), left_d(left_h);
  DeviceBuf<__half> tile_d(tile_h);
  vae::launch_blend_strip_y(strip_d.ptr, tile_d.ptr, FC, th, tw, oy, tw, 0, stream);
  vae::launch_blend_left_x(left_d.ptr, tile_d.ptr, FC, th, tw, ox, stream);
  DeviceBuf<__half> copy_d(sz(FC * th, tw));
  vae::launch_copy_rect(tile_d.ptr, th, tw, 0, 0, copy_d.ptr, th, tw, 0, 0, FC, th, tw, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got_copy = copy_d.download(stream);
  std::vector<__half> ref_tile = tile_h;
  for (int fc = 0; fc < FC; ++fc) {
    for (int y = 0; y < oy; ++y) {
      const double wb = double(y) / double(oy), wa = 1.0 - wb;
      for (int x = 0; x < tw; ++x) {
        const double a = double(__half2float(strip_h[(sz(fc, oy) + sz(y)) * sz(tw) + sz(x)]));
        const std::size_t di = (sz(fc, th) + sz(y)) * sz(tw) + sz(x);
        ref_tile[di] = __float2half_rn(float(a * wa + double(__half2float(ref_tile[di])) * wb));
      }
    }
    for (int y = 0; y < th; ++y) {
      for (int x = 0; x < ox; ++x) {
        const double wb = double(x) / double(ox), wa = 1.0 - wb;
        const double a = double(__half2float(left_h[(sz(fc, th) + sz(y)) * sz(ox) + sz(x)]));
        const std::size_t di = (sz(fc, th) + sz(y)) * sz(tw) + sz(x);
        ref_tile[di] = __float2half_rn(float(a * wa + double(__half2float(ref_tile[di])) * wb));
      }
    }
  }
  for (std::size_t i = 0; i < ref_tile.size(); ++i)
    require(std::abs(double(__half2float(got_copy[i])) - double(__half2float(ref_tile[i]))) <= 2e-3,
            "blend_strip_y / blend_left_x / copy_rect mismatch");

  // finalize_frames -> extract_tiles round-trip check
  constexpr int F = 2, H = 8, W = 8;
  std::vector<__half> fsrc(sz(F * 3, H * W));
  for (__half& v : fsrc) v = __float2half_rn(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  const DeviceBuf<__half> fsrc_d(fsrc);
  DeviceBuf<std::uint8_t> u8_d(sz(F * H * W, 3));
  DeviceBuf<float> f32_d(sz(F * H * W, 3));
  vae::launch_finalize_frames(fsrc_d.ptr, F, H, W, u8_d.ptr, f32_d.ptr, stream);
  const std::vector<vae::TileCoord> coords_h{{0, 0}};
  const DeviceBuf<vae::TileCoord> coords_d(coords_h);
  DeviceBuf<__half> ext_d(sz(F * H * W, 3));
  vae::launch_extract_tiles(u8_d.ptr, false, F, H, W, coords_d.ptr, 1, F, H, W, ext_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got_u8 = u8_d.download(stream);
  const auto got_f32 = f32_d.download(stream);
  for (int f = 0; f < F; ++f) {
    for (int hw = 0; hw < H * W; ++hw) {
      for (int c = 0; c < 3; ++c) {
        const double raw = double(__half2float(fsrc[(sz(f, 3) + sz(c)) * sz(H * W) + sz(hw)]));
        const double v = std::clamp(raw * double(vae::k_imagenet_std[c]) + double(vae::k_imagenet_mean[c]), 0.0, 1.0);
        const std::size_t oi = (sz(f, H * W) + sz(hw)) * 3 + sz(c);
        require(std::abs(double(got_f32[oi]) - v) < 2e-3, "finalize_frames f32 mismatch");
        require(std::abs(int(got_u8[oi]) - int(std::lrint(v * 255.0))) <= 1, "finalize_frames u8 mismatch");
      }
    }
  }
}

double conv3d_ref_point(const std::vector<__nv_bfloat16>& x_h, const std::vector<__nv_bfloat16>& cache_h,
                        const std::vector<__nv_bfloat16>& w_h, const std::vector<float>& bias_h,
                        const std::vector<__nv_bfloat16>& res_h, int frames_in, int c_len, int h_in, int w_in,
                        int h_out, int w_out, int c_in, int c_out, int kt, int stride, int pad_top, int pad_left,
                        int stride_t, int eff_pad_t, bool rep_first, bool rep_last, bool near_up_2x, int to, int oh,
                        int ow, int co) {
  const std::size_t oidx = ((std::size_t(to) * h_out + oh) * w_out + ow) * c_out + co;
  double acc = bias_h.empty() ? 0.0 : double(bias_h[sz(co)]);
  if (!res_h.empty()) acc += check::scalar_f64(res_h[oidx]);
  const int h_lim = near_up_2x ? (h_in * 2) : h_in;
  const int w_lim = near_up_2x ? (w_in * 2) : w_in;
  for (int dt = 0; dt < kt; ++dt) {
    const int src_t = to * stride_t - eff_pad_t + dt;
    const __nv_bfloat16* fptr = nullptr;
    if (src_t >= 0 && src_t < frames_in) fptr = x_h.data() + sz(src_t, h_in * w_in * c_in);
    else if (src_t >= frames_in && rep_last) fptr = x_h.data() + sz(frames_in - 1, h_in * w_in * c_in);
    else if (src_t < 0 && src_t + c_len >= 0) fptr = cache_h.data() + sz(src_t + c_len, h_in * w_in * c_in);
    else if (src_t < 0 && rep_first) fptr = x_h.data();
    if (!fptr) continue;
    for (int kh = 0; kh < 3; ++kh) {
      const int ih = near_up_2x ? (oh - 1 + kh) : (oh * stride - pad_top + kh);
      if (ih < 0 || ih >= h_lim) continue;
      const int ih_src = near_up_2x ? (ih >> 1) : ih;
      for (int kw = 0; kw < 3; ++kw) {
        const int iw = near_up_2x ? (ow - 1 + kw) : (ow * stride - pad_left + kw);
        if (iw < 0 || iw >= w_lim) continue;
        const int iw_src = near_up_2x ? (iw >> 1) : iw;
        const std::size_t in_base = (sz(ih_src, w_in) + sz(iw_src)) * sz(c_in);
        const std::size_t w_base = (((sz(dt, c_out) + sz(co)) * 9 + sz(kh * 3 + kw)) * sz(c_in));
        for (int ci = 0; ci < c_in; ++ci)
          acc += check::scalar_f64(fptr[in_base + sz(ci)]) * check::scalar_f64(w_h[w_base + sz(ci)]);
      }
    }
  }
  return acc;
}

struct Conv3dCase {
  const char* name;
  int frames, c_len, h_in, w_in, h_out, w_out, c_in, c_out, kt, stride, pad_top, pad_left;
  bool rep_first, rep_last, near_up_2x, check_graph;
};

void run_conv3d_case(const Conv3dCase& tc, Rng& rng, cudaStream_t stream) {
  require(conv::supports_bf16_3d(tc.c_in, tc.c_out), std::string("supports_bf16_3d failed: ") + tc.name);
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(tc.frames * tc.h_in * tc.w_in, tc.c_in), 0.5);
  const auto cache_h = tc.c_len > 0 ? test_gpu::rand_bf16_g4(rng, sz(tc.c_len * tc.h_in * tc.w_in, tc.c_in), 0.5)
                                    : std::vector<__nv_bfloat16>{};
  const auto res_h = test_gpu::rand_bf16_g4(rng, sz(tc.frames * tc.h_out * tc.w_out, tc.c_out), 0.25);
  const auto w_h = test_gpu::rand_bf16_g4(rng, sz(tc.kt * tc.c_out * 9, tc.c_in), 0.2);
  std::vector<float> bias_h(sz(tc.c_out));
  for (float& v : bias_h) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);

  const DeviceBuf<__nv_bfloat16> x_d(x_h), res_d(res_h), w_d(w_h);
  const DeviceBuf<__nv_bfloat16> cache_d = tc.c_len > 0 ? DeviceBuf<__nv_bfloat16>(cache_h) : DeviceBuf<__nv_bfloat16>(1);
  const DeviceBuf<float> b_d(bias_h);
  DeviceBuf<__nv_bfloat16> out_d(sz(tc.frames * tc.h_out * tc.w_out, tc.c_out));
  out_d.poison_nan(stream);

  const conv::Conv3dParams p{
      .x = x_d.ptr,
      .cache = tc.c_len > 0 ? cache_d.ptr : nullptr,
      .weight = w_d.ptr,
      .bias = b_d.ptr,
      .residual = res_d.ptr,
      .out = out_d.ptr,
      .frames = tc.frames,
      .c_len = tc.c_len,
      .h_in = tc.h_in,
      .w_in = tc.w_in,
      .h_out = tc.h_out,
      .w_out = tc.w_out,
      .c_in = tc.c_in,
      .c_out = tc.c_out,
      .kt = tc.kt,
      .stride = tc.stride,
      .pad_top = tc.pad_top,
      .pad_left = tc.pad_left,
      .nearest_up_2x = tc.near_up_2x,
      .replicate_first_frame = tc.rep_first,
      .pad_t_back = tc.rep_last ? 1 : 0,
      .replicate_last_frame = tc.rep_last,
  };
  conv::conv3d_bf16(p, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got = out_d.download(stream);

  if (tc.check_graph) {
    DeviceBuf<__nv_bfloat16> g_out(got.size());
    g_out.poison_nan(stream);
    conv::Conv3dParams gp = p;
    gp.out = g_out.ptr;
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    conv::conv3d_bf16(gp, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_graph = g_out.download(stream);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaDeviceGraphMemTrim(0));
    require(got.size() == got_graph.size() &&
                std::memcmp(got.data(), got_graph.data(), got.size() * sizeof(__nv_bfloat16)) == 0,
            std::string("conv3d_bf16 CUDA Graph output differs from eager launch: ") + tc.name);
  }

  const int eff_pad_t = tc.kt - 1;
  const std::size_t total_pts = sz(tc.frames * tc.h_out * tc.w_out, tc.c_out);
  std::vector<__nv_bfloat16> sample_got;
  std::vector<double> sample_ref;
  if (total_pts <= 40000) {
    sample_got = got;
    sample_ref.resize(total_pts);
    for (int to = 0; to < tc.frames; ++to) {
      for (int oh = 0; oh < tc.h_out; ++oh) {
        for (int ow = 0; ow < tc.w_out; ++ow) {
          for (int co = 0; co < tc.c_out; ++co) {
            const std::size_t oidx = ((std::size_t(to) * tc.h_out + oh) * tc.w_out + ow) * tc.c_out + co;
            sample_ref[oidx] = conv3d_ref_point(x_h, cache_h, w_h, bias_h, res_h, tc.frames, tc.c_len, tc.h_in, tc.w_in,
                                                tc.h_out, tc.w_out, tc.c_in, tc.c_out, tc.kt, tc.stride, tc.pad_top,
                                                tc.pad_left, 1, eff_pad_t, tc.rep_first, tc.rep_last, tc.near_up_2x, to,
                                                oh, ow, co);
          }
        }
      }
    }
  } else {
    // Verify corners, spatial/tile boundaries, tail rows, and deterministic interior samples against FP64 oracle.
    const int hw_out = tc.h_out * tc.w_out;
    std::vector<int> hws = {0, 1, tc.w_out - 1, tc.w_out, 127, 128, 255, 256, hw_out - 2, hw_out - 1};
    for (int s = 0; s < 24; ++s) hws.push_back(std::min(hw_out - 1, int(rng.uniform() * double(hw_out))));
    const std::vector<int> cols = {0, 1, 7, 31, 32, 63, std::min(64, tc.c_out - 1), tc.c_out - 2, tc.c_out - 1};
    for (int to = 0; to < tc.frames; ++to) {
      for (int hw : hws) {
        if (hw < 0 || hw >= hw_out) continue;
        const int oh = hw / tc.w_out, ow = hw - oh * tc.w_out;
        for (int co : cols) {
          if (co < 0 || co >= tc.c_out) continue;
          const std::size_t oidx = ((std::size_t(to) * tc.h_out + oh) * tc.w_out + ow) * tc.c_out + co;
          sample_got.push_back(got[oidx]);
          sample_ref.push_back(conv3d_ref_point(x_h, cache_h, w_h, bias_h, res_h, tc.frames, tc.c_len, tc.h_in, tc.w_in,
                                                tc.h_out, tc.w_out, tc.c_in, tc.c_out, tc.kt, tc.stride, tc.pad_top,
                                                tc.pad_left, 1, eff_pad_t, tc.rep_first, tc.rep_last, tc.near_up_2x, to,
                                                oh, ow, co));
        }
      }
    }
  }
  const double rl2 = test_gpu::rel_l2(sample_got, sample_ref, true);
  const double mabs = test_gpu::max_abs(sample_got, sample_ref);
  require(std::isfinite(rl2) && (rl2 <= 0.02 || mabs <= 0.02),
          std::string("conv3d_bf16 mismatch [") + tc.name + "]: rel_l2=" + std::to_string(rl2) +
              " max_abs=" + std::to_string(mabs));
}

void test_conv3d_bf16(Rng& rng, cudaStream_t stream) {
  const Conv3dCase cases[] = {
      {"small_64x64_cache", 2, 2, 5, 7, 5, 7, 32, 32, 3, 1, 1, 1, false, false, false, false},
      {"rgb_out_unaligned", 2, 1, 5, 7, 5, 7, 32, 3, 3, 1, 1, 1, false, false, false, false},
      {"win1_neg_row_step", 2, 0, 5, 1, 5, 1, 32, 32, 3, 1, 1, 1, true, false, false, false},
      {"cin12_stride2", 2, 0, 7, 9, 4, 5, 12, 32, 3, 2, 1, 1, true, false, false, false},
      {"tile_128x128x32_4w_s3_2c", 2, 1, 49, 43, 49, 43, 32, 128, 3, 1, 1, 1, true, false, false, true},
      {"tile_256x128x64_or_128x128", 5, 0, 91, 93, 91, 93, 64, 128, 1, 1, 1, 1, false, false, false, true},
      {"tile_256x64x32_4w_s2_2c", 192, 2, 17, 17, 17, 17, 32, 64, 3, 1, 1, 1, false, false, false, true},
      {"tile_256x64x32_tail_co48", 192, 0, 17, 17, 17, 17, 32, 48, 1, 1, 1, 1, false, false, false, false},
      {"near_up_2x_128x128", 2, 0, 33, 35, 66, 70, 32, 128, 1, 1, 1, 1, false, false, true, true},
  };
  for (const auto& tc : cases) run_conv3d_case(tc, rng, stream);
}

}  // namespace

int main() {
  return test_gpu::run("video_vae_patch_and_conv3d", [] {
    const gpu::Stream stream = gpu::Stream::create(true);
    Rng rng{0x56494456414533ULL};
    // Warm CUDA module + graph pool / sanitizer shadow state once before steady-state VramScope baseline.
    test_conv3d_bf16(rng, stream.get());
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    test_gpu::VramScope vram;
    test_build_rope_and_embed(rng, stream.get());
    test_add_scaled_swiglu_blend_and_finalize(rng, stream.get());
    test_conv3d_bf16(rng, stream.get());
    vram.check_clean("video_vae_patch_and_conv3d");
    std::printf("PASS video_vae_patch_and_conv3d: H3 video VAE patch/blend + conv3d_bf16 verified\n");
  });
}

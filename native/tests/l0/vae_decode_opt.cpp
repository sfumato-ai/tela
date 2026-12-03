#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/flash/flash.h"
#include "models/vae/video/decode_kernels.h"
#include "models/vae/video/vae.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace h3;
using namespace h3::vae;

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  explicit DevBuf(std::size_t n) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void upload(const T* src, std::size_t n) {
    CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* dst, std::size_t n) const {
    CUDA_CHECK(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  double u01() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (double(s >> 11) + 0.5) * 0x1p-53;
  }
  float gauss() {
    const double u1 = std::max(u01(), 1e-12), u2 = u01();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
};

struct Metrics {
  double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
};

Metrics compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0, diff = 0.0, ma = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double va = double(__bfloat162float(a[i])), vb = double(__bfloat162float(b[i]));
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
    const double d = va - vb;
    diff += d * d;
    ma = std::max(ma, std::abs(d));
  }
  return {dot / std::sqrt(std::max(na * nb, 1e-30)), std::sqrt(diff / std::max(nb, 1e-30)), ma};
}

// Reference 256-element ConvRot (4x4x4x4 Kronecker Householder) matching kernels/linear/convrot.cuh.
void convrot256_cpu(double* x) {
  auto h4 = [](double& a0, double& a1, double& a2, double& a3) {
    const double s = (a0 + a1) + (a2 + a3);
    const double r0 = s - 2.0 * a3, r1 = s - 2.0 * a2, r2 = s - 2.0 * a1, r3 = s - 2.0 * a0;
    a0 = r0, a1 = r1, a2 = r2, a3 = r3;
  };
  for (int t = 0; t < 16; ++t)
    for (int d2 = 0; d2 < 4; ++d2)
      h4(x[d2 * 16 + t], x[(d2 + 4) * 16 + t], x[(d2 + 8) * 16 + t], x[(d2 + 12) * 16 + t]);
  for (int t = 0; t < 16; ++t)
    for (int q = 0; q < 16; q += 4)
      h4(x[q * 16 + t], x[(q + 1) * 16 + t], x[(q + 2) * 16 + t], x[(q + 3) * 16 + t]);
  for (int r = 0; r < 16; ++r)
    for (int d0 = 0; d0 < 4; ++d0)
      h4(x[r * 16 + d0], x[r * 16 + d0 + 4], x[r * 16 + d0 + 8], x[r * 16 + d0 + 12]);
  for (int r = 0; r < 16; ++r)
    for (int q = 0; q < 16; q += 4)
      h4(x[r * 16 + q], x[r * 16 + q + 1], x[r * 16 + q + 2], x[r * 16 + q + 3]);
  for (int i = 0; i < 256; ++i) x[i] *= 0.0625;
}

float tile_weight_1d(int i, int n, int u, int len, int ov_prev, int ov_next) {
  float w = 1.f;
  if (i > 0 && u < ov_prev) w *= (float(u) + 0.5f) / float(ov_prev);
  if (i < n - 1 && u >= len - ov_next) w *= (float(len - 1 - u) + 0.5f) / float(ov_next);
  return w;
}

void test_quant_attn_accuracy_and_speed(cudaStream_t stream, bool has_fp8) {
  constexpr int B = 4, T = 7, H = 16, W = 16;
  const int S = T * H * W + k_dec_suffix_tokens;  // 1797
  const int total_rows = B * S;
  Rng rng(42817);

  std::vector<__nv_bfloat16> h_qkv(std::size_t(total_rows) * k_dec_qkv_dim);
  for (auto& v : h_qkv) v = __float2bfloat16(rng.gauss() * 0.8f);

  DevBuf<__nv_bfloat16> d_qkv_ref(h_qkv.size()), d_qkv_q(h_qkv.size());
  DevBuf<__nv_bfloat16> d_out_bf16(std::size_t(total_rows) * k_dec_dim);
  DevBuf<__nv_bfloat16> d_out_int8(std::size_t(total_rows) * k_dec_dim);
  DevBuf<__nv_bfloat16> d_out_fp8(has_fp8 ? std::size_t(total_rows) * k_dec_dim : 0);
  DevBuf<float2> d_rope_all(std::size_t(total_rows) * k_dec_rope_pairs);
  DevBuf<std::int32_t> d_segs(B + 1);
  DevBuf<std::byte> d_ws(dec_attn_workspace_bytes(B, S));

  d_qkv_ref.upload(h_qkv.data(), h_qkv.size());
  d_qkv_q.upload(h_qkv.data(), h_qkv.size());
  launch_build_rope(B, T, H, W, d_rope_all.ptr, d_segs.ptr, stream);

  flash::attend({.q = d_qkv_ref.ptr, .k = d_qkv_ref.ptr + k_dec_head_dim, .v = d_qkv_ref.ptr + 2 * k_dec_head_dim,
                 .row_stride = k_dec_qkv_dim, .head_stride = 3 * k_dec_head_dim, .rows = total_rows,
                 .q_heads = k_dec_heads, .kv_heads = k_dec_heads, .head_dim = k_dec_head_dim,
                 .norm = flash::Norm::rms, .eps = k_dec_eps, .rope = d_rope_all.ptr, .rope_pairs = k_dec_rope_pairs,
                 .mask = flash::Mask::full, .segments = d_segs.ptr, .segment_count = B, .out = d_out_bf16.ptr}, stream);

  launch_dec_attend_bf16(d_qkv_q.ptr, d_rope_all.ptr, B, S, d_ws.ptr, d_out_int8.ptr, stream, false);
  if (has_fp8) {
    launch_dec_attend_bf16(d_qkv_q.ptr, d_rope_all.ptr, B, S, d_ws.ptr, d_out_fp8.ptr, stream, true);
  } else {
    const std::string error = check::error_of([&] {
      launch_dec_attend_bf16(d_qkv_q.ptr, d_rope_all.ptr, B, S, d_ws.ptr, d_out_int8.ptr, stream, true);
    });
    check::require(error.starts_with("TELA_VAE_ATTN_MODE=fp8"), "FP8 must report unsupported hardware");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<__nv_bfloat16> h_ref(std::size_t(total_rows) * k_dec_dim);
  std::vector<__nv_bfloat16> h_int8(h_ref.size()), h_fp8(h_ref.size());
  d_out_bf16.download(h_ref.data(), h_ref.size());
  d_out_int8.download(h_int8.data(), h_int8.size());
  const Metrics m_i8 = compare_bf16(h_int8, h_ref);
  check::require(m_i8.cos >= 0.9995 && m_i8.rel_l2 <= 0.035, "INT8 quantized VAE attention accuracy regression");
  std::printf("[attn B=%d S=%d] int8 cos=%.6f rel_l2=%.4e max=%.4e\n",
              B, S, m_i8.cos, m_i8.rel_l2, m_i8.max_abs);
  if (has_fp8) {
    d_out_fp8.download(h_fp8.data(), h_fp8.size());
    check::require(std::memcmp(h_int8.data(), h_fp8.data(), h_fp8.size() * sizeof(__nv_bfloat16)) != 0,
                   "FP8 attention ran the INT8 path");
    const Metrics m_f8 = compare_bf16(h_fp8, h_ref);
    check::require(m_f8.cos >= 0.995 && m_f8.rel_l2 <= 0.12, "FP8 quantized VAE attention accuracy regression");
    std::printf("[attn B=%d S=%d] fp8 cos=%.6f rel_l2=%.4e max=%.4e\n",
                B, S, m_f8.cos, m_f8.rel_l2, m_f8.max_abs);
  }

  if (std::getenv("H3_RUN_BENCH")) {
    auto bench = [&](auto&& fn) {
      for (int i = 0; i < 3; ++i) fn();
      cudaEvent_t ev0, ev1;
      CUDA_CHECK(cudaEventCreate(&ev0));
      CUDA_CHECK(cudaEventCreate(&ev1));
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      constexpr int iters = 10;
      for (int i = 0; i < iters; ++i) fn();
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      CUDA_CHECK(cudaEventDestroy(ev0));
      CUDA_CHECK(cudaEventDestroy(ev1));
      return double(ms) / iters;
    };
    const double ms_bf16 = bench([&] {
      flash::attend({.q = d_qkv_ref.ptr, .k = d_qkv_ref.ptr + k_dec_head_dim, .v = d_qkv_ref.ptr + 2 * k_dec_head_dim,
                     .row_stride = k_dec_qkv_dim, .head_stride = 3 * k_dec_head_dim, .rows = total_rows,
                     .q_heads = k_dec_heads, .kv_heads = k_dec_heads, .head_dim = k_dec_head_dim,
                     .norm = flash::Norm::rms, .eps = k_dec_eps, .rope = d_rope_all.ptr, .rope_pairs = k_dec_rope_pairs,
                     .mask = flash::Mask::full, .segments = d_segs.ptr, .segment_count = B, .out = d_out_bf16.ptr}, stream);
    });
    const double ms_int8 = bench([&] {
      launch_dec_attend_bf16(d_qkv_q.ptr, d_rope_all.ptr, B, S, d_ws.ptr, d_out_int8.ptr, stream, false);
    });
    std::printf("[attn B=%d S=%d] bf16=%.3f ms | int8=%.3f ms (%.2fx)\n", B, S, ms_bf16, ms_int8, ms_bf16 / ms_int8);
    if (has_fp8) {
      const double ms_fp8 = bench([&] {
        launch_dec_attend_bf16(d_qkv_q.ptr, d_rope_all.ptr, B, S, d_ws.ptr, d_out_fp8.ptr, stream, true);
      });
      std::printf("[attn B=%d S=%d] fp8=%.3f ms (%.2fx)\n", B, S, ms_fp8, ms_bf16 / ms_fp8);
    }
  }
}

void test_tileshare_voronoi_attn_and_blend(cudaStream_t stream, bool has_fp8) {
  constexpr int T = 3, h_lat = 24, w_lat = 24, th_lat = 16, tw_lat = 16;
  constexpr int ny = 2, nx = 2, total_tiles = 4;
  constexpr int y_starts[2] = {0, 8}, x_starts[2] = {0, 8};
  constexpr int ov = 8;
  const int hw = h_lat * w_lat, tile_hw = th_lat * tw_lat;
  const int S = T * tile_hw + k_dec_suffix_tokens;
  const int n_unique = T * hw, n_shared = n_unique + total_tiles * k_dec_suffix_tokens;

  std::vector<int> tile_yx(total_tiles * 2);
  std::vector<std::vector<TileCover>> buckets(hw);
  for (int ti = 0; ti < ny; ++ti) {
    for (int tj = 0; tj < nx; ++tj) {
      const int b = ti * nx + tj;
      tile_yx[2 * b] = y_starts[ti];
      tile_yx[2 * b + 1] = x_starts[tj];
      for (int ly = 0; ly < th_lat; ++ly) {
        const float wy = tile_weight_1d(ti, ny, ly, th_lat, ti > 0 ? ov : 0, ti < ny - 1 ? ov : 0);
        for (int lx = 0; lx < tw_lat; ++lx) {
          const float wx = tile_weight_1d(tj, nx, lx, tw_lat, tj > 0 ? ov : 0, tj < nx - 1 ? ov : 0);
          buckets[(y_starts[ti] + ly) * w_lat + (x_starts[tj] + lx)].push_back(
              TileCover{std::int16_t(b), std::int16_t(ly * tw_lat + lx), wy * wx});
        }
      }
    }
  }
  std::vector<int> offsets(hw + 1, 0), owned_counts(total_tiles, 0);
  std::vector<TileCover> covers;
  std::vector<std::int16_t> owned_lyx(total_tiles * tile_hw, 0);
  int max_owned = 0;
  for (int yx = 0; yx < hw; ++yx) {
    auto& vec = buckets[yx];
    float wsum = 0.f;
    int best = 0;
    for (int i = 0; i < int(vec.size()); ++i) {
      wsum += vec[i].weight;
      if (vec[i].weight > vec[best].weight) best = i;
    }
    for (auto& c : vec) { c.weight /= wsum; covers.push_back(c); }
    offsets[yx + 1] = int(covers.size());
    int& cnt = owned_counts[vec[best].tile];
    owned_lyx[vec[best].tile * tile_hw + cnt] = vec[best].local_yx;
    max_owned = std::max(max_owned, ++cnt);
  }

  // 1) Verify Voronoi TileShare attention matches dense per-tile quantized attention bit-identically.
  Rng rng(99123);
  std::vector<__nv_bfloat16> h_qkv_shared(std::size_t(n_shared) * k_dec_qkv_dim);
  for (auto& v : h_qkv_shared) v = __float2bfloat16(rng.gauss() * 0.7f);

  std::vector<__nv_bfloat16> h_qkv_dense(std::size_t(total_tiles) * S * k_dec_qkv_dim);
  for (int b = 0; b < total_tiles; ++b) {
    for (int r = 0; r < S; ++r) {
      int src_row;
      if (r < T * tile_hw) {
        const int t = r / tile_hw, lyx = r % tile_hw;
        src_row = (t * h_lat + tile_yx[2 * b] + lyx / tw_lat) * w_lat + tile_yx[2 * b + 1] + (lyx % tw_lat);
      } else {
        src_row = n_unique + b * k_dec_suffix_tokens + (r - T * tile_hw);
      }
      std::memcpy(h_qkv_dense.data() + std::size_t(b * S + r) * k_dec_qkv_dim,
                  h_qkv_shared.data() + std::size_t(src_row) * k_dec_qkv_dim,
                  k_dec_qkv_dim * sizeof(__nv_bfloat16));
    }
  }

  DevBuf<__nv_bfloat16> d_qkv_s(h_qkv_shared.size()), d_qkv_d(h_qkv_dense.size());
  DevBuf<__nv_bfloat16> d_out_s(std::size_t(n_shared) * k_dec_dim);
  DevBuf<__nv_bfloat16> d_out_d(std::size_t(total_tiles) * S * k_dec_dim);
  DevBuf<float2> d_rope(std::size_t(S) * k_dec_rope_pairs);
  DevBuf<std::int32_t> d_segs(2);
  DevBuf<int> d_tile_yx(tile_yx.size()), d_owned_counts(owned_counts.size());
  DevBuf<std::int16_t> d_owned_lyx(owned_lyx.size());
  DevBuf<std::byte> d_ws(dec_attn_workspace_bytes(total_tiles, S));

  d_qkv_s.upload(h_qkv_shared.data(), h_qkv_shared.size());
  d_qkv_d.upload(h_qkv_dense.data(), h_qkv_dense.size());
  d_tile_yx.upload(tile_yx.data(), tile_yx.size());
  d_owned_counts.upload(owned_counts.data(), owned_counts.size());
  d_owned_lyx.upload(owned_lyx.data(), owned_lyx.size());
  launch_build_rope(1, T, th_lat, tw_lat, d_rope.ptr, d_segs.ptr, stream);

  std::vector<__nv_bfloat16> h_out_s(std::size_t(n_shared) * k_dec_dim);
  std::vector<__nv_bfloat16> h_out_d(std::size_t(total_tiles) * S * k_dec_dim);
  for (const bool fp8 : {false, true}) {
    if (fp8 && !has_fp8) continue;
    CUDA_CHECK(cudaMemsetAsync(d_out_s.ptr, 0xff, h_out_s.size() * sizeof(__nv_bfloat16), stream));
    constexpr int batch = 2;
    for (int tg = 0; tg < total_tiles; tg += batch) {
      const TileShareGather gather{d_tile_yx.ptr + 2 * tg, d_owned_counts.ptr + tg,
                                   d_owned_lyx.ptr + tg * tile_hw, max_owned,
                                   tg, T, h_lat, w_lat, th_lat, tw_lat};
      launch_dec_attend_bf16(d_qkv_s.ptr, d_rope.ptr, batch, S, d_ws.ptr, d_out_s.ptr, stream, fp8, gather);
    }
    launch_dec_attend_bf16(d_qkv_d.ptr, d_rope.ptr, total_tiles, S, d_ws.ptr, d_out_d.ptr, stream, fp8);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_out_s.download(h_out_s.data(), h_out_s.size());
    d_out_d.download(h_out_d.data(), h_out_d.size());

    const auto same_row = [&](int shared_row, int dense_row) {
      return std::memcmp(h_out_s.data() + std::size_t(shared_row) * k_dec_dim,
                         h_out_d.data() + std::size_t(dense_row) * k_dec_dim,
                         k_dec_dim * sizeof(__nv_bfloat16)) == 0;
    };
    for (int b = 0; b < total_tiles; ++b) {
      for (int t = 0; t < T; ++t) {
        for (int oi = 0; oi < owned_counts[b]; ++oi) {
          const int lyx = owned_lyx[b * tile_hw + oi];
          const int g_row = (t * h_lat + tile_yx[2 * b] + lyx / tw_lat) * w_lat + tile_yx[2 * b + 1] + (lyx % tw_lat);
          const int d_row = b * S + t * tile_hw + lyx;
          check::require(same_row(g_row, d_row), "TileShare Voronoi patch diverged from dense per-tile attention");
        }
      }
      for (int s = 0; s < k_dec_suffix_tokens; ++s) {
        const int g_row = n_unique + b * k_dec_suffix_tokens + s;
        const int d_row = b * S + T * tile_hw + s;
        check::require(same_row(g_row, d_row), "TileShare suffix diverged from dense per-tile attention");
      }
    }
    std::printf("[tileshare voronoi attn %s] bit-exact match\n", fp8 ? "fp8" : "int8");
  }

  // 2) Verify launch_tileshare_blend_x_norm_quant_int8 (single-batch and micro-batch) vs FP64 CPU oracle.
  std::vector<__half> h_x_tile(std::size_t(total_tiles) * S * k_dec_dim);
  std::vector<float> h_norm_w(k_dec_dim);
  for (auto& v : h_x_tile) v = __float2half_rn(rng.gauss() * 1.5f);
  for (auto& v : h_norm_w) v = 0.5f + 0.5f * std::abs(rng.gauss());

  DevBuf<__half> d_x_tile(h_x_tile.size());
  DevBuf<int> d_offsets(offsets.size());
  DevBuf<TileCover> d_covers(covers.size());
  DevBuf<float> d_norm_w(k_dec_dim), d_accum(std::size_t(n_shared) * k_dec_dim);
  DevBuf<__half> d_xs_full(std::size_t(n_shared) * k_dec_dim), d_xs_mb(std::size_t(n_shared) * k_dec_dim);
  DevBuf<std::int8_t> d_q_full(std::size_t(n_shared) * k_dec_dim), d_q_mb(std::size_t(n_shared) * k_dec_dim);
  DevBuf<float> d_s_full(n_shared), d_s_mb(n_shared);

  d_x_tile.upload(h_x_tile.data(), h_x_tile.size());
  d_offsets.upload(offsets.data(), offsets.size());
  d_covers.upload(covers.data(), covers.size());
  d_norm_w.upload(h_norm_w.data(), h_norm_w.size());

  launch_tileshare_blend_x_norm_quant_int8(d_x_tile.ptr, d_offsets.ptr, d_covers.ptr, 0, total_tiles, T, h_lat, w_lat,
                                           tile_hw, S, total_tiles, d_norm_w.ptr, nullptr, d_xs_full.ptr, d_q_full.ptr,
                                           d_s_full.ptr, stream);

  // Micro-batch (2 tiles at a time) using d_accum.
  launch_tileshare_blend_x_norm_quant_int8(d_x_tile.ptr, d_offsets.ptr, d_covers.ptr, 0, 2, T, h_lat, w_lat, tile_hw, S,
                                           total_tiles, d_norm_w.ptr, d_accum.ptr, d_xs_mb.ptr, d_q_mb.ptr, d_s_mb.ptr,
                                           stream);
  launch_tileshare_blend_x_norm_quant_int8(d_x_tile.ptr + std::size_t(2) * S * k_dec_dim, d_offsets.ptr, d_covers.ptr,
                                           2, 2, T, h_lat, w_lat, tile_hw, S, total_tiles, d_norm_w.ptr, d_accum.ptr,
                                           d_xs_mb.ptr, d_q_mb.ptr, d_s_mb.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<__half> h_xs_full(std::size_t(n_shared) * k_dec_dim), h_xs_mb(std::size_t(n_shared) * k_dec_dim);
  std::vector<std::int8_t> h_q_full(std::size_t(n_shared) * k_dec_dim), h_q_mb(std::size_t(n_shared) * k_dec_dim);
  std::vector<float> h_s_full(n_shared), h_s_mb(n_shared);
  d_xs_full.download(h_xs_full.data(), h_xs_full.size());
  d_xs_mb.download(h_xs_mb.data(), h_xs_mb.size());
  d_q_full.download(h_q_full.data(), h_q_full.size());
  d_q_mb.download(h_q_mb.data(), h_q_mb.size());
  d_s_full.download(h_s_full.data(), h_s_full.size());
  d_s_mb.download(h_s_mb.data(), h_s_mb.size());

  check::require(std::memcmp(h_xs_full.data(), h_xs_mb.data(), h_xs_full.size() * sizeof(__half)) == 0,
                 "tileshare blend INT8 micro-batch x_shared mismatch");
  check::require(std::memcmp(h_q_full.data(), h_q_mb.data(), h_q_full.size()) == 0,
                 "tileshare blend INT8 micro-batch q_codes mismatch");
  check::require(std::memcmp(h_s_full.data(), h_s_mb.data(), h_s_full.size() * sizeof(float)) == 0,
                 "tileshare blend INT8 micro-batch q_scale mismatch");

  // Spot-check 14 rows (interior, overlap, and suffix) against FP64 CPU oracle.
  double max_x_err = 0.0, max_scale_rel = 0.0;
  int max_code_diff = 0;
  for (int row : {0, 1, 7, 8, 9, 15, 16, 100, 250, 500, n_unique - 1, n_unique, n_unique + 4, n_shared - 1}) {
    std::vector<double> v(k_dec_dim, 0.0);
    if (row < n_unique) {
      const int ft = row / hw, yx = row % hw;
      for (int e = offsets[yx]; e < offsets[yx + 1]; ++e) {
        const int tr = covers[e].tile * S + ft * tile_hw + covers[e].local_yx;
        for (int c = 0; c < k_dec_dim; ++c)
          v[c] += double(covers[e].weight) * double(__half2float(h_x_tile[std::size_t(tr) * k_dec_dim + c]));
      }
    } else {
      const int idx = row - n_unique;
      const int b = idx / k_dec_suffix_tokens, s = idx % k_dec_suffix_tokens;
      const int tr = b * S + T * tile_hw + s;
      for (int c = 0; c < k_dec_dim; ++c) v[c] = double(__half2float(h_x_tile[std::size_t(tr) * k_dec_dim + c]));
    }
    double ss = 0.0;
    for (int c = 0; c < k_dec_dim; ++c) {
      const float xh = __half2float(__float2half_rn(float(v[c])));
      max_x_err = std::max(max_x_err, std::abs(double(__half2float(h_xs_full[std::size_t(row) * k_dec_dim + c])) - double(xh)));
      v[c] = double(xh);
      ss += v[c] * v[c];
    }
    const double rstd = 1.0 / std::sqrt(ss / double(k_dec_dim) + double(k_dec_eps));
    for (int c = 0; c < k_dec_dim; ++c) v[c] *= rstd * double(h_norm_w[c]);
    for (int g = 0; g < k_dec_dim; g += 256) convrot256_cpu(v.data() + g);
    double peak = 0.0;
    for (int c = 0; c < k_dec_dim; ++c) peak = std::max(peak, std::abs(v[c]));
    const double ref_scale = std::max(peak, 1e-30) / 127.0;
    max_scale_rel = std::max(max_scale_rel, std::abs(double(h_s_full[row]) - ref_scale) / ref_scale);
    for (int c = 0; c < k_dec_dim; ++c) {
      const int qc = int(std::min(127.0, std::max(-127.0, std::nearbyint(v[c] / ref_scale))));
      max_code_diff = std::max(max_code_diff, std::abs(int(h_q_full[std::size_t(row) * k_dec_dim + c]) - qc));
    }
  }
  std::printf("[tileshare blend_x_norm_quant_int8] max_x_err=%.3e max_scale_rel=%.3e max_code_diff=%d\n",
              max_x_err, max_scale_rel, max_code_diff);
  check::require(max_x_err <= 1e-3 && max_scale_rel <= 1e-4 && max_code_diff <= 1,
                 "tileshare_blend_x_norm_quant_int8 oracle mismatch");
}

}  // namespace

int main() {
  return check::run("vae_decode_opt", [] {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const bool has_fp8 = gpu::read(device).has_fp8;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    test_quant_attn_accuracy_and_speed(stream, has_fp8);
    test_tileshare_voronoi_attn_and_blend(stream, has_fp8);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}

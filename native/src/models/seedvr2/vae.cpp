#include "models/seedvr2/vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/vram.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/kernels/vae_ops.h"
#include "models/seedvr2/window.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::models::seedvr2 {
namespace {

constexpr int k_enc_ch[4] = {128, 256, 512, 512};
constexpr int k_dec_ch[4] = {512, 512, 256, 128};
constexpr int k_mid_attn_q_chunk = 512;
constexpr int k_enc_cache_slots = 32;
constexpr int k_dec_cache_slots = 48;
constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

void run_linear_1x1(nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int rows, __nv_bfloat16* out,
                    const __nv_bfloat16* residual = nullptr) {
  auto sc = c.scope();
  auto y_f32 = c.alloc<float>(rows, w.c_out);
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;
  linear::DenseGemm g{};
  g.w = w.w;
  g.x = x;
  g.y = y_f32.data;
  g.m = rows;
  g.n = w.c_out;
  g.k = w.c_in;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_32F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  g.trans_x = false;
  g.workspace = ws.data;
  g.workspace_bytes = ws.bytes;
  linear::dense_gemm(g, c.stream);
  vae_ops::f32_bias_to_bf16(y_f32.data, w.b, residual, out, rows, w.c_out, c.stream);
}

void run_group_norm(nn::Ctx& c, const VaeNormW& w, const __nv_bfloat16* x, __nv_bfloat16* out, int frames, int h,
                    int w_dim, bool silu) {
  auto sc = c.scope();
  const int hw = h * w_dim;
  auto ws = c.alloc_ws(norm::group_norm_workspace_bytes(frames, hw, k_vae_groups));
  if (c.is_measuring()) return;
  norm::group_norm_bf16(x, w.weight, w.bias, out, ws.data, frames, hw, w.channels, k_vae_groups, k_vae_norm_eps, silu,
                        c.stream);
}

void run_mid_attn(nn::Ctx& c, const VaeMidAttnW& attn, __nv_bfloat16* x, int frames, int h, int w_dim) {
  auto sc = c.scope();
  const int hw = h * w_dim;
  const int ch = attn.group_norm.channels;
  auto normed = c.alloc<__nv_bfloat16>(frames * hw, ch);
  run_group_norm(c, attn.group_norm, x, normed.data, frames, h, w_dim, false);

  auto q_buf = c.alloc<__nv_bfloat16>(hw, ch);
  auto k_buf = c.alloc<__nv_bfloat16>(hw, ch);
  auto v_buf = c.alloc<__nv_bfloat16>(hw, ch);
  auto ctx_buf = c.alloc<__nv_bfloat16>(hw, ch);
  const int q_chunk = std::min(hw, k_mid_attn_q_chunk);
  auto scores = c.alloc<float>(q_chunk, hw);
  auto probs = c.alloc<__nv_bfloat16>(q_chunk, hw);
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) {
    run_linear_1x1(c, attn.to_q, nullptr, hw, nullptr);
    run_linear_1x1(c, attn.to_out, nullptr, hw, nullptr, nullptr);
    return;
  }

  const float scale = 1.0f / std::sqrt(float(ch));
  const std::size_t frame_elems = std::size_t(hw) * ch;
  for (int f = 0; f < frames; ++f) {
    const __nv_bfloat16* nf = normed.data + std::size_t(f) * frame_elems;
    __nv_bfloat16* xf = x + std::size_t(f) * frame_elems;
    run_linear_1x1(c, attn.to_q, nf, hw, q_buf.data);
    run_linear_1x1(c, attn.to_k, nf, hw, k_buf.data);
    run_linear_1x1(c, attn.to_v, nf, hw, v_buf.data);

    for (int q0 = 0; q0 < hw; q0 += q_chunk) {
      const int qn = std::min(q_chunk, hw - q0);
      linear::DenseGemm qk{};
      qk.w = k_buf.data;
      qk.x = q_buf.data + std::size_t(q0) * ch;
      qk.y = scores.data;
      qk.m = qn;
      qk.n = hw;
      qk.k = ch;
      qk.ab_type = CUDA_R_16BF;
      qk.cd_type = CUDA_R_32F;
      qk.compute = CUBLAS_COMPUTE_32F;
      qk.trans_w = true;
      qk.trans_x = false;
      qk.workspace = ws.data;
      qk.workspace_bytes = ws.bytes;
      linear::dense_gemm(qk, c.stream);

      vae_ops::softmax_rows_f32_to_bf16(scores.data, probs.data, qn, hw, scale, c.stream);

      linear::DenseGemm pv{};
      pv.w = v_buf.data;
      pv.x = probs.data;
      pv.y = ctx_buf.data + std::size_t(q0) * ch;
      pv.m = qn;
      pv.n = ch;
      pv.k = hw;
      pv.ab_type = CUDA_R_16BF;
      pv.cd_type = CUDA_R_16BF;
      pv.compute = CUBLAS_COMPUTE_32F;
      pv.trans_w = false;
      pv.trans_x = false;
      pv.workspace = ws.data;
      pv.workspace_bytes = ws.bytes;
      linear::dense_gemm(pv, c.stream);
    }
    run_linear_1x1(c, attn.to_out, ctx_buf.data, hw, xf, xf);
  }
}

struct TileRange {
  int y0 = 0, y1 = 0, x0 = 0, x1 = 0;
};

std::vector<TileRange> build_tile_ranges(int h, int w, int ti_h, int ti_w, int ov_h, int ov_w) {
  const int stride_h = std::max(1, ti_h - ov_h);
  const int stride_w = std::max(1, ti_w - ov_w);
  std::vector<TileRange> out;
  for (int y0 = 0; y0 < h; y0 += stride_h) {
    const int y1 = std::min(y0 + ti_h, h);
    if (y0 > 0 && (y1 - y0) <= ov_h) continue;
    for (int x0 = 0; x0 < w; x0 += stride_w) {
      const int x1 = std::min(x0 + ti_w, w);
      if (x0 > 0 && (x1 - x0) <= ov_w) continue;
      out.push_back({y0, y1, x0, x1});
    }
  }
  return out;
}

std::vector<float> make_cosine_ramp(int steps) {
  std::vector<float> r(static_cast<std::size_t>(steps), 1.0f);
  if (steps <= 1) {
    if (steps == 1) r[0] = 0.0f;
    return r;
  }
  for (int i = 0; i < steps; ++i) {
    const double t = double(i) / double(steps - 1);
    r[static_cast<std::size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(t * std::numbers::pi));
  }
  return r;
}

void update_gpu_cache_slot(__nv_bfloat16* dst, const __nv_bfloat16* x, int frames_in, int cache_sz,
                           std::size_t frame_elems, bool has_prev, cudaStream_t stream) {
  const std::size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);
  const int from_x = std::min(frames_in, cache_sz);
  const int keep_prev = cache_sz - from_x;
  if (keep_prev > 0) {
    if (has_prev) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dst + std::size_t(cache_sz - keep_prev) * frame_elems,
                                 std::size_t(keep_prev) * frame_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
      for (int k = 0; k < keep_prev; ++k) {
        CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(k) * frame_elems, x, frame_bytes, cudaMemcpyDeviceToDevice,
                                   stream));
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(keep_prev) * frame_elems,
                             x + std::size_t(frames_in - from_x) * frame_elems, std::size_t(from_x) * frame_bytes,
                             cudaMemcpyDeviceToDevice, stream));
}

}

void SeedVr2Vae::check_cancelled() const {
  if (cancel_flag_ && cancel_flag_->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
}

std::vector<float> SeedVr2Vae::encode_tile(const std::uint8_t* rgb_u8, int src_h, int src_w, int y0, int x0, int t_in,
                                           int tile_h, int tile_w, int t_pad, int slice_latents, cudaStream_t stream) {
  const int t_lat_total = (t_pad - 1) / 4 + 1;
  const int h_lat = tile_h / 8;
  const int w_lat = tile_w / 8;
  std::vector<float> lat_out(std::size_t(k_latent_channels) * t_lat_total * h_lat * w_lat, 0.0f);

  const int split_pix = std::max(4, slice_latents * 4);
  struct SliceSpec {
    int f_start = 0;
    int f_count = 0;
    MemState state = MemState::disabled;
    int lat_start = 0;
    int lat_count = 0;
  };
  std::vector<SliceSpec> slices;
  if (t_pad == 1 || (t_pad - 1) <= split_pix) {
    slices.push_back({0, t_pad, MemState::disabled, 0, t_lat_total});
  } else {
    int pos = 1;
    int lat_pos = 0;
    while (pos < t_pad) {
      const int rem = t_pad - pos;
      const int take = (rem <= split_pix + 3) ? rem : split_pix;
      if (lat_pos == 0) {
        const int f_cnt = take + 1;
        const int l_cnt = (f_cnt - 1) / 4 + 1;
        slices.push_back({0, f_cnt, MemState::initializing, 0, l_cnt});
        lat_pos += l_cnt;
      } else {
        const int l_cnt = take / 4;
        slices.push_back({pos, take, MemState::active, lat_pos, l_cnt});
        lat_pos += l_cnt;
      }
      pos += take;
    }
  }

  CausalCache cache;
  cache.reset(k_enc_cache_slots);
  Bump cache_bump{};
  bool measuring_cache = false;

  auto run_causal_conv = [&](nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int frames_in, int h_in, int w_in,
                             int stride_t, int stride_s, int pad_s, __nv_bfloat16* out, const __nv_bfloat16* residual,
                             MemState state) -> int {
    auto sc = c.scope();
    const int cache_sz = w.kt - stride_t;
    const bool use_cache = (cache_sz > 0 && state != MemState::disabled);
    const std::size_t frame_elems = std::size_t(h_in) * w_in * w.c_in;
    CacheSlot* slot = (use_cache && (measuring_cache || !c.is_measuring())) ? &cache.next() : nullptr;
    if (measuring_cache && slot != nullptr) {
      slot->elems = std::size_t(cache_sz) * frame_elems;
      (void)cache_bump.alloc<__nv_bfloat16>(slot->elems);
    }
    const bool has_prev = (state == MemState::active && cache_sz > 0);
    const int pad_t = (w.kt == 1) ? 0 : (has_prev ? cache_sz : 2);
    const int frames_out = (w.kt == 1) ? frames_in : ((frames_in + pad_t - w.kt) / stride_t + 1);
    const int h_out = (stride_s == 1) ? h_in : (h_in / stride_s);
    const int w_out = (stride_s == 1) ? w_in : (w_in / stride_s);

    const bool t1_collapse =
        (frames_in == 1 && state == MemState::disabled && w.kt == 3 && stride_t == 1 && !w.im2col_layout);
    nn::Tensor<__nv_bfloat16> w_t1{};
    if (t1_collapse) w_t1 = c.alloc<__nv_bfloat16>(w.c_out * 9, w.c_in);

    if (w.im2col_layout) {
      const int rows_out = frames_out * h_out * w_out;
      const int k_cols = w.kt * 9 * w.c_in;
      auto col = c.alloc<__nv_bfloat16>(rows_out, k_cols);
      auto y_f32 = c.alloc<float>(rows_out, w.c_out);
      auto ws = c.alloc_ws(k_blas_ws_bytes);
      if (c.is_measuring()) return frames_out;
      conv::im2col_3d(x, has_prev ? slot->dev : nullptr, col.data, frames_out, frames_in, has_prev ? cache_sz : 0,
                      h_in, w_in, w.c_in, w.kt, stride_t, pad_t, !has_prev && w.kt == 3, stride_s, pad_s, pad_s, h_out,
                      w_out, c.stream);
      linear::DenseGemm g{};
      g.w = w.w;
      g.x = col.data;
      g.y = y_f32.data;
      g.m = rows_out;
      g.n = w.c_out;
      g.k = k_cols;
      g.ab_type = CUDA_R_16BF;
      g.cd_type = CUDA_R_32F;
      g.compute = CUBLAS_COMPUTE_32F;
      g.trans_w = true;
      g.trans_x = false;
      g.workspace = ws.data;
      g.workspace_bytes = ws.bytes;
      linear::dense_gemm(g, c.stream);
      vae_ops::f32_bias_to_bf16(y_f32.data, w.b, residual, out, rows_out, w.c_out, c.stream);
    } else {
      if (c.is_measuring()) return frames_out;
      const __nv_bfloat16* w_ptr = w.w;
      int eff_kt = w.kt;
      int eff_pad_t = pad_t;
      bool eff_rep = (!has_prev && w.kt == 3);
      if (t1_collapse) {
        vae_ops::collapse_temporal_weights_t1(w.w, w_t1.data, std::size_t(w.c_out) * 9 * w.c_in, c.stream);
        w_ptr = w_t1.data;
        eff_kt = 1;
        eff_pad_t = 0;
        eff_rep = false;
      }
      conv::Conv3dParams cp{};
      cp.x = x;
      cp.cache = has_prev ? slot->dev : nullptr;
      cp.weight = w_ptr;
      cp.bias = w.b;
      cp.residual = residual;
      cp.out = out;
      cp.frames = frames_out;
      cp.c_len = has_prev ? cache_sz : 0;
      cp.h_in = h_in;
      cp.w_in = w_in;
      cp.h_out = h_out;
      cp.w_out = w_out;
      cp.c_in = w.c_in;
      cp.c_out = w.c_out;
      cp.kt = eff_kt;
      cp.stride = stride_s;
      cp.pad_top = pad_s;
      cp.pad_left = pad_s;
      cp.stride_t = stride_t;
      cp.frames_in = frames_in;
      cp.replicate_first_frame = eff_rep;
      cp.pad_t = eff_pad_t;
      conv::conv3d_bf16(cp, c.stream);
    }

    if (use_cache && slot != nullptr && slot->dev != nullptr) {
      update_gpu_cache_slot(slot->dev, x, frames_in, cache_sz, frame_elems, has_prev, c.stream);
    }
    return frames_out;
  };

  auto run_resnet = [&](nn::Ctx& c, const VaeResnetW& r, const __nv_bfloat16* x, __nv_bfloat16* out, int f, int h,
                        int w_dim, MemState st) {
    auto sc = c.scope();
    auto h2 = c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm2.channels);
    {
      auto sc1 = c.scope();
      auto h1 = c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm1.channels);
      run_group_norm(c, r.norm1, x, h1.data, f, h, w_dim, true);
      run_causal_conv(c, r.conv1, h1.data, f, h, w_dim, 1, 1, 1, h2.data, nullptr, st);
    }
    run_group_norm(c, r.norm2, h2.data, h2.data, f, h, w_dim, true);
    const __nv_bfloat16* res_ptr = x;
    nn::Tensor<__nv_bfloat16> sc_buf{};
    if (r.has_shortcut) {
      sc_buf = c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm2.channels);
      run_linear_1x1(c, r.shortcut, x, f * h * w_dim, sc_buf.data);
      res_ptr = sc_buf.data;
    }
    run_causal_conv(c, r.conv2, h2.data, f, h, w_dim, 1, 1, 1, out, res_ptr, st);
  };

  auto run_encode_slice = [&](nn::Ctx& c, const std::uint8_t* slice_u8, int f_in, int f_pad_slice, MemState st,
                              float* lat_slice_dev) {
    auto sc = c.scope();
    const std::size_t act_elems = std::size_t(f_pad_slice) * tile_h * tile_w * k_enc_ch[0];
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / k_enc_ch[0]), k_enc_ch[0]);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / k_enc_ch[0]), k_enc_ch[0]);
    __nv_bfloat16* cur_ptr = act_a.data;
    __nv_bfloat16* nxt_ptr = act_b.data;

    int cur_f = f_pad_slice, cur_h = tile_h, cur_w = tile_w;
    {
      auto sc_in = c.scope();
      auto u8_dev = c.alloc<std::uint8_t>(f_in * tile_h * tile_w, 3);
      auto x_rgb = c.alloc<__nv_bfloat16>(f_pad_slice * tile_h * tile_w, 3);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(u8_dev.data, slice_u8, std::size_t(f_in) * tile_h * tile_w * 3,
                                   cudaMemcpyHostToDevice, c.stream));
        vae_ops::rgb_u8_to_bf16_pad(u8_dev.data, x_rgb.data, f_in, tile_h, tile_w, f_pad_slice, tile_h, tile_w,
                                    c.stream);
      }
      run_causal_conv(c, enc_.conv_in, x_rgb.data, cur_f, cur_h, cur_w, 1, 1, 1, cur_ptr, nullptr, st);
    }

    for (int bi = 0; bi < 4; ++bi) {
      const VaeDownBlockW& blk = enc_.down[bi];
      run_resnet(c, blk.resnets[0], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
      std::swap(cur_ptr, nxt_ptr);
      run_resnet(c, blk.resnets[1], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
      std::swap(cur_ptr, nxt_ptr);
      if (blk.has_downsample) {
        const int st_t = blk.temporal_down ? 2 : 1;
        const int pad_t = blk.temporal_down ? ((st == MemState::active) ? 1 : 2) : 0;
        const int next_f = blk.temporal_down ? ((cur_f + pad_t - 3) / 2 + 1) : cur_f;
        const int next_h = cur_h / 2;
        const int next_w = cur_w / 2;
        run_causal_conv(c, blk.downsample, cur_ptr, cur_f, cur_h, cur_w, st_t, 2, 0, nxt_ptr, nullptr, st);
        std::swap(cur_ptr, nxt_ptr);
        cur_f = next_f;
        cur_h = next_h;
        cur_w = next_w;
      }
    }

    run_resnet(c, enc_.mid.resnet0, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
    std::swap(cur_ptr, nxt_ptr);
    run_mid_attn(c, enc_.mid.attn, cur_ptr, cur_f, cur_h, cur_w);
    run_resnet(c, enc_.mid.resnet1, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
    std::swap(cur_ptr, nxt_ptr);
    run_group_norm(c, enc_.norm_out, cur_ptr, cur_ptr, cur_f, cur_h, cur_w, true);

    run_causal_conv(c, enc_.conv_out, cur_ptr, cur_f, cur_h, cur_w, 1, 1, 1, nxt_ptr, nullptr, st);
    if (!c.is_measuring()) {
      vae_ops::split_latent_mean_scale(nxt_ptr, lat_slice_dev, cur_f, cur_h, cur_w, k_vae_scale, c.stream);
    }
  };

  std::size_t max_scratch = 0;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    nn::Ctx m = nn::Ctx::measure();
    measuring_cache = (si == 0 && sl.state != MemState::disabled);
    if (measuring_cache) cache.begin_slice();
    const int f_real = std::max(1, std::min(t_in - sl.f_start, sl.f_count));
    auto lat_dev = m.alloc<float>(k_latent_channels * sl.lat_count * h_lat, w_lat);
    run_encode_slice(m, nullptr, f_real, sl.f_count, sl.state, lat_dev.data);
    measuring_cache = false;
    max_scratch = std::max(max_scratch, m.total_bytes());
  }
  scratch_.resize(max_scratch);
  if (cache_bump.bytes() > 0) {
    cache_arena_.resize(cache_bump.bytes());
    Bump cb = Bump::over(cache_arena_.at(0), cache_arena_.capacity());
    for (CacheSlot& s : cache.slots) {
      if (s.elems > 0) s.dev = cb.alloc<__nv_bfloat16>(s.elems);
    }
  }

  std::vector<std::uint8_t> tile_u8;
  for (const SliceSpec& sl : slices) {
    check_cancelled();
    cache.begin_slice();
    const int f_real = std::max(1, std::min(t_in - sl.f_start, sl.f_count));
    tile_u8.assign(std::size_t(f_real) * tile_h * tile_w * 3, 0);
    for (int fi = 0; fi < f_real; ++fi) {
      const int src_f = std::min(sl.f_start + fi, t_in - 1);
      for (int y = 0; y < tile_h; ++y) {
        const int gy = y0 + y;
        if (gy >= src_h) break;
        const int copy_w = std::min(tile_w, src_w - x0);
        if (copy_w <= 0) continue;
        const std::uint8_t* src_row = rgb_u8 + ((std::size_t(src_f) * src_h + gy) * src_w + x0) * 3;
        std::uint8_t* dst_row = tile_u8.data() + ((std::size_t(fi) * tile_h + y) * tile_w) * 3;
        std::memcpy(dst_row, src_row, std::size_t(copy_w) * 3);
      }
    }

    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto lat_dev = ctx.alloc<float>(k_latent_channels * sl.lat_count * h_lat, w_lat);
    run_encode_slice(ctx, tile_u8.data(), f_real, sl.f_count, sl.state, lat_dev.data);

    std::vector<float> slice_lat(std::size_t(k_latent_channels) * sl.lat_count * h_lat * w_lat);
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(slice_lat.data(), lat_dev.data, slice_lat.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
    }
    const std::size_t hw_l = std::size_t(h_lat) * w_lat;
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      const float* s = slice_lat.data() + std::size_t(ch) * sl.lat_count * hw_l;
      float* d = lat_out.data() + (std::size_t(ch) * t_lat_total + sl.lat_start) * hw_l;
      std::memcpy(d, s, std::size_t(sl.lat_count) * hw_l * sizeof(float));
    }
  }
  return lat_out;
}

std::vector<float> SeedVr2Vae::encode(const std::uint8_t* rgb_u8, int t_in, int h_in, int w_in, int tile_px,
                                      int tile_overlap_px, std::size_t vram_budget_bytes, cudaStream_t stream,
                                      bool* used_tiling) {
  H3_CHECK(has_enc_, "seedvr2 vae: encoder weights not loaded");
  H3_CHECK(rgb_u8 && t_in > 0 && h_in > 0 && w_in > 0, "seedvr2 vae::encode: invalid inputs");
  gpu::DeviceGuard dg(device_);

  const auto [h_pad, w_pad] = pad_spatial_dims(h_in, w_in, 16);
  const int t_pad = pad_temporal_frames(t_in);
  const int t_lat = (t_pad - 1) / 4 + 1;
  const int h_lat = h_pad / 8;
  const int w_lat = w_pad / 8;

  const std::size_t usable =
      vram::usable_bytes_or_fallback(device_, scratch_.capacity() + cache_arena_.capacity(), vram_budget_bytes);
  const int slice_lat = (usable < (std::size_t(4) << 30)) ? 1 : 2;
  const int f_peak = (t_pad == 1) ? 1 : std::min(t_pad, slice_lat * 4 + 1);
  auto est_enc_bytes = [&](int th, int tw) noexcept -> std::size_t {
    const std::size_t cache_b = (t_pad > f_peak) ? (std::size_t(th) * std::size_t(tw) * 4200u) : 0u;
    return std::size_t(f_peak) * std::size_t(th) * std::size_t(tw) * 1400u + cache_b + (std::size_t(256) << 20);
  };
  int eff_tile = tile_px;
  if (eff_tile <= 0 && est_enc_bytes(h_pad, w_pad) > (usable * 85) / 100) {
    eff_tile = 256;
    for (int cand : {1280, 1024, 768, 512, 384, 256}) {
      if (est_enc_bytes(std::min(h_pad, cand), std::min(w_pad, cand)) <= (usable * 85) / 100) {
        eff_tile = cand;
        break;
      }
    }
  }
  const bool do_tile = (eff_tile > 0 && (h_pad > eff_tile || w_pad > eff_tile));
  if (used_tiling) *used_tiling = do_tile;
  if (!do_tile) {
    return encode_tile(rgb_u8, h_in, w_in, 0, 0, t_in, h_pad, w_pad, t_pad, slice_lat, stream);
  }

  perf::state().note("seedvr2_vae_tiled", "SeedVR2 VAE encoder running with spatial tiling");
  const int ti = std::max(64, (eff_tile / 16) * 16);
  const int ov = std::min(std::max(0, (tile_overlap_px / 8) * 8), ti - 16);
  const auto tiles = build_tile_ranges(h_pad, w_pad, ti, ti, ov, ov);

  std::vector<float> accum(std::size_t(k_latent_channels) * t_lat * h_lat * w_lat, 0.0f);
  std::vector<float> weight_acc(std::size_t(h_lat) * w_lat, 0.0f);
  const int blend_ov = ov / 8;

  for (const TileRange& tr : tiles) {
    check_cancelled();
    const int th = tr.y1 - tr.y0;
    const int tw = tr.x1 - tr.x0;
    const std::vector<float> t_lat_buf = encode_tile(rgb_u8, h_in, w_in, tr.y0, tr.x0, t_in, th, tw, t_pad, slice_lat,
                                                     stream);
    const int th_l = th / 8;
    const int tw_l = tw / 8;
    const int ys = tr.y0 / 8;
    const int xs = tr.x0 / 8;
    const int cur_ov_h = std::min(blend_ov, th_l / 2);
    const int cur_ov_w = std::min(blend_ov, tw_l / 2);

    std::vector<float> wh(static_cast<std::size_t>(th_l), 1.0f);
    std::vector<float> ww(static_cast<std::size_t>(tw_l), 1.0f);
    if (cur_ov_h > 0) {
      const auto r = make_cosine_ramp(cur_ov_h);
      if (tr.y0 > 0) std::copy(r.begin(), r.end(), wh.begin());
      if (tr.y1 < h_pad)
        for (int i = 0; i < cur_ov_h; ++i) wh[static_cast<std::size_t>(th_l - cur_ov_h + i)] = 1.0f - r[i];
    }
    if (cur_ov_w > 0) {
      const auto r = make_cosine_ramp(cur_ov_w);
      if (tr.x0 > 0) std::copy(r.begin(), r.end(), ww.begin());
      if (tr.x1 < w_pad)
        for (int i = 0; i < cur_ov_w; ++i) ww[static_cast<std::size_t>(tw_l - cur_ov_w + i)] = 1.0f - r[i];
    }
    for (int y = 0; y < th_l; ++y) {
      const float wy = wh[static_cast<std::size_t>(y)];
      float* w_row = weight_acc.data() + std::size_t(ys + y) * w_lat + xs;
      for (int x = 0; x < tw_l; ++x) w_row[x] += wy * ww[static_cast<std::size_t>(x)];
    }
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      for (int f = 0; f < t_lat; ++f) {
        for (int y = 0; y < th_l; ++y) {
          const float wy = wh[static_cast<std::size_t>(y)];
          const float* s_row = t_lat_buf.data() + ((std::size_t(ch) * t_lat + f) * th_l + y) * tw_l;
          float* d_row = accum.data() + ((std::size_t(ch) * t_lat + f) * h_lat + (ys + y)) * w_lat + xs;
          for (int x = 0; x < tw_l; ++x) d_row[x] += s_row[x] * (wy * ww[static_cast<std::size_t>(x)]);
        }
      }
    }
  }
  for (int ch = 0; ch < k_latent_channels; ++ch) {
    for (int f = 0; f < t_lat; ++f) {
      for (int y = 0; y < h_lat; ++y) {
        const float* w_row = weight_acc.data() + std::size_t(y) * w_lat;
        float* d_row = accum.data() + ((std::size_t(ch) * t_lat + f) * h_lat + y) * w_lat;
        for (int x = 0; x < w_lat; ++x) d_row[x] /= std::max(w_row[x], 1e-6f);
      }
    }
  }
  return accum;
}

std::vector<float> SeedVr2Vae::decode_tile(const float* lat_cthw, int full_h_lat, int full_w_lat, int ly0, int lx0,
                                           int t_lat, int th_lat, int tw_lat, int slice_latents, cudaStream_t stream) {
  const int t_pix_total = std::max(1, (t_lat - 1) * 4 + 1);
  const int th_pix = th_lat * 8;
  const int tw_pix = tw_lat * 8;
  std::vector<float> pix_out(std::size_t(t_pix_total) * th_pix * tw_pix * 3, 0.0f);

  struct SliceSpec {
    int l_start = 0;
    int l_count = 0;
    MemState state = MemState::disabled;
    int f_start = 0;
    int f_count = 0;
  };
  std::vector<SliceSpec> slices;
  const int split_l = std::max(1, slice_latents);
  if (t_lat == 1 || (t_lat - 1) <= split_l) {
    slices.push_back({0, t_lat, MemState::disabled, 0, t_pix_total});
  } else {
    int pos = 1;
    int f_pos = 0;
    while (pos < t_lat) {
      const int take = std::min(split_l, t_lat - pos);
      if (f_pos == 0) {
        const int l_cnt = take + 1;
        const int f_cnt = (l_cnt - 1) * 4 + 1;
        slices.push_back({0, l_cnt, MemState::initializing, 0, f_cnt});
        f_pos += f_cnt;
      } else {
        const int f_cnt = take * 4;
        slices.push_back({pos, take, MemState::active, f_pos, f_cnt});
        f_pos += f_cnt;
      }
      pos += take;
    }
  }

  CausalCache cache;
  cache.reset(k_dec_cache_slots);
  Bump cache_bump{};
  bool measuring_cache = false;

  auto run_causal_conv = [&](nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int f, int h, int w_dim,
                             __nv_bfloat16* out, const __nv_bfloat16* residual, MemState state) {
    auto sc = c.scope();
    const int cache_sz = 2;
    const bool use_cache = (state != MemState::disabled);
    const std::size_t frame_elems = std::size_t(h) * w_dim * w.c_in;
    CacheSlot* slot = (use_cache && (measuring_cache || !c.is_measuring())) ? &cache.next() : nullptr;
    if (measuring_cache && slot != nullptr) {
      slot->elems = std::size_t(cache_sz) * frame_elems;
      (void)cache_bump.alloc<__nv_bfloat16>(slot->elems);
    }
    const bool has_prev = (state == MemState::active);

    const bool t1_collapse = (f == 1 && state == MemState::disabled);
    nn::Tensor<__nv_bfloat16> w_t1{};
    if (t1_collapse) w_t1 = c.alloc<__nv_bfloat16>(w.c_out * 9, w.c_in);
    if (c.is_measuring()) return;

    const __nv_bfloat16* w_ptr = w.w;
    int eff_kt = 3;
    int eff_pad_t = 2;
    bool eff_rep = !has_prev;
    if (t1_collapse) {
      vae_ops::collapse_temporal_weights_t1(w.w, w_t1.data, std::size_t(w.c_out) * 9 * w.c_in, c.stream);
      w_ptr = w_t1.data;
      eff_kt = 1;
      eff_pad_t = 0;
      eff_rep = false;
    }

    conv::Conv3dParams cp{};
    cp.x = x;
    cp.cache = has_prev ? slot->dev : nullptr;
    cp.weight = w_ptr;
    cp.bias = w.b;
    cp.residual = residual;
    cp.out = out;
    cp.frames = f;
    cp.c_len = has_prev ? cache_sz : 0;
    cp.h_in = h;
    cp.w_in = w_dim;
    cp.h_out = h;
    cp.w_out = w_dim;
    cp.c_in = w.c_in;
    cp.c_out = w.c_out;
    cp.kt = eff_kt;
    cp.stride = 1;
    cp.pad_top = 1;
    cp.pad_left = 1;
    cp.stride_t = 1;
    cp.frames_in = f;
    cp.replicate_first_frame = eff_rep;
    cp.pad_t = eff_pad_t;
    conv::conv3d_bf16(cp, c.stream);

    if (use_cache && slot != nullptr && slot->dev != nullptr) {
      update_gpu_cache_slot(slot->dev, x, f, cache_sz, frame_elems, has_prev, c.stream);
    }
  };

  auto run_resnet = [&](nn::Ctx& c, const VaeResnetW& r, const __nv_bfloat16* x, __nv_bfloat16* out, int f, int h,
                        int w_dim, MemState st) {
    auto sc = c.scope();
    auto h2 = c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm2.channels);
    {
      auto sc1 = c.scope();
      auto h1 = c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm1.channels);
      run_group_norm(c, r.norm1, x, h1.data, f, h, w_dim, true);
      run_causal_conv(c, r.conv1, h1.data, f, h, w_dim, h2.data, nullptr, st);
    }
    run_group_norm(c, r.norm2, h2.data, h2.data, f, h, w_dim, true);
    const __nv_bfloat16* res_ptr = x;
    nn::Tensor<__nv_bfloat16> sc_buf{};
    if (r.has_shortcut) {
      sc_buf = c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm2.channels);
      run_linear_1x1(c, r.shortcut, x, f * h * w_dim, sc_buf.data);
      res_ptr = sc_buf.data;
    }
    run_causal_conv(c, r.conv2, h2.data, f, h, w_dim, out, res_ptr, st);
  };

  auto run_decode_slice = [&](nn::Ctx& c, const float* lat_slice_host, int l_cnt, int f_out, MemState st,
                              float* pix_slice_dev) {
    auto sc = c.scope();
    const int max_act_rows = std::max(f_out * th_pix * tw_pix, l_cnt * th_lat * tw_lat * 2);
    auto act_a = c.alloc<__nv_bfloat16>(max_act_rows, 256);
    auto act_b = c.alloc<__nv_bfloat16>(max_act_rows, 256);
    __nv_bfloat16* cur_ptr = act_a.data;
    __nv_bfloat16* nxt_ptr = act_b.data;

    int cur_f = l_cnt, cur_h = th_lat, cur_w = tw_lat;
    {
      auto sc_in = c.scope();
      auto lat_f32 = c.alloc<float>(k_latent_channels * l_cnt * th_lat, tw_lat);
      auto z_bf16 = c.alloc<__nv_bfloat16>(l_cnt * th_lat * tw_lat, k_latent_channels);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(lat_f32.data, lat_slice_host,
                                   std::size_t(k_latent_channels) * l_cnt * th_lat * tw_lat * sizeof(float),
                                   cudaMemcpyHostToDevice, c.stream));
        vae_ops::unscale_latent_to_ndhwc(lat_f32.data, z_bf16.data, l_cnt, th_lat, tw_lat, 1.0f / k_vae_scale,
                                         c.stream);
      }
      run_causal_conv(c, dec_.conv_in, z_bf16.data, cur_f, cur_h, cur_w, cur_ptr, nullptr, st);
    }

    run_resnet(c, dec_.mid.resnet0, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
    std::swap(cur_ptr, nxt_ptr);
    run_mid_attn(c, dec_.mid.attn, cur_ptr, cur_f, cur_h, cur_w);
    run_resnet(c, dec_.mid.resnet1, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
    std::swap(cur_ptr, nxt_ptr);

    for (int bi = 0; bi < 4; ++bi) {
      const VaeUpBlockW& blk = dec_.up[bi];
      const int c_out = k_dec_ch[bi];
      for (int ri = 0; ri < 3; ++ri) {
        run_resnet(c, blk.resnets[ri], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st);
        std::swap(cur_ptr, nxt_ptr);
      }
      if (blk.has_upsample) {
        const int tr = blk.temporal_up ? 2 : 1;
        const bool drop_head = blk.temporal_up && (st != MemState::active);
        const int next_f = cur_f * tr - (drop_head ? 1 : 0);
        const int next_h = cur_h * 2;
        const int next_w = cur_w * 2;
        {
          auto sc_up = c.scope();
          auto expanded = c.alloc<__nv_bfloat16>(cur_f * cur_h * cur_w, c_out * 4 * tr);
          run_linear_1x1(c, blk.upscale_conv, cur_ptr, cur_f * cur_h * cur_w, expanded.data);
          if (!c.is_measuring()) {
            vae_ops::pixel_shuffle_3d(expanded.data, nxt_ptr, cur_f, cur_h, cur_w, c_out, tr, drop_head, c.stream);
          }
        }
        std::swap(cur_ptr, nxt_ptr);
        run_causal_conv(c, blk.conv, cur_ptr, next_f, next_h, next_w, nxt_ptr, nullptr, st);
        std::swap(cur_ptr, nxt_ptr);
        cur_f = next_f;
        cur_h = next_h;
        cur_w = next_w;
      }
    }

    run_group_norm(c, dec_.norm_out, cur_ptr, cur_ptr, cur_f, cur_h, cur_w, true);
    run_causal_conv(c, dec_.conv_out, cur_ptr, cur_f, cur_h, cur_w, nxt_ptr, nullptr, st);
    if (!c.is_measuring()) {
      vae_ops::bf16_to_f32_crop(nxt_ptr, pix_slice_dev, f_out, cur_h, cur_w, cur_h, cur_w, c.stream);
    }
  };

  std::size_t max_scratch = 0;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    nn::Ctx m = nn::Ctx::measure();
    measuring_cache = (si == 0 && sl.state != MemState::disabled);
    if (measuring_cache) cache.begin_slice();
    auto pix_dev = m.alloc<float>(sl.f_count * th_pix * tw_pix, 3);
    run_decode_slice(m, nullptr, sl.l_count, sl.f_count, sl.state, pix_dev.data);
    measuring_cache = false;
    max_scratch = std::max(max_scratch, m.total_bytes());
  }
  scratch_.resize(max_scratch);
  if (cache_bump.bytes() > 0) {
    cache_arena_.resize(cache_bump.bytes());
    Bump cb = Bump::over(cache_arena_.at(0), cache_arena_.capacity());
    for (CacheSlot& s : cache.slots) {
      if (s.elems > 0) s.dev = cb.alloc<__nv_bfloat16>(s.elems);
    }
  }

  std::vector<float> lat_slice;
  for (const SliceSpec& sl : slices) {
    check_cancelled();
    cache.begin_slice();
    lat_slice.resize(std::size_t(k_latent_channels) * sl.l_count * th_lat * tw_lat);
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      for (int fi = 0; fi < sl.l_count; ++fi) {
        for (int y = 0; y < th_lat; ++y) {
          const float* s = lat_cthw + ((std::size_t(ch) * t_lat + (sl.l_start + fi)) * full_h_lat + (ly0 + y)) *
                                          full_w_lat +
                           lx0;
          float* d = lat_slice.data() + ((std::size_t(ch) * sl.l_count + fi) * th_lat + y) * tw_lat;
          std::memcpy(d, s, std::size_t(tw_lat) * sizeof(float));
        }
      }
    }

    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto pix_dev = ctx.alloc<float>(sl.f_count * th_pix * tw_pix, 3);
    run_decode_slice(ctx, lat_slice.data(), sl.l_count, sl.f_count, sl.state, pix_dev.data);

    const std::size_t slice_elems = std::size_t(sl.f_count) * th_pix * tw_pix * 3;
    float* dst = pix_out.data() + std::size_t(sl.f_start) * th_pix * tw_pix * 3;
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(dst, pix_dev.data, slice_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
  }
  return pix_out;
}

std::vector<float> SeedVr2Vae::decode(const float* lat_cthw, int t_lat, int h_lat, int w_lat, int t_out, int h_out,
                                      int w_out, int tile_px, int tile_overlap_px, std::size_t vram_budget_bytes,
                                      cudaStream_t stream, bool* used_tiling) {
  H3_CHECK(has_dec_, "seedvr2 vae: decoder weights not loaded");
  H3_CHECK(lat_cthw && t_lat > 0 && h_lat > 0 && w_lat > 0 && t_out > 0 && h_out > 0 && w_out > 0,
           "seedvr2 vae::decode: invalid inputs");
  gpu::DeviceGuard dg(device_);

  const int h_pad = h_lat * 8;
  const int w_pad = w_lat * 8;
  const int t_pix_pad = std::max(1, (t_lat - 1) * 4 + 1);
  H3_CHECK(t_out <= t_pix_pad && h_out <= h_pad && w_out <= w_pad, "seedvr2 vae::decode: crop exceeds decoded size");

  const std::size_t usable =
      vram::usable_bytes_or_fallback(device_, scratch_.capacity() + cache_arena_.capacity(), vram_budget_bytes);
  const int slice_lat = 1;
  const int f_peak = (t_lat == 1) ? 1 : std::min(t_pix_pad, slice_lat * 4 + 1);
  auto est_dec_bytes = [&](int th, int tw) noexcept -> std::size_t {
    const std::size_t cache_b = (t_lat > slice_lat) ? (std::size_t(th) * std::size_t(tw) * 8200u) : 0u;
    return std::size_t(f_peak) * std::size_t(th) * std::size_t(tw) * 2600u + cache_b + (std::size_t(512) << 20);
  };
  int eff_tile = tile_px;
  if (eff_tile <= 0 && est_dec_bytes(h_pad, w_pad) > (usable * 85) / 100) {
    eff_tile = 256;
    for (int cand : {1280, 1024, 768, 512, 384, 256}) {
      if (est_dec_bytes(std::min(h_pad, cand), std::min(w_pad, cand)) <= (usable * 85) / 100) {
        eff_tile = cand;
        break;
      }
    }
  }
  const bool do_tile = (eff_tile > 0 && (h_pad > eff_tile || w_pad > eff_tile));
  if (used_tiling) *used_tiling = do_tile;
  std::vector<float> full_pad;
  if (!do_tile) {
    full_pad = decode_tile(lat_cthw, h_lat, w_lat, 0, 0, t_lat, h_lat, w_lat, slice_lat, stream);
  } else {
    perf::state().note("seedvr2_vae_tiled", "SeedVR2 VAE decoder running with spatial tiling");
    const int ti_l = std::max(8, eff_tile / 8);
    const int ov_l = std::min(std::max(0, tile_overlap_px / 8), ti_l - 2);
    const auto tiles = build_tile_ranges(h_lat, w_lat, ti_l, ti_l, ov_l, ov_l);
    full_pad.assign(std::size_t(t_pix_pad) * h_pad * w_pad * 3, 0.0f);
    std::vector<float> weight_acc(std::size_t(h_pad) * w_pad, 0.0f);
    const int blend_ov = ov_l * 8;

    for (const TileRange& tr : tiles) {
      check_cancelled();
      const int th_l = tr.y1 - tr.y0;
      const int tw_l = tr.x1 - tr.x0;
      const std::vector<float> t_pix = decode_tile(lat_cthw, h_lat, w_lat, tr.y0, tr.x0, t_lat, th_l, tw_l, slice_lat,
                                                   stream);
      const int th = th_l * 8;
      const int tw = tw_l * 8;
      const int ys = tr.y0 * 8;
      const int xs = tr.x0 * 8;
      const int cur_ov_h = std::min(blend_ov, th / 2);
      const int cur_ov_w = std::min(blend_ov, tw / 2);

      std::vector<float> wh(static_cast<std::size_t>(th), 1.0f);
      std::vector<float> ww(static_cast<std::size_t>(tw), 1.0f);
      if (cur_ov_h > 0) {
        const auto r = make_cosine_ramp(cur_ov_h);
        if (tr.y0 > 0) std::copy(r.begin(), r.end(), wh.begin());
        if (tr.y1 < h_lat)
          for (int i = 0; i < cur_ov_h; ++i) wh[static_cast<std::size_t>(th - cur_ov_h + i)] = 1.0f - r[i];
      }
      if (cur_ov_w > 0) {
        const auto r = make_cosine_ramp(cur_ov_w);
        if (tr.x0 > 0) std::copy(r.begin(), r.end(), ww.begin());
        if (tr.x1 < w_lat)
          for (int i = 0; i < cur_ov_w; ++i) ww[static_cast<std::size_t>(tw - cur_ov_w + i)] = 1.0f - r[i];
      }
      for (int y = 0; y < th; ++y) {
        const float wy = wh[static_cast<std::size_t>(y)];
        float* w_row = weight_acc.data() + std::size_t(ys + y) * w_pad + xs;
        for (int x = 0; x < tw; ++x) w_row[x] += wy * ww[static_cast<std::size_t>(x)];
      }
      for (int f = 0; f < t_pix_pad; ++f) {
        for (int y = 0; y < th; ++y) {
          const float wy = wh[static_cast<std::size_t>(y)];
          const float* s_row = t_pix.data() + (std::size_t(f) * th + y) * tw * 3;
          float* d_row = full_pad.data() + ((std::size_t(f) * h_pad + (ys + y)) * w_pad + xs) * 3;
          for (int x = 0; x < tw; ++x) {
            const float w_val = wy * ww[static_cast<std::size_t>(x)];
            d_row[x * 3 + 0] += s_row[x * 3 + 0] * w_val;
            d_row[x * 3 + 1] += s_row[x * 3 + 1] * w_val;
            d_row[x * 3 + 2] += s_row[x * 3 + 2] * w_val;
          }
        }
      }
    }
    for (int f = 0; f < t_pix_pad; ++f) {
      for (int y = 0; y < h_pad; ++y) {
        const float* w_row = weight_acc.data() + std::size_t(y) * w_pad;
        float* d_row = full_pad.data() + (std::size_t(f) * h_pad + y) * w_pad * 3;
        for (int x = 0; x < w_pad; ++x) {
          const float inv = 1.0f / std::max(w_row[x], 1e-6f);
          d_row[x * 3 + 0] *= inv;
          d_row[x * 3 + 1] *= inv;
          d_row[x * 3 + 2] *= inv;
        }
      }
    }
  }

  if (t_out == t_pix_pad && h_out == h_pad && w_out == w_pad) return full_pad;
  std::vector<float> cropped(std::size_t(t_out) * h_out * w_out * 3);
  for (int f = 0; f < t_out; ++f) {
    for (int y = 0; y < h_out; ++y) {
      const float* s = full_pad.data() + ((std::size_t(f) * h_pad + y) * w_pad) * 3;
      float* d = cropped.data() + ((std::size_t(f) * h_out + y) * w_out) * 3;
      std::memcpy(d, s, std::size_t(w_out) * 3 * sizeof(float));
    }
  }
  return cropped;
}

}

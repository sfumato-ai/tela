#include "models/wan_vae/blocks.h"

#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/wan_vae/kernels/vae_kernels.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace tela::wan_vae {

void run_conv(const Conv& c, const Act& in, conv::Pad pad, int stride_hw, const __half* residual,
              const Act& out, void* prep, cudaStream_t stream) {
  TELA_CHECK(in.stride == c.w.c, "wan_vae: a convolution wants " + std::to_string(c.w.c) +
                                   " input channels, the activation carries " + std::to_string(in.stride));
  const bool staged = pad.top > 0 || pad.bottom > 0 || pad.left > 0 || pad.right > 0;
  const conv::Input prepared =
      staged ? conv::prepare(k_path, k_format, in.data, in.shape(), nullptr, nullptr, nullptr, 1, pad, c.w.c,
                             prep, stream)
             : conv::Input{in.data, nullptr, in.shape()};
  conv::convolve(k_path, k_format, prepared, c.w, 1, stride_hw, residual, out.data, stream);
}

void run_resnet(const Resnet& r, const Act& in, const Act& out, __half* norm_buf, __half* proj_buf,
                void* prep, cudaStream_t stream) {
  kernels::rms_scale(in.data, in.pixels(), in.channels, in.stride, r.norm1, true, in.stride, norm_buf,
                     stream);
  run_conv(r.conv1, {norm_buf, in.height, in.width, in.channels, in.stride}, k_pad_same, 1, nullptr, out,
           prep, stream);

  kernels::rms_scale(out.data, out.pixels(), out.channels, out.stride, r.norm2, true, out.stride, norm_buf,
                     stream);
  const Act second{norm_buf, out.height, out.width, out.channels, out.stride};
  if (r.has_shortcut) {
    const Act projected{proj_buf, out.height, out.width, out.channels, out.stride};
    run_conv(r.shortcut, in, k_pad_none, 1, nullptr, projected, prep, stream);
    run_conv(r.conv2, second, k_pad_same, 1, projected.data, out, prep, stream);
  } else {
    run_conv(r.conv2, second, k_pad_same, 1, in.data, out, prep, stream);
  }
}

void run_attention(const Attention& a, const Act& in, const Act& out, __half* normed, __half* context,
                   const Pool& pool, cudaStream_t stream) {
  const int n = in.pixels(), c = in.channels;
  kernels::rms_scale(in.data, n, c, in.stride, a.norm, false, in.stride, normed, stream);

  const int wide = 3 * c;
  const Act qkv{pool.qkv, in.height, in.width, wide, wide};
  run_conv(a.to_qkv, {normed, in.height, in.width, c, in.stride}, k_pad_none, 1, nullptr, qkv, pool.prep,
           stream);

  const __half* q = pool.qkv;
  const __half* k = pool.qkv + c;
  const __half* v = pool.qkv + 2 * c;

  for (int base = 0; base < n; base += k_attn_tile) {
    const int rows = std::min(k_attn_tile, n - base);
    linear::dense_gemm({.w = k,
                        .x = q + std::size_t(base) * std::size_t(wide),
                        .y = pool.scores,
                        .m = rows,
                        .n = n,
                        .k = c,
                        .ab_type = CUDA_R_16F,
                        .cd_type = CUDA_R_32F,
                        .compute = CUBLAS_COMPUTE_32F,
                        .ldx = wide,
                        .ldy = n,
                        .alpha = 1.f / std::sqrt(float(c)),
                        .ldw = wide},
                       stream);
    kernels::softmax(pool.scores, rows, n, stream);
    kernels::narrow(pool.scores, std::size_t(rows) * std::size_t(n), pool.scores_half, stream);
    linear::dense_gemm({.w = v,
                        .x = pool.scores_half,
                        .y = context + std::size_t(base) * std::size_t(in.stride),
                        .m = rows,
                        .n = c,
                        .k = n,
                        .ab_type = CUDA_R_16F,
                        .cd_type = CUDA_R_16F,
                        .compute = CUBLAS_COMPUTE_32F,
                        .ldx = n,
                        .ldy = in.stride,
                        .ldw = wide,
                        .trans_w = false},
                       stream);
  }
  run_conv(a.proj, {context, in.height, in.width, c, in.stride}, k_pad_none, 1, in.data, out, pool.prep,
           stream);
}

void* Staging::to_device(const void* host, std::size_t bytes) {
  void* dst = heap.alloc(bytes, k_align);
  CUDA_CHECK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  return dst;
}

const __half* Staging::gamma(const std::string& name, int channels, int rank) {
  std::vector<std::int64_t> shape(std::size_t(rank), 1);
  shape[0] = channels;
  expect_float(st, name, shape);
  raw.assign(std::size_t(channels), 0.f);
  read_into(st, name, raw.data(), raw.size());
  packed.assign(raw.size(), __half{});
  for (std::size_t i = 0; i < raw.size(); ++i) packed[i] = __float2half_rn(raw[i]);
  return static_cast<const __half*>(to_device(packed.data(), packed.size() * sizeof(__half)));
}

void Staging::ensure_staging(std::size_t bytes) {
  if (bytes > device.capacity()) device.resize(bytes);
}

Conv Staging::conv_at(const std::string& name, int out_dim, int in_dim, int taps, bool flat) {
  const int k_pad = padded_channels(out_dim), c_pad = padded_channels(in_dim);
  const int taps_t = (flat || taps == 1) ? 1 : temporal_taps;
  if (flat) expect_float(st, name + ".weight", {out_dim, in_dim, taps, taps});
  else expect_float(st, name + ".weight", {out_dim, in_dim, taps_t, taps, taps});
  expect_float(st, name + ".bias", {out_dim});

  const std::size_t taps_sq = std::size_t(taps) * std::size_t(taps);
  const std::size_t per_out = std::size_t(in_dim) * std::size_t(taps_t) * taps_sq;
  raw.assign(std::size_t(out_dim) * per_out, 0.f);
  read_into(st, name + ".weight", raw.data(), raw.size());

  const std::size_t keep = std::size_t(taps_t - 1) * taps_sq;
  packed.assign(std::size_t(k_pad) * std::size_t(c_pad) * taps_sq + std::size_t(k_pad), __half{});
  for (int o = 0; o < out_dim; ++o)
    for (int i = 0; i < in_dim; ++i)
      for (std::size_t t = 0; t < taps_sq; ++t)
        packed[(std::size_t(o) * std::size_t(c_pad) + std::size_t(i)) * taps_sq + t] = __float2half_rn(
            raw[std::size_t(o) * per_out + (std::size_t(i) * std::size_t(taps_t) * taps_sq) + keep + t]);

  const std::size_t bias_off = std::size_t(k_pad) * std::size_t(c_pad) * taps_sq;
  raw.assign(std::size_t(out_dim), 0.f);
  read_into(st, name + ".bias", raw.data(), raw.size());
  for (int o = 0; o < out_dim; ++o) packed[bias_off + std::size_t(o)] = __float2half_rn(raw[std::size_t(o)]);

  const std::size_t bytes = packed.size() * sizeof(__half);
  ensure_staging(bytes);
  const auto* staged = reinterpret_cast<const __half*>(device.at(0));
  CUDA_CHECK(cudaMemcpyAsync(device.at(0), packed.data(), bytes, cudaMemcpyHostToDevice, stream));

  void* slot = heap.alloc(conv::weight_bytes(k_format, k_pad, 1, taps, taps, c_pad), k_align);
  const conv::Weight w = conv::weight_at(k_format, slot, k_pad, 1, taps, taps, c_pad);
  conv::prepare_weight(k_format, staged, staged + bias_off, k_pad, c_pad, 1, taps, taps, 0, w, stream);
  gpu::sync_setup(stream);
  return {w};
}

Resnet load_resnet(Staging& s, const std::string& prefix, int in_dim, int out_dim) {
  Resnet r{};
  r.norm1 = s.gamma(prefix + ".residual.0.gamma", in_dim);
  r.conv1 = s.conv_at(prefix + ".residual.2", out_dim, in_dim, 3);
  r.norm2 = s.gamma(prefix + ".residual.3.gamma", out_dim);
  r.conv2 = s.conv_at(prefix + ".residual.6", out_dim, out_dim, 3);
  if (in_dim != out_dim) {
    r.shortcut = s.conv_at(prefix + ".shortcut", out_dim, in_dim, 1);
    r.has_shortcut = true;
  }
  return r;
}

void Budget::plane_at(int height, int width, int channels) {
  plane = std::max(plane, std::size_t(height) * std::size_t(width) * std::size_t(padded_channels(channels)));
}

void Budget::prepare_at(int height, int width, int channels, conv::Pad pad) {
  const int wide = padded_channels(channels);
  const conv::Shape shape{1, 1, height, width, wide};
  prep = std::max(prep, round_up(conv::prepared_bytes(k_format, shape, pad, wide), k_align));
}

void Budget::attention_at(int height, int width, int channels) {
  const std::size_t pixels = std::size_t(height) * std::size_t(width);
  qkv = std::max(qkv, pixels * std::size_t(3 * channels));
  scores = std::max(scores, std::size_t(std::min<int>(k_attn_tile, int(pixels))) * pixels);
  plane_at(height, width, 3 * channels);
  prepare_at(height, width, channels, k_pad_none);
}

std::size_t Budget::total() const {
  return 5 * round_up(plane * sizeof(__half), k_align) + prep + round_up(qkv * sizeof(__half), k_align) +
         round_up(scores * sizeof(float), k_align) + round_up(scores * sizeof(__half), k_align);
}

Pool carve(const Budget& b, void* scratch, std::size_t bytes, const char* who) {
  auto* base = static_cast<std::byte*>(scratch);
  std::size_t off = 0;
  const auto take = [&](std::size_t need) {
    void* at = base + off;
    off += round_up(need, k_align);
    TELA_CHECK(off <= bytes, std::string(who) + ": scratch is " + std::to_string(bytes) +
                               " bytes, the plan needs " + std::to_string(off));
    return at;
  };
  Pool pool{};
  for (auto*& plane : pool.plane) plane = static_cast<__half*>(take(b.plane * sizeof(__half)));
  pool.prep = take(b.prep);
  pool.qkv = static_cast<__half*>(take(b.qkv * sizeof(__half)));
  pool.scores = static_cast<float*>(take(b.scores * sizeof(float)));
  pool.scores_half = static_cast<__half*>(take(b.scores * sizeof(__half)));
  return pool;
}

std::size_t conv_bytes(int out_dim, int in_dim, int taps) {
  return round_up(conv::weight_bytes(k_format, padded_channels(out_dim), 1, taps, taps,
                                     padded_channels(in_dim)),
                  k_align);
}

std::size_t norm_bytes(int dim) { return round_up(std::size_t(dim) * sizeof(__half), k_align); }

std::size_t resnet_bytes(int in_dim, int out_dim) {
  std::size_t total = norm_bytes(in_dim) + conv_bytes(out_dim, in_dim, 3) + norm_bytes(out_dim) +
                      conv_bytes(out_dim, out_dim, 3);
  if (in_dim != out_dim) total += conv_bytes(out_dim, in_dim, 1);
  return total;
}

std::size_t mid_bytes(int dim) {
  return resnet_bytes(dim, dim) + norm_bytes(dim) + conv_bytes(3 * dim, dim, 1) + conv_bytes(dim, dim, 1) +
         resnet_bytes(dim, dim);
}

}

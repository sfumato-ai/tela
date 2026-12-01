#include "models/vae/audio/audio_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <stdexcept>

namespace h3::audio_vae {

namespace {

constexpr int k_block = 256;
constexpr int k_halo = 32;

constexpr int k_dec_chunk_core_steps = 256;
constexpr int k_dec_chunk_halo_steps = 32;
constexpr int k_max_dec_chunk_steps = k_dec_chunk_core_steps + 2 * k_dec_chunk_halo_steps;
constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;
constexpr std::size_t k_weights_align_bytes = 256;
constexpr std::uint32_t k_gemm_align_bytes = 16;

struct Act {
  float* data = nullptr;
  int rows = 0, cols = 0, pad = 0;
  __host__ __device__ float* at(int stream, int row = 0) const {
    return data + (std::size_t(pad) + std::size_t(stream) * (rows + pad) + row) * cols;
  }
  std::size_t stride() const { return std::size_t(rows + pad) * cols; }
  std::size_t floats() const { return (std::size_t(streams) * rows + 3 * std::size_t(pad)) * cols; }
};

std::size_t max_act_floats(int steps) {
  auto size_of = [](int rows, int cols) {
    return (std::size_t(streams) * rows + 3 * std::size_t(k_halo)) * cols;
  };
  std::size_t m = std::max(size_of(steps, 2048), size_of(steps, 1024));
  constexpr int k_rates[7] = {5, 5, 2, 2, 2, 2, 2};
  int rows = steps, cols = 1024;
  for (int i = 0; i < 7; ++i) {
    rows *= k_rates[i];
    cols /= 2;
    m = std::max(m, size_of(rows, cols));
  }
  return m;
}

std::size_t max_up_floats(int steps) {
  return std::size_t(streams) * 2 * 6400 * std::size_t(steps);
}

struct DecodeBuffers {
  float *latent, *z_unnorm, *pcm;
  float *a, *b, *c, *d, *e, *up;
  std::size_t act_floats;
  void* workspace;
  std::size_t bytes;
};

DecodeBuffers carve_decode(Bump& bump, int steps) {
  DecodeBuffers buf{};
  buf.act_floats = max_act_floats(steps);
  buf.latent = bump.alloc<float>(std::size_t(channels) * streams * steps);
  buf.z_unnorm = bump.alloc<float>(std::size_t(streams) * steps * channels);
  buf.pcm = bump.alloc<float>(std::size_t(streams) * steps * step_samples);
  buf.a = bump.alloc<float>(buf.act_floats);
  buf.b = bump.alloc<float>(buf.act_floats);
  buf.c = bump.alloc<float>(buf.act_floats);
  buf.d = bump.alloc<float>(buf.act_floats);
  buf.e = bump.alloc<float>(buf.act_floats);
  buf.up = bump.alloc<float>(max_up_floats(steps));
  buf.workspace = bump.alloc<std::byte>(k_workspace_bytes);
  buf.bytes = bump.bytes();
  return buf;
}

__global__ void unnorm_kernel(const float* __restrict__ latent, const float* __restrict__ mean,
                              const float* __restrict__ stddev, float* __restrict__ out, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(streams) * steps * channels;
  if (i >= total) return;
  const int c = int(i % channels);
  const int t = int(i / channels % steps);
  const int s = int(i / (std::size_t(channels) * steps));
  const float v = latent[(std::size_t(c) * streams + s) * steps + t];
  out[i] = v * stddev[c] + mean[c];
}

__global__ void upsample_snake_kernel(Act x, const float* __restrict__ filter, const float* __restrict__ alpha,
                                      const float* __restrict__ inv_beta, float* __restrict__ up) {
  const int out_rows = x.rows * 2;
  const std::size_t total = std::size_t(streams) * out_rows * x.cols;
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % x.cols);
  const int u = int(i / x.cols % out_rows);
  const int s = int(i / (std::size_t(x.cols) * out_rows));
  const float* base = x.at(s);
  const int q = u >> 1;
  float sum = 0.f;
  if ((u & 1) == 0) {
    #pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const int f = 2 * idx + 1;
      const int t = min(max(q + (5 - f) / 2, 0), x.rows - 1);
      sum += base[std::size_t(t) * x.cols + c] * filter[f];
    }
  } else {
    #pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const int f = 2 * idx;
      const int t = min(max(q + 3 - idx, 0), x.rows - 1);
      sum += base[std::size_t(t) * x.cols + c] * filter[f];
    }
  }
  const float val = sum * 2.f;
  const float sn = sinf(alpha[c] * val);
  up[i] = val + (sn * sn) * inv_beta[c];
}

__global__ void downsample_kernel(const float* __restrict__ up, const float* __restrict__ filter, Act y) {
  const int up_rows = y.rows * 2;
  const std::size_t total = std::size_t(streams) * y.rows * y.cols;
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % y.cols);
  const int q = int(i / y.cols % y.rows);
  const int s = int(i / (std::size_t(y.cols) * y.rows));
  const float* base = up + std::size_t(s) * up_rows * y.cols;
  float sum = 0.f;
  #pragma unroll
  for (int f = 0; f < 12; ++f) {
    const int u = min(max(2 * q + f - 5, 0), up_rows - 1);
    sum += base[std::size_t(u) * y.cols + c] * filter[f];
  }
  y.at(s, q)[c] = sum;
}

__global__ void add_act_kernel(Act x, Act y) {
  const std::size_t total = std::size_t(streams) * y.rows * y.cols;
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % y.cols);
  const int t = int(i / y.cols % y.rows);
  const int s = int(i / (std::size_t(y.cols) * y.rows));
  y.at(s, t)[c] += x.at(s, t)[c];
}

__global__ void scale_act_kernel(Act x, float scale, Act y) {
  const std::size_t total = std::size_t(streams) * y.rows * y.cols;
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= total) return;
  const int c = int(i % y.cols);
  const int t = int(i / y.cols % y.rows);
  const int s = int(i / (std::size_t(y.cols) * y.rows));
  y.at(s, t)[c] = x.at(s, t)[c] * scale;
}

__global__ void conv_post_kernel(Act x, const float* __restrict__ weight, float* __restrict__ pcm) {
  const std::size_t total = std::size_t(streams) * x.rows;
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= total) return;
  const int t = int(i % x.rows);
  const int s = int(i / x.rows);
  float sum = 0.f;
  for (int c = 0; c < 8; ++c) {
    for (int tap = 0; tap < 7; ++tap) {
      sum += x.at(s, t + tap - 3)[c] * weight[c * 7 + tap];
    }
  }
  pcm[std::size_t(t) * streams + s] = fminf(fmaxf(sum, -1.f), 1.f);
}

struct BigVganRunner {
  const DecoderLayout& model;
  const float* device;
  const DecodeBuffers& buf;
  cudaStream_t stream;

  const float* at(Offset offset) const { return device + offset; }
  cublasComputeType_t compute() const {
    return model.math == Math::tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  }

  void zero(const Act& a) const { CUDA_CHECK(cudaMemsetAsync(a.data, 0, a.floats() * sizeof(float), stream)); }

  void activation(const AntiAliasAct& act, const Act& x, const Act& y) const {
    const std::size_t up_elems = std::size_t(streams) * x.rows * 2 * x.cols;
    upsample_snake_kernel<<<blocks_for(up_elems, k_block), k_block, 0, stream>>>(
        x, at(act.up_filter), at(act.alpha), at(act.inv_beta), buf.up);
    CUDA_CHECK(cudaGetLastError());
    const std::size_t down_elems = std::size_t(streams) * y.rows * y.cols;
    downsample_kernel<<<blocks_for(down_elems, k_block), k_block, 0, stream>>>(buf.up, at(act.down_filter), y);
    CUDA_CHECK(cudaGetLastError());
  }

  void convolve(const Layer& layer, const Act& x, int dilation, int pad, const Act& y, bool accumulate) const {
    for (int tap = 0; tap < layer.taps; ++tap) {
      linear::dense_gemm({.w = at(layer.weight) + std::size_t(tap) * layer.out * layer.in,
                          .x = x.at(0) + std::ptrdiff_t(tap * dilation - pad) * x.cols,
                          .y = y.at(0),
                          .bias = tap == 0 ? at(layer.bias) : nullptr,
                          .m = y.rows,
                          .n = layer.out,
                          .k = layer.in,
                          .compute = compute(),
                          .ldx = x.cols,
                          .stride_x = std::int64_t(x.stride()),
                          .ldy = y.cols,
                          .stride_y = std::int64_t(y.stride()),
                          .batches = streams,
                          .beta = tap > 0 || accumulate ? 1.f : 0.f,
                          .min_align = k_gemm_align_bytes,
                          .workspace = buf.workspace,
                          .workspace_bytes = k_workspace_bytes},
                         stream);
    }
  }

  void convolve_transpose(const Layer& layer, int stride, const Act& x, const Act& y) const {
    const int pad = (layer.taps - stride) / 2;
    bool phase_seen[8] = {};
    for (int tap = 0; tap < layer.taps; ++tap) {
      const int v = tap - pad;
      int delta = v / stride;
      int r = v % stride;
      if (r < 0) {
        r += stride;
        --delta;
      }
      const bool first = !phase_seen[r];
      phase_seen[r] = true;
      linear::dense_gemm({.w = at(layer.weight) + std::size_t(tap) * layer.out * layer.in,
                          .x = x.at(0) - std::ptrdiff_t(delta) * x.cols,
                          .y = y.at(0) + std::ptrdiff_t(r) * layer.out,
                          .bias = first ? at(layer.bias) : nullptr,
                          .m = x.rows,
                          .n = layer.out,
                          .k = layer.in,
                          .compute = compute(),
                          .ldx = x.cols,
                          .stride_x = std::int64_t(x.stride()),
                          .ldy = std::int64_t(stride) * y.cols,
                          .stride_y = std::int64_t(y.stride()),
                          .batches = streams,
                          .beta = first ? 0.f : 1.f,
                          .min_align = k_gemm_align_bytes,
                          .workspace = buf.workspace,
                          .workspace_bytes = k_workspace_bytes},
                         stream);
    }
  }
};

Act run_upsample_stages(const BigVganRunner& net, Act cur) {
  constexpr int k_dilations[3] = {1, 3, 5};
  for (int i = 0; i < 7; ++i) {
    const UpStage& st = net.model.stages[i];
    const int next_rows = cur.rows * st.stride;
    const int next_cols = cur.cols / 2;

    float* up_ptr = (cur.data == net.buf.a) ? net.buf.b : net.buf.a;
    float* rb_ptr = (up_ptr == net.buf.a) ? net.buf.b : net.buf.a;
    Act up_out{up_ptr, next_rows, next_cols, k_halo};
    Act rb_x{rb_ptr, next_rows, next_cols, k_halo};
    Act acc{net.buf.c, next_rows, next_cols, k_halo};
    Act tmp1{net.buf.d, next_rows, next_cols, k_halo};
    Act tmp2{net.buf.e, next_rows, next_cols, k_halo};
    net.zero(up_out);
    net.convolve_transpose(st.up, st.stride, cur, up_out);

    net.zero(acc);
    net.zero(tmp1);
    net.zero(tmp2);
    const std::size_t elems = std::size_t(streams) * next_rows * next_cols;
    for (int j = 0; j < 3; ++j) {
      const AmpBlock& blk = st.resblocks[j];
      CUDA_CHECK(cudaMemcpyAsync(rb_x.data, up_out.data, up_out.floats() * sizeof(float), cudaMemcpyDeviceToDevice,
                                 net.stream));
      for (int m = 0; m < 3; ++m) {
        const int d = k_dilations[m];
        const int pad1 = (blk.kernel * d - d) / 2;
        const int pad2 = (blk.kernel - 1) / 2;
        net.activation(blk.acts[2 * m], rb_x, tmp1);
        net.convolve(blk.convs1[m], tmp1, d, pad1, tmp2, false);
        net.activation(blk.acts[2 * m + 1], tmp2, tmp1);
        net.convolve(blk.convs2[m], tmp1, 1, pad2, rb_x, true);
      }
      if (j == 0) {
        CUDA_CHECK(cudaMemcpyAsync(acc.data, rb_x.data, acc.floats() * sizeof(float), cudaMemcpyDeviceToDevice,
                                   net.stream));
      } else {
        add_act_kernel<<<blocks_for(elems, k_block), k_block, 0, net.stream>>>(rb_x, acc);
        CUDA_CHECK(cudaGetLastError());
      }
    }

    scale_act_kernel<<<blocks_for(elems, k_block), k_block, 0, net.stream>>>(acc, 1.f / 3.f, up_out);
    CUDA_CHECK(cudaGetLastError());
    cur = up_out;
  }
  return cur;
}

void run_decode_chunk(const BigVganRunner& net, const float* src_lat, int chunk_steps, int trim_steps, int keep_steps,
                      float* pcm_dst) {
  const std::size_t lat_floats = std::size_t(channels) * streams * chunk_steps;
  CUDA_CHECK(cudaMemcpyAsync(net.buf.latent, src_lat, lat_floats * sizeof(float), cudaMemcpyHostToDevice, net.stream));
  unnorm_kernel<<<blocks_for(lat_floats, k_block), k_block, 0, net.stream>>>(
      net.buf.latent, net.at(net.model.latents_mean), net.at(net.model.latents_std), net.buf.z_unnorm, chunk_steps);
  CUDA_CHECK(cudaGetLastError());

  Act cur{net.buf.a, chunk_steps, 2048, k_halo};
  net.zero(cur);
  linear::dense_gemm({.w = net.at(net.model.dec_in_proj.weight),
                      .x = net.buf.z_unnorm,
                      .y = cur.at(0),
                      .bias = net.at(net.model.dec_in_proj.bias),
                      .m = chunk_steps,
                      .n = 2048,
                      .k = channels,
                      .compute = net.compute(),
                      .ldx = channels,
                      .stride_x = std::int64_t(chunk_steps) * channels,
                      .ldy = 2048,
                      .stride_y = std::int64_t(cur.stride()),
                      .batches = streams,
                      .beta = 0.f,
                      .min_align = k_gemm_align_bytes,
                      .workspace = net.buf.workspace,
                      .workspace_bytes = k_workspace_bytes},
                     net.stream);

  Act next{net.buf.b, chunk_steps, 1024, k_halo};
  net.zero(next);
  net.convolve(net.model.conv_pre, cur, 1, 3, next, false);
  cur = run_upsample_stages(net, next);

  Act post{net.buf.d, cur.rows, cur.cols, k_halo};
  net.zero(post);
  net.activation(net.model.act_post, cur, post);
  const std::size_t chunk_pcm_floats = std::size_t(streams) * cur.rows;
  conv_post_kernel<<<blocks_for(chunk_pcm_floats, k_block), k_block, 0, net.stream>>>(
      post, net.at(net.model.conv_post_weight), net.buf.pcm);
  CUDA_CHECK(cudaGetLastError());

  const std::size_t src_off = std::size_t(trim_steps) * step_samples * streams;
  const std::size_t keep_floats = std::size_t(keep_steps) * step_samples * streams;
  CUDA_CHECK(cudaMemcpyAsync(pcm_dst, net.buf.pcm + src_off, keep_floats * sizeof(float), cudaMemcpyDeviceToHost,
                             net.stream));
  CUDA_CHECK(cudaStreamSynchronize(net.stream));  // perf-lint-ok: per-chunk PCM D2H before reusing device scratch
}

}

std::size_t decode_scratch_bytes(const DecoderHostModel& model, int steps) {
  if (steps < 1) throw std::invalid_argument("audio_vae::decode_scratch_bytes: steps must be positive");
  Bump bump = Bump::measure();
  return round_up(model.weight_bytes, k_weights_align_bytes) +
         carve_decode(bump, std::min(steps, k_max_dec_chunk_steps)).bytes;
}

std::vector<float> decode(const DecoderHostModel& model, const float* latent, int steps, void* scratch,
                          cudaStream_t stream) {
  if (steps < 1 || !latent || !scratch)
    throw std::invalid_argument("audio_vae::decode: steps, latent, and scratch must be valid");
  const std::size_t weights_stride_bytes = round_up(model.weight_bytes, k_weights_align_bytes);
  CUDA_CHECK(cudaMemcpyAsync(scratch, model.pinned->data(), model.weight_bytes, cudaMemcpyHostToDevice, stream));
  const auto* device = static_cast<const float*>(scratch);
  void* act_scratch = static_cast<std::byte*>(scratch) + weights_stride_bytes;
  const int chunk_steps_max = std::min(steps, k_max_dec_chunk_steps);
  Bump bump = Bump::over(act_scratch, decode_scratch_bytes(model, steps) - weights_stride_bytes);
  const DecodeBuffers buf = carve_decode(bump, chunk_steps_max);
  const BigVganRunner net{model, device, buf, stream};

  const bool single_chunk = (steps <= k_max_dec_chunk_steps);
  const int step_stride = single_chunk ? steps : k_dec_chunk_core_steps;
  std::vector<float> pcm(std::size_t(streams) * steps * step_samples);
  std::vector<float> chunk_lat(single_chunk ? 0 : std::size_t(channels) * streams * chunk_steps_max);

  for (int s0 = 0; s0 < steps; s0 += step_stride) {
    const int s1 = std::min(s0 + step_stride, steps);
    const int lo = single_chunk ? 0 : std::max(0, s0 - k_dec_chunk_halo_steps);
    const int hi = single_chunk ? steps : std::min(steps, s1 + k_dec_chunk_halo_steps);
    const int chunk_steps = hi - lo;

    const float* src_lat = latent;
    if (!single_chunk) {
      for (int c = 0; c < channels; ++c) {
        for (int s = 0; s < streams; ++s) {
          std::copy_n(latent + (std::size_t(c) * streams + s) * steps + lo, chunk_steps,
                      chunk_lat.data() + (std::size_t(c) * streams + s) * chunk_steps);
        }
      }
      src_lat = chunk_lat.data();
    }
    const std::size_t dst_off = std::size_t(s0) * step_samples * streams;
    run_decode_chunk(net, src_lat, chunk_steps, s0 - lo, s1 - s0, pcm.data() + dst_off);
  }
  return pcm;
}

}

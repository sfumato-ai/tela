#include "models/vae/audio/audio_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace h3::audio_vae {

namespace {

constexpr int block = 256;
constexpr int halo = 32;
constexpr int heads = 8, head_dim = 256, width = heads * head_dim;
constexpr int stage_count = 6;
constexpr int stage_divisor[stage_count] = {1, 2, 8, 32, 160, step_samples};

constexpr int chunk_core_steps = 200;
constexpr int chunk_halo_steps = 12;
constexpr int max_conv_steps = chunk_core_steps + 2 * chunk_halo_steps;
constexpr std::size_t workspace_bytes = std::size_t(32) << 20;
constexpr std::uint32_t gemm_align = 16;
constexpr float layer_norm_eps = 1e-5f;

struct Act {
  float* data = nullptr;
  int rows = 0, cols = 0, pad = 0;
  __host__ __device__ float* at(int stream, int row = 0) const {
    return data + (std::size_t(pad) + std::size_t(stream) * (rows + pad) + row) * cols;
  }
  std::size_t stride() const { return std::size_t(rows + pad) * cols; }
  std::size_t floats() const { return (std::size_t(streams) * rows + 3 * std::size_t(pad)) * cols; }
};

std::size_t max_stage_floats(int conv_steps) {
  const int length = conv_steps * step_samples;
  std::size_t best = 0;
  for (int s = 0; s < stage_count; ++s) {
    const Act a{nullptr, length / stage_divisor[s], 64 << s, halo};
    best = std::max(best, a.floats());
  }
  return best;
}

struct Buffers {
  Act enc;
  void* workspace;
  float *buf_a, *buf_b, *buf_c, *wave;
  float *n1, *n3, *qkv, *pooled, *mixed, *norm_a, *norm_b, *gate, *act, *z, *latent;
  std::size_t bytes;
};

Buffers carve(Bump& bump, int steps) {
  Buffers b{};
  const int conv_steps = std::min(steps, max_conv_steps);
  const int conv_len = conv_steps * step_samples;
  const int rows = streams * steps;

  b.enc = {bump.alloc<float>(std::size_t(rows) * width), steps, width, 0};
  b.workspace = bump.alloc<std::byte>(workspace_bytes);

  Bump conv = bump.fork();
  const std::size_t stage_floats = max_stage_floats(conv_steps);
  b.buf_a = conv.alloc<float>(stage_floats);
  b.buf_b = conv.alloc<float>(stage_floats);
  b.buf_c = conv.alloc<float>(stage_floats);
  b.wave = conv.alloc<float>(std::size_t(streams) * conv_len);

  Bump head = bump.fork();
  b.n1 = head.alloc<float>(std::size_t(rows) * width);
  b.n3 = head.alloc<float>(std::size_t(rows) * width);
  b.qkv = head.alloc<float>(std::size_t(rows) * 3 * width);
  b.pooled = head.alloc<float>(std::size_t(rows) * channels);
  b.mixed = head.alloc<float>(std::size_t(rows) * channels);
  b.norm_a = head.alloc<float>(std::size_t(rows) * channels);
  b.norm_b = head.alloc<float>(std::size_t(rows) * channels);
  b.gate = head.alloc<float>(std::size_t(rows) * 4 * channels);
  b.act = head.alloc<float>(std::size_t(rows) * 2 * channels);
  b.z = head.alloc<float>(std::size_t(rows) * channels);
  b.latent = head.alloc<float>(std::size_t(channels) * rows);

  bump.take_max(conv);
  bump.take_max(head);
  b.bytes = bump.bytes();
  return b;
}

void zero_halos(const Act& a, cudaStream_t stream) {
  const std::size_t pad_bytes = std::size_t(a.pad) * a.cols * sizeof(float);
  CUDA_CHECK(cudaMemsetAsync(a.data, 0, pad_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(a.data + std::size_t(a.pad + a.rows) * a.cols, 0, pad_bytes, stream));
  CUDA_CHECK(cudaMemsetAsync(a.data + std::size_t(2 * a.pad + 2 * a.rows) * a.cols, 0, pad_bytes, stream));
}

__device__ float block_sum(float value, float* shared) {
  for (int offset = 16; offset > 0; offset /= 2) value += __shfl_xor_sync(0xffffffffu, value, offset);
  __syncthreads();
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
  __syncthreads();
  float total = 0;
  for (int w = 0; w < block / 32; ++w) total += shared[w];
  return total;
}

__device__ float block_max(float value, float* shared) {
  for (int offset = 16; offset > 0; offset /= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  __syncthreads();
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
  __syncthreads();
  float most = shared[0];
  for (int w = 1; w < block / 32; ++w) most = fmaxf(most, shared[w]);
  return most;
}

__global__ void stem_kernel(const float* wave, int length, const float* weight, const float* bias, Act y) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i >= std::size_t(streams) * length * y.cols) return;
  const int o = int(i % y.cols), t = int(i / y.cols % length), s = int(i / y.cols / length);
  float sum = bias[o];
  for (int j = 0; j < 7; ++j) {
    const int at = t + j - 3;
    if (at >= 0 && at < length) sum += weight[j * y.cols + o] * wave[s * length + at];
  }
  y.at(s, t)[o] = sum;
}

__global__ void snake_kernel(Act x, Act y, const float* alpha) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i >= std::size_t(streams) * x.rows * x.cols) return;
  const int c = int(i % x.cols), r = int(i / x.cols % x.rows), s = int(i / x.cols / x.rows);
  const float v = x.at(s, r)[c], a = alpha[c];
  const float t = sinf(a * v);
  y.at(s, r)[c] = t * t * (1.f / (a + 1e-9f)) + v;
}

__global__ void layer_norm_kernel(const float* x, const float* gamma, const float* beta, float* y, int cols) {
  __shared__ float shared[block / 32];
  const float* row = x + std::size_t(blockIdx.x) * cols;
  float sum = 0;
  for (int c = threadIdx.x; c < cols; c += block) sum += row[c];
  const float mean = block_sum(sum, shared) / cols;
  float squares = 0;
  for (int c = threadIdx.x; c < cols; c += block) squares += (row[c] - mean) * (row[c] - mean);
  const float scale = rsqrtf(block_sum(squares, shared) / cols + layer_norm_eps);
  for (int c = threadIdx.x; c < cols; c += block)
    y[std::size_t(blockIdx.x) * cols + c] = (row[c] - mean) * scale * gamma[c] + beta[c];
}

__global__ void attention_kernel(const float* qkv, float* pooled, int steps) {
  extern __shared__ float scores[];
  __shared__ float query[head_dim], shared[block / 32];
  const int n = blockIdx.x, stream = blockIdx.y, d = threadIdx.x;
  const float* q_row = qkv + (std::size_t(stream) * steps + n) * 3 * width;
  float total = 0;
  for (int h = 0; h < heads; ++h) {
    query[d] = q_row[h * head_dim + d];
    __syncthreads();
    for (int j = d; j <= n; j += block) {
      const float* key = qkv + (std::size_t(stream) * steps + j) * 3 * width + width + h * head_dim;
      float dot = 0;
      for (int e = 0; e < head_dim; ++e) dot += query[e] * key[e];
      scores[j] = dot * 0.0625f;
    }
    __syncthreads();
    float most = -INFINITY;
    for (int j = d; j <= n; j += block) most = fmaxf(most, scores[j]);
    most = block_max(most, shared);
    float sum = 0;
    for (int j = d; j <= n; j += block) {
      scores[j] = expf(scores[j] - most);
      sum += scores[j];
    }
    const float denominator = block_sum(sum, shared);
    float out = 0;
    for (int j = 0; j <= n; ++j)
      out += scores[j] * qkv[(std::size_t(stream) * steps + j) * 3 * width + 2 * width + h * head_dim + d];
    total += out / denominator;
    __syncthreads();
  }
  for (int offset = 4; offset > 0; offset /= 2) total += __shfl_down_sync(0xffffffffu, total, offset, 8);
  if (d % 8 == 0) pooled[(std::size_t(stream) * steps + n) * channels + d / 8] = total / (heads * 8);
}

__global__ void gate_kernel(const float* gate_up, float* y, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i >= count) return;
  const std::size_t row = i / (2 * channels), c = i % (2 * channels);
  const float g = gate_up[row * 4 * channels + c], u = gate_up[row * 4 * channels + 2 * channels + c];
  y[i] = 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
}

__global__ void latent_kernel(const float* z, const float* mean, const float* stddev, float* latent, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x;
  if (i >= std::size_t(channels) * streams * steps) return;
  const int t = int(i % steps), s = int(i / steps % streams), c = int(i / steps / streams);
  latent[i] = (z[(std::size_t(s) * steps + t) * channels + c] - mean[c]) / stddev[c];
}

struct Encoder {
  const Layout& model;
  const float* device;
  const Buffers& b;
  cudaStream_t stream;

  const float* at(Offset offset) const { return device + offset; }
  cublasComputeType_t compute() const {
    return model.math == Math::tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  }

  void snake(const Act& x, const Act& y, Offset alpha) const {
    snake_kernel<<<blocks_for(std::size_t(streams) * x.rows * x.cols, block), block, 0, stream>>>(x, y, at(alpha));
    CUDA_CHECK(cudaGetLastError());
  }

  void convolve(const Layer& layer, const Act& x, int stride, int dilation, int pad, const Act& y, bool is_accumulating) const {
    for (int tap = 0; tap < layer.taps; ++tap) {
      linear::dense_gemm({.w = at(layer.weight) + std::size_t(tap) * layer.out * layer.in,
                          .x = x.at(0) + std::ptrdiff_t(tap * dilation - pad) * x.cols,
                          .y = y.at(0),
                          .bias = tap == 0 ? at(layer.bias) : nullptr,
                          .m = y.rows,
                          .n = layer.out,
                          .k = layer.in,
                          .compute = compute(),
                          .ldx = std::int64_t(stride) * x.cols,
                          .stride_x = std::int64_t(x.stride()),
                          .ldy = y.cols,
                          .stride_y = std::int64_t(y.stride()),
                          .batches = streams,
                          .beta = tap > 0 || is_accumulating ? 1.f : 0.f,
                          .min_align = gemm_align,
                          .workspace = b.workspace,
                          .workspace_bytes = workspace_bytes},
                         stream);
    }
  }

  void linear(const Layer& layer, const float* x, float* y, int rows, bool is_accumulating) const {
    linear::dense_gemm({.w = at(layer.weight),
                        .x = x,
                        .y = y,
                        .bias = at(layer.bias),
                        .m = rows,
                        .n = layer.out,
                        .k = layer.in,
                        .compute = compute(),
                        .beta = is_accumulating ? 1.f : 0.f,
                        .min_align = gemm_align,
                        .workspace = b.workspace,
                        .workspace_bytes = workspace_bytes},
                       stream);
  }

  void norm(const Norm& norm, const float* x, float* y, int rows, int cols) const {
    layer_norm_kernel<<<rows, block, 0, stream>>>(x, at(norm.gamma), at(norm.beta), y, cols);
    CUDA_CHECK(cudaGetLastError());
  }
};

void tap(std::vector<Stage>* stages, const char* name, const Act& act, cudaStream_t stream) {
  if (!stages) return;
  CUDA_CHECK(cudaStreamSynchronize(stream));
  Stage stage{name, act.rows, act.cols, std::vector<float>(std::size_t(streams) * act.rows * act.cols)};
  for (int s = 0; s < streams; ++s)
    CUDA_CHECK(cudaMemcpy(&stage.values[std::size_t(s) * act.rows * act.cols], act.at(s),
                          std::size_t(act.rows) * act.cols * sizeof(float), cudaMemcpyDeviceToHost));
  stages->push_back(std::move(stage));
}

constexpr std::size_t weights_align = 256;

std::vector<float> encode_device(const Layout& model, const float* device, const Wave& wave, Crop crop, void* scratch,
                                 cudaStream_t stream, std::vector<Stage>* stages) {
  const int steps = crop.steps, rows = streams * steps;
  if (steps < 1 || crop.first_sample < 0)
    throw std::invalid_argument("audio_vae::encode: the crop needs steps and a start");
  Bump bump = Bump::over(scratch, scratch_bytes(steps));
  const Buffers b = carve(bump, steps);
  const Encoder net{model, device, b, stream};

  const bool single_chunk = (steps <= max_conv_steps);
  const int step_stride = single_chunk ? steps : chunk_core_steps;
  const int conv_cap_len = std::min(steps, max_conv_steps) * step_samples;
  std::vector<float> samples(std::size_t(streams) * conv_cap_len);

  for (int s0 = 0; s0 < steps; s0 += step_stride) {
    if (s0 > 0) CUDA_CHECK(cudaStreamSynchronize(stream));
    const int s1 = std::min(s0 + step_stride, steps);
    const int lo = single_chunk ? 0 : std::max(0, s0 - chunk_halo_steps);
    const int hi = single_chunk ? steps : std::min(steps, s1 + chunk_halo_steps);
    const int c_steps = hi - lo, c_len = c_steps * step_samples;
    const int sample_base = crop.first_sample + lo * step_samples;
    std::fill(samples.begin(), samples.begin() + std::size_t(streams) * c_len, 0.f);
    for (int s = 0; s < streams; ++s) {
      for (int i = 0; i < c_len && sample_base + i < wave.count; ++i)
        samples[std::size_t(s) * c_len + i] = wave.samples[std::size_t(s) * wave.count + sample_base + i];
    }
    CUDA_CHECK(cudaMemcpyAsync(b.wave, samples.data(), std::size_t(streams) * c_len * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    float *p_x = b.buf_a, *p_h = b.buf_b, *p_g = b.buf_c;
    Act x{p_x, c_len, 64, 0};
    stem_kernel<<<blocks_for(std::size_t(streams) * c_len * model.stem.out, block), block, 0, stream>>>(
        b.wave, c_len, net.at(model.stem.weight), net.at(model.stem.bias), x);
    CUDA_CHECK(cudaGetLastError());
    if (single_chunk) tap(stages, "stem", x, stream);

    for (int i = 0; i < 5; ++i) {
      const Block& blk = model.blocks[i];
      const int cur_rows = c_len / stage_divisor[i], cur_cols = 64 << i;
      Act h{p_h, cur_rows, cur_cols, halo};
      Act g{p_g, cur_rows, cur_cols, 0};
      zero_halos(h, stream);
      for (const Unit& unit : blk.units) {
        net.snake(x, h, unit.alpha_a);
        net.convolve(unit.wide, h, 1, unit.dilation, 3 * unit.dilation, g, false);
        net.snake(g, h, unit.alpha_b);
        net.convolve(unit.narrow, h, 1, 1, 0, x, true);
      }
      net.snake(x, h, blk.alpha);
      const int next_rows = c_len / stage_divisor[i + 1], next_cols = 64 << (i + 1);
      Act x_next{p_g, next_rows, next_cols, 0};
      net.convolve(blk.down, h, blk.stride, 1, (blk.stride + 1) / 2, x_next, false);
      std::swap(p_x, p_g);
      x = x_next;
      if (single_chunk) tap(stages, ("b" + std::to_string(i + 1)).c_str(), x, stream);
    }

    Act h5{p_h, c_steps, width, halo};
    zero_halos(h5, stream);
    net.snake(x, h5, model.alpha);
    if (single_chunk) {
      net.convolve(model.last, h5, 1, 1, 1, b.enc, false);
    } else {
      Act chunk_enc{p_g, c_steps, width, 0};
      net.convolve(model.last, h5, 1, 1, 1, chunk_enc, false);
      const int keep = s1 - s0;
      const std::size_t copy_bytes = std::size_t(keep) * width * sizeof(float);
      for (int s = 0; s < streams; ++s) {
        CUDA_CHECK(cudaMemcpyAsync(b.enc.at(s, s0), chunk_enc.at(s, s0 - lo), copy_bytes, cudaMemcpyDeviceToDevice,
                                   stream));
      }
    }
  }
  tap(stages, "enc", b.enc, stream);

  net.norm(model.norm1, b.enc.data, b.n1, rows, width);
  net.norm(model.norm3, b.enc.data, b.n3, rows, width);
  net.linear(model.qkv, b.n1, b.qkv, rows, false);
  const std::size_t attn_smem = std::size_t(steps) * sizeof(float);
  int dev = 0, max_optin = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (attn_smem + 2048 > std::size_t(max_optin))
    throw std::runtime_error("audio_vae::encode: steps=" + std::to_string(steps) +
                             " exceeds device shared memory limit for attention_kernel");
  if (attn_smem > 48u * 1024u)
    CUDA_CHECK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(attn_smem)));
  attention_kernel<<<dim3(steps, streams), block, attn_smem, stream>>>(b.qkv, b.pooled, steps);
  CUDA_CHECK(cudaGetLastError());
  net.linear(model.proj, b.n3, b.mixed, rows, false);
  net.linear(model.attn_proj, b.pooled, b.mixed, rows, true);
  net.norm(model.norm2, b.mixed, b.norm_a, rows, channels);
  net.norm(model.norm_mlp, b.norm_a, b.norm_b, rows, channels);
  net.linear(model.gate_up, b.norm_b, b.gate, rows, false);
  gate_kernel<<<blocks_for(std::size_t(rows) * 2 * channels, block), block, 0, stream>>>(
      b.gate, b.act, std::size_t(rows) * 2 * channels);
  CUDA_CHECK(cudaGetLastError());
  net.linear(model.down, b.act, b.mixed, rows, true);
  tap(stages, "attn", Act{b.mixed, steps, channels, 0}, stream);

  net.linear(model.mean_proj, b.mixed, b.z, rows, false);
  latent_kernel<<<blocks_for(std::size_t(channels) * rows, block), block, 0, stream>>>(
      b.z, net.at(model.latents_mean), net.at(model.latents_std), b.latent, steps);
  CUDA_CHECK(cudaGetLastError());

  std::vector<float> latent(std::size_t(channels) * rows);
  CUDA_CHECK(cudaMemcpyAsync(latent.data(), b.latent, latent.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return latent;
}

}

std::size_t scratch_bytes(int steps) {
  if (steps < 1) throw std::invalid_argument("audio_vae::scratch_bytes: steps must be positive");
  Bump bump = Bump::measure();
  return carve(bump, steps).bytes;
}

std::size_t scratch_bytes(const HostModel& model, int steps) {
  return round_up(model.weight_bytes, weights_align) + scratch_bytes(steps);
}

std::vector<float> encode(const Model& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages) {
  return encode_device(model, model.device, wave, crop, scratch, stream, stages);
}

std::vector<float> encode(const HostModel& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages) {

  const std::size_t w_stride = round_up(model.weight_bytes, weights_align);
  CUDA_CHECK(cudaMemcpyAsync(scratch, model.pinned->data(), model.weight_bytes, cudaMemcpyHostToDevice, stream));
  return encode_device(model, static_cast<const float*>(scratch), wave, crop, static_cast<std::byte*>(scratch) + w_stride,
                       stream, stages);
}

std::vector<std::vector<float>> encode(const HostModel& model, const Wave& wave, const std::vector<Crop>& crops,
                                       void* scratch, cudaStream_t stream) {
  if (crops.empty()) throw std::invalid_argument("audio_vae::encode: crops must not be empty");
  const std::size_t w_stride = round_up(model.weight_bytes, weights_align);
  CUDA_CHECK(cudaMemcpyAsync(scratch, model.pinned->data(), model.weight_bytes, cudaMemcpyHostToDevice, stream));
  void* act_scratch = static_cast<std::byte*>(scratch) + w_stride;
  std::vector<std::vector<float>> out;
  out.reserve(crops.size());
  for (const Crop& crop : crops)
    out.push_back(encode_device(model, static_cast<const float*>(scratch), wave, crop, act_scratch, stream, nullptr));
  return out;
}

}

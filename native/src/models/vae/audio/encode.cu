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

constexpr int k_block = 256;
constexpr int k_halo = 32;
constexpr int k_heads = 8, k_head_dim = 256, k_width = k_heads * k_head_dim;
constexpr int k_stage_count = 6;
constexpr int k_stage_divisor[k_stage_count] = {1, 2, 8, 32, 160, step_samples};

constexpr int k_chunk_core_steps = 200;
constexpr int k_chunk_halo_steps = 12;
constexpr int k_max_conv_steps = k_chunk_core_steps + 2 * k_chunk_halo_steps;
constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;
constexpr std::size_t k_weights_align_bytes = 256;
constexpr std::uint32_t k_gemm_align_bytes = 16;
constexpr float k_layer_norm_eps = 1e-5f;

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
  for (int s = 0; s < k_stage_count; ++s) {
    const Act a{nullptr, length / k_stage_divisor[s], 64 << s, k_halo};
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
  const int conv_steps = std::min(steps, k_max_conv_steps);
  const int conv_len = conv_steps * step_samples;
  const int rows = streams * steps;

  b.enc = {bump.alloc<float>(std::size_t(rows) * k_width), steps, k_width, 0};
  b.workspace = bump.alloc<std::byte>(k_workspace_bytes);

  Bump conv = bump.fork();
  const std::size_t stage_floats = max_stage_floats(conv_steps);
  b.buf_a = conv.alloc<float>(stage_floats);
  b.buf_b = conv.alloc<float>(stage_floats);
  b.buf_c = conv.alloc<float>(stage_floats);
  b.wave = conv.alloc<float>(std::size_t(streams) * conv_len);

  Bump head = bump.fork();
  b.n1 = head.alloc<float>(std::size_t(rows) * k_width);
  b.n3 = head.alloc<float>(std::size_t(rows) * k_width);
  b.qkv = head.alloc<float>(std::size_t(rows) * 3 * k_width);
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
  for (int w = 0; w < k_block / 32; ++w) total += shared[w];
  return total;
}

__device__ float block_max(float value, float* shared) {
  for (int offset = 16; offset > 0; offset /= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  __syncthreads();
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
  __syncthreads();
  float most = shared[0];
  for (int w = 1; w < k_block / 32; ++w) most = fmaxf(most, shared[w]);
  return most;
}

__global__ void stem_kernel(const float* __restrict__ wave, int length, const float* __restrict__ weight,
                            const float* __restrict__ bias, Act y) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= std::size_t(streams) * length * y.cols) return;
  const int o = int(i % y.cols), t = int(i / y.cols % length), s = int(i / y.cols / length);
  float sum = bias[o];
  for (int j = 0; j < 7; ++j) {
    const int at = t + j - 3;
    if (at >= 0 && at < length) sum += weight[j * y.cols + o] * wave[s * length + at];
  }
  y.at(s, t)[o] = sum;
}

__global__ void snake_kernel(Act x, Act y, const float* __restrict__ alpha) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= std::size_t(streams) * x.rows * x.cols) return;
  const int c = int(i % x.cols), r = int(i / x.cols % x.rows), s = int(i / x.cols / x.rows);
  const float v = x.at(s, r)[c], a = alpha[c];
  const float t = sinf(a * v);
  y.at(s, r)[c] = t * t * (1.f / (a + 1e-9f)) + v;
}

__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                  const float* __restrict__ beta, float* __restrict__ y, int cols) {
  __shared__ float shared[k_block / 32];
  const float* row = x + std::size_t(blockIdx.x) * cols;
  float sum = 0;
  for (int c = threadIdx.x; c < cols; c += k_block) sum += row[c];
  const float mean = block_sum(sum, shared) / cols;
  float squares = 0;
  for (int c = threadIdx.x; c < cols; c += k_block) squares += (row[c] - mean) * (row[c] - mean);
  const float scale = rsqrtf(block_sum(squares, shared) / cols + k_layer_norm_eps);
  for (int c = threadIdx.x; c < cols; c += k_block)
    y[std::size_t(blockIdx.x) * cols + c] = (row[c] - mean) * scale * gamma[c] + beta[c];
}

__global__ void attention_kernel(const float* __restrict__ qkv, float* __restrict__ pooled, int steps) {
  extern __shared__ float scores[];
  __shared__ float query[k_head_dim], shared[k_block / 32];
  const int n = blockIdx.x, stream = blockIdx.y, d = threadIdx.x;
  const float* q_row = qkv + (std::size_t(stream) * steps + n) * 3 * k_width;
  float total = 0;
  for (int h = 0; h < k_heads; ++h) {
    query[d] = q_row[h * k_head_dim + d];
    __syncthreads();
    for (int j = d; j <= n; j += k_block) {
      const float* key = qkv + (std::size_t(stream) * steps + j) * 3 * k_width + k_width + h * k_head_dim;
      float dot = 0;
      for (int e = 0; e < k_head_dim; ++e) dot += query[e] * key[e];
      scores[j] = dot * 0.0625f;
    }
    __syncthreads();
    float most = -INFINITY;
    for (int j = d; j <= n; j += k_block) most = fmaxf(most, scores[j]);
    most = block_max(most, shared);
    float sum = 0;
    for (int j = d; j <= n; j += k_block) {
      scores[j] = expf(scores[j] - most);
      sum += scores[j];
    }
    const float denominator = block_sum(sum, shared);
    float out = 0;
    for (int j = 0; j <= n; ++j)
      out += scores[j] * qkv[(std::size_t(stream) * steps + j) * 3 * k_width + 2 * k_width + h * k_head_dim + d];
    total += out / denominator;
    __syncthreads();
  }
  for (int offset = 4; offset > 0; offset /= 2) total += __shfl_down_sync(0xffffffffu, total, offset, 8);
  if (d % 8 == 0) pooled[(std::size_t(stream) * steps + n) * channels + d / 8] = total / (k_heads * 8);
}

__global__ void gate_kernel(const float* __restrict__ gate_up, float* __restrict__ y, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= count) return;
  const std::size_t row = i / (2 * channels), c = i % (2 * channels);
  const float g = gate_up[row * 4 * channels + c], u = gate_up[row * 4 * channels + 2 * channels + c];
  y[i] = 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
}

__global__ void latent_kernel(const float* __restrict__ z, const float* __restrict__ mean,
                              const float* __restrict__ stddev, float* __restrict__ latent, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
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
    snake_kernel<<<blocks_for(std::size_t(streams) * x.rows * x.cols, k_block), k_block, 0, stream>>>(x, y, at(alpha));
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
                          .min_align = k_gemm_align_bytes,
                          .workspace = b.workspace,
                          .workspace_bytes = k_workspace_bytes},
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
                        .min_align = k_gemm_align_bytes,
                        .workspace = b.workspace,
                        .workspace_bytes = k_workspace_bytes},
                       stream);
  }

  void norm(const Norm& norm, const float* x, float* y, int rows, int cols) const {
    layer_norm_kernel<<<rows, k_block, 0, stream>>>(x, at(norm.gamma), at(norm.beta), y, cols);
    CUDA_CHECK(cudaGetLastError());
  }
};

void tap(std::vector<Stage>* stages, const char* name, const Act& act, cudaStream_t stream) {
  if (!stages) return;
  CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: diagnostic tap D2H
  Stage stage{name, act.rows, act.cols, std::vector<float>(std::size_t(streams) * act.rows * act.cols)};
  for (int s = 0; s < streams; ++s)
    CUDA_CHECK(cudaMemcpy(&stage.values[std::size_t(s) * act.rows * act.cols], act.at(s),
                          std::size_t(act.rows) * act.cols * sizeof(float), cudaMemcpyDeviceToHost));
  stages->push_back(std::move(stage));
}

void run_conv_chunk(const Encoder& net, const Wave& wave, Crop crop, int s0, int s1, bool single_chunk,
                    std::vector<float>& samples, std::vector<Stage>* stages) {
  if (s0 > 0) CUDA_CHECK(cudaStreamSynchronize(net.stream));  // perf-lint-ok: per-chunk H2D staging reuse
  const int lo = single_chunk ? 0 : std::max(0, s0 - k_chunk_halo_steps);
  const int hi = single_chunk ? crop.steps : std::min(crop.steps, s1 + k_chunk_halo_steps);
  const int c_steps = hi - lo, c_len = c_steps * step_samples;
  const int sample_base = crop.first_sample + lo * step_samples;
  std::fill(samples.begin(), samples.begin() + std::size_t(streams) * c_len, 0.f);
  for (int s = 0; s < streams; ++s) {
    for (int i = 0; i < c_len && sample_base + i < wave.count; ++i)
      samples[std::size_t(s) * c_len + i] = wave.samples[std::size_t(s) * wave.count + sample_base + i];
  }
  CUDA_CHECK(cudaMemcpyAsync(net.b.wave, samples.data(), std::size_t(streams) * c_len * sizeof(float),
                             cudaMemcpyHostToDevice, net.stream));

  float *p_x = net.b.buf_a, *p_h = net.b.buf_b, *p_g = net.b.buf_c;
  Act x{p_x, c_len, 64, 0};
  stem_kernel<<<blocks_for(std::size_t(streams) * c_len * net.model.stem.out, k_block), k_block, 0, net.stream>>>(
      net.b.wave, c_len, net.at(net.model.stem.weight), net.at(net.model.stem.bias), x);
  CUDA_CHECK(cudaGetLastError());
  if (single_chunk) tap(stages, "stem", x, net.stream);

  for (int i = 0; i < 5; ++i) {
    const Block& blk = net.model.blocks[i];
    const int cur_rows = c_len / k_stage_divisor[i], cur_cols = 64 << i;
    Act h{p_h, cur_rows, cur_cols, k_halo};
    Act g{p_g, cur_rows, cur_cols, 0};
    zero_halos(h, net.stream);
    for (const Unit& unit : blk.units) {
      net.snake(x, h, unit.alpha_a);
      net.convolve(unit.wide, h, 1, unit.dilation, 3 * unit.dilation, g, false);
      net.snake(g, h, unit.alpha_b);
      net.convolve(unit.narrow, h, 1, 1, 0, x, true);
    }
    net.snake(x, h, blk.alpha);
    const int next_rows = c_len / k_stage_divisor[i + 1], next_cols = 64 << (i + 1);
    Act x_next{p_g, next_rows, next_cols, 0};
    net.convolve(blk.down, h, blk.stride, 1, (blk.stride + 1) / 2, x_next, false);
    std::swap(p_x, p_g);
    x = x_next;
    if (single_chunk) tap(stages, ("b" + std::to_string(i + 1)).c_str(), x, net.stream);
  }

  Act h5{p_h, c_steps, k_width, k_halo};
  zero_halos(h5, net.stream);
  net.snake(x, h5, net.model.alpha);
  if (single_chunk) {
    net.convolve(net.model.last, h5, 1, 1, 1, net.b.enc, false);
  } else {
    Act chunk_enc{p_g, c_steps, k_width, 0};
    net.convolve(net.model.last, h5, 1, 1, 1, chunk_enc, false);
    const std::size_t copy_bytes = std::size_t(s1 - s0) * k_width * sizeof(float);
    for (int s = 0; s < streams; ++s) {
      CUDA_CHECK(cudaMemcpyAsync(net.b.enc.at(s, s0), chunk_enc.at(s, s0 - lo), copy_bytes, cudaMemcpyDeviceToDevice,
                                 net.stream));
    }
  }
}

void run_transformer_head(const Encoder& net, int steps, std::vector<Stage>* stages) {
  const int rows = streams * steps;
  net.norm(net.model.norm1, net.b.enc.data, net.b.n1, rows, k_width);
  net.norm(net.model.norm3, net.b.enc.data, net.b.n3, rows, k_width);
  net.linear(net.model.qkv, net.b.n1, net.b.qkv, rows, false);

  const std::size_t attn_smem_bytes = std::size_t(steps) * sizeof(float);
  int dev = 0, max_optin_bytes = 0, max_default_bytes = 0;
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_default_bytes, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  CUDA_CHECK(cudaFuncGetAttributes(&attr, attention_kernel));
  const std::size_t max_block_bytes = std::size_t(std::max(0, std::max(max_optin_bytes, max_default_bytes)));
  const std::size_t max_dyn_bytes = max_block_bytes > attr.sharedSizeBytes ? max_block_bytes - attr.sharedSizeBytes : 0;
  if (attn_smem_bytes > max_dyn_bytes)
    throw std::runtime_error("audio_vae::encode: steps=" + std::to_string(steps) +
                             " exceeds attention_kernel SMEM limit (" + std::to_string(max_dyn_bytes / sizeof(float)) + ")");
  if (attn_smem_bytes + attr.sharedSizeBytes > std::size_t(std::max(0, max_default_bytes)))
    CUDA_CHECK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(attn_smem_bytes)));
  attention_kernel<<<dim3(steps, streams), k_block, attn_smem_bytes, net.stream>>>(net.b.qkv, net.b.pooled, steps);
  CUDA_CHECK(cudaGetLastError());

  net.linear(net.model.proj, net.b.n3, net.b.mixed, rows, false);
  net.linear(net.model.attn_proj, net.b.pooled, net.b.mixed, rows, true);
  net.norm(net.model.norm2, net.b.mixed, net.b.norm_a, rows, channels);
  net.norm(net.model.norm_mlp, net.b.norm_a, net.b.norm_b, rows, channels);
  net.linear(net.model.gate_up, net.b.norm_b, net.b.gate, rows, false);
  gate_kernel<<<blocks_for(std::size_t(rows) * 2 * channels, k_block), k_block, 0, net.stream>>>(
      net.b.gate, net.b.act, std::size_t(rows) * 2 * channels);
  CUDA_CHECK(cudaGetLastError());
  net.linear(net.model.down, net.b.act, net.b.mixed, rows, true);
  tap(stages, "attn", Act{net.b.mixed, steps, channels, 0}, net.stream);

  net.linear(net.model.mean_proj, net.b.mixed, net.b.z, rows, false);
  latent_kernel<<<blocks_for(std::size_t(channels) * rows, k_block), k_block, 0, net.stream>>>(
      net.b.z, net.at(net.model.latents_mean), net.at(net.model.latents_std), net.b.latent, steps);
  CUDA_CHECK(cudaGetLastError());
}

std::vector<float> encode_device(const Layout& model, const float* device, const Wave& wave, Crop crop, void* scratch,
                                 cudaStream_t stream, std::vector<Stage>* stages) {
  const int steps = crop.steps, rows = streams * steps;
  if (steps < 1 || crop.first_sample < 0 || !scratch)
    throw std::invalid_argument("audio_vae::encode: crop and scratch must be valid");
  Bump bump = Bump::over(scratch, scratch_bytes(steps));
  const Buffers b = carve(bump, steps);
  const Encoder net{model, device, b, stream};

  const bool single_chunk = (steps <= k_max_conv_steps);
  const int step_stride = single_chunk ? steps : k_chunk_core_steps;
  const int conv_cap_len = std::min(steps, k_max_conv_steps) * step_samples;
  std::vector<float> samples(std::size_t(streams) * conv_cap_len);

  for (int s0 = 0; s0 < steps; s0 += step_stride)
    run_conv_chunk(net, wave, crop, s0, std::min(s0 + step_stride, steps), single_chunk, samples, stages);
  tap(stages, "enc", b.enc, stream);
  run_transformer_head(net, steps, stages);

  std::vector<float> latent(std::size_t(channels) * rows);
  CUDA_CHECK(cudaMemcpyAsync(latent.data(), b.latent, latent.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: final audio latent D2H readback
  return latent;
}

void* upload_host_weights(const HostModel& model, void* scratch, cudaStream_t stream) {
  if (!scratch) throw std::invalid_argument("audio_vae::encode: scratch must not be null");
  const std::size_t weights_stride_bytes = round_up(model.weight_bytes, k_weights_align_bytes);
  CUDA_CHECK(cudaMemcpyAsync(scratch, model.pinned->data(), model.weight_bytes, cudaMemcpyHostToDevice, stream));
  return static_cast<std::byte*>(scratch) + weights_stride_bytes;
}

}

std::size_t scratch_bytes(int steps) {
  if (steps < 1) throw std::invalid_argument("audio_vae::scratch_bytes: steps must be positive");
  Bump bump = Bump::measure();
  return carve(bump, steps).bytes;
}

std::size_t scratch_bytes(const HostModel& model, int steps) {
  return round_up(model.weight_bytes, k_weights_align_bytes) + scratch_bytes(steps);
}

std::vector<float> encode(const Model& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages) {
  return encode_device(model, model.device_data(), wave, crop, scratch, stream, stages);
}

std::vector<float> encode(const HostModel& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages) {
  void* act_scratch = upload_host_weights(model, scratch, stream);
  return encode_device(model, static_cast<const float*>(scratch), wave, crop, act_scratch, stream, stages);
}

std::vector<std::vector<float>> encode(const HostModel& model, const Wave& wave, const std::vector<Crop>& crops,
                                       void* scratch, cudaStream_t stream) {
  if (crops.empty()) throw std::invalid_argument("audio_vae::encode: crops must not be empty");
  void* act_scratch = upload_host_weights(model, scratch, stream);
  std::vector<std::vector<float>> out;
  out.reserve(crops.size());
  for (const Crop& crop : crops)
    out.push_back(encode_device(model, static_cast<const float*>(scratch), wave, crop, act_scratch, stream, nullptr));
  return out;
}

}

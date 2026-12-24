#include "models/moss/kernels/vae_ops.h"

#include <cuda_runtime.h>

namespace tela::models::moss::vae_ops {
namespace {

constexpr int k_threads = 256;


__host__ __device__ constexpr long lmin(long a, long b) noexcept { return a < b ? a : b; }
__host__ __device__ constexpr long lmax(long a, long b) noexcept { return a > b ? a : b; }

// -----------------------------------------------------------------------------------------------
// Latent frontend (:431-436). One thread per OUTPUT element of the shuffled plane. The gather index
// mirrors torch reshape(b,c//4,2,2,h,w).permute(0,1,4,2,5,3).reshape(b,c//4,2h,2w) exactly: output
// channel c2 takes packed channels c2*4 + {(y&1)*2 + (x&1)} from input rows y>>1, cols x>>1.
// Denorm mirrored op-for-op in fp32 (:434): z*scale first rounding, +mean second rounding.
// -----------------------------------------------------------------------------------------------
__global__ void k_denorm_shuffle(float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ mean,
                                 const float* __restrict__ var, float eps, int cp, int h, int w, long total) {
  const int w2 = 2 * w;
  const int h2 = 2 * h;
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    const int x = static_cast<int>(idx % w2);
    const int y = static_cast<int>((idx / w2) % h2);
    const int c2 = static_cast<int>(idx / (static_cast<long>(h2) * w2));
    const int c = c2 * 4 + (y & 1) * 2 + (x & 1);
    const float scale = sqrtf(var[c] + eps);
    const float v = z[(static_cast<long>(c) * h + (y >> 1)) * w + (x >> 1)];
    out[idx] = v * scale + mean[c];
  }
}

// clamp -> denormalize -> PIL byte path: two clamps bracket the *0.5+0.5 leg exactly as the
// reference does (:437 clamp(-1,1), then VaeImageProcessor.denormalize (v*0.5+0.5).clamp(0,1)),
// then numpy_to_pil's `(images*255).round().astype("uint8")`. numpy .round() is half-to-even, so
// rintf under the default FE_TONEAREST mode is the faithful mirror (NOTE: differs from the
// round-half-away lround convention elsewhere in the tree -- this matches the released pipeline;
// disclosed under J4 rather than unified away).
__global__ void k_clamp_scale_u8(std::uint8_t* __restrict__ rgb, const float* __restrict__ src, long count) {
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    float v = fminf(fmaxf(src[idx], -1.0f), 1.0f);
    v = fminf(fmaxf(v * 0.5f + 0.5f, 0.0f), 1.0f);
    rgb[idx] = static_cast<std::uint8_t>(rintf(v * 255.0f));
  }
}

// ---- GroupNorm three-stage ---------------------------------------------------------------

__global__ void k_gn_partial(float* __restrict__ sq, float* __restrict__ sm, const float* __restrict__ x, int hw,
                             int c_per_g, int n_chunks) {
  extern __shared__ float sh[];  // two windows: [0..T) sums, [T..2T) sum-of-squares
  const int g = blockIdx.y;
  const int ch = blockIdx.x;
  const long begin = static_cast<long>(ch) * k_group_norm_chunk;
  const long end = lmin(static_cast<long>(hw), begin + static_cast<long>(k_group_norm_chunk));
  const long base_c = static_cast<long>(g) * c_per_g * hw;
  float acc_s = 0.0f, acc_q = 0.0f;
  const long span = static_cast<long>(c_per_g) * hw;
  for (long e = threadIdx.x; e < span; e += blockDim.x) {
    const long p_off = e % hw;  // pixel offset within the slice
    if (p_off >= begin && p_off < end) {
      const float v = x[base_c + e];
      acc_s += v;
      acc_q += v * v;
    }
  }
  // warp reduce then serial combine (same discipline as models/moss/kernels/ops.cu block_sum:
  // lane-0-only shfl partials must NOT be shuffled onward to non-leader threads)
  for (int off = 16; off > 0; off >>= 1) {
    acc_s += __shfl_down_sync(0xffffffffu, acc_s, off);
    acc_q += __shfl_down_sync(0xffffffffu, acc_q, off);
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) {
    sh[wid] = acc_s;
    sh[blockDim.x + wid] = acc_q;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (int)(blockDim.x + 31) >> 5;
    float ts = 0.0f, tq = 0.0f;
    for (int i = 0; i < nw; ++i) {
      ts += sh[i];
      tq += sh[blockDim.x + i];
    }
    const long slot = static_cast<long>(g) * n_chunks + ch;
    sq[slot] = tq;
    sm[slot] = ts;
  }
}

__global__ void k_gn_combine(float* __restrict__ stats, const float* __restrict__ sq, const float* __restrict__ sm,
                             int hw, int c_per_g, int n_chunks, float eps) {
  const int g = blockIdx.x;
  float ts = 0.0f, tq = 0.0f;
  for (int ch = 0; ch < n_chunks; ++ch) {
    const long slot = static_cast<long>(g) * n_chunks + ch;
    ts += sm[slot];
    tq += sq[slot];
  }
  const float n = static_cast<float>(c_per_g) * static_cast<float>(hw);
  const float mean = ts / n;
  // single-pass E[x^2]-E[x]^2; accumulation-order divergence vs torch's Welford path disclosed J4
  float var = tq / n - mean * mean;
  var = var < 0.0f ? 0.0f : var;
  stats[g * 2 + 0] = mean;
  stats[g * 2 + 1] = rsqrtf(var + eps);
}

__global__ void k_gn_apply(float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ stats,
                           const float* __restrict__ weight, const float* __restrict__ bias, int hw, int c_per_g,
                           bool silu) {
  const int channels = gridDim.y;
  const long total = static_cast<long>(channels) * hw;
  for (long idx = static_cast<long>(blockIdx.y) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long>(channels) * blockDim.x) {
    const int c = static_cast<int>(idx / hw);
    const int g = c / c_per_g;
    const float mean = stats[g * 2 + 0];
    const float rstd = stats[g * 2 + 1];
    // torch GroupNorm affine chain, one fp32 rounding per op: ((x-mean)*rstd)*w + b
    float y = (x[idx] - mean) * rstd;
    if (weight != nullptr) y *= weight[c];
    if (bias != nullptr) y += bias[c];
    if (silu) y = y / (1.0f + expf(-y));
    out[idx] = y;
  }
}

// ---- im2col band gather ----------------------------------------------------------------------
// One thread per column element of the band matrix [band_px][9*cin]; column order [i][ky][kx]
// (channel-major flatten matching the loader-side weight pack w[o][i*9+ky*3+kx]). Row decode uses
// OUT-width `w_cols` (= w_in plain, 2*w_in nearest-fused). Coordinate map: pre-interpolate source
// (sy,sx)=(y_out+ky-1, px+kx-1). Plain mode reads x[i][sy][sx] inside [0,h_in)x[0,w_in); nearest
// mode bounds-tests on the INTERMEDIATE extent (sy in [0,2*h_in), sx in [0,2*w_in)) and reads
// x[sy>>1][sx>>1] -- reproducing F.interpolate(nearest, scale=2)-then-conv with its zero pad ring.
__global__ void k_im2col_band(float* __restrict__ col, const float* __restrict__ x, int h_in, int w_in, int cin,
                              int y0, int w_cols, bool nearest, long cols, long total) {
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    const long row = idx / cols;
    const int k = static_cast<int>(idx % cols);
    const int i = k / 9;
    const int r = k % 9;
    const int ky = r / 3;
    const int kx = r % 3;
    const long px = row % w_cols;
    const long y_out = y0 + row / w_cols;
    const long sy = y_out + ky - 1;
    const long sx = px + kx - 1;
    float v = 0.0f;
    if (!nearest) {
      if (sy >= 0 && sy < h_in && sx >= 0 && sx < w_in) v = x[(static_cast<long>(i) * h_in + sy) * w_in + sx];
    } else {
      if (sy >= 0 && sy < 2 * h_in && sx >= 0 && sx < 2 * w_in) v = x[(static_cast<long>(i) * h_in + (sy >> 1)) * w_in + (sx >> 1)];
    }
    col[idx] = v;
  }
}

// ---- Row softmax with SDPA prescale ------------------------------------------------------------
// Three passes over each row (scale+max, exp+sum, divide) -- rows are short enough that re-reads
// stay in L2. Mirrors F.scaled_dot_product_attention math backend closely at fp32; residual
// divergence in reduction order disclosed under J4.
__global__ void k_row_softmax_scaled(float* __restrict__ s, int cols, float scale) {
  extern __shared__ float sh[];
  const int row = blockIdx.x;
  float* r = s + static_cast<long>(row) * cols;
  float m = -INFINITY;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) m = lmax(m, r[j] * scale);
  for (int off = 16; off > 0; off >>= 1) m = lmax(m, __shfl_down_sync(0xffffffffu, m, off));
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) sh[wid] = m;
  __syncthreads();
  const int nw = (int)(blockDim.x + 31) >> 5;
  if (threadIdx.x == 0) {
    float mm = -INFINITY;
    for (int i = 0; i < nw; ++i) mm = lmax(mm, sh[i]);
    sh[0] = mm;
  }
  __syncthreads();
  m = sh[0];
  __syncthreads();
  float sum = 0.0f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float p = expf(r[j] * scale - m);
    r[j] = p;
    sum += p;
  }
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) sh[wid] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float ts = 0.0f;
    for (int i = 0; i < nw; ++i) ts += sh[i];
    sh[0] = ts;
  }
  __syncthreads();
  const float inv = 1.0f / sh[0];
  for (int j = threadIdx.x; j < cols; j += blockDim.x) r[j] *= inv;
}

// ---- Blocked transposes -------------------------------------------------------------------------
constexpr int k_tx_tile = 32;

// NCHW [channels, pixels] -> row-major [pixels, channels]. Reads coalesce along pixels, writes
// along channels through the shared tile.
__global__ void k_transpose_pxc(const float* __restrict__ x_nchw, float* __restrict__ out_pxc, int pixels,
                                int channels) {
  __shared__ float tile[k_tx_tile][k_tx_tile + 1];
  const int c0 = blockIdx.y * k_tx_tile;
  const int p0 = blockIdx.x * k_tx_tile;
  const int pc = lmin(k_tx_tile, pixels - p0);
  const int cc = lmin(k_tx_tile, channels - c0);
  for (int t = threadIdx.x; t < pc * cc; t += blockDim.x) {
    const int dp = t / cc;  // local pixel... layout: t enumerates (pixel, channel-in-tile)
    const int dc = t % cc;
    tile[dc][dp] = x_nchw[(static_cast<long>(c0 + dc) * pixels) + (p0 + dp)];
  }
  __syncthreads();
  for (int t = threadIdx.x; t < pc * cc; t += blockDim.x) {
    const int dp = t / cc;
    const int dc = t % cc;
    out_pxc[(static_cast<long>(p0 + dp)) * channels + (c0 + dc)] = tile[dc][dp];
  }
}

__global__ void k_transpose_nchw(const float* __restrict__ x_pxc, float* __restrict__ out_nchw, int pixels,
                                 int channels) {
  __shared__ float tile[k_tx_tile][k_tx_tile + 1];
  const int c0 = blockIdx.y * k_tx_tile;
  const int p0 = blockIdx.x * k_tx_tile;
  const int pc = lmin(k_tx_tile, pixels - p0);
  const int cc = lmin(k_tx_tile, channels - c0);
  for (int t = threadIdx.x; t < pc * cc; t += blockDim.x) {
    const int dp = t / cc;
    const int dc = t % cc;
    tile[dc][dp] = x_pxc[(static_cast<long>(p0 + dp)) * channels + (c0 + dc)];
  }
  __syncthreads();
  for (int t = threadIdx.x; t < pc * cc; t += blockDim.x) {
    const int dp = t / cc;
    const int dc = t % cc;
    out_nchw[(static_cast<long>(c0 + dc) * pixels) + (p0 + dp)] = tile[dc][dp];
  }
}

// ---- conv1x1 (channel mixing on an NCHW plane) ---------------------------------------------------
// Thread per output pixel computes all cout outputs (cout is small at every 1x1 site here).
__global__ void k_conv1x1(float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ w,
                          const float* __restrict__ b, long pixels, int cin, int cout) {
  for (long p = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; p < pixels;
       p += static_cast<long>(gridDim.x) * blockDim.x) {
    for (int o = 0; o < cout; ++o) {
      float acc = b[o];
      const float* wr = w + static_cast<long>(o) * cin;
      for (int i = 0; i < cin; ++i) acc += wr[i] * x[static_cast<long>(i) * pixels + p];
      out[static_cast<long>(o) * pixels + p] = acc;
    }
  }
}

// Scatter a contiguous GEMM strip [band_px][cout] back into the banded rows of an NCHW plane.
// Thread-per-(pixel,channel) with pixels outermost so destination writes stay coalesced within
// each output-channel plane; the strip reads ride L2 (tiny hot footprint per warp step).
__global__ void k_scatter_strip(float* __restrict__ plane, const float* __restrict__ strip, int w_out,
                                int plane_stride, int dst_row0, int band_px, int cout) {
  const long total = static_cast<long>(band_px) * cout;
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    const int o = static_cast<int>(idx % cout);
    const long p = idx / cout;               // pixel-in-band
    const long y = p / w_out;
    const long x = p % w_out;
    plane[static_cast<long>(o) * plane_stride + (dst_row0 + y) * w_out + x] = strip[idx];
  }
}

__global__ void k_bias_add_rowwise(float* __restrict__ y, const float* __restrict__ bias, long rows, int cols) {
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < rows * static_cast<long>(cols);
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    y[idx] += bias[idx % cols];
  }
}

// Per-channel bias add on an NCHW plane: io[o*plane_elems + p] += bias[o].
__global__ void k_bias_add_plane(float* __restrict__ io, const float* __restrict__ bias, long plane_elems,
                                 int cout) {
  const long total = static_cast<long>(cout) * plane_elems;
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    io[idx] += bias[idx / plane_elems];
  }
}

__global__ void k_add_f32(float* __restrict__ io, const float* __restrict__ delta, long count) {
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count;
       idx += static_cast<long>(gridDim.x) * blockDim.x) {
    io[idx] += delta[idx];
  }
}

long grid_for(long total, int cap = 65535) noexcept {
  const long want = (total + k_threads - 1) / k_threads;
  return lmax(1L, lmin(want, static_cast<long>(cap)));
}

}  // namespace

// ---- host wrappers --------------------------------------------------------------------------------

std::size_t group_norm_stats_workspace_bytes(int hw, int groups) noexcept {
  const long n_chunks = (static_cast<long>(lmax(hw, 1)) + k_group_norm_chunk - 1) / k_group_norm_chunk;
  return static_cast<std::size_t>(2L * groups * n_chunks) * sizeof(float);
}

void denorm_shuffle_f32(float* out, const float* z_packed, const float* bn_mean, const float* bn_var, float bn_eps,
                        int c_packed, int h, int w, cudaStream_t stream) {
  const long total = static_cast<long>(c_packed / 4) * (2L * h) * (2L * w);
  k_denorm_shuffle<<<grid_for(total), k_threads, 0, stream>>>(out, z_packed, bn_mean, bn_var, bn_eps, c_packed, h, w,
                                                              total);
}

void clamp_scale_u8(std::uint8_t* rgb, const float* nhwc_f32, std::size_t count, cudaStream_t stream) {
  k_clamp_scale_u8<<<grid_for(static_cast<long>(count)), k_threads, 0, stream>>>(rgb, nhwc_f32,
                                                                                 static_cast<long>(count));
}

void group_norm_partial_f32(float* partial_sumsq, float* partial_sum, void* workspace, const float* x, int hw,
                            int c_per_g, int groups, int chunk, cudaStream_t stream) {
  (void)workspace;
  (void)chunk;
  const long n_chunks = (static_cast<long>(lmax(hw, 1)) + k_group_norm_chunk - 1) / k_group_norm_chunk;
  dim3 grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(groups));
  k_gn_partial<<<grid, k_threads, 2 * k_threads * sizeof(float), stream>>>(partial_sumsq, partial_sum, x, hw, c_per_g,
                                                                           static_cast<int>(n_chunks));
}

void group_norm_combine_f32(float* stats_mean_rstd, const float* partial_sumsq, const float* partial_sum, int hw,
                            int c_per_g, int groups, float eps, cudaStream_t stream) {
  const long n_chunks = (static_cast<long>(lmax(hw, 1)) + k_group_norm_chunk - 1) / k_group_norm_chunk;
  k_gn_combine<<<groups, k_threads, 0, stream>>>(stats_mean_rstd, partial_sumsq, partial_sum, hw, c_per_g,
                                                 static_cast<int>(n_chunks), eps);
}

void group_norm_apply_f32(float* out, const float* x, const float* stats_mean_rstd, const float* weight,
                          const float* bias, int hw, int c_per_g, int groups, bool silu, cudaStream_t stream) {
  // grid.y carries the channel count (kernel reads it back via gridDim.y); each block strides its
  // channel's pixel row, so consecutive threads stay contiguous within a channel plane.
  k_gn_apply<<<dim3(1, static_cast<unsigned>(groups * c_per_g)), k_threads, 0, stream>>>(out, x, stats_mean_rstd,
                                                                                         weight, bias, hw, c_per_g,
                                                                                         silu);
}

void transpose_nchw_to_pxc_f32(float* out_pxc, const float* x_nchw, int pixels, int channels, cudaStream_t stream) {
  const dim3 grid((pixels + k_tx_tile - 1) / k_tx_tile, (channels + k_tx_tile - 1) / k_tx_tile);
  k_transpose_pxc<<<grid, k_threads, 0, stream>>>(x_nchw, out_pxc, pixels, channels);
}

void transpose_pxc_to_nchw_f32(float* out_nchw, const float* x_pxc, int pixels, int channels, cudaStream_t stream) {
  dim3 grid((pixels + k_tx_tile - 1) / k_tx_tile, (channels + k_tx_tile - 1) / k_tx_tile);
  k_transpose_nchw<<<grid, k_threads, 0, stream>>>(x_pxc, out_nchw, pixels, channels);
}

void conv1x1_f32(float* out, const float* x, const Conv1x1W& w, int pixels, int cin, int cout, cudaStream_t stream) {
  k_conv1x1<<<grid_for(static_cast<long>(pixels)), k_threads, 0, stream>>>(out, x, w.w, w.b, pixels, cin, cout);
}

void row_softmax_scaled_f32(float* s, int rows, int cols, float scale, cudaStream_t stream) {
  k_row_softmax_scaled<<<rows, k_threads, 32 * sizeof(float), stream>>>(s, cols, scale);
}

void add_f32_inplace(float* io, const float* delta, std::size_t count, cudaStream_t stream) {
  k_add_f32<<<grid_for(static_cast<long>(count)), k_threads, 0, stream>>>(io, delta, static_cast<long>(count));
}

void scatter_strip_f32(float* plane_nchw, const float* strip, int w_out, int plane_stride, int dst_row0, int band_px,
                       int cout, cudaStream_t stream) {
  const long total = static_cast<long>(band_px) * cout;
  k_scatter_strip<<<grid_for(total), k_threads, 0, stream>>>(plane_nchw, strip, w_out, plane_stride, dst_row0, band_px,
                                                             cout);
}

void bias_add_rowwise_f32(float* y, const float* bias, long rows, int cols, cudaStream_t stream) {
  k_bias_add_rowwise<<<grid_for(rows * static_cast<long>(cols)), k_threads, 0, stream>>>(y, bias, rows, cols);
}

void bias_add_plane_nchw(float* io, const float* bias, long plane_elems, int cout, cudaStream_t stream) {
  k_bias_add_plane<<<grid_for(static_cast<long>(cout) * plane_elems), k_threads, 0, stream>>>(io, bias, plane_elems,
                                                                                              cout);
}

void im2col_band_f32(float* col, const float* x, int h_in, int w_in, int cin, int y0, int y1, bool nearest_up_2x_out,
                     cudaStream_t stream) {
  const int w_cols = nearest_up_2x_out ? 2 * w_in : w_in;
  const long band_rows = static_cast<long>(y1 - y0);
  const long cols = static_cast<long>(9) * cin;
  const long total = band_rows * w_cols * cols;
  k_im2col_band<<<grid_for(total), k_threads, 0, stream>>>(col, x, h_in, w_in, cin, y0, w_cols, nearest_up_2x_out,
                                                           cols, total);
}

}  // namespace tela::models::moss::vae_ops
#include "models/h3/kernels/edit_ops.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tela::model::edit::kernels {
namespace {

constexpr int k_threads = 256;
constexpr int k_knn_max_fdim = 64;
constexpr int k_knn_tile = 32;
constexpr int k_knn_warps = 8;

__global__ void __launch_bounds__(k_threads)
blend_step_kernel(const float* __restrict__ x_euler, const float* __restrict__ clean_src,
                  const float* __restrict__ noise_src, const float* __restrict__ editable_mask,
                  const float* __restrict__ margin_band, float margin_weight, const float* __restrict__ plate_clean,
                  const float* __restrict__ plate_noise, const std::uint8_t* __restrict__ plate_mask, float sigma_next,
                  std::size_t video_floats, std::size_t thw, float* __restrict__ x_out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= video_floats) return;
  const std::size_t sp = i % thw;
  const float ed = editable_mask ? editable_mask[i] : 1.f;
  const float mb = (margin_band && margin_weight > 0.f) ? (margin_weight * margin_band[sp]) : 0.f;
  const float m = fminf(1.f, fmaxf(0.f, ed + mb));
  const bool use_plate = (plate_mask != nullptr && plate_mask[sp] != 0u);
  const float c_ref = use_plate ? plate_clean[i] : clean_src[i];
  const float n_ref = use_plate ? plate_noise[i] : noise_src[i];
  const float src_next = (1.f - sigma_next) * c_ref + sigma_next * n_ref;
  x_out[i] = m * x_euler[i] + (1.f - m) * src_next;
}

__global__ void __launch_bounds__(k_threads)
box_blur_h_kernel(const float* __restrict__ src, float* __restrict__ dst, int ct, int h, int w, int r) {
  const std::size_t total = std::size_t(ct) * std::size_t(h) * std::size_t(w);
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int x = int(i % std::size_t(w));
  const std::size_t row_base = i - std::size_t(x);
  const float inv = 1.f / float(2 * r + 1);
  float acc = 0.f;
  for (int dx = -r; dx <= r; ++dx) {
    const int sx = min(w - 1, max(0, x + dx));
    acc += src[row_base + std::size_t(sx)];
  }
  dst[i] = acc * inv;
}

__global__ void __launch_bounds__(k_threads)
box_blur_v_kernel(const float* __restrict__ src, float* __restrict__ dst, int ct, int h, int w, int r) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t total = std::size_t(ct) * hw;
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::size_t plane = i / hw;
  const std::size_t rem = i - plane * hw;
  const int y = int(rem / std::size_t(w));
  const int x = int(rem - std::size_t(y) * std::size_t(w));
  const std::size_t base = plane * hw + std::size_t(x);
  const float inv = 1.f / float(2 * r + 1);
  float acc = 0.f;
  for (int dy = -r; dy <= r; ++dy) {
    const int sy = min(h - 1, max(0, y + dy));
    acc += src[base + std::size_t(sy) * std::size_t(w)];
  }
  dst[i] = acc * inv;
}

__global__ void __launch_bounds__(k_threads)
coarse_lock_kernel(float* __restrict__ x0_io, const float* __restrict__ low_ref, const float* __restrict__ low_cur,
                   const float* __restrict__ editable_mask, std::size_t elems, std::size_t thw, bool per_elem_mask) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  const float m = editable_mask ? (per_elem_mask ? editable_mask[i] : editable_mask[i % thw]) : 1.f;
  x0_io[i] += m * (low_ref[i] - low_cur[i]);
}

__device__ __forceinline__ void philox4x32_10(std::uint32_t (&ctr)[4], std::uint32_t k0, std::uint32_t k1) {
  constexpr std::uint32_t k_m0 = 0xD2511F53u;
  constexpr std::uint32_t k_m1 = 0xCD9E8D57u;
  constexpr std::uint32_t k_w0 = 0x9E3779B9u;
  constexpr std::uint32_t k_w1 = 0xBB67AE85u;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const std::uint32_t hi0 = __umulhi(k_m0, ctr[0]);
    const std::uint32_t lo0 = k_m0 * ctr[0];
    const std::uint32_t hi1 = __umulhi(k_m1, ctr[2]);
    const std::uint32_t lo1 = k_m1 * ctr[2];
    const std::uint32_t c0 = hi1 ^ ctr[1] ^ k0;
    const std::uint32_t c1 = lo1;
    const std::uint32_t c2 = hi0 ^ ctr[3] ^ k1;
    const std::uint32_t c3 = lo0;
    ctr[0] = c0;
    ctr[1] = c1;
    ctr[2] = c2;
    ctr[3] = c3;
    k0 += k_w0;
    k1 += k_w1;
  }
}

__global__ void __launch_bounds__(k_threads)
philox_normal_kernel(float* __restrict__ dst, std::size_t count, std::uint64_t seed, std::uint64_t stream_id) {
  const std::size_t quad = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t base = quad * 4u;
  if (base >= count) return;
  std::uint32_t ctr[4] = {
      static_cast<std::uint32_t>(quad & 0xFFFFFFFFu),
      static_cast<std::uint32_t>(quad >> 32),
      static_cast<std::uint32_t>(stream_id & 0xFFFFFFFFu),
      static_cast<std::uint32_t>(stream_id >> 32),
  };
  philox4x32_10(ctr, static_cast<std::uint32_t>(seed & 0xFFFFFFFFu), static_cast<std::uint32_t>(seed >> 32));
  constexpr float k_scale = 2.3283064365386963e-10f;
  constexpr float k_two_pi = 6.2831853071795864769f;
  const float u0 = fmaxf((float(ctr[0]) + 0.5f) * k_scale, 1e-7f);
  const float u1 = (float(ctr[1]) + 0.5f) * k_scale;
  const float u2 = fmaxf((float(ctr[2]) + 0.5f) * k_scale, 1e-7f);
  const float u3 = (float(ctr[3]) + 0.5f) * k_scale;
  const float r0 = sqrtf(-2.f * logf(u0));
  const float r1 = sqrtf(-2.f * logf(u2));
  float s0, c0, s1, c1;
  __sincosf(k_two_pi * u1, &s0, &c0);
  __sincosf(k_two_pi * u3, &s1, &c1);
  if (base + 0u < count) dst[base + 0u] = r0 * c0;
  if (base + 1u < count) dst[base + 1u] = r0 * s0;
  if (base + 2u < count) dst[base + 2u] = r1 * c1;
  if (base + 3u < count) dst[base + 3u] = r1 * s1;
}

__global__ void __launch_bounds__(k_threads)
flowedit_prepare_zs_kernel(const float* __restrict__ z_clean, const float* __restrict__ eps,
                           const float* __restrict__ d_buf, float sigma, std::size_t video_floats,
                           std::size_t total_floats, float* __restrict__ z_s_out, float* __restrict__ x_tgt_out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_floats) return;
  if (i < video_floats) {
    const float zs = (1.f - sigma) * z_clean[i] + sigma * eps[i];
    z_s_out[i] = zs;
    x_tgt_out[i] = zs + d_buf[i];
  } else {
    const float zv = z_clean[i];
    z_s_out[i] = zv;
    x_tgt_out[i] = zv;
  }
}

__global__ void __launch_bounds__(k_threads)
flowedit_update_d_kernel(const float* __restrict__ x0_tgt, const float* __restrict__ x0_src,
                         const float* __restrict__ mask_w, float one_m_r, std::size_t video_floats,
                         float* __restrict__ d_io) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= video_floats) return;
  const float w = mask_w ? mask_w[i] : 1.f;
  const float d = d_io[i];
  d_io[i] = d + w * one_m_r * ((x0_tgt[i] - x0_src[i]) - d);
}

__global__ void __launch_bounds__(k_threads)
flowedit_compose_x0_kernel(const float* __restrict__ z_clean, const float* __restrict__ d_buf,
                           std::size_t video_floats, float* __restrict__ out) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= video_floats) return;
  out[i] = z_clean[i] + d_buf[i];
}

__global__ void __launch_bounds__(k_threads)
flowedit_hybrid_blend_kernel(const float* __restrict__ x_redraw_next, const float* __restrict__ z_clean,
                             const float* __restrict__ d_buf, const float* __restrict__ mask_w, float r_ratio,
                             float alpha, std::size_t video_floats, float* __restrict__ x_redraw_io) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= video_floats) return;
  const float nxt = x_redraw_next[i];
  const float w = mask_w ? mask_w[i] : 1.f;
  const float fe_branch = (w > 0.f) ? (r_ratio * x_redraw_io[i] + (1.f - r_ratio) * (z_clean[i] + d_buf[i])) : nxt;
  x_redraw_io[i] = alpha * nxt + (1.f - alpha) * fe_branch;
}

__global__ void __launch_bounds__(k_threads)
knn_init_frame_kernel(const float* __restrict__ z, const std::uint8_t* __restrict__ hole_frame,
                      std::uint8_t* __restrict__ todo, std::uint8_t* __restrict__ known, int c, int t, int ti,
                      int hw, float* __restrict__ y_scale_out, float row_weight, int h) {
  __shared__ double s_sum[k_threads];
  __shared__ double s_sum2[k_threads];
  __shared__ unsigned long long s_cnt[k_threads];
  double lsum = 0.0, lsum2 = 0.0;
  unsigned long long lcnt = 0;
  for (int p = threadIdx.x; p < hw; p += blockDim.x) {
    const std::uint8_t td = hole_frame[p] != 0u ? 1u : 0u;
    const std::uint8_t kn = td == 0u ? 1u : 0u;
    todo[p] = td;
    known[p] = kn;
    if (kn != 0u) {
      for (int ch = 0; ch < c; ++ch) {
        const double v = double(z[(std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * std::size_t(hw) + std::size_t(p)]);
        lsum += v;
        lsum2 += v * v;
        ++lcnt;
      }
    }
  }
  s_sum[threadIdx.x] = lsum;
  s_sum2[threadIdx.x] = lsum2;
  s_cnt[threadIdx.x] = lcnt;
  __syncthreads();
  for (int stride = k_threads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
      s_sum2[threadIdx.x] += s_sum2[threadIdx.x + stride];
      s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float scale = 1.f;
    if (s_cnt[0] > 1ull) {
      const double inv = 1.0 / double(s_cnt[0]);
      const double mean = s_sum[0] * inv;
      const double var = fmax(0.0, s_sum2[0] * inv - mean * mean);
      scale = float(sqrt(var));
    }
    y_scale_out[0] = row_weight * scale / float(h > 0 ? h : 1);
  }
}

__global__ void __launch_bounds__(k_threads)
knn_find_edge_and_cands_kernel(const std::uint8_t* __restrict__ todo, const std::uint8_t* __restrict__ known,
                               const std::uint8_t* __restrict__ excl_frame, int h, int w,
                               std::uint8_t* __restrict__ edge, int* __restrict__ edge_idx,
                               int* __restrict__ cand_idx, int* __restrict__ counts) {
  const int p = int(blockIdx.x) * blockDim.x + threadIdx.x;
  const int hw = h * w;
  if (p >= hw) return;
  const int y = p / w;
  const int x = p - y * w;
  std::uint8_t is_edge = 0u;
  if (todo[p] != 0u) {
    for (int dy = -1; dy <= 1 && !is_edge; ++dy) {
      const int ny = y + dy;
      if (ny < 0 || ny >= h) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        const int nx = x + dx;
        if (nx < 0 || nx >= w) continue;
        if (known[ny * w + nx] != 0u) {
          is_edge = 1u;
          break;
        }
      }
    }
  }
  edge[p] = is_edge;
  if (is_edge != 0u) {
    const int slot = atomicAdd(&counts[0], 1);
    edge_idx[slot] = p;
  } else if (todo[p] == 0u && (excl_frame == nullptr || excl_frame[p] == 0u)) {
    const int slot = atomicAdd(&counts[1], 1);
    cand_idx[slot] = p;
  }
}

__global__ void __launch_bounds__(k_threads)
knn_extract_features_kernel(const float* __restrict__ z, const std::uint8_t* __restrict__ known,
                            const std::uint8_t* __restrict__ edge, const std::uint8_t* __restrict__ todo,
                            const std::uint8_t* __restrict__ excl_frame, const float* __restrict__ y_scale, int c,
                            int t, int ti, int h, int w, float* __restrict__ feat) {
  const int p = int(blockIdx.x) * blockDim.x + threadIdx.x;
  const int hw = h * w;
  if (p >= hw) return;
  const bool need = (edge[p] != 0u) || (todo[p] == 0u && (excl_frame == nullptr || excl_frame[p] == 0u));
  if (!need) return;
  const int y = p / w;
  const int x = p - y * w;
  const int fdim = 2 * c + 1;
  float* frow = feat + std::size_t(p) * std::size_t(fdim);

  for (int rad_idx = 0; rad_idx < 2; ++rad_idx) {
    const int r = rad_idx == 0 ? 1 : 3;
    int kcnt = 0;
    for (int dy = -r; dy <= r; ++dy) {
      const int ny = y + dy;
      if (ny < 0 || ny >= h) continue;
      for (int dx = -r; dx <= r; ++dx) {
        const int nx = x + dx;
        if (nx < 0 || nx >= w) continue;
        if (known[ny * w + nx] != 0u) ++kcnt;
      }
    }
    const float inv = kcnt > 0 ? (1.f / float(kcnt)) : 0.f;
    for (int ch = 0; ch < c; ++ch) {
      float acc = 0.f;
      if (kcnt > 0) {
        const float* plane = z + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * std::size_t(hw);
        for (int dy = -r; dy <= r; ++dy) {
          const int ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          for (int dx = -r; dx <= r; ++dx) {
            const int nx = x + dx;
            if (nx < 0 || nx >= w) continue;
            const int np = ny * w + nx;
            if (known[np] != 0u) acc += plane[np];
          }
        }
      }
      frow[rad_idx * c + ch] = acc * inv;
    }
  }
  frow[2 * c] = float(y) * y_scale[0];
}

__global__ void __launch_bounds__(k_knn_warps * 32)
knn_find_nearest_tiled_kernel(const float* __restrict__ feat, const int* __restrict__ edge_idx,
                              const int* __restrict__ cand_idx, const int* __restrict__ counts, int fdim,
                              int* __restrict__ donors) {
  __shared__ float s_cand[k_knn_tile][k_knn_max_fdim + 1];
  __shared__ int s_cand_id[k_knn_tile];

  const int n_edge = counts[0];
  const int n_cand = counts[1];
  if (n_edge <= 0 || n_cand <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e_slot = int(blockIdx.x) * k_knn_warps + warp;
  const bool active_warp = (e_slot < n_edge);
  const int q_p = active_warp ? edge_idx[e_slot] : 0;

  float q0 = 0.f, q1 = 0.f;
  if (active_warp) {
    const float* qf = feat + std::size_t(q_p) * std::size_t(fdim);
    if (lane < fdim) q0 = qf[lane];
    if (lane + 32 < fdim) q1 = qf[lane + 32];
  }

  float best_d2 = 3.402823466e+38f;
  int best_id = -1;

  for (int base = 0; base < n_cand; base += k_knn_tile) {
    const int tile_n = min(k_knn_tile, n_cand - base);
    if (threadIdx.x < tile_n) s_cand_id[threadIdx.x] = cand_idx[base + threadIdx.x];
    __syncthreads();
    const int total_f = tile_n * fdim;
    for (int idx = threadIdx.x; idx < total_f; idx += blockDim.x) {
      const int k = idx / fdim;
      const int d = idx - k * fdim;
      s_cand[k][d] = feat[std::size_t(s_cand_id[k]) * std::size_t(fdim) + std::size_t(d)];
    }
    __syncthreads();

    if (active_warp) {
      for (int k = 0; k < tile_n; ++k) {
        float d2 = 0.f;
        if (lane < fdim) {
          const float df = q0 - s_cand[k][lane];
          d2 += df * df;
        }
        if (lane + 32 < fdim) {
          const float df = q1 - s_cand[k][lane + 32];
          d2 += df * df;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) d2 += __shfl_down_sync(0xffffffffu, d2, off);
        if (lane == 0) {
          const int cid = s_cand_id[k];
          if (d2 < best_d2 || (d2 == best_d2 && (best_id < 0 || cid < best_id))) {
            best_d2 = d2;
            best_id = cid;
          }
        }
      }
    }
    __syncthreads();
  }

  if (active_warp && lane == 0) donors[e_slot] = best_id;
}

__global__ void __launch_bounds__(k_threads)
knn_apply_donors_kernel(float* __restrict__ z, const int* __restrict__ edge_idx, const int* __restrict__ donors,
                        const int* __restrict__ counts, std::uint8_t* __restrict__ todo,
                        std::uint8_t* __restrict__ known, int c, int t, int ti, int hw) {
  const int e_slot = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e_slot >= counts[0]) return;
  const int q_p = edge_idx[e_slot];
  const int d_p = donors[e_slot];
  if (d_p < 0) return;
  for (int ch = 0; ch < c; ++ch) {
    float* plane = z + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * std::size_t(hw);
    plane[q_p] = plane[d_p];
  }
  todo[q_p] = 0u;
  known[q_p] = 1u;
}

}  // namespace

void blend_step(const float* x_euler, const float* clean_src, const float* noise_src, const float* editable_mask,
                const float* margin_band, float margin_weight, const float* plate_clean, const float* plate_noise,
                const std::uint8_t* plate_mask, float sigma_next, std::size_t video_floats, int channels,
                std::size_t thw, float* x_out, cudaStream_t stream) {
  if (video_floats == 0 || channels <= 0 || thw == 0) return;
  blend_step_kernel<<<blocks_for(video_floats, k_threads), k_threads, 0, stream>>>(
      x_euler, clean_src, noise_src, editable_mask, margin_band, margin_weight, plate_clean, plate_noise, plate_mask,
      sigma_next, video_floats, thw, x_out);
  CUDA_CHECK(cudaGetLastError());
}

void box_blur_2d(const float* src, float* tmp, float* dst, int c, int t, int h, int w, int radius,
                 cudaStream_t stream) {
  const std::size_t elems = std::size_t(c) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  if (elems == 0) return;
  if (radius <= 0) {
    if (dst != src) CUDA_CHECK(cudaMemcpyAsync(dst, src, elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  const int ct = c * t;
  box_blur_h_kernel<<<blocks_for(elems, k_threads), k_threads, 0, stream>>>(src, tmp, ct, h, w, radius);
  CUDA_CHECK(cudaGetLastError());
  box_blur_v_kernel<<<blocks_for(elems, k_threads), k_threads, 0, stream>>>(tmp, dst, ct, h, w, radius);
  CUDA_CHECK(cudaGetLastError());
}

void coarse_lock_apply(float* x0_io, const float* low_ref, const float* editable_mask, float* tmp, float* low_cur,
                       int c, int t, int h, int w, int radius, bool per_elem_mask, cudaStream_t stream) {
  const std::size_t thw = std::size_t(t) * std::size_t(h) * std::size_t(w);
  const std::size_t elems = std::size_t(c) * thw;
  if (elems == 0) return;
  box_blur_2d(x0_io, tmp, low_cur, c, t, h, w, radius, stream);
  coarse_lock_kernel<<<blocks_for(elems, k_threads), k_threads, 0, stream>>>(
      x0_io, low_ref, low_cur, editable_mask, elems, thw, per_elem_mask);
  CUDA_CHECK(cudaGetLastError());
}

void philox_normal(float* dst, std::size_t count, std::uint64_t seed, std::uint64_t stream_id, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t quads = (count + 3u) / 4u;
  philox_normal_kernel<<<blocks_for(quads, k_threads), k_threads, 0, stream>>>(dst, count, seed, stream_id);
  CUDA_CHECK(cudaGetLastError());
}

void flowedit_prepare_zs(const float* z_clean, const float* eps, const float* d_buf, float sigma,
                         std::size_t video_floats, std::size_t total_floats, float* z_s_out, float* x_tgt_out,
                         cudaStream_t stream) {
  if (total_floats == 0) return;
  flowedit_prepare_zs_kernel<<<blocks_for(total_floats, k_threads), k_threads, 0, stream>>>(
      z_clean, eps, d_buf, sigma, video_floats, total_floats, z_s_out, x_tgt_out);
  CUDA_CHECK(cudaGetLastError());
}

void flowedit_update_d(const float* x0_tgt, const float* x0_src, const float* mask_w, float sigma_cur, float sigma_next,
                       std::size_t video_floats, float* d_io, cudaStream_t stream) {
  if (video_floats == 0) return;
  if (!(sigma_cur > 0.f)) throw std::invalid_argument("flowedit_update_d: sigma_cur must be > 0");
  const float one_m_r = 1.f - sigma_next / sigma_cur;
  flowedit_update_d_kernel<<<blocks_for(video_floats, k_threads), k_threads, 0, stream>>>(
      x0_tgt, x0_src, mask_w, one_m_r, video_floats, d_io);
  CUDA_CHECK(cudaGetLastError());
}

void flowedit_compose_x0(const float* z_clean, const float* d_buf, std::size_t video_floats, float* out,
                         cudaStream_t stream) {
  if (video_floats == 0) return;
  flowedit_compose_x0_kernel<<<blocks_for(video_floats, k_threads), k_threads, 0, stream>>>(
      z_clean, d_buf, video_floats, out);
  CUDA_CHECK(cudaGetLastError());
}

void flowedit_hybrid_blend(const float* x_redraw_next, const float* z_clean, const float* d_buf, const float* mask_w,
                           float r_ratio, float redraw_strength, std::size_t video_floats, float* x_redraw_io,
                           cudaStream_t stream) {
  if (video_floats == 0) return;
  flowedit_hybrid_blend_kernel<<<blocks_for(video_floats, k_threads), k_threads, 0, stream>>>(
      x_redraw_next, z_clean, d_buf, mask_w, r_ratio, redraw_strength, video_floats, x_redraw_io);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t knn_scratch_bytes(int c, int h, int w) noexcept {
  if (c <= 0 || h <= 0 || w <= 0) return 0;
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t fdim = std::size_t(2 * c + 1);
  Bump m = Bump::measure();
  m.alloc<std::uint8_t>(hw, 256);
  m.alloc<std::uint8_t>(hw, 256);
  m.alloc<std::uint8_t>(hw, 256);
  m.alloc<int>(hw, 256);
  m.alloc<int>(hw, 256);
  m.alloc<int>(hw, 256);
  m.alloc<int>(4, 256);
  m.alloc<float>(4, 256);
  m.alloc<float>(hw * fdim, 256);
  return m.bytes();
}

void knn_fill_rings_gpu(float* z_io, const std::uint8_t* hole_mask, const std::uint8_t* exclude_mask, int c, int t,
                        int h, int w, float row_weight, int max_rings, void* scratch, std::size_t scratch_bytes,
                        cudaStream_t stream) {
  if (c <= 0 || t <= 0 || h <= 0 || w <= 0 || max_rings <= 0) return;
  const int fdim = 2 * c + 1;
  if (fdim > k_knn_max_fdim) throw std::invalid_argument("knn_fill_rings_gpu: 2*c+1 exceeds 64");
  const std::size_t need = knn_scratch_bytes(c, h, w);
  if (!scratch || scratch_bytes < need) throw std::runtime_error("knn_fill_rings_gpu: insufficient scratch");
  const int hw = h * w;
  Bump b = Bump::over(scratch, scratch_bytes);
  auto* d_todo = b.alloc<std::uint8_t>(std::size_t(hw), 256);
  auto* d_known = b.alloc<std::uint8_t>(std::size_t(hw), 256);
  auto* d_edge = b.alloc<std::uint8_t>(std::size_t(hw), 256);
  auto* d_edge_idx = b.alloc<int>(std::size_t(hw), 256);
  auto* d_cand_idx = b.alloc<int>(std::size_t(hw), 256);
  auto* d_donors = b.alloc<int>(std::size_t(hw), 256);
  auto* d_counts = b.alloc<int>(4, 256);
  auto* d_y_scale = b.alloc<float>(4, 256);
  auto* d_feat = b.alloc<float>(std::size_t(hw) * std::size_t(fdim), 256);

  const int grid_hw = blocks_for(std::size_t(hw), k_threads);
  const int grid_warps = blocks_for(std::size_t(hw), k_knn_warps);
  for (int ti = 0; ti < t; ++ti) {
    const std::uint8_t* h_frame = hole_mask + std::size_t(ti) * std::size_t(hw);
    const std::uint8_t* e_frame = exclude_mask ? (exclude_mask + std::size_t(ti) * std::size_t(hw)) : nullptr;
    knn_init_frame_kernel<<<1, k_threads, 0, stream>>>(z_io, h_frame, d_todo, d_known, c, t, ti, hw, d_y_scale,
                                                       row_weight, h);
    CUDA_CHECK(cudaGetLastError());
    for (int ring = 0; ring < max_rings; ++ring) {
      CUDA_CHECK(cudaMemsetAsync(d_counts, 0, 2 * sizeof(int), stream));
      knn_find_edge_and_cands_kernel<<<grid_hw, k_threads, 0, stream>>>(d_todo, d_known, e_frame, h, w, d_edge,
                                                                        d_edge_idx, d_cand_idx, d_counts);
      CUDA_CHECK(cudaGetLastError());
      knn_extract_features_kernel<<<grid_hw, k_threads, 0, stream>>>(z_io, d_known, d_edge, d_todo, e_frame, d_y_scale,
                                                                     c, t, ti, h, w, d_feat);
      CUDA_CHECK(cudaGetLastError());
      knn_find_nearest_tiled_kernel<<<grid_warps, k_knn_warps * 32, 0, stream>>>(d_feat, d_edge_idx, d_cand_idx,
                                                                                 d_counts, fdim, d_donors);
      CUDA_CHECK(cudaGetLastError());
      knn_apply_donors_kernel<<<grid_hw, k_threads, 0, stream>>>(z_io, d_edge_idx, d_donors, d_counts, d_todo, d_known,
                                                                 c, t, ti, hw);
      CUDA_CHECK(cudaGetLastError());
    }
  }
}

}  // namespace tela::model::edit::kernels

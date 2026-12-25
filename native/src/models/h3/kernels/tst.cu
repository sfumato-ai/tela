#include "models/h3/tst.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/rows.cuh"

#include <cmath>

namespace tela::model::tst {
namespace {

constexpr int k_dim = attn::head_dim;
constexpr float k_eps = 1e-8f;
constexpr int k_jacobi_sweeps = 12;

__global__ void accumulate_chunk_kernel(attn::chunked::QkvChunkView qkv, const __nv_bfloat16* q_norm,
                                        const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps,
                                        int chunk_r0, int e0, int count, int video_begin, int rows_per_frame,
                                        int heads, int frames, float* q_sum, float* k_sum) {
  const int idx = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (idx >= count || h >= heads) return;

  const int e = e0 + idx;
  const int local_r = e - chunk_r0;
  const int f = (e - video_begin) / rows_per_frame;
  if (f < 0 || f >= frames) return;

  const std::size_t off = std::size_t(local_r) * qkv.row_stride + std::size_t(h) * k_dim + 4 * lane;
  float qx[4], kx[4];
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv.q + off), qx);
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(qkv.k + off), kx);
  attn::apply_norm_rope(qx, q_norm, rope, eps, e, lane);
  attn::apply_norm_rope(kx, k_norm, rope, eps, e, lane);

  const std::size_t dst = (std::size_t(h) * frames + f) * k_dim + 4 * lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    atomicAdd(q_sum + dst + i, qx[i]);
    atomicAdd(k_sum + dst + i, kx[i]);
  }
}

__global__ void compute_gamma_kernel(const float* q_sum, const float* k_sum, int heads, int frames, int rows_per_frame,
                                     float tau_eff, float* gamma_out) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  if (h >= heads) return;
  if (frames < 2 || frames > k_max_frames || tau_eff == 0.f) {
    if (tid == 0) gamma_out[h] = 1.f;
    return;
  }

  __shared__ float A[k_max_frames * k_max_frames];
  __shared__ float M[k_max_frames * k_max_frames];
  __shared__ float s_dot[k_dim];
  __shared__ float s_jac[5];  // c, s, app, aqq, apq

  const float* qh = q_sum + std::size_t(h) * frames * k_dim;
  const float* kh = k_sum + std::size_t(h) * frames * k_dim;
  const float inv_rpf = 1.f / float(rows_per_frame);
  const float scale = inv_rpf * inv_rpf * rsqrtf(float(k_dim));

  for (int i = 0; i < frames; ++i) {
    const float qv = qh[std::size_t(i) * k_dim + tid];
    for (int j = 0; j < frames; ++j) {
      float v = qv * kh[std::size_t(j) * k_dim + tid];
      s_dot[tid] = v;
      __syncthreads();
      if (tid < 64) s_dot[tid] += s_dot[tid + 64];
      __syncthreads();
      if (tid < 32) {
        float w = s_dot[tid] + s_dot[tid + 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (tid == 0) A[i * frames + j] = w * scale;
      }
      __syncthreads();
    }
  }

  if (tid < frames) {
    float mx = A[tid * frames];
    for (int j = 1; j < frames; ++j) mx = fmaxf(mx, A[tid * frames + j]);
    float sum = 0.f;
    for (int j = 0; j < frames; ++j) {
      const float e = expf(A[tid * frames + j] - mx);
      A[tid * frames + j] = e;
      sum += e;
    }
    const float inv_sum = 1.f / fmaxf(sum, k_eps);
    float ent = 0.f;
    for (int j = 0; j < frames; ++j) {
      const float p = fmaxf(A[tid * frames + j] * inv_sum, k_eps);
      A[tid * frames + j] = p;
      ent -= p * logf(p);
    }
    s_dot[tid] = ent;
  }
  __syncthreads();

  float h_row = 0.f;
  const float log_f = logf(float(frames));
  if (tid == 0) {
    float sum_ent = 0.f;
    for (int i = 0; i < frames; ++i) sum_ent += s_dot[i];
    h_row = (sum_ent / float(frames)) / log_f;
    s_dot[k_max_frames] = h_row;
  }
  __syncthreads();

  for (int idx = tid; idx < frames * frames; idx += blockDim.x) {
    const int i = idx / frames;
    const int j = idx % frames;
    float acc = 0.f;
    for (int k = 0; k < frames; ++k) acc += A[i * frames + k] * A[j * frames + k];
    M[idx] = acc;
  }
  __syncthreads();

  if (tid == 0) {
    float tr = 0.f;
    for (int i = 0; i < frames; ++i) tr += M[i * frames + i];
    s_dot[k_max_frames + 1] = 1.f / fmaxf(tr, k_eps);
  }
  __syncthreads();

  const float inv_tr = s_dot[k_max_frames + 1];
  for (int idx = tid; idx < frames * frames; idx += blockDim.x) M[idx] *= inv_tr;
  __syncthreads();

  for (int sweep = 0; sweep < k_jacobi_sweeps; ++sweep) {
    float max_off = 0.f;
    for (int p = 0; p < frames - 1; ++p) {
      for (int q = p + 1; q < frames; ++q) {
        if (tid == 0) {
          const float apq = M[p * frames + q];
          max_off = fmaxf(max_off, fabsf(apq));
          if (fabsf(apq) > 1e-7f) {
            const float app = M[p * frames + p];
            const float aqq = M[q * frames + q];
            const float theta = 0.5f * (aqq - app) / apq;
            const float t = (theta >= 0.f ? 1.f : -1.f) / (fabsf(theta) + sqrtf(1.f + theta * theta));
            const float c = rsqrtf(1.f + t * t);
            const float s = t * c;
            s_jac[0] = c;
            s_jac[1] = s;
            s_jac[2] = app - t * apq;
            s_jac[3] = aqq + t * apq;
            s_jac[4] = 1.f;
          } else {
            s_jac[4] = 0.f;
          }
        }
        __syncthreads();
        if (s_jac[4] == 0.f) continue;

        const float c = s_jac[0];
        const float s = s_jac[1];
        if (tid < frames && tid != p && tid != q) {
          const float mrp = M[tid * frames + p];
          const float mrq = M[tid * frames + q];
          const float np = c * mrp - s * mrq;
          const float nq = s * mrp + c * mrq;
          M[tid * frames + p] = np;
          M[p * frames + tid] = np;
          M[tid * frames + q] = nq;
          M[q * frames + tid] = nq;
        }
        __syncthreads();
        if (tid == 0) {
          M[p * frames + p] = s_jac[2];
          M[q * frames + q] = s_jac[3];
          M[p * frames + q] = 0.f;
          M[q * frames + p] = 0.f;
        }
        __syncthreads();
      }
    }
    if (tid == 0) s_dot[k_max_frames + 2] = max_off;
    __syncthreads();
    if (s_dot[k_max_frames + 2] <= 1e-7f) break;
  }

  if (tid == 0) {
    float eig_sum = 0.f;
    for (int i = 0; i < frames; ++i) {
      const float e = fmaxf(M[i * frames + i], k_eps);
      s_dot[i] = e;
      eig_sum += e;
    }
    const float inv_es = 1.f / fmaxf(eig_sum, k_eps);
    float h_vn = 0.f;
    for (int i = 0; i < frames; ++i) {
      const float p = fmaxf(s_dot[i] * inv_es, k_eps);
      h_vn -= p * logf(p);
    }
    h_vn /= log_f;
    const float tension = s_dot[k_max_frames] - h_vn;
    gamma_out[h] = expf(tension * tau_eff);
  }
}

__global__ void scale_dense_q_scale_kernel(float* q_scale, const std::int32_t* dense_inv, int rows, int heads,
                                           int video_begin, int count, const float* gamma) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y;
  if (idx >= count || h >= heads) return;
  const int e = video_begin + idx;
  const int r = dense_inv ? dense_inv[std::size_t(h) * rows + e] : e;
  float& qs = q_scale[std::size_t(h) * rows + r];
  if (qs > 0.f) qs *= gamma[h];
}

__global__ void scale_spark_eng_q_scale_kernel(float* q_scale_eng, int heads, int video_begin, int count,
                                               const float* gamma) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y;
  if (idx >= count || h >= heads) return;
  const int e = video_begin + idx;
  q_scale_eng[std::size_t(e) * heads + h] *= gamma[h];
}

__global__ void scale_spark_ordered_q_scale_kernel(float* q_scale, const std::int32_t* inv_q, int rows, int heads,
                                                   int video_begin, int count, const float* gamma) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y;
  if (idx >= count || h >= heads) return;
  const int e = video_begin + idx;
  const int pos_q = inv_q[std::size_t(h) * rows + e];
  q_scale[std::size_t(h) * rows + pos_q] *= gamma[h];
}

__global__ void norm_rope_scale_qkv_inplace_kernel(__nv_bfloat16* qkv, const __nv_bfloat16* q_norm,
                                                   const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps,
                                                   int active_rows, int heads, int video_begin, int video_end,
                                                   const float* gamma) {
  const int e = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (e >= active_rows || h >= heads) return;

  const std::size_t width = std::size_t(heads) * k_dim;
  const std::size_t base = std::size_t(e) * 3u * width + std::size_t(h) * k_dim + 4 * lane;
  __nv_bfloat16* q_ptr = qkv + base;
  __nv_bfloat16* k_ptr = qkv + base + width;

  float qx[4], kx[4];
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(q_ptr), qx);
  attn::unpack_bf16x4(*reinterpret_cast<const uint2*>(k_ptr), kx);
  attn::apply_norm_rope(qx, q_norm, rope, eps, e, lane);
  attn::apply_norm_rope(kx, k_norm, rope, eps, e, lane);
  if (e >= video_begin && e < video_end) {
    const float g = gamma[h];
#pragma unroll
    for (int i = 0; i < 4; ++i) qx[i] *= g;
  }
  *reinterpret_cast<uint2*>(q_ptr) = attn::pack_bf16x4(qx);
  *reinterpret_cast<uint2*>(k_ptr) = attn::pack_bf16x4(kx);
}

}  // namespace

void reset_accumulators(const Workspace& ws, int heads, int frames, cudaStream_t stream) {
  if (!ws.q_sum || heads <= 0 || frames < 2) return;
  const std::size_t bytes = 2u * std::size_t(heads) * std::size_t(frames) * k_dim * sizeof(float);
  CUDA_CHECK(cudaMemsetAsync(ws.q_sum, 0, bytes, stream));
}

void accumulate_chunk(const attn::chunked::QkvChunkView& qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                      const __nv_bfloat16* rope, float eps, int chunk_r0, int chunk_len, const VideoSpan& video,
                      int heads, const Workspace& ws, cudaStream_t stream) {
  if (!ws.q_sum || !video.active() || chunk_len <= 0 || heads <= 0) return;
  const int e0 = chunk_r0 > video.begin ? chunk_r0 : video.begin;
  const int e1 = (chunk_r0 + chunk_len) < video.end() ? (chunk_r0 + chunk_len) : video.end();
  if (e1 <= e0) return;
  accumulate_chunk_kernel<<<dim3(e1 - e0, heads), 32, 0, stream>>>(
      qkv, q_norm, k_norm, rope, eps, chunk_r0, e0, e1 - e0, video.begin, video.rows_per_frame, heads, video.frames,
      ws.q_sum, ws.k_sum);
  CUDA_CHECK(cudaGetLastError());
}

void compute_gamma(const Workspace& ws, int heads, int frames, int rows_per_frame, float tau_eff, cudaStream_t stream) {
  if (!ws.gamma || heads <= 0) return;
  compute_gamma_kernel<<<dim3(heads), k_dim, 0, stream>>>(ws.q_sum, ws.k_sum, heads, frames, rows_per_frame, tau_eff,
                                                          ws.gamma);
  CUDA_CHECK(cudaGetLastError());
}

void scale_dense_q_scale(float* q_scale, const std::int32_t* dense_inv, int rows, int heads, int video_begin,
                         int video_end, const float* gamma, cudaStream_t stream) {
  const int count = video_end - video_begin;
  if (!q_scale || !gamma || count <= 0 || heads <= 0) return;
  scale_dense_q_scale_kernel<<<dim3(div_up(count, 256), heads), 256, 0, stream>>>(
      q_scale, dense_inv, rows, heads, video_begin, count, gamma);
  CUDA_CHECK(cudaGetLastError());
}

void scale_spark_eng_q_scale(float* q_scale_eng, int heads, int video_begin, int video_end, const float* gamma,
                             cudaStream_t stream) {
  const int count = video_end - video_begin;
  if (!q_scale_eng || !gamma || count <= 0 || heads <= 0) return;
  scale_spark_eng_q_scale_kernel<<<dim3(div_up(count, 256), heads), 256, 0, stream>>>(
      q_scale_eng, heads, video_begin, count, gamma);
  CUDA_CHECK(cudaGetLastError());
}

void scale_spark_ordered_q_scale(float* q_scale, const std::int32_t* inv_q, int rows, int heads, int video_begin,
                                 int video_end, const float* gamma, cudaStream_t stream) {
  const int count = video_end - video_begin;
  if (!q_scale || !inv_q || !gamma || count <= 0 || heads <= 0) return;
  scale_spark_ordered_q_scale_kernel<<<dim3(div_up(count, 256), heads), 256, 0, stream>>>(
      q_scale, inv_q, rows, heads, video_begin, count, gamma);
  CUDA_CHECK(cudaGetLastError());
}

void norm_rope_scale_qkv_inplace(__nv_bfloat16* qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                 const __nv_bfloat16* rope, float eps, int active_rows, int heads, int video_begin,
                                 int video_end, const float* gamma, cudaStream_t stream) {
  if (!qkv || !gamma || active_rows <= 0 || heads <= 0) return;
  norm_rope_scale_qkv_inplace_kernel<<<dim3(active_rows, heads), 32, 0, stream>>>(
      qkv, q_norm, k_norm, rope, eps, active_rows, heads, video_begin, video_end, gamma);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::model::tst

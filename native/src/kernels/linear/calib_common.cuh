#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace h3::linear::calib {

inline void jacobi_sym_f64(std::vector<double>& a, std::vector<double>& v, std::vector<double>& evals, int q,
                           int max_sweeps = 25) {
  v.assign(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) v[std::size_t(i) * q + i] = 1.0;

  double diag_scale = 0.0;
  for (int i = 0; i < q; ++i) diag_scale = std::max(diag_scale, std::fabs(a[std::size_t(i) * q + i]));
  const double tol = std::max(diag_scale * 1e-13, 1e-30);

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < q - 1; ++p) {
      for (int r = p + 1; r < q; ++r) {
        const double apr = a[std::size_t(p) * q + r];
        const double aabs = std::fabs(apr);
        max_off = std::max(max_off, aabs);
        if (aabs <= tol) continue;

        const double app = a[std::size_t(p) * q + p];
        const double arr = a[std::size_t(r) * q + r];
        const double tau = (arr - app) / (2.0 * apr);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        for (int k = 0; k < q; ++k) {
          if (k == p || k == r) continue;
          const double akp = a[std::size_t(k) * q + p];
          const double akr = a[std::size_t(k) * q + r];
          a[std::size_t(k) * q + p] = a[std::size_t(p) * q + k] = c * akp - s * akr;
          a[std::size_t(k) * q + r] = a[std::size_t(r) * q + k] = s * akp + c * akr;
        }
        a[std::size_t(p) * q + p] = c * c * app - 2.0 * s * c * apr + s * s * arr;
        a[std::size_t(r) * q + r] = s * s * app + 2.0 * s * c * apr + c * c * arr;
        a[std::size_t(p) * q + r] = a[std::size_t(r) * q + p] = 0.0;

        for (int k = 0; k < q; ++k) {
          const double vkp = v[std::size_t(k) * q + p];
          const double vkr = v[std::size_t(k) * q + r];
          v[std::size_t(k) * q + p] = c * vkp - s * vkr;
          v[std::size_t(k) * q + r] = s * vkp + c * vkr;
        }
      }
    }
    if (max_off <= tol) break;
  }
  evals.resize(std::size_t(q));
  for (int i = 0; i < q; ++i) evals[i] = a[std::size_t(i) * q + i];
}

inline bool cholesky_inv_upper_f64(const std::vector<double>& a, std::vector<double>& r_inv, int q,
                                   double rel_cutoff = 1e-12) {
  double max_diag = 0.0;
  for (int i = 0; i < q; ++i) max_diag = std::max(max_diag, a[std::size_t(i) * q + i]);
  const double cutoff = std::max(max_diag * rel_cutoff, 1e-30);
  std::vector<double> r(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) {
    for (int j = i; j < q; ++j) {
      double s = a[std::size_t(i) * q + j];
      for (int p = 0; p < i; ++p) s -= r[std::size_t(p) * q + i] * r[std::size_t(p) * q + j];
      if (i == j) {
        if (!(s > cutoff)) return false;
        r[std::size_t(i) * q + i] = std::sqrt(s);
      } else {
        r[std::size_t(i) * q + j] = s / r[std::size_t(i) * q + i];
      }
    }
  }
  r_inv.assign(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) {
    r_inv[std::size_t(i) * q + i] = 1.0 / r[std::size_t(i) * q + i];
    for (int j = i + 1; j < q; ++j) {
      double s = 0.0;
      for (int p = i; p < j; ++p) s += r_inv[std::size_t(i) * q + p] * r[std::size_t(p) * q + j];
      r_inv[std::size_t(i) * q + j] = -s / r[std::size_t(j) * q + j];
    }
  }
  return true;
}

inline void gram_inv_sqrt_f32(const std::vector<float>& h_gram, std::vector<double>& a_f64, std::vector<double>& v_f64,
                              std::vector<double>& evals, std::vector<float>& h_t, int q, bool try_cholesky,
                              double chol_rel_cutoff = 1e-12, int jacobi_sweeps = 25) {
  a_f64.resize(std::size_t(q) * q);
  h_t.resize(std::size_t(q) * q);
  for (int i = 0; i < q; ++i)
    for (int j = 0; j < q; ++j)
      a_f64[std::size_t(i) * q + j] =
          0.5 * (double(h_gram[std::size_t(i) * q + j]) + double(h_gram[std::size_t(j) * q + i]));

  if (try_cholesky && cholesky_inv_upper_f64(a_f64, v_f64, q, chol_rel_cutoff)) {
    for (std::size_t i = 0; i < std::size_t(q) * q; ++i) h_t[i] = static_cast<float>(v_f64[i]);
    return;
  }
  jacobi_sym_f64(a_f64, v_f64, evals, q, jacobi_sweeps);
  double max_ev = 0.0;
  for (double ev : evals) max_ev = std::max(max_ev, ev);
  const double cutoff = std::max(max_ev * 1e-12, 1e-30);
  for (int i = 0; i < q; ++i) {
    for (int j = 0; j < q; ++j) {
      const double inv = evals[j] > cutoff ? (1.0 / std::sqrt(evals[j])) : 0.0;
      h_t[std::size_t(i) * q + j] = static_cast<float>(v_f64[std::size_t(i) * q + j] * inv);
    }
  }
}

__device__ __forceinline__ std::uint32_t pcg32_dev(std::uint64_t key) {
  std::uint32_t state = static_cast<std::uint32_t>(key ^ (key >> 32)) * 747796405u + 2891336453u;
  std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

__device__ __forceinline__ double block_sum_256_f64(double val) {
  __shared__ double smem[256];
  const int tid = threadIdx.x;
  smem[tid] = val;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  return smem[0];
}

[[maybe_unused]] static __global__ void fill_gaussian_f32_kernel(float* __restrict__ out, std::size_t count,
                                                                 std::uint64_t seed) {
  const std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i0 = pair * 2;
  if (i0 >= count) return;
  const std::uint32_t r0 = pcg32_dev(seed + pair * 2 + 1);
  const std::uint32_t r1 = pcg32_dev(seed + pair * 2 + 2);
  const float u1 = fmaxf((float(r0 >> 8) + 0.5f) * 0x1.0p-24f, 1e-7f);
  const float u2 = (float(r1 >> 8) + 0.5f) * 0x1.0p-24f;
  const float rad = sqrtf(-2.f * logf(u1));
  const float ang = 6.283185307179586f * u2;
  out[i0] = rad * cosf(ang);
  if (i0 + 1 < count) out[i0 + 1] = rad * sinf(ang);
}

[[maybe_unused]] static __global__ void col_rms_f32_kernel(const float* __restrict__ w, float* __restrict__ w_rms,
                                                           int n, int k) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  double acc = 0.0;
  for (int r = 0; r < n; ++r) {
    const double v = static_cast<double>(w[std::size_t(r) * k + col]);
    acc += v * v;
  }
  w_rms[col] = fmaxf(static_cast<float>(sqrt(acc / double(n))), 1e-5f);
}

[[maybe_unused]] static __global__ void scale_cols_f32_kernel(float* __restrict__ mat,
                                                              const float* __restrict__ col_scale, int rows, int cols,
                                                              bool invert) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const float s = col_scale[idx % std::size_t(cols)];
  mat[idx] = invert ? (mat[idx] / s) : (mat[idx] * s);
}

template <bool ClampRatio = true>
[[maybe_unused]] static __global__ void factor_norms_f32_kernel(const float* __restrict__ up,
                                                                const float* __restrict__ dn,
                                                                float* __restrict__ alpha_out, int n, int k, int rank) {
  const int r = blockIdx.x;
  if (r >= rank) return;
  double su = 0.0, sd = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const double v = static_cast<double>(up[std::size_t(i) * rank + r]);
    su += v * v;
  }
  for (int c = threadIdx.x; c < k; c += blockDim.x) {
    const double v = static_cast<double>(dn[std::size_t(r) * k + c]);
    sd += v * v;
  }
  __shared__ double sh_u[256], sh_d[256];
  sh_u[threadIdx.x] = su;
  sh_d[threadIdx.x] = sd;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh_u[threadIdx.x] += sh_u[threadIdx.x + s];
      sh_d[threadIdx.x] += sh_d[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double nu = sqrt(sh_u[0]);
    const double nd = sqrt(sh_d[0]);
    float a = 1.0f;
    if (nu > 1e-12 && nd > 1e-12) {
      a = static_cast<float>(sqrt(nd / nu));
      if constexpr (ClampRatio) a = fminf(fmaxf(a, 1e-3f), 1e3f);
    }
    alpha_out[r] = a;
  }
}

[[maybe_unused]] static __global__ void apply_balance_up_kernel(float* __restrict__ up, const float* __restrict__ alpha,
                                                                int n, int rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(n) * rank) return;
  up[idx] *= alpha[idx % std::size_t(rank)];
}

[[maybe_unused]] static __global__ void apply_balance_dn_kernel(float* __restrict__ dn, const float* __restrict__ alpha,
                                                                int rank, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rank) * k) return;
  dn[idx] /= alpha[idx / std::size_t(k)];
}

[[maybe_unused]] static __global__ void f32_to_bf16_roundtrip_kernel(float* __restrict__ data,
                                                                     __nv_bfloat16* __restrict__ dst_bf16,
                                                                     std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const __nv_bfloat16 b = __float2bfloat16_rn(data[idx]);
  dst_bf16[idx] = b;
  data[idx] = __bfloat162float(b);
}

}

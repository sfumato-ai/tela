#include "kernels/linear/calibrate_int4.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/int4_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace h3::linear::int4 {
namespace {

constexpr int k_svd_oversample = 32;
constexpr int k_svd_niter = 6;
constexpr int k_gptq_rows_per_cta = 16;

class Sha256 {
 public:
  Sha256() { reset(); }

  void update(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_bits_ += std::uint64_t(len) * 8;
    while (len > 0) {
      const std::size_t take = std::min(len, 64 - buf_len_);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64) {
        transform(buf_);
        buf_len_ = 0;
      }
    }
  }

  void update_str(std::string_view s) { update(s.data(), s.size()); }

  std::array<std::uint8_t, 32> digest() {
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
      transform(buf_);
      buf_len_ = 0;
    }
    std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
    for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<std::uint8_t>(total_bits_ >> (56 - 8 * i));
    transform(buf_);
    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
      out[4 * i + 0] = static_cast<std::uint8_t>(h_[i] >> 24);
      out[4 * i + 1] = static_cast<std::uint8_t>(h_[i] >> 16);
      out[4 * i + 2] = static_cast<std::uint8_t>(h_[i] >> 8);
      out[4 * i + 3] = static_cast<std::uint8_t>(h_[i]);
    }
    return out;
  }

  std::string hex16() {
    const auto d = digest();
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string out(16, 0);
    for (int i = 0; i < 8; ++i) {
      out[2 * i] = k_hex[d[i] >> 4];
      out[2 * i + 1] = k_hex[d[i] & 0xF];
    }
    return out;
  }

 private:
  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void reset() {
    h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    buf_len_ = 0;
    total_bits_ = 0;
  }

  void transform(const std::uint8_t block[64]) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t(block[4 * i]) << 24) | (std::uint32_t(block[4 * i + 1]) << 16) |
             (std::uint32_t(block[4 * i + 2]) << 8) | std::uint32_t(block[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t t1 = h + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  std::array<std::uint32_t, 8> h_{};
  std::uint8_t buf_[64]{};
  std::size_t buf_len_ = 0;
  std::uint64_t total_bits_ = 0;
};

void hash_file_head_tail(Sha256& sha, const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("calibrate_int4: cannot open " + path.string());
  f.seekg(0, std::ios::end);
  const std::streampos end_pos = f.tellg();
  if (end_pos < 0) throw std::runtime_error("calibrate_int4: cannot stat " + path.string());
  const std::uint64_t sz = static_cast<std::uint64_t>(end_pos);
  sha.update_str(path.filename().string());
  sha.update(&sz, sizeof(sz));
  constexpr std::size_t k_chunk_bytes = 65536;
  std::vector<char> buf(std::min<std::size_t>(sz, k_chunk_bytes));
  if (!buf.empty()) {
    f.seekg(0, std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(buf.size())))
      throw std::runtime_error("calibrate_int4: read failed on " + path.string());
    sha.update(buf.data(), buf.size());
  }
  if (sz > k_chunk_bytes) {
    f.seekg(static_cast<std::streamoff>(sz - buf.size()), std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(buf.size())))
      throw std::runtime_error("calibrate_int4: tail read failed on " + path.string());
    sha.update(buf.data(), buf.size());
  }
}

void hash_file_full(Sha256& sha, const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("calibrate_int4: cannot open " + path.string());
  std::vector<char> buf(1 << 20);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto n = f.gcount();
    if (n > 0) sha.update(buf.data(), static_cast<std::size_t>(n));
  }
  if (f.bad()) throw std::runtime_error("calibrate_int4: read error on " + path.string());
}

void jacobi_sym_f64(std::vector<double>& a, std::vector<double>& v, std::vector<double>& evals, int q) {
  v.assign(std::size_t(q) * q, 0.0);
  for (int i = 0; i < q; ++i) v[std::size_t(i) * q + i] = 1.0;

  double diag_scale = 0.0;
  for (int i = 0; i < q; ++i) diag_scale = std::max(diag_scale, std::fabs(a[std::size_t(i) * q + i]));
  const double tol = std::max(diag_scale * 1e-13, 1e-30);

  for (int sweep = 0; sweep < 20; ++sweep) {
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
          const double nkp = c * akp - s * akr;
          const double nkr = s * akp + c * akr;
          a[std::size_t(k) * q + p] = a[std::size_t(p) * q + k] = nkp;
          a[std::size_t(k) * q + r] = a[std::size_t(r) * q + k] = nkr;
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
  evals.resize(q);
  for (int i = 0; i < q; ++i) evals[i] = a[std::size_t(i) * q + i];
}

bool cholesky_inv_upper_f64(const std::vector<double>& a, std::vector<double>& r_inv, int q) {
  double max_diag = 0.0;
  for (int i = 0; i < q; ++i) max_diag = std::max(max_diag, a[std::size_t(i) * q + i]);
  const double cutoff = std::max(max_diag * 1e-12, 1e-30);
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

__global__ void col_rms_kernel(const float* __restrict__ w, float* __restrict__ w_rms, int n, int k) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  double sum_sq = 0.0;
  for (int r = 0; r < n; ++r) {
    const double v = double(w[std::size_t(r) * k + col]);
    sum_sq += v * v;
  }
  const float rms = static_cast<float>(std::sqrt(sum_sq / double(n)));
  w_rms[col] = fmaxf(rms, 1e-5f);
}

__global__ void build_smooth_kernel(const __nv_bfloat16* __restrict__ x_rms_bf16, const float* __restrict__ w_rms,
                                    __nv_bfloat16* __restrict__ smooth_bf16, int k, float alpha) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  const float xr = fmaxf(__bfloat162float(x_rms_bf16[col]), 1e-5f);
  const float wr = fmaxf(w_rms[col], 1e-5f);
  const float raw = (fabsf(alpha - 0.5f) < 1e-6f) ? (sqrtf(xr) / sqrtf(wr)) : (powf(xr, alpha) / powf(wr, 1.f - alpha));
  const float sm = fminf(fmaxf(raw, 1e-3f), 1e3f);
  smooth_bf16[col] = __float2bfloat16_rn(sm);
}

__global__ void apply_smooth_weight_kernel(float* __restrict__ w, const __nv_bfloat16* __restrict__ smooth_bf16, int n,
                                           int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(n) * k;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % std::size_t(k));
  w[idx] *= __bfloat162float(smooth_bf16[col]);
}

__device__ __forceinline__ std::uint32_t pcg32(std::uint64_t key) {
  std::uint32_t state = static_cast<std::uint32_t>(key ^ (key >> 32)) * 747796405u + 2891336453u;
  std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

__global__ void fill_gaussian_kernel(float* __restrict__ out, std::size_t count, std::uint64_t seed) {
  const std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i0 = pair * 2;
  if (i0 >= count) return;
  const std::uint32_t r0 = pcg32(seed + pair * 2 + 1);
  const std::uint32_t r1 = pcg32(seed + pair * 2 + 2);
  const float u1 = fmaxf((float(r0 >> 8) + 0.5f) * 0x1.0p-24f, 1e-7f);
  const float u2 = (float(r1 >> 8) + 0.5f) * 0x1.0p-24f;
  const float rad = sqrtf(-2.f * logf(u1));
  const float ang = 6.283185307179586f * u2;
  out[i0] = rad * cosf(ang);
  if (i0 + 1 < count) out[i0 + 1] = rad * sinf(ang);
}

__global__ void f32_to_bf16_roundtrip_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst_bf16,
                                             float* __restrict__ dst_f32, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const __nv_bfloat16 b = __float2bfloat16_rn(src[idx]);
  dst_bf16[idx] = b;
  if (dst_f32) dst_f32[idx] = __bfloat162float(b);
}

__global__ void build_hessian_weight_kernel(const __nv_bfloat16* __restrict__ x_rms_bf16,
                                            const __nv_bfloat16* __restrict__ smooth_bf16,
                                            float* __restrict__ hweight, int k, float gamma, float damping) {
  __shared__ double sh_sum[256];
  const int tid = threadIdx.x;
  const bool is_unit_gamma = fabsf(gamma - 1.f) < 1e-6f;
  double local_sum = 0.0;
  if (gamma > 0.f) {
    for (int col = tid; col < k; col += 256) {
      const double xr = fmax(double(__bfloat162float(x_rms_bf16[col])), 1e-5);
      const double sm = fmax(double(__bfloat162float(smooth_bf16[col])), 1e-5);
      const double ratio = xr / sm;
      const double h = is_unit_gamma ? (ratio * ratio) : pow(ratio, 2.0 * double(gamma));
      local_sum += h;
    }
  }
  sh_sum[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sh_sum[tid] += sh_sum[tid + s];
    __syncthreads();
  }
  const double mean_h = fmax(sh_sum[0] / double(k), 1e-30);
  const double inv_mean = 1.0 / mean_h;
  const double lam = fmax(double(damping), 1e-6);
  for (int col = tid; col < k; col += 256) {
    if (gamma <= 0.f) {
      hweight[col] = 1.f;
    } else {
      const double xr = fmax(double(__bfloat162float(x_rms_bf16[col])), 1e-5);
      const double sm = fmax(double(__bfloat162float(smooth_bf16[col])), 1e-5);
      const double ratio = xr / sm;
      const double h = is_unit_gamma ? (ratio * ratio) : pow(ratio, 2.0 * double(gamma));
      const float d_damp = static_cast<float>(sqrt(h * inv_mean + lam));
      hweight[col] = fminf(fmaxf(d_damp, 1e-2f), 1e3f);
    }
  }
}

__global__ void scale_cols_kernel(float* __restrict__ mat, const float* __restrict__ col_scale, int rows, int cols,
                                  bool invert) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const float s = col_scale[idx % std::size_t(cols)];
  mat[idx] = invert ? (mat[idx] / s) : (mat[idx] * s);
}

__global__ void factor_norms_kernel(const float* __restrict__ up, const float* __restrict__ dn, float* __restrict__ out,
                                    int n, int k, int rank) {
  const int r = blockIdx.x;
  if (r >= rank) return;
  double sum_up = 0.0, sum_dn = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const double v = double(up[std::size_t(i) * rank + r]);
    sum_up += v * v;
  }
  for (int c = threadIdx.x; c < k; c += blockDim.x) {
    const double v = double(dn[std::size_t(r) * k + c]);
    sum_dn += v * v;
  }
  __shared__ double sh_up[256], sh_dn[256];
  sh_up[threadIdx.x] = sum_up;
  sh_dn[threadIdx.x] = sum_dn;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh_up[threadIdx.x] += sh_up[threadIdx.x + s];
      sh_dn[threadIdx.x] += sh_dn[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double nu = std::sqrt(sh_up[0]);
    const double nd = std::sqrt(sh_dn[0]);
    float alpha = 1.f;
    if (nu > 1e-12 && nd > 1e-12) alpha = fminf(fmaxf(static_cast<float>(std::sqrt(nd / nu)), 1e-3f), 1e3f);
    out[r] = alpha;
  }
}

__global__ void apply_balance_up_kernel(float* __restrict__ up, const float* __restrict__ alpha, int n, int rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(n) * rank) return;
  up[idx] *= alpha[idx % std::size_t(rank)];
}

__global__ void apply_balance_dn_kernel(float* __restrict__ dn, const float* __restrict__ alpha, int rank, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rank) * k) return;
  dn[idx] /= alpha[idx / std::size_t(k)];
}

__global__ void weighted_mse_kernel(const float* __restrict__ res, const float* __restrict__ hweight, int n, int k,
                                    double* __restrict__ err_out) {
  const std::size_t total = std::size_t(n) * k;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  double acc = 0.0;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const double w = hweight ? double(hweight[idx % std::size_t(k)]) : 1.0;
    const double v = double(res[idx]) * w;
    acc += v * v;
  }
  __shared__ double sh[256];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(err_out, sh[0]);
}

template <int GroupSize>
__device__ __forceinline__ __half pick_group_scale(const float (&orig)[8], const float (&v)[8], const float (&hw)[8],
                                                   float clip_ratio, int lane_in_grp) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned grp_mask = detail::subgroup_mask<GroupSize>();
  constexpr int k_max_mask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= k_max_mask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(grp_mask, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(grp_mask, nmax, mask));
  }
  const float base_s = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f));
  if (clip_ratio > 0.f) return __float2half_rn(fminf(fmaxf(base_s * clip_ratio, 1e-7f), 65504.f));

  constexpr float k_clips[10] = {0.75f, 0.78f, 0.81f, 0.84f, 0.87f, 0.90f, 0.93f, 0.96f, 0.98f, 1.00f};
  float best_err = 3.402823466e+38f;
  __half best_s = __float2half_rn(fminf(fmaxf(base_s * 0.90f, 1e-7f), 65504.f));
#pragma unroll 1
  for (int ci = 0; ci < 10; ++ci) {
    const __half s_h = __float2half_rn(fminf(fmaxf(base_s * k_clips[ci], 1e-7f), 65504.f));
    const float s_f = __half2float(s_h);
    const float inv_s = 1.f / s_f;
    float dq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float q = fminf(fmaxf(rintf(v[j] * inv_s), -8.f), 7.f);
      dq[j] = q * s_f;
    }
    detail::walsh_hadamard<GroupSize>(dq, lane_in_grp);
    float err = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float diff = orig[j] - dq[j];
      err = fmaf(hw[j], diff * diff, err);
    }
#pragma unroll
    for (int mask = 1; mask <= k_max_mask; mask <<= 1) err += __shfl_xor_sync(grp_mask, err, mask);
    if (err < best_err) {
      best_err = err;
      best_s = s_h;
    }
  }
  return best_s;
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
    quantize_weighted_clip_kernel(float* __restrict__ residual, const float* __restrict__ hweight, int rows, int cols,
                                  float clip_ratio, bool update_residual, std::uint8_t* __restrict__ q_weight,
                                  __half* __restrict__ w_scale_nk) {
  constexpr int k_lanes_per_grp = GroupSize / 8;
  constexpr int k_grps_per_block = 256 / k_lanes_per_grp;
  const int groups = cols / GroupSize;
  const int grp_global = blockIdx.x * k_grps_per_block + (threadIdx.x / k_lanes_per_grp);
  if (grp_global >= rows * groups) return;
  const int row = grp_global / groups;
  const int g = grp_global % groups;
  const int tg = threadIdx.x & (k_lanes_per_grp - 1);
  const int col = g * GroupSize + tg * 8;

  float orig[8], v[8], hw[8];
  load_floats8(residual + std::size_t(row) * cols + col, orig);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = orig[j];
    const float h = hweight ? hweight[col + j] : 1.f;
    hw[j] = h * h;
  }
  detail::walsh_hadamard<GroupSize>(v, tg);
  const __half s_h = pick_group_scale<GroupSize>(orig, v, hw, clip_ratio, tg);
  const float s_f = __half2float(s_h);
  const float inv_s = 1.f / s_f;

  std::uint32_t packed = 0;
  float dq[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float qf = fminf(fmaxf(rintf(v[j] * inv_s), -8.f), 7.f);
    const int qi = __float2int_rn(qf);
    packed |= (static_cast<std::uint32_t>(qi) & 0xFu) << (4 * j);
    dq[j] = qf * s_f;
  }
  *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (tg == 0) w_scale_nk[std::size_t(row) * groups + g] = s_h;

  if (update_residual) {
    detail::walsh_hadamard<GroupSize>(dq, tg);
    float* dst = residual + std::size_t(row) * cols + col;
    reinterpret_cast<float4*>(dst)[0] = make_float4(orig[0] - dq[0], orig[1] - dq[1], orig[2] - dq[2], orig[3] - dq[3]);
    reinterpret_cast<float4*>(dst)[1] = make_float4(orig[4] - dq[4], orig[5] - dq[5], orig[6] - dq[6], orig[7] - dq[7]);
  }
}

__global__ void __launch_bounds__(256)
    build_hinv_diag256_kernel(const float* __restrict__ hweight, double* __restrict__ work_f64,
                              float* __restrict__ hinv_f32, int groups) {
  const int g = blockIdx.x;
  if (g >= groups) return;
  const int tid = threadIdx.x;

  __shared__ double s_u[256];
  __shared__ double s_row[256];

  const double d = hweight ? double(hweight[g * 256 + tid]) : 1.0;
  s_u[tid] = 1.0 / fmax(d * d, 1e-12);
  __syncthreads();

  for (int shift = 0; shift < 8; ++shift) {
    const int stride = 1 << shift;
    if ((tid & stride) == 0) {
      const double a = s_u[tid];
      const double b = s_u[tid | stride];
      s_u[tid] = a + b;
      s_u[tid | stride] = a - b;
    }
    __syncthreads();
  }
  s_u[tid] *= (1.0 / 256.0);
  __syncthreads();

  double* m = work_f64 + std::size_t(g) * 65536;
  const double ridge = 1e-9 * fmax(s_u[0], 1e-12);
  for (int r = 0; r < 256; ++r) {
    double val = (tid >= r) ? s_u[r ^ tid] : 0.0;
    if (tid == r) val += ridge;
    m[r * 256 + tid] = val;
  }
  __syncthreads();

  for (int i = 0; i < 256; ++i) {
    if (tid == 0) {
      const double diag = m[i * 256 + i];
      s_row[i] = (diag > 1e-30) ? sqrt(diag) : 1e-15;
    }
    __syncthreads();
    const double piv = s_row[i];
    const double inv_piv = 1.0 / piv;
    if (tid > i) {
      const double val = m[i * 256 + tid] * inv_piv;
      s_row[tid] = val;
      m[i * 256 + tid] = val;
    } else if (tid == i) {
      m[i * 256 + i] = piv;
    }
    __syncthreads();
    if (tid > i) {
      const double uj = s_row[tid];
      for (int r = i + 1; r <= tid; ++r) m[r * 256 + tid] -= s_row[r] * uj;
    }
    __syncthreads();
  }

  float* out = hinv_f32 + std::size_t(g) * 65536;
  for (int r = 0; r < 256; ++r) out[r * 256 + tid] = static_cast<float>(m[r * 256 + tid]);
}

__global__ void __launch_bounds__(256, 2)
    gptq_group256_kernel(float* __restrict__ residual, const float* __restrict__ hweight,
                         const float* __restrict__ hinv_f32, int rows, int cols, float clip_ratio,
                         bool update_residual, std::uint8_t* __restrict__ q_weight, __half* __restrict__ w_scale_nk) {
  const int row0 = blockIdx.x * k_gptq_rows_per_cta;
  const int g = blockIdx.y;
  const int groups = cols / 256;
  if (row0 >= rows || g >= groups) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm_w[k_gptq_rows_per_cta][257];
  __shared__ std::int8_t sm_q[k_gptq_rows_per_cta][256];
  __shared__ float sm_s[k_gptq_rows_per_cta];
  __shared__ float sm_inv_s[k_gptq_rows_per_cta];
  __shared__ float sm_err[k_gptq_rows_per_cta];
  __shared__ float sm_hw[256];

  const float h_val = hweight ? hweight[g * 256 + tid] : 1.f;
  sm_hw[tid] = h_val * h_val;
  __syncthreads();

  float hw[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) hw[j] = sm_hw[lane * 8 + j];

#pragma unroll 1
  for (int ri = 0; ri < 2; ++ri) {
    const int r_local = wid * 2 + ri;
    const int row = row0 + r_local;
    if (row < rows) {
      float orig[8], v[8];
      load_floats8(residual + std::size_t(row) * cols + g * 256 + lane * 8, orig);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = orig[j];
      detail::walsh_hadamard<256>(v, lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) sm_w[r_local][lane * 8 + j] = v[j];
      const __half s_h = pick_group_scale<256>(orig, v, hw, clip_ratio, lane);
      if (lane == 0) {
        w_scale_nk[std::size_t(row) * groups + g] = s_h;
        const float s_f = __half2float(s_h);
        sm_s[r_local] = s_f;
        sm_inv_s[r_local] = 1.f / s_f;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) sm_w[r_local][lane * 8 + j] = 0.f;
      if (lane == 0) {
        sm_s[r_local] = 1.f;
        sm_inv_s[r_local] = 1.f;
      }
    }
  }
  __syncthreads();

  float w[k_gptq_rows_per_cta];
#pragma unroll
  for (int r = 0; r < k_gptq_rows_per_cta; ++r) w[r] = sm_w[r][tid];

  const float* u_g = hinv_f32 + std::size_t(g) * 65536;
  const float inv_u_diag = 1.f / fmaxf(u_g[tid * 256 + tid], 1e-12f);

#pragma unroll 1
  for (int step = 0; step < 256; ++step) {
    if (tid == step) {
#pragma unroll
      for (int r = 0; r < k_gptq_rows_per_cta; ++r) {
        const float qf = fminf(fmaxf(rintf(w[r] * sm_inv_s[r]), -8.f), 7.f);
        const float dq = qf * sm_s[r];
        sm_q[r][step] = static_cast<std::int8_t>(__float2int_rn(qf));
        sm_err[r] = (w[r] - dq) * inv_u_diag;
      }
    }
    __syncthreads();
    if (tid > step) {
      const float u_val = u_g[step * 256 + tid];
#pragma unroll
      for (int r = 0; r < k_gptq_rows_per_cta; ++r) w[r] = fmaf(-sm_err[r], u_val, w[r]);
    }
    __syncthreads();
  }

#pragma unroll 1
  for (int ri = 0; ri < 2; ++ri) {
    const int r_local = wid * 2 + ri;
    const int row = row0 + r_local;
    if (row >= rows) continue;
    const float s_f = sm_s[r_local];
    std::uint32_t packed = 0;
    float dq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int qi = static_cast<int>(sm_q[r_local][lane * 8 + j]);
      packed |= (static_cast<std::uint32_t>(qi) & 0xFu) << (4 * j);
      dq[j] = float(qi) * s_f;
    }
    *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + (g * 256 + lane * 8) / 2) = packed;
    if (update_residual) {
      detail::walsh_hadamard<256>(dq, lane);
      float* dst = residual + std::size_t(row) * cols + g * 256 + lane * 8;
      float orig[8];
      load_floats8(dst, orig);
      reinterpret_cast<float4*>(dst)[0] = make_float4(orig[0] - dq[0], orig[1] - dq[1], orig[2] - dq[2], orig[3] - dq[3]);
      reinterpret_cast<float4*>(dst)[1] = make_float4(orig[4] - dq[4], orig[5] - dq[5], orig[6] - dq[6], orig[7] - dq[7]);
    }
  }
}

void launch_weighted_clip_quant(float* residual, const float* hweight, int rows, int cols, int group_size,
                                float clip_ratio, bool update_residual, std::uint8_t* q_weight, __half* w_scale_nk,
                                cudaStream_t stream) {
  const int groups = cols / group_size;
  const int grps_per_block = 256 / (group_size / 8);
  const int grid = blocks_for(rows * groups, grps_per_block);
  if (group_size == 256)
    quantize_weighted_clip_kernel<256><<<grid, 256, 0, stream>>>(residual, hweight, rows, cols, clip_ratio,
                                                                 update_residual, q_weight, w_scale_nk);
  else if (group_size == 128)
    quantize_weighted_clip_kernel<128><<<grid, 256, 0, stream>>>(residual, hweight, rows, cols, clip_ratio,
                                                                 update_residual, q_weight, w_scale_nk);
  else if (group_size == 64)
    quantize_weighted_clip_kernel<64><<<grid, 256, 0, stream>>>(residual, hweight, rows, cols, clip_ratio,
                                                                update_residual, q_weight, w_scale_nk);
  else
    throw std::runtime_error("calibrate_int4: unsupported group_size " + std::to_string(group_size));
  CUDA_CHECK(cudaGetLastError());
}

}

CalibrateOptions default_calibrate_options() {
  static const CalibrateOptions cfg = [] {
    CalibrateOptions c;
    c.rank = env::integer_or("H3_HSVD_RANK", default_rank);
    c.boundary_rank = env::integer_or("H3_HSVD_BOUNDARY_RANK", c.rank);
    c.boundary_blocks = env::integer_or("H3_HSVD_BOUNDARY_BLOCKS", 4);
    c.group_size = env::integer_or("H3_HSVD_GROUP", default_group_size);
    c.gamma = env::floating_or("H3_HSVD_GAMMA", 1.0f);
    c.iters = env::integer_or("H3_HSVD_ITERS", 3);
    c.damping = env::floating_or("H3_HSVD_DAMPING", 0.01f);
    c.clip_w = env::floating_or("H3_HSVD_CLIP", 0.0f);
    if (const auto dg = env::flag("H3_HSVD_DIAG_GPTQ"); dg.has_value()) c.diag_gptq = *dg;
    c.alpha = env::floating_or("H3_HSVD_ALPHA", 0.5f);
    const std::string hdir = env::str("H3_HSVD_HESSIANS");
    if (!hdir.empty()) c.hessians_dir = hdir;
    return c;
  }();
  return cfg;
}

int calibration_group_size() { return default_calibrate_options().group_size; }

int calibration_rank_for_block(int block_idx, int total_blocks) {
  const CalibrateOptions cfg = default_calibrate_options();
  if (cfg.boundary_rank != cfg.rank &&
      (block_idx < cfg.boundary_blocks || block_idx >= total_blocks - cfg.boundary_blocks))
    return cfg.boundary_rank;
  return cfg.rank;
}

float calibration_clip_w() { return default_calibrate_options().clip_w; }

std::string compute_cache_key(const CacheKeyInputs& in, std::string_view tag_override,
                              const CalibrateOptions* opts_override) {
  Sha256 sha;
  if (!tag_override.empty()) {
    sha.update_str(tag_override);
  } else {
    const CalibrateOptions cfg = opts_override ? *opts_override : default_calibrate_options();
    sha.update_str(std::format(
        "h3_hsvdquant_w4a4_v4|rmid={}|rbnd={}|bblk={}|gamma={:.3f}|damp={:.4f}|iters={}|clip={:.3f}|dgptq={}|"
        "group={}|hadamard=walsh|alpha={:.3f}|stat=rms|",
        cfg.rank, cfg.boundary_rank, cfg.boundary_blocks, cfg.gamma, cfg.damping, cfg.iters, cfg.clip_w,
        cfg.diag_gptq ? 1 : 0, cfg.group_size, cfg.alpha));
    if (!cfg.hessians_dir.empty()) {
      sha.update_str("|hessians=");
      const std::filesystem::path manifest = cfg.hessians_dir / "manifest.json";
      if (std::filesystem::exists(manifest)) hash_file_full(sha, manifest);
      else sha.update_str(cfg.hessians_dir.string());
    }
  }
  hash_file_head_tail(sha, in.checkpoint);

  for (const auto& e : in.fold_loras) {
    sha.update_str("|lora=");
    if (!e.path.empty() && std::filesystem::exists(e.path)) {
      hash_file_head_tail(sha, e.path);
      sha.update_str(std::format(":{:.6f}", e.strength));
    } else {
      sha.update_str(std::format("{}:{:.6f}:{}", e.name, e.strength, e.size));
    }
  }
  if (!in.adapter_overlay.empty()) {
    sha.update_str("|overlay=");
    hash_file_head_tail(sha, in.adapter_overlay);
  }
  sha.update_str("|act_scales=");
  hash_file_full(sha, in.act_scales);
  return sha.hex16();
}

std::filesystem::path default_cache_path(std::string_view key, std::string_view subdir) {
  std::filesystem::path root = parse::default_cache_dir();
  if (root.empty()) root = std::filesystem::temp_directory_path() / "h3";
  return root / subdir / (std::string(key) + ".safetensors");
}

std::filesystem::path find_act_scales(const std::filesystem::path& preferred) {
  std::vector<std::filesystem::path> cands;
  if (!preferred.empty()) cands.push_back(preferred);
  std::error_code ec;
  if (const std::filesystem::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"assets/h3-act-scales.safetensors", "../assets/h3-act-scales.safetensors",
                            "../../assets/h3-act-scales.safetensors", "../../../assets/h3-act-scales.safetensors"})
      cands.push_back(dir / rel);
  }
#ifdef H3_ASSETS_DIR
  cands.push_back(std::filesystem::path(H3_ASSETS_DIR) / "h3-act-scales.safetensors");
#endif
  cands.emplace_back("native/assets/h3-act-scales.safetensors");
  cands.emplace_back("assets/h3-act-scales.safetensors");
  for (const auto& p : cands)
    if (std::filesystem::is_regular_file(p, ec)) return p;
  throw std::runtime_error("w4a4 auto-calibration requires h3-act-scales.safetensors (not found)");
}

struct Calibrator::SvdScratch {
  int n = 0, k = 0, rank = 0, q = 0;
  bool use_hessian = false;
  float* d_gram = nullptr;
  float* d_u_sc = nullptr;
  float* d_v_sc = nullptr;
  std::vector<float> h_gram, h_t;
  std::vector<double> a_f64, v_f64, evals;
};

Calibrator::Calibrator(int max_n, int max_k, int rank, CalibrateOptions opts)
    : opts_(std::move(opts)),
      max_n_(max_n),
      max_k_(max_k),
      rank_(rank),
      q_(std::min(rank + k_svd_oversample, std::min(max_n, max_k))) {
  const int max_nk = std::max(max_n_, max_k_);
  const int max_groups_256 = std::max(1, max_k_ / 256);
  const std::size_t hinv_f64_bytes = std::size_t(max_groups_256) * 256 * 256 * sizeof(double);
  blas_ws_bytes_ = std::max<std::size_t>(32ull << 20, hinv_f64_bytes);
  const bool need_best = opts_.iters > 1;
  auto layout = [&](Bump& b) {
    d_r_ = b.alloc<float>(std::size_t(max_nk) * q_);
    d_y_ = b.alloc<float>(std::size_t(max_n_) * q_);
    d_q_ = b.alloc<float>(std::size_t(max_n_) * q_);
    d_z_ = b.alloc<float>(std::size_t(max_k_) * q_);
    d_b_ = b.alloc<float>(std::size_t(q_) * max_k_);
    d_small_ = b.alloc<float>(std::size_t(q_ * q_ + q_ * rank_ + rank_ * q_));
    d_up_f32_ = b.alloc<float>(std::size_t(max_n_) * rank_);
    d_dn_f32_ = b.alloc<float>(std::size_t(rank_) * max_k_);
    d_wrms_ = b.alloc<float>(std::size_t(max_k_));
    d_hweight_ = b.alloc<float>(std::size_t(max_k_));
    d_rnorm_ = b.alloc<float>(std::size_t(rank_));
    d_hinv_f32_ = b.alloc<float>(std::size_t(max_groups_256) * 256 * 256);
    d_err_ = b.alloc<double>(1);
    d_wscale_nk_ = b.alloc<__half>(std::size_t(max_n_) * (max_k_ / 64));
    d_dn_raw_ = b.alloc<__nv_bfloat16>(std::size_t(rank_) * max_k_);
    if (need_best) {
      d_best_qw_ = b.alloc<std::uint8_t>(std::size_t(max_n_) * (max_k_ / 2));
      d_best_ws_ = b.alloc<__half>(std::size_t(max_n_) * (max_k_ / 64));
      d_best_up_ = b.alloc<__nv_bfloat16>(std::size_t(max_n_) * rank_);
      d_best_dn_ = b.alloc<__nv_bfloat16>(std::size_t(rank_) * max_k_);
    }
    d_blas_ws_ = b.alloc<std::byte>(blas_ws_bytes_);
  };
  Bump measure = Bump::measure();
  layout(measure);
  scratch_.resize(measure.bytes());
  Bump bump = Bump::over(scratch_.at(0), scratch_.capacity());
  layout(bump);
}

void Calibrator::orthonormalize(const float* m_in, int rows, float* q_out, SvdScratch& s, cudaStream_t stream) {
  const int q = s.q;
  sgemm_rm(true, false, q, q, rows, 1.f, m_in, q, m_in, q, 0.f, s.d_gram, q, false, d_blas_ws_, blas_ws_bytes_, stream);
  CUDA_CHECK(cudaMemcpyAsync(s.h_gram.data(), s.d_gram, std::size_t(q) * q * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (int i = 0; i < q; ++i)
    for (int j = 0; j < q; ++j)
      s.a_f64[std::size_t(i) * q + j] =
          0.5 * (double(s.h_gram[std::size_t(i) * q + j]) + double(s.h_gram[std::size_t(j) * q + i]));

  if (cholesky_inv_upper_f64(s.a_f64, s.v_f64, q)) {
    for (std::size_t i = 0; i < std::size_t(q) * q; ++i) s.h_t[i] = static_cast<float>(s.v_f64[i]);
  } else {
    jacobi_sym_f64(s.a_f64, s.v_f64, s.evals, q);
    double max_ev = 0.0;
    for (double ev : s.evals) max_ev = std::max(max_ev, ev);
    const double cutoff = std::max(max_ev * 1e-12, 1e-30);
    for (int i = 0; i < q; ++i) {
      for (int j = 0; j < q; ++j) {
        const double inv = s.evals[j] > cutoff ? (1.0 / std::sqrt(s.evals[j])) : 0.0;
        s.h_t[std::size_t(i) * q + j] = static_cast<float>(s.v_f64[std::size_t(i) * q + j] * inv);
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(s.d_gram, s.h_t.data(), std::size_t(q) * q * sizeof(float), cudaMemcpyHostToDevice, stream));
  sgemm_rm(false, false, rows, q, q, 1.f, m_in, q, s.d_gram, q, 0.f, q_out, q, false, d_blas_ws_, blas_ws_bytes_, stream);
}

void Calibrator::run_randomized_svd(float* w_fp32, __nv_bfloat16* up_dev, int layer_idx, int niter,
                                    std::uint64_t seed_salt, SvdScratch& s, cudaStream_t stream) {
  const int n = s.n, k = s.k, rank = s.rank, q = s.q;
  if (s.use_hessian) {
    scale_cols_kernel<<<blocks_for(std::size_t(n) * k, 256), 256, 0, stream>>>(w_fp32, d_hweight_, n, k, false);
    CUDA_CHECK(cudaGetLastError());
  }
  const std::size_t count = std::size_t(k) * q;
  fill_gaussian_kernel<<<blocks_for((count + 1) / 2, 256), 256, 0, stream>>>(
      d_r_, count, 0x9e3779b97f4a7c15ull * std::uint64_t(layer_idx + 1) + seed_salt);
  CUDA_CHECK(cudaGetLastError());

  sgemm_rm(false, false, n, q, k, 1.f, w_fp32, k, d_r_, q, 0.f, d_y_, q, true, d_blas_ws_, blas_ws_bytes_, stream);
  orthonormalize(d_y_, n, d_q_, s, stream);
  for (int it = 0; it < niter; ++it) {
    sgemm_rm(true, false, k, q, n, 1.f, w_fp32, k, d_q_, q, 0.f, d_z_, q, true, d_blas_ws_, blas_ws_bytes_, stream);
    orthonormalize(d_z_, k, d_r_, s, stream);
    sgemm_rm(false, false, n, q, k, 1.f, w_fp32, k, d_r_, q, 0.f, d_y_, q, true, d_blas_ws_, blas_ws_bytes_, stream);
    orthonormalize(d_y_, n, d_q_, s, stream);
  }
  orthonormalize(d_q_, n, d_y_, s, stream);
  std::swap(d_q_, d_y_);

  sgemm_rm(true, false, q, k, n, 1.f, d_q_, q, w_fp32, k, 0.f, d_b_, k, false, d_blas_ws_, blas_ws_bytes_, stream);
  sgemm_rm(false, true, q, q, k, 1.f, d_b_, k, d_b_, k, 0.f, s.d_gram, q, false, d_blas_ws_, blas_ws_bytes_, stream);
  CUDA_CHECK(cudaMemcpyAsync(s.h_gram.data(), s.d_gram, std::size_t(q) * q * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  for (int i = 0; i < q; ++i)
    for (int j = 0; j < q; ++j)
      s.a_f64[std::size_t(i) * q + j] =
          0.5 * (double(s.h_gram[std::size_t(i) * q + j]) + double(s.h_gram[std::size_t(j) * q + i]));
  jacobi_sym_f64(s.a_f64, s.v_f64, s.evals, q);

  std::vector<int> order(q);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int i, int j) { return s.evals[i] > s.evals[j]; });

  const double max_sv = std::sqrt(std::max(s.evals[order[0]], 0.0));
  const double sv_cutoff = std::max(max_sv * 1e-6, 1e-12);
  std::vector<float> h_u_sc(std::size_t(q) * rank), h_v_sc(std::size_t(rank) * q);
  for (int r = 0; r < rank; ++r) {
    const int idx = order[r];
    const double sv = std::sqrt(std::max(s.evals[idx], 0.0));
    const double sq = sv > sv_cutoff ? std::sqrt(sv) : 0.0;
    const double inv_sq = sv > sv_cutoff ? (1.0 / sq) : 0.0;
    for (int j = 0; j < q; ++j) {
      h_u_sc[std::size_t(j) * rank + r] = static_cast<float>(s.v_f64[std::size_t(j) * q + idx] * sq);
      h_v_sc[std::size_t(r) * q + j] = static_cast<float>(s.v_f64[std::size_t(j) * q + idx] * inv_sq);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(s.d_u_sc, h_u_sc.data(), h_u_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(s.d_v_sc, h_v_sc.data(), h_v_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  sgemm_rm(false, false, n, rank, q, 1.f, d_q_, q, s.d_u_sc, rank, 0.f, d_up_f32_, rank, false, d_blas_ws_,
           blas_ws_bytes_, stream);
  sgemm_rm(false, false, rank, k, q, 1.f, s.d_v_sc, q, d_b_, k, 0.f, d_dn_f32_, k, false, d_blas_ws_, blas_ws_bytes_,
           stream);

  if (s.use_hessian) {
    scale_cols_kernel<<<blocks_for(std::size_t(n) * k, 256), 256, 0, stream>>>(w_fp32, d_hweight_, n, k, true);
    scale_cols_kernel<<<blocks_for(std::size_t(rank) * k, 256), 256, 0, stream>>>(d_dn_f32_, d_hweight_, rank, k, true);
    factor_norms_kernel<<<rank, 256, 0, stream>>>(d_up_f32_, d_dn_f32_, d_rnorm_, n, k, rank);
    apply_balance_up_kernel<<<blocks_for(std::size_t(n) * rank, 256), 256, 0, stream>>>(d_up_f32_, d_rnorm_, n, rank);
    apply_balance_dn_kernel<<<blocks_for(std::size_t(rank) * k, 256), 256, 0, stream>>>(d_dn_f32_, d_rnorm_, rank, k);
  }

  f32_to_bf16_roundtrip_kernel<<<blocks_for(std::size_t(n) * rank, 256), 256, 0, stream>>>(
      d_up_f32_, up_dev, d_up_f32_, std::size_t(n) * rank);
  f32_to_bf16_roundtrip_kernel<<<blocks_for(std::size_t(rank) * k, 256), 256, 0, stream>>>(
      d_dn_f32_, d_dn_raw_, d_dn_f32_, std::size_t(rank) * k);
  CUDA_CHECK(cudaGetLastError());
}

double Calibrator::compute_weighted_mse(const float* res_fp32, const float* hweight, int n, int k,
                                        cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(d_err_, 0, sizeof(double), stream));
  const int grid = std::min<int>(blocks_for(std::size_t(n) * k, 256), 1024);
  weighted_mse_kernel<<<grid, 256, 0, stream>>>(res_fp32, hweight, n, k, d_err_);
  CUDA_CHECK(cudaGetLastError());
  double h_err = 0.0;
  CUDA_CHECK(cudaMemcpyAsync(&h_err, d_err_, sizeof(double), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return h_err;
}

Calibrator::RawDeviceOut Calibrator::calibrate_layer(float* w_fp32, const __nv_bfloat16* x_rms_bf16, int n, int k,
                                                     int layer_idx, const Weight& heap_out, cudaStream_t stream) {
  const int rank = heap_out.rank > 0 ? heap_out.rank : rank_;
  if (rank > rank_) throw std::runtime_error("calibrate_int4: layer rank exceeds calibrator max rank");
  if (n > max_n_ || k > max_k_) throw std::runtime_error("calibrate_int4: layer shape exceeds calibrator max dims");
  const int grp = heap_out.group_size > 0 ? heap_out.group_size : opts_.group_size;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error("calibrate_int4: unsupported group_size " + std::to_string(grp));
  if (k % grp != 0) throw std::runtime_error("calibrate_int4: k not divisible by group_size");
  const int q = std::min(rank + k_svd_oversample, std::min(n, k));

  auto* smooth_dev = const_cast<__nv_bfloat16*>(heap_out.smooth_scale);
  col_rms_kernel<<<blocks_for(k, 256), 256, 0, stream>>>(w_fp32, d_wrms_, n, k);
  build_smooth_kernel<<<blocks_for(k, 256), 256, 0, stream>>>(x_rms_bf16, d_wrms_, smooth_dev, k, opts_.alpha);
  apply_smooth_weight_kernel<<<blocks_for(std::size_t(n) * k, 256), 256, 0, stream>>>(w_fp32, smooth_dev, n, k);
  const bool use_hessian = opts_.gamma > 0.f;
  const float* hweight_ptr = nullptr;
  if (use_hessian) {
    build_hessian_weight_kernel<<<1, 256, 0, stream>>>(x_rms_bf16, smooth_dev, d_hweight_, k, opts_.gamma,
                                                       opts_.damping);
    hweight_ptr = d_hweight_;
  }
  CUDA_CHECK(cudaGetLastError());

  const bool use_diag_gptq = opts_.diag_gptq && use_hessian && grp == 256;
  if (use_diag_gptq) {
    const int groups = k / 256;
    build_hinv_diag256_kernel<<<groups, 256, 0, stream>>>(d_hweight_, static_cast<double*>(d_blas_ws_), d_hinv_f32_,
                                                          groups);
    CUDA_CHECK(cudaGetLastError());
  }

  SvdScratch s{.n = n,
               .k = k,
               .rank = rank,
               .q = q,
               .use_hessian = use_hessian,
               .d_gram = d_small_,
               .d_u_sc = d_small_ + q * q,
               .d_v_sc = d_small_ + q * q + q * rank,
               .h_gram = std::vector<float>(std::size_t(q) * q),
               .h_t = std::vector<float>(std::size_t(q) * q),
               .a_f64 = std::vector<double>(std::size_t(q) * q)};
  auto* up_dev = const_cast<__nv_bfloat16*>(heap_out.lora_up);
  auto* qw_dev = static_cast<std::uint8_t*>(heap_out.codes);

  auto quantize_step = [&](bool update_residual) {
    if (use_diag_gptq) {
      const dim3 grid(blocks_for(n, k_gptq_rows_per_cta), k / 256);
      gptq_group256_kernel<<<grid, 256, 0, stream>>>(w_fp32, hweight_ptr, d_hinv_f32_, n, k, opts_.clip_w,
                                                     update_residual, qw_dev, d_wscale_nk_);
      CUDA_CHECK(cudaGetLastError());
    } else {
      launch_weighted_clip_quant(w_fp32, hweight_ptr, n, k, grp, opts_.clip_w, update_residual, qw_dev, d_wscale_nk_,
                                 stream);
    }
  };

  last_iter_errors_.clear();
  last_best_error_ = 0.0;

  run_randomized_svd(w_fp32, up_dev, layer_idx, k_svd_niter, 0, s, stream);
  sgemm_rm(false, false, n, k, rank, -1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
           blas_ws_bytes_, stream);

  if (opts_.iters <= 0) {
    quantize_step(false);
  } else {
    const std::size_t qw_bytes = std::size_t(n) * (k / 2);
    const std::size_t ws_bytes = std::size_t(n) * (k / grp) * sizeof(__half);
    const std::size_t up_bytes = std::size_t(n) * rank * sizeof(__nv_bfloat16);
    const std::size_t dn_bytes = std::size_t(rank) * k * sizeof(__nv_bfloat16);
    double best_err = std::numeric_limits<double>::infinity();
    int best_iter = -1;

    for (int t = 0; t < opts_.iters; ++t) {
      quantize_step(true);
      sgemm_rm(false, false, n, k, rank, 1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
               blas_ws_bytes_, stream);
      run_randomized_svd(w_fp32, up_dev, layer_idx, k_svd_niter, std::uint64_t(t + 1) * 0x517cc1b727220a95ull, s,
                         stream);
      sgemm_rm(false, false, n, k, rank, -1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
               blas_ws_bytes_, stream);

      const double iter_err = compute_weighted_mse(w_fp32, hweight_ptr, n, k, stream);
      last_iter_errors_.push_back(iter_err);
      if (iter_err < best_err) {
        best_err = iter_err;
        best_iter = t;
        if (opts_.iters > 1) {
          CUDA_CHECK(cudaMemcpyAsync(d_best_qw_, qw_dev, qw_bytes, cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_best_ws_, d_wscale_nk_, ws_bytes, cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_best_up_, up_dev, up_bytes, cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_best_dn_, d_dn_raw_, dn_bytes, cudaMemcpyDeviceToDevice, stream));
        }
      }
      if (t + 1 < opts_.iters) add_dequant_residual_weight(w_fp32, n, k, qw_dev, d_wscale_nk_, stream, grp);
    }

    last_best_error_ = best_err;
    if (opts_.iters > 1 && best_iter >= 0 && best_iter != opts_.iters - 1) {
      CUDA_CHECK(cudaMemcpyAsync(qw_dev, d_best_qw_, qw_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_wscale_nk_, d_best_ws_, ws_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(up_dev, d_best_up_, up_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_dn_raw_, d_best_dn_, dn_bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }

  prepare_weight(d_wscale_nk_, d_dn_raw_, smooth_dev, heap_out, stream);
  return RawDeviceOut{.q_weight = qw_dev,
                      .w_scale_nk = d_wscale_nk_,
                      .lora_up = up_dev,
                      .lora_down_raw = d_dn_raw_,
                      .smooth_scale = smooth_dev};
}

}

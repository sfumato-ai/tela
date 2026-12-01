#include "kernels/linear/calibrate_int4.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/linear/blas.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace h3::linear::int4 {
namespace {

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
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, 0);
    for (int i = 0; i < 8; ++i) {
      out[2 * i] = kHex[d[i] >> 4];
      out[2 * i + 1] = kHex[d[i] & 0xF];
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
  constexpr std::size_t kChunk = 65536;
  std::vector<char> buf(std::min<std::size_t>(sz, kChunk));
  if (!buf.empty()) {
    f.seekg(0, std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(buf.size())))
      throw std::runtime_error("calibrate_int4: read failed on " + path.string());
    sha.update(buf.data(), buf.size());
  }
  if (sz > kChunk) {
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
  for (int i = 0; i < q; ++i) v[i * q + i] = 1.0;

  double diag_scale = 0.0;
  for (int i = 0; i < q; ++i) diag_scale = std::max(diag_scale, std::fabs(a[i * q + i]));
  const double tol = std::max(diag_scale * 1e-13, 1e-30);

  for (int sweep = 0; sweep < 20; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < q - 1; ++p) {
      for (int r = p + 1; r < q; ++r) {
        const double apr = a[p * q + r];
        const double aabs = std::fabs(apr);
        max_off = std::max(max_off, aabs);
        if (aabs <= tol) continue;

        const double app = a[p * q + p];
        const double arr = a[r * q + r];
        const double tau = (arr - app) / (2.0 * apr);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        for (int k = 0; k < q; ++k) {
          if (k == p || k == r) continue;
          const double akp = a[k * q + p];
          const double akr = a[k * q + r];
          const double nkp = c * akp - s * akr;
          const double nkr = s * akp + c * akr;
          a[k * q + p] = a[p * q + k] = nkp;
          a[k * q + r] = a[r * q + k] = nkr;
        }
        a[p * q + p] = c * c * app - 2.0 * s * c * apr + s * s * arr;
        a[r * q + r] = s * s * app + 2.0 * s * c * apr + c * c * arr;
        a[p * q + r] = a[r * q + p] = 0.0;

        for (int k = 0; k < q; ++k) {
          const double vkp = v[k * q + p];
          const double vkr = v[k * q + r];
          v[k * q + p] = c * vkp - s * vkr;
          v[k * q + r] = s * vkp + c * vkr;
        }
      }
    }
    if (max_off <= tol) break;
  }
  evals.resize(q);
  for (int i = 0; i < q; ++i) evals[i] = a[i * q + i];
}

void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
              int ldb, float beta, float* c, int ldc, bool fast_tf32, void* ws, std::size_t ws_bytes,
              cudaStream_t stream) {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  auto cleanup = [&] {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
  };

  try {
    const cublasComputeType_t compute = fast_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    check_blas(cublasLtMatmulDescCreate(&op, compute, CUDA_R_32F), "sgemm_rm desc");
    const cublasOperation_t op_a_cm = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b_cm = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    check_blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_cm, sizeof(op_a_cm)), "TRANSA");
    check_blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_cm, sizeof(op_b_cm)), "TRANSB");

    const int b_cm_rows = trans_b ? k : n;
    const int b_cm_cols = trans_b ? n : k;
    const int a_cm_rows = trans_a ? m : k;
    const int a_cm_cols = trans_a ? k : m;
    check_blas(cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, b_cm_rows, b_cm_cols, ldb), "layout B");
    check_blas(cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, a_cm_rows, a_cm_cols, lda), "layout A");
    check_blas(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, m, ldc), "layout C");

    check_blas(cublasLtMatmulPreferenceCreate(&pref), "pref");
    if (ws && ws_bytes > 0)
      check_blas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                      sizeof(ws_bytes)),
                 "pref ws");

    cublasLtMatmulHeuristicResult_t pick{};
    int found = 0;
    check_blas(cublasLtMatmulAlgoGetHeuristic(blas_handle(), op, la, lb, lc, lc, pref, 1, &pick, &found), "heuristic");
    if (found == 0) throw std::runtime_error("calibrate_int4: cuBLASLt found no sgemm_rm algo");
    check_blas(cublasLtMatmul(blas_handle(), op, &alpha, b, la, a, lb, &beta, c, lc, c, lc, &pick.algo, ws, ws_bytes,
                              stream),
               "sgemm_rm matmul");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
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
                                    __nv_bfloat16* __restrict__ smooth_bf16, int k) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  const float xr = fmaxf(__bfloat162float(x_rms_bf16[col]), 1e-5f);
  const float wr = fmaxf(w_rms[col], 1e-5f);
  const float sm = fminf(fmaxf(sqrtf(xr) / sqrtf(wr), 1e-3f), 1e3f);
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

struct HsvdConfig {
  int mid_rank = default_rank;
  int boundary_rank = default_rank;
  int boundary_blocks = 4;
  float gamma = 0.f;
  int iters = 0;
  float clip_w = 0.90f;
  int grp = group_size;
};

HsvdConfig hsvd_config() {
  HsvdConfig cfg;
  auto env_int = [](const char* name, int def) {
    if (const char* v = std::getenv(name); v && *v) return std::atoi(v);
    return def;
  };
  auto env_flt = [](const char* name, float def) {
    if (const char* v = std::getenv(name); v && *v) return std::strtof(v, nullptr);
    return def;
  };
  cfg.mid_rank = env_int("H3_HSVD_RANK", default_rank);
  cfg.boundary_rank = env_int("H3_HSVD_BOUNDARY_RANK", cfg.mid_rank);
  cfg.boundary_blocks = env_int("H3_HSVD_BOUNDARY_BLOCKS", 4);
  cfg.gamma = env_flt("H3_HSVD_GAMMA", 0.f);
  cfg.iters = env_int("H3_HSVD_ITERS", 0);
  cfg.clip_w = env_flt("H3_HSVD_CLIP", 0.90f);
  cfg.grp = env_int("H3_HSVD_GROUP", group_size);
  return cfg;
}

__global__ void build_hessian_weight_kernel(const __nv_bfloat16* __restrict__ x_rms_bf16,
                                            const __nv_bfloat16* __restrict__ smooth_bf16,
                                            float* __restrict__ hweight, int k, float gamma) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= k) return;
  const float xr = fmaxf(__bfloat162float(x_rms_bf16[col]), 1e-5f);
  const float sm = fmaxf(__bfloat162float(smooth_bf16[col]), 1e-5f);
  const float d = xr / sm;
  const float w = (gamma > 0.f) ? powf(d, gamma) : 1.f;
  hweight[col] = fminf(fmaxf(w, 1e-3f), 1e3f);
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

}

int calibration_group_size() { return hsvd_config().grp; }

int calibration_rank_for_block(int block_idx, int total_blocks) {
  const HsvdConfig cfg = hsvd_config();
  if (cfg.boundary_rank != cfg.mid_rank &&
      (block_idx < cfg.boundary_blocks || block_idx >= total_blocks - cfg.boundary_blocks))
    return cfg.boundary_rank;
  return cfg.mid_rank;
}

std::string compute_cache_key(const CacheKeyInputs& in) {
  const HsvdConfig cfg = hsvd_config();
  Sha256 sha;
  if (cfg.mid_rank == 64 && cfg.boundary_rank == 64 && cfg.gamma == 0.f && cfg.iters == 0 &&
      std::fabs(cfg.clip_w - 0.90f) < 1e-5f && cfg.grp == 128) {
    sha.update_str("h3_svdquant_w4a4_v2_g128|rank=64|group=128|hadamard=walsh|sym8=true|alpha=0.5|stat=rms|clip_w=0.90|");
  } else {
    sha.update_str(std::format(
        "h3_hsvdquant_w4a4_v3_g128|rmid={}|rbnd={}|bblk={}|gamma={:.3f}|iters={}|clip={:.3f}|group={}|hadamard=walsh|alpha=0.5|stat=rms|",
        cfg.mid_rank, cfg.boundary_rank, cfg.boundary_blocks, cfg.gamma, cfg.iters, cfg.clip_w, cfg.grp));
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

std::filesystem::path default_cache_path(std::string_view key) {
  std::filesystem::path root = parse::default_cache_dir();
  if (root.empty()) root = std::filesystem::temp_directory_path() / "h3";
  return root / "w4a4" / (std::string(key) + ".safetensors");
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

Calibrator::Calibrator(int max_n, int max_k, int rank)
    : max_n_(max_n), max_k_(max_k), rank_(rank), q_(std::min(rank + 16, std::min(max_n, max_k))) {
  const int max_nk = std::max(max_n_, max_k_);
  try {
    CUDA_CHECK(cudaMalloc(&d_r_, std::size_t(max_nk) * q_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_, std::size_t(max_n_) * q_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_, std::size_t(max_n_) * q_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_, std::size_t(max_k_) * q_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b_, std::size_t(q_) * max_k_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_small_, std::size_t(q_ * q_ + q_ * rank_ + rank_ * q_) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_f32_, std::size_t(max_n_) * rank_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dn_f32_, std::size_t(rank_) * max_k_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wrms_, std::size_t(max_k_) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hweight_, std::size_t(max_k_) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rnorm_, std::size_t(rank_) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wscale_nk_, std::size_t(max_n_) * (max_k_ / 64) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dn_raw_, std::size_t(rank_) * max_k_ * sizeof(__nv_bfloat16)));
    blas_ws_bytes_ = 32ull << 20;
    CUDA_CHECK(cudaMalloc(&d_blas_ws_, blas_ws_bytes_));
  } catch (...) {
    cudaFree(d_blas_ws_);
    cudaFree(d_dn_raw_);
    cudaFree(d_wscale_nk_);
    cudaFree(d_rnorm_);
    cudaFree(d_hweight_);
    cudaFree(d_wrms_);
    cudaFree(d_dn_f32_);
    cudaFree(d_up_f32_);
    cudaFree(d_small_);
    cudaFree(d_b_);
    cudaFree(d_z_);
    cudaFree(d_q_);
    cudaFree(d_y_);
    cudaFree(d_r_);
    throw;
  }
}

Calibrator::~Calibrator() {
  cudaFree(d_blas_ws_);
  cudaFree(d_dn_raw_);
  cudaFree(d_wscale_nk_);
  cudaFree(d_rnorm_);
  cudaFree(d_hweight_);
  cudaFree(d_wrms_);
  cudaFree(d_dn_f32_);
  cudaFree(d_up_f32_);
  cudaFree(d_small_);
  cudaFree(d_b_);
  cudaFree(d_z_);
  cudaFree(d_q_);
  cudaFree(d_y_);
  cudaFree(d_r_);
}

Calibrator::RawDeviceOut Calibrator::calibrate_layer(float* w_fp32, const __nv_bfloat16* x_rms_bf16, int n, int k,
                                                     int layer_idx, const Weight& heap_out, cudaStream_t stream) {
  const HsvdConfig cfg = hsvd_config();
  const int rank = heap_out.rank > 0 ? heap_out.rank : rank_;
  if (rank > rank_) throw std::runtime_error("calibrate_int4: layer rank exceeds calibrator max rank");
  const int q = std::min(rank + 16, std::min(n, k));
  float* d_gram = d_small_;
  float* d_u_sc = d_gram + q * q;
  float* d_v_sc = d_u_sc + q * rank;

  auto* smooth_dev = const_cast<__nv_bfloat16*>(heap_out.smooth_scale);
  col_rms_kernel<<<(k + 255) / 256, 256, 0, stream>>>(w_fp32, d_wrms_, n, k);
  build_smooth_kernel<<<(k + 255) / 256, 256, 0, stream>>>(x_rms_bf16, d_wrms_, smooth_dev, k);
  {
    const std::size_t total = std::size_t(n) * k;
    apply_smooth_weight_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(w_fp32, smooth_dev, n,
                                                                                                   k);
  }
  const bool use_hessian = cfg.gamma > 0.f;
  if (use_hessian) {
    build_hessian_weight_kernel<<<(k + 255) / 256, 256, 0, stream>>>(x_rms_bf16, smooth_dev, d_hweight_, k, cfg.gamma);
  }
  CUDA_CHECK(cudaGetLastError());

  std::vector<float> h_gram(std::size_t(q) * q);
  std::vector<double> a_f64(std::size_t(q) * q), v_f64, evals;
  std::vector<float> h_t(std::size_t(q) * q);

  auto orthonormalize = [&](const float* m_in, int rows, float* q_out) {
    sgemm_rm(true, false, q, q, rows, 1.f, m_in, q, m_in, q, 0.f, d_gram, q, false, d_blas_ws_, blas_ws_bytes_, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_gram.data(), d_gram, std::size_t(q) * q * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < q; ++i)
      for (int j = 0; j < q; ++j) a_f64[i * q + j] = 0.5 * (double(h_gram[i * q + j]) + double(h_gram[j * q + i]));
    jacobi_sym_f64(a_f64, v_f64, evals, q);
    double max_ev = 0.0;
    for (double ev : evals) max_ev = std::max(max_ev, ev);
    const double cutoff = std::max(max_ev * 1e-12, 1e-30);
    for (int i = 0; i < q; ++i) {
      for (int j = 0; j < q; ++j) {
        const double inv = evals[j] > cutoff ? (1.0 / std::sqrt(evals[j])) : 0.0;
        h_t[i * q + j] = static_cast<float>(v_f64[i * q + j] * inv);
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_gram, h_t.data(), std::size_t(q) * q * sizeof(float), cudaMemcpyHostToDevice, stream));
    sgemm_rm(false, false, rows, q, q, 1.f, m_in, q, d_gram, q, 0.f, q_out, q, false, d_blas_ws_, blas_ws_bytes_, stream);
  };

  auto* up_dev = const_cast<__nv_bfloat16*>(heap_out.lora_up);

  auto run_svd = [&](int niter, std::uint64_t seed_salt) {
    if (use_hessian) {
      const std::size_t total = std::size_t(n) * k;
      scale_cols_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
          w_fp32, d_hweight_, n, k, false);
    }
    {
      const std::size_t count = std::size_t(k) * q;
      const std::size_t pairs = (count + 1) / 2;
      fill_gaussian_kernel<<<static_cast<unsigned int>((pairs + 255) / 256), 256, 0, stream>>>(
          d_r_, count, 0x9e3779b97f4a7c15ull * std::uint64_t(layer_idx + 1) + seed_salt);
      CUDA_CHECK(cudaGetLastError());
    }
    sgemm_rm(false, false, n, q, k, 1.f, w_fp32, k, d_r_, q, 0.f, d_y_, q, true, d_blas_ws_, blas_ws_bytes_, stream);
    orthonormalize(d_y_, n, d_q_);
    for (int it = 0; it < niter; ++it) {
      sgemm_rm(true, false, k, q, n, 1.f, w_fp32, k, d_q_, q, 0.f, d_z_, q, true, d_blas_ws_, blas_ws_bytes_, stream);
      orthonormalize(d_z_, k, d_r_);
      sgemm_rm(false, false, n, q, k, 1.f, w_fp32, k, d_r_, q, 0.f, d_y_, q, true, d_blas_ws_, blas_ws_bytes_, stream);
      orthonormalize(d_y_, n, d_q_);
    }
    orthonormalize(d_q_, n, d_y_);
    std::swap(d_q_, d_y_);

    sgemm_rm(true, false, q, k, n, 1.f, d_q_, q, w_fp32, k, 0.f, d_b_, k, false, d_blas_ws_, blas_ws_bytes_, stream);
    sgemm_rm(false, true, q, q, k, 1.f, d_b_, k, d_b_, k, 0.f, d_gram, q, false, d_blas_ws_, blas_ws_bytes_, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_gram.data(), d_gram, std::size_t(q) * q * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int i = 0; i < q; ++i)
      for (int j = 0; j < q; ++j) a_f64[i * q + j] = 0.5 * (double(h_gram[i * q + j]) + double(h_gram[j * q + i]));
    jacobi_sym_f64(a_f64, v_f64, evals, q);

    std::vector<int> order(q);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return evals[i] > evals[j]; });

    std::vector<float> h_u_sc(std::size_t(q) * rank), h_v_sc(std::size_t(rank) * q);
    for (int r = 0; r < rank; ++r) {
      const int idx = order[r];
      const double sv = std::sqrt(std::max(evals[idx], 0.0));
      const double sq = std::sqrt(sv);
      const double inv_sq = sv > 1e-12 ? (1.0 / sq) : 0.0;
      for (int j = 0; j < q; ++j) {
        h_u_sc[j * rank + r] = static_cast<float>(v_f64[j * q + idx] * sq);
        h_v_sc[r * q + j] = static_cast<float>(v_f64[j * q + idx] * inv_sq);
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_u_sc, h_u_sc.data(), h_u_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v_sc, h_v_sc.data(), h_v_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    sgemm_rm(false, false, n, rank, q, 1.f, d_q_, q, d_u_sc, rank, 0.f, d_up_f32_, rank, false, d_blas_ws_,
             blas_ws_bytes_, stream);
    sgemm_rm(false, false, rank, k, q, 1.f, d_v_sc, q, d_b_, k, 0.f, d_dn_f32_, k, false, d_blas_ws_, blas_ws_bytes_,
             stream);

    if (use_hessian) {
      const std::size_t total = std::size_t(n) * k;
      scale_cols_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
          w_fp32, d_hweight_, n, k, true);
      const std::size_t dn_tot = std::size_t(rank) * k;
      scale_cols_kernel<<<static_cast<unsigned int>((dn_tot + 255) / 256), 256, 0, stream>>>(
          d_dn_f32_, d_hweight_, rank, k, true);
      factor_norms_kernel<<<rank, 256, 0, stream>>>(d_up_f32_, d_dn_f32_, d_rnorm_, n, k, rank);
      const std::size_t up_tot = std::size_t(n) * rank;
      apply_balance_up_kernel<<<static_cast<unsigned int>((up_tot + 255) / 256), 256, 0, stream>>>(
          d_up_f32_, d_rnorm_, n, rank);
      apply_balance_dn_kernel<<<static_cast<unsigned int>((dn_tot + 255) / 256), 256, 0, stream>>>(
          d_dn_f32_, d_rnorm_, rank, k);
    }

    const std::size_t c_up = std::size_t(n) * rank;
    f32_to_bf16_roundtrip_kernel<<<static_cast<unsigned int>((c_up + 255) / 256), 256, 0, stream>>>(
        d_up_f32_, up_dev, d_up_f32_, c_up);
    const std::size_t c_dn = std::size_t(rank) * k;
    f32_to_bf16_roundtrip_kernel<<<static_cast<unsigned int>((c_dn + 255) / 256), 256, 0, stream>>>(
        d_dn_f32_, d_dn_raw_, d_dn_f32_, c_dn);
    CUDA_CHECK(cudaGetLastError());
  };

  run_svd(4, 0);
  sgemm_rm(false, false, n, k, rank, -1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
           blas_ws_bytes_, stream);

  auto* qw_dev = static_cast<std::uint8_t*>(heap_out.codes);
  if (cfg.iters <= 0) {
    quantize_residual_weight(w_fp32, n, k, cfg.clip_w, qw_dev, d_wscale_nk_, stream, cfg.grp);
  } else {

    for (int t = 0; t < cfg.iters; ++t) {
      quantize_residual_weight_err(w_fp32, n, k, cfg.clip_w, qw_dev, d_wscale_nk_, stream, cfg.grp);
      sgemm_rm(false, false, n, k, rank, 1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
               blas_ws_bytes_, stream);
      run_svd(3, std::uint64_t(t + 1) * 0x517cc1b727220a95ull);
      if (t + 1 < cfg.iters) {
        add_dequant_residual_weight(w_fp32, n, k, qw_dev, d_wscale_nk_, stream, cfg.grp);
        sgemm_rm(false, false, n, k, rank, -1.f, d_up_f32_, rank, d_dn_f32_, k, 1.f, w_fp32, k, false, d_blas_ws_,
                 blas_ws_bytes_, stream);
      }
    }
  }

  prepare_weight(d_wscale_nk_, d_dn_raw_, smooth_dev, heap_out, stream);

  return RawDeviceOut{.q_weight = qw_dev,
                      .w_scale_nk = d_wscale_nk_,
                      .lora_up = up_dev,
                      .lora_down_raw = d_dn_raw_,
                      .smooth_scale = smooth_dev};
}

W4A4StreamWriter::W4A4StreamWriter(const std::filesystem::path& final_path, const std::vector<LayerSpec>& layers,
                                   int rank)
    : final_path_(final_path), rank_(rank), group_size_(calibration_group_size()) {
  init_stream({}, layers, "h3_svdquant_w4a4_v1", false, {});
}

W4A4StreamWriter::W4A4StreamWriter(const std::filesystem::path& final_path,
                                   const std::vector<RawTensorSpec>& prefix_tensors,
                                   const std::vector<LayerSpec>& layers, int rank, int group_size,
                                   std::string_view format, bool self_contained,
                                   const std::vector<std::pair<std::string, std::string>>& extra_meta)
    : final_path_(final_path), rank_(rank), group_size_(group_size) {
  init_stream(prefix_tensors, layers, format, self_contained, extra_meta);
}

void W4A4StreamWriter::init_stream(const std::vector<RawTensorSpec>& prefix_tensors,
                                   const std::vector<LayerSpec>& layers, std::string_view format,
                                   bool self_contained,
                                   const std::vector<std::pair<std::string, std::string>>& extra_meta) {
  if (group_size_ != 64 && group_size_ != 128 && group_size_ != 256)
    throw std::runtime_error("w4a4 writer: unsupported group_size " + std::to_string(group_size_));
  if (!final_path_.parent_path().empty()) std::filesystem::create_directories(final_path_.parent_path());
  tmp_path_ = final_path_;
  tmp_path_ += ".tmp." + std::to_string(os::process_id());

  auto json_escape = [](std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
      if (c == '"' || c == '\\') out.push_back('\\');
      out.push_back(c);
    }
    return out;
  };

  std::string hdr = "{\"__metadata__\":{\"clip_w\":\"0.9\",\"format\":\"" + json_escape(format) +
                    "\",\"group_size\":\"" + std::to_string(group_size_) + "\",\"hadamard\":\"walsh\",\"rank\":\"" +
                    std::to_string(rank_) + "\",\"smooth_alpha\":\"0.5\",\"smooth_stat\":\"rms\",\"symmetric_7\":\"False\"";
  if (self_contained) hdr += ",\"self_contained\":\"true\"";
  for (const auto& [k, v] : extra_meta)
    hdr += ",\"" + json_escape(k) + "\":\"" + json_escape(v) + "\"";
  hdr += "}";

  std::uint64_t off = 0;
  auto add_tensor = [&](const std::string& name, const char* dtype, const std::vector<std::int64_t>& shape,
                        std::uint64_t bytes) {
    hdr += ",\"" + json_escape(name) + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (i > 0) hdr += ',';
      hdr += std::to_string(shape[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
  };

  for (const auto& t : prefix_tensors) add_tensor(t.name, t.dtype, t.shape, t.bytes);

  std::size_t max_tensor = 0;
  for (const auto& l : layers) {
    if (l.k % group_size_ != 0)
      throw std::runtime_error("w4a4 writer: k (" + std::to_string(l.k) + ") not divisible by group_size " +
                               std::to_string(group_size_));
    const std::uint64_t b_qw = std::uint64_t(l.n) * (l.k / 2);
    const std::uint64_t b_ws = std::uint64_t(l.n) * (l.k / group_size_) * 2;
    const int lr = l.rank > 0 ? l.rank : rank_;
    const std::uint64_t b_lu = std::uint64_t(l.n) * lr * 2;
    const std::uint64_t b_ld = std::uint64_t(lr) * l.k * 2;
    const std::uint64_t b_sm = std::uint64_t(l.k) * 2;
    add_tensor(l.prefix + ".q_weight", "U8", {l.n, l.k / 2}, b_qw);
    add_tensor(l.prefix + ".w_scale", "F16", {l.n, l.k / group_size_}, b_ws);
    add_tensor(l.prefix + ".lora_up", "BF16", {l.n, lr}, b_lu);
    add_tensor(l.prefix + ".lora_down", "BF16", {lr, l.k}, b_ld);
    add_tensor(l.prefix + ".smooth_scale", "BF16", {l.k}, b_sm);
    max_tensor = std::max({max_tensor, static_cast<std::size_t>(b_qw), static_cast<std::size_t>(b_ws),
                           static_cast<std::size_t>(b_lu), static_cast<std::size_t>(b_ld),
                           static_cast<std::size_t>(b_sm)});
  }
  expected_bytes_ = off;
  bytes_written_ = 0;
  hdr += "}";

  while (hdr.size() % 8 != 0) hdr.push_back(' ');

  try {
    fp_ = std::fopen(tmp_path_.string().c_str(), "wb");
    if (!fp_) throw std::runtime_error("w4a4 writer: cannot open for write: " + tmp_path_.string());
    io_buf_.resize(4ull << 20);
    std::setvbuf(fp_, io_buf_.data(), _IOFBF, io_buf_.size());

    const std::uint64_t hdr_len = hdr.size();
    if (std::fwrite(&hdr_len, 8, 1, fp_) != 1 || std::fwrite(hdr.data(), 1, hdr.size(), fp_) != hdr.size())
      throw std::runtime_error("w4a4 writer: failed writing header to " + tmp_path_.string());

    host_stage_bytes_ = max_tensor;
  } catch (...) {
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
    throw;
  }
}

W4A4StreamWriter::~W4A4StreamWriter() {
  if (host_stage_) cudaFreeHost(host_stage_);
  if (fp_) std::fclose(fp_);
  if (!finished_ && !tmp_path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
  }
}

void W4A4StreamWriter::write_host(const void* host_ptr, std::size_t bytes) {
  if (bytes == 0) return;
  if (std::fwrite(host_ptr, 1, bytes, fp_) != bytes)
    throw std::runtime_error("w4a4 writer: host write failed on " + tmp_path_.string());
  bytes_written_ += bytes;
}

void W4A4StreamWriter::write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!host_stage_) {
    const std::size_t alloc_bytes = std::max(host_stage_bytes_, bytes);
    CUDA_CHECK(cudaMallocHost(&host_stage_, alloc_bytes));
    host_stage_bytes_ = alloc_bytes;
  } else if (bytes > host_stage_bytes_) {
    CUDA_CHECK(cudaFreeHost(host_stage_));
    host_stage_ = nullptr;
    CUDA_CHECK(cudaMallocHost(&host_stage_, bytes));
    host_stage_bytes_ = bytes;
  }
  CUDA_CHECK(cudaMemcpyAsync(host_stage_, dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (std::fwrite(host_stage_, 1, bytes, fp_) != bytes)
    throw std::runtime_error("w4a4 writer: device write failed on " + tmp_path_.string());
  bytes_written_ += bytes;
}

void W4A4StreamWriter::write_layer(const LayerSpec& spec, const Calibrator::RawDeviceOut& raw, cudaStream_t stream) {
  write_dev(raw.q_weight, std::size_t(spec.n) * (spec.k / 2), stream);
  write_dev(raw.w_scale_nk, std::size_t(spec.n) * (spec.k / group_size_) * 2, stream);
  const int lr = spec.rank > 0 ? spec.rank : rank_;
  write_dev(raw.lora_up, std::size_t(spec.n) * lr * 2, stream);
  write_dev(raw.lora_down_raw, std::size_t(lr) * spec.k * 2, stream);
  write_dev(raw.smooth_scale, std::size_t(spec.k) * 2, stream);
}

void W4A4StreamWriter::finish() {
  if (finished_) return;
  if (bytes_written_ != expected_bytes_) {
    throw std::runtime_error("w4a4 writer: byte count mismatch on " + tmp_path_.string() + " (wrote " +
                             std::to_string(bytes_written_) + ", expected " + std::to_string(expected_bytes_) + ")");
  }
  if (std::fflush(fp_) != 0) throw std::runtime_error("w4a4 writer: fflush failed on " + tmp_path_.string());
  if (std::fclose(fp_) != 0) {
    fp_ = nullptr;
    throw std::runtime_error("w4a4 writer: fclose failed on " + tmp_path_.string());
  }
  fp_ = nullptr;
  std::filesystem::rename(tmp_path_, final_path_);
  finished_ = true;
}

}

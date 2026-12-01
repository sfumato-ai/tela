#include "kernels/linear/blas.h"

#include "core/check.h"

#include <atomic>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace h3::linear {
namespace {

struct Descs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  ~Descs() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (y) cublasLtMatrixLayoutDestroy(y);
    if (x) cublasLtMatrixLayoutDestroy(x);
    if (w) cublasLtMatrixLayoutDestroy(w);
    if (op) cublasLtMatmulDescDestroy(op);
  }
  Descs() = default;
  Descs(const Descs&) = delete;
  Descs& operator=(const Descs&) = delete;
};

struct AlgoKey {
  int device, m, n, k, batches;
  std::int64_t ldw, ldx, ldy, stride_x, stride_y;
  int ab_type, cd_type, compute;
  std::uint32_t min_align;
  std::size_t ws_bytes;
  bool trans_w, trans_x, has_bias, has_beta;
  bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
  std::size_t operator()(const AlgoKey& a) const noexcept {
    std::size_t h = 14695981039346656037ull;
    auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(std::uint64_t(a.device));
    mix(std::uint64_t(a.m) | (std::uint64_t(a.n) << 32));
    mix(std::uint64_t(a.k) | (std::uint64_t(a.batches) << 32));
    mix(std::uint64_t(a.ldw));
    mix(std::uint64_t(a.ldx));
    mix(std::uint64_t(a.ldy));
    mix(std::uint64_t(a.stride_x));
    mix(std::uint64_t(a.stride_y));
    mix((std::uint64_t(a.ab_type) << 16) | (std::uint64_t(a.cd_type) << 8) | std::uint64_t(a.compute));
    mix((std::uint64_t(a.min_align) << 4) | (std::uint64_t(a.trans_w) << 3) | (std::uint64_t(a.trans_x) << 2) |
        (std::uint64_t(a.has_bias) << 1) | std::uint64_t(a.has_beta));
    mix(std::uint64_t(a.ws_bytes));
    return h;
  }
};

struct CachedAlgo {
  bool found = false;
  cublasLtMatmulAlgo_t algo{};
};

constexpr std::size_t k_max_cached_algos = 1024;

}

void check_blas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed with status " + std::to_string(int(status)));
}

cublasLtHandle_t blas_handle() {
  struct Handle {
    cublasLtHandle_t value = nullptr;
    Handle() { check_blas(cublasLtCreate(&value), "cublasLtCreate"); }
    ~Handle() {
      if (value) cublasLtDestroy(value);
    }
  };
  static const Handle shared;
  return shared.value;
}

std::size_t device_l2_bytes(int dev) {
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
  static std::atomic<std::size_t> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const std::size_t hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int l2 = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
  const std::size_t bytes = l2 > 0 ? std::size_t(l2) : 0;
  if (dev >= 0 && dev < 64) cache[dev].store(bytes, std::memory_order_relaxed);
  return bytes;
}

bool try_dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;

  Descs d;
  check_blas(cublasLtMatmulDescCreate(&d.op, g.compute, CUDA_R_32F), "cublasLtMatmulDescCreate");
  const cublasOperation_t op_w = g.trans_w ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_x = g.trans_x ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)), "TRANSA");
  check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)), "TRANSB");
  if (g.bias != nullptr) {
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)), "EPILOGUE");
    check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &g.cd_type, sizeof(g.cd_type)), "BIAS_DATA_TYPE");
    check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &g.bias, sizeof(g.bias)), "BIAS_POINTER");
  }

  const auto make_layout = [&](cublasLtMatrixLayout_t* out, cudaDataType dtype, int rows, int cols, std::int64_t ld,
                               std::int64_t stride) {
    check_blas(cublasLtMatrixLayoutCreate(out, dtype, rows, cols, ld), "cublasLtMatrixLayoutCreate");
    if (g.batches > 1) {
      check_blas(cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &g.batches, sizeof(g.batches)),
                 "BATCH_COUNT");
      check_blas(cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)),
                 "BATCH_OFFSET");
    }
  };
  const int w_rows = g.trans_w ? g.k : g.n;
  const int w_cols = g.trans_w ? g.n : g.k;
  const int x_rows = g.trans_x ? g.m : g.k;
  const int x_cols = g.trans_x ? g.k : g.m;
  const std::int64_t ldw = g.ldw > 0 ? g.ldw : w_rows;
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : x_rows;
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;
  make_layout(&d.w, g.ab_type, w_rows, w_cols, ldw, 0);
  make_layout(&d.x, g.ab_type, x_rows, x_cols, ldx, g.stride_x);
  make_layout(&d.y, g.cd_type, g.n, g.m, ldy, g.stride_y);

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
  const AlgoKey key{device, g.m, g.n, g.k, g.batches, ldw, ldx, ldy, g.stride_x, g.stride_y, int(g.ab_type),
                    int(g.cd_type), int(g.compute), g.min_align, ws_bytes, g.trans_w, g.trans_x, g.bias != nullptr,
                    g.beta != 0.f};

  thread_local std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
  CachedAlgo entry{};
  if (const auto it = algo_cache.find(key); it != algo_cache.end()) {
    entry = it->second;
  } else {
    check_blas(cublasLtMatmulPreferenceCreate(&d.pref), "cublasLtMatmulPreferenceCreate");
    if (ws_bytes > 0) {
      check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &ws_bytes, sizeof(ws_bytes)),
                 "PREF_WORKSPACE");
    }
    if (g.min_align > 0) {
      for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
        check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, attr, &g.min_align, sizeof(g.min_align)), "PREF_ALIGNMENT");
      }
    }
    cublasLtMatmulHeuristicResult_t pick{};
    int found = 0;
    const cublasStatus_t st =
        cublasLtMatmulAlgoGetHeuristic(blas_handle(), d.op, d.w, d.x, d.y, d.y, d.pref, 1, &pick, &found);
    entry.found = (st == CUBLAS_STATUS_SUCCESS && found > 0);
    if (entry.found) entry.algo = pick.algo;
    if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
    algo_cache.emplace(key, entry);
  }
  if (!entry.found) return false;

  check_blas(cublasLtMatmul(blas_handle(), d.op, &g.alpha, g.w, d.w, g.x, d.x, &g.beta, g.y, d.y, g.y, d.y, &entry.algo,
                            g.workspace, ws_bytes, stream),
             "cublasLtMatmul");
  return true;
}

void dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (!try_dense_gemm(g, stream))
    throw std::runtime_error("dense_gemm: cuBLASLt has no algorithm for " + std::to_string(g.m) + " x " +
                             std::to_string(g.n) + " x " + std::to_string(g.k));
}

void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
              int ldb, float beta, float* c, int ldc, bool use_tf32, void* ws, std::size_t ws_bytes,
              cudaStream_t stream) {
  dense_gemm(DenseGemm{.w = b,
                       .x = a,
                       .y = c,
                       .m = m,
                       .n = n,
                       .k = k,
                       .ab_type = CUDA_R_32F,
                       .cd_type = CUDA_R_32F,
                       .compute = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                       .ldx = lda,
                       .ldy = ldc,
                       .alpha = alpha,
                       .beta = beta,
                       .workspace = ws,
                       .workspace_bytes = ws_bytes,
                       .ldw = ldb,
                       .trans_w = trans_b,
                       .trans_x = trans_a},
             stream);
}

}

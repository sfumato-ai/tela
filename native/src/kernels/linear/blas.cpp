// Shared cuBLASLt handle, thread-local heuristic cache, and RAII-guarded row-major dense GEMM.
#include "kernels/linear/blas.h"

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
  std::int64_t ldx, ldy, stride_x, stride_y;
  int ab_type, cd_type, compute;
  std::uint32_t min_align;
  std::size_t ws_bytes;
  bool has_bias, has_beta;
  bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
  std::size_t operator()(const AlgoKey& a) const noexcept {
    std::size_t h = 14695981039346656037ull;
    auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(std::uint64_t(a.device));
    mix(std::uint64_t(a.m) | (std::uint64_t(a.n) << 32));
    mix(std::uint64_t(a.k) | (std::uint64_t(a.batches) << 32));
    mix(std::uint64_t(a.ldx));
    mix(std::uint64_t(a.ldy));
    mix(std::uint64_t(a.stride_x));
    mix(std::uint64_t(a.stride_y));
    mix((std::uint64_t(a.ab_type) << 16) | (std::uint64_t(a.cd_type) << 8) | std::uint64_t(a.compute));
    mix((std::uint64_t(a.min_align) << 2) | (std::uint64_t(a.has_bias) << 1) | std::uint64_t(a.has_beta));
    mix(std::uint64_t(a.ws_bytes));
    return h;
  }
};

constexpr std::size_t k_max_cached_algos = 1024;

}  // namespace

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

// cuBLASLt is column-major, so row-major y [m, n] = x [m, k] * W^T [k, n] computes column-major
// y^T [n, m] = W^T_col [n, k] * x^T [k, m] with TRANSA = OP_T (row-major W [n, k] reads as column-major [k, n]).
void dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return;

  Descs d;
  check_blas(cublasLtMatmulDescCreate(&d.op, g.compute, CUDA_R_32F), "cublasLtMatmulDescCreate");
  const cublasOperation_t trans = CUBLAS_OP_T;
  check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)), "TRANSA");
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
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : g.k;
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;
  make_layout(&d.w, g.ab_type, g.k, g.n, g.k, 0);
  make_layout(&d.x, g.ab_type, g.k, g.m, ldx, g.stride_x);
  make_layout(&d.y, g.cd_type, g.n, g.m, ldy, g.stride_y);

  int device = 0;
  cudaGetDevice(&device);
  const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
  const AlgoKey key{device, g.m, g.n, g.k, g.batches, ldx, ldy, g.stride_x, g.stride_y, int(g.ab_type), int(g.cd_type),
                    int(g.compute), g.min_align, ws_bytes, g.bias != nullptr, g.beta != 0.f};

  thread_local std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache;
  cublasLtMatmulAlgo_t algo{};
  if (const auto it = algo_cache.find(key); it != algo_cache.end()) {
    algo = it->second;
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
    check_blas(cublasLtMatmulAlgoGetHeuristic(blas_handle(), d.op, d.w, d.x, d.y, d.y, d.pref, 1, &pick, &found),
               "cublasLtMatmulAlgoGetHeuristic");
    if (found == 0)
      throw std::runtime_error("dense_gemm: cuBLASLt has no algorithm for " + std::to_string(g.m) + " x " +
                               std::to_string(g.n) + " x " + std::to_string(g.k));
    algo = pick.algo;
    if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
    algo_cache.emplace(key, algo);
  }

  const float alpha = 1.f;
  check_blas(cublasLtMatmul(blas_handle(), d.op, &alpha, g.w, d.w, g.x, d.x, &g.beta, g.y, d.y, g.y, d.y, &algo,
                            g.workspace, ws_bytes, stream),
             "cublasLtMatmul");
}

}  // namespace h3::linear

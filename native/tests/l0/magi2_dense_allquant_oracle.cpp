#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/capacity_host.h"
#include "kernels/linear/ext.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using namespace tela::test::magi2;
using check::error_of;
using check::require;

std::vector<int> sample_row_indices(int m, int max_rows) {
  std::vector<int> rows;
  if (m <= max_rows) {
    rows.resize(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) rows[static_cast<std::size_t>(i)] = i;
    return rows;
  }
  const int cand[] = {0, 1, 15, 16, m / 2, m - 2, m - 1};
  for (int r : cand) {
    if (r >= 0 && r < m && std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
  }
  return rows;
}

double rel_l2_sampled(const std::vector<__nv_bfloat16>& got, const std::vector<double>& x_use,
                      const std::vector<double>& w_f64, const std::vector<int>& rows, int n, int k) {
  double num = 0.0;
  double den = 0.0;
  for (int r : rows) {
    const double* xr = x_use.data() + sz(r, k);
    const __nv_bfloat16* yr = got.data() + sz(r, n);
    for (int col = 0; col < n; ++col) {
      const double* wr = w_f64.data() + sz(col, k);
      double acc = 0.0;
      for (int i = 0; i < k; ++i) acc += xr[i] * wr[i];
      const double g = to_f64(yr[col]);
      require(std::isfinite(g), "dense output finite");
      const double d = g - acc;
      num += d * d;
      den += acc * acc;
    }
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

void test_router_and_guards(const seppia::gpu::Facts& sf, cudaStream_t stream) {
  linear::ext::Weight bad_neg{};
  bad_neg.dense.rows = 512;
  bad_neg.dense.cols = 512;
  bad_neg.dense.format = seppia::weights::QuantFormat::bf16;
  require(linear::ext::pick_dense_path(sf, bad_neg, -1) == linear::ext::DensePath::none,
          "negative m routes to none");

  linear::ext::Weight bad_convrot = bad_neg;
  bad_convrot.dense.format = seppia::weights::QuantFormat::int8;
  bad_convrot.dense.cols = 304;
  bad_convrot.convrot_groupsize = 256;
  require(linear::ext::pick_dense_path(sf, bad_convrot, 16) == linear::ext::DensePath::none,
          "unaligned convrot int8 routes to none");

  linear::ext::Weight bad_asym{};
  bad_asym.is_asym_w4a8 = true;
  bad_asym.asym.rows = 512;
  bad_asym.asym.cols = 300;
  bad_asym.asym.group_size = 16;
  bad_asym.asym.convrot_groupsize = 256;
  require(linear::ext::pick_dense_path(sf, bad_asym, 16) == linear::ext::DensePath::none,
          "unaligned asym_w4a8 routes to none");

  auto dummy_scales = DeviceArray<float>::zeroed(512);
  linear::ext::Weight bad_s8tc = bad_neg;
  bad_s8tc.dense.layout = seppia::weights::DenseLayout::s8tc_16x32;
  require(linear::ext::pick_dense_path(sf, bad_s8tc, 16) == linear::ext::DensePath::none,
          "s8tc_16x32 layout routes to none");

  linear::ext::Weight bad_exl3{};
  bad_exl3.dense.rows = 512;
  bad_exl3.dense.cols = 512;
  bad_exl3.dense.format = seppia::weights::QuantFormat::exl3;
  bad_exl3.dense.exl3_bits = 5;
  bad_exl3.dense.scales = dummy_scales.get();
  bad_exl3.dense.zeros = dummy_scales.get();
  require(linear::ext::pick_dense_path(sf, bad_exl3, 16) == linear::ext::DensePath::none,
          "unsupported exl3_bits=5 routes to none");

  linear::ext::Weight bad_fp8{};
  bad_fp8.dense.rows = 64;
  bad_fp8.dense.cols = 24;
  bad_fp8.dense.format = seppia::weights::QuantFormat::fp8_e4m3;
  bad_fp8.dense.scales = dummy_scales.get();
  require(linear::ext::pick_dense_path(sf, bad_fp8, 16) == linear::ext::DensePath::none,
          "fp8 cols=24 (not % 16) routes to none");

  linear::ext::Weight bad_int4{};
  bad_int4.dense.rows = 64;
  bad_int4.dense.cols = 256;
  bad_int4.dense.format = seppia::weights::QuantFormat::int4;
  bad_int4.dense.group_elems = 64;
  bad_int4.dense.scales = dummy_scales.get();
  require(linear::ext::pick_dense_path(sf, bad_int4, 16) == linear::ext::DensePath::none,
          "int4 group_elems=64 routes to none");

  // M=0 safe no-op across valid weight.
  auto dummy = DeviceArray<__nv_bfloat16>::zeroed(512);
  linear::ext::Weight w0{};
  w0.dense.data = dummy.get();
  w0.dense.rows = 512;
  w0.dense.cols = 512;
  w0.dense.format = seppia::weights::QuantFormat::bf16;
  require(linear::ext::pick_dense_path(sf, w0, 0) == linear::ext::DensePath::bf16,
          "M=0 bf16 resolves to bf16 path");
  require(linear::ext::workspace_bytes(sf, w0, 0) == 0u, "M=0 workspace is 0");
  linear::ext::multiply(sf, nullptr, 0, w0, nullptr, nullptr, 0, stream);
  gpu::sync_download(stream);

  require(!error_of([&] {
            linear::ext::multiply(sf, dummy.get(), 1, bad_convrot, dummy.get(), nullptr, 0, stream);
          }).empty(),
          "unsupported dense weight throws fail-closed");
}

enum class DenseCaseKind : std::uint8_t {
  bf16,
  int8_plain,
  int8_convrot,
  fp8,
  nvfp4,
  asym_plain,
  asym_convrot,
  exl3_2b,
  exl3_3b,
  exl3_4b,
  q4_k,
  q8_0,
};

const char* case_name(DenseCaseKind kind) noexcept {
  switch (kind) {
    case DenseCaseKind::bf16: return "BF16";
    case DenseCaseKind::int8_plain: return "INT8_plain";
    case DenseCaseKind::int8_convrot: return "INT8_convrot256";
    case DenseCaseKind::fp8: return "FP8";
    case DenseCaseKind::nvfp4: return "NVFP4";
    case DenseCaseKind::asym_plain: return "asym_w4a8_plain";
    case DenseCaseKind::asym_convrot: return "asym_w4a8_convrot256";
    case DenseCaseKind::exl3_2b: return "EXL3_2b";
    case DenseCaseKind::exl3_3b: return "EXL3_3b";
    case DenseCaseKind::exl3_4b: return "EXL3_4b";
    case DenseCaseKind::q4_k: return "Q4_K";
    case DenseCaseKind::q8_0: return "Q8_0";
  }
  return "?";
}

double case_tol(DenseCaseKind kind) noexcept {
  switch (kind) {
    case DenseCaseKind::bf16:
    case DenseCaseKind::int8_plain:
    case DenseCaseKind::int8_convrot:
    case DenseCaseKind::fp8:
    case DenseCaseKind::asym_plain:
    case DenseCaseKind::asym_convrot:
    case DenseCaseKind::q8_0:
      return 5e-3;
    case DenseCaseKind::nvfp4:
    case DenseCaseKind::exl3_2b:
    case DenseCaseKind::exl3_3b:
    case DenseCaseKind::exl3_4b:
    case DenseCaseKind::q4_k:
      return 1.2e-2;
  }
  return 0.0;
}

DenseQuantBuf build_case(DenseCaseKind kind, Rng& rng, int n, int k, cudaStream_t stream) {
  switch (kind) {
    case DenseCaseKind::bf16: return make_dense_bf16(rng, n, k);
    case DenseCaseKind::int8_plain: return make_dense_int8_2s(rng, n, k, 0);
    case DenseCaseKind::int8_convrot: return make_dense_int8_2s(rng, n, k, 256);
    case DenseCaseKind::fp8: return make_dense_fp8(rng, n, k, stream);
    case DenseCaseKind::nvfp4: return make_dense_nvfp4(rng, n, k, stream);
    case DenseCaseKind::asym_plain: return make_dense_asym_w4a8(rng, n, k, 0);
    case DenseCaseKind::asym_convrot: return make_dense_asym_w4a8(rng, n, k, 256);
    case DenseCaseKind::exl3_2b: return make_dense_exl3(rng, n, k, 2, stream);
    case DenseCaseKind::exl3_3b: return make_dense_exl3(rng, n, k, 3, stream);
    case DenseCaseKind::exl3_4b: return make_dense_exl3(rng, n, k, 4, stream);
    case DenseCaseKind::q4_k: return make_dense_q4_k(rng, n, k, stream);
    case DenseCaseKind::q8_0: return make_dense_q8_0(rng, n, k, stream);
  }
  return {};
}

void test_asym_w4a8_dequant_oracle(Rng& rng, cudaStream_t stream) {
  constexpr int n = 128;
  constexpr int k = 512;
  const DenseQuantBuf buf = make_dense_asym_w4a8(rng, n, k, 256);
  auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(n, k));
  out_d.poison_nan(stream);
  linear::asym_w4a8::dequantize_bf16(buf.weight.asym, out_d.get(), stream);
  gpu::sync_download(stream);
  out_d.check_guards("asym_w4a8_dequantize_bf16");
  const std::vector<__nv_bfloat16> got = out_d.download();
  const double err = rel_l2(got, buf.dequant_f64);
  std::printf("  [PASS] asym_w4a8::dequantize_bf16 %dx%d rel_l2=%.6f\n", n, k, err);
  require(err <= 4e-3, "asym_w4a8::dequantize_bf16 rel_l2=" + std::to_string(err));
}

void run_dense_case(const seppia::gpu::Facts& sf, Rng& rng, DenseCaseKind kind, int n, int k,
                    std::span<const int> m_list, int max_oracle_rows, bool check_graph_and_mutation,
                    cudaStream_t stream) {
  const DenseQuantBuf buf = build_case(kind, rng, n, k, stream);
  const bool is_rot = (buf.weight.convrot_groupsize == 256);
  const double tol = case_tol(kind);

  for (int m : m_list) {
    require(linear::ext::supports_dense(sf, buf.weight, m),
            std::string("expected supported: ") + case_name(kind));

    std::vector<__nv_bfloat16> x_h(sz(m, k));
    if (kind == DenseCaseKind::int8_convrot) {
      // Pre-rotate uniform U(-1.5, 1.5) so post-ConvRot activations are bounded uniform (avoiding CLT crest-factor floor).
      std::vector<double> u(sz(m, k)), xr(sz(m, k));
      for (double& v : u) v = rng.uniform(-1.5, 1.5);
      convrot256_f64(u.data(), xr.data(), m, k);
      for (std::size_t i = 0; i < xr.size(); ++i) x_h[i] = __float2bfloat16_rn(static_cast<float>(xr[i]));
    } else {
      for (__nv_bfloat16& v : x_h) v = __float2bfloat16_rn(static_cast<float>(rng.uniform(-1.5, 1.5)));
    }
    const DeviceArray<__nv_bfloat16> x_d(x_h);
    auto y_d = DeviceArray<__nv_bfloat16>::guarded(sz(m, n));
    const std::size_t ws_bytes = linear::ext::workspace_bytes(sf, buf.weight, m);
    auto ws_d = DeviceArray<std::byte>::uninit(std::max<std::size_t>(ws_bytes, 16u));

    y_d.poison_nan(stream);
    linear::ext::multiply(sf, x_d.get(), m, buf.weight, y_d.get(), ws_d.get(), ws_bytes, stream);
    gpu::sync_download(stream);
    y_d.check_guards(case_name(kind));

    const std::vector<__nv_bfloat16> got = y_d.download();
    std::vector<double> x_f64(sz(m, k));
    for (std::size_t i = 0; i < x_h.size(); ++i) x_f64[i] = to_f64(x_h[i]);
    std::vector<double> x_use = x_f64;
    if (is_rot) convrot256_f64(x_f64.data(), x_use.data(), m, k);

    const std::vector<int> rows = sample_row_indices(m, max_oracle_rows);
    const double err = rel_l2_sampled(got, x_use, buf.dequant_f64, rows, n, k);
    std::printf("  [PASS] dense %-20s M=%3d N=%4d K=%4d rel_l2=%.6f (tol=%.4f)\n", case_name(kind), m, n, k, err,
                tol);
    require(err <= tol, std::string(case_name(kind)) + " M=" + std::to_string(m) + " N=" + std::to_string(n) +
                            " K=" + std::to_string(k) + " rel_l2=" + std::to_string(err) +
                            " > tol=" + std::to_string(tol));

    if (check_graph_and_mutation && m == 31) {
      verify_graph_capture_parity(
          stream,
          [&] { linear::ext::multiply(sf, x_d.get(), m, buf.weight, y_d.get(), ws_d.get(), ws_bytes, stream); },
          y_d, [&] { ws_d.poison(0xCD, stream); });

      if (is_rot) {
        // Mutation kill-proof: omitting ConvRot-256 on input must diverge massively.
        const double bad_err = rel_l2_sampled(got, x_f64, buf.dequant_f64, rows, n, k);
        require(bad_err > 0.5, std::string(case_name(kind)) +
                                   " mutation kill-proof failed: unrotated rel_l2=" + std::to_string(bad_err));
      }
    }
  }
}

void test_dense_matrix(const seppia::gpu::Facts& sf, Rng& rng, cudaStream_t stream) {
  constexpr int k_all_m[] = {1, 17, 31, 129};
  constexpr int k_two_m[] = {1, 31};
  constexpr int k_mid_m[] = {17};

  // Full M in {1, 17, 31, 129} across primary native & ConvRot paths + graph capture & ConvRot mutations.
  run_dense_case(sf, rng, DenseCaseKind::bf16, 512, 512, k_all_m, 129, true, stream);
  run_dense_case(sf, rng, DenseCaseKind::int8_convrot, 512, 512, k_all_m, 129, true, stream);
  run_dense_case(sf, rng, DenseCaseKind::asym_convrot, 512, 512, k_all_m, 129, true, stream);

  // Remaining formats at 512x512 covering GEMV (M=1) + partial-tile GEMM (M=31).
  run_dense_case(sf, rng, DenseCaseKind::int8_plain, 512, 512, k_two_m, 31, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::fp8, 512, 512, k_two_m, 31, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::nvfp4, 512, 512, k_two_m, 31, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::asym_plain, 512, 512, k_two_m, 31, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::exl3_2b, 512, 512, k_two_m, 31, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::exl3_3b, 512, 512, k_two_m, 31, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::exl3_4b, 512, 512, k_two_m, 31, true, stream);
  run_dense_case(sf, rng, DenseCaseKind::q4_k, 512, 512, k_two_m, 31, true, stream);

  // Q8_0: M=17 exercises dequant_bf16, M=64 exercises native q8_tc.
  {
    const DenseQuantBuf q8 = make_dense_q8_0(rng, 512, 512, stream);
    require(linear::ext::pick_dense_path(sf, q8.weight, 17) == linear::ext::DensePath::dequant_bf16,
            "q8_0 M=17 must route to dequant_bf16");
    require(linear::ext::pick_dense_path(sf, q8.weight, 64) == linear::ext::DensePath::q8_tc,
            "q8_0 M=64 must route to q8_tc");
    constexpr int k_q8_m[] = {17, 64};
    run_dense_case(sf, rng, DenseCaseKind::q8_0, 512, 512, k_q8_m, 16, false, stream);
  }

  // Rectangular & production 2048/6144 shapes.
  run_dense_case(sf, rng, DenseCaseKind::asym_convrot, 2048, 512, k_two_m, 16, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::int8_convrot, 512, 2048, k_two_m, 16, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::exl3_3b, 2048, 2048, k_mid_m, 6, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::q4_k, 2048, 2048, k_mid_m, 6, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::nvfp4, 2048, 2048, k_mid_m, 6, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::fp8, 2048, 6144, k_mid_m, 6, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::bf16, 6144, 6144, k_two_m, 6, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::int8_convrot, 6144, 6144, k_two_m, 6, false, stream);
  run_dense_case(sf, rng, DenseCaseKind::asym_convrot, 6144, 6144, k_two_m, 6, false, stream);
}

}  // namespace

int main() {
  return run_gpu("magi2_dense_allquant_oracle", [] {
    auto stream = gpu::Stream::create();
    const seppia::gpu::Facts sf = to_seppia_facts(gpu::read(0));
    Rng rng(0xD345E011ULL);
    test_router_and_guards(sf, stream);
    test_asym_w4a8_dequant_oracle(rng, stream);
    test_dense_matrix(sf, rng, stream);
    // Steady-state VramScope after one-time CUDA/cuBLASLt/sanitizer module shadow init.
    VramScope vram;
    {
      constexpr int k_ss_m[] = {17};
      run_dense_case(sf, rng, DenseCaseKind::asym_convrot, 512, 512, k_ss_m, 17, false, stream);
      run_dense_case(sf, rng, DenseCaseKind::int8_convrot, 512, 512, k_ss_m, 17, false, stream);
    }
    stream.reset();
    vram.check_clean("magi2_dense_allquant_oracle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}

#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/capacity_host.h"
#include "kernels/linear/convrot.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using namespace tela::test::magi2;
using check::error_of;
using check::require;

void test_guards(cudaStream_t stream) {
  auto buf = DeviceArray<__nv_bfloat16>::zeroed(512);
  auto hbuf = DeviceArray<__half>::zeroed(512);
  auto fbuf = DeviceArray<float>::zeroed(512);

  require(!error_of([&] { linear::convrot::apply_256(buf.get(), buf.get(), 1, 300, stream); }).empty(),
          "unaligned K=300 BF16 rejected");
  require(!error_of([&] { linear::convrot::apply_256(buf.get(), hbuf.get(), 1, 300, stream); }).empty(),
          "unaligned K=300 BF16->FP16 rejected");
  require(!error_of([&] { linear::convrot::apply_256(fbuf.get(), fbuf.get(), 1, 300, stream); }).empty(),
          "unaligned K=300 FP32 rejected");
  require(!error_of([&] { linear::convrot::apply_256(buf.get(), buf.get(), -1, 256, stream); }).empty(),
          "negative rows rejected");
  require(!error_of([&] { linear::convrot::apply_256(buf.get(), buf.get() + 128, 1, 256, stream); }).empty(),
          "partial overlap BF16 rejected");
  require(!error_of([&] {
            linear::convrot::apply_256(buf.get(), reinterpret_cast<__half*>(buf.get() + 128), 1, 256, stream);
          }).empty(),
          "partial overlap BF16->FP16 rejected");
  require(!error_of([&] { linear::convrot::apply_256(fbuf.get(), fbuf.get() + 128, 1, 256, stream); }).empty(),
          "partial overlap FP32 rejected");

  linear::convrot::apply_256(static_cast<const __nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), 0, 256,
                             stream);
  linear::convrot::apply_256(static_cast<const __nv_bfloat16*>(nullptr), static_cast<__half*>(nullptr), 0, 256, stream);
  linear::convrot::apply_256(static_cast<const float*>(nullptr), static_cast<float*>(nullptr), 0, 256, stream);
  gpu::sync_download(stream);
}

void test_bf16_to_f16_parity_and_sat(Rng& rng, cudaStream_t stream) {
  constexpr int rows = 33;
  constexpr int cols = 512;
  const std::size_t n = sz(rows, cols);
  const std::vector<__nv_bfloat16> x_h = randn_bf16(rng, n, 1.25);
  std::vector<double> x_d(n), ref(n);
  for (std::size_t i = 0; i < n; ++i) x_d[i] = to_f64(x_h[i]);
  convrot256_f64(x_d.data(), ref.data(), rows, cols);

  const DeviceArray<__nv_bfloat16> x_dev(x_h);
  auto y_dev = DeviceArray<__half>::guarded(n);
  y_dev.poison(0xFF, stream);
  linear::convrot::apply_256(x_dev.get(), y_dev.get(), rows, cols, stream);
  gpu::sync_download(stream);
  y_dev.check_guards("convrot_bf16_to_f16");

  const std::vector<__half> got_h = y_dev.download();
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double g = static_cast<double>(__half2float(got_h[i]));
    require(std::isfinite(g), "bf16->f16 output finite");
    const double d = g - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  const double err = std::sqrt(num / std::max(den, 1e-30));
  require(err <= 5e-4, "BF16->FP16 forward rel_l2=" + std::to_string(err));

  // Saturation check: huge uniform inputs push rotated values past +-65504 -> must saturate cleanly (zero Inf/NaN).
  std::vector<__nv_bfloat16> huge_h(512, __float2bfloat16_rn(1.0e6f));
  for (int i = 256; i < 512; ++i) huge_h[static_cast<std::size_t>(i)] = __float2bfloat16_rn(-1.0e6f);
  const DeviceArray<__nv_bfloat16> huge_d(huge_h);
  auto sat_d = DeviceArray<__half>::guarded(512);
  linear::convrot::apply_256(huge_d.get(), sat_d.get(), 2, 256, stream);
  gpu::sync_download(stream);
  sat_d.check_guards("convrot_bf16_to_f16_sat");
  const std::vector<__half> sat_h = sat_d.download();
  bool saw_pos_sat = false;
  bool saw_neg_sat = false;
  for (const __half hv : sat_h) {
    const float fv = __half2float(hv);
    require(std::isfinite(fv) && std::fabs(fv) <= 65504.0f, "BF16->FP16 saturation must stay finite <= 65504");
    if (fv == 65504.0f) saw_pos_sat = true;
    if (fv == -65504.0f) saw_neg_sat = true;
  }
  require(saw_pos_sat && saw_neg_sat, "BF16->FP16 saturation must hit both +65504 and -65504");
}

void test_convrot_matrix(Rng& rng, cudaStream_t stream) {
  constexpr int k_cols_list[] = {256, 512, 2048, 6144};
  constexpr int k_rows_list[] = {1, 7, 31, 33, 129};

  for (int cols : k_cols_list) {
    for (int rows : k_rows_list) {
      const std::size_t n = sz(rows, cols);
      const std::vector<__nv_bfloat16> x_bf16 = randn_bf16(rng, n, 1.25);
      const std::vector<float> x_f32 = randn(rng, n, 1.25);

      std::vector<double> x_bf16_d(n), x_f32_d(n);
      for (std::size_t i = 0; i < n; ++i) {
        x_bf16_d[i] = to_f64(x_bf16[i]);
        x_f32_d[i] = static_cast<double>(x_f32[i]);
      }

      std::vector<double> ref_bf16(n), ref_f32(n);
      convrot256_f64(x_bf16_d.data(), ref_bf16.data(), rows, cols);
      convrot256_f64(x_f32_d.data(), ref_f32.data(), rows, cols);

      const DeviceArray<__nv_bfloat16> x_bf16_d_buf(x_bf16);
      auto y_bf16 = DeviceArray<__nv_bfloat16>::guarded(n);
      auto z_bf16 = DeviceArray<__nv_bfloat16>::guarded(n);
      y_bf16.poison_nan(stream);
      z_bf16.poison_nan(stream);
      linear::convrot::apply_256(x_bf16_d_buf.get(), y_bf16.get(), rows, cols, stream);
      linear::convrot::apply_256(y_bf16.get(), z_bf16.get(), rows, cols, stream);
      gpu::sync_download(stream);
      y_bf16.check_guards("convrot_bf16_fwd");
      z_bf16.check_guards("convrot_bf16_inv");

      const std::vector<__nv_bfloat16> got_y_bf16 = y_bf16.download();
      const std::vector<__nv_bfloat16> got_z_bf16 = z_bf16.download();
      const double fwd_bf16 = rel_l2(got_y_bf16, ref_bf16);
      const double inv_bf16 = rel_l2(got_z_bf16, x_bf16_d);
      require(fwd_bf16 <= 2e-3,
              "BF16 forward rel_l2=" + std::to_string(fwd_bf16) + " M=" + std::to_string(rows) +
                  " K=" + std::to_string(cols));
      require(inv_bf16 <= 4e-3,
              "BF16 involution rel_l2=" + std::to_string(inv_bf16) + " M=" + std::to_string(rows) +
                  " K=" + std::to_string(cols));

      const DeviceArray<float> x_f32_d_buf(x_f32);
      auto y_f32 = DeviceArray<float>::guarded(n);
      auto z_f32 = DeviceArray<float>::guarded(n);
      y_f32.poison_nan(stream);
      z_f32.poison_nan(stream);
      linear::convrot::apply_256(x_f32_d_buf.get(), y_f32.get(), rows, cols, stream);
      linear::convrot::apply_256(y_f32.get(), z_f32.get(), rows, cols, stream);
      gpu::sync_download(stream);
      y_f32.check_guards("convrot_f32_fwd");
      z_f32.check_guards("convrot_f32_inv");

      const std::vector<float> got_y_f32 = y_f32.download();
      const std::vector<float> got_z_f32 = z_f32.download();
      const double fwd_f32 = rel_l2(got_y_f32, ref_f32);
      const double inv_f32 = rel_l2(got_z_f32, x_f32_d);
      require(fwd_f32 <= 1e-5,
              "FP32 forward rel_l2=" + std::to_string(fwd_f32) + " M=" + std::to_string(rows) +
                  " K=" + std::to_string(cols));
      require(inv_f32 <= 1e-5,
              "FP32 involution rel_l2=" + std::to_string(inv_f32) + " M=" + std::to_string(rows) +
                  " K=" + std::to_string(cols));

      // In-place parity, graph capture parity, and butterfly-sign mutation kill-proof on representative shape.
      if (rows == 33 && cols == 2048) {
        auto inplace = DeviceArray<__nv_bfloat16>::guarded(n);
        inplace.upload(x_bf16);
        linear::convrot::apply_256(inplace.get(), inplace.get(), rows, cols, stream);
        gpu::sync_download(stream);
        inplace.check_guards("convrot_inplace");
        const auto got_in = inplace.download();
        require(std::memcmp(got_in.data(), got_y_bf16.data(), n * sizeof(__nv_bfloat16)) == 0,
                "in-place BF16 must be bit-exact with out-of-place");

        verify_graph_capture_parity(
            stream, [&] { linear::convrot::apply_256(x_bf16_d_buf.get(), y_bf16.get(), rows, cols, stream); },
            y_bf16, [] {});
        verify_graph_capture_parity(
            stream, [&] { linear::convrot::apply_256(x_f32_d_buf.get(), y_f32.get(), rows, cols, stream); },
            y_f32, [] {});

        std::vector<double> mutated_ref(n);
        convrot256_f64(x_f32_d.data(), mutated_ref.data(), rows, cols, true);
        const double bad_rel = rel_l2(got_y_f32, mutated_ref);
        require(bad_rel > 0.5,
                "mutation kill-proof: flipped butterfly sign must diverge (rel_l2=" + std::to_string(bad_rel) + ")");
      }
    }
  }
}

}  // namespace

int main() {
  return run_gpu("magi2_convrot_h256_oracle", [] {
    VramScope vram;
    auto stream = gpu::Stream::create();
    Rng rng(0xC0472560ULL);
    test_guards(stream);
    test_bf16_to_f16_parity_and_sat(rng, stream);
    test_convrot_matrix(rng, stream);
    stream.reset();
    vram.check_clean("magi2_convrot_h256_oracle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}

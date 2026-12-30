#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/capacity_host.h"
#include "kernels/linear/convrot.h"

#include <cuda_bf16.h>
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

  require(!error_of([&] { linear::convrot::apply_256(buf.get(), buf.get(), 1, 300, stream); }).empty(),
          "unaligned K=300 BF16 rejected");
  require(!error_of([&] { linear::convrot::apply_256(buf.get(), buf.get(), -1, 256, stream); }).empty(),
          "negative rows rejected");
  require(!error_of([&] { linear::convrot::apply_256(buf.get(), buf.get() + 128, 1, 256, stream); }).empty(),
          "partial overlap BF16 rejected");

  linear::convrot::apply_256(static_cast<const __nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), 0, 256,
                             stream);
  gpu::sync_download(stream);
}

void test_convrot_matrix(Rng& rng, cudaStream_t stream) {
  constexpr int k_cols_list[] = {256, 512, 2048, 6144};
  constexpr int k_rows_list[] = {1, 7, 31, 33, 129};

  for (int cols : k_cols_list) {
    for (int rows : k_rows_list) {
      const std::size_t n = sz(rows, cols);
      const std::vector<__nv_bfloat16> x_bf16 = randn_bf16(rng, n, 1.25);

      std::vector<double> x_bf16_d(n);
      for (std::size_t i = 0; i < n; ++i) x_bf16_d[i] = to_f64(x_bf16[i]);

      std::vector<double> ref_bf16(n);
      convrot256_f64(x_bf16_d.data(), ref_bf16.data(), rows, cols);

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

        std::vector<double> mutated_ref(n);
        convrot256_f64(x_bf16_d.data(), mutated_ref.data(), rows, cols, true);
        const double bad_rel = rel_l2(got_y_bf16, mutated_ref);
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
    test_convrot_matrix(rng, stream);
    stream.reset();
    vram.check_clean("magi2_convrot_h256_oracle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}

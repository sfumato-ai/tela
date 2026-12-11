#include "attn_oracle.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

constexpr double bar = 1e-12;

template <class T>
std::vector<T> read(std::ifstream& file, std::size_t count) {
  std::vector<T> out(count);
  file.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * sizeof(T)));
  return out;
}

}  // namespace

int main() {
  return test_gpu::run("kernels_attn_oracle", [] {
    const auto path = check::data("pattn1/goldens/oracle_cases.bin");
    std::ifstream file(path, std::ios::binary);
    const auto header = read<std::int32_t>(file, 2);
    check::require(header[0] == 0x41544E31, path.string() + ": bad magic");
    int failures = 0;
    for (int c = 0; c < header[1]; ++c) {
      const auto shape = read<std::int32_t>(file, 2);
      const int rows = shape[0], queries = shape[1];
      const double scale = read<double>(file, 1)[0];
      const auto query_rows = read<std::int32_t>(file, queries);
      const std::size_t n = std::size_t(rows) * tela::oracle::head_dim;
      const auto q = read<double>(file, n), k = read<double>(file, n), v = read<double>(file, n);
      const auto want = read<double>(file, std::size_t(queries ? queries : rows) * tela::oracle::head_dim);

      const std::span<const int> subset(query_rows);
      const double as_double = check::rel_l2(tela::oracle::exact(q.data(), k.data(), v.data(), rows, scale, subset), want);

      std::vector<__nv_bfloat16> qb(n), kb(n), vb(n);
      for (std::size_t i = 0; i < n; ++i) {
        qb[i] = __float2bfloat16(float(q[i]));
        kb[i] = __float2bfloat16(float(k[i]));
        vb[i] = __float2bfloat16(float(v[i]));
      }
      const double as_bf16 = check::rel_l2(tela::oracle::exact(qb.data(), kb.data(), vb.data(), rows, scale, subset), want);

      std::printf("case %d: rows %d queries %d: rel L2 vs torch FP64 SDPA %.3e (double input), %.3e (bf16 input), bar %.0e\n", c, rows,
                  queries ? queries : rows, as_double, as_bf16, bar);
      if (!(as_double <= bar) || !(as_bf16 <= bar)) ++failures;
    }
    check::require(failures == 0, std::to_string(failures) + " oracle cases exceeded bar");
  });
}

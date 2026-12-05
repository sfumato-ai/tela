#include "attn_oracle.h"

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

double rel_l2(const std::vector<double>& got, const std::vector<double>& want) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    diff += (got[i] - want[i]) * (got[i] - want[i]);
    norm += want[i] * want[i];
  }
  return std::sqrt(diff / norm);
}

}  // namespace

int main() {
  const char* root = std::getenv("H3_DATA");
  if (!root || !*root) {
    std::fprintf(stderr, "skipped: H3_DATA is not set (pattn1/goldens/oracle_cases.bin)\n");
    return 77;
  }
  const auto path = std::filesystem::path(root) / "pattn1/goldens/oracle_cases.bin";
  if (!std::filesystem::exists(path)) {
    std::fprintf(stderr, "skipped: %s is missing (python3 tools/capture/attn_goldens.py cases)\n", path.c_str());
    return 77;
  }
  std::ifstream file(path, std::ios::binary);
  const auto header = read<std::int32_t>(file, 2);
  if (header[0] != 0x41544E31) {
    std::fprintf(stderr, "%s: bad magic\n", path.c_str());
    return 1;
  }
  int failures = 0;
  for (int c = 0; c < header[1]; ++c) {
    const auto shape = read<std::int32_t>(file, 2);
    const int rows = shape[0], queries = shape[1];
    const double scale = read<double>(file, 1)[0];
    const auto query_rows = read<std::int32_t>(file, queries);
    const std::size_t n = std::size_t(rows) * h3::oracle::head_dim;
    const auto q = read<double>(file, n), k = read<double>(file, n), v = read<double>(file, n);
    const auto want = read<double>(file, std::size_t(queries ? queries : rows) * h3::oracle::head_dim);

    const std::span<const int> subset(query_rows);
    const double as_double = rel_l2(h3::oracle::exact(q.data(), k.data(), v.data(), rows, scale, subset), want);

    std::vector<__nv_bfloat16> qb(n), kb(n), vb(n);
    for (std::size_t i = 0; i < n; ++i) {
      qb[i] = __float2bfloat16(float(q[i]));
      kb[i] = __float2bfloat16(float(k[i]));
      vb[i] = __float2bfloat16(float(v[i]));
    }
    const double as_bf16 = rel_l2(h3::oracle::exact(qb.data(), kb.data(), vb.data(), rows, scale, subset), want);

    std::printf("case %d: rows %d queries %d: rel L2 vs torch FP64 SDPA %.3e (double input), %.3e (bf16 input), bar %.0e\n", c, rows,
                queries ? queries : rows, as_double, as_bf16, bar);
    if (!(as_double <= bar) || !(as_bf16 <= bar)) ++failures;
  }
  return failures ? 1 : 0;
}

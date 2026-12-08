#include "test_gpu_utils.h"
#include "core/check.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace h3;
using check::require;
using bf16 = __nv_bfloat16;

constexpr int width = 5376;
constexpr float eps = 1e-5f;
constexpr double floor_margin = 1.02;  // FP32 arithmetic flips a few BF16 roundings; the rest is the floor
constexpr std::uint64_t locked_hash = 0xa555cc8d74b6d5b7ull;  // the outputs of the build that cleared this file's checks, written down on purpose

struct Random {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uniform() { return float(next() >> 40) * (2.f / 16777216.f) - 1.f; }  // exact in FP32, in [-1, 1)
};

std::uint64_t hash = 14695981039346656037ull;

template <class T>
void lock(const std::vector<T>& values) {
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(values.data());
  for (std::size_t i = 0; i < values.size() * sizeof(T); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
}

template <class T>
T* upload(const std::vector<T>& host) {
  T* device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

template <class T>
std::vector<T> download(const T* device, std::size_t first, std::size_t count) {
  std::vector<T> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device + first, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

double rounded(double value) { return double(__bfloat162float(__float2bfloat16_rn(float(value)))); }

struct Error {
  double ours = 0, floor = 0, norm = 0;
  void add(double got, double want, double rounded_want) {
    ours += (got - want) * (got - want), floor += (rounded_want - want) * (rounded_want - want), norm += want * want;
  }
  void require_floor(const std::string& what, double margin) const {
    const double mine = std::sqrt(ours / norm), bar = std::sqrt(floor / norm) * margin;
    std::printf("  %-34s rel L2 %.3e  rounding floor %.3e  ratio %.4f\n", what.c_str(), mine, bar / margin, mine / (bar / margin));
    require(mine <= bar, what + ": over the rounding floor");
  }
};

std::vector<bf16> bf16_values(Random& random, std::size_t count, float scale, bool is_outlier) {
  std::vector<bf16> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float big = is_outlier && (i % width) % 97 == 0 ? 40.f : 1.f;
    out[i] = __float2bfloat16_rn(random.uniform() * scale * big);
  }
  return out;
}

std::vector<float> float_values(Random& random, std::size_t count, float scale) {
  std::vector<float> out(count);
  for (float& value : out) value = random.uniform() * scale;
  return out;
}

void check_project(int n, int outputs, std::uint64_t seed) {
  Random random{seed};
  const std::vector<float> curve = float_values(random, std::size_t(n) * 8, 1.f), bias = float_values(random, outputs, 1.f);
  const std::vector<bf16> w = bf16_values(random, std::size_t(outputs) * 8, 1.f, false);
  float *d_curve = upload(curve), *d_bias = upload(bias);
  bf16* d_w = upload(w);
  float* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, std::size_t(n) * outputs * sizeof(float)));
  norm::project_adaln(d_curve, n, d_w, d_bias, outputs, d_out, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<float> got = download(d_out, 0, std::size_t(n) * outputs);
  lock(got);
  Error error;
  for (int r = 0; r < n; ++r)
    for (int o = 0; o < outputs; ++o) {
      double want = bias[o];
      for (int k = 0; k < 8; ++k) want += double(curve[r * 8 + k]) * double(__bfloat162float(w[std::size_t(o) * 8 + k]));
      error.add(got[std::size_t(r) * outputs + o], want, double(float(want)));
    }
  error.require_floor("project_adaln n=" + std::to_string(n) + " outputs=" + std::to_string(outputs), floor_margin);
  for (void* p : {static_cast<void*>(d_curve), static_cast<void*>(d_w), static_cast<void*>(d_bias), static_cast<void*>(d_out)}) CUDA_CHECK(cudaFree(p));
}

std::vector<norm::Range> make_ranges(Random& random, int rows, int mods) {
  std::vector<int> cuts{0};
  for (int i = 1; i < mods; ++i) cuts.push_back(1 + int(random.next() % std::uint64_t(rows - 4)));
  cuts.push_back(rows - 3);
  std::sort(cuts.begin(), cuts.end());
  std::vector<norm::Range> ranges;
  for (int i = 0; i < mods; ++i) {
    const int begin = cuts[i] + (i == 1 ? 1 : 0);
    if (begin < cuts[i + 1]) ranges.push_back({begin, cuts[i + 1], i});
  }
  return ranges;
}

const norm::Range* range_of(const std::vector<norm::Range>& ranges, int row) {
  for (const norm::Range& range : ranges)
    if (row >= range.begin && row < range.end) return &range;
  return nullptr;
}

std::vector<int> sample(int rows, const std::vector<norm::Range>& ranges) {
  std::vector<int> picked;
  const int stride = rows <= 20000 ? 1 : 997;
  for (int r = 0; r < rows; r += stride) picked.push_back(r);
  for (int r = 0; r < 64; ++r) picked.push_back(r), picked.push_back(rows - 1 - r);
  for (const norm::Range& range : ranges)
    for (int r : {range.begin - 1, range.begin, range.end - 1, range.end})
      if (r >= 0 && r < rows) picked.push_back(r);
  std::sort(picked.begin(), picked.end());
  picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
  return picked;
}

struct Rows {
  int rows, mods, stride;  // stride 0: one vector for every row (the refiner)
  bool is_plain;           // zero shift and scale, gate of one
  std::uint64_t seed;
};

void check_rows(const Rows& c) {
  Random random{c.seed};
  const int pattern_rows = std::min(c.rows, 4096);  // the data repeats every 4096 rows: big cases fill without a huge host copy
  const std::vector<bf16> x = bf16_values(random, std::size_t(pattern_rows) * width, 1.f, true);
  const std::vector<bf16> y = bf16_values(random, std::size_t(pattern_rows) * width, 3.f, true);
  const std::vector<bf16> weight = bf16_values(random, width, 1.f, false);
  const int table_stride = c.stride == 0 ? 0 : 6 * width;
  std::vector<float> table = float_values(random, std::size_t(c.mods) * 6 * width, 1.5f);
  if (c.is_plain) {
    std::fill(table.begin(), table.begin() + 2 * width, 0.f);
    std::fill(table.begin() + 2 * width, table.begin() + 3 * width, 1.f);
  }
  const std::vector<norm::Range> ranges = c.is_plain ? std::vector<norm::Range>{{0, c.rows, 0}} : make_ranges(random, c.rows, c.mods);
  const std::vector<int> picked = sample(c.rows, ranges);

  const std::size_t bytes = std::size_t(c.rows) * width * sizeof(bf16);
  bf16 *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, bytes)), CUDA_CHECK(cudaMalloc(&d_y, bytes)), CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemset(d_out, 0x7F, bytes));
  for (int r = 0; r < c.rows; r += pattern_rows) {
    const std::size_t n = std::size_t(std::min(pattern_rows, c.rows - r)) * width;
    CUDA_CHECK(cudaMemcpy(d_x + std::size_t(r) * width, x.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y + std::size_t(r) * width, y.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
  }
  bf16* d_weight = upload(weight);
  float* d_table = upload(table);
  norm::Range* d_ranges = upload(ranges);
  const float *shift = d_table, *scale = d_table + width, *gate = d_table + 2 * width;

  norm::modulate(d_x, d_weight, eps, shift, scale, table_stride, d_ranges, int(ranges.size()), width, d_out, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  Error modulated, gated;
  std::vector<bf16> small_out, small_x;
  for (int row : picked) {
    const std::vector<bf16> got = download(d_out, std::size_t(row) * width, width);
    const bf16* in = &x[std::size_t(row % pattern_rows) * width];
    const norm::Range* range = range_of(ranges, row);
    if (!range) {
      for (const bf16& value : got) require(std::memcmp(&value, "\x7F\x7F", 2) == 0, "modulate wrote a row no range covers: row " + std::to_string(row));
      continue;
    }
    double sum = 0;
    for (int i = 0; i < width; ++i) sum += double(__bfloat162float(in[i])) * double(__bfloat162float(in[i]));
    const double inverse = 1.0 / std::sqrt(sum / width + double(eps));
    const float* row_table = &table[std::size_t(range->mod) * table_stride];
    for (int i = 0; i < width; ++i) {
      const double want = double(__bfloat162float(in[i])) * inverse * double(__bfloat162float(weight[i])) * (1.0 + double(row_table[width + i])) + double(row_table[i]);
      modulated.add(__bfloat162float(got[i]), want, rounded(want));
    }
    if (c.rows <= 20000) small_out.insert(small_out.end(), got.begin(), got.end());
  }
  const std::string label = std::to_string(c.rows) + " rows, " + std::to_string(c.mods) + " mod" + (c.stride ? "" : ", stride 0");
  modulated.require_floor("modulate " + label, floor_margin);
  lock(small_out);

  norm::gate(d_x, d_y, gate, table_stride, d_ranges, int(ranges.size()), width, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (int row : picked) {
    const std::vector<bf16> got = download(d_x, std::size_t(row) * width, width);
    const std::size_t at = std::size_t(row % pattern_rows) * width;
    const norm::Range* range = range_of(ranges, row);
    for (int i = 0; i < width; ++i) {
      if (!range) {
        require(std::memcmp(&got[i], &x[at + i], 2) == 0, "gate changed a row no range covers: row " + std::to_string(row));
        continue;
      }
      const double want = double(__bfloat162float(x[at + i])) +
                          double(__bfloat162float(y[at + i])) * double(table[std::size_t(range->mod) * table_stride + 2 * width + i]);
      gated.add(__bfloat162float(got[i]), want, rounded(want));
    }
    if (c.rows <= 20000) small_x.insert(small_x.end(), got.begin(), got.end());
  }
  gated.require_floor("gate " + label, floor_margin);
  lock(small_x);

  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_y), static_cast<void*>(d_out), static_cast<void*>(d_weight),
                  static_cast<void*>(d_table), static_cast<void*>(d_ranges)})
    CUDA_CHECK(cudaFree(p));
}

}  // namespace

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_norm", [fast] {
    if (fast) {
      check_project(2, 1000, 7);
      check_rows({.rows = 128, .mods = 3, .stride = 6 * width, .is_plain = false, .seed = 203u});
      check_rows({.rows = 128, .mods = 1, .stride = 0, .is_plain = true, .seed = 300u});
    } else {
      for (int n : {1, 2, 4, 12}) check_project(n, 96768, 100 + n);
      check_project(3, 1000, 7);
      for (int mods : {1, 2, 3, 5, 12}) check_rows({.rows = 3000 + 37 * mods, .mods = mods, .stride = 6 * width, .is_plain = false, .seed = 200u + mods});
      check_rows({.rows = 2500, .mods = 1, .stride = 0, .is_plain = true, .seed = 300});
      check_rows({.rows = 410001, .mods = 12, .stride = 6 * width, .is_plain = false, .seed = 400});

      const bf16 dummy{};
      require(!check::error_of([&] { norm::modulate(&dummy, &dummy, eps, nullptr, nullptr, 0, nullptr, 0, 5375, nullptr, nullptr); }).empty(),
              "a width that is not a multiple of 8 must throw");
      std::printf("output hash %016llx (locked %016llx)\n", static_cast<unsigned long long>(hash), static_cast<unsigned long long>(locked_hash));
      require(hash == locked_hash, "outputs changed from the locked build: if on purpose, write the new hash into locked_hash");
    }

    {
      Random rnd{999};
      const int n_rows = fast ? 64 : 512;
      constexpr int n_mods = 24;
      const int stride = 6 * width;
      const std::vector<bf16> x = bf16_values(rnd, std::size_t(n_rows) * width, 1.f, true);
      const std::vector<bf16> y = bf16_values(rnd, std::size_t(n_rows) * width, 2.f, false);
      const std::vector<bf16> w = bf16_values(rnd, width, 1.f, false);
      const std::vector<float> tbl = float_values(rnd, std::size_t(n_mods) * stride, 1.f);
      std::vector<std::int32_t> row_mod(n_rows);
      std::vector<norm::Range> ranges;
      for (int r = 0; r < n_rows; ++r) {
        row_mod[r] = (r * 7 + 3) % n_mods;
        ranges.push_back({r, r + 1, row_mod[r]});
      }
      bf16 *dx = upload(x), *dx2 = upload(x), *dy = upload(y), *dw = upload(w), *do1 = nullptr, *do2 = nullptr;
      CUDA_CHECK(cudaMalloc(&do1, x.size() * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&do2, x.size() * sizeof(bf16)));
      float* dtbl = upload(tbl);
      norm::Range* drng = upload(ranges);
      std::int32_t* drm = upload(row_mod);

      norm::modulate(dx, dw, eps, dtbl, dtbl + width, stride, drng, int(ranges.size()), width, do1, nullptr);
      norm::modulate_rows(dx, dw, eps, dtbl, dtbl + width, stride, drm, n_rows, width, do2, nullptr);
      norm::gate(dx, dy, dtbl + 2 * width, stride, drng, int(ranges.size()), width, nullptr);
      norm::gate_rows(dx2, dy, dtbl + 2 * width, stride, drm, n_rows, width, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());

      const std::vector<bf16> o1 = download(do1, 0, x.size()), o2 = download(do2, 0, x.size());
      const std::vector<bf16> g1 = download(dx, 0, x.size()), g2 = download(dx2, 0, x.size());
      require(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(bf16)) == 0, "modulate_rows bit-identical to modulate");
      require(std::memcmp(g1.data(), g2.data(), g1.size() * sizeof(bf16)) == 0, "gate_rows bit-identical to gate");
      for (void* p : {static_cast<void*>(dx), static_cast<void*>(dx2), static_cast<void*>(dy), static_cast<void*>(dw),
                      static_cast<void*>(do1), static_cast<void*>(do2), static_cast<void*>(dtbl),
                      static_cast<void*>(drng), static_cast<void*>(drm)})
        CUDA_CHECK(cudaFree(p));
    }
  });
}

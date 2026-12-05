// usage: opbench [--rows 30310] [--seconds 1.0] [--rounds 3] [--chunk 4096] [--ops a,b,...] [--once]
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "core/check.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace h3;
constexpr int hidden = 5376, attn_width = 7168, ffn = 14336;

template <class T>
T* device(std::size_t count) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

// Activations shaped like the DiT: each row has its own size and every 97th channel is 15x larger, so the per-row
// peak and the rotation see outliers as in the real tensors. Counter-based, so every build sees the same values.
__device__ float uniform(std::uint64_t i) {
  i = (i ^ (i >> 33)) * 0xff51afd7ed558ccdull;
  i = (i ^ (i >> 33)) * 0xc4ceb9fe1a85ec53ull;
  return float((i ^ (i >> 33)) >> 40) * 0x1.0p-24f;
}
__global__ void fill_rows(__nv_bfloat16* x, std::size_t rows, int cols, std::uint64_t seed, float base) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < rows * cols; i += std::size_t(gridDim.x) * blockDim.x) {
    const std::size_t row = i / cols, col = i % cols;
    const float size = base * (0.1f + 3.f * uniform(seed * 7919 + row));
    const float g = (uniform(seed + 4 * i) + uniform(seed + 4 * i + 1) + uniform(seed + 4 * i + 2) + uniform(seed + 4 * i + 3) - 2.f) * 1.7320508f;
    x[i] = __float2bfloat16_rn(size * g * (col % 97 == 5 ? 15.f : 1.f));
  }
}
__global__ void fill_floats(float* x, std::size_t n, std::uint64_t seed, float scale) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x)
    x[i] = scale * (2.f * uniform(seed + i) - 1.f);
}

__global__ void stream(const uint4* in, std::size_t in_vectors, uint4* out, std::size_t out_vectors) {
  const std::size_t threads = std::size_t(gridDim.x) * blockDim.x, t = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  uint4 acc{0, 0, 0, 0};
  const std::size_t n = in_vectors > out_vectors ? in_vectors : out_vectors;
  for (std::size_t i = t; i < n; i += threads) {
    if (i < in_vectors) {
      const uint4 v = in[i];
      acc.x ^= v.x, acc.y ^= v.y, acc.z ^= v.z, acc.w ^= v.w;
    }
    if (i < out_vectors) out[i] = acc;
  }
}

std::uint64_t hash_bytes(const void* device_pointer, std::size_t bytes) {
  std::vector<unsigned char> host(bytes);
  CUDA_CHECK(cudaMemcpy(host.data(), device_pointer, bytes, cudaMemcpyDeviceToHost));
  std::uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : host) h = (h ^ c) * 0x100000001b3ull;
  return h;
}

template <class Call>
std::vector<double> sample_ms(Call&& call, double seconds) {
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  auto time_calls = [&](int count) {
    CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < count; ++i) call();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return double(ms);
  };
  time_calls(1);
  const int count = std::max(1, int(5.0 / time_calls(1)));
  std::vector<double> samples;
  for (double total = 0; total < seconds * 1e3;) {
    samples.push_back(time_calls(count) / count);
    total += samples.back() * count;
  }
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
  // Keep the second half: the 3090 is power-bound and the first milliseconds run at boost clock.
  return std::vector<double>(samples.begin() + samples.size() / 2, samples.end());
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Op {
  std::string name;
  double read_bytes, write_bytes;
  std::function<void()> call;
  std::function<std::uint64_t()> hash;
};

}  // namespace

int main(int argc, char** argv) {
  int rows = 30310, rounds = 3, mlp_rows = 4096;
  double seconds = 1.0;
  bool is_once = false;
  std::string only;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rows") rows = std::atoi(argv[++i]);
    else if (a == "--seconds") seconds = std::atof(argv[++i]);
    else if (a == "--rounds") rounds = std::atoi(argv[++i]);
    else if (a == "--ops") only = std::string(",") + argv[++i] + ",";
    else if (a == "--once") is_once = true;
    else if (a == "--chunk") mlp_rows = std::atoi(argv[++i]);
  }
  cudaStream_t s = 0;
  const std::size_t R = rows;
  auto* h = device<__nv_bfloat16>(R * hidden);
  auto* h_seed = device<__nv_bfloat16>(R * hidden);
  auto* h1 = device<__nv_bfloat16>(R * hidden);
  auto* y = device<__nv_bfloat16>(R * hidden);
  auto* attn = device<__nv_bfloat16>(R * attn_width);
  auto* fc1 = device<__nv_bfloat16>(std::size_t(mlp_rows) * 2 * ffn);
  auto* w_fc1 = device<std::int8_t>(std::size_t(2 * ffn) * hidden);
  auto* w_fc2 = device<std::int8_t>(std::size_t(hidden) * ffn);
  auto* w_scale = device<float>(2 * ffn);
  CUDA_CHECK(cudaMemset(w_fc1, 1, std::size_t(2 * ffn) * hidden));
  CUDA_CHECK(cudaMemset(w_fc2, 1, std::size_t(hidden) * ffn));
  CUDA_CHECK(cudaMemset(w_scale, 0, 2 * ffn * sizeof(float)));
  auto* gemm_out = device<__nv_bfloat16>(std::size_t(mlp_rows) * 2 * ffn);
  auto* norm_w = device<__nv_bfloat16>(hidden);
  const int timesteps = 4, tables = timesteps * 3;
  auto* table = device<float>(std::size_t(tables) * 6 * hidden);
  const std::size_t code_bytes = std::max(linear::coded_bytes(linear::Format::int8, linear::Input::plain, rows, attn_width),
                                          linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, mlp_rows, ffn));
  void* codes = device<unsigned char>(code_bytes + (1 << 20));

  fill_rows<<<1024, 256>>>(h_seed, R, hidden, 11, 1.f);
  fill_rows<<<1024, 256>>>(h1, R, hidden, 12, 1.f);
  fill_rows<<<1024, 256>>>(y, R, hidden, 13, 0.5f);
  fill_rows<<<1024, 256>>>(attn, R, attn_width, 14, 1.f);
  fill_rows<<<1024, 256>>>(fc1, mlp_rows, 2 * ffn, 15, 1.f);
  fill_rows<<<64, 256>>>(norm_w, 1, hidden, 16, 0.3f);
  fill_floats<<<1024, 256>>>(table, std::size_t(tables) * 6 * hidden, 17, 0.2f);
  CUDA_CHECK(cudaMemcpy(h, h_seed, R * hidden * 2, cudaMemcpyDeviceToDevice));

  std::vector<norm::Range> host_ranges;
  const double cuts[] = {0, 0.095, 0.125, 0.133, 0.307, 0.315, 1.0};
  for (int i = 0; i + 1 < int(std::size(cuts)); ++i)
    host_ranges.push_back({int(cuts[i] * rows), int(cuts[i + 1] * rows), (i * 5) % tables});
  host_ranges.back().end = rows;
  auto* ranges = device<norm::Range>(host_ranges.size());
  CUDA_CHECK(cudaMemcpy(ranges, host_ranges.data(), host_ranges.size() * sizeof(norm::Range), cudaMemcpyHostToDevice));
  const int count = int(host_ranges.size()), stride = 6 * hidden;
  CUDA_CHECK(cudaDeviceSynchronize());

  const double bf = 2.0, rowsd = double(rows);
  auto norm_args = [&](bool has_residual, int first) {
    linear::Norm n{.weight = norm_w, .eps = 1e-5f, .shift = table + first * hidden, .scale = table + (first + 1) * hidden,
                   .stride = stride, .ranges = ranges, .count = count};
    if (has_residual) n.residual = linear::Residual{.y = y, .gate = table + 2 * hidden};
    return n;
  };
  auto codes_hash = [&](int cols, int n) {
    const std::size_t at = (std::size_t(n) * cols + 255) / 256 * 256;
    return hash_bytes(codes, std::size_t(n) * cols) ^ (hash_bytes(static_cast<char*>(codes) + at, std::size_t(n) * 4) * 31);
  };
  const int last_chunk = rows - (rows - 1) / mlp_rows * mlp_rows;
  auto quantize_fc2 = [&] {
    for (int begin = 0; begin < rows; begin += mlp_rows) {
      const int n = std::min(mlp_rows, rows - begin);
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::swiglu, fc1, n, ffn, codes, s);
    }
  };
  auto gemm_chunks = [&](int n_out, int k, std::int8_t* w, __nv_bfloat16* out) {
    const linear::Weight weight{.codes = w, .scale = w_scale, .rows = n_out, .cols = k};
    for (int begin = 0; begin < rows; begin += mlp_rows) {
      const int n = std::min(mlp_rows, rows - begin);
      const std::size_t at = (std::size_t(n) * k + 255) / 256 * 256;
      const linear::Coded coded{.codes = codes, .scale = reinterpret_cast<const float*>(static_cast<char*>(codes) + at), .rows = n, .cols = k};
      linear::multiply(linear::Format::int8, linear::Path::base, coded, weight, out, s);
    }
  };
  std::vector<Op> ops = {
      {"gemm_fc1", 0, 0, [&] { gemm_chunks(2 * ffn, hidden, w_fc1, gemm_out); }, [&] { return std::uint64_t(0); }},
      {"gemm_fc2", 0, 0, [&] { gemm_chunks(hidden, ffn, w_fc2, gemm_out); }, [&] { return std::uint64_t(0); }},
      {"modulate", rowsd * hidden * bf, rowsd * hidden * bf,
       [&] { norm::modulate(h, norm_w, 1e-5f, table, table + hidden, stride, ranges, count, hidden, h1, s); },
       [&] { return hash_bytes(h1, R * hidden * 2); }},
      {"quant_5376", rowsd * hidden * bf, rowsd * hidden,
       [&] { linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, h1, rows, hidden, codes, s); },
       [&] { return codes_hash(hidden, rows); }},
      {"quant_7168", rowsd * attn_width * bf, rowsd * attn_width,
       [&] { linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, attn, rows, attn_width, codes, s); },
       [&] { return codes_hash(attn_width, rows); }},
      {"gate", rowsd * hidden * bf * 2, rowsd * hidden * bf,
       [&] { norm::gate(h, y, table + 2 * hidden, stride, ranges, count, hidden, s); },
       [&] { return hash_bytes(h, R * hidden * 2); }},
      {"quant_fc2", rowsd * 2 * ffn * bf, rowsd * ffn, quantize_fc2, [&] { return codes_hash(ffn, last_chunk); }},
      {"mod_quant", rowsd * hidden * bf * 2, rowsd * hidden * (bf + 1),
       [&] {
         norm::modulate(h, norm_w, 1e-5f, table, table + hidden, stride, ranges, count, hidden, h1, s);
         linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, h1, rows, hidden, codes, s);
       },
       [&] { return codes_hash(hidden, rows); }},
      {"gate_mod_quant", rowsd * hidden * bf * 4, rowsd * hidden * (2 * bf + 1),
       [&] {
         norm::gate(h, y, table + 2 * hidden, stride, ranges, count, hidden, s);
         norm::modulate(h, norm_w, 1e-5f, table + 3 * hidden, table + 4 * hidden, stride, ranges, count, hidden, h1, s);
         linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, h1, rows, hidden, codes, s);
       },
       [&] { return codes_hash(hidden, rows) ^ hash_bytes(h, R * hidden * 2) * 3; }},
      {"mlp", 0, 0,
       [&] {
         const linear::Weight fc1_w{.codes = w_fc1, .scale = w_scale, .rows = 2 * ffn, .cols = hidden};
         const linear::Weight fc2_w{.codes = w_fc2, .scale = w_scale, .rows = hidden, .cols = ffn};
         for (int begin = 0; begin < rows; begin += mlp_rows) {
           const int n = std::min(mlp_rows, rows - begin);
           const std::size_t at = (std::size_t(n) * hidden + 255) / 256 * 256;
           const linear::Coded in{.codes = codes, .scale = reinterpret_cast<const float*>(static_cast<char*>(codes) + at), .rows = n, .cols = hidden};
           linear::multiply(linear::Format::int8, linear::Path::base, in, fc1_w, fc1, s);
           const linear::Coded mid = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::swiglu, fc1, n, ffn, codes, s);
           linear::multiply(linear::Format::int8, linear::Path::base, mid, fc2_w, gemm_out, s);
         }
       },
       [&] { return std::uint64_t(0); }},
      {"modq", rowsd * hidden * bf, rowsd * hidden,
       [&] { linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_args(false, 0), h, 0, rows, hidden, codes, s); },
       [&] { return codes_hash(hidden, rows); }},
      {"gmq", rowsd * hidden * bf * 2, rowsd * hidden * (bf + 1),
       [&] { linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_args(true, 3), h, 0, rows, hidden, codes, s); },
       [&] { return codes_hash(hidden, rows) ^ hash_bytes(h, R * hidden * 2) * 3; }},
      {"mlp_gmq", 0, 0,
       [&] {
         const linear::Weight fc1_w{.codes = w_fc1, .scale = w_scale, .rows = 2 * ffn, .cols = hidden};
         const linear::Weight fc2_w{.codes = w_fc2, .scale = w_scale, .rows = hidden, .cols = ffn};
         const linear::Norm n2 = norm_args(true, 3);
         for (int begin = 0; begin < rows; begin += mlp_rows) {
           const int n = std::min(mlp_rows, rows - begin);
           const linear::Coded in = linear::quantize_norm(linear::Format::int8, linear::Path::base, n2, h, begin, n, hidden, codes, s);
           linear::multiply(linear::Format::int8, linear::Path::base, in, fc1_w, fc1, s);
           const linear::Coded mid = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::swiglu, fc1, n, ffn, codes, s);
           linear::multiply(linear::Format::int8, linear::Path::base, mid, fc2_w, gemm_out, s);
         }
       },
       [&] { return std::uint64_t(0); }},
      {"gemm_fc2_gate", 0, 0,
       [&] {
         const linear::Weight weight{.codes = w_fc2, .scale = w_scale, .rows = hidden, .cols = ffn};
         for (int begin = 0; begin < rows; begin += mlp_rows) {
           const int n = std::min(mlp_rows, rows - begin);
           const std::size_t at = (std::size_t(n) * ffn + 255) / 256 * 256;
           const linear::Coded coded{.codes = codes, .scale = reinterpret_cast<const float*>(static_cast<char*>(codes) + at), .rows = n, .cols = ffn};
           const linear::Gate g{.h = h, .table = table + 5 * hidden, .stride = stride, .ranges = ranges, .count = count, .begin = begin};
           linear::multiply_gate(linear::Format::int8, linear::Path::base, coded, weight, g, s);
         }
       },
       [&] { return hash_bytes(h, R * hidden * 2); }},
  };

  for (Op& op : ops) {
    if (!only.empty() && only.find("," + op.name + ",") == std::string::npos) continue;
    CUDA_CHECK(cudaMemcpy(h, h_seed, R * hidden * 2, cudaMemcpyDeviceToDevice));
    if (op.name == "quant_5376") norm::modulate(h, norm_w, 1e-5f, table, table + hidden, stride, ranges, count, hidden, h1, s);
    op.call();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("{\"op\": \"%s\", \"rows\": %d, \"chunk\": %d, \"hash\": \"%016llx\"}\n", op.name.c_str(), rows, mlp_rows, (unsigned long long)op.hash());
  }
  if (only.empty() || only.find(",gmq,") != std::string::npos) {
    const std::size_t at = (R * hidden + 255) / 256 * 256;
    CUDA_CHECK(cudaMemcpy(h, h_seed, R * hidden * 2, cudaMemcpyDeviceToDevice));
    linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_args(true, 3), h, 0, rows, hidden, codes, s);
    std::vector<std::int8_t> full_codes(R * hidden);
    std::vector<float> full_scale(R);
    CUDA_CHECK(cudaMemcpy(full_codes.data(), codes, full_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(full_scale.data(), static_cast<char*>(codes) + at, R * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h, h_seed, R * hidden * 2, cudaMemcpyDeviceToDevice));
    bool is_equal = true;
    for (int begin = 0; begin < rows; begin += mlp_rows) {
      const int n = std::min(mlp_rows, rows - begin);
      const std::size_t chunk_at = (std::size_t(n) * hidden + 255) / 256 * 256;
      linear::quantize_norm(linear::Format::int8, linear::Path::base, norm_args(true, 3), h, begin, n, hidden, codes, s);
      std::vector<std::int8_t> c(std::size_t(n) * hidden);
      std::vector<float> sc(n);
      CUDA_CHECK(cudaMemcpy(c.data(), codes, c.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sc.data(), static_cast<char*>(codes) + chunk_at, std::size_t(n) * 4, cudaMemcpyDeviceToHost));
      is_equal = is_equal && std::memcmp(c.data(), full_codes.data() + std::size_t(begin) * hidden, c.size()) == 0 &&
                 std::memcmp(sc.data(), full_scale.data() + begin, sc.size() * 4) == 0;
    }
    std::printf("{\"check\": \"gmq chunks of %d rows equal the full run\", \"pass\": %s}\n", mlp_rows, is_equal ? "true" : "false");
  }
  if (is_once) {
    for (Op& op : ops)
      if (only.empty() || only.find("," + op.name + ",") != std::string::npos) op.call();
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  }

  int device_id = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&device_id));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id));
  auto* floor_in = device<uint4>(std::size_t(rows) * 2 * ffn * 2 / 16 + 16);
  auto* floor_out = device<uint4>(std::size_t(rows) * attn_width * 2 / 16 + 16);
  std::mt19937 shuffle(20261127);
  for (int round = 0; round < rounds; ++round) {
    std::vector<int> order(ops.size());
    for (std::size_t i = 0; i < ops.size(); ++i) order[i] = int(i);
    std::shuffle(order.begin(), order.end(), shuffle);
    for (int i : order) {
      Op& op = ops[i];
      if (!only.empty() && only.find("," + op.name + ",") == std::string::npos) continue;
      const double ms = median(sample_ms(op.call, seconds));
      const std::size_t in_v = std::size_t(op.read_bytes / 16), out_v = std::size_t(op.write_bytes / 16);
      const double floor_ms = median(sample_ms([&] { stream<<<sms * 8, 256, 0, s>>>(floor_in, in_v, floor_out, out_v); }, seconds / 2));
      std::printf("{\"round\": %d, \"op\": \"%s\", \"rows\": %d, \"chunk\": %d, \"ms\": %.4f, \"floor_ms\": %.4f, \"ratio\": %.3f, \"GBps\": %.1f}\n",
                  round, op.name.c_str(), rows, mlp_rows, ms, floor_ms, ms / floor_ms, (op.read_bytes + op.write_bytes) / (ms * 1e-3) / 1e9);
      std::fflush(stdout);
    }
  }
  return 0;
}

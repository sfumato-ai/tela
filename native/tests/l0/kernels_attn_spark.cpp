#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "reblock_probe.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;

constexpr int heads = 56;
constexpr float topk = 0.2f;  // the default render's share of video key tiles

int key_amplitude(int row, int h, int tokens) {
  if (row % attn::tile == attn::tile / 2) return 0;
  if (row == tokens - 1 - h) return 12;
  if (row % 4096 == 7 + h) return 9;
  return 1 + (row + h) % 3;
}

template <class T>
std::vector<T> synthetic_keys(int rows, int tokens, int group, int h0) {
  std::vector<T> keys(std::size_t(rows) * group * attn::head_dim, T(0.f));
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < group; ++h) {
      const int amplitude = key_amplitude(r, h0 + h, tokens);
      const int col = (r * 17 + r / 61 + h0 + h) % 64;
      T* key = keys.data() + (std::size_t(r) * group + h) * attn::head_dim;
      key[col] = T(float(amplitude));
      key[64 + col] = T(float(r % 2 ? -amplitude : amplitude));
    }
  }
  return keys;
}

void check_permutation(const std::vector<std::int32_t>& perm, int tokens, int group) {
  const int rest = tokens % attn::tile;
  for (int h = 0; h < group; ++h) {
    auto first = perm.begin() + std::size_t(h) * tokens;
    std::vector<bool> seen(tokens);
    for (auto it = first; it != first + tokens; ++it) {
      if (*it < 0 || *it >= tokens || seen[*it]) throw std::runtime_error("invalid Spark permutation at head " + std::to_string(h));
      seen[*it] = true;
    }
    if (!rest) continue;
    // All sampled queries are zero, so the fitted factor is a scalar identity. Norm ranks follow key amplitude.
    std::vector<int> rank(tokens);
    std::iota(rank.begin(), rank.end(), 0);
    std::partial_sort(rank.begin(), rank.begin() + rest, rank.end(), [&](int a, int b) {
      const int x = key_amplitude(a, h, tokens), y = key_amplitude(b, h, tokens);
      return x == y ? a < b : x > y;
    });
    std::sort(rank.begin(), rank.begin() + rest);
    require(std::equal(rank.begin(), rank.begin() + rest, first + tokens - rest), "Spark aside tail differs from top projected norms");
  }
}

void check_chunked(const attn::Domain& domain, void* workspace, std::int32_t* perm) {
  constexpr int group = 2;
  const int tokens = domain.video_tokens;
  DeviceBuf<__nv_bfloat16> q_samples(std::size_t(tokens / attn::tile) * group * attn::head_dim);
  q_samples.zero();
  DeviceBuf<float> scales(std::vector<float>(std::size_t(tokens) * group, 1.f));
  for (int h0 = 0; h0 < domain.heads; h0 += group) {
    DeviceBuf<std::int8_t> keys(synthetic_keys<std::int8_t>(tokens, tokens, group, h0));
    attn::Domain local = domain;
    local.heads = group;
    attn::reblock_chunked(q_samples.ptr, keys.ptr, scales.ptr, local, workspace, perm + std::size_t(h0) * tokens, nullptr);
  }
}

struct Synthetic {
  int tokens, heads;
  bool attend = false, chunked = false, parity = false;
};

void synthetic_case(Synthetic test) {
  const int tokens = test.tokens, group = test.heads;
  const int rows = tokens + 128;
  std::vector<std::int32_t> order(tokens), samples(tokens / attn::tile);
  std::iota(order.begin(), order.end(), 0);
  for (int i = 0; i < int(samples.size()); ++i) samples[i] = (i * attn::tile) + attn::tile / 2;
  DeviceBuf<std::int32_t> d_rows(order), d_samples(samples);
  const attn::Domain domain{d_rows.ptr, d_samples.ptr, tokens, group};
  DeviceBuf<__nv_bfloat16> keys(synthetic_keys<__nv_bfloat16>(rows, tokens, group, 0));
  const attn::Source src{.q = keys.ptr, .k = keys.ptr, .v = keys.ptr, .row_stride = 1LL * group * attn::head_dim,
                         .head_stride = attn::head_dim, .input = attn::Input::normed, .queries = rows};
  DeviceBuf<std::int32_t> perm(std::size_t(tokens) * group);
  {
    DeviceBuf<std::byte> workspace(attn::reblock_bytes(tokens, group));
    attn::reblock(src, domain, nullptr, workspace.ptr, perm.ptr, perm.ptr, nullptr);
    const auto expected = perm.download();
    check_permutation(expected, tokens, group);
    if (test.parity) {
      perm.fill_byte(0xff);
      attn::reblock_probed(src, domain, nullptr, workspace.ptr, perm.ptr, perm.ptr, nullptr, nullptr, nullptr, true);
      require(perm.download() == expected, "global and shared level permutations differ");
    }
    if (test.chunked) {
      perm.fill_byte(0xff);
      check_chunked(domain, workspace.ptr, perm.ptr);
      require(perm.download() == expected, "grouped chunked and direct permutations differ");
    }
  }
  if (test.attend) {
    DeviceBuf<std::byte> workspace(attn::spark_bytes(rows, group));
    DeviceBuf<__nv_bfloat16> out(keys.count);
    out.fill_byte(0xff);
    const attn::SparkArgs args{rows, group, tokens, 1.f / float(tokens / attn::tile), perm.ptr, perm.ptr};
    attn::spark::attend(src, args, workspace.ptr, out.ptr, nullptr);
    const auto values = out.download();
    require(std::all_of(values.begin(), values.end(), [](auto x) { return std::isfinite(__bfloat162float(x)); }),
            "Spark attention produced a nonfinite or unwritten row");
  }
}

void synthetic_suite() {
  const auto error = check::error_of([] {
    attn::chunked::spark_begin(attn::Path::mma_int8, attn::spark_max_total_rows + 1, 1, 2, 218280, topk, false,
                               false, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                               nullptr, nullptr, 0.f, nullptr, nullptr, nullptr, nullptr);
  });
  require(error == "spark_begin: more rows than 16-bit key tile ids reach", "chunked Spark total-row guard");
  const int cap = attn::spark_max_sparse_rows();
  const int node_cap = attn::spark_max_node_rows();
  if (cap == 0) {
    const auto capacity_error = check::error_of([] { synthetic_case({.tokens = 2048, .heads = 2}); });
    require(capacity_error == "reblock: video rows exceed device capacity", "Spark zero-capacity reblock guard");
    return;
  }
  synthetic_case({.tokens = 2048, .heads = 2});
  synthetic_case({.tokens = 197632, .heads = 2});
  const std::int64_t shared = std::int64_t(attn::spark_fanout) * node_cap;
  if (shared <= attn::spark_max_total_rows && shared + attn::tile <= cap) {
    synthetic_case({.tokens = int(shared), .heads = 2, .attend = true, .parity = true});
    synthetic_case({.tokens = int(shared + attn::tile), .heads = 2, .attend = true});
  }
  for (const int group : {2, 4}) synthetic_case({.tokens = 218280, .heads = group, .attend = true, .chunked = true});
  CUDA_CHECK(cudaGetLastError());
}

template <class T>
test_gpu::DeviceBuf<T> upload(const TensorView& view) {
  test_gpu::DeviceBuf<T> device(view.bytes / sizeof(T));
  CUDA_CHECK(cudaMemcpy(device.ptr, view.data, view.bytes, cudaMemcpyHostToDevice));
  return device;
}

struct Case {
  std::string name;
  int rows = 0, video_tokens = 0;
  test_gpu::DeviceBuf<__nv_bfloat16> q, k, v, out;
  test_gpu::DeviceBuf<std::int32_t> query_permutation, key_permutation;
  test_gpu::DeviceBuf<std::byte> workspace;

  Case(const std::string& label, const Safetensors& file) : name(label) {
    const TensorView& shape = file.at("q");
    require(shape.shape.size() == 4 && shape.shape[2] == heads && shape.shape[3] == attn::head_dim, name + ": q is not [1, rows, 56, 128]");
    rows = int(shape.shape[1]);
    video_tokens = int(file.at("query_permutation").shape[2]);
    q = upload<__nv_bfloat16>(shape);
    k = upload<__nv_bfloat16>(file.at("k"));
    v = upload<__nv_bfloat16>(file.at("v"));
    query_permutation = upload<std::int32_t>(file.at("query_permutation"));
    key_permutation = upload<std::int32_t>(file.at("key_permutation"));
    out = test_gpu::DeviceBuf<__nv_bfloat16>(std::size_t(rows) * heads * attn::head_dim);
    workspace = test_gpu::DeviceBuf<std::byte>(attn::spark_bytes(rows, heads));
  }
  Case(const Case&) = delete;

  attn::Source source() const {
    return {.q = q.ptr, .k = k.ptr, .v = v.ptr, .row_stride = 1LL * heads * attn::head_dim, .head_stride = attn::head_dim,
            .input = attn::Input::normed, .queries = rows};
  }
  attn::SparkArgs args() const {
    return {.rows = rows, .heads = heads, .video_tokens = video_tokens, .topk = topk,
            .query_permutation = query_permutation.ptr, .key_permutation = key_permutation.ptr};
  }
  void run() const { attn::spark::attend(source(), args(), workspace.ptr, out.ptr, nullptr); }
};

float bf16_value(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct CompareStats {
  std::size_t differ = 0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  std::vector<std::uint16_t> got;
};

CompareStats compare(const Case& c, const Safetensors& file) {
  c.run();
  CUDA_CHECK(cudaDeviceSynchronize());
  const TensorView& want = file.at("attn_core");
  require(want.bytes == std::size_t(c.rows) * heads * attn::head_dim * 2, c.name + ": attn_core has another size than q");
  CompareStats st;
  st.got.resize(want.bytes / 2);
  CUDA_CHECK(cudaMemcpy(st.got.data(), c.out.ptr, want.bytes, cudaMemcpyDeviceToHost));
  const auto* ref = reinterpret_cast<const std::uint16_t*>(want.data);
  std::size_t first = st.got.size();
  double err_sq = 0.0, ref_sq = 0.0;
  for (std::size_t i = 0; i < st.got.size(); ++i) {
    const double g = bf16_value(st.got[i]), r = bf16_value(ref[i]);
    const double d = g - r;
    err_sq += d * d;
    ref_sq += r * r;
    if (st.got[i] == ref[i]) continue;
    if (!st.differ++) first = i;
    st.max_abs = std::max(st.max_abs, std::fabs(d));
  }
  st.rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : 0.0;
  if (st.differ) {
    const std::size_t row = first / (heads * attn::head_dim), head = first / attn::head_dim % heads, channel = first % attn::head_dim;
    std::printf("%s: rel L2 %.3e, %zu of %zu differ (max abs %.3e); first at (%zu,%zu,%zu): %.6f vs %.6f\n",
                c.name.c_str(), st.rel_l2, st.differ, st.got.size(), st.max_abs, row, head, channel,
                bf16_value(st.got[first]), bf16_value(ref[first]));
  } else {
    std::printf("%s: rows %d, video %d: all %zu values equal the dumped attn_core (rel L2 0)\n",
                c.name.c_str(), c.rows, c.video_tokens, st.got.size());
  }
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  return test_gpu::run("kernels_attn_spark", [&] {
    const bool synthetic_only = argc == 2 && std::string_view(argv[1]) == "--synthetic-only";
    require(argc == 1 || synthetic_only, "usage: test_kernels_attn_spark [--synthetic-only]");
    synthetic_suite();
    if (synthetic_only) return;
    const gpu::Facts facts = gpu::read(0);
    const bool use_fp8 = facts.cc >= 89;
    const double rel_bar = use_fp8 ? 2.5e-2 : 2.5e-3;
    std::size_t differ = 0, over_bar = 0;
    double worst_rel = 0.0;
    int cases = 0;
    std::vector<std::uint16_t> s2_b0_self;
    const std::filesystem::path dumps = check::data("S1-01/h5-dumps/crush05-dump/dump");
    for (int step : {2, 5})
      for (int block : {0, 1, 24, 49}) {
        const Safetensors file(dumps / ("step" + std::to_string(step)) / ("block" + std::to_string(block) + ".safetensors"));
        const Case c("spark_s" + std::to_string(step) + "_b" + std::to_string(block), file);
        CompareStats st = compare(c, file);
        differ += st.differ, ++cases;
        worst_rel = std::max(worst_rel, st.rel_l2);
        if (st.rel_l2 > rel_bar) ++over_bar;
        if (step == 2 && block == 0) s2_b0_self = std::move(st.got);
      }
    const Safetensors big(check::data("S1-01/h3-nsys/crush092-nsys/dump/step2/block0.safetensors"));
    const Case c("spark_s2_b0_092mp", big);
    const CompareStats st = compare(c, big);
    differ += st.differ, ++cases;
    worst_rel = std::max(worst_rel, st.rel_l2);
    if (st.rel_l2 > rel_bar) ++over_bar;
    const Safetensors f0(check::data("S1-01/h5-dumps/crush05-dump/dump/step2/block0.safetensors"));
    const Case c0("spark_s2_b0_ordered", f0);
    const int rows = c0.rows, vt = c0.video_tokens;
    const int active = ((vt + attn::tile - 1) / attn::tile) * attn::tile;  // full tiles covering video so anchor stays bit-exact
    const int rem = rows - active;
    std::vector<std::int32_t> h_order(std::size_t(heads) * rows);
    for (int h = 0; h < heads; ++h) {
      for (int s = 0; s < active; ++s) h_order[std::size_t(h) * rows + s] = (s + 37 * h + 13) % active;
      for (int s = active; s < rows; ++s) h_order[std::size_t(h) * rows + s] = active + ((s - active + 19 * h + 7) % rem);
    }
    auto permute_to_engine = [&](const TensorView& tv) {
      std::vector<std::uint16_t> dst(tv.bytes / 2);
      const auto* src_p = reinterpret_cast<const std::uint16_t*>(tv.data);
      for (int h = 0; h < heads; ++h)
        for (int s = 0; s < rows; ++s) {
          const int e = h_order[std::size_t(h) * rows + s];
          std::memcpy(&dst[(std::size_t(e) * heads + h) * attn::head_dim],
                      &src_p[(std::size_t(s) * heads + h) * attn::head_dim], attn::head_dim * 2);
        }
      return dst;
    };
    const auto hq = permute_to_engine(f0.at("q")), hk = permute_to_engine(f0.at("k")), hv = permute_to_engine(f0.at("v"));
    const std::size_t bytes = hq.size() * 2;
    test_gpu::DeviceBuf<__nv_bfloat16> dq(hq.size()), dk(hk.size()), dv(hv.size()), dout(hq.size());
    test_gpu::DeviceBuf<std::int32_t> dorder(h_order);
    CUDA_CHECK(cudaMemcpy(dq.ptr, hq.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.ptr, hk.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.ptr, hv.data(), bytes, cudaMemcpyHostToDevice));
    attn::Source src_eng{.q = dq.ptr, .k = dk.ptr, .v = dv.ptr, .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim, .input = attn::Input::normed, .queries = rows};
    attn::spark::run_spark_ordered(src_eng, c0.args(), dorder.ptr, c0.workspace.ptr, dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> got(hq.size());
    CUDA_CHECK(cudaMemcpy(got.data(), dout.ptr, bytes, cudaMemcpyDeviceToHost));
    const auto* ref = s2_b0_self.data();
    std::size_t order_diff = 0;
    for (int h = 0; h < heads; ++h)
      for (int s = 0; s < rows; ++s) {
        const int e = h_order[std::size_t(h) * rows + s];
        const std::size_t g_off = (std::size_t(e) * heads + h) * attn::head_dim;
        const std::size_t r_off = (std::size_t(s) * heads + h) * attn::head_dim;
        for (int d = 0; d < attn::head_dim; ++d)
          if (got[g_off + d] != ref[r_off + d]) ++order_diff;
      }
    const std::uint16_t sentinel = 0xBEEFu;
    std::vector<std::uint16_t> init_out(hq.size(), sentinel);
    CUDA_CHECK(cudaMemcpy(dout.ptr, init_out.data(), bytes, cudaMemcpyHostToDevice));
    src_eng.queries = active;
    attn::spark::run_spark_ordered(src_eng, c0.args(), dorder.ptr, c0.workspace.ptr, dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), dout.ptr, bytes, cudaMemcpyDeviceToHost));
    std::size_t partial_diff = 0, sentinel_diff = 0;
    for (int h = 0; h < heads; ++h) {
      for (int s = 0; s < active; ++s) {
        const int e = h_order[std::size_t(h) * rows + s];
        const std::size_t g_off = (std::size_t(e) * heads + h) * attn::head_dim;
        const std::size_t r_off = (std::size_t(s) * heads + h) * attn::head_dim;
        for (int d = 0; d < attn::head_dim; ++d)
          if (got[g_off + d] != ref[r_off + d]) ++partial_diff;
      }
      for (int e = active; e < rows; ++e) {
        const std::size_t g_off = (std::size_t(e) * heads + h) * attn::head_dim;
        for (int d = 0; d < attn::head_dim; ++d)
          if (got[g_off + d] != sentinel) ++sentinel_diff;
      }
    }
    std::printf("spark_s2_b0_ordered: order_diff %zu, partial_diff %zu, sentinel_diff %zu\n",
                order_diff, partial_diff, sentinel_diff);
    if (order_diff + partial_diff + sentinel_diff) ++over_bar;
    differ += order_diff + partial_diff + sentinel_diff;
    std::printf("kernels_attn_spark: %d cases, worst rel L2 %.3e (bar %.3e), %zu over bar, %zu differ, cc %d (%s)\n",
                cases, worst_rel, rel_bar, over_bar, differ, facts.cc, use_fp8 ? "fp8" : "int8");
    require(over_bar == 0, "Spark output exceeded rel L2 bar or failed ordered/partial/sentinel bit-exactness");
  });
}

// L0: Spark's call against its own output. run_spark on the dumped q, k, v and reblock permutations of S1-01's Spark steps
// (steps 2 and 5, blocks 0, 1, 24, 49 at 0.5 MP, and block 0 of step 2 at 0.92 MP) must give the dumped attn_core in every
// bit: the dumps were made by spark_attn, and the port keeps its operation order (the exact kernel changes only its schedule and
// addressing). H3_BENCH=1 runs the 0.92 MP case alone and times H3_CALLS calls (default 20); it prints their start and end as
// epoch seconds so a power log can be integrated over them.
#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;

constexpr int heads = 56;
constexpr float topk = 0.2f;  // the default render's share of video key tiles

template <class T>
T* upload(const TensorView& view) {
  T* device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, view.bytes));
  CUDA_CHECK(cudaMemcpy(device, view.data, view.bytes, cudaMemcpyHostToDevice));
  return device;
}

// One dump on the device: q, k, v as [rows, heads, 128] in Spark's order, and the head-wise reblock permutations.
struct Case {
  std::string name;
  int rows = 0, video_tokens = 0;
  __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
  std::int32_t *query_permutation = nullptr, *key_permutation = nullptr;
  void* workspace = nullptr;

  Case(const std::string& label, const Safetensors& file, int scale = 1) : name(label) {
    if (scale > 1) {
      const TensorView& shape = file.at("q");
      const int base_rows = int(shape.shape[1]), base_vt = int(file.at("query_permutation").shape[2]);
      const int base_tail = base_rows - base_vt;
      rows = base_rows * scale;
      video_tokens = base_vt * scale;
      auto tile_qkv = [&](const TensorView& tv) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(tv.data);
        const std::size_t row_elems = std::size_t(heads) * attn::head_dim;
        std::vector<std::uint16_t> dst(std::size_t(rows) * row_elems);
        for (int s = 0; s < scale; ++s) {
          std::memcpy(&dst[std::size_t(s) * base_vt * row_elems], &src[0], std::size_t(base_vt) * row_elems * 2);
          std::memcpy(&dst[(std::size_t(video_tokens) + std::size_t(s) * base_tail) * row_elems],
                      &src[std::size_t(base_vt) * row_elems], std::size_t(base_tail) * row_elems * 2);
        }
        __nv_bfloat16* dev = nullptr;
        CUDA_CHECK(cudaMalloc(&dev, dst.size() * 2));
        CUDA_CHECK(cudaMemcpy(dev, dst.data(), dst.size() * 2, cudaMemcpyHostToDevice));
        return dev;
      };
      auto tile_perm = [&](const TensorView& tv) {
        const auto* src = reinterpret_cast<const std::int32_t*>(tv.data);
        std::vector<std::int32_t> dst(std::size_t(heads) * video_tokens);
        for (int h = 0; h < heads; ++h)
          for (int s = 0; s < scale; ++s)
            for (int i = 0; i < base_vt; ++i)
              dst[std::size_t(h) * video_tokens + s * base_vt + i] = s * base_vt + src[std::size_t(h) * base_vt + i];
        std::int32_t* dev = nullptr;
        CUDA_CHECK(cudaMalloc(&dev, dst.size() * 4));
        CUDA_CHECK(cudaMemcpy(dev, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
        return dev;
      };
      q = tile_qkv(shape), k = tile_qkv(file.at("k")), v = tile_qkv(file.at("v"));
      query_permutation = tile_perm(file.at("query_permutation"));
      key_permutation = tile_perm(file.at("key_permutation"));
      CUDA_CHECK(cudaMalloc(&out, std::size_t(rows) * heads * attn::head_dim * 2));
      CUDA_CHECK(cudaMalloc(&workspace, attn::spark_bytes(rows, heads)));
      return;
    }
    const TensorView& shape = file.at("q");
    require(shape.shape.size() == 4 && shape.shape[2] == heads && shape.shape[3] == attn::head_dim, name + ": q is not [1, rows, 56, 128]");
    rows = int(shape.shape[1]);
    video_tokens = int(file.at("query_permutation").shape[2]);
    q = upload<__nv_bfloat16>(shape), k = upload<__nv_bfloat16>(file.at("k")), v = upload<__nv_bfloat16>(file.at("v"));
    query_permutation = upload<std::int32_t>(file.at("query_permutation"));
    key_permutation = upload<std::int32_t>(file.at("key_permutation"));
    CUDA_CHECK(cudaMalloc(&out, std::size_t(rows) * heads * attn::head_dim * 2));
    CUDA_CHECK(cudaMalloc(&workspace, attn::spark_bytes(rows, heads)));
  }
  Case(const Case&) = delete;
  ~Case() {
    for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(out),
                    static_cast<void*>(query_permutation), static_cast<void*>(key_permutation), workspace})
      cudaFree(p);
  }

  attn::Source source() const {
    return {.q = q, .k = k, .v = v, .row_stride = 1LL * heads * attn::head_dim, .head_stride = attn::head_dim,
            .input = attn::Input::normed, .queries = rows};
  }
  attn::SparkArgs args() const {
    return {.rows = rows, .heads = heads, .video_tokens = video_tokens, .topk = topk,
            .query_permutation = query_permutation, .key_permutation = key_permutation};
  }
  void run() const { attn::run_spark(source(), args(), workspace, out, nullptr); }
};

float bf16_value(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Runs the case and compares its output with the dumped attn_core bit by bit; returns the number of values that differ.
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
  CUDA_CHECK(cudaMemcpy(st.got.data(), c.out, want.bytes, cudaMemcpyDeviceToHost));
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

double median(std::vector<double> x) {
  std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end());
  return x[x.size() / 2];
}

// The whole call between events: 3 warm-ups, then H3_CALLS (20) calls; the median and the range in ms. Per-kernel times come from nsys.
void bench(const Case& c) {
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  std::vector<double> times;
  const auto epoch = [] { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
  double t_begin = 0;
  const int calls = std::getenv("H3_CALLS") ? std::atoi(std::getenv("H3_CALLS")) : 20;
  for (int i = 0; i < 3 + calls; ++i) {
    if (i == 3) t_begin = epoch();
    CUDA_CHECK(cudaEventRecord(begin));
    c.run();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    if (i >= 3) times.push_back(ms);
  }
  std::printf("window %.3f %.3f\n", t_begin, epoch());
  std::printf("bench %s: run_spark median %.3f ms (min %.3f, max %.3f), %zu calls\n", c.name.c_str(), median(times),
              *std::min_element(times.begin(), times.end()), *std::max_element(times.begin(), times.end()), times.size());
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
}

}  // namespace

int main() {
  return check::run("kernels_attn_spark", [] {
    const gpu::Facts facts = gpu::read(0);
    const bool is_bench = std::getenv("H3_BENCH") != nullptr;
    const bool use_fp8 = facts.cc >= 89;
    const double rel_bar = use_fp8 ? 2.5e-2 : 2.5e-3;
    std::size_t differ = 0, over_bar = 0;
    double worst_rel = 0.0;
    int cases = 0;
    std::vector<std::uint16_t> s2_b0_self;
    if (!is_bench) {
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
    }
    const Safetensors big(check::data("S1-01/h3-nsys/crush092-nsys/dump/step2/block0.safetensors"));
    const int scale = (is_bench && std::getenv("H3_SCALE")) ? std::atoi(std::getenv("H3_SCALE")) : 1;
    const Case c(scale > 1 ? ("spark_s2_b0_x" + std::to_string(scale)) : "spark_s2_b0_092mp", big, scale);
    if (!is_bench && scale == 1) {
      const CompareStats st = compare(c, big);
      differ += st.differ, ++cases;
      worst_rel = std::max(worst_rel, st.rel_l2);
      if (st.rel_l2 > rel_bar) ++over_bar;
    }
    if (!is_bench) {
      // Verify fused plan.order gather + epilogue scatter and partial-queries early-exit/masked-store on spark_s2_b0.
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
      __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
      std::int32_t* dorder = nullptr;
      CUDA_CHECK(cudaMalloc(&dq, bytes));
      CUDA_CHECK(cudaMalloc(&dk, bytes));
      CUDA_CHECK(cudaMalloc(&dv, bytes));
      CUDA_CHECK(cudaMalloc(&dout, bytes));
      CUDA_CHECK(cudaMalloc(&dorder, h_order.size() * sizeof(std::int32_t)));
      CUDA_CHECK(cudaMemcpy(dq, hq.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dk, hk.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dv, hv.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dorder, h_order.data(), h_order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      attn::Source src_eng{.q = dq, .k = dk, .v = dv, .row_stride = 1LL * heads * attn::head_dim,
                           .head_stride = attn::head_dim, .input = attn::Input::normed, .queries = rows};
      attn::spark::run_spark_ordered(src_eng, c0.args(), dorder, c0.workspace, dout, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<std::uint16_t> got(hq.size());
      CUDA_CHECK(cudaMemcpy(got.data(), dout, bytes, cudaMemcpyDeviceToHost));
      // Compare fused ordered/partial path bit-for-bit against run_spark's own output on the active path.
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
      // Partial queries (reuse=on contract): queries == vt keeps every video row bit-exact and leaves tail rows untouched.
      const std::uint16_t sentinel = 0xBEEFu;
      std::vector<std::uint16_t> init_out(hq.size(), sentinel);
      CUDA_CHECK(cudaMemcpy(dout, init_out.data(), bytes, cudaMemcpyHostToDevice));
      src_eng.queries = active;
      attn::spark::run_spark_ordered(src_eng, c0.args(), dorder, c0.workspace, dout, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(got.data(), dout, bytes, cudaMemcpyDeviceToHost));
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
      for (void* ptr : {static_cast<void*>(dq), static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dout),
                        static_cast<void*>(dorder)})
        cudaFree(ptr);
      std::printf("spark_s2_b0_ordered: order_diff %zu, partial_diff %zu, sentinel_diff %zu\n",
                  order_diff, partial_diff, sentinel_diff);
      if (order_diff + partial_diff + sentinel_diff) ++over_bar;
      differ += order_diff + partial_diff + sentinel_diff;
    }
    std::printf("kernels_attn_spark: %d cases, worst rel L2 %.3e (bar %.3e), %zu over bar, %zu differ, cc %d (%s)\n",
                cases, worst_rel, rel_bar, over_bar, differ, facts.cc, use_fp8 ? "fp8" : "int8");
    if (is_bench) {
      bench(c);
      return;
    }
    require(over_bar == 0, "Spark output exceeded rel L2 bar or failed ordered/partial/sentinel bit-exactness");
  });
}

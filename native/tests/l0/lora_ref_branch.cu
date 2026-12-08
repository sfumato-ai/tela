#include "test_gpu_utils.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "kernels/norm/norm.h"
#include "lora/ref_branch.h"
#include "models/h3/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using test_gpu::DeviceBuf;

namespace {

float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

void fill_det(std::vector<float>& v, std::uint32_t seed, float scale) {
  std::uint32_t s = seed;
  for (float& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
  }
}

void write_synthetic_ref_lora(const fs::path& path, const lora::RefDims& dims, int rank) {
  const int inner = dims.inner_dim();
  std::vector<std::pair<std::string, std::vector<__nv_bfloat16>>> store;
  std::vector<std::tuple<std::string, std::int64_t, std::int64_t>> meta;
  std::uint32_t seed = 100u;

  auto add_pair = [&](const std::string& key, int out_rows, int in_cols) {
    std::vector<float> af(std::size_t(rank) * in_cols), bf_v(std::size_t(out_rows) * rank);
    fill_det(af, seed++, 0.12f);
    fill_det(bf_v, seed++, 0.12f);
    store.push_back({key + ".lora_A.weight", test_gpu::to_bf16(af)});
    meta.push_back({key + ".lora_A.weight", rank, in_cols});
    store.push_back({key + ".lora_B.weight", test_gpu::to_bf16(bf_v)});
    meta.push_back({key + ".lora_B.weight", out_rows, rank});
  };

  add_pair("transformer_blocks.0.attn.to_q", inner, dims.hidden);
  add_pair("transformer_blocks.0.attn.to_k", inner, dims.hidden);
  add_pair("transformer_blocks.0.attn.to_v", inner, dims.hidden);
  add_pair("transformer_blocks.0.attn.to_out.0", dims.hidden, inner);
  add_pair("transformer_blocks.0.ff.net.0.proj", 2 * dims.ffn, dims.hidden);
  add_pair("transformer_blocks.0.ff.net.2", dims.hidden, dims.ffn);

  for (int blk = 1; blk < 4; ++blk)
    add_pair("transformer_blocks." + std::to_string(blk) + ".attn.to_out.0", dims.hidden, inner);

  add_pair("transformer_blocks.49.attn.to_k", inner, dims.hidden);
  add_pair("transformer_blocks.49.attn.to_v", inner, dims.hidden);

  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(store.size());
  for (std::size_t i = 0; i < store.size(); ++i) {
    const auto& [name, r, c] = meta[i];
    const auto& vec = store[i].second;
    views.push_back({name, TensorView{Dtype::bf16, {r, c}, reinterpret_cast<const std::byte*>(vec.data()),
                                      vec.size() * sizeof(__nv_bfloat16), 0}});
  }
  write_safetensors(path, views);
}

void cpu_lora_add(const std::vector<float>& x, int m, int k, const Safetensors& st, const std::string& key,
                  int n, float scale, std::vector<float>& y, int ldy, int col_off) {
  const auto a = read_as<float>(st, key + ".lora_A.weight");
  const auto b = read_as<float>(st, key + ".lora_B.weight");
  const int r = int(a.size() / k);
  std::vector<float> mid(std::size_t(m) * r, 0.f);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < r; ++j) {
      double acc = 0;
      for (int t = 0; t < k; ++t) acc += double(bf(x[std::size_t(i) * k + t])) * double(bf(a[std::size_t(j) * k + t]));
      mid[std::size_t(i) * r + j] = bf(float(acc));
    }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double acc = 0;
      for (int t = 0; t < r; ++t) acc += double(mid[std::size_t(i) * r + t]) * double(bf(b[std::size_t(j) * r + t]));
      y[std::size_t(i) * ldy + col_off + j] = bf(bf(y[std::size_t(i) * ldy + col_off + j]) + scale * float(acc));
    }
}

void check_close(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
  double num = 0, den = 0, got_sq = 0, max_abs = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = double(got[i]), r = double(ref[i]);
    const double d = std::abs(g - r);
    num += d * d;
    den += r * r;
    got_sq += g * g;
    if (d > max_abs) max_abs = d;
  }
  const double rel = std::sqrt(num / std::max(den, 1e-12));
  const double rms_ratio = std::sqrt(got_sq / std::max(den, 1e-12));
  std::printf("  %-14s rel_l2=%.3e max_abs=%.3e rms_ratio=%.4f\n", label, rel, max_abs, rms_ratio);
  check::require(rel < 5e-3 && rms_ratio >= 0.99 && rms_ratio <= 1.01,
                 std::string(label) + ": rel_l2=" + std::to_string(rel) + " rms_ratio=" + std::to_string(rms_ratio));
}

void check_bit_identical_rows(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                              int row_begin, int row_end, int cols, const char* label) {
  for (int r = row_begin; r < row_end; ++r) {
    const std::size_t off = std::size_t(r) * cols;
    if (std::memcmp(a.data() + off, b.data() + off, std::size_t(cols) * sizeof(__nv_bfloat16)) != 0)
      throw std::runtime_error(std::string(label) + ": non-reference row " + std::to_string(r) + " was modified!");
  }
}

void run_ref_branch_suite(const fs::path& lora_path, const lora::RefDims& dims, const char* tag) {
  constexpr int rows = 24, ref_begin = 8, ref_end = 18, ref_rows = ref_end - ref_begin;
  const int hidden = dims.hidden;
  const int ffn = dims.ffn;
  const int inner = dims.inner_dim();
  const int qkv_w = dims.qkv_dim();
  const int stride = 6 * hidden;

  auto rb = lora::RefBranch::open(lora_path, dims, 1.0f);
  const Safetensors st(lora_path);
  auto stream = gpu::Stream::create();

  DeviceBuf<std::byte> d_scratch(rb->scratch_bytes(ref_rows));

  std::vector<float> h_f(std::size_t(rows) * hidden), norm_w_f(hidden), shift_f(stride), scale_f(stride);
  std::vector<float> qkv_f(std::size_t(rows) * qkv_w), attn_f(std::size_t(rows) * inner), y_f(std::size_t(rows) * hidden);
  std::vector<float> fc1_f(std::size_t(rows) * 2 * ffn);
  fill_det(h_f, 1, 0.5f);
  fill_det(norm_w_f, 2, 1.0f);
  fill_det(shift_f, 3, 0.1f);
  fill_det(scale_f, 4, 0.1f);
  fill_det(qkv_f, 5, 0.3f);
  fill_det(attn_f, 6, 0.4f);
  fill_det(y_f, 7, 0.3f);
  fill_det(fc1_f, 8, 0.4f);

  const auto h_bf = test_gpu::to_bf16(h_f), norm_w_bf = test_gpu::to_bf16(norm_w_f);
  const auto qkv_bf0 = test_gpu::to_bf16(qkv_f), attn_bf = test_gpu::to_bf16(attn_f),
             y_bf0 = test_gpu::to_bf16(y_f), fc1_bf0 = test_gpu::to_bf16(fc1_f);
  const std::vector<norm::Range> ranges = {{0, rows, 0}};

  const DeviceBuf<__nv_bfloat16> d_h(h_bf), d_nw(norm_w_bf), d_attn(attn_bf);
  DeviceBuf<__nv_bfloat16> d_qkv(qkv_bf0), d_y(y_bf0), d_fc1(fc1_bf0);
  const DeviceBuf<float> d_shift(shift_f), d_scale(scale_f);
  const DeviceBuf<norm::Range> d_ranges(ranges);

  const linear::Norm norm_cfg{.weight = d_nw.ptr, .eps = model::eps, .shift = d_shift.ptr, .scale = d_scale.ptr,
                              .stride = stride, .ranges = d_ranges.ptr, .count = 1};

  std::vector<float> normed_ref(std::size_t(ref_rows) * hidden);
  for (int i = 0; i < ref_rows; ++i) {
    double ss = 0;
    for (int c = 0; c < hidden; ++c) {
      const float v = bf(h_f[std::size_t(ref_begin + i) * hidden + c]);
      ss += double(v) * double(v);
    }
    const float inv = float(1.0 / std::sqrt(ss / hidden + double(model::eps)));
    for (int c = 0; c < hidden; ++c) {
      const float v = bf(h_f[std::size_t(ref_begin + i) * hidden + c]);
      const float w = bf(norm_w_f[c]);
      normed_ref[std::size_t(i) * hidden + c] = bf(v * inv * w * (1.f + scale_f[c]) + shift_f[c]);
    }
  }

  const lora::RefBlock b0 = rb->acquire(0, d_scratch.ptr, stream);
  rb->add_qkv(b0, norm_cfg, d_h.ptr, ref_begin, ref_end, d_qkv.ptr, d_scratch.ptr, stream);
  rb->add_out(b0, d_attn.ptr, ref_begin, ref_end, d_y.ptr, d_scratch.ptr, stream);
  rb->add_fc1(b0, norm_cfg, d_h.ptr, 0, rows, ref_begin, ref_end, d_fc1.ptr, d_scratch.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  auto qkv_got = d_qkv.download();
  auto y_got = d_y.download();
  auto fc1_got = d_fc1.download();

  check_bit_identical_rows(qkv_got, qkv_bf0, 0, ref_begin, qkv_w, "b0.qkv.pre");
  check_bit_identical_rows(qkv_got, qkv_bf0, ref_end, rows, qkv_w, "b0.qkv.post");
  check_bit_identical_rows(y_got, y_bf0, 0, ref_begin, hidden, "b0.out.pre");
  check_bit_identical_rows(y_got, y_bf0, ref_end, rows, hidden, "b0.out.post");
  check_bit_identical_rows(fc1_got, fc1_bf0, 0, ref_begin, 2 * ffn, "b0.fc1.pre");
  check_bit_identical_rows(fc1_got, fc1_bf0, ref_end, rows, 2 * ffn, "b0.fc1.post");

  std::vector<float> qkv_ref(std::size_t(ref_rows) * qkv_w);
  for (int i = 0; i < ref_rows; ++i)
    for (int c = 0; c < qkv_w; ++c) qkv_ref[std::size_t(i) * qkv_w + c] = bf(qkv_f[std::size_t(ref_begin + i) * qkv_w + c]);
  cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.0.attn.to_q", inner, 1.f, qkv_ref, qkv_w, 0);
  cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.0.attn.to_k", inner, 1.f, qkv_ref, qkv_w, inner);
  cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.0.attn.to_v", inner, 1.f, qkv_ref, qkv_w, 2 * inner);
  check_close(test_gpu::to_f32({qkv_got.begin() + std::size_t(ref_begin) * qkv_w,
                                qkv_got.begin() + std::size_t(ref_end) * qkv_w}),
              qkv_ref, "b0.qkv");

  std::vector<float> attn_ref_slice(attn_f.begin() + std::size_t(ref_begin) * inner,
                                    attn_f.begin() + std::size_t(ref_end) * inner);
  std::vector<float> y_ref(std::size_t(ref_rows) * hidden);
  for (int i = 0; i < ref_rows; ++i)
    for (int c = 0; c < hidden; ++c) y_ref[std::size_t(i) * hidden + c] = bf(y_f[std::size_t(ref_begin + i) * hidden + c]);
  cpu_lora_add(attn_ref_slice, ref_rows, inner, st, "transformer_blocks.0.attn.to_out.0", hidden, 1.f, y_ref, hidden, 0);
  check_close(test_gpu::to_f32({y_got.begin() + std::size_t(ref_begin) * hidden,
                                y_got.begin() + std::size_t(ref_end) * hidden}),
              y_ref, "b0.out");

  std::vector<float> fc1_ref(std::size_t(ref_rows) * 2 * ffn);
  for (int i = 0; i < ref_rows; ++i)
    for (int c = 0; c < 2 * ffn; ++c) fc1_ref[std::size_t(i) * 2 * ffn + c] = bf(fc1_f[std::size_t(ref_begin + i) * 2 * ffn + c]);
  cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.0.ff.net.0.proj", 2 * ffn, 1.f, fc1_ref, 2 * ffn, 0);
  check_close(test_gpu::to_f32({fc1_got.begin() + std::size_t(ref_begin) * 2 * ffn,
                                fc1_got.begin() + std::size_t(ref_end) * 2 * ffn}),
              fc1_ref, "b0.fc1");

  test_gpu::upload_vec(d_y.ptr, y_bf0, stream);
  test_gpu::upload_vec(d_fc1.ptr, fc1_bf0, stream);
  rb->add_fc2(b0, d_fc1.ptr, 0, rows, ref_begin, ref_end, d_y.ptr, d_scratch.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  y_got = d_y.download();
  check_bit_identical_rows(y_got, y_bf0, 0, ref_begin, hidden, "b0.fc2.pre");
  check_bit_identical_rows(y_got, y_bf0, ref_end, rows, hidden, "b0.fc2.post");
  std::vector<float> swiglu_ref(std::size_t(ref_rows) * ffn);
  for (int i = 0; i < ref_rows; ++i)
    for (int c = 0; c < ffn; ++c) {
      const float g = bf(fc1_f[std::size_t(ref_begin + i) * 2 * ffn + c]);
      const float u = bf(fc1_f[std::size_t(ref_begin + i) * 2 * ffn + ffn + c]);
      swiglu_ref[std::size_t(i) * ffn + c] = bf(g / (1.f + std::exp(-g)) * u);
    }
  std::vector<float> fc2_y_ref(std::size_t(ref_rows) * hidden);
  for (int i = 0; i < ref_rows; ++i)
    for (int c = 0; c < hidden; ++c) fc2_y_ref[std::size_t(i) * hidden + c] = bf(y_f[std::size_t(ref_begin + i) * hidden + c]);
  cpu_lora_add(swiglu_ref, ref_rows, ffn, st, "transformer_blocks.0.ff.net.2", hidden, 1.f, fc2_y_ref, hidden, 0);
  check_close(test_gpu::to_f32({y_got.begin() + std::size_t(ref_begin) * hidden,
                                y_got.begin() + std::size_t(ref_end) * hidden}),
              fc2_y_ref, "b0.fc2");
  rb->release(0, stream);

  test_gpu::upload_vec(d_qkv.ptr, qkv_bf0, stream);
  const lora::RefBlock b49 = rb->acquire(49, d_scratch.ptr, stream);
  check::require(!b49.q && !b49.out && !b49.fc1 && !b49.fc2 && b49.k && b49.v,
                 "block 49 must carry to_k and to_v ONLY");
  rb->add_qkv(b49, norm_cfg, d_h.ptr, ref_begin, ref_end, d_qkv.ptr, d_scratch.ptr, stream);
  rb->release(49, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  qkv_got = d_qkv.download();
  for (int r = 0; r < rows; ++r) {
    const std::size_t off = std::size_t(r) * qkv_w;
    if (std::memcmp(qkv_got.data() + off, qkv_bf0.data() + off, std::size_t(inner) * 2) != 0)
      throw std::runtime_error("block 49 modified Q columns on row " + std::to_string(r));
  }
  std::vector<float> qkv49_ref(std::size_t(ref_rows) * qkv_w);
  for (int i = 0; i < ref_rows; ++i)
    for (int c = 0; c < qkv_w; ++c) qkv49_ref[std::size_t(i) * qkv_w + c] = bf(qkv_f[std::size_t(ref_begin + i) * qkv_w + c]);
  cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.49.attn.to_k", inner, 1.f, qkv49_ref, qkv_w, inner);
  cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.49.attn.to_v", inner, 1.f, qkv49_ref, qkv_w, 2 * inner);
  check_close(test_gpu::to_f32({qkv_got.begin() + std::size_t(ref_begin) * qkv_w,
                                qkv_got.begin() + std::size_t(ref_end) * qkv_w}),
              qkv49_ref, "b49.kv");

  for (int blk = 0; blk < 4; ++blk) {
    const lora::RefBlock rb_blk = rb->acquire(blk, d_scratch.ptr, stream);
    rb->add_out(rb_blk, d_attn.ptr, ref_begin, ref_end, d_y.ptr, d_scratch.ptr, stream);
    rb->release(blk, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::printf("PASS: lora_ref_branch [%s] (block 0, block 49 K/V-only, non-ref bit-identical, 4-block double-buffer)\n",
              tag);
}

}  // namespace

int main() {
  return test_gpu::run("lora_ref_branch", [] {
    const check::ScratchDir dir("lora_ref_branch");
    const fs::path synth_path = dir.dir / "synthetic_ref_lora.safetensors";
    const lora::RefDims synth_dims{50, 256, 512, 4, 64};
    write_synthetic_ref_lora(synth_path, synth_dims, 8);
    run_ref_branch_suite(synth_path, synth_dims, "synthetic");
  });
}

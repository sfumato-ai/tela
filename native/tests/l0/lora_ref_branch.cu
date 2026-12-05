#include "check.h"
#include "core/check.h"
#include "core/config.h"
#include "core/safetensors.h"
#include "kernels/norm/norm.h"
#include "lora/ref_branch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using namespace h3::model;

namespace {

fs::path find_lora() {
  if (const std::string env = h3::os::env_var("H3_CODECOPSD_LORA"); !env.empty() && fs::exists(env)) return env;
  const fs::path p = check::models_dir() / "loras/codecopsd_minimax_h3_ref2va.safetensors";
  return fs::exists(p) ? p : fs::path{};
}

float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& v) {
  std::vector<__nv_bfloat16> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16_rn(v[i]);
  return out;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
  return out;
}

void fill_det(std::vector<float>& v, std::uint32_t seed, float scale) {
  std::uint32_t s = seed;
  for (float& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
  }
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
  double num = 0, den = 0, max_abs = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::abs(double(got[i]) - double(ref[i]));
    num += d * d;
    den += double(ref[i]) * double(ref[i]);
    if (d > max_abs) max_abs = d;
  }
  const double rel = std::sqrt(num / std::max(den, 1e-12));
  std::printf("  %-14s rel_l2=%.3e max_abs=%.3e\n", label, rel, max_abs);
  if (rel > 5e-3) throw std::runtime_error(std::string(label) + ": rel_l2=" + std::to_string(rel) + " exceeds 5e-3");
}

void check_bit_identical_rows(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                              int row_begin, int row_end, int cols, const char* label) {
  for (int r = row_begin; r < row_end; ++r) {
    const std::size_t off = std::size_t(r) * cols;
    if (std::memcmp(a.data() + off, b.data() + off, std::size_t(cols) * sizeof(__nv_bfloat16)) != 0)
      throw std::runtime_error(std::string(label) + ": non-reference row " + std::to_string(r) + " was modified!");
  }
}

}  // namespace

int main() {
  try {
    const fs::path lora_path = find_lora();
    if (lora_path.empty()) {
      std::printf("SKIP: codecopsd_minimax_h3_ref2va.safetensors not found\n");
      return 77;
    }

    constexpr int rows = 24, ref_begin = 8, ref_end = 18, ref_rows = ref_end - ref_begin;
    constexpr int inner = heads * head_dim;  // 7168
    constexpr int qkv_w = 3 * inner;         // 21504
    constexpr int stride = 6 * hidden;

    auto rb = lora::RefBranch::open(lora_path, 1.0f);
    const Safetensors st(lora_path);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const std::size_t scratch_b = rb->scratch_bytes(ref_rows);
    void* d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));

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

    const auto h_bf = to_bf16(h_f), norm_w_bf = to_bf16(norm_w_f);
    const auto qkv_bf0 = to_bf16(qkv_f), attn_bf = to_bf16(attn_f), y_bf0 = to_bf16(y_f), fc1_bf0 = to_bf16(fc1_f);
    const std::vector<norm::Range> ranges = {{0, rows, 0}};

    __nv_bfloat16 *d_h = nullptr, *d_nw = nullptr, *d_qkv = nullptr, *d_attn = nullptr, *d_y = nullptr, *d_fc1 = nullptr;
    float *d_shift = nullptr, *d_scale = nullptr;
    norm::Range* d_ranges = nullptr;
    CUDA_CHECK(cudaMalloc(&d_h, h_bf.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, norm_w_bf.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv, qkv_bf0.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_attn, attn_bf.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_y, y_bf0.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_fc1, fc1_bf0.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_shift, shift_f.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_scale, scale_f.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ranges, ranges.size() * sizeof(norm::Range)));

    CUDA_CHECK(cudaMemcpy(d_h, h_bf.data(), h_bf.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, norm_w_bf.data(), norm_w_bf.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_attn, attn_bf.data(), attn_bf.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shift, shift_f.data(), shift_f.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale, scale_f.data(), scale_f.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ranges, ranges.data(), ranges.size() * sizeof(norm::Range), cudaMemcpyHostToDevice));

    const linear::Norm norm_cfg{.weight = d_nw, .eps = eps, .shift = d_shift, .scale = d_scale, .stride = stride,
                                .ranges = d_ranges, .count = 1};

    std::vector<float> normed_ref(std::size_t(ref_rows) * hidden);
    for (int i = 0; i < ref_rows; ++i) {
      double ss = 0;
      for (int c = 0; c < hidden; ++c) {
        const float v = bf(h_f[std::size_t(ref_begin + i) * hidden + c]);
        ss += double(v) * double(v);
      }
      const float inv = float(1.0 / std::sqrt(ss / hidden + double(eps)));
      for (int c = 0; c < hidden; ++c) {
        const float v = bf(h_f[std::size_t(ref_begin + i) * hidden + c]);
        const float w = bf(norm_w_f[c]);
        normed_ref[std::size_t(i) * hidden + c] = bf(v * inv * w * (1.f + scale_f[c]) + shift_f[c]);
      }
    }

    CUDA_CHECK(cudaMemcpy(d_qkv, qkv_bf0.data(), qkv_bf0.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y_bf0.data(), y_bf0.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fc1, fc1_bf0.data(), fc1_bf0.size() * 2, cudaMemcpyHostToDevice));

    const lora::RefBlock b0 = rb->acquire(0, d_scratch, stream);
    rb->add_qkv(b0, norm_cfg, d_h, ref_begin, ref_end, d_qkv, d_scratch, stream);
    rb->add_out(b0, d_attn, ref_begin, ref_end, d_y, d_scratch, stream);
    rb->add_fc1(b0, norm_cfg, d_h, 0, rows, ref_begin, ref_end, d_fc1, d_scratch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> qkv_got(qkv_bf0.size()), y_got(y_bf0.size()), fc1_got(fc1_bf0.size());
    CUDA_CHECK(cudaMemcpy(qkv_got.data(), d_qkv, qkv_got.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y_got.data(), d_y, y_got.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fc1_got.data(), d_fc1, fc1_got.size() * 2, cudaMemcpyDeviceToHost));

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
    std::vector<float> qkv_got_ref = from_bf16({qkv_got.begin() + std::size_t(ref_begin) * qkv_w,
                                                qkv_got.begin() + std::size_t(ref_end) * qkv_w});
    check_close(qkv_got_ref, qkv_ref, "b0.qkv");

    std::vector<float> attn_ref_slice(attn_f.begin() + std::size_t(ref_begin) * inner,
                                      attn_f.begin() + std::size_t(ref_end) * inner);
    std::vector<float> y_ref(std::size_t(ref_rows) * hidden);
    for (int i = 0; i < ref_rows; ++i)
      for (int c = 0; c < hidden; ++c) y_ref[std::size_t(i) * hidden + c] = bf(y_f[std::size_t(ref_begin + i) * hidden + c]);
    cpu_lora_add(attn_ref_slice, ref_rows, inner, st, "transformer_blocks.0.attn.to_out.0", hidden, 1.f, y_ref, hidden, 0);
    check_close(from_bf16({y_got.begin() + std::size_t(ref_begin) * hidden, y_got.begin() + std::size_t(ref_end) * hidden}),
                y_ref, "b0.out");

    std::vector<float> fc1_ref(std::size_t(ref_rows) * 2 * ffn);
    for (int i = 0; i < ref_rows; ++i)
      for (int c = 0; c < 2 * ffn; ++c) fc1_ref[std::size_t(i) * 2 * ffn + c] = bf(fc1_f[std::size_t(ref_begin + i) * 2 * ffn + c]);
    cpu_lora_add(normed_ref, ref_rows, hidden, st, "transformer_blocks.0.ff.net.0.proj", 2 * ffn, 1.f, fc1_ref, 2 * ffn, 0);
    check_close(from_bf16({fc1_got.begin() + std::size_t(ref_begin) * 2 * ffn, fc1_got.begin() + std::size_t(ref_end) * 2 * ffn}),
                fc1_ref, "b0.fc1");

    CUDA_CHECK(cudaMemcpy(d_y, y_bf0.data(), y_bf0.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fc1, fc1_bf0.data(), fc1_bf0.size() * 2, cudaMemcpyHostToDevice));
    rb->add_fc2(b0, d_fc1, 0, rows, ref_begin, ref_end, d_y, d_scratch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(y_got.data(), d_y, y_got.size() * 2, cudaMemcpyDeviceToHost));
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
    check_close(from_bf16({y_got.begin() + std::size_t(ref_begin) * hidden, y_got.begin() + std::size_t(ref_end) * hidden}),
                fc2_y_ref, "b0.fc2");
    rb->release(0, stream);

    CUDA_CHECK(cudaMemcpy(d_qkv, qkv_bf0.data(), qkv_bf0.size() * 2, cudaMemcpyHostToDevice));
    const lora::RefBlock b49 = rb->acquire(49, d_scratch, stream);
    if (b49.q || b49.out || b49.fc1 || b49.fc2 || !b49.k || !b49.v)
      throw std::runtime_error("block 49 must carry to_k and to_v ONLY");
    rb->add_qkv(b49, norm_cfg, d_h, ref_begin, ref_end, d_qkv, d_scratch, stream);
    rb->release(49, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(qkv_got.data(), d_qkv, qkv_got.size() * 2, cudaMemcpyDeviceToHost));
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
    check_close(from_bf16({qkv_got.begin() + std::size_t(ref_begin) * qkv_w, qkv_got.begin() + std::size_t(ref_end) * qkv_w}),
                qkv49_ref, "b49.kv");

    for (int blk = 0; blk < 4; ++blk) {
      const lora::RefBlock rb_blk = rb->acquire(blk, d_scratch, stream);
      rb->add_out(rb_blk, d_attn, ref_begin, ref_end, d_y, d_scratch, stream);
      rb->release(blk, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaFree(d_ranges);
    cudaFree(d_scale);
    cudaFree(d_shift);
    cudaFree(d_fc1);
    cudaFree(d_y);
    cudaFree(d_attn);
    cudaFree(d_qkv);
    cudaFree(d_nw);
    cudaFree(d_h);
    cudaFree(d_scratch);
    cudaStreamDestroy(stream);
    std::printf("PASS: lora_ref_branch (block 0, block 49 K/V-only, non-ref bit-identical, 4-block double-buffer)\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "lora_ref_branch: %s\n", e.what());
    return 1;
  }
}

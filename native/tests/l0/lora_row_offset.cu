#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"
#include "nn/ctx.h"
#include "nn/mlp.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;

namespace {

float round_bf16_host(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

std::vector<__nv_bfloat16> make_bf16(std::size_t n, int seed, float scale = 0.25f) {
  std::vector<__nv_bfloat16> out(n);
  std::uint32_t s = static_cast<std::uint32_t>(seed) * 2654435761u + 1u;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(static_cast<std::int32_t>(s >> 8) - (1 << 23)) / float(1 << 23);
    out[i] = __float2bfloat16_rn(u * scale);
  }
  return out;
}

std::optional<lora::Alias> qkv_alias(std::string_view key) {
  if (key == "to_q") return lora::Alias{"qkv_proj", 0, false};
  if (key == "to_k") return lora::Alias{"qkv_proj", 32, false};
  if (key == "to_v") return lora::Alias{"qkv_proj", 64, false};
  if (key == "bad_oob") return lora::Alias{"qkv_proj", 80, false};
  return std::nullopt;
}

void write_lora_file(const fs::path& path,
                     const std::vector<std::tuple<std::string, int, int, int, std::vector<__nv_bfloat16>,
                                                  std::vector<__nv_bfloat16>>>& items) {
  std::vector<std::pair<std::string, TensorView>> views;
  for (const auto& [stem, out_rows, in_cols, rank, a, b] : items) {
    views.push_back({stem + ".lora_A.weight",
                     {Dtype::bf16, {rank, in_cols}, reinterpret_cast<const std::byte*>(a.data()),
                      a.size() * sizeof(__nv_bfloat16), 0}});
    views.push_back({stem + ".lora_B.weight",
                     {Dtype::bf16, {out_rows, rank}, reinterpret_cast<const std::byte*>(b.data()),
                      b.size() * sizeof(__nv_bfloat16), 0}});
  }
  write_safetensors(path, views);
}

void verify_branch_out(const std::vector<__nv_bfloat16>& got_h, const std::vector<__nv_bfloat16>& y0_h,
                       const std::vector<__nv_bfloat16>& x_h, const std::vector<__nv_bfloat16>& a_h,
                       const std::vector<__nv_bfloat16>& b_h, int m, int cols, int out_cols, int row_off,
                       int slice_rows, int rank, float scale, const float* gate_tbl, const char* tag) {
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < out_cols; ++c) {
      const std::size_t idx = std::size_t(r) * out_cols + c;
      if (c < row_off || c >= row_off + slice_rows) {
        check::require(std::memcmp(&got_h[idx], &y0_h[idx], sizeof(__nv_bfloat16)) == 0,
                       std::string(tag) + " untouched columns must be bit-identical (rank=" + std::to_string(rank) + ")");
      } else {
        double delta = 0.0;
        for (int k = 0; k < rank; ++k) {
          double dot = 0.0;
          for (int j = 0; j < cols; ++j)
            dot += double(__bfloat162float(x_h[std::size_t(r) * cols + j])) *
                   double(__bfloat162float(a_h[std::size_t(k) * cols + j]));
          delta += double(__bfloat162float(b_h[std::size_t(c - row_off) * rank + k])) * double(round_bf16_host(float(dot)));
        }
        const double mult = gate_tbl ? double(gate_tbl[c]) : 1.0;
        const double want = double(__bfloat162float(y0_h[idx])) + mult * double(scale) * delta;
        const double got = double(__bfloat162float(got_h[idx]));
        check::require(std::abs(got - want) <= 0.03 * (1.0 + std::abs(want)),
                       std::string(tag) + " sliced output matches FP64 reference (rank=" + std::to_string(rank) + ")");
      }
    }
  }
}

void test_branch_rank(int rank, cudaStream_t stream) {
  constexpr int m = 16, cols = 64, out_cols = 96, slice_rows = 32, row_off = 32;
  const float scale = 0.75f;
  const auto x_h = make_bf16(std::size_t(m) * cols, 10 + rank);
  const auto y0_h = make_bf16(std::size_t(m) * out_cols, 20 + rank);
  const auto a_h = make_bf16(std::size_t(rank) * cols, 30 + rank);
  const auto b_h = make_bf16(std::size_t(slice_rows) * rank, 40 + rank);

  Arena dev;
  dev.resize(16ull << 20);
  Bump bump = Bump::over(dev.at(0), dev.capacity());
  auto upload = [&](const auto& vec) {
    using T = typename std::decay_t<decltype(vec)>::value_type;
    auto* d = bump.alloc<T>(vec.size());
    CUDA_CHECK(cudaMemcpyAsync(d, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    return d;
  };
  auto* d_x = upload(x_h);
  auto* d_y = upload(y0_h);
  auto* d_a = upload(a_h);
  auto* d_b = upload(b_h);

  const std::vector<lora::Factors> fs = {{d_a, d_b, rank, slice_rows, scale, row_off}};
  void* d_ws = bump.alloc(lora::branch_scratch_bytes(fs, m, cols, linear::Input::plain, false, out_cols));
  lora::branch(fs, linear::Input::plain, d_x, m, cols, d_y, d_ws, stream, out_cols);

  std::vector<__nv_bfloat16> y_got(y0_h.size());
  CUDA_CHECK(cudaMemcpyAsync(y_got.data(), d_y, y_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  verify_branch_out(y_got, y0_h, x_h, a_h, b_h, m, cols, out_cols, row_off, slice_rows, rank, scale, nullptr, "branch");

  std::vector<float> gate_tbl(out_cols);
  for (int c = 0; c < out_cols; ++c) gate_tbl[c] = 0.25f + 0.01f * float(c);
  const std::vector<norm::Range> ranges = {{0, m, 0}};
  auto* d_h = upload(y0_h);
  auto* d_gate = upload(gate_tbl);
  auto* d_range = upload(ranges);

  const linear::Gate g{.h = d_h, .table = d_gate, .stride = out_cols, .ranges = d_range, .count = 1, .begin = 0};
  void* d_g_ws = bump.alloc(lora::branch_scratch_bytes(fs, m, cols, linear::Input::plain, true, out_cols));
  lora::branch_gate(fs, linear::Input::plain, d_x, m, cols, g, d_g_ws, stream, out_cols);

  std::vector<__nv_bfloat16> h_got(y0_h.size());
  CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_h, h_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  verify_branch_out(h_got, y0_h, x_h, a_h, b_h, m, cols, out_cols, row_off, slice_rows, rank, scale, gate_tbl.data(),
                    "branch_gate");
}

}

int main() {
  return check::run("lora_row_offset", [] {
    auto stream = gpu::Stream::create();
    const lora::KeyPolicy policy{&qkv_alias, nullptr};
    const std::vector<lora::Linear> linears = {{"qkv_proj", 96, 64}};

    const fs::path ok_path = check::scratch("lora_row_offset_qkv.safetensors");
    const fs::path oob_path = check::scratch("lora_row_offset_oob.safetensors");
    const auto qa = make_bf16(4 * 64, 1), qb = make_bf16(32 * 4, 2);
    const auto ka = make_bf16(4 * 64, 3), kb = make_bf16(32 * 4, 4);
    const auto va = make_bf16(4 * 64, 5), vb = make_bf16(32 * 4, 6);
    write_lora_file(ok_path, {{"to_q", 32, 64, 4, qa, qb},
                              {"to_k", 32, 64, 4, ka, kb},
                              {"to_v", 32, 64, 4, va, vb}});
    write_lora_file(oob_path, {{"bad_oob", 32, 64, 4, qa, qb}});

    {
      const lora::Stack st = lora::open(std::array{lora::File{ok_path, 0.5f, lora::Apply::fold}}, linears, policy);
      const std::size_t fbytes = lora::factor_bytes(st, lora::Apply::fold, "qkv_proj");
      check::require(fbytes > 0, "factor_bytes > 0");
      Arena fdev;
      fdev.resize(fbytes + (1ull << 20));
      const auto factors = lora::read_factors(st, lora::Apply::fold, "qkv_proj", fdev.at(0), stream);
      check::require(factors.size() == 3, "3 sliced factors returned for fused qkv_proj");
      check::require(factors[0].row_offset == 0 && factors[1].row_offset == 32 && factors[2].row_offset == 64,
                     "exact row_offsets 0, 32, 64");
      check::require(!lora::can_branch_down(factors, 96), "can_branch_down false when row_offset != 0");

      check::require(!check::error_of([&] {
        (void)lora::open(std::array{lora::File{oob_path, 1.f, lora::Apply::fold}}, linears, policy);
      }).empty(), "out-of-bounds row_offset + out_rows throws");

      std::vector<float> w_init(96 * 64);
      for (std::size_t i = 0; i < w_init.size(); ++i) w_init[i] = round_bf16_host(0.01f * float(int(i % 29) - 14));
      std::vector<float> w_ref = w_init;
      const std::array<std::tuple<int, const std::vector<__nv_bfloat16>*, const std::vector<__nv_bfloat16>*>, 3> slices = {{
          {0, &qa, &qb},
          {32, &ka, &kb},
          {64, &va, &vb},
      }};
      for (const auto& [off, pa, pb] : slices) {
        for (int r = 0; r < 32; ++r) {
          for (int c = 0; c < 64; ++c) {
            float acc = 0.f;
            for (int k = 0; k < 4; ++k)
              acc += __bfloat162float((*pb)[std::size_t(r) * 4 + k]) * __bfloat162float((*pa)[std::size_t(k) * 64 + c]);
            float& dst = w_ref[std::size_t(off + r) * 64 + c];
            dst = round_bf16_host(round_bf16_host(dst) + round_bf16_host(0.5f * round_bf16_host(acc)));
          }
        }
      }

      Arena wdev;
      wdev.resize(w_init.size() * sizeof(float));
      auto* d_w = reinterpret_cast<float*>(wdev.at(0));
      CUDA_CHECK(cudaMemcpyAsync(d_w, w_init.data(), w_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      lora::fold(d_w, 96, 64, factors, stream);
      std::vector<float> w_got(w_init.size());
      CUDA_CHECK(cudaMemcpyAsync(w_got.data(), d_w, w_got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);

      for (std::size_t i = 0; i < w_got.size(); ++i) {
        const float tol = std::max(1e-5f, std::abs(w_ref[i]) * 0.01f);
        check::require(std::abs(w_got[i] - w_ref[i]) <= tol, "lora::fold sliced row matches CPU reference");
      }
    }

    test_branch_rank(1, stream);
    test_branch_rank(8, stream);

    {
      constexpr int m = 8, in_dim = 64, hidden_half = 128, fc1_out = 256, rank = 8;
      const auto x_h = make_bf16(std::size_t(m) * in_dim, 101);
      const auto w1_h = make_bf16(std::size_t(fc1_out) * in_dim, 102);
      const auto w2_h = make_bf16(std::size_t(in_dim) * hidden_half, 103);
      const auto a_h = make_bf16(std::size_t(rank) * in_dim, 104);
      const auto b_h = make_bf16(std::size_t(hidden_half) * rank, 105);

      Arena dev;
      dev.resize(32ull << 20);
      Bump bump = Bump::over(dev.at(0), dev.capacity());
      auto* d_x = bump.alloc<__nv_bfloat16>(x_h.size());
      auto* d_w1 = bump.alloc<__nv_bfloat16>(w1_h.size());
      auto* d_w2 = bump.alloc<__nv_bfloat16>(w2_h.size());
      auto* d_a = bump.alloc<__nv_bfloat16>(a_h.size());
      auto* d_b = bump.alloc<__nv_bfloat16>(b_h.size());
      auto* d_y = bump.alloc<__nv_bfloat16>(std::size_t(m) * in_dim);
      CUDA_CHECK(cudaMemcpyAsync(d_x, x_h.data(), x_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_w1, w1_h.data(), w1_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_w2, w2_h.data(), w2_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_a, a_h.data(), a_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b, b_h.data(), b_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

      const lora::Factors sliced{d_a, d_b, rank, hidden_half, 0.5f, hidden_half};
      const std::vector<lora::Factors> br = {sliced};
      check::require(!lora::can_branch_down(br, fc1_out), "can_branch_down false for sliced fc1");
      bool caught_invalid_arg = false;
      try {
        linear::SwiGLUBranch dummy[1]{};
        void* d_tmp = bump.alloc(lora::down_scratch_bytes(br, m));
        (void)lora::branch_down(br, d_x, m, in_dim, d_tmp, dummy, 1, stream);
      } catch (const std::invalid_argument&) {
        caught_invalid_arg = true;
      }
      check::require(caught_invalid_arg, "branch_down throws std::invalid_argument on row_offset != 0");

      nn::Linear fc1{.w = {.codes = d_w1, .rows = fc1_out, .cols = in_dim},
                     .format = linear::Format::bf16,
                     .path = linear::Path::base,
                     .branch = br};
      nn::Linear fc2{.w = {.codes = d_w2, .rows = in_dim, .cols = hidden_half},
                     .format = linear::Format::bf16,
                     .path = linear::Path::base};
      nn::Mlp mlp{.fc1 = fc1, .fc2 = fc2, .act = nn::Activation::swiglu};

      nn::Ctx meas = nn::Ctx::measure();
      mlp.forward(meas, {d_x, m, in_dim}, {d_y, m, in_dim});
      void* d_ctx = bump.alloc(meas.peak_bytes);
      nn::Ctx ctx = nn::Ctx::over(d_ctx, meas.peak_bytes, stream);
      mlp.forward(ctx, {d_x, m, in_dim}, {d_y, m, in_dim});

      std::vector<__nv_bfloat16> y_got(std::size_t(m) * in_dim);
      CUDA_CHECK(cudaMemcpyAsync(y_got.data(), d_y, y_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);

      std::vector<double> fc1_ref(std::size_t(m) * fc1_out, 0.0);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < fc1_out; ++c) {
          double acc = 0.0;
          for (int k = 0; k < in_dim; ++k)
            acc += double(__bfloat162float(x_h[std::size_t(r) * in_dim + k])) *
                   double(__bfloat162float(w1_h[std::size_t(c) * in_dim + k]));
          if (c >= hidden_half) {
            double delta = 0.0;
            for (int rk = 0; rk < rank; ++rk) {
              double dot = 0.0;
              for (int k = 0; k < in_dim; ++k)
                dot += double(__bfloat162float(x_h[std::size_t(r) * in_dim + k])) *
                       double(__bfloat162float(a_h[std::size_t(rk) * in_dim + k]));
              delta += double(__bfloat162float(b_h[std::size_t(c - hidden_half) * rank + rk])) * dot;
            }
            acc += 0.5 * delta;
          }
          fc1_ref[std::size_t(r) * fc1_out + c] = acc;
        }
      }
      std::vector<double> act_ref(std::size_t(m) * hidden_half, 0.0);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < hidden_half; ++c) {
          const double g = fc1_ref[std::size_t(r) * fc1_out + c];
          const double v = fc1_ref[std::size_t(r) * fc1_out + hidden_half + c];
          act_ref[std::size_t(r) * hidden_half + c] = (g / (1.0 + std::exp(-g))) * v;
        }
      }
      std::vector<double> y_ref(std::size_t(m) * in_dim, 0.0);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < in_dim; ++c) {
          double acc = 0.0;
          for (int k = 0; k < hidden_half; ++k)
            acc += act_ref[std::size_t(r) * hidden_half + k] *
                   double(__bfloat162float(w2_h[std::size_t(c) * hidden_half + k]));
          y_ref[std::size_t(r) * in_dim + c] = acc;
        }
      }
      const double err = check::rel_l2(y_got.data(), y_ref.data(), y_ref.size());
      check::require(err < 0.02, "nn::Mlp with sliced fc1 branch matches FP64 reference, rel_l2=" + std::to_string(err));
    }

    {
      constexpr int k_m = 8, k_cols = 128, k_slice = 64, k_out = 3 * k_slice, k_r256 = 256, k_r32 = 32;
      const auto qa = make_bf16(std::size_t(k_r256) * k_cols, 201, 0.05f);
      const auto qb = make_bf16(std::size_t(k_slice) * k_r256, 202, 0.05f);
      const auto ka = make_bf16(std::size_t(k_r256) * k_cols, 203, 0.05f);
      const auto kb = make_bf16(std::size_t(k_slice) * k_r256, 204, 0.05f);
      const auto va = make_bf16(std::size_t(k_r256) * k_cols, 205, 0.05f);
      const auto vb = make_bf16(std::size_t(k_slice) * k_r256, 206, 0.05f);
      const auto sa = make_bf16(std::size_t(k_r32) * k_cols, 207, 0.05f);
      const auto sb = make_bf16(std::size_t(k_out) * k_r32, 208, 0.05f);
      const auto x_h = make_bf16(std::size_t(k_m) * k_cols, 209, 0.25f);
      const auto y0_h = make_bf16(std::size_t(k_m) * k_out, 210, 0.25f);

      Arena dev;
      dev.resize(64ull << 20);
      Bump bump = Bump::over(dev.at(0), dev.capacity());
      auto up = [&](const auto& vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        auto* d = bump.alloc<T>(vec.size(), 256);
        CUDA_CHECK(cudaMemcpyAsync(d, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
        return d;
      };
      const std::vector<lora::Factors> fs = {
          {up(qa), up(qb), k_r256, k_slice, 1.f, 0},
          {up(ka), up(kb), k_r256, k_slice, 1.f, k_slice},
          {up(va), up(vb), k_r256, k_slice, 1.f, 2 * k_slice},
          {up(sa), up(sb), k_r32, k_out, 0.5f, 0},
      };
      std::vector<float> w_init(std::size_t(k_out) * k_cols, 0.1f);
      auto* d_w = up(w_init);
      lora::fold(d_w, k_out, k_cols, fs, stream);
      std::vector<float> w_got(w_init.size());
      CUDA_CHECK(cudaMemcpyAsync(w_got.data(), d_w, w_got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

      auto* d_x = up(x_h);
      auto* d_y = up(y0_h);
      void* d_ws = bump.alloc(lora::branch_scratch_bytes(fs, k_m, k_cols, linear::Input::plain, false, k_out), 256);
      lora::branch(fs, linear::Input::plain, d_x, k_m, k_cols, d_y, d_ws, stream, k_out);
      std::vector<__nv_bfloat16> y_got(y0_h.size());
      CUDA_CHECK(cudaMemcpyAsync(y_got.data(), d_y, y_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);

      std::vector<double> w_ref(w_init.begin(), w_init.end());
      auto add_ref = [&](const auto& a, const auto& b, int off, int rows, int r, double sc) {
        for (int i = 0; i < rows; ++i)
          for (int j = 0; j < k_cols; ++j) {
            double acc = 0.0;
            for (int k = 0; k < r; ++k)
              acc += double(__bfloat162float(b[std::size_t(i) * r + k])) *
                     double(__bfloat162float(a[std::size_t(k) * k_cols + j]));
            w_ref[std::size_t(off + i) * k_cols + j] += sc * acc;
          }
      };
      add_ref(qa, qb, 0, k_slice, k_r256, 1.0);
      add_ref(ka, kb, k_slice, k_slice, k_r256, 1.0);
      add_ref(va, vb, 2 * k_slice, k_slice, k_r256, 1.0);
      add_ref(sa, sb, 0, k_out, k_r32, 0.5);
      double fd = 0.0, fn = 0.0;
      for (std::size_t i = 0; i < w_ref.size(); ++i) {
        const double d = double(w_got[i]) - w_ref[i];
        fd += d * d;
        fn += w_ref[i] * w_ref[i];
      }
      check::require(std::sqrt(fd / fn) < 0.015, "r=256 split-QKV + r=32 stacked fold matches FP64 oracle");

      std::vector<double> y_ref(y0_h.size(), 0.0);
      for (int m_i = 0; m_i < k_m; ++m_i)
        for (int c = 0; c < k_out; ++c) {
          double acc = double(__bfloat162float(y0_h[std::size_t(m_i) * k_out + c]));
          for (int j = 0; j < k_cols; ++j)
            acc += double(__bfloat162float(x_h[std::size_t(m_i) * k_cols + j])) *
                   (w_ref[std::size_t(c) * k_cols + j] - 0.1);
          y_ref[std::size_t(m_i) * k_out + c] = acc;
        }
      check::require(check::rel_l2(y_got.data(), y_ref.data(), y_ref.size()) < 0.02,
                     "r=256 split-QKV + r=32 stacked branch matches FP64 oracle");
    }

    std::error_code ec;
    fs::remove(ok_path, ec);
    fs::remove(oob_path, ec);
  });
}

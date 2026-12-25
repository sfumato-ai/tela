#include "check.h"
#include "core/check.h"
#include "models/h3/tst.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;

// Reference CPU implementation matching ComfyUI-YoYo-H3-TST (yoyo_h3_tst.py).
std::vector<float> cpu_reference_gamma(const std::vector<float>& q_sum, const std::vector<float>& k_sum, int heads,
                                       int frames, int rpf, float tau_eff) {
  constexpr int d = 128;
  constexpr double eps = 1e-8;
  std::vector<float> out(heads, 1.f);
  if (frames < 2 || tau_eff == 0.f) return out;
  const double log_f = std::log(double(frames));
  const double scale = (1.0 / double(rpf)) * (1.0 / double(rpf)) / std::sqrt(double(d));

  for (int h = 0; h < heads; ++h) {
    std::vector<double> a(frames * frames, 0.0);
    double h_row = 0.0;
    for (int i = 0; i < frames; ++i) {
      double mx = -1e300;
      for (int j = 0; j < frames; ++j) {
        double dot = 0.0;
        for (int k = 0; k < d; ++k) {
          dot += double(q_sum[(std::size_t(h) * frames + i) * d + k]) *
                 double(k_sum[(std::size_t(h) * frames + j) * d + k]);
        }
        a[i * frames + j] = dot * scale;
        mx = std::max(mx, a[i * frames + j]);
      }
      double sum = 0.0;
      for (int j = 0; j < frames; ++j) {
        a[i * frames + j] = std::exp(a[i * frames + j] - mx);
        sum += a[i * frames + j];
      }
      double ent = 0.0;
      for (int j = 0; j < frames; ++j) {
        const double p = std::max(a[i * frames + j] / std::max(sum, eps), eps);
        a[i * frames + j] = p;
        ent -= p * std::log(p);
      }
      h_row += ent;
    }
    h_row = (h_row / double(frames)) / log_f;

    std::vector<double> m(frames * frames, 0.0);
    double tr = 0.0;
    for (int i = 0; i < frames; ++i) {
      for (int j = 0; j < frames; ++j) {
        double acc = 0.0;
        for (int k = 0; k < frames; ++k) acc += a[i * frames + k] * a[j * frames + k];
        m[i * frames + j] = acc;
      }
      tr += m[i * frames + i];
    }
    tr = std::max(tr, eps);
    for (double& v : m) v /= tr;

    for (int sweep = 0; sweep < 20; ++sweep) {
      double max_off = 0.0;
      for (int p = 0; p < frames - 1; ++p) {
        for (int q = p + 1; q < frames; ++q) {
          const double apq = m[p * frames + q];
          max_off = std::max(max_off, std::abs(apq));
          if (std::abs(apq) <= 1e-12) continue;
          const double app = m[p * frames + p], aqq = m[q * frames + q];
          const double theta = 0.5 * (aqq - app) / apq;
          const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(1.0 + theta * theta));
          const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
          for (int r = 0; r < frames; ++r) {
            if (r == p || r == q) continue;
            const double mrp = m[r * frames + p], mrq = m[r * frames + q];
            m[r * frames + p] = m[p * frames + r] = c * mrp - s * mrq;
            m[r * frames + q] = m[q * frames + r] = s * mrp + c * mrq;
          }
          m[p * frames + p] = app - t * apq;
          m[q * frames + q] = aqq + t * apq;
          m[p * frames + q] = m[q * frames + p] = 0.0;
        }
      }
      if (max_off <= 1e-12) break;
    }

    std::vector<double> eig(frames);
    double es = 0.0;
    for (int i = 0; i < frames; ++i) {
      eig[i] = std::max(m[i * frames + i], eps);
      es += eig[i];
    }
    double h_vn = 0.0;
    for (int i = 0; i < frames; ++i) {
      const double p = std::max(eig[i] / std::max(es, eps), eps);
      h_vn -= p * std::log(p);
    }
    h_vn /= log_f;
    out[h] = float(std::exp((h_row - h_vn) * double(tau_eff)));
  }
  return out;
}

void test_schedule() {
  require(std::abs(model::tst::layer_weight(0, 40) - 0.f) < 1e-6f, "layer 0 weight == 0");
  require(std::abs(model::tst::layer_weight(39, 40) - 1.f) < 1e-6f, "last layer weight == 1");
  require(std::abs(model::tst::step_weight(0, 10) - 1.f) < 1e-6f, "step 0 weight == 1");
  require(std::abs(model::tst::step_weight(9, 10) - 0.f) < 1e-6f, "last step weight == 0");
}

void test_gamma_gpu_vs_cpu() {
  constexpr int heads = 8;
  constexpr int frames = 12;
  constexpr int rpf = 16;
  constexpr int d = 128;
  constexpr float tau_eff = 0.25f;

  std::vector<float> q_sum(std::size_t(heads) * frames * d);
  std::vector<float> k_sum(std::size_t(heads) * frames * d);
  for (int h = 0; h < heads; ++h) {
    for (int f = 0; f < frames; ++f) {
      for (int k = 0; k < d; ++k) {
        const std::size_t idx = (std::size_t(h) * frames + f) * d + k;
        // Mix of fragmented (diagonal-heavy) and over-mixed (uniform) heads.
        if (h % 2 == 0) {
          q_sum[idx] = float(rpf) * std::sin(0.37f * float(f + 1) + 0.13f * float(k + h));
          k_sum[idx] = float(rpf) * std::sin(0.37f * float(f + 1) + 0.13f * float(k + h));
        } else {
          q_sum[idx] = float(rpf) * (1.0f + 0.05f * std::cos(0.19f * float(f) + 0.07f * float(k)));
          k_sum[idx] = float(rpf) * (1.0f + 0.05f * std::sin(0.11f * float(f) + 0.09f * float(k)));
        }
      }
    }
  }

  const std::vector<float> ref = cpu_reference_gamma(q_sum, k_sum, heads, frames, rpf, tau_eff);

  const std::size_t ws_bytes = model::tst::workspace_bytes(heads, frames);
  DeviceBuf<char> ws_buf(ws_bytes);
  const model::tst::Workspace ws = model::tst::Workspace::bind(ws_buf.ptr, heads, frames);

  CUDA_CHECK(cudaMemcpy(ws.q_sum, q_sum.data(), q_sum.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ws.k_sum, k_sum.data(), k_sum.size() * sizeof(float), cudaMemcpyHostToDevice));

  model::tst::compute_gamma(ws, heads, frames, rpf, tau_eff, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> got(heads, 0.f);
  CUDA_CHECK(cudaMemcpy(got.data(), ws.gamma, heads * sizeof(float), cudaMemcpyDeviceToHost));

  for (int h = 0; h < heads; ++h) {
    const float diff = std::abs(got[h] - ref[h]);
    if (!(diff < 2e-4f)) {
      std::fprintf(stderr, "head %d mismatch: got=%.6f ref=%.6f diff=%.6f\n", h, got[h], ref[h], diff);
      require(false, "TST gamma GPU vs CPU parity");
    }
  }

  // tau == 0 must produce exact 1.0
  model::tst::compute_gamma(ws, heads, frames, rpf, 0.f, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got.data(), ws.gamma, heads * sizeof(float), cudaMemcpyDeviceToHost));
  for (int h = 0; h < heads; ++h) require(got[h] == 1.f, "tau == 0 produces gamma == 1.0");
}

}  // namespace

int main() {
  if (!test_gpu::has_cuda_device()) return 77;
  test_schedule();
  test_gamma_gpu_vs_cpu();
  std::puts("h3_tst: PASS");
  return 0;
}

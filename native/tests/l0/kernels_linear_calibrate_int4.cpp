#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "int8_oracle.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace h3;
using namespace h3::linear;
using check::require;
using oracle::Buffer;
using oracle::Random;

double gaussian(Random& rng) {
  return (rng.uniform() + rng.uniform() + rng.uniform() + rng.uniform() - 2.0) * std::sqrt(3.0);
}

void hadamard_f64(double* x, int n) {
  for (int step = 1; step < n; step <<= 1) {
    for (int i = 0; i < n; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const double a = x[i + j];
        const double b = x[i + j + step];
        x[i + j] = a + b;
        x[i + j + step] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(double(n));
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

struct CalibHostOut {
  std::vector<std::uint8_t> qw;
  std::vector<__half> ws;
  std::vector<__nv_bfloat16> lu;
  std::vector<__nv_bfloat16> ld;
  std::vector<__nv_bfloat16> sm;
  std::vector<double> iter_errs;
  double best_err = 0.0;
};

CalibHostOut run_calibrator(const std::vector<float>& w_host, const std::vector<__nv_bfloat16>& x_rms_host, int n,
                            int k, const int4::CalibrateOptions& opts, int layer_idx, cudaStream_t stream) {
  const int rank = opts.rank;
  const int grp = opts.group_size;
  Buffer<float> d_w(w_host);
  Buffer<__nv_bfloat16> d_x(x_rms_host);
  Buffer<std::byte> d_out(int4::weight_bytes(n, k, rank, grp));

  const Weight w_view = int4::place_weight(d_out.pointer, n, k, rank, grp);
  int4::Calibrator cal(n, k, rank, opts);
  const auto raw = cal.calibrate_layer(d_w.pointer, d_x.pointer, n, k, layer_idx, w_view, stream);

  CalibHostOut out;
  out.qw.resize(std::size_t(n) * (k / 2));
  out.ws.resize(std::size_t(n) * (k / grp));
  out.lu.resize(std::size_t(n) * rank);
  out.ld.resize(std::size_t(rank) * k);
  out.sm.resize(std::size_t(k));
  CUDA_CHECK(cudaMemcpyAsync(out.qw.data(), raw.q_weight, out.qw.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.ws.data(), raw.w_scale_nk, out.ws.size() * sizeof(__half), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(out.lu.data(), raw.lora_up, out.lu.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(out.ld.data(), raw.lora_down_raw, out.ld.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(out.sm.data(), raw.smooth_scale, out.sm.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  out.iter_errs = cal.last_iter_errors();
  out.best_err = cal.last_best_error();
  return out;
}

std::vector<float> reconstruct_smoothed(const CalibHostOut& out, int n, int k, int rank, int grp) {
  const int groups = k / grp;
  std::vector<float> w_hat(std::size_t(n) * k, 0.f);
  std::vector<double> blk(grp);
  for (int row = 0; row < n; ++row) {
    const std::uint8_t* qw_row = out.qw.data() + std::size_t(row) * (k / 2);
    for (int g = 0; g < groups; ++g) {
      const double sf = double(__half2float(out.ws[std::size_t(row) * groups + g]));
      for (int j = 0; j < grp; ++j) {
        const int col = g * grp + j;
        const std::uint8_t byte = qw_row[col >> 1];
        const int nib = (col & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        const int qi = nib >= 8 ? (nib - 16) : nib;
        blk[j] = double(qi) * sf;
      }
      hadamard_f64(blk.data(), grp);
      for (int j = 0; j < grp; ++j) w_hat[std::size_t(row) * k + g * grp + j] = float(blk[j]);
    }
    for (int r = 0; r < rank; ++r) {
      const float u = __bfloat162float(out.lu[std::size_t(row) * rank + r]);
      const __nv_bfloat16* ld_r = out.ld.data() + std::size_t(r) * k;
      float* dst = w_hat.data() + std::size_t(row) * k;
      for (int c = 0; c < k; ++c) dst[c] += u * __bfloat162float(ld_r[c]);
    }
  }
  return w_hat;
}

double diag_hessian_rel_err(const std::vector<float>& w_orig, const std::vector<__nv_bfloat16>& x_rms,
                            const CalibHostOut& out, int n, int k, int rank, int grp, double damping) {
  const std::vector<float> w_hat = reconstruct_smoothed(out, n, k, rank, grp);
  std::vector<double> h(k);
  double sum_h = 0.0;
  for (int c = 0; c < k; ++c) {
    const double xr = std::max(double(__bfloat162float(x_rms[c])), 1e-5);
    const double sm = std::max(double(__bfloat162float(out.sm[c])), 1e-5);
    const double d = xr / sm;
    h[c] = d * d;
    sum_h += h[c];
  }
  const double mean_h = std::max(sum_h / double(k), 1e-30);
  double num = 0.0, den = 0.0;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < k; ++c) {
      const double sm = double(__bfloat162float(out.sm[c]));
      const double ws = double(w_orig[std::size_t(r) * k + c]) * sm;
      const double diff = ws - double(w_hat[std::size_t(r) * k + c]);
      const double hd = h[c] + damping * mean_h;
      num += diff * diff * hd;
      den += ws * ws * hd;
    }
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

void check_finite_and_bounded(const CalibHostOut& out, float max_ld_abs) {
  for (auto v : out.ws) require(std::isfinite(__half2float(v)), "non-finite w_scale");
  for (auto v : out.lu) require(std::isfinite(__bfloat162float(v)), "non-finite lora_up");
  float ld_max = 0.f;
  for (auto v : out.ld) {
    const float f = __bfloat162float(v);
    require(std::isfinite(f), "non-finite lora_down");
    ld_max = std::max(ld_max, std::fabs(f));
  }
  for (auto v : out.sm) require(std::isfinite(__bfloat162float(v)), "non-finite smooth_scale");
  require(ld_max <= max_ld_abs,
          "lora_down blew up: max |lora_down|=" + std::to_string(ld_max) + " > " + std::to_string(max_ld_abs));
}

void test_blowup_regression(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 512;
  Random rng(101);
  std::vector<float> w(std::size_t(k_n) * k_k);
  for (float& v : w) v = static_cast<float>(0.04 * gaussian(rng));

  std::vector<__nv_bfloat16> x_rms(k_k);
  for (int c = 0; c < k_k; ++c) {
    float val = 0.003876f;
    if (c < 24) val = 54.75f;
    else if (c < 64) val = 1.5f;
    else if (c < 192) val = 0.08f;
    x_rms[c] = __float2bfloat16_rn(val);
  }

  int4::CalibrateOptions base_opts{};
  base_opts.gamma = 0.f;
  base_opts.iters = 0;
  base_opts.clip_w = 0.90f;
  base_opts.diag_gptq = false;

  int4::CalibrateOptions def_opts{};
  const CalibHostOut out_base = run_calibrator(w, x_rms, k_n, k_k, base_opts, 0, stream);
  const CalibHostOut out_def = run_calibrator(w, x_rms, k_n, k_k, def_opts, 0, stream);
  check_finite_and_bounded(out_def, 50.f);

  const double err_base = diag_hessian_rel_err(w, x_rms, out_base, k_n, k_k, def_opts.rank, def_opts.group_size, 0.01);
  const double err_def = diag_hessian_rel_err(w, x_rms, out_def, k_n, k_k, def_opts.rank, def_opts.group_size, 0.01);
  const double cut_pct = (1.0 - err_def / err_base) * 100.0;
  std::printf("  blowup_14126x: base=%.5f def=%.5f cut=%.1f%%\n", err_base, err_def, cut_pct);
  require(cut_pct >= 25.0, "damped HSVD+DiagGPTQ must cut >=25% error on 14,126x spread");
}

void test_rank_deficient_quasar(cudaStream_t stream) {
  constexpr int k_n = 256, k_k = 512;
  Random rng(202);
  std::vector<float> a(std::size_t(k_n) * 12), b(std::size_t(12) * k_k);
  for (float& v : a) v = static_cast<float>(0.1 * gaussian(rng));
  for (float& v : b) v = static_cast<float>(0.1 * gaussian(rng));
  std::vector<float> w(std::size_t(k_n) * k_k, 0.f);
  for (int r = 0; r < k_n; ++r)
    for (int j = 0; j < 12; ++j)
      for (int c = 0; c < k_k - 64; ++c)
        w[std::size_t(r) * k_k + c] += a[std::size_t(r) * 12 + j] * b[std::size_t(j) * k_k + c];

  std::vector<__nv_bfloat16> x_rms(k_k);
  for (int c = 0; c < k_k; ++c) x_rms[c] = __float2bfloat16_rn(c < k_k - 64 ? 1.0f : 0.0f);

  int4::CalibrateOptions def_opts{};
  const CalibHostOut out = run_calibrator(w, x_rms, k_n, k_k, def_opts, 1, stream);
  check_finite_and_bounded(out, 50.f);
  std::printf("  rank_deficient_quasar: ok (best_err=%.6g)\n", out.best_err);
}

void test_monotonic_and_l2_ablation(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 1024;
  Random rng(303);
  std::vector<float> w(std::size_t(k_n) * k_k);
  for (float& v : w) {
    const double g = gaussian(rng);
    v = static_cast<float>(0.025 * g * (1.0 + 0.35 * g * g));
  }
  std::vector<__nv_bfloat16> x_rms(k_k);
  for (int c = 0; c < k_k; ++c) {
    const int in_g = c % 256;
    const float val = (in_g < 16) ? 20.0f : ((in_g < 64) ? 2.5f : 0.2f);
    x_rms[c] = __float2bfloat16_rn(val);
  }

  int4::CalibrateOptions l1_opts{};
  l1_opts.clip_w = 0.90f;
  l1_opts.diag_gptq = false;

  int4::CalibrateOptions l1_clip_opts{};
  l1_clip_opts.clip_w = 0.0f;
  l1_clip_opts.diag_gptq = false;

  int4::CalibrateOptions full_opts{};

  int4::CalibrateOptions no_iter_opts = full_opts;
  no_iter_opts.iters = 0;

  const CalibHostOut out_no_iter = run_calibrator(w, x_rms, k_n, k_k, no_iter_opts, 2, stream);
  const CalibHostOut out_l1 = run_calibrator(w, x_rms, k_n, k_k, l1_opts, 2, stream);
  const CalibHostOut out_clip = run_calibrator(w, x_rms, k_n, k_k, l1_clip_opts, 2, stream);
  const CalibHostOut out_full = run_calibrator(w, x_rms, k_n, k_k, full_opts, 2, stream);

  require(out_full.iter_errs.size() == 3, "iters=3 must record 3 iteration errors");
  const double min_iter = *std::min_element(out_full.iter_errs.begin(), out_full.iter_errs.end());
  require(std::fabs(out_full.best_err - min_iter) <= 1e-9 * std::max(min_iter, 1.0),
          "best_err must match min across iterations");
  require(out_full.iter_errs[2] <= out_full.iter_errs[0] * 1.001, "T=3 alternating loop must improve over T=1");

  const double e_no_iter = diag_hessian_rel_err(w, x_rms, out_no_iter, k_n, k_k, 32, 256, 0.01);
  const double e_l1 = diag_hessian_rel_err(w, x_rms, out_l1, k_n, k_k, 32, 256, 0.01);
  const double e_clip = diag_hessian_rel_err(w, x_rms, out_clip, k_n, k_k, 32, 256, 0.01);
  const double e_full = diag_hessian_rel_err(w, x_rms, out_full, k_n, k_k, 32, 256, 0.01);
  std::printf("  synth_ablation: iters0=%.5f L1=%.5f L1+clip=%.5f L1+clip+DiagGPTQ=%.5f (iters=[%.4g, %.4g, %.4g])\n",
              e_no_iter, e_l1, e_clip, e_full, out_full.iter_errs[0], out_full.iter_errs[1], out_full.iter_errs[2]);
  require(e_full < e_no_iter, "T=3 must beat iters=0");
  require(e_clip <= e_l1 + 1e-5, "10-pt weighted clip search must not regress over fixed 0.90");
  require(e_full < e_clip, "Diag-Hadamard-Block256 GPTQ must strictly beat weighted RTN on non-uniform channels");
}

void test_h3_width_and_guards(cudaStream_t stream) {
  constexpr int k_n = 512, k_k = 5376;
  Random rng(404);
  std::vector<float> w(std::size_t(k_n) * k_k);
  for (float& v : w) v = static_cast<float>(0.03 * gaussian(rng));
  std::vector<__nv_bfloat16> x_rms(k_k);
  for (int c = 0; c < k_k; ++c) x_rms[c] = __float2bfloat16_rn((c % 256 < 8) ? 18.0f : 0.4f);

  int4::CalibrateOptions def_opts{};
  const CalibHostOut out = run_calibrator(w, x_rms, k_n, k_k, def_opts, 3, stream);
  check_finite_and_bounded(out, 50.f);
  require(out.iter_errs.size() == 3 && out.iter_errs[2] <= out.iter_errs[0] * 1.001,
          "H3-width K=5376 calibration must converge cleanly");

  Buffer<float> d_w(std::vector<float>(std::size_t(256) * 512, 0.01f));
  Buffer<__nv_bfloat16> d_x(std::vector<__nv_bfloat16>(512, __float2bfloat16_rn(1.0f)));
  Buffer<std::byte> d_out(int4::weight_bytes(256, 512, 32, 256));
  int4::Calibrator cal(256, 512, 32, def_opts);
  Weight bad_rank = int4::place_weight(d_out.pointer, 256, 512, 32, 256);
  bad_rank.rank = 64;
  require(!check::error_of([&] { cal.calibrate_layer(d_w.pointer, d_x.pointer, 256, 512, 0, bad_rank, stream); }).empty(),
          "rank > calibrator max rank must throw");
  Weight bad_grp = int4::place_weight(d_out.pointer, 256, 512, 32, 256);
  bad_grp.group_size = 96;
  require(!check::error_of([&] { cal.calibrate_layer(d_w.pointer, d_x.pointer, 256, 512, 0, bad_grp, stream); }).empty(),
          "unsupported group_size=96 must throw");
  Weight ok_w = int4::place_weight(d_out.pointer, 256, 512, 32, 256);
  require(!check::error_of([&] { cal.calibrate_layer(d_w.pointer, d_x.pointer, 256, 384, 0, ok_w, stream); }).empty(),
          "k not divisible by group_size must throw");
  std::printf("  h3_width_5376_and_guards: ok\n");
}

std::vector<float> load_int8_or_bf16_layer(const Safetensors& ckpt, const std::string& pfx, int& n, int& k,
                                           cudaStream_t stream) {
  std::string base = "model.diffusion_model." + pfx;
  if (!ckpt.has(base + ".weight")) base = pfx;
  const std::string key = base + ".weight";
  const TensorView& v = ckpt.at(key);
  n = int(v.shape[0]);
  k = int(v.shape[1]);
  const std::size_t count = std::size_t(n) * k;
  std::vector<float> out(count);
  if (v.dtype == Dtype::i8) {
    const TensorView& sv = ckpt.at(key + "_scale");
    bool convrot = false;
    if (ckpt.has(base + ".comfy_quant")) {
      const TensorView& cq = ckpt.at(base + ".comfy_quant");
      const std::string cq_str(reinterpret_cast<const char*>(cq.data), cq.bytes);
      convrot = cq_str.find("convrot") != std::string::npos && cq_str.find("true") != std::string::npos;
    }
    if (convrot) {
      Buffer<std::int8_t> d_codes(count);
      Buffer<float> d_scale(sv.bytes / sizeof(float));
      Buffer<float> d_out(count);
      CUDA_CHECK(cudaMemcpyAsync(d_codes.pointer, v.data, v.bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_scale.pointer, sv.data, sv.bytes, cudaMemcpyHostToDevice, stream));
      Weight w_in{};
      w_in.codes = d_codes.pointer;
      w_in.scale = d_scale.pointer;
      w_in.rows = n;
      w_in.cols = k;
      linear::int8::dequantize_weight(w_in, d_out.pointer, stream);
      CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out.pointer, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return out;
    }
    std::vector<float> sc(sv.bytes / sizeof(float));
    std::memcpy(sc.data(), sv.data, sv.bytes);
    const auto* q = reinterpret_cast<const std::int8_t*>(v.data);
    if (sc.size() == 1) {
      const float s = sc[0];
      for (std::size_t i = 0; i < count; ++i) out[i] = float(q[i]) * s;
    } else {
      for (int r = 0; r < n; ++r) {
        const float s = sc[r];
        for (int c = 0; c < k; ++c) out[std::size_t(r) * k + c] = float(q[std::size_t(r) * k + c]) * s;
      }
    }
  } else {
    read_into(ckpt, key, out.data(), count);
  }
  return out;
}

std::vector<float> load_hessian_matrix(const std::filesystem::path& hess_dir, const nlohmann::json& entry, int& dim) {
  dim = entry.at("dim").get<int>();
  const std::size_t tri_len = std::size_t(dim) * (dim + 1) / 2;
  std::ifstream f(hess_dir / entry.at("file").get<std::string>(), std::ios::binary);
  require(bool(f), "cannot open hessian bin");
  f.seekg(entry.at("offset").get<std::int64_t>());
  std::vector<float> tri(tri_len);
  f.read(reinterpret_cast<char*>(tri.data()), static_cast<std::streamsize>(tri_len * sizeof(float)));
  require(bool(f), "short read on hessian bin");
  std::vector<float> h(std::size_t(dim) * dim);
  std::size_t idx = 0;
  for (int i = 0; i < dim; ++i) {
    for (int j = i; j < dim; ++j) {
      const float val = tri[idx++];
      h[std::size_t(i) * dim + j] = val;
      h[std::size_t(j) * dim + i] = val;
    }
  }
  return h;
}

double full_hessian_rel_err_gpu(const std::vector<float>& w_orig, const std::vector<float>& h_raw,
                                const CalibHostOut& out, int n, int k, int rank, int grp, void* blas_ws,
                                std::size_t blas_ws_bytes, cudaStream_t stream) {
  const std::vector<float> w_hat = reconstruct_smoothed(out, n, k, rank, grp);
  std::vector<float> inv_s(k);
  for (int c = 0; c < k; ++c) inv_s[c] = 1.f / __bfloat162float(out.sm[c]);

  std::vector<float> hs(std::size_t(k) * k);
  double diag_sum = 0.0;
  for (int i = 0; i < k; ++i) {
    const float is_i = inv_s[i];
    for (int j = 0; j < k; ++j) {
      const float v = h_raw[std::size_t(i) * k + j] * is_i * inv_s[j];
      hs[std::size_t(i) * k + j] = v;
    }
    diag_sum += std::max(double(hs[std::size_t(i) * k + i]), 0.0);
  }
  const float damp = static_cast<float>(0.01 * std::max(diag_sum / double(k), 1e-12));
  for (int i = 0; i < k; ++i) hs[std::size_t(i) * k + i] += damp;

  std::vector<float> ws(std::size_t(n) * k), err(std::size_t(n) * k);
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < k; ++c) {
      const float s = __bfloat162float(out.sm[c]);
      const float v = w_orig[std::size_t(r) * k + c] * s;
      ws[std::size_t(r) * k + c] = v;
      err[std::size_t(r) * k + c] = v - w_hat[std::size_t(r) * k + c];
    }
  }

  Buffer<float> d_h(hs);
  Buffer<float> d_a(err);
  Buffer<float> d_b(std::size_t(n) * k);

  sgemm_rm(false, false, n, k, k, 1.f, d_a.pointer, k, d_h.pointer, k, 0.f, d_b.pointer, k, false, blas_ws,
           blas_ws_bytes, stream);
  std::vector<float> eh(std::size_t(n) * k);
  CUDA_CHECK(cudaMemcpyAsync(eh.data(), d_b.pointer, eh.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  double num = 0.0;
  for (std::size_t i = 0; i < err.size(); ++i) num += double(err[i]) * double(eh[i]);

  CUDA_CHECK(cudaMemcpyAsync(d_a.pointer, ws.data(), ws.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  sgemm_rm(false, false, n, k, k, 1.f, d_a.pointer, k, d_h.pointer, k, 0.f, d_b.pointer, k, false, blas_ws,
           blas_ws_bytes, stream);
  CUDA_CHECK(cudaMemcpyAsync(eh.data(), d_b.pointer, eh.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  double den = 0.0;
  for (std::size_t i = 0; i < ws.size(); ++i) den += double(ws[i]) * double(eh[i]);

  return std::sqrt(std::max(num, 0.0) / std::max(den, 1e-30));
}

int run_ablation(const std::filesystem::path& ckpt_path, const std::filesystem::path& scales_path,
                 const std::filesystem::path& hess_dir, cudaStream_t stream) {
  const Safetensors ckpt(ckpt_path);
  const Safetensors scales(scales_path);
  std::ifstream mf(hess_dir / "manifest.json");
  require(bool(mf), "cannot open manifest.json");
  const auto manifest = nlohmann::json::parse(mf);
  std::unordered_map<std::string, nlohmann::json> h_map;
  for (const auto& entry : manifest.at("layers")) h_map[entry.at("name").get<std::string>()] = entry;

  struct Mode {
    const char* name;
    int4::CalibrateOptions opts;
  };
  int4::CalibrateOptions m_base{};
  m_base.gamma = 0.f;
  m_base.iters = 0;
  m_base.clip_w = 0.90f;
  m_base.diag_gptq = false;

  int4::CalibrateOptions m_l1{};
  m_l1.clip_w = 0.90f;
  m_l1.diag_gptq = false;

  int4::CalibrateOptions m_l1_clip{};
  m_l1_clip.clip_w = 0.0f;
  m_l1_clip.diag_gptq = false;

  int4::CalibrateOptions m_l2{};

  const std::vector<Mode> modes = {
      {"Baseline", m_base},
      {"L1", m_l1},
      {"L1+clip", m_l1_clip},
      {"L1+clip+DiagGPTQ", m_l2},
  };

  constexpr int k_blocks[4] = {0, 15, 30, 49};
  constexpr const char* k_projs[4] = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};
  constexpr std::size_t k_ws_bytes = 32ull << 20;
  Buffer<std::byte> d_blas_ws(k_ws_bytes);

  std::vector<double> sum_err(modes.size(), 0.0), sum_ms(modes.size(), 0.0);
  std::vector<std::vector<double>> per_layer(modes.size());
  int count = 0;

  for (int b : k_blocks) {
    for (const char* p : k_projs) {
      const std::string name = "blocks." + std::to_string(b) + "." + p;
      int n = 0, k = 0, dim = 0;
      const std::vector<float> w_orig = load_int8_or_bf16_layer(ckpt, name, n, k, stream);
      const TensorView& xv = scales.at(name);
      std::vector<__nv_bfloat16> x_rms(k);
      std::memcpy(x_rms.data(), xv.data, xv.bytes);
      const std::vector<float> h_raw = load_hessian_matrix(hess_dir, h_map.at(name), dim);
      require(dim == k, "hessian dim mismatch on " + name);

      std::printf("%-28s", name.c_str());
      for (std::size_t mi = 0; mi < modes.size(); ++mi) {
        const auto t0 = std::chrono::steady_clock::now();
        const CalibHostOut out = run_calibrator(w_orig, x_rms, n, k, modes[mi].opts, count, stream);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double err = full_hessian_rel_err_gpu(w_orig, h_raw, out, n, k, modes[mi].opts.rank,
                                                    modes[mi].opts.group_size, d_blas_ws.pointer, k_ws_bytes, stream);
        sum_err[mi] += err;
        sum_ms[mi] += ms;
        per_layer[mi].push_back(err);
        std::printf("  %s=%.5f(%.0fms)", modes[mi].name, err, ms);
      }
      std::printf("\n");
      std::fflush(stdout);
      ++count;
    }
  }

  std::printf("\n=== 16-Layer Full-Hessian Summary ===\n");
  const double base_mean = sum_err[0] / count;
  for (std::size_t mi = 0; mi < modes.size(); ++mi) {
    const double mean = sum_err[mi] / count;
    const double cut = (1.0 - mean / base_mean) * 100.0;
    std::printf("%-18s mean_err=%.5f  cut=%+5.2f%%  16layer_s=%.2f  est_200layer_s=%.1f\n", modes[mi].name, mean, cut,
                sum_ms[mi] / 1000.0, (sum_ms[mi] / 1000.0) * (200.0 / count));
  }
  return 0;
}

}

int main(int argc, char** argv) {
  return check::run("kernels_linear_calibrate_int4", [&] {
    if (!gpu::supported(Format::int4, gpu::read(0))) throw check::Skip{"unsupported GPU"};
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    try {
      if (argc >= 5 && std::string_view(argv[1]) == "--ablate") {
        run_ablation(argv[2], argv[3], argv[4], stream);
      } else {
        test_blowup_regression(stream);
        test_rank_deficient_quasar(stream);
        test_monotonic_and_l2_ablation(stream);
        test_h3_width_and_guards(stream);
      }
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}

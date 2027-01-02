#include "models/common/sampler.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::model {
namespace {

constexpr int k_threads = 256;
constexpr int k_er_sde_quad_pts = 200;

__device__ float blend(float a, float p, float b, float q) { return __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)); }

__device__ __forceinline__ float effective_mask(float m, std::size_t i, std::size_t video_floats, float diff_threshold) {
  if (diff_threshold >= 0.f && i < video_floats) return (m > 1e-6f && m > diff_threshold) ? 1.f : 0.f;
  return m;
}

template <bool HasPool>
__global__ void mask_input_kernel(const float* x, const float* __restrict__ noise,
                                  const float* __restrict__ clean, const float* __restrict__ mask,
                                  float* x_in, std::size_t video_floats, std::size_t floats, float aug,
                                  float audio_factor, float diff_threshold, steps::MaskPool pool) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  float raw_m;
  if constexpr (HasPool) {
    if (i < video_floats) {
      const std::size_t hw = std::size_t(pool.h) * std::size_t(pool.w);
      const std::size_t w = std::size_t(pool.w);
      const std::size_t p = std::size_t(pool.patch);
      const std::size_t rem = i % hw;
      const std::size_t y0 = ((rem / w) / p) * p;
      const std::size_t x0 = ((rem % w) / p) * p;
      const std::size_t base = (i - rem) + y0 * w + x0;
      raw_m = mask[base];
      for (std::size_t dy = 0; dy < p; ++dy)
        for (std::size_t dx = 0; dx < p; ++dx)
          raw_m = fmaxf(raw_m, mask[base + dy * w + dx]);
    } else {
      raw_m = mask[i];
    }
  } else {
    (void)pool;
    raw_m = mask[i];
  }
  const float m = effective_mask(raw_m, i, video_floats, diff_threshold);
  const float injected =
      i < video_floats ? blend(aug, clean[i], 1.f - aug, noise[i]) : __fmul_rn(clean[i], audio_factor);
  x_in[i] = blend(x[i], m, injected, 1.f - m);
}

__global__ void mask_output_kernel(const float* __restrict__ clean, const float* __restrict__ mask,
                                   float* __restrict__ denoised, std::size_t video_floats, std::size_t floats,
                                   float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
    denoised[i] = (m == 0.f) ? clean[i] : blend(denoised[i], m, clean[i], 1.f - m);
  }
}

__device__ __forceinline__ float v_to_x0_elem(float x, float v, float sigma) {
  return __fsub_rn(x, __fmul_rn(sigma, v));
}

template <bool HasMask>
__global__ void velocity_to_x0_scalar_kernel(const float* __restrict__ x_t, float* __restrict__ pred_io,
                                             const float* __restrict__ clean, const float* __restrict__ mask,
                                             std::size_t elems, float sigma) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= elems) return;
  if constexpr (HasMask) {
    if (mask[i] == 0.f) {
      pred_io[i] = clean[i];
      return;
    }
  }
  pred_io[i] = v_to_x0_elem(x_t[i], pred_io[i], sigma);
}

template <bool HasMask>
__global__ void velocity_to_x0_vec4_kernel(const float* __restrict__ x_t, float* __restrict__ pred_io,
                                           const float* __restrict__ clean, const float* __restrict__ mask,
                                           std::size_t vec_count, std::size_t elems, float sigma) {
  const std::size_t v = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (v < vec_count) {
    const float4 xv = reinterpret_cast<const float4*>(x_t)[v];
    if constexpr (HasMask) {
      const float4 mv = reinterpret_cast<const float4*>(mask)[v];
      const float4 cv = reinterpret_cast<const float4*>(clean)[v];
      if (mv.x == 0.f && mv.y == 0.f && mv.z == 0.f && mv.w == 0.f) {
        reinterpret_cast<float4*>(pred_io)[v] = cv;
      } else {
        const float4 pv = reinterpret_cast<const float4*>(pred_io)[v];
        float4 out;
        out.x = (mv.x == 0.f) ? cv.x : v_to_x0_elem(xv.x, pv.x, sigma);
        out.y = (mv.y == 0.f) ? cv.y : v_to_x0_elem(xv.y, pv.y, sigma);
        out.z = (mv.z == 0.f) ? cv.z : v_to_x0_elem(xv.z, pv.z, sigma);
        out.w = (mv.w == 0.f) ? cv.w : v_to_x0_elem(xv.w, pv.w, sigma);
        reinterpret_cast<float4*>(pred_io)[v] = out;
      }
    } else {
      const float4 pv = reinterpret_cast<const float4*>(pred_io)[v];
      float4 out;
      out.x = v_to_x0_elem(xv.x, pv.x, sigma);
      out.y = v_to_x0_elem(xv.y, pv.y, sigma);
      out.z = v_to_x0_elem(xv.z, pv.z, sigma);
      out.w = v_to_x0_elem(xv.w, pv.w, sigma);
      reinterpret_cast<float4*>(pred_io)[v] = out;
    }
  }
  const std::size_t tail_base = vec_count * 4u;
  if (v < elems - tail_base) {
    const std::size_t i = tail_base + v;
    if constexpr (HasMask) {
      if (mask[i] == 0.f) {
        pred_io[i] = clean[i];
        return;
      }
    }
    pred_io[i] = v_to_x0_elem(x_t[i], pred_io[i], sigma);
  }
}

bool is_aligned16(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; }

template <bool HasMask>
void launch_velocity_to_x0(const float* x_t, float* pred_io, const float* clean_opt, const float* mask_opt,
                           std::size_t elems, float sigma, cudaStream_t stream) {
  const bool vec4_ok = elems >= 4u && is_aligned16(x_t) && is_aligned16(pred_io) &&
                       (!HasMask || (is_aligned16(clean_opt) && is_aligned16(mask_opt)));
  if (vec4_ok) {
    const std::size_t vec_count = elems / 4u;
    velocity_to_x0_vec4_kernel<HasMask><<<blocks_for(vec_count, k_threads), k_threads, 0, stream>>>(
        x_t, pred_io, clean_opt, mask_opt, vec_count, elems, sigma);
  } else {
    velocity_to_x0_scalar_kernel<HasMask><<<blocks_for(elems, k_threads), k_threads, 0, stream>>>(
        x_t, pred_io, clean_opt, mask_opt, elems, sigma);
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void step_linear_kernel(float* __restrict__ x, const float* __restrict__ d0, const float* __restrict__ d1,
                                   const float* __restrict__ d2, const float* __restrict__ eps, std::size_t floats,
                                   StepCoeffs c) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  float acc = c.c_x != 0.f ? __fmul_rn(c.c_x, x[i]) : 0.f;
  if (c.w0 != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.w0, d0[i]));
  if (c.w1 != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.w1, d1[i]));
  if (c.w2 != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.w2, d2[i]));
  if (c.c_eps != 0.f) acc = __fadd_rn(acc, __fmul_rn(c.c_eps, eps[i]));
  x[i] = acc;
}

__global__ void cfg_combine_kernel(float* __restrict__ cond, const float* __restrict__ uncond, float cfg_scale,
                                   std::size_t floats) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float diff = __fsub_rn(cond[i], uncond[i]);
    cond[i] = __fadd_rn(uncond[i], __fmul_rn(cfg_scale, diff));
  }
}

void copy_floats(const float* from, float* to, std::size_t floats, cudaStream_t stream) {
  if (from != to && floats > 0)
    CUDA_CHECK(cudaMemcpyAsync(to, from, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

double effective_sigma(std::span<const float> sigmas, int idx, float shift) noexcept {
  if (idx == 0 && sigmas[0] == 1.f) {
    const double s = (std::isfinite(shift) && shift > 0.f) ? double(shift) : 1.0;
    constexpr double k_t0 = 1.0 - 1e-4;
    double sigma0 = (s * k_t0) / (1.0 + (s - 1.0) * k_t0);
    if (sigmas.size() >= 2 && std::isfinite(sigmas[1]) && sigmas[1] < 1.f && sigma0 <= double(sigmas[1]))
      sigma0 = 0.5 * (1.0 + double(sigmas[1]));
    return sigma0;
  }
  return double(sigmas[idx]);
}

void require_open_unit_sigma(double sigma, const char* sampler_name) {
  if (!std::isfinite(sigma) || !(sigma > 0.0 && sigma < 1.0))
    throw std::runtime_error(std::string("sampler: ") + sampler_name + " requires sigmas in (0, 1)");
}

double er_g(double lam) noexcept { return lam * (std::exp(std::pow(lam, 0.3)) + 10.0); }

double log_snr(double sigma) noexcept { return std::log((1.0 - sigma) / sigma); }

StepCoeffs pack_coeffs(double c_x, double w0, double w1 = 0.0, double w2 = 0.0, double c_eps = 0.0) noexcept {
  return {float(c_x), float(w0), float(w1), float(w2), float(c_eps)};
}

StepCoeffs euler_coeffs(double sigma_s, double sigma_t) noexcept {
  const double c_x = sigma_t / sigma_s;
  return pack_coeffs(c_x, 1.0 - c_x);
}

StepCoeffs euler_ancestral_coeffs(double sigma_s, double sigma_t) {
  if (!(sigma_t < sigma_s && sigma_t < 1.0))
    throw std::runtime_error("sampler: euler_ancestral requires decreasing sigmas below 1");
  const double sigma_down = sigma_t * (sigma_t / sigma_s);
  const double r_scale = (1.0 - sigma_t) / (1.0 - sigma_down);
  const double ratio = sigma_down / sigma_s;
  const double c_x = r_scale * ratio;
  const double w0 = r_scale * (1.0 - ratio);
  const double scaled_down = r_scale * sigma_down;
  const double c_eps = std::sqrt(std::max(0.0, sigma_t * sigma_t - scaled_down * scaled_down));
  return pack_coeffs(c_x, w0, 0.0, 0.0, c_eps);
}

void res_phi12(double h, double& phi1, double& phi2) noexcept {
  if (std::fabs(h) < 1e-4) {
    phi1 = 1.0 - h * (0.5 - h * (1.0 / 6.0 - h * (1.0 / 24.0 - h / 120.0)));
    phi2 = 0.5 - h * (1.0 / 6.0 - h * (1.0 / 24.0 - h * (1.0 / 120.0 - h / 720.0)));
    return;
  }
  phi1 = -std::expm1(-h) / h;
  phi2 = (1.0 - phi1) / h;
}

double res_2s_step_h(double sigma_s, double sigma_t) {
  if (!std::isfinite(sigma_s) || !std::isfinite(sigma_t))
    throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sigma_t > 0.0 && sigma_t < sigma_s))
    throw std::runtime_error("sampler: res_2s requires decreasing positive sigmas");
  return std::log(sigma_s / sigma_t);
}

StepCoeffs res_multistep_coeffs(std::span<const float> sigmas, int step, double sigma_s, double sigma_t) {
  if (step == 0) return euler_coeffs(sigma_s, sigma_t);
  const double sigma_prev = double(sigmas[step - 1]);
  if (!std::isfinite(sigma_prev)) throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sigma_prev > 0.0)) return euler_coeffs(sigma_s, sigma_t);
  const double h = std::log(sigma_s / sigma_t);
  const double c2 = std::log(sigma_s / sigma_prev) / h;
  if (!(h > 0.0) || !(std::fabs(c2) > 1e-12)) return euler_coeffs(sigma_s, sigma_t);
  double phi1 = 0.0, phi2 = 0.0;
  res_phi12(h, phi1, phi2);
  const double b2 = phi2 / c2;
  const double b1 = phi1 - b2;
  return pack_coeffs(std::exp(-h), h * b1, h * b2);
}

StepCoeffs res_2s_coeffs(double sigma_s, double sigma_t) {
  const double h = res_2s_step_h(sigma_s, sigma_t);
  double phi1 = 0.0, phi2 = 0.0;
  res_phi12(h, phi1, phi2);
  const double b2 = phi2 / k_res_2s_c2;
  const double b1 = phi1 - b2;
  return pack_coeffs(std::exp(-h), h * b2, h * b1);
}

void validate_step_bounds(std::span<const float> sigmas, int step) {
  if (sigmas.size() < 2) throw std::runtime_error("sampler: sigmas needs at least 2 entries");
  if (step < 0 || std::size_t(step + 1) >= sigmas.size())
    throw std::runtime_error("sampler: step " + std::to_string(step) + " out of range for " +
                             std::to_string(sigmas.size()) + " sigmas");
}

StepCoeffs dpmpp_2m_coeffs(std::span<const float> sigmas, int step, double sigma_s, double sigma_t) {
  if (step == 0) return euler_coeffs(sigma_s, sigma_t);
  const double sigma_prev = double(sigmas[step - 1]);
  if (!std::isfinite(sigma_prev)) throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sigma_prev > 0.0)) return euler_coeffs(sigma_s, sigma_t);
  const double h = std::log(sigma_s / sigma_t);
  const double h_last = std::log(sigma_prev / sigma_s);
  const double r = h_last / h;
  if (!(h > 0.0) || !(r > 1e-12)) return euler_coeffs(sigma_s, sigma_t);
  const double c_x = sigma_t / sigma_s;
  const double gamma = 1.0 - c_x;
  return pack_coeffs(c_x, gamma * (1.0 + 1.0 / (2.0 * r)), -gamma / (2.0 * r));
}

double unipc_logsnr_step(double sigma_s, double sigma_t) noexcept {
  return std::log(((1.0 - sigma_t) * sigma_s) / (sigma_t * (1.0 - sigma_s)));
}

void unipc_bh2_b12(double h, double& b1, double& b2) noexcept {
  if (std::fabs(h) < 5e-2) {
    const double h2 = h * h;
    b1 = 0.5 + h * (1.0 / 12.0 + h2 * (-1.0 / 720.0 + h2 * (1.0 / 30240.0)));
    b2 = (1.0 / 3.0) +
         h * (1.0 / 12.0 + h * (1.0 / 360.0 + h * (-1.0 / 720.0 + h * (-1.0 / 15120.0 + h * (1.0 / 30240.0)))));
    return;
  }
  const double b = std::expm1(-h);
  const double q = b / (-h) - 1.0;
  b1 = q / b;
  b2 = (2.0 * q / (-h) - 1.0) / b;
}

StepCoeffs unipc_coeffs(std::span<const float> sigmas, int step, double sigma_s, double sigma_t) {
  if (sigma_s > 1.0 || sigma_t > 1.0) {
    throw std::runtime_error("sampler: unipc requires sigmas in [0, 1]");
  }
  if (sigma_s == 1.0 || !(sigma_t < sigma_s)) return euler_coeffs(sigma_s, sigma_t);

  const double h = unipc_logsnr_step(sigma_s, sigma_t);
  if (!(h > 1e-12) || step < 1) return euler_coeffs(sigma_s, sigma_t);

  const double sigma_p1 = double(sigmas[step - 1]);
  if (!std::isfinite(sigma_p1)) throw std::runtime_error("sampler: sigmas must be finite");
  if (sigma_p1 > 1.0) throw std::runtime_error("sampler: unipc requires sigmas in [0, 1]");
  if (!(sigma_p1 < 1.0 && sigma_p1 > sigma_s)) return euler_coeffs(sigma_s, sigma_t);

  const double h_p = unipc_logsnr_step(sigma_p1, sigma_s);
  if (!(h_p > 1e-12)) return euler_coeffs(sigma_s, sigma_t);

  const double w_p = 1.0 - sigma_s / sigma_p1;
  double a0 = 0.5 * w_p;
  double a1 = -0.5 * w_p;
  double a2 = 0.0;

  if (step >= 2) {
    const double sigma_p2 = double(sigmas[step - 2]);
    if (!std::isfinite(sigma_p2)) throw std::runtime_error("sampler: sigmas must be finite");
    if (sigma_p2 > 1.0) throw std::runtime_error("sampler: unipc requires sigmas in [0, 1]");
    if (sigma_p2 < 1.0 && sigma_p2 > sigma_p1) {
      const double h_pp = unipc_logsnr_step(sigma_p2, sigma_p1);
      if (h_pp > 1e-12) {
        const double r_p = -h_pp / h_p;
        double b1_p = 0.0;
        double b2_p = 0.0;
        unipc_bh2_b12(h_p, b1_p, b2_p);
        const double a_p = (b2_p - b1_p) / (r_p - 1.0);
        const double c_slope = w_p * (a_p - 0.5) / r_p;
        const double c_diff = w_p * (b1_p - a_p);
        a0 = c_diff;
        a1 = -(c_diff + c_slope);
        a2 = c_slope;
      }
    }
  }

  const double ratio = sigma_t / sigma_s;
  const double weight = 1.0 - ratio;
  const double r = -h_p / h;
  const double pred = 0.5 * weight / r;
  return pack_coeffs(ratio, ratio * a0 + weight - pred, ratio * a1 + pred, ratio * a2);
}

StepCoeffs er_sde_coeffs(std::span<const float> sigmas, int step, double sigma_t, float shift) {
  const double sigma_s = effective_sigma(sigmas, step, shift);
  require_open_unit_sigma(sigma_s, "er_sde");
  require_open_unit_sigma(sigma_t, "er_sde");
  const double alpha_s = 1.0 - sigma_s;
  const double alpha_t = 1.0 - sigma_t;
  const double lam_s = sigma_s / alpha_s;
  const double lam_t = sigma_t / alpha_t;
  const double g_s = er_g(lam_s);
  const double g_t = er_g(lam_t);
  const double r = g_t / g_s;
  const double c_x = (alpha_t / alpha_s) * r;
  double w0 = alpha_t * (1.0 - r);
  double w1 = 0.0;
  double w2 = 0.0;
  const double lam_s_r = lam_s * r;
  const double c_eps = alpha_t * std::sqrt(std::max(0.0, lam_t * lam_t - lam_s_r * lam_s_r));

  if (step >= 1) {
    const double sigma_p1 = effective_sigma(sigmas, step - 1, shift);
    require_open_unit_sigma(sigma_p1, "er_sde");
    const double sigma_p2 = step >= 2 ? effective_sigma(sigmas, step - 2, shift) : 0.5;
    if (step >= 2) require_open_unit_sigma(sigma_p2, "er_sde");
    const double delta = lam_t - lam_s;
    const double h_int = -delta / double(k_er_sde_quad_pts);
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (int k = 0; k < k_er_sde_quad_pts; ++k) {
      const double lam_k = lam_t + double(k) * h_int;
      const double inv_g = 1.0 / er_g(lam_k);
      sum1 += inv_g;
      sum2 += (lam_k - lam_s) * inv_g;
    }
    const double s1 = h_int * sum1;
    const double k2 = alpha_t * (delta + s1 * g_t);
    const double lam_p1 = sigma_p1 / (1.0 - sigma_p1);
    const double d1 = lam_s - lam_p1;
    if (std::fabs(d1) > 1e-12) {
      w0 += k2 / d1;
      w1 -= k2 / d1;
      if (step >= 2) {
        const double s2 = h_int * sum2;
        const double k3 = alpha_t * (0.5 * delta * delta + s2 * g_t);
        const double lam_p2 = sigma_p2 / (1.0 - sigma_p2);
        const double d2 = lam_p1 - lam_p2;
        const double d02 = 0.5 * (lam_s - lam_p2);
        if (std::fabs(d2) > 1e-12 && std::fabs(d02) > 1e-12) {
          w0 += k3 / (d02 * d1);
          w1 -= (k3 / d02) * (1.0 / d1 + 1.0 / d2);
          w2 += k3 / (d02 * d2);
        }
      }
    }
  }
  return pack_coeffs(c_x, w0, w1, w2, c_eps);
}

StepCoeffs dpmpp_sde_coeffs(std::span<const float> sigmas, int step, double sigma_t, float shift, bool third_order) {
  const double sigma_s = effective_sigma(sigmas, step, shift);
  require_open_unit_sigma(sigma_s, "dpmpp_sde");
  require_open_unit_sigma(sigma_t, "dpmpp_sde");
  const double lam_i = log_snr(sigma_s);
  const double lam_t = log_snr(sigma_t);
  const double h = lam_t - lam_i;
  const double h_eta = h * 2.0;
  const double e1 = -std::expm1(-h_eta);
  const double c_x = (sigma_t / sigma_s) * std::exp(-h);
  double w0 = (1.0 - sigma_t) * e1;
  double w1 = 0.0;
  double w2 = 0.0;
  const double c_eps = sigma_t * std::sqrt(std::max(0.0, -std::expm1(-2.0 * h)));

  if (step >= 1) {
    const double sigma_p1 = effective_sigma(sigmas, step - 1, shift);
    require_open_unit_sigma(sigma_p1, "dpmpp_sde");
    const double sigma_p2 = (third_order && step >= 2) ? effective_sigma(sigmas, step - 2, shift) : 0.5;
    if (third_order && step >= 2) require_open_unit_sigma(sigma_p2, "dpmpp_sde");
    if (h > 0.0) {
      const double lam_p1 = log_snr(sigma_p1);
      const double r0 = (lam_i - lam_p1) / h;
      if (r0 > 1e-12) {
        const double phi2 = third_order ? std::expm1(-h_eta) / h_eta + 1.0 : 0.0;
        if (!third_order || step == 1) {
          const double k = (third_order ? (1.0 - sigma_t) * phi2 : 0.5 * w0) / r0;
          w0 += k;
          w1 = -k;
        } else {
          const double r1 = (lam_p1 - log_snr(sigma_p2)) / h;
          if (r1 > 1e-12) {
            const double c1 = (1.0 - sigma_t) * phi2;
            const double c2 = -(1.0 - sigma_t) * (phi2 / h_eta - 0.5);
            const double ka = (c1 * (2.0 * r0 + r1) + c2) / (r0 * (r0 + r1));
            const double kb = (c1 * r0 + c2) / (r1 * (r0 + r1));
            w0 += ka;
            w1 = -(ka + kb);
            w2 = kb;
          }
        }
      }
    }
  }
  return pack_coeffs(c_x, w0, w1, w2, c_eps);
}

}

int noise_count(Sampler sampler, std::span<const float> sigmas) {
  if (sigmas.size() < 2)
    throw std::runtime_error("sampler: sigmas needs at least 2 entries, got " + std::to_string(sigmas.size()));
  if (!std::isfinite(sigmas.back()))
    throw std::runtime_error("sampler: terminal sigma must be finite");
  if (!needs_step_noise(sampler)) return 0;
  return sigmas.back() > 0.f ? int(sigmas.size()) - 1 : int(sigmas.size()) - 2;
}

bool has_substep(Sampler sampler, std::span<const float> sigmas, int step) {
  validate_step_bounds(sigmas, step);
  if (stage_count(sampler) < 2) return false;
  const double sigma_s = double(sigmas[step]);
  const double sigma_t = double(sigmas[step + 1]);
  if (!std::isfinite(sigma_s) || !std::isfinite(sigma_t))
    throw std::runtime_error("sampler: sigmas must be finite");
  return sigma_t > 0.0;
}

int nfe_count(Sampler sampler, std::span<const float> sigmas) {
  if (sigmas.size() < 2)
    throw std::runtime_error("sampler: sigmas needs at least 2 entries, got " + std::to_string(sigmas.size()));
  const int steps = int(sigmas.size()) - 1;
  int total = 0;
  for (int i = 0; i < steps; ++i) total += has_substep(sampler, sigmas, i) ? 2 : 1;
  return total;
}

float substep_sigma(Sampler sampler, std::span<const float> sigmas, int step) {
  validate_step_bounds(sigmas, step);
  if (sampler != Sampler::res_2s)
    throw std::runtime_error("sampler: substep_sigma is only defined for multi-stage samplers");
  const double sigma_s = double(sigmas[step]);
  const double sigma_t = double(sigmas[step + 1]);
  const double h = res_2s_step_h(sigma_s, sigma_t);
  return float(sigma_s * std::exp(-k_res_2s_c2 * h));
}

StepCoeffs substep_coeffs(Sampler sampler, std::span<const float> sigmas, int step) {
  validate_step_bounds(sigmas, step);
  if (sampler != Sampler::res_2s)
    throw std::runtime_error("sampler: substep_coeffs is only defined for multi-stage samplers");
  const double sigma_s = double(sigmas[step]);
  const double sigma_t = double(sigmas[step + 1]);
  const double h_sub = k_res_2s_c2 * res_2s_step_h(sigma_s, sigma_t);
  return pack_coeffs(std::exp(-h_sub), -std::expm1(-h_sub));
}

std::vector<EvalPoint> eval_schedule(Sampler sampler, std::span<const float> sigmas) {
  if (sigmas.size() < 2)
    throw std::runtime_error("sampler: sigmas needs at least 2 entries, got " + std::to_string(sigmas.size()));
  const int steps = int(sigmas.size()) - 1;
  std::vector<EvalPoint> out;
  out.reserve(std::size_t(steps) * std::size_t(stage_count(sampler)));
  for (int i = 0; i < steps; ++i) {
    const float s = sigmas[i], t = sigmas[i + 1];
    out.push_back({i, 0, s, t});
    if (has_substep(sampler, sigmas, i)) {
      const float s_mid = substep_sigma(sampler, sigmas, i);
      out.push_back({i, 1, s_mid, t});
    }
  }
  return out;
}

StepCoeffs step_coeffs(Sampler sampler, std::span<const float> sigmas, int step, float shift) {
  validate_step_bounds(sigmas, step);
  const double sigma_s = double(sigmas[step]);
  const double sigma_t = double(sigmas[step + 1]);
  if (!std::isfinite(sigma_s) || !std::isfinite(sigma_t))
    throw std::runtime_error("sampler: sigmas must be finite");
  if (sigma_t <= 0.0) return {0.f, 1.f, 0.f, 0.f, 0.f};
  if (sampler == Sampler::lcm) return pack_coeffs(0.0, 1.0 - sigma_t, 0.0, 0.0, sigma_t);
  if (!(sigma_s > 0.0)) throw std::runtime_error("sampler: step requires positive current sigma");
  switch (sampler) {
    case Sampler::euler:
    case Sampler::piflow: return euler_coeffs(sigma_s, sigma_t);
    case Sampler::res_multistep: return res_multistep_coeffs(sigmas, step, sigma_s, sigma_t);
    case Sampler::res_2s: return res_2s_coeffs(sigma_s, sigma_t);
    case Sampler::er_sde: return er_sde_coeffs(sigmas, step, sigma_t, shift);
    case Sampler::euler_ancestral: return euler_ancestral_coeffs(sigma_s, sigma_t);
    case Sampler::dpmpp_2m: return dpmpp_2m_coeffs(sigmas, step, sigma_s, sigma_t);
    case Sampler::dpmpp_2m_sde: return dpmpp_sde_coeffs(sigmas, step, sigma_t, shift, false);
    case Sampler::dpmpp_3m_sde: return dpmpp_sde_coeffs(sigmas, step, sigma_t, shift, true);
    case Sampler::unipc: return unipc_coeffs(sigmas, step, sigma_s, sigma_t);
    case Sampler::lcm: break;
  }
  throw std::runtime_error("sampler: unknown sampler");
}

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold, MaskPool pool) {
  TELA_CHECK(pool.patch >= 1, "steps::mask_input: pool.patch must be >= 1");
  TELA_CHECK(std::isfinite(aug) && std::isfinite(audio_factor) && std::isfinite(diff_threshold),
             "steps::mask_input: non-finite scalar parameter");
  TELA_CHECK(video_floats <= floats, "steps::mask_input: video_floats exceeds floats");
  const bool use_pool = (pool.patch > 1 && video_floats > 0);
  if (use_pool) {
    TELA_CHECK(pool.h > 0 && pool.w > 0 && (pool.h % pool.patch) == 0 && (pool.w % pool.patch) == 0,
               "steps::mask_input: pool.h and pool.w must be positive multiples of pool.patch");
    const std::size_t hw = std::size_t(pool.h) * std::size_t(pool.w);
    TELA_CHECK(video_floats % hw == 0, "steps::mask_input: video_floats must be a multiple of pool.h * pool.w");
  }
  if (floats == 0) return;
  TELA_CHECK(x != nullptr && x_in != nullptr, "steps::mask_input: x and x_in must be non-null");
  if (mask == nullptr) {
    copy_floats(x, x_in, floats, stream);
    return;
  }
  TELA_CHECK(clean != nullptr, "steps::mask_input: clean must be non-null when mask is provided");
  TELA_CHECK(video_floats == 0 || noise != nullptr,
             "steps::mask_input: noise must be non-null when video_floats > 0");
  if (use_pool) {
    TELA_CHECK(!overlaps(x_in, floats * sizeof(float), mask, video_floats * sizeof(float)),
               "steps::mask_input: x_in and mask must not overlap when spatial pooling is enabled");
    mask_input_kernel<true><<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
        x, noise, clean, mask, x_in, video_floats, floats, aug, audio_factor, diff_threshold, pool);
  } else {
    mask_input_kernel<false><<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
        x, noise, clean, mask, x_in, video_floats, floats, aug, audio_factor, diff_threshold, pool);
  }
  CUDA_CHECK(cudaGetLastError());
}

void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold, std::size_t video_floats) {
  if (mask == nullptr || floats == 0) return;
  mask_output_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      clean, mask, denoised, video_floats, floats, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void velocity_to_x0(const float* x_t, float* pred_io, const float* clean_opt, const float* mask_opt,
                    std::size_t elems, float sigma, cudaStream_t stream) {
  TELA_CHECK(std::isfinite(sigma) && sigma >= 0.f && sigma <= 1.f,
             "velocity_to_x0: sigma must be finite and in [0, 1]");
  TELA_CHECK(mask_opt == nullptr || clean_opt != nullptr, "velocity_to_x0: mask requires non-null clean buffer");
  if (elems == 0) return;
  TELA_CHECK(x_t != nullptr && pred_io != nullptr, "velocity_to_x0: x_t and pred_io must be non-null");
  if (mask_opt != nullptr) {
    launch_velocity_to_x0<true>(x_t, pred_io, clean_opt, mask_opt, elems, sigma, stream);
  } else {
    launch_velocity_to_x0<false>(x_t, pred_io, nullptr, nullptr, elems, sigma, stream);
  }
}

void linear(float* x, const float* d0, const float* d1, const float* d2, const float* eps, std::size_t floats,
            StepCoeffs c, cudaStream_t stream) {
  if (floats == 0) return;
  if (!std::isfinite(c.c_x) || !std::isfinite(c.w0) || !std::isfinite(c.w1) ||
      !std::isfinite(c.w2) || !std::isfinite(c.c_eps))
    throw std::runtime_error("sampler: non-finite step coefficients");
  if (x == nullptr) throw std::runtime_error("sampler: latent buffer is null");
  if (c.c_x == 0.f && c.w0 == 1.f && c.w1 == 0.f && c.w2 == 0.f && c.c_eps == 0.f) {
    if (d0 == nullptr) throw std::runtime_error("sampler: denoised buffer is null");
    return copy_floats(d0, x, floats, stream);
  }
  if (c.w0 != 0.f && d0 == nullptr) throw std::runtime_error("sampler: denoised buffer is null");
  if (c.w1 != 0.f && d1 == nullptr) throw std::runtime_error("sampler: previous denoised buffer is null");
  if (c.w2 != 0.f && d2 == nullptr) throw std::runtime_error("sampler: second previous denoised buffer is null");
  if (c.c_eps != 0.f && eps == nullptr) throw std::runtime_error("sampler: step noise buffer is null");
  step_linear_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(x, d0, d1, d2, eps, floats, c);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream) {
  if (floats == 0 || cfg_scale <= 1.f) return;
  cfg_combine_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(cond_in_out, uncond, cfg_scale, floats);
  CUDA_CHECK(cudaGetLastError());
}

}

}

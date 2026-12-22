#include "models/common/sampler_vk.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tela::vk_model {
namespace {

constexpr double k_res2s_c2 = 0.5;
constexpr int k_er_sde_pts = 200;

double eff_sigma(std::span<const float> sigmas, int idx, float shift) noexcept {
  if (idx == 0 && sigmas[0] == 1.0f) {
    const double s = (std::isfinite(shift) && shift > 0.0f) ? double(shift) : 1.0;
    constexpr double k_t0 = 1.0 - 1e-4;
    double s0 = (s * k_t0) / (1.0 + (s - 1.0) * k_t0);
    if (sigmas.size() >= 2 && std::isfinite(sigmas[1]) && sigmas[1] < 1.0f && s0 <= double(sigmas[1])) {
      s0 = 0.5 * (1.0 + double(sigmas[1]));
    }
    return s0;
  }
  return double(sigmas[static_cast<std::size_t>(idx)]);
}

void check_open_unit(double s, const char* who) {
  if (!std::isfinite(s) || !(s > 0.0 && s < 1.0)) {
    throw std::runtime_error(std::string("sampler: ") + who + " requires sigmas in (0, 1)");
  }
}

void check_step_range(std::span<const float> sigmas, int step) {
  if (sigmas.size() < 2) throw std::runtime_error("sampler: sigmas needs at least 2 entries");
  if (step < 0 || std::size_t(step + 1) >= sigmas.size()) {
    throw std::runtime_error("sampler: step " + std::to_string(step) + " out of range");
  }
}

StepCoeffs make_c(double cx, double w0, double w1 = 0.0, double w2 = 0.0, double ce = 0.0) noexcept {
  return {float(cx), float(w0), float(w1), float(w2), float(ce)};
}

StepCoeffs euler_c(double ss, double st) noexcept {
  const double cx = st / ss;
  return make_c(cx, 1.0 - cx);
}

void phi12(double h, double& p1, double& p2) noexcept {
  if (std::fabs(h) < 1e-4) {
    p1 = 1.0 - h * (0.5 - h * (1.0 / 6.0 - h * (1.0 / 24.0 - h / 120.0)));
    p2 = 0.5 - h * (1.0 / 6.0 - h * (1.0 / 24.0 - h * (1.0 / 120.0 - h / 720.0)));
    return;
  }
  p1 = -std::expm1(-h) / h;
  p2 = (1.0 - p1) / h;
}

double res2s_h(double ss, double st) {
  if (!std::isfinite(ss) || !std::isfinite(st) || !(st > 0.0 && st < ss)) {
    throw std::runtime_error("sampler: res_2s requires decreasing positive sigmas");
  }
  return std::log(ss / st);
}

StepCoeffs euler_ancestral_c(double ss, double st) {
  if (!(st < ss && st < 1.0)) {
    throw std::runtime_error("sampler: euler_ancestral requires decreasing sigmas below 1");
  }
  const double sd = st * (st / ss);
  const double rs = (1.0 - st) / (1.0 - sd);
  const double ratio = sd / ss;
  const double sc = rs * sd;
  return make_c(rs * ratio, rs * (1.0 - ratio), 0.0, 0.0, std::sqrt(std::max(0.0, st * st - sc * sc)));
}

StepCoeffs res_multi_c(std::span<const float> sigmas, int step, double ss, double st) {
  if (step == 0) return euler_c(ss, st);
  const double sp = double(sigmas[static_cast<std::size_t>(step - 1)]);
  if (!std::isfinite(sp)) throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sp > 0.0)) return euler_c(ss, st);
  const double h = std::log(ss / st);
  const double c2 = std::log(ss / sp) / h;
  if (!(h > 0.0) || !(std::fabs(c2) > 1e-12)) return euler_c(ss, st);
  double p1 = 0.0, p2 = 0.0;
  phi12(h, p1, p2);
  const double b2 = p2 / c2;
  return make_c(std::exp(-h), h * (p1 - b2), h * b2);
}

StepCoeffs dpmpp_2m_c(std::span<const float> sigmas, int step, double ss, double st) {
  if (step == 0) return euler_c(ss, st);
  const double sp = double(sigmas[static_cast<std::size_t>(step - 1)]);
  if (!std::isfinite(sp)) throw std::runtime_error("sampler: sigmas must be finite");
  if (!(sp > 0.0)) return euler_c(ss, st);
  const double h = std::log(ss / st);
  const double r = std::log(sp / ss) / h;
  if (!(h > 0.0) || !(r > 1e-12)) return euler_c(ss, st);
  const double cx = st / ss;
  const double g = 1.0 - cx;
  return make_c(cx, g * (1.0 + 1.0 / (2.0 * r)), -g / (2.0 * r));
}

double er_fn(double lam) noexcept { return lam * (std::exp(std::pow(lam, 0.3)) + 10.0); }

StepCoeffs er_sde_c(std::span<const float> sigmas, int step, double st, float shift) {
  const double ss = eff_sigma(sigmas, step, shift);
  check_open_unit(ss, "er_sde");
  check_open_unit(st, "er_sde");
  const double as = 1.0 - ss, at = 1.0 - st;
  const double ls = ss / as, lt = st / at;
  const double gs = er_fn(ls), gt = er_fn(lt);
  const double r = gt / gs;
  const double cx = (at / as) * r;
  double w0 = at * (1.0 - r), w1 = 0.0, w2 = 0.0;
  const double lsr = ls * r;
  const double ce = at * std::sqrt(std::max(0.0, lt * lt - lsr * lsr));
  if (step >= 1) {
    const double sp1 = eff_sigma(sigmas, step - 1, shift);
    check_open_unit(sp1, "er_sde");
    const double sp2 = step >= 2 ? eff_sigma(sigmas, step - 2, shift) : 0.5;
    if (step >= 2) check_open_unit(sp2, "er_sde");
    const double delta = lt - ls;
    const double hint = -delta / double(k_er_sde_pts);
    double s1_acc = 0.0, s2_acc = 0.0;
    for (int k = 0; k < k_er_sde_pts; ++k) {
      const double lk = lt + double(k) * hint;
      const double invg = 1.0 / er_fn(lk);
      s1_acc += invg;
      s2_acc += (lk - ls) * invg;
    }
    const double k2 = at * (delta + (hint * s1_acc) * gt);
    const double lp1 = sp1 / (1.0 - sp1);
    const double d1 = ls - lp1;
    if (std::fabs(d1) > 1e-12) {
      w0 += k2 / d1;
      w1 -= k2 / d1;
      if (step >= 2) {
        const double k3 = at * (0.5 * delta * delta + (hint * s2_acc) * gt);
        const double lp2 = sp2 / (1.0 - sp2);
        const double d2 = lp1 - lp2;
        const double d02 = 0.5 * (ls - lp2);
        if (std::fabs(d2) > 1e-12 && std::fabs(d02) > 1e-12) {
          w0 += k3 / (d02 * d1);
          w1 -= (k3 / d02) * (1.0 / d1 + 1.0 / d2);
          w2 += k3 / (d02 * d2);
        }
      }
    }
  }
  return make_c(cx, w0, w1, w2, ce);
}

StepCoeffs dpmpp_sde_c(std::span<const float> sigmas, int step, double st, float shift, bool order3) {
  const double ss = eff_sigma(sigmas, step, shift);
  check_open_unit(ss, "dpmpp_sde");
  check_open_unit(st, "dpmpp_sde");
  const auto lsnr = [](double s) noexcept { return std::log((1.0 - s) / s); };
  const double li = lsnr(ss), lt = lsnr(st);
  const double h = lt - li;
  const double he = h * 2.0;
  const double e1 = -std::expm1(-he);
  const double cx = (st / ss) * std::exp(-h);
  double w0 = (1.0 - st) * e1, w1 = 0.0, w2 = 0.0;
  const double ce = st * std::sqrt(std::max(0.0, -std::expm1(-2.0 * h)));
  if (step >= 1) {
    const double sp1 = eff_sigma(sigmas, step - 1, shift);
    check_open_unit(sp1, "dpmpp_sde");
    const double sp2 = (order3 && step >= 2) ? eff_sigma(sigmas, step - 2, shift) : 0.5;
    if (order3 && step >= 2) check_open_unit(sp2, "dpmpp_sde");
    if (h > 0.0) {
      const double lp1 = lsnr(sp1);
      const double r0 = (li - lp1) / h;
      if (r0 > 1e-12) {
        const double p2 = order3 ? std::expm1(-he) / he + 1.0 : 0.0;
        if (!order3 || step == 1) {
          const double k = (order3 ? (1.0 - st) * p2 : 0.5 * w0) / r0;
          w0 += k;
          w1 = -k;
        } else {
          const double r1 = (lp1 - lsnr(sp2)) / h;
          if (r1 > 1e-12) {
            const double c1 = (1.0 - st) * p2;
            const double c2 = -(1.0 - st) * (p2 / he - 0.5);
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
  return make_c(cx, w0, w1, w2, ce);
}

inline float eff_mask_val(float m, std::size_t i, std::size_t video_floats, float diff_thr) noexcept {
  if (diff_thr >= 0.0f && i < video_floats) return (m > 1e-6f && m > diff_thr) ? 1.0f : 0.0f;
  return m;
}

}

Sampler parse_sampler_name(std::string_view raw) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  for (const auto& [name, s] : k_sampler_names) {
    if (low == name) return s;
  }
  throw std::runtime_error("unknown --sampler '" + std::string(raw) +
                           "' (expected lcm, euler, piflow, res_multistep, res_2s, er_sde, euler_ancestral, "
                           "dpmpp_2m, dpmpp_2m_sde, or dpmpp_3m_sde)");
}

std::string_view sampler_name(Sampler sampler) noexcept {
  for (const auto& [name, s] : k_sampler_names) {
    if (s == sampler) return name;
  }
  return "euler";
}

float diff_threshold_for_step(std::span<const float> sigmas, int step, bool diff_diffusion, bool for_output) noexcept {
  if (!diff_diffusion || sigmas.size() < 2 || !(sigmas.front() > 0.0f)) return -1.0f;
  const int steps = int(sigmas.size()) - 1;
  if (step < 0 || step >= steps) return -1.0f;
  const float sigma_next = sigmas[static_cast<std::size_t>(step + 1)];
  if (for_output && (step + 1 >= steps || sigma_next <= 0.0f)) return -1.0f;
  return std::clamp(sigma_next / sigmas.front(), 0.0f, 1.0f);
}

bool has_substep(Sampler sampler, std::span<const float> sigmas, int step) {
  check_step_range(sigmas, step);
  if (sampler != Sampler::res_2s) return false;
  const double ss = double(sigmas[static_cast<std::size_t>(step)]);
  const double st = double(sigmas[static_cast<std::size_t>(step + 1)]);
  if (!std::isfinite(ss) || !std::isfinite(st)) throw std::runtime_error("sampler: sigmas must be finite");
  return st > 0.0;
}

int nfe_count(Sampler sampler, std::span<const float> sigmas) {
  if (sigmas.size() < 2) throw std::runtime_error("sampler: sigmas needs at least 2 entries");
  int total = 0;
  for (int i = 0; i + 1 < int(sigmas.size()); ++i) total += has_substep(sampler, sigmas, i) ? 2 : 1;
  return total;
}

float substep_sigma(Sampler sampler, std::span<const float> sigmas, int step) {
  check_step_range(sigmas, step);
  if (sampler != Sampler::res_2s) throw std::runtime_error("sampler: substep_sigma only defined for res_2s");
  const double ss = double(sigmas[static_cast<std::size_t>(step)]);
  const double st = double(sigmas[static_cast<std::size_t>(step + 1)]);
  return float(ss * std::exp(-k_res2s_c2 * res2s_h(ss, st)));
}

StepCoeffs substep_coeffs(Sampler sampler, std::span<const float> sigmas, int step) {
  check_step_range(sigmas, step);
  if (sampler != Sampler::res_2s) throw std::runtime_error("sampler: substep_coeffs only defined for res_2s");
  const double ss = double(sigmas[static_cast<std::size_t>(step)]);
  const double st = double(sigmas[static_cast<std::size_t>(step + 1)]);
  const double hsub = k_res2s_c2 * res2s_h(ss, st);
  return make_c(std::exp(-hsub), -std::expm1(-hsub));
}

std::vector<EvalPoint> build_eval_schedule(Sampler sampler, std::span<const float> sigmas) {
  if (sigmas.size() < 2) throw std::runtime_error("sampler: sigmas needs at least 2 entries");
  const int steps = int(sigmas.size()) - 1;
  std::vector<EvalPoint> out;
  out.reserve(static_cast<std::size_t>(steps * (sampler == Sampler::res_2s ? 2 : 1)));
  for (int i = 0; i < steps; ++i) {
    const float s = sigmas[static_cast<std::size_t>(i)];
    const float t = sigmas[static_cast<std::size_t>(i + 1)];
    out.push_back({i, 0, s, t});
    if (has_substep(sampler, sigmas, i)) {
      out.push_back({i, 1, substep_sigma(sampler, sigmas, i), t});
    }
  }
  return out;
}

StepCoeffs compute_step_coeffs(Sampler sampler, std::span<const float> sigmas, int step, float shift) {
  check_step_range(sigmas, step);
  const double ss = double(sigmas[static_cast<std::size_t>(step)]);
  const double st = double(sigmas[static_cast<std::size_t>(step + 1)]);
  if (!std::isfinite(ss) || !std::isfinite(st)) throw std::runtime_error("sampler: sigmas must be finite");
  if (st <= 0.0) return {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
  if (sampler == Sampler::lcm) return make_c(0.0, 1.0 - st, 0.0, 0.0, st);
  if (!(ss > 0.0)) throw std::runtime_error("sampler: step requires positive current sigma");
  switch (sampler) {
    case Sampler::euler:
    case Sampler::piflow: return euler_c(ss, st);
    case Sampler::res_multistep: return res_multi_c(sigmas, step, ss, st);
    case Sampler::res_2s: {
      const double h = res2s_h(ss, st);
      double p1 = 0.0, p2 = 0.0;
      phi12(h, p1, p2);
      const double b2 = p2 / k_res2s_c2;
      return make_c(std::exp(-h), h * b2, h * (p1 - b2));
    }
    case Sampler::er_sde: return er_sde_c(sigmas, step, st, shift);
    case Sampler::euler_ancestral: return euler_ancestral_c(ss, st);
    case Sampler::dpmpp_2m: return dpmpp_2m_c(sigmas, step, ss, st);
    case Sampler::dpmpp_2m_sde: return dpmpp_sde_c(sigmas, step, st, shift, false);
    case Sampler::dpmpp_3m_sde: return dpmpp_sde_c(sigmas, step, st, shift, true);
    case Sampler::lcm: break;
  }
  throw std::runtime_error("sampler: unknown sampler");
}

std::vector<float> build_shifted_schedule(int steps, float shift, float max_raw_t, float final_step_size_scale,
                                          float min_raw_t) {
  if (steps < 1) throw std::runtime_error("shifted_schedule: steps must be >= 1");
  if (!std::isfinite(shift) || !(shift > 0.0f)) throw std::runtime_error("shifted_schedule: shift must be > 0");
  if (!std::isfinite(final_step_size_scale) || !(final_step_size_scale > 0.0f)) {
    throw std::runtime_error("shifted_schedule: final_step_size_scale must be > 0");
  }
  if (!std::isfinite(min_raw_t) || !std::isfinite(max_raw_t) || min_raw_t < 0.0f || max_raw_t > 1.0f ||
      min_raw_t >= max_raw_t) {
    throw std::runtime_error("shifted_schedule: require 0 <= min_raw_t < max_raw_t <= 1");
  }
  const double lo = double(min_raw_t), hi = double(max_raw_t), sc = double(final_step_size_scale), sh = double(shift);
  const double end_t = (hi - lo) * sc / (double(steps - 1) + sc) + lo;
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<std::size_t>(steps) + 1u);
  for (int i = 0; i < steps; ++i) {
    const double rt = (steps == 1) ? hi : hi + (end_t - hi) * (double(i) / double(steps - 1));
    sigmas.push_back(float((sh * rt) / (1.0 + (sh - 1.0) * rt)));
  }
  sigmas.push_back(0.0f);
  for (std::size_t i = 1; i < sigmas.size(); ++i) {
    if (!(sigmas[i] < sigmas[i - 1])) {
      throw std::runtime_error("shifted_schedule: non-decreasing sigma schedule");
    }
  }
  return sigmas;
}

void apply_mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                      std::size_t video_floats, std::size_t total_floats, float aug, float audio_factor,
                      float diff_threshold) {
  if (total_floats == 0) return;
  if (!mask) {
    if (x != x_in) std::memcpy(x_in, x, total_floats * sizeof(float));
    return;
  }
  for (std::size_t i = 0; i < total_floats; ++i) {
    const float m = eff_mask_val(mask[i], i, video_floats, diff_threshold);
    const float inj = (i < video_floats) ? (aug * clean[i] + (1.0f - aug) * noise[i]) : (clean[i] * audio_factor);
    x_in[i] = x[i] * m + inj * (1.0f - m);
  }
}

void apply_mask_output(const float* clean, const float* mask, float* denoised, std::size_t total_floats,
                       float diff_threshold, std::size_t video_floats) {
  if (!mask || total_floats == 0) return;
  for (std::size_t i = 0; i < total_floats; ++i) {
    const float m = eff_mask_val(mask[i], i, video_floats, diff_threshold);
    denoised[i] = denoised[i] * m + clean[i] * (1.0f - m);
  }
}

void apply_step_linear(float* x, const float* d0, const float* d1, const float* d2, const float* eps,
                       std::size_t floats, StepCoeffs c) {
  if (floats == 0) return;
  if (!std::isfinite(c.c_x) || !std::isfinite(c.w0) || !std::isfinite(c.w1) || !std::isfinite(c.w2) ||
      !std::isfinite(c.c_eps)) {
    throw std::runtime_error("sampler: non-finite step coefficients");
  }
  if (!x) throw std::runtime_error("sampler: null latent buffer");
  if (c.c_x == 0.0f && c.w0 == 1.0f && c.w1 == 0.0f && c.w2 == 0.0f && c.c_eps == 0.0f) {
    if (!d0) throw std::runtime_error("sampler: null d0");
    if (x != d0) std::memcpy(x, d0, floats * sizeof(float));
    return;
  }
  if (c.w0 != 0.0f && !d0) throw std::runtime_error("sampler: null d0");
  if (c.w1 != 0.0f && !d1) throw std::runtime_error("sampler: null d1");
  if (c.w2 != 0.0f && !d2) throw std::runtime_error("sampler: null d2");
  if (c.c_eps != 0.0f && !eps) throw std::runtime_error("sampler: null eps");
  for (std::size_t i = 0; i < floats; ++i) {
    float acc = (c.c_x != 0.0f) ? (c.c_x * x[i]) : 0.0f;
    if (c.w0 != 0.0f) acc += c.w0 * d0[i];
    if (c.w1 != 0.0f) acc += c.w1 * d1[i];
    if (c.w2 != 0.0f) acc += c.w2 * d2[i];
    if (c.c_eps != 0.0f) acc += c.c_eps * eps[i];
    x[i] = acc;
  }
}

}

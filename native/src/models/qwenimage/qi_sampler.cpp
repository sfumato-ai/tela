#include "models/qwenimage/qi_sampler.h"

#include <cmath>
#include <stdexcept>

namespace tela::models::qwenimage {
namespace {

// np.linspace(start, stop, n) semantics as executed by numpy for an fp64 pair: uniform step over
// (n-1) intervals, endpoint pinned exactly. Result then goes through astype(np.float32) inside the
// scheduler (:346-347), so the native mirror rounds each value once at the same boundary.
std::vector<float> linspace_f32(double start, double stop, int n) {
  if (n <= 0) throw std::runtime_error("qi_schedule: bad step count");
  std::vector<float> out(static_cast<std::size_t>(n));
  if (n == 1) {
    out[0] = static_cast<float>(start);
    return out;
  }
  const double step = (stop - start) / double(n - 1);
  for (int i = 0; i < n; ++i) {
    const double v = (i == n - 1) ? stop : start + double(i) * step;  // numpy pins the last element
    out[static_cast<std::size_t>(i)] = static_cast<float>(v);
  }
  return out;
}

}  // namespace

double qi_calculate_shift(int image_seq_len, const QiSchedulerConstants& c) {
  if (image_seq_len <= 0 || c.max_image_seq_len <= c.base_image_seq_len)
    throw std::runtime_error("qi_calculate_shift: invalid geometry");
  const double m = (c.max_shift - c.base_shift) / double(c.max_image_seq_len - c.base_image_seq_len);
  const double b = c.base_shift - m * double(c.base_image_seq_len);
  return double(image_seq_len) * m + b;
}

QiFlowSchedule QiFlowSchedule::build(int image_seq_len, int num_inference_steps,
                                     const QiSchedulerConstants& c) {
  if (num_inference_steps <= 0) throw std::runtime_error("qi_schedule: bad inference steps");
  QiFlowSchedule s;
  s.image_seq_len_ = image_seq_len;
  s.mu_ = qi_calculate_shift(image_seq_len, c);

  // Step 1 -- base grid (pipeline :732-735) + fp32 cast (scheduler :346-347).
  std::vector<float> sig = linspace_f32(1.0, 1.0 / double(num_inference_steps), num_inference_steps);

  // Step 2 -- exponential dynamic shift (scheduler :352-353 -> :655-656). NEP50 weak-scalar
  // semantics: math.exp(mu) is a python double that folds into the fp32 array op per element.
  const double em_d = std::exp(s.mu_);
  const float em = static_cast<float>(em_d);
  for (float& t : sig) {
    const float inv_minus_1 = (1.0f / t) - 1.0f;  // (1/t - 1)**1.0 -- pow(x, 1.0) is identity here
    t = em / (em + inv_minus_1);
  }

  // Step 3 -- terminal stretch (scheduler :359-361 -> :262-281): force the last sigma onto exactly
  // shift_terminal via the omz scale factor. (1 - shift_terminal) folds as fp32 like every other
  // python-scalar/array op in this path.
  const float terminal_denom = static_cast<float>(1.0 - c.shift_terminal);
  {
    std::vector<float> omz(sig.size());
    for (std::size_t i = 0; i < sig.size(); ++i) omz[i] = 1.0f - sig[i];
    const float sf = omz.back() / terminal_denom;
    for (std::size_t i = 0; i < sig.size(); ++i) sig[i] = 1.0f - (omz[i] / sf);
  }

  // Step 4/5 -- timesteps first (fp32 multiply, :376), THEN append the terminal zero to sigmas only
  // (:378-383): len(sigmas) == n+1 with sigmas[n] == 0.0, len(timesteps) == n.
  s.timesteps_.resize(static_cast<std::size_t>(num_inference_steps));
  for (int i = 0; i < num_inference_steps; ++i)
    s.timesteps_[static_cast<std::size_t>(i)] = sig[static_cast<std::size_t>(i)] * static_cast<float>(c.num_train_timesteps);
  s.sigmas_ = std::move(sig);
  s.sigmas_.push_back(0.0f);
  return s;
}

}  // namespace tela::models::qwenimage
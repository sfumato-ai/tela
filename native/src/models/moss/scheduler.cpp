#include "models/moss/scheduler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tela::models::moss {
namespace {

// grid(count, shift) (:275-278), elementwise dtype chain mirroring torch:
//   lower = shift / (total + shift - 1)        -- evaluated in double (python scalars :276)
//   values = torch.linspace(1, lower, count)   -- fp32 tensor storage; computed here in the
//       double domain and rounded per point (step = (lower-1)/(count-1); endpoint pinned).
//   s = shift * v / (1 + (shift-1) * v)        -- torch fp32 tensor ops with python-float
//       (double) scalars folded to fp32 per op; each materialization gets an explicit cast.
std::vector<float> sigma_grid(int count, double shift, int total) {
  const double lower = shift / (static_cast<double>(total) + shift - 1.0);
  // torch.linspace(start, end, steps) CPU semantics: steps==1 returns tensor([end]) -- NOT
  // tensor([start]). Verified against ATen linspace_kernel source during transcription.
  const bool degenerate_single = count == 1;
  const double step = degenerate_single ? 0.0 : (lower - 1.0) / static_cast<double>(count - 1);
  const float sh = static_cast<float>(shift);
  std::vector<float> out(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    double v = degenerate_single ? lower : 1.0 + step * static_cast<double>(i);
    if (i == count - 1 && !degenerate_single) v = lower;  // torch pins the last element exactly
    const float vf = static_cast<float>(v);
    // shift * values / (1 + (shift - 1) * values): scalar shifts fold to fp32 first
    // (torch wraps python floats as fp32 scalars for fp32 tensors), one rounding per op.
    const float num = sh * vf;
    const float den = 1.0f + (sh - 1.0f) * vf;
    out[static_cast<std::size_t>(i)] = num / den;
  }
  return out;
}

}  // namespace

void FlowMatchSchedule::set_timesteps(int num_inference_steps, const FlowMatchScheduleConfig& cfg) {
  // Reference guard (:272-273): ValueError('Steps and shifts must be positive.')
  if (num_inference_steps < 1 || cfg.shift <= 0.0f || cfg.training_shift <= 0.0f)
    throw std::invalid_argument("moss scheduler: steps and shifts must be positive");
  if (cfg.num_train_timesteps < 2) throw std::invalid_argument("moss scheduler: bad num_train_timesteps");
  const int total = cfg.num_train_timesteps;

  const std::vector<float> sigmas_pre = sigma_grid(num_inference_steps, double(cfg.shift), total);      // :279
  std::vector<float> training = sigma_grid(total, double(cfg.training_shift), total);                   // :280
  std::reverse(training.begin(), training.end());  // .flip(0) -> ascending training grid
  const int m = static_cast<int>(training.size());

  // Snap pass (:281-284). searchsorted side semantics: reference relies on nearest-of-two
  // via the inclusive distance compare (:283 '<=' picks lower), so bisect-left vs right
  // only matters inside runs of equal training entries; bisect-left below mirrors the
  // transcribed python golden generator used to seed the probe's expected arrays.
  std::vector<float> snapped;
  snapped.reserve(sigmas_pre.size());
  float prev_have = 0.0f;
  bool have_prev = false;
  for (float s : sigmas_pre) {
    int lo_i = 0;
    int hi_i = m;  // bisect-left: first index with training[i] >= s
    while (lo_i < hi_i) {
      const int mid = (lo_i + hi_i) / 2;
      if (training[static_cast<std::size_t>(mid)] < s)
        lo_i = mid + 1;
      else
        hi_i = mid;
    }
    int upper = std::min(lo_i, total - 1);        // clamp(max=total-1) (:281)
    const int lower = std::max(upper - 1, 0);     // clamp(min=0) (:282)
    const float d_low = std::fabs(s - training[static_cast<std::size_t>(lower)]);
    const float d_up = std::fabs(training[static_cast<std::size_t>(upper)] - s);
    const int pick = d_low <= d_up ? lower : upper;  // :283 torch.where(..., lower, upper)
    const float v = training[static_cast<std::size_t>(pick)];
    if (!have_prev || v != prev_have) {            // unique_consecutive (:284): keep run-first
      snapped.push_back(v);
      prev_have = v;
      have_prev = true;
    }
  }

  // Parent set_timesteps(list) path (official vendored source): np.float32 conversion is a
  // lossless identity here -- every entry above already sits on the fp32 grid by construction
  // (snapped from an fp32 array); use_dynamic_shifting=false makes its internal re-shift a
  // no-op because MOSS sets self._shift=1.0 right before calling super (:286 anti-double-shift).
  timesteps_.clear();
  timesteps_.reserve(snapped.size() + 1);
  for (float s : snapped) timesteps_.push_back(s * 1000.0f);  // timesteps = sigmas*1000 in fp32
  sigmas_ = snapped;
  sigmas_.push_back(0.0f);  // official parent tail append: terminal sigma 0 for the euler step

  n_steps_ = timesteps_.size();  // pipeline iterates scheduler.timesteps (:408-409)
}

}
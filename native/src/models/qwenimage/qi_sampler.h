#pragma once

// QwenImage-2.1 flow-match sigma schedule -- pure host mirror of the shipped
// diffusers stack, transcribed line-referenced from its source:
//   diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py
//     :732-745  sigmas = np.linspace(1.0, 1/num_inference_steps, num_inference_steps)  (fp64 -> fp32 cast
//               inside the scheduler); mu = calculate_shift(latent_seq_len, base_image_seq_len, max_image_seq_len,
//               base_shift, max_shift) with the values below taken from the RELEASED scheduler config
//               (scheduler_config.json), which overrides every class default.
//   diffusers/schedulers/scheduling_flow_match_euler_discrete.py
//     :68-70    m = (max_shift - base_shift) / (max_seq - base_seq); b = base_shift - m*base_seq; mu = T*m + b
//     :340-348  sigmas astype(fp32); use_dynamic_shifting -> time_shift(mu, 1.0, sigmas)
//     :655-656  _time_shift_exponential: exp(mu) / (exp(mu) + (1/t - 1)**sigma), sigma == 1.0
//     :262-281  stretch_shift_to_terminal: omz = 1-sigmas; sf = omz[-1]/(1-shift_terminal); sigmas' = 1-omz/sf
//     :376      timesteps = sigmas * num_train_timesteps           (computed BEFORE the terminal append)
//     :378-383  sigmas gets one trailing 0.0 appended -> len(sigmas) == n+1, len(timesteps) == n
// Released config facts (scheduler_config.json): base_image_seq_len=256, max_image_seq_len=8192,
// base_shift=0.5, max_shift=0.9, shift_terminal=0.02, time_shift_type="exponential",
// use_dynamic_shifting=true, num_train_timesteps=1000. The pipeline's `sample_sigmas` override key is
// absent from the released configuration.json, so the linspace path is the live one.
//
// Numerics contract: mu chain stays in double (python floats are fp64); per-element shift/stretch math
// mirrors the numpy/torch fp32 carrier with NEP50 weak-scalar rounding (the python float constants fold to
// fp32 at each op). Cross-checked against golden sigma/timestep arrays produced by running this
// exact released config through torch 2.8.0 + diffusers.

#include <cstddef>
#include <vector>

namespace tela::models::qwenimage {

struct QiSchedulerConstants {
  int num_train_timesteps = 1000;
  int base_image_seq_len = 256;
  int max_image_seq_len = 8192;
  double base_shift = 0.5;
  double max_shift = 0.9;
  double shift_terminal = 0.02;
};

// mu = image_seq_len * m + b, m/b per pipeline_qwenimage21.py:68-70. Exposed for probe reporting.
double qi_calculate_shift(int image_seq_len, const QiSchedulerConstants& c);

class QiFlowSchedule {
 public:
  // image_seq_len = number of target latent tokens (lat_h * lat_w for a single target image).
  static QiFlowSchedule build(int image_seq_len, int num_inference_steps,
                              const QiSchedulerConstants& c = {});

  int steps() const noexcept { return static_cast<int>(sigmas_.size()) - 1; }
  const std::vector<float>& sigmas() const noexcept { return sigmas_; }    // [n+1], sigmas_[n] == 0
  const std::vector<float>& timesteps() const noexcept { return timesteps_; }  // [n] = sigmas_[0..n) * 1000
  float sigma(int i) const { return sigmas_[static_cast<std::size_t>(i)]; }
  float sigma_next(int i) const { return sigmas_[static_cast<std::size_t>(i) + 1]; }
  double mu() const noexcept { return mu_; }
  int image_seq_len() const noexcept { return image_seq_len_; }

 private:
  QiFlowSchedule() = default;
  std::vector<float> sigmas_;
  std::vector<float> timesteps_;
  double mu_ = 0.0;
  int image_seq_len_ = 0;
};

}  // namespace tela::models::qwenimage
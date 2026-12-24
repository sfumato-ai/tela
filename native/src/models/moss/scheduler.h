#pragma once

#include "models/moss/config.h"

#include <cstddef>
#include <vector>

// FlowMatchEulerDiscreteScheduler semantics for MOSS-Image, transcribed 1:1 onto
// pure CPU. Math truth sources:
//   - the reference MOSS pipeline source :264-287 (MOSSImageScheduler.set_timesteps)
//   - the official diffusers parent class FlowMatchEulerDiscreteScheduler (set_timesteps list
//     path + step) -- line anchors below cite both files.
// No numpy/torch dependency: every fp32 rounding point is an explicit cast mirroring the
// reference dtype flow (torch.linspace storage = fp32; np.float32(list) conversion;
// sigmas * 1000 evaluated in fp32).
namespace tela::models::moss {

struct FlowMatchScheduleConfig {
  int num_train_timesteps = k_num_train_timesteps;  // total (scheduler config :267)
  float shift = k_flow_shift;                       // inference grid shift (:267)
  float training_shift = k_training_shift;          // snap-target grid shift (:267)
};

class FlowMatchSchedule {
 public:
  // Mirror of MOSSImageScheduler.set_timesteps (:271-287): builds the shifted sigma grid,
  // snaps every sigma onto the nearest training-grid entry, de-duplicates consecutive
  // repeats, then appends the terminal zero exactly like the official parent's list path
  // (sigmas gain one trailing element; timesteps mirror the pre-append sigmas * 1000).
  // Throws std::invalid_argument for the reference's ValueError case (:272-273: steps or
  // either shift not positive).
  void set_timesteps(int num_inference_steps, const FlowMatchScheduleConfig& cfg);

  std::size_t step_count() const noexcept { return n_steps_; }      // == len(timesteps) (:408)
  double sigma(std::size_t i) const noexcept { return sigmas_[i]; }  // sigmas_ has step_count()+1 entries
  double timestep(std::size_t i) const noexcept { return timesteps_[i]; }

  // Euler update coefficient for sequential invocation, mirroring the official step()'s
  // dt = sigma_next - sigma over consecutively-indexed grids (stochastic off, order fixed):
  // official source ~:500 `sigma_next` selected via index_for_timestep, but sequential
  // calls walk the grid in order, so the consecutive pair IS the reference semantics.
  // i must be < step_count(); returns 0.0 at the terminal boundary by construction.
  double euler_delta(std::size_t i) const noexcept {
    return static_cast<double>(sigmas_[i + 1]) - static_cast<double>(sigmas_[i]);
  }

  const std::vector<float>& sigmas() const noexcept { return sigmas_; }
  const std::vector<float>& timesteps() const noexcept { return timesteps_; }

 private:
  std::vector<float> sigmas_;    // [n+1], last entry 0.0f (parent tail append)
  std::vector<float> timesteps_; // [n] = fp32(sigmas[i] * 1000) over the pre-append grid
  std::size_t n_steps_ = 0;
};

}
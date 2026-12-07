#include "check.h"
#include "core/parse.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler_internal.h"
#include "nn/ctx.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace h3::model;

namespace {

std::vector<float> make_shifted_sigmas(int steps, float shift) {
  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const float t = 1.f - float(i) / float(steps);
    out.push_back((shift * t) / (1.f + (shift - 1.f) * t));
  }
  out.push_back(0.f);
  return out;
}

double eff_sigma(const std::vector<float>& sigmas, int idx, float shift) {
  if (idx == 0 && sigmas[0] == 1.f) {
    const double s = shift > 0.f ? double(shift) : 1.0;
    const double t0 = 1.0 - 1e-4;
    double val = (s * t0) / (1.0 + (s - 1.0) * t0);
    if (sigmas.size() >= 2 && sigmas[1] < 1.f && val <= double(sigmas[1])) val = 0.5 * (1.0 + double(sigmas[1]));
    return val;
  }
  return double(sigmas[idx]);
}

bool uses_snr_offset(Sampler s) {
  return s == Sampler::er_sde || s == Sampler::dpmpp_2m_sde || s == Sampler::dpmpp_3m_sde;
}

void check_close(const char* label, float got, float want, float tol) {
  check::require(std::isfinite(got), std::string(label) + " is not finite");
  check::require(std::fabs(got - want) <= tol,
                 std::string(label) + ": got " + std::to_string(got) + ", want " + std::to_string(want));
}

void check_names_and_traits() {
  struct TraitCase {
    const char* name;
    Sampler sampler;
    int hist;
    bool noise;
  };
  const TraitCase cases[] = {
      {"lcm", Sampler::lcm, 0, true},
      {"euler", Sampler::euler, 0, false},
      {"piflow", Sampler::piflow, 0, false},
      {"res_multistep", Sampler::res_multistep, 1, false},
      {"er_sde", Sampler::er_sde, 2, true},
      {"euler_ancestral", Sampler::euler_ancestral, 0, true},
      {"dpmpp_2m", Sampler::dpmpp_2m, 1, false},
      {"dpmpp_2m_sde", Sampler::dpmpp_2m_sde, 1, true},
      {"dpmpp_3m_sde", Sampler::dpmpp_3m_sde, 2, true},
  };
  const std::vector<float> six_zero{1.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.1f, 0.0f};
  const std::vector<float> one_zero{1.0f, 0.0f};
  const std::vector<float> one_nonzero{1.0f, 0.5f};
  const std::vector<float> two_nonzero{1.0f, 0.6f, 0.3f};
  for (const TraitCase& tc : cases) {
    check::require(h3::parse::named("sampler", tc.name, sampler_names) == tc.sampler,
                   std::string("parse failed for ") + tc.name);
    check::require(h3::parse::name_of(sampler_names, tc.sampler) == tc.name,
                   std::string("name_of failed for ") + tc.name);
    check::require(history_count(tc.sampler) == tc.hist, std::string("history_count mismatch for ") + tc.name);
    check::require(needs_step_noise(tc.sampler) == tc.noise, std::string("needs_step_noise mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, six_zero) == (tc.noise ? 5 : 0),
                   std::string("noise_count(six_zero) mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, one_zero) == 0,
                   std::string("noise_count(one_zero) mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, one_nonzero) == (tc.noise ? 1 : 0),
                   std::string("noise_count(one_nonzero) mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, two_nonzero) == (tc.noise ? 2 : 0),
                   std::string("noise_count(two_nonzero) mismatch for ") + tc.name);
  }
  const std::string refused = check::error_of([] { h3::parse::named("sampler", "heun", sampler_names); });
  check::require(refused.find("heun") != std::string::npos && refused.find("er_sde") != std::string::npos,
                 "unknown sampler error must list known samplers: " + refused);
  check::require(!check::error_of([] { h3::parse::named("sampler", "", sampler_names); }).empty(), "empty sampler must throw");
  const std::vector<float> too_short{1.0f}, nan_end{1.0f, std::numeric_limits<float>::quiet_NaN()};
  check::require(!check::error_of([&] { (void)noise_count(Sampler::lcm, too_short); }).empty(),
                 "noise_count with < 2 sigmas must throw");
  check::require(!check::error_of([&] { (void)noise_count(Sampler::lcm, nan_end); }).empty(),
                 "noise_count with NaN terminal sigma must throw");
}

void check_comfy_golden() {
  const std::vector<float> sigs = make_shifted_sigmas(5, 3.f);
  struct Golden {
    Sampler sampler;
    int step;
    StepCoeffs want;
  };
  const Golden rows[] = {
      {Sampler::er_sde, 0, {4.529652079e-09f, 7.692301273e-02f, 0.f, 0.f, 9.230769873e-01f}},
      {Sampler::er_sde, 1, {7.200840408e-01f, 1.264481248e-01f, -2.097138323e-05f, 0.f, 4.770793280e-01f}},
      {Sampler::er_sde, 2, {7.387347995e-01f, 2.410316056e-01f, -4.201371485e-02f, 6.524000181e-10f, 2.812857749e-01f}},
      {Sampler::er_sde, 3, {5.986795694e-01f, 5.059764012e-01f, -1.379981224e-01f, 3.890414014e-03f, 1.561311750e-01f}},
      {Sampler::euler_ancestral, 0, {4.430769699e-01f, 7.692301273e-02f, 0.f, 0.f, 8.097863441e-01f}},
      {Sampler::euler_ancestral, 1, {5.198221057e-01f, 1.418319048e-01f, 0.f, 0.f, 6.627058634e-01f}},
      {Sampler::euler_ancestral, 2, {4.844845291e-01f, 2.452452146e-01f, 0.f, 0.f, 5.360171089e-01f}},
      {Sampler::euler_ancestral, 3, {3.259557634e-01f, 4.627766227e-01f, 0.f, 0.f, 3.693948239e-01f}},
      {Sampler::dpmpp_2m, 0, {9.230769873e-01f, 7.692301273e-02f, 0.f, 0.f, 0.f}},
      {Sampler::dpmpp_2m, 1, {8.863635689e-01f, 1.992641853e-01f, -8.562775417e-02f, 0.f, 0.f}},
      {Sampler::dpmpp_2m, 2, {8.148148445e-01f, 3.423827311e-01f, -1.571975756e-01f, 0.f, 0.f}},
      {Sampler::dpmpp_2m, 3, {6.428571748e-01f, 7.424009133e-01f, -3.852580881e-01f, 0.f, 0.f}},
      {Sampler::dpmpp_2m_sde, 0, {3.692803657e-04f, 7.692300042e-02f, 0.f, 0.f, 9.230769134e-01f}},
      {Sampler::dpmpp_2m_sde, 1, {3.323860257e-01f, 1.660440101e-01f, -9.793957362e-03f, 0.f, 7.584749570e-01f}},
      {Sampler::dpmpp_2m_sde, 2, {3.621399765e-01f, 3.780671430e-01f, -1.105774635e-01f, 0.f, 5.972042770e-01f}},
      {Sampler::dpmpp_2m_sde, 3, {2.410714525e-01f, 7.880496187e-01f, -2.969782274e-01f, 0.f, 3.972963759e-01f}},
      {Sampler::dpmpp_3m_sde, 0, {3.692803657e-04f, 7.692300042e-02f, 0.f, 0.f, 9.230769134e-01f}},
      {Sampler::dpmpp_3m_sde, 1, {3.323860257e-01f, 1.690578805e-01f, -1.280782777e-02f, 0.f, 7.584749570e-01f}},
      {Sampler::dpmpp_3m_sde, 2, {3.621399765e-01f, 4.270187758e-01f, -1.620733090e-01f, 2.544212655e-03f, 5.972042770e-01f}},
      {Sampler::dpmpp_3m_sde, 3, {2.410714525e-01f, 1.136003804e+00f, -8.570557747e-01f, 2.121233621e-01f, 3.972963759e-01f}},
  };
  for (const Golden& g : rows) {
    const StepCoeffs got = step_coeffs(g.sampler, sigs, g.step, 3.f);
    check_close("c_x", got.c_x, g.want.c_x, 1e-6f);
    check_close("w0", got.w0, g.want.w0, 1e-6f);
    check_close("w1", got.w1, g.want.w1, 1e-6f);
    check_close("w2", got.w2, g.want.w2, 1e-6f);
    check_close("c_eps", got.c_eps, g.want.c_eps, 1e-6f);
  }
}

void check_schedules_and_invariants() {
  struct Schedule {
    const char* name;
    std::vector<float> sigmas;
    float shift;
  };
  const Schedule schedules[] = {
      {"shift12_25", make_shifted_sigmas(25, 12.f), 12.f},
      {"shift3_25", make_shifted_sigmas(25, 3.f), 3.f},
      {"shift1_25", make_shifted_sigmas(25, 1.f), 1.f},
      {"pdd_6", {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f}, 12.f},
      {"one_step", {1.0f, 0.0f}, 12.f},
      {"tight_custom", {1.0f, 0.999995f, 0.5f, 0.0f}, 1.f},
  };
  for (const Schedule& sc : schedules) {
    const int steps = int(sc.sigmas.size()) - 1;
    for (const auto& [name, smp] : sampler_names) {
      for (int i = 0; i < steps; ++i) {
        const StepCoeffs c = step_coeffs(smp, sc.sigmas, i, sc.shift);
        check::require(std::isfinite(c.c_x) && std::isfinite(c.w0) && std::isfinite(c.w1) &&
                           std::isfinite(c.w2) && std::isfinite(c.c_eps),
                       std::string("non-finite coeffs for ") + std::string(name) + " on " + sc.name);
        if (history_count(smp) < 1 || i < 1) check::require(c.w1 == 0.f, "w1 must be zero when unused");
        if (history_count(smp) < 2 || i < 2) check::require(c.w2 == 0.f, "w2 must be zero when unused");
        if (!needs_step_noise(smp)) check::require(c.c_eps == 0.f, "c_eps must be zero for deterministic sampler");

        const double st = double(sc.sigmas[i + 1]);
        if (st <= 0.0) {
          check::require(c.c_x == 0.f && c.w0 == 1.f && c.w1 == 0.f && c.w2 == 0.f && c.c_eps == 0.f,
                         "terminal step must output pure denoised x0");
        } else if (smp == Sampler::lcm) {
          check_close("lcm w0", c.w0, float(1.0 - st), 1e-6f);
          check_close("lcm c_eps", c.c_eps, float(st), 1e-6f);
          check::require(c.c_x == 0.f, "lcm c_x must be 0");
        } else {
          const double si = uses_snr_offset(smp) ? eff_sigma(sc.sigmas, i, sc.shift) : double(sc.sigmas[i]);
          const double sig_sum = double(c.c_x) * (1.0 - si) + double(c.w0) + double(c.w1) + double(c.w2);
          check::require(std::fabs(sig_sum - (1.0 - st)) < 1e-5,
                         std::string("signal preservation failed for ") + std::string(name) + " on " + sc.name);
          const double noise_std = std::hypot(double(c.c_x) * si, double(c.c_eps));
          check::require(std::fabs(noise_std - st) < 1e-5,
                         std::string("noise std preservation failed for ") + std::string(name) + " on " + sc.name);
        }
      }
      check::require(sc.sigmas.front() == 1.0f, "step_coeffs must not mutate sigmas[0]");
    }
  }
  const std::vector<float> one{1.0f}, pair{1.0f, 0.0f}, over1{1.5f, 0.5f, 0.0f}, inc{0.5f, 0.6f, 0.0f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, one, 0, 12.f); }).empty(), "single-element sigmas must throw");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, pair, 1, 12.f); }).empty(), "out-of-range step must throw");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, over1, 0, 12.f); }).empty(), "sigma > 1 must throw");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::euler_ancestral, inc, 0, 12.f); }).empty(), "increasing euler_ancestral sigmas must throw");

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  const std::vector<float> bad_s_nan{nan_f, 0.5f}, bad_t_nan{0.8f, nan_f};
  const std::vector<float> bad_s_inf{inf_f, 0.5f}, bad_t_inf{0.8f, inf_f}, bad_t_ninf{0.8f, -inf_f};
  for (const auto& [name, smp] : sampler_names) {
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_s_nan, 0, 3.f); }).empty(),
                   std::string("NaN sigma_s must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_t_nan, 0, 3.f); }).empty(),
                   std::string("NaN sigma_t must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_s_inf, 0, 3.f); }).empty(),
                   std::string("+inf sigma_s must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_t_inf, 0, 3.f); }).empty(),
                   std::string("+inf sigma_t must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_t_ninf, 0, 3.f); }).empty(),
                   std::string("-inf sigma_t must throw for ") + std::string(name));
  }
  const std::vector<float> non_mono_hist{0.9f, 1.0f, 0.7f, 0.5f, 0.25f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::dpmpp_3m_sde, non_mono_hist, 3, 3.f); }).empty(),
                 "dpmpp_3m_sde must reject sigmas[step - 2] == 1.f");
  const std::vector<float> er_hist_over1{1.5f, 0.7f, 0.5f, 0.0f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, er_hist_over1, 1, 3.f); }).empty(),
                 "er_sde must reject sigmas[step - 1] > 1.f");
  const std::vector<float> er_hist2_over1{1.5f, 0.8f, 0.6f, 0.4f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, er_hist2_over1, 2, 3.f); }).empty(),
                 "er_sde must reject sigmas[step - 2] > 1.f");
}

void check_bf16_zero_scratch_ctx() {
  Model model;
  model.profile.precision.weights = h3::linear::Format::bf16;
  model.profile.precision.linear = h3::linear::Path::base;
  const detail::DitScratchBytes sc = detail::measure_dit_scratch(model, 64, 16, 0, h3::plan::Settings{}, 0);
  check::require(sc.out_scratch == 0, "BF16 DiT without branch LoRA must measure 0 out_scratch bytes");
  alignas(256) std::byte floor_buf[256]{};
  h3::nn::Ctx ok = h3::nn::Ctx::over(floor_buf, sc.out_scratch, nullptr);
  check::require(!ok.is_measuring(), "non-null 256 B floor buffer with 0 limit must not be measuring");
  check::require(!check::error_of([&] { (void)h3::nn::Ctx::over(nullptr, sc.out_scratch, nullptr); }).empty(),
                 "null scratch buffer must still throw in nn::Ctx::over");
}

}

int main() {
  return check::run("model_sampler_names", [] {
    check_names_and_traits();
    check_comfy_golden();
    check_schedules_and_invariants();
    check_bf16_zero_scratch_ctx();
  });
}

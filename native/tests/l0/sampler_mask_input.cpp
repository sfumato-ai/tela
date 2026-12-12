#include "core/check.h"
#include "models/common/sampler.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "test_gpu_utils.h"

#include <cmath>
#include <vector>

using namespace tela;
using namespace tela::model;
using namespace test_gpu;

namespace {

constexpr double k_bar = 1e-6;

std::vector<float> make_series(std::size_t n, double scale, int period) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = float(scale * double(int(i % std::size_t(period)) - period / 2));
  return out;
}

double max_abs_diff(const std::vector<float>& got, const std::vector<double>& want, std::size_t begin = 0) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::abs(double(got[begin + i]) - want[i]));
  return worst;
}

// Post-embed oracle: clean / audio_scale, noise unscaled.
void test_audio_noise_carry_roundtrip() {
  constexpr std::size_t k_video = 64, k_audio = 64, k_total = k_video + k_audio;
  const std::vector<float> x = make_series(k_total, 0.25, 13);
  const std::vector<float> noise = make_series(k_total, 0.5, 11);
  const std::vector<float> clean = make_series(k_total, 0.3, 7);
  std::vector<float> mask(k_total);
  for (std::size_t i = 0; i < k_total; ++i) mask[i] = (i % 3 == 0) ? 0.f : 1.f;

  DeviceBuf<float> d_x(x), d_noise(noise), d_clean(clean), d_mask(mask), d_out(k_total);

  constexpr float k_sigma_v = 0.6f, k_shift_video = 3.f, k_shift_audio = 1.f, k_audio_scale = 3.f;
  const float carry = shift_sigma(k_sigma_v, k_shift_video, k_shift_audio) / k_sigma_v;
  check::require(carry < 0.9f, "the carry roundtrip test needs a compressed audio stream (carry < 1)");
  const float audio_factor = (1.f / carry) / k_audio_scale;
  const float audio_noise_factor = audio_factor * k_audio_scale;
  const float visual_aug = 0.95f, audio_aug = 0.6f;

  model::steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_out.ptr, k_video, k_total, visual_aug,
                           audio_factor, nullptr, -1.f, audio_aug, audio_noise_factor);
  const std::vector<float> got = d_out.download();

  std::vector<double> want_audio(k_audio), want_video(k_video);
  for (std::size_t i = 0; i < k_video; ++i) {
    const double injected = double(visual_aug) * double(clean[i]) + (1.0 - double(visual_aug)) * double(noise[i]);
    want_video[i] = double(mask[i]) * double(x[i]) + (1.0 - double(mask[i])) * injected;
  }
  for (std::size_t i = 0; i < k_audio; ++i) {
    const std::size_t at = k_video + i;
    // Post-embed value (after embed::pack_audio multiplies by carry): clean / audio_scale keeps the upstream
    // scaling, and the augmentation noise must land unscaled next to it.
    const double injected =
        double(audio_aug) * (double(clean[at]) / double(k_audio_scale)) + (1.0 - double(audio_aug)) * double(noise[at]);
    want_audio[i] = double(mask[at]) * (double(x[at]) * double(carry)) + (1.0 - double(mask[at])) * injected;
  }

  std::vector<float> got_audio(k_audio), got_video(k_video);
  for (std::size_t i = 0; i < k_video; ++i) got_video[i] = got[i];
  for (std::size_t i = 0; i < k_audio; ++i) got_audio[i] = got[k_video + i] * carry;
  check::require(max_abs_diff(got_video, want_video) < k_bar, "mask_input video rows drifted from the blend oracle");
  check::require(max_abs_diff(got_audio, want_audio) < k_bar,
                 "mask_input audio rows lost the carry roundtrip (augmentation noise must be pre-divided by carry)");
}

// Defaults must stay bit-exact: audio_aug == 1 only rescales the clean audio latent and never touches the noise.
void test_audio_aug_default_is_bit_exact() {
  constexpr std::size_t k_video = 32, k_audio = 32, k_total = k_video + k_audio;
  const std::vector<float> x = make_series(k_total, 0.2, 9);
  const std::vector<float> noise = make_series(k_total, 0.4, 5);
  const std::vector<float> clean = make_series(k_total, 0.6, 17);
  const std::vector<float> mask(k_total, 0.f);

  DeviceBuf<float> d_x(x), d_noise(noise), d_clean(clean), d_mask(mask), d_out(k_total);
  constexpr float k_audio_factor = 0.37f;
  model::steps::mask_input(d_x.ptr, d_noise.ptr, d_clean.ptr, d_mask.ptr, d_out.ptr, k_video, k_total, 0.999f,
                           k_audio_factor, nullptr, -1.f, 1.f, 1.f / 0.37f);
  const std::vector<float> got = d_out.download();
  for (std::size_t i = 0; i < k_audio; ++i) {
    const std::size_t at = k_video + i;
    check::require(got[at] == clean[at] * k_audio_factor,
                   "audio_aug == 1 must inject exactly clean * audio_factor, with no noise blend");
  }
}

// Request-level: the same guarantee has to survive the audio_scale plumbing inside mask_input_at().
void test_request_level_carry_roundtrip() {
  constexpr std::size_t k_video = 32, k_audio = 32, k_total = k_video + k_audio;
  Request request;
  request.sampler = Sampler::lcm;
  request.sigmas = {0.6f, 0.3f, 0.f};
  request.audio_scale = 3.f;
  request.shift_video = 3.f;
  request.shift_audio = 1.f;
  request.audio_aug = 0.6f;
  check::require(request.visual_aug == 0.999f && request.audio_aug != 0.f,
                 "Request must default to the pinned 0.999 / 1.0 augmentation levels");

  const std::vector<float> x = make_series(k_total, 0.2, 9);
  const std::vector<float> noise = make_series(k_total, 0.4, 5);
  const std::vector<float> clean = make_series(k_total, 0.6, 17);
  const std::vector<float> mask(k_total, 0.f);
  DeviceBuf<float> d_x(x), d_noise(noise), d_clean(clean), d_mask(mask), d_out(k_total);
  const Latents latents{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, k_video, k_total};

  mask_input(request, latents, 0, d_x.ptr, d_out.ptr, nullptr);
  const std::vector<float> got = d_out.download();

  const float carry = shift_sigma(request.sigmas.front(), request.shift_video, request.shift_audio) /
                      request.sigmas.front();
  for (std::size_t i = 0; i < k_audio; ++i) {
    const std::size_t at = k_video + i;
    const double want = double(request.audio_aug) * (double(clean[at]) / 3.0) +
                        (1.0 - double(request.audio_aug)) * double(noise[at]);
    check::require(std::abs(double(got[at]) * double(carry) - want) < k_bar,
                   "Request::mask_input must apply audio_aug in the post-carry audio space");
  }

  request.audio_aug = 1.f;
  mask_input(request, latents, 0, d_x.ptr, d_out.ptr, nullptr);
  const std::vector<float> exact = d_out.download();
  for (std::size_t i = 0; i < k_audio; ++i) {
    const std::size_t at = k_video + i;
    check::require(exact[at] == clean[at] * ((1.f / carry) / request.audio_scale),
                   "audio_aug == 1 must stay bit-exact through the Request-level path");
  }
}

}  // namespace

int main() {
  return test_gpu::run("sampler_mask_input", [] {
    test_gpu::VramScope vram;
    test_audio_noise_carry_roundtrip();
    test_audio_aug_default_is_bit_exact();
    test_request_level_carry_roundtrip();
  });
}

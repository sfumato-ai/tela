#include "check.h"
#include "models/h3/audio_vae.h"

#include <cmath>
#include <cstdio>

namespace {

using namespace h3;

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    norm += double(b[i]) * b[i];
  }
  return std::sqrt(diff / norm);
}

}  // namespace

int main() {
  return check::run("audio_vae_resample", [] {
    const Safetensors golden(check::data("vae5/audio_oracle.safetensors"));
    const auto pcm = check::read<float>(golden, "pcm");
    const auto rate = check::read<std::int32_t>(golden, "rate")[0];
    const auto expected = check::read<float>(golden, "resampled");
    const int count = int(pcm.size() / 2);

    const audio_vae::Wave wave = audio_vae::resample(pcm.data(), count, 2, rate);
    check::require(wave.samples.size() == expected.size(), "resample: " + std::to_string(wave.samples.size()) + " samples, torchaudio " + std::to_string(expected.size()));
    const double error = rel_l2(wave.samples, expected);
    std::printf("resample rel L2 %.3g (%d -> %d samples at %d Hz)\n", error, count, wave.count, rate);
    check::require(error <= 1e-6, "resample differs from torchaudio by " + std::to_string(error));

    std::vector<float> mono(count);
    for (int i = 0; i < count; ++i) mono[i] = pcm[std::size_t(i) * 2];
    const audio_vae::Wave doubled = audio_vae::resample(mono.data(), count, 1, rate);
    for (int i = 0; i < doubled.count; ++i) check::require(doubled.samples[i] == doubled.samples[std::size_t(doubled.count) + i], "mono: channels differ");

    const audio_vae::Crop crop = audio_vae::reference_crop(wave.count);
    check::require(crop.first_sample == 267 && crop.steps == 121, "reference_crop of crush is not 267 / 121");
  });
}

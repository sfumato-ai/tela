#include "models/vae/audio/audio_vae.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace h3::audio_vae {

Crop reference_crop(int count) { return {(count % step_samples) / 2, count / step_samples}; }

Wave resample(const float* pcm, int count, int channel_count, int rate) {
  if (channel_count < 1 || channel_count > 2) throw std::invalid_argument("resample: the sound needs one or two channels");
  if (rate <= 0 || count <= 0) throw std::invalid_argument("resample: the sound needs a sample rate and samples");

  const int gcd = std::gcd(rate, sample_rate);
  const int orig = rate / gcd, neu = sample_rate / gcd;
  constexpr float lowpass_width = 6.f, rolloff = 0.99f;
  const float base = float(std::min(orig, neu) * double(rolloff));
  const int width = int(std::ceil(double(lowpass_width) * orig / (double(std::min(orig, neu)) * rolloff)));
  const int taps = 2 * width + orig;
  constexpr float pi = std::numbers::pi_v<float>;

  std::vector<float> rows(std::size_t(neu) * taps);
  for (int i = 0; i < neu; ++i) {
    for (int j = 0; j < taps; ++j) {
      float t = float(-i) / float(neu) + float(j - width) / float(orig);
      t = std::clamp(t * base, -lowpass_width, lowpass_width);
      const float window = std::pow(std::cos(t * pi / lowpass_width / 2.f), 2.f);
      t *= pi;
      const float sinc = t == 0.f ? 1.f : std::sin(t) / t;
      rows[std::size_t(i) * taps + j] = sinc * (window * (base / float(orig)));
    }
  }

  Wave out;
  out.count = int(div_up(std::int64_t(neu) * count, orig));
  out.samples.resize(std::size_t(streams) * out.count);
  for (int s = 0; s < streams; ++s) {
    const int source = std::min(s, channel_count - 1);
    for (int o = 0; o < out.count; ++o) {
      const int group = o / neu;
      const float* row = &rows[std::size_t(o % neu) * taps];
      double sum = 0;
      for (int j = 0; j < taps; ++j) {
        const std::int64_t at = std::int64_t(group) * orig + j - width;
        if (at >= 0 && at < count) sum += double(row[j]) * pcm[at * channel_count + source];
      }
      out.samples[std::size_t(s) * out.count + o] = float(sum);
    }
  }
  return out;
}

}

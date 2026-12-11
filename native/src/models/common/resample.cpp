#include "models/common/resample.h"

#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace tela::media {

ResampledAudio resample_polyphase(const float* pcm, int count, int in_channels, int in_rate, int out_channels,
                                  int out_rate) {
  if (!pcm || count <= 0 || in_channels < 1 || out_channels < 1 || in_rate <= 0 || out_rate <= 0)
    throw std::invalid_argument("resample_polyphase: invalid audio parameters");

  const int gcd = std::gcd(in_rate, out_rate);
  const int orig = in_rate / gcd, neu = out_rate / gcd;
  constexpr float k_lowpass_width = 6.f, k_rolloff = 0.99f;
  const float base = float(std::min(orig, neu) * double(k_rolloff));
  const int width = int(std::ceil(double(k_lowpass_width) * orig / (double(std::min(orig, neu)) * k_rolloff)));
  const int taps = 2 * width + orig;
  constexpr float k_pi = std::numbers::pi_v<float>;

  std::vector<float> rows(std::size_t(neu) * taps);
  for (int i = 0; i < neu; ++i) {
    for (int j = 0; j < taps; ++j) {
      float t = float(-i) / float(neu) + float(j - width) / float(orig);
      t = std::clamp(t * base, -k_lowpass_width, k_lowpass_width);
      const float window = std::pow(std::cos(t * k_pi / k_lowpass_width / 2.f), 2.f);
      t *= k_pi;
      const float sinc = t == 0.f ? 1.f : std::sin(t) / t;
      rows[std::size_t(i) * taps + j] = sinc * (window * (base / float(orig)));
    }
  }

  ResampledAudio out;
  out.count = int(div_up(std::int64_t(neu) * count, orig));
  out.channels = out_channels;
  out.rate = out_rate;
  out.samples.resize(std::size_t(out_channels) * out.count);
  for (int s = 0; s < out_channels; ++s) {
    const int source = std::min(s, in_channels - 1);
    for (int o = 0; o < out.count; ++o) {
      const int group = o / neu;
      const float* row = &rows[std::size_t(o % neu) * taps];
      double sum = 0;
      for (int j = 0; j < taps; ++j) {
        const std::int64_t at = std::int64_t(group) * orig + j - width;
        if (at >= 0 && at < count) sum += double(row[j]) * pcm[at * in_channels + source];
      }
      out.samples[std::size_t(s) * out.count + o] = float(sum);
    }
  }
  return out;
}

}

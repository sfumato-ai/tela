#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

using namespace h3;
using namespace h3::model;

namespace {

constexpr double bar = 1e-6;


float scalar_of(const Safetensors& file, const std::string& name) { return check::read<float>(file, name).at(0); }

std::vector<float> joined(const std::vector<float>& video, const std::vector<float>& audio) {
  std::vector<float> out(video);
  out.insert(out.end(), audio.begin(), audio.end());
  return out;
}

struct Device {
  std::size_t floats;
  float* data = nullptr;
  explicit Device(std::size_t n) : floats(n) { CUDA_CHECK(cudaMalloc(&data, n * sizeof(float))); }
  Device(const Device&) = delete;
  ~Device() { cudaFree(data); }
  void put(const std::vector<float>& host, std::size_t at = 0) {
    CUDA_CHECK(cudaMemcpy(data + at, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::vector<float> get() const {
    std::vector<float> host(floats);
    CUDA_CHECK(cudaMemcpy(host.data(), data, floats * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
  }
};

struct Distance {
  double rel_l2, max_abs;
};

Distance distance(const std::vector<float>& got, const std::vector<float>& want) {
  check::require(got.size() == want.size(), "size mismatch");
  double diff = 0, norm = 0, worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = double(got[i]) - double(want[i]);
    diff += d * d, norm += double(want[i]) * double(want[i]), worst = std::max(worst, std::abs(d));
  }
  return {std::sqrt(diff / norm), worst};
}

void expect(const char* what, int step, const Distance& d) {
  std::printf("step %d  %-11s rel L2 %.3e  max abs %.3e\n", step, what, d.rel_l2, d.max_abs);
  check::require(d.rel_l2 <= bar, std::string(what) + " at step " + std::to_string(step) + ": rel L2 " + std::to_string(d.rel_l2) +
                                      " exceeds the bar " + std::to_string(bar));
}

}  // namespace

int main() {
  return check::run("model_sampler", [] {
    const Safetensors captured(check::data("p01/crush-05mp/request.safetensors"));
    const Safetensors steps(check::data("p01/crush-05mp/steps.safetensors"));

    Request request;
    request.sigmas = check::read<float>(captured, "sigmas");
    request.visual_aug = scalar_of(captured, "visual_aug");
    request.audio_scale = scalar_of(captured, "audio_scale");
    request.shift_video = scalar_of(captured, "shift_video");
    request.shift_audio = scalar_of(captured, "shift_audio");
    const std::vector<float> noise_video = check::read<float>(captured, "noise_video"), noise_audio = check::read<float>(captured, "noise_audio");
    const std::vector<float> clean_video = check::read<float>(captured, "clean_video"), clean_audio = check::read<float>(captured, "clean_audio");
    const std::vector<float> step_video = check::read<float>(captured, "step_noise_video"), step_audio = check::read<float>(captured, "step_noise_audio");
    const int count = int(request.sigmas.size()) - 1, noises = noise_count(Sampler::lcm, count);
    const std::size_t video_floats = noise_video.size(), floats = video_floats + noise_audio.size();
    check::require(step_video.size() == noises * video_floats, "step_noise_video does not hold noise_count steps");
    request.step_noise_video.resize(noises);

    std::vector<float> mask_video = check::read<float>(captured, "mask_video");
    if (mask_video.empty()) mask_video.assign(video_floats, 1.f);
    const std::vector<float> mask_audio = check::read<float>(captured, "mask_audio");
    check::require(mask_audio.size() == noise_audio.size(), "the capture has no audio mask");

    Device noise(floats), clean(floats), mask(floats), step_noise(std::size_t(noises) * floats);
    noise.put(noise_video), noise.put(noise_audio, video_floats);
    clean.put(clean_video), clean.put(clean_audio, video_floats);
    mask.put(mask_video), mask.put(mask_audio, video_floats);
    for (int i = 0; i < noises; ++i) {
      step_noise.put(std::vector<float>(step_video.begin() + i * video_floats, step_video.begin() + (i + 1) * video_floats), i * floats);
      step_noise.put(std::vector<float>(step_audio.begin() + i * (floats - video_floats), step_audio.begin() + (i + 1) * (floats - video_floats)),
                     i * floats + video_floats);
    }
    Latents latents{noise.data, clean.data, mask.data, step_noise.data, video_floats, floats};

    Device x(floats), x_in(floats), denoised(floats), next(floats);
    cudaStream_t stream = nullptr;
    for (int step = 0; step < count; ++step) {
      auto at = [&](const char* name) {
        return joined(check::read<float>(steps, "step" + std::to_string(step) + "." + name + "_video"),
                      check::read<float>(steps, "step" + std::to_string(step) + "." + name + "_audio"));
      };
      x.put(at("x"));
      mask_input(request, latents, step, x.data, x_in.data, stream);
      expect("mask_input", step, distance(x_in.get(), at("x_in")));

      denoised.put(at("model"));
      mask_output(latents, denoised.data, stream);
      expect("mask_output", step, distance(denoised.get(), at("denoised")));

      denoised.put(at("denoised"));
      step_lcm(request, latents, step, denoised.data, next.data, stream);
      expect("step_lcm", step, distance(next.get(), at("next")));
    }

    {
      std::vector<float> mixed(floats, 0.25f);
      std::copy(mask_audio.begin(), mask_audio.end(), mixed.begin() + video_floats);
      Device quarter(floats);
      quarter.put(mixed);
      Latents partial{noise.data, clean.data, quarter.data, step_noise.data, video_floats, floats};
      const std::vector<float> x0 = check::read<float>(steps, "step0.x_video"), model0 = check::read<float>(steps, "step0.model_video");
      x.put(joined(x0, check::read<float>(steps, "step0.x_audio")));
      mask_input(request, partial, 0, x.data, x_in.data, stream);
      denoised.put(joined(model0, check::read<float>(steps, "step0.model_audio")));
      mask_output(partial, denoised.data, stream);
      std::vector<float> want_in(video_floats), want_out(video_floats);
      for (std::size_t i = 0; i < video_floats; ++i) {
        const double injected = 0.999 * double(clean_video[i]) + (1.0 - 0.999) * double(noise_video[i]);
        want_in[i] = float(0.25 * double(x0[i]) + 0.75 * injected);
        want_out[i] = float(0.25 * double(model0[i]) + 0.75 * double(clean_video[i]));
      }
      std::vector<float> got_in = x_in.get(), got_out = denoised.get();
      got_in.resize(video_floats), got_out.resize(video_floats);
      expect("oracle in", 0, distance(got_in, want_in));
      expect("oracle out", 0, distance(got_out, want_out));
    }

    Latents unmasked{noise.data, clean.data, nullptr, step_noise.data, video_floats, floats};
    const std::vector<float> before = joined(check::read<float>(steps, "step0.x_video"), check::read<float>(steps, "step0.x_audio"));
    x.put(before);
    mask_input(request, unmasked, 0, x.data, x_in.data, stream);
    check::require(x_in.get() == before, "mask_input without a mask must copy x");
    const std::vector<float> model_out = joined(check::read<float>(steps, "step0.model_video"), check::read<float>(steps, "step0.model_audio"));
    denoised.put(model_out);
    mask_output(unmasked, denoised.data, stream);
    check::require(denoised.get() == model_out, "mask_output without a mask must leave denoised as it is");
  });
}

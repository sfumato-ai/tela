#include "test_gpu_utils.h"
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

using test_gpu::DeviceBuf;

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
  return test_gpu::run("model_sampler", [] {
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

    DeviceBuf<float> noise(floats), clean(floats), mask(floats), step_noise(std::size_t(noises) * floats);
    noise.upload(noise_video);
    test_gpu::upload_vec(noise.ptr + video_floats, noise_audio);
    clean.upload(clean_video);
    test_gpu::upload_vec(clean.ptr + video_floats, clean_audio);
    mask.upload(mask_video);
    test_gpu::upload_vec(mask.ptr + video_floats, mask_audio);
    for (int i = 0; i < noises; ++i) {
      test_gpu::upload_vec(step_noise.ptr + i * floats, step_video.data() + i * video_floats, video_floats);
      test_gpu::upload_vec(step_noise.ptr + i * floats + video_floats, step_audio.data() + i * (floats - video_floats),
                           floats - video_floats);
    }
    Latents latents{noise.ptr, clean.ptr, mask.ptr, step_noise.ptr, video_floats, floats};

    DeviceBuf<float> x(floats), x_in(floats), denoised(floats), next(floats);
    cudaStream_t stream = nullptr;
    for (int step = 0; step < count; ++step) {
      auto at = [&](const char* name) {
        return joined(check::read<float>(steps, "step" + std::to_string(step) + "." + name + "_video"),
                      check::read<float>(steps, "step" + std::to_string(step) + "." + name + "_audio"));
      };
      x.upload(at("x"));
      mask_input(request, latents, step, x.ptr, x_in.ptr, stream);
      expect("mask_input", step, distance(x_in.download(), at("x_in")));

      denoised.upload(at("model"));
      mask_output(latents, denoised.ptr, stream);
      expect("mask_output", step, distance(denoised.download(), at("denoised")));

      denoised.upload(at("denoised"));
      step_lcm(request, latents, step, denoised.ptr, next.ptr, stream);
      expect("step_lcm", step, distance(next.download(), at("next")));
    }

    {
      std::vector<float> mixed(floats, 0.25f);
      std::copy(mask_audio.begin(), mask_audio.end(), mixed.begin() + video_floats);
      DeviceBuf<float> quarter(mixed);
      Latents partial{noise.ptr, clean.ptr, quarter.ptr, step_noise.ptr, video_floats, floats};
      const std::vector<float> x0 = check::read<float>(steps, "step0.x_video"), model0 = check::read<float>(steps, "step0.model_video");
      x.upload(joined(x0, check::read<float>(steps, "step0.x_audio")));
      mask_input(request, partial, 0, x.ptr, x_in.ptr, stream);
      denoised.upload(joined(model0, check::read<float>(steps, "step0.model_audio")));
      mask_output(partial, denoised.ptr, stream);
      std::vector<float> want_in(video_floats), want_out(video_floats);
      for (std::size_t i = 0; i < video_floats; ++i) {
        const double injected = 0.999 * double(clean_video[i]) + (1.0 - 0.999) * double(noise_video[i]);
        want_in[i] = float(0.25 * double(x0[i]) + 0.75 * injected);
        want_out[i] = float(0.25 * double(model0[i]) + 0.75 * double(clean_video[i]));
      }
      std::vector<float> got_in = x_in.download(), got_out = denoised.download();
      got_in.resize(video_floats), got_out.resize(video_floats);
      expect("oracle in", 0, distance(got_in, want_in));
      expect("oracle out", 0, distance(got_out, want_out));
    }

    Latents unmasked{noise.ptr, clean.ptr, nullptr, step_noise.ptr, video_floats, floats};
    const std::vector<float> before = joined(check::read<float>(steps, "step0.x_video"), check::read<float>(steps, "step0.x_audio"));
    x.upload(before);
    mask_input(request, unmasked, 0, x.ptr, x_in.ptr, stream);
    check::require(x_in.download() == before, "mask_input without a mask must copy x");
    const std::vector<float> model_out = joined(check::read<float>(steps, "step0.model_video"), check::read<float>(steps, "step0.model_audio"));
    denoised.upload(model_out);
    mask_output(unmasked, denoised.ptr, stream);
    check::require(denoised.download() == model_out, "mask_output without a mask must leave denoised as it is");
  });
}

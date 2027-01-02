#include "common/gpu_support.h"

#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {

using namespace tela;
using namespace tela::model;
using test_gpu::DeviceBuf;

constexpr int k_t = 2, k_h = 4, k_w = 4;
constexpr std::size_t k_hw = std::size_t(k_h) * std::size_t(k_w);
constexpr std::size_t k_video = std::size_t(latent_channels) * std::size_t(k_t) * k_hw;
constexpr std::size_t k_audio = 16;
constexpr std::size_t k_floats = k_video + k_audio;

std::size_t at(int c, int t, int y, int x) {
  return (std::size_t(c) * k_t + std::size_t(t)) * k_hw + std::size_t(y) * k_w + std::size_t(x);
}

Request make_request(bool diff) {
  Request req;
  req.video_t = k_t;
  req.video_h = k_h;
  req.video_w = k_w;
  req.visual_aug = 0.25f;
  req.audio_scale = 1.f;
  req.shift_video = 12.f;
  req.shift_audio = 3.f;
  req.sampler = Sampler::euler;
  req.sigmas = diff ? std::vector<float>{1.f, 0.25f, 0.f} : std::vector<float>{0.8f, 0.f};
  req.diff_diffusion = diff;
  return req;
}

std::vector<float> expected_input(const Request& req, const std::vector<float>& x, const std::vector<float>& noise,
                                  const std::vector<float>& clean, const std::vector<float>& mask,
                                  float diff_threshold) {
  std::vector<float> out(k_floats);
  const std::size_t t_hw = std::size_t(k_t) * k_hw;
  for (std::size_t i = 0; i < k_floats; ++i) {
    float m = mask[i];
    float injected = clean[i];
    if (i < k_video) {
      const std::size_t spatial = i % t_hw;
      const int frame = int(spatial / k_hw);
      const int cell = int(spatial % k_hw);
      const int y = cell / k_w, x_cell = cell % k_w;
      const int py = y / patch, px = x_cell / patch;
      m = 0.f;
      for (int c = 0; c < latent_channels; ++c) {
        for (int dy = 0; dy < patch; ++dy) {
          for (int dx = 0; dx < patch; ++dx) {
            m = std::max(m, mask[at(c, frame, py * patch + dy, px * patch + dx)]);
          }
        }
      }
      m = std::clamp(m, 0.f, 1.f);
      if (diff_threshold >= 0.f) m = (m > 1e-6f && m > diff_threshold) ? 1.f : 0.f;
      injected = req.visual_aug * clean[i] + (1.f - req.visual_aug) * noise[i];
    }
    out[i] = x[i] * m + injected * (1.f - m);
  }
  return out;
}

void require_close(const std::vector<float>& got, const std::vector<float>& want, const char* what) {
  check::require(got.size() == want.size(), what);
  check::require(test_gpu::max_abs(got, want) < 1e-5, what);
}

void h3_inpaint_token_mask_regression() {
  const Request req = make_request(false);
  test_gpu::Rng rng(0x642BEEFULL);
  const std::vector<float> x = test_gpu::rand_f32(rng, k_floats, 1.1, 0.2);
  const std::vector<float> noise = test_gpu::rand_f32(rng, k_floats, 0.9, -0.1);
  const std::vector<float> clean = test_gpu::rand_f32(rng, k_floats, 1.0, 0.3);
  const std::vector<float> model_out = test_gpu::rand_f32(rng, k_floats, 1.2, -0.4);
  std::vector<float> mask(k_floats, 0.f);
  mask[at(0, 0, 0, 0)] = 0.2f;
  mask[at(7, 0, 1, 1)] = 0.5f;
  mask[at(3, 0, 0, 2)] = 0.2f;
  mask[at(4, 0, 2, 2)] = 1.f;
  for (std::size_t i = 0; i < k_audio; ++i) mask[k_video + i] = float(i % 4) * 0.25f;

  test_gpu::VramScope vram;
  {
    const DeviceBuf<float> d_x(x), d_noise(noise), d_clean(clean), d_mask(mask);
    DeviceBuf<float> d_x_in(k_floats), d_den(k_floats);
    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, k_video, k_floats};
    cudaStream_t stream = nullptr;

    mask_input(req, lat, 0, d_x.ptr, d_x_in.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> got_in = d_x_in.download();
    require_close(got_in, expected_input(req, x, noise, clean, mask, -1.f),
                  "H3 video mask_input must apply the 2x2 patch token maximum to every cell of the patch");
    const std::size_t zero_cell = at(0, 0, 0, 1);
    const float injected = req.visual_aug * clean[zero_cell] + (1.f - req.visual_aug) * noise[zero_cell];
    const float blended = 0.5f * x[zero_cell] + 0.5f * injected;
    check::require(std::abs(got_in[zero_cell] - blended) < 1e-5f,
                   "zero-mask cell sharing a patch with a 0.5-mask cell must use the patch maximum mask");

    Request dd = make_request(true);
    const float tau = diff_threshold_for_step(dd.sigmas, 0, dd.diff_diffusion, false);
    mask_input(dd, lat, 0, d_x.ptr, d_x_in.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> got_dd = d_x_in.download();
    require_close(got_dd, expected_input(dd, x, noise, clean, mask, tau),
                  "H3 diff-diffusion mask_input must threshold the patch token maximum, not each cell");
    const std::size_t low_cell = at(0, 0, 0, 0);
    check::require(std::abs(got_dd[low_cell] - x[low_cell]) < 1e-5f,
                   "sub-threshold cell sharing a patch above threshold must keep the current latent under the token mask");

    d_den.upload(model_out);
    mask_output(req, lat, 0, d_den.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> got_out = d_den.download();
    std::vector<float> want_out(k_floats);
    for (std::size_t i = 0; i < k_floats; ++i) {
      const float m = mask[i];
      want_out[i] = m == 0.f ? clean[i] : m * model_out[i] + (1.f - m) * clean[i];
    }
    require_close(got_out, want_out, "H3 mask_output must stay per-cell after token-max mask_input");
    check::require(got_out[zero_cell] == clean[zero_cell],
                   "mask_output must keep a zero-mask cell at its baseline value inside a partially masked patch");
  }
  vram.check_clean("h3_inpaint_token_mask");
}

}

int main() { return test_gpu::run("h3_inpaint_token_mask", [] { h3_inpaint_token_mask_regression(); }); }

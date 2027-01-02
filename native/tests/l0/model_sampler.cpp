#include "common/gpu_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/kernels/dit_embed.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>

using namespace tela;
using namespace tela::model;

namespace {

constexpr double k_bar = 1e-6;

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
  return {std::sqrt(diff / std::max(norm, 1e-30)), worst};
}

void expect(const char* what, int step, const Distance& d) {
  std::printf("step %d  %-16s rel L2 %.3e  max abs %.3e\n", step, what, d.rel_l2, d.max_abs);
  check::require(d.rel_l2 <= k_bar, std::string(what) + " at step " + std::to_string(step) + ": rel L2 " +
                                        std::to_string(d.rel_l2) + " exceeds the bar " + std::to_string(k_bar));
}

void all_samplers_gpu_oracle() {
  const std::vector<float> sigmas = {1.0f, 0.92307699f, 0.81818181f, 0.66666669f, 0.42857146f, 0.0f};
  const int steps = int(sigmas.size()) - 1;
  const std::size_t video_floats = 193, audio_floats = 64, floats = video_floats + audio_floats;

  std::vector<float> x_init(floats);
  std::vector<std::vector<float>> den(steps, std::vector<float>(floats));
  std::vector<std::vector<float>> sn_v(steps - 1, std::vector<float>(video_floats));
  std::vector<std::vector<float>> sn_a(steps - 1, std::vector<float>(audio_floats));
  for (std::size_t i = 0; i < floats; ++i) x_init[i] = 0.31f * float(i % 19) - 2.7f;
  for (int s = 0; s < steps; ++s) {
    for (std::size_t i = 0; i < floats; ++i)
      den[s][i] = 0.17f * float((i + std::size_t(s) * 7) % 13) - 0.9f + 0.1f * float(s);
    if (s < steps - 1) {
      for (std::size_t i = 0; i < video_floats; ++i) sn_v[s][i] = -0.23f * float((i + std::size_t(s) * 5) % 11) + 1.1f;
      for (std::size_t i = 0; i < audio_floats; ++i) sn_a[s][i] = 0.19f * float((i + std::size_t(s) * 3) % 9) - 0.8f;
    }
  }

  DeviceBuf<float> x_dev(floats), d0_dev(floats), prev_dev(floats), prev2_dev(floats), noise_slot(floats);
  std::vector<std::vector<float>> den_mid(steps, std::vector<float>(floats));
  for (int s = 0; s < steps; ++s)
    for (std::size_t i = 0; i < floats; ++i)
      den_mid[s][i] = -0.13f * float((i + std::size_t(s) * 11) % 17) + 0.6f - 0.08f * float(s);

  for (const auto& [name, smp] : sampler_names) {
    Request req;
    req.sampler = smp;
    req.sigmas = sigmas;
    req.shift_video = 3.f;
    if (needs_step_noise(smp)) {
      req.step_noise_video = sn_v;
      req.step_noise_audio = sn_a;
    }
    Latents lat{};
    lat.video_floats = video_floats;
    lat.floats = floats;
    lat.step_noise = needs_step_noise(smp) ? noise_slot.ptr : nullptr;

    x_dev.upload(x_init);
    std::vector<double> x_cpu(floats);
    for (std::size_t i = 0; i < floats; ++i) x_cpu[i] = double(x_init[i]);
    float* h1 = (history_count(smp) >= 1 || stage_count(smp) >= 2) ? prev_dev.ptr : nullptr;
    float* h2 = history_count(smp) >= 2 ? prev2_dev.ptr : nullptr;

    for (int step = 0; step < steps; ++step) {
      d0_dev.upload(den[step]);
      if (has_substep(smp, sigmas, step)) {
        CUDA_CHECK(cudaMemcpy(h1, d0_dev.ptr, floats * sizeof(float), cudaMemcpyDeviceToDevice));
        const StepCoeffs sc = substep_coeffs(smp, sigmas, step);
        steps::linear(d0_dev.ptr, x_dev.ptr, nullptr, nullptr, nullptr, floats, {sc.w0, sc.c_x, 0.f, 0.f, 0.f}, nullptr);
        std::vector<float> want_mid(floats);
        for (std::size_t i = 0; i < floats; ++i)
          want_mid[i] = float(double(sc.c_x) * x_cpu[i] + double(sc.w0) * double(den[step][i]));
        expect((std::string(name) + "_sub").c_str(), step, distance(d0_dev.download(), want_mid));

        d0_dev.upload(den_mid[step]);
        step_sampler(req, lat, step, d0_dev.ptr, h1, nullptr, x_dev.ptr, nullptr);
        const StepCoeffs c = step_coeffs(smp, sigmas, step, req.shift_video);
        std::vector<float> want(floats);
        for (std::size_t i = 0; i < floats; ++i) {
          const double acc = double(c.c_x) * x_cpu[i] + double(c.w0) * double(den_mid[step][i]) +
                             double(c.w1) * double(den[step][i]);
          x_cpu[i] = acc;
          want[i] = float(acc);
        }
        expect(std::string(name).c_str(), step, distance(x_dev.download(), want));
        continue;
      }
      step_sampler(req, lat, step, d0_dev.ptr, step >= 1 ? h1 : nullptr, step >= 2 ? h2 : nullptr, x_dev.ptr, nullptr);

      const StepCoeffs c = step_coeffs(smp, sigmas, step, req.shift_video);
      std::vector<float> want(floats);
      for (std::size_t i = 0; i < floats; ++i) {
        double acc = c.c_x != 0.f ? double(c.c_x) * x_cpu[i] : 0.0;
        if (c.w0 != 0.f) acc += double(c.w0) * double(den[step][i]);
        if (c.w1 != 0.f && step >= 1) acc += double(c.w1) * double(den[step - 1][i]);
        if (c.w2 != 0.f && step >= 2) acc += double(c.w2) * double(den[step - 2][i]);
        if (c.c_eps != 0.f) {
          const double eps = i < video_floats ? double(sn_v[step][i]) : double(sn_a[step][i - video_floats]);
          acc += double(c.c_eps) * eps;
        }
        x_cpu[i] = acc;
        want[i] = float(acc);
      }
      expect(std::string(name).c_str(), step, distance(x_dev.download(), want));
      if (step + 1 < steps && history_count(smp) >= 1 && h1 != nullptr) {
        if (h2 != nullptr) std::swap(h1, h2);
        CUDA_CHECK(cudaMemcpy(h1, d0_dev.ptr, floats * sizeof(float), cudaMemcpyDeviceToDevice));
      }
    }
  }
}

void check_bf16_prepare_slots() {
  Model model;
  model.profile.precision.weights = linear::Format::bf16;
  model.profile.precision.linear = linear::Path::base;

  Request req;
  req.video_t = 1;
  req.video_h = 2;
  req.video_w = 2;
  req.video.assign(std::size_t(latent_channels) * 4, 0.f);
  req.noise_video = req.video;
  req.clean_video = req.video;
  req.text.assign(std::size_t(4) * text_dim, __nv_bfloat16(0.f));
  const layout::Segment segs[2] = {
      {0, 4, layout::Kind::text, 0, 0, 0, false},
      {4, 5, layout::Kind::video, 1, 1, 1, false},
  };
  const std::vector<double> pos(5 * 3, 0.0);
  const std::vector<std::uint8_t> tags{1, 1, 1, 1};
  req.layout = layout::regroup(segs, pos, tags);

  req.sampler = Sampler::euler;
  req.sigmas = {1.0f, 0.0f};
  prepare(model, req, plan::Settings{}, 0, nullptr);
  const Buffers& b = model.buffers;
  check::require(b.out_scratch_bytes == 0 && b.out_scratch != nullptr,
                 "BF16 DiT prepare must allocate non-null out_scratch even when out_scratch_bytes == 0");
  check::require(b.attn_scratch != nullptr && b.mlp_scratch != nullptr,
                 "BF16 DiT prepare must allocate non-null attn/mlp scratch");
  nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, nullptr);
  check::require(!oc.is_measuring(), "nn::Ctx::over on BF16 out_scratch must succeed");
  check::require(b.latents.mask == nullptr && b.latents.step_noise == nullptr &&
                     b.res_prev == nullptr && b.res_prev2 == nullptr,
                 "optional buffers must remain null when unused");

  req.sampler = Sampler::lcm;
  req.sigmas = {1.0f, 0.5f};
  prepare(model, req, plan::Settings{}, 0, nullptr);
  check::require(model.buffers.latents.step_noise != nullptr,
                 "prepare must allocate step_noise for 1-step stochastic schedule with sigmas.back() > 0");
  check::require(model.buffers.out_scratch != nullptr,
                 "BF16 out_scratch must remain non-null on stochastic prepare");

  req.sampler = Sampler::res_2s;
  req.sigmas = {1.0f, 0.6f, 0.3f, 0.0f};
  plan::Settings tea{};
  tea.step_cache = plan::StepCache::tea;
  prepare(model, req, tea, 0, nullptr);
  check::require(model.buffers.res_prev != nullptr && model.buffers.res_prev2 == nullptr,
                 "prepare for res_2s must allocate exactly 1 stage buffer (res_prev)");
  check::require(model.buffers.latents.step_noise == nullptr,
                 "prepare for deterministic res_2s must not allocate step_noise");
  check::require(model.plan.step_cache.prev_denoised == nullptr,
                 "prepare for res_2s must bypass tea step_cache buffer allocation");
}

void test_h3_offgrid_inpaint_coupling() {
  test_gpu::VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int vt = 2, vh = 6, vw = 10;
  constexpr std::size_t hw = std::size_t(vh) * vw;
  constexpr std::size_t vf = std::size_t(latent_channels) * vt * hw;
  constexpr std::size_t af = 13u;
  constexpr std::size_t floats = vf + af;

  auto build_req = [&](const std::vector<float>& mask_v, bool diff_diff, float aug) {
    Request req;
    req.video_t = vt;
    req.video_h = vh;
    req.video_w = vw;
    req.visual_aug = aug;
    req.audio_scale = 1.f;
    req.shift_video = 12.f;
    req.shift_audio = 3.f;
    req.sampler = Sampler::euler;
    req.sigmas = {1.0f, 0.5f, 0.0f};
    req.diff_diffusion = diff_diff;
    req.mask_video = mask_v;
    const int text_rows = 4;
    const int v_rows = vt * (vh / 2) * (vw / 2);
    const std::array<layout::Segment, 2> segs{{
        {0, text_rows, layout::Kind::text, 0, 0, 0, false},
        {text_rows, text_rows + v_rows, layout::Kind::video, vt, vh / 2, vw / 2, false},
    }};
    req.layout = layout::regroup(segs, std::vector<double>(std::size_t(text_rows + v_rows) * 3, 0.0),
                                 std::vector<std::uint8_t>(text_rows, 1));
    return req;
  };

  std::vector<float> clean(floats), noise(floats), mask_bin(floats, 0.f), mask_soft(floats, 0.f);
  for (std::size_t i = 0; i < floats; ++i) {
    clean[i] = float(int(i % 15u) - 7) * 0.125f;
    noise[i] = float(int((i * 5u + 3u) % 17u) - 8) * 0.125f;
  }
  for (int c = 0; c < latent_channels; ++c) {
    for (int f = 0; f < vt; ++f) {
      for (int y = 0; y < vh; ++y) {
        for (int x = 0; x < vw; ++x) {
          const std::size_t idx = ((std::size_t(c) * vt + f) * vh + y) * vw + x;
          const bool in_box = (y >= 1 && y < 5 && x >= 1 && x < 7);
          mask_bin[idx] = in_box ? 1.f : 0.f;
          const int py = y / 2, px = x / 2, dy = y & 1, dx = x & 1;
          if (py == 0 && px == 0) {
            const float vals[2][2] = {{0.1f, 0.6f}, {0.2f, 0.4f}};
            mask_soft[idx] = vals[dy][dx];
          } else if (py == 0 && px == 1) {
            const float vals[2][2] = {{0.1f, 0.5f}, {0.2f, 0.4f}};
            mask_soft[idx] = vals[dy][dx];
          } else if (py == 1 && px == 2) {
            const float vals[2][2] = {{0.0f, 1.0f}, {0.0f, 1.0f}};
            mask_soft[idx] = vals[dy][dx];
          } else {
            mask_soft[idx] = 0.f;
          }
        }
      }
    }
  }
  for (std::size_t a = 0; a < af; ++a) {
    mask_bin[vf + a] = float(a % 4u) * 0.25f;
    mask_soft[vf + a] = float((a + 1u) % 4u) * 0.25f;
  }

  std::vector<float> v_true_lat(vf);
  for (std::size_t i = 0; i < vf; ++i) v_true_lat[i] = clean[i] - noise[i];

  const DeviceBuf<float> d_clean(clean), d_noise(noise), d_v_lat(v_true_lat);
  DeviceBuf<float> d_rows(vf);
  embed::patchify(d_v_lat.ptr, vt, vh, vw, d_rows.ptr, stream);

  auto verify_case = [&](const std::vector<float>& hm, bool diff_diff, int step_idx) {
    const std::vector<float> mask_v(hm.begin(), hm.begin() + std::ptrdiff_t(vf));
    const Request req = build_req(mask_v, diff_diff, 1.0f);
    const float sigma = req.sigmas[std::size_t(step_idx)];
    const float tau = diff_threshold_for_step(req.sigmas, step_idx, diff_diff, false);

    std::vector<float> x_host(floats);
    for (std::size_t i = 0; i < floats; ++i) x_host[i] = (1.f - sigma) * clean[i] + sigma * noise[i];

    const DeviceBuf<float> d_x(x_host), d_mask(hm);
    DeviceBuf<float> d_x_in(floats), d_den(floats);
    d_x_in.poison_nan(stream);
    d_den.poison_nan(stream);
    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, vf, floats};

    mask_input(req, lat, step_idx, d_x.ptr, d_x_in.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_in = d_x_in.download();

    for (std::size_t i = 0; i < vf; ++i) {
      const std::size_t pl = i / hw;
      const std::size_t rem = i - pl * hw;
      const std::size_t base = (pl * vh + ((rem / vw) & ~std::size_t(1))) * vw + ((rem % vw) & ~std::size_t(1));
      float m_patch = std::max({hm[base], hm[base + 1], hm[base + vw], hm[base + vw + 1]});
      if (tau >= 0.f) m_patch = (m_patch > 1e-6f && m_patch > tau) ? 1.f : 0.f;
      const double want_in = double(m_patch) * double(x_host[i]) + (1.0 - double(m_patch)) * double(clean[i]);
      check::require(std::fabs(double(got_in[i]) - want_in) <= 1e-5,
                     "H3 mask_input must mix video using pooled m_patch");
    }
    for (std::size_t a = 0; a < af; ++a) {
      const float ma = hm[vf + a];
      const double want_a = double(ma) * double(x_host[vf + a]) + (1.0 - double(ma)) * double(clean[vf + a]);
      check::require(std::fabs(double(got_in[vf + a]) - want_a) <= 1e-5,
                     "H3 mask_input must leave audio tail unpooled");
    }

    const float* vel_mask = diff_diff ? nullptr : d_mask.ptr;
    embed::denoise(d_rows.ptr, vt, vh, vw, d_x_in.ptr, sigma, d_den.ptr, stream, vel_mask);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_pre = d_den.download();

    const Modulation mod = assign_modulation(req, sigma, tau);
    const float stream_t = 1.f - sigma;
    const float pin = std::max(stream_t, k_visual_pin);

    for (std::size_t i = 0; i < vf; ++i) {
      const std::size_t pl = i / hw;
      const std::size_t rem = i - pl * hw;
      const int py = int((rem / vw) / 2), px = int((rem % vw) / 2), fr = int(pl % vt);
      const std::size_t base = (pl * vh + std::size_t(py * 2)) * vw + std::size_t(px * 2);
      const float raw_patch = std::max({hm[base], hm[base + 1], hm[base + vw], hm[base + vw + 1]});
      if (!diff_diff) {
        check::require(std::fabs(double(got_pre[i]) - double(clean[i])) <= 1e-5,
                       "pre-mask_output embed::denoise must recover clean on all 4 sub-cells of binary and soft patches");
      } else {
        const bool active = (raw_patch > 1e-6f && raw_patch > tau);
        const float t_mod = mod.timesteps[std::size_t(mod.video_head_t[(std::size_t(fr) * (vh / 2) + py) * (vw / 2) + px])];
        check::require(std::fabs(t_mod - (active ? stream_t : pin)) < 1e-6f,
                       "assign_modulation must agree with mask_input pooled threshold");
        if (active) {
          check::require(std::fabs(double(got_pre[i]) - double(clean[i])) <= 1e-5,
                         "diff_diffusion active straddling patch must recover clean pre-mask_output");
        }
      }
    }
  };

  verify_case(mask_bin, false, 0);
  verify_case(mask_soft, false, 0);
  verify_case(mask_soft, true, 0);
  verify_case(mask_soft, true, 1);

  for (Sampler smp : {Sampler::euler, Sampler::lcm}) {
    const std::vector<float> mask_v(mask_bin.begin(), mask_bin.begin() + std::ptrdiff_t(vf));
    Request req = build_req(mask_v, false, k_visual_pin);
    req.sampler = smp;
    req.sigmas = {1.0f, 0.65f, 0.35f, 0.0f};
    const int n_steps = int(req.sigmas.size()) - 1;
    if (needs_step_noise(smp)) {
      req.step_noise_video.assign(std::size_t(n_steps - 1), std::vector<float>(vf, 0.125f));
      req.step_noise_audio.assign(std::size_t(n_steps - 1), std::vector<float>(af, -0.125f));
    }
    DeviceBuf<float> d_x(noise), d_x_in(floats), d_den(floats), d_sn(floats), d_mask(mask_bin);
    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, needs_step_noise(smp) ? d_sn.ptr : nullptr, vf, floats};
    for (int s = 0; s < n_steps; ++s) {
      mask_input(req, lat, s, d_x.ptr, d_x_in.ptr, stream);
      embed::denoise(d_rows.ptr, vt, vh, vw, d_x_in.ptr, req.sigmas[std::size_t(s)], d_den.ptr, stream, d_mask.ptr);
      CUDA_CHECK(cudaMemcpyAsync(d_den.ptr + vf, d_clean.ptr + vf, af * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      mask_output(req, lat, s, d_den.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto got_out = d_den.download();
      for (std::size_t i = 0; i < vf; ++i) {
        if (mask_bin[i] == 0.f) {
          check::require(std::memcmp(&got_out[i], &clean[i], sizeof(float)) == 0,
                         "3-step mask_output must preserve m_cell==0 bit-exact clean");
        }
      }
      step_sampler(req, lat, s, d_den.ptr, nullptr, nullptr, d_x.ptr, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto final_x = d_x.download();
    for (std::size_t i = 0; i < vf; ++i) {
      if (mask_bin[i] == 0.f) {
        check::require(std::memcmp(&final_x[i], &clean[i], sizeof(float)) == 0,
                       "final 3-step Euler/LCM latent keeps m_cell==0 bit-exact clean");
      }
    }
  }

  {
    const std::vector<float> mask_v(mask_bin.begin(), mask_bin.begin() + std::ptrdiff_t(vf));
    Request base_req = build_req(mask_v, false, 1.0f);
    base_req.video = noise;
    base_req.video.resize(vf);
    base_req.clean_video.assign(clean.begin(), clean.begin() + std::ptrdiff_t(vf));
    base_req.noise_video.assign(noise.begin(), noise.begin() + std::ptrdiff_t(vf));
    ContextWindow win{};
    win.layout = base_req.layout;
    win.video_begin = 0;
    win.video_len = vt;
    win.pin_video = {0, 1};
    const Request p1_req = make_window_request(base_req, win);
    DeviceBuf<float> d_x(base_req.video), d_x_in(vf), d_wmask(p1_req.mask_video);
    const Latents wlat{d_noise.ptr, d_clean.ptr, d_wmask.ptr, nullptr, vf, vf};
    mask_input(p1_req, wlat, 0, d_x.ptr, d_x_in.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_w = d_x_in.download();
    for (int c = 0; c < latent_channels; ++c) {
      for (std::size_t p = 0; p < hw; ++p) {
        const std::size_t idx0 = (std::size_t(c) * vt + 0) * hw + p;
        check::require(std::fabs(got_w[idx0] - clean[idx0]) <= 1e-6f,
                       "windowed Phase-1 pin_video={0,1} keeps frame 0 at m_patch=0 without cross-frame bleed");
      }
    }
  }

  {
    const DeviceBuf<float> d_x(noise), d_mask(mask_bin);
    DeviceBuf<float> d_x_in(floats);
    const Latents lat{d_noise.ptr, d_clean.ptr, d_mask.ptr, nullptr, vf, floats};
    for (const std::pair<int, int> bad_hw : std::initializer_list<std::pair<int, int>>{{-2, -2}, {0, 0}, {6, 0}, {5, 6}}) {
      Request bad = build_req({}, false, 1.0f);
      bad.video_h = bad_hw.first;
      bad.video_w = bad_hw.second;
      check::require(!check::error_of([&] { mask_input(bad, lat, 0, d_x.ptr, d_x_in.ptr, stream); }).empty(),
                     "invalid H3 Request video_h/video_w with mask must fail fast");
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("h3_offgrid_inpaint_coupling");
  std::printf("h3_offgrid_inpaint_coupling ok\n");
}

}

int main() {
  return test_gpu::run("model_sampler", [] {
    check_bf16_prepare_slots();
    all_samplers_gpu_oracle();
    test_h3_offgrid_inpaint_coupling();
    const std::filesystem::path root = check::data_root();
    const std::filesystem::path req_path = root.empty() ? std::filesystem::path{} : (root / "p01/crush-05mp/request.safetensors");
    const std::filesystem::path steps_path = root.empty() ? std::filesystem::path{} : (root / "p01/crush-05mp/steps.safetensors");
    if (req_path.empty() || !std::filesystem::exists(req_path) || !std::filesystem::exists(steps_path)) return;
    const Safetensors captured(req_path);
    const Safetensors steps(steps_path);

    Request request;
    const TensorView& nv_view = captured.at("noise_video");
    check::require(nv_view.shape.size() == 4, "captured noise_video must have 4D CTHW shape");
    request.video_t = int(nv_view.shape[1]);
    request.video_h = int(nv_view.shape[2]);
    request.video_w = int(nv_view.shape[3]);
    request.sampler = Sampler::lcm;
    request.sigmas = check::read<float>(captured, "sigmas");
    request.visual_aug = scalar_of(captured, "visual_aug");
    request.audio_scale = scalar_of(captured, "audio_scale");
    request.shift_video = scalar_of(captured, "shift_video");
    request.shift_audio = scalar_of(captured, "shift_audio");
    const std::vector<float> noise_video = check::read<float>(captured, "noise_video"),
                             noise_audio = check::read<float>(captured, "noise_audio");
    const std::vector<float> clean_video = check::read<float>(captured, "clean_video"),
                             clean_audio = check::read<float>(captured, "clean_audio");
    const std::vector<float> step_video = check::read<float>(captured, "step_noise_video"),
                             step_audio = check::read<float>(captured, "step_noise_audio");
    const int count = int(request.sigmas.size()) - 1, noises = noise_count(Sampler::lcm, request.sigmas);
    const std::size_t video_floats = noise_video.size(), audio_floats = noise_audio.size(),
                      floats = video_floats + audio_floats;
    check::require(step_video.size() == noises * video_floats, "step_noise_video does not hold noise_count steps");
    request.step_noise_video.resize(noises);
    request.step_noise_audio.resize(noises);
    for (int i = 0; i < noises; ++i) {
      request.step_noise_video[i].assign(step_video.begin() + i * video_floats,
                                         step_video.begin() + (i + 1) * video_floats);
      request.step_noise_audio[i].assign(step_audio.begin() + i * audio_floats,
                                         step_audio.begin() + (i + 1) * audio_floats);
    }

    std::vector<float> mask_video = check::read<float>(captured, "mask_video");
    if (mask_video.empty()) mask_video.assign(video_floats, 1.f);
    const std::vector<float> mask_audio = check::read<float>(captured, "mask_audio");
    check::require(mask_audio.size() == noise_audio.size(), "the capture has no audio mask");

    DeviceBuf<float> noise(floats), clean(floats), mask(floats), step_noise(floats);
    noise.upload(noise_video);
    test_gpu::upload_vec(noise.ptr + video_floats, noise_audio);
    clean.upload(clean_video);
    test_gpu::upload_vec(clean.ptr + video_floats, clean_audio);
    mask.upload(mask_video);
    test_gpu::upload_vec(mask.ptr + video_floats, mask_audio);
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
      step_sampler(request, latents, step, denoised.ptr, nullptr, nullptr, next.ptr, stream);
      expect("step_lcm", step, distance(next.download(), at("next")));
    }

    {
      std::vector<float> mixed(floats, 0.25f);
      std::copy(mask_audio.begin(), mask_audio.end(), mixed.begin() + video_floats);
      DeviceBuf<float> quarter(mixed);
      Latents partial{noise.ptr, clean.ptr, quarter.ptr, step_noise.ptr, video_floats, floats};
      const std::vector<float> x0 = check::read<float>(steps, "step0.x_video"),
                               model0 = check::read<float>(steps, "step0.model_video");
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
    const std::vector<float> before =
        joined(check::read<float>(steps, "step0.x_video"), check::read<float>(steps, "step0.x_audio"));
    x.upload(before);
    mask_input(request, unmasked, 0, x.ptr, x_in.ptr, stream);
    check::require(x_in.download() == before, "mask_input without a mask must copy x");
    const std::vector<float> model_out =
        joined(check::read<float>(steps, "step0.model_video"), check::read<float>(steps, "step0.model_audio"));
    denoised.upload(model_out);
    mask_output(unmasked, denoised.ptr, stream);
    check::require(denoised.download() == model_out, "mask_output without a mask must leave denoised as it is");
  });
}

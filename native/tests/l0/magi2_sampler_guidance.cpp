#include "common/l0_harness.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "models/common/sampler.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/options.h"
#include "models/magi2/schedule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace m2 = tela::models::magi2;
namespace fs = std::filesystem;
using check::require;
using tela::test::l0::DeviceArray;
using tela::test::l0::VramScope;

std::vector<float> make_pattern(std::size_t n, float freq, float phase, float scale = 1.0f) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = scale * std::sin(float(i % 997) * freq + phase);
  return out;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "rel_l2 size mismatch");
  double d2 = 0.0, r2 = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    d2 += d * d;
    r2 += double(b[i]) * double(b[i]);
  }
  return std::sqrt(d2 / std::max(r2, 1e-30));
}

double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "max_abs size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}

void test_euler_parity_and_dual_shift_convergence() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int k_vc = 48, k_ac = 64;
  constexpr std::size_t k_vs = 32u, k_as = 24u;
  constexpr std::size_t k_vn = std::size_t(k_vc) * k_vs;
  constexpr std::size_t k_an = std::size_t(k_ac) * k_as;

  const auto x0_v_star = make_pattern(k_vn, 0.031f, 0.4f, 1.2f);
  const auto x0_a_star = make_pattern(k_an, 0.047f, -0.3f, 0.9f);
  const auto eps_v = make_pattern(k_vn, 0.071f, 1.2f, 1.0f);
  const auto eps_a = make_pattern(k_an, 0.059f, -1.1f, 1.0f);

  const m2::Schedule sched = m2::build_schedule(4, {}, 7.0f, 3.0f, 1.0f);

  auto run_analytical = [&](m2::SamplerKind sk, std::vector<float>& out_v, std::vector<float>& out_a) {
    auto d_v = DeviceArray<float>::guarded(k_vn);
    auto d_a = DeviceArray<float>::guarded(k_an);
    auto d_x0v = DeviceArray<float>::guarded(k_vn);
    auto d_x0a = DeviceArray<float>::guarded(k_an);
    d_v.upload(eps_v);
    d_a.upload(eps_a);
    d_x0v.upload(x0_v_star);
    d_x0a.upload(x0_a_star);

    Arena scratch;
    m2::SamplingRequest req{};
    req.d_vid = d_v.get();
    req.d_aud = d_a.get();
    req.vid_channels = k_vc;
    req.vid_spatial = k_vs;
    req.aud_channels = k_ac;
    req.aud_spatial = k_as;
    req.sched = sched;
    req.sampler = sk;
    req.video_shift = 7.0f;
    req.audio_shift = 3.0f;

    auto eval_fn = [&](const m2::VelocityEval& ev) {
      const float inv_sv = 1.0f / ev.sigma_v;
      const float inv_sa = 1.0f / ev.sigma_a;
      CUDA_CHECK(cudaMemcpyAsync(ev.v_vid_out, ev.x_vid, k_vn * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      model::steps::linear(ev.v_vid_out, d_x0v.get(), nullptr, nullptr, nullptr, k_vn,
                           {.c_x = inv_sv, .w0 = -inv_sv}, stream);
      CUDA_CHECK(cudaMemcpyAsync(ev.v_aud_out, ev.x_aud, k_an * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      model::steps::linear(ev.v_aud_out, d_x0a.get(), nullptr, nullptr, nullptr, k_an,
                           {.c_x = inv_sa, .w0 = -inv_sa}, stream);
    };

    m2::run_sampling_loop(req, scratch, eval_fn, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out_v = d_v.download();
    out_a = d_a.download();
    d_v.check_guards("d_v");
    d_a.check_guards("d_a");
  };

  {
    std::vector<float> got_v, got_a;
    run_analytical(m2::SamplerKind::euler, got_v, got_a);

    std::vector<float> leg_v = eps_v, leg_a = eps_a;
    for (std::size_t s = 0; s + 1u < sched.video_ts.size(); ++s) {
      const float dt_v = sched.video_ts[s] - sched.video_ts[s + 1u];
      const float dt_a = sched.audio_ts[s] - sched.audio_ts[s + 1u];
      for (std::size_t i = 0; i < k_vn; ++i) {
        const float vv = (leg_v[i] - x0_v_star[i]) / sched.video_ts[s];
        leg_v[i] -= dt_v * vv;
      }
      for (std::size_t i = 0; i < k_an; ++i) {
        const float va = (leg_a[i] - x0_a_star[i]) / sched.audio_ts[s];
        leg_a[i] -= dt_a * va;
      }
    }
    require(max_abs(got_v, leg_v) <= 1e-5 && max_abs(got_a, leg_a) <= 1e-5,
            "euler via velocity_to_x0 + common/sampler must match legacy euler_step_f32 <= 1e-5");
    require(rel_l2(got_v, x0_v_star) < 1e-4 && rel_l2(got_a, x0_a_star) < 1e-4, "euler convergence");
  }

  for (m2::SamplerKind sk : {m2::SamplerKind::res_2s, m2::SamplerKind::dpmpp_2m}) {
    std::vector<float> got_v, got_a;
    run_analytical(sk, got_v, got_a);
    require(rel_l2(got_v, x0_v_star) < 1e-4 && rel_l2(got_a, x0_a_star) < 1e-4,
            "dual-shift (7.0, 3.0) sampler convergence must be < 1e-4");
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("euler_parity_and_dual_shift_convergence");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy");
  std::printf("  [PASS] euler parity <= 1e-5 + res_2s & dpmpp_2m dual-shift (7.0, 3.0) convergence < 1e-4\n");
}

void test_conditioning_locks_denoise_dub_audio() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int k_vc = 48, k_ac = 64, k_lat_t = 4, k_hw = 8;
  constexpr std::size_t k_vs = std::size_t(k_lat_t) * k_hw;
  constexpr std::size_t k_vn = std::size_t(k_vc) * k_vs;
  constexpr std::size_t k_as = 16u;
  constexpr std::size_t k_an = std::size_t(k_ac) * k_as;

  const auto x0_v_star = make_pattern(k_vn, 0.029f, 0.2f, 1.1f);
  const auto x0_a_star = make_pattern(k_an, 0.043f, -0.5f, 0.85f);
  const auto eps_v = make_pattern(k_vn, 0.067f, 0.9f, 1.0f);
  const auto eps_a = make_pattern(k_an, 0.053f, -0.8f, 1.0f);

  auto d_x0v = DeviceArray<float>::guarded(k_vn);
  auto d_x0a = DeviceArray<float>::guarded(k_an);
  d_x0v.upload(x0_v_star);
  d_x0a.upload(x0_a_star);

  auto make_eval = [&](bool use_cfg_bias) {
    return [&, use_cfg_bias](const m2::VelocityEval& ev) {
      const float bias = (use_cfg_bias && ev.branch == m2::EvalBranch::uncond) ? 0.5f : 1.0f;
      const float inv_sv = 1.0f / std::max(ev.sigma_v, 1e-6f);
      CUDA_CHECK(cudaMemcpyAsync(ev.v_vid_out, ev.x_vid, k_vn * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      model::steps::linear(ev.v_vid_out, d_x0v.get(), nullptr, nullptr, nullptr, k_vn,
                           {.c_x = inv_sv, .w0 = -inv_sv * bias}, stream);
      if (ev.x_aud != nullptr && ev.v_aud_out != nullptr) {
        const float inv_sa = 1.0f / std::max(ev.sigma_a, 1e-6f);
        CUDA_CHECK(cudaMemcpyAsync(ev.v_aud_out, ev.x_aud, k_an * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        model::steps::linear(ev.v_aud_out, d_x0a.get(), nullptr, nullptr, nullptr, k_an,
                             {.c_x = inv_sa, .w0 = -inv_sa * bias}, stream);
      }
    };
  };

  {
    auto d_v = DeviceArray<float>::guarded(k_vn);
    auto d_a = DeviceArray<float>::guarded(k_an);
    auto d_clean_v = DeviceArray<float>::guarded(k_vn);
    auto d_mask_v = DeviceArray<float>::guarded(k_vn);
    d_v.upload(eps_v);
    d_a.upload(eps_a);
    d_clean_v.upload(x0_v_star);
    d_mask_v.upload(std::vector<float>(k_vn, 0.0f));

    Arena scratch;
    m2::SamplingRequest req{};
    req.d_vid = d_v.get();
    req.d_aud = d_a.get();
    req.d_clean_vid = d_clean_v.get();
    req.d_mask_vid = d_mask_v.get();
    req.vid_channels = k_vc;
    req.vid_spatial = k_vs;
    req.aud_channels = k_ac;
    req.aud_spatial = k_as;
    req.video_all_locked = true;
    req.sched = m2::build_schedule(4, {}, 7.0f, 3.0f, 1.0f);
    req.sampler = m2::SamplerKind::dpmpp_2m;
    req.cfg_scale = 2.0f;
    req.guidance.mode = m2::GuidanceMode::zero_star;
    auto ev = make_eval(true);
    m2::run_sampling_loop(req, scratch, ev, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_v = d_v.download();
    const auto got_a = d_a.download();
    require(std::memcmp(got_v.data(), x0_v_star.data(), k_vn * sizeof(float)) == 0,
            "--dub locked video must be bit-exact (max_abs == 0.0)");
    require(rel_l2(got_a, eps_a) > 0.1, "--dub audio must denoise");
  }

  {
    auto d_v = DeviceArray<float>::guarded(k_vn);
    auto d_a = DeviceArray<float>::guarded(k_an);
    auto d_clean_a = DeviceArray<float>::guarded(k_an);
    auto d_mask_a = DeviceArray<float>::guarded(k_an);
    d_v.upload(eps_v);
    d_a.upload(eps_a);
    d_clean_a.upload(x0_a_star);
    d_mask_a.upload(std::vector<float>(k_an, 0.0f));

    Arena scratch;
    m2::SamplingRequest req{};
    req.d_vid = d_v.get();
    req.d_aud = d_a.get();
    req.d_clean_aud = d_clean_a.get();
    req.d_mask_aud = d_mask_a.get();
    req.vid_channels = k_vc;
    req.vid_spatial = k_vs;
    req.aud_channels = k_ac;
    req.aud_spatial = k_as;
    req.audio_all_locked = true;
    req.sched = m2::build_schedule(4, {}, 7.0f, 3.0f, 1.0f);
    req.sampler = m2::SamplerKind::res_2s;
    req.cfg_scale = 2.0f;
    req.guidance.tcfg = true;
    auto ev = make_eval(true);
    m2::run_sampling_loop(req, scratch, ev, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_v = d_v.download();
    const auto got_a = d_a.download();
    require(std::memcmp(got_a.data(), x0_a_star.data(), k_an * sizeof(float)) == 0,
            "--audio <wav> locked audio must be bit-exact (max_abs == 0.0)");
    require(rel_l2(got_v, eps_v) > 0.1, "--audio <wav> video must denoise");
  }

  {
    auto d_v = DeviceArray<float>::guarded(k_vn);
    auto d_clean_v = DeviceArray<float>::guarded(k_vn);
    auto d_mask_v = DeviceArray<float>::guarded(k_vn);
    d_v.upload(eps_v);
    d_clean_v.upload(x0_v_star);
    std::vector<float> h_mask(k_vn, 1.0f);
    for (int c = 0; c < k_vc; ++c) {
      const std::size_t ch_base = std::size_t(c) * k_vs;
      std::fill_n(h_mask.data() + ch_base + std::size_t(0) * k_hw, k_hw, 0.0f);
      std::fill_n(h_mask.data() + ch_base + std::size_t(2) * k_hw, k_hw, 0.0f);
      std::fill_n(h_mask.data() + ch_base + std::size_t(k_lat_t - 1) * k_hw, k_hw, 0.0f);
    }
    d_mask_v.upload(h_mask);

    Arena scratch;
    m2::SamplingRequest req{};
    req.d_vid = d_v.get();
    req.d_aud = nullptr;
    req.d_clean_vid = d_clean_v.get();
    req.d_mask_vid = d_mask_v.get();
    req.vid_channels = k_vc;
    req.vid_spatial = k_vs;
    req.aud_channels = k_ac;
    req.aud_spatial = 0u;
    req.sched = m2::build_schedule(6, {}, 7.0f, 3.0f, 0.6f);
    req.d_init_vid = d_x0v.get();
    req.mix_initial_latent = true;
    req.sampler = m2::SamplerKind::euler;
    auto ev = make_eval(false);
    m2::run_sampling_loop(req, scratch, ev, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_v = d_v.download();
    for (std::size_t i = 0; i < k_vn; ++i) {
      if (h_mask[i] == 0.0f) {
        require(std::memcmp(&got_v[i], &x0_v_star[i], sizeof(float)) == 0,
                "pinned / last-frame video token must be bit-exact (max_abs == 0.0)");
      }
    }
    require(rel_l2(got_v, x0_v_star) < 1e-4, "--denoise 0.6 + --audio none + --pins/--last-frame convergence");
  }

  d_x0v = {};
  d_x0a = {};
  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("conditioning_locks_denoise_dub_audio");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy");
  std::printf("  [PASS] --dub / --audio <wav> / --audio none / --last-frame / --pins / --denoise 0.6 invariants\n");
}

void write_mini_2layer_dit(const fs::path& file) {
  constexpr int k_h = 256, k_mhc = 4 * k_h, k_qh = 2, k_kvh = 1, k_d = 128, k_inter = 256;
  constexpr int k_qkv = (k_qh + 2 * k_kvh) * k_d;
  std::vector<std::vector<std::byte>> bufs;
  std::vector<std::pair<std::string, TensorView>> views;
  auto add_f32 = [&](const std::string& name, std::vector<std::int64_t> sh, float val) {
    std::size_t n = 1;
    for (auto d : sh) n *= static_cast<std::size_t>(d);
    bufs.emplace_back(n * sizeof(float));
    auto* p = reinterpret_cast<float*>(bufs.back().data());
    for (std::size_t i = 0; i < n; ++i) p[i] = val * std::cos(float(i % 73) * 0.07f + 0.1f);
    views.push_back({name, TensorView{Dtype::f32, std::move(sh), bufs.back().data(), bufs.back().size()}});
  };
  auto add_bf16 = [&](const std::string& name, std::vector<std::int64_t> sh, float val) {
    std::size_t n = 1;
    for (auto d : sh) n *= static_cast<std::size_t>(d);
    bufs.emplace_back(n * sizeof(std::uint16_t));
    auto* p = reinterpret_cast<std::uint16_t*>(bufs.back().data());
    for (std::size_t i = 0; i < n; ++i) p[i] = bf16::from_f32(val * std::sin(float(i % 89) * 0.05f + 0.2f));
    views.push_back({name, TensorView{Dtype::bf16, std::move(sh), bufs.back().data(), bufs.back().size()}});
  };

  add_f32("pre_adapter.video_embedder.weight", {k_mhc, 48}, 0.05f);
  add_f32("pre_adapter.video_embedder.bias", {k_mhc}, 0.01f);
  add_f32("pre_adapter.audio_embedder.weight", {k_mhc, 64}, 0.05f);
  add_f32("pre_adapter.audio_embedder.bias", {k_mhc}, 0.01f);
  add_f32("pre_adapter.text_embedder.weight", {k_mhc, 5120}, 0.05f);
  add_f32("pre_adapter.text_embedder.bias", {k_mhc}, 0.01f);
  add_f32("post_adapter.final_linear_video.weight", {48, k_mhc}, 0.05f);
  add_f32("post_adapter.final_linear_audio.weight", {64, k_mhc}, 0.05f);

  for (int l = 0; l < 2; ++l) {
    const std::string p = "block.layers." + std::to_string(l) + ".";
    const float sc = (l == 0) ? 0.12f : 0.45f;
    add_f32(p + "mhc_attn.proj.weight", {3 * 24, k_mhc}, sc);
    add_f32(p + "mhc_attn.bias", {24}, 0.02f);
    add_f32(p + "mhc_mlp.proj.weight", {3 * 24, k_mhc}, sc);
    add_f32(p + "mhc_mlp.bias", {24}, 0.02f);
    add_f32(p + "attention.pre_norm.weight", {3 * k_h}, 1.0f);
    add_f32(p + "attention.linear_g.weight", {3 * k_qh, k_h}, sc);
    add_bf16(p + "attention.linear_qkv.weight", {3 * k_qkv, k_h}, sc);
    add_bf16(p + "attention.linear_proj.weight", {3 * k_h, k_qh * k_d}, sc);
    add_f32(p + "attention.q_norm.weight", {3 * k_d}, 1.0f);
    add_f32(p + "attention.k_norm.weight", {3 * k_d}, 1.0f);
    add_f32(p + "attention.sinks", {k_qh}, 0.0f);
    add_f32(p + "mlp.pre_norm.weight", {3 * k_h}, 1.0f);
    add_bf16(p + "mlp.gate_up_proj.weight", {3 * 2 * k_inter, k_h}, sc);
    add_bf16(p + "mlp.down_proj.weight", {3 * k_h, k_inter}, sc);
  }
  write_safetensors(file, views);
}

void test_dit_slg_skip_layer_mask_killproof() {
  const check::ScratchDir tmp("magi2_slg_dit");
  const fs::path ckpt = tmp.dir / "mini_dit.safetensors";
  write_mini_2layer_dit(ckpt);

  auto stream = gpu::Stream::create(true);
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  constexpr int k_nv = 4, k_na = 3, k_nt = 2;
  const m2::ModalityPerm mp = m2::build_modality_perm(k_nv, k_na, k_nt);
  const auto coords = m2::build_multimodal_coords({1, 2, 2}, 25.0, k_na, k_nt, {});

  auto run_once = [&](double* out_rel) {
    m2::Dit dit;
    m2::WeightLoadOptions lo{};
    lo.device = 0;
    dit.load(ckpt, lo, prof, stream);
    dit.set_cuda_graph(plan::CudaGraph::on);

    auto d_vid = DeviceArray<float>::guarded(std::size_t(k_nv) * 48u);
    auto d_aud = DeviceArray<float>::guarded(std::size_t(k_na) * 64u);
    auto d_txt = DeviceArray<std::uint16_t>::guarded(std::size_t(k_nt) * 5120u);
    auto d_coords = DeviceArray<float>::guarded(coords.size() * 10u);
    auto d_raw_t = DeviceArray<float>::guarded(static_cast<std::size_t>(mp.total_rows));
    auto d_perm = DeviceArray<std::int32_t>::guarded(mp.perm.size());
    auto d_inv = DeviceArray<std::int32_t>::guarded(mp.inv_perm.size());
    auto d_vout = DeviceArray<float>::guarded(std::size_t(k_nv) * 48u);
    auto d_aout = DeviceArray<float>::guarded(std::size_t(k_na) * 64u);

    d_vid.upload(make_pattern(std::size_t(k_nv) * 48u, 0.11f, 0.2f));
    d_aud.upload(make_pattern(std::size_t(k_na) * 64u, 0.13f, -0.3f));
    std::vector<std::uint16_t> h_txt(std::size_t(k_nt) * 5120u, bf16::from_f32(0.25f));
    d_txt.upload(h_txt);
    std::vector<float> h_coords(coords.size() * 10u);
    std::memcpy(h_coords.data(), coords.data(), coords.size() * sizeof(m2::RopeCoord));
    d_coords.upload(h_coords);
    d_raw_t.upload(std::vector<float>(static_cast<std::size_t>(mp.total_rows), 0.7f));
    d_perm.upload(mp.perm);
    d_inv.upload(mp.inv_perm);

    m2::ForwardInput fwd{};
    fwd.video_rows_f32 = d_vid.get();
    fwd.audio_rows_f32 = d_aud.get();
    fwd.text_rows_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_txt.get());
    fwd.coords_f32 = d_coords.get();
    fwd.raw_t_f32 = d_raw_t.get();
    fwd.perm = d_perm.get();
    fwd.inv_perm = d_inv.get();
    fwd.video_out_f32 = d_vout.get();
    fwd.audio_out_f32 = d_aout.get();
    fwd.total_rows = mp.total_rows;
    fwd.valid_rows = mp.total_rows;
    fwd.main_video_rows = k_nv;
    fwd.sizes = mp.sizes;
    fwd.fps_mode = 25;
    fwd.sigma = 0.7f;

    fwd.skip_layer_mask = 0u;
    dit.forward(fwd, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto full_v = d_vout.download();

    dit.forward(fwd, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto full_v2 = d_vout.download();
    require(max_abs(full_v, full_v2) == 0.0, "cfg=1 + slg=0 graph replay must be bit-exact (max_abs == 0.0)");
    require(dit.graph_replays() == 1, "identical skip_layer_mask must hit CUDA graph cache");

    fwd.skip_layer_mask = std::uint64_t(1) << 1;
    dit.forward(fwd, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto slg_v = d_vout.download();
    require(dit.graph_captures() == 2, "skip_layer_mask change must miss graph cache and recapture");
    const double slg_rel = rel_l2(full_v, slg_v);
    require(slg_rel > 1e-3, "SLG skipping layer 1 must alter output (rel_l2=" + std::to_string(slg_rel) + ")");
    if (out_rel != nullptr) *out_rel = slg_rel;

    dit.release_all();
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  run_once(nullptr);
  CUDA_CHECK(cudaDeviceGraphMemTrim(0));
  VramScope vram;
  double slg_rel = 0.0;
  run_once(&slg_rel);
  CUDA_CHECK(cudaDeviceGraphMemTrim(0));
  vram.check_clean("dit_slg_skip_layer_mask_killproof");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy");
  std::printf("  [PASS] mini Dit SLG skip_layer_mask kill-proof (rel_l2=%.4f) + GraphKey parity + 0 B VRAM leak\n",
              slg_rel);
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("magi2_sampler_guidance", [] {
    test_euler_parity_and_dual_shift_convergence();
    test_conditioning_locks_denoise_dub_audio();
    test_dit_slg_skip_layer_mask_killproof();
  });
}

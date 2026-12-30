#include "common/l0_harness.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "models/common/sampler.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/sampling.h"
#include "models/magi2/schedule.h"
#include "nn/ctx.h"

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

  auto run_analytical = [&](model::Sampler sk, std::vector<float>& out_v, std::vector<float>& out_a) {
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
    run_analytical(model::Sampler::euler, got_v, got_a);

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

  for (model::Sampler sk : {model::Sampler::res_2s, model::Sampler::dpmpp_2m}) {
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
    req.sampler = model::Sampler::dpmpp_2m;
    req.cfg_scale = 2.0f;
    req.guidance.mode = model::CfgMode::zero_star;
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
    req.sampler = model::Sampler::res_2s;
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
    req.sampler = model::Sampler::euler;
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

  auto run_once = [&](std::optional<std::size_t> budget, bool use_graph, std::vector<float>& out_full,
                      std::vector<float>& out_slg, double* out_rel) {
    m2::Dit dit;
    m2::WeightLoadOptions lo{};
    lo.device = 0;
    lo.vram_budget_bytes = budget;
    lo.enable_tier1 = true;
    dit.load(ckpt, lo, prof, stream);
    dit.set_cuda_graph(use_graph ? plan::CudaGraph::on : plan::CudaGraph::off);
    if (budget.has_value() && *budget == 0u) {
      require(!dit.weights().stream_pieces().copies.empty(), "budget=0 must exercise streamed ring pieces");
    }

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
    out_full = d_vout.download();

    if (use_graph) {
      dit.forward(fwd, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto full_v2 = d_vout.download();
      require(max_abs(out_full, full_v2) == 0.0, "cfg=1 + slg=0 graph replay must be bit-exact (max_abs == 0.0)");
      require(dit.graph_replays() == 1, "identical skip_layer_mask must hit CUDA graph cache");
    }

    fwd.skip_layer_mask = std::uint64_t(1) << 1;
    dit.forward(fwd, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    out_slg = d_vout.download();
    if (use_graph) {
      require(dit.graph_captures() == 2, "skip_layer_mask change must miss graph cache and recapture");
    }
    const double slg_rel = rel_l2(out_full, out_slg);
    require(slg_rel > 1e-3, "SLG skipping layer 1 must alter output (rel_l2=" + std::to_string(slg_rel) + ")");

    if (!use_graph) {
      fwd.skip_layer_mask = std::uint64_t(1) << 0;
      dit.forward(fwd, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto slg0 = d_vout.download();
      require(rel_l2(out_full, slg0) > 1e-3, "streamed ring SLG skipping layer 0 must drain FIFO and alter output");
    }
    if (out_rel != nullptr) *out_rel = slg_rel;

    dit.release_all();
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  std::vector<float> warm_f, warm_s;
  run_once(std::nullopt, true, warm_f, warm_s, nullptr);
  run_once(std::size_t(0), false, warm_f, warm_s, nullptr);
  CUDA_CHECK(cudaDeviceGraphMemTrim(0));
  VramScope vram;
  std::vector<float> res_full, res_slg, ring_full, ring_slg;
  double slg_rel = 0.0;
  run_once(std::nullopt, true, res_full, res_slg, &slg_rel);
  run_once(std::size_t(0), false, ring_full, ring_slg, nullptr);
  require(rel_l2(res_full, ring_full) < 1e-5, "streamed ring full forward must match resident");
  require(rel_l2(res_slg, ring_slg) < 1e-5, "streamed ring SLG skip-drain must match resident SLG");
  CUDA_CHECK(cudaDeviceGraphMemTrim(0));
  vram.check_clean("dit_slg_skip_layer_mask_killproof");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy");
  std::printf(
      "  [PASS] mini Dit SLG skip_layer_mask kill-proof (rel_l2=%.4f) + GraphKey + streamed-ring FIFO drain + 0 B leak\n",
      slg_rel);
}

void test_ear_vae_encoder_and_ops_oracle() {
  auto stream = gpu::Stream::create(true);
  VramScope vram;

  {
    constexpr int k_samples = 131;
    constexpr int k_ch = 2;
    const auto h_planar = make_pattern(std::size_t(k_ch) * k_samples, 0.07f, 0.3f, 0.9f);
    std::vector<float> ref_inter(std::size_t(k_samples) * k_ch);
    for (int t = 0; t < k_samples; ++t) {
      for (int c = 0; c < k_ch; ++c) {
        ref_inter[std::size_t(t) * k_ch + std::size_t(c)] = h_planar[std::size_t(c) * k_samples + std::size_t(t)];
      }
    }
    auto d_in = DeviceArray<float>::guarded(h_planar.size());
    auto d_out = DeviceArray<float>::guarded(ref_inter.size());
    d_in.upload(h_planar);
    d_out.poison_nan();
    tela::magi2::ops::ear_planar_to_interleaved_f32(d_in.get(), d_out.get(), k_samples, k_ch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_out.download();
    require(max_abs(got, ref_inter) == 0.0, "ear_planar_to_interleaved_f32 bit-exact parity");
  }

  {
    constexpr int k_steps = 19;
    constexpr int k_dim = 64;
    const auto h_raw = make_pattern(std::size_t(k_steps) * 2u * k_dim, 0.11f, -0.4f, 1.5f);
    const auto h_mean = make_pattern(k_dim, 0.17f, 0.1f, 0.3f);
    std::vector<float> h_std(k_dim);
    for (int c = 0; c < k_dim; ++c) h_std[std::size_t(c)] = 0.5f + 0.25f * std::cos(float(c) * 0.2f);
    std::vector<float> ref_norm(std::size_t(k_steps) * k_dim);
    for (int t = 0; t < k_steps; ++t) {
      for (int c = 0; c < k_dim; ++c) {
        const double v = static_cast<double>(h_raw[std::size_t(t) * 2u * k_dim + std::size_t(c)]);
        const double m = static_cast<double>(h_mean[std::size_t(c)]);
        const double s = static_cast<double>(h_std[std::size_t(c)]);
        ref_norm[std::size_t(t) * k_dim + std::size_t(c)] = static_cast<float>((v - m) / s);
      }
    }
    auto d_raw = DeviceArray<float>::guarded(h_raw.size());
    auto d_mean = DeviceArray<float>::guarded(k_dim);
    auto d_std = DeviceArray<float>::guarded(k_dim);
    auto d_out = DeviceArray<float>::guarded(ref_norm.size());
    d_raw.upload(h_raw);
    d_mean.upload(h_mean);
    d_std.upload(h_std);
    d_out.poison_nan();
    tela::magi2::ops::ear_norm_first_half_f32(d_raw.get(), d_mean.get(), d_std.get(), d_out.get(), k_steps, k_dim,
                                              stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_out.download();
    require(max_abs(got, ref_norm) < 1e-6, "ear_norm_first_half_f32 FP64 oracle parity");
  }

  {
    const check::ScratchDir tmp("magi2_ear_enc");
    const fs::path ckpt = tmp.dir / "mini_ear_enc.safetensors";
    const fs::path stats_path = tmp.dir / "mini_ear_stats.safetensors";

    constexpr int k_dim = 64;
    constexpr int k_ff = 64;
    constexpr std::array<int, 6> k_widths = {4, 4, 6, 8, 10, 12};
    constexpr std::array<int, 5> k_strides = {2, 2, 2, 2, 2};
    constexpr std::array<int, 3> k_dils = {1, 3, 9};

    std::vector<std::vector<std::byte>> bufs;
    std::vector<std::pair<std::string, TensorView>> views;
    std::vector<std::pair<std::string, std::vector<float>>> weight_map;
    auto add_f32 = [&](const std::string& name, std::vector<std::int64_t> sh, float scale, float phase) {
      std::size_t n = 1;
      for (auto d : sh) n *= static_cast<std::size_t>(d);
      bufs.emplace_back(n * sizeof(float));
      auto* p = reinterpret_cast<float*>(bufs.back().data());
      std::vector<float> vals(n);
      for (std::size_t i = 0; i < n; ++i) {
        const float v = scale * std::sin(float((i + 1u) % 101u) * 0.13f + phase);
        p[i] = v;
        vals[i] = v;
      }
      views.push_back({name, TensorView{Dtype::f32, std::move(sh), bufs.back().data(), bufs.back().size()}});
      weight_map.push_back({name, std::move(vals)});
    };
    auto get_w = [&](const std::string& name) -> const std::vector<float>& {
      for (const auto& [k, v] : weight_map) {
        if (k == name) return v;
      }
      throw std::runtime_error("missing weight " + name);
    };
    auto add_snake = [&](const std::string& prefix, int ch, float ph) {
      add_f32(prefix + ".alpha", {ch}, 0.2f, ph);
      add_f32(prefix + ".beta", {ch}, 0.2f, ph + 0.5f);
    };
    auto add_conv = [&](const std::string& prefix, int d0, int d1, int taps, bool has_bias, float ph) {
      add_f32(prefix + ".weight", {d0, d1, taps}, 0.05f, ph);
      if (has_bias) add_f32(prefix + ".bias", {d0}, 0.01f, ph + 0.3f);
    };
    auto add_conv_t = [&](const std::string& prefix, int in_c, int out_c, int taps, float ph) {
      add_f32(prefix + ".weight", {in_c, out_c, taps}, 0.05f, ph);
      add_f32(prefix + ".bias", {out_c}, 0.01f, ph + 0.3f);
    };

    for (int l = 0; l < 1; ++l) {
      const std::string lp = "transformers.layers." + std::to_string(l) + ".";
      add_f32(lp + "pre_norm.gamma", {k_dim}, 1.0f, 0.1f);
      add_f32(lp + "self_attn.to_qkv.weight", {3 * k_dim, k_dim}, 0.04f, 0.2f);
      add_f32(lp + "self_attn.to_out.weight", {k_dim, k_dim}, 0.04f, 0.3f);
      add_f32(lp + "ff_norm.gamma", {k_dim}, 1.0f, 0.4f);
      add_f32(lp + "ff.ff.0.proj.weight", {2 * k_ff, k_dim}, 0.04f, 0.5f);
      add_f32(lp + "ff.ff.0.proj.bias", {2 * k_ff}, 0.01f, 0.6f);
      add_f32(lp + "ff.ff.2.weight", {k_dim, k_ff}, 0.04f, 0.7f);
      add_f32(lp + "ff.ff.2.bias", {k_dim}, 0.01f, 0.8f);
    }
    add_conv("decoder.layers.0", k_widths[5], k_dim, 7, true, 1.0f);
    for (int b = 0; b < 5; ++b) {
      const std::string bp = "decoder.layers." + std::to_string(b + 1) + ".layers.";
      const int in_c = k_widths[static_cast<std::size_t>(5 - b)];
      const int out_c = k_widths[static_cast<std::size_t>(4 - b)];
      const int st = k_strides[static_cast<std::size_t>(b)];
      add_snake(bp + "0", in_c, 2.0f + float(b));
      add_conv_t(bp + "1", in_c, out_c, 2 * st, 2.5f + float(b));
      for (int u = 0; u < 3; ++u) {
        const std::string up = bp + std::to_string(2 + u) + ".layers.";
        add_snake(up + "0", out_c, 3.0f + float(b * 3 + u));
        add_conv(up + "1", out_c, out_c, 7, true, 3.3f + float(b * 3 + u));
        add_conv(up + "3", out_c, out_c, 1, true, 3.6f + float(b * 3 + u));
      }
    }
    add_snake("decoder.layers.6", k_widths[0], 4.0f);
    add_conv("decoder.layers.7", 2, k_widths[0], 7, false, 4.5f);

    add_conv("encoder.layers.0", k_widths[0], 2, 7, true, 5.0f);
    for (int b = 0; b < 5; ++b) {
      const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.";
      const int in_c = k_widths[static_cast<std::size_t>(b)];
      const int out_c = k_widths[static_cast<std::size_t>(b + 1)];
      const int st = k_strides[static_cast<std::size_t>(4 - b)];
      for (int u = 0; u < 3; ++u) {
        const std::string up = bp + std::to_string(u) + ".layers.";
        add_snake(up + "0", in_c, 6.0f + float(b * 3 + u));
        add_conv(up + "1", in_c, in_c, 7, true, 6.3f + float(b * 3 + u));
        add_conv(up + "3", in_c, in_c, 1, true, 6.6f + float(b * 3 + u));
      }
      add_snake(bp + "3", in_c, 7.0f + float(b));
      add_conv(bp + "4", out_c, in_c, 2 * st, true, 7.5f + float(b));
    }
    add_snake("encoder.layers.6", k_widths[5], 8.0f);
    add_conv("encoder.layers.7", 2 * k_dim, k_widths[5], 3, true, 8.5f);
    write_safetensors(ckpt, views);

    std::vector<float> h_mean(k_dim), h_std(k_dim);
    for (int c = 0; c < k_dim; ++c) {
      h_mean[std::size_t(c)] = 0.05f * std::sin(float(c) * 0.3f);
      h_std[std::size_t(c)] = 0.8f + 0.1f * std::cos(float(c) * 0.2f);
    }
    const std::array<std::pair<std::string, TensorView>, 2> sviews = {{
        {"mean", TensorView{Dtype::f32, {k_dim}, reinterpret_cast<const std::byte*>(h_mean.data()),
                            h_mean.size() * sizeof(float)}},
        {"std", TensorView{Dtype::f32, {k_dim}, reinterpret_cast<const std::byte*>(h_std.data()),
                           h_std.size() * sizeof(float)}},
    }};
    write_safetensors(stats_path, sviews);

    auto dec_only = tela::magi2::AudioVae::load(ckpt, stats_path, stream, false);
    require(!dec_only->has_encoder(), "load_encoder=false must not map encoder weights");
    const std::size_t dec_bytes = dec_only->vram_bytes();
    dec_only->free_vram(stream);
    dec_only.reset();

    auto full_vae = tela::magi2::AudioVae::load(ckpt, stats_path, stream, true);
    require(full_vae->has_encoder(), "load_encoder=true must map encoder weights");
    require(full_vae->vram_bytes() > dec_bytes, "load_encoder=true VRAM must exceed decode-only VRAM");

    constexpr int k_steps = 3;
    const int total_samples = full_vae->config().output_samples(k_steps);
    require(total_samples == k_steps * 32, "mini hop length 32");
    const auto h_pcm_planar = make_pattern(std::size_t(2) * total_samples, 0.09f, 0.15f, 0.4f);

    auto d_pcm = DeviceArray<float>::guarded(h_pcm_planar.size());
    auto d_lat = DeviceArray<float>::guarded(std::size_t(k_steps) * k_dim);
    d_pcm.upload(h_pcm_planar);
    d_lat.poison_nan();

    const std::size_t ws_bytes = full_vae->encode_scratch_bytes(k_steps);
    Arena ws_arena;
    ws_arena.resize(ws_bytes);
    nn::Ctx actx = nn::Ctx::over(ws_arena.at(0), ws_bytes, stream);
    full_vae->encode(actx, d_pcm.get(), k_steps, d_lat.get(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_lat = d_lat.download();
    ws_arena.release();
    full_vae->free_vram(stream);
    full_vae.reset();

    auto snake_f64 = [](const std::vector<double>& x, const std::vector<float>& a, const std::vector<float>& b,
                        int len, int ch) {
      std::vector<double> y(x.size());
      for (int t = 0; t < len; ++t) {
        for (int c = 0; c < ch; ++c) {
          const double v = x[std::size_t(t) * ch + std::size_t(c)];
          const double s = std::sin(v * std::exp(static_cast<double>(a[std::size_t(c)])));
          const double inv_b = 1.0 / (std::exp(static_cast<double>(b[std::size_t(c)])) + 1e-9);
          y[std::size_t(t) * ch + std::size_t(c)] = v + inv_b * s * s;
        }
      }
      return y;
    };
    auto conv1d_f64 = [](const std::vector<double>& x, const std::vector<float>& w, const std::vector<float>& b,
                         int in_len, int in_c, int out_c, int k, int stride, int dil, int pad) {
      const int out_len = (in_len + 2 * pad - dil * (k - 1) - 1) / stride + 1;
      std::vector<double> y(std::size_t(out_len) * out_c, 0.0);
      for (int ot = 0; ot < out_len; ++ot) {
        for (int oc = 0; oc < out_c; ++oc) {
          double acc = static_cast<double>(b[std::size_t(oc)]);
          for (int tap = 0; tap < k; ++tap) {
            const int it = ot * stride + tap * dil - pad;
            if (it < 0 || it >= in_len) continue;
            for (int ic = 0; ic < in_c; ++ic) {
              acc += x[std::size_t(it) * in_c + std::size_t(ic)] *
                     static_cast<double>(w[(std::size_t(oc) * in_c + std::size_t(ic)) * k + std::size_t(tap)]);
            }
          }
          y[std::size_t(ot) * out_c + std::size_t(oc)] = acc;
        }
      }
      return y;
    };

    std::vector<double> x(std::size_t(total_samples) * 2u);
    for (int t = 0; t < total_samples; ++t) {
      x[std::size_t(t) * 2u + 0u] = h_pcm_planar[std::size_t(t)];
      x[std::size_t(t) * 2u + 1u] = h_pcm_planar[std::size_t(total_samples) + std::size_t(t)];
    }
    int cur_len = total_samples;
    x = conv1d_f64(x, get_w("encoder.layers.0.weight"), get_w("encoder.layers.0.bias"), cur_len, 2, k_widths[0], 7, 1,
                   1, 3);
    for (int b = 0; b < 5; ++b) {
      const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.";
      const int in_c = k_widths[static_cast<std::size_t>(b)];
      const int out_c = k_widths[static_cast<std::size_t>(b + 1)];
      const int st = k_strides[static_cast<std::size_t>(4 - b)];
      const int pad = (st + 1) / 2;
      for (int u = 0; u < 3; ++u) {
        const std::string up = bp + std::to_string(u) + ".layers.";
        const int dil = k_dils[static_cast<std::size_t>(u)];
        auto h = snake_f64(x, get_w(up + "0.alpha"), get_w(up + "0.beta"), cur_len, in_c);
        h = conv1d_f64(h, get_w(up + "1.weight"), get_w(up + "1.bias"), cur_len, in_c, in_c, 7, 1, dil, 3 * dil);
        h = snake_f64(h, get_w(up + "0.alpha"), get_w(up + "0.beta"), cur_len, in_c);
        h = conv1d_f64(h, get_w(up + "3.weight"), get_w(up + "3.bias"), cur_len, in_c, in_c, 1, 1, 1, 0);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += h[i];
      }
      x = snake_f64(x, get_w(bp + "3.alpha"), get_w(bp + "3.beta"), cur_len, in_c);
      x = conv1d_f64(x, get_w(bp + "4.weight"), get_w(bp + "4.bias"), cur_len, in_c, out_c, 2 * st, st, 1, pad);
      cur_len /= st;
    }
    x = snake_f64(x, get_w("encoder.layers.6.alpha"), get_w("encoder.layers.6.beta"), cur_len, k_widths[5]);
    x = conv1d_f64(x, get_w("encoder.layers.7.weight"), get_w("encoder.layers.7.bias"), cur_len, k_widths[5],
                   2 * k_dim, 3, 1, 1, 1);
    std::vector<float> ref_lat(std::size_t(k_steps) * k_dim);
    for (int t = 0; t < k_steps; ++t) {
      for (int c = 0; c < k_dim; ++c) {
        ref_lat[std::size_t(t) * k_dim + std::size_t(c)] = static_cast<float>(
            (x[std::size_t(t) * 2u * k_dim + std::size_t(c)] - static_cast<double>(h_mean[std::size_t(c)])) /
            static_cast<double>(h_std[std::size_t(c)]));
      }
    }
    for (float v : got_lat) require(std::isfinite(v), "AudioVae::encode output must be finite");
    const double r = rel_l2(got_lat, ref_lat);
    const double m = max_abs(got_lat, ref_lat);
    require(r < 5e-3 && m < 1e-2, "AudioVae::encode FP64 oracle parity (rel_l2=" + std::to_string(r) +
                                      " max_abs=" + std::to_string(m) + ")");
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("ear_vae_encoder_and_ops_oracle");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy");
  std::printf("  [PASS] AudioVae::encode + load_encoder gate + ear_planar_to_interleaved/ear_norm_first_half FP64 oracle\n");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("magi2_sampler_guidance", [] {
    test_euler_parity_and_dual_shift_convergence();
    test_conditioning_locks_denoise_dub_audio();
    test_dit_slg_skip_layer_mask_killproof();
    test_ear_vae_encoder_and_ops_oracle();
  });
}

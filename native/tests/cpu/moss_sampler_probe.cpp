// MOSS flow-match sampling pipeline gate.
//
// Legs:
//   A (hermetic CPU): FlowMatchSchedule against locally-computed golden sigma/timestep
//     sequences (steps 4/8/20; generator mirrors the reference MOSS pipeline source
//     :271-287 plus the official diffusers parent scheduler)
//     plus structural invariants (monotone descent, dedup, terminal 0, [n] timesteps) and the
//     reference guard's ValueError transcription (:272-273).
//   B (hermetic GPU): synthetic mini-checkpoint end-to-end sampling smoke -- single-step shape/
//     finiteness of the velocity field via the StepTrace hook, small-step latent energy sanity,
//     seed determinism, cfg_combine/euler_step kernel identities against hand-computed fp32,
//     and validation-guard negatives mirroring :369-378. DiT numeric fidelity itself is S1's
//     contract (moss_dit_probe); this leg only verifies the LOOP composition.
#include "check.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/kernels/ops.h"
#include "models/moss/pipeline.h"
#include "models/moss/scheduler.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

float to_f32(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }
__nv_bfloat16 to_bf(float v) noexcept { return __float2bfloat16(v); }

struct Rng {
  std::mt19937_64 eng{0xC0FFEE'2D2Dull};
  float uniform(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(eng);
  }
  float unit_bf() { return to_f32(to_bf(uniform(-1.0f, 1.0f))); }
};

struct DevBuf {
  void* ptr = nullptr;
  void alloc(std::size_t bytes) { CUDA_OK(cudaMalloc(&ptr, bytes)); }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
  ~DevBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
};

template <class T>
void upload(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  CUDA_OK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}
template <class T>
std::vector<T> download(const T* src, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_OK(cudaMemcpyAsync(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_OK(cudaStreamSynchronize(stream));
  return out;
}

void expect_throw(const char* what, auto&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check::require(threw, std::string("expected invalid_argument from ") + what);
}

// ---- Leg A: scheduler ----------------------------------------------------------------------

// Golden sequences below were produced by a local pure-math generator that transcribes the
// MOSS snap pipeline 1:1 (grid -> bisect-left searchsorted -> nearest-of-two with <= picks
// lower -> unique_consecutive keep-first -> fp32(t*1000) timesteps -> terminal 0). Values are
// the exact fp32 bit patterns printed at full precision; regenerable on demand by rerunning
// the reference stack at those settings.
struct GoldenCase {
  int steps;
  std::vector<float> sigmas;    // step_count()+1 entries, trailing 0 included
  std::vector<float> timesteps; // step_count entries
};

const GoldenCase k_goldens[] = {
    {4, {1.0f, 0.910000026f, 0.717000008f, 0.0240000002f, 0.0f},
        {1000.0f, 910.0f, 717.0f, 24.0f}},
    {8, {1.0f, 0.967999995f, 0.925999999f, 0.870999992f, 0.791000009f, 0.671000004f, 0.463f,
         0.0240000002f, 0.0f},
        {1000.0f, 968.0f, 926.0f, 871.0f, 791.0f, 671.0f, 463.0f, 24.0f}},
    {20, {1.0f, 0.989000022f, 0.976999998f, 0.963999987f, 0.949999988f, 0.934000015f, 0.916000009f,
          0.896000028f, 0.874000013f, 0.848999977f, 0.819999993f, 0.786000013f, 0.746999979f,
          0.700999975f, 0.644999981f, 0.577000022f, 0.492000014f, 0.381000012f, 0.232999995f,
          0.0240000002f, 0.0f},
         {1000.0f, 989.0f, 977.0f, 964.0f, 950.0f, 934.0f, 916.0f, 896.0f, 874.0f, 849.0f, 820.0f,
          786.0f, 747.0f, 701.0f, 645.0f, 577.0f, 492.0f, 381.0f, 233.0f, 24.0f}},
};

void run_scheduler_leg() {
  moss::FlowMatchScheduleConfig cfg{};  // released defaults: total=1000 shift=5 training_shift=1
  for (const GoldenCase& g : k_goldens) {
    moss::FlowMatchSchedule s;
    s.set_timesteps(g.steps, cfg);
    check::require(s.step_count() == g.timesteps.size(), "step_count mismatch vs golden");
    // Exact fp32-grid equality: the transcription is deterministic and both sides sit on the
    // same rounded values -- tolerance-free comparison by design.
    for (std::size_t i = 0; i < s.sigmas().size(); ++i)
      check::require(s.sigmas()[i] == g.sigmas[i], "sigma golden mismatch at index " + std::to_string(i));
    for (std::size_t i = 0; i < s.timesteps().size(); ++i)
      check::require(s.timesteps()[i] == g.timesteps[i], "timestep golden mismatch at index " +
                                                              std::to_string(i));
    // Structural invariants that must hold regardless of grid details.
    const auto& sig = s.sigmas();
    check::require(sig.front() == 1.0f, "first sigma must be exactly 1");
    check::require(sig.back() == 0.0f && sig.size() == s.step_count() + 1, "terminal sigma layout");
    for (std::size_t i = 1; i < sig.size(); ++i) check::require(sig[i] <= sig[i - 1], "sigma descent broken");
    for (std::size_t i = 0; i + 1 < sig.size(); ++i)
      check::require(sig[i] != sig[i + 1], "adjacent duplicate survived unique_consecutive");
    for (std::size_t i = 0; i < s.step_count(); ++i)
      check::require(s.euler_delta(i) < 0.0, "euler delta must be negative across the whole grid");
    // Anti-double-shift fingerprint (:285-287): with shift=5 snap targets live on the
    // training_shift=1 identity grid; a second shift would push interior values far off it.
    check::require(std::fabs(double(sig[1]) - 1.0) < 0.2, "grid left the expected band (double-shift?)");
    std::printf("[sched] steps=%d -> %zu steps, first=%.6f penultimate=%.6f\n", g.steps, s.step_count(),
                double(sig[0]), double(sig[sig.size() - 2]));
  }
  // Guard transcription (:272-273).
  moss::FlowMatchSchedule bad;
  expect_throw("steps=0", [&] { bad.set_timesteps(0, cfg); });
  auto neg = cfg;
  neg.shift = 0.0f;
  expect_throw("shift=0", [&] { bad.set_timesteps(4, neg); });
  neg = cfg;
  neg.training_shift = -1.0f;
  expect_throw("training_shift<0", [&] { bad.set_timesteps(4, neg); });
  // Single-step degenerate grid: torch.linspace(1, lower, 1) yields tensor([lower]) (ATen
  // returns the END value when steps==1). The shift map g(v)=5v/(1+4v) then moves that to
  // g(lower) ~= 0.0244, which snaps back onto the identity training grid at its second entry
  // (~0.0244). Net effect: a 1-step run integrates over [~0.024, 0], NOT over [1, 0].
  moss::FlowMatchSchedule one;
  one.set_timesteps(1, cfg);
  const float lo = 5.0f / static_cast<float>(cfg.num_train_timesteps + 5.0f - 1.0f);
  const float g_lo = 5.0f * lo / (1.0f + 4.0f * lo);  // grid() applied to the linspace endpoint
  std::printf("[sched] steps=1 -> sig0=%.9g (g(lower)=%.9g)\n", double(one.sigma(0)), double(g_lo));
  check::require(one.step_count() == 1 && one.sigma(1) == 0.0 && one.sigma(0) > 0.0,
                 "single-step schedule shape");
  check::require(std::fabs(double(one.sigma(0)) - double(g_lo)) < 2e-3,
                 "single-step sigma must sit on a training-grid neighbour of g(lower)");
}

// ---- Leg B helpers: mini checkpoint (same contract as moss_dit_probe S1) -------------------

struct MiniArch {
  int dim = 256, ffn = 512, heads = 2, layers = 3, text_dim = 128, freq_dim = 16, latent = 64;
  constexpr int head_dim() const { return dim / heads; }
};

struct Spec {
  std::string key;
  std::vector<std::int64_t> shape;
  Dtype dtype = Dtype::bf16;
};

std::vector<Spec> gen_mini_specs(const MiniArch& a) {
  const int d = a.dim, f = a.ffn, hd = a.head_dim();
  std::vector<Spec> specs;
  specs.push_back({"video_embedder.weight", {d, a.latent}});
  specs.push_back({"video_embedder.bias", {d}});
  specs.push_back({"text_embedder.proj.weight", {d, a.text_dim}});
  specs.push_back({"text_embedder.proj.bias", {d}});
  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    for (const auto& [suffix, shape] : std::vector<std::pair<std::string, std::vector<std::int64_t>>>{
             {p + "norm1.weight", {d}},       {p + "norm2.weight", {d}},
             {p + "q_norm.weight", {hd}},     {p + "k_norm.weight", {hd}},
             {p + "qkv.weight", {3 * d, d}},  {p + "qkv.bias", {3 * d}},
             {p + "proj.weight", {d, d}},     {p + "proj.bias", {d}},
             {p + "ffn_gate.weight", {f, d}}, {p + "ffn_gate.bias", {f}},
             {p + "ffn_up.weight", {f, d}},   {p + "ffn_up.bias", {f}},
             {p + "ffn_down.weight", {d, f}}, {p + "ffn_down.bias", {d}}}) {  // down maps f->d
      specs.push_back({suffix, shape});
    }
  }
  specs.push_back({"time_embedding.0.weight", {d, a.freq_dim}});
  specs.push_back({"time_embedding.0.bias", {d}});
  specs.push_back({"time_embedding.2.weight", {d, d}});
  specs.push_back({"time_embedding.2.bias", {d}});
  specs.push_back({"shared_block_modulation.weight", {6 * d, d}});
  specs.push_back({"shared_block_modulation.bias", {6 * d}});
  for (int i = 0; i < a.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    for (const auto& [suffix, shape] : std::vector<std::pair<std::string, std::vector<std::int64_t>>>{
             {p + "norm1.weight", {d}},               {p + "norm2.weight", {d}},
             {p + "q_norm.weight", {hd}},             {p + "k_norm.weight", {hd}},
             {p + "proj.q.weight", {d, d}},           {p + "proj.k.weight", {d, d}},
             {p + "proj.v.weight", {d, d}},           {p + "proj.o.weight", {d, d}},
             {p + "proj.ffn_up_gate.weight", {2 * f, d}}, {p + "proj.ffn_down.weight", {d, f}}}) {
      specs.push_back({suffix, shape});
    }
  }
  specs.push_back({"final_norm_video.weight", {d}});
  specs.push_back({"final_linear_video.weight", {a.latent, d}});
  specs.push_back({"video_head_modulation.weight", {2 * d, d}});
  specs.push_back({"video_head_modulation.bias", {2 * d}});
  specs.push_back({"rope.bands", {hd / 8}, Dtype::f32});
  return specs;
}

void emit_checkpoint(const fs::path& file, const std::vector<Spec>& specs) {
  Rng rng;
  std::vector<std::pair<std::string, TensorView>> views;
  std::vector<std::vector<unsigned short>> storage_bf;
  std::vector<std::vector<float>> storage_f32;
  for (const Spec& s : specs) {
    std::size_t n = 1;
    for (auto dim : s.shape) n *= std::size_t(dim);
    if (s.dtype == Dtype::bf16) {
      storage_bf.emplace_back(n);
      auto& buf = storage_bf.back();
      const bool vec_weight = s.shape.size() == 1 && s.key.find("weight") != std::string::npos;
      for (std::size_t i = 0; i < n; ++i) {
        __nv_bfloat16 v = vec_weight ? to_bf(1.0f + 0.1f * rng.uniform(-1, 1)) : to_bf(rng.unit_bf());
        buf[i] = static_cast<__nv_bfloat16_raw>(v).x;
      }
      views.push_back({s.key, TensorView{Dtype::bf16, s.shape, reinterpret_cast<const std::byte*>(buf.data()),
                                         n * sizeof(__nv_bfloat16), 0}});
    } else {
      storage_f32.emplace_back(n);
      auto& buf = storage_f32.back();
      const std::vector<float> derived = moss::rope_bands_f32(int(s.shape[0]), 10000.0);
      for (std::size_t i = 0; i < n; ++i) buf[i] = derived[i];
      views.push_back({s.key, TensorView{Dtype::f32, s.shape, reinterpret_cast<const std::byte*>(buf.data()),
                                         n * sizeof(float), 0}});
    }
  }
  write_safetensors(file, views);
}

// ---- Leg B: sampling-loop composition smoke -------------------------------------------------

void run_sampler_leg(cudaStream_t stream, const fs::path& dir) {
  const MiniArch a;
  emit_checkpoint(dir / "mini.safetensors", gen_mini_specs(a));
  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{\n  \"_class_name\": \"MOSSImageTransformer\",\n  \"dim\": " << a.dim << ",\n  \"ffn_dim\": "
        << a.ffn << ",\n  \"freq_dim\": " << a.freq_dim << ",\n  \"latent_channels\": " << a.latent
        << ",\n  \"num_heads\": " << a.heads << ",\n  \"num_layers\": " << a.layers
        << ",\n  \"rope_base\": 10000.0,\n  \"text_dim\": " << a.text_dim << "\n}\n";
  }
  const auto st_shared = std::make_shared<Safetensors>(dir / "mini.safetensors");
  auto arch = moss::probe_arch(*st_shared);
  check::require(arch.has_value(), "probe_arch failed on mini sampler checkpoint");
  moss::MossDit dit;
  dit.load(st_shared, *arch, 0, stream);

  constexpr int k_H = 2, k_W = 2;                    // token grid (video H/W already latent-scale)
  const int n_tok = k_H * k_W;
  const int S = 4;
  const int td = a.text_dim, lc = a.latent;
  const std::size_t z_count = std::size_t(lc) * n_tok;

  Rng rng;
  std::vector<__nv_bfloat16> ctx_pos(std::size_t(S) * td), ctx_neg(std::size_t(S) * td);
  for (auto& v : ctx_pos) v = to_bf(rng.unit_bf());
  for (auto& v : ctx_neg) v = to_bf(rng.unit_bf());
  DevBuf ctx_pos_dev, ctx_neg_dev;
  ctx_pos_dev.alloc(ctx_pos.size() * sizeof(__nv_bfloat16));
  ctx_neg_dev.alloc(ctx_neg.size() * sizeof(__nv_bfloat16));
  upload(ctx_pos_dev.as<__nv_bfloat16>(), ctx_pos, stream);
  upload(ctx_neg_dev.as<__nv_bfloat16>(), ctx_neg, stream);

  constexpr std::size_t k_scratch_bytes = 96ull << 20;
  DevBuf scratch_dev;
  scratch_dev.alloc(k_scratch_bytes);
  nn::Ctx c = nn::Ctx::over(scratch_dev.ptr, k_scratch_bytes, stream);

  moss::SampleRequest req;
  req.height = k_H * moss::k_spatial_multiple;  // pipeline divides by 16 -> token grid k_H x k_W
  req.width = k_W * moss::k_spatial_multiple;
  req.steps = 4;
  req.guidance_scale = moss::k_guidance_scale;
  req.seed = 7;
  req.uncond_skip_layers = {1};  // released default is layer 22; mini has 3 blocks -> middle one

  // StepTrace hook: capture the first-step velocity fields and verify loop glue --
  // z_next must equal z0 + delta*combine(pos, neg) with hand fp32 arithmetic.
  struct Captured {
    bool seen = false;
    double timestep = 0;
    std::vector<float> z0, v_pos, v_neg;
  } cap;
  moss::StepTrace trace = [&](int step_index, double ts, const float* z_dev, const float* vp,
                              const float* vn, std::size_t n) {
    if (cap.seen || step_index != 0) return;
    cap.seen = true;
    cap.timestep = ts;
    cap.z0 = download(z_dev, n, stream);
    cap.v_pos = download(vp, n, stream);
    cap.v_neg = download(vn, n, stream);
  };

  moss::SampleResult res =
      moss::sample_moss(c, dit, req, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                        {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, trace);

  // Single-step vout shape/finiteness via captured velocities (:413 field contract).
  check::require(cap.seen, "trace hook never fired");
  check::require(res.executed_steps == 4, std::to_string(res.executed_steps) + ": expected 4 executed steps");
  for (std::size_t i = 0; i < cap.v_pos.size(); ++i) {
    check::require(std::isfinite(cap.v_pos[i]), "v_pos non-finite at " + std::to_string(i));
    check::require(std::isfinite(cap.v_neg[i]), "v_neg non-finite at " + std::to_string(i));
  }
  // Loop-glue identity, end to end: capture the first step's fields of a full run, then a
  // separate steps=1 run with the SAME seed must satisfy z_final = z0 + dt*combine(pos,neg)
  // with dt read back from the scheduler itself -- verifying philox fill -> head legs ->
  // cfg_combine -> euler_step composition without leaning on any external reference run.
  // NOTE: steps=1 dt is NOT -1: torch.linspace(...,1) returns [lower], so the single sigma
  // sits near the lattice bottom and dt = -sigma[0] (see Leg A single-step diagnostics).
  {
    moss::FlowMatchSchedule sched1;
    sched1.set_timesteps(1, {});
    const float dt1 = static_cast<float>(sched1.euler_delta(0));
    moss::SampleRequest req1 = req;
    req1.steps = 1;
    Captured cap1;
    moss::StepTrace trace1 = [&](int step_index, double ts, const float* z_dev, const float* vp,
                                 const float* vn, std::size_t n) {
      if (step_index != 0) return;
      cap1.seen = true;
      cap1.z0 = download(z_dev, n, stream);
      cap1.v_pos = download(vp, n, stream);
      if (vn) cap1.v_neg = download(vn, n, stream);
    };
    moss::SampleResult res1 =
        moss::sample_moss(c, dit, req1, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                          {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, trace1);
    check::require(cap1.seen && res1.executed_steps == 1, "single-step run contract broken");
    // sched1.sigmas() carries the terminal 0 (full grid); sigmas_used records only walked entries.
    check::require(sched1.sigma(0) > 0.0 && sched1.sigma(1) == 0.0 && res1.sigmas_used.size() == 1 &&
                       res1.sigmas_used[0] == double(sched1.sigma(0)),
                   "single-step sigma bookkeeping mismatch");
    for (std::size_t i = 0; i < z_count; ++i) {
      const float combined = cap1.v_neg[i] + req1.guidance_scale * (cap1.v_pos[i] - cap1.v_neg[i]);
      const float expect = cap1.z0[i] + dt1 * combined;
      const double denom = std::fabs(double(expect));
      const double rel = std::fabs(double(res1.latents_chw_f32[i]) - double(expect)) /
                         (denom > 1e-6 ? denom : 1e-6);
      check::require(rel < 1e-5, "steps=1 loop glue diverges at element " + std::to_string(i));
    }
    std::printf("[smoke] steps=1 loop-glue identity verified (%zu elements)\n", z_count);
  }

  // Latent energy sanity after the full run (small-step smoke). NOTE: the synthetic mini
  // checkpoint carries UNTRAINED random weights, so the learned-velocity drift bound does not
  // apply -- an untrained DiT emits arbitrary-magnitude fields and Euler integration amplifies
  // them across steps (observed rms growth ~O(1) -> O(1e3) over 4 tiny steps is expected).
  // The S2 contract here is therefore: (a) every latent stays FINITE through the whole run,
  // (b) same-seed reruns are bitwise identical below, (c) the single-step run above pins the
  // numeric composition exactly via the hand-computed glue identity. Energy-distribution
  // plausibility on REAL weights belongs to the S3 end-to-end gate.
  double sum = 0, sq = 0;
  for (float v : res.latents_chw_f32) {
    check::require(std::isfinite(v), "latent non-finite");
    sum += v;
    sq += double(v) * v;
  }
  const double mean = sum / double(z_count);
  const double rms = std::sqrt(sq / double(z_count));
  const double vrms = std::sqrt([&] {
    double s2 = 0;
    for (float v : cap.v_pos) s2 += double(v) * v;
    return s2 / double(z_count);
  }());
  std::printf("[smoke] latents: mean=%.4f rms=%.4f | first-step v_pos rms=%.4f (untrained weights)\n", mean,
              rms, vrms);
  check::require(rms > 0.0, "degenerate all-zero latents");

  // Determinism: identical seed must reproduce bitwise.
  moss::SampleRequest req2 = req;
  moss::SampleResult res2 =
      moss::sample_moss(c, dit, req2, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                        {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, {});
  check::require(res2.latents_chw_f32 == res.latents_chw_f32, "same-seed sampling not bitwise deterministic");
  // Different seed must diverge (guards against accidentally-constant latents).
  moss::SampleRequest req3 = req;
  req3.seed = 8;
  moss::SampleResult res3 =
      moss::sample_moss(c, dit, req3, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                        {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, {});
  bool any_diff = false;
  for (std::size_t i = 0; i < z_count; ++i)
    any_diff = any_diff || res3.latents_chw_f32[i] != res.latents_chw_f32[i];
  check::require(any_diff, "different seeds produced identical latents");

  // Kernel identities against hand fp32 arithmetic on synthetic vectors.
  {
    DevBuf za, vb, outb;
    za.alloc(4 * sizeof(float));
    vb.alloc(4 * sizeof(float));
    outb.alloc(4 * sizeof(float));
    const float z_in[4] = {1.5f, -2.25f, 0.0f, 7.0f};
    const float v_in[4] = {0.5f, -0.25f, 4.0f, -1.0f};
    upload(za.as<float>(), std::vector<float>(z_in, z_in + 4), stream);
    upload(vb.as<float>(), std::vector<float>(v_in, v_in + 4), stream);
    moss::ops::euler_step_f32(za.as<float>(), vb.as<float>(), -0.5f, 4, false, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto z_out = download(za.as<float>(), 4, stream);
    const float expect[4] = {1.5f - 0.25f, -2.25f + 0.125f, 0.0f - 2.0f, 7.0f + 0.5f};
    for (int i = 0; i < 4; ++i)
      check::require(z_out[i] == expect[i], "euler_step elementwise mismatch at " + std::to_string(i));

    const float pos[4] = {1.0f, -3.0f, 0.25f, 12.5f};
    const float neg[4] = {-0.5f, 2.0f, -0.75f, 4.0f};
    DevBuf pa, na, oc;
    pa.alloc(4 * sizeof(float));
    na.alloc(4 * sizeof(float));
    oc.alloc(4 * sizeof(float));
    upload(pa.as<float>(), std::vector<float>(pos, pos + 4), stream);
    upload(na.as<float>(), std::vector<float>(neg, neg + 4), stream);
    moss::ops::cfg_combine_f32(oc.as<float>(), pa.as<float>(), na.as<float>(), 3.0f, 4, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto comb = download(oc.as<float>(), 4, stream);
    for (int i = 0; i < 4; ++i) {
      const float e = neg[i] + 3.0f * (pos[i] - neg[i]);
      check::require(comb[i] == e, "cfg_combine elementwise mismatch at " + std::to_string(i));
    }
  }

  // Validation guards (:369-378 transcription).
  expect_throw("height%16", [&] {
    auto r = req;
    r.height = 17;
    moss::sample_moss(c, dit, r, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                      {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, {});
  });
  expect_throw("steps=0", [&] {
    auto r = req;
    r.steps = 0;
    moss::sample_moss(c, dit, r, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                      {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, {});
  });
  expect_throw("guidance=-1", [&] {
    auto r = req;
    r.guidance_scale = -1.0f;
    moss::sample_moss(c, dit, r, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                      {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, {});
  });
  expect_throw("skip layer OOR", [&] {
    auto r = req;
    r.uncond_skip_layers = {arch->layers};
    moss::sample_moss(c, dit, r, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S},
                      {.ctx_dev = ctx_neg_dev.as<__nv_bfloat16>(), .text_len = S}, stream, {});
  });
  expect_throw("missing neg features", [&] {
    moss::sample_moss(c, dit, req, {.ctx_dev = ctx_pos_dev.as<__nv_bfloat16>(), .text_len = S}, {}, stream, {});
  });
}

}  // namespace

int main() {
  return check::run("moss_sampler_probe", [] {
    run_scheduler_leg();  // CPU-only leg runs even without a device
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      std::printf("GPU legs skipped: no CUDA device\n");
      return 0;
    }
    const char* root = std::getenv("TELA_MOSS_PROBE_DIR");
    const fs::path dir = root ? fs::path(root) : check::scratch("moss_sampler_synth");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      run_sampler_leg(stream, dir);
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
    cudaStreamDestroy(stream);
    return 0;
  });
}
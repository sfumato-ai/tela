#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "models/common/hessian.h"
#include "models/common/observer.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/hessian_capture.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/quant_plan.h"
#include "models/magi2/resume.h"
#include "models/magi2/sampling.h"
#include "models/magi2/schedule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::require;

std::vector<float> unpack_upper_tri_f32_test(std::span<const float> packed, int dim) {
  const auto n = static_cast<std::size_t>(dim);
  require(dim > 0 && packed.size() == packed_upper_tri_elems(dim), "unpack_upper_tri_f32_test: size mismatch");
  std::vector<float> full(n * n, 0.0f);
  std::size_t off = 0u;
  for (std::size_t r = 0u; r < n; ++r) {
    for (std::size_t c = r; c < n; ++c) {
      const float v = packed[off++];
      full[r * n + c] = v;
      full[c * n + r] = v;
    }
  }
  return full;
}

Config make_mini_dit_config() {
  Config c{};
  c.num_layers = 4;
  c.hidden = 768;
  c.head_dim = 128;
  c.q_heads = 8;
  c.kv_heads = 2;
  c.video_in_channels = 48;
  c.audio_in_channels = 64;
  c.text_in_channels = 5120;
  c.intermediate_size = 256;
  c.mm_layers = {0, 3, -1, -1};
  c.mm_layer_count = 2;
  c.use_multimodal_rope = true;
  c.mhc_streams = 4;
  c.moe_heads = 2;
  c.moe_experts = 8;
  c.moe_top_k = 2;
  c.moe_route_scale = 5.16f;
  c.moe_first_layer = 1;
  c.moe_last_layer = 2;
  c.expert_intermediate = 256;
  c.shared_intermediate = 256;
  c.modality_intermediate = 256;
  c.split_merge_intermediate = 512;
  validate(c);
  return c;
}

void write_config_json(const fs::path& path, const Config& c) {
  nlohmann::json j = {
      {"arch_config",
       {
           {"num_layers", c.num_layers},
           {"hidden_size", c.hidden},
           {"head_dim", c.head_dim},
           {"num_heads_q", c.q_heads},
           {"num_heads_kv", c.kv_heads},
           {"video_in_channels", c.video_in_channels},
           {"audio_in_channels", c.audio_in_channels},
           {"text_in_channels", c.text_in_channels},
           {"intermediate_size", c.intermediate_size},
           {"use_multimodal_rope", c.use_multimodal_rope},
           {"mm_layers", {0, 3}},
           {"mhc_config", {{"num_stream", c.mhc_streams}}},
           {"moe_config",
            {
                {"num_experts", c.moe_experts},
                {"top_k", c.moe_top_k},
                {"route_scale", c.moe_route_scale},
                {"num_heads", c.moe_heads},
                {"expert_intermediate_size", c.expert_intermediate},
                {"shared_expert_intermediate_size", c.shared_intermediate},
                {"modality_specific_expert_intermediate_size", c.modality_intermediate},
                {"split_merge_intermediate_size", c.split_merge_intermediate},
                {"moe_layers", {1, 2}},
            }},
       }},
  };
  write_bytes_atomic(path, j.dump(2) + "\n");
}

float det_val(std::uint64_t seed, std::size_t idx, float scale) noexcept {
  std::uint64_t x = seed ^ (static_cast<std::uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((u * 2.0 - 1.0) * scale);
}

fs::path build_mini_checkpoint(const fs::path& dir, const Config& c) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = 500;

  auto add_f32 = [&](const std::string& name, std::vector<std::int64_t> shape, float scale, float offset = 0.0f) {
    const std::uint64_t s = seq++;
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> buf(n * sizeof(float));
    auto* f = reinterpret_cast<float*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) f[i] = offset + det_val(s, i, scale);
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::f32, std::move(shape), p, b});
  };

  auto add_bf16_mat = [&](const std::string& stem, int rows, int cols, float scale) {
    const std::uint64_t s = seq++;
    const std::size_t n = std::size_t(rows) * std::size_t(cols);
    std::vector<std::byte> buf(n * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) u[i] = bf16::from_f32(det_val(s, i, scale));
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(stem + ".weight", TensorView{Dtype::bf16, {rows, cols}, p, b});
  };

  auto add_bf16_3d = [&](const std::string& name, int d0, int d1, int d2, float scale) {
    const std::uint64_t s = seq++;
    const std::size_t n = std::size_t(d0) * std::size_t(d1) * std::size_t(d2);
    std::vector<std::byte> buf(n * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) u[i] = bf16::from_f32(det_val(s, i, scale));
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::bf16, {d0, d1, d2}, p, b});
  };

  const int mhc = c.mhc_dim();
  add_f32("pre_adapter.video_embedder.weight", {mhc, c.video_in_channels}, 0.04f);
  add_f32("pre_adapter.video_embedder.bias", {mhc}, 0.01f);
  add_f32("pre_adapter.audio_embedder.weight", {mhc, c.audio_in_channels}, 0.04f);
  add_f32("pre_adapter.audio_embedder.bias", {mhc}, 0.01f);
  add_f32("pre_adapter.text_embedder.weight", {mhc, c.text_in_channels}, 0.02f);
  add_f32("pre_adapter.text_embedder.bias", {mhc}, 0.01f);
  add_f32("post_adapter.final_linear_video.weight", {c.video_in_channels, mhc}, 0.02f);
  add_f32("post_adapter.final_linear_audio.weight", {c.audio_in_channels, mhc}, 0.02f);

  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "block.layers." + std::to_string(l) + ".";
    const int ma = c.attn_modalities(l);
    add_f32(p + "attention.pre_norm.weight", {ma * c.hidden}, 0.1f, 1.0f);
    add_f32(p + "attention.linear_g.weight", {ma * c.q_heads, c.hidden}, 0.02f);
    add_f32(p + "attention.q_norm.weight", {ma * c.head_dim}, 0.1f, 1.0f);
    add_f32(p + "attention.k_norm.weight", {ma * c.head_dim}, 0.1f, 1.0f);
    add_f32(p + "attention.sinks", {c.q_heads}, 0.3f, -0.5f);
    add_f32(p + "mhc_attn.proj.weight", {ma * 24, mhc}, 0.01f);
    add_f32(p + "mhc_attn.bias", {24}, 0.05f);
    add_f32(p + "mhc_mlp.proj.weight", {ma * 24, mhc}, 0.01f);
    add_f32(p + "mhc_mlp.bias", {24}, 0.05f);
    add_f32(p + "mlp.pre_norm.weight", {3 * c.hidden}, 0.1f, 1.0f);

    add_bf16_mat(p + "attention.linear_qkv", ma * c.qkv_rows(), c.hidden, 0.02f);
    add_bf16_mat(p + "attention.linear_proj", ma * c.hidden, c.q_dim(), 0.02f);

    if (!c.is_moe_layer(l)) {
      add_bf16_mat(p + "mlp.gate_up_proj", 3 * 2 * c.intermediate_size, c.hidden, 0.02f);
      add_bf16_mat(p + "mlp.down_proj", 3 * c.hidden, c.intermediate_size, 0.02f);
    } else {
      add_bf16_mat(p + "mlp.split_linear", c.split_merge_intermediate, c.hidden, 0.02f);
      add_bf16_mat(p + "mlp.merge_linear", c.hidden, c.split_merge_intermediate, 0.02f);
      add_bf16_mat(p + "mlp.shared_gate_up_proj", 2 * c.shared_intermediate, c.hidden, 0.02f);
      add_bf16_mat(p + "mlp.shared_down_proj", c.hidden, c.shared_intermediate, 0.02f);
      add_bf16_mat(p + "mlp.modality_gate_up_proj", 3 * 2 * c.modality_intermediate, c.hidden, 0.02f);
      add_bf16_mat(p + "mlp.modality_down_proj", 3 * c.hidden, c.modality_intermediate, 0.02f);
      add_f32(p + "mlp.moe_mlp.router.weight", {c.moe_total_experts(), c.moe_d_head()}, 0.05f);
      add_f32(p + "mlp.moe_mlp.router.expert_bias", {c.moe_total_experts()}, 0.1f, 0.0f);
      add_bf16_3d(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head(), 0.02f);
      add_bf16_3d(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate, 0.02f);
    }
  }

  fs::create_directories(dir);
  write_config_json(dir / "config.json", c);
  write_safetensors(dir / "model.safetensors", views);
  return dir / "model.safetensors";
}

struct MiniHarness {
  Config cfg;
  fs::path ckpt_path;
  std::string ckpt_hash;
  Dit dit;
  Arena buf;
  Arena sampler_arena;
  PinnedUploader stage{"magi2_obs_test"};

  int lat_t = 1;
  int lat_h = 2;
  int lat_w = 2;
  int n_video = 4;
  int n_audio = 4;
  int l_text = 4;
  std::size_t vid_elems = 0;
  std::size_t aud_elems = 0;
  ModalityPerm mperm{};
  std::vector<float> init_vid_h;
  std::vector<float> init_aud_h;

  float* d_vid = nullptr;
  float* d_vid_rows = nullptr;
  float* d_v_vid_rows = nullptr;
  float* d_aud = nullptr;
  float* d_init_prev_v = nullptr;
  float* d_init_prev_a = nullptr;
  __nv_bfloat16* d_text = nullptr;
  float* d_coords = nullptr;
  float* d_raw_t = nullptr;
  std::int32_t* d_perm = nullptr;
  std::int32_t* d_inv_perm = nullptr;

  void init(const fs::path& dir, const gpu::Profile& profile, cudaStream_t stream) {
    cfg = make_mini_dit_config();
    ckpt_path = build_mini_checkpoint(dir / "mini_ckpt", cfg);
    ckpt_hash = compute_checkpoint_hash(ckpt_path);

    WeightLoadOptions lo{};
    lo.device = 0;
    lo.config_json = dir / "mini_ckpt" / "config.json";
    dit.load(ckpt_path, lo, profile, stream);
    dit.set_cuda_graph(plan::CudaGraph::off);

    vid_elems = static_cast<std::size_t>(cfg.video_in_channels) * static_cast<std::size_t>(n_video);
    aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg.audio_in_channels);
    mperm = build_modality_perm(n_video, n_audio, l_text, 0, 0);
    const std::vector<RopeCoord> coords_h = build_multimodal_coords({lat_t, lat_h, lat_w}, 25.0f, n_audio, l_text, {});

    init_vid_h.resize(vid_elems);
    init_aud_h.resize(aud_elems);
    for (std::size_t i = 0; i < vid_elems; ++i) init_vid_h[i] = det_val(11, i, 0.5f);
    for (std::size_t i = 0; i < aud_elems; ++i) init_aud_h[i] = det_val(22, i, 0.5f);

    std::vector<__nv_bfloat16> text_h(static_cast<std::size_t>(l_text) * static_cast<std::size_t>(cfg.text_in_channels));
    for (std::size_t i = 0; i < text_h.size(); ++i) text_h[i] = __float2bfloat16_rn(det_val(33, i, 0.25f));

    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> std::size_t {
      off = (off + 255u) & ~std::size_t(255u);
      const std::size_t cur = off;
      off += bytes;
      return cur;
    };
    const std::size_t o_vid = take(vid_elems * sizeof(float));
    const std::size_t o_vrows = take(vid_elems * sizeof(float));
    const std::size_t o_vvrows = take(vid_elems * sizeof(float));
    const std::size_t o_aud = take(aud_elems * sizeof(float));
    const std::size_t o_pv = take(vid_elems * sizeof(float));
    const std::size_t o_pa = take(aud_elems * sizeof(float));
    const std::size_t o_text = take(text_h.size() * sizeof(__nv_bfloat16));
    const std::size_t o_coords = take(coords_h.size() * sizeof(RopeCoord));
    const std::size_t o_raw_t = take(static_cast<std::size_t>(mperm.total_rows) * sizeof(float));
    const std::size_t o_perm = take(mperm.perm.size() * sizeof(std::int32_t));
    const std::size_t o_inv = take(mperm.inv_perm.size() * sizeof(std::int32_t));
    buf.resize((off + 255u) & ~std::size_t(255u));

    d_vid = reinterpret_cast<float*>(buf.at(o_vid));
    d_vid_rows = reinterpret_cast<float*>(buf.at(o_vrows));
    d_v_vid_rows = reinterpret_cast<float*>(buf.at(o_vvrows));
    d_aud = reinterpret_cast<float*>(buf.at(o_aud));
    d_init_prev_v = reinterpret_cast<float*>(buf.at(o_pv));
    d_init_prev_a = reinterpret_cast<float*>(buf.at(o_pa));
    d_text = reinterpret_cast<__nv_bfloat16*>(buf.at(o_text));
    d_coords = reinterpret_cast<float*>(buf.at(o_coords));
    d_raw_t = reinterpret_cast<float*>(buf.at(o_raw_t));
    d_perm = reinterpret_cast<std::int32_t*>(buf.at(o_perm));
    d_inv_perm = reinterpret_cast<std::int32_t*>(buf.at(o_inv));

    stage.upload(d_text, text_h.data(), text_h.size() * sizeof(__nv_bfloat16), stream);
    stage.upload(d_coords, coords_h.data(), coords_h.size() * sizeof(RopeCoord), stream);
    stage.upload(d_perm, mperm.perm.data(), mperm.perm.size() * sizeof(std::int32_t), stream);
    stage.upload(d_inv_perm, mperm.inv_perm.data(), mperm.inv_perm.size() * sizeof(std::int32_t), stream);

    dit.prepare_workspace(mperm.total_rows, mperm.total_rows, mperm.sizes, false);
  }

  void run_eval(const VelocityEval& ev, HessianCapture* hcap, cudaStream_t stream) {
    dit.set_step_context(ev.step + 1, ev.steps);
    if (hcap) hcap->begin_step(ev.branch == EvalBranch::cond ? ev.step : -1);
    std::vector<float> raw_t_h(static_cast<std::size_t>(mperm.total_rows), 0.0f);
    std::fill_n(raw_t_h.data(), n_video, ev.sigma_v);
    std::fill_n(raw_t_h.data() + n_video, n_audio, ev.sigma_a);
    stage.upload(d_raw_t, raw_t_h.data(), raw_t_h.size() * sizeof(float), stream);

    tela::magi2::ops::patchify_video(ev.x_vid, d_vid_rows, cfg.video_in_channels, lat_t, lat_h, lat_w,
                                     cfg.video_in_channels, stream);
    ForwardInput fwd{};
    fwd.video_rows_f32 = d_vid_rows;
    fwd.audio_rows_f32 = ev.x_aud;
    fwd.text_rows_bf16 = d_text;
    fwd.coords_f32 = d_coords;
    fwd.raw_t_f32 = d_raw_t;
    fwd.perm = d_perm;
    fwd.inv_perm = d_inv_perm;
    fwd.video_out_f32 = d_v_vid_rows;
    fwd.audio_out_f32 = ev.v_aud_out;
    fwd.total_rows = mperm.total_rows;
    fwd.valid_rows = mperm.total_rows;
    fwd.main_video_rows = n_video;
    fwd.sizes = mperm.sizes;
    fwd.fps_mode = 25;
    fwd.sigma = ev.sigma_v;
    dit.forward(fwd, stream);
    tela::magi2::ops::unpatchify_video(d_v_vid_rows, ev.v_vid_out, cfg.video_in_channels, lat_t, lat_h, lat_w,
                                       cfg.video_in_channels, stream);
  }

  SamplingRequest make_req(model::Sampler sampler, int steps, model::StepObserver* obs, int start_step = 0,
                           const float* prev_v = nullptr, const float* prev_a = nullptr) {
    SamplingRequest r{};
    r.d_vid = d_vid;
    r.d_aud = d_aud;
    r.d_init_prev_vid = prev_v;
    r.d_init_prev_aud = prev_a;
    r.vid_channels = cfg.video_in_channels;
    r.vid_spatial = static_cast<std::size_t>(n_video);
    r.video_t = lat_t;
    r.video_h = lat_h;
    r.video_w = lat_w;
    r.aud_channels = cfg.audio_in_channels;
    r.aud_spatial = static_cast<std::size_t>(n_audio);
    r.start_step = start_step;
    r.sched = build_schedule(steps, {}, 7.0f, 3.0f, 1.0f);
    r.sampler = sampler;
    r.cfg_scale = 1.0f;
    r.video_shift = 7.0f;
    r.audio_shift = 3.0f;
    r.observer = obs;
    return r;
  }

  void release(cudaStream_t stream) noexcept {
    dit.set_observer(nullptr);
    dit.set_hessian_capture(nullptr);
    dit.release_all();
    buf.release();
    sampler_arena.release();
    if (stream) gpu::drain_teardown(stream);
  }
};

void test_observer_lifecycle_early_stop_abort_and_throw(const fs::path& dir, const gpu::Profile& profile,
                                                        cudaStream_t stream) {
  const test_gpu::VramScope vram_scope;
  {
    MiniHarness h;
    h.init(dir, profile, stream);

    // 1. StepAction::early_stop at step 2 of 4 commits valid x0 cleanly!
    struct EarlyStopObs final : public model::StepObserver {
      PinnedUploader* stage = nullptr;
      std::size_t vid_elems = 0;
      std::size_t aud_elems = 0;
      int blocks_seen = 0;
      int steps_seen = 0;
      std::vector<float> captured_x0_v;
      std::vector<float> captured_x0_a;

      void on_block(const model::BlockEvent&) override { ++blocks_seen; }
      model::StepAction on_step_x0(const model::StepEvent& ev) override {
        ++steps_seen;
        require(ev.audio_channels_last, "MAGI-2 StepEvent must set audio_channels_last=true");
        require(ev.video_x0 != nullptr && ev.audio_x0 != nullptr, "StepEvent x0 pointers must be non-null");
        if (ev.step == 2) {
          auto* st = static_cast<cudaStream_t>(ev.cuda_stream);
          captured_x0_v.resize(vid_elems);
          captured_x0_a.resize(aud_elems);
          stage->download(captured_x0_v.data(), ev.video_x0, vid_elems * sizeof(float), st);
          stage->download(captured_x0_a.data(), ev.audio_x0, aud_elems * sizeof(float), st);
          return model::StepAction::early_stop;
        }
        return model::StepAction::continue_;
      }
    };

    EarlyStopObs obs{};
    obs.stage = &h.stage;
    obs.vid_elems = h.vid_elems;
    obs.aud_elems = h.aud_elems;
    h.stage.upload(h.d_vid, h.init_vid_h.data(), h.vid_elems * sizeof(float), stream);
    h.stage.upload(h.d_aud, h.init_aud_h.data(), h.aud_elems * sizeof(float), stream);
    h.dit.set_observer(&obs);
    auto eval_fn = [&](const VelocityEval& ev) { h.run_eval(ev, nullptr, stream); };
    auto noop_step = [](int, int, double) {};
    run_sampling_loop(h.make_req(model::Sampler::euler, 4, &obs), h.sampler_arena, eval_fn, noop_step, stream);
    h.dit.set_observer(nullptr);

    require(obs.steps_seen == 2, "early_stop at step 2 must execute exactly 2 steps");
    require(obs.blocks_seen == 2 * h.cfg.num_layers, "on_block must fire on every block in eager mode");
    std::vector<float> got_v(h.vid_elems), got_a(h.aud_elems);
    h.stage.download(got_v.data(), h.d_vid, h.vid_elems * sizeof(float), stream);
    h.stage.download(got_a.data(), h.d_aud, h.aud_elems * sizeof(float), stream);
    require(got_v == obs.captured_x0_v && got_a == obs.captured_x0_a,
            "early_stop must commit step-2 x0 bit-exact into (d_vid, d_aud)");
    for (float v : got_v) require(std::isfinite(v), "early_stop video x0 must be finite");
    for (float v : got_a) require(std::isfinite(v), "early_stop audio x0 must be finite");

    // 2. StepAction::abort throws CancelledError cleanly
    struct AbortObs final : public model::StepObserver {
      model::StepAction on_step_x0(const model::StepEvent&) override { return model::StepAction::abort; }
    } abort_obs;
    h.dit.set_observer(&abort_obs);
    bool caught_abort = false;
    try {
      run_sampling_loop(h.make_req(model::Sampler::euler, 4, &abort_obs), h.sampler_arena, eval_fn, noop_step, stream);
    } catch (const model::CancelledError&) {
      caught_abort = true;
    }
    h.dit.set_observer(nullptr);
    require(caught_abort, "StepAction::abort must throw CancelledError");

    // 3. should_cancel() mid-block throws CancelledError cleanly
    struct CancelObs final : public model::StepObserver {
      std::atomic<bool> tripped{false};
      int blocks = 0;
      bool should_cancel() const noexcept override { return tripped.load(std::memory_order_acquire); }
      void on_block(const model::BlockEvent&) override {
        if (++blocks >= 2) tripped.store(true, std::memory_order_release);
      }
    } cancel_obs;
    h.dit.set_observer(&cancel_obs);
    bool caught_cancel = false;
    try {
      run_sampling_loop(h.make_req(model::Sampler::euler, 4, &cancel_obs), h.sampler_arena, eval_fn, noop_step, stream);
    } catch (const model::CancelledError&) {
      caught_cancel = true;
    }
    h.dit.set_observer(nullptr);
    require(caught_cancel && cancel_obs.blocks == 2, "should_cancel() must abort immediately mid-step");

    // 4. Throwing std::runtime_error inside on_step_x0 unwinds with 0 orphan .tmp files!
    const fs::path throw_dir = dir / "throw_unwind";
    fs::create_directories(throw_dir);
    struct ThrowObs final : public model::StepObserver {
      fs::path out_dir;
      PinnedUploader* stage = nullptr;
      std::size_t vid_elems = 0;
      std::string ckpt_hash;
      model::StepAction on_step_x0(const model::StepEvent& ev) override {
        if (ev.step == 1) {
          std::vector<float> vxt(vid_elems);
          stage->download(vxt.data(), ev.video_xt, vid_elems * sizeof(float),
                          static_cast<cudaStream_t>(ev.cuda_stream));
          ResumeMetadata md{};
          md.checkpoint_hash = ckpt_hash;
          md.step = ev.step;
          md.total_steps = ev.total_steps;
          md.sampler = "euler";
          md.width = 32;
          md.height = 32;
          md.sigma_v = ev.sigma;
          md.sigma_a = ev.sigma_audio;
          save_step_checkpoint(out_dir / "step_01.safetensors", md, vxt, {48, 1, 2, 2}, {}, {0, 64}, {}, {});
          throw std::runtime_error("simulated disk full in observer");
        }
        return model::StepAction::continue_;
      }
    } throw_obs;
    throw_obs.out_dir = throw_dir;
    throw_obs.stage = &h.stage;
    throw_obs.vid_elems = h.vid_elems;
    throw_obs.ckpt_hash = h.ckpt_hash;
    h.dit.set_observer(&throw_obs);
    bool caught_throw = false;
    try {
      run_sampling_loop(h.make_req(model::Sampler::euler, 4, &throw_obs), h.sampler_arena, eval_fn, noop_step, stream);
    } catch (const std::runtime_error& e) {
      caught_throw = std::string(e.what()).find("simulated disk full") != std::string::npos;
    }
    h.dit.set_observer(nullptr);
    require(caught_throw, "exception in on_step_x0 must propagate cleanly");
    for (const auto& entry : fs::directory_iterator(throw_dir)) {
      require(entry.path().filename().string().find(".tmp") == std::string::npos,
              "throw in on_step_x0 must leave 0 orphan .tmp files");
    }

    // 5. CUDA Graph replay + StepObserver (early_stop & abort) safety!
    h.dit.set_cuda_graph(plan::CudaGraph::on);
    {
      EarlyStopObs graph_obs{};
      graph_obs.stage = &h.stage;
      graph_obs.vid_elems = h.vid_elems;
      graph_obs.aud_elems = h.aud_elems;
      h.stage.upload(h.d_vid, h.init_vid_h.data(), h.vid_elems * sizeof(float), stream);
      h.stage.upload(h.d_aud, h.init_aud_h.data(), h.aud_elems * sizeof(float), stream);
      h.dit.set_observer(&graph_obs);
      run_sampling_loop(h.make_req(model::Sampler::euler, 4, &graph_obs), h.sampler_arena, eval_fn, noop_step, stream);
      h.dit.set_observer(nullptr);
      require(graph_obs.steps_seen == 2, "CUDA Graph early_stop at step 2 must execute 2 steps");
      require(h.dit.graph_captures() >= 1 && h.dit.graph_replays() >= 1,
              "CUDA Graph must capture and replay safely with StepObserver attached");
      std::vector<float> gv(h.vid_elems), ga(h.aud_elems);
      h.stage.download(gv.data(), h.d_vid, h.vid_elems * sizeof(float), stream);
      h.stage.download(ga.data(), h.d_aud, h.aud_elems * sizeof(float), stream);
      require(gv == graph_obs.captured_x0_v && ga == graph_obs.captured_x0_a,
              "CUDA Graph early_stop must commit step-2 x0 bit-exact");

      h.dit.set_observer(&abort_obs);
      bool graph_aborted = false;
      try {
        run_sampling_loop(h.make_req(model::Sampler::euler, 4, &abort_obs), h.sampler_arena, eval_fn, noop_step,
                          stream);
      } catch (const model::CancelledError&) {
        graph_aborted = true;
      }
      h.dit.set_observer(nullptr);
      require(graph_aborted, "CUDA Graph StepAction::abort must throw CancelledError");
    }
    h.dit.set_cuda_graph(plan::CudaGraph::off);

    h.release(stream);
  }
  vram_scope.check_clean("observer_lifecycle");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "observer_lifecycle: memory ledger unhealthy");
  std::printf("PASS magi2_observer_resume_hessian: early_stop + abort + cancel + throw unwind (0 B leak, 0 .tmp)\n");
}

void test_bit_exact_resume_roundtrip(const fs::path& dir, const gpu::Profile& profile, cudaStream_t stream) {
  const test_gpu::VramScope vram_scope;
  {
    MiniHarness h;
    h.init(dir, profile, stream);

    for (model::Sampler sampler : {model::Sampler::euler, model::Sampler::dpmpp_2m}) {
      const std::string sname(sampler_tag(sampler));
      auto eval_fn = [&](const VelocityEval& ev) { h.run_eval(ev, nullptr, stream); };
      auto noop_step = [](int, int, double) {};

      // Straight-through 4-step reference
      h.stage.upload(h.d_vid, h.init_vid_h.data(), h.vid_elems * sizeof(float), stream);
      h.stage.upload(h.d_aud, h.init_aud_h.data(), h.aud_elems * sizeof(float), stream);
      run_sampling_loop(h.make_req(sampler, 4, nullptr), h.sampler_arena, eval_fn, noop_step, stream);
      std::vector<float> ref_v(h.vid_elems), ref_a(h.aud_elems);
      h.stage.download(ref_v.data(), h.d_vid, h.vid_elems * sizeof(float), stream);
      h.stage.download(ref_a.data(), h.d_aud, h.aud_elems * sizeof(float), stream);

      // Pause after step 2 -> save atomic resume checkpoint into a non-existent nested dir -> abort
      const fs::path ckpt_file = dir / ("auto_resume_dir_" + sname) / "step_02.safetensors";
      struct SaveAt2Obs final : public model::StepObserver {
        fs::path path;
        std::string ckpt_hash;
        std::string sampler_name;
        PinnedUploader* stage = nullptr;
        std::size_t vid_elems = 0;
        std::size_t aud_elems = 0;
        int n_audio = 0;

        model::StepAction on_step_x0(const model::StepEvent& ev) override {
          if (ev.step != 2) return model::StepAction::continue_;
          auto* st = static_cast<cudaStream_t>(ev.cuda_stream);
          std::vector<float> vxt(vid_elems), axt(aud_elems), pv, pa;
          stage->download(vxt.data(), ev.video_xt, vid_elems * sizeof(float), st);
          stage->download(axt.data(), ev.audio_xt, aud_elems * sizeof(float), st);
          if (ev.prev_x0_video != nullptr) {
            pv.resize(vid_elems);
            stage->download(pv.data(), ev.prev_x0_video, vid_elems * sizeof(float), st);
          }
          if (ev.prev_x0_audio != nullptr) {
            pa.resize(aud_elems);
            stage->download(pa.data(), ev.prev_x0_audio, aud_elems * sizeof(float), st);
          }
          ResumeMetadata md{};
          md.family = "magi2";
          md.checkpoint_hash = ckpt_hash;
          md.step = ev.step;
          md.total_steps = ev.total_steps;
          md.sampler = sampler_name;
          md.seed = 42;
          md.shift_v = 7.0f;
          md.shift_a = 3.0f;
          md.fps = 25.0f;
          md.width = 32;
          md.height = 32;
          md.sigma_v = ev.sigma;
          md.sigma_a = ev.sigma_audio;
          save_step_checkpoint(path, md, vxt, {48, 1, 2, 2}, axt, {n_audio, 64}, pv, pa);
          return model::StepAction::abort;
        }
      } save_obs;
      save_obs.path = ckpt_file;
      save_obs.ckpt_hash = h.ckpt_hash;
      save_obs.sampler_name = sname;
      save_obs.stage = &h.stage;
      save_obs.vid_elems = h.vid_elems;
      save_obs.aud_elems = h.aud_elems;
      save_obs.n_audio = h.n_audio;

      h.stage.upload(h.d_vid, h.init_vid_h.data(), h.vid_elems * sizeof(float), stream);
      h.stage.upload(h.d_aud, h.init_aud_h.data(), h.aud_elems * sizeof(float), stream);
      bool paused = false;
      try {
        run_sampling_loop(h.make_req(sampler, 4, &save_obs), h.sampler_arena, eval_fn, noop_step, stream);
      } catch (const model::CancelledError&) {
        paused = true;
      }
      require(paused && fs::is_regular_file(ckpt_file), "pause-at-step-2 checkpoint must be saved cleanly");

      // Load, validate, and resume steps 2..4!
      const Schedule sched4 = build_schedule(4, {}, 7.0f, 3.0f, 1.0f);
      ResumeExpectation rexp{};
      rexp.checkpoint_hash = h.ckpt_hash;
      rexp.total_steps = 4;
      rexp.sampler = sampler;
      rexp.seed = 42;
      rexp.shift_v = 7.0f;
      rexp.shift_a = 3.0f;
      rexp.fps = 25.0f;
      rexp.width = 32;
      rexp.height = 32;
      rexp.vid_channels = h.cfg.video_in_channels;
      rexp.lat_t = h.lat_t;
      rexp.lat_h = h.lat_h;
      rexp.lat_w = h.lat_w;
      rexp.n_audio = h.n_audio;
      rexp.aud_channels = h.cfg.audio_in_channels;
      rexp.expected_video_ts = sched4.video_ts;
      rexp.expected_audio_ts = sched4.audio_ts;
      const ResumeState rs = load_step_checkpoint(ckpt_file, rexp);
      require(rs.meta.step == 2, "resumed step must equal 2");

      h.stage.upload(h.d_vid, rs.video_xt.data(), h.vid_elems * sizeof(float), stream);
      h.stage.upload(h.d_aud, rs.audio_xt.data(), h.aud_elems * sizeof(float), stream);
      const float* pv_ptr = nullptr;
      const float* pa_ptr = nullptr;
      if (!rs.prev_x0_video.empty()) {
        h.stage.upload(h.d_init_prev_v, rs.prev_x0_video.data(), h.vid_elems * sizeof(float), stream);
        pv_ptr = h.d_init_prev_v;
      }
      if (!rs.prev_x0_audio.empty()) {
        h.stage.upload(h.d_init_prev_a, rs.prev_x0_audio.data(), h.aud_elems * sizeof(float), stream);
        pa_ptr = h.d_init_prev_a;
      }

      run_sampling_loop(h.make_req(sampler, 4, nullptr, rs.meta.step, pv_ptr, pa_ptr), h.sampler_arena, eval_fn,
                        noop_step, stream);
      std::vector<float> got_v(h.vid_elems), got_a(h.aud_elems);
      h.stage.download(got_v.data(), h.d_vid, h.vid_elems * sizeof(float), stream);
      h.stage.download(got_a.data(), h.d_aud, h.aud_elems * sizeof(float), stream);

      double max_v = 0.0, max_a = 0.0;
      for (std::size_t i = 0; i < h.vid_elems; ++i) max_v = std::max(max_v, std::abs(double(got_v[i]) - double(ref_v[i])));
      for (std::size_t i = 0; i < h.aud_elems; ++i) max_a = std::max(max_a, std::abs(double(got_a[i]) - double(ref_a[i])));
      require(max_v == 0.0 && max_a == 0.0,
              "resume parity must be bit-exact (max_abs==0.0) for " + sname +
                  " (got max_v=" + std::to_string(max_v) + ", max_a=" + std::to_string(max_a) + ")");
      std::printf("PASS magi2_observer_resume_hessian: bit-exact 4-step vs 2+2 resume (%s) max_abs=0.0\n",
                  sname.c_str());
    }

    h.release(stream);
  }
  vram_scope.check_clean("resume_roundtrip");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "resume_roundtrip: memory ledger unhealthy");
}

void test_hessian_fp64_oracle_and_kill_proofs(const fs::path& dir, const gpu::Profile& profile, cudaStream_t stream) {
  const test_gpu::VramScope vram_scope;
  {
    const Config cfg = make_mini_dit_config();
    const std::string fake_hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    PinnedUploader stage("magi2_hessian_oracle");

    // 1. Direct FP64 Gram oracle + video/audio non-contamination + per-head MoE isolation + 0-token head + NaN kill-proof
    const int n_vid = 6;
    const int n_aud = 5;
    const int n_txt = 3;
    const int s_tot = n_vid + n_aud + n_txt;
    const std::array<int, 3> sizes = {n_vid, n_aud, n_txt};
    const int d_qkv = cfg.hidden;
    const int d_head = cfg.moe_d_head();
    const int d_exp = cfg.expert_intermediate;

    auto make_bf16_vec = [](std::size_t n, std::uint64_t seed, float scale) {
      std::vector<__nv_bfloat16> out(n);
      for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(det_val(seed, i, scale));
      return out;
    };

    auto gram_f64_ref = [](const std::vector<__nv_bfloat16>& x, int row_begin, int row_end, int dim) {
      const int rows = row_end - row_begin;
      std::vector<double> g(static_cast<std::size_t>(dim) * static_cast<std::size_t>(dim), 0.0);
      if (rows <= 0) return g;
      for (int r = row_begin; r < row_end; ++r) {
        for (int i = 0; i < dim; ++i) {
          const double xi = static_cast<double>(__bfloat162float(x[static_cast<std::size_t>(r) * dim + i]));
          for (int j = 0; j < dim; ++j) {
            const double xj = static_cast<double>(__bfloat162float(x[static_cast<std::size_t>(r) * dim + j]));
            g[static_cast<std::size_t>(i) * dim + j] += xi * xj;
          }
        }
      }
      const double inv_n = 1.0 / static_cast<double>(rows);
      for (double& v : g) v *= inv_n;
      return g;
    };

    auto gram_block_f64_ref = [](const std::vector<__nv_bfloat16>& x, int row_begin, int row_end, int dim,
                                 int blk_idx, int blk_dim) {
      const int rows = row_end - row_begin;
      std::vector<double> g(static_cast<std::size_t>(blk_dim) * static_cast<std::size_t>(blk_dim), 0.0);
      if (rows <= 0) return g;
      const int col_off = blk_idx * blk_dim;
      for (int r = row_begin; r < row_end; ++r) {
        for (int i = 0; i < blk_dim; ++i) {
          const double xi = static_cast<double>(__bfloat162float(x[static_cast<std::size_t>(r) * dim + col_off + i]));
          for (int j = 0; j < blk_dim; ++j) {
            const double xj = static_cast<double>(__bfloat162float(x[static_cast<std::size_t>(r) * dim + col_off + j]));
            g[static_cast<std::size_t>(i) * blk_dim + j] += xi * xj;
          }
        }
      }
      const double inv_n = 1.0 / static_cast<double>(rows);
      for (double& v : g) v *= inv_n;
      return g;
    };

    std::vector<__nv_bfloat16> x_qkv_base = make_bf16_vec(std::size_t(s_tot) * d_qkv, 1001, 0.8f);
    std::vector<__nv_bfloat16> x_qkv_clip2 = make_bf16_vec(std::size_t(s_tot) * d_qkv, 1501, 0.8f);
    std::vector<__nv_bfloat16> x_moe_h0 = make_bf16_vec(std::size_t(8) * d_head, 2001, 0.7f);
    std::vector<__nv_bfloat16> x_moe_h0_clip2 = make_bf16_vec(std::size_t(8) * d_head, 2501, 0.7f);
    std::vector<__nv_bfloat16> x_moe_w2_h0 = make_bf16_vec(std::size_t(12) * d_exp, 3001, 0.6f);

    Arena dev;
    const std::size_t qkv_b = x_qkv_base.size() * sizeof(__nv_bfloat16);
    const std::size_t h0_b = x_moe_h0.size() * sizeof(__nv_bfloat16);
    const std::size_t w2_b = x_moe_w2_h0.size() * sizeof(__nv_bfloat16);
    const std::size_t o_h0 = (qkv_b + 255u) & ~std::size_t(255u);
    const std::size_t o_w2 = (o_h0 + h0_b + 255u) & ~std::size_t(255u);
    dev.resize((o_w2 + w2_b + 255u) & ~std::size_t(255u));
    auto* d_qkv_buf = reinterpret_cast<__nv_bfloat16*>(dev.at(0));
    auto* d_h0_buf = reinterpret_cast<__nv_bfloat16*>(dev.at(o_h0));
    auto* d_w2_buf = reinterpret_cast<__nv_bfloat16*>(dev.at(o_w2));

    auto run_direct_capture = [&](const fs::path& out_dir, const std::vector<__nv_bfloat16>& x_qkv,
                                  const std::vector<__nv_bfloat16>& x_h0, const std::vector<__nv_bfloat16>& x_w2_h0) {
      HessianCaptureConfig hcfg{};
      hcfg.device = 0;
      hcfg.out_dir = out_dir;
      hcfg.model_cfg = cfg;
      hcfg.checkpoint_hash = fake_hash;
      hcfg.capture_steps = {0};
      hcfg.provenance = {.dataset_repo = std::string(k_calib_dataset_repo),
                         .family_path = std::string(k_calib_family_path),
                         .manifest_sha256 = "deadbeef",
                         .dataset_rev = std::string(k_calib_dataset_rev)};
      HessianCapture cap(hcfg);
      require(cap.vram_bytes() == HessianCapture::required_vram_bytes(cfg),
              "HessianCapture::required_vram_bytes must match live vram_bytes() exactly");
      cap.begin_step(0);

      stage.upload(d_qkv_buf, x_qkv.data(), qkv_b, stream);
      stage.upload(d_h0_buf, x_h0.data(), h0_b, stream);
      stage.upload(d_w2_buf, x_w2_h0.data(), w2_b, stream);

      cap.record_qkv(0, d_qkv_buf, s_tot, 0, sizes, stream);
      cap.flush_layer(0, stream);
      cap.record_moe_w13(1, 0, d_h0_buf, 8, stream);
      cap.record_moe_w2(1, 0, d_w2_buf, 12, stream);
      // Head 1 intentionally receives 0 tokens -> must remain exact 0.0f with zero NaN!
      cap.record_moe_w13(1, 1, d_h0_buf, 0, stream);
      cap.record_moe_w2(1, 1, d_w2_buf, 0, stream);
      cap.flush_layer(1, stream);
      cap.finalize(stream);
    };

    const fs::path base_dir = dir / "hess_direct_base";
    run_direct_capture(base_dir, x_qkv_base, x_moe_h0, x_moe_w2_h0);

    auto load_htri = [](const fs::path& st_path) -> std::pair<std::vector<float>, std::vector<std::int64_t>> {
      const Safetensors st(st_path);
      const TensorView& tv = st.at("H_tri");
      const TensorView& tk = st.at("tokens");
      require(tv.dtype == Dtype::f32 && tv.shape.size() == 2, "H_tri must be 2D F32");
      require(tk.dtype == Dtype::i64 && tk.shape.size() == 1 && tk.shape[0] == tv.shape[0], "tokens must match H_tri");
      std::vector<float> h(tv.bytes / sizeof(float));
      std::vector<std::int64_t> t(tk.bytes / sizeof(std::int64_t));
      std::memcpy(h.data(), tv.data, tv.bytes);
      std::memcpy(t.data(), tk.data, tk.bytes);
      return {std::move(h), std::move(t)};
    };

    auto verify_gram_oracle = [](std::span<const float> tri, const std::vector<double>& ref, int dim,
                                 const char* label) {
      const std::vector<float> full = unpack_upper_tri_f32_test(tri, dim);
      double diff2 = 0.0, ref2 = 0.0;
      for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
          const float v_rc = full[static_cast<std::size_t>(r) * dim + c];
          const float v_cr = full[static_cast<std::size_t>(c) * dim + r];
          require(std::isfinite(v_rc) && v_rc == v_cr, std::string(label) + ": non-finite or asymmetric Hessian");
          const double d = static_cast<double>(v_rc) - ref[static_cast<std::size_t>(r) * dim + c];
          diff2 += d * d;
          ref2 += ref[static_cast<std::size_t>(r) * dim + c] * ref[static_cast<std::size_t>(r) * dim + c];
        }
      }
      const double rel = std::sqrt(diff2 / std::max(ref2, 1e-18));
      require(rel < 1e-4, std::string(label) + ": Gram rel_l2=" + std::to_string(rel) + " >= 1e-4");
      std::vector<double> psd_copy(full.begin(), full.end());
      require(damp_and_cholesky_f64(psd_copy, dim, 0.0, 1e-6), std::string(label) + ": Hessian failed PSD Cholesky");
    };

    const int qkv_blk = std::min(d_qkv, k_convrot_hessian_block);
    const int qkv_nblk = d_qkv / qkv_blk;
    const std::size_t qkv_tri_len = packed_upper_tri_elems(qkv_blk);
    const auto [vid_tri_base, vid_tok_base] = load_htri(base_dir / "dense" / "video" / "layer_00_qkv.safetensors");
    const auto [aud_tri_base, aud_tok_base] = load_htri(base_dir / "dense" / "audio" / "layer_00_qkv.safetensors");
    require(vid_tok_base.size() == static_cast<std::size_t>(qkv_nblk) && vid_tok_base[0] == n_vid, "qkv.video tokens");
    require(aud_tok_base.size() == static_cast<std::size_t>(qkv_nblk) && aud_tok_base[0] == n_aud, "qkv.audio tokens");
    for (int b = 0; b < qkv_nblk; ++b) {
      verify_gram_oracle(std::span<const float>(vid_tri_base.data() + std::size_t(b) * qkv_tri_len, qkv_tri_len),
                         gram_block_f64_ref(x_qkv_base, 0, n_vid, d_qkv, b, qkv_blk), qkv_blk, "qkv.video.blk");
      verify_gram_oracle(std::span<const float>(aud_tri_base.data() + std::size_t(b) * qkv_tri_len, qkv_tri_len),
                         gram_block_f64_ref(x_qkv_base, n_vid, n_vid + n_aud, d_qkv, b, qkv_blk), qkv_blk,
                         "qkv.audio.blk");
    }

    {
      const auto [w13_tri, w13_tok] = load_htri(base_dir / "layer_01_w13.safetensors");
      const std::size_t tri_len = packed_upper_tri_elems(d_head);
      require(w13_tok[0] == 8 && w13_tok[1] == 0, "layer_01_w13 token counts mismatch");
      verify_gram_oracle(std::span<const float>(w13_tri.data(), tri_len), gram_f64_ref(x_moe_h0, 0, 8, d_head), d_head,
                         "moe.layer1.w13.h0");
      for (std::size_t i = 0; i < tri_len; ++i) {
        require(w13_tri[tri_len + i] == 0.0f, "0-token MoE head must be exact zero without NaN");
      }
    }
    {
      const auto [w2_tri, w2_tok] = load_htri(base_dir / "layer_01_w2.safetensors");
      const std::size_t tri_len = packed_upper_tri_elems(d_exp);
      require(w2_tok[0] == 12 && w2_tok[1] == 0, "layer_01_w2 token counts mismatch");
      verify_gram_oracle(std::span<const float>(w2_tri.data(), tri_len), gram_f64_ref(x_moe_w2_h0, 0, 12, d_exp), d_exp,
                         "moe.layer1.w2.h0");
      for (std::size_t i = 0; i < tri_len; ++i) {
        require(w2_tri[tri_len + i] == 0.0f, "0-token MoE w2 head must be exact zero without NaN");
      }
    }

    // Multi-clip accumulation oracle (Clip 1 + Clip 2 into same validated dir -> exact weighted sum on BOTH dense & MoE!)
    const fs::path multi_dir = dir / "hess_multi_clip";
    run_direct_capture(multi_dir, x_qkv_base, x_moe_h0, x_moe_w2_h0);
    run_direct_capture(multi_dir, x_qkv_clip2, x_moe_h0_clip2, x_moe_w2_h0);
    {
      std::vector<__nv_bfloat16> x_qkv_both;
      x_qkv_both.insert(x_qkv_both.end(), x_qkv_base.begin(), x_qkv_base.begin() + std::ptrdiff_t(n_vid) * d_qkv);
      x_qkv_both.insert(x_qkv_both.end(), x_qkv_clip2.begin(), x_qkv_clip2.begin() + std::ptrdiff_t(n_vid) * d_qkv);
      const auto [vid_multi, vid_tok_m] = load_htri(multi_dir / "dense" / "video" / "layer_00_qkv.safetensors");
      require(vid_tok_m[0] == 2 * n_vid, "multi-clip dense video token count must sum across clips");
      for (int b = 0; b < qkv_nblk; ++b) {
        verify_gram_oracle(std::span<const float>(vid_multi.data() + std::size_t(b) * qkv_tri_len, qkv_tri_len),
                           gram_block_f64_ref(x_qkv_both, 0, 2 * n_vid, d_qkv, b, qkv_blk), qkv_blk,
                           "multi_clip.qkv.video");
      }
      std::vector<__nv_bfloat16> x_h0_both = x_moe_h0;
      x_h0_both.insert(x_h0_both.end(), x_moe_h0_clip2.begin(), x_moe_h0_clip2.end());
      const auto [w13_multi, w13_tok_m] = load_htri(multi_dir / "layer_01_w13.safetensors");
      const std::size_t tri_len = packed_upper_tri_elems(d_head);
      require(w13_tok_m[0] == 16 && w13_tok_m[1] == 0, "multi-clip MoE w13 token count must sum across clips");
      verify_gram_oracle(std::span<const float>(w13_multi.data(), tri_len), gram_f64_ref(x_h0_both, 0, 16, d_head),
                         d_head, "multi_clip.moe.w13.h0");
      std::ifstream mmf(multi_dir / "manifest.json");
      const nlohmann::json mmj = nlohmann::json::parse(mmf);
      require(mmj.at("clips") == 2, "multi-clip manifest clips count must equal 2");
    }

    // Video/audio non-contamination kill-proof: mutate audio rows 10x -> video max_abs == 0.0!
    std::vector<__nv_bfloat16> x_qkv_mut_aud = x_qkv_base;
    for (int r = n_vid; r < n_vid + n_aud; ++r) {
      for (int c = 0; c < d_qkv; ++c) {
        const float v = __bfloat162float(x_qkv_mut_aud[static_cast<std::size_t>(r) * d_qkv + c]);
        x_qkv_mut_aud[static_cast<std::size_t>(r) * d_qkv + c] = __float2bfloat16_rn(v * 10.0f + 1.5f);
      }
    }
    std::vector<__nv_bfloat16> x_h0_mut = x_moe_h0;
    for (auto& v : x_h0_mut) v = __float2bfloat16_rn(__bfloat162float(v) * 5.0f - 0.3f);

    const fs::path mut_dir = dir / "hess_direct_mut_aud";
    run_direct_capture(mut_dir, x_qkv_mut_aud, x_h0_mut, x_moe_w2_h0);
    const auto [vid_tri_mut, vid_tok_mut] = load_htri(mut_dir / "dense" / "video" / "layer_00_qkv.safetensors");
    const auto [aud_tri_mut, aud_tok_mut] = load_htri(mut_dir / "dense" / "audio" / "layer_00_qkv.safetensors");
    (void)vid_tok_mut;
    (void)aud_tok_mut;
    require(vid_tri_mut == vid_tri_base, "video Gram must have max_abs==0.0 when audio tokens are mutated");
    double aud_diff = 0.0;
    for (std::size_t i = 0; i < aud_tri_base.size(); ++i) {
      aud_diff = std::max(aud_diff, std::abs(double(aud_tri_mut[i]) - double(aud_tri_base[i])));
    }
    require(aud_diff > 1.0, "mutating audio tokens must change audio Gram");
    {
      const auto [w13_mut, _] = load_htri(mut_dir / "layer_01_w13.safetensors");
      const std::size_t tri_len = packed_upper_tri_elems(d_head);
      for (std::size_t i = 0; i < tri_len; ++i) {
        require(w13_mut[tri_len + i] == 0.0f, "mutating MoE head 0 must not contaminate head 1 (max_abs==0.0)");
      }
    }

    // begin_step(-1) with empty capture_steps must stay inactive (uncond/SLG/substep guard!)
    {
      HessianCaptureConfig icfg{};
      icfg.device = 0;
      icfg.out_dir = dir / "hess_inactive_step";
      icfg.model_cfg = cfg;
      icfg.checkpoint_hash = fake_hash;
      icfg.capture_steps = {};
      HessianCapture icap(icfg);
      icap.begin_step(-1);
      require(!icap.is_recording_active(), "begin_step(-1) must deactivate recording even when capture_steps is empty");
      icap.record_qkv(0, d_qkv_buf, s_tot, 0, sizes, stream);
      icap.flush_layer(0, stream);
      icap.finalize(stream);
      require(!fs::exists(icfg.out_dir / "dense" / "video" / "layer_00_qkv.safetensors"),
              "begin_step(-1) must record 0 dense tokens");
    }

    // NaN & Inf fail-fast kill-proof + RAII .moe_stage cleanup on throw!
    for (float bad_val : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
      std::vector<__nv_bfloat16> x_bad = x_moe_h0;
      x_bad[7] = __float2bfloat16_rn(bad_val);
      stage.upload(d_h0_buf, x_bad.data(), h0_b, stream);
      const fs::path bdir = dir / (std::isnan(bad_val) ? "hess_nan_fail" : "hess_inf_fail");
      {
        HessianCaptureConfig bcfg{};
        bcfg.device = 0;
        bcfg.out_dir = bdir;
        bcfg.model_cfg = cfg;
        bcfg.checkpoint_hash = fake_hash;
        bcfg.capture_steps = {0};
        HessianCapture bcap(bcfg);
        bcap.begin_step(0);
        const std::string err = check::error_of([&] {
          bcap.record_moe_w13(1, 0, d_h0_buf, 8, stream);
          bcap.flush_layer(1, stream);
        });
        require(!err.empty(), "NaN/Inf activation must throw fail-fast before Gram flush");
      }
      require(!fs::exists(bdir / ".moe_stage"),
              "non-finalized HessianCapture destructor must clean up .moe_stage/ with 0 orphans");
      require(!fs::exists(bdir / "layer_01_w13.safetensors"),
              "NaN/Inf fail-fast must not commit corrupt H_tri files");
    }

    dev.release();

    // 2. Full 2-step Dit::forward Hessian capture on mini 4-layer model (2 MM + 2 MoE) + mm_down & modality_* coverage
    MiniHarness h;
    h.init(dir / "e2e_hess", profile, stream);
    const fs::path e2e_hdir = dir / "hess_e2e_4layer";
    {
      HessianCaptureConfig ecfg{};
      ecfg.device = 0;
      ecfg.out_dir = e2e_hdir;
      ecfg.model_cfg = h.cfg;
      ecfg.checkpoint_hash = h.ckpt_hash;
      ecfg.capture_steps = {0, 1};
      ecfg.provenance = {.dataset_repo = std::string(k_calib_dataset_repo),
                         .family_path = std::string(k_calib_family_path),
                         .manifest_sha256 = "0123456789abcdef",
                         .dataset_rev = std::string(k_calib_dataset_rev)};
      HessianCapture hcap(ecfg);
      require(hcap.vram_bytes() == HessianCapture::required_vram_bytes(h.cfg),
              "E2E Hessian capture vram_bytes() must match required_vram_bytes() exactly");
      h.dit.set_hessian_capture(&hcap);
      h.stage.upload(h.d_vid, h.init_vid_h.data(), h.vid_elems * sizeof(float), stream);
      h.stage.upload(h.d_aud, h.init_aud_h.data(), h.aud_elems * sizeof(float), stream);
      auto eval_fn = [&](const VelocityEval& ev) { h.run_eval(ev, &hcap, stream); };
      auto noop_step = [](int, int, double) {};
      run_sampling_loop(h.make_req(model::Sampler::euler, 2, nullptr), h.sampler_arena, eval_fn, noop_step, stream);
      h.dit.set_hessian_capture(nullptr);
      gpu::sync_download(stream);
      hcap.finalize(stream);
    }
    h.release(stream);

    // Verify all 4 MoE H_tri files + dense mm_down & modality_{gate_up,down} files + manifest provenance!
    for (int l : {1, 2}) {
      for (const char* tag : {"w13", "w2"}) {
        const fs::path p = e2e_hdir / (std::string("layer_0") + std::to_string(l) + "_" + tag + ".safetensors");
        require(fs::is_regular_file(p), "missing MoE H_tri file: " + p.string());
        const Safetensors st(p);
        const TensorView& tv = st.at("H_tri");
        const int dim = (std::string_view(tag) == "w13") ? h.cfg.moe_d_head() : h.cfg.expert_intermediate;
        const std::size_t tri_len = packed_upper_tri_elems(dim);
        require(tv.dtype == Dtype::f32 && tv.shape.size() == 2 && tv.shape[0] == h.cfg.moe_heads &&
                    tv.shape[1] == static_cast<std::int64_t>(tri_len),
                "E2E H_tri shape mismatch for " + p.filename().string());
        const auto* ptr = reinterpret_cast<const float*>(tv.data);
        for (int hd = 0; hd < h.cfg.moe_heads; ++hd) {
          const std::vector<float> full =
              unpack_upper_tri_f32_test(std::span<const float>(ptr + hd * tri_len, tri_len), dim);
          std::vector<double> psd(full.begin(), full.end());
          require(damp_and_cholesky_f64(psd, dim, 0.0, 1e-6), "E2E MoE H_tri failed PSD check");
        }
      }
    }
    for (const char* grp : {"video", "audio"}) {
      require(fs::is_regular_file(e2e_hdir / "dense" / grp / "layer_00_mm_down.safetensors"),
              "missing dense mm_down ConvRot H_tri");
      require(fs::is_regular_file(e2e_hdir / "dense" / grp / "layer_03_mm_down.safetensors"),
              "missing dense layer_03 mm_down ConvRot H_tri");
      require(fs::is_regular_file(e2e_hdir / "dense" / grp / "layer_01_modality_gate_up.safetensors"),
              "missing dense modality_gate_up ConvRot H_tri");
      require(fs::is_regular_file(e2e_hdir / "dense" / grp / "layer_01_modality_down.safetensors"),
              "missing dense modality_down ConvRot H_tri");
    }
    {
      std::ifstream mf(e2e_hdir / "manifest.json");
      require(bool(mf), "missing top-level manifest.json");
      const nlohmann::json mj = nlohmann::json::parse(mf);
      require(mj.at("family") == "magi2" && mj.at("schema") == "H_tri" &&
                  mj.at("dense_layout") == "convrot_block_diag" && mj.at("checkpoint_hash") == h.ckpt_hash,
              "top-level manifest.json header mismatch");
      require(mj.at("provenance").at("dataset_repo").get<std::string>() == k_calib_dataset_repo &&
                  mj.at("provenance").at("family_path").get<std::string>() == k_calib_family_path &&
                  mj.at("provenance").at("manifest_sha256").get<std::string>() == "0123456789abcdef",
              "manifest provenance fields mismatch");
      validate_hessian_output_dir(e2e_hdir, h.ckpt_hash);
      require(!check::error_of([&] { validate_hessian_output_dir(e2e_hdir, "different_hash"); }).empty(),
              "reusing captured Hessian dir with different checkpoint_hash must fail");
    }
  }
  vram_scope.check_clean("hessian_oracle");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "hessian_oracle: memory ledger unhealthy");
  std::printf(
      "PASS magi2_observer_resume_hessian: FP64 ConvRot-256 + MoE Gram oracle + multi-clip + AV/head isolation + "
      "NaN fail-fast + E2E 4-layer ok\n");
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("magi2_observer_resume_hessian", [&] {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
      throw check::Skip{"no CUDA device"};
    }
    CUDA_CHECK(cudaSetDevice(0));
    const check::ScratchDir tmp("magi2_observer_resume_hessian");
    const gpu::Profile profile = gpu::pick(gpu::read(0), {});
    gpu::Stream stream(true);

    // One-time cuBLASLt / CUDA context warmup so VramScope measures real allocator leaks, not driver lazy init.
    {
      MiniHarness warm;
      warm.init(tmp.dir / "warm", profile, stream);
      warm.stage.upload(warm.d_vid, warm.init_vid_h.data(), warm.vid_elems * sizeof(float), stream);
      warm.stage.upload(warm.d_aud, warm.init_aud_h.data(), warm.aud_elems * sizeof(float), stream);
      auto eval_fn = [&](const VelocityEval& ev) { warm.run_eval(ev, nullptr, stream); };
      auto noop = [](int, int, double) {};
      run_sampling_loop(warm.make_req(model::Sampler::euler, 1, nullptr), warm.sampler_arena, eval_fn, noop, stream);
      warm.release(stream);
    }

    if (argc == 3 && std::string_view(argv[1]) == "--export-hessians") {
      const fs::path export_dir = fs::path(argv[2]);
      MiniHarness h;
      h.init(tmp.dir / "export", profile, stream);
      HessianCaptureConfig ecfg{};
      ecfg.out_dir = export_dir;
      ecfg.model_cfg = h.cfg;
      ecfg.checkpoint_hash = h.ckpt_hash;
      ecfg.capture_steps = {0, 1};
      HessianCapture hcap(ecfg);
      h.dit.set_hessian_capture(&hcap);
      h.stage.upload(h.d_vid, h.init_vid_h.data(), h.vid_elems * sizeof(float), stream);
      h.stage.upload(h.d_aud, h.init_aud_h.data(), h.aud_elems * sizeof(float), stream);
      auto eval_fn = [&](const VelocityEval& ev) { h.run_eval(ev, &hcap, stream); };
      auto noop = [](int, int, double) {};
      run_sampling_loop(h.make_req(model::Sampler::euler, 2, nullptr), h.sampler_arena, eval_fn, noop, stream);
      h.dit.set_hessian_capture(nullptr);
      gpu::sync_download(stream);
      hcap.finalize(stream);
      h.release(stream);
      return;
    }

    test_observer_lifecycle_early_stop_abort_and_throw(tmp.dir, profile, stream);
    test_bit_exact_resume_roundtrip(tmp.dir, profile, stream);
    test_hessian_fp64_oracle_and_kill_proofs(tmp.dir, profile, stream);
  });
}

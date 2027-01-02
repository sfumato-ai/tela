#include "common/test_support.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "l0/magi2_test_fixture.h"
#include "lora/types.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/hessian_capture.h"
#include "models/magi2/pipeline.h"
#include "models/magi2/sampling.h"
#include "models/magi2/schedule.h"
#include "plan/cache.h"
#include "models/magi2/turbo_vaed.h"
#include "models/magi2/vram_plan.h"
#include "models/qwen35/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

namespace {

using namespace tela;
using namespace tela::models::magi2;
using namespace tela::test::magi2;
namespace fs = std::filesystem;
using check::require;

LoraDeltaSpec make_lora_spec(std::string name, int slices, int rows, int cols, int rank, std::uint64_t seed) {
  LoraDeltaSpec d{};
  d.name = std::move(name);
  d.slices = slices;
  d.rows = rows;
  d.cols = cols;
  d.rank = rank;
  d.alpha = static_cast<float>(rank);
  d.down.resize(std::size_t(slices) * std::size_t(rank) * std::size_t(cols));
  d.up.resize(std::size_t(slices) * std::size_t(rows) * std::size_t(rank));
  for (std::size_t i = 0; i < d.down.size(); ++i) d.down[i] = bf16::to_f32(bf16::from_f32(det_val(seed + 1, i, 0.02f)));
  for (std::size_t i = 0; i < d.up.size(); ++i) d.up[i] = bf16::to_f32(bf16::from_f32(det_val(seed + 2, i, 0.02f)));
  return d;
}

fs::path write_lora_file(const fs::path& path, const std::vector<LoraDeltaSpec>& specs, const Config& c) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  auto push_bf16 = [&](const std::string& name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
    std::vector<std::byte> buf(vals.size() * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < vals.size(); ++i) u[i] = bf16::from_f32(vals[i]);
    const std::byte* p = buf.data();
    const std::size_t n = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::bf16, std::move(shape), p, n});
  };

  for (const LoraDeltaSpec& d : specs) {
    if (d.slices == 1) {
      push_bf16(d.name + ".lora_A.weight", {d.rank, d.cols}, d.down);
      push_bf16(d.name + ".lora_B.weight", {d.rows, d.rank}, d.up);
    } else {
      push_bf16(d.name + ".lora_A.weight", {d.slices, d.rank, d.cols}, d.down);
      push_bf16(d.name + ".lora_B.weight", {d.slices, d.rows, d.rank}, d.up);
    }
  }

  std::vector<float> dummy_a(std::size_t(4) * std::size_t(c.moe_d_head()), 0.5f);
  std::vector<float> dummy_b(std::size_t(2 * c.expert_intermediate) * 4u, 0.5f);
  push_bf16("block.layers.1.mlp.moe_mlp.W_gate_up.lora_A.weight", {4, c.moe_d_head()}, dummy_a);
  push_bf16("block.layers.1.mlp.moe_mlp.W_gate_up.lora_B.weight", {2 * c.expert_intermediate, 4}, dummy_b);

  write_safetensors(path, views);
  return path;
}

struct DevInputs {
  Arena mem;
  float* video_in = nullptr;
  float* audio_in = nullptr;
  __nv_bfloat16* text_in = nullptr;
  float* coords = nullptr;
  float* raw_t = nullptr;
  std::int32_t* perm = nullptr;
  std::int32_t* inv_perm = nullptr;
  float* video_out = nullptr;
  float* audio_out = nullptr;
  int total_rows = 0;
  int valid_rows = 0;
  std::array<int, 3> sizes{};

  ForwardInput view(float sigma = 0.6f, int fps_mode = 25, bool spark = false) const noexcept {
    ForwardInput f{};
    f.video_rows_f32 = video_in;
    f.audio_rows_f32 = audio_in;
    f.text_rows_bf16 = text_in;
    f.coords_f32 = coords;
    f.raw_t_f32 = raw_t;
    f.perm = perm;
    f.inv_perm = inv_perm;
    f.video_out_f32 = video_out;
    f.audio_out_f32 = audio_out;
    f.total_rows = total_rows;
    f.valid_rows = valid_rows;
    f.sizes = sizes;
    f.fps_mode = fps_mode;
    f.sigma = sigma;
    f.spark_enabled = spark;
    return f;
  }
};

DevInputs make_dev_inputs(const Config& c, int lat_t, int lat_h, int lat_w, int n_audio, int l_text, int pad_rows,
                          cudaStream_t stream) {
  const int n_video = lat_t * lat_h * lat_w;
  const int valid = n_video + n_audio + l_text;
  const int total = valid + pad_rows;
  DevInputs d{};
  d.total_rows = total;
  d.valid_rows = valid;
  d.sizes = {n_video, n_audio, l_text + pad_rows};

  std::vector<float> vid_h(std::size_t(n_video) * c.video_in_channels);
  std::vector<float> aud_h(std::size_t(n_audio) * c.audio_in_channels);
  std::vector<std::uint16_t> txt_h(std::size_t(l_text + pad_rows) * c.text_in_channels, 0);
  for (std::size_t i = 0; i < vid_h.size(); ++i) vid_h[i] = det_val(7001, i, 0.5f);
  for (std::size_t i = 0; i < aud_h.size(); ++i) aud_h[i] = det_val(7002, i, 0.5f);
  for (std::size_t i = 0; i < std::size_t(l_text) * c.text_in_channels; ++i) {
    txt_h[i] = bf16::from_f32(det_val(7003, i, 0.3f));
  }

  std::vector<RopeCoord> coords_h = build_multimodal_coords({lat_t, lat_h, lat_w}, 25.0, n_audio, l_text, {}, pad_rows);
  std::vector<float> raw_t_h(static_cast<std::size_t>(total), 0.0f);
  std::fill_n(raw_t_h.data(), n_video, 0.7f);
  std::fill_n(raw_t_h.data() + n_video, n_audio, 0.5f);
  std::vector<std::int32_t> perm_h(static_cast<std::size_t>(total));
  for (int i = 0; i < total; ++i) perm_h[static_cast<std::size_t>(i)] = i;

  std::size_t off = 0;
  auto take = [&](std::size_t b) -> std::size_t {
    off = round_up(off, 256u);
    const std::size_t r = off;
    off += b;
    return r;
  };
  const std::size_t o_vi = take(vid_h.size() * sizeof(float));
  const std::size_t o_ai = take(aud_h.size() * sizeof(float));
  const std::size_t o_ti = take(txt_h.size() * sizeof(std::uint16_t));
  const std::size_t o_co = take(coords_h.size() * sizeof(RopeCoord));
  const std::size_t o_rt = take(raw_t_h.size() * sizeof(float));
  const std::size_t o_pe = take(perm_h.size() * sizeof(std::int32_t));
  const std::size_t o_ip = take(perm_h.size() * sizeof(std::int32_t));
  const std::size_t o_vo = take(vid_h.size() * sizeof(float));
  const std::size_t o_ao = take(aud_h.size() * sizeof(float));
  d.mem.resize(round_up(off, 256u));

  d.video_in = reinterpret_cast<float*>(d.mem.at(o_vi));
  d.audio_in = reinterpret_cast<float*>(d.mem.at(o_ai));
  d.text_in = reinterpret_cast<__nv_bfloat16*>(d.mem.at(o_ti));
  d.coords = reinterpret_cast<float*>(d.mem.at(o_co));
  d.raw_t = reinterpret_cast<float*>(d.mem.at(o_rt));
  d.perm = reinterpret_cast<std::int32_t*>(d.mem.at(o_pe));
  d.inv_perm = reinterpret_cast<std::int32_t*>(d.mem.at(o_ip));
  d.video_out = reinterpret_cast<float*>(d.mem.at(o_vo));
  d.audio_out = reinterpret_cast<float*>(d.mem.at(o_ao));

  PinnedUploader up("test_inputs");
  up.upload(d.video_in, vid_h.data(), vid_h.size() * sizeof(float), stream);
  up.upload(d.audio_in, aud_h.data(), aud_h.size() * sizeof(float), stream);
  up.upload(d.text_in, txt_h.data(), txt_h.size() * sizeof(std::uint16_t), stream);
  up.upload(d.coords, coords_h.data(), coords_h.size() * sizeof(RopeCoord), stream);
  up.upload(d.raw_t, raw_t_h.data(), raw_t_h.size() * sizeof(float), stream);
  up.upload(d.perm, perm_h.data(), perm_h.size() * sizeof(std::int32_t), stream);
  up.upload(d.inv_perm, perm_h.data(), perm_h.size() * sizeof(std::int32_t), stream);
  return d;
}

std::pair<std::vector<float>, std::vector<float>> download_outputs(const DevInputs& d, const Config& c,
                                                                   cudaStream_t stream) {
  std::vector<float> vo(std::size_t(d.sizes[0]) * c.video_in_channels);
  std::vector<float> ao(std::size_t(d.sizes[1]) * c.audio_in_channels);
  PinnedUploader dl("test_dl");
  dl.download(vo.data(), d.video_out, vo.size() * sizeof(float), stream);
  dl.download(ao.data(), d.audio_out, ao.size() * sizeof(float), stream);
  for (float v : vo) require(std::isfinite(v), "v_video must be finite");
  for (float v : ao) require(std::isfinite(v), "v_audio must be finite");
  return {std::move(vo), std::move(ao)};
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "rel_l2 size mismatch");
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double diff = double(a[i]) - double(b[i]);
    num += diff * diff;
    den += double(b[i]) * double(b[i]);
  }
  return std::sqrt(num / std::max(den, 1e-24));
}

void test_scenario1_and_2_lora_and_graph_key(const fs::path& base_ckpt, const fs::path& fused_ckpt,
                                             const fs::path& lora_path, const Config& cfg, const gpu::Profile& prof,
                                             cudaStream_t stream) {
  DevInputs in = make_dev_inputs(cfg, 2, 2, 2, 4, 4, 2, stream);
  DevInputs in2 = make_dev_inputs(cfg, 2, 2, 2, 4, 4, 2, stream);

  Dit base_dit;
  WeightLoadOptions lo{};
  lo.budget.vram_cap_bytes = 0u;
  base_dit.load(base_ckpt, lo, prof, stream);
  base_dit.set_cuda_graph(plan::CudaGraph::on);
  base_dit.forward(in.view(0.6f), stream);
  const auto [base_v, base_a] = download_outputs(in, cfg, stream);

  Dit fused_dit;
  fused_dit.load(fused_ckpt, lo, prof, stream);
  fused_dit.set_cuda_graph(plan::CudaGraph::off);
  fused_dit.forward(in.view(0.6f), stream);
  const auto [fused_v, fused_a] = download_outputs(in, cfg, stream);
  require(rel_l2(fused_v, base_v) > 1e-3, "LoRA must meaningfully perturb output");
  fused_dit.release_all();

  lora::File lf{};
  lf.path = lora_path;
  lf.strength = 1.0f;
  lf.apply = lora::Apply::branch;
  lf.sigma = lora::SigmaGate{0.3f, 0.9f};
  lf.blocks.set(2);
  base_dit.set_loras(std::span<const lora::File>(&lf, 1), stream);
  const int caps_before = base_dit.graph_captures();

  base_dit.forward(in.view(0.6f), stream);
  const auto [br_v, br_a] = download_outputs(in, cfg, stream);
  constexpr double k_bf16_lora_branch_tol = 4e-3;
  const double err_v = rel_l2(br_v, fused_v);
  const double err_a = rel_l2(br_a, fused_a);
  require(err_v <= k_bf16_lora_branch_tol, "v3+v4 LoRA branch video rel_l2=" + std::to_string(err_v) + " > 4e-3");
  require(err_a <= k_bf16_lora_branch_tol, "v3+v4 LoRA branch audio rel_l2=" + std::to_string(err_a) + " > 4e-3");
  require(base_dit.graph_captures() == caps_before + 1, "first LoRA forward must capture 1 graph");

  const int replays_before = base_dit.graph_replays();
  base_dit.forward(in.view(0.1f), stream);
  const auto [off_v, off_a] = download_outputs(in, cfg, stream);
  require(base_dit.graph_captures() == caps_before + 1 && base_dit.graph_replays() == replays_before + 1,
          "sigma gate change must replay SINGLE CUDA Graph without recapture");
  require(rel_l2(off_v, base_v) <= 1e-4 && rel_l2(off_a, base_a) <= 1e-4,
          "out-of-window sigma must match base model");

  auto check_recapture = [&](const ForwardInput& f, cudaStream_t s, const char* tag) {
    const int before = base_dit.graph_captures();
    base_dit.forward(f, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    require(base_dit.graph_captures() == before + 1, std::string("GraphKey mutation must recapture: ") + tag);
  };

  auto f = in.view(0.6f);
  f.fps_mode = 12;
  check_recapture(f, stream, "fps_mode");
  f.spark_enabled = true;
  check_recapture(f, stream, "spark_enabled");
  f.video_rows_f32 = in2.video_in;
  check_recapture(f, stream, "video_in_ptr");
  f.audio_rows_f32 = in2.audio_in;
  check_recapture(f, stream, "audio_in_ptr");
  f.text_rows_bf16 = in2.text_in;
  check_recapture(f, stream, "text_in_ptr");
  f.coords_f32 = in2.coords;
  check_recapture(f, stream, "coords_ptr");
  f.raw_t_f32 = in2.raw_t;
  check_recapture(f, stream, "raw_t_ptr");
  f.perm = in2.perm;
  check_recapture(f, stream, "perm_ptr");
  f.inv_perm = in2.inv_perm;
  check_recapture(f, stream, "inv_perm_ptr");
  f.video_out_f32 = in2.video_out;
  check_recapture(f, stream, "video_out_ptr");
  f.audio_out_f32 = in2.audio_out;
  check_recapture(f, stream, "audio_out_ptr");

  DevInputs in_small = make_dev_inputs(cfg, 1, 2, 2, 2, 2, 0, stream);
  check_recapture(in_small.view(0.6f), stream, "sequence_shape");

  gpu::Stream alt_stream(true);
  check_recapture(in_small.view(0.6f), alt_stream, "stream_ptr");

  base_dit.set_loras({}, stream);
  check_recapture(in_small.view(0.6f), alt_stream, "lora_generation");

  base_dit.release_all();
  std::printf("PASS scenario 1 & 2: v3+v4 LoRA (:sigma/:blocks, 0 MoE, rel_l2=%.5f/%.5f) + GraphKey mutations\n",
              err_v, err_a);
}

void test_scenario3_and_4_pipeline_atomic_rollback_and_lifecycle(const fs::path& base_ckpt, const fs::path& scratch,
                                                                 const gpu::Profile& prof, cudaStream_t stream) {
  const engine::Family fam = models::magi2::family();
  require(std::string_view(fam.name) == "magi2", "family name must be magi2");
  {
    const Safetensors st(base_ckpt);
    const auto spec = fam.probe(st);
    require(spec.has_value() && std::string_view(spec->family) == "magi2" && spec->supports_video && spec->supports_audio,
            "family::probe failed on mini MAGI-2 checkpoint");
  }

  {
    auto warm = fam.create();
    engine::Options o{};
    o.checkpoint = base_ckpt;
    o.device = 0;
    o.has_explicit_vram_budget = true;
    o.vram_budget_bytes = std::size_t(1024) << 20;
    warm->configure(o, prof, stream, nullptr, nullptr);
    warm->release_vram(stream);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t vram_before = cuda::device_vram_info(0).free_bytes;
  const std::size_t pin_before = Pinned::total_pinned_bytes();

  {
    auto pipe = fam.create();
    engine::Options good{};
    good.checkpoint = base_ckpt;
    good.device = 0;
    good.has_explicit_vram_budget = true;
    good.vram_budget_bytes = std::size_t(1024) << 20;
    good.extra = {"fps=12.5", "aspect-ratio=9:16", "resolution=540p", "audio-shift=3.0"};
    fam.validate(good);
    pipe->configure(good, prof, stream, nullptr, nullptr);
    require(pipe->spec().default_fps == 12.5f, "spec().default_fps must reflect configured --fps 12.5");
    const engine::RenderMeta meta_ok = pipe->meta();

    engine::Options kebab_and_under = good;
    kebab_and_under.extra = {"fps=25", "aspect_ratio=16:9", "audio_shift=3.0"};
    fam.validate(kebab_and_under);

    engine::Options bad_lora = good;
    lora::File missing{};
    missing.path = scratch / "nonexistent_lora.safetensors";
    bad_lora.loras = {missing};
    require(!check::error_of([&] { pipe->configure(bad_lora, prof, stream, nullptr, nullptr); }).empty(),
            "bad LoRA must throw");

    const fs::path bad_stats = scratch / "nan_stats.safetensors";
    {
      std::vector<float> mean(64, std::numeric_limits<float>::quiet_NaN());
      std::vector<float> std_v(64, 1.0f);
      const std::vector<std::pair<std::string, TensorView>> tv = {
          {"mean", TensorView{Dtype::f32, {64}, reinterpret_cast<const std::byte*>(mean.data()), mean.size() * 4}},
          {"std", TensorView{Dtype::f32, {64}, reinterpret_cast<const std::byte*>(std_v.data()), std_v.size() * 4}},
      };
      write_safetensors(bad_stats, tv);
    }
    engine::Options bad_s = good;
    bad_s.extra = {"audio-latent-stats=" + parse::utf8_from_path(bad_stats)};
    require(!check::error_of([&] { pipe->configure(bad_s, prof, stream, nullptr, nullptr); }).empty(),
            "NaN audio-latent-stats must throw");

    engine::Options bad_turbo = good;
    bad_turbo.extra = {"turbo-vae=" + parse::utf8_from_path(scratch / "nonexistent_turbo.safetensors")};
    require(!check::error_of([&] { pipe->configure(bad_turbo, prof, stream, nullptr, nullptr); }).empty(),
            "missing --turbo-vae must fail fast in configure() before sampling");

    engine::Options half_audio = good;
    half_audio.extra = {"audio-vae=" + parse::utf8_from_path(scratch / "fake_ear_vae.safetensors")};
    require(!check::error_of([&] { pipe->configure(half_audio, prof, stream, nullptr, nullptr); }).empty(),
            "half-specified --audio-vae without --audio-latent-stats must throw");

    {
      std::vector<std::uint8_t> dummy_vid(48u * 3u, 0u);
      tela_inputs bad_vid{};
      bad_vid.guide = dummy_vid.data();
      bad_vid.guide_frames = 48;
      bad_vid.guide_width = 1;
      bad_vid.guide_height = 1;
      bad_vid.prompt = "hi";
      const std::string verr_fps = check::error_of([&] { (void)pipe->render(bad_vid, stream, nullptr, nullptr); });
      require(verr_fps.find("invalid reference video dimensions or fps") != std::string::npos,
              "zero-fps video ref must fail fast before encode/sample, got: " + verr_fps);

      bad_vid.guide_fps = 24.0f;
      const std::string verr_vae = check::error_of([&] { (void)pipe->render(bad_vid, stream, nullptr, nullptr); });
      require(verr_vae.find("--video-vae") != std::string::npos,
              "video ref without --video-vae must fail fast before encode/sample, got: " + verr_vae);

      std::vector<float> dummy_pcm(88200u * 2u, 0.0f);
      tela_inputs bad_aud{};
      bad_aud.audio = dummy_pcm.data();
      bad_aud.audio_samples = 88200;
      bad_aud.audio_rate = 44100;
      bad_aud.audio_channels = 2;
      bad_aud.prompt = "hi";
      const std::string aerr = check::error_of([&] { (void)pipe->render(bad_aud, stream, nullptr, nullptr); });
      require(aerr.find("audio references") != std::string::npos && aerr.find("--audio-vae") != std::string::npos,
              "audio ref without --audio-vae must fail fast before encode/sample, got: " + aerr);
    }

    engine::Options bad_dev = good;
    bad_dev.device = 99;
    require(!check::error_of([&] { pipe->configure(bad_dev, prof, stream, nullptr, nullptr); }).empty(),
            "bad CUDA device must throw");

    const fs::path bad_ckpt = scratch / "corrupt_ckpt.safetensors";
    {
      std::FILE* fp = os::open_file_write(bad_ckpt);
      require(fp != nullptr, "create corrupt ckpt");
      const char garbage[] = "not_a_safetensors_file";
      require(std::fwrite(garbage, 1, sizeof(garbage), fp) == sizeof(garbage), "write corrupt ckpt");
      require(std::fclose(fp) == 0, "close corrupt ckpt");
    }
    engine::Options bad_c = good;
    bad_c.checkpoint = bad_ckpt;
    require(!check::error_of([&] { pipe->configure(bad_c, prof, stream, nullptr, nullptr); }).empty(),
            "corrupt checkpoint must throw");

    require(pipe->meta().model == meta_ok.model && pipe->meta().quant == meta_ok.quant,
            "failed configure must roll back cleanly leaving live pipeline intact");

    pipe->free_vram(stream);
    require(pipe->vram_mapped_bytes() == 0, "free_vram must release all mapped VRAM");
    pipe->configure(good, prof, stream, nullptr, nullptr);
    require(pipe->vram_mapped_bytes() == 0,
            "cold/parked configure must prepare layout only (0 VRAM until first render)");
    pipe->release_vram(stream);
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "ledger healthy after full pipeline lifecycle");
  require(Pinned::total_pinned_bytes() == pin_before, "zero leaked pinned bytes after pipeline lifecycle");
  const std::size_t vram_after = cuda::device_vram_info(0).free_bytes;
  const std::size_t vram_delta = (vram_before >= vram_after) ? (vram_before - vram_after) : (vram_after - vram_before);
  require(vram_delta == 0, "zero leaked VRAM bytes after pipeline lifecycle");
  std::printf("PASS scenario 3 & 4: atomic configure rollback + zero-leak full lifecycle\n");
}

void test_scenario5_6_7_cancel_tier2_strict_and_residency_parity(const fs::path& base_ckpt, const Config& cfg,
                                                                 const gpu::Profile& prof, cudaStream_t stream) {
  DevInputs in = make_dev_inputs(cfg, 2, 2, 2, 4, 4, 0, stream);

  Dit ref_dit;
  WeightLoadOptions lo_res{};
  lo_res.budget.vram_cap_bytes = 0u;
  ref_dit.load(base_ckpt, lo_res, prof, stream);
  ref_dit.forward(in.view(0.6f), stream);
  const auto [ref_v, ref_a] = download_outputs(in, cfg, stream);
  ref_dit.release_all();

  {
    const std::size_t slab_cap = std::size_t(64) << 20;
    const std::size_t pin_cap = std::size_t(70) << 20;
    const admission::Ledger::Budget tight_pin(
        cuda::memory_ledger(),
        {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::pin, 0}, 0, pin_cap}});

    Dit stream_dit;
    WeightLoadOptions lo_str{};
    lo_str.budget.allow_resident_weights = false;
    lo_str.budget.host_pin_budget_bytes = std::size_t(512) << 20;
    lo_str.slab_max_bytes = slab_cap;
    stream_dit.load(base_ckpt, lo_str, prof, stream);
    require(stream_dit.weights().summary().tier1_partial_pin && stream_dit.weights().summary().tier2_pieces > 0,
            "scenario 6 requires Tier-1 partial-pin spillover to Tier-2");

    std::atomic<bool> cancel{true};
    stream_dit.set_cancel_flag(&cancel);
    const std::string cerr = check::error_of([&] { stream_dit.forward(in.view(0.6f), stream); });
    require(!cerr.empty(), "mid-step cancel must abort streamed forward");

    cancel.store(false);
    stream_dit.forward(in.view(0.6f), stream);
    const auto [s_v, s_a] = download_outputs(in, cfg, stream);
    require(rel_l2(s_v, ref_v) <= 1e-4 && rel_l2(s_a, ref_a) <= 1e-4,
            "post-cancel Tier-1/Tier-2 streamed forward must match Tier-0 resident");

    stream_dit.forward(in.view(0.6f), stream);
    const auto [s2_v, s2_a] = download_outputs(in, cfg, stream);
    require(rel_l2(s2_v, ref_v) <= 1e-4 && rel_l2(s2_a, ref_a) <= 1e-4,
            "consecutive streamed pass must match Tier-0 resident");

    // Stream switch & destroy regression: RingKey must include stream_ptr so destroying s1
    // before forwarding on s2 rebuilds Ring cleanly instead of recording on destroyed s1.
    {
      {
        gpu::Stream s1(true);
        stream_dit.forward(in.view(0.6f), s1);
        CUDA_CHECK(cudaStreamSynchronize(s1));
      }
      gpu::Stream s2(true);
      stream_dit.forward(in.view(0.6f), s2);
      const auto [sw_v, sw_a] = download_outputs(in, cfg, s2);
      require(rel_l2(sw_v, ref_v) <= 1e-4 && rel_l2(sw_a, ref_a) <= 1e-4,
              "stream switch after destroying prior stream must match Tier-0 resident");
    }

    // Tight admission::Ledger::Budget VRAM ceiling step-down + explicit vram_cap_bytes clamp.
    {
      Dit capped_dit;
      WeightLoadOptions lo_cap{};
      lo_cap.budget.allow_resident_weights = false;
      lo_cap.budget.host_pin_budget_bytes = std::size_t(512) << 20;
      capped_dit.load(base_ckpt, lo_cap, prof, stream);
      const std::size_t slot_b = capped_dit.weights().stream_pieces().slot_bytes;
      require(slot_b > 0u && capped_dit.weights().stream_pieces().copies.size() > 2u,
              "tight-budget test requires > 2 streamed pieces");

      const std::size_t scratch_need = capped_dit.scratch_bytes(in.total_rows, in.valid_rows, in.sizes, false);
      const std::array<admission::Resource, 1> dev0_res{admission::Resource{admission::ResourceKind::device, 0}};
      cuda::memory_ledger().refresh(cuda::observe_memory, false, dev0_res);
      const auto dev_acct = cuda::memory_ledger().inspect(dev0_res[0]);
      const std::size_t owned =
          dev_acct.has_value() ? std::max(dev_acct->account.owned_bytes, dev_acct->account.observed_used_bytes) : 0u;
      const std::size_t margin = std::min<std::size_t>(slot_b / 2u, std::size_t(4) << 20);
      const std::size_t tight_cap = owned + scratch_need + 2u * slot_b + margin;
      {
        const admission::Ledger::Budget tight_vram(
            cuda::memory_ledger(),
            {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::device, 0}, 0, tight_cap}});
        capped_dit.prepare_workspace(in.total_rows, in.valid_rows, in.sizes, false);
        require(capped_dit.ring_bytes() == 2u * slot_b,
                "prepare_workspace must step down ring_slots to min_slots=2 under tight Ledger VRAM cap");
        capped_dit.forward(in.view(0.6f), stream);
        const auto [cv, ca] = download_outputs(in, cfg, stream);
        require(rel_l2(cv, ref_v) <= 1e-4 && rel_l2(ca, ref_a) <= 1e-4,
                "tight Ledger VRAM cap forward must match Tier-0 resident");
      }

      WeightBudgetConfig b_tight = lo_cap.budget;
      b_tight.allow_resident_weights = true;
      b_tight.vram_cap_bytes = slot_b;
      require(capped_dit.rebudget(slot_b, b_tight, stream), "rebudget to explicit tight positive budget");
      const std::size_t slot_b2 = capped_dit.weights().stream_pieces().slot_bytes;
      require(slot_b2 > 0u && capped_dit.ring_bytes() == 2u * slot_b2,
              "explicit positive vram_cap_bytes must clamp ring_bytes to min_slots=2");
      capped_dit.release_all();
    }

    stream_dit.free_vram(stream);
    WeightBudgetConfig b_full{};
    b_full.vram_cap_bytes = 0u;
    (void)stream_dit.rebudget(std::size_t(1024) << 20, b_full, stream);
    stream_dit.forward(in.view(0.6f), stream);
    const auto [p_v, p_a] = download_outputs(in, cfg, stream);
    require(rel_l2(p_v, ref_v) <= 1e-4 && rel_l2(p_a, ref_a) <= 1e-4,
            "parked -> rebudget -> forward must match Tier-0 resident");
    stream_dit.release_all();

    // WeightBudgetConfig equality + cold configure leaves 0 VRAM mapped until render().
    auto strict_pipe = models::magi2::family().create();
    engine::Options strict_o{};
    strict_o.checkpoint = base_ckpt;
    strict_o.device = 0;
    strict_o.has_explicit_vram_budget = true;
    strict_o.vram_budget_mode = parse::BudgetMode::zero;
    strict_o.vram_budget_bytes = 0;
    strict_o.has_explicit_ram_budget = true;
    strict_o.ram_budget_bytes = std::size_t(512) << 20;
    strict_o.is_strict_fastpath = true;
    strict_pipe->configure(strict_o, prof, stream, nullptr, nullptr);
    require(strict_pipe->vram_mapped_bytes() == 0u,
            "cold configure must prepare layout only (single realize happens on first render)");
    strict_pipe->release_vram(stream);
  }

  std::printf("PASS scenario 5, 6 & 7: cancel unwind + Tier-2 fallback + strict-fastpath + residency parity\n");
}

void test_scenario8_spark_gqa_in_dit(const fs::path& base_ckpt, const Config& cfg, const gpu::Profile& prof,
                                     cudaStream_t stream) {
  // 192 video tokens (3 tiles >= 2) + 16 audio + 16 text = 224 valid tokens.
  DevInputs in = make_dev_inputs(cfg, 3, 8, 8, 16, 16, 0, stream);
  Dit dit;
  WeightLoadOptions lo{};
  lo.budget.vram_cap_bytes = 0u;
  dit.load(base_ckpt, lo, prof, stream);
  dit.set_cuda_graph(plan::CudaGraph::on);

  ForwardInput dense_in = in.view(0.6f);
  dense_in.spark_enabled = false;
  dit.forward(dense_in, stream);
  const auto [dense_v, dense_a] = download_outputs(in, cfg, stream);
  const int caps_after_dense = dit.graph_captures();

  ForwardInput spark_in = in.view(0.6f);
  spark_in.spark_enabled = true;
  spark_in.spark_topk = 0.5f;
  dit.forward(spark_in, stream);
  const auto [spark_v, spark_a] = download_outputs(in, cfg, stream);
  require(dit.graph_captures() == caps_after_dense + 1, "spark_enabled=true must capture a distinct graph");

  // Second Spark call must replay the captured CUDA Graph bit-identically.
  const int replays_before = dit.graph_replays();
  dit.forward(spark_in, stream);
  const auto [spark_v2, spark_a2] = download_outputs(in, cfg, stream);
  require(dit.graph_replays() == replays_before + 1, "second Spark forward must replay CUDA Graph");
  require(spark_v == spark_v2 && spark_a == spark_a2, "Spark graph replay must be bit-exact");

  const double v_err = rel_l2(spark_v, dense_v);
  const double a_err = rel_l2(spark_a, dense_a);
  require(v_err < 0.25 && a_err < 0.25,
          "Spark GQA in Dit must track dense GQA closely (v_err=" + std::to_string(v_err) +
              ", a_err=" + std::to_string(a_err) + ")");

  const std::size_t sb_30k_chunked = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, false, 0, 4096);
  const std::size_t sb_30k = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, false);
  const std::size_t sb_30k_spark = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, true);
  require(sb_30k_chunked > 0u && sb_30k_chunked <= (std::size_t(512) << 20),
          "mini Dit chunked scratch_bytes(30680) must stay tightly bounded (got " + std::to_string(sb_30k_chunked) + ")");
  require(sb_30k > 0u && sb_30k <= (std::size_t(640) << 20),
          "mini Dit scratch_bytes(30680) must stay bounded (got " + std::to_string(sb_30k) + ")");
  require(sb_30k_spark > 0u && sb_30k_spark <= (std::size_t(640) << 20),
          "mini Dit Spark scratch_bytes(30680) must stay bounded (got " + std::to_string(sb_30k_spark) + ")");

  // GraphKey::moe_token_chunk tracking + recapture when moe_token_chunk_ changes via prepare_workspace().
  require(dit.last_graph_key().has_value() && dit.last_graph_key()->moe_token_chunk == dit.moe_token_chunk(),
          "GraphKey must record active moe_token_chunk");
  {
    GraphKey k0 = *dit.last_graph_key();
    GraphKey k1 = k0;
    k1.moe_token_chunk += k_moe_token_chunk_align;
    require(!(k0 == k1), "GraphKey equality must distinguish moe_token_chunk");
  }
  const int caps_before_chunk_change = dit.graph_captures();
  dit.prepare_workspace(16384, 16384, {16000, 192, 192}, false);
  const int expanded_chunk = dit.moe_token_chunk();
  require(expanded_chunk > k_min_moe_token_chunk,
          "prepare_workspace(16384) on roomy GPU must expand moe_token_chunk above k_min_moe_token_chunk");
  dit.forward(spark_in, stream);
  require(dit.graph_captures() == caps_before_chunk_change + 1,
          "changing moe_token_chunk_ via prepare_workspace must invalidate and recapture CUDA Graph");
  require(dit.moe_token_chunk() == expanded_chunk,
          "small forward must preserve moe_token_chunk_ without clobbering CUDA Graph");

  // Streamed make_vram_plan accuracy + prepare_workspace idempotency (ring_arena_ must not be double-subtracted).
  dit.prepare_workspace(8192, 8192, {8000, 96, 96}, false);
  WeightBudgetConfig b_stream{};
  b_stream.allow_resident_weights = false;
  require(dit.rebudget(0u, b_stream, stream), "rebudget(stream-only) must switch mini Dit to streamed ring");
  const std::size_t expected_ring = dit.ring_bytes();
  require(expected_ring > 0u, "streamed mini Dit must require non-zero ring_bytes()");
  WorkloadShape wl30k{};
  wl30k.total_rows = 30680;
  wl30k.valid_rows = 30680;
  wl30k.sizes = {30000, 215, 465};
  const VramPlan vp30k = dit.make_vram_plan(wl30k, 0u, dit.vram_bytes(), b_stream);
  require(vp30k.fits && !vp30k.all_resident && vp30k.weight_vram_target == 0u &&
              vp30k.moe_token_chunk > k_min_moe_token_chunk,
          "make_vram_plan(30680, stream-only) must expand moe_token_chunk when VRAM permits");

  dit.prepare_workspace(30680, 30680, {30000, 215, 465}, false);
  const int streamed_chunk_1 = dit.moe_token_chunk();
  require(streamed_chunk_1 > k_min_moe_token_chunk,
          "streamed prepare_workspace(30680) must expand moe_token_chunk above k_min_moe_token_chunk when VRAM permits");
  dit.prepare_workspace(30680, 30680, {30000, 215, 465}, false);
  require(dit.moe_token_chunk() == streamed_chunk_1,
          "second streamed prepare_workspace must be idempotent (no double-subtraction of ring_arena_)");

  dit.free_vram(stream);
  require(dit.vram_bytes() == 0u && dit.weights().tier1_pinned_bytes() == 0u,
          "Spark Dit free_vram must release spark_perm_arena_, Tier-1 pins, and all VRAM");
  dit.release_all();
  std::printf("PASS scenario 8: Spark GQA inside Dit (v_rel_l2=%.4f, a_rel_l2=%.4f, mini scratch_30k=%.1f MiB, 0 leak)\n",
              v_err, a_err, double(sb_30k) / double(1u << 20));
}

void test_scenario9_all_layer_mm_and_split_merge_lora(const fs::path& base_ckpt, const Config& cfg,
                                                      const fs::path& scratch, const gpu::Profile& prof,
                                                      cudaStream_t stream) {
  const std::vector<LoraDeltaSpec> full_loras = {
      make_lora_spec("block.layers.0.attention.linear_qkv", 3, cfg.qkv_rows(), cfg.hidden, 8, 951),
      make_lora_spec("block.layers.0.attention.linear_proj", 3, cfg.hidden, cfg.q_dim(), 8, 952),
      make_lora_spec("block.layers.0.mlp.gate_up_proj", 3, 2 * cfg.intermediate_size, cfg.hidden, 8, 953),
      make_lora_spec("block.layers.0.mlp.down_proj", 3, cfg.hidden, cfg.intermediate_size, 8, 954),
      make_lora_spec("block.layers.1.mlp.split_linear", 1, cfg.split_merge_intermediate, cfg.hidden, 8, 955),
      make_lora_spec("block.layers.1.mlp.merge_linear", 1, cfg.hidden, cfg.split_merge_intermediate, 8, 956),
  };
  const fs::path fused_ckpt = build_mini_dit_checkpoint(scratch / "fused_all_layers", cfg, &full_loras);
  const fs::path lora_path = write_lora_file(scratch / "mini_all_layers.safetensors", full_loras, cfg);

  DevInputs in = make_dev_inputs(cfg, 2, 2, 2, 4, 4, 0, stream);
  WeightLoadOptions lo{};
  lo.budget.vram_cap_bytes = 0u;

  Dit base_dit;
  base_dit.load(base_ckpt, lo, prof, stream);
  base_dit.set_cuda_graph(plan::CudaGraph::on);
  base_dit.forward(in.view(0.6f), stream);
  const auto [base_v, base_a] = download_outputs(in, cfg, stream);

  Dit fused_dit;
  fused_dit.load(fused_ckpt, lo, prof, stream);
  fused_dit.set_cuda_graph(plan::CudaGraph::off);
  fused_dit.forward(in.view(0.6f), stream);
  const auto [fused_v, fused_a] = download_outputs(in, cfg, stream);
  const double base_dv = rel_l2(fused_v, base_v);
  const double base_da = rel_l2(fused_a, base_a);
  require(base_dv > 1e-3 && base_da > 1e-3,
          "MM 3D + MoE split/merge LoRA must perturb both video and audio outputs");
  fused_dit.release_all();

  lora::File lf{};
  lf.path = lora_path;
  lf.strength = 1.0f;
  lf.apply = lora::Apply::branch;
  lf.sigma = lora::SigmaGate{0.3f, 0.9f};
  lf.blocks.set(0);
  lf.blocks.set(1);
  base_dit.set_loras(std::span<const lora::File>(&lf, 1), stream);

  base_dit.forward(in.view(0.6f), stream);
  const auto [br_v, br_a] = download_outputs(in, cfg, stream);
  const double ev = rel_l2(br_v, fused_v);
  const double ea = rel_l2(br_a, fused_a);
  require(ev <= 6e-3 && ea <= 6e-3 && ev < base_dv * 0.35 && ea < base_da * 0.35,
          "MM 3D + split/merge LoRA branch parity mismatch: ev=" + std::to_string(ev) + " ea=" + std::to_string(ea) +
              " (base_dv=" + std::to_string(base_dv) + " base_da=" + std::to_string(base_da) + ")");

  const int caps_after = base_dit.graph_captures();
  base_dit.forward(in.view(0.1f), stream);
  const auto [off_v, off_a] = download_outputs(in, cfg, stream);
  require(base_dit.graph_captures() == caps_after, "sigma gate off must replay without recapture");
  require(rel_l2(off_v, base_v) <= 1e-4 && rel_l2(off_a, base_a) <= 1e-4, "out-of-window sigma must match base");

  lf.blocks = lora::BlockMask{};
  lf.blocks.set(0);
  base_dit.set_loras(std::span<const lora::File>(&lf, 1), stream);
  base_dit.forward(in.view(0.6f), stream);
  const auto [mm_only_v, mm_only_a] = download_outputs(in, cfg, stream);
  (void)mm_only_a;
  require(rel_l2(mm_only_v, base_v) > 1e-3, "MM-only layer 0 LoRA must perturb output");
  require(rel_l2(mm_only_v, br_v) > 1e-4, "layer 1 split/merge LoRA must contribute non-zero delta");
  base_dit.release_all();

  {
    auto pipe = models::magi2::family().create();
    engine::Options fo{};
    fo.checkpoint = base_ckpt;
    fo.device = 0;
    lora::File fold_f{};
    fold_f.path = lora_path;
    fold_f.strength = 1.0f;
    fold_f.apply = lora::Apply::fold;
    fo.loras = {fold_f};
    pipe->configure(fo, prof, stream, nullptr, nullptr);
    pipe->release_vram(stream);
  }
  std::printf("PASS scenario 9: MM 3D (qkv/proj/gate_up/down) + MoE split/merge LoRA (ev=%.5f, ea=%.5f) + :fold note\n",
              ev, ea);
}

void write_mini_turbo_vaed_ckpt(const fs::path& dir) {
  fs::create_directories(dir);
  struct St {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> vals;
  };
  std::vector<St> store;
  std::uint64_t seq = 500;
  auto add_conv = [&](const std::string& pfx, int co, int ci, int kt, int kh, int kw, bool is_3d) {
    const std::size_t n = std::size_t(co) * ci * kt * kh * kw;
    std::vector<float> w(n);
    const std::uint64_t s = seq++;
    for (std::size_t i = 0; i < n; ++i) w[i] = det_val(s, i, 0.02f);
    std::vector<float> b(static_cast<std::size_t>(co), 0.0f);
    const std::vector<std::int64_t> sh =
        is_3d ? std::vector<std::int64_t>{co, ci, kt, kh, kw} : std::vector<std::int64_t>{co, ci, kh, kw};
    store.push_back({pfx + ".weight", sh, std::move(w)});
    store.push_back({pfx + ".bias", {co}, std::move(b)});
  };
  auto add_res = [&](const std::string& pfx, int ic, int oc) {
    add_conv(pfx + ".conv1.conv", oc, ic, 3, 3, 3, true);
    add_conv(pfx + ".conv2.conv", oc, oc, 3, 3, 3, true);
    if (ic != oc) add_conv(pfx + ".conv_shortcut.conv", oc, ic, 1, 1, 1, true);
  };

  constexpr int c = 16;
  add_conv("decoder.conv_in.conv", c, 48, 3, 3, 3, true);
  add_res("decoder.mid_block.resnets.0", c, c);
  const std::array<bool, 4> has_up = {true, true, true, false};
  const std::array<bool, 4> has_t = {true, true, false, false};
  for (int s = 0; s < 4; ++s) {
    const std::string sp = "decoder.up_blocks." + std::to_string(s) + ".";
    if (has_up[static_cast<std::size_t>(s)]) {
      add_conv(sp + "upsamplers.0.resample.1", c, c, 1, 3, 3, false);
      if (has_t[static_cast<std::size_t>(s)]) add_conv(sp + "upsamplers.0.time_conv.conv", c * 2, c, 3, 1, 1, true);
    }
    add_res(sp + "resnets.0", c, c);
  }
  add_conv("decoder.conv_out.conv", 12, c, 3, 3, 3, true);

  std::vector<std::pair<std::string, TensorView>> views;
  for (const St& t : store) {
    views.push_back({t.name, TensorView{Dtype::f32, t.shape, reinterpret_cast<const std::byte*>(t.vals.data()),
                                        t.vals.size() * sizeof(float)}});
  }
  write_safetensors(dir / "model.safetensors", views);
  nlohmann::json cfg_j = {
      {"decoder_causal", false},
      {"first_chunk_size", 2},
      {"step_size", 2},
      {"resnet_norm_eps", 1e-6},
      {"use_unpatchify", true},
  };
  const std::string text = cfg_j.dump(2) + "\n";
  std::FILE* fp = os::open_file_write(dir / "config.json");
  require(fp != nullptr && std::fwrite(text.data(), 1, text.size(), fp) == text.size() && std::fclose(fp) == 0,
          "write mini TurboVAED config.json");
}

void write_mini_audio_vae_ckpt(const fs::path& ckpt_path, const fs::path& stats_path) {
  struct St {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> vals;
  };
  std::vector<St> store;
  std::uint64_t seq = 800;
  auto push = [&](std::string name, std::vector<std::int64_t> shape, float fill_or_scale, bool constant = false) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n);
    const std::uint64_t s = seq++;
    for (std::size_t i = 0; i < n; ++i) v[i] = constant ? fill_or_scale : det_val(s, i, fill_or_scale);
    store.push_back({std::move(name), std::move(shape), std::move(v)});
  };
  constexpr int dim = 64;
  constexpr int ff_dim = 128;
  const std::array<int, 6> widths = {4, 4, 4, 8, 8, 8};
  const std::array<int, 5> strides = {8, 4, 4, 4, 2};

  push("transformers.layers.0.pre_norm.gamma", {dim}, 1.0f, true);
  push("transformers.layers.0.pre_norm.beta", {dim}, 0.0f, true);
  push("transformers.layers.0.self_attn.to_qkv.weight", {3 * dim, dim}, 0.05f);
  push("transformers.layers.0.self_attn.to_out.weight", {dim, dim}, 0.05f);
  push("transformers.layers.0.ff_norm.gamma", {dim}, 1.0f, true);
  push("transformers.layers.0.ff_norm.beta", {dim}, 0.0f, true);
  push("transformers.layers.0.ff.ff.0.proj.weight", {2 * ff_dim, dim}, 0.05f);
  push("transformers.layers.0.ff.ff.0.proj.bias", {2 * ff_dim}, 0.0f, true);
  push("transformers.layers.0.ff.ff.2.weight", {dim, ff_dim}, 0.05f);
  push("transformers.layers.0.ff.ff.2.bias", {dim}, 0.0f, true);

  push("decoder.layers.0.weight_g", {widths[5], 1, 1}, 0.5f, true);
  push("decoder.layers.0.weight_v", {widths[5], dim, 7}, 0.1f);
  push("decoder.layers.0.bias", {widths[5]}, 0.0f, true);
  for (int b = 0; b < 5; ++b) {
    const std::string bp = "decoder.layers." + std::to_string(b + 1) + ".layers.";
    const int ic = widths[static_cast<std::size_t>(5 - b)];
    const int oc = widths[static_cast<std::size_t>(4 - b)];
    const int st_val = strides[static_cast<std::size_t>(b)];
    push(bp + "0.alpha", {ic}, 0.0f, true);
    push(bp + "0.beta", {ic}, 0.0f, true);
    push(bp + "1.weight_g", {ic, 1, 1}, 0.5f, true);
    push(bp + "1.weight_v", {ic, oc, 2 * st_val}, 0.1f);
    push(bp + "1.bias", {oc}, 0.0f, true);
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + std::to_string(2 + u) + ".layers.";
      push(up + "0.alpha", {oc}, 0.0f, true);
      push(up + "0.beta", {oc}, 0.0f, true);
      push(up + "1.weight_g", {oc, 1, 1}, 0.3f, true);
      push(up + "1.weight_v", {oc, oc, 7}, 0.1f);
      push(up + "1.bias", {oc}, 0.0f, true);
      push(up + "3.weight_g", {oc, 1, 1}, 0.3f, true);
      push(up + "3.weight_v", {oc, oc, 1}, 0.1f);
      push(up + "3.bias", {oc}, 0.0f, true);
    }
  }
  push("decoder.layers.6.alpha", {widths[0]}, 0.0f, true);
  push("decoder.layers.6.beta", {widths[0]}, 0.0f, true);
  push("decoder.layers.7.weight_g", {2, 1, 1}, 0.3f, true);
  push("decoder.layers.7.weight_v", {2, widths[0], 7}, 0.1f);

  std::vector<std::pair<std::string, TensorView>> views;
  for (const St& t : store) {
    views.push_back({t.name, TensorView{Dtype::f32, t.shape, reinterpret_cast<const std::byte*>(t.vals.data()),
                                        t.vals.size() * sizeof(float)}});
  }
  write_safetensors(ckpt_path, views);

  std::vector<float> mean(dim, 0.0f);
  std::vector<float> std_v(dim, 1.0f);
  const std::vector<std::pair<std::string, TensorView>> sv = {
      {"mean", TensorView{Dtype::f32, {dim}, reinterpret_cast<const std::byte*>(mean.data()), dim * sizeof(float)}},
      {"std", TensorView{Dtype::f32, {dim}, reinterpret_cast<const std::byte*>(std_v.data()), dim * sizeof(float)}},
  };
  write_safetensors(stats_path, sv);
}

void test_scenario10_decode_latents_end_to_end(const fs::path& scratch) {
  const fs::path tvae_dir = scratch / "mini_tvae";
  write_mini_turbo_vaed_ckpt(tvae_dir);
  const fs::path avae_path = scratch / "mini_avae.safetensors";
  const fs::path astats_path = scratch / "mini_astats.safetensors";
  write_mini_audio_vae_ckpt(avae_path, astats_path);

  const fs::path lat_vid_path = scratch / "magi2_latent_2f.safetensors";
  {
    std::vector<float> vid(48u * 2u * 4u * 4u);
    for (std::size_t i = 0; i < vid.size(); ++i) vid[i] = det_val(901, i, 0.5f);
    std::vector<float> aud(1u * 8u * 64u);
    for (std::size_t i = 0; i < aud.size(); ++i) aud[i] = det_val(902, i, 0.3f);
    const std::vector<std::pair<std::string, TensorView>> tv = {
        {"video", TensorView{Dtype::f32, {48, 2, 4, 4}, reinterpret_cast<const std::byte*>(vid.data()),
                             vid.size() * sizeof(float)}},
        {"audio", TensorView{Dtype::f32, {1, 8, 64}, reinterpret_cast<const std::byte*>(aud.data()),
                             aud.size() * sizeof(float)}},
    };
    const std::vector<std::pair<std::string, std::string>> md = {
        {"format", "tela_av_latent_v1"},
        {"family", "magi2"},
        {"tela", R"({"options":["fps=25"]})"},
    };
    write_safetensors(lat_vid_path, tv, md);
  }

  const fs::path lat_still_path = scratch / "magi2_latent_1f.safetensors";
  {
    std::vector<float> vid(48u * 1u * 4u * 4u);
    for (std::size_t i = 0; i < vid.size(); ++i) vid[i] = det_val(903, i, 0.5f);
    std::vector<float> aud(1u * 4u * 64u);
    for (std::size_t i = 0; i < aud.size(); ++i) aud[i] = det_val(904, i, 0.3f);
    const std::vector<std::pair<std::string, TensorView>> tv = {
        {"video", TensorView{Dtype::f32, {48, 1, 4, 4}, reinterpret_cast<const std::byte*>(vid.data()),
                             vid.size() * sizeof(float)}},
        {"audio", TensorView{Dtype::f32, {1, 4, 64}, reinterpret_cast<const std::byte*>(aud.data()),
                             aud.size() * sizeof(float)}},
    };
    const std::vector<std::pair<std::string, std::string>> md = {{"format", "tela_av_latent_v1"}, {"family", "magi2"}};
    write_safetensors(lat_still_path, tv, md);
  }

  {
    const fs::path bad_dir = scratch / "never_created_bad_device";
    engine::DecodeBuild bad_dev{};
    bad_dev.inputs = {{lat_still_path, -1}};
    bad_dev.output = bad_dir / "out.png";
    bad_dev.options = {"device=999", "turbo-vae=" + parse::utf8_from_path(tvae_dir / "model.safetensors")};
    bool threw_device = false;
    try {
      (void)engine::decode_latents(bad_dev);
    } catch (const parse::ValidationError& e) {
      threw_device = (e.param == "device");
    }
    require(threw_device, "out-of-range device must throw ValidationError naming 'device'");
    require(!fs::exists(bad_dir), "invalid device must fail before creating output directory");
  }

  const fs::path out_png = scratch / "decoded_still.png";
  {
    engine::DecodeBuild req{};
    req.inputs = {{lat_still_path, -1}};
    req.output = out_png;
    req.options = {
        "turbo-vae=" + parse::utf8_from_path(tvae_dir / "model.safetensors"),
        "audio-vae=" + parse::utf8_from_path(avae_path),
        "audio-latent-stats=" + parse::utf8_from_path(astats_path),
    };
    const engine::DecodeSummary sum = engine::decode_latents(req);
    require(sum.family == "magi2" && sum.width == 64 && sum.height == 64 && sum.frames == 1 && !sum.has_audio,
            "still .png decode with audio tensor present must skip AudioVae and report has_audio=false");
    require(fs::is_regular_file(out_png) && fs::file_size(out_png) > 0u, "decoded .png must exist");
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  const std::size_t vram_before = cuda::device_vram_info(0).free_bytes;

  const bool has_ffmpeg = engine::find_media_tool("ffmpeg").has_value();
  if (has_ffmpeg) {
    const fs::path out_mp4 = scratch / "decoded_av.mp4";
    engine::DecodeBuild req{};
    req.inputs = {{lat_vid_path, -1}};
    req.output = out_mp4;
    req.options = {
        "turbo-vae=" + parse::utf8_from_path(tvae_dir / "model.safetensors"),
        "audio-vae=" + parse::utf8_from_path(avae_path),
        "audio-latent-stats=" + parse::utf8_from_path(astats_path),
    };
    const engine::DecodeSummary sum = engine::decode_latents(req);
    require(sum.family == "magi2" && sum.width == 64 && sum.height == 64 && sum.frames == 6 && sum.has_audio,
            "25fps T=2 video+audio decode summary mismatch");
    require(fs::is_regular_file(out_mp4) && fs::file_size(out_mp4) > 0u, "decoded .mp4 must exist");
    const engine::ClipProbe pr = engine::probe_clip(out_mp4);
    require(pr.width == 64 && pr.height == 64 && pr.has_audio && pr.audio_rate == 44100,
            "probed decoded .mp4 geometry/audio mismatch");
  } else {
    engine::DecodeBuild req{};
    req.inputs = {{lat_still_path, -1}};
    req.output = scratch / "decoded_still_2.png";
    req.options = {"turbo-vae=" + parse::utf8_from_path(tvae_dir / "model.safetensors")};
    (void)engine::decode_latents(req);
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger must stay healthy after decode_latents");
  const std::size_t vram_after = cuda::device_vram_info(0).free_bytes;
  const std::size_t vram_delta = (vram_before >= vram_after) ? (vram_before - vram_after) : (vram_after - vram_before);
  require(vram_delta == 0u, "decode_latents must leak 0 B VRAM");
  std::printf("PASS scenario 10: magi2 decode_latents end-to-end (png + mp4=%s, 64x64, 44.1kHz, 0 B leak)\n",
              has_ffmpeg ? "verified" : "skipped-no-ffmpeg");
}

std::pair<fs::path, fs::path> build_mini_ear_vae_encoder(const fs::path& dir) {
  fs::create_directories(dir);
  constexpr int dim = 64;
  constexpr std::array<int, 6> widths = {4, 4, 8, 8, 16, 16};
  constexpr std::array<int, 5> strides = {2, 4, 4, 4, 8};
  struct T {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> vals;
  };
  std::vector<T> store;
  auto push_f = [&](const std::string& name, std::vector<std::int64_t> shape, float val) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    store.push_back(T{name, std::move(shape), std::vector<float>(n, val)});
  };
  auto push_snake = [&](const std::string& pfx, int c) {
    push_f(pfx + ".alpha", {c}, 0.0f);
    push_f(pfx + ".beta", {c}, 0.0f);
  };
  auto push_wn = [&](const std::string& pfx, int co, int ci, int k) {
    push_f(pfx + ".weight_g", {co, 1, 1}, 0.1f);
    push_f(pfx + ".weight_v", {co, ci, k}, 0.05f);
    push_f(pfx + ".bias", {co}, 0.0f);
  };
  push_wn("encoder.layers.0", widths[0], 2, 7);
  for (int b = 0; b < 5; ++b) {
    const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.";
    const int ci = widths[static_cast<std::size_t>(b)];
    const int co = widths[static_cast<std::size_t>(b + 1)];
    const int st = strides[static_cast<std::size_t>(b)];
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + std::to_string(u) + ".layers.";
      push_snake(up + "0", ci);
      push_wn(up + "1", ci, ci, 7);
      push_snake(up + "2", ci);
      push_wn(up + "3", ci, ci, 1);
    }
    push_snake(bp + "3", ci);
    push_wn(bp + "4", co, ci, 2 * st);
  }
  push_snake("encoder.layers.6", widths[5]);
  push_wn("encoder.layers.7", 2 * dim, widths[5], 3);

  const fs::path wpath = dir / "ear_vae.safetensors";
  std::vector<std::pair<std::string, TensorView>> tv;
  for (const T& t : store) {
    tv.push_back({t.name, TensorView{Dtype::f32, t.shape, reinterpret_cast<const std::byte*>(t.vals.data()),
                                     t.vals.size() * sizeof(float)}});
  }
  write_safetensors(wpath, tv);

  const fs::path spath = dir / "audio_latent_stats.safetensors";
  const std::vector<float> mean(dim, 0.0f);
  const std::vector<float> std_v(dim, 1.0f);
  const std::vector<std::pair<std::string, TensorView>> stv = {
      {"mean", TensorView{Dtype::f32, {dim}, reinterpret_cast<const std::byte*>(mean.data()),
                          mean.size() * sizeof(float)}},
      {"std", TensorView{Dtype::f32, {dim}, reinterpret_cast<const std::byte*>(std_v.data()),
                         std_v.size() * sizeof(float)}},
  };
  write_safetensors(spath, stv);
  return {wpath, spath};
}

void test_scenario11_audio_and_video_ref2v(const fs::path& scratch, const gpu::Profile& prof, cudaStream_t stream) {
  const Config cfg = make_mini_dit_config();
  const fs::path dit_ckpt = build_mini_dit_checkpoint(scratch / "ref2v_dit", cfg, nullptr);
  const fs::path qwen_ckpt = build_mini_qwen35_with_vision(scratch / "ref2v_qwen", cfg.text_in_channels);
  const fs::path wan_ckpt = build_mini_wan_vae_encoder(scratch / "ref2v_wan.safetensors", cfg.video_in_channels);
  const auto [ear_ckpt, ear_stats] = build_mini_ear_vae_encoder(scratch / "ref2v_ear");

  const engine::Family fam = models::magi2::family();
  auto pipe = fam.create();
  engine::Options opts{};
  opts.checkpoint = dit_ckpt;
  opts.text_encoder = qwen_ckpt;
  opts.device = 0;
  opts.steps = 2;
  opts.is_decode = false;
  opts.has_explicit_vram_budget = true;
  opts.vram_budget_bytes = std::max<std::size_t>(
      std::size_t(1024) << 20,
      checked::add(std::max(cuda::self_used_bytes(0), vram::headroom_bytes(0)), std::size_t(512) << 20));
  opts.extra = {
      "fps=12.5",
      "seconds=0.5",
      "video-vae=" + parse::utf8_from_path(wan_ckpt),
      "audio-vae=" + parse::utf8_from_path(ear_ckpt),
      "audio-latent-stats=" + parse::utf8_from_path(ear_stats),
  };
  pipe->configure(opts, prof, stream, nullptr, nullptr);

  // 2.2 s mono @ 48 kHz audio + 2.2 s video @ 12.5 fps (28 frames, 64x64) + 64x64 image.
  const int aud_n = 48000 * 2 + 9600;
  std::vector<float> aud_mono(static_cast<std::size_t>(aud_n));
  for (int i = 0; i < aud_n; ++i) aud_mono[static_cast<std::size_t>(i)] = 0.2f * std::sin(0.05f * float(i));
  std::vector<float> aud_stereo(static_cast<std::size_t>(aud_n) * 2u, 0.1f);
  std::vector<std::uint8_t> img_rgb(64u * 64u * 3u, 110u);
  const int vid_f = 28;
  std::vector<std::uint8_t> vid_rgb(static_cast<std::size_t>(vid_f) * 64u * 64u * 3u);
  for (int f = 0; f < vid_f; ++f) {
    std::fill_n(vid_rgb.data() + static_cast<std::size_t>(f) * 64u * 64u * 3u, 64u * 64u * 3u,
                static_cast<std::uint8_t>(40 + f * 5));
  }

  // Case 1: Standalone Audio Ref2V.
  {
    tela_inputs in{};
    in.prompt = "Match @Audio1 voice";
    in.width = 64;
    in.height = 64;
    in.seed = 42;
    in.audio = aud_mono.data();
    in.audio_samples = aud_n;
    in.audio_rate = 48000;
    in.audio_channels = 1;
    const engine::RenderResult r = pipe->render(in, stream, nullptr, nullptr);
    require(!r.latent.empty() && !r.audio_latent.empty(), "audio Ref2V produced empty latents");
    for (float v : r.latent) require(std::isfinite(v), "audio Ref2V non-finite video latent");
    for (float v : r.audio_latent) require(std::isfinite(v), "audio Ref2V non-finite audio latent");
  }

  // Case 2: Image + Video + Paired Audio + Aliased in.audio == in.guides[0].audio dedup check.
  const tela_picture pic{img_rgb.data(), 64, 64, 0.0, 0};
  const tela_video vid_paired{vid_rgb.data(), vid_f, 64, 64, 12.5f, 0.0, aud_stereo.data(), aud_n, 48000, 2, 0};
  engine::RenderResult r_clean{};
  engine::RenderResult r_aliased{};
  {
    tela_inputs in{};
    in.prompt = "Keep @Image1 face and @Video1 motion";
    in.width = 64;
    in.height = 64;
    in.seed = 77;
    in.sheets = &pic;
    in.sheet_count = 1;
    in.guides = &vid_paired;
    in.guide_count = 1;
    r_clean = pipe->render(in, stream, nullptr, nullptr);

    in.audio = vid_paired.audio;
    in.audio_samples = vid_paired.audio_samples;
    in.audio_rate = vid_paired.audio_rate;
    in.audio_channels = vid_paired.audio_channels;
    r_aliased = pipe->render(in, stream, nullptr, nullptr);
  }
  require(r_clean.latent == r_aliased.latent && r_clean.audio_latent == r_aliased.audio_latent,
          "aliased in.audio == in.guides[0].audio must deduplicate bit-identically");

  // Case 3: Mixed Image + Video (paired audio) + Standalone audio_refs[1].
  const tela_audio_ref sa_ref{aud_mono.data(), aud_n, 48000, 1};
  {
    tela_inputs in{};
    in.prompt = "Combine @Image1, @Video1, and @Audio1";
    in.width = 64;
    in.height = 64;
    in.seed = 99;
    in.sheets = &pic;
    in.sheet_count = 1;
    in.guides = &vid_paired;
    in.guide_count = 1;
    in.audio_refs = &sa_ref;
    in.audio_ref_count = 1;
    const engine::RenderResult r = pipe->render(in, stream, nullptr, nullptr);
    require(!r.latent.empty() && !r.audio_latent.empty(), "mixed Ref2V produced empty latents");
    for (float v : r.latent) require(std::isfinite(v), "mixed Ref2V non-finite video latent");
    for (float v : r.audio_latent) require(std::isfinite(v), "mixed Ref2V non-finite audio latent");
  }

  pipe->free_vram(stream);
  require(pipe->vram_mapped_bytes() == 0u, "Ref2V pipeline free_vram must leave 0 mapped VRAM");
  pipe->release_vram(stream);
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger unhealthy after Ref2V scenario");
  std::printf("PASS scenario 11: Audio + Video + Paired Audio Ref2V + alias dedup + 0 leak\n");
}

void test_scenario12_oneshot_deferred_decode_est_and_perf(const fs::path& base_ckpt, const Config& cfg,
                                                          const fs::path& scratch, const gpu::Profile& prof,
                                                          cudaStream_t stream) {
  const fs::path tvae_dir = scratch / "s12_tvae";
  write_mini_turbo_vaed_ckpt(tvae_dir);
  const fs::path tvae_ckpt = tvae_dir / "model.safetensors";
  const fs::path avae_path = scratch / "s12_avae.safetensors";
  const fs::path astats_path = scratch / "s12_astats.safetensors";
  write_mini_audio_vae_ckpt(avae_path, astats_path);

  const std::size_t est_tvae = tela::magi2::TurboVAED::estimate_streaming_vram_bytes(tvae_ckpt, 4, 4);
  {
    auto tvae = tela::magi2::TurboVAED::load(tvae_ckpt, stream);
    const std::size_t actual = checked::add(tvae->vram_bytes(), tvae->streaming_scratch_bytes(4, 4));
    require(est_tvae > 0u && est_tvae >= actual, "TurboVAED estimate must be > 0 and bound weights+scratch");
    tvae->free_vram(stream);
  }

  const std::size_t est_avae = tela::magi2::AudioVae::estimate_decode_vram_bytes(avae_path, astats_path, 8);
  {
    auto avae = tela::magi2::AudioVae::load(avae_path, astats_path, stream);
    const std::size_t actual = checked::add(avae->vram_bytes(), avae->scratch_bytes(8));
    require(est_avae > 0u && est_avae >= actual, "AudioVae estimate must be > 0 and bound weights+scratch");
    avae->free_vram(stream);
  }

  const fs::path qwen_ckpt = build_mini_qwen35_with_vision(scratch / "s12_qwen", cfg.text_in_channels);
  const engine::Family fam = models::magi2::family();

  // (a) 1-shot configure defers DiT load until render(); (d) [tela:perf] tiers= & cache_hit=1 on cached prompt.
  {
    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 2;
    opts.is_decode = false;
    opts.is_cache = true;
    opts.is_oneshot = true;
    opts.extra = {"fps=12.5", "seconds=0.5"};
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    require(pipe->vram_mapped_bytes() == 0u, "is_oneshot configure must defer DiT load (0 VRAM mapped)");

    tela_inputs in{};
    in.prompt = "wave3e deferred load perf probe";
    in.width = 64;
    in.height = 64;
    in.seed = 77;
    {
      perf::RunScope scope;
      const engine::RenderResult r1 = pipe->render(in, stream, nullptr, nullptr);
      require(!r1.latent.empty() && pipe->vram_mapped_bytes() > 0u, "deferred 1-shot render must load DiT once");
      const auto lp1 = perf::state().last_emitted();
      require(lp1.has_value() && lp1->summary.find("tiers=vram:") != std::string::npos,
              "MAGI-2 render must emit [tela:perf] with tiers=vram:...");
    }
    {
      perf::RunScope scope;
      const engine::RenderResult r2 = pipe->render(in, stream, nullptr, nullptr);
      require(r2.is_cache_hit == 1, "cached prompt hit must propagate res.is_cache_hit == 1");
      const auto lp2 = perf::state().last_emitted();
      require(lp2.has_value() && lp2->summary.find("tiers=vram:") != std::string::npos,
              "second render must emit [tela:perf] with tiers=vram:...");
    }
    pipe->release_vram(stream);
  }

  // (b) --strict-fastpath failure during deferred 1-shot render unwinds cleanly and still throws on retry.
  {
    const admission::Ledger::Budget tight_pin(
        cuda::memory_ledger(),
        {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::pin, 0}, 0, 1u}});
    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 2;
    opts.is_decode = false;
    opts.is_cache = true;
    opts.is_oneshot = true;
    opts.is_strict_fastpath = true;
    opts.has_explicit_vram_budget = true;
    opts.vram_budget_mode = parse::BudgetMode::zero;
    opts.vram_budget_bytes = 0u;
    opts.has_explicit_ram_budget = true;
    opts.ram_budget_bytes = std::size_t(512) << 20;
    opts.extra = {"fps=12.5", "seconds=0.5"};
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    require(pipe->vram_mapped_bytes() == 0u, "strict-fastpath 1-shot configure must defer DiT load");

    tela_inputs in{};
    in.prompt = "wave3e strict unwind probe";
    in.width = 64;
    in.height = 64;
    in.seed = 78;
    const std::string err1 = check::error_of([&] { (void)pipe->render(in, stream, nullptr, nullptr); });
    require(err1.find("--strict-fastpath") != std::string::npos,
            "deferred strict-fastpath Tier-1 spill must throw, got: " + err1);
    require(pipe->vram_mapped_bytes() == 0u, "failed deferred load must unwind all DiT VRAM");
    const std::string err2 = check::error_of([&] { (void)pipe->render(in, stream, nullptr, nullptr); });
    require(err2.find("--strict-fastpath") != std::string::npos,
            "retry after unwound deferred strict-fastpath must still throw, got: " + err2);
    pipe->release_vram(stream);
  }
  std::printf("PASS scenario 12: 1-shot deferred load, strict-fastpath unwind, decode estimates, [tela:perf] & cache_hit\n");
}

void test_scenario13_to_16_ssot_vram_lifecycle(const fs::path& base_ckpt, const Config& cfg, const fs::path& scratch,
                                               const gpu::Profile& prof, cudaStream_t stream) {
  const fs::path tvae_dir = scratch / "s13_tvae";
  write_mini_turbo_vaed_ckpt(tvae_dir);
  const fs::path tvae_ckpt = tvae_dir / "model.safetensors";
  const fs::path avae_path = scratch / "s13_avae.safetensors";
  const fs::path astats_path = scratch / "s13_astats.safetensors";
  write_mini_audio_vae_ckpt(avae_path, astats_path);
  const fs::path qwen_ckpt = build_mini_qwen35_with_vision(scratch / "s13_qwen", cfg.text_in_channels);
  const engine::Family fam = models::magi2::family();

  // Test 1: magi2_serve_tight_vram_encode_sample_decode_cycle
  {
    const std::size_t pin_before = Pinned::total_pinned_bytes();
    const std::size_t base_proc_vram = cuda::process_usage_bytes(0).value_or(0u);
    const std::size_t tight_serve_budget = checked::add(base_proc_vram, std::size_t(512) << 20);
    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 2;
    opts.is_decode = true;
    opts.is_cache = true;
    opts.is_oneshot = false;
    opts.has_explicit_vram_budget = true;
    opts.vram_budget_bytes = tight_serve_budget;
    opts.extra = {"fps=12.5", "seconds=0.5", "turbo-vae=" + parse::utf8_from_path(tvae_ckpt),
                  "audio-vae=" + parse::utf8_from_path(avae_path),
                  "audio-latent-stats=" + parse::utf8_from_path(astats_path)};
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    require(pipe->vram_mapped_bytes() == 0u,
            "serve cold configure must prepare layout only (0 VRAM until first render)");

    const std::string prompt_r1 = "serve tight vram cycle r1 " + parse::utf8_from_path(scratch);
    const std::string prompt_r2 = "serve tight vram cycle r2 " + parse::utf8_from_path(scratch);
    tela_inputs in{};
    in.prompt = prompt_r1.c_str();
    in.width = 64;
    in.height = 64;
    in.seed = 101;
    std::size_t r1_peak = 0u;
    {
      perf::RunScope scope;
      const engine::RenderResult r1 = pipe->render(in, stream, nullptr, nullptr);
      require(!r1.frames.empty() && !r1.audio.empty(), "serve tight render #1 must produce decoded frames + audio");
      require(r1.peak_bytes <= tight_serve_budget, "serve tight render #1 peak VRAM must stay within tight budget");
      r1_peak = r1.peak_bytes;
      const auto lp = perf::state().last_emitted();
      require(lp.has_value() && lp->summary.find("dit_realizes=1") != std::string::npos,
              "serve render #1 must realize DiT weights at most once (got: " + (lp ? lp->summary : "<none>") + ")");
    }
    const std::size_t post_r1_vram = pipe->vram_mapped_bytes();
    require(post_r1_vram < r1_peak, "RAII RenderScratchGuard must drop VRAM below render #1 peak");
    {
      perf::RunScope scope;
      in.prompt = prompt_r2.c_str();
      in.seed = 102;
      const engine::RenderResult r2 = pipe->render(in, stream, nullptr, nullptr);
      require(!r2.frames.empty() && !r2.audio.empty(), "serve tight render #2 must produce decoded frames + audio");
      require(r2.is_cache_hit == 0, "serve tight render #2 with new prompt must miss prompt cache and run encode");
      require(r2.peak_bytes <= tight_serve_budget, "serve tight render #2 peak VRAM must stay within tight budget");
    }
    {
      perf::RunScope scope;
      in.seed = 103;
      const engine::RenderResult r3 = pipe->render(in, stream, nullptr, nullptr);
      require(!r3.frames.empty() && !r3.audio.empty(), "serve tight render #3 must produce decoded frames + audio");
      require(r3.is_cache_hit == 1, "serve tight render #3 with repeated prompt must hit prompt cache");
    }
    require(pipe->vram_mapped_bytes() == post_r1_vram,
            "RAII RenderScratchGuard must leave 0 leaked phase scratch across repeated serve renders");
    pipe->release_vram(stream);
    require(Pinned::total_pinned_bytes() == pin_before, "zero leaked pinned RAM after serve tight cycle");

    // ResourceKind::pin exhaustion alone must evict dit_weights via gpu::pick_evictions() even when VRAM & RAM fit.
    {
      constexpr std::size_t k_gib = std::size_t(1) << 30;
      gpu::Snapshot snap{};
      snap.limits = {
          {{gpu::ResourceKind::device, 0}, {.free_bytes = 20 * k_gib, .owned_bytes = 4 * k_gib}, true, false},
          {{gpu::ResourceKind::ram, 0}, {.free_bytes = 64 * k_gib, .owned_bytes = 8 * k_gib}, true, false},
          {{gpu::ResourceKind::pin, 0}, {.free_bytes = 256u << 20, .owned_bytes = 8 * k_gib}, true, false},
      };
      const std::array<gpu::EvictableStage, 2> stages{{
          {.stage_id = 0u, .role = gpu::StageRole::scratch, .vram_bytes = 512u << 20, .host_bytes = 0u,
           .reload_cost_ms = 0.0, .pinned_required = false, .pin_bytes = 0u},
          {.stage_id = 2u, .role = gpu::StageRole::backbone_resident, .vram_bytes = 4 * k_gib, .host_bytes = 8 * k_gib,
           .reload_cost_ms = 500.0, .pinned_required = false, .pin_bytes = 8 * k_gib},
      }};
      const std::array<gpu::PhaseCost, 1> incoming{{
          {gpu::Phase::encode, 0, {gpu::ResourceKind::pin, 0}, 2 * k_gib, 0},
      }};
      const gpu::EvictionPlan ep = gpu::pick_evictions(snap, stages, incoming, 0);
      require(ep.fits && std::ranges::find(ep.stage_ids, 2u) != ep.stage_ids.end(),
              "gpu::pick_evictions must evict dit_weights on ResourceKind::pin exhaustion alone");
    }
    std::printf("PASS magi2_serve_tight_vram_encode_sample_decode_cycle\n");
  }

  // Test 2: magi2_shared_gpu_peer_balloon_admission
  {
    const auto vinfo = cuda::device_vram_info(0);
    const std::size_t keep_bytes = std::size_t(1024) << 20;
    const std::size_t balloon_bytes = (vinfo.free_bytes > keep_bytes) ? ((vinfo.free_bytes - keep_bytes) * 7u) / 8u : 0u;
    void* peer_balloon = nullptr;
    if (balloon_bytes >= (std::size_t(64) << 20)) {
      CUDA_CHECK(cudaMalloc(&peer_balloon, balloon_bytes));
    }
    ScopeGuard free_balloon([&] {
      if (peer_balloon != nullptr) (void)cudaFree(peer_balloon);
    });

    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 2;
    opts.is_decode = true;
    opts.is_cache = false;
    opts.is_oneshot = true;
    opts.has_explicit_vram_budget = true;
    opts.vram_budget_bytes = vinfo.total_bytes;
    opts.extra = {"fps=12.5", "seconds=0.5", "turbo-vae=" + parse::utf8_from_path(tvae_ckpt),
                  "audio-vae=" + parse::utf8_from_path(avae_path),
                  "audio-latent-stats=" + parse::utf8_from_path(astats_path)};
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    tela_inputs in{};
    in.prompt = "shared gpu peer balloon admission test";
    in.width = 64;
    in.height = 64;
    in.seed = 202;
    const engine::RenderResult r = pipe->render(in, stream, nullptr, nullptr);
    require(!r.frames.empty() && !r.audio.empty(), "peer-balloon render must succeed cleanly without raw OOM");
    pipe->release_vram(stream);
    std::printf("PASS magi2_shared_gpu_peer_balloon_admission (balloon=%.1f MiB)\n",
                double(balloon_bytes) / double(1u << 20));
  }

  // Test 3: magi2_free_vram_unpins_tier1_and_clears_plan
  // POST /free (free_vram) must unpin ALL Tier-1 slabs and zero plan_ counters.
  {
    const std::size_t pin_before = Pinned::total_pinned_bytes();
    Dit dit;
    WeightLoadOptions lo{};
    lo.budget.allow_resident_weights = false;
    lo.budget.host_pin_budget_bytes = std::size_t(512) << 20;
    dit.load(base_ckpt, lo, prof, stream);
    require(dit.weights().tier1_pinned_bytes() > 0u && dit.weights().summary().tier1_bytes > 0u,
            "Tier-1 load must pin host slabs");
    dit.free_vram(stream);
    require(dit.weights().tier1_pinned_bytes() == 0u, "free_vram must unpin all Tier-1 slabs");
    require(dit.weights().summary().vram_bytes == 0u && dit.weights().summary().tier1_bytes == 0u &&
                dit.weights().summary().vram_pieces == 0 && dit.weights().summary().tier1_pieces == 0,
            "free_vram must zero plan_ summary fields");
    require(dit.vram_bytes() == 0u && Pinned::total_pinned_bytes() == pin_before,
            "free_vram must leave 0 VRAM and 0 pinned RAM");
    dit.release_all();

    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 1;
    opts.is_decode = false;
    opts.is_cache = false;
    opts.is_oneshot = false;
    opts.has_explicit_vram_budget = true;
    opts.vram_budget_mode = parse::BudgetMode::zero;
    opts.vram_budget_bytes = 0u;
    opts.has_explicit_ram_budget = true;
    opts.ram_budget_bytes = std::size_t(512) << 20;
    opts.extra = {"fps=12.5", "seconds=0.5"};
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    tela_inputs in{};
    in.prompt = "free vram unpin tier1 pipeline test";
    in.width = 64;
    in.height = 64;
    in.seed = 303;
    (void)pipe->render(in, stream, nullptr, nullptr);
    require(pipe->residency_status().host_resident_bytes > 0u && pipe->residency_status().spill_bytes == 0u,
            "--vram-budget 0 stream-only render must realize Tier-1 weights with 0 writable spill_bytes");
    pipe->free_vram(stream);
    require(pipe->vram_mapped_bytes() == 0u && pipe->residency_status().host_resident_bytes == 0u &&
                Pinned::total_pinned_bytes() == pin_before,
            "POST /free (free_vram) must unpin Tier-1 slabs and zero VRAM + host residency");
    const engine::RenderResult r_after_free = pipe->render(in, stream, nullptr, nullptr);
    require(!r_after_free.latent.empty(), "render after POST /free must re-realize and recover cleanly");
    pipe->release_vram(stream);
    std::printf("PASS magi2_free_vram_unpins_tier1_and_clears_plan\n");
  }

  // Test 4: magi2_strict_fastpath_atomic_rollback_and_reuse_pin_accounting
  {
    const std::size_t pin_before = Pinned::total_pinned_bytes();
    auto pipe = fam.create();
    engine::Options opts{};
    opts.checkpoint = base_ckpt;
    opts.text_encoder = qwen_ckpt;
    opts.device = 0;
    opts.steps = 1;
    opts.is_decode = false;
    opts.is_cache = false;
    opts.is_oneshot = false;
    opts.has_explicit_vram_budget = true;
    opts.vram_budget_bytes = checked::add(cuda::process_usage_bytes(0).value_or(0u), std::size_t(512) << 20);
    opts.extra = {"fps=12.5", "seconds=0.5"};
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    tela_inputs in{};
    in.prompt = "strict rollback probe";
    in.width = 64;
    in.height = 64;
    in.seed = 404;
    (void)pipe->render(in, stream, nullptr, nullptr);
    require(pipe->vram_mapped_bytes() > 0u, "initial warm render must leave DiT resident");

    {
      const admission::Ledger::Budget tiny_pin(
          cuda::memory_ledger(),
          {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::pin, 0}, 0, 1u}});
      engine::Options tight = opts;
      tight.vram_budget_bytes = std::size_t(1) << 20;
      tight.has_explicit_ram_budget = true;
      tight.ram_budget_bytes = std::size_t(512) << 20;
      tight.is_strict_fastpath = true;
      const std::string err = check::error_of([&] { pipe->configure(tight, prof, stream, nullptr, nullptr); });
      require(err.find("--strict-fastpath") != std::string::npos,
              "warm rebudget strict-fastpath Tier-1 spill must throw, got: " + err);
      require(pipe->vram_mapped_bytes() == 0u && pipe->residency_status().host_resident_bytes == 0u &&
                  Pinned::total_pinned_bytes() == pin_before,
              "failed warm rebudget must roll back atomically to parked (0 VRAM, 0 Tier-1 pins)");
    }

    // Recovery after atomic park: next configure + render succeeds cleanly.
    pipe->configure(opts, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_rec = pipe->render(in, stream, nullptr, nullptr);
    require(!r_rec.latent.empty(), "render after atomic strict-fastpath rollback must recover cleanly");
    pipe->release_vram(stream);

    // Warm-serve --reuse with varying prompt lengths must not re-realize resident weights.
    {
      auto rpipe = fam.create();
      engine::Options ropts{};
      ropts.checkpoint = base_ckpt;
      ropts.text_encoder = qwen_ckpt;
      ropts.device = 0;
      ropts.steps = 3;
      ropts.is_decode = false;
      ropts.is_cache = false;
      ropts.is_oneshot = false;
      ropts.extra = {"fps=12.5", "seconds=0.5", "reuse=on"};
      rpipe->configure(ropts, prof, stream, nullptr, nullptr);
      tela_inputs rin{};
      rin.width = 64;
      rin.height = 64;
      rin.seed = 405;
      rin.prompt = "short";
      {
        perf::RunScope scope;
        (void)rpipe->render(rin, stream, nullptr, nullptr);
        const auto lp = perf::state().last_emitted();
        require(lp.has_value() && lp->summary.find("dit_realizes=1") != std::string::npos,
                "reuse warm-serve render #1 must realize DiT once");
      }
      rin.prompt = "a substantially longer multi-clause prompt string to vary token count under warm reuse serve";
      {
        perf::RunScope scope;
        (void)rpipe->render(rin, stream, nullptr, nullptr);
        const auto lp = perf::state().last_emitted();
        require(lp.has_value() && lp->summary.find("dit_realizes=1") != std::string::npos,
                "reuse warm-serve render #2 with different prompt length must not thrash rebudget (got: " +
                    (lp ? lp->summary : "<none>") + ")");
      }
      rpipe->release_vram(stream);
    }

    // Mixed-length CFG prepare_workspace must preserve moe_token_chunk_ when shorter pass runs.
    {
      Dit cdit;
      WeightLoadOptions clo{};
      cdit.load(base_ckpt, clo, prof, stream);
      cdit.prepare_workspace(4096, 4096, {3800, 148, 148}, false, 0, 0, WorkspacePlan{.moe_token_chunk = 8192});
      require(cdit.moe_token_chunk() == 8192, "planned moe_token_chunk=8192 must stick");
      cdit.prepare_workspace(128, 128, {64, 32, 32}, false, 0, 0, WorkspacePlan{});
      require(cdit.moe_token_chunk() == 8192,
              "shorter mixed-length CFG prepare_workspace must not clobber moe_token_chunk_");
      cdit.release_all();
    }

    // B1 cap/floor SSOT: DitWeights::load explicit vram_cap_bytes must respect vram::usable_bytes().
    {
      WeightLoadOptions blo{};
      blo.budget.vram_cap_bytes = std::size_t(64) << 20;
      const std::size_t expected_usable = vram::usable_bytes(0, 0, blo.budget.vram_cap_bytes, 0);
      DitWeights bw = DitWeights::load(base_ckpt, blo, stream);
      require(bw.summary().vram_bytes <= expected_usable,
              "DitWeights::load must clamp Tier-0 VRAM by vram::usable_bytes(dev, 0, vram_cap_bytes, 0)");
      bw.release_all();
    }

    // plan::host_bytes / plan::vram_bytes must account for ReuseCache, AdaptiveBoundary, and ReblockCache.
    {
      plan::Settings ps{};
      ps.variant = plan::Variant::spark;
      ps.min_rows = 128;
      ps.reblock_reuse = true;
      ps.reuse_blocks = 4;
      ps.reuse_adaptive = true;
      plan::Resources res = plan::open(ps);
      plan::Layout lay{};
      lay.rows = 1536;
      lay.reusable_begin = 1152;
      lay.segments = {{0, 1152, true}, {1152, 1536, false}};
      lay.engine_row.resize(1536);
      for (int i = 0; i < 1536; ++i) lay.engine_row[static_cast<std::size_t>(i)] = i;
      const plan::ModelDims dims{6, 8, 128, 512, 4, 512};
      Arena st_arena;
      st_arena.resize(plan::state_bytes(ps, lay, dims));
      plan::begin(ps, lay, dims, res, st_arena.at(0), stream, true);
      require(res.adaptive_boundaries != nullptr && res.reblock_cache != nullptr,
              "plan::begin must allocate AdaptiveBoundary and ReblockCache");
      require(res.table_stage != nullptr, "plan::begin must stage dense order tables via TableStage");
      const std::size_t host_with_ab = plan::host_bytes(res);
      require(host_with_ab > res.cache->host_bytes(),
              "plan::host_bytes must include AdaptiveBoundary, ReblockCache, and TableStage pinned host buffers");
      require(plan::vram_bytes(res) > 0u,
              "plan::vram_bytes must include ReblockCache device staging arena");
      // Switching off reuse_adaptive must release AdaptiveBoundary pinned buffers (zero leaked host pin).
      ps.reuse_adaptive = false;
      plan::begin(ps, lay, dims, res, st_arena.at(0), stream, true);
      require(plan::host_bytes(res) < host_with_ab,
              "plan::begin with reuse_adaptive=false must release AdaptiveBoundary pinned buffers");
      plan::release_caches(res);
      require(plan::host_bytes(res) == 0u && plan::vram_bytes(res) == 0u,
              "plan::release_caches must zero all plan host & VRAM accounting");
      plan::close(res);
    }

    // Qwen3.5 NVFP4 guard: reject non-native (ComfyUI) NVFP4 and non-F8_E4M3 scales; accept row_major_low_even.
    {
      const check::ScratchDir nv_tmp("qwen35_nvfp4_guard");
      const fs::path base_dir = nv_tmp.dir / "base";
      const fs::path base_st_path = build_mini_qwen35_with_vision(base_dir, 128);
      const Safetensors base_st(base_st_path);
      const std::string qname = "model.language_model.layers.0.self_attn.q_proj.weight";
      const std::string qscale = "model.language_model.layers.0.self_attn.q_proj.weight_scale";

      auto make_nvfp4_ckpt = [&](const char* sub, const std::string& layout_meta, Dtype scale_dtype) {
        const fs::path sub_dir = nv_tmp.dir / sub;
        fs::create_directories(sub_dir);
        fs::copy_file(base_dir / "config.json", sub_dir / "config.json", fs::copy_options::overwrite_existing);
        const TensorView& qorig = base_st.at(qname);
        const std::int64_t rows = qorig.shape[0];
        const std::int64_t cols = qorig.shape[1];
        std::vector<std::byte> q_u8(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2), std::byte{0});
        const std::size_t sc_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        std::vector<std::byte> sc_buf(scale_dtype == Dtype::f16 ? sc_bytes * 2u : sc_bytes, std::byte{0});
        std::vector<std::pair<std::string, TensorView>> views;
        for (const std::string& name : base_st.names()) {
          if (name == qname) {
            views.push_back({qname, TensorView{Dtype::u8, {rows, cols / 2}, q_u8.data(), q_u8.size()}});
            views.push_back({qscale,
                             TensorView{scale_dtype, {rows, cols / 16}, sc_buf.data(),
                                        scale_dtype == Dtype::f16 ? sc_bytes * 2u : sc_bytes}});
          } else {
            views.push_back({name, base_st.at(name)});
          }
        }
        std::vector<std::pair<std::string, std::string>> meta;
        if (!layout_meta.empty()) meta.emplace_back("tela_nvfp4_layout", layout_meta);
        const fs::path out_p = sub_dir / "model.safetensors";
        write_safetensors(out_p, views, meta);
        return out_p;
      };

      const fs::path no_meta = make_nvfp4_ckpt("no_meta", "", Dtype::f8_e4m3);
      const fs::path comfy_meta = make_nvfp4_ckpt("comfy_meta", "comfyui_swizzled", Dtype::f8_e4m3);
      const fs::path bad_scale = make_nvfp4_ckpt("bad_scale", "row_major_low_even", Dtype::f16);
      const fs::path ok_nv = make_nvfp4_ckpt("ok_nv", "row_major_low_even", Dtype::f8_e4m3);

      auto try_plan = [](const fs::path& p) {
        const checkpoint::Meta m = checkpoint::probe(p);
        const tela::qwen35::Config qcfg = tela::qwen35::Config::probe(m);
        return tela::qwen35::detail::build_model_plan(m, qcfg, 1);
      };
      require(check::error_of([&] { (void)try_plan(no_meta); }).find("non-native NVFP4") != std::string::npos,
              "qwen35 must reject NVFP4 without tela_nvfp4_layout metadata");
      require(check::error_of([&] { (void)try_plan(comfy_meta); }).find("non-native NVFP4") != std::string::npos,
              "qwen35 must reject non-native ComfyUI NVFP4 layout");
      require(check::error_of([&] { (void)try_plan(bad_scale); }).find("F8_E4M3") != std::string::npos,
              "qwen35 must reject non-F8_E4M3 NVFP4 weight_scale");
      const tela::qwen35::detail::ModelPlan ok_plan = try_plan(ok_nv);
      require(ok_plan.layers.size() == 1u && ok_plan.layers[0].q_proj.format == seppia::weights::QuantFormat::nvfp4,
              "qwen35 must accept native row_major_low_even NVFP4 with F8_E4M3 scales");
    }

    // TeaCache step-cache pinned RAM overhead must stay < 4 KiB (256 B scalar buffer, zero 128 MiB PinnedUploader).
    const std::size_t pin_sc0 = Pinned::total_pinned_bytes();
    Arena sc_lat_arena;
    Arena sc_ws_arena;
    sc_lat_arena.resize(checked::round_up(std::size_t(48) * 16u * sizeof(float), 256u));
    CUDA_CHECK(cudaMemsetAsync(sc_lat_arena.at(0), 0, sc_lat_arena.capacity(), stream));
    SamplingRequest sreq{};
    sreq.d_vid = reinterpret_cast<float*>(sc_lat_arena.at(0));
    sreq.vid_channels = 48;
    sreq.vid_spatial = 16;
    sreq.video_t = 1;
    sreq.video_h = 4;
    sreq.video_w = 4;
    sreq.sched = build_schedule(5, {}, 7.0f, 3.0f, 1.0f);
    sreq.step_cache.step_cache = plan::StepCache::tea;
    sreq.step_cache.tea_threshold = 0.0f;
    std::size_t peak_sc_pin_delta = 0u;
    auto eval_zero = [&](const VelocityEval& ev) {
      const std::size_t cur_pin = Pinned::total_pinned_bytes();
      if (cur_pin > pin_sc0) peak_sc_pin_delta = std::max(peak_sc_pin_delta, cur_pin - pin_sc0);
      CUDA_CHECK(cudaMemsetAsync(ev.v_vid_out, 0, std::size_t(48) * 16u * sizeof(float), stream));
    };
    auto noop_step = [](int, int, double) {};
    run_sampling_loop(sreq, sc_ws_arena, eval_zero, noop_step, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(peak_sc_pin_delta <= 4096u,
            "step-cache pinned scalar buffer must stay <= 4 KiB (got " + std::to_string(peak_sc_pin_delta) + " B)");
    require(Pinned::total_pinned_bytes() == pin_sc0, "step-cache pinned scalar buffer must release cleanly");
    std::printf("PASS magi2_strict_fastpath_atomic_rollback_and_reuse_pin_accounting (sc_pin=%zu B)\n",
                peak_sc_pin_delta);
  }

  // Test 5: Tier-1 + Tier-2 co-existence pinned Direct-DMA readahead + Stage-0 eviction without parking DiT.
  {
    Config ra_cfg = make_mini_dit_config();
    ra_cfg.moe_heads = 4;
    ra_cfg.split_merge_intermediate = 1024;
    ra_cfg.moe_experts = 72;
    ra_cfg.expert_intermediate = 1024;
    validate(ra_cfg);
    const fs::path ra_ckpt = build_mini_dit_checkpoint(scratch / "ra_coexist_dit", ra_cfg, nullptr);

    DitWeights probe_w = DitWeights::prepare_layout(ra_ckpt, WeightLoadOptions{});
    std::size_t total_w = 0u;
    std::size_t max_p = 0u;
    for (int i = 0; i < probe_w.piece_count(); ++i) {
      total_w += probe_w.piece_bytes(i);
      max_p = std::max(max_p, probe_w.piece_bytes(i));
    }
    const std::size_t stage_b = PinnedUploader::staging_pin_bytes();
    const std::size_t ra_min_b = 2u * PinnedUploader::slot_alloc_bytes(max_p);
    const std::size_t first_t1_b = probe_w.piece_bytes(0) + (probe_w.piece_count() > 1 ? probe_w.piece_bytes(1) : 0u);
    probe_w.release_all();
    require(ra_min_b > stage_b && total_w > stage_b + ra_min_b + first_t1_b + (std::size_t(32) << 20),
            "Tier-1+Tier-2 pinned readahead fixture must exceed tight pin limit with ra_min > decode_stage");

    const std::size_t limit_b = checked::round_up(stage_b + ra_min_b + first_t1_b + (std::size_t(24) << 20),
                                                  std::size_t(1) << 20);
    const std::string limit_mb = std::to_string(limit_b >> 20);
    const check::EnvGuard pin_env("TELA_HOST_PIN_LIMIT_MB", limit_mb);

    Dit ra_dit;
    WeightLoadOptions lo{};
    lo.budget.allow_resident_weights = false;
    lo.budget.enable_tier1 = true;
    ra_dit.load(ra_ckpt, lo, prof, stream);
    const PieceSummary ps = ra_dit.weights().summary();
    require(ps.tier1_pieces > 0 && ps.tier2_pieces >= 2,
            "tight pin limit must split checkpoint into Tier-1 + >=2 Tier-2 pieces");
    DevInputs ra_in = make_dev_inputs(ra_cfg, 2, 2, 2, 4, 4, 0, stream);
    ra_dit.forward(ra_in.view(0.5f), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const PinnedUploader* up = ra_dit.weights().uploader();
    require(up != nullptr && up->readahead_pinned_hits() > 0u && up->ra_pin_bytes() > 0u,
            "Tier-1 must reserve 2-slot Direct-DMA pin budget so Tier-2 readahead stays pinned");
    const std::size_t stage_before = up->stage_pin_bytes();
    const std::size_t t1_before = ra_dit.weights().tier1_pinned_bytes();
    ra_dit.release_phase_scratch(stream);
    require(up->ra_pin_bytes() == 0u && up->stage_pin_bytes() == stage_before &&
                ra_dit.weights().tier1_pinned_bytes() == t1_before && ra_dit.is_loaded(),
            "release_phase_scratch must clear ra_slots_ while keeping Stage-2 Tier-1 and staging pins");
    ra_dit.release_all();

    // Pipeline Stage-0 vs Stage-2 eviction: decode after sampling frees ra_slots_ via Stage 0, keeping dit_realizes=1.
    auto ppipe = fam.create();
    engine::Options popts{};
    popts.checkpoint = ra_ckpt;
    popts.text_encoder = qwen_ckpt;
    popts.device = 0;
    popts.steps = 1;
    popts.is_decode = true;
    popts.is_cache = true;
    popts.is_oneshot = false;
    popts.has_explicit_vram_budget = true;
    popts.vram_budget_mode = parse::BudgetMode::capped;
    popts.vram_budget_bytes =
        checked::add(std::max(cuda::self_used_bytes(0), vram::headroom_bytes(0)), std::size_t(450) << 20);
    popts.extra = {
        "fps=12.5",
        "seconds=0.5",
        "turbo-vae=" + parse::utf8_from_path(tvae_ckpt),
        "audio-vae=" + parse::utf8_from_path(avae_path),
        "audio-latent-stats=" + parse::utf8_from_path(astats_path),
    };
    ppipe->configure(popts, prof, stream, nullptr, nullptr);
    tela_inputs pin_in{};
    pin_in.prompt = "stage0 ra eviction without stage2 dit park";
    pin_in.width = 64;
    pin_in.height = 64;
    pin_in.seed = 407;
    {
      perf::RunScope scope;
      const engine::RenderResult r1 = ppipe->render(pin_in, stream, nullptr, nullptr);
      require(!r1.frames.empty() && !r1.audio.empty(), "render #1 with decode must succeed under tight pin budget");
      const auto lp = perf::state().last_emitted();
      require(lp.has_value() && lp->summary.find("dit_realizes=1") != std::string::npos,
              "render #1 must realize DiT once");
      require(ppipe->residency_status().host_resident_bytes > 0u,
              "Stage-0 eviction during decode must not park Stage-2 DiT Tier-1 weights");
    }
    {
      perf::RunScope scope;
      const engine::RenderResult r2 = ppipe->render(pin_in, stream, nullptr, nullptr);
      require(!r2.frames.empty() && !r2.audio.empty(), "render #2 with decode must succeed");
      const auto lp = perf::state().last_emitted();
      require(lp.has_value() && lp->summary.find("dit_realizes=1") != std::string::npos,
              "render #2 must keep dit_realizes=1 after Stage-0 ra_slots_ eviction (got: " +
                  (lp ? lp->summary : "<none>") + ")");
    }
    ppipe->release_vram(stream);
    std::printf("PASS magi2_tier1_tier2_pinned_readahead_and_stage0_eviction\n");
  }
}

void run_measure_scratch(const fs::path& ckpt) {
  CUDA_CHECK(cudaSetDevice(0));
  gpu::Stream stream(true);
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  Dit dit;
  WeightLoadOptions lo{};
  lo.budget.vram_cap_bytes = 0u;
  dit.load(ckpt, lo, prof, stream);
  const std::size_t s12_d = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, false);
  const std::size_t s12_s = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, true);
  const std::size_t s25_d = dit.scratch_bytes(61360, 61360, {60680, 215, 465}, false);
  const std::size_t s25_s = dit.scratch_bytes(61360, 61360, {60680, 215, 465}, true);
  const std::size_t rb = dit.ring_bytes();
  std::printf("SCRATCH_482B 30680 dense=%.1f MiB (%.2f GiB) spark=%.1f MiB (%.2f GiB) | "
              "61360 dense=%.1f MiB (%.2f GiB) spark=%.1f MiB (%.2f GiB) | ring=%.1f MiB\n",
              double(s12_d) / double(1u << 20), double(s12_d) / double(1u << 30),
              double(s12_s) / double(1u << 20), double(s12_s) / double(1u << 30),
              double(s25_d) / double(1u << 20), double(s25_d) / double(1u << 30),
              double(s25_s) / double(1u << 20), double(s25_s) / double(1u << 30),
              double(rb) / double(1u << 20));
  require(s12_d <= std::size_t(4608) << 20, "482B scratch_bytes(30680) must be <= 4.5 GiB");
  require(s25_d <= std::size_t(8704) << 20, "482B scratch_bytes(61360) must be <= 8.5 GiB");
  dit.release_all();
}

void run_parity_dump(const fs::path& dir) {
  CUDA_CHECK(cudaSetDevice(0));
  gpu::Stream stream(true);
  gpu::Overrides ov{};
  ov.dense = attn::Path::mma_int8_f16;
  const gpu::Profile prof = gpu::pick(gpu::read(0), ov);
  const fs::path ckpt = dir / "model.safetensors";
  const fs::path inp_path = dir / "inputs.safetensors";

  Dit dit;
  WeightLoadOptions lo{};
  lo.budget.vram_cap_bytes = 0u;
  dit.load(ckpt, lo, prof, stream);
  dit.set_cuda_graph(plan::CudaGraph::off);

  const Config& c = dit.config();
  const Safetensors ist(inp_path);
  const std::vector<float> vid_h = read_as<float>(ist, "video_rows");
  const std::vector<float> aud_h = read_as<float>(ist, "audio_rows");
  const TensorView& txt_v = ist.at("text_rows");
  const std::vector<float> coords_h = read_as<float>(ist, "coords");
  const std::vector<float> raw_t_h = read_as<float>(ist, "raw_t");
  const TensorView& perm_v = ist.at("perm");
  const TensorView& inv_perm_v = ist.at("inv_perm");

  const int n_video = static_cast<int>(vid_h.size() / std::size_t(c.video_in_channels));
  const int n_audio = static_cast<int>(aud_h.size() / std::size_t(c.audio_in_channels));
  const int l_text = static_cast<int>(txt_v.shape[0]);
  const int total = static_cast<int>(raw_t_h.size());
  const int valid = ist.has("valid_rows") ? static_cast<int>(std::lround(read_scalar_f64(ist, "valid_rows"))) : total;

  Arena mem;
  std::size_t off = 0;
  auto take = [&](std::size_t b) -> std::size_t {
    off = round_up(off, 256u);
    const std::size_t r = off;
    off += b;
    return r;
  };
  const std::size_t o_vi = take(vid_h.size() * sizeof(float));
  const std::size_t o_ai = take(aud_h.size() * sizeof(float));
  const std::size_t o_ti = take(txt_v.bytes);
  const std::size_t o_co = take(coords_h.size() * sizeof(float));
  const std::size_t o_rt = take(raw_t_h.size() * sizeof(float));
  const std::size_t o_pe = take(perm_v.bytes);
  const std::size_t o_ip = take(inv_perm_v.bytes);
  const std::size_t o_vo = take(vid_h.size() * sizeof(float));
  const std::size_t o_ao = take(aud_h.size() * sizeof(float));
  mem.resize(round_up(off, 256u));

  PinnedUploader io("parity_io");
  io.upload(mem.at(o_vi), vid_h.data(), vid_h.size() * sizeof(float), stream);
  io.upload(mem.at(o_ai), aud_h.data(), aud_h.size() * sizeof(float), stream);
  io.upload(mem.at(o_ti), txt_v.data, txt_v.bytes, stream);
  io.upload(mem.at(o_co), coords_h.data(), coords_h.size() * sizeof(float), stream);
  io.upload(mem.at(o_rt), raw_t_h.data(), raw_t_h.size() * sizeof(float), stream);
  io.upload(mem.at(o_pe), perm_v.data, perm_v.bytes, stream);
  io.upload(mem.at(o_ip), inv_perm_v.data, inv_perm_v.bytes, stream);

  ForwardInput fwd{};
  fwd.video_rows_f32 = reinterpret_cast<const float*>(mem.at(o_vi));
  fwd.audio_rows_f32 = reinterpret_cast<const float*>(mem.at(o_ai));
  fwd.text_rows_bf16 = reinterpret_cast<const __nv_bfloat16*>(mem.at(o_ti));
  fwd.coords_f32 = reinterpret_cast<const float*>(mem.at(o_co));
  fwd.raw_t_f32 = reinterpret_cast<const float*>(mem.at(o_rt));
  fwd.perm = reinterpret_cast<const std::int32_t*>(mem.at(o_pe));
  fwd.inv_perm = reinterpret_cast<const std::int32_t*>(mem.at(o_ip));
  fwd.video_out_f32 = reinterpret_cast<float*>(mem.at(o_vo));
  fwd.audio_out_f32 = reinterpret_cast<float*>(mem.at(o_ao));
  fwd.total_rows = total;
  fwd.valid_rows = valid;
  fwd.sizes = {n_video, n_audio, l_text};
  fwd.fps_mode = 25;
  fwd.sigma = 0.6f;

  dit.forward(fwd, stream);
  std::vector<float> vo(vid_h.size());
  std::vector<float> ao(aud_h.size());
  io.download(vo.data(), mem.at(o_vo), vo.size() * sizeof(float), stream);
  io.download(ao.data(), mem.at(o_ao), ao.size() * sizeof(float), stream);
  dit.release_all();

  const std::vector<std::pair<std::string, TensorView>> out_views = {
      {"v_video", TensorView{Dtype::f32, {n_video, c.video_in_channels},
                             reinterpret_cast<const std::byte*>(vo.data()), vo.size() * sizeof(float)}},
      {"v_audio", TensorView{Dtype::f32, {n_audio, c.audio_in_channels},
                             reinterpret_cast<const std::byte*>(ao.data()), ao.size() * sizeof(float)}},
  };
  write_safetensors(dir / "tela_out.safetensors", out_views);
  std::printf("PASS parity dump written to %s\n", parse::utf8_from_path(dir / "tela_out.safetensors").c_str());
}

void test_issue_737_layer_slot_stateless_measure_and_atomic_workspace(const fs::path& base_ckpt, const Config& cfg,
                                                                      const fs::path& scratch,
                                                                      const gpu::Profile& prof, cudaStream_t stream) {
  // 1. layer_slot aliasing with mid > hidden (768/1024/1024 & 768/1024/1536), valid < s padding, and reuse eff_s < s.
  for (int mid : {1024, 1536}) {
    Config c_mid = cfg;
    c_mid.split_merge_intermediate = mid;
    c_mid.moe_heads = (mid == 1536) ? 3 : 2;
    validate(c_mid);
    const fs::path mid_ckpt = build_mini_dit_checkpoint(scratch / ("i737_mid_" + std::to_string(mid)), c_mid, nullptr);

    Dit dit_eager, dit_graph;
    WeightLoadOptions lo{};
    dit_eager.load(mid_ckpt, lo, prof, stream);
    dit_eager.set_cuda_graph(plan::CudaGraph::off);
    dit_graph.load(mid_ckpt, lo, prof, stream);
    dit_graph.set_cuda_graph(plan::CudaGraph::on);

    // Padded valid < s (pad_rows = 16).
    const DevInputs in_pad = make_dev_inputs(c_mid, 2, 2, 2, 8, 12, 16, stream);
    dit_eager.forward(in_pad.view(0.6f), stream);
    const auto [ev, ea] = download_outputs(in_pad, c_mid, stream);
    dit_graph.forward(in_pad.view(0.6f), stream);
    const auto [gv, ga] = download_outputs(in_pad, c_mid, stream);
    double max_pad = 0.0;
    for (std::size_t i = 0; i < ev.size(); ++i) max_pad = std::max(max_pad, std::fabs(double(ev[i]) - double(gv[i])));
    for (std::size_t i = 0; i < ea.size(); ++i) max_pad = std::max(max_pad, std::fabs(double(ea[i]) - double(ga[i])));
    require(max_pad == 0.0, "layer_slot mid=" + std::to_string(mid) + " valid<s eager vs graph must be bit-exact");

    // Reuse step (eff_s < s via ReuseCache store at step 0, load at step 1).
    const DevInputs in_reuse = make_dev_inputs(c_mid, 2, 2, 2, 8, 16, 0, stream);
    plan::Settings pset{};
    pset.reuse_blocks = 2;
    plan::Layout play{};
    play.rows = in_reuse.total_rows;
    play.reusable_begin = in_reuse.sizes[0] + in_reuse.sizes[1];
    play.segments = {{0, play.reusable_begin, true}, {play.reusable_begin, play.rows, false}};
    play.engine_row.resize(static_cast<std::size_t>(play.rows));
    for (int i = 0; i < play.rows; ++i) play.engine_row[static_cast<std::size_t>(i)] = i;
    const plan::ModelDims pdims{c_mid.num_layers, c_mid.q_heads, c_mid.head_dim, c_mid.hidden, c_mid.kv_heads,
                                c_mid.mhc_dim()};
    plan::Resources pres = plan::open(pset);
    Arena pstate;
    pstate.resize(std::max<std::size_t>(256u, plan::state_bytes(pset, play, pdims)));
    plan::begin(pset, play, pdims, pres, pstate.at(0), stream, false);
    for (int step = 0; step < 2; ++step) {
      ForwardInput fi = in_reuse.view(0.6f - 0.1f * float(step));
      fi.plan_settings = &pset;
      fi.plan_layout = &play;
      fi.plan_resources = &pres;
      fi.plan_state = pstate.at(0);
      fi.step = step;
      fi.steps = 4;
      dit_eager.forward(fi, stream);
      const auto [rv, ra] = download_outputs(in_reuse, c_mid, stream);
      require(!rv.empty() && !ra.empty(), "reuse eff_s<s with layer_slot produced finite outputs");
    }
    plan::sync(pres);

    dit_eager.release_all();
    dit_graph.release_all();
  }

  // 2. Stateless ResidencyMode::all_streamed on resident Dit matches real streamed Dit bit-exact (merge_hold + post_buf).
  {
    Dit res_dit, str_dit;
    WeightLoadOptions lo_res{};
    res_dit.load(base_ckpt, lo_res, prof, stream);
    WeightLoadOptions lo_str{};
    lo_str.budget.allow_resident_weights = false;
    str_dit.load(base_ckpt, lo_str, prof, stream);

    const std::array<int, 3> sz = {128, 32, 32};
    const int s = 192;
    const std::size_t res_live = res_dit.measure_scratch_bytes(
        s, s, sz, false, 0, ScratchConfig{.moe_chunk = 1024, .residency = ResidencyMode::all_resident});
    const std::size_t res_as_streamed = res_dit.measure_scratch_bytes(
        s, s, sz, false, 0, ScratchConfig{.moe_chunk = 1024, .residency = ResidencyMode::all_streamed});
    const std::size_t real_streamed = str_dit.measure_scratch_bytes(
        s, s, sz, false, 0, ScratchConfig{.moe_chunk = 1024, .residency = ResidencyMode::live});
    require(res_as_streamed == real_streamed,
            "stateless ResidencyMode::all_streamed must match real streamed Dit scratch bit-exact");
    require(res_as_streamed > res_live,
            "all_streamed scratch must strictly exceed all_resident scratch (accounts for merge_hold + post_buf)");
    res_dit.release_all();
    str_dit.release_all();
  }

  // 3. prepare_workspace tight-budget step-down, convergent arena shrink, atomic impossible-cap unwind & Hessian guard.
  {
    Config c_step = cfg;
    c_step.moe_top_k = 6;
    c_step.expert_intermediate = 2048;
    validate(c_step);
    const fs::path step_ckpt = build_mini_dit_checkpoint(scratch / "i737_step_moe", c_step, nullptr);
    const DevInputs in = make_dev_inputs(c_step, 2, 2, 2, 8, 8, 0, stream);
    Dit dit;
    WeightLoadOptions lo{};
    lo.budget.allow_resident_weights = false;
    dit.load(step_ckpt, lo, prof, stream);
    dit.prepare_workspace(in.total_rows, in.valid_rows, in.sizes, false);
    dit.forward(in.view(0.6f), stream);
    const auto [ref_v, ref_a] = download_outputs(in, c_step, stream);

    // 3a. Tight Ledger cap must step down an oversized planned moe_token_chunk=8192 instead of bypassing budget.
    const std::size_t slot_b = dit.weights().stream_pieces().slot_bytes;
    const std::size_t min_ring =
        ring_arena_bytes(dit.weights().min_ring_slots(), slot_b, dit.weights().post_upload_scratch_bytes());
    const std::array<int, 3> big_sz = {7800, 196, 196};
    const int big_rows = 8192;
    const std::size_t s_min = dit.measure_scratch_bytes(
        big_rows, big_rows, big_sz, false, 0,
        ScratchConfig{.moe_chunk = k_min_moe_token_chunk, .residency = ResidencyMode::live});
    const std::size_t s_big = dit.measure_scratch_bytes(
        big_rows, big_rows, big_sz, false, 0, ScratchConfig{.moe_chunk = 8192, .residency = ResidencyMode::live});
    require(s_big > s_min, "8192 chunk scratch must exceed 1024 chunk scratch");

    // Pre-grow scratch_arena_ to s_big (so convergent shrink is also exercised under tight cap!).
    dit.prepare_workspace(big_rows, big_rows, big_sz, false, 0, 0, WorkspacePlan{.moe_token_chunk = 8192});
    require(dit.moe_token_chunk() == 8192, "roomy GPU must accept planned moe_token_chunk=8192");

    const std::size_t owned_ws = dit.phase_scratch_bytes();
    const std::size_t mid_ws = s_min + min_ring + (s_big - s_min) / 2u;
    std::size_t cap_lo = mid_ws;
    std::size_t cap_hi = cuda::device_vram_info(0).total_bytes;
    for (int it = 0; it < 48 && cap_lo < cap_hi; ++it) {
      const std::size_t mid = cap_lo + (cap_hi - cap_lo) / 2u;
      if (vram::usable_bytes(0, owned_ws, mid, 0u) < mid_ws) cap_lo = mid + 1u;
      else cap_hi = mid;
    }
    const std::size_t eff_usable = vram::usable_bytes(0, owned_ws, cap_hi, 0u);
    require(eff_usable >= s_min + min_ring && eff_usable < s_big + min_ring,
            "calibrated tight cap must land strictly between min and 8192-chunk workspace");
    {
      const admission::Ledger::Budget tight_vram(
          cuda::memory_ledger(),
          {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::device, 0}, 0, cap_hi}});
      dit.prepare_workspace(big_rows, big_rows, big_sz, false, 0, 0, WorkspacePlan{.moe_token_chunk = 8192});
      require(dit.moe_token_chunk() < 8192 && dit.moe_token_chunk() >= k_min_moe_token_chunk,
              "tight Ledger cap must step down planned moe_token_chunk=8192 instead of bypassing budget");
      require(dit.phase_scratch_bytes() <= eff_usable,
              "convergent arena shrink must keep total workspace within tight cap");
    }

    // 3b. Impossible cap must fail closed atomically without mutating state/arenas, and subsequent forward is bit-exact.
    dit.prepare_workspace(in.total_rows, in.valid_rows, in.sizes, false, 0, 0,
                          WorkspacePlan{.moe_token_chunk = 1024, .ring_slots = 2});
    const int saved_chunk = dit.moe_token_chunk();
    const int saved_slots = dit.ring_slots();
    const bool saved_hoist = dit.allow_w2_hoist();
    const std::size_t saved_vram = dit.vram_bytes();
    {
      const admission::Ledger::Budget impossible(
          cuda::memory_ledger(),
          {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::device, 0}, 0, std::size_t(1) << 20}});
      const std::string err = check::error_of([&] {
        dit.prepare_workspace(4096, 4096, {3800, 148, 148}, false, 0, 0, WorkspacePlan{.moe_token_chunk = 8192});
      });
      require(!err.empty() && err.find("GiB") != std::string::npos,
              "impossible cap prepare_workspace must fail closed with formatted GiB budget error, got: " + err);
    }
    require(dit.moe_token_chunk() == saved_chunk && dit.ring_slots() == saved_slots &&
                dit.allow_w2_hoist() == saved_hoist && dit.vram_bytes() == saved_vram,
            "failed prepare_workspace must leave Dit state and arenas completely unchanged");
    dit.forward(in.view(0.6f), stream);
    const auto [after_v, after_a] = download_outputs(in, c_step, stream);
    for (std::size_t i = 0; i < ref_v.size(); ++i) {
      require(after_v[i] == ref_v[i], "forward after atomic prepare_workspace failure must be bit-exact (video)");
    }
    for (std::size_t i = 0; i < ref_a.size(); ++i) {
      require(after_a[i] == ref_a[i], "forward after atomic prepare_workspace failure must be bit-exact (audio)");
    }

    // 3c. Hessian capture guard: must never disable allow_w2_hoist when hessian_capture_ is active.
    HessianCaptureConfig hcfg{};
    hcfg.device = 0;
    hcfg.out_dir = scratch / "i737_hcap";
    hcfg.model_cfg = c_step;
    hcfg.checkpoint_hash = "i737_test_hash";
    hcfg.capture_steps = {0};
    HessianCapture hcap(hcfg);
    dit.set_hessian_capture(&hcap);
    dit.prepare_workspace(in.total_rows, in.valid_rows, in.sizes, false, 0, 0,
                          WorkspacePlan{.moe_token_chunk = 1024, .allow_w2_hoist = false});
    require(dit.allow_w2_hoist(), "Hessian capture guard must force allow_w2_hoist=true");
    dit.set_hessian_capture(nullptr);
    dit.release_all();
  }
  std::printf("PASS Issue #737 layer_slot + stateless measure + atomic workspace + Hessian guard\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "--dump-parity") {
    return check::run("magi2_parity_dump", [&] { run_parity_dump(fs::path(argv[2])); });
  }
  if (argc == 3 && std::string_view(argv[1]) == "--measure-scratch") {
    return check::run("magi2_measure_scratch", [&] { run_measure_scratch(fs::path(argv[2])); });
  }
  return check::run("magi2_lifecycle_and_lora", [] {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
      std::printf("SKIP magi2_lifecycle_and_lora: no CUDA device\n");
      std::exit(77);
    }
    CUDA_CHECK(cudaSetDevice(0));
    gpu::Stream stream(true);
    const gpu::Profile prof = gpu::pick(gpu::read(0), {});
    gpu::Overrides int8_ov{};
    int8_ov.dense = attn::Path::mma_int8_f16;
    const gpu::Profile prof_int8 = gpu::pick(gpu::read(0), int8_ov);
    const check::ScratchDir tmp("magi2_lifecycle_lora");
    const Config cfg = make_mini_dit_config();

    const std::vector<LoraDeltaSpec> loras = {
        make_lora_spec("block.layers.2.attention.linear_qkv", 1, cfg.qkv_rows(), cfg.hidden, 8, 901),
        make_lora_spec("block.layers.2.attention.linear_proj", 1, cfg.hidden, cfg.q_dim(), 8, 902),
        make_lora_spec("block.layers.2.mlp.shared_gate_up_proj", 1, 2 * cfg.shared_intermediate, cfg.hidden, 8, 903),
        make_lora_spec("block.layers.2.mlp.shared_down_proj", 1, cfg.hidden, cfg.shared_intermediate, 8, 904),
        make_lora_spec("block.layers.2.mlp.modality_gate_up_proj", 3, 2 * cfg.modality_intermediate, cfg.hidden, 8, 905),
        make_lora_spec("block.layers.2.mlp.modality_down_proj", 3, cfg.hidden, cfg.modality_intermediate, 8, 906),
    };

    const fs::path base_ckpt = build_mini_dit_checkpoint(tmp.dir / "base", cfg, nullptr);
    const fs::path fused_ckpt = build_mini_dit_checkpoint(tmp.dir / "fused", cfg, &loras);
    const fs::path lora_path = write_lora_file(tmp.dir / "mini_dmd2_v4.safetensors", loras, cfg);

    test_scenario1_and_2_lora_and_graph_key(base_ckpt, fused_ckpt, lora_path, cfg, prof_int8, stream);
    test_scenario3_and_4_pipeline_atomic_rollback_and_lifecycle(base_ckpt, tmp.dir, prof, stream);
    test_scenario5_6_7_cancel_tier2_strict_and_residency_parity(base_ckpt, cfg, prof, stream);
    test_scenario8_spark_gqa_in_dit(base_ckpt, cfg, prof, stream);
    test_scenario9_all_layer_mm_and_split_merge_lora(base_ckpt, cfg, tmp.dir, prof_int8, stream);
    test_scenario10_decode_latents_end_to_end(tmp.dir);
    test_scenario11_audio_and_video_ref2v(tmp.dir, prof, stream);
    test_scenario12_oneshot_deferred_decode_est_and_perf(base_ckpt, cfg, tmp.dir, prof, stream);
    test_scenario13_to_16_ssot_vram_lifecycle(base_ckpt, cfg, tmp.dir, prof, stream);
    test_issue_737_layer_slot_stateless_measure_and_atomic_workspace(base_ckpt, cfg, tmp.dir, prof, stream);
  });
}

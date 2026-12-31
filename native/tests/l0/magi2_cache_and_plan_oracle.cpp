#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/admission.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "models/common/blob_store.h"
#include "models/common/cache.h"
#include "models/common/sampler.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/encode_cache.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/schedule.h"
#include "plan/cache.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::require;
using tela::test::l0::DeviceArray;
using tela::test::l0::VramScope;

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
  const std::string text = j.dump(2) + "\n";
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "open mini config.json");
  require(std::fwrite(text.data(), 1, text.size(), fp) == text.size(), "write mini config.json");
  require(std::fclose(fp) == 0, "close mini config.json");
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

fs::path build_mini_dit_checkpoint(const fs::path& dir, const Config& c) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = 200;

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
  add_f32("pre_adapter.text_embedder.weight", {mhc, c.text_in_channels}, 0.01f);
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

    add_bf16_mat(p + "attention.linear_qkv", ma * c.qkv_rows(), c.hidden, 0.008f);
    add_bf16_mat(p + "attention.linear_proj", ma * c.hidden, c.q_dim(), 0.008f);

    if (!c.is_moe_layer(l)) {
      add_bf16_mat(p + "mlp.gate_up_proj", 3 * 2 * c.intermediate_size, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.down_proj", 3 * c.hidden, c.intermediate_size, 0.008f);
    } else {
      add_bf16_mat(p + "mlp.split_linear", c.split_merge_intermediate, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.merge_linear", c.hidden, c.split_merge_intermediate, 0.008f);
      add_bf16_mat(p + "mlp.shared_gate_up_proj", 2 * c.shared_intermediate, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.shared_down_proj", c.hidden, c.shared_intermediate, 0.008f);
      add_bf16_mat(p + "mlp.modality_gate_up_proj", 3 * 2 * c.modality_intermediate, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.modality_down_proj", 3 * c.hidden, c.modality_intermediate, 0.008f);
      add_f32(p + "mlp.moe_mlp.router.weight", {c.moe_total_experts(), c.moe_d_head()}, 0.05f);
      {
        std::vector<std::byte> rb_buf(static_cast<std::size_t>(c.moe_total_experts()) * sizeof(float));
        auto* rbf = reinterpret_cast<float*>(rb_buf.data());
        for (int idx = 0; idx < c.moe_total_experts(); ++idx) {
          const int e = idx % c.moe_experts;
          rbf[idx] = (e < c.moe_top_k ? 5.0f : -5.0f) + det_val(seq, static_cast<std::size_t>(idx), 0.05f);
        }
        ++seq;
        const std::byte* rp = rb_buf.data();
        const std::size_t rbytes = rb_buf.size();
        store.push_back(std::move(rb_buf));
        views.emplace_back(p + "mlp.moe_mlp.router.expert_bias",
                           TensorView{Dtype::f32, {c.moe_total_experts()}, rp, rbytes});
      }
      add_bf16_3d(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head(), 0.01f);
      add_bf16_3d(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate, 0.01f);
    }
  }

  fs::create_directories(dir);
  write_config_json(dir / "config.json", c);
  write_safetensors(dir / "model.safetensors", views);
  return dir / "model.safetensors";
}

double rel_l2(std::span<const float> got, std::span<const float> ref) {
  require(got.size() == ref.size(), "rel_l2 size mismatch");
  double d2 = 0.0, r2 = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    require(std::isfinite(got[i]) && std::isfinite(ref[i]), "non-finite value in rel_l2");
    const double d = double(got[i]) - double(ref[i]);
    d2 += d * d;
    r2 += double(ref[i]) * double(ref[i]);
  }
  return std::sqrt(d2 / std::max(r2, 1e-30));
}

struct MiniBatch {
  DeviceArray<float> d_video_in;
  DeviceArray<float> d_audio_in;
  DeviceArray<std::uint16_t> d_text_in;
  DeviceArray<float> d_coords;
  DeviceArray<float> d_raw_t;
  DeviceArray<std::int32_t> d_perm;
  DeviceArray<std::int32_t> d_inv_perm;
  DeviceArray<float> d_video_out;
  DeviceArray<float> d_audio_out;
  int n_video = 0;
  int n_ref_video = 0;
  int n_audio = 0;
  int n_ref_audio = 0;
  int l_text = 0;
  int total_rows = 0;
  std::array<int, 3> sizes{};

  ForwardInput view(float sigma = 0.6f, bool spark_enabled = false, float spark_topk = 0.5f) noexcept {
    ForwardInput f{};
    f.video_rows_f32 = d_video_in.get();
    f.audio_rows_f32 = d_audio_in.get();
    f.text_rows_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_text_in.get());
    f.coords_f32 = d_coords.get();
    f.raw_t_f32 = d_raw_t.get();
    f.perm = d_perm.get();
    f.inv_perm = d_inv_perm.get();
    f.video_out_f32 = d_video_out.get();
    f.audio_out_f32 = d_audio_out.get();
    f.total_rows = total_rows;
    f.valid_rows = total_rows;
    f.main_video_rows = n_video;
    f.main_audio_rows = n_audio;
    f.sizes = sizes;
    f.fps_mode = 25;
    f.sigma = sigma;
    f.spark_enabled = spark_enabled;
    f.spark_topk = spark_topk;
    return f;
  }

  void check_guards(const char* tag) const {
    d_video_in.check_guards(tag);
    d_audio_in.check_guards(tag);
    d_text_in.check_guards(tag);
    d_coords.check_guards(tag);
    d_raw_t.check_guards(tag);
    d_perm.check_guards(tag);
    d_inv_perm.check_guards(tag);
    d_video_out.check_guards(tag);
    d_audio_out.check_guards(tag);
  }
};

MiniBatch make_mini_batch(const Config& c, int lat_t, int lat_h, int lat_w, int n_audio, int l_text, int ref_h,
                          int ref_w, std::uint64_t seed, int n_ref_audio = 0) {
  MiniBatch b{};
  b.n_video = lat_t * lat_h * lat_w;
  b.n_ref_video = (ref_h > 0 && ref_w > 0) ? (ref_h * ref_w) : 0;
  b.n_audio = n_audio;
  b.n_ref_audio = n_ref_audio;
  b.l_text = l_text;
  RefCoordSpecs rspecs{};
  if (b.n_ref_video > 0) rspecs.image_hw = {{ref_h, ref_w}};
  if (b.n_ref_audio > 0) {
    rspecs.audio_lengths = {b.n_ref_audio};
    rspecs.audio_parents = {-1};
  }

  const ModalityPerm mp = build_modality_perm(b.n_video, n_audio, l_text, b.n_ref_audio, b.n_ref_video);
  b.total_rows = mp.total_rows;
  b.sizes = mp.sizes;
  const std::vector<RopeCoord> coords =
      build_multimodal_coords({lat_t, lat_h, lat_w}, 25.0, n_audio, l_text, rspecs);

  const std::size_t vid_all_elems = std::size_t(b.sizes[0]) * std::size_t(c.video_in_channels);
  const std::size_t aud_elems = std::size_t(b.sizes[1]) * std::size_t(c.audio_in_channels);
  const std::size_t txt_elems = std::size_t(b.sizes[2]) * std::size_t(c.text_in_channels);

  std::vector<float> h_vid(vid_all_elems);
  for (std::size_t i = 0; i < vid_all_elems; ++i) h_vid[i] = det_val(seed + 1, i, 0.5f);
  std::vector<float> h_aud(aud_elems);
  for (std::size_t i = 0; i < aud_elems; ++i) h_aud[i] = det_val(seed + 2, i, 0.5f);
  std::vector<std::uint16_t> h_txt(txt_elems);
  for (std::size_t i = 0; i < txt_elems; ++i) h_txt[i] = bf16::from_f32(det_val(seed + 3, i, 0.3f));

  std::vector<float> h_raw_t(static_cast<std::size_t>(b.total_rows), 0.0f);
  std::fill_n(h_raw_t.data(), b.n_video, 0.7f);
  std::fill_n(h_raw_t.data() + b.n_video, b.n_audio, 0.5f);

  std::vector<float> h_coords(coords.size() * (sizeof(RopeCoord) / sizeof(float)));
  std::memcpy(h_coords.data(), coords.data(), coords.size() * sizeof(RopeCoord));

  b.d_video_in = DeviceArray<float>::guarded(vid_all_elems);
  b.d_audio_in = DeviceArray<float>::guarded(aud_elems);
  b.d_text_in = DeviceArray<std::uint16_t>::guarded(txt_elems);
  b.d_coords = DeviceArray<float>::guarded(h_coords.size());
  b.d_raw_t = DeviceArray<float>::guarded(h_raw_t.size());
  b.d_perm = DeviceArray<std::int32_t>::guarded(mp.perm.size());
  b.d_inv_perm = DeviceArray<std::int32_t>::guarded(mp.inv_perm.size());
  b.d_video_out = DeviceArray<float>::guarded(vid_all_elems);
  b.d_audio_out = DeviceArray<float>::guarded(aud_elems);

  b.d_video_in.upload(h_vid);
  b.d_audio_in.upload(h_aud);
  b.d_text_in.upload(h_txt);
  b.d_coords.upload(h_coords);
  b.d_raw_t.upload(h_raw_t);
  b.d_perm.upload(mp.perm);
  b.d_inv_perm.upload(mp.inv_perm);
  return b;
}

void test_reuse_and_ref_cache_resident_and_ring(const fs::path& ckpt, const Config& cfg, const gpu::Profile& prof,
                                                cudaStream_t stream) {
  {
    MiniBatch warm_b = make_mini_batch(cfg, 1, 2, 2, 4, 4, 0, 0, 1u);
    Dit warm_dit;
    WeightLoadOptions lo{};
    lo.device = 0;
    warm_dit.load(ckpt, lo, prof, stream);
    warm_dit.forward(warm_b.view(0.6f), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    warm_dit.release_all();
  }

  VramScope vram;

  struct Case {
    const char* name;
    int lat_t;
    int lat_h;
    int lat_w;
    int n_audio;
    int l_text;
    int ref_h;
    int ref_w;
    int n_ref_audio;
    bool streamed_ring;
    bool spark_enabled;
    const char* cache_key;
    const char* cache_val;
  };
  const std::array<Case, 7> cases = {{
      {"t2v_resident_reuse2", 2, 2, 4, 8, 8, 0, 0, 0, false, false, "reuse-blocks", "2"},
      {"r2v_resident_reuse2", 2, 2, 4, 8, 8, 2, 4, 0, false, false, "reuse-blocks", "2"},
      {"r2v_ref_audio_reuse2", 2, 2, 4, 8, 8, 2, 4, 4, false, false, "reuse-blocks", "2"},
      {"r2v_ref_audio_reuse2_plus_spark", 4, 8, 8, 16, 16, 4, 4, 8, false, true, "reuse-blocks", "2"},
      {"r2v_resident_adaptive_reuse", 2, 2, 4, 8, 8, 2, 4, 0, false, false, "step-cache", "reuse"},
      {"r2v_ring_streamed_reuse2", 2, 2, 4, 8, 8, 2, 4, 0, true, false, "reuse-blocks", "2"},
      {"r2v_ring_streamed_ref_cache_dna", 2, 2, 4, 8, 8, 2, 4, 0, true, false, "ref-cache", "dna"},
  }};

  for (const Case& tc : cases) {
    MiniBatch b = make_mini_batch(cfg, tc.lat_t, tc.lat_h, tc.lat_w, tc.n_audio, tc.l_text, tc.ref_h, tc.ref_w, 9001u,
                                  tc.n_ref_audio);
    if (tc.n_ref_audio > 0) {
      require(b.n_audio < b.sizes[1], std::string(tc.name) + ": must exercise eff_main_audio < sizes[1] ref audio gap");
    }

    Dit dit;
    WeightLoadOptions lo{};
    lo.device = 0;
    if (tc.streamed_ring) lo.budget.allow_resident_weights = false;
    dit.load(ckpt, lo, prof, stream);
    if (tc.streamed_ring) {
      require(!dit.weights().stream_pieces().copies.empty(),
              std::string(tc.name) + ": streamed ring must have non-empty stream_pieces");
    }

    const ForwardInput base_in = b.view(0.6f, tc.spark_enabled, 0.5f);
    b.d_video_out.poison_nan(stream);
    b.d_audio_out.poison_nan(stream);
    dit.forward(base_in, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> ref_v = b.d_video_out.download();
    const std::vector<float> ref_a = b.d_audio_out.download();
    const int caps_before_reuse = dit.graph_captures();
    if (!tc.streamed_ring) {
      require(caps_before_reuse == 1, std::string(tc.name) + ": resident non-reuse must capture CUDA Graph");
    }

    plan::Settings ps{};
    require(plan::set(ps, tc.cache_key, tc.cache_val, cfg.num_layers), "plan::set reuse case");
    const plan::Settings rcfg = reuse_only_settings(ps);
    const plan::Layout lay = make_plan_layout(b.total_rows, b.n_video + b.n_audio);
    const plan::ModelDims dims{
        .blocks = cfg.num_layers,
        .heads = cfg.q_heads,
        .head_dim = cfg.head_dim,
        .hidden = cfg.hidden,
        .kv_heads = cfg.kv_heads,
        .boundary_dim = cfg.mhc_dim(),
    };
    plan::Resources res = plan::open(rcfg);
    const std::size_t state_b = plan::state_bytes(rcfg, lay, dims);
    auto d_plan_state = DeviceArray<std::byte>::guarded(state_b);
    plan::begin(rcfg, lay, dims, res, d_plan_state.get(), stream, false);
    require(res.cache && res.cache->heads() == cfg.kv_heads && res.cache->hidden() == cfg.mhc_dim(),
            std::string(tc.name) + ": ReuseCache must use GQA kv_heads and 4-stream mHC boundary_dim");
    if (ps.reuse_adaptive) {
      require(res.adaptive_boundaries != nullptr,
              std::string(tc.name) + ": adaptive reuse must prepare AdaptiveBoundary");
    }

    ForwardInput f0 = b.view(0.6f, tc.spark_enabled, 0.5f);
    f0.plan_settings = &ps;
    f0.plan_layout = &lay;
    f0.plan_resources = &res;
    f0.plan_state = d_plan_state.get();
    f0.step = 0;
    f0.steps = 4;

    b.d_video_out.poison_nan(stream);
    b.d_audio_out.poison_nan(stream);
    dit.forward(f0, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> s0_v = b.d_video_out.download();
    const std::vector<float> s0_a = b.d_audio_out.download();
    require(dit.graph_captures() == caps_before_reuse,
            std::string(tc.name) + ": reuse step must bypass CUDA Graph capture");
    require(s0_v == ref_v && s0_a == ref_a, std::string(tc.name) + ": step 0 store must be bit-exact vs baseline");

    ForwardInput f1 = f0;
    f1.step = 1;
    b.d_video_out.poison_nan(stream);
    b.d_audio_out.poison_nan(stream);
    dit.forward(f1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> s1_v = b.d_video_out.download();
    const std::vector<float> s1_a = b.d_audio_out.download();

    const std::size_t act_vid_elems = std::size_t(b.n_video) * std::size_t(cfg.video_in_channels);
    const std::size_t act_aud_elems = std::size_t(b.n_audio) * std::size_t(cfg.audio_in_channels);
    const double v_err = rel_l2(std::span<const float>(s1_v.data(), act_vid_elems),
                                std::span<const float>(ref_v.data(), act_vid_elems));
    const double a_err = rel_l2(std::span<const float>(s1_a.data(), act_aud_elems),
                                std::span<const float>(ref_a.data(), act_aud_elems));
    require(v_err < 5e-3 && a_err < 5e-3,
            std::string(tc.name) + ": step 1 reuse load rel_l2 too high: v=" + std::to_string(v_err) +
                " a=" + std::to_string(a_err));

    ForwardInput f2 = f0;
    f2.step = 2;
    b.d_video_out.poison_nan(stream);
    b.d_audio_out.poison_nan(stream);
    dit.forward(f2, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<float> s2_v = b.d_video_out.download();
    const std::vector<float> s2_a = b.d_audio_out.download();
    require(s2_v == s1_v && s2_a == s1_a,
            std::string(tc.name) + ": step 2 load replay must be bit-exact vs step 1");

    if (ps.reuse_adaptive) {
      ForwardInput f3 = f0;
      f3.step = 3;
      b.d_video_out.poison_nan(stream);
      b.d_audio_out.poison_nan(stream);
      dit.forward(f3, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const std::vector<float> s3_v = b.d_video_out.download();
      const std::vector<float> s3_a = b.d_audio_out.download();
      const double v3_err = rel_l2(std::span<const float>(s3_v.data(), act_vid_elems),
                                   std::span<const float>(ref_v.data(), act_vid_elems));
      const double a3_err = rel_l2(std::span<const float>(s3_a.data(), act_aud_elems),
                                   std::span<const float>(ref_a.data(), act_aud_elems));
      require(v3_err < 5e-3 && a3_err < 5e-3,
              std::string(tc.name) + ": adaptive step 3 (eff_max) rel_l2 too high: v=" + std::to_string(v3_err) +
                  " a=" + std::to_string(a3_err));
    }

    b.check_guards(tc.name);
    d_plan_state.check_guards(tc.name);
    plan::release_caches(res);
    require(res.cache->host_bytes() == 0u, std::string(tc.name) + ": release_caches must drop host_bytes to 0");
    plan::close(res);
    dit.free_vram(stream);
    require(dit.vram_bytes() == 0u, std::string(tc.name) + ": Dit::free_vram must release all VRAM");
    dit.release_all();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("  [PASS] %s (v_rel_l2=%.5f a_rel_l2=%.5f, 0 Ring deadlock, 0 OOB)\n", tc.name, v_err, a_err);
  }

  vram.check_clean("test_reuse_and_ref_cache_resident_and_ring");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger must stay healthy after reuse/ring tests");

  {
    VramScope vram_cap;
    MiniBatch b = make_mini_batch(cfg, 1, 2, 4, 8, 8, 2, 4, 31415u);
    Dit dit;
    WeightLoadOptions lo{};
    lo.device = 0;
    dit.load(ckpt, lo, prof, stream);

    plan::Settings ps{};
    require(plan::set(ps, "reuse-blocks", "2", cfg.num_layers), "reuse-blocks=2 for disabled-cache test");
    const plan::Settings rcfg = reuse_only_settings(ps);
    const plan::Layout lay = make_plan_layout(b.total_rows, b.n_video + b.n_audio);
    const plan::ModelDims dims{cfg.num_layers, cfg.q_heads, cfg.head_dim, cfg.hidden, cfg.kv_heads, cfg.mhc_dim()};
    plan::Resources res = plan::open(rcfg);
    auto d_plan_state = DeviceArray<std::byte>::guarded(plan::state_bytes(rcfg, lay, dims));
    res.cache->prepare(0, b.total_rows - (b.n_video + b.n_audio), cfg.kv_heads, cfg.head_dim, cfg.mhc_dim(),
                       d_plan_state.get(), stream);
    require(res.cache->blocks() == 0, "simulated pin-cap disabled ReuseCache must have blocks()==0");

    ForwardInput f = b.view(0.6f);
    f.plan_settings = &ps;
    f.plan_layout = &lay;
    f.plan_resources = &res;
    f.plan_state = d_plan_state.get();
    f.steps = 4;
    for (int step = 0; step < 4; ++step) {
      f.step = step;
      dit.forward(f, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(dit.graph_captures() == 1 && dit.graph_replays() == 3,
            "cache->blocks()==0 must capture once and replay 3 times without GraphKey recapture thrash");
    require(dit.last_graph_key().has_value() && dit.last_graph_key()->reuse_mode == attn::Reuse::none &&
                dit.last_graph_key()->reuse_depth == 0,
            "cache->blocks()==0 GraphKey must canonicalize reuse_mode=none and reuse_depth=0");

    b.check_guards("disabled_cache_graph_key");
    d_plan_state.check_guards("disabled_cache_graph_key");
    plan::release_caches(res);
    plan::close(res);
    dit.release_all();
    d_plan_state = {};
    b = {};
    CUDA_CHECK(cudaStreamSynchronize(stream));
    vram_cap.check_clean("disabled_cache_graph_key");
    std::printf("  [PASS] disabled_cache_graph_key_stability (blocks=0 -> 1 capture, 3 replays, 0 thrash)\n");
  }
}

void test_step_cache_tea_taylor_and_audio_guard(const fs::path& ckpt, const Config& cfg, const gpu::Profile& prof,
                                                cudaStream_t stream) {
  {
    constexpr std::size_t k_vid = 48u * 32u;
    constexpr std::size_t k_aud = 64u * 16u;
    std::vector<float> h_v_prev(k_vid), h_v_prev2(k_vid), h_v_curr(k_vid);
    std::vector<float> h_a_prev(k_aud), h_a_prev2(k_aud), h_a_curr(k_aud);
    for (std::size_t i = 0; i < k_vid; ++i) {
      h_v_prev2[i] = det_val(11u, i, 1.0f);
      h_v_prev[i] = h_v_prev2[i] + det_val(12u, i, 0.05f);
      h_v_curr[i] = h_v_prev[i] + det_val(13u, i, 0.05f);
    }
    for (std::size_t i = 0; i < k_aud; ++i) {
      h_a_prev2[i] = det_val(21u, i, 1.0f);
      h_a_prev[i] = h_a_prev2[i] + det_val(22u, i, 0.5f);
      h_a_curr[i] = h_a_prev[i] + det_val(23u, i, 0.5f);
    }

    auto d_v_prev = DeviceArray<float>::guarded(k_vid);
    auto d_v_prev2 = DeviceArray<float>::guarded(k_vid);
    auto d_v_curr = DeviceArray<float>::guarded(k_vid);
    auto d_v_fc = DeviceArray<float>::guarded(k_vid);
    auto d_a_prev = DeviceArray<float>::guarded(k_aud);
    auto d_a_curr = DeviceArray<float>::guarded(k_aud);
    auto d_sums_oracle = DeviceArray<double>::guarded(4u);

    d_v_prev.upload(h_v_prev);
    d_v_prev2.upload(h_v_prev2);
    d_v_curr.upload(h_v_curr);
    d_a_prev.upload(h_a_prev);
    d_a_curr.upload(h_a_curr);

    plan::rel_l1_accum_gpu(d_v_curr.get(), d_v_prev.get(), k_vid, d_sums_oracle.get(), stream);
    plan::rel_l1_accum_gpu(d_a_curr.get(), d_a_prev.get(), k_aud, d_sums_oracle.get() + 2, stream);
    constexpr float k_alpha = -0.15f;
    plan::forecast_x0_gpu(d_v_prev.get(), d_v_prev2.get(), d_v_fc.get(), k_vid, k_alpha, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const std::vector<double> got_sums = d_sums_oracle.download();
    double v_diff = 0.0, v_ref = 0.0, a_diff = 0.0, a_ref = 0.0;
    for (std::size_t i = 0; i < k_vid; ++i) {
      v_diff += std::abs(double(h_v_curr[i]) - double(h_v_prev[i]));
      v_ref += std::abs(double(h_v_prev[i]));
    }
    for (std::size_t i = 0; i < k_aud; ++i) {
      a_diff += std::abs(double(h_a_curr[i]) - double(h_a_prev[i]));
      a_ref += std::abs(double(h_a_prev[i]));
    }
    require(std::abs(got_sums[0] - v_diff) <= 1e-3 && std::abs(got_sums[1] - v_ref) <= 1e-3 &&
                std::abs(got_sums[2] - a_diff) <= 1e-3 && std::abs(got_sums[3] - a_ref) <= 1e-3,
            "rel_l1_accum_gpu FP64 oracle mismatch");
    const double v_rel = got_sums[0] / (got_sums[1] + 1e-8);
    const double a_rel = got_sums[2] / (got_sums[3] + 1e-8);
    const double ref_v_rel = v_diff / (v_ref + 1e-8);
    const double ref_a_rel = a_diff / (a_ref + 1e-8);
    require(std::abs(v_rel - ref_v_rel) <= 1e-5 && std::abs(a_rel - ref_a_rel) <= 1e-5,
            "rel_l1 ratio must match FP64 oracle within 1e-5");

    const std::vector<float> got_fc = d_v_fc.download();
    std::vector<float> ref_fc(k_vid);
    for (std::size_t i = 0; i < k_vid; ++i) {
      ref_fc[i] =
          static_cast<float>(double(h_v_prev[i]) + double(k_alpha) * (double(h_v_prev[i]) - double(h_v_prev2[i])));
    }
    require(rel_l2(got_fc, ref_fc) <= 1e-5, "forecast_x0_gpu FP64 oracle mismatch");
    tela::model::steps::linear(d_v_fc.get(), d_v_prev.get(), nullptr, nullptr, nullptr, k_vid,
                               {.c_x = 1.0f, .w0 = -0.1f}, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_v_prev.check_guards("step_cache");
    d_v_prev2.check_guards("step_cache");
    d_v_curr.check_guards("step_cache");
    d_v_fc.check_guards("step_cache");
    d_a_prev.check_guards("step_cache");
    d_a_curr.check_guards("step_cache");
    d_sums_oracle.check_guards("step_cache");
  }

  VramScope vram;
  auto d_sums = DeviceArray<double>::guarded(4u);

  plan::Settings tea_s{};
  require(plan::set(tea_s, "step-cache", "tea", cfg.num_layers), "tea setup");
  require(plan::set(tea_s, "step-cache-thresh", "0.22", cfg.num_layers), "tea thresh setup");
  require(!plan::should_skip_step(tea_s, 6, 16, 0.0f, true, true, 0, 0.50f, plan::AudioSkipMode::all_runs),
          "mutation kill-proof: check_audio=all_runs with d_video=0 and d_audio>thresh MUST NOT skip (steps=16)");
  require(!plan::should_skip_step(tea_s, 4, 8, 0.0f, true, true, 0, 0.50f, plan::AudioSkipMode::all_runs),
          "mutation kill-proof: check_audio=all_runs with d_video=0 and d_audio>thresh MUST NOT skip (steps=8)");
  require(plan::should_skip_step(tea_s, 6, 16, 0.05f, true, true, 0, 0.05f, plan::AudioSkipMode::all_runs),
          "tea must skip when both video and audio rel_l1 <= thresh");

  Dit dit;
  WeightLoadOptions lo{};
  lo.device = 0;
  dit.load(ckpt, lo, prof, stream);

  MiniBatch b = make_mini_batch(cfg, 1, 2, 4, 8, 8, 0, 0, 777u);
  plan::Settings tay_s{};
  require(plan::set(tay_s, "step-cache", "taylor", cfg.num_layers), "taylor setup");
  require(plan::set(tay_s, "step-cache-thresh", "10.0", cfg.num_layers), "high thresh to exercise forecast skip");
  require(!plan::should_skip_step(tay_s, 4, 6, 0.01f, false, true, 0, 0.01f, plan::AudioSkipMode::all_runs),
          "steps<12 taylor with check_audio=all_runs must require have_metric");
  require(plan::should_skip_step(tay_s, 4, 6, 0.01f, true, true, 0, 0.01f, plan::AudioSkipMode::all_runs),
          "steps<12 taylor with have_metric && audio <= thresh must allow forecast");

  const std::size_t vid_elems = std::size_t(b.n_video) * std::size_t(cfg.video_in_channels);
  const std::size_t aud_elems = std::size_t(b.n_audio) * std::size_t(cfg.audio_in_channels);
  auto d_p1_v = DeviceArray<float>::guarded(vid_elems);
  auto d_p2_v = DeviceArray<float>::guarded(vid_elems);
  auto d_p1_a = DeviceArray<float>::guarded(aud_elems);
  auto d_p2_a = DeviceArray<float>::guarded(aud_elems);
  float* p1_v = d_p1_v.get();
  float* p2_v = d_p2_v.get();
  float* p1_a = d_p1_a.get();
  float* p2_a = d_p2_a.get();

  int skipped = 0;
  int computed = 0;
  bool have_prev = false, have_prev2 = false, have_metric = false;
  int consec_skips = 0;
  float lv = 0.0f, la = 0.0f;
  const Schedule sched = dual_shift_steps(16, 7.0f, 3.0f);
  for (int step = 0; step < 16; ++step) {
    if (plan::should_skip_step(tay_s, step, 16, lv, have_metric, have_prev2, consec_skips, la,
                               plan::AudioSkipMode::all_runs)) {
      plan::forecast_x0_gpu(p1_v, p2_v, b.d_video_out.get(), vid_elems, tay_s.taylor_alpha, stream);
      plan::forecast_x0_gpu(p1_a, p2_a, b.d_audio_out.get(), aud_elems, tay_s.taylor_alpha, stream);
      ++consec_skips;
      ++skipped;
    } else {
      ForwardInput f = b.view(sched.video_ts[static_cast<std::size_t>(step)]);
      f.qkv_chunk = 256;
      dit.forward(f, stream);
      consec_skips = 0;
      ++computed;
      if (have_prev) {
        plan::rel_l1_accum_gpu(b.d_video_out.get(), p1_v, vid_elems, d_sums.get(), stream);
        plan::rel_l1_accum_gpu(b.d_audio_out.get(), p1_a, aud_elems, d_sums.get() + 2, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto hs = d_sums.download();
        lv = static_cast<float>(hs[0] / (hs[1] + 1e-8));
        la = static_cast<float>(hs[2] / (hs[3] + 1e-8));
        have_metric = true;
        std::swap(p1_v, p2_v);
        std::swap(p1_a, p2_a);
        have_prev2 = true;
      } else {
        have_prev = true;
      }
      CUDA_CHECK(cudaMemcpyAsync(p1_v, b.d_video_out.get(), vid_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(p1_a, b.d_audio_out.get(), aud_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    const float dt_v = sched.video_ts[static_cast<std::size_t>(step)] - sched.video_ts[static_cast<std::size_t>(step + 1)];
    const float dt_a = sched.audio_ts[static_cast<std::size_t>(step)] - sched.audio_ts[static_cast<std::size_t>(step + 1)];
    tela::model::steps::linear(b.d_video_in.get(), b.d_video_out.get(), nullptr, nullptr, nullptr, vid_elems,
                               {.c_x = 1.0f, .w0 = -dt_v}, stream);
    tela::model::steps::linear(b.d_audio_in.get(), b.d_audio_out.get(), nullptr, nullptr, nullptr, aud_elems,
                               {.c_x = 1.0f, .w0 = -dt_a}, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(skipped >= 4 && computed + skipped == 16,
          "16-step Taylor loop must skip redundant DiT sweeps cleanly: skipped=" + std::to_string(skipped));
  const std::vector<float> final_v = b.d_video_in.download();
  const std::vector<float> final_a = b.d_audio_in.download();
  for (float x : final_v) require(std::isfinite(x), "non-finite video latent after Taylor step-cache loop");
  for (float x : final_a) require(std::isfinite(x), "non-finite audio latent after Taylor step-cache loop");

  require(dit.last_graph_key().has_value() && dit.last_graph_key()->qkv_chunk == 256,
          "GraphKey must record qkv_chunk");
  const int caps_256 = dit.graph_captures();
  ForwardInput f_qkv512 = b.view(0.5f);
  f_qkv512.qkv_chunk = 512;
  dit.forward(f_qkv512, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(dit.graph_captures() == caps_256 + 1, "mutating qkv_chunk must trigger distinct GraphKey recapture");

  d_sums.check_guards("step_cache");
  d_p1_v.check_guards("step_cache");
  d_p2_v.check_guards("step_cache");
  d_p1_a.check_guards("step_cache");
  d_p2_a.check_guards("step_cache");
  b.check_guards("step_cache_batch");

  dit.release_all();
  d_sums = {};
  d_p1_v = {};
  d_p2_v = {};
  d_p1_a = {};
  d_p2_a = {};
  b = {};
  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("test_step_cache_tea_taylor_and_audio_guard");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger must stay healthy after step-cache test");
  std::printf("  [PASS] step_cache_tea_taylor_and_audio_guard (FP64 oracle, audio guard, skipped=%d/16)\n", skipped);
}

void test_encode_cache_disk_roundtrip_and_corrupt_recovery(const fs::path& dir) {
  const fs::path enc_file = dir / "fake_qwen35.safetensors";
  const fs::path vae_file = dir / "fake_wan_vae.safetensors";
  {
    std::ofstream f1(enc_file, std::ios::binary | std::ios::trunc);
    f1 << "qwen35-stub-bytes";
    std::ofstream f2(vae_file, std::ios::binary | std::ios::trunc);
    f2 << "wan-vae-stub-bytes";
  }

  BlobStore store(dir / "prompts_l0", k_encode_blob_version);
  cache::PieceTrack<k_encode_piece_count> track;

  const cache::Digest dp = prompt_cache_digest({enc_file, {}, "hello magi2", 61, 5120, {}});
  const cache::Digest dff = first_frame_cache_digest({false, {}, {}, {}, 896, 512, 48});
  const cache::Digest dri = ref_images_cache_digest({vae_file, 48, {}});
  const cache::Digest dc = coords_cache_digest({5, 32, 56, 25.0, 215, 4, nullptr});
  const std::array<cache::Digest, k_encode_piece_count> wanted = {dp, dff, dri, dc};

  PromptBlob staged{4, 5120, std::vector<std::uint16_t>(4u * 5120u, 0x3c00u)};
  const std::string key = Sha256::hex_of(dp);
  store.store(key, pack_prompt_blob(staged));
  for (std::size_t i = 0; i < k_encode_piece_count; ++i) track.commit(i, wanted[i]);
  require(track.check(wanted, false).all_hit, "warm PieceTrack must hit");

  std::vector<std::byte> raw;
  PromptBlob loaded{};
  require(store.load(key, raw) && unpack_prompt_blob(raw, 5120, loaded) && loaded.bf16_bits == staged.bf16_bits,
          "BlobStore prompt reload must be bit-exact");

  const fs::path blob_path = store.entry_path(key);
  {
    std::fstream f(blob_path, std::ios::in | std::ios::out | std::ios::binary);
    require(f.is_open(), "open blob for corruption");
    f.seekg(-4, std::ios::end);
    char c = 0;
    f.read(&c, 1);
    c ^= 0x7f;
    f.seekp(-4, std::ios::end);
    f.write(&c, 1);
  }
  require(!store.load(key, raw) && !fs::exists(blob_path),
          "corrupt blob must miss and auto-evict cleanly");

  store.store(key, pack_prompt_blob(staged));
  require(store.load(key, raw) && unpack_prompt_blob(raw, 5120, loaded) && loaded.bf16_bits == staged.bf16_bits,
          "re-stored blob after corrupt eviction must recover cleanly");
  std::printf("  [PASS] encode_cache_disk_roundtrip_and_corrupt_recovery\n");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("magi2_cache_and_plan_oracle", [] {
    const check::ScratchDir tmp("magi2_cache_and_plan_oracle");
    const Config cfg = make_mini_dit_config();
    const fs::path ckpt = build_mini_dit_checkpoint(tmp.dir / "ckpt", cfg);
    const gpu::Profile prof = gpu::pick(gpu::read(0), {});
    auto stream = gpu::Stream::create(true);

    test_reuse_and_ref_cache_resident_and_ring(ckpt, cfg, prof, stream);
    test_step_cache_tea_taylor_and_audio_guard(ckpt, cfg, prof, stream);
    test_encode_cache_disk_roundtrip_and_corrupt_recovery(tmp.dir);
  });
}

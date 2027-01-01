#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/schedule.h"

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
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::require;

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

Config make_test_config() {
  Config c{};
  c.num_layers = 4;
  c.hidden = 768;
  c.head_dim = 128;
  c.q_heads = 8;
  c.kv_heads = 2;
  c.video_in_channels = 48;
  c.audio_in_channels = 64;
  c.text_in_channels = 5120;
  c.intermediate_size = 512;
  c.mm_layers = {0, 3, -1, -1};
  c.mm_layer_count = 2;
  c.use_multimodal_rope = true;
  c.mhc_streams = 4;
  c.moe_heads = 4;
  c.moe_experts = 8;
  c.moe_top_k = 2;
  c.moe_route_scale = 5.16f;
  c.moe_first_layer = 1;
  c.moe_last_layer = 2;
  c.expert_intermediate = 256;
  c.shared_intermediate = 256;
  c.modality_intermediate = 256;
  c.split_merge_intermediate = 1024;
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
  require(fp != nullptr, "open config.json");
  require(std::fwrite(text.data(), 1, text.size(), fp) == text.size(), "write config.json");
  require(std::fclose(fp) == 0, "close config.json");
}

fs::path build_test_checkpoint(const fs::path& dir, const Config& c) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = 700;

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

  ForwardInput view(float sigma = 0.6f) const noexcept {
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
    f.fps_mode = 25;
    f.sigma = sigma;
    return f;
  }
};

DevInputs make_dev_inputs(const Config& c, int lat_t, int lat_h, int lat_w, int n_audio, int l_text,
                          cudaStream_t stream) {
  const int n_video = lat_t * lat_h * lat_w;
  const int valid = n_video + n_audio + l_text;
  DevInputs d{};
  d.total_rows = valid;
  d.valid_rows = valid;
  d.sizes = {n_video, n_audio, l_text};

  const std::vector<RopeCoord> h_coords = build_multimodal_coords({lat_t, lat_h, lat_w}, 25.0, n_audio, l_text, {}, 0);
  std::vector<float> h_vid(std::size_t(n_video) * c.video_in_channels);
  std::vector<float> h_aud(std::size_t(n_audio) * c.audio_in_channels);
  std::vector<std::uint16_t> h_txt(std::size_t(l_text) * c.text_in_channels);
  for (std::size_t i = 0; i < h_vid.size(); ++i) h_vid[i] = det_val(11, i, 0.5f);
  for (std::size_t i = 0; i < h_aud.size(); ++i) h_aud[i] = det_val(12, i, 0.5f);
  for (std::size_t i = 0; i < h_txt.size(); ++i) h_txt[i] = bf16::from_f32(det_val(13, i, 0.5f));

  std::vector<float> h_raw_t(static_cast<std::size_t>(valid), 0.6f);
  for (int i = n_video + n_audio; i < valid; ++i) h_raw_t[static_cast<std::size_t>(i)] = 0.0f;

  std::vector<std::int32_t> h_perm(static_cast<std::size_t>(valid));
  std::vector<std::int32_t> h_inv(static_cast<std::size_t>(valid));
  for (int i = 0; i < valid; ++i) {
    h_perm[static_cast<std::size_t>(i)] = i;
    h_inv[static_cast<std::size_t>(i)] = i;
  }

  constexpr std::size_t k_a = 256;
  auto ru = [](std::size_t n) { return ((n + k_a - 1) / k_a) * k_a; };
  const std::size_t bv = ru(h_vid.size() * sizeof(float));
  const std::size_t ba = ru(h_aud.size() * sizeof(float));
  const std::size_t bt = ru(h_txt.size() * sizeof(std::uint16_t));
  const std::size_t bc = ru(h_coords.size() * sizeof(RopeCoord));
  const std::size_t br = ru(h_raw_t.size() * sizeof(float));
  const std::size_t bp = ru(h_perm.size() * sizeof(std::int32_t));
  const std::size_t total_b = bv + ba + bt + bc + br + bp + bp + bv + ba;
  d.mem.resize(total_b);

  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> std::byte* {
    std::byte* p = d.mem.at(off);
    off += bytes;
    return p;
  };
  d.video_in = reinterpret_cast<float*>(take(bv));
  d.audio_in = reinterpret_cast<float*>(take(ba));
  d.text_in = reinterpret_cast<__nv_bfloat16*>(take(bt));
  d.coords = reinterpret_cast<float*>(take(bc));
  d.raw_t = reinterpret_cast<float*>(take(br));
  d.perm = reinterpret_cast<std::int32_t*>(take(bp));
  d.inv_perm = reinterpret_cast<std::int32_t*>(take(bp));
  d.video_out = reinterpret_cast<float*>(take(bv));
  d.audio_out = reinterpret_cast<float*>(take(ba));

  CUDA_CHECK(cudaMemcpyAsync(d.video_in, h_vid.data(), h_vid.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d.audio_in, h_aud.data(), h_aud.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d.text_in, h_txt.data(), h_txt.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d.coords, h_coords.data(), h_coords.size() * sizeof(RopeCoord), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d.raw_t, h_raw_t.data(), h_raw_t.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d.perm, h_perm.data(), h_perm.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d.inv_perm, h_inv.data(), h_inv.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return d;
}

std::pair<std::vector<float>, std::vector<float>> download_outputs(const DevInputs& in, const Config& c,
                                                                   cudaStream_t stream) {
  std::vector<float> v(std::size_t(in.sizes[0]) * c.video_in_channels);
  std::vector<float> a(std::size_t(in.sizes[1]) * c.audio_in_channels);
  CUDA_CHECK(cudaMemcpyAsync(v.data(), in.video_out, v.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(a.data(), in.audio_out, a.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return {std::move(v), std::move(a)};
}

void require_bit_exact(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
  require(got.size() == ref.size() && !got.empty(), std::string(label) + ": size mismatch");
  double max_abs = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    require(std::isfinite(got[i]), std::string(label) + ": non-finite output");
    max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(ref[i])));
  }
  require(max_abs == 0.0 && std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0,
          std::string(label) + ": expected bit-exact parity (max_abs=" + std::to_string(max_abs) + ")");
}

void run_tests() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("SKIP magi2_interleaved_and_dense_scope (no CUDA device)\n");
    return;
  }

  const check::TempDir tmp("magi2_interleaved_dense");
  const Config cfg = make_test_config();
  const fs::path ckpt = build_test_checkpoint(tmp.dir, cfg);
  CUDA_CHECK(cudaSetDevice(0));
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  gpu::Stream stream(true);

  {
    Dit warm;
    WeightLoadOptions wo{};
    wo.budget.vram_cap_bytes = 0u;
    warm.load(ckpt, wo, prof, stream);
    DevInputs win = make_dev_inputs(cfg, 2, 2, 2, 4, 4, stream);
    warm.forward(win.view(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    warm.release_all();
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t pin_before = Pinned::total_pinned_bytes();
  const std::size_t vram_before = cuda::device_vram_info(0).free_bytes;
  std::size_t scratch_fused = 0;
  std::size_t scratch_split = 0;
  test_gpu::VramScope vram_scope;

  {
    DevInputs in = make_dev_inputs(cfg, 2, 2, 2, 4, 4, stream);

    std::vector<float> ref_v;
    std::vector<float> ref_a;
    std::size_t total_split_bytes = 0;
    std::size_t adapter_bytes = 0;
    std::size_t max_non_adapter_bytes = 0;
    {
      Dit ref_dit;
      WeightLoadOptions lo{};
      lo.budget.vram_cap_bytes = 0u;
      lo.piece_soft_cap_bytes = std::size_t(1536) << 20;
      lo.placement_order = core::PlacementOrder::prefix;
      ref_dit.load(ckpt, lo, prof, stream);
      require(ref_dit.weights().layer_pieces(0).mlp_down_piece == ref_dit.weights().layer_pieces(0).mlp_piece,
              "large piece_soft_cap keeps dense layer 0 fused (split_down == false)");
      scratch_fused = ref_dit.scratch_bytes(in.total_rows, in.valid_rows, in.sizes, false);
      ref_dit.forward(in.view(0.6f), stream);
      std::tie(ref_v, ref_a) = download_outputs(in, cfg, stream);
      ref_dit.release_all();
    }

    const std::size_t split_cap = std::size_t(2) << 20;
    {
      Dit split_dit;
      WeightLoadOptions lo{};
      lo.budget.vram_cap_bytes = 0u;
      lo.piece_soft_cap_bytes = split_cap;
      lo.placement_order = core::PlacementOrder::interleaved;
      split_dit.load(ckpt, lo, prof, stream);
      const LayerPieces& lp0 = split_dit.weights().layer_pieces(0);
      const LayerPieces& lp1 = split_dit.weights().layer_pieces(1);
      const LayerPieces& lp3 = split_dit.weights().layer_pieces(3);
      require(lp0.mlp_down_piece != lp0.mlp_piece && lp3.mlp_down_piece != lp3.mlp_piece,
              "tight piece_soft_cap must trigger dense split_down on layers 0 and 3");
      require(lp1.moe_pieces_per_head == 2, "tight piece_soft_cap must split MoE heads into 2 pieces");
      total_split_bytes = split_dit.weights().summary().vram_bytes;
      adapter_bytes = split_dit.weights().piece_bytes(split_dit.weights().adapter_piece());
      for (int i = 1; i < split_dit.weights().piece_count(); ++i) {
        max_non_adapter_bytes = std::max(max_non_adapter_bytes, split_dit.weights().piece_bytes(i));
      }
      scratch_split = split_dit.scratch_bytes(in.total_rows, in.valid_rows, in.sizes, false);
      require(scratch_split > 0 && scratch_fused > 0, "measured scratch bytes must be positive");
      const std::size_t large_s_scratch =
          split_dit.scratch_bytes(8192, 8192, {6144, 1024, 1024}, false);
      require(large_s_scratch > scratch_split, "large-sequence scratch scales cleanly under scoped split_down");
      split_dit.forward(in.view(0.6f), stream);
      const auto [sv, sa] = download_outputs(in, cfg, stream);
      require_bit_exact(sv, ref_v, "dense split_down video");
      require_bit_exact(sa, ref_a, "dense split_down audio");
      split_dit.release_all();
    }

    const std::size_t rest_bytes = total_split_bytes - adapter_bytes;
    const std::size_t partial_vram = adapter_bytes + rest_bytes / 3u;
    const std::size_t partial_pin = rest_bytes / 3u;

    std::uint64_t prefix_layout_hash = 0;
    std::uint64_t prefix_weights_hash = 0;
    {
      Dit pref_dit;
      WeightLoadOptions lo{};
      lo.budget.host_pin_budget_bytes = partial_pin;
      lo.piece_soft_cap_bytes = split_cap;
      lo.placement_order = core::PlacementOrder::prefix;
      pref_dit.prepare_layout(ckpt, lo, prof);
      VramPlan vp{};
      vp.fits = true;
      vp.weight_vram_target = partial_vram;
      pref_dit.realize_plan(vp, lo.budget, stream);
      const PieceSummary ps = pref_dit.weights().summary();
      require(ps.vram_pieces > 0 && ps.tier1_pieces > 0 && ps.tier2_pieces > 0,
              "prefix partial budget must populate all 3 tiers");
      prefix_layout_hash = pref_dit.weights().tier_layout_hash();
      prefix_weights_hash = pref_dit.weights().weights_hash();
      pref_dit.forward(in.view(0.6f), stream);
      const auto [pv, pa] = download_outputs(in, cfg, stream);
      require_bit_exact(pv, ref_v, "prefix 3-tier video");
      require_bit_exact(pa, ref_a, "prefix 3-tier audio");
      pref_dit.release_all();
    }

    {
      Dit inter_dit;
      WeightLoadOptions lo{};
      lo.budget.host_pin_budget_bytes = partial_pin;
      lo.piece_soft_cap_bytes = split_cap;
      lo.placement_order = core::PlacementOrder::interleaved;
      inter_dit.prepare_layout(ckpt, lo, prof);
      VramPlan vp{};
      vp.fits = true;
      vp.weight_vram_target = partial_vram;
      inter_dit.realize_plan(vp, lo.budget, stream);
      const PieceSummary is = inter_dit.weights().summary();
      require(is.vram_pieces > 0 && is.tier1_pieces > 0 && is.tier2_pieces > 0,
              "interleaved partial budget must populate all 3 tiers");
      require(inter_dit.weights().piece_tier(inter_dit.weights().adapter_piece()) == core::ResidencyTier::vram,
              "interleaved keeps piece 0 (adapter) in VRAM");
      require(inter_dit.weights().weights_hash() == prefix_weights_hash,
              "interleaved and prefix share identical weights_hash");
      require(inter_dit.weights().tier_layout_hash() != prefix_layout_hash,
              "interleaved tier_layout_hash must differ from prefix");

      const int pc = inter_dit.weights().piece_count();
      int first_non_vram = pc;
      int last_vram = -1;
      int first_disk = pc;
      int last_pin = -1;
      for (int i = 0; i < pc; ++i) {
        const core::ResidencyTier t = inter_dit.weights().piece_tier(i);
        if (t == core::ResidencyTier::vram) {
          last_vram = i;
        } else if (first_non_vram == pc) {
          first_non_vram = i;
        }
        if (t == core::ResidencyTier::host_pinned) {
          last_pin = i;
        } else if (t == core::ResidencyTier::disk && first_disk == pc) {
          first_disk = i;
        }
      }
      require(last_vram > first_non_vram && last_pin > first_disk,
              "interleaved must genuinely alternate Tier-0/Tier-1/Tier-2 pieces");

      inter_dit.forward(in.view(0.6f), stream);
      const auto [iv, ia] = download_outputs(in, cfg, stream);
      require_bit_exact(iv, ref_v, "interleaved 3-tier video");
      require_bit_exact(ia, ref_a, "interleaved 3-tier audio");

      WeightBudgetConfig b_zero = inter_dit.weights().options().budget;
      b_zero.allow_resident_weights = false;
      require(inter_dit.rebudget(0u, b_zero, stream), "interleaved rebudget partial -> 0");
      require(inter_dit.weights().summary().vram_pieces == 0, "rebudget(0) clears all VRAM pieces");
      inter_dit.forward(in.view(0.6f), stream);
      const auto [z_v, z_a] = download_outputs(in, cfg, stream);
      require_bit_exact(z_v, ref_v, "interleaved rebudget(0) video");
      require_bit_exact(z_a, ref_a, "interleaved rebudget(0) audio");

      WeightBudgetConfig b_full = inter_dit.weights().options().budget;
      b_full.allow_resident_weights = true;
      b_full.vram_cap_bytes = 0u;
      require(inter_dit.rebudget(std::size_t(512) << 20, b_full, stream), "interleaved rebudget 0 -> full");
      require(inter_dit.weights().summary().vram_pieces == pc && inter_dit.weights().tier1_pinned_bytes() == 0,
              "rebudget(full) promotes all pieces to VRAM and frees Tier-1 slabs");
      inter_dit.forward(in.view(0.6f), stream);
      const auto [f_v, f_a] = download_outputs(in, cfg, stream);
      require_bit_exact(f_v, ref_v, "interleaved rebudget(full) video");
      require_bit_exact(f_a, ref_a, "interleaved rebudget(full) audio");

      WeightBudgetConfig b_part = b_full;
      b_part.vram_cap_bytes = 0u;
      require(inter_dit.rebudget(partial_vram, b_part, stream), "interleaved rebudget full -> partial");
      inter_dit.forward(in.view(0.6f), stream);
      const auto [p2_v, p2_a] = download_outputs(in, cfg, stream);
      require_bit_exact(p2_v, ref_v, "interleaved rebudget(partial) video");
      require_bit_exact(p2_a, ref_a, "interleaved rebudget(partial) audio");

      inter_dit.release_all();
    }

    {
      perf::state().reset();
      const std::size_t slab_cap = std::max(adapter_bytes, max_non_adapter_bytes);
      const std::size_t pin_cap = slab_cap + (std::size_t(1) << 20);
      const admission::Ledger::Budget tight_pin(
          cuda::memory_ledger(),
          {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::pin, 0}, 0, pin_cap}});

      Dit spill_dit;
      WeightLoadOptions lo{};
      lo.budget.host_pin_budget_bytes = std::size_t(512) << 20;
      lo.slab_max_bytes = slab_cap;
      lo.piece_soft_cap_bytes = split_cap;
      lo.placement_order = core::PlacementOrder::interleaved;
      spill_dit.prepare_layout(ckpt, lo, prof);
      VramPlan vp{};
      vp.fits = true;
      vp.weight_vram_target = std::min(adapter_bytes - 256u, max_non_adapter_bytes * 3u);
      spill_dit.realize_plan(vp, lo.budget, stream);
      const PieceSummary ss = spill_dit.weights().summary();
      require(ss.tier1_partial_pin && ss.vram_pieces > 0 && ss.tier1_pieces > 0 && ss.tier2_pieces > 0,
              "interleaved partial-pin spillover must retain Tier-0 + pinned slabs < k and spill >= k to Tier-2");
      spill_dit.forward(in.view(0.6f), stream);
      const auto [sp_v, sp_a] = download_outputs(in, cfg, stream);
      require_bit_exact(sp_v, ref_v, "interleaved partial-pin spill video");
      require_bit_exact(sp_a, ref_a, "interleaved partial-pin spill audio");
      spill_dit.release_all();
    }

    // Incremental VMM + Tier-1 tail demote in DitWeights::rebudget() must avoid full re-realize (realize_count == 1)
    // while keeping VRAM mapped <= target, trimming trailing Tier-1 slabs on pin-reserve growth, and staying bit-exact.
    {
      const std::size_t slab_cap = std::max(adapter_bytes, max_non_adapter_bytes);
      Dit inc_dit;
      WeightLoadOptions lo{};
      lo.budget.host_pin_budget_bytes = std::size_t(512) << 20;
      lo.slab_max_bytes = slab_cap;
      lo.piece_soft_cap_bytes = split_cap;
      lo.placement_order = core::PlacementOrder::interleaved;
      inc_dit.prepare_layout(ckpt, lo, prof);

      const std::size_t init_vram = std::min(total_split_bytes / 2u, total_split_bytes - max_non_adapter_bytes);
      VramPlan vp{};
      vp.fits = true;
      vp.weight_vram_target = init_vram;
      inc_dit.realize_plan(vp, lo.budget, stream);
      const std::uint64_t r0 = inc_dit.weights().realize_count();
      const PieceSummary s0 = inc_dit.weights().summary();
      require(r0 == 1u && s0.vram_pieces >= 2 && s0.tier1_slabs >= 2,
              "incremental demote fixture needs >=2 VRAM pieces and >=2 Tier-1 slabs");

      // Step A: shrink VRAM target -> incremental VMM tail demote without re-realize.
      const std::size_t shrink_vram = s0.vram_bytes / 2u;
      WeightBudgetConfig b_shrink = inc_dit.weights().options().budget;
      require(inc_dit.rebudget(shrink_vram, b_shrink, stream), "incremental VRAM demote must mutate tier layout");
      const PieceSummary s1 = inc_dit.weights().summary();
      require(inc_dit.weights().realize_count() == r0, "incremental VRAM demote must not increment realize_count");
      require(inc_dit.weights().vram_mapped_bytes() <= shrink_vram && s1.vram_bytes <= shrink_vram,
              "incremental VRAM demote must shrink mapped VRAM <= target");
      require(s1.vram_pieces < s0.vram_pieces && s1.tier2_pieces > s0.tier2_pieces,
              "incremental VRAM demote must move tail VRAM pieces to Tier-2");
      inc_dit.forward(in.view(0.6f), stream);
      const auto [d1_v, d1_a] = download_outputs(in, cfg, stream);
      require_bit_exact(d1_v, ref_v, "incremental VRAM demote video");
      require_bit_exact(d1_a, ref_a, "incremental VRAM demote audio");

      // No-op rebudget with identical target & budget must return false without mutating realize_count or layout hash.
      const std::uint64_t h1 = inc_dit.weights().tier_layout_hash();
      require(!inc_dit.rebudget(shrink_vram, b_shrink, stream), "no-op rebudget must return false");
      require(inc_dit.weights().realize_count() == r0 && inc_dit.weights().tier_layout_hash() == h1,
              "no-op rebudget must keep realize_count and tier_layout_hash unchanged");

      // Step B: grow host_pin_reserve_bytes -> incremental Tier-1 tail slab trim without re-realize.
      const std::size_t pin_before_trim = inc_dit.weights().tier1_pinned_bytes();
      const os::HostBudget host_budget = cuda::probe_host_budget(0);
      const std::size_t base_head = os::host_pin_headroom_bytes();
      const std::size_t owned_cur =
          pin_before_trim + (inc_dit.weights().uploader() ? inc_dit.weights().uploader()->pinned_bytes() : 0u);
      const std::size_t raw_pin_cap = std::min(host_budget.pin_free_bytes + owned_cur,
                                               vram::sat_sub(host_budget.avail_bytes + owned_cur, base_head));
      WeightBudgetConfig b_trim = inc_dit.weights().options().budget;
      b_trim.host_pin_reserve_bytes = vram::sat_sub(raw_pin_cap, pin_before_trim / 2u);
      require(inc_dit.rebudget(shrink_vram, b_trim, stream), "incremental Tier-1 trim must mutate tier layout");
      const PieceSummary s2 = inc_dit.weights().summary();
      require(inc_dit.weights().realize_count() == r0, "incremental Tier-1 trim must not increment realize_count");
      require(inc_dit.weights().tier1_pinned_bytes() < pin_before_trim && s2.tier1_slabs < s1.tier1_slabs &&
                  s2.tier2_pieces > s1.tier2_pieces,
              "incremental Tier-1 trim must pop trailing Tier-1 slabs to Tier-2");
      require(s2.vram_pieces == s1.vram_pieces, "incremental Tier-1 trim must keep VRAM pieces untouched");
      inc_dit.forward(in.view(0.6f), stream);
      const auto [d2_v, d2_a] = download_outputs(in, cfg, stream);
      require_bit_exact(d2_v, ref_v, "incremental Tier-1 trim video");
      require_bit_exact(d2_a, ref_a, "incremental Tier-1 trim audio");

      // Step C: bidirectional convergence — lowering host_pin_reserve_bytes recovers Tier-1 slabs from Tier-2.
      WeightBudgetConfig b_recover = b_trim;
      b_recover.host_pin_reserve_bytes = 0u;
      require(inc_dit.rebudget(shrink_vram, b_recover, stream),
              "lowering pin reserve must recover spilled Tier-1 slabs");
      const PieceSummary s3 = inc_dit.weights().summary();
      require(inc_dit.weights().realize_count() == r0 + 1u && s3.tier1_slabs > s2.tier1_slabs &&
                  s3.tier2_pieces < s2.tier2_pieces,
              "bidirectional convergence must re-realize and restore Tier-1 slabs");
      inc_dit.forward(in.view(0.6f), stream);
      const auto [d3_v, d3_a] = download_outputs(in, cfg, stream);
      require_bit_exact(d3_v, ref_v, "bidirectional Tier-1 recovery video");
      require_bit_exact(d3_a, ref_a, "bidirectional Tier-1 recovery audio");

      // VMM granule boundary shrink: plan_.vram_bytes <= target < vram_mapped_bytes must still shrink mapped <= target.
      if (s3.vram_bytes > 0u && s3.vram_bytes < inc_dit.weights().vram_mapped_bytes()) {
        const std::uint64_t r3 = inc_dit.weights().realize_count();
        const std::size_t gran_target = s3.vram_bytes;
        require(inc_dit.rebudget(gran_target, b_recover, stream),
                "VMM granule boundary target must demote tail piece so mapped_bytes <= target");
        require(inc_dit.weights().realize_count() == r3, "VMM granule shrink must stay incremental");
        require(inc_dit.weights().vram_mapped_bytes() <= gran_target,
                "VMM granule shrink must satisfy vram_mapped_bytes <= target");
      }

      inc_dit.release_all();
    }

    // PinnedUploader bypass_page_cache=true parity (read_host, read_host_batch, upload_batch including unaligned offset).
    {
      const os::MappedFile mf(ckpt);
      require(mf.size() > 8192u, "checkpoint must be > 8 KiB for unaligned O_DIRECT test");
      PinnedUploader direct_up("magi2_odirect_test");
      const std::size_t unaligned_off = 192u;
      const std::size_t span_a = 4096u + 320u;
      const std::size_t span_b = 1280u;
      const std::size_t off_b = 4096u + 64u;

      std::vector<std::byte> got_single(span_a, std::byte{0xAA});
      direct_up.read_host(got_single.data(), ByteSource{nullptr, span_a, &mf, unaligned_off}, true);
      require(std::memcmp(got_single.data(), mf.data() + unaligned_off, span_a) == 0,
              "read_host(bypass_page_cache=true) must match file bytes at unaligned offset");

      std::vector<std::byte> got_a(span_a, std::byte{0x55});
      std::vector<std::byte> got_b(span_b, std::byte{0x55});
      const std::array<HostCopy, 2> hbatch{{
          HostCopy{got_a.data(), ByteSource{nullptr, span_a, &mf, unaligned_off}},
          HostCopy{got_b.data(), ByteSource{nullptr, span_b, &mf, off_b}},
      }};
      direct_up.read_host_batch(hbatch, true);
      require(std::memcmp(got_a.data(), mf.data() + unaligned_off, span_a) == 0 &&
                  std::memcmp(got_b.data(), mf.data() + off_b, span_b) == 0,
              "read_host_batch(bypass_page_cache=true) must match file bytes across coalesced unaligned spans");

      Arena dev_buf;
      dev_buf.ensure(checked::round_up(span_a, 256u) + checked::round_up(span_b, 256u));
      const std::size_t dev_off_b = checked::round_up(span_a, 256u);
      const std::array<DevCopy, 2> dbatch{{
          DevCopy{dev_buf.at(0), ByteSource{nullptr, span_a, &mf, unaligned_off}},
          DevCopy{dev_buf.at(dev_off_b), ByteSource{nullptr, span_b, &mf, off_b}},
      }};
      direct_up.upload_batch(dbatch, stream, true);
      direct_up.drain();
      std::vector<std::byte> dl_a(span_a);
      std::vector<std::byte> dl_b(span_b);
      direct_up.download(dl_a.data(), dev_buf.at(0), span_a, stream);
      direct_up.download(dl_b.data(), dev_buf.at(dev_off_b), span_b, stream);
      require(std::memcmp(dl_a.data(), mf.data() + unaligned_off, span_a) == 0 &&
                  std::memcmp(dl_b.data(), mf.data() + off_b, span_b) == 0,
              "upload_batch(bypass_page_cache=true) must match file bytes bit-exact");
      direct_up.release_gpu();
      direct_up.release_staging();
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  vram_scope.check_clean("magi2_interleaved_and_dense_scope");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy after teardown");
  require(Pinned::total_pinned_bytes() == pin_before, "zero leaked pinned bytes after teardown");
  const std::size_t vram_after = cuda::device_vram_info(0).free_bytes;
  const std::size_t delta = (vram_before >= vram_after) ? (vram_before - vram_after) : (vram_after - vram_before);
  require(delta == 0, "delta_free_vram == 0 after teardown");

  std::printf("PASS magi2_interleaved_and_dense_scope (fused_scratch=%zu split_scratch=%zu)\n", scratch_fused,
              scratch_split);
}

}  // namespace

int main() {
  return check::run("magi2_interleaved_and_dense_scope", [] { run_tests(); });
}

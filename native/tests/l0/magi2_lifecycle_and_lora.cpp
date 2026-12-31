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
#include "lora/types.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/pipeline.h"
#include "models/magi2/schedule.h"
#include "models/magi2/turbo_vaed.h"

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
namespace fs = std::filesystem;
using check::require;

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

struct LoraDeltaSpec {
  std::string name;
  int slices = 1;
  int rows = 0;
  int cols = 0;
  int rank = 8;
  float alpha = 8.0f;
  float strength = 1.0f;
  std::vector<float> down;
  std::vector<float> up;
};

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

fs::path build_mini_dit_checkpoint(const fs::path& dir, const Config& c,
                                   const std::vector<LoraDeltaSpec>* fused_loras = nullptr) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = 100;

  auto find_lora = [&](const std::string& stem) -> const LoraDeltaSpec* {
    if (!fused_loras) return nullptr;
    for (const LoraDeltaSpec& d : *fused_loras) {
      if (d.name == stem) return &d;
    }
    return nullptr;
  };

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
    std::vector<float> wf(n);
    for (std::size_t i = 0; i < n; ++i) wf[i] = bf16::to_f32(bf16::from_f32(det_val(s, i, scale)));
    if (const LoraDeltaSpec* ld = find_lora(stem)) {
      const float sc = ld->strength * (ld->alpha / static_cast<float>(ld->rank));
      const int slice_rows = ld->rows;
      for (int sl = 0; sl < ld->slices; ++sl) {
        const float* a = ld->down.data() + std::size_t(sl) * ld->rank * ld->cols;
        const float* b = ld->up.data() + std::size_t(sl) * slice_rows * ld->rank;
        for (int r = 0; r < slice_rows; ++r) {
          float* dst_row = wf.data() + std::size_t(sl * slice_rows + r) * std::size_t(cols);
          for (int k = 0; k < cols; ++k) {
            double acc = 0.0;
            for (int rk = 0; rk < ld->rank; ++rk) {
              acc += static_cast<double>(b[std::size_t(r) * ld->rank + rk]) *
                     static_cast<double>(a[std::size_t(rk) * cols + k]);
            }
            dst_row[k] += static_cast<float>(acc * sc);
          }
        }
      }
    }
    std::vector<std::byte> buf(n * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) u[i] = bf16::from_f32(wf[i]);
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
  lo.vram_budget_bytes = std::size_t(1024) << 20;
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
    require(pipe->vram_mapped_bytes() > 0, "configure after free_vram must rebudget/restore cleanly");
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
  lo_res.vram_budget_bytes = std::size_t(1024) << 20;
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
    lo_str.vram_budget_bytes = std::size_t(0);
    lo_str.host_pin_budget_bytes = std::size_t(512) << 20;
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

    // Tight admission::Ledger::Budget VRAM ceiling step-down + explicit vram_budget_bytes clamp.
    {
      Dit capped_dit;
      WeightLoadOptions lo_cap{};
      lo_cap.vram_budget_bytes = std::size_t(0);
      lo_cap.host_pin_budget_bytes = std::size_t(512) << 20;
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

      // Explicit positive vram_budget_bytes must clamp ring slots to min_slots when budget is tight.
      require(capped_dit.rebudget(slot_b, stream), "rebudget to explicit tight positive budget");
      const std::size_t slot_b2 = capped_dit.weights().stream_pieces().slot_bytes;
      require(slot_b2 > 0u && capped_dit.ring_bytes() == 2u * slot_b2,
              "explicit positive vram_budget_bytes must clamp ring_bytes to min_slots=2");
      capped_dit.release_all();
    }

    stream_dit.free_vram(stream);
    (void)stream_dit.rebudget(std::size_t(1024) << 20, stream);
    stream_dit.forward(in.view(0.6f), stream);
    const auto [p_v, p_a] = download_outputs(in, cfg, stream);
    require(rel_l2(p_v, ref_v) <= 1e-4 && rel_l2(p_a, ref_a) <= 1e-4,
            "parked -> rebudget -> forward must match Tier-0 resident");
    stream_dit.release_all();

    auto strict_pipe = models::magi2::family().create();
    engine::Options strict_o{};
    strict_o.checkpoint = base_ckpt;
    strict_o.device = 0;
    strict_o.has_explicit_vram_budget = true;
    strict_o.vram_budget_bytes = std::size_t(1) << 20;
    strict_o.has_explicit_ram_budget = true;
    strict_o.ram_budget_bytes = std::size_t(512) << 20;
    strict_o.is_strict_fastpath = true;
    const admission::Ledger::Budget tiny_pin(
        cuda::memory_ledger(),
        {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::pin, 0}, 0, std::size_t(1) << 20}});
    require(!check::error_of([&] { strict_pipe->configure(strict_o, prof, stream, nullptr, nullptr); }).empty(),
            "--strict-fastpath must reject Tier-1 partial-pin spillover fail-closed");
    strict_o.vram_budget_bytes = 0;
    strict_pipe->configure(strict_o, prof, stream, nullptr, nullptr);
    require(strict_pipe->vram_mapped_bytes() > 0u,
            "--vram-budget auto (0 bytes) must map resident weights in VRAM, not 0 bytes");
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
  lo.vram_budget_bytes = std::size_t(1024) << 20;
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

  const std::size_t sb_30k = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, false);
  const std::size_t sb_30k_spark = dit.scratch_bytes(30680, 30680, {30000, 215, 465}, true);
  require(sb_30k > 0u && sb_30k <= (std::size_t(512) << 20),
          "mini Dit scratch_bytes(30680) must stay tightly bounded (got " + std::to_string(sb_30k) + ")");
  require(sb_30k_spark > 0u && sb_30k_spark <= (std::size_t(512) << 20),
          "mini Dit Spark scratch_bytes(30680) must stay tightly bounded");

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
  require(dit.moe_token_chunk() > k_min_moe_token_chunk,
          "prepare_workspace(16384) on roomy GPU must expand moe_token_chunk above k_min_moe_token_chunk");
  dit.forward(spark_in, stream);
  require(dit.graph_captures() == caps_before_chunk_change + 1,
          "changing moe_token_chunk_ via prepare_workspace must invalidate and recapture CUDA Graph");
  require(dit.moe_token_chunk() == k_min_moe_token_chunk,
          "small forward must restore moe_token_chunk_ to k_min_moe_token_chunk");

  // Regression check: oversized scratch_arena_ must NOT mask ring_arena_ growth in workspace_growth_bytes().
  dit.prepare_workspace(8192, 8192, {8000, 96, 96}, false);
  const std::size_t oversized_scratch = dit.scratch_bytes(8192, 8192, {8000, 96, 96}, false);
  require(dit.rebudget(std::size_t{0}, stream), "rebudget(0) must switch mini Dit to streamed ring");
  const std::size_t small_streamed_scratch = dit.scratch_bytes(224, 224, {192, 16, 16}, false);
  require(oversized_scratch >= small_streamed_scratch, "test setup requires scratch_arena_ >= small streamed scratch");
  const std::size_t expected_ring = dit.ring_bytes();
  require(expected_ring > 0u, "streamed mini Dit must require non-zero ring_bytes()");
  const std::size_t growth_small = dit.workspace_growth_bytes(224, 224, {192, 16, 16}, false);
  require(growth_small == expected_ring,
          "workspace_growth_bytes must report full ring_bytes() even when scratch_arena_ is oversized");

  // Streamed workspace_growth_bytes accuracy + prepare_workspace idempotency (ring_arena_ must not be double-subtracted).
  const std::size_t vram_before_30k = dit.vram_bytes();
  const std::size_t growth_30k = dit.workspace_growth_bytes(30680, 30680, {30000, 215, 465}, false);
  dit.prepare_workspace(30680, 30680, {30000, 215, 465}, false);
  const int streamed_chunk_1 = dit.moe_token_chunk();
  const std::size_t vram_after_30k = dit.vram_bytes();
  require(streamed_chunk_1 > k_min_moe_token_chunk,
          "streamed prepare_workspace(30680) must expand moe_token_chunk above k_min_moe_token_chunk when VRAM permits");
  require(growth_30k >= vram::sat_sub(vram_after_30k, vram_before_30k),
          "workspace_growth_bytes must account for expanded moe_token_chunk scratch");
  dit.prepare_workspace(30680, 30680, {30000, 215, 465}, false);
  require(dit.moe_token_chunk() == streamed_chunk_1,
          "second streamed prepare_workspace must be idempotent (no double-subtraction of ring_arena_)");
  require(dit.workspace_growth_bytes(30680, 30680, {30000, 215, 465}, false) == 0u,
          "workspace_growth_bytes must be 0 after prepare_workspace for same shape");

  dit.free_vram(stream);
  require(dit.vram_bytes() == 0u, "Spark Dit free_vram must release spark_perm_arena_ and all VRAM");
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
  lo.vram_budget_bytes = std::size_t(1024) << 20;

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
  require(ev <= 6e-3 && ea <= 6e-3 && ev < base_dv * 0.2 && ea < base_da * 0.2,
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

fs::path build_mini_qwen35_with_vision(const fs::path& dir, int hidden) {
  fs::create_directories(dir);
  auto utf8_cp = [](std::int32_t cp) {
    std::string out;
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  std::array<std::string, 256> b2s;
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    b2s[static_cast<std::size_t>(b)] = utf8_cp(vis ? b : next_cp++);
  }
  nlohmann::json vocab = nlohmann::json::object();
  for (int b = 0; b < 256; ++b) vocab[b2s[static_cast<std::size_t>(b)]] = b;
  nlohmann::json tok_doc = {
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 256}, {"content", "<|im_start|>"}, {"special", true}},
           {{"id", 257}, {"content", "<|im_end|>"}, {"special", true}},
           {{"id", 258}, {"content", "<|vision_start|>"}, {"special", true}},
           {{"id", 259}, {"content", "<|vision_end|>"}, {"special", true}},
           {{"id", 260}, {"content", "<|image_pad|>"}, {"special", true}},
           {{"id", 261}, {"content", "<|video_pad|>"}, {"special", true}},
       })},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                 " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model", {{"type", "BPE"}, {"byte_fallback", false}, {"ignore_merges", false}, {"vocab", std::move(vocab)}, {"merges", nlohmann::json::array()}}},
  };
  {
    std::FILE* fp = os::open_file_write(dir / "tokenizer.json");
    require(fp != nullptr, "write mini qwen35 tokenizer.json");
    const std::string s = tok_doc.dump();
    require(std::fwrite(s.data(), 1, s.size(), fp) == s.size(), "fwrite tokenizer.json");
    require(std::fclose(fp) == 0, "fclose tokenizer.json");
  }

  constexpr int vocab_sz = 264;
  constexpr int inter = 256;
  constexpr int q_heads = 2;
  constexpr int kv_heads = 2;
  constexpr int head_dim = 64;
  constexpr int v_hidden = 144;
  constexpr int v_heads = 2;
  constexpr int v_ffn = 288;
  constexpr int v_patch = 16;
  constexpr int v_tpatch = 2;
  constexpr int v_merge = 2;
  constexpr int v_pos_grid = 4;
  constexpr int v_merged_cols = v_hidden * v_merge * v_merge;

  nlohmann::json cfg_doc = {
      {"text_config",
       {{"model_type", "qwen3_5_text"},
        {"num_hidden_layers", 1},
        {"hidden_size", hidden},
        {"intermediate_size", inter},
        {"vocab_size", vocab_sz},
        {"num_attention_heads", q_heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"full_attention_interval", 1},
        {"layer_types", nlohmann::json::array({"full_attention"})},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters",
         {{"rope_theta", 10000000.0},
          {"partial_rotary_factor", 1.0},
          {"mrope_interleaved", true},
          {"mrope_section", nlohmann::json::array({11, 11, 10})}}}}},
      {"vision_config",
       {{"depth", 1},
        {"hidden_size", v_hidden},
        {"num_heads", v_heads},
        {"intermediate_size", v_ffn},
        {"out_hidden_size", hidden},
        {"patch_size", v_patch},
        {"temporal_patch_size", v_tpatch},
        {"spatial_merge_size", v_merge},
        {"num_position_embeddings", v_pos_grid * v_pos_grid}}},
  };
  {
    std::FILE* fp = os::open_file_write(dir / "config.json");
    require(fp != nullptr, "write mini qwen35 config.json");
    const std::string s = cfg_doc.dump(2);
    require(std::fwrite(s.data(), 1, s.size(), fp) == s.size(), "fwrite config.json");
    require(std::fclose(fp) == 0, "fclose config.json");
  }

  struct T {
    std::string name;
    Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<T> store;
  std::uint64_t rng_s = 0x517EB501ULL;
  auto next_f = [&](float sc) {
    rng_s = rng_s * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>((rng_s >> 11) & 0x1FFFFFULL) / static_cast<double>(0x1FFFFFULL) - 0.5;
    return static_cast<float>(u * 2.0 * sc);
  };
  auto push_bf16 = [&](const std::string& name, std::vector<std::int64_t> shape, float sc) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2u);
    auto* p = reinterpret_cast<std::uint16_t*>(b.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = bf16::from_f32(next_f(sc));
    store.push_back(T{name, Dtype::bf16, std::move(shape), std::move(b)});
  };

  const std::string lp = "model.language_model.";
  push_bf16(lp + "embed_tokens.weight", {vocab_sz, hidden}, 0.05f);
  const std::string l0 = lp + "layers.0.";
  push_bf16(l0 + "input_layernorm.weight", {hidden}, 0.1f);
  push_bf16(l0 + "post_attention_layernorm.weight", {hidden}, 0.1f);
  push_bf16(l0 + "self_attn.q_proj.weight", {2 * q_heads * head_dim, hidden}, 0.03f);
  push_bf16(l0 + "self_attn.k_proj.weight", {kv_heads * head_dim, hidden}, 0.03f);
  push_bf16(l0 + "self_attn.v_proj.weight", {kv_heads * head_dim, hidden}, 0.03f);
  push_bf16(l0 + "self_attn.o_proj.weight", {hidden, q_heads * head_dim}, 0.03f);
  push_bf16(l0 + "self_attn.q_norm.weight", {head_dim}, 0.1f);
  push_bf16(l0 + "self_attn.k_norm.weight", {head_dim}, 0.1f);
  push_bf16(l0 + "mlp.gate_proj.weight", {inter, hidden}, 0.03f);
  push_bf16(l0 + "mlp.up_proj.weight", {inter, hidden}, 0.03f);
  push_bf16(l0 + "mlp.down_proj.weight", {hidden, inter}, 0.03f);
  push_bf16(lp + "norm.weight", {hidden}, 0.1f);

  const std::string vp = "model.visual.";
  push_bf16(vp + "patch_embed.proj.weight", {v_hidden, 3, v_tpatch, v_patch, v_patch}, 0.02f);
  push_bf16(vp + "patch_embed.proj.bias", {v_hidden}, 0.01f);
  push_bf16(vp + "pos_embed.weight", {v_pos_grid * v_pos_grid, v_hidden}, 0.03f);
  const std::string vb = vp + "blocks.0.";
  push_bf16(vb + "norm1.weight", {v_hidden}, 0.1f);
  push_bf16(vb + "norm1.bias", {v_hidden}, 0.01f);
  push_bf16(vb + "norm2.weight", {v_hidden}, 0.1f);
  push_bf16(vb + "norm2.bias", {v_hidden}, 0.01f);
  push_bf16(vb + "attn.qkv.weight", {3 * v_hidden, v_hidden}, 0.02f);
  push_bf16(vb + "attn.qkv.bias", {3 * v_hidden}, 0.01f);
  push_bf16(vb + "attn.proj.weight", {v_hidden, v_hidden}, 0.02f);
  push_bf16(vb + "attn.proj.bias", {v_hidden}, 0.01f);
  push_bf16(vb + "mlp.linear_fc1.weight", {v_ffn, v_hidden}, 0.02f);
  push_bf16(vb + "mlp.linear_fc1.bias", {v_ffn}, 0.01f);
  push_bf16(vb + "mlp.linear_fc2.weight", {v_hidden, v_ffn}, 0.02f);
  push_bf16(vb + "mlp.linear_fc2.bias", {v_hidden}, 0.01f);
  push_bf16(vp + "merger.norm.weight", {v_hidden}, 0.1f);
  push_bf16(vp + "merger.norm.bias", {v_hidden}, 0.01f);
  push_bf16(vp + "merger.linear_fc1.weight", {v_merged_cols, v_merged_cols}, 0.02f);
  push_bf16(vp + "merger.linear_fc1.bias", {v_merged_cols}, 0.01f);
  push_bf16(vp + "merger.linear_fc2.weight", {hidden, v_merged_cols}, 0.02f);
  push_bf16(vp + "merger.linear_fc2.bias", {hidden}, 0.01f);

  const fs::path ckpt = dir / "model.safetensors";
  std::vector<std::pair<std::string, TensorView>> tv;
  for (const T& t : store) tv.push_back({t.name, TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size()}});
  write_safetensors(ckpt, tv);
  return ckpt;
}

fs::path build_mini_wan_vae_encoder(const fs::path& path, int z_dim) {
  constexpr int enc_dim = 8;
  constexpr std::array<int, 4> mult = {1, 2, 2, 2};
  constexpr std::array<bool, 3> tdown = {false, true, true};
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
  auto push_conv = [&](const std::string& pfx, int co, int ci, int kt, int kh, int kw, bool is_3d) {
    if (is_3d) push_f(pfx + ".weight", {co, ci, kt, kh, kw}, 0.01f);
    else push_f(pfx + ".weight", {co, ci, kh, kw}, 0.01f);
    push_f(pfx + ".bias", {co}, 0.0f);
  };
  auto push_res = [&](const std::string& pfx, int ci, int co) {
    push_f(pfx + ".residual.0.gamma", {ci, 1, 1, 1}, 1.0f);
    push_conv(pfx + ".residual.2", co, ci, 3, 3, 3, true);
    push_f(pfx + ".residual.3.gamma", {co, 1, 1, 1}, 1.0f);
    push_conv(pfx + ".residual.6", co, co, 3, 3, 3, true);
    if (ci != co) push_conv(pfx + ".shortcut", co, ci, 1, 1, 1, true);
  };
  push_conv("encoder.conv1", enc_dim, 12, 3, 3, 3, true);
  int in_c = enc_dim;
  for (int s = 0; s < 4; ++s) {
    const int out_c = enc_dim * mult[static_cast<std::size_t>(s)];
    const std::string sp = "encoder.downsamples." + std::to_string(s) + ".downsamples.";
    push_res(sp + "0", in_c, out_c);
    if (s < 3) {
      push_conv(sp + "1.resample.1", out_c, out_c, 1, 3, 3, false);
      if (tdown[static_cast<std::size_t>(s)]) push_conv(sp + "1.time_conv", out_c, out_c, 3, 1, 1, true);
    }
    in_c = out_c;
  }
  const int mid_c = enc_dim * mult[3];
  push_res("encoder.middle.0", mid_c, mid_c);
  push_f("encoder.middle.1.norm.gamma", {mid_c, 1, 1}, 1.0f);
  push_conv("encoder.middle.1.to_qkv", mid_c * 3, mid_c, 1, 1, 1, false);
  push_conv("encoder.middle.1.proj", mid_c, mid_c, 1, 1, 1, false);
  push_res("encoder.middle.2", mid_c, mid_c);
  push_f("encoder.head.0.gamma", {mid_c, 1, 1, 1}, 1.0f);
  push_conv("encoder.head.2", z_dim * 2, mid_c, 3, 3, 3, true);
  push_conv("conv1", z_dim * 2, z_dim * 2, 1, 1, 1, true);

  std::vector<std::pair<std::string, TensorView>> tv;
  for (const T& t : store) {
    tv.push_back({t.name, TensorView{Dtype::f32, t.shape, reinterpret_cast<const std::byte*>(t.vals.data()),
                                     t.vals.size() * sizeof(float)}});
  }
  write_safetensors(path, tv);
  return path;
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
  opts.vram_budget_bytes = std::size_t(1024) << 20;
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
    opts.vram_budget_bytes = std::size_t(1) << 20;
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

void run_measure_scratch(const fs::path& ckpt) {
  CUDA_CHECK(cudaSetDevice(0));
  gpu::Stream stream(true);
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  Dit dit;
  WeightLoadOptions lo{};
  lo.vram_budget_bytes = std::size_t(2048) << 20;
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
  lo.vram_budget_bytes = std::size_t(2048) << 20;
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
  });
}

#include "models/magi2/dit.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/ring.h"
#include "gpu/seppia.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace kmoe = tela::kernels::moe;
namespace smoe = seppia::kernels::moe;
namespace sw = seppia::weights;

constexpr std::size_t k_align = 256u;
constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;
constexpr int k_token_chunk = 4096;
constexpr int k_moe_token_chunk = 8192;
constexpr int k_mesh_moe_token_chunk = 32768;
constexpr float k_rms_eps = 1e-6f;

attn::Device to_attn_device(const gpu::Facts& f) noexcept { return gpu::device(f); }

int spark_sparse_rows(int valid, std::array<int, 3> sizes, int main_video_rows = 0) noexcept {
  const int v = (main_video_rows > 0) ? std::min(main_video_rows, sizes[0]) : sizes[0];
  return (v >= 2 * attn::tile && v <= valid) ? v : valid;
}

std::optional<attn::Path> resolve_spark_path(const attn::Device& dev, attn::Path preferred, int valid, int q_heads,
                                             int kv_heads, bool has_sinks) noexcept {
  if (valid < 2 * attn::tile || valid > attn::k_spark_max_rows || q_heads <= 0 || kv_heads <= 0 ||
      (q_heads % kv_heads) != 0) {
    return std::nullopt;
  }
  static constexpr float k_probe_sink = 0.0f;
  attn::Args probe{};
  probe.rows = valid;
  probe.kv_rows = valid;
  probe.heads = q_heads;
  probe.kv_heads = kv_heads;
  probe.sinks = has_sinks ? &k_probe_sink : nullptr;
  const std::array<attn::Path, 3> candidates = {preferred, attn::Path::mma_fp8, attn::Path::mma_int8};
  for (attn::Path cand : candidates) {
    probe.path = cand;
    if (attn::pick_spark_kernel(dev, probe) != attn::SparkKernel::none) return cand;
  }
  return std::nullopt;
}

linear::ext::Weight slice_ext_weight(const linear::ext::Weight& w, int row_off, int rows,
                                     bool allow_null_data) {
  linear::ext::Weight out = w;
  if (w.is_asym_w4a8) {
    TELA_CHECK(row_off >= 0 && rows > 0 && row_off + rows <= w.asym.rows, "magi2 dit: asym_w4a8 row slice out of range");
    out.asym.rows = rows;
    if (w.asym.codes != nullptr) {
      out.asym.codes = w.asym.codes + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.asym.cols / 2);
      out.asym.s_rel =
          w.asym.s_rel + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.asym.cols / w.asym.group_size);
      out.asym.s_channel = w.asym.s_channel + static_cast<std::size_t>(row_off);
    }
    return out;
  }
  const auto sliced = sw::slice_rows(w.dense, row_off, rows, allow_null_data);
  TELA_CHECK(sliced.has_value(), "magi2 dit: failed to slice grouped dense weight rows");
  out.dense = *sliced;
  return out;
}

void run_f32_gemm(const float* w, const float* x, float* y, int m, int n, int k, void* ws, std::size_t ws_bytes,
                  cudaStream_t stream) {
  if (m <= 0) return;
  linear::DenseGemm g{};
  g.w = w;
  g.x = x;
  g.y = y;
  g.m = m;
  g.n = n;
  g.k = k;
  g.ab_type = CUDA_R_32F;
  g.cd_type = CUDA_R_32F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  g.trans_x = false;
  g.ldw = k;
  g.ldx = k;
  g.ldy = n;
  g.alpha = 1.0f;
  g.beta = 0.0f;
  g.workspace = ws;
  g.workspace_bytes = ws_bytes;
  linear::dense_gemm(g, stream);
}

template <class Fn>
void for_each_modality(std::array<int, 3> sizes, Fn&& fn) {
  int ro = 0;
  for (int m = 0; m < 3; ++m) {
    const int nm = sizes[static_cast<std::size_t>(m)];
    if (nm > 0) fn(m, ro, nm);
    ro += nm;
  }
}

void run_mhc_pre_chunked(nn::Ctx& c, const __nv_bfloat16* s_cur, const float* proj_w, const float* bias, int m_attn,
                         std::array<int, 3> sizes, int s, int hidden, int mhc_dim, __nv_bfloat16* h_post,
                         __nv_bfloat16* h_res, __nv_bfloat16* inp, const nn::Workspace& blas_ws, cudaStream_t stream) {
  const auto scope = c.scope();
  const int chunk = std::min(s, k_token_chunk);
  auto s_norm_f32 = c.alloc<float>(chunk, mhc_dim);
  auto h_logits = c.alloc<float>(chunk, 24);
  if (c.is_measuring()) return;

  auto run_strip = [&](const float* pw, int ro, int nm) {
    for (int r0 = 0; r0 < nm; r0 += chunk) {
      const int cnt = std::min(chunk, nm - r0);
      const int r = ro + r0;
      const __nv_bfloat16* sc = s_cur + std::size_t(r) * mhc_dim;
      tela::magi2::ops::rms_norm_f32_out(sc, nullptr, cnt, mhc_dim, k_rms_eps, s_norm_f32.data, stream);
      run_f32_gemm(pw, s_norm_f32.data, h_logits.data, cnt, 24, mhc_dim, blas_ws.data, blas_ws.bytes, stream);
      tela::magi2::ops::add_bias_f32_inplace(h_logits.data, bias, cnt, 24, stream);
      tela::magi2::ops::mhc_pre(sc, h_logits.data, h_post + std::size_t(r) * 4u, h_res + std::size_t(r) * 16u,
                                inp + std::size_t(r) * hidden, cnt, hidden, stream);
    }
  };
  if (m_attn == 1) {
    run_strip(proj_w, 0, s);
  } else {
    for_each_modality(sizes, [&](int m, int ro, int nm) {
      run_strip(proj_w + std::size_t(m) * 24u * mhc_dim, ro, nm);
    });
  }
}

int compute_ring_slots(const DitWeights& weights) noexcept {
  const Pieces& sp = weights.stream_pieces();
  int slots = 2;
  for (int l = 0; l < weights.config().num_layers; ++l) {
    if (weights.config().is_moe_layer(l)) {
      slots = std::max(slots, 1 + weights.layer_pieces(l).moe_pieces_per_head);
    }
  }
  slots += 1;
  return std::min(slots, static_cast<int>(sp.copies.size()));
}

void run_single_lora(nn::Ctx& c, const std::vector<lora::Factors>& lf, const __nv_bfloat16* x, int rows, int cols,
                     int out_cols, __nv_bfloat16* y, const float* sigma_dev, cudaStream_t stream) {
  if (lf.empty() || rows <= 0) return;
  const auto scope = c.scope();
  const std::size_t lws_b = lora::branch_scratch_bytes(lf, rows, cols, linear::Input::plain, false, out_cols);
  const nn::Workspace lws = c.alloc_ws(lws_b);
  if (!c.is_measuring()) {
    lora::branch(lf, linear::Input::plain, x, rows, cols, y, lws.data, stream, out_cols, sigma_dev);
  }
}

void run_linear_chunked(nn::Ctx& c, const seppia::gpu::Facts& facts, const linear::ext::Weight& w,
                        const std::vector<lora::Factors>* lf, const __nv_bfloat16* x, int rows, int out_cols,
                        __nv_bfloat16* y, const float* sigma_dev, cudaStream_t stream) {
  const int cols = w.is_asym_w4a8 ? w.asym.cols : w.dense.cols;
  for (int r0 = 0; r0 < rows; r0 += k_token_chunk) {
    const int cnt = std::min(k_token_chunk, rows - r0);
    const __nv_bfloat16* xc = x ? (x + static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols)) : nullptr;
    __nv_bfloat16* yc = y ? (y + static_cast<std::size_t>(r0) * static_cast<std::size_t>(out_cols)) : nullptr;
    {
      const auto scope = c.scope();
      const std::size_t ws_b = linear::ext::workspace_bytes(facts, w, cnt);
      const nn::Workspace ws = c.alloc_ws(ws_b);
      if (!c.is_measuring()) {
        linear::ext::multiply(facts, xc, cnt, w, yc, ws.data, ws.bytes, stream);
      }
    }
    if (lf && !lf->empty()) {
      run_single_lora(c, *lf, xc, cnt, cols, out_cols, yc, sigma_dev, stream);
    }
  }
}

void run_grouped_linear(nn::Ctx& c, const seppia::gpu::Facts& facts, const linear::ext::Weight& w,
                        const std::array<std::vector<lora::Factors>, 3>* loras, int num_mod,
                        const __nv_bfloat16* x, std::array<int, 3> sizes, int total_rows, int out_cols,
                        __nv_bfloat16* y, const float* sigma_dev, cudaStream_t stream) {
  const int cols = w.is_asym_w4a8 ? w.asym.cols : w.dense.cols;
  if (num_mod == 1) {
    const std::vector<lora::Factors>* lf = loras ? &(*loras)[0] : nullptr;
    run_linear_chunked(c, facts, w, lf, x, total_rows, out_cols, y, sigma_dev, stream);
    return;
  }

  int row_off = 0;
  for (int m = 0; m < 3; ++m) {
    const int nm = sizes[static_cast<std::size_t>(m)];
    if (nm > 0) {
      const linear::ext::Weight wm = slice_ext_weight(w, m * out_cols, out_cols, c.is_measuring());
      const std::vector<lora::Factors>* lf = loras ? &(*loras)[static_cast<std::size_t>(m)] : nullptr;
      const __nv_bfloat16* xm = x ? (x + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(cols)) : nullptr;
      __nv_bfloat16* ym = y ? (y + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(out_cols)) : nullptr;
      run_linear_chunked(c, facts, wm, lf, xm, nm, out_cols, ym, sigma_dev, stream);
    }
    row_off += nm;
  }
}

struct PiecePin {
  const std::byte* ptr = nullptr;
  Ring::Guard guard;

  void release() {
    ptr = nullptr;
    guard.release();
  }
};

PiecePin acquire_piece(const DitWeights& weights, Ring* ring, int piece, bool measuring) {
  PiecePin out{};
  if (measuring) {
    out.ptr = reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000});
    return out;
  }
  if (const std::byte* p = weights.resident_ptr(piece)) {
    out.ptr = p;
    return out;
  }
  TELA_CHECK(ring != nullptr, "magi2 dit: non-resident piece requires Ring");
  const int sidx = weights.stream_index(piece);
  TELA_CHECK(sidx >= 0, "magi2 dit: missing stream index for non-resident piece");
  out.guard = ring->lease(sidx);
  out.ptr = out.guard.ptr;
  return out;
}

Arena prepare_lora_arena(std::size_t bytes) {
  Arena out;
  if (bytes > 0) out.resize(checked::round_up(bytes, k_align));
  return out;
}

}  // namespace

Dit::~Dit() noexcept { release_all(); }
Dit::Dit(Dit&&) noexcept = default;
Dit& Dit::operator=(Dit&&) noexcept = default;

void Dit::clear_graph() noexcept {
  if (graph_exec_) {
    (void)cudaGraphExecDestroy(graph_exec_);
    graph_exec_ = nullptr;
  }
  if (graph_) {
    (void)cudaGraphDestroy(graph_);
    graph_ = nullptr;
  }
  graph_key_.reset();
}

void Dit::ensure_sigma_slot() {
  if (sigma_arena_.capacity() < k_align) {
    const gpu::DeviceGuard dg(device_);
    sigma_arena_.resize(k_align);
  }
}

void Dit::ensure_spark_perm(int sparse_rows, cudaStream_t stream) {
  if (sparse_rows <= 0) return;
  if (spark_perm_rows_ == sparse_rows && spark_perm_arena_.capacity() > 0) return;
  clear_graph();
  const int heads = weights_.config().q_heads;
  const std::size_t elems = checked::mul(static_cast<std::size_t>(heads), static_cast<std::size_t>(sparse_rows));
  const std::size_t bytes = checked::mul(elems, sizeof(std::int32_t));
  const gpu::DeviceGuard dg(device_);
  if (spark_perm_arena_.capacity() < bytes) {
    spark_perm_arena_.resize(checked::round_up(bytes, k_align));
  }
  std::vector<std::int32_t> host_perm(elems);
  for (int h = 0; h < heads; ++h) {
    std::int32_t* dst = host_perm.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(sparse_rows);
    for (int t = 0; t < sparse_rows; ++t) dst[t] = t;
  }
  CUDA_CHECK(cudaMemcpyAsync(spark_perm_arena_.at(0), host_perm.data(), bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  spark_perm_rows_ = sparse_rows;
}

void Dit::load(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
               const gpu::Profile& profile, cudaStream_t stream) {
  release_all();
  device_ = opts.device;
  profile_ = profile;
  seppia_facts_ = gpu::to_seppia_facts(profile.facts);
  moe_cfg_ = gpu::to_moe_config(profile.facts);
  attn_dev_ = to_attn_device(profile.facts);
  attn_path_ = profile.precision.dense;
  spark_path_ = profile.precision.sparse;

  weights_ = DitWeights::load(checkpoint_path, opts, stream);
  layer_loras_.assign(static_cast<std::size_t>(weights_.config().num_layers), LayerLoras{});
  ensure_sigma_slot();
  loaded_ = true;
}

void Dit::set_loras(std::span<const lora::File> files, cudaStream_t stream) {
  TELA_CHECK(loaded_, "magi2 dit: set_loras called before load");
  clear_graph();
  const Config& cfg = weights_.config();
  if (files.empty()) {
    const gpu::DeviceGuard dg(device_);
    lora_arena_.release();
    layer_loras_.assign(static_cast<std::size_t>(cfg.num_layers), LayerLoras{});
    ++lora_generation_;
    return;
  }

  std::vector<lora::File> branch_files(files.begin(), files.end());
  for (lora::File& f : branch_files) f.apply = lora::Apply::branch;
  const std::vector<lora::Linear> linears = lora_linears(cfg);
  const lora::Stack stack = lora::open(branch_files, linears, lora_key_ops());

  std::vector<std::string> keys;
  keys.reserve(static_cast<std::size_t>(cfg.num_layers) * 10u);
  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    if (cfg.attn_modalities(l) == 1) {
      keys.push_back(p + "attention.linear_qkv");
      keys.push_back(p + "attention.linear_proj");
    }
    if (cfg.is_moe_layer(l)) {
      keys.push_back(p + "mlp.shared_gate_up_proj");
      keys.push_back(p + "mlp.shared_down_proj");
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        keys.push_back(p + "mlp.modality_gate_up_proj" + ms);
        keys.push_back(p + "mlp.modality_down_proj" + ms);
      }
    }
  }
  std::size_t bytes = 0;
  for (const std::string& key : keys) {
    const std::size_t need = lora::factor_bytes(stack, lora::Apply::branch, key);
    if (need > 0) bytes = checked::add(checked::round_up(bytes, k_align), need);
  }

  const gpu::DeviceGuard dg(device_);
  Arena new_arena = prepare_lora_arena(bytes);
  std::vector<LayerLoras> new_loras(static_cast<std::size_t>(cfg.num_layers));
  std::size_t off = 0;

  auto load_key = [&](const std::string& key, std::vector<lora::Factors>& dst) {
    const std::size_t need = lora::factor_bytes(stack, lora::Apply::branch, key);
    if (need == 0) return;
    off = checked::round_up(off, k_align);
    dst = lora::read_factors(stack, lora::Apply::branch, key, new_arena.at(off), stream);
    off = checked::add(off, need);
  };

  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LayerLoras& ll = new_loras[static_cast<std::size_t>(l)];
    if (cfg.attn_modalities(l) == 1) {
      load_key(p + "attention.linear_qkv", ll.qkv[0]);
      load_key(p + "attention.linear_proj", ll.proj[0]);
    }
    if (cfg.is_moe_layer(l)) {
      load_key(p + "mlp.shared_gate_up_proj", ll.shared_gu);
      load_key(p + "mlp.shared_down_proj", ll.shared_dn);
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        load_key(p + "mlp.modality_gate_up_proj" + ms, ll.mod_gu[static_cast<std::size_t>(m)]);
        load_key(p + "mlp.modality_down_proj" + ms, ll.mod_dn[static_cast<std::size_t>(m)]);
      }
    }
  }
  gpu::sync_setup(stream);

  lora_arena_ = std::move(new_arena);
  layer_loras_ = std::move(new_loras);
  ++lora_generation_;
}

void Dit::set_cuda_graph(plan::CudaGraph mode) noexcept {
  if (cuda_graph_mode_ != mode) {
    clear_graph();
    cuda_graph_mode_ = mode;
  }
}

bool Dit::rebudget(std::optional<std::size_t> new_vram_budget_bytes, cudaStream_t stream) {
  TELA_CHECK(loaded_, "magi2 dit: rebudget called before load");
  clear_graph();
  ring_arena_.release();
  const bool changed = weights_.rebudget(new_vram_budget_bytes, stream);
  ensure_sigma_slot();
  return changed;
}

void Dit::release_arenas() noexcept {
  clear_graph();
  scratch_arena_.release();
  ring_arena_.release();
  lora_arena_.release();
  sigma_arena_.release();
  spark_perm_arena_.release();
  spark_perm_rows_ = 0;
}

void Dit::free_vram(cudaStream_t stream) {
  const gpu::DeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  release_arenas();
  layer_loras_.assign(loaded_ ? static_cast<std::size_t>(weights_.config().num_layers) : 0u, LayerLoras{});
  weights_.release_vram();
}

void Dit::release_vram(cudaStream_t stream) noexcept {
  const gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  release_arenas();
  weights_.release_all();
  layer_loras_.clear();
  loaded_ = false;
}

void Dit::release_all() noexcept { release_vram(nullptr); }

std::size_t Dit::vram_bytes() const noexcept {
  return weights_.vram_mapped_bytes() + scratch_arena_.capacity() + ring_arena_.capacity() + lora_arena_.capacity() +
         sigma_arena_.capacity() + spark_perm_arena_.capacity();
}

GraphKey Dit::make_graph_key(const ForwardInput& in, cudaStream_t stream) const noexcept {
  GraphKey k{};
  k.device = device_;
  k.s = in.total_rows;
  k.kv_rows = in.kv_rows;
  k.valid = in.valid_rows;
  k.main_video_rows = in.main_video_rows;
  k.l_video = in.sizes[0];
  k.l_audio = in.sizes[1];
  k.l_text = in.sizes[2];
  k.fps_mode = in.fps_mode;
  k.mesh_rank = in.mesh_rank;
  k.mesh_ranks = in.mesh_ranks;
  k.mesh_total_rows = in.mesh_total_rows;
  k.dense_rows = in.dense_rows;
  k.w13_format = weights_.quant_summary().moe_w13_format;
  k.w2_format = weights_.quant_summary().moe_w2_format;
  k.weights_hash = weights_.weights_hash();
  k.lora_generation = lora_generation_;
  k.sigma_slot_ptr = reinterpret_cast<std::uintptr_t>(sigma_arena_.at(0));
  if (loaded_ && weights_.config().num_layers > 0) {
    const int p0 = weights_.layer_pieces(0).attn_piece;
    if (const std::byte* base = weights_.resident_ptr(p0)) {
      k.sinks_ptr = reinterpret_cast<std::uintptr_t>(weights_.bind_layer_attn(0, base).sinks);
    }
  }
  k.spark_enabled = in.spark_enabled;
  k.spark_topk = in.spark_enabled ? in.spark_topk : 0.0f;
  k.spark_perm_ptr = in.spark_enabled ? reinterpret_cast<std::uintptr_t>(spark_perm_arena_.at(0)) : 0u;
  k.tier_layout_hash = weights_.tier_layout_hash();
  k.video_in_ptr = reinterpret_cast<std::uintptr_t>(in.video_rows_f32);
  k.audio_in_ptr = reinterpret_cast<std::uintptr_t>(in.audio_rows_f32);
  k.text_in_ptr = reinterpret_cast<std::uintptr_t>(in.text_rows_bf16);
  k.coords_ptr = reinterpret_cast<std::uintptr_t>(in.coords_f32);
  k.raw_t_ptr = reinterpret_cast<std::uintptr_t>(in.raw_t_f32);
  k.perm_ptr = reinterpret_cast<std::uintptr_t>(in.perm);
  k.inv_perm_ptr = reinterpret_cast<std::uintptr_t>(in.inv_perm);
  k.video_out_ptr = reinterpret_cast<std::uintptr_t>(in.video_out_f32);
  k.audio_out_ptr = reinterpret_cast<std::uintptr_t>(in.audio_out_f32);
  k.scratch_ptr = reinterpret_cast<std::uintptr_t>(scratch_arena_.at(0));
  k.scratch_bytes = scratch_arena_.capacity();
  k.stream_ptr = reinterpret_cast<std::uintptr_t>(stream);
  return k;
}

std::size_t Dit::scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes,
                               bool spark_enabled, int kv_rows, int mesh_ranks, int mesh_rank,
                               int mesh_total_rows, int dense_rows) const {
  TELA_CHECK(loaded_, "magi2 dit: scratch_bytes called before load");
  ForwardInput dummy{};
  dummy.total_rows = total_rows;
  dummy.valid_rows = valid_rows;
  dummy.sizes = sizes;
  dummy.spark_enabled = spark_enabled;
  dummy.kv_rows = kv_rows;
  dummy.mesh_ranks = mesh_ranks;
  dummy.mesh_rank = mesh_rank;
  dummy.mesh_total_rows = mesh_total_rows;
  dummy.dense_rows = dense_rows;
  nn::Ctx m = nn::Ctx::measure();
  execute_forward(m, dummy, nullptr, nullptr);
  return m.total_bytes(k_align);
}

std::size_t Dit::ring_bytes() const noexcept {
  if (!loaded_) return 0u;
  const Pieces& sp = weights_.stream_pieces();
  if (sp.copies.empty()) return 0u;
  const int slots = compute_ring_slots(weights_);
  return checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
}

std::size_t Dit::workspace_growth_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes,
                                        bool spark_enabled, int kv_rows, int mesh_ranks, int mesh_rank,
                                        int mesh_total_rows, int dense_rows) const {
  const std::size_t need_s =
      scratch_bytes(total_rows, valid_rows, sizes, spark_enabled, kv_rows, mesh_ranks, mesh_rank, mesh_total_rows,
                    dense_rows);
  const std::size_t need_r = ring_bytes();
  const std::size_t ds = (need_s > scratch_arena_.capacity()) ? (need_s - scratch_arena_.capacity()) : 0u;
  const std::size_t dr = (need_r > ring_arena_.capacity()) ? (need_r - ring_arena_.capacity()) : 0u;
  return checked::add(ds, dr);
}

void Dit::prepare_workspace(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled,
                            int kv_rows, int mesh_ranks, int mesh_rank, int mesh_total_rows, int dense_rows) {
  TELA_CHECK(loaded_, "magi2 dit: prepare_workspace called before load");
  const gpu::DeviceGuard dg(device_);
  ensure_sigma_slot();
  const std::size_t need =
      scratch_bytes(total_rows, valid_rows, sizes, spark_enabled, kv_rows, mesh_ranks, mesh_rank, mesh_total_rows,
                    dense_rows);
  if (scratch_arena_.capacity() < need) {
    clear_graph();
    scratch_arena_.resize(need);
  }
  const std::size_t ring_need = ring_bytes();
  if (ring_need > 0 && ring_arena_.capacity() < ring_need) {
    ring_arena_.resize(ring_need);
  }
}

void Dit::execute_forward(nn::Ctx& c, const ForwardInput& in, std::unique_ptr<Ring>* ring_owner,
                          cudaStream_t stream) const {
  Ring* ring = (ring_owner && *ring_owner) ? ring_owner->get() : nullptr;
  const Config& cfg = weights_.config();
  const int s = in.total_rows;
  const int valid = in.valid_rows;
  const int kv_rows = in.mesh ? in.mesh->total_rows : (in.kv_rows > 0 ? in.kv_rows : valid);
  const bool head_parallel = in.mesh_ranks > 1 && in.mesh_total_rows > 0;
  const int head_ranks = head_parallel ? in.mesh_ranks : 1;
  const int q_head_count = cfg.q_heads / head_ranks;
  const int kv_head_count = cfg.kv_heads / head_ranks;
  const int moe_head_count = cfg.moe_heads / head_ranks;
  const int q_head_begin = in.mesh_rank * q_head_count;
  const int moe_head_begin = in.mesh_rank * moe_head_count;
  const int mesh_rows = head_parallel ? in.mesh_total_rows : valid;
  const int kv_head_cols = kv_head_count * cfg.head_dim;
  const int hidden = cfg.hidden;
  const int mhc_dim = cfg.mhc_dim();
  const int q_dim = cfg.q_dim();
  const int kv_dim = cfg.kv_dim();
  const int qkv_rows = cfg.qkv_rows();
  const int rope_cols = cfg.use_multimodal_rope ? 96 : 72;
  const bool measuring = c.is_measuring();
  const float* sigma_dev = measuring ? nullptr : reinterpret_cast<const float*>(sigma_arena_.at(0));

  auto blas_ws = c.alloc_ws(k_blas_ws_bytes);
  auto rope = c.alloc<float>(s, rope_cols);
  auto hidden_a = c.alloc<__nv_bfloat16>(s, mhc_dim);

  if (!measuring) {
    tela::magi2::ops::compute_fourier_rope96(in.coords_f32, rope.data, s, cfg.use_multimodal_rope, stream);
  }

  {
    const auto pre_scope = c.scope();
    PiecePin ap = acquire_piece(weights_, ring, weights_.adapter_piece(), measuring);
    const AdapterWeights aw = measuring ? AdapterWeights{} : weights_.bind_adapters(ap.ptr);

    if (!measuring) {
      CUDA_CHECK(cudaMemsetAsync(hidden_a.data, 0, static_cast<std::size_t>(s) * mhc_dim * sizeof(__nv_bfloat16), stream));
    }

    int mod_off = 0;
    if (in.sizes[0] > 0) {
      const auto sub = c.scope();
      const int chunk = std::min(in.sizes[0], k_token_chunk);
      auto tmp_f32 = c.alloc<float>(chunk, mhc_dim);
      if (!measuring) {
        for (int r0 = 0; r0 < in.sizes[0]; r0 += chunk) {
          const int cnt = std::min(chunk, in.sizes[0] - r0);
          run_f32_gemm(aw.video_w, in.video_rows_f32 + std::size_t(r0) * cfg.video_in_channels, tmp_f32.data, cnt,
                       mhc_dim, cfg.video_in_channels, blas_ws.data, blas_ws.bytes, stream);
          tela::magi2::ops::add_bias_f32_to_bf16(tmp_f32.data, aw.video_b,
                                                 hidden_a.data + std::size_t(mod_off + r0) * mhc_dim, cnt, mhc_dim,
                                                 stream);
        }
      }
    }
    mod_off += in.sizes[0];

    if (in.sizes[1] > 0) {
      const auto sub = c.scope();
      const int chunk = std::min(in.sizes[1], k_token_chunk);
      auto tmp_f32 = c.alloc<float>(chunk, mhc_dim);
      if (!measuring) {
        for (int r0 = 0; r0 < in.sizes[1]; r0 += chunk) {
          const int cnt = std::min(chunk, in.sizes[1] - r0);
          run_f32_gemm(aw.audio_w, in.audio_rows_f32 + std::size_t(r0) * cfg.audio_in_channels, tmp_f32.data, cnt,
                       mhc_dim, cfg.audio_in_channels, blas_ws.data, blas_ws.bytes, stream);
          tela::magi2::ops::add_bias_f32_to_bf16(tmp_f32.data, aw.audio_b,
                                                 hidden_a.data + std::size_t(mod_off + r0) * mhc_dim, cnt, mhc_dim,
                                                 stream);
        }
      }
    }
    mod_off += in.sizes[1];

    if (in.sizes[2] > 0) {
      const auto sub = c.scope();
      const int chunk = std::min(in.sizes[2], k_token_chunk);
      auto text_f32 = c.alloc<float>(chunk, cfg.text_in_channels);
      auto tmp_f32 = c.alloc<float>(chunk, mhc_dim);
      if (!measuring) {
        for (int r0 = 0; r0 < in.sizes[2]; r0 += chunk) {
          const int cnt = std::min(chunk, in.sizes[2] - r0);
          norm::bf16_to_f32(in.text_rows_bf16 + std::size_t(r0) * cfg.text_in_channels, text_f32.data,
                            static_cast<std::size_t>(cnt) * cfg.text_in_channels, stream);
          run_f32_gemm(aw.text_w, text_f32.data, tmp_f32.data, cnt, mhc_dim, cfg.text_in_channels, blas_ws.data,
                       blas_ws.bytes, stream);
          tela::magi2::ops::add_bias_f32_to_bf16(tmp_f32.data, aw.text_b,
                                                 hidden_a.data + std::size_t(mod_off + r0) * mhc_dim, cnt, mhc_dim,
                                                 stream);
        }
      }
    }
    if (!measuring) {
      tela::magi2::ops::overwrite_time_embed(hidden_a.data, in.raw_t_f32, s, valid, mhc_dim, stream, in.perm);
    }
    ap.release();
  }

  __nv_bfloat16* s_cur = hidden_a.data;

  for (int l = 0; l < cfg.num_layers; ++l) {
    if (!measuring) throw_if_cancelled(cancel_flag_);
    const LayerPieces& lp = weights_.layer_pieces(l);
    const LayerLoras& ll = layer_loras_[static_cast<std::size_t>(l)];
    const int m_attn = cfg.attn_modalities(l);
    const bool split_mlp = (lp.mlp_piece != lp.attn_piece);
    const bool split_down = (lp.mlp_down_piece != lp.mlp_piece);

    PiecePin attn_lease = acquire_piece(weights_, ring, lp.attn_piece, measuring);
    const LayerAttnWeights aw =
        weights_.bind_layer_attn(l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : attn_lease.ptr);

    {
      const auto attn_scope = c.scope();
      auto h_post = c.alloc<__nv_bfloat16>(s, 4);
      auto h_res = c.alloc<__nv_bfloat16>(s, 16);
      auto x_buf = c.alloc<__nv_bfloat16>(s, hidden);
      auto g_logits = c.alloc<float>(s, cfg.q_heads);

      run_mhc_pre_chunked(c, s_cur, aw.mhc_attn_proj, aw.mhc_attn_bias, m_attn, in.sizes, s, hidden, mhc_dim,
                          h_post.data, h_res.data, x_buf.data, blas_ws, stream);

      if (!measuring) {
        if (m_attn == 1) {
          norm::rms_norm(x_buf.data, aw.pre_norm, s, hidden, k_rms_eps, x_buf.data, stream);
        } else {
          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            norm::rms_norm(x_buf.data + std::size_t(ro) * hidden, aw.pre_norm + std::size_t(m) * hidden, nm, hidden,
                           k_rms_eps, x_buf.data + std::size_t(ro) * hidden, stream);
          });
        }
      }

      {
        const auto norm_g_scope = c.scope();
        const int chunk = std::min(s, k_token_chunk);
        auto x_norm_f32 = c.alloc<float>(chunk, hidden);
        if (!measuring) {
          auto run_g_strip = [&](const float* gw, int ro, int nm) {
            for (int r0 = 0; r0 < nm; r0 += chunk) {
              const int cnt = std::min(chunk, nm - r0);
              const int r = ro + r0;
              norm::bf16_to_f32(x_buf.data + std::size_t(r) * hidden, x_norm_f32.data,
                                static_cast<std::size_t>(cnt) * hidden, stream);
              run_f32_gemm(gw, x_norm_f32.data, g_logits.data + std::size_t(r) * cfg.q_heads, cnt, cfg.q_heads, hidden,
                           blas_ws.data, blas_ws.bytes, stream);
            }
          };
          if (m_attn == 1) {
            run_g_strip(aw.linear_g, 0, s);
          } else {
            for_each_modality(in.sizes, [&](int m, int ro, int nm) {
              run_g_strip(aw.linear_g + std::size_t(m) * cfg.q_heads * hidden, ro, nm);
            });
          }
        }
      }

      {
        const auto qkv_scope = c.scope();
        auto q_seq = c.alloc<__nv_bfloat16>(s, q_dim);
        auto k_seq = c.alloc<__nv_bfloat16>(s, kv_dim);
        auto v_seq = c.alloc<__nv_bfloat16>(s, kv_dim);

        {
          const auto prep_qkv_scope = c.scope();
          auto run_qkv_mod = [&](int m, int ro, int nm) {
            const linear::ext::Weight wm =
                (m_attn == 1) ? aw.linear_qkv : slice_ext_weight(aw.linear_qkv, m * qkv_rows, qkv_rows, measuring);
            const std::vector<lora::Factors>& lf = ll.qkv[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto qkv_c = c.alloc<__nv_bfloat16>(cnt, qkv_rows);
              const __nv_bfloat16* xc = x_buf.data ? (x_buf.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, wm, &lf, xc, cnt, qkv_rows, qkv_c.data, sigma_dev, stream);
              auto q_mod_c = c.alloc<__nv_bfloat16>(cnt, q_dim);
              auto k_mod_c = c.alloc<__nv_bfloat16>(cnt, kv_dim);
              auto v_mod_c = c.alloc<__nv_bfloat16>(cnt, kv_dim);
              auto q_norm_c = c.alloc<float>(cnt, q_dim);
              auto k_norm_c = c.alloc<float>(cnt, kv_dim);
              if (!measuring) {
                tela::magi2::ops::split_qkv_bf16(qkv_c.data, q_mod_c.data, k_mod_c.data, v_mod_c.data, cnt, q_dim,
                                                 kv_dim, stream);
                tela::magi2::ops::rms_norm_f32_out(q_mod_c.data, aw.q_norm + std::size_t(m) * cfg.head_dim,
                                                   cnt * cfg.q_heads, cfg.head_dim, k_rms_eps, q_norm_c.data, stream);
                tela::magi2::ops::rms_norm_f32_out(k_mod_c.data, aw.k_norm + std::size_t(m) * cfg.head_dim,
                                                   cnt * cfg.kv_heads, cfg.head_dim, k_rms_eps, k_norm_c.data, stream);
                tela::magi2::ops::apply_rope96_scatter_f32_to_bf16(q_norm_c.data, rope.data, in.perm + r, q_seq.data,
                                                                   cnt, s, cfg.q_heads, cfg.head_dim, stream);
                tela::magi2::ops::apply_rope96_scatter_f32_to_bf16(k_norm_c.data, rope.data, in.perm + r, k_seq.data,
                                                                   cnt, s, cfg.kv_heads, cfg.head_dim, stream);
                tela::magi2::ops::scatter_rows_bf16(v_mod_c.data, in.perm + r, v_seq.data, cnt, s, kv_dim, stream);
              }
            }
          };
          if (m_attn == 1) {
            run_qkv_mod(0, 0, s);
          } else {
            for_each_modality(in.sizes, run_qkv_mod);
          }
        }

        auto attn_seq = c.alloc<__nv_bfloat16>(s, q_dim);
        {
          const auto attend_scope = c.scope();
          const int attn_rows = head_parallel ? mesh_rows : valid;
          const int attn_kv_rows = head_parallel ? mesh_rows : kv_rows;
          const int attn_q_heads = head_parallel ? q_head_count : cfg.q_heads;
          const int attn_kv_heads = head_parallel ? kv_head_count : cfg.kv_heads;
          int attn_groups = 1;
          std::optional<attn::Path> active_spark;
          const bool want_spark = in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f;
          if (want_spark) {
            if (head_parallel && head_ranks == cfg.kv_heads && attn_q_heads >= 8 && (attn_q_heads % 8) == 0 &&
                in.mesh_total_rows >= head_ranks * 4096) {
              active_spark = resolve_spark_path(attn_dev_, spark_path_, attn_rows, attn_q_heads / 8, attn_kv_heads, true);
              if (active_spark.has_value()) attn_groups = 8;
            }
            if (!active_spark.has_value() && head_parallel && head_ranks == cfg.kv_heads && attn_q_heads >= 4 &&
                (attn_q_heads % 4) == 0 &&
                in.mesh_total_rows >= head_ranks * 4096) {
              active_spark = resolve_spark_path(attn_dev_, spark_path_, attn_rows, attn_q_heads / 4, attn_kv_heads, true);
              if (active_spark.has_value()) attn_groups = 4;
            }
            if (!active_spark.has_value() && head_parallel && head_ranks == cfg.kv_heads && attn_q_heads >= 2 &&
                (attn_q_heads % 2) == 0 && in.mesh_total_rows >= head_ranks * 4096) {
              active_spark = resolve_spark_path(attn_dev_, spark_path_, attn_rows, attn_q_heads / 2, attn_kv_heads, true);
              if (active_spark.has_value()) attn_groups = 2;
            }
            if (!active_spark.has_value()) {
              active_spark = resolve_spark_path(attn_dev_, spark_path_, attn_rows, attn_q_heads, attn_kv_heads, true);
            }
          }
          const int attn_group_heads = attn_q_heads / attn_groups;
          const std::size_t aws_b =
              (attn_rows <= 0) ? 0u
                               : (active_spark.has_value()
                                      ? attn::spark_bytes(attn_rows, attn_group_heads, attn_kv_heads)
                                      : attn::workspace_bytes(attn_path_, attn_rows, attn_group_heads, attn_kv_rows,
                                                              attn_kv_heads));
          const nn::Workspace aws = c.alloc_ws(aws_b);
          const bool dense_batched =
              head_parallel && active_spark.has_value() && attn_groups == 8 && q_head_count == 8 && in.dense_rows > 0;
          int dense_start = 0;
          int dense_rows = 0;
          std::int8_t* dense_q = nullptr;
          float* dense_q_scale = nullptr;
          float* dense_q_sink = nullptr;
          __nv_bfloat16* dense_out = nullptr;
          if (dense_batched) {
            dense_rows = in.dense_rows;
            dense_start = mesh_rows - dense_rows;
            auto dq = c.alloc<std::int8_t>(mesh_rows, q_head_count * cfg.head_dim);
            auto dqs = c.alloc<float>(mesh_rows, q_head_count);
            auto dqk = c.alloc<float>(mesh_rows, q_head_count);
            auto dout = c.alloc<__nv_bfloat16>(dense_rows, q_head_count * cfg.head_dim);
            dense_q = dq.data;
            dense_q_scale = dqs.data;
            dense_q_sink = dqk.data;
            dense_out = dout.data;
          }
          if (!measuring) {
            if (head_parallel) {
              const MeshForward& mf = *in.mesh;
              TELA_CHECK(mf.mesh != nullptr && mf.buf0 != nullptr && mf.buf1 != nullptr && mf.buf2 != nullptr &&
                             mf.buf3 != nullptr && mf.k_pack != nullptr && mf.v_pack != nullptr &&
                             mf.k_full != nullptr && mf.v_full != nullptr && mf.buf0_all != nullptr &&
                             mf.buf2_all != nullptr && mf.buf3_all != nullptr && mf.k_pack_all != nullptr &&
                             mf.v_pack_all != nullptr && mf.p2p_stream != nullptr && mf.p2p_stream2 != nullptr &&
                             mf.p2p_stream3 != nullptr && mf.p2p_stream4 != nullptr &&
                             mf.p2p_pull_done != nullptr && mf.p2p_input_ready != nullptr &&
                             mf.p2p_pack_done != nullptr && mf.p2p_pack_done_all != nullptr &&
                             mf.p2p_output_join != nullptr && mf.p2p_output_done != nullptr &&
                             mf.p2p_output_done_all != nullptr &&
                             mf.barrier != nullptr && mf.row_starts != nullptr && mf.row_counts != nullptr,
                         "magi2 mesh: incomplete head-parallel attention state");
              const int ranks = mf.mesh->size();
              const int groups = attn_groups;
              const int group_cols = attn_group_heads * cfg.head_dim;
              TELA_CHECK(groups >= 1 && groups <= 8, "magi2 mesh: unsupported attention group count");
              TELA_CHECK(groups == 1 || ranks == cfg.kv_heads, "magi2 mesh: grouped attention requires one KV head per rank");
              const int my_device = mf.mesh->device_of(mf.rank);
              const bool grouped_anchor = groups > 1 && active_spark.has_value();
              const int sparse_rows =
                  active_spark.has_value() ? spark_sparse_rows(mesh_rows, mf.full_sizes, mf.full_main_video_rows) : 0;
              int max_local_tiles = 0;
              if (grouped_anchor) {
                TELA_CHECK(mf.anchor_partial != nullptr && mf.anchor_exchange != nullptr && mf.anchor != nullptr &&
                               mf.anchor_partial_all != nullptr,
                           "magi2 mesh: incomplete grouped attention anchor state");
                for (int peer = 0; peer < ranks; ++peer) {
                  const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                  max_local_tiles = std::max(max_local_tiles, (peer_rows + 63) / 64);
                }
              }
              if (grouped_anchor) {
                attn::spark::mesh_anchor_centroids_bf16(q_seq.data, mf.anchor_partial, s, cfg.q_heads, cfg.head_dim,
                                                        q_head_count, stream);
              }
              tela::magi2::ops::pack_head_groups_bf16(q_seq.data, mf.buf0, s, ranks * groups, group_cols, q_dim,
                                                      stream);
              tela::magi2::ops::pack_head_groups_bf16(k_seq.data, mf.k_pack, s, ranks, kv_head_cols, kv_dim, stream);
              tela::magi2::ops::pack_head_groups_bf16(v_seq.data, mf.v_pack, s, ranks, kv_head_cols, kv_dim, stream);
              CUDA_CHECK(cudaEventRecord(mf.p2p_pack_done, stream));
              mf.barrier->wait();
              for (int peer = 0; peer < ranks; ++peer) {
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream, mf.p2p_pack_done_all[peer], 0));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream2, mf.p2p_pack_done_all[peer], 0));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream3, mf.p2p_pack_done_all[peer], 0));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream4, mf.p2p_pack_done_all[peer], 0));
              }
              auto copy_stream_for = [&](int off) noexcept {
                return (off & 1) ? mf.p2p_stream2 : mf.p2p_stream;
              };
              auto output_stream_for = [&](int off) noexcept {
                return (off & 1) ? mf.p2p_stream4 : mf.p2p_stream3;
              };
              auto issue_q_input = [&](int group) {
                const int slot = mf.rank * groups + group;
                __nv_bfloat16* group_dst =
                    mf.buf1 + std::size_t(group) * std::size_t(mesh_rows) * std::size_t(group_cols);
                for (int off = 0; off < ranks; ++off) {
                  const int peer = (mf.rank + off) % ranks;
                  const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                  const int peer_start = (*mf.row_starts)[static_cast<std::size_t>(peer)];
                  const int peer_device = mf.mesh->device_of(peer);
                  const __nv_bfloat16* src = (*mf.buf0_all)[static_cast<std::size_t>(peer)] +
                                             std::size_t(slot) * std::size_t(peer_rows) * std::size_t(group_cols);
                  __nv_bfloat16* dst = group_dst + std::size_t(peer_start) * std::size_t(group_cols);
                  const std::size_t bytes =
                      std::size_t(peer_rows) * std::size_t(group_cols) * sizeof(__nv_bfloat16);
                  cudaStream_t cs = copy_stream_for(off);
                  if (peer == mf.rank) {
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cs));
                  } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(dst, my_device, src, peer_device, bytes, cs));
                  }
                }
              };
              auto issue_kv_input = [&] {
                for (int off = 0; off < ranks; ++off) {
                  const int peer = (mf.rank + off) % ranks;
                  const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                  const int peer_start = (*mf.row_starts)[static_cast<std::size_t>(peer)];
                  const int peer_device = mf.mesh->device_of(peer);
                  const __nv_bfloat16* k_src = (*mf.k_pack_all)[static_cast<std::size_t>(peer)] +
                                               std::size_t(mf.rank) * std::size_t(peer_rows) * kv_head_cols;
                  const __nv_bfloat16* v_src = (*mf.v_pack_all)[static_cast<std::size_t>(peer)] +
                                               std::size_t(mf.rank) * std::size_t(peer_rows) * kv_head_cols;
                  __nv_bfloat16* k_dst = mf.k_full + std::size_t(peer_start) * kv_head_cols;
                  __nv_bfloat16* v_dst = mf.v_full + std::size_t(peer_start) * kv_head_cols;
                  const std::size_t bytes = std::size_t(peer_rows) * kv_head_cols * sizeof(__nv_bfloat16);
                  cudaStream_t cs = copy_stream_for(off);
                  if (peer == mf.rank) {
                    CUDA_CHECK(cudaMemcpyAsync(k_dst, k_src, bytes, cudaMemcpyDeviceToDevice, cs));
                    CUDA_CHECK(cudaMemcpyAsync(v_dst, v_src, bytes, cudaMemcpyDeviceToDevice, cs));
                  } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(k_dst, my_device, k_src, peer_device, bytes, cs));
                    CUDA_CHECK(cudaMemcpyPeerAsync(v_dst, my_device, v_src, peer_device, bytes, cs));
                  }
                }
              };
              auto record_input_done = [&](int group) {
                CUDA_CHECK(cudaEventRecord(mf.p2p_input_ready[static_cast<std::size_t>(2 * group)], mf.p2p_stream));
                CUDA_CHECK(
                    cudaEventRecord(mf.p2p_input_ready[static_cast<std::size_t>(2 * group + 1)], mf.p2p_stream2));
              };
              auto wait_input_done = [&](int group) {
                CUDA_CHECK(
                    cudaStreamWaitEvent(stream, mf.p2p_input_ready[static_cast<std::size_t>(2 * group)], 0));
                CUDA_CHECK(
                    cudaStreamWaitEvent(stream, mf.p2p_input_ready[static_cast<std::size_t>(2 * group + 1)], 0));
              };
              auto issue_q_output = [&](int group) {
                const __nv_bfloat16* src_base =
                    mf.buf2 + std::size_t(group) * std::size_t(mesh_rows) * group_cols;
                const int slot = mf.rank * groups + group;
                for (int off = 0; off < ranks; ++off) {
                  const int peer = (mf.rank + off) % ranks;
                  const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                  const int peer_start = (*mf.row_starts)[static_cast<std::size_t>(peer)];
                  const __nv_bfloat16* src = src_base + std::size_t(peer_start) * group_cols;
                  __nv_bfloat16* dst = (*mf.buf3_all)[static_cast<std::size_t>(peer)] +
                                       std::size_t(slot) * std::size_t(peer_rows) * group_cols;
                  const std::size_t bytes = std::size_t(peer_rows) * group_cols * sizeof(__nv_bfloat16);
                  cudaStream_t cs = output_stream_for(off);
                  if (peer == mf.rank) {
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cs));
                  } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(dst, mf.mesh->device_of(peer), src, my_device, bytes, cs));
                  }
                }
              };
              if (grouped_anchor) {
                for (int off = 0; off < ranks; ++off) {
                  const int peer = (mf.rank + off) % ranks;
                  const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                  const int peer_tiles = (peer_rows + 63) / 64;
                  const int peer_device = mf.mesh->device_of(peer);
                  const std::size_t slice_elems =
                      std::size_t(peer_tiles) * std::size_t(q_head_count) * std::size_t(cfg.head_dim);
                  const float* src = (*mf.anchor_partial_all)[static_cast<std::size_t>(peer)] +
                                     std::size_t(mf.rank) * slice_elems;
                  float* dst = mf.anchor_exchange +
                               std::size_t(peer) * std::size_t(max_local_tiles) * std::size_t(q_head_count) *
                                   std::size_t(cfg.head_dim);
                  const std::size_t bytes = slice_elems * sizeof(float);
                  cudaStream_t cs = output_stream_for(off);
                  if (peer == mf.rank) {
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cs));
                  } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(dst, my_device, src, peer_device, bytes, cs));
                  }
                }
                CUDA_CHECK(cudaEventRecord(mf.p2p_input_ready[30], mf.p2p_stream3));
                CUDA_CHECK(cudaEventRecord(mf.p2p_input_ready[31], mf.p2p_stream4));
              }
              issue_q_input(0);
              issue_kv_input();
              record_input_done(0);
              for (int group = 1; group < groups; ++group) {
                issue_q_input(group);
                record_input_done(group);
              }
              if (grouped_anchor) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, mf.p2p_input_ready[30], 0));
                CUDA_CHECK(cudaStreamWaitEvent(stream, mf.p2p_input_ready[31], 0));
                attn::spark::mesh_anchor_reduce_f32(mf.anchor_exchange, mf.anchor, mesh_rows, ranks, q_head_count,
                                                    kv_head_count, cfg.head_dim, sparse_rows, max_local_tiles,
                                                    stream);
              }
              wait_input_done(0);
              for (int group = 0; group < groups; ++group) {
                if (group > 0) wait_input_done(group);
                attn::Args aa{};
                aa.q = mf.buf1 + std::size_t(group) * std::size_t(mesh_rows) * std::size_t(group_cols);
                aa.k = mf.k_full;
                aa.v = mf.v_full;
                aa.out = mf.buf2 + std::size_t(group) * std::size_t(mesh_rows) * group_cols;
                aa.rows = mesh_rows;
                aa.kv_rows = mesh_rows;
                aa.heads = attn_group_heads;
                aa.kv_heads = kv_head_count;
                aa.q_row_stride = group_cols;
                aa.kv_row_stride = kv_head_cols;
                aa.sinks = aw.sinks + q_head_begin + group * attn_group_heads;
                aa.center_v = false;
                aa.device = attn_dev_;
                aa.path = active_spark.value_or(attn_path_);
                aa.workspace = aws.data;
                aa.workspace_bytes = aws.bytes;
                if (dense_batched) {
                  aa.include_dense = false;
                  aa.q_out = dense_q + std::size_t(group) * std::size_t(mesh_rows) * group_cols;
                  aa.q_scale_out = dense_q_scale + std::size_t(group) * std::size_t(mesh_rows);
                  aa.q_sink_out = dense_q_sink + std::size_t(group) * std::size_t(mesh_rows);
                }
                attn::Plan aplan{};
                aplan.rows.active_rows = mesh_rows;
                if (active_spark.has_value()) {
                  const auto* perm_base = reinterpret_cast<const std::int32_t*>(spark_perm_arena_.at(0));
                  const auto* perm_ptr = perm_base + std::size_t(q_head_begin + group * attn_group_heads) *
                                                       std::size_t(sparse_rows);
                  aplan.keys = attn::Keys::routed;
                  aplan.sparse_rows = sparse_rows;
                  aplan.topk = in.spark_topk;
                  aplan.query_permutation = perm_ptr;
                  aplan.key_permutation = perm_ptr;
                }
                if (grouped_anchor) {
                  attn::attend_grouped(aa, aplan, mf.anchor, q_head_count, stream);
                } else {
                  attn::attend(aa, aplan, stream);
                }
                const std::size_t out_ev = static_cast<std::size_t>(2 * groups + group);
                CUDA_CHECK(cudaEventRecord(mf.p2p_input_ready[out_ev], stream));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream3, mf.p2p_input_ready[out_ev], 0));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream4, mf.p2p_input_ready[out_ev], 0));
                issue_q_output(group);
              }
              if (dense_batched) {
                const auto* perm_base = reinterpret_cast<const std::int32_t*>(spark_perm_arena_.at(0));
                attn::SparkArgs dense_args{};
                dense_args.rows = mesh_rows;
                dense_args.heads = q_head_count;
                dense_args.video_tokens = sparse_rows;
                dense_args.topk = in.spark_topk;
                dense_args.query_permutation =
                    perm_base + std::size_t(q_head_begin) * std::size_t(sparse_rows);
                dense_args.key_permutation = dense_args.query_permutation;
                dense_args.kv_heads = kv_head_count;
                dense_args.sinks = aw.sinks + q_head_begin;
                dense_args.q_out = dense_q;
                dense_args.q_scale_out = dense_q_scale;
                dense_args.q_sink_out = dense_q_sink;
                attn::spark::run_spark_dense_from_group(dense_args, nullptr, aws.data, dense_out,
                                                        active_spark.value(), stream, attn_group_heads, q_head_count,
                                                        dense_start);
                CUDA_CHECK(cudaEventRecord(mf.p2p_pull_done, stream));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream3, mf.p2p_pull_done, 0));
                CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream4, mf.p2p_pull_done, 0));
                const int my_device = mf.mesh->device_of(mf.rank);
                for (int off = 0; off < ranks; ++off) {
                  const int peer = (mf.rank + off) % ranks;
                  const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                  const int peer_start = (*mf.row_starts)[static_cast<std::size_t>(peer)];
                  const int copy_lo = std::max(dense_start, peer_start);
                  const int copy_hi = std::min(mesh_rows, peer_start + peer_rows);
                  if (copy_hi <= copy_lo) continue;
                  for (int h = 0; h < q_head_count; ++h) {
                    const __nv_bfloat16* src =
                        dense_out + (std::size_t(h) * std::size_t(dense_rows) +
                                     std::size_t(copy_lo - dense_start)) *
                                        cfg.head_dim;
                    __nv_bfloat16* dst = (*mf.buf3_all)[static_cast<std::size_t>(peer)] +
                                         (std::size_t(mf.rank * q_head_count + h) * std::size_t(peer_rows) +
                                          std::size_t(copy_lo - peer_start)) *
                                             cfg.head_dim;
                    const std::size_t bytes =
                        std::size_t(copy_hi - copy_lo) * std::size_t(cfg.head_dim) * sizeof(__nv_bfloat16);
                    cudaStream_t copy_stream = output_stream_for(off);
                    if (peer == mf.rank) {
                      CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, copy_stream));
                    } else {
                      CUDA_CHECK(cudaMemcpyPeerAsync(dst, mf.mesh->device_of(peer), src, my_device, bytes,
                                                     copy_stream));
                    }
                  }
                }
              }
              CUDA_CHECK(cudaEventRecord(mf.p2p_output_join, mf.p2p_stream4));
              CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream3, mf.p2p_output_join, 0));
              CUDA_CHECK(cudaEventRecord(mf.p2p_output_done, mf.p2p_stream3));
              mf.barrier->wait();
              for (int peer = 0; peer < ranks; ++peer) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, mf.p2p_output_done_all[peer], 0));
              }
              tela::magi2::ops::unpack_head_groups_bf16(mf.buf3, attn_seq.data, s, ranks * groups, group_cols, q_dim,
                                                        stream);
            } else {
              if (in.mesh != nullptr) {
                const MeshForward& mf = *in.mesh;
                (void)mf;
                throw std::runtime_error("magi2 mesh: token-only attention is not supported for this mesh");
              }
              attn::Args aa{};
              aa.q = q_seq.data;
              aa.k = k_seq.data;
              aa.v = v_seq.data;
              aa.out = attn_seq.data;
              aa.rows = valid;
              aa.kv_rows = kv_rows;
              aa.heads = cfg.q_heads;
              aa.kv_heads = cfg.kv_heads;
              aa.q_row_stride = q_dim;
              aa.kv_row_stride = kv_dim;
              aa.sinks = aw.sinks;
              aa.center_v = false;
              aa.device = attn_dev_;
              aa.path = active_spark.value_or(attn_path_);
              aa.workspace = aws.data;
              aa.workspace_bytes = aws.bytes;
              attn::Plan aplan{};
              aplan.rows.active_rows = valid;
              if (active_spark.has_value()) {
                const auto* perm_ptr = reinterpret_cast<const std::int32_t*>(spark_perm_arena_.at(0));
                aplan.keys = attn::Keys::routed;
                aplan.sparse_rows = spark_sparse_rows(valid, in.sizes, in.main_video_rows);
                aplan.topk = in.spark_topk;
                aplan.query_permutation = perm_ptr;
                aplan.key_permutation = perm_ptr;
              }
              attn::attend(aa, aplan, stream);
            }
            if (valid < s) {
              CUDA_CHECK(cudaMemsetAsync(attn_seq.data + std::size_t(valid) * q_dim, 0,
                                         static_cast<std::size_t>(s - valid) * q_dim * sizeof(__nv_bfloat16), stream));
            }
          }
        }

        if (!measuring) {
          tela::magi2::ops::modality_permute_bf16(attn_seq.data, in.perm, q_seq.data, s, s, q_dim, stream);
          tela::magi2::ops::mul_attn_gate(q_seq.data, g_logits.data, q_seq.data, s, cfg.q_heads, cfg.head_dim, stream);
        }

        run_grouped_linear(c, seppia_facts_, aw.linear_proj, &ll.proj, m_attn, q_seq.data, in.sizes, s, hidden,
                           x_buf.data, sigma_dev, stream);
      }

      if (!measuring) {
        tela::magi2::ops::mhc_post(s_cur, x_buf.data, h_post.data, h_res.data, s_cur, s, hidden, stream);
      }
    }

    {
      const auto mlp_scope = c.scope();
      auto h_post = c.alloc<__nv_bfloat16>(s, 4);
      auto h_res = c.alloc<__nv_bfloat16>(s, 16);
      auto branch_out = c.alloc<__nv_bfloat16>(s, hidden);

      if (!cfg.is_moe_layer(l)) {
        auto x_norm = c.alloc<__nv_bfloat16>(s, hidden);
        run_mhc_pre_chunked(c, s_cur, aw.mhc_mlp_proj, aw.mhc_mlp_bias, m_attn, in.sizes, s, hidden, mhc_dim,
                            h_post.data, h_res.data, x_norm.data, blas_ws, stream);

        if (split_mlp) attn_lease.release();
        PiecePin mlp_lease;
        if (split_mlp) mlp_lease = acquire_piece(weights_, ring, lp.mlp_piece, measuring);
        const std::byte* mlp_ptr = split_mlp ? mlp_lease.ptr : attn_lease.ptr;

        const LayerDenseMlpWeights mw_gu = weights_.bind_layer_mlp(
            l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr,
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr);
        if (!measuring) {
          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            norm::rms_norm(x_norm.data + std::size_t(ro) * hidden, mw_gu.pre_norm + std::size_t(m) * hidden, nm, hidden,
                           k_rms_eps, x_norm.data + std::size_t(ro) * hidden, stream);
          });
        }
        if (!split_down) {
          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            const linear::ext::Weight gu_w =
                slice_ext_weight(mw_gu.gate_up_proj, m * 2 * cfg.intermediate_size, 2 * cfg.intermediate_size, measuring);
            const linear::ext::Weight dn_w = slice_ext_weight(mw_gu.down_proj, m * hidden, hidden, measuring);
            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto gu_c = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.intermediate_size);
              auto act_c = c.alloc<__nv_bfloat16>(cnt, cfg.intermediate_size);
              const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r) * hidden) : nullptr;
              __nv_bfloat16* yc = branch_out.data ? (branch_out.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, nullptr, xc, cnt, 2 * cfg.intermediate_size, gu_c.data,
                                 sigma_dev, stream);
              if (!measuring) {
                tela::magi2::ops::swiglu7_bf16(gu_c.data, act_c.data, cnt, cfg.intermediate_size, stream);
              }
              run_linear_chunked(c, seppia_facts_, dn_w, nullptr, act_c.data, cnt, hidden, yc, sigma_dev, stream);
            }
          });
          if (split_mlp) mlp_lease.release();
        } else {
          auto act = c.alloc<__nv_bfloat16>(s, cfg.intermediate_size);
          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            const linear::ext::Weight gu_w =
                slice_ext_weight(mw_gu.gate_up_proj, m * 2 * cfg.intermediate_size, 2 * cfg.intermediate_size, measuring);
            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto gu_c = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.intermediate_size);
              const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, nullptr, xc, cnt, 2 * cfg.intermediate_size, gu_c.data,
                                 sigma_dev, stream);
              if (!measuring) {
                tela::magi2::ops::swiglu7_bf16(gu_c.data, act.data + std::size_t(r) * cfg.intermediate_size, cnt,
                                               cfg.intermediate_size, stream);
              }
            }
          });
          if (split_mlp) mlp_lease.release();
          PiecePin dn_lease = acquire_piece(weights_, ring, lp.mlp_down_piece, measuring);
          const LayerDenseMlpWeights mw_dn = weights_.bind_layer_mlp(
              l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : dn_lease.ptr,
              measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : dn_lease.ptr);
          run_grouped_linear(c, seppia_facts_, mw_dn.down_proj, nullptr, 3, act.data, in.sizes, s, hidden,
                             branch_out.data, sigma_dev, stream);
          dn_lease.release();
        }
      } else {
        const int mid = cfg.split_merge_intermediate;
        const int d_head = cfg.moe_d_head();
        const int n_exp = cfg.moe_experts;
        const int top_k = cfg.moe_top_k;
        const int e_inter = cfg.expert_intermediate;

        auto split_out = c.alloc<__nv_bfloat16>(s, mid);
        PiecePin mlp_lease;
        LayerDenseMlpWeights mw{};

        {
          const auto prep_mlp_scope = c.scope();
          auto x_norm = c.alloc<__nv_bfloat16>(s, hidden);
          run_mhc_pre_chunked(c, s_cur, aw.mhc_mlp_proj, aw.mhc_mlp_bias, m_attn, in.sizes, s, hidden, mhc_dim,
                              h_post.data, h_res.data, x_norm.data, blas_ws, stream);

          if (split_mlp) attn_lease.release();
          if (split_mlp) mlp_lease = acquire_piece(weights_, ring, lp.mlp_piece, measuring);
          const std::byte* mlp_ptr = split_mlp ? mlp_lease.ptr : attn_lease.ptr;
          mw = weights_.bind_layer_mlp(
              l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr,
              measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr);

          if (!measuring) {
            for_each_modality(in.sizes, [&](int m, int ro, int nm) {
              norm::rms_norm(x_norm.data + std::size_t(ro) * hidden, mw.pre_norm + std::size_t(m) * hidden, nm, hidden,
                             k_rms_eps, x_norm.data + std::size_t(ro) * hidden, stream);
            });
          }

          run_grouped_linear(c, seppia_facts_, mw.split_linear, nullptr, 1, x_norm.data, in.sizes, s, mid,
                             split_out.data, sigma_dev, stream);

          if (!measuring && head_parallel) {
            const MeshForward& mf = *in.mesh;
            TELA_CHECK(mf.mesh != nullptr && mf.buf0 != nullptr && mf.buf1 != nullptr && mf.buf2 != nullptr &&
                           mf.buf3 != nullptr && mf.buf0_all != nullptr && mf.buf2_all != nullptr &&
                           mf.buf3_all != nullptr &&
                           mf.barrier != nullptr && mf.row_starts != nullptr && mf.row_counts != nullptr &&
                           mf.p2p_stream != nullptr && mf.p2p_stream2 != nullptr &&
                           mf.p2p_stream3 != nullptr && mf.p2p_stream4 != nullptr &&
                           mf.p2p_pull_done != nullptr && mf.p2p_input_ready != nullptr &&
                           mf.p2p_pack_done != nullptr && mf.p2p_pack_done_all != nullptr &&
                           mf.p2p_output_join != nullptr && mf.p2p_output_done != nullptr &&
                           mf.p2p_output_done_all != nullptr,
                       "magi2 mesh: incomplete head-parallel MoE state");
            tela::magi2::ops::pack_head_groups_bf16(split_out.data, mf.buf0, s, cfg.moe_heads, d_head, mid, stream);
            CUDA_CHECK(cudaEventRecord(mf.p2p_pack_done, stream));
            mf.barrier->wait();
            for (int peer = 0; peer < mf.mesh->size(); ++peer) {
              CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream, mf.p2p_pack_done_all[peer], 0));
              CUDA_CHECK(cudaStreamWaitEvent(mf.p2p_stream2, mf.p2p_pack_done_all[peer], 0));
            }
            const int my_device = mf.mesh->device_of(mf.rank);
            for (int slot = 0; slot < moe_head_count; ++slot) {
              for (int off = 0; off < mf.mesh->size(); ++off) {
                const int peer = (mf.rank + off) % mf.mesh->size();
                const int peer_rows = (*mf.row_counts)[static_cast<std::size_t>(peer)];
                const int peer_start = (*mf.row_starts)[static_cast<std::size_t>(peer)];
                const int peer_device = mf.mesh->device_of(peer);
                const __nv_bfloat16* peer_buf = (*mf.buf0_all)[static_cast<std::size_t>(peer)];
                const int owned_slot = mf.rank * moe_head_count + slot;
                const __nv_bfloat16* src =
                    peer_buf + std::size_t(owned_slot) * std::size_t(peer_rows) * d_head;
                __nv_bfloat16* dst =
                    mf.buf1 + (std::size_t(slot) * std::size_t(mesh_rows) + std::size_t(peer_start)) * d_head;
                const std::size_t bytes = std::size_t(peer_rows) * d_head * sizeof(__nv_bfloat16);
                cudaStream_t copy_stream = (off & 1) ? mf.p2p_stream2 : mf.p2p_stream;
                if (peer == mf.rank) {
                  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, copy_stream));
                } else {
                  CUDA_CHECK(cudaMemcpyPeerAsync(dst, my_device, src, peer_device, bytes, copy_stream));
                }
              }
              CUDA_CHECK(cudaEventRecord(mf.p2p_input_ready[static_cast<std::size_t>(2 * slot)], mf.p2p_stream));
              CUDA_CHECK(cudaEventRecord(mf.p2p_input_ready[static_cast<std::size_t>(2 * slot + 1)], mf.p2p_stream2));
            }
          }

          for (int r0 = 0; r0 < s; r0 += k_token_chunk) {
            const int cnt = std::min(k_token_chunk, s - r0);
            const auto sh_scope = c.scope();
            auto sh_gu = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.shared_intermediate);
            auto sh_act = c.alloc<__nv_bfloat16>(cnt, cfg.shared_intermediate);
            const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r0) * hidden) : nullptr;
            __nv_bfloat16* yc = branch_out.data ? (branch_out.data + std::size_t(r0) * hidden) : nullptr;
            run_linear_chunked(c, seppia_facts_, mw.shared_gate_up_proj, &ll.shared_gu, xc, cnt,
                               2 * cfg.shared_intermediate, sh_gu.data, sigma_dev, stream);
            if (!measuring) tela::magi2::ops::swiglu7_bf16(sh_gu.data, sh_act.data, cnt, cfg.shared_intermediate, stream);
            run_linear_chunked(c, seppia_facts_, mw.shared_down_proj, &ll.shared_dn, sh_act.data, cnt, hidden, yc,
                               sigma_dev, stream);
          }

          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            const linear::ext::Weight gu_w = slice_ext_weight(mw.modality_gate_up_proj, m * 2 * cfg.modality_intermediate,
                                                              2 * cfg.modality_intermediate, measuring);
            const linear::ext::Weight dn_w = slice_ext_weight(mw.modality_down_proj, m * hidden, hidden, measuring);
            const std::vector<lora::Factors>& gu_lf = ll.mod_gu[static_cast<std::size_t>(m)];
            const std::vector<lora::Factors>& dn_lf = ll.mod_dn[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto mod_scope = c.scope();
              auto md_gu = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.modality_intermediate);
              auto md_act = c.alloc<__nv_bfloat16>(cnt, cfg.modality_intermediate);
              auto md_out = c.alloc<__nv_bfloat16>(cnt, hidden);
              const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, &gu_lf, xc, cnt, 2 * cfg.modality_intermediate, md_gu.data,
                                 sigma_dev, stream);
              if (!measuring) {
                tela::magi2::ops::swiglu7_bf16(md_gu.data, md_act.data, cnt, cfg.modality_intermediate, stream);
              }
              run_linear_chunked(c, seppia_facts_, dn_w, &dn_lf, md_act.data, cnt, hidden, md_out.data, sigma_dev,
                                 stream);
              if (!measuring) {
                norm::add_inplace(branch_out.data + std::size_t(r) * hidden, md_out.data,
                                  static_cast<std::size_t>(cnt) * hidden, stream);
              }
            }
          });
        }

        const int moe_rows = head_parallel ? mesh_rows : s;
        const int active_moe_heads = head_parallel ? moe_head_count : cfg.moe_heads;
        const int active_moe_head_begin = head_parallel ? moe_head_begin : 0;

        __nv_bfloat16* routed_heads_ptr = nullptr;
        if (head_parallel) {
          if (!measuring) routed_heads_ptr = in.mesh->buf2;
        } else {
          routed_heads_ptr = c.alloc<__nv_bfloat16>(s, mid).data;
        }
        auto router_idx_all = c.alloc<std::int32_t>(active_moe_heads, moe_rows * top_k);
        auto router_wts_all = c.alloc<float>(active_moe_heads, moe_rows * top_k);

        const int merge_piece = split_mlp ? lp.mlp_piece : lp.attn_piece;
        PiecePin& merge_lease = split_mlp ? mlp_lease : attn_lease;
        const bool skel_streamed = (weights_.resident_ptr(merge_piece) == nullptr);
        const std::size_t skel_bytes = skel_streamed ? weights_.piece_bytes(merge_piece) : 0u;
        const nn::Workspace skel_hold = c.alloc_ws(skel_bytes);
        if (!measuring && skel_streamed) {
          CUDA_CHECK(cudaMemcpyAsync(skel_hold.data, merge_lease.ptr, skel_bytes, cudaMemcpyDeviceToDevice, stream));
          merge_lease.release();
        }
        const std::byte* merge_base =
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000})
                      : (skel_streamed ? static_cast<const std::byte*>(skel_hold.data) : merge_lease.ptr);
        const LayerDenseMlpWeights mw_merge = weights_.bind_layer_mlp(l, merge_base, merge_base);

        {
          const auto moe_scope = c.scope();
          sw::MoeShape sshape{};
          sshape.hidden = d_head;
          sshape.inter = e_inter;
          sshape.experts = n_exp;
          sshape.top_k = top_k;
          sshape.act = seppia::Activation::swiglu7;
          sshape.swiglu_limit = 7.0f;

          const int route_chunk = std::min(moe_rows, k_moe_token_chunk);
          const int moe_chunk =
              head_parallel ? std::min(moe_rows, k_mesh_moe_token_chunk) : std::min(moe_rows, k_moe_token_chunk);
          const int max_t = smoe::tiles_capacity(moe_chunk, sshape);
          auto counts_d = c.alloc<std::int32_t>(1, n_exp);
          auto tiles_n_d = c.alloc<std::int32_t>(1, 1);
          auto tiles_d = c.alloc<smoe::TileArgs>(1, max_t);
          auto pair_tok_d = c.alloc<std::int32_t>(1, moe_chunk * top_k);
          auto pair_dst_d = c.alloc<std::int32_t>(1, moe_chunk * top_k);
          auto x_head = c.alloc<__nv_bfloat16>(route_chunk, d_head);
          auto act_d = c.alloc<__nv_bfloat16>(moe_chunk * top_k, e_inter);
          auto x_head_f32 = c.alloc<float>(route_chunk, d_head);
          auto logits = c.alloc<float>(route_chunk, n_exp);
          kmoe::Shape kshape{};
          kshape.hidden = d_head;
          kshape.inter = e_inter;
          kshape.experts = n_exp;
          kshape.top_k = top_k;
          kshape.act = kmoe::ActKind::swiglu7;

          smoe::RouteWork swork{};
          swork.counts = counts_d.data;
          swork.tiles_n = tiles_n_d.data;
          swork.tiles = tiles_d.data;
          swork.pair_token = pair_tok_d.data;
          swork.pair_dst = pair_dst_d.data;
          swork.max_tiles = max_t;
          swork.shape = sshape;

          const MeshForward* mf = (!measuring && head_parallel) ? in.mesh : nullptr;
          for (int hi = 0; hi < active_moe_heads; ++hi) {
            const int h = active_moe_head_begin + hi;
            if (!measuring) throw_if_cancelled(cancel_flag_);
            if (!measuring && head_parallel) {
              CUDA_CHECK(cudaStreamWaitEvent(stream, mf->p2p_input_ready[static_cast<std::size_t>(2 * hi)], 0));
              CUDA_CHECK(cudaStreamWaitEvent(stream, mf->p2p_input_ready[static_cast<std::size_t>(2 * hi + 1)], 0));
            }
            if (!measuring) {
              for (int r0 = 0; r0 < moe_rows; r0 += route_chunk) {
                const int cnt = std::min(route_chunk, moe_rows - r0);
                const __nv_bfloat16* xh = x_head.data;
                if (head_parallel) {
                  xh = mf->buf1 +
                       (std::size_t(hi) * std::size_t(mesh_rows) + std::size_t(r0)) * d_head;
                } else {
                  tela::magi2::ops::extract_moe_head_bf16(split_out.data + std::size_t(r0) * mid, x_head.data, cnt,
                                                          cfg.moe_heads, d_head, h, stream);
                }
                norm::bf16_to_f32(xh, x_head_f32.data, static_cast<std::size_t>(cnt) * d_head, stream);
                run_f32_gemm(mw_merge.router_weight + std::size_t(h) * n_exp * d_head, x_head_f32.data, logits.data,
                             cnt, n_exp, d_head, blas_ws.data, blas_ws.bytes, stream);
                kmoe::topk(logits.data, mw_merge.router_expert_bias + std::size_t(h) * n_exp, cnt,
                           router_idx_all.data + (std::size_t(hi) * std::size_t(moe_rows) + std::size_t(r0)) * top_k,
                           router_wts_all.data + (std::size_t(hi) * std::size_t(moe_rows) + std::size_t(r0)) * top_k,
                           nullptr, stream, kshape, cfg.moe_route_scale);
              }
            }
            const int p13 = lp.moe_w13_piece(h);
            const int p2 = lp.moe_w2_piece(h);
            PiecePin l13 = acquire_piece(weights_, ring, p13, measuring);
            PiecePin l2;
            if (p2 != p13) l2 = acquire_piece(weights_, ring, p2, measuring);
            const MoeHeadWeights mh = weights_.bind_moe_head(
                l, h, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : l13.ptr,
                measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : (p2 != p13 ? l2.ptr : l13.ptr));

            const bool need_w13_rot =
                (!mh.expert.w13_is_asym_w4a8 && mh.w13_convrot_groupsize == linear::convrot::k_group_size);
            const bool need_w2_rot =
                (!mh.expert.w2_is_asym_w4a8 && mh.w2_convrot_groupsize == linear::convrot::k_group_size);

            const auto head_scope = c.scope();
            const bool hoist_w13 = (moe_rows > moe_chunk) && mh.expert.w13_is_asym_w4a8;
            const bool hoist_w2 = (moe_rows > moe_chunk) && mh.expert.w2_is_asym_w4a8;
            const bool predecode_up = kmoe::predecode_int8_bf16_supported(moe_cfg_, mh.expert, sshape, true);
            const bool predecode_down = kmoe::predecode_int8_bf16_supported(moe_cfg_, mh.expert, sshape, false);
            const nn::Workspace w13_decoded =
                c.alloc_ws(predecode_up ? kmoe::predecode_int8_bf16_bytes(mh.expert, sshape, true) : 0u);
            const nn::Workspace w2_decoded =
                c.alloc_ws(predecode_down ? kmoe::predecode_int8_bf16_bytes(mh.expert, sshape, false) : 0u);
            const nn::Workspace w13_hoist = c.alloc_ws(hoist_w13 ? kmoe::asym_w4a8_up_unpacked_bytes(sshape) : 0u);
            const nn::Workspace w2_hoist = c.alloc_ws(hoist_w2 ? kmoe::asym_w4a8_down_unpacked_bytes(sshape) : 0u);
            const auto* w13_i8 = static_cast<const std::int8_t*>(w13_hoist.data);
            const auto* w2_i8 = static_cast<const std::int8_t*>(w2_hoist.data);
            if (!measuring) {
              if (hoist_w13) {
                kmoe::unpack_up_asym_w4a8(mh.expert.asym, sshape, static_cast<std::int8_t*>(w13_hoist.data), stream);
              }
              if (hoist_w2) {
                kmoe::unpack_down_asym_w4a8(mh.expert.asym, sshape, static_cast<std::int8_t*>(w2_hoist.data), stream);
              }
              if (predecode_up) {
                kmoe::predecode_int8_bf16(mh.expert, sshape, true,
                                          static_cast<std::uint16_t*>(w13_decoded.data), stream);
              }
              if (predecode_down) {
                kmoe::predecode_int8_bf16(mh.expert, sshape, false,
                                          static_cast<std::uint16_t*>(w2_decoded.data), stream);
              }
            }

            for (int r0 = 0; r0 < moe_rows; r0 += moe_chunk) {
              const int cnt = std::min(moe_chunk, moe_rows - r0);
              swork.tile_rows = smoe::tile_rows(cnt);
              const std::int32_t* h_idx =
                  measuring ? nullptr
                            : (router_idx_all.data +
                               (std::size_t(hi) * std::size_t(moe_rows) + std::size_t(r0)) * top_k);
              const float* h_wts =
                  measuring ? nullptr
                            : (router_wts_all.data +
                               (std::size_t(hi) * std::size_t(moe_rows) + std::size_t(r0)) * top_k);

              const __nv_bfloat16* xh = x_head.data;
              if (!measuring) {
                if (head_parallel) {
                  xh = mf->buf1 +
                       (std::size_t(hi) * std::size_t(mesh_rows) + std::size_t(r0)) * d_head;
                } else {
                  tela::magi2::ops::extract_moe_head_bf16(split_out.data + std::size_t(r0) * mid, x_head.data, cnt,
                                                          cfg.moe_heads, d_head, h, stream);
                }
                smoe::route(h_idx, cnt, swork, stream);
              }

              {
                const auto up_scope = c.scope();
                const __nv_bfloat16* x_up = xh;
                if (need_w13_rot) {
                  auto x_rot = c.alloc<__nv_bfloat16>(cnt, d_head);
                  if (!measuring) {
                    linear::convrot::apply_256(xh, x_rot.data, cnt, d_head, stream);
                  }
                  x_up = x_rot.data;
                }
                const std::size_t up_ws_b =
                    hoist_w13 ? kmoe::asym_w4a8_up_act_workspace_bytes(sshape, cnt)
                              : kmoe::all_quant_up_workspace_bytes(moe_cfg_, mh.expert, sshape, cnt);
                const nn::Workspace up_ws = c.alloc_ws(up_ws_b);
                if (!measuring) {
                  if (hoist_w13) {
                    kmoe::wgemm_up_asym_w4a8_preunpacked(mh.expert.asym, w13_i8, x_up, cnt, swork, act_d.data,
                                                        up_ws.data, up_ws.bytes, stream);
                  } else if (predecode_up) {
                    kmoe::wgemm_up_predecoded_int8_bf16(
                        moe_cfg_, mh.expert, static_cast<const std::uint16_t*>(w13_decoded.data), x_up, cnt,
                        swork, act_d.data, stream);
                  } else {
                    kmoe::wgemm_up_all_quant(moe_cfg_, mh.expert, x_up, cnt, swork, act_d.data, up_ws.data,
                                             up_ws.bytes, stream);
                  }
                }
              }

              {
                const auto dn_scope = c.scope();
                auto down_d = c.alloc<__nv_bfloat16>(cnt * top_k, d_head);
                auto head_out = c.alloc<__nv_bfloat16>(cnt, d_head);
                const __nv_bfloat16* act_dn = act_d.data;
                if (need_w2_rot) {
                  auto act_rot = c.alloc<__nv_bfloat16>(cnt * top_k, e_inter);
                  if (!measuring) {
                    linear::convrot::apply_256(act_d.data, act_rot.data, cnt * top_k, e_inter, stream);
                  }
                  act_dn = act_rot.data;
                }
                const std::size_t dn_ws_b =
                    hoist_w2 ? kmoe::asym_w4a8_down_act_workspace_bytes(sshape, cnt)
                             : kmoe::all_quant_down_workspace_bytes(moe_cfg_, mh.expert, sshape, cnt);
                const nn::Workspace dn_ws = c.alloc_ws(dn_ws_b);
                if (!measuring) {
                  if (hoist_w2) {
                    kmoe::wgemm_down_asym_w4a8_preunpacked(mh.expert.asym, w2_i8, act_dn, cnt, swork, down_d.data,
                                                          dn_ws.data, dn_ws.bytes, stream);
                  } else if (predecode_down) {
                    kmoe::wgemm_down_predecoded_int8_bf16(
                        moe_cfg_, mh.expert, static_cast<const std::uint16_t*>(w2_decoded.data), act_dn, cnt,
                        swork, down_d.data, stream);
                  } else {
                    kmoe::wgemm_down_all_quant(moe_cfg_, mh.expert, act_dn, cnt, swork, down_d.data, dn_ws.data,
                                               dn_ws.bytes, stream);
                  }
                  __nv_bfloat16* head_dst = head_out.data;
                  if (head_parallel) {
                    head_dst = mf->buf1 +
                               (std::size_t(hi) * std::size_t(mesh_rows) + std::size_t(r0)) * d_head;
                  }
                  smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.data), h_wts, cnt,
                                reinterpret_cast<std::uint16_t*>(head_dst), stream, sshape);
                  if (head_parallel) {
                    CUDA_CHECK(cudaEventRecord(mf->p2p_pull_done, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(mf->p2p_stream3, mf->p2p_pull_done, 0));
                    CUDA_CHECK(cudaStreamWaitEvent(mf->p2p_stream4, mf->p2p_pull_done, 0));
                    const int my_device = mf->mesh->device_of(mf->rank);
                    const int chunk_lo = r0;
                    const int chunk_hi = r0 + cnt;
                    const int global_head = mf->rank * moe_head_count + hi;
                    for (int off = 0; off < mf->mesh->size(); ++off) {
                      const int peer = (mf->rank + off) % mf->mesh->size();
                      const int peer_rows = (*mf->row_counts)[static_cast<std::size_t>(peer)];
                      const int peer_start = (*mf->row_starts)[static_cast<std::size_t>(peer)];
                      const int copy_lo = std::max(chunk_lo, peer_start);
                      const int copy_hi = std::min(chunk_hi, peer_start + peer_rows);
                      if (copy_hi <= copy_lo) continue;
                      const __nv_bfloat16* src =
                          mf->buf1 + (std::size_t(hi) * std::size_t(mesh_rows) + std::size_t(copy_lo)) * d_head;
                      __nv_bfloat16* dst = (*mf->buf3_all)[static_cast<std::size_t>(peer)] +
                                           (std::size_t(global_head) * std::size_t(peer_rows) +
                                            std::size_t(copy_lo - peer_start)) *
                                               d_head;
                      const std::size_t bytes =
                          std::size_t(copy_hi - copy_lo) * std::size_t(d_head) * sizeof(__nv_bfloat16);
                      cudaStream_t copy_stream = (off & 1) ? mf->p2p_stream4 : mf->p2p_stream3;
                      if (peer == mf->rank) {
                        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, copy_stream));
                      } else {
                        CUDA_CHECK(cudaMemcpyPeerAsync(dst, mf->mesh->device_of(peer), src, my_device, bytes,
                                                       copy_stream));
                      }
                    }
                  }
                  if (!head_parallel) {
                    tela::magi2::ops::scatter_moe_head_bf16(head_out.data,
                                                            routed_heads_ptr + std::size_t(r0) * mid, cnt,
                                                            cfg.moe_heads, d_head, h, stream);
                  }
                }
              }
            }
            if (p2 != p13) l2.release();
            l13.release();
          }
          if (!measuring && head_parallel) {
            CUDA_CHECK(cudaEventRecord(mf->p2p_output_join, mf->p2p_stream4));
            CUDA_CHECK(cudaStreamWaitEvent(mf->p2p_stream3, mf->p2p_output_join, 0));
            CUDA_CHECK(cudaEventRecord(mf->p2p_output_done, mf->p2p_stream3));
            mf->barrier->wait();
            for (int peer = 0; peer < mf->mesh->size(); ++peer) {
              CUDA_CHECK(cudaStreamWaitEvent(stream, mf->p2p_output_done_all[peer], 0));
            }
            tela::magi2::ops::unpack_head_groups_bf16(mf->buf3, routed_heads_ptr, s, cfg.moe_heads, d_head, mid,
                                                      stream);
          }
        }

        for (int r0 = 0; r0 < s; r0 += k_token_chunk) {
          const int cnt = std::min(k_token_chunk, s - r0);
          const auto merge_scope = c.scope();
          auto merge_c = c.alloc<__nv_bfloat16>(cnt, hidden);
          const __nv_bfloat16* rc =
              routed_heads_ptr ? (routed_heads_ptr + std::size_t(r0) * mid) : nullptr;
          run_linear_chunked(c, seppia_facts_, mw_merge.merge_linear, nullptr, rc, cnt, hidden, merge_c.data, sigma_dev,
                             stream);
          if (!measuring) {
            norm::add_inplace(branch_out.data + std::size_t(r0) * hidden, merge_c.data,
                              static_cast<std::size_t>(cnt) * hidden, stream);
          }
        }
        if (split_mlp) mlp_lease.release();
      }

      if (!measuring) {
        tela::magi2::ops::mhc_post(s_cur, branch_out.data, h_post.data, h_res.data, s_cur, s, hidden, stream);
      }
    }

    attn_lease.release();
  }

  if (!measuring && ring_owner && *ring_owner) {
    ring_owner->reset();
  }

  {
    const auto post_scope = c.scope();
    const bool adapter_resident = (weights_.resident_ptr(weights_.adapter_piece()) != nullptr);
    const AdapterWeights aw =
        (measuring || !adapter_resident) ? AdapterWeights{} : weights_.bind_adapters(weights_.resident_ptr(weights_.adapter_piece()));

    const AdapterWeights* paw = &aw;
    AdapterWeights streamed_aw{};
    if (!adapter_resident) {
      const Pieces& sp = weights_.stream_pieces();
      const nn::Workspace post_buf = c.alloc_ws(sp.slot_bytes);
      if (!measuring) {
        const int sidx = weights_.stream_index(weights_.adapter_piece());
        TELA_CHECK(sidx >= 0, "magi2 dit: missing adapter stream index");
        auto* post_dst = static_cast<std::byte*>(post_buf.data);
        const auto& copies = sp.copies[static_cast<std::size_t>(sidx)];
        for (const Copy& cp : copies) {
          if (cp.bytes == 0) continue;
          if (cp.file) {
            TELA_CHECK(weights_.uploader() != nullptr, "magi2 dit: missing uploader for Tier-2 PostAdapter");
            weights_.uploader()->upload_streamed(post_dst + cp.offset, cp, stream);
          } else {
            CUDA_CHECK(cudaMemcpyAsync(post_dst + cp.offset, cp.host, cp.bytes, cudaMemcpyHostToDevice, stream));
          }
        }
        streamed_aw = weights_.bind_adapters(post_dst);
        paw = &streamed_aw;
      }
    }

    if (in.sizes[0] > 0) {
      const auto sub = c.scope();
      const int chunk = std::min(in.sizes[0], k_token_chunk);
      auto norm_f32 = c.alloc<float>(chunk, mhc_dim);
      if (!measuring) {
        for (int r0 = 0; r0 < in.sizes[0]; r0 += chunk) {
          const int cnt = std::min(chunk, in.sizes[0] - r0);
          tela::magi2::ops::rms_norm_f32_out(s_cur + std::size_t(r0) * mhc_dim, nullptr, cnt, mhc_dim, k_rms_eps,
                                             norm_f32.data, stream);
          run_f32_gemm(paw->final_video_w, norm_f32.data,
                       in.video_out_f32 + std::size_t(r0) * cfg.video_in_channels, cnt, cfg.video_in_channels, mhc_dim,
                       blas_ws.data, blas_ws.bytes, stream);
        }
      }
    }
    if (in.sizes[1] > 0) {
      const auto sub = c.scope();
      const int chunk = std::min(in.sizes[1], k_token_chunk);
      auto norm_f32 = c.alloc<float>(chunk, mhc_dim);
      if (!measuring) {
        for (int r0 = 0; r0 < in.sizes[1]; r0 += chunk) {
          const int cnt = std::min(chunk, in.sizes[1] - r0);
          tela::magi2::ops::rms_norm_f32_out(s_cur + std::size_t(in.sizes[0] + r0) * mhc_dim, nullptr, cnt, mhc_dim,
                                             k_rms_eps, norm_f32.data, stream);
          run_f32_gemm(paw->final_audio_w, norm_f32.data,
                       in.audio_out_f32 + std::size_t(r0) * cfg.audio_in_channels, cnt, cfg.audio_in_channels, mhc_dim,
                       blas_ws.data, blas_ws.bytes, stream);
        }
      }
    }
  }
}

void Dit::forward(const ForwardInput& in, cudaStream_t stream) {
  TELA_CHECK(loaded_, "magi2 dit: forward called before load");
  TELA_CHECK(in.total_rows > 0 && in.valid_rows >= 0 && in.valid_rows <= in.total_rows,
             "magi2 dit: invalid sequence row counts");
  TELA_CHECK(in.sizes[0] + in.sizes[1] + in.sizes[2] == in.total_rows,
             "magi2 dit: modality sizes must sum to total_rows");

  throw_if_cancelled(cancel_flag_);
  const gpu::DeviceGuard dg(device_);
  const Config& cfg = weights_.config();
  const bool head_parallel = in.mesh_ranks > 1 && in.mesh_total_rows > 0;
  const int spark_rows = head_parallel ? in.mesh_total_rows : in.valid_rows;
  const int spark_q_heads = cfg.q_heads / std::max(1, in.mesh_ranks);
  const int spark_kv_heads = cfg.kv_heads / std::max(1, in.mesh_ranks);
  const bool use_spark =
      in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f &&
      resolve_spark_path(attn_dev_, spark_path_, spark_rows, spark_q_heads, spark_kv_heads, true).has_value();
  if (use_spark) {
    const std::array<int, 3> spark_sizes =
        (head_parallel && in.mesh != nullptr) ? in.mesh->full_sizes : in.sizes;
    const int spark_main_video_rows =
        (head_parallel && in.mesh != nullptr) ? in.mesh->full_main_video_rows : in.main_video_rows;
    ensure_spark_perm(spark_sparse_rows(spark_rows, spark_sizes, spark_main_video_rows), stream);
  }
  prepare_workspace(in.total_rows, in.valid_rows, in.sizes, use_spark, in.kv_rows, in.mesh_ranks, in.mesh_rank,
                    in.mesh_total_rows, in.dense_rows);
  lora::set_sigma(reinterpret_cast<float*>(sigma_arena_.at(0)), in.sigma, stream);

  const bool streamed = !weights_.stream_pieces().copies.empty();
  const bool want_graph =
      (!streamed && in.mesh_ranks <= 1 && stream != nullptr && cuda_graph_mode_ != plan::CudaGraph::off);

  if (want_graph) {
    const GraphKey key = make_graph_key(in, stream);
    if (graph_exec_ && graph_key_.has_value() && *graph_key_ == key) {
      CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream));
      ++graph_replays_;
      return;
    }
    clear_graph();
    const std::atomic<bool>* saved_cancel = std::exchange(cancel_flag_, nullptr);
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    try {
      nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
      execute_forward(ctx, in, nullptr, stream);
    } catch (...) {
      cancel_flag_ = saved_cancel;
      cudaGraph_t tmp = nullptr;
      (void)cudaStreamEndCapture(stream, &tmp);
      if (tmp) (void)cudaGraphDestroy(tmp);
      throw;
    }
    cancel_flag_ = saved_cancel;
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph_));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0));
    graph_key_ = key;
    ++graph_captures_;
    CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream));
    return;
  }

  if (!streamed) {
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    execute_forward(ctx, in, nullptr, stream);
    return;
  }

  const Pieces& sp = weights_.stream_pieces();
  const int slots = compute_ring_slots(weights_);
  const std::size_t need_ring = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
  TELA_CHECK(ring_arena_.capacity() >= need_ring, "magi2 dit: ring workspace undersized");

  std::unique_ptr<Ring> ring;
  try {
    ring = std::make_unique<Ring>(sp, slots, ring_arena_.at(0), stream, weights_.uploader());
    ring->prefetch();
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    execute_forward(ctx, in, &ring, stream);
    ring.reset();
  } catch (...) {
    ring.reset();
    gpu::drain_teardown(stream);
    throw;
  }
}

}  // namespace tela::models::magi2

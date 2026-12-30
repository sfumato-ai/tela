#include "models/magi2/dit.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/ring.h"
#include "gpu/seppia.h"
#include "kernels/attn/phases.h"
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
constexpr float k_rms_eps = 1e-6f;

attn::Device to_attn_device(const gpu::Facts& f) noexcept { return gpu::device(f); }

int spark_sparse_rows(int valid, std::array<int, 3> sizes) noexcept {
  return (sizes[0] >= 2 * attn::tile && sizes[0] <= valid) ? sizes[0] : valid;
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

void run_grouped_linear(nn::Ctx& c, const seppia::gpu::Facts& facts, const linear::ext::Weight& w,
                        const std::array<std::vector<lora::Factors>, 3>* loras, int num_mod,
                        const __nv_bfloat16* x, std::array<int, 3> sizes, int total_rows, int out_cols,
                        __nv_bfloat16* y, const float* sigma_dev, cudaStream_t stream) {
  const auto scope = c.scope();
  const int cols = w.is_asym_w4a8 ? w.asym.cols : w.dense.cols;
  if (num_mod == 1) {
    const std::size_t ws_b = linear::ext::workspace_bytes(facts, w, total_rows);
    const nn::Workspace ws = c.alloc_ws(ws_b);
    if (!c.is_measuring()) {
      linear::ext::multiply(facts, x, total_rows, w, y, ws.data, ws.bytes, stream);
    }
    if (loras && !(*loras)[0].empty()) {
      const std::size_t lws_b = lora::branch_scratch_bytes((*loras)[0], total_rows, cols, linear::Input::plain, false, out_cols);
      const nn::Workspace lws = c.alloc_ws(lws_b);
      if (!c.is_measuring()) {
        lora::branch((*loras)[0], linear::Input::plain, x, total_rows, cols, y, lws.data, stream, out_cols, sigma_dev);
      }
    }
    return;
  }

  int row_off = 0;
  for (int m = 0; m < 3; ++m) {
    const int nm = sizes[static_cast<std::size_t>(m)];
    if (nm > 0) {
      const auto sub_scope = c.scope();
      const linear::ext::Weight wm = slice_ext_weight(w, m * out_cols, out_cols, c.is_measuring());
      const std::size_t ws_b = linear::ext::workspace_bytes(facts, wm, nm);
      const nn::Workspace ws = c.alloc_ws(ws_b);
      const __nv_bfloat16* xm = x ? (x + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(cols)) : nullptr;
      __nv_bfloat16* ym = y ? (y + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(out_cols)) : nullptr;
      if (!c.is_measuring()) {
        linear::ext::multiply(facts, xm, nm, wm, ym, ws.data, ws.bytes, stream);
      }
      if (loras && !(*loras)[static_cast<std::size_t>(m)].empty()) {
        const auto& lf = (*loras)[static_cast<std::size_t>(m)];
        const std::size_t lws_b = lora::branch_scratch_bytes(lf, nm, cols, linear::Input::plain, false, out_cols);
        const nn::Workspace lws = c.alloc_ws(lws_b);
        if (!c.is_measuring()) {
          lora::branch(lf, linear::Input::plain, xm, nm, cols, ym, lws.data, stream, out_cols, sigma_dev);
        }
      }
    }
    row_off += nm;
  }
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

void Dit::free_vram(cudaStream_t stream) {
  const gpu::DeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  clear_graph();
  scratch_arena_.release();
  ring_arena_.release();
  lora_arena_.release();
  sigma_arena_.release();
  spark_perm_arena_.release();
  spark_perm_rows_ = 0;
  layer_loras_.assign(loaded_ ? static_cast<std::size_t>(weights_.config().num_layers) : 0u, LayerLoras{});
  weights_.release_vram();
}

void Dit::release_vram(cudaStream_t stream) noexcept {
  const gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  clear_graph();
  scratch_arena_.release();
  ring_arena_.release();
  lora_arena_.release();
  sigma_arena_.release();
  spark_perm_arena_.release();
  spark_perm_rows_ = 0;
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
  k.valid = in.valid_rows;
  k.l_video = in.sizes[0];
  k.l_audio = in.sizes[1];
  k.l_text = in.sizes[2];
  k.fps_mode = in.fps_mode;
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
                               bool spark_enabled) const {
  TELA_CHECK(loaded_, "magi2 dit: scratch_bytes called before load");
  ForwardInput dummy{};
  dummy.total_rows = total_rows;
  dummy.valid_rows = valid_rows;
  dummy.sizes = sizes;
  dummy.spark_enabled = spark_enabled;
  nn::Ctx m = nn::Ctx::measure();
  execute_forward(m, dummy, nullptr, nullptr);
  return m.total_bytes(k_align);
}

void Dit::prepare_workspace(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled) {
  TELA_CHECK(loaded_, "magi2 dit: prepare_workspace called before load");
  const gpu::DeviceGuard dg(device_);
  ensure_sigma_slot();
  const std::size_t need = scratch_bytes(total_rows, valid_rows, sizes, spark_enabled);
  if (scratch_arena_.capacity() < need) {
    clear_graph();
    scratch_arena_.resize(need);
  }
  const Pieces& sp = weights_.stream_pieces();
  if (!sp.copies.empty()) {
    int slots = 2;
    for (int l = 0; l < weights_.config().num_layers; ++l) {
      if (weights_.config().is_moe_layer(l)) {
        slots = std::max(slots, 1 + weights_.layer_pieces(l).moe_pieces_per_head);
      }
    }
    slots = std::min(slots, static_cast<int>(sp.copies.size()));
    const std::size_t ring_need = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
    if (ring_arena_.capacity() < ring_need) {
      ring_arena_.resize(ring_need);
    }
  }
}

void Dit::execute_forward(nn::Ctx& c, const ForwardInput& in, Ring* ring, cudaStream_t stream) const {
  const Config& cfg = weights_.config();
  const int s = in.total_rows;
  const int valid = in.valid_rows;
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
  auto hidden_b = c.alloc<__nv_bfloat16>(s, mhc_dim);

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
      auto tmp_f32 = c.alloc<float>(in.sizes[0], mhc_dim);
      if (!measuring) {
        run_f32_gemm(aw.video_w, in.video_rows_f32, tmp_f32.data, in.sizes[0], mhc_dim, cfg.video_in_channels,
                     blas_ws.data, blas_ws.bytes, stream);
        tela::magi2::ops::add_bias_f32_to_bf16(
            tmp_f32.data, aw.video_b, hidden_a.data + std::size_t(mod_off) * mhc_dim, in.sizes[0], mhc_dim, stream);
      }
    }
    mod_off += in.sizes[0];

    if (in.sizes[1] > 0) {
      const auto sub = c.scope();
      auto tmp_f32 = c.alloc<float>(in.sizes[1], mhc_dim);
      if (!measuring) {
        run_f32_gemm(aw.audio_w, in.audio_rows_f32, tmp_f32.data, in.sizes[1], mhc_dim, cfg.audio_in_channels,
                     blas_ws.data, blas_ws.bytes, stream);
        tela::magi2::ops::add_bias_f32_to_bf16(
            tmp_f32.data, aw.audio_b, hidden_a.data + std::size_t(mod_off) * mhc_dim, in.sizes[1], mhc_dim, stream);
      }
    }
    mod_off += in.sizes[1];

    if (in.sizes[2] > 0) {
      const auto sub = c.scope();
      auto text_f32 = c.alloc<float>(in.sizes[2], cfg.text_in_channels);
      auto tmp_f32 = c.alloc<float>(in.sizes[2], mhc_dim);
      if (!measuring) {
        norm::bf16_to_f32(in.text_rows_bf16, text_f32.data,
                          static_cast<std::size_t>(in.sizes[2]) * cfg.text_in_channels, stream);
        run_f32_gemm(aw.text_w, text_f32.data, tmp_f32.data, in.sizes[2], mhc_dim, cfg.text_in_channels,
                     blas_ws.data, blas_ws.bytes, stream);
        tela::magi2::ops::add_bias_f32_to_bf16(
            tmp_f32.data, aw.text_b, hidden_a.data + std::size_t(mod_off) * mhc_dim, in.sizes[2], mhc_dim, stream);
      }
    }
    if (!measuring) {
      tela::magi2::ops::modality_unpermute_bf16(hidden_a.data, in.inv_perm, hidden_b.data, s, s, mhc_dim, stream);
      tela::magi2::ops::overwrite_time_embed(hidden_b.data, in.raw_t_f32, s, valid, mhc_dim, stream);
      tela::magi2::ops::modality_permute_bf16(hidden_b.data, in.perm, hidden_a.data, s, s, mhc_dim, stream);
    }
    ap.release();
  }

  __nv_bfloat16* s_cur = hidden_a.data;
  __nv_bfloat16* s_nxt = hidden_b.data;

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
      auto s_norm_f32 = c.alloc<float>(s, mhc_dim);
      auto h_logits = c.alloc<float>(s, 24);
      auto h_post = c.alloc<__nv_bfloat16>(s, 4);
      auto h_res = c.alloc<__nv_bfloat16>(s, 16);
      auto inp = c.alloc<__nv_bfloat16>(s, hidden);

      if (!measuring) {
        tela::magi2::ops::rms_norm_f32_out(s_cur, nullptr, s, mhc_dim, k_rms_eps, s_norm_f32.data, stream);
        if (m_attn == 1) {
          run_f32_gemm(aw.mhc_attn_proj, s_norm_f32.data, h_logits.data, s, 24, mhc_dim, blas_ws.data, blas_ws.bytes,
                       stream);
        } else {
          int ro = 0;
          for (int m = 0; m < 3; ++m) {
            const int nm = in.sizes[static_cast<std::size_t>(m)];
            if (nm > 0) {
              run_f32_gemm(aw.mhc_attn_proj + std::size_t(m) * 24u * mhc_dim,
                           s_norm_f32.data + std::size_t(ro) * mhc_dim, h_logits.data + std::size_t(ro) * 24u, nm, 24,
                           mhc_dim, blas_ws.data, blas_ws.bytes, stream);
            }
            ro += nm;
          }
        }
        tela::magi2::ops::add_bias_f32_inplace(h_logits.data, aw.mhc_attn_bias, s, 24, stream);
        tela::magi2::ops::mhc_pre(s_cur, h_logits.data, h_post.data, h_res.data, inp.data, s, hidden, stream);
      }

      auto x_norm = c.alloc<__nv_bfloat16>(s, hidden);
      auto g_logits = c.alloc<float>(s, cfg.q_heads);
      auto branch_out = c.alloc<__nv_bfloat16>(s, hidden);

      {
        const auto norm_scope = c.scope();
        auto x_norm_f32 = c.alloc<float>(s, hidden);
        if (!measuring) {
          if (m_attn == 1) {
            norm::rms_norm(inp.data, aw.pre_norm, s, hidden, k_rms_eps, x_norm.data, stream);
          } else {
            int ro = 0;
            for (int m = 0; m < 3; ++m) {
              const int nm = in.sizes[static_cast<std::size_t>(m)];
              if (nm > 0) {
                norm::rms_norm(inp.data + std::size_t(ro) * hidden, aw.pre_norm + std::size_t(m) * hidden, nm, hidden,
                               k_rms_eps, x_norm.data + std::size_t(ro) * hidden, stream);
              }
              ro += nm;
            }
          }
          norm::bf16_to_f32(x_norm.data, x_norm_f32.data, static_cast<std::size_t>(s) * hidden, stream);
          if (m_attn == 1) {
            run_f32_gemm(aw.linear_g, x_norm_f32.data, g_logits.data, s, cfg.q_heads, hidden, blas_ws.data,
                         blas_ws.bytes, stream);
          } else {
            int ro = 0;
            for (int m = 0; m < 3; ++m) {
              const int nm = in.sizes[static_cast<std::size_t>(m)];
              if (nm > 0) {
                run_f32_gemm(aw.linear_g + std::size_t(m) * cfg.q_heads * hidden,
                             x_norm_f32.data + std::size_t(ro) * hidden,
                             g_logits.data + std::size_t(ro) * cfg.q_heads, nm, cfg.q_heads, hidden, blas_ws.data,
                             blas_ws.bytes, stream);
              }
              ro += nm;
            }
          }
        }
      }

      {
        const auto qkv_scope = c.scope();
        auto qkv = c.alloc<__nv_bfloat16>(s, qkv_rows);
        run_grouped_linear(c, seppia_facts_, aw.linear_qkv, &ll.qkv, m_attn, x_norm.data, in.sizes, s, qkv_rows,
                           qkv.data, sigma_dev, stream);

        auto q_mod = c.alloc<__nv_bfloat16>(s, q_dim);
        auto k_mod = c.alloc<__nv_bfloat16>(s, kv_dim);
        auto v_mod = c.alloc<__nv_bfloat16>(s, kv_dim);
        auto q_norm_f32 = c.alloc<float>(s, q_dim);
        auto k_norm_f32 = c.alloc<float>(s, kv_dim);
        auto q_seq_f32 = c.alloc<float>(s, q_dim);
        auto k_seq_f32 = c.alloc<float>(s, kv_dim);
        auto q_seq = c.alloc<__nv_bfloat16>(s, q_dim);
        auto k_seq = c.alloc<__nv_bfloat16>(s, kv_dim);
        auto v_seq = c.alloc<__nv_bfloat16>(s, kv_dim);
        auto attn_seq = c.alloc<__nv_bfloat16>(s, q_dim);
        auto attn_mod = c.alloc<__nv_bfloat16>(s, q_dim);
        auto attn_gated = c.alloc<__nv_bfloat16>(s, q_dim);

        const std::optional<attn::Path> active_spark =
            (in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f)
                ? resolve_spark_path(attn_dev_, spark_path_, valid, cfg.q_heads, cfg.kv_heads, true)
                : std::nullopt;
        const std::size_t aws_b =
            (valid <= 0) ? 0u
                         : (active_spark.has_value()
                                ? attn::spark_bytes(valid, cfg.q_heads, cfg.kv_heads)
                                : attn::workspace_bytes(attn_path_, valid, cfg.q_heads, valid, cfg.kv_heads));
        const nn::Workspace aws = c.alloc_ws(aws_b);

        if (!measuring) {
          tela::magi2::ops::split_qkv_bf16(qkv.data, q_mod.data, k_mod.data, v_mod.data, s, q_dim, kv_dim, stream);
          if (m_attn == 1) {
            tela::magi2::ops::rms_norm_f32_out(q_mod.data, aw.q_norm, s * cfg.q_heads, cfg.head_dim, k_rms_eps,
                                               q_norm_f32.data, stream);
            tela::magi2::ops::rms_norm_f32_out(k_mod.data, aw.k_norm, s * cfg.kv_heads, cfg.head_dim, k_rms_eps,
                                               k_norm_f32.data, stream);
          } else {
            int ro = 0;
            for (int m = 0; m < 3; ++m) {
              const int nm = in.sizes[static_cast<std::size_t>(m)];
              if (nm > 0) {
                tela::magi2::ops::rms_norm_f32_out(q_mod.data + std::size_t(ro) * q_dim,
                                                   aw.q_norm + std::size_t(m) * cfg.head_dim, nm * cfg.q_heads,
                                                   cfg.head_dim, k_rms_eps, q_norm_f32.data + std::size_t(ro) * q_dim,
                                                   stream);
                tela::magi2::ops::rms_norm_f32_out(k_mod.data + std::size_t(ro) * kv_dim,
                                                   aw.k_norm + std::size_t(m) * cfg.head_dim, nm * cfg.kv_heads,
                                                   cfg.head_dim, k_rms_eps, k_norm_f32.data + std::size_t(ro) * kv_dim,
                                                   stream);
              }
              ro += nm;
            }
          }
          tela::magi2::ops::modality_unpermute_f32(q_norm_f32.data, in.inv_perm, q_seq_f32.data, s, s, q_dim, stream);
          tela::magi2::ops::modality_unpermute_f32(k_norm_f32.data, in.inv_perm, k_seq_f32.data, s, s, kv_dim, stream);
          tela::magi2::ops::modality_unpermute_bf16(v_mod.data, in.inv_perm, v_seq.data, s, s, kv_dim, stream);
          tela::magi2::ops::apply_rope96_f32_to_bf16(q_seq_f32.data, rope.data, q_seq.data, s, cfg.q_heads,
                                                     cfg.head_dim, stream);
          tela::magi2::ops::apply_rope96_f32_to_bf16(k_seq_f32.data, rope.data, k_seq.data, s, cfg.kv_heads,
                                                     cfg.head_dim, stream);
          if (valid > 0) {
            attn::Args aa{};
            aa.q = q_seq.data;
            aa.k = k_seq.data;
            aa.v = v_seq.data;
            aa.out = attn_seq.data;
            aa.rows = valid;
            aa.kv_rows = valid;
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
              aplan.sparse_rows = spark_sparse_rows(valid, in.sizes);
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
          tela::magi2::ops::modality_permute_bf16(attn_seq.data, in.perm, attn_mod.data, s, s, q_dim, stream);
          tela::magi2::ops::mul_attn_gate(attn_mod.data, g_logits.data, attn_gated.data, s, cfg.q_heads, cfg.head_dim,
                                          stream);
        }

        run_grouped_linear(c, seppia_facts_, aw.linear_proj, &ll.proj, m_attn, attn_gated.data, in.sizes, s, hidden,
                           branch_out.data, sigma_dev, stream);
      }

      if (!measuring) {
        tela::magi2::ops::mhc_post(s_cur, branch_out.data, h_post.data, h_res.data, s_nxt, s, hidden, stream);
      }
      std::swap(s_cur, s_nxt);
    }

    {
      const auto mlp_scope = c.scope();
      auto s_norm_f32 = c.alloc<float>(s, mhc_dim);
      auto h_logits = c.alloc<float>(s, 24);
      auto h_post = c.alloc<__nv_bfloat16>(s, 4);
      auto h_res = c.alloc<__nv_bfloat16>(s, 16);
      auto inp = c.alloc<__nv_bfloat16>(s, hidden);

      if (!measuring) {
        tela::magi2::ops::rms_norm_f32_out(s_cur, nullptr, s, mhc_dim, k_rms_eps, s_norm_f32.data, stream);
        if (m_attn == 1) {
          run_f32_gemm(aw.mhc_mlp_proj, s_norm_f32.data, h_logits.data, s, 24, mhc_dim, blas_ws.data, blas_ws.bytes,
                       stream);
        } else {
          int ro = 0;
          for (int m = 0; m < 3; ++m) {
            const int nm = in.sizes[static_cast<std::size_t>(m)];
            if (nm > 0) {
              run_f32_gemm(aw.mhc_mlp_proj + std::size_t(m) * 24u * mhc_dim,
                           s_norm_f32.data + std::size_t(ro) * mhc_dim, h_logits.data + std::size_t(ro) * 24u, nm, 24,
                           mhc_dim, blas_ws.data, blas_ws.bytes, stream);
            }
            ro += nm;
          }
        }
        tela::magi2::ops::add_bias_f32_inplace(h_logits.data, aw.mhc_mlp_bias, s, 24, stream);
        tela::magi2::ops::mhc_pre(s_cur, h_logits.data, h_post.data, h_res.data, inp.data, s, hidden, stream);
      }

      if (split_mlp) attn_lease.release();

      PiecePin mlp_lease;
      if (split_mlp) mlp_lease = acquire_piece(weights_, ring, lp.mlp_piece, measuring);
      const std::byte* mlp_ptr = split_mlp ? mlp_lease.ptr : attn_lease.ptr;

      auto x_norm = c.alloc<__nv_bfloat16>(s, hidden);
      auto branch_out = c.alloc<__nv_bfloat16>(s, hidden);

      if (!cfg.is_moe_layer(l)) {
        const LayerDenseMlpWeights mw_gu = weights_.bind_layer_mlp(
            l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr,
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr);
        if (!measuring) {
          int ro = 0;
          for (int m = 0; m < 3; ++m) {
            const int nm = in.sizes[static_cast<std::size_t>(m)];
            if (nm > 0) {
              norm::rms_norm(inp.data + std::size_t(ro) * hidden, mw_gu.pre_norm + std::size_t(m) * hidden, nm, hidden,
                             k_rms_eps, x_norm.data + std::size_t(ro) * hidden, stream);
            }
            ro += nm;
          }
        }
        auto gu = c.alloc<__nv_bfloat16>(s, 2 * cfg.intermediate_size);
        auto act = c.alloc<__nv_bfloat16>(s, cfg.intermediate_size);
        run_grouped_linear(c, seppia_facts_, mw_gu.gate_up_proj, nullptr, 3, x_norm.data, in.sizes, s,
                           2 * cfg.intermediate_size, gu.data, sigma_dev, stream);
        if (!measuring) {
          tela::magi2::ops::swiglu7_bf16(gu.data, act.data, s, cfg.intermediate_size, stream);
        }
        if (split_down) {
          if (split_mlp) mlp_lease.release();
          PiecePin dn_lease = acquire_piece(weights_, ring, lp.mlp_down_piece, measuring);
          const LayerDenseMlpWeights mw_dn = weights_.bind_layer_mlp(
              l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : dn_lease.ptr,
              measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : dn_lease.ptr);
          run_grouped_linear(c, seppia_facts_, mw_dn.down_proj, nullptr, 3, act.data, in.sizes, s, hidden,
                             branch_out.data, sigma_dev, stream);
          dn_lease.release();
        } else {
          run_grouped_linear(c, seppia_facts_, mw_gu.down_proj, nullptr, 3, act.data, in.sizes, s, hidden,
                             branch_out.data, sigma_dev, stream);
          if (split_mlp) mlp_lease.release();
        }
      } else {
        const LayerDenseMlpWeights mw = weights_.bind_layer_mlp(
            l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr,
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_ptr);
        if (!measuring) {
          int ro = 0;
          for (int m = 0; m < 3; ++m) {
            const int nm = in.sizes[static_cast<std::size_t>(m)];
            if (nm > 0) {
              norm::rms_norm(inp.data + std::size_t(ro) * hidden, mw.pre_norm + std::size_t(m) * hidden, nm, hidden,
                             k_rms_eps, x_norm.data + std::size_t(ro) * hidden, stream);
            }
            ro += nm;
          }
        }

        const int mid = cfg.split_merge_intermediate;
        const int d_head = cfg.moe_d_head();
        const int n_exp = cfg.moe_experts;
        const int top_k = cfg.moe_top_k;
        const int e_inter = cfg.expert_intermediate;

        auto split_out = c.alloc<__nv_bfloat16>(s, mid);
        auto routed_heads = c.alloc<__nv_bfloat16>(s, mid);
        auto shared_out = c.alloc<__nv_bfloat16>(s, hidden);
        auto mod_out = c.alloc<__nv_bfloat16>(s, hidden);

        run_grouped_linear(c, seppia_facts_, mw.split_linear, nullptr, 1, x_norm.data, in.sizes, s, mid, split_out.data,
                           sigma_dev, stream);

        {
          const auto sh_scope = c.scope();
          auto sh_gu = c.alloc<__nv_bfloat16>(s, 2 * cfg.shared_intermediate);
          auto sh_act = c.alloc<__nv_bfloat16>(s, cfg.shared_intermediate);
          run_grouped_linear(c, seppia_facts_, mw.shared_gate_up_proj, nullptr, 1, x_norm.data, in.sizes, s,
                             2 * cfg.shared_intermediate, sh_gu.data, sigma_dev, stream);
          run_single_lora(c, ll.shared_gu, x_norm.data, s, hidden, 2 * cfg.shared_intermediate, sh_gu.data, sigma_dev,
                          stream);
          if (!measuring) tela::magi2::ops::swiglu7_bf16(sh_gu.data, sh_act.data, s, cfg.shared_intermediate, stream);
          run_grouped_linear(c, seppia_facts_, mw.shared_down_proj, nullptr, 1, sh_act.data, in.sizes, s, hidden,
                             shared_out.data, sigma_dev, stream);
          run_single_lora(c, ll.shared_dn, sh_act.data, s, cfg.shared_intermediate, hidden, shared_out.data, sigma_dev,
                          stream);
        }

        {
          const auto mod_scope = c.scope();
          auto md_gu = c.alloc<__nv_bfloat16>(s, 2 * cfg.modality_intermediate);
          auto md_act = c.alloc<__nv_bfloat16>(s, cfg.modality_intermediate);
          run_grouped_linear(c, seppia_facts_, mw.modality_gate_up_proj, &ll.mod_gu, 3, x_norm.data, in.sizes, s,
                             2 * cfg.modality_intermediate, md_gu.data, sigma_dev, stream);
          if (!measuring) tela::magi2::ops::swiglu7_bf16(md_gu.data, md_act.data, s, cfg.modality_intermediate, stream);
          run_grouped_linear(c, seppia_facts_, mw.modality_down_proj, &ll.mod_dn, 3, md_act.data, in.sizes, s, hidden,
                             mod_out.data, sigma_dev, stream);
        }

        auto router_idx_all = c.alloc<std::int32_t>(cfg.moe_heads, s * top_k);
        auto router_wts_all = c.alloc<float>(cfg.moe_heads, s * top_k);
        {
          const auto rt_scope = c.scope();
          auto x_head = c.alloc<__nv_bfloat16>(s, d_head);
          auto x_head_f32 = c.alloc<float>(s, d_head);
          auto logits = c.alloc<float>(s, n_exp);
          kmoe::Shape kshape{};
          kshape.hidden = d_head;
          kshape.inter = e_inter;
          kshape.experts = n_exp;
          kshape.top_k = top_k;
          kshape.act = kmoe::ActKind::swiglu7;

          if (!measuring) {
            for (int h = 0; h < cfg.moe_heads; ++h) {
              tela::magi2::ops::extract_moe_head_bf16(split_out.data, x_head.data, s, cfg.moe_heads, d_head, h, stream);
              norm::bf16_to_f32(x_head.data, x_head_f32.data, static_cast<std::size_t>(s) * d_head, stream);
              run_f32_gemm(mw.router_weight + std::size_t(h) * n_exp * d_head, x_head_f32.data, logits.data, s, n_exp,
                           d_head, blas_ws.data, blas_ws.bytes, stream);
              kmoe::topk(logits.data, mw.router_expert_bias + std::size_t(h) * n_exp, s,
                         router_idx_all.data + std::size_t(h) * s * top_k,
                         router_wts_all.data + std::size_t(h) * s * top_k, nullptr, stream, kshape,
                         cfg.moe_route_scale);
            }
          }
        }

        const bool skel_streamed = (weights_.resident_ptr(lp.attn_piece) == nullptr);
        const std::size_t skel_bytes = skel_streamed ? weights_.piece_bytes(lp.attn_piece) : 0u;
        const nn::Workspace skel_hold = c.alloc_ws(skel_bytes);
        if (!measuring && skel_streamed) {
          CUDA_CHECK(cudaMemcpyAsync(skel_hold.data, attn_lease.ptr, skel_bytes, cudaMemcpyDeviceToDevice, stream));
          attn_lease.release();
        }
        const std::byte* merge_base =
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000})
                      : (skel_streamed ? static_cast<const std::byte*>(skel_hold.data) : attn_lease.ptr);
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

          const int max_t = smoe::tiles_capacity(s, sshape);
          auto counts_d = c.alloc<std::int32_t>(1, n_exp);
          auto tiles_n_d = c.alloc<std::int32_t>(1, 1);
          auto tiles_d = c.alloc<smoe::TileArgs>(1, max_t);
          auto pair_tok_d = c.alloc<std::int32_t>(1, s * top_k);
          auto pair_dst_d = c.alloc<std::int32_t>(1, s * top_k);
          auto x_head = c.alloc<__nv_bfloat16>(s, d_head);
          auto x_rot = c.alloc<__nv_bfloat16>(s, d_head);
          auto act_d = c.alloc<__nv_bfloat16>(s * top_k, e_inter);
          auto act_rot = c.alloc<__nv_bfloat16>(s * top_k, e_inter);
          auto down_d = c.alloc<__nv_bfloat16>(s * top_k, d_head);
          auto head_out = c.alloc<__nv_bfloat16>(s, d_head);

          smoe::RouteWork swork{};
          swork.counts = counts_d.data;
          swork.tiles_n = tiles_n_d.data;
          swork.tiles = tiles_d.data;
          swork.pair_token = pair_tok_d.data;
          swork.pair_dst = pair_dst_d.data;
          swork.max_tiles = max_t;
          swork.tile_rows = smoe::tile_rows(s);
          swork.shape = sshape;

          for (int h = 0; h < cfg.moe_heads; ++h) {
            if (!measuring) throw_if_cancelled(cancel_flag_);
            const auto head_scope = c.scope();
            const int p13 = lp.moe_w13_piece(h);
            const int p2 = lp.moe_w2_piece(h);
            PiecePin l13 = acquire_piece(weights_, ring, p13, measuring);
            PiecePin l2;
            if (p2 != p13) l2 = acquire_piece(weights_, ring, p2, measuring);
            const MoeHeadWeights mh = weights_.bind_moe_head(
                l, h, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : l13.ptr,
                measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : (p2 != p13 ? l2.ptr : l13.ptr));

            const std::size_t up_ws_b = kmoe::all_quant_up_workspace_bytes(moe_cfg_, mh.expert, sshape, s);
            const std::size_t dn_ws_b = kmoe::all_quant_down_workspace_bytes(moe_cfg_, mh.expert, sshape, s);
            const nn::Workspace up_ws = c.alloc_ws(up_ws_b);
            const nn::Workspace dn_ws = c.alloc_ws(dn_ws_b);

            if (!measuring) {
              const std::int32_t* h_idx = router_idx_all.data + std::size_t(h) * s * top_k;
              const float* h_wts = router_wts_all.data + std::size_t(h) * s * top_k;
              tela::magi2::ops::extract_moe_head_bf16(split_out.data, x_head.data, s, cfg.moe_heads, d_head, h, stream);
              smoe::route(h_idx, s, swork, stream);

              const __nv_bfloat16* x_up = x_head.data;
              if (!mh.expert.w13_is_asym_w4a8 && mh.w13_convrot_groupsize == linear::convrot::k_group_size) {
                linear::convrot::apply_256(x_head.data, x_rot.data, s, d_head, stream);
                x_up = x_rot.data;
              }
              kmoe::wgemm_up_all_quant(moe_cfg_, mh.expert, x_up, s, swork, act_d.data, up_ws.data, up_ws.bytes, stream);

              const __nv_bfloat16* act_dn = act_d.data;
              if (!mh.expert.w2_is_asym_w4a8 && mh.w2_convrot_groupsize == linear::convrot::k_group_size) {
                linear::convrot::apply_256(act_d.data, act_rot.data, s * top_k, e_inter, stream);
                act_dn = act_rot.data;
              }
              kmoe::wgemm_down_all_quant(moe_cfg_, mh.expert, act_dn, s, swork, down_d.data, dn_ws.data, dn_ws.bytes,
                                         stream);
              smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.data), h_wts, s,
                            reinterpret_cast<std::uint16_t*>(head_out.data), stream, sshape);
              tela::magi2::ops::scatter_moe_head_bf16(head_out.data, routed_heads.data, s, cfg.moe_heads, d_head, h,
                                                      stream);
            }
            if (p2 != p13) l2.release();
            l13.release();
          }
        }

        run_grouped_linear(c, seppia_facts_, mw_merge.merge_linear, nullptr, 1, routed_heads.data, in.sizes, s, hidden,
                           branch_out.data, sigma_dev, stream);
        if (!measuring) {
          norm::add_inplace(shared_out.data, mod_out.data, static_cast<std::size_t>(s) * hidden, stream);
          norm::add_inplace(branch_out.data, shared_out.data, static_cast<std::size_t>(s) * hidden, stream);
        }
      }

      if (!measuring) {
        tela::magi2::ops::mhc_post(s_cur, branch_out.data, h_post.data, h_res.data, s_nxt, s, hidden, stream);
      }
      std::swap(s_cur, s_nxt);
    }

    attn_lease.release();
  }

  {
    const auto post_scope = c.scope();
    const bool adapter_resident = (weights_.resident_ptr(weights_.adapter_piece()) != nullptr);
    const AdapterWeights aw =
        (measuring || !adapter_resident) ? AdapterWeights{} : weights_.bind_adapters(weights_.resident_ptr(weights_.adapter_piece()));

    const AdapterWeights* paw = &aw;
    AdapterWeights streamed_aw{};
    if (!measuring && !adapter_resident) {
      const Pieces& sp = weights_.stream_pieces();
      const int sidx = weights_.stream_index(weights_.adapter_piece());
      TELA_CHECK(sidx >= 0, "magi2 dit: missing adapter stream index");
      auto post_buf = c.alloc<std::byte>(1, static_cast<int>(sp.slot_bytes));
      const auto& copies = sp.copies[static_cast<std::size_t>(sidx)];
      for (const Copy& cp : copies) {
        if (cp.bytes == 0) continue;
        if (cp.file) {
          TELA_CHECK(weights_.uploader() != nullptr, "magi2 dit: missing uploader for Tier-2 PostAdapter");
          weights_.uploader()->upload_streamed(post_buf.data + cp.offset, cp, stream);
        } else {
          CUDA_CHECK(cudaMemcpyAsync(post_buf.data + cp.offset, cp.host, cp.bytes, cudaMemcpyHostToDevice, stream));
        }
      }
      streamed_aw = weights_.bind_adapters(post_buf.data);
      paw = &streamed_aw;
    } else if (measuring && !adapter_resident) {
      (void)c.alloc_ws(weights_.stream_pieces().slot_bytes);
    }

    if (in.sizes[0] > 0) {
      const auto sub = c.scope();
      auto norm_f32 = c.alloc<float>(in.sizes[0], mhc_dim);
      if (!measuring) {
        tela::magi2::ops::rms_norm_f32_out(s_cur, nullptr, in.sizes[0], mhc_dim, k_rms_eps, norm_f32.data, stream);
        run_f32_gemm(paw->final_video_w, norm_f32.data, in.video_out_f32, in.sizes[0], cfg.video_in_channels, mhc_dim,
                     blas_ws.data, blas_ws.bytes, stream);
      }
    }
    if (in.sizes[1] > 0) {
      const auto sub = c.scope();
      auto norm_f32 = c.alloc<float>(in.sizes[1], mhc_dim);
      if (!measuring) {
        tela::magi2::ops::rms_norm_f32_out(s_cur + std::size_t(in.sizes[0]) * mhc_dim, nullptr, in.sizes[1], mhc_dim,
                                           k_rms_eps, norm_f32.data, stream);
        run_f32_gemm(paw->final_audio_w, norm_f32.data, in.audio_out_f32, in.sizes[1], cfg.audio_in_channels, mhc_dim,
                     blas_ws.data, blas_ws.bytes, stream);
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
  const bool use_spark =
      in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f &&
      resolve_spark_path(attn_dev_, spark_path_, in.valid_rows, cfg.q_heads, cfg.kv_heads, true).has_value();
  if (use_spark) {
    ensure_spark_perm(spark_sparse_rows(in.valid_rows, in.sizes), stream);
  }
  prepare_workspace(in.total_rows, in.valid_rows, in.sizes, use_spark);
  lora::set_sigma(reinterpret_cast<float*>(sigma_arena_.at(0)), in.sigma, stream);

  const bool streamed = !weights_.stream_pieces().copies.empty();
  const bool want_graph = (!streamed && stream != nullptr && cuda_graph_mode_ != plan::CudaGraph::off);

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
  int slots = 2;
  for (int l = 0; l < weights_.config().num_layers; ++l) {
    if (weights_.config().is_moe_layer(l)) {
      slots = std::max(slots, 1 + weights_.layer_pieces(l).moe_pieces_per_head);
    }
  }
  slots = std::min(slots, static_cast<int>(sp.copies.size()));
  const std::size_t need_ring = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
  TELA_CHECK(ring_arena_.capacity() >= need_ring, "magi2 dit: ring workspace undersized");

  std::unique_ptr<Ring> ring;
  try {
    ring = std::make_unique<Ring>(sp, slots, ring_arena_.at(0), stream, weights_.uploader());
    ring->prefetch();
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    execute_forward(ctx, in, ring.get(), stream);
    ring.reset();
  } catch (...) {
    ring.reset();
    gpu::drain_teardown(stream);
    throw;
  }
}

}  // namespace tela::models::magi2

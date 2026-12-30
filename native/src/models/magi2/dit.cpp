#include "models/magi2/dit.h"

#include "core/capacity.h"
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
#include "models/common/guidance.h"
#include "models/common/sampler.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"

#include <chrono>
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
constexpr std::size_t k_ring_headroom_bytes = std::size_t(1536) << 20;
constexpr int k_max_ring_slots = 10;
constexpr int k_token_chunk = 4096;
constexpr int k_moe_token_chunk = 8192;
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
    TELA_CHECK(linear::asym_w4a8::valid_bits_cols(w.asym.bits, w.asym.cols), "magi2 dit: invalid asym bits/cols");
    out.asym.rows = rows;
    if (w.asym.codes != nullptr) {
      out.asym.codes =
          w.asym.codes + static_cast<std::size_t>(row_off) * linear::asym_w4a8::packed_row_bytes(w.asym.cols, w.asym.bits);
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

int min_ring_slots(const DitWeights& weights) noexcept {
  const Pieces& sp = weights.stream_pieces();
  if (sp.copies.empty() || sp.slot_bytes == 0u) return 0;
  int slots = 2;
  for (int l = 0; l < weights.config().num_layers; ++l) {
    if (weights.config().is_moe_layer(l)) {
      slots = std::max(slots, 1 + weights.layer_pieces(l).moe_pieces_per_head);
    }
  }
  return std::min(slots, static_cast<int>(sp.copies.size()));
}

int compute_ring_slots(const DitWeights& weights, int device, std::size_t scratch_growth,
                       std::size_t ring_cap) noexcept {
  const int min_slots = min_ring_slots(weights);
  if (min_slots <= 0) return 0;
  const Pieces& sp = weights.stream_pieces();
  const int max_slots = std::min(k_max_ring_slots, static_cast<int>(sp.copies.size()));
  if (max_slots <= min_slots) return min_slots;

  const auto vinfo = cuda::try_device_vram_info(device);
  if (!vinfo.has_value()) return min_slots;
  std::size_t free_bytes = vinfo->free_bytes;
  if (const auto dev_acct = cuda::memory_ledger().inspect({admission::ResourceKind::device, device});
      dev_acct.has_value() && dev_acct->account.cap_bytes.has_value()) {
    const std::size_t ledger_used = std::max(dev_acct->account.owned_bytes, dev_acct->account.observed_used_bytes);
    const std::size_t ledger_avail = vram::sat_sub(*dev_acct->account.cap_bytes, ledger_used);
    free_bytes = std::min(free_bytes, ledger_avail);
  }
  const std::size_t avail = vram::sat_add(free_bytes, ring_cap);
  const std::size_t reserve = vram::sat_add(scratch_growth, k_ring_headroom_bytes);
  std::size_t usable_for_ring = vram::sat_sub(avail, reserve);
  if (const auto& explicit_budget = weights.options().vram_budget_bytes;
      explicit_budget.has_value() && *explicit_budget > 0u) {
    const std::size_t budget_rem = vram::sat_sub(*explicit_budget, weights.summary().vram_bytes);
    usable_for_ring = std::min(usable_for_ring, budget_rem);
  }
  const std::size_t by_vram = usable_for_ring / sp.slot_bytes;
  return static_cast<int>(
      std::clamp<std::size_t>(by_vram, static_cast<std::size_t>(min_slots), static_cast<std::size_t>(max_slots)));
}

linear::ext::Weight prepare_dense_weight(nn::Ctx& c, const linear::ext::Weight& w, int total_rows, bool force_hoist,
                                         cudaStream_t stream) {
  if (!w.is_asym_w4a8 || (!force_hoist && total_rows <= k_token_chunk)) return w;
  const std::size_t w_bytes =
      checked::mul(static_cast<std::size_t>(w.asym.rows), static_cast<std::size_t>(w.asym.cols));
  const nn::Workspace w_buf = c.alloc_ws(w_bytes);
  if (!c.is_measuring()) {
    linear::asym_w4a8::unpack_to_i8(w.asym.codes, w.asym.codebook, w.asym.s_rel,
                                    static_cast<std::int8_t*>(w_buf.data), w.asym.rows, w.asym.cols, w.asym.group_size,
                                    0, stream, w.asym.bits);
  }
  linear::ext::Weight hoisted{};
  hoisted.is_asym_w4a8 = false;
  hoisted.convrot_groupsize = w.asym.convrot_groupsize;
  hoisted.dense.data = c.is_measuring() ? reinterpret_cast<const void*>(std::uintptr_t{0x1000}) : w_buf.data;
  hoisted.dense.scales = w.asym.s_channel;
  hoisted.dense.rows = w.asym.rows;
  hoisted.dense.cols = w.asym.cols;
  hoisted.dense.format = sw::QuantFormat::int8;
  hoisted.dense.layout = sw::DenseLayout::row_major;
  hoisted.dense.global_scale = 1.0f;
  return hoisted;
}

int i8_quant_mode(const seppia::gpu::Facts& facts, const linear::ext::Weight& w, int m) noexcept {
  const linear::ext::DensePath p = linear::ext::pick_dense_path(facts, w, m);
  if (p == linear::ext::DensePath::int8_convrot) return linear::convrot::k_group_size;
  if (p == linear::ext::DensePath::int8_plain) return 0;
  return -1;
}

int pick_shared_i8_mode(int q0, int q1, int q2) noexcept {
  if (q0 >= 0 && (q0 == q1 || q0 == q2)) return q0;
  if (q1 >= 0 && q1 == q2) return q1;
  return -1;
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
  const auto hoist_scope = c.scope();
  const linear::ext::Weight eff_w = prepare_dense_weight(c, w, rows, false, stream);
  const int cols = eff_w.is_asym_w4a8 ? eff_w.asym.cols : eff_w.dense.cols;
  for (int r0 = 0; r0 < rows; r0 += k_token_chunk) {
    const int cnt = std::min(k_token_chunk, rows - r0);
    const __nv_bfloat16* xc = x ? (x + static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols)) : nullptr;
    __nv_bfloat16* yc = y ? (y + static_cast<std::size_t>(r0) * static_cast<std::size_t>(out_cols)) : nullptr;
    {
      const auto scope = c.scope();
      const std::size_t ws_b = linear::ext::workspace_bytes(facts, eff_w, cnt);
      const nn::Workspace ws = c.alloc_ws(ws_b);
      if (!c.is_measuring()) {
        linear::ext::multiply(facts, xc, cnt, eff_w, yc, ws.data, ws.bytes, stream);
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

Dit::Dit(Dit&& other) noexcept {
  other.clear_ring();
  *this = std::move(other);
}

Dit& Dit::operator=(Dit&& other) noexcept {
  if (this == &other) return *this;
  release_all();
  other.clear_ring();
  weights_ = std::move(other.weights_);
  loaded_ = std::exchange(other.loaded_, false);
  device_ = other.device_;
  profile_ = other.profile_;
  seppia_facts_ = other.seppia_facts_;
  moe_cfg_ = other.moe_cfg_;
  attn_dev_ = other.attn_dev_;
  attn_path_ = other.attn_path_;
  spark_path_ = other.spark_path_;
  cuda_graph_mode_ = other.cuda_graph_mode_;
  scratch_arena_ = std::move(other.scratch_arena_);
  ring_arena_ = std::move(other.ring_arena_);
  lora_arena_ = std::move(other.lora_arena_);
  sigma_arena_ = std::move(other.sigma_arena_);
  spark_perm_arena_ = std::move(other.spark_perm_arena_);
  spark_perm_rows_ = std::exchange(other.spark_perm_rows_, 0);
  ring_slots_ = std::exchange(other.ring_slots_, 0);
  layer_loras_ = std::move(other.layer_loras_);
  lora_generation_ = other.lora_generation_;
  graph_ = std::exchange(other.graph_, nullptr);
  graph_exec_ = std::exchange(other.graph_exec_, nullptr);
  graph_key_ = std::move(other.graph_key_);
  graph_captures_ = other.graph_captures_;
  graph_replays_ = other.graph_replays_;
  cancel_flag_ = other.cancel_flag_;
  return *this;
}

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

void Dit::clear_ring() noexcept {
  ring_.reset();
  ring_key_.reset();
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

  std::vector<LayerLoras> new_loras(static_cast<std::size_t>(cfg.num_layers));
  auto for_each_lora_slot = [&](auto&& fn) {
    for (int l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      LayerLoras& ll = new_loras[static_cast<std::size_t>(l)];
      if (cfg.attn_modalities(l) == 1) {
        fn(p + "attention.linear_qkv", ll.qkv[0]);
        fn(p + "attention.linear_proj", ll.proj[0]);
      } else {
        for (int m = 0; m < 3; ++m) {
          const std::string ms = ".m" + std::to_string(m);
          fn(p + "attention.linear_qkv" + ms, ll.qkv[static_cast<std::size_t>(m)]);
          fn(p + "attention.linear_proj" + ms, ll.proj[static_cast<std::size_t>(m)]);
        }
      }
      if (!cfg.is_moe_layer(l)) {
        for (int m = 0; m < 3; ++m) {
          const std::string ms = ".m" + std::to_string(m);
          fn(p + "mlp.gate_up_proj" + ms, ll.mm_gu[static_cast<std::size_t>(m)]);
          fn(p + "mlp.down_proj" + ms, ll.mm_dn[static_cast<std::size_t>(m)]);
        }
      } else {
        fn(p + "mlp.split_linear", ll.split);
        fn(p + "mlp.merge_linear", ll.merge);
        fn(p + "mlp.shared_gate_up_proj", ll.shared_gu);
        fn(p + "mlp.shared_down_proj", ll.shared_dn);
        for (int m = 0; m < 3; ++m) {
          const std::string ms = ".m" + std::to_string(m);
          fn(p + "mlp.modality_gate_up_proj" + ms, ll.mod_gu[static_cast<std::size_t>(m)]);
          fn(p + "mlp.modality_down_proj" + ms, ll.mod_dn[static_cast<std::size_t>(m)]);
        }
      }
    }
  };

  std::size_t bytes = 0;
  for_each_lora_slot([&](const std::string& key, std::vector<lora::Factors>&) {
    const std::size_t need = lora::factor_bytes(stack, lora::Apply::branch, key);
    if (need > 0) bytes = checked::add(checked::round_up(bytes, k_align), need);
  });

  const gpu::DeviceGuard dg(device_);
  Arena new_arena = prepare_lora_arena(bytes);
  std::size_t off = 0;
  for_each_lora_slot([&](const std::string& key, std::vector<lora::Factors>& dst) {
    const std::size_t need = lora::factor_bytes(stack, lora::Apply::branch, key);
    if (need == 0) return;
    off = checked::round_up(off, k_align);
    dst = lora::read_factors(stack, lora::Apply::branch, key, new_arena.at(off), stream);
    off = checked::add(off, need);
  });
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
  const gpu::DeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  clear_graph();
  clear_ring();
  ring_slots_ = 0;
  ring_arena_.release();
  const bool changed = weights_.rebudget(new_vram_budget_bytes, stream);
  ensure_sigma_slot();
  return changed;
}

void Dit::release_arenas() noexcept {
  clear_graph();
  clear_ring();
  ring_slots_ = 0;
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
  k.valid = in.valid_rows;
  k.main_video_rows = in.main_video_rows;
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
  k.skip_layer_mask = in.skip_layer_mask;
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

std::size_t Dit::ring_bytes() const noexcept {
  if (!loaded_) return 0u;
  const Pieces& sp = weights_.stream_pieces();
  if (sp.copies.empty() || sp.slot_bytes == 0u) return 0u;
  const int slots =
      (ring_slots_ > 0) ? ring_slots_ : compute_ring_slots(weights_, device_, 0u, ring_arena_.capacity());
  return checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
}

std::size_t Dit::workspace_growth_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes,
                                        bool spark_enabled) const {
  const std::size_t need_s = scratch_bytes(total_rows, valid_rows, sizes, spark_enabled);
  const std::size_t ds = (need_s > scratch_arena_.capacity()) ? (need_s - scratch_arena_.capacity()) : 0u;
  const Pieces& sp = weights_.stream_pieces();
  if (sp.copies.empty() || sp.slot_bytes == 0u) return ds;
  const int slots =
      (ring_slots_ > 0) ? ring_slots_ : compute_ring_slots(weights_, device_, ds, ring_arena_.capacity());
  const std::size_t need_r = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
  const std::size_t dr = (need_r > ring_arena_.capacity()) ? (need_r - ring_arena_.capacity()) : 0u;
  return checked::add(ds, dr);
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
  if (sp.copies.empty() || sp.slot_bytes == 0u) {
    clear_ring();
    ring_slots_ = 0;
    return;
  }
  const int min_slots = min_ring_slots(weights_);
  if (ring_slots_ >= min_slots &&
      ring_arena_.capacity() >= checked::mul(sp.slot_bytes, static_cast<std::size_t>(ring_slots_))) {
    return;
  }
  int slots = compute_ring_slots(weights_, device_, 0u, ring_arena_.capacity());
  const std::size_t ring_need = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
  if (ring_arena_.capacity() < ring_need) {
    clear_ring();
    while (slots > min_slots &&
           !ring_arena_.try_resize(checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots)))) {
      --slots;
    }
    const std::size_t final_need = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
    if (ring_arena_.capacity() < final_need) {
      ring_arena_.resize(final_need);
    }
  }
  ring_slots_ = slots;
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

    const bool skip_layer = !measuring && l < 64 && (((in.skip_layer_mask >> l) & std::uint64_t{1}) != 0u);
    if (skip_layer) {
      if (ring != nullptr) {
        acquire_piece(weights_, ring, lp.attn_piece, false).release();
        if (split_mlp) acquire_piece(weights_, ring, lp.mlp_piece, false).release();
        if (!cfg.is_moe_layer(l) && split_down) acquire_piece(weights_, ring, lp.mlp_down_piece, false).release();
        if (cfg.is_moe_layer(l)) {
          for (int h = 0; h < cfg.moe_heads; ++h) {
            const int p13 = lp.moe_w13_piece(h);
            const int p2 = lp.moe_w2_piece(h);
            acquire_piece(weights_, ring, p13, false).release();
            if (p2 != p13) acquire_piece(weights_, ring, p2, false).release();
          }
        }
      }
      continue;
    }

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
            const auto qkv_hoist_scope = c.scope();
            const linear::ext::Weight wm_raw =
                (m_attn == 1) ? aw.linear_qkv : slice_ext_weight(aw.linear_qkv, m * qkv_rows, qkv_rows, measuring);
            const linear::ext::Weight wm = prepare_dense_weight(c, wm_raw, nm, false, stream);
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
            const auto dense_hoist_scope = c.scope();
            const linear::ext::Weight gu_w = prepare_dense_weight(
                c,
                slice_ext_weight(mw_gu.gate_up_proj, m * 2 * cfg.intermediate_size, 2 * cfg.intermediate_size,
                                 measuring),
                nm, false, stream);
            const linear::ext::Weight dn_w =
                prepare_dense_weight(c, slice_ext_weight(mw_gu.down_proj, m * hidden, hidden, measuring), nm, false,
                                     stream);
            const std::vector<lora::Factors>& gu_lf = ll.mm_gu[static_cast<std::size_t>(m)];
            const std::vector<lora::Factors>& dn_lf = ll.mm_dn[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto gu_c = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.intermediate_size);
              auto act_c = c.alloc<__nv_bfloat16>(cnt, cfg.intermediate_size);
              const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r) * hidden) : nullptr;
              __nv_bfloat16* yc = branch_out.data ? (branch_out.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, &gu_lf, xc, cnt, 2 * cfg.intermediate_size, gu_c.data,
                                 sigma_dev, stream);
              if (!measuring) {
                tela::magi2::ops::swiglu7_bf16(gu_c.data, act_c.data, cnt, cfg.intermediate_size, stream);
              }
              run_linear_chunked(c, seppia_facts_, dn_w, &dn_lf, act_c.data, cnt, hidden, yc, sigma_dev, stream);
            }
          });
          if (split_mlp) mlp_lease.release();
        } else {
          auto act = c.alloc<__nv_bfloat16>(s, cfg.intermediate_size);
          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            const auto dense_hoist_scope = c.scope();
            const linear::ext::Weight gu_w = prepare_dense_weight(
                c,
                slice_ext_weight(mw_gu.gate_up_proj, m * 2 * cfg.intermediate_size, 2 * cfg.intermediate_size,
                                 measuring),
                nm, false, stream);
            const std::vector<lora::Factors>& gu_lf = ll.mm_gu[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto gu_c = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.intermediate_size);
              const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, &gu_lf, xc, cnt, 2 * cfg.intermediate_size, gu_c.data,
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
          run_grouped_linear(c, seppia_facts_, mw_dn.down_proj, &ll.mm_dn, 3, act.data, in.sizes, s, hidden,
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

          const int active_modalities =
              (in.sizes[0] > 0 ? 1 : 0) + (in.sizes[1] > 0 ? 1 : 0) + (in.sizes[2] > 0 ? 1 : 0);
          const linear::ext::Weight split_w = prepare_dense_weight(c, mw.split_linear, s, true, stream);
          const linear::ext::Weight sh_gu_w = prepare_dense_weight(c, mw.shared_gate_up_proj, s, true, stream);
          const linear::ext::Weight sh_dn_w =
              prepare_dense_weight(c, mw.shared_down_proj, s, active_modalities > 1, stream);

          for_each_modality(in.sizes, [&](int m, int ro, int nm) {
            const auto mod_hoist_scope = c.scope();
            const linear::ext::Weight md_gu_w = prepare_dense_weight(
                c,
                slice_ext_weight(mw.modality_gate_up_proj, m * 2 * cfg.modality_intermediate,
                                 2 * cfg.modality_intermediate, measuring),
                nm, true, stream);
            const linear::ext::Weight md_dn_w =
                prepare_dense_weight(c, slice_ext_weight(mw.modality_down_proj, m * hidden, hidden, measuring), nm,
                                     false, stream);
            const std::vector<lora::Factors>& gu_lf = ll.mod_gu[static_cast<std::size_t>(m)];
            const std::vector<lora::Factors>& dn_lf = ll.mod_dn[static_cast<std::size_t>(m)];

            for (int r0 = 0; r0 < nm; r0 += k_token_chunk) {
              const int cnt = std::min(k_token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              const __nv_bfloat16* xc = x_norm.data ? (x_norm.data + std::size_t(r) * hidden) : nullptr;
              __nv_bfloat16* yc = branch_out.data ? (branch_out.data + std::size_t(r) * hidden) : nullptr;
              __nv_bfloat16* sc = split_out.data ? (split_out.data + std::size_t(r) * mid) : nullptr;

              const int q_split = i8_quant_mode(seppia_facts_, split_w, cnt);
              const int q_sh = i8_quant_mode(seppia_facts_, sh_gu_w, cnt);
              const int q_md = i8_quant_mode(seppia_facts_, md_gu_w, cnt);
              const int shared_q = pick_shared_i8_mode(q_split, q_sh, q_md);
              const nn::Workspace xq_ws =
                  c.alloc_ws(shared_q >= 0 ? linear::int8::coded_bytes(linear::Input::plain, cnt, hidden) : 0u);
              linear::Coded x_coded{};
              if (!measuring && shared_q >= 0) {
                x_coded = linear::ext::quantize_i8(xc, cnt, hidden, shared_q, xq_ws.data, xq_ws.bytes, stream);
              }

              auto run_x_proj = [&](const linear::ext::Weight& w_eff, int q_mode,
                                    const std::vector<lora::Factors>* lf, int out_cols, __nv_bfloat16* dst) {
                if (shared_q >= 0 && q_mode == shared_q) {
                  if (!measuring) linear::ext::multiply_i8(x_coded, w_eff, dst, stream);
                  if (lf && !lf->empty()) run_single_lora(c, *lf, xc, cnt, hidden, out_cols, dst, sigma_dev, stream);
                } else {
                  run_linear_chunked(c, seppia_facts_, w_eff, lf, xc, cnt, out_cols, dst, sigma_dev, stream);
                }
              };

              run_x_proj(split_w, q_split, &ll.split, mid, sc);

              {
                const auto sh_scope = c.scope();
                auto sh_gu = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.shared_intermediate);
                auto sh_act = c.alloc<__nv_bfloat16>(cnt, cfg.shared_intermediate);
                run_x_proj(sh_gu_w, q_sh, &ll.shared_gu, 2 * cfg.shared_intermediate, sh_gu.data);
                if (!measuring) {
                  tela::magi2::ops::swiglu7_bf16(sh_gu.data, sh_act.data, cnt, cfg.shared_intermediate, stream);
                }
                run_linear_chunked(c, seppia_facts_, sh_dn_w, &ll.shared_dn, sh_act.data, cnt, hidden, yc, sigma_dev,
                                   stream);
              }

              {
                const auto mod_scope = c.scope();
                auto md_gu = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.modality_intermediate);
                auto md_act = c.alloc<__nv_bfloat16>(cnt, cfg.modality_intermediate);
                auto md_out = c.alloc<__nv_bfloat16>(cnt, hidden);
                run_x_proj(md_gu_w, q_md, &gu_lf, 2 * cfg.modality_intermediate, md_gu.data);
                if (!measuring) {
                  tela::magi2::ops::swiglu7_bf16(md_gu.data, md_act.data, cnt, cfg.modality_intermediate, stream);
                }
                run_linear_chunked(c, seppia_facts_, md_dn_w, &dn_lf, md_act.data, cnt, hidden, md_out.data, sigma_dev,
                                   stream);
                if (!measuring) {
                  norm::add_inplace(yc, md_out.data, static_cast<std::size_t>(cnt) * hidden, stream);
                }
              }
            }
          });
        }

        auto routed_heads = c.alloc<__nv_bfloat16>(s, mid);
        auto router_idx_all = c.alloc<std::int32_t>(cfg.moe_heads, s * top_k);
        auto router_wts_all = c.alloc<float>(cfg.moe_heads, s * top_k);
        {
          const auto rt_scope = c.scope();
          const int rt_chunk = std::min(s, k_moe_token_chunk);
          auto x_head = c.alloc<__nv_bfloat16>(rt_chunk, d_head);
          auto x_head_f32 = c.alloc<float>(rt_chunk, d_head);
          auto logits = c.alloc<float>(rt_chunk, n_exp);
          kmoe::Shape kshape{};
          kshape.hidden = d_head;
          kshape.inter = e_inter;
          kshape.experts = n_exp;
          kshape.top_k = top_k;
          kshape.act = kmoe::ActKind::swiglu7;

          if (!measuring) {
            for (int h = 0; h < cfg.moe_heads; ++h) {
              for (int r0 = 0; r0 < s; r0 += rt_chunk) {
                const int cnt = std::min(rt_chunk, s - r0);
                tela::magi2::ops::extract_moe_head_bf16(split_out.data + std::size_t(r0) * mid, x_head.data, cnt,
                                                        cfg.moe_heads, d_head, h, stream);
                norm::bf16_to_f32(x_head.data, x_head_f32.data, static_cast<std::size_t>(cnt) * d_head, stream);
                run_f32_gemm(mw.router_weight + std::size_t(h) * n_exp * d_head, x_head_f32.data, logits.data, cnt,
                             n_exp, d_head, blas_ws.data, blas_ws.bytes, stream);
                kmoe::topk(logits.data, mw.router_expert_bias + std::size_t(h) * n_exp, cnt,
                           router_idx_all.data + (std::size_t(h) * s + std::size_t(r0)) * top_k,
                           router_wts_all.data + (std::size_t(h) * s + std::size_t(r0)) * top_k, nullptr, stream,
                           kshape, cfg.moe_route_scale);
              }
            }
          }
        }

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

          const int moe_chunk = std::min(s, k_moe_token_chunk);
          const int max_t = smoe::tiles_capacity(moe_chunk, sshape);
          auto counts_d = c.alloc<std::int32_t>(1, n_exp);
          auto tiles_n_d = c.alloc<std::int32_t>(1, 1);
          auto tiles_d = c.alloc<smoe::TileArgs>(1, max_t);
          auto pair_tok_d = c.alloc<std::int32_t>(1, moe_chunk * top_k);
          auto pair_dst_d = c.alloc<std::int32_t>(1, moe_chunk * top_k);
          auto x_head = c.alloc<__nv_bfloat16>(moe_chunk, d_head);
          auto act_d = c.alloc<__nv_bfloat16>(moe_chunk * top_k, e_inter);

          smoe::RouteWork swork{};
          swork.counts = counts_d.data;
          swork.tiles_n = tiles_n_d.data;
          swork.tiles = tiles_d.data;
          swork.pair_token = pair_tok_d.data;
          swork.pair_dst = pair_dst_d.data;
          swork.max_tiles = max_t;
          swork.shape = sshape;

          for (int h = 0; h < cfg.moe_heads; ++h) {
            if (!measuring) throw_if_cancelled(cancel_flag_);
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
            const bool hoist_w13 = (s > moe_chunk) && mh.expert.w13_is_asym_w4a8;
            const bool hoist_w2 = (s > moe_chunk) && mh.expert.w2_is_asym_w4a8;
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
            }

            for (int r0 = 0; r0 < s; r0 += moe_chunk) {
              const int cnt = std::min(moe_chunk, s - r0);
              swork.tile_rows = smoe::tile_rows(cnt);
              const std::int32_t* h_idx =
                  measuring ? nullptr : (router_idx_all.data + (std::size_t(h) * s + std::size_t(r0)) * top_k);
              const float* h_wts =
                  measuring ? nullptr : (router_wts_all.data + (std::size_t(h) * s + std::size_t(r0)) * top_k);

              if (!measuring) {
                tela::magi2::ops::extract_moe_head_bf16(split_out.data + std::size_t(r0) * mid, x_head.data, cnt,
                                                        cfg.moe_heads, d_head, h, stream);
                smoe::route(h_idx, cnt, swork, stream);
              }

              {
                const auto up_scope = c.scope();
                const __nv_bfloat16* x_up = x_head.data;
                if (need_w13_rot) {
                  auto x_rot = c.alloc<__nv_bfloat16>(cnt, d_head);
                  if (!measuring) {
                    linear::convrot::apply_256(x_head.data, x_rot.data, cnt, d_head, stream);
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
                  } else {
                    kmoe::wgemm_down_all_quant(moe_cfg_, mh.expert, act_dn, cnt, swork, down_d.data, dn_ws.data,
                                               dn_ws.bytes, stream);
                  }
                  smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.data), h_wts, cnt,
                                reinterpret_cast<std::uint16_t*>(head_out.data), stream, sshape);
                  tela::magi2::ops::scatter_moe_head_bf16(head_out.data, routed_heads.data + std::size_t(r0) * mid, cnt,
                                                          cfg.moe_heads, d_head, h, stream);
                }
              }
            }
            if (p2 != p13) l2.release();
            l13.release();
          }
        }

        {
          const auto merge_hoist_scope = c.scope();
          const linear::ext::Weight merge_w = prepare_dense_weight(c, mw_merge.merge_linear, s, false, stream);
          for (int r0 = 0; r0 < s; r0 += k_token_chunk) {
            const int cnt = std::min(k_token_chunk, s - r0);
            const auto merge_scope = c.scope();
            auto merge_c = c.alloc<__nv_bfloat16>(cnt, hidden);
            const __nv_bfloat16* rc = routed_heads.data ? (routed_heads.data + std::size_t(r0) * mid) : nullptr;
            run_linear_chunked(c, seppia_facts_, merge_w, &ll.merge, rc, cnt, hidden, merge_c.data, sigma_dev, stream);
            if (!measuring) {
              norm::add_inplace(branch_out.data + std::size_t(r0) * hidden, merge_c.data,
                                static_cast<std::size_t>(cnt) * hidden, stream);
            }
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
  const bool use_spark =
      in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f &&
      resolve_spark_path(attn_dev_, spark_path_, in.valid_rows, cfg.q_heads, cfg.kv_heads, true).has_value();
  if (use_spark) {
    ensure_spark_perm(spark_sparse_rows(in.valid_rows, in.sizes, in.main_video_rows), stream);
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
  const int slots = (ring_slots_ > 0) ? ring_slots_ : min_ring_slots(weights_);
  const std::size_t need_ring = checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots));
  TELA_CHECK(ring_arena_.capacity() >= need_ring, "magi2 dit: ring workspace undersized");

  RingKey rkey{};
  rkey.pieces_ptr = reinterpret_cast<std::uintptr_t>(&sp);
  rkey.arena_ptr = reinterpret_cast<std::uintptr_t>(ring_arena_.at(0));
  rkey.slots = slots;
  rkey.slot_bytes = sp.slot_bytes;
  rkey.piece_count = sp.copies.size();
  rkey.tier_layout_hash = weights_.tier_layout_hash();
  rkey.uploader_ptr = reinterpret_cast<std::uintptr_t>(weights_.uploader());
  rkey.stream_ptr = reinterpret_cast<std::uintptr_t>(stream);
  try {
    if (ring_ && ring_key_.has_value() && *ring_key_ == rkey) {
      ring_->reset(stream);
    } else {
      clear_ring();
      ring_ = std::make_unique<Ring>(sp, slots, ring_arena_.at(0), stream, weights_.uploader());
      ring_key_ = rkey;
    }
    ring_->prefetch();
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    execute_forward(ctx, in, ring_.get(), stream);
  } catch (...) {
    clear_ring();
    gpu::drain_teardown(stream);
    throw;
  }
}

namespace {

model::Sampler to_common_sampler(SamplerKind k) noexcept {
  switch (k) {
    case SamplerKind::euler: return model::Sampler::euler;
    case SamplerKind::res_2s: return model::Sampler::res_2s;
    case SamplerKind::dpmpp_2m: return model::Sampler::dpmpp_2m;
  }
  return model::Sampler::euler;
}

model::GuidanceConfig to_common_guidance(const GuidanceSpec& g) noexcept {
  model::GuidanceConfig out{};
  switch (g.mode) {
    case GuidanceMode::linear: out.mode = model::CfgMode::linear; break;
    case GuidanceMode::zero_star: out.mode = model::CfgMode::zero_star; break;
    case GuidanceMode::apg: out.mode = model::CfgMode::apg; break;
  }
  out.zero_star_init_zero = g.zero_star_init_zero;
  out.apg_eta = g.apg_eta;
  out.apg_norm_threshold = g.apg_norm_threshold;
  out.apg_momentum = g.apg_momentum;
  out.tcfg = g.tcfg;
  out.cfg_norm_strength = g.cfg_norm_strength;
  out.cfg_norm_pre = g.cfg_norm_pre;
  out.slg_block_mask = g.slg_block_mask;
  out.slg_scale = g.slg_scale;
  out.slg_start = g.slg_start;
  out.slg_end = g.slg_end;
  out.slg_rescale = g.slg_rescale;
  return out;
}

}  // namespace

void run_sampling_loop(const SamplingRequest& req, Arena& scratch_arena,
                       FunctionRef<void(const VelocityEval&)> eval_velocity,
                       FunctionRef<void(int step, int steps, double step_ms)> on_step, cudaStream_t stream) {
  TELA_CHECK(static_cast<bool>(eval_velocity), "magi2 sampler: eval_velocity callback is null");
  TELA_CHECK(req.sched.video_ts.size() >= 2u && req.sched.audio_ts.size() == req.sched.video_ts.size(),
             "magi2 sampler: invalid dual-shift schedule");
  const std::size_t vid_elems =
      (req.vid_channels > 0 && req.vid_spatial > 0)
          ? checked::mul(static_cast<std::size_t>(req.vid_channels), req.vid_spatial)
          : 0u;
  const std::size_t aud_elems =
      (req.aud_channels > 0 && req.aud_spatial > 0)
          ? checked::mul(static_cast<std::size_t>(req.aud_channels), req.aud_spatial)
          : 0u;
  TELA_CHECK(vid_elems > 0u && req.d_vid != nullptr, "magi2 sampler: video latent buffer required");
  if (aud_elems > 0u) TELA_CHECK(req.d_aud != nullptr, "magi2 sampler: audio latent buffer required");
  if (req.d_mask_vid != nullptr) TELA_CHECK(req.d_clean_vid != nullptr, "magi2 sampler: video mask requires clean");
  if (req.d_mask_aud != nullptr) TELA_CHECK(req.d_clean_aud != nullptr, "magi2 sampler: audio mask requires clean");

  const model::Sampler sampler = to_common_sampler(req.sampler);
  const model::GuidanceConfig gcfg = to_common_guidance(req.guidance);
  const int steps = static_cast<int>(req.sched.video_ts.size()) - 1;
  const bool need_cfg = req.cfg_scale > 1.0f;
  const bool need_slg = req.guidance.has_slg();
  const bool need_uncond = need_cfg;
  const bool need_saved = (need_cfg && gcfg.cfg_norm_strength > 0.0f) || need_slg;
  const bool need_apg_mom = need_cfg && gcfg.mode == model::CfgMode::apg && gcfg.apg_momentum != 0.0f;
  const bool need_hist = model::history_count(sampler) > 0;
  const bool need_sub = model::stage_count(sampler) > 1;
  const bool need_g_scratch = need_cfg || need_slg;

  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> std::size_t {
    off = checked::round_up(off, 256u);
    const std::size_t cur = off;
    off = checked::add(off, bytes);
    return cur;
  };
  const std::size_t vb = vid_elems * sizeof(float);
  const std::size_t ab = aud_elems * sizeof(float);
  const std::size_t o_x0_v = take(vb);
  const std::size_t o_x0_a = take(ab);
  const std::size_t o_uncond_v = need_uncond ? take(vb) : 0u;
  const std::size_t o_uncond_a = need_uncond ? take(ab) : 0u;
  const std::size_t o_slg_v = need_slg ? take(vb) : 0u;
  const std::size_t o_slg_a = need_slg ? take(ab) : 0u;
  const std::size_t o_saved_v = need_saved ? take(vb) : 0u;
  const std::size_t o_saved_a = need_saved ? take(ab) : 0u;
  const std::size_t o_mom_v = need_apg_mom ? take(vb) : 0u;
  const std::size_t o_mom_a = need_apg_mom ? take(ab) : 0u;
  const std::size_t o_prev_v = need_hist ? take(vb) : 0u;
  const std::size_t o_prev_a = need_hist ? take(ab) : 0u;
  const std::size_t o_mid_x_v = need_sub ? take(vb) : 0u;
  const std::size_t o_mid_x_a = need_sub ? take(ab) : 0u;
  const std::size_t o_mid_d_v = need_sub ? take(vb) : 0u;
  const std::size_t o_mid_d_a = need_sub ? take(ab) : 0u;
  const std::size_t o_g_scratch_v = need_g_scratch ? take(model::guidance::k_scratch_bytes) : 0u;
  const std::size_t o_g_scratch_a = need_g_scratch ? take(model::guidance::k_scratch_bytes) : 0u;

  const std::size_t total_scratch = checked::round_up(off, 256u);
  if (scratch_arena.capacity() < total_scratch) scratch_arena.resize(total_scratch);

  auto ptr_f32 = [&](std::size_t at, std::size_t bytes) -> float* {
    return bytes > 0u ? reinterpret_cast<float*>(scratch_arena.at(at)) : nullptr;
  };
  auto* d_x0_v = ptr_f32(o_x0_v, vb);
  auto* d_x0_a = ptr_f32(o_x0_a, ab);
  auto* d_uncond_v = need_uncond ? ptr_f32(o_uncond_v, vb) : nullptr;
  auto* d_uncond_a = need_uncond ? ptr_f32(o_uncond_a, ab) : nullptr;
  auto* d_slg_v = need_slg ? ptr_f32(o_slg_v, vb) : nullptr;
  auto* d_slg_a = need_slg ? ptr_f32(o_slg_a, ab) : nullptr;
  auto* d_saved_v = need_saved ? ptr_f32(o_saved_v, vb) : nullptr;
  auto* d_saved_a = need_saved ? ptr_f32(o_saved_a, ab) : nullptr;
  auto* d_prev_v = need_hist ? ptr_f32(o_prev_v, vb) : nullptr;
  auto* d_prev_a = need_hist ? ptr_f32(o_prev_a, ab) : nullptr;
  auto* d_mid_x_v = need_sub ? ptr_f32(o_mid_x_v, vb) : nullptr;
  auto* d_mid_x_a = need_sub ? ptr_f32(o_mid_x_a, ab) : nullptr;
  auto* d_mid_d_v = need_sub ? ptr_f32(o_mid_d_v, vb) : nullptr;
  auto* d_mid_d_a = need_sub ? ptr_f32(o_mid_d_a, ab) : nullptr;

  model::guidance::Workspace ws_v{};
  model::guidance::Workspace ws_a{};
  if (need_g_scratch) {
    ws_v.scratch = reinterpret_cast<double*>(scratch_arena.at(o_g_scratch_v));
    ws_a.scratch = reinterpret_cast<double*>(scratch_arena.at(o_g_scratch_a));
  }
  if (need_apg_mom) {
    ws_v.apg_momentum = ptr_f32(o_mom_v, vb);
    ws_a.apg_momentum = ptr_f32(o_mom_a, ab);
  }

  const bool video_active_for_guidance = !req.video_all_locked && vid_elems > 0u;
  const bool audio_active_for_guidance = !req.audio_all_locked && aud_elems > 0u;
  const std::array<model::guidance::StreamLayout, 1> vid_stream = {{
      {.offset = 0u,
       .count = vid_elems,
       .channels = req.vid_channels,
       .spatial = req.vid_spatial,
       .channels_last = false},
  }};
  const std::array<model::guidance::StreamLayout, 1> aud_stream = {{
      {.offset = 0u,
       .count = aud_elems,
       .channels = req.aud_channels,
       .spatial = req.aud_spatial,
       .channels_last = true},
  }};

  auto rehold_locked = [&](float* v_buf, float* a_buf) {
    if (req.d_mask_vid != nullptr && v_buf != nullptr) {
      model::steps::mask_output(req.d_clean_vid, req.d_mask_vid, v_buf, vid_elems, stream);
    }
    if (req.d_mask_aud != nullptr && a_buf != nullptr && aud_elems > 0u) {
      model::steps::mask_output(req.d_clean_aud, req.d_mask_aud, a_buf, aud_elems, stream);
    }
  };

  if (req.mix_initial_latent) {
    if (req.d_init_vid != nullptr && !req.video_all_locked) {
      const float s0_v = req.sched.video_ts[0];
      model::steps::linear(req.d_vid, req.d_init_vid, nullptr, nullptr, nullptr, vid_elems,
                           {.c_x = s0_v, .w0 = 1.0f - s0_v}, stream);
    }
    if (req.d_init_aud != nullptr && aud_elems > 0u && !req.audio_all_locked) {
      const float s0_a = req.sched.audio_ts[0];
      model::steps::linear(req.d_aud, req.d_init_aud, nullptr, nullptr, nullptr, aud_elems,
                           {.c_x = s0_a, .w0 = 1.0f - s0_a}, stream);
    }
  }
  rehold_locked(req.d_vid, req.d_aud);

  auto eval_branch_x0 = [&](const float* x_v, const float* x_a, float sigma_v, float sigma_a, EvalBranch branch,
                            std::uint64_t skip_mask, float* out_v, float* out_a) {
    const VelocityEval ev{
        .x_vid = x_v,
        .x_aud = x_a,
        .v_vid_out = out_v,
        .v_aud_out = out_a,
        .sigma_v = sigma_v,
        .sigma_a = sigma_a,
        .branch = branch,
        .skip_layer_mask = skip_mask,
    };
    eval_velocity(ev);
    model::steps::velocity_to_x0(x_v, out_v, req.d_clean_vid, req.d_mask_vid, vid_elems, sigma_v, stream);
    if (aud_elems > 0u) {
      model::steps::velocity_to_x0(x_a, out_a, req.d_clean_aud, req.d_mask_aud, aud_elems, sigma_a, stream);
    }
  };

  auto eval_x0 = [&](const float* x_v, const float* x_a, float sigma_v, float sigma_a, bool first_eval,
                     float* out_v, float* out_a) {
    const bool slg_on = req.guidance.slg_active(sigma_v, req.video_shift);
    const EvalPassKind pass = pick_eval_pass(req.cfg_scale, slg_on);
    switch (pass) {
      case EvalPassKind::cond_only:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::cond, 0u, out_v, out_a);
        break;
      case EvalPassKind::cond_and_uncond:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::cond, 0u, out_v, out_a);
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::uncond, 0u, d_uncond_v, d_uncond_a);
        if (video_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_v, out_v, d_uncond_v, d_saved_v, req.cfg_scale, first_eval,
                                              vid_stream, ws_v, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_a, out_a, d_uncond_a, d_saved_a, req.cfg_scale, first_eval,
                                              aud_stream, ws_a, stream);
        }
        rehold_locked(out_v, out_a);
        break;
      case EvalPassKind::cond_and_slg:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::cond, 0u, out_v, out_a);
        if (video_active_for_guidance) {
          CUDA_CHECK(cudaMemcpyAsync(d_saved_v, out_v, vb, cudaMemcpyDeviceToDevice, stream));
        }
        if (audio_active_for_guidance) {
          CUDA_CHECK(cudaMemcpyAsync(d_saved_a, out_a, ab, cudaMemcpyDeviceToDevice, stream));
        }
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::slg, req.guidance.slg_block_mask, d_slg_v, d_slg_a);
        if (video_active_for_guidance) {
          model::guidance::slg_combine(d_saved_v, d_slg_v, out_v, gcfg.slg_scale, gcfg.slg_rescale, 0u, vid_elems,
                                       ws_v.scratch, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::slg_combine(d_saved_a, d_slg_a, out_a, gcfg.slg_scale, gcfg.slg_rescale, 0u, aud_elems,
                                       ws_a.scratch, stream);
        }
        rehold_locked(out_v, out_a);
        break;
      case EvalPassKind::cond_uncond_slg:
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::cond, 0u, out_v, out_a);
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::uncond, 0u, d_uncond_v, d_uncond_a);
        if (video_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_v, out_v, d_uncond_v, d_saved_v, req.cfg_scale, first_eval,
                                              vid_stream, ws_v, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::apply_cfg_pipeline(gcfg, x_a, out_a, d_uncond_a, d_saved_a, req.cfg_scale, first_eval,
                                              aud_stream, ws_a, stream);
        }
        eval_branch_x0(x_v, x_a, sigma_v, sigma_a, EvalBranch::slg, req.guidance.slg_block_mask, d_slg_v, d_slg_a);
        if (video_active_for_guidance) {
          model::guidance::slg_combine(d_saved_v, d_slg_v, out_v, gcfg.slg_scale, gcfg.slg_rescale, 0u, vid_elems,
                                       ws_v.scratch, stream);
        }
        if (audio_active_for_guidance) {
          model::guidance::slg_combine(d_saved_a, d_slg_a, out_a, gcfg.slg_scale, gcfg.slg_rescale, 0u, aud_elems,
                                       ws_a.scratch, stream);
        }
        rehold_locked(out_v, out_a);
        break;
    }
  };

  bool has_hist = false;
  bool first_eval = true;
  for (int step = 0; step < steps; ++step) {
    throw_if_cancelled(req.cancel_flag);
    const auto ts0 = std::chrono::steady_clock::now();

    const float sv = req.sched.video_ts[static_cast<std::size_t>(step)];
    const float sa = req.sched.audio_ts[static_cast<std::size_t>(step)];
    eval_x0(req.d_vid, req.d_aud, sv, sa, first_eval, d_x0_v, d_x0_a);
    first_eval = false;

    const bool sub_v = model::has_substep(sampler, req.sched.video_ts, step);
    const bool sub_a = (aud_elems > 0u) && model::has_substep(sampler, req.sched.audio_ts, step);
    if (sub_v || sub_a) {
      const float sm_v = sub_v ? model::substep_sigma(sampler, req.sched.video_ts, step) : sv;
      const float sm_a = sub_a ? model::substep_sigma(sampler, req.sched.audio_ts, step) : sa;
      CUDA_CHECK(cudaMemcpyAsync(d_mid_x_v, req.d_vid, vb, cudaMemcpyDeviceToDevice, stream));
      if (sub_v) {
        const model::StepCoeffs sc_v = model::substep_coeffs(sampler, req.sched.video_ts, step);
        model::steps::linear(d_mid_x_v, d_x0_v, nullptr, nullptr, nullptr, vid_elems, sc_v, stream);
      }
      if (aud_elems > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(d_mid_x_a, req.d_aud, ab, cudaMemcpyDeviceToDevice, stream));
        if (sub_a) {
          const model::StepCoeffs sc_a = model::substep_coeffs(sampler, req.sched.audio_ts, step);
          model::steps::linear(d_mid_x_a, d_x0_a, nullptr, nullptr, nullptr, aud_elems, sc_a, stream);
        }
      }
      rehold_locked(d_mid_x_v, d_mid_x_a);

      eval_x0(d_mid_x_v, d_mid_x_a, sm_v, sm_a, false, d_mid_d_v, d_mid_d_a);

      const model::StepCoeffs cv = model::step_coeffs(sampler, req.sched.video_ts, step, req.video_shift);
      model::steps::linear(req.d_vid, sub_v ? d_mid_d_v : d_x0_v, sub_v ? d_x0_v : nullptr, nullptr, nullptr,
                           vid_elems, cv, stream);
      if (aud_elems > 0u) {
        const model::StepCoeffs ca = model::step_coeffs(sampler, req.sched.audio_ts, step, req.audio_shift);
        model::steps::linear(req.d_aud, sub_a ? d_mid_d_a : d_x0_a, sub_a ? d_x0_a : nullptr, nullptr, nullptr,
                             aud_elems, ca, stream);
      }
    } else {
      const model::StepCoeffs cv = model::step_coeffs(sampler, req.sched.video_ts, step, req.video_shift);
      model::steps::linear(req.d_vid, d_x0_v, has_hist ? d_prev_v : nullptr, nullptr, nullptr, vid_elems, cv, stream);
      if (aud_elems > 0u) {
        const model::StepCoeffs ca = model::step_coeffs(sampler, req.sched.audio_ts, step, req.audio_shift);
        model::steps::linear(req.d_aud, d_x0_a, has_hist ? d_prev_a : nullptr, nullptr, nullptr, aud_elems, ca, stream);
      }
    }

    rehold_locked(req.d_vid, req.d_aud);

    if (need_hist && step + 1 < steps) {
      CUDA_CHECK(cudaMemcpyAsync(d_prev_v, d_x0_v, vb, cudaMemcpyDeviceToDevice, stream));
      if (aud_elems > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(d_prev_a, d_x0_a, ab, cudaMemcpyDeviceToDevice, stream));
      }
      has_hist = true;
    }

    if (on_step) {
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
      on_step(step, steps, ms);
    }
  }
}

}  // namespace tela::models::magi2

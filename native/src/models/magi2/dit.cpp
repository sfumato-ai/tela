#include "models/magi2/dit.h"
#include "models/magi2/hessian_capture.h"

#include "core/blas.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/scope_guard.h"
#include "gpu/seppia.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/reblock.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "models/common/graph.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "nn/ctx.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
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
constexpr float k_rms_eps = 1e-6f;
static_assert(sizeof(smoe::TileArgs) == k_moe_tile_args_bytes, "TileArgs size mismatch");

struct ReuseStepInfo {
  int eff_main_video = 0;
  int eff_main_audio = 0;
  int rbegin = 0;
  int reusable = 0;
  bool has_ref_gap = false;
  bool reuse_bound = false;
  plan::Settings reuse_cfg{};
  int reuse_eff_max = 0;
  bool reuse_step_active = false;
};

ReuseStepInfo resolve_reuse_step(const ForwardInput& in, const Config& cfg) noexcept {
  ReuseStepInfo r{};
  r.eff_main_video = (in.main_video_rows > 0) ? std::min(in.main_video_rows, in.sizes[0]) : in.sizes[0];
  r.eff_main_audio = (in.main_audio_rows > 0) ? std::min(in.main_audio_rows, in.sizes[1]) : in.sizes[1];
  r.rbegin = r.eff_main_video + r.eff_main_audio;
  r.reusable = in.valid_rows - r.rbegin;
  r.has_ref_gap = (r.eff_main_video < in.sizes[0]) || (r.eff_main_audio < in.sizes[1]);
  r.reuse_bound =
      (in.plan_settings != nullptr && in.plan_layout != nullptr && in.plan_resources != nullptr &&
       in.plan_resources->cache != nullptr && in.plan_state != nullptr && in.valid_rows == in.total_rows &&
       r.rbegin > 0 && r.reusable > 0 && in.plan_layout->rows == in.total_rows &&
       in.plan_layout->reusable_begin == r.rbegin);
  if (r.reuse_bound) {
    r.reuse_cfg = reuse_only_settings(*in.plan_settings);
    r.reuse_eff_max = std::min(plan::reuse_max_blocks(r.reuse_cfg, *in.plan_layout, cfg.num_layers),
                               in.plan_resources->cache->blocks());
    r.reuse_step_active = (r.reuse_eff_max > 0);
  }
  return r;
}

void note_magi2_graph_bypass(const char* reason) {
  static std::atomic<std::uint64_t> seen_epoch{0};
  perf::state().note_once(seen_epoch, "magi2_graph_bypass", reason);
}

void note_magi2_w2_hoist_off() {
  static std::atomic<std::uint64_t> seen_epoch{0};
  perf::state().note_once(seen_epoch, "magi2_w2_hoist_off", "tight_vram");
}

attn::Device to_attn_device(const gpu::Facts& f) noexcept { return gpu::device(f); }

int spark_sparse_rows(int valid, std::array<int, 3> sizes, int main_video_rows = 0) noexcept {
  const int v = (main_video_rows > 0) ? std::min(main_video_rows, sizes[0]) : sizes[0];
  return (v >= 2 * attn::tile && v <= valid) ? v : valid;
}

std::array<int, 3> resolve_spark_grid(std::array<int, 3> video_grid, int sparse_rows) noexcept {
  if (video_grid[0] > 0 && video_grid[1] > 0 && video_grid[2] > 0 &&
      std::int64_t(video_grid[0]) * video_grid[1] <= std::numeric_limits<std::int32_t>::max() &&
      std::int64_t(video_grid[0]) * video_grid[1] * video_grid[2] == sparse_rows) {
    return video_grid;
  }
  return {1, 1, sparse_rows};
}

struct SparkPermLayout {
  std::size_t q_bytes = 0;
  std::size_t k_bytes = 0;
  std::size_t k_off = 0;
  std::size_t s_off = 0;
  std::size_t s_bytes = 0;
  std::size_t total_bytes = 0;
  bool has_samples = false;
};

SparkPermLayout spark_perm_layout(int q_heads, int kv_heads, int rows) {
  SparkPermLayout out{};
  if (rows <= 0) return out;
  const std::size_t q_elems = checked::mul(static_cast<std::size_t>(q_heads), static_cast<std::size_t>(rows));
  const std::size_t k_elems = checked::mul(static_cast<std::size_t>(kv_heads), static_cast<std::size_t>(rows));
  out.q_bytes = checked::mul(q_elems, sizeof(std::int32_t));
  out.k_bytes = checked::mul(k_elems, sizeof(std::int32_t));
  out.k_off = checked::round_up(out.q_bytes, k_align);
  out.s_off = checked::add(out.k_off, checked::round_up(out.k_bytes, k_align));
  out.has_samples = (rows >= attn::k_spark_min_sparse_rows);
  out.s_bytes = out.has_samples ? checked::mul(static_cast<std::size_t>(rows / attn::tile), sizeof(std::int32_t)) : 0u;
  out.total_bytes = out.has_samples ? checked::add(out.s_off, checked::round_up(out.s_bytes, k_align)) : out.s_off;
  return out;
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
      if (w.asym.s_rel != nullptr) {
        out.asym.s_rel =
            w.asym.s_rel + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.asym.cols / w.asym.group_size);
      }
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

struct MhcPreSpec {
  const float* proj_w = nullptr;
  const float* bias = nullptr;
  const float* pre_norm = nullptr;
  const float* linear_g = nullptr;
  float* g_logits = nullptr;
  // Safe aliasing with inp: each chunk runs mhc_post (reads) before mhc_pre (writes inp).
  const __nv_bfloat16* post_branch_in = nullptr;
  int m_attn = 1;
  int pre_norm_modalities = 1;
  int q_heads = 0;
  int mhc_chunk = 0;
  int sms = 0;
  tela::magi2::ops::CacheHint cache_x = tela::magi2::ops::CacheHint::stream;
};

struct MhcChunk {
  int rows = 0;
  tela::magi2::ops::CacheHint cache_x = tela::magi2::ops::CacheHint::stream;
};

MhcChunk pick_mhc_l2_chunk(int total_rows, int mhc_dim, std::size_t l2_bytes) noexcept {
  if (total_rows <= 0) return {};
  constexpr int k_mhc_max_chunk = 65536;
  const std::size_t row_bytes = static_cast<std::size_t>(mhc_dim) * sizeof(__nv_bfloat16);
  if (row_bytes > 0u) {
    const std::size_t budget = (l2_bytes * 5u) / 6u;
    const std::size_t aligned_u = (budget / row_bytes) & ~std::size_t{63};
    if (aligned_u >= 256u) {
      const int clamped = static_cast<int>(std::min<std::size_t>(aligned_u, 4096u));
      return {std::min(total_rows, clamped), tela::magi2::ops::CacheHint::l2};
    }
  }
  return {std::min(total_rows, k_mhc_max_chunk), tela::magi2::ops::CacheHint::stream};
}

void run_mhc_pre_chunked(nn::Ctx& c, __nv_bfloat16* s_cur, std::array<int, 3> sizes, int s, int hidden, int mhc_dim,
                         __nv_bfloat16* h_post, __nv_bfloat16* h_res, __nv_bfloat16* inp, const MhcPreSpec& spec,
                         cudaStream_t stream) {
  const auto scope = c.scope();
  const int chunk = std::min(s, std::max(1, spec.mhc_chunk));
  auto h_logits = c.alloc<float>(chunk, 24);
  std::size_t split_ws_bytes = tela::magi2::ops::skinny_proj_workspace_bytes(chunk, mhc_dim, 24, spec.sms, true);
  if (spec.linear_g != nullptr && spec.q_heads > 0) {
    split_ws_bytes = std::max(
        split_ws_bytes, tela::magi2::ops::skinny_proj_workspace_bytes(chunk, hidden, spec.q_heads, spec.sms, false));
  }
  const nn::Workspace split_ws = (split_ws_bytes > 0) ? c.alloc_ws(split_ws_bytes) : nn::Workspace{};
  if (c.is_measuring()) return;

  auto run_strip = [&](const float* pw, const float* pn, const float* lg, int ro, int nm) {
    for (int r0 = 0; r0 < nm; r0 += chunk) {
      const int cnt = std::min(chunk, nm - r0);
      const int r = ro + r0;
      __nv_bfloat16* sc = s_cur + std::size_t(r) * mhc_dim;
      __nv_bfloat16* hp = h_post + std::size_t(r) * 4u;
      __nv_bfloat16* hr = h_res + std::size_t(r) * 16u;
      __nv_bfloat16* xc = inp + std::size_t(r) * hidden;
      if (spec.post_branch_in != nullptr) {
        tela::magi2::ops::mhc_post(sc, spec.post_branch_in + std::size_t(r) * hidden, hp, hr, sc, cnt, hidden, stream);
      }
      tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(sc, pw, spec.bias, h_logits.data, cnt, mhc_dim, 24, k_rms_eps,
                                                         stream, spec.cache_x, split_ws.data, split_ws.bytes);
      if (pn != nullptr) {
        tela::magi2::ops::mhc_pre_rms_norm(sc, h_logits.data, pn, k_rms_eps, hp, hr, xc, cnt, hidden, stream);
      } else {
        tela::magi2::ops::mhc_pre(sc, h_logits.data, hp, hr, xc, cnt, hidden, stream);
      }
      if (lg != nullptr) {
        tela::magi2::ops::bf16_skinny_proj_to_f32(xc, lg, nullptr,
                                                  spec.g_logits + std::size_t(r) * std::size_t(spec.q_heads), cnt,
                                                  hidden, spec.q_heads, stream, tela::magi2::ops::CacheHint::stream,
                                                  split_ws.data, split_ws.bytes);
      }
    }
  };

  const bool split_by_mod = (spec.m_attn > 1) || (spec.pre_norm != nullptr && spec.pre_norm_modalities > 1);
  if (!split_by_mod) {
    run_strip(spec.proj_w, spec.pre_norm, spec.linear_g, 0, s);
  } else {
    for_each_modality(sizes, [&](int m, int ro, int nm) {
      const float* pw = spec.proj_w + (spec.m_attn > 1 ? std::size_t(m) * 24u * mhc_dim : 0u);
      const float* pn =
          spec.pre_norm ? (spec.pre_norm + (spec.pre_norm_modalities > 1 ? std::size_t(m) * hidden : 0u)) : nullptr;
      const float* lg =
          spec.linear_g ? (spec.linear_g + (spec.m_attn > 1 ? std::size_t(m) * spec.q_heads * hidden : 0u)) : nullptr;
      run_strip(pw, pn, lg, ro, nm);
    });
  }
}

linear::ext::Weight prepare_dense_weight(nn::Ctx& c, const linear::ext::Weight& w, int total_rows, int token_chunk,
                                         bool force_hoist, cudaStream_t stream) {
  if (!w.is_asym_w4a8 || (!force_hoist && total_rows <= token_chunk)) return w;
  const std::size_t w_bytes =
      checked::mul(static_cast<std::size_t>(w.asym.rows), static_cast<std::size_t>(w.asym.cols));
  const nn::Workspace w_buf = c.alloc_ws(w_bytes);
  if (!c.is_measuring()) {
    if (w.asym.is_sym_int4) {
      linear::asym_w4a8::unpack_sym_i4_to_i8(w.asym.codes, static_cast<std::int8_t*>(w_buf.data), w.asym.rows,
                                             w.asym.cols, stream);
    } else {
      linear::asym_w4a8::unpack_to_i8(w.asym.codes, w.asym.codebook, w.asym.s_rel,
                                      static_cast<std::int8_t*>(w_buf.data), w.asym.rows, w.asym.cols,
                                      w.asym.group_size, 0, stream, w.asym.bits);
    }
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
  return (p == linear::ext::DensePath::int8_convrot) ? linear::convrot::k_group_size : -1;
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
                        __nv_bfloat16* y, const float* sigma_dev, cudaStream_t stream, int token_chunk) {
  const auto hoist_scope = c.scope();
  const linear::ext::Weight eff_w = prepare_dense_weight(c, w, rows, token_chunk, false, stream);
  const int cols = eff_w.is_asym_w4a8 ? eff_w.asym.cols : eff_w.dense.cols;
  for (int r0 = 0; r0 < rows; r0 += token_chunk) {
    const int cnt = std::min(token_chunk, rows - r0);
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
                        __nv_bfloat16* y, const float* sigma_dev, cudaStream_t stream, int token_chunk) {
  const int cols = w.is_asym_w4a8 ? w.asym.cols : w.dense.cols;
  if (num_mod == 1) {
    const std::vector<lora::Factors>* lf = loras ? &(*loras)[0] : nullptr;
    run_linear_chunked(c, facts, w, lf, x, total_rows, out_cols, y, sigma_dev, stream, token_chunk);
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
      run_linear_chunked(c, facts, wm, lf, xm, nm, out_cols, ym, sigma_dev, stream, token_chunk);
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
  has_layout_ = std::exchange(other.has_layout_, false);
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
  active_perm_arena_ = std::move(other.active_perm_arena_);
  spark_perm_rows_ = std::exchange(other.spark_perm_rows_, 0);
  spark_perm_grid_ = std::exchange(other.spark_perm_grid_, std::array<int, 3>{});
  spark_key_perm_off_ = std::exchange(other.spark_key_perm_off_, 0u);
  spark_samples_off_ = std::exchange(other.spark_samples_off_, 0u);
  active_perm_rows_ = std::exchange(other.active_perm_rows_, 0);
  ring_slots_ = std::exchange(other.ring_slots_, 0);
  moe_token_chunk_ = std::exchange(other.moe_token_chunk_, k_min_moe_token_chunk);
  allow_w2_hoist_ = std::exchange(other.allow_w2_hoist_, true);
  layer_loras_ = std::move(other.layer_loras_);
  lora_generation_ = other.lora_generation_;
  graph_exec_ = std::exchange(other.graph_exec_, nullptr);
  graph_key_ = std::move(other.graph_key_);
  graph_captures_ = other.graph_captures_;
  graph_replays_ = other.graph_replays_;
  cancel_flag_ = other.cancel_flag_;
  return *this;
}

void Dit::clear_graph() noexcept {
  if (graph_exec_) {
    const gpu::NothrowDeviceGuard dg(device_);
    (void)cudaGraphExecDestroy(graph_exec_);
    graph_exec_ = nullptr;
    model::detail::trim_graph_mem_pool();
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

void Dit::ensure_spark_perm(int sparse_rows, std::array<int, 3> video_grid, cudaStream_t stream) {
  if (sparse_rows <= 0) return;
  const std::array<int, 3> eff_grid = resolve_spark_grid(video_grid, sparse_rows);
  if (spark_perm_rows_ == sparse_rows && spark_perm_grid_ == eff_grid && spark_perm_arena_.capacity() > 0) return;
  clear_graph();
  const int q_heads = weights_.config().q_heads;
  const SparkPermLayout layout = spark_perm_layout(q_heads, weights_.config().kv_heads, sparse_rows);
  const gpu::DeviceGuard dg(device_);
  if (spark_perm_arena_.capacity() < layout.total_bytes) {
    spark_perm_arena_.resize(layout.total_bytes);
  }
  if (layout.has_samples) {
    const std::vector<std::int32_t> samples = attn::hilbert_samples(eff_grid);
    TELA_CHECK(samples.size() * sizeof(std::int32_t) == layout.s_bytes, "magi2 dit: spark sample count mismatch");
    CUDA_CHECK(cudaMemcpyAsync(spark_perm_arena_.at(layout.s_off), samples.data(), layout.s_bytes,
                               cudaMemcpyHostToDevice, stream));
  } else {
    const std::size_t q_elems = layout.q_bytes / sizeof(std::int32_t);
    std::vector<std::int32_t> host_perm(q_elems);
    for (int h = 0; h < q_heads; ++h) {
      std::int32_t* dst = host_perm.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(sparse_rows);
      for (int t = 0; t < sparse_rows; ++t) dst[t] = t;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(spark_perm_arena_.at(0), host_perm.data(), layout.q_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(spark_perm_arena_.at(layout.k_off), host_perm.data(), layout.k_bytes,
                               cudaMemcpyHostToDevice, stream));
  }
  gpu::sync_setup(stream);
  spark_perm_rows_ = sparse_rows;
  spark_perm_grid_ = eff_grid;
  spark_key_perm_off_ = layout.k_off;
  spark_samples_off_ = layout.has_samples ? layout.s_off : 0u;
}

void Dit::ensure_active_perm(int active_rows, cudaStream_t stream) {
  if (active_rows <= 0) return;
  if (active_perm_rows_ >= active_rows && active_perm_arena_.capacity() > 0) return;
  clear_graph();
  const std::size_t bytes = checked::mul(static_cast<std::size_t>(active_rows), sizeof(std::int32_t));
  const gpu::DeviceGuard dg(device_);
  if (active_perm_arena_.capacity() < bytes) {
    active_perm_arena_.resize(checked::round_up(bytes, k_align));
  }
  std::vector<std::int32_t> host_perm(static_cast<std::size_t>(active_rows));
  for (int i = 0; i < active_rows; ++i) host_perm[static_cast<std::size_t>(i)] = i;
  CUDA_CHECK(cudaMemcpyAsync(active_perm_arena_.at(0), host_perm.data(), bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  active_perm_rows_ = active_rows;
}

namespace {

template <class Fn>
void visit_lora_slots(const Config& cfg, Fn&& fn) {
  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    if (cfg.attn_modalities(l) == 1) {
      fn(l, p + "attention.linear_qkv", [](auto& ll) -> auto& { return ll.qkv[0]; });
      fn(l, p + "attention.linear_proj", [](auto& ll) -> auto& { return ll.proj[0]; });
    } else {
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        fn(l, p + "attention.linear_qkv" + ms, [m](auto& ll) -> auto& { return ll.qkv[static_cast<std::size_t>(m)]; });
        fn(l, p + "attention.linear_proj" + ms, [m](auto& ll) -> auto& { return ll.proj[static_cast<std::size_t>(m)]; });
      }
    }
    if (!cfg.is_moe_layer(l)) {
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        fn(l, p + "mlp.gate_up_proj" + ms, [m](auto& ll) -> auto& { return ll.mm_gu[static_cast<std::size_t>(m)]; });
        fn(l, p + "mlp.down_proj" + ms, [m](auto& ll) -> auto& { return ll.mm_dn[static_cast<std::size_t>(m)]; });
      }
    } else {
      fn(l, p + "mlp.split_linear", [](auto& ll) -> auto& { return ll.split; });
      fn(l, p + "mlp.merge_linear", [](auto& ll) -> auto& { return ll.merge; });
      fn(l, p + "mlp.shared_gate_up_proj", [](auto& ll) -> auto& { return ll.shared_gu; });
      fn(l, p + "mlp.shared_down_proj", [](auto& ll) -> auto& { return ll.shared_dn; });
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        fn(l, p + "mlp.modality_gate_up_proj" + ms, [m](auto& ll) -> auto& { return ll.mod_gu[static_cast<std::size_t>(m)]; });
        fn(l, p + "mlp.modality_down_proj" + ms, [m](auto& ll) -> auto& { return ll.mod_dn[static_cast<std::size_t>(m)]; });
      }
    }
  }
}

std::size_t lora_stack_bytes(const Config& cfg, const lora::Stack& stack) {
  std::size_t bytes = 0;
  visit_lora_slots(cfg, [&](int, const std::string& key, auto&&) {
    const std::size_t need = lora::factor_bytes(stack, lora::Apply::branch, key);
    if (need > 0u) bytes = checked::add(checked::round_up(bytes, k_align), need);
  });
  return checked::round_up(bytes, k_align);
}

}  // namespace

void Dit::prepare_layout(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
                         const gpu::Profile& profile, std::span<const lora::File> loras) {
  release_all();
  device_ = opts.device;
  profile_ = profile;
  seppia_facts_ = gpu::to_seppia_facts(profile.facts);
  moe_cfg_ = gpu::to_moe_config(profile.facts);
  attn_dev_ = to_attn_device(profile.facts);
  attn_path_ = profile.precision.dense;
  spark_path_ = profile.precision.sparse;
  try {
    weights_ = DitWeights::prepare_layout(checkpoint_path, opts);
    layer_loras_.assign(static_cast<std::size_t>(weights_.config().num_layers), LayerLoras{});
    has_layout_ = true;
    set_planned_loras(loras);
  } catch (...) {
    release_all();
    throw;
  }
}

void Dit::set_planned_loras(std::span<const lora::File> files) {
  if (!has_layout_ || files.empty()) {
    planned_lora_bytes_ = 0u;
    return;
  }
  const Config& cfg = weights_.config();
  std::vector<lora::File> branch_files(files.begin(), files.end());
  for (lora::File& f : branch_files) f.apply = lora::Apply::branch;
  const lora::Stack stack = lora::open(branch_files, lora_linears(cfg), lora_key_ops());
  planned_lora_bytes_ = lora_stack_bytes(cfg, stack);
}

void Dit::realize_plan(const VramPlan& vp, const WeightBudgetConfig& budget, cudaStream_t stream,
                       std::span<const lora::File> loras) {
  TELA_CHECK(has_layout_, "magi2 dit: realize_plan requires a prepared layout");
  ScopeGuard rollback([&] { park_unpinned(stream); });
  loaded_ = true;
  if (!loras.empty()) set_loras(loras, stream);
  weights_.realize(vp.weight_vram_target, budget, stream);
  ensure_sigma_slot();
  moe_token_chunk_ = vp.moe_token_chunk;
  ring_slots_ = vp.ring_slots;
  allow_w2_hoist_ = vp.allow_w2_hoist;
  rollback.dismiss();
}

void Dit::load(const std::filesystem::path& checkpoint_path, const WeightLoadOptions& opts,
               const gpu::Profile& profile, cudaStream_t stream, const WorkloadShape* workload,
               std::span<const lora::File> loras) {
  prepare_layout(checkpoint_path, opts, profile, loras);
  if (workload != nullptr) {
    const VramPlan vp = make_vram_plan(*workload, 0u, 0u, opts.budget);
    TELA_CHECK(vp.fits, format_vram_budget_error(VramBudgetFailure{
                            .required_bytes = vp.min_required_bytes,
                            .usable_bytes = vram::usable_bytes(device_, 0u, opts.budget.vram_cap_bytes, 0),
                            .cap_bytes = opts.budget.vram_cap_bytes,
                        }));
    realize_plan(vp, opts.budget, stream, loras);
    return;
  }
  try {
    loaded_ = true;
    if (!loras.empty()) set_loras(loras, stream);
    const std::size_t target =
        opts.budget.allow_resident_weights ? vram::usable_bytes(device_, 0, opts.budget.vram_cap_bytes, 0) : 0u;
    weights_.realize(target, opts.budget, stream);
    ensure_sigma_slot();
  } catch (...) {
    release_all();
    throw;
  }
}

void Dit::set_loras(std::span<const lora::File> files, cudaStream_t stream) {
  TELA_CHECK(loaded_, "magi2 dit: set_loras called before load");
  clear_graph();
  const Config& cfg = weights_.config();
  if (files.empty()) {
    const gpu::DeviceGuard dg(device_);
    lora_arena_.release();
    planned_lora_bytes_ = 0u;
    layer_loras_.assign(static_cast<std::size_t>(cfg.num_layers), LayerLoras{});
    ++lora_generation_;
    return;
  }

  std::vector<lora::File> branch_files(files.begin(), files.end());
  for (lora::File& f : branch_files) f.apply = lora::Apply::branch;
  const std::vector<lora::Linear> linears = lora_linears(cfg);
  const lora::Stack stack = lora::open(branch_files, linears, lora_key_ops());

  std::vector<LayerLoras> new_loras(static_cast<std::size_t>(cfg.num_layers));
  const std::size_t bytes = lora_stack_bytes(cfg, stack);

  const gpu::DeviceGuard dg(device_);
  Arena new_arena = prepare_lora_arena(bytes);
  std::size_t off = 0;
  visit_lora_slots(cfg, [&](int l, const std::string& key, auto&& pick) {
    const std::size_t need = lora::factor_bytes(stack, lora::Apply::branch, key);
    if (need == 0u) return;
    off = checked::round_up(off, k_align);
    pick(new_loras[static_cast<std::size_t>(l)]) =
        lora::read_factors(stack, lora::Apply::branch, key, new_arena.at(off), stream);
    off = checked::add(off, need);
  });
  gpu::sync_setup(stream);

  lora_arena_ = std::move(new_arena);
  planned_lora_bytes_ = lora_arena_.capacity();
  layer_loras_ = std::move(new_loras);
  ++lora_generation_;
}

void Dit::set_cuda_graph(plan::CudaGraph mode) noexcept {
  if (cuda_graph_mode_ != mode) {
    clear_graph();
    cuda_graph_mode_ = mode;
  }
}

bool Dit::rebudget(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream) {
  TELA_CHECK(has_layout_, "magi2 dit: rebudget called before load");
  const gpu::DeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  clear_graph();
  clear_ring();
  if (weights_.uploader() != nullptr) weights_.uploader()->clear_ra_slots();
  ring_slots_ = 0;
  moe_token_chunk_ = k_min_moe_token_chunk;
  allow_w2_hoist_ = true;
  ring_arena_.release();
  ScopeGuard rollback([&] { park_unpinned(stream); });
  const bool changed = weights_.rebudget(weight_vram_target, budget, stream);
  loaded_ = true;
  ensure_sigma_slot();
  rollback.dismiss();
  return changed;
}

void Dit::release_phase_scratch(cudaStream_t stream) noexcept {
  const gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  clear_graph();
  clear_ring();
  if (weights_.uploader() != nullptr) weights_.uploader()->clear_ra_slots();
  ring_slots_ = 0;
  moe_token_chunk_ = k_min_moe_token_chunk;
  allow_w2_hoist_ = true;
  scratch_arena_.release();
  ring_arena_.release();
  spark_perm_arena_.release();
  active_perm_arena_.release();
  spark_perm_rows_ = 0;
  spark_perm_grid_ = {};
  spark_key_perm_off_ = 0u;
  spark_samples_off_ = 0u;
  active_perm_rows_ = 0;
}

void Dit::release_arenas() noexcept {
  clear_graph();
  clear_ring();
  if (weights_.uploader() != nullptr) weights_.uploader()->clear_ra_slots();
  ring_slots_ = 0;
  moe_token_chunk_ = k_min_moe_token_chunk;
  allow_w2_hoist_ = true;
  scratch_arena_.release();
  ring_arena_.release();
  lora_arena_.release();
  sigma_arena_.release();
  spark_perm_arena_.release();
  active_perm_arena_.release();
  spark_perm_rows_ = 0;
  spark_perm_grid_ = {};
  spark_key_perm_off_ = 0u;
  spark_samples_off_ = 0u;
  active_perm_rows_ = 0;
}

void Dit::park_unpinned(cudaStream_t stream) noexcept {
  const gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  release_arenas();
  layer_loras_.assign(has_layout_ ? static_cast<std::size_t>(weights_.config().num_layers) : 0u, LayerLoras{});
  weights_.release_vram();
  loaded_ = false;
}

void Dit::release_vram(cudaStream_t stream) noexcept {
  const gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  release_arenas();
  weights_.release_all();
  layer_loras_.clear();
  planned_lora_bytes_ = 0u;
  has_layout_ = false;
  loaded_ = false;
}

void Dit::release_all() noexcept { release_vram(nullptr); }

std::size_t Dit::vram_bytes() const noexcept {
  return weights_.vram_mapped_bytes() + scratch_arena_.capacity() + ring_arena_.capacity() + lora_arena_.capacity() +
         sigma_arena_.capacity() + spark_perm_arena_.capacity() + active_perm_arena_.capacity();
}

std::size_t Dit::fixed_vram_bytes() const noexcept {
  return std::max<std::size_t>(sigma_arena_.capacity(), k_align) +
         std::max<std::size_t>(lora_arena_.capacity(), planned_lora_bytes_);
}

std::size_t Dit::phase_scratch_bytes() const noexcept {
  return scratch_arena_.capacity() + ring_arena_.capacity() + spark_perm_arena_.capacity() +
         active_perm_arena_.capacity();
}

std::size_t Dit::moe_bytes_per_token() const noexcept {
  if (!loaded_ && !has_layout_) return 0u;
  const Config& cfg = weights_.config();
  bool has_moe = false;
  for (int l = 0; l < cfg.num_layers; ++l) {
    if (cfg.is_moe_layer(l)) {
      has_moe = true;
      break;
    }
  }
  if (!has_moe) return 0u;
  const QuantSummary& qs = weights_.quant_summary();
  const bool w2_asym =
      (qs.moe_w2_format == WeightFormat::asym_w4a8_int8 || qs.moe_w2_format == WeightFormat::w3a8_int8);
  const bool has_non_asym_convrot = (!w2_asym && qs.convrot_groupsize == linear::convrot::k_group_size);
  return moe_scratch_bytes_per_token(cfg, has_non_asym_convrot);
}

std::size_t Dit::base_scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled,
                                    int qkv_chunk, const ScratchConfig& scratch) const {
  ScratchConfig min_cfg = scratch;
  min_cfg.moe_chunk = k_min_moe_token_chunk;
  const std::size_t s_min = measure_scratch_bytes(total_rows, valid_rows, sizes, spark_enabled, qkv_chunk, min_cfg);
  const std::size_t moe_min =
      moe_bytes_per_token() * static_cast<std::size_t>(std::min(std::max(0, total_rows), k_min_moe_token_chunk));
  return vram::sat_sub(s_min, moe_min);
}

std::size_t Dit::planned_perm_bytes(int total_rows, bool spark_enabled, bool reuse_active) const {
  if ((!loaded_ && !has_layout_) || total_rows <= 0) return 0u;
  std::size_t total = 0u;
  if (spark_enabled) {
    total = checked::add(
        total, spark_perm_layout(weights_.config().q_heads, weights_.config().kv_heads, total_rows).total_bytes);
  }
  if (reuse_active) {
    const std::size_t active_b = checked::mul(static_cast<std::size_t>(total_rows), sizeof(std::int32_t));
    total = checked::add(total, checked::round_up(active_b, k_align));
  }
  return total;
}

void Dit::populate_scratch_plan_input(VramPlanInput& pin, const WorkloadShape& wl, ResidencyMode mode,
                                      bool capturing_hessian) const {
  auto measure_base = [&](ResidencyMode res, bool allow_hoist) -> std::size_t {
    ScratchConfig sc{};
    sc.reuse_tail_rows = wl.reuse_tail_rows;
    sc.residency = res;
    sc.allow_w2_hoist = allow_hoist;
    sc.capturing_hessian = capturing_hessian;
    std::size_t b = base_scratch_bytes(wl.total_rows, wl.valid_rows, wl.sizes, wl.spark_enabled, wl.qkv_chunk, sc);
    if (wl.uncond_total_rows > 0) {
      ScratchConfig usc = sc;
      usc.reuse_tail_rows = 0;
      b = std::max(b, base_scratch_bytes(wl.uncond_total_rows, wl.uncond_total_rows, wl.uncond_sizes, wl.spark_enabled,
                                         wl.qkv_chunk, usc));
    }
    return b;
  };
  if (mode == ResidencyMode::live) {
    pin.base_dit_scratch_bytes = measure_base(ResidencyMode::live, true);
    pin.compact_base_dit_scratch_bytes =
        capturing_hessian ? pin.base_dit_scratch_bytes : measure_base(ResidencyMode::live, false);
    pin.streamed_base_dit_scratch_bytes = 0u;
    pin.compact_streamed_base_dit_scratch_bytes = 0u;
  } else {
    pin.base_dit_scratch_bytes = measure_base(ResidencyMode::all_resident, true);
    pin.streamed_base_dit_scratch_bytes = measure_base(ResidencyMode::all_streamed, true);
    pin.compact_base_dit_scratch_bytes =
        capturing_hessian ? pin.base_dit_scratch_bytes : measure_base(ResidencyMode::all_resident, false);
    pin.compact_streamed_base_dit_scratch_bytes =
        capturing_hessian ? pin.streamed_base_dit_scratch_bytes : measure_base(ResidencyMode::all_streamed, false);
  }
}

VramPlan Dit::make_vram_plan(const WorkloadShape& wl, std::size_t extra_fixed_bytes, std::size_t owned_vram_bytes,
                             const WeightBudgetConfig& budget) const {
  TELA_CHECK(loaded_ || has_layout_, "magi2 dit: make_vram_plan called before prepare_layout");
  const int max_rows = std::max(wl.total_rows, wl.uncond_total_rows);
  const bool capturing = wl.capturing_hessian || (hessian_capture_ != nullptr);
  const std::size_t perm_b = planned_perm_bytes(max_rows, wl.spark_enabled, wl.reuse_tail_rows > 0);
  VramPlanInput pin{};
  pin.total_usable_bytes = vram::usable_bytes(device_, owned_vram_bytes, budget.vram_cap_bytes, 0);
  pin.piece_bytes = weights_.piece_bytes_table();
  pin.piece_align_bytes = k_align;
  pin.min_ring_slots = weights_.min_ring_slots();
  pin.ring_slot_bytes = weights_.max_piece_bytes();
  pin.upload_scratch_bytes = weights_.upload_scratch_bytes();
  pin.fixed_work_bytes = checked::add(checked::add(fixed_vram_bytes(), perm_b), extra_fixed_bytes);
  populate_scratch_plan_input(pin, wl, ResidencyMode::all_resident, capturing);
  pin.total_rows = max_rows;
  pin.moe_bytes_per_token = moe_bytes_per_token();
  pin.allow_resident_weights = budget.allow_resident_weights;
  return plan_vram(pin);
}

GraphKey Dit::make_graph_key(const ForwardInput& in, cudaStream_t stream) const noexcept {
  GraphKey k{};
  k.device = device_;
  k.s = in.total_rows;
  k.valid = in.valid_rows;
  k.main_video_rows = in.main_video_rows;
  k.main_audio_rows = in.main_audio_rows;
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
  const int sparse = in.spark_enabled ? spark_sparse_rows(in.valid_rows, in.sizes, in.main_video_rows) : 0;
  k.spark_enabled = in.spark_enabled;
  k.spark_topk = in.spark_enabled ? in.spark_topk : 0.0f;
  k.spark_perm_ptr = in.spark_enabled ? reinterpret_cast<std::uintptr_t>(spark_perm_arena_.at(0)) : 0u;
  k.spark_video_grid = (in.spark_enabled && sparse > 0) ? resolve_spark_grid(in.video_grid, sparse) : std::array<int, 3>{};
  k.qkv_chunk = in.qkv_chunk;
  k.active_rows = in.valid_rows;
  k.reuse_mode = attn::Reuse::none;
  k.reuse_depth = 0;
  if (loaded_) {
    const ReuseStepInfo ri = resolve_reuse_step(in, weights_.config());
    if (ri.reuse_step_active) {
      const plan::Position at0{in.step, in.steps, 0, weights_.config().num_layers, in.plan_layout};
      const attn::Rows r0 = plan::decide_rows(ri.reuse_cfg, at0);
      k.active_rows = r0.active_rows;
      k.reuse_mode = r0.reuse;
      k.reuse_depth = std::min(plan::reuse_blocks_for_step(ri.reuse_cfg, at0), ri.reuse_eff_max);
    }
  }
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
  k.moe_token_chunk = moe_token_chunk_;
  k.allow_w2_hoist = allow_w2_hoist_;
  k.stream_ptr = reinterpret_cast<std::uintptr_t>(stream);
  k.skip_layer_mask = in.skip_layer_mask;
  k.is_window_rope_global = in.is_window_rope_global;
  const double eff_origin =
      (in.is_window_rope_global && in.window_rope_origin != 0.0) ? in.window_rope_origin : 0.0;
  k.window_rope_origin_bits = std::bit_cast<std::uint64_t>(eff_origin);
  k.pin_video_begin = in.pin_video_begin;
  k.pin_video_end = in.pin_video_end;
  k.pin_audio_begin = in.pin_audio_begin;
  k.pin_audio_end = in.pin_audio_end;
  return k;
}

std::size_t Dit::measure_scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled,
                                       int qkv_chunk, const ScratchConfig& scratch) const {
  TELA_CHECK(loaded_ || has_layout_, "magi2 dit: measure_scratch_bytes called before load");
  ForwardInput dummy{};
  dummy.total_rows = total_rows;
  dummy.valid_rows = valid_rows;
  dummy.sizes = sizes;
  dummy.spark_enabled = spark_enabled;
  dummy.qkv_chunk = qkv_chunk;
  nn::Ctx m = nn::Ctx::measure();
  execute_forward(m, dummy, nullptr, nullptr, scratch);
  return m.total_bytes(k_align);
}

std::size_t Dit::scratch_bytes(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled,
                               int reuse_tail_rows, int qkv_chunk) const {
  return measure_scratch_bytes(total_rows, valid_rows, sizes, spark_enabled, qkv_chunk,
                               ScratchConfig{
                                   .moe_chunk = moe_token_chunk_,
                                   .reuse_tail_rows = reuse_tail_rows,
                                   .residency = ResidencyMode::live,
                                   .allow_w2_hoist = allow_w2_hoist_,
                                   .capturing_hessian = (hessian_capture_ != nullptr),
                               });
}

std::size_t Dit::ring_bytes() const noexcept {
  if (!loaded_) return 0u;
  const Pieces& sp = weights_.stream_pieces();
  if (sp.copies.empty() || sp.slot_bytes == 0u) return 0u;
  const int slots = (ring_slots_ > 0) ? ring_slots_ : weights_.min_ring_slots();
  try {
    return ring_arena_bytes(slots, sp.slot_bytes, weights_.post_upload_scratch_bytes(), k_align);
  } catch (...) {
    return std::numeric_limits<std::size_t>::max();
  }
}

void Dit::prepare_workspace(int total_rows, int valid_rows, std::array<int, 3> sizes, bool spark_enabled,
                            int reuse_tail_rows, int qkv_chunk, WorkspacePlan plan) {
  TELA_CHECK(loaded_, "magi2 dit: prepare_workspace called before load");
  const gpu::DeviceGuard dg(device_);
  ensure_sigma_slot();

  const Pieces& sp = weights_.stream_pieces();
  const bool streamed = (!sp.copies.empty() && sp.slot_bytes > 0u);
  const std::size_t post_b = weights_.post_upload_scratch_bytes();
  const int min_slots = streamed ? weights_.min_ring_slots() : 0;
  const int max_slots = streamed ? static_cast<int>(sp.copies.size()) : 0;
  const bool capturing_hessian = (hessian_capture_ != nullptr);

  auto measure_live = [&](int chunk, bool allow_hoist) -> std::size_t {
    return measure_scratch_bytes(total_rows, valid_rows, sizes, spark_enabled, qkv_chunk,
                                 ScratchConfig{
                                     .moe_chunk = chunk,
                                     .reuse_tail_rows = reuse_tail_rows,
                                     .residency = ResidencyMode::live,
                                     .allow_w2_hoist = allow_hoist,
                                     .capturing_hessian = capturing_hessian,
                                 });
  };

  if (plan.moe_token_chunk <= 0) {
    const bool cur_allow_hoist = allow_w2_hoist_ || capturing_hessian;
    const std::size_t cur_need = measure_live(moe_token_chunk_, cur_allow_hoist);
    const bool scratch_ok = (scratch_arena_.capacity() >= cur_need) && (cur_allow_hoist == allow_w2_hoist_);
    const bool ring_ok =
        !streamed || (ring_slots_ >= min_slots &&
                      ring_arena_.capacity() >= ring_arena_bytes(ring_slots_, sp.slot_bytes, post_b, k_align));
    if (scratch_ok && ring_ok) return;
  }

  const std::size_t owned_ws = scratch_arena_.capacity() + ring_arena_.capacity();
  const std::size_t cap_bytes = weights_.options().budget.vram_cap_bytes;
  const std::size_t avail_ws = vram::usable_bytes(device_, owned_ws, cap_bytes, 0);
  const std::size_t spark_need = planned_perm_bytes(total_rows, spark_enabled, false);
  const std::size_t active_need = planned_perm_bytes(total_rows, false, reuse_tail_rows > 0);
  const std::size_t pending_perm = checked::add(vram::sat_sub(spark_need, spark_perm_arena_.capacity()),
                                                vram::sat_sub(active_need, active_perm_arena_.capacity()));

  int target_chunk = k_min_moe_token_chunk;
  int target_slots = streamed ? min_slots : 0;
  bool target_allow_hoist = capturing_hessian ? true : plan.allow_w2_hoist;
  std::size_t need = 0u;
  std::size_t ring_need = 0u;
  bool plan_accepted = false;

  if (plan.moe_token_chunk > 0) {
    const int req_chunk = std::max(k_min_moe_token_chunk, plan.moe_token_chunk);
    const int req_slots = streamed ? std::clamp(plan.ring_slots > 0 ? plan.ring_slots : min_slots, min_slots, max_slots) : 0;
    const bool req_hoist = capturing_hessian ? true : plan.allow_w2_hoist;
    const std::size_t req_need = measure_live(req_chunk, req_hoist);
    const std::size_t req_ring = streamed ? ring_arena_bytes(req_slots, sp.slot_bytes, post_b, k_align) : 0u;
    if (avail_ws > 0u && checked::add(checked::add(req_need, req_ring), pending_perm) <= avail_ws) {
      target_chunk = req_chunk;
      target_slots = req_slots;
      target_allow_hoist = req_hoist;
      need = req_need;
      ring_need = req_ring;
      plan_accepted = true;
    }
  }

  if (!plan_accepted) {
    std::vector<std::size_t> streamed_bytes;
    if (streamed) {
      streamed_bytes.reserve(sp.copies.size());
      for (int p = 0; p < weights_.piece_count(); ++p) {
        if (weights_.stream_index(p) >= 0) streamed_bytes.push_back(weights_.piece_bytes(p));
      }
    }
    WorkloadShape cur_wl{};
    cur_wl.total_rows = total_rows;
    cur_wl.valid_rows = valid_rows;
    cur_wl.sizes = sizes;
    cur_wl.spark_enabled = spark_enabled;
    cur_wl.reuse_tail_rows = reuse_tail_rows;
    cur_wl.qkv_chunk = qkv_chunk;
    cur_wl.capturing_hessian = capturing_hessian;

    VramPlanInput pin{};
    pin.total_usable_bytes = avail_ws;
    pin.piece_bytes = streamed_bytes;
    pin.piece_align_bytes = k_align;
    pin.min_ring_slots = streamed ? min_slots : 0;
    pin.ring_slot_bytes = streamed ? sp.slot_bytes : 0u;
    pin.upload_scratch_bytes = streamed ? post_b : 0u;
    pin.fixed_work_bytes = pending_perm;
    populate_scratch_plan_input(pin, cur_wl, ResidencyMode::live, capturing_hessian);
    pin.total_rows = total_rows;
    pin.moe_bytes_per_token = moe_bytes_per_token();
    pin.allow_resident_weights = false;

    const VramPlan vp = plan_vram(pin);
    if (!vp.fits) {
      throw std::runtime_error(format_vram_budget_error(VramBudgetFailure{
          .required_bytes = vp.min_required_bytes,
          .usable_bytes = avail_ws,
          .cap_bytes = cap_bytes,
      }));
    }
    target_chunk = (plan.moe_token_chunk > 0) ? std::min(plan.moe_token_chunk, vp.moe_token_chunk) : vp.moe_token_chunk;
    target_chunk = std::max(k_min_moe_token_chunk, target_chunk);
    target_slots =
        streamed ? std::clamp((plan.ring_slots > 0) ? std::min(plan.ring_slots, vp.ring_slots) : vp.ring_slots,
                              min_slots, max_slots)
                 : 0;
    target_allow_hoist = capturing_hessian ? true : (plan.allow_w2_hoist && vp.allow_w2_hoist);
    need = measure_live(target_chunk, target_allow_hoist);
    ring_need = streamed ? ring_arena_bytes(target_slots, sp.slot_bytes, post_b, k_align) : 0u;
    const std::size_t total_req = checked::add(checked::add(need, ring_need), pending_perm);
    if (avail_ws == 0u || total_req > avail_ws) {
      throw std::runtime_error(format_vram_budget_error(VramBudgetFailure{
          .required_bytes = total_req,
          .usable_bytes = avail_ws,
          .cap_bytes = cap_bytes,
      }));
    }
  }

  const std::size_t projected_total =
      checked::add(std::max(scratch_arena_.capacity(), need),
                   streamed ? std::max(ring_arena_.capacity(), ring_need) : 0u);
  if (checked::add(projected_total, pending_perm) > avail_ws) {
    if (scratch_arena_.capacity() > need) {
      clear_graph();
      if (need == 0u) scratch_arena_.release();
      else scratch_arena_.resize(need);
    }
    if (!streamed && ring_arena_.capacity() > 0u) {
      clear_ring();
      ring_arena_.release();
    } else if (streamed && ring_arena_.capacity() > ring_need) {
      clear_ring();
      if (ring_need == 0u) ring_arena_.release();
      else ring_arena_.resize(ring_need);
    }
  }

  if (target_chunk != moe_token_chunk_ || target_allow_hoist != allow_w2_hoist_) {
    clear_graph();
    moe_token_chunk_ = target_chunk;
    allow_w2_hoist_ = target_allow_hoist;
  }
  if (!allow_w2_hoist_) note_magi2_w2_hoist_off();

  if (scratch_arena_.capacity() < need) {
    clear_graph();
    scratch_arena_.resize(need);
  }
  if (!streamed) {
    clear_ring();
    ring_slots_ = 0;
    return;
  }
  if (ring_arena_.capacity() < ring_need) {
    clear_ring();
    ring_arena_.resize(ring_need);
  }
  ring_slots_ = target_slots;
}

void Dit::execute_forward(nn::Ctx& c, const ForwardInput& in, Ring* ring, cudaStream_t stream,
                          const ScratchConfig& scratch) const {
  const Config& cfg = weights_.config();
  const int s = in.total_rows;
  const int valid = in.valid_rows;
  const int hidden = cfg.hidden;
  const int mhc_dim = cfg.mhc_dim();
  const int q_dim = cfg.q_dim();
  const int kv_dim = cfg.kv_dim();
  const int qkv_rows = cfg.qkv_rows();
  const int rope_cols = cfg.use_multimodal_rope ? 96 : 72;
  const int moe_chunk_limit = scratch.moe_chunk;
  const int reuse_tail_rows = scratch.reuse_tail_rows;
  const int token_chunk =
      pick_dense_token_chunk(s, hidden, profile_.facts.l2, profile_.facts.sms, in.qkv_chunk);
  const bool measuring = c.is_measuring();
  const bool capturing_hessian =
      measuring ? scratch.capturing_hessian : (hessian_capture_ != nullptr && hessian_capture_->is_recording_active());
  const float* sigma_dev = measuring ? nullptr : reinterpret_cast<const float*>(sigma_arena_.at(0));

  auto is_piece_streamed = [&](int piece) noexcept -> bool {
    if (!measuring) return weights_.resident_ptr(piece) == nullptr;
    switch (scratch.residency) {
      case ResidencyMode::live: return weights_.resident_ptr(piece) == nullptr;
      case ResidencyMode::all_resident: return false;
      case ResidencyMode::all_streamed: return true;
    }
    return true;
  };

  const ReuseStepInfo ri = (measuring || capturing_hessian) ? ReuseStepInfo{} : resolve_reuse_step(in, cfg);
  const int eff_main_video = ri.eff_main_video;
  const int eff_main_audio = ri.eff_main_audio;
  const int rbegin = ri.rbegin;
  const int reusable = ri.reusable;
  const bool has_ref_gap = ri.has_ref_gap;
  const bool reuse_bound = ri.reuse_bound;
  const plan::Settings reuse_cfg = ri.reuse_cfg;
  const int reuse_eff_max = ri.reuse_eff_max;
  const int reuse_b_step1 = plan::scaled_blocks(plan::k_adaptive_step1_ratio, cfg.num_layers);
  const int reuse_b_step2 = plan::scaled_blocks(plan::k_adaptive_step2_ratio, cfg.num_layers);

  auto blas_ws = c.alloc_ws(core::k_default_blas_workspace_bytes);
  auto rope = c.alloc<float>(s, rope_cols);
  auto hidden_a = c.alloc<__nv_bfloat16>(s, mhc_dim);

  if (measuring && reuse_tail_rows > 0) {
    const auto reuse_measure_scope = c.scope();
    const int aud_rows = (in.sizes[1] > 0 && reuse_tail_rows > 1) ? std::min(reuse_tail_rows - 1, in.sizes[1]) : 0;
    const int tail_rows = reuse_tail_rows - aud_rows;
    (void)c.alloc<__nv_bfloat16>(tail_rows, mhc_dim);
    if (aud_rows > 0) (void)c.alloc<__nv_bfloat16>(aud_rows, mhc_dim);
  }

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
      const int chunk = std::min(in.sizes[0], token_chunk);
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
      const int chunk = std::min(in.sizes[1], token_chunk);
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
      const int chunk = std::min(in.sizes[2], token_chunk);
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

  auto compact_audio_to_active = [&] {
    if (eff_main_audio <= 0 || eff_main_video == in.sizes[0]) return;
    const auto tmp_scope = c.scope();
    auto tmp_aud = c.alloc<__nv_bfloat16>(eff_main_audio, mhc_dim);
    const std::size_t aud_bytes =
        static_cast<std::size_t>(eff_main_audio) * static_cast<std::size_t>(mhc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(tmp_aud.data, s_cur + std::size_t(in.sizes[0]) * mhc_dim, aud_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(s_cur + std::size_t(eff_main_video) * mhc_dim, tmp_aud.data, aud_bytes,
                               cudaMemcpyDeviceToDevice, stream));
  };

  auto unpack_audio_from_active = [&] {
    if (eff_main_audio <= 0 || eff_main_video == in.sizes[0]) return;
    const auto tmp_scope = c.scope();
    auto tmp_aud = c.alloc<__nv_bfloat16>(eff_main_audio, mhc_dim);
    const std::size_t aud_bytes =
        static_cast<std::size_t>(eff_main_audio) * static_cast<std::size_t>(mhc_dim) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(tmp_aud.data, s_cur + std::size_t(eff_main_video) * mhc_dim, aud_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(s_cur + std::size_t(in.sizes[0]) * mhc_dim, tmp_aud.data, aud_bytes,
                               cudaMemcpyDeviceToDevice, stream));
  };

  bool compacted_active = false;

  for (int l = 0; l < cfg.num_layers; ++l) {
    if (!measuring && is_cancelled()) throw model::CancelledError();
    const bool cap_active = capturing_hessian;
    const bool record_hessian = !measuring && cap_active;
    const LayerPieces& lp = weights_.layer_pieces(l);
    const LayerLoras& ll = layer_loras_[static_cast<std::size_t>(l)];
    const int m_attn = cfg.attn_modalities(l);
    const bool split_mlp = (lp.mlp_piece != lp.attn_piece);
    const bool split_down = (lp.mlp_down_piece != lp.mlp_piece);

    const plan::Position plan_at{in.step, in.steps, l, cfg.num_layers, in.plan_layout};
    attn::Rows layer_rows{valid, attn::Reuse::none};
    if (reuse_bound && reuse_eff_max > 0) {
      if (!has_ref_gap) {
        layer_rows =
            plan::begin_block(reuse_cfg, plan_at, *in.plan_resources, in.plan_state, s_cur, stream, false);
      } else {
        const bool maybe_boundary = (l == reuse_eff_max || l == reuse_b_step1 || l == reuse_b_step2);
        if (compacted_active && maybe_boundary) {
          const auto tail_scope = c.scope();
          auto tail_buf = c.alloc<__nv_bfloat16>(reusable, mhc_dim);
          layer_rows = plan::begin_block(reuse_cfg, plan_at, *in.plan_resources, in.plan_state, tail_buf.data,
                                         stream, true);
          if (layer_rows.reuse == attn::Reuse::none) {
            unpack_audio_from_active();
            tela::magi2::ops::scatter_rows_bf16(tail_buf.data, in.inv_perm + rbegin, s_cur, reusable, s, mhc_dim,
                                                stream);
            compacted_active = false;
          }
        } else if (!compacted_active && maybe_boundary) {
          const auto tail_scope = c.scope();
          auto tail_buf = c.alloc<__nv_bfloat16>(reusable, mhc_dim);
          tela::magi2::ops::modality_unpermute_bf16(s_cur, in.inv_perm + rbegin, tail_buf.data, reusable, s, mhc_dim,
                                                    stream);
          layer_rows = plan::begin_block(reuse_cfg, plan_at, *in.plan_resources, in.plan_state, tail_buf.data,
                                         stream, true);
        } else {
          layer_rows =
              plan::begin_block(reuse_cfg, plan_at, *in.plan_resources, in.plan_state, nullptr, stream, false);
        }
      }
      if (layer_rows.reuse == attn::Reuse::load && has_ref_gap && !compacted_active) {
        compact_audio_to_active();
        compacted_active = true;
      }
    }

    const bool layer_is_load = (!measuring && layer_rows.reuse == attn::Reuse::load);
    const int eff_s = layer_is_load ? rbegin : s;
    const std::array<int, 3> eff_sizes =
        layer_is_load ? std::array<int, 3>{eff_main_video, eff_main_audio, 0} : in.sizes;
    const std::int32_t* eff_perm =
        (layer_is_load && has_ref_gap) ? reinterpret_cast<const std::int32_t*>(active_perm_arena_.at(0)) : in.perm;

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
    const MhcChunk mhc_chunk = pick_mhc_l2_chunk(eff_s, mhc_dim, profile_.facts.l2);

    {
      const auto layer_scope = c.scope();
      auto h_post = c.alloc<__nv_bfloat16>(eff_s, 4);
      auto h_res = c.alloc<__nv_bfloat16>(eff_s, 16);
      const int slot_cols = cfg.is_moe_layer(l)
                                ? std::max({hidden, cfg.split_merge_intermediate, q_dim})
                                : std::max(hidden, q_dim);
      auto layer_slot = c.alloc<__nv_bfloat16>(s, slot_cols);
      const nn::Tensor<__nv_bfloat16> x_buf{layer_slot.data, eff_s, hidden};

      {
        const auto attn_scope = c.scope();
        auto g_logits = c.alloc<float>(eff_s, cfg.q_heads);

        run_mhc_pre_chunked(c, s_cur, eff_sizes, eff_s, hidden, mhc_dim, h_post.data, h_res.data, x_buf.data,
                            MhcPreSpec{
                                .proj_w = aw.mhc_attn_proj,
                                .bias = aw.mhc_attn_bias,
                                .pre_norm = aw.pre_norm,
                                .linear_g = aw.linear_g,
                                .g_logits = g_logits.data,
                                .m_attn = m_attn,
                                .pre_norm_modalities = m_attn,
                                .q_heads = cfg.q_heads,
                                .mhc_chunk = mhc_chunk.rows,
                                .sms = profile_.facts.sms,
                                .cache_x = mhc_chunk.cache_x,
                            },
                            stream);
        if (record_hessian) hessian_capture_->record_qkv(l, x_buf.data, eff_s, 0, eff_sizes, stream);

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
            const linear::ext::Weight wm = prepare_dense_weight(c, wm_raw, nm, token_chunk, false, stream);
            const std::vector<lora::Factors>& lf = ll.qkv[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += token_chunk) {
              const int cnt = std::min(token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto qkv_c = c.alloc<__nv_bfloat16>(cnt, qkv_rows);
              const __nv_bfloat16* xc = x_buf.data ? (x_buf.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, wm, &lf, xc, cnt, qkv_rows, qkv_c.data, sigma_dev, stream,
                                 token_chunk);
              if (!measuring) {
                tela::magi2::ops::qkv_rope96_bf16(
                    qkv_c.data, aw.q_norm + std::size_t(m) * cfg.head_dim, aw.k_norm + std::size_t(m) * cfg.head_dim,
                    rope.data, eff_perm + r, q_seq.data, k_seq.data, v_seq.data, cnt, s, cfg.q_heads, cfg.kv_heads,
                    cfg.head_dim, k_rms_eps, stream);
              }
            }
          };
          if (m_attn == 1) {
            run_qkv_mod(0, 0, eff_s);
          } else {
            for_each_modality(eff_sizes, run_qkv_mod);
          }
          if (layer_is_load && rbegin < s) {
            CUDA_CHECK(cudaMemsetAsync(q_seq.data + std::size_t(rbegin) * q_dim, 0,
                                       static_cast<std::size_t>(s - rbegin) * q_dim * sizeof(__nv_bfloat16), stream));
          }
        }

        const nn::Tensor<__nv_bfloat16> attn_seq{layer_slot.data, s, q_dim};
        {
          const auto attend_scope = c.scope();
          const std::optional<attn::Path> active_spark =
              (in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f)
                  ? resolve_spark_path(attn_dev_, spark_path_, valid, cfg.q_heads, cfg.kv_heads, true)
                  : std::nullopt;
          const int sparse = active_spark.has_value() ? spark_sparse_rows(valid, in.sizes, in.main_video_rows) : 0;
          const int rb_rows = measuring ? valid : sparse;
          const bool run_reblock = active_spark.has_value() && sparse >= attn::k_spark_min_sparse_rows;
          const std::size_t aws_b =
              (valid <= 0)
                  ? 0u
                  : (active_spark.has_value()
                         ? std::max(attn::spark_bytes(valid, cfg.q_heads, cfg.kv_heads),
                                    rb_rows >= attn::k_spark_min_sparse_rows
                                        ? attn::reblock_bytes(rb_rows, cfg.kv_heads)
                                        : std::size_t{0})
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
              if (reuse_bound && layer_rows.reuse != attn::Reuse::none) {
                aplan = plan::make(reuse_cfg, plan_at, layer_rows, aa, *in.plan_resources, in.plan_state, nullptr,
                                   stream);
              } else {
                aplan.rows = layer_rows;
              }
              if (active_spark.has_value()) {
                auto* q_perm_ptr = reinterpret_cast<std::int32_t*>(spark_perm_arena_.at(0));
                auto* k_perm_ptr = reinterpret_cast<std::int32_t*>(spark_perm_arena_.at(spark_key_perm_off_));
                if (run_reblock) {
                  const auto* samples_ptr =
                      reinterpret_cast<const std::int32_t*>(spark_perm_arena_.at(spark_samples_off_));
                  const attn::Source rb_src = attn::source(aa, layer_rows.active_rows);
                  const attn::Domain domain{
                      .rows = nullptr,
                      .samples = samples_ptr,
                      .video_tokens = sparse,
                      .heads = cfg.kv_heads,
                      .q_heads = cfg.q_heads,
                  };
                  attn::reblock(rb_src, domain, nullptr, aws.data, q_perm_ptr, k_perm_ptr, stream);
                }
                aplan.keys = attn::Keys::routed;
                aplan.sparse_rows = sparse;
                aplan.topk = in.spark_topk;
                aplan.query_permutation = q_perm_ptr;
                aplan.key_permutation = k_perm_ptr;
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
          tela::magi2::ops::permute_gate_bf16(attn_seq.data, eff_perm, g_logits.data, q_seq.data,
                                                                eff_s, s, cfg.q_heads, cfg.head_dim, stream);
          if (record_hessian) hessian_capture_->record_proj(l, q_seq.data, eff_s, 0, eff_sizes, stream);
        }

        run_grouped_linear(c, seppia_facts_, aw.linear_proj, &ll.proj, m_attn, q_seq.data, eff_sizes, eff_s, hidden,
                           x_buf.data, sigma_dev, stream, token_chunk);
      }
      }

      PiecePin mlp_lease;
      LayerDenseMlpWeights mw{};
      if (!split_mlp) {
        mw = weights_.bind_layer_mlp(
            l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : attn_lease.ptr,
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : attn_lease.ptr);
      }
      run_mhc_pre_chunked(c, s_cur, eff_sizes, eff_s, hidden, mhc_dim, h_post.data, h_res.data, x_buf.data,
                          MhcPreSpec{
                              .proj_w = aw.mhc_mlp_proj,
                              .bias = aw.mhc_mlp_bias,
                              .pre_norm = split_mlp ? nullptr : mw.pre_norm,
                              .post_branch_in = x_buf.data,
                              .m_attn = m_attn,
                              .pre_norm_modalities = 3,
                              .mhc_chunk = mhc_chunk.rows,
                              .sms = profile_.facts.sms,
                              .cache_x = mhc_chunk.cache_x,
                          },
                          stream);

      if (split_mlp) {
        attn_lease.release();
        mlp_lease = acquire_piece(weights_, ring, lp.mlp_piece, measuring);
        mw = weights_.bind_layer_mlp(
            l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_lease.ptr,
            measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : mlp_lease.ptr);
        if (!measuring) {
          for_each_modality(eff_sizes, [&](int m, int ro, int nm) {
            norm::rms_norm(x_buf.data + std::size_t(ro) * hidden, mw.pre_norm + std::size_t(m) * hidden, nm, hidden,
                           k_rms_eps, x_buf.data + std::size_t(ro) * hidden, stream);
          });
        }
      }

      if (!cfg.is_moe_layer(l)) {
        if (record_hessian) hessian_capture_->record_mm_gate_up(l, x_buf.data, eff_s, 0, eff_sizes, stream);
        const LayerDenseMlpWeights& mw_gu = mw;

        if (!split_down) {
          auto branch_out = c.alloc<__nv_bfloat16>(eff_s, hidden);
          for_each_modality(eff_sizes, [&](int m, int ro, int nm) {
            const auto dense_hoist_scope = c.scope();
            const linear::ext::Weight gu_w = prepare_dense_weight(
                c,
                slice_ext_weight(mw_gu.gate_up_proj, m * 2 * cfg.intermediate_size, 2 * cfg.intermediate_size,
                                 measuring),
                nm, token_chunk, false, stream);
            const linear::ext::Weight dn_w =
                prepare_dense_weight(c, slice_ext_weight(mw_gu.down_proj, m * hidden, hidden, measuring), nm,
                                     token_chunk, false, stream);
            const std::vector<lora::Factors>& gu_lf = ll.mm_gu[static_cast<std::size_t>(m)];
            const std::vector<lora::Factors>& dn_lf = ll.mm_dn[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += token_chunk) {
              const int cnt = std::min(token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto gu_c = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.intermediate_size);
              auto act_c = c.alloc<__nv_bfloat16>(cnt, cfg.intermediate_size);
              const __nv_bfloat16* xc = x_buf.data ? (x_buf.data + std::size_t(r) * hidden) : nullptr;
              __nv_bfloat16* yc = branch_out.data ? (branch_out.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, &gu_lf, xc, cnt, 2 * cfg.intermediate_size, gu_c.data,
                                 sigma_dev, stream, token_chunk);
              if (!measuring) {
                tela::magi2::ops::swiglu7_bf16(gu_c.data, act_c.data, cnt, cfg.intermediate_size, stream);
                if (record_hessian) hessian_capture_->record_mm_down(l, act_c.data, cnt, r, eff_sizes, stream);
              }
              run_linear_chunked(c, seppia_facts_, dn_w, &dn_lf, act_c.data, cnt, hidden, yc, sigma_dev, stream,
                                 token_chunk);
            }
          });
          if (split_mlp) mlp_lease.release();
          if (!measuring) {
            tela::magi2::ops::mhc_post(s_cur, branch_out.data, h_post.data, h_res.data, s_cur, eff_s, hidden, stream);
          }
        } else {
          auto act = c.alloc<__nv_bfloat16>(eff_s, cfg.intermediate_size);
          for_each_modality(eff_sizes, [&](int m, int ro, int nm) {
            const auto dense_hoist_scope = c.scope();
            const linear::ext::Weight gu_w = prepare_dense_weight(
                c,
                slice_ext_weight(mw_gu.gate_up_proj, m * 2 * cfg.intermediate_size, 2 * cfg.intermediate_size,
                                 measuring),
                nm, token_chunk, false, stream);
            const std::vector<lora::Factors>& gu_lf = ll.mm_gu[static_cast<std::size_t>(m)];
            for (int r0 = 0; r0 < nm; r0 += token_chunk) {
              const int cnt = std::min(token_chunk, nm - r0);
              const int r = ro + r0;
              const auto chunk_scope = c.scope();
              auto gu_c = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.intermediate_size);
              const __nv_bfloat16* xc = x_buf.data ? (x_buf.data + std::size_t(r) * hidden) : nullptr;
              run_linear_chunked(c, seppia_facts_, gu_w, &gu_lf, xc, cnt, 2 * cfg.intermediate_size, gu_c.data,
                                 sigma_dev, stream, token_chunk);
              if (!measuring) {
                tela::magi2::ops::swiglu7_bf16(gu_c.data, act.data + std::size_t(r) * cfg.intermediate_size, cnt,
                                               cfg.intermediate_size, stream);
              }
            }
          });
          if (split_mlp) mlp_lease.release();
          if (record_hessian) hessian_capture_->record_mm_down(l, act.data, eff_s, 0, eff_sizes, stream);
          PiecePin dn_lease = acquire_piece(weights_, ring, lp.mlp_down_piece, measuring);
          const LayerDenseMlpWeights mw_dn = weights_.bind_layer_mlp(
              l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : dn_lease.ptr,
              measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000}) : dn_lease.ptr);
          run_grouped_linear(c, seppia_facts_, mw_dn.down_proj, &ll.mm_dn, 3, act.data, eff_sizes, eff_s, hidden,
                             x_buf.data, sigma_dev, stream, token_chunk);
          dn_lease.release();
          if (!measuring) {
            tela::magi2::ops::mhc_post(s_cur, x_buf.data, h_post.data, h_res.data, s_cur, eff_s, hidden, stream);
          }
        }
      } else {
        const int mid = cfg.split_merge_intermediate;
        const int d_head = cfg.moe_d_head();
        const int n_exp = cfg.moe_experts;
        const int top_k = cfg.moe_top_k;
        const int e_inter = cfg.expert_intermediate;

        auto branch_out = c.alloc<__nv_bfloat16>(eff_s, hidden);
        auto split_out = c.alloc<__nv_bfloat16>(eff_s, mid);
        const nn::Tensor<__nv_bfloat16> x_norm{x_buf.data, eff_s, hidden};

        {
          const auto prep_mlp_scope = c.scope();
          if (record_hessian) {
            hessian_capture_->record_split(l, x_norm.data, eff_s, 0, eff_sizes, stream);
            hessian_capture_->record_shared_gate_up(l, x_norm.data, eff_s, 0, eff_sizes, stream);
            hessian_capture_->record_modality_gate_up(l, x_norm.data, eff_s, 0, eff_sizes, stream);
          }

          const int active_modalities =
              (eff_sizes[0] > 0 ? 1 : 0) + (eff_sizes[1] > 0 ? 1 : 0) + (eff_sizes[2] > 0 ? 1 : 0);
          const linear::ext::Weight split_w =
              prepare_dense_weight(c, mw.split_linear, eff_s, token_chunk, true, stream);
          const linear::ext::Weight sh_gu_w =
              prepare_dense_weight(c, mw.shared_gate_up_proj, eff_s, token_chunk, true, stream);
          const linear::ext::Weight sh_dn_w =
              prepare_dense_weight(c, mw.shared_down_proj, eff_s, token_chunk, active_modalities > 1, stream);

          for_each_modality(eff_sizes, [&](int m, int ro, int nm) {
            const auto mod_hoist_scope = c.scope();
            const linear::ext::Weight md_gu_w = prepare_dense_weight(
                c,
                slice_ext_weight(mw.modality_gate_up_proj, m * 2 * cfg.modality_intermediate,
                                 2 * cfg.modality_intermediate, measuring),
                nm, token_chunk, true, stream);
            const linear::ext::Weight md_dn_w =
                prepare_dense_weight(c, slice_ext_weight(mw.modality_down_proj, m * hidden, hidden, measuring), nm,
                                     token_chunk, false, stream);
            const std::vector<lora::Factors>& gu_lf = ll.mod_gu[static_cast<std::size_t>(m)];
            const std::vector<lora::Factors>& dn_lf = ll.mod_dn[static_cast<std::size_t>(m)];

            for (int r0 = 0; r0 < nm; r0 += token_chunk) {
              const int cnt = std::min(token_chunk, nm - r0);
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
                  run_linear_chunked(c, seppia_facts_, w_eff, lf, xc, cnt, out_cols, dst, sigma_dev, stream,
                                     token_chunk);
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
                  if (record_hessian) hessian_capture_->record_shared_down(l, sh_act.data, cnt, r, eff_sizes, stream);
                }
                run_linear_chunked(c, seppia_facts_, sh_dn_w, &ll.shared_dn, sh_act.data, cnt, hidden, yc, sigma_dev,
                                   stream, token_chunk);
              }

              {
                const auto mod_scope = c.scope();
                auto md_gu = c.alloc<__nv_bfloat16>(cnt, 2 * cfg.modality_intermediate);
                auto md_act = c.alloc<__nv_bfloat16>(cnt, cfg.modality_intermediate);
                auto md_out = c.alloc<__nv_bfloat16>(cnt, hidden);
                run_x_proj(md_gu_w, q_md, &gu_lf, 2 * cfg.modality_intermediate, md_gu.data);
                if (!measuring) {
                  tela::magi2::ops::swiglu7_bf16(md_gu.data, md_act.data, cnt, cfg.modality_intermediate, stream);
                  if (record_hessian) hessian_capture_->record_modality_down(l, md_act.data, cnt, r, eff_sizes, stream);
                }
                run_linear_chunked(c, seppia_facts_, md_dn_w, &dn_lf, md_act.data, cnt, hidden, md_out.data, sigma_dev,
                                   stream, token_chunk);
                if (!measuring) {
                  norm::add_inplace(yc, md_out.data, static_cast<std::size_t>(cnt) * hidden, stream);
                }
              }
            }
          });
        }

        const nn::Tensor<__nv_bfloat16> routed_heads{layer_slot.data, eff_s, mid};
        if (!measuring) {
          tela::magi2::ops::heads_to_hsd_bf16(split_out.data, routed_heads.data, eff_s, cfg.moe_heads,
                                                            d_head, stream);
        }
        auto router_idx_all = c.alloc<std::int32_t>(cfg.moe_heads, eff_s * top_k);
        auto router_wts_all = c.alloc<float>(cfg.moe_heads, eff_s * top_k);
        {
          const auto rt_scope = c.scope();
          const int rt_chunk = pick_router_token_chunk(eff_s, std::min(eff_s, moe_chunk_limit), cfg.moe_heads, d_head,
                                                       n_exp, moe_bytes_per_token(), profile_.facts.l2);
          auto x_heads_f32 = c.alloc<float>(cfg.moe_heads * rt_chunk, d_head);
          auto logits = c.alloc<float>(cfg.moe_heads * rt_chunk, n_exp);
          kmoe::Shape kshape{};
          kshape.hidden = d_head;
          kshape.inter = e_inter;
          kshape.experts = n_exp;
          kshape.top_k = top_k;
          kshape.act = kmoe::ActKind::swiglu7;

          if (!measuring) {
            for (int r0 = 0; r0 < eff_s; r0 += rt_chunk) {
              const int cnt = std::min(rt_chunk, eff_s - r0);
              tela::magi2::ops::bf16_to_f32_heads_chunk(routed_heads.data, x_heads_f32.data, cfg.moe_heads, eff_s, r0,
                                                        cnt, d_head, stream);
              linear::DenseGemm g{};
              g.w = mw.router_weight;
              g.x = x_heads_f32.data;
              g.y = logits.data;
              g.m = cnt;
              g.n = n_exp;
              g.k = d_head;
              g.ab_type = CUDA_R_32F;
              g.cd_type = CUDA_R_32F;
              g.compute = CUBLAS_COMPUTE_32F;
              g.trans_w = true;
              g.trans_x = false;
              g.ldw = d_head;
              g.ldx = d_head;
              g.ldy = n_exp;
              g.batches = cfg.moe_heads;
              g.stride_w = std::int64_t(n_exp) * d_head;
              g.stride_x = std::int64_t(cnt) * d_head;
              g.stride_y = std::int64_t(cnt) * n_exp;
              g.alpha = 1.0f;
              g.beta = 0.0f;
              g.workspace = blas_ws.data;
              g.workspace_bytes = blas_ws.bytes;
              linear::dense_gemm(g, stream);
              kmoe::topk_batched(logits.data, mw.router_expert_bias, cfg.moe_heads, cnt, eff_s,
                                 router_idx_all.data + std::size_t(r0) * top_k,
                                 router_wts_all.data + std::size_t(r0) * top_k, nullptr, stream, kshape,
                                 cfg.moe_route_scale);
            }
          }
        }

        const int merge_piece = split_mlp ? lp.mlp_piece : lp.attn_piece;
        PiecePin& merge_lease = split_mlp ? mlp_lease : attn_lease;
        const bool merge_streamed = is_piece_streamed(merge_piece);
        const PieceSpan merge_span = weights_.merge_linear_span(l);
        const nn::Workspace merge_hold = c.alloc_ws(merge_streamed ? merge_span.bytes : 0u);
        if (!measuring && merge_streamed) {
          CUDA_CHECK(cudaMemcpyAsync(merge_hold.data, merge_lease.ptr + merge_span.offset_bytes, merge_span.bytes,
                                     cudaMemcpyDeviceToDevice, stream));
          merge_lease.release();
        }
        const linear::ext::Weight merge_linear_w =
            merge_streamed
                ? weights_.bind_layer_merge_linear(
                      l, measuring ? reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000})
                                   : static_cast<const std::byte*>(merge_hold.data))
                : mw.merge_linear;

        {
          const auto moe_scope = c.scope();
          sw::MoeShape sshape{};
          sshape.hidden = d_head;
          sshape.inter = e_inter;
          sshape.experts = n_exp;
          sshape.top_k = top_k;
          sshape.act = seppia::Activation::swiglu7;

          const int moe_chunk = std::min(eff_s, moe_chunk_limit);
          const int max_t = smoe::tiles_capacity(moe_chunk, sshape);
          auto counts_d = c.alloc<std::int32_t>(1, n_exp);
          auto tiles_n_d = c.alloc<std::int32_t>(1, 1);
          auto tiles_d = c.alloc<smoe::TileArgs>(1, max_t);
          auto pair_tok_d = c.alloc<std::int32_t>(1, moe_chunk * top_k);
          auto pair_dst_d = c.alloc<std::int32_t>(1, moe_chunk * top_k);

          smoe::RouteWork swork{};
          swork.counts = counts_d.data;
          swork.tiles_n = tiles_n_d.data;
          swork.tiles = tiles_d.data;
          swork.pair_token = pair_tok_d.data;
          swork.pair_dst = pair_dst_d.data;
          swork.max_tiles = max_t;
          swork.shape = sshape;

          for (int h = 0; h < cfg.moe_heads; ++h) {
            if (!measuring && is_cancelled()) throw model::CancelledError();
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
            const bool eff_allow_w2_hoist = scratch.allow_w2_hoist || cap_active;
            const bool hoist_w13 = (eff_s > moe_chunk) && mh.expert.w13_is_asym_w4a8;
            const bool hoist_w2 = eff_allow_w2_hoist && (eff_s > moe_chunk) && mh.expert.w2_is_asym_w4a8;
            const bool can_pair_asym = !cap_active && mh.expert.w13_is_asym_w4a8 && mh.expert.w2_is_asym_w4a8 &&
                                       mh.expert.asym.gate_up != sw::GateUpLayout::nongated;
            const kmoe::W4A8FusedPath fused_path =
                can_pair_asym
                    ? kmoe::pick_w4a8_fused_path(e_inter, profile_.facts.cc, profile_.facts.smem, profile_.facts.l2,
                                                 hoist_w2, mh.expert.asym.w2_is_sym_int4, mh.expert.asym.w2_bits,
                                                 mh.expert.asym.group_size)
                    : kmoe::W4A8FusedPath::none;
            const bool use_fused_i8 = (fused_path != kmoe::W4A8FusedPath::none);
            const nn::Workspace act_fused =
                c.alloc_ws(use_fused_i8 ? kmoe::asym_w4a8_fused_act_bytes(sshape, moe_chunk) : 0u);
            auto act_d = use_fused_i8 ? nn::Tensor<__nv_bfloat16>{} : c.alloc<__nv_bfloat16>(moe_chunk * top_k, e_inter);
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

            for (int r0 = 0; r0 < eff_s; r0 += moe_chunk) {
              const int cnt = std::min(moe_chunk, eff_s - r0);
              swork.tile_rows = smoe::tile_rows(cnt);
              const std::int32_t* h_idx =
                  measuring ? nullptr : (router_idx_all.data + (std::size_t(h) * eff_s + std::size_t(r0)) * top_k);
              const float* h_wts =
                  measuring ? nullptr : (router_wts_all.data + (std::size_t(h) * eff_s + std::size_t(r0)) * top_k);
              const std::size_t head_tok_off =
                  (std::size_t(h) * std::size_t(eff_s) + std::size_t(r0)) * std::size_t(d_head);
              const __nv_bfloat16* x_head_ptr = routed_heads.data ? (routed_heads.data + head_tok_off) : nullptr;
              __nv_bfloat16* head_out_ptr = split_out.data ? (split_out.data + head_tok_off) : nullptr;

              if (!measuring) {
                smoe::route(h_idx, cnt, swork, stream);
              }

              {
                const auto up_scope = c.scope();
                const __nv_bfloat16* x_up = x_head_ptr;
                if (need_w13_rot) {
                  auto x_rot = c.alloc<__nv_bfloat16>(cnt, d_head);
                  if (!measuring) {
                    linear::convrot::apply_256(x_head_ptr, x_rot.data, cnt, d_head, stream);
                  }
                  x_up = x_rot.data;
                }
                const std::size_t up_ws_b =
                    hoist_w13 ? kmoe::asym_w4a8_up_act_workspace_bytes(sshape, cnt)
                              : kmoe::all_quant_up_workspace_bytes(moe_cfg_, mh.expert, sshape, cnt);
                const nn::Workspace up_ws = c.alloc_ws(up_ws_b);
                if (!measuring) {
                  if (record_hessian) hessian_capture_->record_moe_w13(l, h, x_head_ptr, cnt, stream);
                  if (use_fused_i8) {
                    const std::size_t q_bytes = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, cnt);
                    const std::int8_t* up_w13 = w13_i8;
                    if (!hoist_w13) {
                      auto* tmp_w13 =
                          reinterpret_cast<std::int8_t*>(static_cast<std::uint8_t*>(up_ws.data) + q_bytes);
                      kmoe::unpack_up_asym_w4a8(mh.expert.asym, sshape, tmp_w13, stream);
                      up_w13 = tmp_w13;
                    }
                    kmoe::wgemm_up_asym_w4a8_preunpacked_i8(mh.expert.asym, up_w13, x_up, cnt, swork, act_fused.data,
                                                            act_fused.bytes, up_ws.data, q_bytes, stream);
                  } else if (hoist_w13) {
                    const kmoe::W4A8TilePath tile_path = kmoe::pick_w4a8_tile_path(
                        cnt, top_k, n_exp, d_head, profile_.facts.cc, profile_.facts.smem, swork.tile_rows);
                    kmoe::wgemm_up_asym_w4a8_preunpacked(mh.expert.asym, w13_i8, x_up, cnt, swork, act_d.data,
                                                        up_ws.data, up_ws.bytes, stream, tile_path);
                  } else {
                    kmoe::wgemm_up_all_quant(moe_cfg_, mh.expert, x_up, cnt, swork, act_d.data, up_ws.data,
                                             up_ws.bytes, stream);
                  }
                }
              }

              {
                const auto dn_scope = c.scope();
                auto down_d = c.alloc<__nv_bfloat16>(cnt * top_k, d_head);
                const __nv_bfloat16* act_dn = act_d.data;
                if (need_w2_rot) {
                  auto act_rot = c.alloc<__nv_bfloat16>(cnt * top_k, e_inter);
                  if (!measuring) {
                    linear::convrot::apply_256(act_d.data, act_rot.data, cnt * top_k, e_inter, stream);
                  }
                  act_dn = act_rot.data;
                }
                std::size_t dn_ws_b = 0u;
                switch (fused_path) {
                  case kmoe::W4A8FusedPath::direct_w4_down:
                    dn_ws_b = 0u;
                    break;
                  case kmoe::W4A8FusedPath::preunpacked:
                    dn_ws_b = hoist_w2 ? 0u : kmoe::asym_w4a8_down_unpacked_bytes(sshape);
                    break;
                  case kmoe::W4A8FusedPath::none:
                    dn_ws_b = hoist_w2 ? kmoe::asym_w4a8_down_act_workspace_bytes(sshape, cnt)
                                       : kmoe::all_quant_down_workspace_bytes(moe_cfg_, mh.expert, sshape, cnt);
                    break;
                }
                const nn::Workspace dn_ws = c.alloc_ws(dn_ws_b);
                if (!measuring) {
                  if (record_hessian) hessian_capture_->record_moe_w2(l, h, act_d.data, cnt * top_k, stream);
                  switch (fused_path) {
                    case kmoe::W4A8FusedPath::direct_w4_down:
                      kmoe::wgemm_down_asym_w4a8_direct_i8(mh.expert.asym, act_fused.data, act_fused.bytes, cnt, swork,
                                                           down_d.data, stream);
                      break;
                    case kmoe::W4A8FusedPath::preunpacked: {
                      const std::int8_t* dn_w2 = w2_i8;
                      if (!hoist_w2) {
                        auto* tmp_w2 = static_cast<std::int8_t*>(dn_ws.data);
                        kmoe::unpack_down_asym_w4a8(mh.expert.asym, sshape, tmp_w2, stream);
                        dn_w2 = tmp_w2;
                      }
                      kmoe::wgemm_down_asym_w4a8_preunpacked_i8(mh.expert.asym, dn_w2, act_fused.data, act_fused.bytes,
                                                               cnt, swork, down_d.data, stream);
                      break;
                    }
                    case kmoe::W4A8FusedPath::none:
                      if (hoist_w2) {
                        const kmoe::W4A8TilePath tile_path = kmoe::pick_w4a8_tile_path(
                            cnt, top_k, n_exp, e_inter, profile_.facts.cc, profile_.facts.smem, swork.tile_rows);
                        kmoe::wgemm_down_asym_w4a8_preunpacked(mh.expert.asym, w2_i8, act_dn, cnt, swork, down_d.data,
                                                              dn_ws.data, dn_ws.bytes, stream, tile_path);
                      } else {
                        kmoe::wgemm_down_all_quant(moe_cfg_, mh.expert, act_dn, cnt, swork, down_d.data, dn_ws.data,
                                                   dn_ws.bytes, stream);
                      }
                      break;
                  }
                  smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.data), h_wts, cnt,
                                reinterpret_cast<std::uint16_t*>(head_out_ptr), stream, sshape);
                }
              }
            }
            l13.release();
            if (p2 != p13) l2.release();
          }
        }
        if (!measuring) {
          tela::magi2::ops::heads_to_shd_bf16(split_out.data, routed_heads.data, eff_s, cfg.moe_heads,
                                                            d_head, stream);
        }

        {
          const auto merge_hoist_scope = c.scope();
          if (record_hessian) hessian_capture_->record_merge(l, routed_heads.data, eff_s, 0, eff_sizes, stream);
          const linear::ext::Weight merge_w =
              prepare_dense_weight(c, merge_linear_w, eff_s, token_chunk, false, stream);
          for (int r0 = 0; r0 < eff_s; r0 += token_chunk) {
            const int cnt = std::min(token_chunk, eff_s - r0);
            const auto merge_scope = c.scope();
            auto merge_c = c.alloc<__nv_bfloat16>(cnt, hidden);
            const __nv_bfloat16* rc = routed_heads.data ? (routed_heads.data + std::size_t(r0) * mid) : nullptr;
            run_linear_chunked(c, seppia_facts_, merge_w, &ll.merge, rc, cnt, hidden, merge_c.data, sigma_dev, stream,
                               token_chunk);
            if (!measuring) {
              tela::magi2::ops::mhc_post_add(s_cur + std::size_t(r0) * mhc_dim,
                                             branch_out.data + std::size_t(r0) * hidden, merge_c.data,
                                             h_post.data + std::size_t(r0) * 4u, h_res.data + std::size_t(r0) * 16u,
                                             s_cur + std::size_t(r0) * mhc_dim, cnt, hidden, stream);
            }
          }
        }
        if (split_mlp) mlp_lease.release();
      }
    }

    attn_lease.release();
    if (record_hessian) hessian_capture_->flush_layer(l, stream);
    if (!measuring && observer_ != nullptr) {
      observer_->on_block(model::BlockEvent{
          .step = cur_step_,
          .total_steps = total_steps_,
          .block = l + 1,
          .total_blocks = cfg.num_layers,
          .cuda_stream = stream,
      });
    }
  }

  const bool ended_compacted = compacted_active;
  if (compacted_active && !measuring) {
    unpack_audio_from_active();
    compacted_active = false;
  }

  {
    const auto post_scope = c.scope();
    const bool adapter_streamed = is_piece_streamed(weights_.adapter_piece());
    const AdapterWeights aw =
        (measuring || adapter_streamed) ? AdapterWeights{} : weights_.bind_adapters(weights_.resident_ptr(weights_.adapter_piece()));

    const AdapterWeights* paw = &aw;
    AdapterWeights streamed_aw{};
    if (adapter_streamed) {
      const std::size_t adapter_bytes = weights_.piece_bytes(weights_.adapter_piece());
      const nn::Workspace post_buf = c.alloc_ws(adapter_bytes);
      if (!measuring) {
        const Pieces& sp = weights_.stream_pieces();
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

    const int out_vid_rows = ended_compacted ? eff_main_video : in.sizes[0];
    if (out_vid_rows > 0 && !measuring) {
      tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(s_cur, paw->final_video_w, nullptr, in.video_out_f32,
                                                         out_vid_rows, mhc_dim, cfg.video_in_channels, k_rms_eps,
                                                         stream);
    }
    if (!measuring && ended_compacted && out_vid_rows < in.sizes[0]) {
      CUDA_CHECK(cudaMemsetAsync(in.video_out_f32 + std::size_t(out_vid_rows) * cfg.video_in_channels, 0,
                                 static_cast<std::size_t>(in.sizes[0] - out_vid_rows) * cfg.video_in_channels *
                                     sizeof(float),
                                 stream));
    }
    const int out_aud_rows = ended_compacted ? eff_main_audio : in.sizes[1];
    if (out_aud_rows > 0 && !measuring) {
      tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(s_cur + std::size_t(in.sizes[0]) * mhc_dim,
                                                         paw->final_audio_w, nullptr, in.audio_out_f32, out_aud_rows,
                                                         mhc_dim, cfg.audio_in_channels, k_rms_eps, stream);
    }
    if (!measuring && ended_compacted && out_aud_rows < in.sizes[1]) {
      CUDA_CHECK(cudaMemsetAsync(in.audio_out_f32 + std::size_t(out_aud_rows) * cfg.audio_in_channels, 0,
                                 static_cast<std::size_t>(in.sizes[1] - out_aud_rows) * cfg.audio_in_channels *
                                     sizeof(float),
                                 stream));
    }
  }
}

void Dit::forward(const ForwardInput& in, cudaStream_t stream) {
  TELA_CHECK(loaded_, "magi2 dit: forward called before load");
  TELA_CHECK(in.total_rows > 0 && in.valid_rows >= 0 && in.valid_rows <= in.total_rows,
             "magi2 dit: invalid sequence row counts");
  TELA_CHECK(in.sizes[0] + in.sizes[1] + in.sizes[2] == in.total_rows,
             "magi2 dit: modality sizes must sum to total_rows");

  if (is_cancelled()) throw model::CancelledError();
  const gpu::DeviceGuard dg(device_);
  const Config& cfg = weights_.config();
  const bool capturing_hessian = (hessian_capture_ != nullptr && hessian_capture_->is_recording_active());
  const ReuseStepInfo ri = capturing_hessian ? ReuseStepInfo{} : resolve_reuse_step(in, cfg);
  const bool reuse_step_active = ri.reuse_step_active;
  const int reuse_tail_rows = (reuse_step_active && ri.has_ref_gap) ? (ri.reusable + ri.eff_main_audio) : 0;

  const bool use_spark =
      in.spark_enabled && in.spark_topk > 0.0f && in.spark_topk < 1.0f &&
      resolve_spark_path(attn_dev_, spark_path_, in.valid_rows, cfg.q_heads, cfg.kv_heads, true).has_value();
  if (use_spark) {
    ensure_spark_perm(spark_sparse_rows(in.valid_rows, in.sizes, in.main_video_rows), in.video_grid, stream);
  }
  if (reuse_step_active && ri.has_ref_gap) {
    ensure_active_perm(ri.rbegin, stream);
  }
  prepare_workspace(in.total_rows, in.valid_rows, in.sizes, use_spark, reuse_tail_rows, in.qkv_chunk);
  if (!allow_w2_hoist_) note_magi2_w2_hoist_off();
  const ScratchConfig run_scratch{
      .moe_chunk = moe_token_chunk_,
      .reuse_tail_rows = reuse_tail_rows,
      .residency = ResidencyMode::live,
      .allow_w2_hoist = allow_w2_hoist_,
      .capturing_hessian = capturing_hessian,
  };
  lora::set_sigma(reinterpret_cast<float*>(sigma_arena_.at(0)), in.sigma, stream);

  const bool streamed = !weights_.stream_pieces().copies.empty();
  const bool want_graph = (!streamed && !capturing_hessian && !reuse_step_active && stream != nullptr &&
                           cuda_graph_mode_ != plan::CudaGraph::off);
  if (!streamed && !capturing_hessian && reuse_step_active && stream != nullptr &&
      cuda_graph_mode_ != plan::CudaGraph::off) {
    note_magi2_graph_bypass("reuse_cache");
  }

  bool fell_back_eager = false;
  if (want_graph) {
    const GraphKey key = make_graph_key(in, stream);
    if (graph_exec_ && graph_key_.has_value() && *graph_key_ == key) {
      CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream));
      ++graph_replays_;
      perf::state().record_graph_replay();
      return;
    }
    clear_graph();
    const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (begin_err != cudaSuccess) {
      (void)cudaGetLastError();
      if (cuda_graph_mode_ == plan::CudaGraph::on) CUDA_CHECK(begin_err);
      perf::state().record_graph_off(perf::k_off_capture_failed);
      fell_back_eager = true;
    } else {
      const std::atomic<bool>* saved_cancel = std::exchange(cancel_flag_, nullptr);
      model::StepObserver* saved_observer = std::exchange(observer_, nullptr);
      ScopeGuard restore_hooks([&] {
        cancel_flag_ = saved_cancel;
        observer_ = saved_observer;
      });
      model::detail::GraphHandle captured;
      cudaError_t end_err = cudaSuccess;
      bool capture_aborted = false;
      {
        model::detail::CaptureGuard cap_guard(stream);
        try {
          nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
          execute_forward(ctx, in, nullptr, stream, run_scratch);
        } catch (const std::exception& e) {
          cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
          (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
          if (cuda_graph_mode_ == plan::CudaGraph::on ||
              (cap_status != cudaStreamCaptureStatusInvalidated && !model::detail::is_capture_exception(e))) {
            throw;
          }
          cap_guard.disarm();
          cudaGraph_t discarded = nullptr;
          (void)cudaStreamEndCapture(stream, &discarded);
          if (discarded) (void)cudaGraphDestroy(discarded);
          (void)cudaGetLastError();
          capture_aborted = true;
        }
        if (!capture_aborted) {
          cap_guard.disarm();
          end_err = cudaStreamEndCapture(stream, &captured.graph);
        }
      }
      if (capture_aborted || end_err != cudaSuccess || captured.graph == nullptr) {
        (void)cudaGetLastError();
        if (cuda_graph_mode_ == plan::CudaGraph::on) {
          CUDA_CHECK(end_err != cudaSuccess ? end_err : cudaErrorStreamCaptureInvalidated);
        }
        perf::state().record_graph_off(perf::k_off_capture_failed);
        fell_back_eager = true;
      } else {
        model::detail::GraphExecHandle exec_guard;
        const cudaError_t inst_err = model::detail::instantiate_graph(&exec_guard.exec, captured.graph, stream);
        if (inst_err != cudaSuccess || exec_guard.exec == nullptr) {
          (void)cudaGetLastError();
          if (cuda_graph_mode_ == plan::CudaGraph::on) {
            CUDA_CHECK(inst_err != cudaSuccess ? inst_err : cudaErrorUnknown);
          }
          perf::state().record_graph_off(perf::k_off_capture_failed);
          fell_back_eager = true;
        } else {
          graph_exec_ = exec_guard.release();
          graph_key_ = key;
          ++graph_captures_;
          perf::state().record_graph_capture();
          CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream));
          return;
        }
      }
    }
  }

  if (!fell_back_eager) {
    if (cuda_graph_mode_ == plan::CudaGraph::off) {
      perf::state().record_graph_off(perf::k_off_user);
    } else if (streamed) {
      perf::state().record_graph_off(perf::k_off_streamed_blocks);
    } else if (reuse_step_active) {
      perf::state().record_graph_off(perf::k_off_dynamic_layout);
    } else if (stream == nullptr) {
      perf::state().record_graph_off(perf::k_off_default_stream);
    }
  }

  if (!streamed) {
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    execute_forward(ctx, in, nullptr, stream, run_scratch);
    return;
  }

  const Pieces& sp = weights_.stream_pieces();
  const int slots = (ring_slots_ > 0) ? ring_slots_ : weights_.min_ring_slots();
  const std::size_t post_off = checked::round_up(checked::mul(sp.slot_bytes, static_cast<std::size_t>(slots)), k_align);
  const std::size_t post_b = weights_.post_upload_scratch_bytes();
  const std::size_t need_ring = ring_arena_bytes(slots, sp.slot_bytes, post_b, k_align);
  TELA_CHECK(ring_arena_.capacity() >= need_ring, "magi2 dit: ring workspace undersized");

  const RingPostUpload* post_upload = weights_.post_upload();

  RingKey rkey{};
  rkey.pieces_ptr = reinterpret_cast<std::uintptr_t>(&sp);
  rkey.arena_ptr = reinterpret_cast<std::uintptr_t>(ring_arena_.at(0));
  rkey.slots = slots;
  rkey.slot_bytes = sp.slot_bytes;
  rkey.piece_count = sp.copies.size();
  rkey.tier_layout_hash = weights_.tier_layout_hash();
  rkey.uploader_ptr = reinterpret_cast<std::uintptr_t>(weights_.uploader());
  rkey.stream_ptr = reinterpret_cast<std::uintptr_t>(stream);
  rkey.post_scratch_bytes = post_b;
  rkey.post_upload_ptr = reinterpret_cast<std::uintptr_t>(post_upload);
  try {
    if (ring_ && ring_key_.has_value() && *ring_key_ == rkey) {
      ring_->reset(stream);
    } else {
      clear_ring();
      std::byte* post_scratch = (post_b > 0) ? (ring_arena_.at(0) + post_off) : nullptr;
      ring_ = std::make_unique<Ring>(sp, slots, ring_arena_.at(0), stream, weights_.uploader(), post_upload,
                                     post_scratch, post_b);
      ring_key_ = rkey;
    }
    PinnedUploader::ReadaheadGuard readahead(weights_.uploader(), &sp);
    ring_->prefetch();
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    execute_forward(ctx, in, ring_.get(), stream, run_scratch);
  } catch (...) {
    if (weights_.uploader() != nullptr) weights_.uploader()->stop_readahead();
    clear_ring();
    gpu::drain_teardown(stream);
    throw;
  }
}

}  // namespace tela::models::magi2

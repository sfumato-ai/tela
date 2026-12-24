#include "models/moss/vae.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/moss/kernels/vae_ops.h"
#include "nn/ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tela::models::moss {
namespace {

using vae_ops::Conv1x1W;

constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;
constexpr int k_attn_band_rows = 128;     // query rows per attention band chunk
constexpr std::size_t k_col_band_cap = std::size_t(96) << 20;  // im2col band buffer ceiling
constexpr std::size_t k_misc_scratch = std::size_t(96) << 20;  // attention bands / strips / slack

long lmaxl(long a, long b) noexcept { return a > b ? a : b; }
long lminl(long a, long b) noexcept { return a < b ? a : b; }
std::size_t align256(std::size_t bytes) noexcept { return (bytes + 255) & ~std::size_t(255); }

// Existence + dtype guard; shapes are asserted individually where each structural invariant lives.
const TensorView& tv_f32(const Safetensors& st, const std::string& key) {
  if (!st.has(key)) throw std::runtime_error("flux2_vae(moss): missing tensor " + key);
  const TensorView& tv = st.at(key);
  if (tv.dtype != Dtype::f32) throw std::runtime_error("flux2_vae(moss): " + key + " is not F32");
  return tv;
}

void require_rank(const std::string& key, const TensorView& tv, std::size_t rank) {
  if (tv.shape.size() != rank) throw std::runtime_error("flux2_vae(moss): " + key + " rank mismatch");
}

void require_dim(const std::string& key, const TensorView& tv, std::size_t axis, std::int64_t want) {
  if (axis >= tv.shape.size() || tv.shape[axis] != want) {
    throw std::runtime_error("flux2_vae(moss): " + key + " dim mismatch at axis " + std::to_string(axis));
  }
}

// ---- decode-assembly helpers ---------------------------------------------------------------------

// GroupNorm three-stage convenience (partial -> combine -> apply). eps fixed at the family
// constant; affine w/b may be null in principle but every site in this checkpoint carries both.
void run_gn(nn::Ctx& c, const float* x, int hw, int channels, const float* w, const float* b, bool silu, float* out,
            cudaStream_t stream) {
  auto sc = c.scope();
  const int groups = k_vae_groups;
  if (channels % groups != 0) throw std::invalid_argument("flux2_vae: channels not divisible by norm groups");
  const int c_per_g = channels / groups;
  const std::size_t ws = vae_ops::group_norm_stats_workspace_bytes(hw, groups);
  auto wsbuf = c.alloc_ws(ws);
  auto stats = c.alloc<float>(1, groups * 2);
  if (c.is_measuring()) return;
  const long n_chunks = vae_ops::group_norm_chunk_count(hw);
  float* sq = reinterpret_cast<float*>(wsbuf.data);
  float* sm = sq + static_cast<std::size_t>(groups) * static_cast<std::size_t>(n_chunks);
  vae_ops::group_norm_partial_f32(sq, sm, wsbuf.data, x, hw, c_per_g, groups, 0, stream);
  vae_ops::group_norm_combine_f32(stats.data, sq, sm, hw, c_per_g, groups, k_vae_gn_eps, stream);
  vae_ops::group_norm_apply_f32(out, x, stats.data, w, b, hw, c_per_g, groups, silu, stream);
}

// conv3x3 pad1 stride1 via im2col bands + SGEMM. Weight layout [cout][cin*9] is exactly the torch
// OIHW contiguous memory reinterpreted -- zero-copy pack (the im2col column order [i][ky][kx] was
// chosen to match). Bias rides as its own NCHW-plane elementwise op mirroring torch's materialized
// bias add (one extra fp32 rounding vs fused epilogues; disclosed under J4). Output is a full
// NCHW plane [cout][h_out*w_out]; spatial extent doubles under nearest_up_2x_out (Upsample2D
// fusion inside the gather kernel).
void conv3x3_gemm(nn::Ctx& c, const float* w_packed, const float* bias, const float* x, int h_in, int w_in, int cin,
                  int cout, bool nearest_up_out, float* out, cudaStream_t stream) {
  auto sc = c.scope();
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  // Band buffers are sized GEOMETRICALLY -- allocate them in BOTH phases so the measuring pass
  // sees the true peak (an is_measuring early-return would silently undercount them).
  const int w_cols = nearest_up_out ? 2 * w_in : w_in;
  const int h_out = nearest_up_out ? 2 * h_in : h_in;
  const long cols = static_cast<long>(9) * cin;
  const long row_cap = lmaxl(1L, static_cast<long>(k_col_band_cap) / (cols * sizeof(float) * static_cast<long>(w_cols)));
  const int band_rows = static_cast<int>(lminl(row_cap, static_cast<long>(w_cols)));
  auto col = c.alloc<float>(static_cast<int>(band_rows * w_cols), static_cast<int>(cols));
  auto strip = c.alloc<float>(static_cast<int>(band_rows * w_cols), cout);
  if (c.is_measuring()) return;
  for (int y0 = 0; y0 < h_out;) {
    const int rows = static_cast<int>(lminl(band_rows, static_cast<long>(h_out - y0)));
    const long band_px = static_cast<long>(rows) * w_cols;
    vae_ops::im2col_band_f32(col.data, x, h_in, w_in, cin, y0, y0 + rows, nearest_up_out, stream);
    linear::sgemm_rm(/*trans_a=*/false, /*trans_b=*/true, static_cast<int>(band_px), cout, static_cast<int>(cols),
                     1.0f, col.data, static_cast<int>(cols), w_packed, static_cast<int>(cols), 0.0f, strip.data,
                     cout, /*use_tf32=*/false, ws.data, ws.bytes, stream);
    vae_ops::scatter_strip_f32(out, strip.data, w_cols, h_out * w_cols, y0, static_cast<int>(band_px), cout, stream);
    y0 += rows;
  }
  vae_ops::bias_add_plane_nchw(out, bias, static_cast<long>(h_out) * w_cols, cout, stream);
}

// ResnetBlock2D transcription (diffusers raw source): GN->SiLU->conv3x3 -> GN->SiLU->conv3x3,
// residual added at the end -- IDENTITY when cin == cout, 1x1 conv_shortcut when cin != cout
// (`hidden_states = hidden_states + self.conv2(...)` ALWAYS fires; the shortcut merely replaces
// the identity projection). Torch materializes the sum out-of-place, so `out` must differ from
// `x`; the caller ping-pongs two persistent slabs. Allocation order respects LIFO scope pops:
// persistent-horizon buffers first, per-resnet transients nested deepest-first so intermediate
// planes rewind between resnets.
void run_resnet(nn::Ctx& c, const Flux2VaeResnet& r, const float* x, int h, int w, int cin, float* out,
                cudaStream_t stream) {
  auto outer = c.scope();
  const int hw = h * w;
  const int cout = r.cout1;
  const bool has_sc = r.shortcut_w != nullptr;

  auto h2 = c.alloc<float>(cout, hw);       // lives past t1's window
  const float* sc_buf = has_sc ? c.alloc<float>(cout, hw).data : nullptr;
  {
    auto t1 = c.alloc<float>(cin, hw);      // transient: dies before the norm2/conv2 phase
    // run_gn / conv3x3_gemm self-guard under measuring; only the RAW kernel legs need the guard.
    if (has_sc && !c.is_measuring()) {
      vae_ops::conv1x1_f32(const_cast<float*>(sc_buf), x, Conv1x1W{r.shortcut_w, r.shortcut_b}, hw, cin, cout,
                           stream);
    }
    run_gn(c, x, hw, cin, r.norm1_w, r.norm1_b, true, t1.data, stream);
    conv3x3_gemm(c, r.conv1_w, r.conv1_b, t1.data, h, w, cin, cout, false, h2.data, stream);
  }
  run_gn(c, h2.data, hw, cout, r.norm2_w, r.norm2_b, true, h2.data, stream);
  conv3x3_gemm(c, r.conv2_w, r.conv2_b, h2.data, h, w, cout, cout, false, out, stream);
  if (!c.is_measuring()) {
    // The residual add ALWAYS fires (diffusers: hidden_states = hidden_states + conv2(...)). When no
    // 1x1 projection exists, identity means adding the resnet input plane itself -- which lives in
    // `x`. Contract: callers must therefore guarantee out != x (the ping-pong slabs in decode give
    // exactly that), so an elementwise add of x into out is safe regardless of aliasing of other
    // transient buffers. Correctness note: an earlier revision gated this add on has_sc, silently
    // dropping the identity residual at every cin==cout site (mid resnets, up0/up1 resnets) -- the
    // stage-diff probe caught it as mid r0_out rms 0.5598 == conv2-only vs HF 1.2785 after residual.
    const float* resid_src = has_sc ? sc_buf : x;
    vae_ops::add_f32_inplace(out, resid_src, static_cast<std::size_t>(cout) * hw, stream);
  }
}

// One Linear leg on pixel-major buffers: y[rows,cout] = x[rows,cin] . W[cout,cin]^T + b, where
// W stays in native torch Linear layout ([cout][cin] row-major == trans_b=true for sgemm_rm).
void linear_pxc(nn::Ctx& c, const float* wx, const float* bias, const float* x, int rows, int cin, int cout,
                float* y, cudaStream_t stream) {
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (!c.is_measuring()) {
    linear::sgemm_rm(/*trans_a=*/false, /*trans_b=*/true, rows, cout, cin, 1.0f, x, cin, wx, cin, 0.0f, y, cout,
                     /*use_tf32=*/false, ws.data, ws.bytes, stream);
    vae_ops::bias_add_rowwise_f32(y, bias, rows, cout, stream);
  }
}

// Mid AttnBlock transcription: GroupNorm(affine, no activation) -> single-head SDPA
// (scale=1/sqrt(C)) over all HW tokens treated as pixels -> to_out projection -> residual add.
// The N^2 score matrix is never fully materialized: query bands of k_attn_band_rows rows stream
// through GEMM -> full-row softmax -> GEMM (each band's softmax sees its COMPLETE row width, so
// no online-softmax rescaling machinery is needed at all). All projections ride the same
// sgemm_rm(false,true) path with separate bias adds -- matching torch's separately-materialized
// Linear bias structure. NCHW <-> pixel-major crossings use blocked transposes.
void run_mid_attn(nn::Ctx& c, const Flux2VaeAttn& a, float* x, int hw, int channels, cudaStream_t stream) {
  auto outer = c.scope();
  const int ch = channels;

  // Persistent-horizon buffers first (LIFO discipline), transients nested inside.
  auto qpx = c.alloc<float>(hw, ch);
  auto kpx = c.alloc<float>(hw, ch);
  auto vpx = c.alloc<float>(hw, ch);
  auto qx = c.alloc<float>(hw, ch);
  auto opx = c.alloc<float>(hw, ch);   // attention output, pixel-major (bands tile it disjointly)
  auto onchw = c.alloc<float>(ch, hw); // residual-shaped staging before the add-back

  {  // transient window: GN scratch + band loop + to_out staging
    auto t = c.alloc<float>(ch, hw);
    run_gn(c, x, hw, ch, a.norm_w, a.norm_b, false, t.data, stream);
    if (!c.is_measuring()) vae_ops::transpose_nchw_to_pxc_f32(qpx.data, t.data, hw, ch, stream);
    linear_pxc(c, a.q_w, a.q_b, qpx.data, hw, ch, ch, qx.data, stream);
    linear_pxc(c, a.k_w, a.k_b, qpx.data, hw, ch, ch, kpx.data, stream);
    linear_pxc(c, a.v_w, a.v_b, qpx.data, hw, ch, ch, vpx.data, stream);

    const float scale = 1.0f / std::sqrt(static_cast<float>(ch));
    for (int y0 = 0; y0 < hw;) {
      const int rows = static_cast<int>(lminl(static_cast<long>(k_attn_band_rows), static_cast<long>(hw - y0)));
      auto sb = c.alloc<float>(rows, hw);  // [band, N] score/prob strip
      auto ob = c.alloc<float>(rows, ch);  // [band, C] output strip
      if (!c.is_measuring()) {
        // S = Q_band . K^T   ([band,C] x [N,C]^T -> [band,N])
        linear::sgemm_rm(/*trans_a=*/false, /*trans_b=*/true, rows, hw, ch, 1.0f,
                         qx.data + static_cast<long>(y0) * ch, ch, kpx.data, ch, 0.0f, sb.data, hw,
                         /*use_tf32=*/false, nullptr, 0, stream);
        vae_ops::row_softmax_scaled_f32(sb.data, rows, hw, scale, stream);
        // O_band = P_band . V      ([band,N] x [N,C] -> [band,C]); V needs no transpose leg.
        linear::sgemm_rm(/*trans_a=*/false, /*trans_b=*/false, rows, ch, hw, 1.0f, sb.data, hw, vpx.data, ch, 0.0f,
                         ob.data, ch, /*use_tf32=*/false, nullptr, 0, stream);
        cudaMemcpyAsync(opx.data + static_cast<long>(y0) * ch, ob.data,
                        static_cast<std::size_t>(rows) * ch * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      }
      y0 += rows;
    }

    // SDPA result passes through to_out while still pixel-major, crosses back to NCHW, and merges
    // into the residual -- exactly the AttnBlock chain (attn output added to its input).
    auto proj = c.alloc<float>(hw, ch);
    linear_pxc(c, a.out_w, a.out_b, opx.data, hw, ch, ch, proj.data, stream);
    if (!c.is_measuring()) {
      vae_ops::transpose_pxc_to_nchw_f32(onchw.data, proj.data, hw, ch, stream);
      vae_ops::add_f32_inplace(x, onchw.data, static_cast<std::size_t>(ch) * hw, stream);
    }
  }
}

// Strict structural probe for the released FLUX.2-family checkpoint (MOSS-Image VAE): every key
// the decoder path consumes must exist as F32 with the family-invariant shape. Channel schedule is
// DERIVED from the shapes (no hardcoded 384/192/96) but cross-checked against the transition
// invariants observed in the released weights (shortcut present iff cin != cout, up_blocks.3 has
// no upsampler, final GN channels divisible by norm groups).
struct VaeSkeleton {
  int packed_channels = 0;   // bn dim == DiT latent width (128 here)
  int latent_channels = 0;   // packed / 4 (shuffle target)
  int base_dim = 0;          // conv_in output width
  int final_channels = 0;    // conv_norm_out / conv_out input width
};

VaeSkeleton probe_skeleton(const Safetensors& st) {
  VaeSkeleton sk{};
  const TensorView& bn_m = tv_f32(st, "bn.running_mean");
  require_rank("bn.running_mean", bn_m, 1);
  sk.packed_channels = static_cast<int>(bn_m.shape[0]);
  require_dim("bn.running_var", tv_f32(st, "bn.running_var"), 0, sk.packed_channels);
  if (sk.packed_channels <= 0 || sk.packed_channels % 4 != 0) {
    throw std::runtime_error("flux2_vae(moss): bn dim not a positive multiple of patch area 4");
  }
  sk.latent_channels = sk.packed_channels / 4;

  const TensorView& cin_w = tv_f32(st, "decoder.conv_in.weight");
  require_rank("decoder.conv_in.weight", cin_w, 4);
  require_dim("decoder.conv_in.weight", cin_w, 2, 3);
  require_dim("decoder.conv_in.weight", cin_w, 3, 3);
  require_dim("decoder.conv_in.weight", cin_w, 1, sk.latent_channels);
  sk.base_dim = static_cast<int>(cin_w.shape[0]);
  require_dim("decoder.conv_in.bias", tv_f32(st, "decoder.conv_in.bias"), 0, sk.base_dim);

  const TensorView& pq = tv_f32(st, "post_quant_conv.weight");
  require_rank("post_quant_conv.weight", pq, 4);
  require_dim("post_quant_conv.weight", pq, 0, sk.latent_channels);
  require_dim("post_quant_conv.weight", pq, 1, sk.latent_channels);
  require_dim("post_quant_conv.weight", pq, 2, 1);
  require_dim("post_quant_conv.weight", pq, 3, 1);

  // mid block: two resnets + one attention at base_dim
  for (int i = 0; i < 2; ++i) {
    const std::string p = "decoder.mid_block.resnets." + std::to_string(i);
    require_dim((p + ".norm1.weight").c_str(), tv_f32(st, p + ".norm1.weight"), 0, sk.base_dim);
    require_dim((p + ".conv1.weight").c_str(), tv_f32(st, p + ".conv1.weight"), 0, sk.base_dim);
    require_dim((p + ".conv1.weight").c_str(), tv_f32(st, p + ".conv1.weight"), 1, sk.base_dim);
    require_dim((p + ".conv2.weight").c_str(), tv_f32(st, p + ".conv2.weight"), 1, sk.base_dim);
  }
  {  // attn pre-norm affine is a VECTOR [C]; the four Linear legs are matrices [C,C].
    const std::string gn = "decoder.mid_block.attentions.0.group_norm.weight";
    require_rank(gn.c_str(), tv_f32(st, gn), 1);
    require_dim(gn.c_str(), tv_f32(st, gn), 0, sk.base_dim);
    for (const char* suf : {".to_q.weight", ".to_k.weight", ".to_v.weight", ".to_out.0.weight"}) {
      const std::string k = std::string("decoder.mid_block.attentions.0") + suf;
      require_rank(k.c_str(), tv_f32(st, k), 2);
      require_dim(k.c_str(), tv_f32(st, k), 0, sk.base_dim);
      require_dim(k.c_str(), tv_f32(st, k), 1, sk.base_dim);
    }
  }

  // up blocks: 3 resnets each with derived channel transitions; upsamplers absent only at level 3
  int running = sk.base_dim;
  for (int lvl = 0; lvl < 4; ++lvl) {
    for (int r = 0; r < 3; ++r) {
      const std::string p = "decoder.up_blocks." + std::to_string(lvl) + ".resnets." + std::to_string(r);
      const std::string ck = p + ".conv1.weight";
      const TensorView& cw = tv_f32(st, ck);
      require_rank(ck.c_str(), cw, 4);
      require_dim(ck.c_str(), cw, 1, running);
      const int co = static_cast<int>(cw.shape[0]);
      require_dim((p + ".norm1.weight").c_str(), tv_f32(st, p + ".norm1.weight"), 0, running);
      const bool has_sc = st.has(p + ".conv_shortcut.weight");
      if ((co != running) != has_sc) {
        throw std::runtime_error("flux2_vae(moss): " + p + " shortcut/transition invariant violated");
      }
      if (has_sc) {
        require_dim((p + ".conv_shortcut.weight").c_str(), tv_f32(st, p + ".conv_shortcut.weight"), 0, co);
        require_dim((p + ".conv_shortcut.weight").c_str(), tv_f32(st, p + ".conv_shortcut.weight"), 1, running);
      }
      require_dim((p + ".norm2.weight").c_str(), tv_f32(st, p + ".norm2.weight"), 0, co);
      running = co;
    }
    const bool has_up = st.has("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.weight");
    if (has_up != (lvl < 3)) {
      throw std::runtime_error("flux2_vae(moss): upsampler presence pattern deviates from the family schedule");
    }
    if (has_up) {
      const std::string uk = "decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.weight";
      require_dim(uk.c_str(), tv_f32(st, uk), 0, running);
      require_dim(uk.c_str(), tv_f32(st, uk), 1, running);
    }
  }
  sk.final_channels = running;
  require_dim("decoder.conv_norm_out.weight", tv_f32(st, "decoder.conv_norm_out.weight"), 0, sk.final_channels);
  const TensorView& cout_w = tv_f32(st, "decoder.conv_out.weight");
  require_rank("decoder.conv_out.weight", cout_w, 4);
  require_dim("decoder.conv_out.weight", cout_w, 0, 3);
  require_dim("decoder.conv_out.weight", cout_w, 1, sk.final_channels);
  return sk;
}

}  // namespace -- helpers/helpers-only above; class-member definitions below live at namespace
         // tela::models::moss scope (they define methods of the header-declared class).

// Two-phase loader: phase A probes shapes and lays out offsets on host; phase B uploads every
// tensor through one pinned batch. conv weights need NO repack -- [cout][cin*9] row-major is
// exactly torch OIHW contiguous memory (the im2col column order was chosen to match).
void Flux2VaeDecoder::load(const Safetensors& st, cudaStream_t stream) {
  reset();
  const VaeSkeleton sk = probe_skeleton(st);

  struct Slot {
    std::string key;
    std::size_t elems = 0;
    std::size_t offset = 0;
  };
  std::vector<Slot> slots;
  std::size_t cursor = 0;
  auto add = [&](const std::string& key) {
    const TensorView& tv = tv_f32(st, key);
    std::size_t elems = 1;
    for (const std::int64_t d : tv.shape) elems *= static_cast<std::size_t>(d);
    slots.push_back(Slot{key, elems, cursor});
    cursor = align256(cursor + elems * sizeof(float));
  };
  auto collect_resnet = [&](const std::string& p, bool with_shortcut) {
    add(p + ".norm1.weight");
    add(p + ".norm1.bias");
    add(p + ".conv1.weight");
    add(p + ".conv1.bias");
    add(p + ".norm2.weight");
    add(p + ".norm2.bias");
    add(p + ".conv2.weight");
    add(p + ".conv2.bias");
    if (with_shortcut) {
      add(p + ".conv_shortcut.weight");
      add(p + ".conv_shortcut.bias");
    }
  };

  add("bn.running_mean");
  add("bn.running_var");
  add("post_quant_conv.weight");
  add("post_quant_conv.bias");
  // conv_in carries no norms in this family -- only its conv pair exists in the checkpoint.
  add("decoder.conv_in.weight");
  add("decoder.conv_in.bias");
  collect_resnet("decoder.mid_block.resnets.0", false);
  collect_resnet("decoder.mid_block.resnets.1", false);
  for (const char* s : {"weight", "bias"}) {
    add(std::string("decoder.mid_block.attentions.0.group_norm.") + s);
  }
  for (const char* leg : {"to_q", "to_k", "to_v", "to_out.0"}) {
    add(std::string("decoder.mid_block.attentions.0.") + leg + ".weight");
    add(std::string("decoder.mid_block.attentions.0.") + leg + ".bias");
  }
  int running = sk.base_dim;
  for (int lvl = 0; lvl < 4; ++lvl) {
    for (int r = 0; r < 3; ++r) {
      const std::string p = "decoder.up_blocks." + std::to_string(lvl) + ".resnets." + std::to_string(r);
      const int cin_prev = running;
      running = static_cast<int>(st.at(p + ".conv1.weight").shape[0]);
      collect_resnet(p, running != cin_prev);
    }
    if (lvl < 3) {
      add("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.weight");
      add("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.bias");
    }
  }
  add("decoder.conv_norm_out.weight");
  add("decoder.conv_norm_out.bias");
  add("decoder.conv_out.weight");
  add("decoder.conv_out.bias");

  arena_.resize(cursor);
  arena_bytes_ = cursor;

  PinnedUploader up("flux2_vae_moss");
  PinnedUploader::DrainGuard drain(up);
  std::vector<DevCopy> copies;
  copies.reserve(slots.size());
  for (const Slot& s : slots) {
    copies.push_back({arena_.at(s.offset), st.slice(st.at(s.key))});
  }
  up.upload_batch(copies, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::unordered_map<std::string, std::size_t> off_of_key;
  off_of_key.reserve(slots.size());
  for (std::size_t i = 0; i < slots.size(); ++i) off_of_key.emplace(slots[i].key, slots[i].offset);
  auto F = [&](const std::string& key) -> const float* {
    const auto it = off_of_key.find(key);
    if (it == off_of_key.end()) throw std::runtime_error("flux2_vae(moss): internal slot missing for " + key);
    return reinterpret_cast<const float*>(arena_.at(it->second));
  };

  packed_channels_ = sk.packed_channels;
  latent_channels_ = sk.latent_channels;
  base_dim_ = sk.base_dim;
  bn_mean_ = F("bn.running_mean");
  bn_var_ = F("bn.running_var");
  post_quant_w_ = F("post_quant_conv.weight");
  post_quant_b_ = F("post_quant_conv.bias");

  // conv_in is a plain conv leg (no norms, no second conv): its struct slot carries just the
  // conv1 pair plus cout, and the assembler calls conv3x3_gemm on it directly.
  conv_in_ = Flux2VaeResnet{};
  conv_in_.conv1_w = F("decoder.conv_in.weight");
  conv_in_.conv1_b = F("decoder.conv_in.bias");
  conv_in_.cout1 = base_dim_;

  auto bind_resnet = [&](Flux2VaeResnet& dst, const std::string& p, int cin, int co) {
    dst = Flux2VaeResnet{};
    dst.norm1_w = F(p + ".norm1.weight");
    dst.norm1_b = F(p + ".norm1.bias");
    dst.norm2_w = F(p + ".norm2.weight");
    dst.norm2_b = F(p + ".norm2.bias");
    dst.conv1_w = F(p + ".conv1.weight");
    dst.conv1_b = F(p + ".conv1.bias");
    dst.conv2_w = F(p + ".conv2.weight");
    dst.conv2_b = F(p + ".conv2.bias");
    dst.cout1 = co;
    if (cin != co) {
      dst.shortcut_w = F(p + ".conv_shortcut.weight");
      dst.shortcut_b = F(p + ".conv_shortcut.bias");
    }
  };
  bind_resnet(mid_resnets_[0], "decoder.mid_block.resnets.0", base_dim_, base_dim_);
  bind_resnet(mid_resnets_[1], "decoder.mid_block.resnets.1", base_dim_, base_dim_);

  mid_attn_ = Flux2VaeAttn{};
  mid_attn_.norm_w = F("decoder.mid_block.attentions.0.group_norm.weight");
  mid_attn_.norm_b = F("decoder.mid_block.attentions.0.group_norm.bias");
  mid_attn_.q_w = F("decoder.mid_block.attentions.0.to_q.weight");
  mid_attn_.q_b = F("decoder.mid_block.attentions.0.to_q.bias");
  mid_attn_.k_w = F("decoder.mid_block.attentions.0.to_k.weight");
  mid_attn_.k_b = F("decoder.mid_block.attentions.0.to_k.bias");
  mid_attn_.v_w = F("decoder.mid_block.attentions.0.to_v.weight");
  mid_attn_.v_b = F("decoder.mid_block.attentions.0.to_v.bias");
  mid_attn_.out_w = F("decoder.mid_block.attentions.0.to_out.0.weight");
  mid_attn_.out_b = F("decoder.mid_block.attentions.0.to_out.0.bias");

  int chan_run = base_dim_;  // binding-phase channel walk (probe phase keeps its own counter)
  for (int lvl = 0; lvl < 4; ++lvl) {
    up_levels_[lvl] = Flux2VaeUpLevel{};
    for (int r = 0; r < 3; ++r) {
      const std::string p = "decoder.up_blocks." + std::to_string(lvl) + ".resnets." + std::to_string(r);
      const int cin = chan_run;
      const int co = static_cast<int>(st.at(p + ".conv1.weight").shape[0]);
      bind_resnet(up_levels_[lvl].resnets[r], p, cin, co);
      chan_run = co;
    }
    if (lvl < 3) {
      up_levels_[lvl].has_upsampler = true;
      up_levels_[lvl].up_w =
          F("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.weight");
      up_levels_[lvl].up_b = F("decoder.up_blocks." + std::to_string(lvl) + ".upsamplers.0.conv.bias");
    }
  }

  final_norm_w_ = F("decoder.conv_norm_out.weight");
  final_norm_b_ = F("decoder.conv_norm_out.bias");
  conv_out_w_ = F("decoder.conv_out.weight");  // [3][final*9] == torch OIHW natural flatten
  conv_out_b_ = F("decoder.conv_out.bias");
}

Flux2VaeDecoder::~Flux2VaeDecoder() noexcept { reset(); }

void Flux2VaeDecoder::reset() noexcept {
  arena_.release();
  arena_bytes_ = 0;
  packed_channels_ = latent_channels_ = base_dim_ = 0;
  bn_mean_ = nullptr;
  bn_var_ = nullptr;
  post_quant_w_ = nullptr;
  post_quant_b_ = nullptr;
  conv_in_ = Flux2VaeResnet{};
  mid_resnets_[0] = Flux2VaeResnet{};
  mid_resnets_[1] = Flux2VaeResnet{};
  mid_attn_ = Flux2VaeAttn{};
  for (auto& lv : up_levels_) lv = Flux2VaeUpLevel{};
  final_norm_w_ = nullptr;
  final_norm_b_ = nullptr;
  conv_out_w_ = nullptr;
  conv_out_b_ = nullptr;
}

namespace {

// Persistent ping-pong slab sizing: the largest activation plane any stage ever needs. The up
// chain walks resolutions (2L)<<lvl with the derived channel schedule; widest products come from
// the late levels. Computed generically from the loaded structs so odd schedules still size right.
long max_slab_elems_of(const Flux2VaeDecoder& vae, int lh, int lw) noexcept {
  long best = static_cast<long>(vae.base_dim()) * (2L * lh) * (2L * lw);  // entry/mid planes
  long chan = vae.base_dim();
  for (int lvl = 0; lvl < 4; ++lvl) {
    for (int r = 0; r < 3; ++r) {
      chan = vae.up(lvl).resnets[r].cout1;
      best = lmaxl(best, chan * static_cast<long>(2 * lh << lvl) * static_cast<long>(2 * lw << lvl));
    }
    if (vae.up(lvl).has_upsampler) {
      best = lmaxl(best, chan * static_cast<long>(2 * lh << (lvl + 1)) * static_cast<long>(2 * lw << (lvl + 1)));
    }
  }
  return best;
}

// Transient-window sizing: worst simultaneous transient set across resnet stages plus the
// attention machinery at the entry resolution (t1 + h2 + shortcut ≈ transient triple per stage;
// attention ~7 pixel-major buffers of entry channels).
long max_transient_elems_of(const Flux2VaeDecoder& vae, int lh, int lw) noexcept {
  long best = 0;
  long chan = vae.base_dim();
  for (int lvl = 0; lvl < 4; ++lvl) {
    for (int r = 0; r < 3; ++r) {
      const Flux2VaeResnet& rr = vae.up(lvl).resnets[r];
      const long px = static_cast<long>(2 * lh << lvl) * static_cast<long>(2 * lw << lvl);
      best = lmaxl(best, px * (chan + 3LL * rr.cout1));
      chan = rr.cout1;
    }
  }
  const long entry_px = static_cast<long>(2 * lh) * (2 * lw);
  best = lmaxl(best, 8LL * vae.base_dim() * entry_px);
  return best;
}

}  // namespace -- sizing helpers stay internal; the public faces below need external linkage.

std::size_t decode_working_bytes(int latent_h, int latent_w, int packed_c) noexcept {
  // Caller-side budget hint. NOTE: this overload has no access to the loaded channel schedule; it
  // assumes the released FLUX.2-family geometry (base=384 mid planes dominate the slab side).
  // The probe path instead MEASURES the true peak through nn::Ctx::measure before materializing.
  const long lh = latent_h > 0 ? latent_h : 0;
  const long lw = latent_w > 0 ? latent_w : 0;
  const long zl = packed_c / 4;
  const long base = 384;
  long slab = base * (2 * lh) * (2 * lw);
  long chan = base;
  for (int lvl = 0; lvl < 4; ++lvl) {
    for (int r = 0; r < 3; ++r) {
      // released schedule: 384,384,384 | 384->192,192,192 | 192->96,96,96
      const int co = (lvl == 2 && r == 0) ? 192 : (lvl == 3 && r == 0) ? 96 : static_cast<int>(chan);
      chan = co;
      slab = lmaxl(slab, chan * (2 * lh << lvl) * (2 * lw << lvl));
    }
  }
  const long bytes_per_float = 4;
  std::size_t total = static_cast<std::size_t>((2 * slab + slab) * bytes_per_float) + k_col_band_cap +
                      k_misc_scratch + 2 * k_blas_ws_bytes;
  total += static_cast<std::size_t>((zl + base) * (2 * lh) * (2 * lw) * bytes_per_float) * 2;  // frontend legs
  return total;
}

// Device-side scratch pool owned by THIS translation unit: kept resident across calls and only
// grown, never shrunk -- repeated decodes (per-prompt batch) reuse the peak sized once. Serialized
// through a mutex: one decode at a time per process (the engine's image path is single-flight
// anyway; documented on the public face).
namespace {
struct DevPool {
  void* ptr = nullptr;
  std::size_t bytes = 0;
  ~DevPool() {
    if (ptr) (void)cudaFree(ptr);
  }
  void ensure(std::size_t need) {
    if (need <= bytes) return;
    if (ptr) (void)cudaFree(ptr);
    CUDA_CHECK(cudaMalloc(&ptr, need));
    bytes = need;
  }
};
DevPool& pool() {
  static DevPool p;
  return p;
}
std::mutex& pool_mutex() {
  static std::mutex m;
  return m;
}
}  // namespace

std::vector<std::uint8_t> decode_flux2_rgb(const Flux2VaeDecoder& vae, const float* z_packed_chw_dev, int latent_h,
                                           int latent_w, int packed_c, cudaStream_t stream) {
  if (!vae.loaded()) throw std::invalid_argument("flux2_vae(moss): decoder weights not loaded");
  if (!z_packed_chw_dev || latent_h <= 0 || latent_w <= 0) {
    throw std::invalid_argument("flux2_vae(moss): invalid packed latent geometry");
  }
  if (packed_c != vae.packed_channels()) {
    throw std::invalid_argument("flux2_vae(moss): packed channel count disagrees with loaded VAE");
  }

  const int s0h = 2 * latent_h;   // shuffled extent == entry resolution
  const int s0w = 2 * latent_w;
  const int zl = packed_c / 4;
  const int base = vae.base_dim();
  const long slab_elems = max_slab_elems_of(vae, latent_h, latent_w);

  // Serialize the whole decode: measure -> grow pool -> materialize -> D2H all share one pooled
  // arena, so concurrent callers must not interleave (engine image path is single-flight anyway).
  std::lock_guard<std::mutex> guard(pool_mutex());

  // Device-side terminals of one pass; only meaningful on the materializing call.
  struct DecodeOut {
    float* rgbpx = nullptr;       // full-res HWC fp32 straight out of conv_out
    std::uint8_t* rgb_u8 = nullptr;  // clamped/scaled bytes == the D2H source
  };
  DecodeOut out_dev{};

  auto run = [&](nn::Ctx& c) {
    // Persistent ping-pong slabs allocated FIRST so every stage's output has a home while that
    // stage's transient leg buffers rewind behind it (LIFO discipline, ideogram4 decode_tile form).
    auto slab_a = c.alloc<float>(slab_elems, 1);
    auto slab_b = c.alloc<float>(slab_elems, 1);
    float* A = slab_a.data;
    float* B = slab_b.data;

    // Diagnostic face (env-gated, behaviour-neutral when unset): CHW fp32 snapshot of a
    // stage output at fixed resolution/channel count, for the external-truth differential (the HF
    // side dumps its stage hooks to npy files). Only ever fires on the
    // materializing pass -- is_measuring() skips kernel work but the dump guard below re-checks it.
    const char* dump_dir_vae = std::getenv("TELA_MOSS_VAE_DUMP_STAGES");
    auto snap_chw = [&](const char* name, const float* src, int h, int w, int ch) {
      if (!dump_dir_vae || c.is_measuring()) return;
      std::vector<float> buf(std::size_t(ch) * h * w);
      for (int cch = 0; cch < ch; ++cch)
        for (int y = 0; y < h; ++y)
          CUDA_CHECK(cudaMemcpyAsync(buf.data() + (std::size_t(cch) * h + y) * w, src + (std::size_t(cch) * h + y) * w,
                                     std::size_t(w) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      FILE* f = std::fopen((std::string(dump_dir_vae) + "/" + name + ".f32").c_str(), "wb");
      if (f) { std::fwrite(buf.data(), sizeof(float), buf.size(), f); std::fclose(f); }
      double sq = 0, mx = 0;
      for (float v : buf) { sq += double(v) * v; mx = std::max(mx, double(std::fabs(v))); }
      std::printf("[vae-dump %s] shape=(%d,%d,%d) rms=%.5f absmax=%.4f\n", name, h, w, ch,
                  std::sqrt(sq / double(buf.size())), mx);
      std::fflush(stdout);
    };

    {  // ---- latent frontend (:431-436): BN denorm + patch shuffle -> post_quant_conv -> conv_in.
         // Result lands directly in slab A; the three leg buffers die with this scope.
      auto sc = c.scope();
      auto z_shuf = c.alloc<float>(zl, s0h * s0w);
      if (!c.is_measuring()) {
        vae_ops::denorm_shuffle_f32(z_shuf.data, z_packed_chw_dev, vae.bn_mean(), vae.bn_var(), k_vae_bn_eps, packed_c,
                                    latent_h, latent_w, stream);
      }
      auto pq = c.alloc<float>(zl, s0h * s0w);
      if (!c.is_measuring()) {
        vae_ops::conv1x1_f32(pq.data, z_shuf.data, Conv1x1W{vae.post_quant_w(), vae.post_quant_b()}, s0h * s0w, zl, zl,
                             stream);
      }
      conv3x3_gemm(c, vae.conv_in().conv1_w, vae.conv_in().conv1_b, pq.data, s0h, s0w, zl, base, false, A, stream);
      snap_chw("stage_conv_in", A, s0h, s0w, base);  // HF hook decoder.conv_in -> [base, s0h, s0w]
    }

    float* cur = A;
    float* oth = B;
    auto ping = [&]() noexcept {
      float* t = cur;
      cur = oth;
      oth = t;
    };

    // ---- mid: resnet -> attn (residual merges inside `cur`) -> resnet, all at entry resolution.
    const int hw0 = s0h * s0w;
    run_resnet(c, vae.mid_resnet(0), cur, s0h, s0w, base, oth, stream);
    ping();
    snap_chw("stage_mid_r0_out", cur, s0h, s0w, base);  // mid resnet0 exit (pre-attn residual level)
    run_mid_attn(c, vae.mid_attn(), cur, hw0, base, stream);
    snap_chw("stage_mid_attn_out", cur, s0h, s0w, base);  // after attn residual merge
    run_resnet(c, vae.mid_resnet(1), cur, s0h, s0w, base, oth, stream);
    ping();
    snap_chw("stage_mid_block_out", cur, s0h, s0w, base);  // HF hook decoder.mid_block exit

    // ---- up chain: per level 3 resnets (channels walk down at each r==0 transition), then the
    // fused nearest-upsample + conv3x3 where present (Upsample2D graph order: resnets first).
    int hres = s0h, wres = s0w;
    int chan = base;
    for (int lvl = 0; lvl < Flux2VaeDecoder::levels(); ++lvl) {
      const Flux2VaeUpLevel& lv = vae.up(lvl);
      for (int r = 0; r < 3; ++r) {
        const Flux2VaeResnet& rr = lv.resnets[r];
        const int cin_r = (r == 0) ? chan : rr.cout1;
        run_resnet(c, rr, cur, hres, wres, cin_r, oth, stream);
        ping();
        chan = rr.cout1;
      }
      {
        char nm[32];
        std::snprintf(nm, sizeof(nm), "stage_up%d_out", lvl);
        snap_chw(nm, cur, hres, wres, chan);  // HF hook decoder.up_blocks[lvl] exit
      }
      if (lv.has_upsampler) {
        conv3x3_gemm(c, lv.up_w, lv.up_b, cur, hres, wres, chan, chan, /*nearest_up_out=*/true, oth, stream);
        ping();
        hres *= 2;
        wres *= 2;
      }
    }

    // ---- head: GN affine + SiLU on the final plane, then conv_out straight to pixel-major RGB.
    run_gn(c, cur, hres * wres, chan, vae.final_norm_w(), vae.final_norm_b(), /*silu=*/true, oth, stream);
    ping();

    // conv_out band path: im2col + GEMM n=3. The strip layout [px][c3] is ALREADY HWC-interleaved,
    // and bias_add_rowwise over stride 3 broadcasts conv_out.bias exactly -- no scatter/plane leg
    // needed, the gemm strip copies straight into the rgb slab.
    const int fin = chan;          // == up(levels-1).resnets[2].cout1 by construction
    const int hwf = hres * wres;
    out_dev.rgbpx = c.alloc<float>(hwf, 3).data;
    auto ws = c.alloc_ws(k_blas_ws_bytes);
    const long cols = static_cast<long>(9) * fin;
    const long row_cap = lmaxl(1L, static_cast<long>(k_col_band_cap) / (cols * sizeof(float) * wres));
    const int band_rows = static_cast<int>(lminl(row_cap, static_cast<long>(wres)));
    auto col = c.alloc<float>(static_cast<int>(band_rows * wres), static_cast<int>(cols));
    auto strip = c.alloc<float>(static_cast<int>(band_rows * wres), 3);
    if (!c.is_measuring()) {
      for (int y0 = 0; y0 < hres;) {
        const int rows = static_cast<int>(lminl(static_cast<long>(band_rows), static_cast<long>(hres - y0)));
        const long band_px = static_cast<long>(rows) * wres;
        vae_ops::im2col_band_f32(col.data, cur, hres, wres, fin, y0, y0 + rows, /*nearest=*/false, stream);
        linear::sgemm_rm(/*trans_a=*/false, /*trans_b=*/true, static_cast<int>(band_px), 3, static_cast<int>(cols),
                         1.0f, col.data, static_cast<int>(cols), vae.conv_out_w(), static_cast<int>(cols), 0.0f,
                         strip.data, 3, /*use_tf32=*/false, ws.data, ws.bytes, stream);
        vae_ops::bias_add_rowwise_f32(strip.data, vae.conv_out_b(), band_px * 3, 3, stream);
        cudaMemcpyAsync(out_dev.rgbpx + static_cast<long>(y0) * wres * 3, strip.data,
                        static_cast<std::size_t>(band_px) * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        y0 += rows;
      }
      // clamp(-1,1) -> denormalize -> round-to-nearest-even bytes (:437-438). The u8 buffer is the
      // D2H source directly; nothing materializes on the host until after this pass completes.
      out_dev.rgb_u8 = reinterpret_cast<std::uint8_t*>(
          c.alloc<std::byte>(static_cast<std::size_t>(hwf) * 3, 1).data);
      vae_ops::clamp_scale_u8(out_dev.rgb_u8, out_dev.rgbpx, static_cast<std::size_t>(hwf) * 3, stream);
    }
  };

  // Measuring pass sizes the arena exactly; the pooled DEVICE buffer grows to the measured peak
  // once and stays resident for subsequent decodes.
  nn::Ctx meas = nn::Ctx::measure();
  run(meas);
  const std::size_t need = meas.total_bytes();
  pool().ensure(need);
  nn::Ctx ctx = nn::Ctx::over(pool().ptr, pool().bytes, stream);
  run(ctx);

  // Final RGB extent: entry doubled once by the shuffle, four upsamplers multiply by another 8x.
  const long img_px = static_cast<long>(16 * latent_h) * static_cast<long>(16 * latent_w);
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(img_px) * 3);
  CUDA_CHECK(cudaMemcpyAsync(rgb.data(), out_dev.rgb_u8, rgb.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return rgb;
}

}  // namespace tela::models::moss
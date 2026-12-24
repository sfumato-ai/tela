// Single MOSS full-attention layer numerical probe (layer index 3).
//
// Methodology + honest disclosure (J4):
//   The reference here is a direct CPU transcription of the HF Qwen3_5 modeling source that
//   the HF modeling reference (hf-modeling-qwen3_5.py): zero-centered RMSNorm (:911-925), interleaved
//   [q|gate] q_proj halves per head (:857-866), partial rotary over the first dim*factor with
//   pairing (j, j+pairs) identical to rotate_half inside the slice (:736-777 + :146-189), causal
//   softmax attention with repeat_kv groups (:781-815), sigmoid attention-output gate before
//   o_proj (:884-887), SwiGLU MLP. It has NOT been cross-checked against a live torch run —
//   agreement below threshold demonstrates GPU-forward fidelity to *this transcription*; the
//   transcription's own fidelity rests on line-level reading of the vendored source. Tolerances
//   absorb bf16 GEMM noise plus the bf16-stored (1+w) fold (R2: fold is fp32-add then bf16-store;
//   the reference keeps (1+w) in fp32 throughout).
//
// All checkpoint tensors are snapshotted into owned host memory BEFORE any arithmetic: the fp32
// reference walks them repeatedly while hundreds of MB of scratch churn around it, and long-lived
// raw pointers into mmap'd views proved fault-prone on this box. Slot content for the device side
// is built by the probe itself (reference placement straight from the snapshots), so this probe
// isolates FORWARD numerics; loader placement is the job of moss_load_face. Skips cleanly when
// the real weights tree or a CUDA device is absent.
#include "check.h"
#include "core/check.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::text_encoder;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

void require_tensor(const TensorView& tv, const std::string& name, std::initializer_list<std::int64_t> expect) {
  const std::vector<std::int64_t> want(expect);
  check::require(tv.dtype == Dtype::bf16, name + ": expected bf16 tensor");
  std::string got_shape, want_shape;
  for (auto v : tv.shape) got_shape += (got_shape.empty() ? "" : ",") + std::to_string(v);
  for (auto v : want) want_shape += (want_shape.empty() ? "" : ",") + std::to_string(v);
  check::require(tv.shape == want, name + ": shape [" + got_shape + "] != expected [" + want_shape + "]");
}

struct Snap {
  std::vector<std::byte> bytes;
  const __nv_bfloat16* as() const { return reinterpret_cast<const __nv_bfloat16*>(bytes.data()); }
};

// Snapshot every needed tensor into owned host memory up front, with strict dtype/shape guards.
Snap snap(const Safetensors& st, const std::string& name, std::initializer_list<std::int64_t> shape) {
  const TensorView& tv = st.at(name);
  require_tensor(tv, name, shape);
  Snap s;
  s.bytes.resize(tv.bytes);
  std::memcpy(s.bytes.data(), tv.data, tv.bytes);
  return s;
}

inline void round_bf16(float* v, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) v[i] = __bfloat162float(__float2bfloat16(v[i]));
}

// Single-row GEMV: yrow[:] = W @ xrow, W row-major [out_dim, in_dim], fp32 accumulation.
inline void gemv_row(const float* xrow, const __nv_bfloat16* w, float* yrow, int out_dim, int in_dim) {
  for (int o = 0; o < out_dim; ++o) {
    const __nv_bfloat16* wr = w + std::size_t(o) * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) acc += xrow[k] * __bfloat162float(wr[k]);
    yrow[o] = acc;
  }
}

// Batched GEMM over owned snapshot buffers (unused by the full-attn probe body itself; kept for
// symmetry with moss_gdn_layer_probe's transcription style).
inline void gemm_rows(const float* x, const __nv_bfloat16* w, float* y, int rows, int out_dim, int in_dim) {
  for (int r = 0; r < rows; ++r) gemv_row(x + std::size_t(r) * in_dim, w, y + std::size_t(r) * out_dim, out_dim, in_dim);
}

// Zero-centered RMSNorm one row on an ALREADY-FOLDED weight: out = x * rsqrt(mean(x^2)+eps) * w'.
// Production folds (1+w) into bf16 once (zc_add_one) and every downstream kernel multiplies the
// folded value plainly -- mirroring that here keeps the transcription off a separate number path.
inline void rms_norm_row(const float* x, const __nv_bfloat16* w_folded, float* out, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv * __bfloat162float(w_folded[i]);
}

// zc_add_one host twin: bf16(f32(w) + 1), the exact stored value production kernels consume.
inline Snap fold_zc(const Snap& s) {
  Snap o;
  o.bytes.resize(s.bytes.size());
  const auto* src = s.as();
  auto* dst = reinterpret_cast<__nv_bfloat16*>(o.bytes.data());
  for (std::size_t i = 0; i < o.bytes.size() / sizeof(__nv_bfloat16); ++i)
    dst[i] = __float2bfloat16(__bfloat162float(src[i]) + 1.0f);
  return o;
}

// ---- fp32 transcription of one MOSS full-attn decoder layer (HF semantics, single text stream).
// Writes the post-layer hidden into h_out (rows x H).
void ref_layer(const Config& cfg, int layer, const Safetensors& st, const float* h_in, float* h_out, int rows) {
  const std::string p = "language_model.layers." + std::to_string(layer) + ".";
  const int H = cfg.hidden, hd = cfg.head_dim, qh = cfg.q_heads, kvh = cfg.kv_heads;
  const int qd = qh * hd, kvd = kvh * hd, ffn = cfg.ffn;
  const float eps = cfg.rms_eps;
  const Snap wq = snap(st, p + "self_attn.q_proj.weight", {static_cast<std::int64_t>(2 * qd), H});
  const Snap wk = snap(st, p + "self_attn.k_proj.weight", {kvd, H});
  const Snap wv = snap(st, p + "self_attn.v_proj.weight", {kvd, H});
  const Snap wo = snap(st, p + "self_attn.o_proj.weight", {H, qd});
  const Snap ln1 = snap(st, p + "input_layernorm.weight", {H});
  const Snap ln2 = snap(st, p + "post_attention_layernorm.weight", {H});
  const Snap qn = snap(st, p + "self_attn.q_norm.weight", {hd});
  const Snap kn = snap(st, p + "self_attn.k_norm.weight", {hd});
  // Fold once, use everywhere: same stored bf16(1+w) values production kernels consume.
  const Snap ln1f = fold_zc(ln1), ln2f = fold_zc(ln2), qnf = fold_zc(qn), knf = fold_zc(kn);
  const Snap gu = snap(st, p + "mlp.gate_proj.weight", {ffn, H});
  const Snap up = snap(st, p + "mlp.up_proj.weight", {ffn, H});
  const Snap dn = snap(st, p + "mlp.down_proj.weight", {H, ffn});

  std::vector<float> x(h_in, h_in + std::size_t(rows) * H);
  // Per-token working buffers; no heap growth inside hot loops. NOTE: V must persist across ALL
  // tokens (the causal softmax reads v[s] for every earlier s), unlike per-token scratch norms --
  // an earlier revision kept v in a kvd-wide scratch and read it cross-token, which walked off the
  // heap allocation. Keep this comment: the asymmetry with K (already per-token below) is easy to
  // reintroduce by copy-paste.
  std::vector<float> normed(H), proj(2 * qd), k_scratch(kvd);
  std::vector<float> v_all(std::size_t(rows) * kvd);
  // Rope table computed once with the PRODUCTION host-side formula (tokens.cpp rope()):
  // inv_freq[j] = theta^(-2j/(2*pairs)), angle = inv_freq[j] * pos. A single text stream makes
  // all three mrope positions identical, so the interleaved-section selection is an identity here.
  const int pairs = cfg.rope_pair_count();
  check::require(pairs > 0 && pairs <= hd / 2, "MOSS partial-rotary pair count out of range");
  std::vector<float> cos_tab(std::size_t(rows) * pairs), sin_tab(std::size_t(rows) * pairs);
  std::vector<float> inv_freq(pairs);
  for (int j = 0; j < pairs; ++j)
    inv_freq[j] = 1.0f / std::pow(cfg.rope_theta, float(2 * j) / float(2 * pairs));
  for (int t = 0; t < rows; ++t) {
    const float pos = float(t);
    for (int j = 0; j < pairs; ++j) {
      const double angle = double(inv_freq[j]) * double(pos);
      cos_tab[std::size_t(t) * pairs + j] = float(std::cos(angle));
      sin_tab[std::size_t(t) * pairs + j] = float(std::sin(angle));
    }
  }

  // Gather Q/K/V (+gate logits) per token with per-head zero-centered norms and partial rope.
  // K lives in KV-HEAD space (rows*kvd): an earlier revision stored rotated-K into per-query-head
  // slots then read by kv index -- group>=1 reads landed on another group's rotation. One write
  // pass per kv head removes the aliasing outright.
  std::vector<float> q_flat(std::size_t(rows) * qd), k_tok(std::size_t(rows) * kvd);
  std::vector<float> gate_logits(std::size_t(rows) * qd);
  std::vector<float> head_buf(hd), kv_head(hd);
  for (int t = 0; t < rows; ++t) {
    const float* xr = x.data() + std::size_t(t) * H;
    const float* cv = cos_tab.data() + std::size_t(t) * pairs;
    const float* sv = sin_tab.data() + std::size_t(t) * pairs;
    rms_norm_row(xr, ln1f.as(), normed.data(), H, eps);
    gemv_row(normed.data(), wq.as(), proj.data(), 2 * qd, H);   // interleaved [q|gate] halves
    gemv_row(normed.data(), wk.as(), k_scratch.data(), kvd, H);
    float* vrow = v_all.data() + std::size_t(t) * kvd; // V persists per token; see decl-site note.
    gemv_row(normed.data(), wv.as(), vrow, kvd, H);
    round_bf16(proj.data(), std::size_t(2 * qd));
    round_bf16(k_scratch.data(), kvd);
    round_bf16(vrow, kvd);
    for (int hh = 0; hh < qh; ++hh) {
      // Interleaved split: head hh q-half at columns [2h*hd, ...), gate half at [(2h+1)*hd, ...).
      const float* qcol = proj.data() + std::size_t(2 * hh) * hd;
      const float* gcol = proj.data() + std::size_t(2 * hh + 1) * hd;
      rms_norm_row(qcol, qnf.as(), head_buf.data(), hd, eps);
      float* qr = q_flat.data() + std::size_t(t) * qd + std::size_t(hh) * hd;
      for (int i = 0; i < hd; ++i) {
        if (i < pairs) {
          const float a = head_buf[i], b = head_buf[i + pairs];
          qr[i] = a * cv[i] - b * sv[i];
          qr[i + pairs] = b * cv[i] + a * sv[i];
        } else if (i >= 2 * pairs) { // identity zone -- dims [pairs,2*pairs) were JUST rotated above
          qr[i] = head_buf[i];       // and must not be clobbered by this pass.
        }
      }
      for (int i = 0; i < hd; ++i) gate_logits[std::size_t(t) * qd + std::size_t(hh) * hd + i] = gcol[i];
    }
    // rotate + norm K once per KV head, straight into kv-head-space storage.
    for (int j = 0; j < kvh; ++j) {
      rms_norm_row(k_scratch.data() + std::size_t(j) * hd, knf.as(), kv_head.data(), hd, eps);
      float* kr = k_tok.data() + std::size_t(t) * kvd + std::size_t(j) * hd;
      for (int i = 0; i < hd; ++i) {
        if (i < pairs) {
          const float a = kv_head[i], b = kv_head[i + pairs];
          kr[i] = a * cv[i] - b * sv[i];
          kr[i + pairs] = b * cv[i] + a * sv[i];
        } else if (i >= 2 * pairs) { // same guard as the Q loop above
          kr[i] = kv_head[i];
        }
      }
    }
  }

  // Production prep stores rotated/normed q and k back as bf16 before attention reads them;
  // mirror that rounding so both sides softmax over identical input precision.
  round_bf16(q_flat.data(), q_flat.size());
  round_bf16(k_tok.data(), k_tok.size());
  // Causal softmax attention per query head (flat contiguous walks). scaling = hd^-0.5.
  const float scale = 1.0f / std::sqrt(float(hd));
  std::vector<float> attn_out(std::size_t(rows) * qd, 0.0f);
  std::vector<float> logits(rows);
  for (int hh = 0; hh < qh; ++hh) {
    const int kh = hh / (qh / kvh); // contiguous HF repeat_kv groups (see build-loop note)
    for (int t = 0; t < rows; ++t) {
      const float* qr = q_flat.data() + std::size_t(t) * qd + std::size_t(hh) * hd;
      float mx = -1e30f;
      for (int s = 0; s <= t; ++s) {
        const float* kr = k_tok.data() + std::size_t(s) * kvd + std::size_t(kh) * hd;
        float dot = 0.0f;
        for (int i = 0; i < hd; ++i) dot += qr[i] * kr[i];
        logits[s] = dot * scale;
        mx = std::max(mx, logits[s]);
      }
      double denom = 0.0;
      for (int s = 0; s <= t; ++s) {
        logits[s] = std::exp(logits[s] - mx);
        denom += logits[s];
      }
      check::require(std::isfinite(denom) && denom > 0.0, "reference softmax denominator out of contract");
      float* orow = attn_out.data() + std::size_t(t) * qd + std::size_t(hh) * hd;
      for (int s = 0; s <= t; ++s) {
        const float wgt = float(logits[s] / denom);
        const float* vr = v_all.data() + std::size_t(s) * kvd + std::size_t(kh) * hd;
        for (int i = 0; i < hd; ++i) orow[i] += wgt * vr[i];
      }
    }
  }
  round_bf16(attn_out.data(), attn_out.size());
  // Sigmoid gate onto the attention output before o_proj (:884-887).
  for (std::size_t i = 0; i < attn_out.size(); ++i)
    attn_out[i] = attn_out[i] / (1.0f + std::exp(-gate_logits[i]));
  round_bf16(attn_out.data(), attn_out.size());
  // o-proj + residual, rounded where the GPU stores bf16.
  std::vector<float> delta(H);
  for (int t = 0; t < rows; ++t) {
    gemv_row(attn_out.data() + std::size_t(t) * qd, wo.as(), delta.data(), H, qd);
    round_bf16(delta.data(), H);
    float* xr = x.data() + std::size_t(t) * H;
    for (int i = 0; i < H; ++i) xr[i] += delta[i];
  }

  // MLP tail: zero-centered ln2 -> SwiGLU -> down -> residual.
  std::vector<float> act(ffn), gated(ffn);
  for (int t = 0; t < rows; ++t) {
    float* xr = x.data() + std::size_t(t) * H;
    rms_norm_row(xr, ln2f.as(), normed.data(), H, eps);
    gemv_row(normed.data(), gu.as(), gated.data(), ffn, H);
    gemv_row(normed.data(), up.as(), act.data(), ffn, H);
    round_bf16(gated.data(), ffn);
    round_bf16(act.data(), ffn);
    for (int i = 0; i < ffn; ++i) {
      const float g = gated[i];
      act[i] = (g / (1.0f + std::exp(-g))) * act[i];
    }
    round_bf16(act.data(), ffn);
    gemv_row(act.data(), dn.as(), delta.data(), H, ffn);
    round_bf16(delta.data(), H);
    float* hr = h_out + std::size_t(t) * H;
    for (int i = 0; i < H; ++i) hr[i] = xr[i] + delta[i];
  }
}

}  // namespace

int main() {
  return check::run("moss_full_layer_probe", [] {
    const fs::path ckpt_dir = check::repo(".scratch/T2A/moss/text_encoder");
    if (!fs::is_directory(ckpt_dir)) throw check::Skip{"missing " + ckpt_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    // Safetensors takes a FILE path; resolve the shard set behind an index.json directory.
    const Safetensors st(Safetensors::resolve_checkpoint_path(ckpt_dir));
    check::require(is_qwen3vl_checkpoint(st), "MOSS TE checkpoint rejected by detector");
    const Config cfg = Config::load(st);
    check::require(cfg.moss_hybrid && cfg.attn_output_gate && cfg.rope_pairs > 0,
                   "unexpected MOSS config surface");
    int layer = -1;
    for (int i = 0; i < cfg.layers && layer < 0; ++i)
      if (moss_layer_is_full(cfg, i)) layer = i;
    check::require(layer >= 0, "checkpoint carries no full-attention layer");

    // ---- slot materialization (probe-owned reference placement from owned snapshots) ----
    const std::string p = "language_model.layers." + std::to_string(layer) + ".";
    const int H = cfg.hidden, hd = cfg.head_dim, qd = cfg.q_dim(), kvd = cfg.kv_dim(), ffn = cfg.ffn;
    constexpr std::size_t eb = sizeof(__nv_bfloat16);
    const std::size_t need = std::size_t(qd + 2 * kvd) * H * eb   // fused q|k|v prefix
                             + std::size_t(H) * qd * eb            // o
                             + 2 * std::size_t(ffn) * H * eb       // gate+up contiguous tail
                             + std::size_t(H) * ffn * eb           // down
                             + (4 * std::size_t(H) + 2 * std::size_t(hd)) * eb  // norms
                             + std::size_t(qd) * H * eb            // gate half tail
                             + 8192;                               // alignment slack
    std::printf("[probe] ckpt=%s layer=%d H=%d hd=%d qh=%d kvh=%d ffn=%d need=%zuMB\n", ckpt_dir.string().c_str(),
                layer, H, hd, cfg.q_heads, cfg.kv_heads, ffn, need >> 20);
    std::fflush(stdout);
    const Snap wq = snap(st, p + "self_attn.q_proj.weight", {static_cast<std::int64_t>(2 * qd), H});
    const Snap wk = snap(st, p + "self_attn.k_proj.weight", {kvd, H});
    const Snap wv = snap(st, p + "self_attn.v_proj.weight", {kvd, H});
    const Snap wo = snap(st, p + "self_attn.o_proj.weight", {H, qd});
    const Snap ln1 = snap(st, p + "input_layernorm.weight", {H});
    const Snap ln2 = snap(st, p + "post_attention_layernorm.weight", {H});
    const Snap qn = snap(st, p + "self_attn.q_norm.weight", {hd});
    const Snap kn = snap(st, p + "self_attn.k_norm.weight", {hd});
    const Snap gu = snap(st, p + "mlp.gate_proj.weight", {ffn, H});
    const Snap up = snap(st, p + "mlp.up_proj.weight", {ffn, H});
    const Snap dn = snap(st, p + "mlp.down_proj.weight", {H, ffn});

    std::vector<std::byte> slot(need, std::byte{0});
    auto* base = reinterpret_cast<std::byte*>(slot.data());
    {
      // Fill via the production view walk so offsets come from ONE source of truth.
      Layer lw = layer_moss_at(base, cfg, true);
      auto off = [&](const void* ptr) { return static_cast<const std::byte*>(ptr) - base; };
      check::require(lw.qkv.codes != nullptr && lw.attn_gate.codes != nullptr, "view walk returned null region");
      const std::size_t hb = std::size_t(hd) * H * eb;
      // q halves gathered per head into the fused prefix base; k/v appended right after q block.
      const auto* src_q = reinterpret_cast<const char*>(wq.as());
      char* q_dst = reinterpret_cast<char*>(lw.qkv.codes);
      for (int h = 0; h < cfg.q_heads; ++h)
        std::memcpy(q_dst + std::size_t(h) * hb, src_q + std::size_t(2 * h) * hb, hb);
      const std::size_t kv_bytes = std::size_t(kvd) * H * eb;
      std::memcpy(q_dst + std::size_t(cfg.q_heads) * hb, wk.as(), kv_bytes);
      std::memcpy(q_dst + std::size_t(cfg.q_heads + cfg.kv_heads) * hb, wv.as(), kv_bytes);
      std::memcpy(lw.o.codes, wo.as(), std::size_t(H) * qd * eb);
      std::memcpy(lw.gate_up.codes, gu.as(), std::size_t(ffn) * H * eb);
      std::memcpy(reinterpret_cast<char*>(lw.gate_up.codes) + std::size_t(ffn) * H * eb, up.as(),
                  std::size_t(ffn) * H * eb);
      std::memcpy(lw.down.codes, dn.as(), std::size_t(H) * ffn * eb);
      std::memcpy(const_cast<__nv_bfloat16*>(lw.ln1), ln1.as(), std::size_t(H) * eb);
      std::memcpy(const_cast<__nv_bfloat16*>(lw.ln2), ln2.as(), std::size_t(H) * eb);
      std::memcpy(const_cast<__nv_bfloat16*>(lw.q_norm), qn.as(), std::size_t(hd) * eb);
      std::memcpy(const_cast<__nv_bfloat16*>(lw.k_norm), kn.as(), std::size_t(hd) * eb);
      // gate half gathered per head into its own trailing region.
      char* g_dst = reinterpret_cast<char*>(lw.attn_gate.codes);
      for (int h = 0; h < cfg.q_heads; ++h)
        std::memcpy(g_dst + std::size_t(h) * hb, src_q + std::size_t(2 * h + 1) * hb, hb);
      check::require(off(lw.attn_gate.codes) + std::size_t(qd) * H * eb <= slot.size(),
                     "gate tail overruns probe slot buffer");
      std::printf("[probe] slot filled (%zu bytes)\n", need);
      std::fflush(stdout);
    }

    // ---- deterministic pseudo-random hidden input (LCG, no torch dependency) ----
    const int rows = 24;
    std::vector<float> h0(std::size_t(rows) * H);
    std::uint64_t rng_state = 0x71A5ULL;
    for (auto& e : h0) {
      rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
      e = float((double)((rng_state >> 33) % 1000000) / 1000000.0 - 0.5);
    }

    // CPU reference first (owned-memory fp32 transcription).
    std::printf("[probe] reference running...\n");
    std::fflush(stdout);
    std::vector<float> h_ref(std::size_t(rows) * H, 0.0f);
    ref_layer(cfg, layer, st, h0.data(), h_ref.data(), rows);
    std::printf("[probe] reference done\n");
    std::fflush(stdout);

    // ---- GPU side ----
    std::byte* d_slot = nullptr;
    float* d_h = nullptr;
    float2* d_rope = nullptr;
    std::byte* d_scratch = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_slot), slot.size()));
    CUDA_OK(cudaMemcpy(d_slot, slot.data(), slot.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_h), h0.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_h, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice));
    // positions layout: three mrope streams of `rows` each, all identical for a text-only prompt.
    std::vector<float> positions(std::size_t(rows) * 3);
    for (int t = 0; t < rows; ++t)
      for (int s = 0; s < 3; ++s) positions[std::size_t(s) * rows + t] = float(t);
    const std::vector<float2> rope_table = rope(std::span<const float>(positions), rows, cfg);
    check::require(rope_table.size() == std::size_t(rows) * std::size_t(cfg.rope_pair_count()),
                   "rope table width must equal rope_pairs per row");
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_rope), rope_table.size() * sizeof(float2)));
    CUDA_OK(cudaMemcpy(d_rope, rope_table.data(), rope_table.size() * sizeof(float2), cudaMemcpyHostToDevice));
    // Generous scratch budget at real shape: several 24x12288 bf16 tiles coexist plus gemm ws.
    constexpr std::size_t k_scratch = std::size_t(512) << 20;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_scratch), k_scratch));

    const Rows r{.rows = rows, .prefix_rows = 0, .cached_rows = 0, .segments = nullptr, .clips = 0, .rope = d_rope};
    std::printf("[probe] forward running...\n");
    std::fflush(stdout);
    cudaError_t fwd_err = cudaSuccess;
    try {
      nn::Ctx ctx = nn::Ctx::over(d_scratch, k_scratch, 0);
      const Layer lw = layer_moss_at(d_slot, cfg, true);
      forward_lm_layer_bf16(ctx, layer, cfg, lw, r, d_h, nullptr);
      fwd_err = cudaDeviceSynchronize();
    } catch (...) {
      std::printf("[probe] FAILED: forward threw an exception\n");
      std::fflush(stdout);
      cudaFree(d_slot);
      cudaFree(d_h);
      cudaFree(d_rope);
      cudaFree(d_scratch);
      throw;
    }
    if (fwd_err != cudaSuccess) {
      cudaFree(d_slot);
      cudaFree(d_h);
      cudaFree(d_rope);
      cudaFree(d_scratch);
      throw std::runtime_error(std::string("CUDA during forward: ") + cudaGetErrorString(fwd_err));
    }
    std::vector<float> h_gpu(std::size_t(rows) * H);
    CUDA_OK(cudaMemcpy(h_gpu.data(), d_h, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_slot);
    cudaFree(d_h);
    cudaFree(d_rope);
    cudaFree(d_scratch);

    // ---- summary ----
    double ref_sq = 0.0, diff_sq = 0.0, max_abs = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < h_gpu.size(); ++i) {
      if (!std::isfinite(h_gpu[i])) finite = false;
      ref_sq += double(h_ref[i]) * h_ref[i];
      const double d = double(h_gpu[i]) - h_ref[i];
      diff_sq += d * d;
      max_abs = std::max(max_abs, std::fabs(d));
    }
    check::require(finite, "GPU hidden carries non-finite values after one MOSS full-attn layer");
    const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    std::printf("  layer=%d rows=%d rope_pairs=%d rel_l2=%.3e max_abs=%.3e\n", layer, rows, cfg.rope_pairs, rel_l2,
                max_abs);
    check::require(rel_l2 < 5e-2, "MOSS full-attn layer diverged from HF-transcribed reference (rel_l2 bar 5e-2)");
  });
}
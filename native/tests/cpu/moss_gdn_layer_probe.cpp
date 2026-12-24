// Single MOSS gated-delta-net (GDN / linear_attention) layer numerical probe.
//
// Methodology + honest disclosure (J4):
//   The reference here is a direct CPU transcription of the HF Qwen3_5 GatedDeltaNet forward that
//   the HF modeling reference (hf-modeling-qwen3_5.py, recurrent path :475-539 + module forward
//   :599-735): depthwise causal conv1d k=4 fused SiLU over [q|k|v] channels with left zero-pad,
//   per-token L2-normalized q/k (eps inside rsqrt guard, l2norm :326-329), q scaled hd^-0.5,
//   beta=sigmoid(b), g=-exp(A_log)*softplus(a+dt_bias) decay in fp32, single-step delta-rule scan
//   per v-head in EXACT hf order (:523-530): S*=eg -> kv_mem=S^T k_hat -> S+=outer(k_hat,
//   beta*(v-kv_mem)) -> o=S^T q_scaled. Grouping follows repeat_interleave (:500-503): expanded
//   v-head s is served by q/k head s/group -- CONSECUTIVE blocks, not strided. Output gated by
//   RMSNormGated(o, norm_w) * silu(z) with BARE (non-zero-centered) norm weight (:194-210), then
//   out_proj residual into the post-attention hidden. Honest-disclosure history (kept on purpose):
//   an earlier draft of this transcription stepped through ALL history per token AND grouped
//   heads as hv=hq*group with a non-hf update algebra — both wrong against the vendored source;
//   corrected after the line-level re-read quoted above. It has NOT been cross-checked against a
//   live torch run — agreement below threshold demonstrates GPU-forward fidelity to *this
//   transcription*; the transcription's own fidelity rests on line-level reading of the vendored
//   source. All checkpoint tensors are snapshotted into owned host memory before any arithmetic
//   (same fault-avoidance rationale as moss_full_layer_probe). Skips cleanly when the real
//   weights tree or a CUDA device is absent.
#include "check.h"
#include "core/check.h"
#include "models/qwen3vl/qwen3vl.h"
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

// Batched GEMM: Y[rows,out_dim] = X[rows,in_dim] @ W^T, W row-major [out_dim, in_dim], fp32 accum.
inline void gemm_rows(const float* x, const __nv_bfloat16* w, float* y, int rows, int out_dim, int in_dim) {
  for (int o = 0; o < out_dim; ++o) {
    const __nv_bfloat16* wr = w + std::size_t(o) * in_dim;
    for (int r = 0; r < rows; ++r) {
      const float* xr = x + std::size_t(r) * in_dim;
      float acc = 0.0f;
      for (int k = 0; k < in_dim; ++k) acc += xr[k] * __bfloat162float(wr[k]);
      y[std::size_t(r) * out_dim + o] = acc;
    }
  }
}

// Zero-centered RMSNorm one row: out = x * rsqrt(mean(x^2)+eps) * (1+w).
inline void rms_norm_row_zc(const float* x, const __nv_bfloat16* w, float* out, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + __bfloat162float(w[i]));
}

// BARE-weight RMSNorm one row (RMSNormGated, hf :194-210): out = x * rsqrt(mean(x^2)+eps) * w.
inline void rms_norm_row_bare(const float* x, const __nv_bfloat16* w, float* out, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv * __bfloat162float(w[i]);
}

// ---- fp32 transcription of one MOSS GDN decoder layer (HF recurrent path, single sequence).
// Writes the post-layer hidden into h_out (rows x H).
void ref_layer_gdn(const Config& cfg, int layer, const Safetensors& st, const float* h_in, float* h_out, int rows) {
  const std::string p = "language_model.layers." + std::to_string(layer) + ".";
  const std::string g = p + "linear_attn.";
  const int H = cfg.hidden, ffn = cfg.ffn;
  const float eps = cfg.rms_eps;
  const int kh = cfg.gdn_k_heads, vh = cfg.gdn_v_heads, hd = cfg.gdn_head_dim, ck = cfg.gdn_conv_k;
  const int conv_dim = 2 * kh * hd + vh * hd;   // [q | k | v] channel layout pre-conv
  const int value_dim = vh * hd;
  const int group = vh / kh;                    // q/k heads shared across value groups

  const Snap sin_qkv = snap(st, g + "in_proj_qkv.weight", {conv_dim, H});
  const Snap sin_z = snap(st, g + "in_proj_z.weight", {value_dim, H});
  const Snap sout = snap(st, g + "out_proj.weight", {H, value_dim});
  const Snap sin_a = snap(st, g + "in_proj_a.weight", {vh, H});
  const Snap sin_b = snap(st, g + "in_proj_b.weight", {vh, H});
  const Snap conv = snap(st, g + "conv1d.weight", {conv_dim, 1, ck});
  const Snap a_log = snap(st, g + "A_log", {vh});
  const Snap dt_bias = snap(st, g + "dt_bias", {vh});
  const Snap norm_w = snap(st, g + "norm.weight", {hd});
  const Snap ln1 = snap(st, p + "input_layernorm.weight", {H});
  const Snap ln2 = snap(st, p + "post_attention_layernorm.weight", {H});
  const Snap gu = snap(st, p + "mlp.gate_proj.weight", {ffn, H});
  const Snap up = snap(st, p + "mlp.up_proj.weight", {ffn, H});
  const Snap dn = snap(st, p + "mlp.down_proj.weight", {H, ffn});

  std::vector<float> x(h_in, h_in + std::size_t(rows) * H);

  // (1) zero-centered LN1 -> fused in_proj_qkv/z/a/b projections (all bf16-rounded like GPU).
  // NOTE: gemm_rows walks x as a [rows, in_dim] MATRIX -- an earlier draft fed it the single-row
  // scratch buffer, so every r>=1 row read off the heap (the flaky-segfault/1e37 fingerprint).
  // Norm each token into a persistent [rows, H] matrix FIRST, then batch the gemms.
  std::vector<float> normed(std::size_t(rows) * H);
  std::vector<float> qkv_flat(std::size_t(rows) * conv_dim), z_flat(std::size_t(rows) * value_dim);
  std::vector<float> a_flat(std::size_t(rows) * vh), b_flat(std::size_t(rows) * vh);
  for (int t = 0; t < rows; ++t)
    rms_norm_row_zc(x.data() + std::size_t(t) * H, ln1.as(), normed.data() + std::size_t(t) * H, H, eps);
  gemm_rows(normed.data(), sin_qkv.as(), qkv_flat.data(), rows, conv_dim, H);
  gemm_rows(normed.data(), sin_z.as(), z_flat.data(), rows, value_dim, H);
  gemm_rows(normed.data(), sin_a.as(), a_flat.data(), rows, vh, H);
  gemm_rows(normed.data(), sin_b.as(), b_flat.data(), rows, vh, H);
  round_bf16(qkv_flat.data(), qkv_flat.size());
  round_bf16(z_flat.data(), z_flat.size());
  round_bf16(a_flat.data(), a_flat.size());
  round_bf16(b_flat.data(), b_flat.size());

  // (2) depthwise causal conv1d (k=4) + SiLU over all conv_dim channels, left zero-pad.
  // Conv weight row-major [conv_dim, 1, k]: channel c uses conv[c*ck + j], output[t] = sum_j w[j]*x[t-k+1+j].
  // NOTE: taps are read PER CHANNEL straight from the weight row -- an earlier draft filled a
  // `win` scratch in a SEPARATE full-channel pass and then reused it for every channel, so every
  // conv position multiplied the LAST channel's taps (stale-window defect; it made the reference
  // disagree with a provably correct kernel during S3 isolation).
  const auto* cw = conv.as();
  std::vector<float> conved(std::size_t(rows) * conv_dim);
  for (int c = 0; c < conv_dim; ++c) {
    for (int t = 0; t < rows; ++t) {
      float acc = 0.0f;
      for (int j = 0; j < ck; ++j) {
        const int src = t - ck + 1 + j;  // causal window ending at t
        if (src >= 0)
          acc += __bfloat162float(cw[std::size_t(c) * ck + j]) * qkv_flat[std::size_t(src) * conv_dim + c];
      }
      conved[std::size_t(t) * conv_dim + c] = acc / (1.0f + std::exp(-acc));  // fused silu
    }
  }
  round_bf16(conved.data(), conved.size());

  // Channel split: q [0, kh*hd), k [kh*hd, 2*kh*hd), v [2*kh*hd, conv_dim).
  const int q_off = 0, k_off = kh * hd, v_off = 2 * kh * hd;

  // (3) single-step delta-rule scan per v-head -- hf torch_recurrent_gated_delta_rule :475-539,
  // line-level order (:523-530): decay FIRST, memory read, rank-1 write with beta-scaled error,
  // then readout from the UPDATED state. Grouping = repeat_interleave (:500-503): expanded v-head
  // s is served by q/k head s/group (consecutive blocks). State S[vh][hd][hd] fp32 (row=key dim,
  // col=value dim). An earlier draft walked ALL history per token with a non-hf update algebra --
  // wrong on both counts (see header note); constant work per token now.
  std::vector<float> state(std::size_t(vh) * hd * hd, 0.0f);
  std::vector<float> o_core(std::size_t(rows) * value_dim);
  std::vector<float> q_scaled(hd), k_hat(hd);
  std::vector<float> beta_v(vh), decay_v(vh);
  const float scale = 1.0f / std::sqrt(float(hd));
  for (int t = 0; t < rows; ++t) {
    // beta/decay gates from this token's a/b projections (bf16-rounded gemm outputs).
    for (int hv = 0; hv < vh; ++hv) {
      const float bv = b_flat[std::size_t(t) * vh + hv];
      beta_v[hv] = 1.0f / (1.0f + std::exp(-bv));
      const float av = a_flat[std::size_t(t) * vh + hv] + __bfloat162float(dt_bias.as()[hv]);
      const float softplus_av = av > 20.0f ? av : std::log1p(std::exp(av));  // stable softplus
      decay_v[hv] = -std::exp(__bfloat162float(a_log.as()[hv])) * softplus_av;
    }
    for (int hq = 0; hq < kh; ++hq) {
      // q/k for this token/head: L2-normalize ONCE (eps inside rsqrt guard), share across the
      // repeat_interleave group; q additionally scaled hd^-0.5 (hf :513).
      const float* qrow = conved.data() + std::size_t(t) * conv_dim + q_off + std::size_t(hq) * hd;
      double qs = 0.0;
      for (int i = 0; i < hd; ++i) qs += double(qrow[i]) * qrow[i];
      const float qinv = 1.0f / std::sqrt(float(qs) + eps);
      for (int i = 0; i < hd; ++i) q_scaled[i] = qrow[i] * qinv * scale;
      const float* krow = conved.data() + std::size_t(t) * conv_dim + k_off + std::size_t(hq) * hd;
      double ks = 0.0;
      for (int i = 0; i < hd; ++i) ks += double(krow[i]) * krow[i];
      const float kinv = 1.0f / std::sqrt(float(ks) + eps);
      for (int i = 0; i < hd; ++i) k_hat[i] = krow[i] * kinv;
      for (int hv = hq * group; hv < (hq + 1) * group; ++hv) {
        float* st_h = state.data() + std::size_t(hv) * hd * hd;
        const float eg = std::exp(decay_v[hv]);
        const float beta = beta_v[hv];
        const float* vrow = conved.data() + std::size_t(t) * conv_dim + v_off + std::size_t(hv) * hd;
        float* o_row = o_core.data() + std::size_t(t) * value_dim + std::size_t(hv) * hd;
        // decay first (:523)
        for (int j = 0; j < hd; ++j)
          for (int i = 0; i < hd; ++i) st_h[j * hd + i] *= eg;
        // memory read -> beta-scaled error -> rank-1 write (:524-526)
        for (int i = 0; i < hd; ++i) {
          float d = 0.0f;
          for (int j = 0; j < hd; ++j) d += k_hat[j] * st_h[j * hd + i];
          const float delta_i = beta * (vrow[i] - d);
          for (int j = 0; j < hd; ++j) st_h[j * hd + i] += k_hat[j] * delta_i;
        }
        // readout from the UPDATED state (:529-530)
        for (int i = 0; i < hd; ++i) {
          float acc = 0.0f;
          for (int j = 0; j < hd; ++j) acc += st_h[j * hd + i] * q_scaled[j];
          o_row[i] = acc;
        }
      }
    }
  }
  round_bf16(o_core.data(), o_core.size());

  // (4) RMSNormGated: out_head = norm(o_core_head) * w * silu(z), BARE w (:194-210, ACT2FN['silu']).
  // Historical note: an earlier revision used bare sigmoid(z); the probe
  // and kernel agreed only because BOTH were wrong against hf :208. Now silu on both sides.
  // NOTE: out_proj lands H floats per token -- keep it in its own H-wide buffer, never the hd-wide
  // per-head scratch (an earlier draft aliased one_row for both and walked off the heap).
  std::vector<float> gated(value_dim), head_row(hd), o_delta(H);
  for (int t = 0; t < rows; ++t) {
    for (int hv = 0; hv < vh; ++hv) {
      rms_norm_row_bare(o_core.data() + std::size_t(t) * value_dim + std::size_t(hv) * hd, norm_w.as(),
                        head_row.data(), hd, eps);
      for (int i = 0; i < hd; ++i) {
        const float zv = z_flat[std::size_t(t) * value_dim + std::size_t(hv) * hd + i];
        gated[std::size_t(hv) * hd + i] = head_row[i] * (zv / (1.0f + std::exp(-zv)));   // silu(z)
      }
    }
    round_bf16(gated.data(), gated.size());
    gemm_rows(gated.data(), sout.as(), o_delta.data(), 1, H, value_dim);
    round_bf16(o_delta.data(), H);
    float* xr = x.data() + std::size_t(t) * H;
    for (int i = 0; i < H; ++i) xr[i] += o_delta[i];
  }

  // (5) MLP tail mirrors the full-attn reference (zc ln2 -> SwiGLU -> down -> residual).
  std::vector<float> act(ffn), gated_mlp(ffn), delta(H);
  for (int t = 0; t < rows; ++t) {
    float* xr = x.data() + std::size_t(t) * H;
    rms_norm_row_zc(xr, ln2.as(), normed.data(), H, eps);
    gemm_rows(normed.data(), gu.as(), gated_mlp.data(), 1, ffn, H);
    gemm_rows(normed.data(), up.as(), act.data(), 1, ffn, H);
    round_bf16(gated_mlp.data(), ffn);
    round_bf16(act.data(), ffn);
    for (int i = 0; i < ffn; ++i) {
      const float gv = gated_mlp[i];
      act[i] = (gv / (1.0f + std::exp(-gv))) * act[i];
    }
    round_bf16(act.data(), ffn);
    gemm_rows(act.data(), dn.as(), delta.data(), 1, H, ffn);
    round_bf16(delta.data(), H);
    float* hr = h_out + std::size_t(t) * H;
    for (int i = 0; i < H; ++i) hr[i] = xr[i] + delta[i];
  }
}

}  // namespace

int main() {
  return check::run("moss_gdn_layer_probe", [] {
    const fs::path ckpt_dir = check::repo(".scratch/T2A/moss/text_encoder");
    if (!fs::is_directory(ckpt_dir)) throw check::Skip{"missing " + ckpt_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const Safetensors st(Safetensors::resolve_checkpoint_path(ckpt_dir));
    check::require(is_qwen3vl_checkpoint(st), "MOSS TE checkpoint rejected by detector");
    const Config cfg = Config::load(st);
    check::require(cfg.moss_hybrid, "expected a MOSS hybrid checkpoint");
    int layer = -1;
    for (int i = 0; i < cfg.layers && layer < 0; ++i)
      if (!moss_layer_is_full(cfg, i)) layer = i;
    check::require(layer >= 0, "checkpoint carries no GDN layer");

    std::printf("  gdn layer=%d kh=%d vh=%d hd=%d conv_k=%d\n", layer, cfg.gdn_k_heads, cfg.gdn_v_heads,
                cfg.gdn_head_dim, cfg.gdn_conv_k);

    const std::string p = "language_model.layers." + std::to_string(layer) + ".";
    const std::string g = p + "linear_attn.";
    const int H = cfg.hidden, ffn = cfg.ffn;
    const int kh = cfg.gdn_k_heads, vh = cfg.gdn_v_heads, hd = cfg.gdn_head_dim, ck = cfg.gdn_conv_k;
    const int conv_dim = 2 * kh * hd + vh * hd, value_dim = vh * hd;
    const int rows = 8;  // keep the fp32 per-token scan cheap; numerics do not scale with rows here
    std::vector<float> h0(std::size_t(rows) * H);
    std::uint64_t rng_state = 0x9E37ULL;
    for (auto& e : h0) {
      rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
      e = float((double)((rng_state >> 33) % 1000000) / 1000000.0 - 0.5);
    }

    // ---- slot materialization (probe-owned reference placement from owned snapshots; mirrors
    // moss_full_layer_probe's isolation rationale -- loader placement is moss_load_face's job) ----
    constexpr std::size_t eb = sizeof(__nv_bfloat16);
    const std::size_t need =
        std::size_t(conv_dim) * H * eb            // in_proj_qkv fused [q|k|v] prefix
        + std::size_t(value_dim) * H * eb         // in_proj_z gate half
        + std::size_t(H) * value_dim * eb         // out_proj
        + 2 * std::size_t(vh) * H * eb            // in_proj_a / in_proj_b
        + std::size_t(conv_dim) * ck * eb         // conv1d weight [conv_dim,1,ck]
        + (2 * std::size_t(vh) + hd) * eb         // A_log + dt_bias + norm w
        + 2 * std::size_t(H) * eb                 // ln1 + ln2
        + 2 * std::size_t(ffn) * H * eb           // gate+up contiguous tail
        + std::size_t(H) * ffn * eb               // down
        + 8192;                                   // alignment slack
    const Snap sin_qkv = snap(st, g + "in_proj_qkv.weight", {conv_dim, H});
    const Snap sin_z = snap(st, g + "in_proj_z.weight", {value_dim, H});
    const Snap sout = snap(st, g + "out_proj.weight", {H, value_dim});
    const Snap sin_a = snap(st, g + "in_proj_a.weight", {vh, H});
    const Snap sin_b = snap(st, g + "in_proj_b.weight", {vh, H});
    const Snap convw = snap(st, g + "conv1d.weight", {conv_dim, 1, ck});
    const Snap a_log = snap(st, g + "A_log", {vh});
    const Snap dt_bias_s = snap(st, g + "dt_bias", {vh});
    const Snap norm_w = snap(st, g + "norm.weight", {hd});
    const Snap ln1 = snap(st, p + "input_layernorm.weight", {H});
    const Snap ln2 = snap(st, p + "post_attention_layernorm.weight", {H});
    const Snap gu = snap(st, p + "mlp.gate_proj.weight", {ffn, H});
    const Snap up = snap(st, p + "mlp.up_proj.weight", {ffn, H});
    const Snap dn = snap(st, p + "mlp.down_proj.weight", {H, ffn});

    std::vector<std::byte> slot(need, std::byte{0});
    {
      auto* base = reinterpret_cast<std::byte*>(slot.data());
      Layer lw = layer_moss_at(base, cfg, false);  // GDN view walk -> offsets from ONE source of truth
      check::require(lw.gdn.in_qkv.codes != nullptr && lw.gdn.conv_w != nullptr, "gdn view walk returned null");
      const auto cp = [](void* dst, const void* src, std::size_t count) {
        std::memcpy(dst, src, count * eb);
      };
      cp(lw.gdn.in_qkv.codes, sin_qkv.as(), std::size_t(conv_dim) * H);
      cp(lw.gdn.in_z.codes, sin_z.as(), std::size_t(value_dim) * H);
      cp(lw.gdn.out.codes, sout.as(), std::size_t(H) * value_dim);
      cp(const_cast<__nv_bfloat16*>(lw.gdn.in_a), sin_a.as(), std::size_t(vh) * H);
      cp(const_cast<__nv_bfloat16*>(lw.gdn.in_b), sin_b.as(), std::size_t(vh) * H);
      cp(const_cast<__nv_bfloat16*>(lw.gdn.conv_w), convw.as(), std::size_t(conv_dim) * ck);
      cp(const_cast<__nv_bfloat16*>(lw.gdn.A_log), a_log.as(), vh);
      cp(const_cast<__nv_bfloat16*>(lw.gdn.dt_bias), dt_bias_s.as(), vh);
      cp(const_cast<__nv_bfloat16*>(lw.gdn.norm_w), norm_w.as(), hd);
      cp(const_cast<__nv_bfloat16*>(lw.ln1), ln1.as(), H);
      cp(const_cast<__nv_bfloat16*>(lw.ln2), ln2.as(), H);
      cp(lw.gate_up.codes, gu.as(), std::size_t(ffn) * H);
      cp(reinterpret_cast<char*>(lw.gate_up.codes) + std::size_t(ffn) * H * eb, up.as(), std::size_t(ffn) * H);
      cp(lw.down.codes, dn.as(), std::size_t(H) * ffn);
      check::require(static_cast<const std::byte*>(lw.down.codes) - reinterpret_cast<std::byte*>(slot.data()) +
                         std::size_t(H) * ffn * eb <= slot.size(),
                     "gdn slot fill overruns probe slot buffer");
      std::printf("[probe] gdn slot filled (%zu bytes)\n", need);
      std::fflush(stdout);
    }

    // ---- CPU reference first (owned-memory fp32 transcription) ----
    std::printf("[probe] gdn reference running...\n");
    std::fflush(stdout);
    std::vector<float> h_ref(std::size_t(rows) * H, 0.0f);
    ref_layer_gdn(cfg, layer, st, h0.data(), h_ref.data(), rows);
    bool finite = true;
    double rms = 0.0;
    for (std::size_t i = 0; i < h_ref.size(); ++i) {
      if (!std::isfinite(h_ref[i])) finite = false;
      rms += double(h_ref[i]) * h_ref[i];
    }
    rms = std::sqrt(rms / h_ref.size());
    std::printf("  gdn ref hidden rms=%.4e finite=%d\n", rms, int(finite));
    check::require(finite, "GDN reference hidden carries non-finite values");
    check::require(rms > 0.0, "GDN reference hidden is trivially zero");

    // ---- GPU side: same slot bytes, production entry point (routed by the gdn route marker) ----
    std::byte* d_slot = nullptr;
    float* d_h = nullptr;
    std::byte* d_scratch = nullptr;
    constexpr std::size_t k_scratch = std::size_t(512) << 20;  // gemm tiles + [vh,hd,hd] fp32 state
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_slot), slot.size()));
    CUDA_OK(cudaMemcpy(d_slot, slot.data(), slot.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_h), h0.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_h, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_scratch), k_scratch));
    const Rows r{.rows = rows, .prefix_rows = 0, .cached_rows = 0, .segments = nullptr, .clips = 0, .rope = nullptr};
    std::printf("[probe] gdn forward running...\n");
    std::fflush(stdout);
    cudaError_t fwd_err = cudaSuccess;
    try {
      nn::Ctx ctx = nn::Ctx::over(d_scratch, k_scratch, 0);
      const Layer lw = layer_moss_at(d_slot, cfg, false);
      forward_lm_layer_bf16(ctx, layer, cfg, lw, r, d_h, nullptr);
      fwd_err = cudaDeviceSynchronize();
    } catch (...) {
      std::printf("[probe] FAILED: gdn forward threw an exception\n");
      std::fflush(stdout);
      cudaFree(d_slot);
      cudaFree(d_h);
      cudaFree(d_scratch);
      throw;
    }
    if (fwd_err != cudaSuccess) {
      cudaFree(d_slot);
      cudaFree(d_h);
      cudaFree(d_scratch);
      throw std::runtime_error(std::string("CUDA during gdn forward: ") + cudaGetErrorString(fwd_err));
    }
    std::vector<float> h_gpu(std::size_t(rows) * H);
    CUDA_OK(cudaMemcpy(h_gpu.data(), d_h, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_slot);
    cudaFree(d_h);
    cudaFree(d_scratch);

    // ---- summary ----
    double ref_sq = 0.0, diff_sq = 0.0, max_abs = 0.0;
    bool gpu_finite = true;
    for (std::size_t i = 0; i < h_gpu.size(); ++i) {
      if (!std::isfinite(h_gpu[i])) gpu_finite = false;
      ref_sq += double(h_ref[i]) * h_ref[i];
      const double d = double(h_gpu[i]) - h_ref[i];
      diff_sq += d * d;
      max_abs = std::max(max_abs, std::fabs(d));
    }
    check::require(gpu_finite, "GPU hidden carries non-finite values after one MOSS GDN layer");
    const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
    std::printf("  layer=%d rows=%d kh=%d vh=%d hd=%d rel_l2=%.3e max_abs=%.3e\n", layer, rows, kh, vh, hd, rel_l2,
                max_abs);
    check::require(rel_l2 < 5e-2, "MOSS GDN layer diverged from HF-transcribed reference (rel_l2 bar 5e-2)");
    std::printf("moss_gdn_layer_probe ok\n");
    return 0;
  });
}

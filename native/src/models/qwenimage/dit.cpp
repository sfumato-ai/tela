#include "models/qwenimage/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/linear/linear.h"
#include "models/qwenimage/kernels/qi_ops.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <stdexcept>
#include <vector>

namespace tela::models::qwenimage {

// Dequant slot arena: one bf16 slot per trunk + a shared f32 staging buffer sized to gate_up.
// Freed on release(); destructor is defense-in-depth only.
struct QiDit::SlotArena {
  __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *gate_up = nullptr, *down = nullptr;
  float* stage = nullptr;  // shared f32 staging, sized to the largest trunk (gate_up)
  ~SlotArena() {
    for (void* p : {(void*)q, (void*)k, (void*)v, (void*)o, (void*)gate_up, (void*)down, (void*)stage})
      if (p) cudaFree(p);
  }
};

namespace {

// Released-arch pinning (transformer/config.json): the forward face is written against exactly this
// geometry; load() rejects drift loudly instead of silently mis-shaping buffers.
constexpr int k_D = k_dit_dim;         // 4096
constexpr int k_F = k_dit_mlp_ratio * k_dit_dim;  // 12288 swiglu inner width
constexpr int k_L = k_dit_latent_in;   // 64
constexpr int k_heads = k_dit_heads;   // 32
constexpr int k_hd = k_dit_head_dim;   // 128
constexpr int k_TSD = k_dit_timestep_dim;  // 256 sinusoid width
constexpr float k_eps = 1e-6f;         // model-wide eps (blocks / attn norms / text_norm / norm_out)
constexpr int k_pairs_frame = 8;       // axes_dims_rope (16,56,56) / 2 complex pairs
constexpr int k_pairs_hw = 28;         // 56 / 2
constexpr int k_pairs_total = k_pairs_frame + 2 * k_pairs_hw;  // 64 == head_dim/2

constexpr int k_chunk_rows = 8192;

inline __nv_bfloat16 mk_bf(float v) noexcept { return __float2bfloat16_rn(v); }
inline float un_bf(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }
// Host-side round onto the bf16 grid -- intrinsics have host implementations, keeping the timestep
// chain bit-faithful to the torch casts without needing a device round-trip.
inline float rnd_host(float v) noexcept { return __bfloat162float(__float2bfloat16_rn(v)); }

nn::Linear make_linear(const __nv_bfloat16* w, int rows, int cols) noexcept {
  nn::Linear l{};
  l.format = linear::Format::bf16;
  l.w.codes = const_cast<__nv_bfloat16*>(w);
  l.w.rows = rows;
  l.w.cols = cols;
  l.chunk_rows = k_chunk_rows;
  return l;
}

// rope inv-freq per axis segment: exponent e_j = fp32(2j)/dim over the axis dim, inv = 1/pow(1e4,e).
void fill_inv_freq(int dim, int pairs, std::vector<float>& out) {
  for (int j = 0; j < pairs; ++j) {
    const float e = static_cast<float>(2 * j) / static_cast<float>(dim);
    out.push_back(1.0f / std::pow(10000.0f, e));
  }
}

// Joint rope angle table [R][64] interleaved (cos,sin) float2. Positions follow transformer :680-712:
// text token i advances all three axes together; target tokens freeze frame at S and center the
// h/w grids on zero (even-grid values -ceil(n/2) .. floor(n/2)-1). Phases are fp32 products of an
// exact small integer position with the inv-freq -- torch builds this table on CPU too (:669-673),
// so host float math mirrors the reference carrier; ULP differences from torch's polar are accepted.
std::vector<float> qi_rope_angles_host(int text_rows, int lat_h, int lat_w) {
  std::vector<float> inv;
  inv.reserve(k_pairs_total);
  fill_inv_freq(16, k_pairs_frame, inv);
  fill_inv_freq(56, k_pairs_hw, inv);
  fill_inv_freq(56, k_pairs_hw, inv);
  const int T = lat_h * lat_w;
  const int R = text_rows + T;
  std::vector<float> out(static_cast<std::size_t>(R) * k_pairs_total * 2, 0.f);
  auto write_row = [&](int row, float pos_f, float pos_h, float pos_w) {
    float* base = out.data() + static_cast<std::size_t>(row) * k_pairs_total * 2;
    const float positions[3] = {pos_f, pos_h, pos_w};
    int pair = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const int np = axis == 0 ? k_pairs_frame : k_pairs_hw;
      for (int j = 0; j < np; ++j, ++pair) {
        const float phi = positions[axis] * inv[static_cast<std::size_t>(pair)];
        base[2 * pair] = std::cos(phi);
        base[2 * pair + 1] = std::sin(phi);
      }
    }
  };
  for (int i = 0; i < text_rows; ++i) write_row(i, float(i), float(i), float(i));
  for (int t = 0; t < T; ++t) {
    const int r = t / lat_w, cc = t % lat_w;
    write_row(text_rows + t, float(text_rows), float(r) - float(lat_h - lat_h / 2),
              float(cc) - float(lat_w - lat_w / 2));
  }
  return out;
}

// Sinusoidal timestep input for time_text_embed ([2][256] bf16). Chain transcribed exactly:
//   pipeline :782  t -> .to(latents.dtype /*bf16*/)         => one rounding
//   pipeline :788  timestep / 1000 on that bf16 tensor     => second rounding
//   transformer :150  .float() * time_factor(1000)          => exact fp32 restore for the phases
// freqs buffer (:143-145): exp(-log(1e4) * arange(128 fp32) / 128). Row 1 is the causal_condition
// t==0 row (:947 cat order real-then-zero): cos(0)=1 half, sin(0)=0 half -- exact constants.
std::vector<__nv_bfloat16> qi_temb_input_host(float timestep) {
  constexpr int half = k_TSD / 2;
  const float m = static_cast<float>(-std::log(10000.0));
  std::vector<float> freqs(half);
  for (int j = 0; j < half; ++j) freqs[j] = std::exp(m * float(j) / float(half));
  const float tb = rnd_host(timestep);
  const float td = rnd_host(tb / 1000.0f);
  const float phase_base = td * 1000.0f;
  std::vector<__nv_bfloat16> emb(static_cast<std::size_t>(2) * k_TSD);
  for (int j = 0; j < half; ++j) {
    const float arg = phase_base * freqs[j];
    emb[j] = mk_bf(std::cos(arg));                 // cos occupies first half (:152 docstring)
    emb[half + j] = mk_bf(std::sin(arg));
    emb[k_TSD + j] = mk_bf(1.0f);                  // t=0 row: cos(0)
    emb[k_TSD + half + j] = mk_bf(0.0f);           // t=0 row: sin(0)
  }
  return emb;
}

void dequant_into_slot(QiDit::SlotArena& sa, const QuantTrunk& t, __nv_bfloat16* dst, cudaStream_t stream) {
  linear::Weight wt{};
  wt.codes = const_cast<std::int8_t*>(t.codes);
  wt.scale = const_cast<float*>(t.scale);
  wt.rows = t.rows;
  wt.cols = t.cols;
  // int8 dispatch applies codes*scale then the inverse convrot rotation inside (linear.h contract,
  // dit_weights.h :43-44) -- what lands in the slot are plain weights ready for bf16 GEMM.
  linear::dequantize_weight(linear::Format::int8, wt, sa.stage, stream);
  qi_ops::convert_f32_to_bf16(dst, sa.stage, std::size_t(t.rows) * std::size_t(t.cols), stream);
}

}  // namespace

QiDit::~QiDit() { release(nullptr); }

void QiDit::load(std::shared_ptr<const Safetensors> st_owner, int device, cudaStream_t stream) {
  TELA_CHECK(st_owner && stream, "qi_dit load: null argument");
  gpu::DeviceGuard dg(device);
  device_ = device;
  auto arch_opt = probe_arch(*st_owner);
  TELA_CHECK(arch_opt.has_value(), "qi_dit load: checkpoint does not claim the comfy int8_convrot layout");
  const QiDitArch& a = *arch_opt;
  TELA_CHECK(a.dim == k_D && a.layers == k_dit_layers && a.ffn == k_F && a.latent_in == k_L &&
                 a.ctx_dim == k_dit_ctx_dim && a.timestep_dim == k_TSD && a.modulation_rows == k_dit_modulation_rows,
             std::format("qi_dit load: forward face pinned to the released geometry, got dim={} layers={} ffn={}",
                         a.dim, a.layers, a.ffn)
                 .c_str());
  weights_.inventory(st_owner, a);
  weights_.place(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  slots_ = new SlotArena();
  SlotArena& sa = *slots_;
  const std::size_t dd = std::size_t(k_D) * k_D, fd = std::size_t(k_F) * k_D;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.q), dd * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.k), dd * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.v), dd * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.o), dd * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.gate_up), 2 * fd * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.down), fd * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sa.stage), 2 * fd * sizeof(float)));
}

void QiDit::release(cudaStream_t stream) {
  (void)stream;
  if (loaded()) {
    gpu::DeviceGuard dg(device_);
    delete slots_;
    slots_ = nullptr;
    weights_.release();
  }
}

std::size_t QiDit::scratch_bytes(int text_rows, int lat_tokens) {
  const std::size_t R = std::size_t(text_rows) + lat_tokens;
  const std::size_t S = std::size_t(text_rows), T = lat_tokens;
  std::size_t b = 0;
  const auto per_row_d = [&](int n) { b += std::size_t(n) * R * k_D * sizeof(__nv_bfloat16); };
  per_row_d(7);                    // h, xn, q, k, v, o, y
  b += R * std::size_t(2 * k_F) * sizeof(__nv_bfloat16);   // gate_up raw
  b += R * std::size_t(k_F) * sizeof(__nv_bfloat16);       // swiglu mid
  b += 2 * S * k_D * sizeof(__nv_bfloat16);                // ctx projection ping-pong
  b += T * k_L * sizeof(__nv_bfloat16);                    // x_tok
  b += T * k_D * sizeof(__nv_bfloat16);                    // head norm out
  b += T * k_L * sizeof(__nv_bfloat16);                    // v tokens
  b += 2 * (k_TSD + 2 * k_D + 4 * k_D + k_D) * sizeof(__nv_bfloat16);  // x1/temb/sc/M/NS (r3 fix: +x1)
  b += R * k_pairs_total * sizeof(float2);                 // rope angle table
  return b + (1u << 20);                                   // 1 MiB slack
}

void QiDit::forward(const QiFwdArgs& args, float* v_out, nn::Ctx& c, cudaStream_t stream) {
  TELA_CHECK(loaded() && slots_ && v_out && stream, "qi_dit forward: invalid state");
  const int S = args.text_rows;
  TELA_CHECK(S > 0 && args.lat_h > 0 && args.lat_w > 0 && args.z_chw && args.ctx, "qi_dit forward: bad args");
  const int T = args.lat_h * args.lat_w;
  const int R = S + T;

  // Per-call scope: the caller may reuse one arena across denoise steps, so every call starts from
  // the bump offset it was handed and rewinds on exit (stream-serialized reuse is then exact).
  const nn::Ctx::Scope call_scope = c.scope();

  // ---- joint rope angles (host-built fp32, uploaded once) ---------------------------------------
  std::vector<float> angles = qi_rope_angles_host(S, args.lat_h, args.lat_w);
  const std::size_t angle_bytes = angles.size() * sizeof(float);
  nn::Workspace aw = c.alloc_ws(angle_bytes, 256);
  CUDA_CHECK(cudaMemcpyAsync(aw.data, angles.data(), angle_bytes, cudaMemcpyHostToDevice, stream));
  const float2* angles_dev = reinterpret_cast<const float2*>(aw.data);

  // ---- activation buffers -------------------------------------------------------------------------
  auto x_tok = c.alloc<__nv_bfloat16>(T, k_L);
  auto h = c.alloc<__nv_bfloat16>(R, k_D);        // joint residual stream (bf16 carrier per reference)
  auto xn = c.alloc<__nv_bfloat16>(R, k_D);
  auto qt = c.alloc<__nv_bfloat16>(R, k_D);
  auto kt = c.alloc<__nv_bfloat16>(R, k_D);
  auto vt = c.alloc<__nv_bfloat16>(R, k_D);
  auto ot = c.alloc<__nv_bfloat16>(R, k_D);
  auto ytmp = c.alloc<__nv_bfloat16>(R, k_D);     // attn/mlp output scratch, reused per leg
  auto gu = c.alloc<__nv_bfloat16>(R, 2 * k_F);
  auto mid = c.alloc<__nv_bfloat16>(R, k_F);
  auto ctxp = c.alloc<__nv_bfloat16>(S, k_D);
  auto ctx_tmp = c.alloc<__nv_bfloat16>(S, k_D);
  auto headn = c.alloc<__nv_bfloat16>(T, k_D);
  auto vtok = c.alloc<__nv_bfloat16>(T, k_L);

  const RootWeights& root = weights_.root();

  // ---- text leg (txt_in trio :188-201): zero-center norm -> in_layer -> gelu(tanh) -> out_layer ---
  qi_ops::zero_center_rmsnorm_bf16(ctxp.data, args.ctx, root.txt_norm, S, k_D, k_eps, stream);
  make_linear(root.txt_in_layer, k_D, k_D).forward(c, nn::Tensor<const __nv_bfloat16>{ctxp.data, S, k_D}, ctx_tmp);
  qi_ops::gelu_tanh_bf16_inplace(ctx_tmp.data, std::size_t(S) * k_D, stream);
  make_linear(root.txt_out_layer, k_D, k_D)
      .forward(c, nn::Tensor<const __nv_bfloat16>{ctx_tmp.data, S, k_D}, h.slice(0, S));

  // ---- image leg: CHW latents -> bf16 tokens -> img_in into the target rows (:925-933 fill) --------
  qi_ops::chw_to_tokens_bf16(x_tok.data, args.z_chw, args.lat_h, args.lat_w, k_L, stream);
  make_linear(root.img_in, k_D, k_L).forward(c, nn::Tensor<const __nv_bfloat16>{x_tok.data, T, k_L},
                                             h.slice(S, T));

  // ---- timestep / modulation chain (:941-953 + :797-803 + :227-235) --------------------------------
  // Correctness contract: the reference TimestepProjEmbeddings is a FULL TimestepEmbedding --
  //   temb = linear_2(SiLU(linear_1(t)))  (transformer_qwenimage21.py :157-168 + diffusers
  //   embeddings.TimestepEmbedding.forward; act between the two linears, sample_proj_bias=False).
  // An earlier revision applied SiLU straight onto linear_1's output and never consumed
  // root.timestep_embedder_l2 ([4096,4096]) -- every adaLN scale/gate/nsc in all 32 blocks was
  // then driven by a mis-chained temb, turning rendered images into meaningless texture while
  // every numeric metric stayed green. Ring-diff proof against a live dequantization reference:
  // step-0 rel_l2 improved from 1.0165 to 0.0182 after completing the chain.
  std::vector<__nv_bfloat16> temb_in = qi_temb_input_host(args.timestep);
  auto t_in = c.alloc<__nv_bfloat16>(2, k_TSD);
  CUDA_CHECK(cudaMemcpyAsync(t_in.data, temb_in.data(), temb_in.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  auto x1 = c.alloc<__nv_bfloat16>(2, k_D);  // linear_1 out, silu'd in place, then linear_2 -> emb
  make_linear(root.timestep_embedder_l1, k_D, k_TSD)
      .forward(c, nn::Tensor<const __nv_bfloat16>{t_in.data, 2, k_TSD}, x1);
  qi_ops::silu_bf16_inplace(x1.data, std::size_t(2) * k_D, stream);
  auto emb = c.alloc<__nv_bfloat16>(2, k_D);  // temb proper, consumed by BOTH modulation legs
  make_linear(root.timestep_embedder_l2, k_D, k_D)
      .forward(c, nn::Tensor<const __nv_bfloat16>{x1.data, 2, k_D}, emb);
  auto sc = c.alloc<__nv_bfloat16>(2, k_D);
  CUDA_CHECK(cudaMemcpyAsync(sc.data, emb.data, std::size_t(2) * k_D * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  qi_ops::silu_bf16_inplace(sc.data, std::size_t(2) * k_D, stream);
  auto mod = c.alloc<__nv_bfloat16>(2, 4 * k_D);
  make_linear(root.modulation, 4 * k_D, k_D).forward(c, nn::Tensor<const __nv_bfloat16>{sc.data, 2, k_D}, mod);
  auto nsc = c.alloc<__nv_bfloat16>(2, k_D);
  make_linear(root.norm_out_linear, k_D, k_D).forward(c, nn::Tensor<const __nv_bfloat16>{sc.data, 2, k_D}, nsc);

  // ---- 32 single-stream blocks ------------------------------------------------------------------------
  for (int b = 0; b < k_dit_layers; ++b) {
    const BlockWeights bw = weights_.block(b);
    SlotArena& sa = *slots_;
    dequant_into_slot(sa, bw.q, sa.q, stream);
    dequant_into_slot(sa, bw.k, sa.k, stream);
    dequant_into_slot(sa, bw.v, sa.v, stream);
    dequant_into_slot(sa, bw.o, sa.o, stream);
    dequant_into_slot(sa, bw.gate_up, sa.gate_up, stream);
    dequant_into_slot(sa, bw.down, sa.down, stream);

    // attention leg: LN(scale_a) -> qkv -> head rmsnorm -> interleaved rope -> segmented flash.
    qi_ops::ln_modulate_bf16(xn.data, h.data, mod.data, R, k_D, /*scale_a=*/0, S, k_eps, stream);
    const nn::Tensor<const __nv_bfloat16> xn_t{xn.data, R, k_D};
    auto lin_q = make_linear(static_cast<const __nv_bfloat16*>(sa.q), k_D, k_D);
    auto lin_k = make_linear(static_cast<const __nv_bfloat16*>(sa.k), k_D, k_D);
    auto lin_v = make_linear(static_cast<const __nv_bfloat16*>(sa.v), k_D, k_D);
    auto lin_o = make_linear(static_cast<const __nv_bfloat16*>(sa.o), k_D, k_D);
    lin_q.forward(c, xn_t, qt);
    lin_k.forward(c, xn_t, kt);
    lin_v.forward(c, xn_t, vt);
    qi_ops::qk_head_norm_bf16(qt.data, kt.data, bw.norm_q, bw.norm_k, R, k_heads, k_eps, stream);
    qi_ops::rope_interleaved_bf16(qt.data, angles_dev, R, k_D, k_heads, k_pairs_total, stream);
    qi_ops::rope_interleaved_bf16(kt.data, angles_dev, R, k_D, k_heads, k_pairs_total, stream);

    // Mask equivalence (source-verified): text rows attend top-left-causal over [0,S); target rows attend
    // full over all R kv rows. One flash call per segment, outputs landing in disjoint o ranges.
    flash::Args fa{};
    fa.q = qt.data;
    fa.k = kt.data;
    fa.v = vt.data;
    fa.row_stride = k_D;
    fa.head_stride = k_hd;
    fa.rows = S;
    fa.kv_rows = S;
    fa.kv_row_stride = k_D;
    fa.kv_head_stride = k_hd;
    fa.q_heads = k_heads;
    fa.kv_heads = k_heads;
    fa.head_dim = k_hd;
    fa.mask = flash::Mask::causal;
    fa.out = ot.data;
    nn::attend(c, fa);

    flash::Args fb{};
    fb.q = qt.data + std::size_t(S) * k_D;
    fb.k = kt.data;
    fb.v = vt.data;
    fb.row_stride = k_D;
    fb.head_stride = k_hd;
    fb.rows = T;
    fb.kv_rows = R;
    fb.kv_row_stride = k_D;
    fb.kv_head_stride = k_hd;
    fb.q_heads = k_heads;
    fb.kv_heads = k_heads;
    fb.head_dim = k_hd;
    fb.mask = flash::Mask::full;
    fb.out = ot.data + std::size_t(S) * k_D;
    nn::attend(c, fb);

    const nn::Tensor<const __nv_bfloat16> ot_t{ot.data, R, k_D};
    lin_o.forward(c, ot_t, ytmp);
    qi_ops::gated_residual_tanh_bf16(h.data, ytmp.data, mod.data, R, k_D, /*gate_a=*/1, S, stream);

    // MLP leg: LN(scale_f) -> fused gate_up -> swiglu(gate first) -> down -> gated residual.
    qi_ops::ln_modulate_bf16(xn.data, h.data, mod.data, R, k_D, /*scale_f=*/2, S, k_eps, stream);
    auto lin_gu = make_linear(static_cast<const __nv_bfloat16*>(sa.gate_up), 2 * k_F, k_D);
    auto lin_down = make_linear(static_cast<const __nv_bfloat16*>(sa.down), k_D, k_F);
    lin_gu.forward(c, xn_t, gu);
    qi_ops::swiglu_gate_mul_bf16(mid.data, gu.data, R, k_F, stream);
    lin_down.forward(c, nn::Tensor<const __nv_bfloat16>{mid.data, R, k_F}, ytmp);
    qi_ops::gated_residual_tanh_bf16(h.data, ytmp.data, mod.data, R, k_D, /*gate_f=*/3, S, stream);
  }

  // ---- head: scale-only adaptive LN on the target tail -> proj_out -> CHW velocity ------------------
  // norm_out reads the t==real row (row 0) for every target token (:238-256 selection).
  qi_ops::ln_scale_only_bf16(headn.data, h.data + std::size_t(S) * k_D, nsc.data, T, k_D, k_eps, stream);
  make_linear(root.proj_out, k_L, k_D).forward(c, nn::Tensor<const __nv_bfloat16>{headn.data, T, k_D}, vtok);
  qi_ops::tokens_to_chw_f32(v_out, vtok.data, args.lat_h, args.lat_w, k_L, stream);
}

}  // namespace tela::models::qwenimage
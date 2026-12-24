#include "models/moss/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/moss/kernels/ops.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <vector>

namespace tela::models::moss {
namespace {

constexpr int k_chunk_rows = 8192;

// torch.linspace(1, lower, count) semantics for the sigma grid is S2 territory; here we only
// need the two host-side constant tables, both line-referenced to _RoPE/time-embedding code.

__nv_bfloat16 f32_to_bf(float v) noexcept { return __float2bfloat16(v); }
float bf_to_f32(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }

nn::Linear make_linear(const __nv_bfloat16* w, const __nv_bfloat16* bias, int rows, int cols) noexcept {
  nn::Linear l{};
  l.format = linear::Format::bf16;
  l.w.codes = const_cast<__nv_bfloat16*>(w);
  l.w.bias = bias;
  l.w.rows = rows;
  l.w.cols = cols;
  l.chunk_rows = k_chunk_rows;
  return l;
}

}

std::vector<float> time_sinusoid_f32(double timestep, int freq_dim) {
  if (freq_dim <= 0 || freq_dim % 2 != 0) throw std::runtime_error("moss time_sinusoid: bad freq_dim");
  const int half = freq_dim / 2;
  std::vector<double> freq(half);
  for (int j = 0; j < half; ++j)
    freq[static_cast<std::size_t>(j)] = std::pow(10000.0, -double(j) / double(half));  // :236 fp64 domain
  std::vector<float> out(static_cast<std::size_t>(freq_dim));
  for (int j = 0; j < half; ++j) {
    const double phase = timestep * freq[static_cast<std::size_t>(j)];  // :237 times.double()
    out[static_cast<std::size_t>(j)] = static_cast<float>(std::cos(phase));
    out[static_cast<std::size_t>(half + j)] = static_cast<float>(std::sin(phase));     // :238 cat(cos,sin)
  }
  return out;
}

std::vector<float> rope_bands_f32(int num_bands, double base) {
  if (num_bands <= 0) throw std::runtime_error("moss rope_bands: bad num_bands");
  std::vector<float> bands(static_cast<std::size_t>(num_bands));
  for (int i = 0; i < num_bands; ++i) {
    // :160-161 -- exponent computed as an fp32 tensor division, then reciprocal of base**exp.
    const float exponent = static_cast<float>(i) / static_cast<float>(num_bands);
    bands[static_cast<std::size_t>(i)] = 1.0f / static_cast<float>(std::pow(base, double(exponent)));
  }
  return bands;
}

void build_rope_table_bf16(int height, int width, int text_len, const std::vector<float>& bands,
                           std::vector<__nv_bfloat16>& out) {
  const int nb = static_cast<int>(bands.size());
  if (height <= 0 || width <= 0 || text_len <= 0 || nb <= 0)
    throw std::runtime_error("moss rope table: invalid geometry or empty bands");
  const int n_img = height * width;
  const int seq = n_img + text_len;
  const int cols = 8 * nb;  // 4 coords x num_bands x {sin|cos} == head_dim (head_dim/8 == nb, :154)
  out.assign(static_cast<std::size_t>(seq) * cols, __nv_bfloat16{});
  auto* o = out.data();
  // Coords per token: image rows first ((r,c) with centered h/w), then text rows. (:179-184)
  auto write_row = [&](int n, float c0, float c1, float c2, float c3) {
    __nv_bfloat16* base = o + static_cast<std::size_t>(n) * cols;
    for (int cc = 0; cc < 4; ++cc) {
      const float coord = cc == 0 ? c0 : (cc == 1 ? c1 : (cc == 2 ? c2 : c3));
      for (int b = 0; b < nb; ++b) {
        const float phase = coord * bands[static_cast<std::size_t>(b)];  // :185 fp32 outer product
        base[cc * nb + b] = f32_to_bf(static_cast<float>(std::sin(phase)));
        base[4 * nb + cc * nb + b] = f32_to_bf(static_cast<float>(std::cos(phase)));  // :186 cat(sin|cos)
      }
    }
  };
  for (int r = 0; r < height; ++r) {
    for (int cc = 0; cc < width; ++cc) {
      const int n = r * width + cc;  // meshgrid(indexing='ij') ordering (:179)
      write_row(n, 0.0f, float(text_len), float(r) - float(height - 1) / 2.0f, float(cc) - float(width - 1) / 2.0f);
    }
  }
  for (int t = 0; t < text_len; ++t) write_row(n_img + t, 0.0f, float(t), 0.0f, 0.0f);
}

MossDit::~MossDit() { release_vram(nullptr); }

void MossDit::load(std::shared_ptr<const Safetensors> st_owner, const MossArch& arch, int device,
                   cudaStream_t stream) {
  TELA_CHECK(st_owner && stream, "moss::MossDit::load: null argument");
  gpu::DeviceGuard dg(device);
  device_ = device;
  weights_.inventory(st_owner, arch);
  weights_.place_resident(device, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void MossDit::release_vram(cudaStream_t stream) {
  (void)stream;
  if (!weights_.loaded()) return;
  gpu::DeviceGuard dg(device_);
  weights_.clear();
}

void MossDit::compute_modulations(nn::Ctx& c, double timestep, __nv_bfloat16* mod_dev, __nv_bfloat16* head_dev,
                                  cudaStream_t stream) {
  TELA_CHECK(loaded() && mod_dev && head_dev && stream, "moss compute_modulations: invalid state");
  const int d = arch().dim;
  const int fd = arch().freq_dim;
  // Host fp64-domain sinusoid -> fp32 -> bf16 upload (:236-239 dtype chain).
  const std::vector<float> emb_f32 = time_sinusoid_f32(timestep, fd);
  std::vector<__nv_bfloat16> emb_bf(fd);
  for (int j = 0; j < fd; ++j) emb_bf[static_cast<std::size_t>(j)] = f32_to_bf(emb_f32[static_cast<std::size_t>(j)]);
  auto emb = c.alloc<__nv_bfloat16>(1, fd);
  CUDA_CHECK(cudaMemcpyAsync(emb.data, emb_bf.data(), emb_bf.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  auto mid = make_linear(resident().time_in_w, resident().time_in_b, d, fd)(c, nn::Tensor<const __nv_bfloat16>{emb.data, 1, fd});
  ops::silu_bf16_inplace(mid.data, std::size_t(d), stream);
  auto t_out = make_linear(resident().time_out_w, resident().time_out_b, d, d)(c, mid);
  // .float()/.to(bf16) round-trip at :239-241 is lossless on the bf16 grid: feed straight in.
  make_linear(resident().mod_w, resident().mod_b, 6 * d, d)
      .forward(c, t_out, nn::Tensor<__nv_bfloat16>{mod_dev, 1, 6 * d});
  make_linear(resident().head_w, resident().head_b, 2 * d, d)
      .forward(c, t_out, nn::Tensor<__nv_bfloat16>{head_dev, 1, 2 * d});
}

void MossDit::embed_video(nn::Ctx& c, const float* z_chw_dev, int height, int width, float* h_dev,
                          cudaStream_t stream) {
  TELA_CHECK(loaded() && z_chw_dev && h_dev && stream, "moss embed_video: invalid state");
  const int lc = arch().latent_channels;
  const int d = arch().dim;
  const int n_tok = height * width;
  auto tok = c.alloc<__nv_bfloat16>(n_tok, lc);
  ops::chw_to_tokens_bf16(tok.data, z_chw_dev, height, width, lc, stream);
  auto emb = make_linear(resident().video_emb_w, resident().video_emb_b, d, lc)(
      c, nn::Tensor<const __nv_bfloat16>{tok.data, n_tok, lc});
  ops::bf16_to_fp32(h_dev, emb.data, std::size_t(n_tok) * d, stream);
}

void MossDit::run_block_core(nn::Ctx& c, const BlockW& bw, const BranchState& br, const __nv_bfloat16* mod_dev,
                             bool round_pre_mod, cudaStream_t stream) {
  const int d = arch().dim;
  const int f = arch().ffn_dim;
  const int hd = arch().head_dim;
  const int heads = arch().heads;
  const int rows = br.seq_len();
  // Unbind order from :139 over the shared modulation row: [shift_a|scale_a|gate_a|shift_f|scale_f|gate_f].
  const __nv_bfloat16* shift_a = mod_dev;
  const __nv_bfloat16* scale_a = mod_dev + d;
  const __nv_bfloat16* gate_a = mod_dev + 2 * d;
  const __nv_bfloat16* shift_f = mod_dev + 3 * d;
  const __nv_bfloat16* scale_f = mod_dev + 4 * d;
  const __nv_bfloat16* gate_f = mod_dev + 5 * d;

  // Attention leg (:140-145).
  auto y = c.alloc<__nv_bfloat16>(rows, d);
  ops::rms_modulate(y.data, br.h_dev, bw.norm1, scale_a, shift_a, rows, d, round_pre_mod, stream);
  auto q = c.alloc<__nv_bfloat16>(rows, d);
  auto k = c.alloc<__nv_bfloat16>(rows, d);
  auto v = c.alloc<__nv_bfloat16>(rows, d);
  make_linear(bw.proj_q, nullptr, d, d).forward(c, nn::Tensor<const __nv_bfloat16>{y.data, rows, d}, q);
  make_linear(bw.proj_k, nullptr, d, d).forward(c, nn::Tensor<const __nv_bfloat16>{y.data, rows, d}, k);
  make_linear(bw.proj_v, nullptr, d, d).forward(c, nn::Tensor<const __nv_bfloat16>{y.data, rows, d}, v);
  ops::qk_norm_headed(q.data, k.data, bw.q_norm, bw.k_norm, rows, heads, hd, stream);
  // Joint rope table covers exactly this branch's rows (:87 / :250).
  ops::rope_apply_half_split(q.data, k.data, br.rope_dev, rows, heads, hd, stream);
  auto attn = c.alloc<__nv_bfloat16>(rows, d);
  flash::Args fa{};
  fa.q = q.data;
  fa.k = k.data;
  fa.v = v.data;
  fa.row_stride = d;
  fa.head_stride = hd;
  fa.rows = rows;
  fa.kv_rows = rows;
  fa.kv_row_stride = d;
  fa.kv_head_stride = hd;
  fa.q_heads = heads;
  fa.kv_heads = heads;
  fa.head_dim = hd;
  fa.mask = flash::Mask::full;
  fa.out = attn.data;
  nn::attend(c, fa);
  auto obuf = c.alloc<__nv_bfloat16>(rows, d);
  make_linear(bw.proj_o, nullptr, d, d).forward(c, nn::Tensor<const __nv_bfloat16>{attn.data, rows, d}, obuf);
  ops::gated_residual_add(br.h_dev, obuf.data, gate_a, rows, d, stream);

  // FFN leg (:146-148): fused unbiased up_gate with hidden=first half, gate=second half (:147 chunk order).
  auto y2 = c.alloc<__nv_bfloat16>(rows, d);
  ops::rms_modulate(y2.data, br.h_dev, bw.norm2, scale_f, shift_f, rows, d, false, stream);
  auto raw = c.alloc<__nv_bfloat16>(rows, 2 * f);
  make_linear(bw.ffn_up_gate, nullptr, 2 * f, d).forward(c, nn::Tensor<const __nv_bfloat16>{y2.data, rows, d}, raw);
  auto situ_out = c.alloc<__nv_bfloat16>(rows, f);
  ops::situ_gated(situ_out.data, raw.data, rows, f, stream);
  auto down = c.alloc<__nv_bfloat16>(rows, d);
  make_linear(bw.ffn_down, nullptr, d, f).forward(c, nn::Tensor<const __nv_bfloat16>{situ_out.data, rows, f}, down);
  ops::gated_residual_add(br.h_dev, down.data, gate_f, rows, d, stream);
}

void MossDit::run_main_block_one(nn::Ctx& c, int idx, const BranchState& br, const __nv_bfloat16* mod_dev,
                                 cudaStream_t stream) {
  TELA_CHECK(loaded() && stream, "moss run_main_block_one: invalid state");
  weights_.stream_block(idx, stream);
  [[maybe_unused]] auto scope = c.scope();
  run_block_core(c, weights_.block_view(), br, mod_dev, idx == 0, stream);
}

void MossDit::run_main_block_pair(nn::Ctx& c, int idx, const BranchState& pos, const BranchState& neg,
                                  const __nv_bfloat16* mod_dev, cudaStream_t stream) {
  TELA_CHECK(loaded() && stream, "moss run_main_block_pair: invalid state");
  weights_.stream_block(idx, stream);
  const BlockW bw = weights_.block_view();
  {
    [[maybe_unused]] auto s = c.scope();
    run_block_core(c, bw, pos, mod_dev, idx == 0, stream);
  }
  // neg==null honors the dit.h contract (skipped layers): pos-only fallback keeps the caller
  // loop single-sourced even when the negative branch omits this block. round_pre_mod stays
  // false here -- the reference decides it per-BLOCK (idx==0), never per-branch (:253-255).
  if (neg.h_dev) {
    [[maybe_unused]] auto s = c.scope();
    run_block_core(c, bw, neg, mod_dev, idx == 0, stream);
  }
}

void MossDit::run_text_block_core(nn::Ctx& c, const TextBlockW& tw, const BranchState& br, cudaStream_t stream) {
  const int d = arch().dim;
  const int f = arch().ffn_dim;
  const int hd = arch().head_dim;
  const int heads = arch().heads;
  const int S = br.text_len;
  // _TextBlock dtype flow is uniformly bf16 (:104-110): no gates, bf16 residuals, norms whose
  // inputs are already bf16-quantized. Working copy lives in x; txt_dev is refreshed on exit.
  auto x = c.alloc<__nv_bfloat16>(S, d);
  CUDA_CHECK(cudaMemcpyAsync(x.data, br.txt_dev, std::size_t(S) * d * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  auto n1 = c.alloc<__nv_bfloat16>(S, d);
  ops::rmsnorm_bf16_in(n1.data, x.data, tw.norm1, S, d, stream);
  auto qkv = c.alloc<__nv_bfloat16>(S, 3 * d);
  make_linear(tw.qkv_w, tw.qkv_b, 3 * d, d).forward(c, nn::Tensor<const __nv_bfloat16>{n1.data, S, d}, qkv);
  // chunk(3,-1) at :105 -- column segments [q|k|v] within each row; split into dense buffers so
  // the norm/rope kernels can assume stride-d rows (per-row D2D copies; S is small text length).
  auto q = c.alloc<__nv_bfloat16>(S, d);
  auto k = c.alloc<__nv_bfloat16>(S, d);
  auto v = c.alloc<__nv_bfloat16>(S, d);
  for (int seg = 0; seg < 3; ++seg) {
    const __nv_bfloat16* src = qkv.data + std::size_t(seg) * d;
    __nv_bfloat16* dst = seg == 0 ? q.data : (seg == 1 ? k.data : v.data);
    for (int r = 0; r < S; ++r)
      CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(r) * d, src + std::size_t(r) * 3 * d, d * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
  }
  ops::qk_norm_headed(q.data, k.data, tw.q_norm, tw.k_norm, S, heads, hd, stream);
  // Rope slice: only the TEXT TAIL rows of the branch table apply here (:251 rope[:, H*W:]).
  ops::rope_apply_half_split(q.data, k.data, br.rope_dev + std::size_t(br.video_tokens) * hd, S, heads, hd, stream);
  auto attn = c.alloc<__nv_bfloat16>(S, d);
  flash::Args fa{};
  fa.q = q.data;
  fa.k = k.data;
  fa.v = v.data;
  fa.row_stride = d;
  fa.head_stride = hd;
  fa.rows = S;
  fa.kv_rows = S;
  fa.kv_row_stride = d;
  fa.kv_head_stride = hd;
  fa.q_heads = heads;
  fa.kv_heads = heads;
  fa.head_dim = hd;
  fa.mask = flash::Mask::full;
  fa.out = attn.data;
  nn::attend(c, fa);
  auto obuf = c.alloc<__nv_bfloat16>(S, d);
  make_linear(tw.proj_w, tw.proj_b, d, d).forward(c, nn::Tensor<const __nv_bfloat16>{attn.data, S, d}, obuf);
  ops::bf16_add_inplace(x.data, obuf.data, std::size_t(S) * d, stream);  // all-bf16 residual (:108)
  auto n2 = c.alloc<__nv_bfloat16>(S, d);
  ops::rmsnorm_bf16_in(n2.data, x.data, tw.norm2, S, d, stream);
  auto up = c.alloc<__nv_bfloat16>(S, f);
  make_linear(tw.ffn_up_w, tw.ffn_up_b, f, d).forward(c, nn::Tensor<const __nv_bfloat16>{n2.data, S, d}, up);
  auto gate = c.alloc<__nv_bfloat16>(S, f);
  make_linear(tw.ffn_gate_w, tw.ffn_gate_b, f, d).forward(c, nn::Tensor<const __nv_bfloat16>{n2.data, S, d}, gate);
  auto situ_out = c.alloc<__nv_bfloat16>(S, f);
  ops::situ_two_bf16(situ_out.data, up.data, gate.data, std::size_t(S) * f, stream);
  auto down = c.alloc<__nv_bfloat16>(S, d);
  make_linear(tw.ffn_down_w, tw.ffn_down_b, d, f)
      .forward(c, nn::Tensor<const __nv_bfloat16>{situ_out.data, S, f}, down);
  ops::bf16_add_inplace(x.data, down.data, std::size_t(S) * d, stream);
  CUDA_CHECK(cudaMemcpyAsync(br.txt_dev, x.data, std::size_t(S) * d * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
}

void MossDit::run_text_block_one(nn::Ctx& c, int block_idx, const BranchState& br, cudaStream_t stream) {
  TELA_CHECK(loaded() && stream, "moss run_text_block_one: invalid state");
  weights_.stream_text_block(block_idx, stream);
  [[maybe_unused]] auto scope = c.scope();
  run_text_block_core(c, weights_.text_block_view(), br, stream);
}

void MossDit::run_text_block_pair(nn::Ctx& c, int block_idx, const BranchState& pos, const BranchState& neg,
                                  cudaStream_t stream) {
  TELA_CHECK(loaded() && stream, "moss run_text_block_pair: invalid state");
  weights_.stream_text_block(block_idx, stream);
  const TextBlockW tw = weights_.text_block_view();
  {
    [[maybe_unused]] auto s = c.scope();
    run_text_block_core(c, tw, pos, stream);
  }
  if (neg.txt_dev) {  // null-neg tolerated symmetrically with run_main_block_pair
    [[maybe_unused]] auto s = c.scope();
    run_text_block_core(c, tw, neg, stream);
  }
}

void MossDit::embed_text_branch(nn::Ctx& c, const BranchState& br, cudaStream_t stream) {
  TELA_CHECK(loaded() && br.ctx_in_dev && br.txt_dev && stream, "moss embed_text_branch: invalid state");
  const int d = arch().dim;
  const int td = arch().text_dim;
  const int S = br.text_len;
  // proj cast-to-weight-dtype at :120 is identity for our bf16 context upload.
  make_linear(resident().text_proj_w, resident().text_proj_b, d, td)
      .forward(c, nn::Tensor<const __nv_bfloat16>{br.ctx_in_dev, S, td},
               nn::Tensor<__nv_bfloat16>{br.txt_dev, S, d});
  run_text_block_one(c, 0, br, stream);
  run_text_block_one(c, 1, br, stream);
  // Widen the embedded text rows into the joint fp32 residual stream (:252 cat lands here).
  ops::bf16_to_fp32(br.h_dev + std::size_t(br.video_tokens) * d, br.txt_dev, std::size_t(S) * d, stream);
}

void MossDit::run_head(nn::Ctx& c, const BranchState& br, const __nv_bfloat16* head_dev, int height, int width,
                       float* v_chw_dev, cudaStream_t stream) {
  TELA_CHECK(loaded() && head_dev && v_chw_dev && stream, "moss run_head: invalid state");
  const int d = arch().dim;
  const int lc = arch().latent_channels;
  const int N = height * width;
  auto xn = c.alloc<__nv_bfloat16>(N, d);
  ops::final_rmsnorm_round_in(xn.data, br.h_dev, resident().final_norm_w, N, d, stream);
  auto modded = c.alloc<__nv_bfloat16>(N, d);
  // Layout contract (:257): head[:,0] adds as shift, head[:,1] multiplies via (1+·).
  ops::head_modulate_bf16(modded.data, xn.data, head_dev + d, head_dev, N, d, stream);
  auto v_tok = c.alloc<__nv_bfloat16>(N, lc);
  make_linear(resident().final_lin_w, nullptr, lc, d)
      .forward(c, nn::Tensor<const __nv_bfloat16>{modded.data, N, d}, v_tok);
  ops::tokens_to_chw_f32(v_chw_dev, v_tok.data, height, width, lc, stream);
}

}
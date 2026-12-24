#include "models/zimage/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/zimage/kernels/ops.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::zimage {
namespace {

constexpr std::size_t k_chunk_rows = 8192;

// TEMP DIAGNOSTIC: full-tensor block-boundary dumps for an independent numpy
// oracle differential. Env TELA_ZIMAGE_DUMP_BLOCKS=<dir>; each dump writes <dir>/<ctr>_<tag>.bin
// (raw little-endian) plus a stderr line carrying rows/begin so python can replay ordering.
// Row-slice dumps are bf16 [rows x cols]; blob dumps are raw fp32 buffers.
struct DiagDump {
  const char* dir = nullptr;
  static inline int& ctr() {
    static int n = 0;
    return n;
  }
  void init() {
    if (!dir) dir = std::getenv("TELA_ZIMAGE_DUMP_BLOCKS");
  }
  void row_slice(cudaStream_t stream, const __nv_bfloat16* base_dev, int row_begin, int rows, int cols,
                 const char* tag) {
    if (!dir || !base_dev || rows <= 0) return;
    std::vector<unsigned short> host(std::size_t(rows) * std::size_t(cols));
    CUDA_CHECK(cudaMemcpyAsync(host.data(), base_dev + std::size_t(row_begin) * std::size_t(cols),
                               host.size() * sizeof(unsigned short), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    (void)row_begin;  // slices are dumped as standalone tensors; absolute row offsets not needed
    emit_blob(host.data(), host.size() * sizeof(unsigned short), tag, rows, cols);
  }
  void blob(cudaStream_t stream, const void* dev, std::size_t bytes, const char* tag, int rows, int cols) {
    if (!dir || !dev) return;
    std::vector<unsigned char> host(bytes);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), dev, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    emit_blob(host.data(), bytes, tag, rows, cols);
  }
  void emit_blob(const void* host, std::size_t bytes, const char* tag, int rows, int cols) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%03d_%s.bin", dir, ctr(), tag);
    if (FILE* f = std::fopen(path, "wb")) {
      std::fwrite(host, 1, bytes, f);
      std::fclose(f);
    }
    std::fprintf(stderr, "[zdump] %03d %s rows=%d cols=%d bytes=%zu\n", ctr(), tag, rows, cols, bytes);
    ++ctr();
  }
};

// TEMP DIAGNOSTIC: sampled hidden-state RMS trace per block.
// Env-gated via TELA_ZIMAGE_DEBUG_STATS; copies only 16 spread rows so overhead stays
// negligible, and never runs unless the operator opted in. Used to localize where the
// velocity field starts diverging exponentially across diffusion steps.
// seg_rows > 0 marks the trailing caption segment [rows-seg_rows, rows); its stats print
// separately so a blowing-up caption/pad tail cannot hide inside a global average.
void trace_hidden(const char* tag, int layer, int rows, int dim, const __nv_bfloat16* dev, cudaStream_t stream,
                  int seg_rows = 0) {
  static const bool on = std::getenv("TELA_ZIMAGE_DEBUG_STATS") != nullptr;
  if (!on || !dev || rows <= 0 || dim <= 0) return;
  constexpr int k_max_samples = 16;
  std::vector<int> idx(k_max_samples);
  int n = 0;
  for (int k = 0; k < k_max_samples; ++k) {
    const int r = (rows == 1) ? 0 : int(std::int64_t(k) * (rows - 1) / (k_max_samples - 1));
    if (n == 0 || idx[n - 1] != r) idx[n++] = r;
  }
  std::vector<unsigned short> host(std::size_t(n) * dim);
  double mn = 1e30, mx = -1e30, acc = 0;
  int ni = 0;
  double sn = 0, smx = 0;
  for (int k = 0; k < n; ++k) {
    CUDA_CHECK(cudaMemcpyAsync(host.data() + std::size_t(k) * dim, dev + std::size_t(idx[k]) * dim,
                               std::size_t(dim) * sizeof(unsigned short), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double ss = 0;
    for (int cc = 0; cc < dim; ++cc) {
      const unsigned short u = host[std::size_t(k) * dim + cc];
      const float f = [&] {
        unsigned int bits = unsigned(u) << 16;
        float out;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
      }();
      ss += double(f) * f;
    }
    const double rms = std::sqrt(ss / dim);
    const bool in_seg = seg_rows > 0 && idx[k] >= rows - seg_rows;
    if (!in_seg) {
      if (rms < mn) mn = rms;
      if (rms > mx) mx = rms;
      acc += rms;
    } else {
      ++ni;
      sn += rms;
      if (rms > smx) smx = rms;
    }
  }
  if (seg_rows > 0)
    std::fprintf(stderr, "[zdit] %s%-3d img[%d] rms[%.4g..%.4g m=%.4g] seg(%d) rms_max=%.4g m=%.4g\n", tag, layer, ni,
                 mn == 1e30 ? 0.0 : mn, mx == -1e30 ? 0.0 : mx, ni ? acc / ni : 0.0, seg_rows, smx,
                 ni ? sn / ni : 0.0);
  else
    std::fprintf(stderr, "[zdit] %s%-3d rows=%d rms_min=%.4g rms_max=%.4g rms_mean=%.4g\n", tag, layer, rows,
                 mn == 1e30 ? 0.0 : mn, mx == -1e30 ? 0.0 : mx, acc / n);
}

}

ZImageDit::~ZImageDit() noexcept {
  if (h_seq_dev_) (void)cudaFree(h_seq_dev_);
  if (coords_dev_) (void)cudaFree(coords_dev_);
  if (freqs_dev_) (void)cudaFree(freqs_dev_);
  if (cap_cache_dev_) (void)cudaFree(cap_cache_dev_);
}

nn::Linear ZImageDit::make_linear(const __nv_bfloat16* w, const __nv_bfloat16* bias, int rows, int cols) const
    noexcept {
  nn::Linear l{};
  l.format = linear::Format::bf16;
  l.w.codes = const_cast<__nv_bfloat16*>(w);
  l.w.bias = bias;
  l.w.rows = rows;
  l.w.cols = cols;
  l.chunk_rows = static_cast<int>(k_chunk_rows);
  return l;
}

void ZImageDit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, int device,
                     cudaStream_t stream) {
  TELA_CHECK(st_owner && stream, "zimage::dit load: null argument");
  if (arch.weight_format != linear::Format::bf16)
    throw std::runtime_error("zimage loader currently supports BF16 checkpoints only; convert the weights first");
  gpu::DeviceGuard dg(device);
  release_vram(stream);
  arch_ = arch;
  device_ = device;

  // Diagnostic bisect knob for the undocumented fused-qkv segment order (see dit.h qkv_order_).
  // Accepts any permutation string like "qkv", "kqv", "vqk", or raw "012"-style digits.
  if (const char* raw = std::getenv("TELA_ZIMAGE_QKV")) {
    std::string s{raw};
    const auto letter = [](char ch) -> int {
      switch (ch) {
      case 'q': return 0;
      case 'k': return 1;
      case 'v': return 2;
      default: return -1;
      }
    };
    bool bad = s.size() != 3;
    int seen_mask = 0;
    for (int i = 0; i < 3 && !bad; ++i) {
      int seg = -1;
      if (s[i] >= '0' && s[i] <= '2') {
        seg = s[i] - '0';
      } else {
        seg = letter(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
      }
      if (seg >= 0 && seg < 3 && ((seen_mask >> seg) & 1) == 0) {
        qkv_order_[i] = seg;
        seen_mask |= 1 << seg;
      } else {
        bad = true;
      }
    }
    if (bad || seen_mask != 7)
      throw std::runtime_error("TELA_ZIMAGE_QKV must be a permutation of q/k/v segments");
  }

  load_weights(weights_, std::move(st_owner), arch_, device_, stream);

  // TEMP DIAGNOSTIC: sampled-hash dump of loaded weight regions so a Python
  // counterpart can verify byte-level fidelity of the host->device path against the raw
  // safetensors file. Env-gated; never runs by default.
  if (std::getenv("TELA_ZIMAGE_DUMP_HASHES")) {
    auto fnv = [](const unsigned char* p, std::size_t n) {
      std::uint64_t h = 0xcbf29ce484222325ull;
      for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
      }
      return h;
    };
    const int bd = arch_.dim;
    std::vector<unsigned char> buf(4096);
    struct Item {
      const char* name;
      const __nv_bfloat16* dev;
      std::size_t total_bytes;
    };
    // NOTE: block(0) is the first NOISE-REFINER block; backbone "layers.N" lives at
    // index refiner_layers + N. Sampling backbone layer 0 therefore means block(nr+0).
    const BlockW& b0 = weights_.block(static_cast<std::size_t>(arch_.refiner_layers));
    const Item items[] = {
        {"layers.0.qkv", b0.qkv_w, std::size_t(3) * bd * bd * sizeof(__nv_bfloat16)},
        {"layers.0.out", b0.out_w, std::size_t(bd) * bd * sizeof(__nv_bfloat16)},
        {"layers.0.w1", b0.w1, std::size_t(arch_.ffn_dim) * bd * sizeof(__nv_bfloat16)},
        {"x_embedder", weights_.fixed.x_emb_w, std::size_t(bd) * k_patch_cols * sizeof(__nv_bfloat16)},
    };
    for (const Item& it : items) {
      // three windows: head / middle / tail of the flat device buffer
      std::size_t offs[3] = {0, it.total_bytes / 2 - 2048, it.total_bytes - 4096};
      for (std::size_t wi = 0; wi < 3; ++wi) {
        CUDA_CHECK(cudaMemcpy(buf.data(), reinterpret_cast<const unsigned char*>(it.dev) + offs[wi], buf.size(),
                              cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "[zhash] %s win=%zu off=%zu fnv=%016llx\n", it.name, wi, offs[wi],
                     static_cast<unsigned long long>(fnv(buf.data(), buf.size())));
      }
    }
  }
}

void ZImageDit::release_buffers() noexcept {
  if (h_seq_dev_) {
    (void)cudaFree(h_seq_dev_);
    h_seq_dev_ = nullptr;
    h_seq_bytes_ = 0;
  }
  if (coords_dev_) {
    (void)cudaFree(coords_dev_);
    coords_dev_ = nullptr;
    coords_bytes_ = 0;
  }
  if (freqs_dev_) {
    (void)cudaFree(freqs_dev_);
    freqs_dev_ = nullptr;
  }
  if (cap_cache_dev_) {
    (void)cudaFree(cap_cache_dev_);
    cap_cache_dev_ = nullptr;
    cap_cache_bytes_ = 0;
  }
}

void ZImageDit::release_vram(cudaStream_t stream) {
  (void)stream;
  gpu::DeviceGuard dg(device_);
  release_buffers();
  weights_.arena.release();
  weights_ = Weights{};
}

void ZImageDit::prepare(const Geometry& geo, int device, cudaStream_t stream) {
  TELA_CHECK(loaded() && stream && geo.latent_h > 0 && geo.latent_w > 0 && geo.cap_len_raw > 0,
             "zimage::dit prepare: invalid state");
  gpu::DeviceGuard dg(device);
  release_buffers();  // geometry buffers only - weights must survive
  device_ = device;

  const int d = arch_.dim;
  const std::size_t s_rows = static_cast<std::size_t>(geo.seq_len());
  h_seq_bytes_ = s_rows * std::size_t(d) * sizeof(__nv_bfloat16);
  CUDA_CHECK(cudaMalloc(&h_seq_dev_, h_seq_bytes_));

  const int ori = geo.x_ori();
  const int px = geo.x_padded();
  const int pc = geo.cap_padded();
  const int tw = geo.token_w();
  coords_bytes_ = s_rows * 3 * sizeof(std::int32_t);
  std::vector<std::int32_t> coords(s_rows * 3);
  // Coordinate contract, adjudicated against TWO independent references that agree:
  //   a) stable-diffusion.cpp Rope::gen_z_image_ids (working C++ inference on this exact
  //      checkpoint family): txt ids continue over the WHOLE padded span ((i%len)+1),
  //      image axis0 index = padded_cap_len + 1 constant, img rows/cols are 0-based,
  //      image pad rows are (0,0,0);
  //   b) diffusers ZImageTransformer2DModel: caption grid spans the rounded-up length
  //      from (1,0,0) and patch grids start at (cap_len_rounded+1,0,0); basic-mode
  //      unified keeps padded rows inside attention (bs=1 => no mask exclusion).
  // Note: an earlier same-day edit switched to raw-cap-length bases following one
  // misreading of the diffusers slicing; the sd.cpp evidence settles it back here.
  for (int n = 0; n < px; ++n) {
    std::int32_t* row = coords.data() + std::size_t(n) * 3;
    if (n < ori) {
      row[0] = pc + 1;
      row[1] = n / tw;
      row[2] = n % tw;
    } else {
      row[0] = row[1] = row[2] = 0;
    }
  }
  for (int i = 0; i < pc; ++i) {
    std::int32_t* row = coords.data() + std::size_t(px + i) * 3;
    row[0] = i + 1;
    row[1] = 0;
    row[2] = 0;
  }
  CUDA_CHECK(cudaMalloc(&coords_dev_, coords_bytes_));
  CUDA_CHECK(
      cudaMemcpyAsync(coords_dev_, coords.data(), coords_bytes_, cudaMemcpyHostToDevice, stream));

  const int pairs = arch_.head_dim / 2;
  std::vector<float> freqs(static_cast<std::size_t>(pairs));
  constexpr double k_axis_dims[3] = {double(k_rope_axes_dims[0]), double(k_rope_axes_dims[1]),
                                     double(k_rope_axes_dims[2])};
  const int axis_base[3] = {0, k_rope_axes_dims[0] / 2, (k_rope_axes_dims[0] + k_rope_axes_dims[1]) / 2};
  for (int p = 0; p < pairs; ++p) {
    const int axis = (p < axis_base[1]) ? 0 : ((p < axis_base[2]) ? 1 : 2);
    const int j = p - axis_base[axis];
    const double expo = 2.0 * double(j) / k_axis_dims[axis];
    freqs[static_cast<std::size_t>(p)] = float(std::pow(k_rope_theta, -expo));
  }
  const std::size_t freqs_bytes = freqs.size() * sizeof(float);
  CUDA_CHECK(cudaMalloc(&freqs_dev_, freqs_bytes));
  CUDA_CHECK(cudaMemcpyAsync(freqs_dev_, freqs.data(), freqs_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ZImageDit::run_block(nn::Ctx& c, const BlockW& bw, const Geometry& geo, int row_begin, int row_count,
                          const float* scale_msa, const float* gate_msa, const float* scale_mlp, const float* gate_mlp,
                          cudaStream_t stream, bool deep_dump) {
  const bool ex = !c.is_measuring();
  const int d = arch_.dim;
  const int f = arch_.ffn_dim;
  const int hd = arch_.head_dim;
  const int heads = arch_.heads;
  __nv_bfloat16* const hb = h_seq_dev_ + std::size_t(row_begin) * d;
  // TEMP DIAGNOSTIC: intra-block bisection dumps for gold-standard torch diff.
  // Enabled only for main block 0; same env gate and file naming as the boundary dumps.
  DiagDump deep;
  deep.init();
  const bool dd = ex && deep_dump && deep.dir;
  if (dd) {
    deep.row_slice(stream, hb, 0, row_count, d, "b0_hin");       // un-normalized block input
    deep.blob(stream, scale_msa, sizeof(float) * d, "b0_scale_msa", 1, d);
    deep.blob(stream, gate_msa, sizeof(float) * d, "b0_gate_msa", 1, d);
    deep.blob(stream, scale_mlp, sizeof(float) * d, "b0_scale_mlp", 1, d);
    deep.blob(stream, gate_mlp, sizeof(float) * d, "b0_gate_mlp", 1, d);
  }

  auto normed = c.alloc<__nv_bfloat16>(row_count, d);
  if (ex) ops::rms_norm_global_scale(normed.data, hb, bw.attn_norm1, scale_msa, row_count, d, k_norm_eps, stream);
  if (dd) deep.row_slice(stream, normed.data, 0, row_count, d, "b0_qkvin");

  auto qkv = c.alloc<__nv_bfloat16>(row_count, 3 * d);
  // Correctness contract: the fused QKV projection MUST consume the attention_norm1 *
  // scale_msa output (official: self.attention(self.attention_norm1(x) * scale_msa)). Feeding
  // the raw residual rows `hb` here instead makes every layer run attention on un-normalized
  // hidden states -> softmax logits of wildly wrong scale (attn_raw rms blowup x2.3 img / x7.5
  // cap under identical inputs), garbage attention mixing, prompt conditioning washed out.
  // Caught via sub-operator teacher forcing: the normalized input matched the torch reference
  // bitwise while the q/k pre-rope outputs were already decorrelated.
  make_linear(bw.qkv_w, nullptr, 3 * d, d).forward(c, nn::Tensor<const __nv_bfloat16>{normed.data, row_count, d}, qkv);

  auto qb = c.alloc<__nv_bfloat16>(row_count, d);
  auto kb = c.alloc<__nv_bfloat16>(row_count, d);
  // Correctness note: v must live in its own dense buffer too. flash::attend reads
  // BOTH k and v through the single kv_row_stride field, so a packed-v pointer at stride 3*d
  // paired with a dense-k pointer at stride d made every attention layer read K out of bounds
  // and V misstrided — silent structured-noise output despite an otherwise faithful pipeline.
  auto vb = c.alloc<__nv_bfloat16>(row_count, d);
  if (ex)
    ops::split_qkv_bf16(qkv.data, qb.data, kb.data, vb.data, row_count, d, qkv_order_[0], qkv_order_[1],
                        qkv_order_[2], stream);
  if (ex) ops::qk_rmsnorm_headed(qb.data, kb.data, bw.q_norm, bw.k_norm, row_count, heads, hd, k_qk_norm_eps, stream);
  if (dd) {
    deep.row_slice(stream, qb.data, 0, row_count, d, "b0_qprerope");
    deep.row_slice(stream, kb.data, 0, row_count, d, "b0_kprerope");
  }
  if (ex) ops::rope_urpe_inplace(qb.data, kb.data, coords_dev_ + std::size_t(row_begin) * 3, freqs_dev_, row_count,
                                 heads, hd, stream);
  if (dd) {
    deep.row_slice(stream, qb.data, 0, row_count, d, "b0_qrope");
    deep.row_slice(stream, kb.data, 0, row_count, d, "b0_krope");
  }

  auto attn_out = c.alloc<__nv_bfloat16>(row_count, d);
  flash::Args fa{};
  fa.q = qb.data;
  fa.k = kb.data;
  fa.v = vb.data;
  fa.row_stride = d;
  fa.head_stride = hd;
  fa.rows = row_count;
  fa.kv_rows = row_count;
  fa.kv_row_stride = d;
  fa.kv_head_stride = hd;
  fa.q_heads = heads;
  fa.kv_heads = heads;
  fa.head_dim = hd;
  fa.mask = flash::Mask::full;
  fa.out = attn_out.data;
  nn::attend(c, fa);
  if (dd) deep.row_slice(stream, attn_out.data, 0, row_count, d, "b0_attn_raw");

  auto obuf = c.alloc<__nv_bfloat16>(row_count, d);
  make_linear(bw.out_w, nullptr, d, d).forward(c, nn::Tensor<const __nv_bfloat16>{attn_out.data, row_count, d}, obuf);
  if (dd) deep.row_slice(stream, obuf.data, 0, row_count, d, "b0_attn_proj");
  if (ex) ops::gated_rms_norm_add(hb, obuf.data, bw.attn_norm2, gate_msa, row_count, d, k_norm_eps, stream);
  if (dd) deep.row_slice(stream, hb, 0, row_count, d, "b0_after_attn_res");

  auto ffn_in = c.alloc<__nv_bfloat16>(row_count, d);
  if (ex) ops::rms_norm_global_scale(ffn_in.data, hb, bw.ffn_norm1, scale_mlp, row_count, d, k_norm_eps, stream);
  if (dd) deep.row_slice(stream, ffn_in.data, 0, row_count, d, "b0_ffnin");
  auto h1 = c.alloc<__nv_bfloat16>(row_count, f);
  make_linear(bw.w1, nullptr, f, d)
      .forward(c, nn::Tensor<const __nv_bfloat16>{ffn_in.data, row_count, d}, h1);
  auto h3 = c.alloc<__nv_bfloat16>(row_count, f);
  make_linear(bw.w3, nullptr, f, d)
      .forward(c, nn::Tensor<const __nv_bfloat16>{ffn_in.data, row_count, d}, h3);
  if (ex) ops::silu_mul_bf16(h1.data, h1.data, h3.data, std::size_t(row_count) * f, stream);
  if (dd) deep.row_slice(stream, h1.data, 0, row_count, f, "b0_ffn_h");
  auto o2 = c.alloc<__nv_bfloat16>(row_count, d);
  make_linear(bw.w2, nullptr, d, f).forward(c, nn::Tensor<const __nv_bfloat16>{h1.data, row_count, f}, o2);
  if (dd) deep.row_slice(stream, o2.data, 0, row_count, d, "b0_ffn_o");
  if (ex) ops::gated_rms_norm_add(hb, o2.data, bw.ffn_norm2, gate_mlp, row_count, d, k_norm_eps, stream);
}

void ZImageDit::run_core(nn::Ctx& c, const Geometry& geo, const StepArgs& args, cudaStream_t stream, bool execute) {
  const bool ex = execute && !c.is_measuring();
  const int d = arch_.dim;
  const int s_rows = geo.seq_len();
  const int px = geo.x_padded();
  const int ori = geo.x_ori();
  const int nr = arch_.refiner_layers;
  const int depth = arch_.depth;
  DiagDump diag;
  diag.init();

  auto t_sin = c.alloc<__nv_bfloat16>(1, k_t_freq_dim);
  if (ex) ops::timestep_sinusoid_upload(args.t_value, t_sin.data, k_t_freq_dim, stream);
  auto t_mid = c.alloc<__nv_bfloat16>(1, k_t_mid_dim);
  make_linear(weights_.fixed.t_in_w, weights_.fixed.t_in_b, k_t_mid_dim, k_t_freq_dim)
      .forward(c, nn::Tensor<const __nv_bfloat16>{t_sin.data, 1, k_t_freq_dim}, t_mid);
  if (ex) ops::silu_bf16(t_mid.data, t_mid.data, k_t_mid_dim, stream);
  auto adaln = c.alloc<__nv_bfloat16>(1, k_adaln_embed_dim);
  make_linear(weights_.fixed.t_out_w, weights_.fixed.t_out_b, k_adaln_embed_dim, k_t_mid_dim)
      .forward(c, nn::Tensor<const __nv_bfloat16>{t_mid.data, 1, k_t_mid_dim}, adaln);

  auto z_tok = c.alloc<__nv_bfloat16>(ori, k_patch_cols);
  if (ex) ops::patchify_2x2_bf16(args.z_chw_dev, z_tok.data, geo.latent_h, geo.latent_w, stream);
  make_linear(weights_.fixed.x_emb_w, weights_.fixed.x_emb_b, d, k_patch_cols)
      .forward(c, nn::Tensor<const __nv_bfloat16>{z_tok.data, ori, k_patch_cols},
               nn::Tensor<__nv_bfloat16>{h_seq_dev_, ori, d});
  if (ex && px > ori)
    ops::fill_rows_from_vector(h_seq_dev_ + std::size_t(ori) * d, weights_.fixed.x_pad_token, 0, px - ori, d, stream);
  if (ex) {
    diag.blob(stream, args.z_chw_dev, std::size_t(k_latent_channels) * geo.latent_h * geo.latent_w * sizeof(float),
              "zin", geo.latent_h, geo.latent_w);
    diag.row_slice(stream, h_seq_dev_, 0, px, d, "imgemb");
  }

  for (int i = 0; i < nr; ++i) {
    auto layer_scope = c.scope();
    auto mod_raw = c.alloc<__nv_bfloat16>(1, 4 * d);
    make_linear(weights_.block(i).adaln_w, weights_.block(i).adaln_b, 4 * d, k_adaln_embed_dim)
        .forward(c, nn::Tensor<const __nv_bfloat16>{adaln.data, 1, k_adaln_embed_dim}, mod_raw);
    auto scale_msa = c.alloc_ws(sizeof(float) * d);
    auto gate_msa = c.alloc_ws(sizeof(float) * d);
    auto scale_mlp = c.alloc_ws(sizeof(float) * d);
    auto gate_mlp = c.alloc_ws(sizeof(float) * d);
    if (ex)
      ops::mod_split_scale_gate(mod_raw.data, reinterpret_cast<float*>(scale_msa.data),
                                reinterpret_cast<float*>(gate_msa.data), reinterpret_cast<float*>(scale_mlp.data),
                                reinterpret_cast<float*>(gate_mlp.data), d, stream);
    run_block(c, weights_.block(i), geo, 0, px, reinterpret_cast<float*>(scale_msa.data),
              reinterpret_cast<float*>(gate_msa.data), reinterpret_cast<float*>(scale_mlp.data),
              reinterpret_cast<float*>(gate_mlp.data), stream);
    trace_hidden("noise_refiner", i, px, d, h_seq_dev_, stream);
    if (ex) {
      char tag[32];
      std::snprintf(tag, sizeof(tag), "nref%d", i);
      diag.row_slice(stream, h_seq_dev_, 0, px, d, tag);
    }
  }

  // Restore pristine refined-caption rows before joint processing: TE inputs are fixed
  // across steps, so the reference rebuilds an identical caption segment every forward;
  // our persistent h_seq tail otherwise carries last step's transformed values.
  if (ex && cap_cache_dev_ && cap_cache_bytes_ > 0)
    CUDA_CHECK(cudaMemcpyAsync(h_seq_dev_ + std::size_t(px) * d, cap_cache_dev_, cap_cache_bytes_,
                               cudaMemcpyDeviceToDevice, stream));

  for (int j = 0; j < depth; ++j) {
    auto layer_scope = c.scope();
    const BlockW& bw = weights_.block(nr + j);
    auto mod_raw = c.alloc<__nv_bfloat16>(1, 4 * d);
    make_linear(bw.adaln_w, bw.adaln_b, 4 * d, k_adaln_embed_dim)
        .forward(c, nn::Tensor<const __nv_bfloat16>{adaln.data, 1, k_adaln_embed_dim}, mod_raw);
    auto scale_msa = c.alloc_ws(sizeof(float) * d);
    auto gate_msa = c.alloc_ws(sizeof(float) * d);
    auto scale_mlp = c.alloc_ws(sizeof(float) * d);
    auto gate_mlp = c.alloc_ws(sizeof(float) * d);
    if (ex)
      ops::mod_split_scale_gate(mod_raw.data, reinterpret_cast<float*>(scale_msa.data),
                                reinterpret_cast<float*>(gate_msa.data), reinterpret_cast<float*>(scale_mlp.data),
                                reinterpret_cast<float*>(gate_mlp.data), d, stream);
    run_block(c, bw, geo, 0, s_rows, reinterpret_cast<float*>(scale_msa.data),
              reinterpret_cast<float*>(gate_msa.data), reinterpret_cast<float*>(scale_mlp.data),
              reinterpret_cast<float*>(gate_mlp.data), stream, /*deep_dump=*/j == 0);
    trace_hidden("block", j, s_rows, d, h_seq_dev_, stream, geo.cap_padded());
    if (ex) {
      char tag[32];
      std::snprintf(tag, sizeof(tag), "blk%02d", j);
      diag.row_slice(stream, h_seq_dev_, 0, s_rows, d, tag);
    }
  }

  auto fin_silu = c.alloc<__nv_bfloat16>(1, k_adaln_embed_dim);
  if (ex) ops::silu_bf16(fin_silu.data, adaln.data, k_adaln_embed_dim, stream);
  auto fin_mod = c.alloc<__nv_bfloat16>(1, d);
  make_linear(weights_.fixed.final_adaln_w, weights_.fixed.final_adaln_b, d, k_adaln_embed_dim)
      .forward(c, nn::Tensor<const __nv_bfloat16>{fin_silu.data, 1, k_adaln_embed_dim}, fin_mod);
  auto fin_scale = c.alloc_ws(sizeof(float) * d);
  if (ex) ops::final_scale_prep(fin_mod.data, reinterpret_cast<float*>(fin_scale.data), d, stream);

  auto ln_out = c.alloc<__nv_bfloat16>(ori, d);
  if (ex) ops::layer_norm_mod_scale_bf16(ln_out.data, h_seq_dev_, reinterpret_cast<float*>(fin_scale.data), ori, d,
                                         k_final_ln_eps, stream);
  auto v_tok = c.alloc<__nv_bfloat16>(ori, k_patch_cols);
  make_linear(weights_.fixed.final_lin_w, weights_.fixed.final_lin_b, k_patch_cols, d)
      .forward(c, nn::Tensor<const __nv_bfloat16>{ln_out.data, ori, d}, v_tok);
  if (ex) ops::unpatchify_2x2_f32(v_tok.data, args.v_chw_out_dev, geo.token_h(), geo.token_w(), stream);
  if (ex) {
    diag.blob(stream, args.v_chw_out_dev, std::size_t(k_latent_channels) * geo.latent_h * geo.latent_w * sizeof(float),
              "vout", geo.latent_h, geo.latent_w);
    diag.row_slice(stream, ln_out.data, 0, ori, d, "finln");
  }
}

std::size_t ZImageDit::measure_render(const Geometry& geo) {
  TELA_CHECK(loaded() && h_seq_dev_ && coords_dev_ && freqs_dev_, "zimage::dit measure: not prepared");
  nn::Ctx m = nn::Ctx::measure();
  run_embed_core(m, geo, nullptr, nullptr);
  run_core(m, geo, {}, nullptr, false);
  return m.total_bytes();
}

void ZImageDit::run_step(nn::Ctx& c, const Geometry& geo, const StepArgs& args, cudaStream_t stream) {
  TELA_CHECK(loaded() && h_seq_dev_ && coords_dev_ && freqs_dev_ && stream, "zimage::dit run_step: invalid state");
  gpu::DeviceGuard dg(device_);
  // Per-step scratch isolation: nothing persists through the bump allocator
  // between steps (state lives in h_seq_dev_/coords/freqs device buffers), so
  // rewind on return keeps repeated steps from stacking residuals and
  // overflowing the measured capacity.
  [[maybe_unused]] auto step_scope = c.scope();
  run_core(c, geo, args, stream, true);
}

void ZImageDit::embed_caption(nn::Ctx& c, const __nv_bfloat16* cap_feats_dev, const Geometry& geo,
                              cudaStream_t stream) {
  TELA_CHECK(loaded() && h_seq_dev_ && coords_dev_ && freqs_dev_ && cap_feats_dev && stream,
             "zimage::dit embed_caption: invalid state");
  gpu::DeviceGuard dg(device_);
  [[maybe_unused]] auto embed_scope = c.scope();
  run_embed_core(c, geo, cap_feats_dev, stream);
}

void ZImageDit::run_embed_core(nn::Ctx& c, const Geometry& geo, const __nv_bfloat16* cap_feats_dev,
                               cudaStream_t stream) {
  const bool ex = !c.is_measuring();
  const int d = arch_.dim;
  const int cd = arch_.cap_feat_dim;
  const int lc = geo.cap_len_raw;
  const int pc = geo.cap_padded();
  const int px = geo.x_padded();
  const int nr = arch_.refiner_layers;
  const int depth = arch_.depth;
  DiagDump diag;
  diag.init();
  if (ex) diag.row_slice(stream, cap_feats_dev, 0, lc, cd, "capraw");

  {
    // Official equivalence (patchify_and_embed + _prepare_sequence): embed real caption
    // rows through cap_embedder, OVERWRITE pad slots with the learned pad token in hidden
    // space (torch.where(mask, pad_token, ...)), then refine the WHOLE padded span.
    if (ex && pc > lc)
      ops::fill_rows_from_vector(h_seq_dev_ + std::size_t(px + lc) * d, weights_.fixed.cap_pad_token, 0, pc - lc, d,
                                 stream);
    auto cn = c.alloc<__nv_bfloat16>(lc, cd);
    nn::RmsNorm<__nv_bfloat16> capn{weights_.fixed.cap_norm, k_norm_eps};
    capn.forward(c, nn::Tensor<const __nv_bfloat16>{cap_feats_dev, lc, cd}, cn);
    make_linear(weights_.fixed.cap_lin_w, weights_.fixed.cap_lin_b, d, cd)
        .forward(c, nn::Tensor<const __nv_bfloat16>{cn.data, lc, cd},
                 nn::Tensor<__nv_bfloat16>{h_seq_dev_ + std::size_t(px) * d, lc, d});
  }
  if (ex) diag.row_slice(stream, h_seq_dev_, px, pc, d, "caplin");

  for (int i = 0; i < nr; ++i) {
    auto layer_scope = c.scope();
    run_block(c, weights_.block(nr + depth + i), geo, px, pc, nullptr, nullptr, nullptr, nullptr, stream);
    if (ex) {
      char tag[32];
      std::snprintf(tag, sizeof(tag), "cref%d", i);
      diag.row_slice(stream, h_seq_dev_, px, pc, d, tag);
    }
  }

  // Snapshot the refined span for per-step restoration (see dit.h cap_cache_dev_ note).
  if (ex) {
    const std::size_t bytes = std::size_t(pc) * d * sizeof(__nv_bfloat16);
    if (!cap_cache_dev_ || cap_cache_bytes_ != bytes) {
      if (cap_cache_dev_) (void)cudaFree(cap_cache_dev_);
      CUDA_CHECK(cudaMalloc(&cap_cache_dev_, bytes));
      cap_cache_bytes_ = bytes;
    }
    CUDA_CHECK(cudaMemcpyAsync(cap_cache_dev_, h_seq_dev_ + std::size_t(px) * d, bytes, cudaMemcpyDeviceToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

}
// MOSSImageTransformer DiT load-face gate: load + single-block numeric fidelity.
//
// Legs:
//   A (hermetic, always runs when a CUDA device exists): synthetic mini-checkpoint written via
//     write_safetensors; strict inventory coverage incl. negative cases (missing / unexpected
//     key must throw); host-builder identities (fp64 sinusoid / rope bands / table layout);
//     GPU-vs-CPU-transcription differential for BOTH main blocks (idx 0 and 1), plus the
//     time-modulation chain and the head leg.
//   B (real tree, skips cleanly when absent or no CUDA): .scratch/T2A/moss/transformer full
//     463-key zero-throw inventory; derived rope bands cross-checked against checkpoint
//     rope.bands values; single-layer rel_l2 probes at block 0 AND block 21 (skip-neighbourhood
//     -- the layer the CFG negative branch omits) driven through the production streaming path.
//
// J4 methodology disclosure: torch is unavailable on this box. The CPU oracle below is a LINE-
// LEVEL TRANSCRIPTION of the reference MOSS pipeline source (:56-148/:151-187/:219-261)
// mirroring its bf16/fp32 materialization points op-by-op -- NOT a torch cross-validation.
// Gemm/softmax accumulation-order differences (naive fp32 vs cublas/flash internals) form the
// expected noise floor; gate threshold uses rel_l2 < 5e-2, measured
// values printed for the record.
#include "check.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/dit_weights.h"
#include "nn/ctx.h"
#include "nn/flash.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

// ---- tiny float helpers ---------------------------------------------------------------

float to_f32(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }
__nv_bfloat16 to_bf(float v) noexcept { return __float2bfloat16(v); }
float round_bf(float v) noexcept { return to_f32(to_bf(v)); }

struct Rng {
  std::mt19937_64 eng{0x705EEDABCFull};
  float uniform(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(eng);
  }
  float unit_bf() { return round_bf(uniform(-1.0f, 1.0f)); }
};

std::vector<float> read_host_as_f32(const Safetensors& st, const std::string& key) {
  const TensorView& v = st.at(key);
  std::size_t n = 1;
  for (auto s : v.shape) n *= std::size_t(s);
  std::vector<float> out(n);
  if (v.dtype == Dtype::bf16) {
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < n; ++i) out[i] = to_f32(src[i]);
  } else {
    check::require(v.dtype == Dtype::f32, key + ": unsupported dtype");
    std::memcpy(out.data(), v.data, v.bytes);
  }
  return out;
}

// ---- synthetic checkpoint writer -------------------------------------------------------

struct MiniArch {
  int dim = 256, ffn = 512, heads = 2, layers = 3, text_dim = 128, freq_dim = 16, latent = 64;
  constexpr int head_dim() const { return dim / heads; }  // 128, %8==0
};

struct Spec {
  std::string key;
  std::vector<std::int64_t> shape;
  Dtype dtype = Dtype::bf16;
};

std::vector<Spec> gen_mini_specs(const MiniArch& a) {
  const int d = a.dim, f = a.ffn, hd = a.head_dim();
  std::vector<Spec> specs;
  specs.push_back({"video_embedder.weight", {d, a.latent}});
  specs.push_back({"video_embedder.bias", {d}});
  specs.push_back({"text_embedder.proj.weight", {d, a.text_dim}});
  specs.push_back({"text_embedder.proj.bias", {d}});
  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    for (const auto& [suffix, shape] : std::vector<std::pair<std::string, std::vector<std::int64_t>>>{
             {p + "norm1.weight", {d}},       {p + "norm2.weight", {d}},
             {p + "q_norm.weight", {hd}},     {p + "k_norm.weight", {hd}},
             {p + "qkv.weight", {3 * d, d}},  {p + "qkv.bias", {3 * d}},
             {p + "proj.weight", {d, d}},     {p + "proj.bias", {d}},
             {p + "ffn_gate.weight", {f, d}}, {p + "ffn_gate.bias", {f}},
             {p + "ffn_up.weight", {f, d}},   {p + "ffn_up.bias", {f}},
             {p + "ffn_down.weight", {d, f}}, {p + "ffn_down.bias", {d}}}) {
      specs.push_back({suffix, shape});
    }
  }
  specs.push_back({"time_embedding.0.weight", {d, a.freq_dim}});
  specs.push_back({"time_embedding.0.bias", {d}});
  specs.push_back({"time_embedding.2.weight", {d, d}});
  specs.push_back({"time_embedding.2.bias", {d}});
  specs.push_back({"shared_block_modulation.weight", {6 * d, d}});
  specs.push_back({"shared_block_modulation.bias", {6 * d}});
  for (int i = 0; i < a.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    for (const auto& [suffix, shape] : std::vector<std::pair<std::string, std::vector<std::int64_t>>>{
             {p + "norm1.weight", {d}},               {p + "norm2.weight", {d}},
             {p + "q_norm.weight", {hd}},             {p + "k_norm.weight", {hd}},
             {p + "proj.q.weight", {d, d}},           {p + "proj.k.weight", {d, d}},
             {p + "proj.v.weight", {d, d}},           {p + "proj.o.weight", {d, d}},
             {p + "proj.ffn_up_gate.weight", {2 * f, d}}, {p + "proj.ffn_down.weight", {d, f}}}) {
      specs.push_back({suffix, shape});
    }
  }
  specs.push_back({"final_norm_video.weight", {d}});
  specs.push_back({"final_linear_video.weight", {a.latent, d}});
  specs.push_back({"video_head_modulation.weight", {2 * d, d}});
  specs.push_back({"video_head_modulation.bias", {2 * d}});
  specs.push_back({"rope.bands", {hd / 8}, Dtype::f32});
  return specs;
}

void emit_checkpoint(const fs::path& file, const std::vector<Spec>& specs, const char* drop_key,
                     const char* extra_key) {
  Rng rng;
  std::vector<std::pair<std::string, TensorView>> views;
  std::vector<std::vector<unsigned short>> storage_bf;
  std::vector<std::vector<float>> storage_f32;
  for (const Spec& s : specs) {
    if (drop_key && s.key == drop_key) continue;
    std::size_t n = 1;
    for (auto dim : s.shape) n *= std::size_t(dim);
    if (s.dtype == Dtype::bf16) {
      storage_bf.emplace_back(n);
      auto& buf = storage_bf.back();
      const bool vec_weight = s.shape.size() == 1 && s.key.find("weight") != std::string::npos;
      for (std::size_t i = 0; i < n; ++i) {
        __nv_bfloat16 v = vec_weight ? to_bf(1.0f + 0.1f * rng.uniform(-1, 1)) : to_bf(rng.unit_bf());
        buf[i] = static_cast<__nv_bfloat16_raw>(v).x;
      }
      views.push_back({s.key, TensorView{Dtype::bf16, s.shape, reinterpret_cast<const std::byte*>(buf.data()),
                                         n * sizeof(__nv_bfloat16), 0}});
    } else {
      storage_f32.emplace_back(n);
      auto& buf = storage_f32.back();
      const std::vector<float> derived = moss::rope_bands_f32(int(s.shape[0]), 10000.0);
      for (std::size_t i = 0; i < n; ++i) buf[i] = derived[i];
      views.push_back({s.key, TensorView{Dtype::f32, s.shape, reinterpret_cast<const std::byte*>(buf.data()),
                                         n * sizeof(float), 0}});
    }
  }
  if (extra_key) {
    // Unexpected-tensor negative case: a junk BF16 row the strict contract must reject.
    storage_bf.emplace_back(8);
    auto& buf = storage_bf.back();
    for (std::size_t i = 0; i < 8; ++i) buf[i] = static_cast<__nv_bfloat16_raw>(to_bf(0.5f)).x;
    views.push_back({extra_key, TensorView{Dtype::bf16, {8}, reinterpret_cast<const std::byte*>(buf.data()),
                                           8 * sizeof(__nv_bfloat16), 0}});
  }
  write_safetensors(file, views);
}

// ---- CPU transcription oracle ----------------------------------------------------------

struct OracleBlockW {
  std::vector<float> norm1, norm2, q_norm, k_norm, q, k, v, o, up_gate, down;
};
OracleBlockW load_block_oracle(const Safetensors& st, int idx, int d, int f, int hd) {
  const std::string p = "layers." + std::to_string(idx) + ".";
  return {read_host_as_f32(st, p + "norm1.weight"), read_host_as_f32(st, p + "norm2.weight"),
          read_host_as_f32(st, p + "q_norm.weight"), read_host_as_f32(st, p + "k_norm.weight"),
          read_host_as_f32(st, p + "proj.q.weight"), read_host_as_f32(st, p + "proj.k.weight"),
          read_host_as_f32(st, p + "proj.v.weight"), read_host_as_f32(st, p + "proj.o.weight"),
          read_host_as_f32(st, p + "proj.ffn_up_gate.weight"), read_host_as_f32(st, p + "proj.ffn_down.weight")};
}

void gemm_ref(std::vector<float>& y, int rows, int out_f, int in_f, const float* x, const std::vector<float>& w,
              const float* bias) {
  y.assign(std::size_t(rows) * out_f, 0.0f);
  for (int r = 0; r < rows; ++r) {
    const float* xr = &x[std::size_t(r) * in_f];
    for (int o = 0; o < out_f; ++o) {
      const float* wr = &w[std::size_t(o) * in_f];
      float acc = 0.0f;
      for (int i = 0; i < in_f; ++i) acc += xr[i] * wr[i];
      if (bias) acc += bias[o];
      y[std::size_t(r) * out_f + o] = round_bf(acc);
    }
  }
}

// Mirror of ops::rms_modulate (:140/:146 dtype chain incl. block-0 double rounding).
void oracle_rms_modulate(std::vector<float>& out, const std::vector<float>& x, const std::vector<float>& w,
                         const std::vector<float>& scale, const std::vector<float>& shift, int rows, int cols,
                         bool round_pre) {
  out.assign(std::size_t(rows) * cols, 0.0f);
  for (int r = 0; r < rows; ++r) {
    const float* xr = &x[std::size_t(r) * cols];
    float ss = 0.0f;
    for (int j = 0; j < cols; ++j) ss += xr[j] * xr[j];
    const float inv = 1.0f / std::sqrt(ss / float(cols) + 1e-6f);
    for (int j = 0; j < cols; ++j) {
      float base;
      if (round_pre) {
        const float yy = round_bf(xr[j] * inv);
        base = round_bf(yy * w[j]);
      } else {
        base = xr[j] * inv * w[j];
      }
      const float s1 = round_bf(1.0f + scale[j]);
      out[std::size_t(r) * cols + j] = round_bf(base * s1 + shift[j]);
    }
  }
}

void oracle_qk_norm(std::vector<float>& t, const std::vector<float>& w, int groups, int hd) {
  for (int g = 0; g < groups; ++g) {
    float* gr = &t[std::size_t(g) * hd];
    float ss = 0.0f;
    for (int j = 0; j < hd; ++j) ss += gr[j] * gr[j];
    const float inv = 1.0f / std::sqrt(ss / hd + 1e-6f);
    for (int j = 0; j < hd; ++j) gr[j] = round_bf(round_bf(gr[j] * inv) * w[j]);
  }
}

// _rotate (:77-82): table row = [sin(4nb) | cos(4nb)], pair (j, j+half), half=hd/2.
void oracle_rope(std::vector<float>& q, const std::vector<__nv_bfloat16>& table, int rows, int heads, int hd) {
  const int half = hd / 2;
  const int nb = half / 4;
  for (int r = 0; r < rows; ++r) {
    const __nv_bfloat16* tr = &table[std::size_t(r) * hd];
    for (int h = 0; h < heads; ++h) {
      float* qr = &q[(std::size_t(r) * heads + h) * hd];
      for (int j = 0; j < half; ++j) {
        const float s = to_f32(tr[j]);
        const float c = to_f32(tr[nb * 4 + j]);
        const float a = qr[j], b = qr[j + half];
        qr[j] = round_bf(a * c - b * s);
        qr[j + half] = round_bf(b * c + a * s);
      }
    }
  }
}

void oracle_attention(std::vector<float>& out, const std::vector<float>& q, const std::vector<float>& k,
                      const std::vector<float>& v, int rows, int heads, int hd) {
  const float scale = 1.0f / std::sqrt(float(hd));
  out.assign(std::size_t(rows) * heads * hd, 0.0f);
  std::vector<float> scores(rows);
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < rows; ++i) {
      const float* qi = &q[(std::size_t(i) * heads + h) * hd];
      float mx = -1e30f;
      for (int j = 0; j < rows; ++j) {
        const float* kj = &k[(std::size_t(j) * heads + h) * hd];
        float acc = 0.0f;
        for (int t = 0; t < hd; ++t) acc += qi[t] * kj[t];
        scores[j] = acc * scale;
        if (scores[j] > mx) mx = scores[j];
      }
      float denom = 0.0f;
      for (int j = 0; j < rows; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        denom += scores[j];
      }
      for (int j = 0; j < rows; ++j) scores[j] /= denom;
      for (int t = 0; t < hd; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < rows; ++j) acc += scores[j] * v[(std::size_t(j) * heads + h) * hd + t];
        out[(std::size_t(i) * heads + h) * hd + t] = round_bf(acc);
      }
    }
  }
}

float situ_ref(float h_raw, float g_raw) {
  const float t1 = round_bf(std::tanh(g_raw / 4.0f));
  const float t2 = round_bf(1.0f / (1.0f + std::exp(-g_raw)));
  const float lhs = round_bf(4.0f * t1);
  const float lhs2 = round_bf(lhs * t2);
  const float t3 = round_bf(std::tanh(h_raw / 25.0f));
  const float rhs = round_bf(25.0f * t3);
  return round_bf(lhs2 * rhs);
}

// Full _Block transcription (:126-148) over the fp32-carried residual state. Mutates h in place.
void oracle_block(std::vector<float>& h, const OracleBlockW& bw, const std::vector<__nv_bfloat16>& table,
                  const std::vector<float>& mod, int rows, int d, int f, int heads, int hd, bool round_pre) {
  const float* shift_a = mod.data();
  const float* scale_a = mod.data() + d;
  const float* gate_a = mod.data() + 2 * d;
  const float* shift_f = mod.data() + 3 * d;
  const float* scale_f = mod.data() + 4 * d;
  const float* gate_f = mod.data() + 5 * d;
  const auto vec = [&](const float* p) { return std::vector<float>(p, p + d); };

  std::vector<float> normed, q, k, v, attn, obuf, raw, situ_out, downv;
  oracle_rms_modulate(normed, h, bw.norm1, vec(scale_a), vec(shift_a), rows, d, round_pre);
  gemm_ref(q, rows, d, d, normed.data(), bw.q, nullptr);
  gemm_ref(k, rows, d, d, normed.data(), bw.k, nullptr);
  gemm_ref(v, rows, d, d, normed.data(), bw.v, nullptr);
  oracle_qk_norm(q, bw.q_norm, rows * heads, hd);
  oracle_qk_norm(k, bw.k_norm, rows * heads, hd);
  oracle_rope(q, table, rows, heads, hd);
  oracle_rope(k, table, rows, heads, hd);
  oracle_attention(attn, q, k, v, rows, heads, hd);
  gemm_ref(obuf, rows, d, d, attn.data(), bw.o, nullptr);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < d; ++j)
      h[std::size_t(r) * d + j] += round_bf(obuf[std::size_t(r) * d + j] * gate_a[j]);

  oracle_rms_modulate(normed, h, bw.norm2, vec(scale_f), vec(shift_f), rows, d, false);
  gemm_ref(raw, rows, 2 * f, d, normed.data(), bw.up_gate, nullptr);
  situ_out.assign(std::size_t(rows) * f, 0.0f);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < f; ++j)
      situ_out[std::size_t(r) * f + j] =
          situ_ref(raw[std::size_t(r) * 2 * f + j], raw[std::size_t(r) * 2 * f + f + j]);
  gemm_ref(downv, rows, d, f, situ_out.data(), bw.down, nullptr);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < d; ++j)
      h[std::size_t(r) * d + j] += round_bf(downv[std::size_t(r) * d + j] * gate_f[j]);
}

double host_rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  check::require(got.size() == want.size(), "rel_l2 size mismatch");
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double dd = double(got[i]) - double(want[i]);
    diff += dd * dd;
    norm += double(want[i]) * double(want[i]);
  }
  return norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

// ---- device helpers ---------------------------------------------------------------------

struct DevBuf {
  void* ptr = nullptr;
  void alloc(std::size_t bytes) { CUDA_OK(cudaMalloc(&ptr, bytes)); }
  template <class T>
  T* as() const { return static_cast<T*>(ptr); }
  ~DevBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
};

template <class T>
void upload(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  CUDA_OK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}
template <class T>
std::vector<T> download(const T* src, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_OK(cudaMemcpyAsync(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_OK(cudaStreamSynchronize(stream));
  return out;
}

// Time-chain oracle (:232-241): independent double-domain sinusoid recompute + bf16 MLP chain.
std::vector<float> time_chain_oracle(const Safetensors& st, double t, int freq_dim, int d) {
  const int half = freq_dim / 2;
  std::vector<__nv_bfloat16> emb(freq_dim);
  for (int j = 0; j < half; ++j) {
    const double freq = std::pow(10000.0, -static_cast<double>(j) / static_cast<double>(half));
    const double phase = t * freq;
    emb[std::size_t(j)] = to_bf(static_cast<float>(std::cos(phase)));
    emb[std::size_t(half + j)] = to_bf(static_cast<float>(std::sin(phase)));
  }
  std::vector<float> x(emb.begin(), emb.end());
  for (auto& v : x) v = to_f32(v);
  std::vector<float> mid;
  gemm_ref(mid, 1, d, freq_dim, x.data(), read_host_as_f32(st, "time_embedding.0.weight"),
           read_host_as_f32(st, "time_embedding.0.bias").data());
  for (auto& v : mid) v = round_bf(v / (1.0f + std::exp(-v)));  // SiLU fp32 internal -> bf16 (:204)
  std::vector<float> t_out;
  gemm_ref(t_out, 1, d, d, mid.data(), read_host_as_f32(st, "time_embedding.2.weight"),
           read_host_as_f32(st, "time_embedding.2.bias").data());
  std::vector<float> mod_out;
  gemm_ref(mod_out, 1, 6 * d, d, t_out.data(), read_host_as_f32(st, "shared_block_modulation.weight"),
           read_host_as_f32(st, "shared_block_modulation.bias").data());
  return mod_out;
}

// ---- shared probe driver (mini arch or real arch via callback-loaded dit) ---------------

struct ProbeConfig {
  const char* label;
  int dim, ffn, heads, text_dim, freq_dim, latent;
  int layers;  // total blocks available
  const int* probe_layers;
  int n_probe_layers;
  int video_h, video_w, text_len;
  double timestep;
};

// Runs the full differential for one configuration against an already-loaded MossDit whose
// weights back the given Safetensors (host oracle reads from the same mmap'd tensors).
void run_differential(cudaStream_t stream, moss::MossDit& dit, const Safetensors& st, const ProbeConfig& pc) {
  const auto& a = dit.arch();
  const int d = a.dim, f = a.ffn_dim, heads = a.heads, hd = a.head_dim;
  Rng rng;
  const int H = pc.video_h, W = pc.video_w, S = pc.text_len;
  const int n_tok = H * W;
  const int seq = n_tok + S;

  // Host inputs.
  std::vector<float> z(std::size_t(a.latent_channels) * n_tok);
  for (auto& v : z) v = rng.uniform(-1.0f, 1.0f);
  std::vector<__nv_bfloat16> ctx(std::size_t(S) * a.text_dim);
  for (auto& v : ctx) v = to_bf(rng.unit_bf());
  const std::vector<float> bands = moss::rope_bands_f32(a.num_bands(), a.rope_base);
  std::vector<__nv_bfloat16> table;
  moss::build_rope_table_bf16(H, W, S, bands, table);

  DevBuf z_dev, ctx_dev, h_dev, txt_dev, rope_dev, mod_dev, head_dev, scratch_dev, v_out;
  z_dev.alloc(z.size() * sizeof(float));
  ctx_dev.alloc(ctx.size() * sizeof(__nv_bfloat16));
  h_dev.alloc(std::size_t(seq) * d * sizeof(float));
  txt_dev.alloc(std::size_t(S) * d * sizeof(__nv_bfloat16));
  rope_dev.alloc(table.size() * sizeof(__nv_bfloat16));
  mod_dev.alloc(std::size_t(6) * d * sizeof(__nv_bfloat16));
  head_dev.alloc(std::size_t(2) * d * sizeof(__nv_bfloat16));
  constexpr std::size_t k_scratch_bytes = 96ull << 20;
  scratch_dev.alloc(k_scratch_bytes);
  v_out.alloc(std::size_t(a.latent_channels) * n_tok * sizeof(float));
  upload(z_dev.as<float>(), z, stream);
  upload(ctx_dev.as<__nv_bfloat16>(), ctx, stream);
  upload(rope_dev.as<__nv_bfloat16>(), table, stream);

  nn::Ctx c = nn::Ctx::over(scratch_dev.ptr, k_scratch_bytes, stream);
  moss::BranchState br{.h_dev = h_dev.as<float>(),
                       .rope_dev = rope_dev.as<__nv_bfloat16>(),
                       .ctx_in_dev = ctx_dev.as<__nv_bfloat16>(),
                       .txt_dev = txt_dev.as<__nv_bfloat16>(),
                       .video_tokens = n_tok,
                       .text_len = S};

  dit.compute_modulations(c, pc.timestep, mod_dev.as<__nv_bfloat16>(), head_dev.as<__nv_bfloat16>(), stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  const std::vector<__nv_bfloat16> mod_bf = download(mod_dev.as<__nv_bfloat16>(), std::size_t(6) * d, stream);
  const std::vector<__nv_bfloat16> head_bf = download(head_dev.as<__nv_bfloat16>(), std::size_t(2) * d, stream);
  std::vector<float> mod(mod_bf.size());
  for (std::size_t i = 0; i < mod_bf.size(); ++i) mod[i] = to_f32(mod_bf[i]);

  // Time-chain oracle differential (fp64 sinusoid domain + MLP + modulation Linear).
  if (st.has("time_embedding.0.weight")) {
    const std::vector<float> oracle_mod = time_chain_oracle(st, pc.timestep, a.freq_dim, d);
    const double rl = host_rel_l2(mod, oracle_mod);
    std::printf("[%s] time-modulation chain rel_l2=%.3e\n", pc.label, rl);
    check::require(rl < 5e-2, std::string(pc.label) + ": time modulation chain diverged");
  }

  dit.embed_video(c, z_dev.as<float>(), H, W, h_dev.as<float>(), stream);
  dit.embed_text_branch(c, br, stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  std::vector<float> oracle_h = download(h_dev.as<float>(), std::size_t(seq) * d, stream);
  std::vector<float> h_prev = oracle_h;

  for (int li = 0; li < pc.n_probe_layers; ++li) {
    const int idx = pc.probe_layers[li];
    dit.run_main_block_one(c, idx, br, mod_dev.as<__nv_bfloat16>(), stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const std::vector<float> h_got = download(h_dev.as<float>(), std::size_t(seq) * d, stream);
    oracle_block(oracle_h, load_block_oracle(st, idx, d, f, hd), table, mod, seq, d, f, heads, hd, idx == 0);
    const double rl = host_rel_l2(h_got, oracle_h);
    std::printf("[%s] block %d single-layer rel_l2=%.3e (vs cumulative oracle)\n", pc.label, idx, rl);
    check::require(rl < 5e-2, std::string(pc.label) + ": block " + std::to_string(idx) + " diverged");
    h_prev = std::move(h_got);
  }
  (void)h_prev;

  // Head-leg differential: run the head on the post-block state and compare token/CHW output.
  dit.run_head(c, br, head_dev.as<__nv_bfloat16>(), H, W, v_out.as<float>(), stream);
  CUDA_OK(cudaStreamSynchronize(stream));
  const std::vector<float> v_got = download(v_out.as<float>(), std::size_t(a.latent_channels) * n_tok, stream);
  // Oracle head (:256-259): round-in final norm over video rows -> head modulation -> linear -> CHW map.
  {
    std::vector<float> xn(std::size_t(n_tok) * d);
    const auto wnorm = read_host_as_f32(st, "final_norm_video.weight");
    for (int r = 0; r < n_tok; ++r) {
      float ss = 0.0f;
      for (int j = 0; j < d; ++j) {
        const float xr = round_bf(oracle_h[std::size_t(r) * d + j]);
        ss += xr * xr;
      }
      const float inv = 1.0f / std::sqrt(ss / d + 1e-6f);
      for (int j = 0; j < d; ++j)
        xn[std::size_t(r) * d + j] = round_bf(round_bf(round_bf(oracle_h[std::size_t(r) * d + j]) * inv) * wnorm[j]);
    }
    std::vector<float> modded(std::size_t(n_tok) * d);
    for (int r = 0; r < n_tok; ++r)
      for (int j = 0; j < d; ++j) {
        const float s1 = round_bf(1.0f + to_f32(head_bf[std::size_t(d + j)]));
        const float m = round_bf(to_f32(xn[std::size_t(r) * d + j]) * s1);
        modded[std::size_t(r) * d + j] = round_bf(m + to_f32(head_bf[j]));
      }
    std::vector<float> v_tok;
    gemm_ref(v_tok, n_tok, a.latent_channels, d, modded.data(), read_host_as_f32(st, "final_linear_video.weight"),
             nullptr);
    std::vector<float> v_oracle(std::size_t(a.latent_channels) * n_tok);
    for (int cc = 0; cc < a.latent_channels; ++cc)
      for (int n = 0; n < n_tok; ++n) v_oracle[std::size_t(cc) * n_tok + n] = v_tok[std::size_t(n) * a.latent_channels + cc];
    const double rl = host_rel_l2(v_got, v_oracle);
    std::printf("[%s] head leg rel_l2=%.3e\n", pc.label, rl);
    check::require(rl < 5e-2, std::string(pc.label) + ": head leg diverged");
  }
}

// ---- Part A ------------------------------------------------------------------------------

void run_hermetic_leg(cudaStream_t stream, const fs::path& dir) {
  const MiniArch a;
  const std::vector<Spec> specs = gen_mini_specs(a);
  emit_checkpoint(dir / "mini.safetensors", specs, nullptr, nullptr);
  // heads / rope_base are not derivable from tensor shapes; mirror the released config layout.
  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{\n  \"_class_name\": \"MOSSImageTransformer\",\n  \"dim\": " << a.dim << ",\n  \"ffn_dim\": "
        << a.ffn << ",\n  \"freq_dim\": " << a.freq_dim << ",\n  \"latent_channels\": " << a.latent
        << ",\n  \"num_heads\": " << a.heads << ",\n  \"num_layers\": " << a.layers
        << ",\n  \"rope_base\": 10000.0,\n  \"text_dim\": " << a.text_dim << "\n}\n";
  }
  const auto st_shared = std::make_shared<Safetensors>(dir / "mini.safetensors");
  const Safetensors& st = *st_shared;

  auto arch = moss::probe_arch(st);
  check::require(arch.has_value(), "probe_arch failed on synthetic checkpoint");
  check::require(arch->dim == a.dim && arch->ffn_dim == a.ffn && arch->layers == a.layers &&
                     arch->heads == a.heads && arch->text_dim == a.text_dim && arch->freq_dim == a.freq_dim &&
                     arch->latent_channels == a.latent && arch->head_dim == a.head_dim(),
                 "probe_arch dims disagree with synthetic truth");

  // Strict inventory negative cases: missing key and unexpected key must both throw.
  {
    emit_checkpoint(dir / "missing.safetensors", specs, "layers.0.proj.q.weight", nullptr);
    const auto bad = std::make_shared<const Safetensors>(dir / "missing.safetensors");
    moss::DitWeights w;
    bool threw = false;
    try {
      w.inventory(bad, *arch);
    } catch (const std::exception&) {
      threw = true;
    }
    check::require(threw, "inventory accepted a checkpoint with a missing key");
  }
  {
    emit_checkpoint(dir / "extra.safetensors", specs, nullptr, "junk.weight");
    const auto extra = std::make_shared<const Safetensors>(dir / "extra.safetensors");
    moss::DitWeights w;
    bool threw = false;
    try {
      w.inventory(extra, *arch);
    } catch (const std::exception&) {
      threw = true;
    }
    check::require(threw, "inventory accepted an unexpected extra tensor");
  }

  // Host builder identities.
  {
    const std::vector<float> e0 = moss::time_sinusoid_f32(0.0, a.freq_dim);
    for (int j = 0; j < a.freq_dim / 2; ++j) {
      check::require(std::fabs(e0[j] - 1.0f) < 1e-6f, "sinusoid(t=0) cos != 1");
      check::require(std::fabs(e0[a.freq_dim / 2 + j]) < 1e-6f, "sinusoid(t=0) sin != 0");
    }
    const double t = 737.25;
    const std::vector<float> e = moss::time_sinusoid_f32(t, a.freq_dim);
    for (int j = 0; j < a.freq_dim / 2; ++j) {
      const double freq = std::pow(10000.0, -double(j) / double(a.freq_dim / 2));
      const double phase = t * freq;
      check::require(std::fabs(e[j] - float(std::cos(phase))) < 1e-5f, "sinusoid cos mismatch");
      check::require(std::fabs(e[a.freq_dim / 2 + j] - float(std::sin(phase))) < 1e-5f, "sinusoid sin mismatch");
      const double c = double(e[j]), s = double(e[a.freq_dim / 2 + j]);
      check::require(std::fabs(c * c + s * s - 1.0) < 1e-4, "sinusoid identity broken");
    }
  }
  {
    const std::vector<float> bands = moss::rope_bands_f32(16, 10000.0);
    check::require(bands.size() == 16 && std::fabs(bands[0] - 1.0f) < 1e-6f, "bands endpoints wrong");
    check::require(std::fabs(bands[8] - 0.01f) < 1e-6f, "band[8] should equal base^(-8/16)=1e-2");
    for (std::size_t i = 1; i < bands.size(); ++i)
      check::require(bands[i] < bands[i - 1], "bands not strictly decreasing");
  }
  {
    // Table layout spot-check: H=W=2, text_len=3, token (r=1,c=0) -> coords (0, 3, 0.5, -0.5).
    const std::vector<float> bands = moss::rope_bands_f32(16, 10000.0);
    std::vector<__nv_bfloat16> table;
    moss::build_rope_table_bf16(2, 2, 3, bands, table);
    check::require(table.size() == std::size_t((2 * 2 + 3)) * 128, "rope table size wrong");
    // Token (r=1, c=0) -> sequence index n = r*W + c = 2.
    // Table rows are stored bf16: 8-bit mantissa -> abs error up to ~4e-3 near 1.0.
    constexpr float k_tbl_tol = 5e-3f;
    const __nv_bfloat16* r2 = &table[std::size_t(2) * 128];
    for (int b = 0; b < 16; ++b) {
      const double ph_h = 0.5 * double(bands[b]);
      const double ph_w = -0.5 * double(bands[b]);
      check::require(std::fabs(to_f32(r2[2 * 16 + b]) - float(std::sin(ph_h))) < k_tbl_tol, "table h-coord sin");
      check::require(std::fabs(to_f32(r2[3 * 16 + b]) - float(std::sin(ph_w))) < k_tbl_tol, "table w-coord sin");
      check::require(std::fabs(to_f32(r2[4 * 16 + 2 * 16 + b]) - float(std::cos(ph_h))) < k_tbl_tol,
                     "table h-coord cos placement");
    }
    // Text row (i=0) coords are (0, 0, 0, 0): all phases zero -> sin block all zeros.
    for (int j = 0; j < 64; ++j)
      check::require(to_f32(table[std::size_t((4 + 0)) * 128 + j]) == 0.0f, "text row sin must be zero");
  }

  {
    // Standalone dense-attend micro differential with EXACTLY the Args layout used by
    // run_text_block_core -- isolates any flash-kernel argument mismatch from the block path.
    constexpr int R = 3, H = 2, HD = 128;
    Rng rng2;
    auto rnd = [&rng2](std::size_t n) {
      std::vector<__nv_bfloat16> b(n);
      for (auto& x : b) x = to_bf(rng2.unit_bf());
      return b;
    };
    const auto qh = rnd(std::size_t(R) * H * HD), kh = rnd(std::size_t(R) * H * HD), vh = rnd(std::size_t(R) * H * HD);
    struct Buf {
      __nv_bfloat16* p = nullptr;
      ~Buf() {
        if (p) (void)cudaFree(p);
      }
    };
    Buf bq, bk, bv, bo;
    CUDA_OK(cudaMalloc(&bq.p, qh.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&bk.p, kh.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&bv.p, vh.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&bo.p, qh.size() * sizeof(__nv_bfloat16)));
    upload(bq.p, qh, stream);
    upload(bk.p, kh, stream);
    upload(bv.p, vh, stream);
    tela::flash::Args fa{};
    fa.q = bq.p;
    fa.k = bk.p;
    fa.v = bv.p;
    fa.row_stride = H * HD;
    fa.head_stride = HD;
    fa.rows = R;
    fa.kv_rows = R;
    fa.kv_row_stride = H * HD;
    fa.kv_head_stride = HD;
    fa.q_heads = H;
    fa.kv_heads = H;
    fa.head_dim = HD;
    fa.mask = tela::flash::Mask::full;
    fa.out = bo.p;
    tela::flash::attend(fa, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto got_bf = download(bo.p, qh.size(), stream);
    std::vector<float> got(got_bf.size());
    for (std::size_t i = 0; i < got_bf.size(); ++i) got[i] = to_f32(got_bf[i]);
    std::vector<float> qf(qh.size()), kf(kh.size()), vf(vh.size());
    for (std::size_t i = 0; i < qh.size(); ++i) {
      qf[i] = to_f32(qh[i]);
      kf[i] = to_f32(kh[i]);
      vf[i] = to_f32(vh[i]);
    }
    std::vector<float> oc;
    oracle_attention(oc, qf, kf, vf, R, H, HD);
    const double rl = host_rel_l2(got, oc);
    std::printf("[mini] dense-attend micro rel_l2=%.3e\n", rl);
    check::require(rl < 5e-2, "dense attend kernel disagrees with CPU oracle");
  }

  // GPU differential on the mini architecture.
  moss::MossDit dit;
  dit.load(st_shared, *arch, 0, stream);
  check::require(dit.loaded(), "mini dit failed to load");
  const int probe_layers[2] = {0, 1};
  run_differential(stream, dit, st,
                   ProbeConfig{.label = "mini", .dim = a.dim, .ffn = a.ffn, .heads = a.heads,
                               .text_dim = a.text_dim, .freq_dim = a.freq_dim, .latent = a.latent,
                               .layers = a.layers, .probe_layers = probe_layers, .n_probe_layers = 2,
                               .video_h = 2, .video_w = 2, .text_len = 3, .timestep = 737.0});
}

// ---- Part B ------------------------------------------------------------------------------

void run_real_leg(cudaStream_t stream) {
  const fs::path tree = check::repo(".scratch/T2A/moss/transformer");
  if (!fs::is_directory(tree)) throw check::Skip{"missing " + tree.string()};
  const fs::path resolved = Safetensors::resolve_checkpoint_path(tree);
  const auto st_shared = std::make_shared<Safetensors>(resolved);
  const Safetensors& st = *st_shared;

  auto arch = moss::probe_arch(st);
  check::require(arch.has_value(), "probe_arch failed on the real transformer checkpoint");
  check::require(arch->dim == 3072 && arch->ffn_dim == 8192 && arch->heads == 24 && arch->layers == 42 &&
                     arch->text_dim == 4096 && arch->freq_dim == 256 && arch->latent_channels == 128 &&
                     std::fabs(arch->rope_base - 10000.0) < 1e-9,
                 "real arch dims disagree with the released defaults");
  std::printf("[real] probe_arch: dim=%d ffn=%d heads=%d layers=%d text=%d freq=%d latent=%d\n", arch->dim,
              arch->ffn_dim, arch->heads, arch->layers, arch->text_dim, arch->freq_dim, arch->latent_channels);

  // Full 463-key strict inventory: zero-throw IS the acceptance criterion here.
  moss::MossDit dit;
  dit.load(st_shared, *arch, 0, stream);
  check::require(dit.loaded(), "real dit load reported not-loaded");
  check::require(st.names().size() == 463, std::to_string(st.names().size()) + ": expected 463 keys");
  std::printf("[real] full inventory loaded zero-throw (%zu keys)\n", st.names().size());

  // Derived bands vs stored rope.bands values (compat key we never consume during load).
  {
    const TensorView& v = st.at("rope.bands");
    check::require(v.dtype == Dtype::f32 && v.shape.size() == 1 && v.shape[0] == 16, "rope.bands shape/dtype");
    const float* ck = reinterpret_cast<const float*>(v.data);
    const std::vector<float> mine = moss::rope_bands_f32(16, 10000.0);
    double worst = 0;
    for (int i = 0; i < 16; ++i) worst = std::max(worst, double(std::fabs(mine[i] - ck[i])) / double(ck[i]));
    std::printf("[real] rope bands cross-check worst relative diff=%.3e\n", worst);
    check::require(worst < 1e-4, "derived rope bands diverge from checkpoint values");
  }

  // Single-layer differentials at block 0 and block 21 through the production streaming path.
  const int probe_layers[2] = {0, 21};
  run_differential(stream, dit, st,
                   ProbeConfig{.label = "real", .dim = 0, .ffn = 0, .heads = 0, .text_dim = 0, .freq_dim = 0,
                               .latent = 0, .layers = 42, .probe_layers = probe_layers, .n_probe_layers = 2,
                               .video_h = 2, .video_w = 2, .text_len = 4, .timestep = 911.0});
}

}  // namespace

int main() {
  return check::run("moss_dit_probe", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    const char* root = std::getenv("TELA_MOSS_PROBE_DIR");
    const fs::path dir = root ? fs::path(root) : check::scratch("moss_dit_synth");
    std::filesystem::remove_all(dir);
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      run_hermetic_leg(stream, dir);
      try {
        run_real_leg(stream);
      } catch (const check::Skip& skip) {
        std::printf("real-tree leg skipped: %s\n", skip.reason.c_str());
      }
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
    cudaStreamDestroy(stream);
    return 0;
  });
}
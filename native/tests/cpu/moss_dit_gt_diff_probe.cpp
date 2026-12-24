// DiT differential against EXTERNAL ground truth (the real HF MOSSImageTransformer).
//
// Why this probe exists: after the TE D1/D2 fixes the feed-side context matches the HF reference
// (rowcos_min 0.99769), yet moss_e2e_image_probe still emits noise -- so the residual divergence
// sits in the DiT/scheduler/VAE segment. The pre-existing moss_dit_probe oracle was a SELF-
// transcription ("NOT a torch cross-validation", moss_dit_probe.cpp:14-16) -- the same-source
// blind-spot pattern that hid the T2-C RMSNormGated defect. This probe replaces it with an
// external source of truth: dit_gt/*.npy fixtures dumped by a helper script running the
// REAL diffusers module on production-domain inputs.
//
// Ground-truth input domain (dit_gt_block.py v2, mirroring pipeline __call__ :399-402):
//   hidden [1,128,8,8] fp32 unit-variance randn (no scaling), ctx [16,4096] = HF TE final hidden
//   for the en prompt, timestep = scheduler timesteps[0] (=1000), mask all-true (unpadded).
//
// Legs:
//   A  time-modulation chain  vs mod_hf.npy / head_hf.npy            (compute_modulations)
//   B  text projection        vs x_in_block0 rows [64,80)           (embed_text_branch)
//   C  main blocks 0..41      vs block_inNN.npy                     (sequential run_main_block_one)
//   D  head leg               vs x0_velocity_chw.npy                (run_head)
// Each leg prints rel_l2 and row-cosine diagnostics but NEVER throws on a numeric gap -- the
// goal is localization, not gating. Only infrastructure failures (missing files/CUDA/load errors)
// throw. Verdict thresholds follow the J2 precedent (per-row cos >= 0.99).
#include "check.h"
#include "models/moss/config.h"
#include "models/moss/dit.h"
#include "models/moss/dit_weights.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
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

float to_f32(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }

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
void upload(T* dst, const T* src, std::size_t count, cudaStream_t stream) {
  CUDA_OK(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
}
template <class T>
std::vector<T> download(const T* src, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_OK(cudaMemcpyAsync(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_OK(cudaStreamSynchronize(stream));
  return out;
}

static std::size_t data_size(const std::vector<std::int64_t>& shape) {
  std::size_t n = 1;
  for (const auto s : shape) n *= std::size_t(s);
  return n;
}

// ---- npy reader (fixture files written by numpy.save; float32 C-order only) ------------------------
// Spec layout: magic "\x93NUMPY" | uint8 major | uint8 minor | header_len (uint16 LE for v1.x,
// uint32 LE for v>=2) | header dict | payload. Header parsing here only needs the shape tuple:
// find "(", take digits until ")". Dtype/order are enforced upstream by the exporter contract.
bool read_npy_f32(const fs::path& p, std::vector<std::int64_t>& shape_out, std::vector<float>& data_out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  char magic[6];
  f.read(magic, 6);
  if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  char version[2];
  f.read(version, 2);
  if (!f) return false;
  std::uint32_t header_len = 0;
  if (version[0] == 1 && version[1] <= 0) {  // v1.x: uint16 header length
    char len_bytes[2];
    f.read(len_bytes, 2);
    if (!f) return false;
    header_len = static_cast<unsigned char>(len_bytes[0]) | (static_cast<unsigned char>(len_bytes[1]) << 8);
  } else {  // v>=2: uint32 header length
    char len_bytes[4];
    f.read(len_bytes, 4);
    if (!f) return false;
    header_len = static_cast<unsigned char>(len_bytes[0]) | (static_cast<unsigned char>(len_bytes[1]) << 8) |
                 (static_cast<unsigned char>(len_bytes[2]) << 16) |
                 (static_cast<unsigned char>(len_bytes[3]) << 24);
  }
  std::string header(header_len, '\0');
  f.read(header.data(), std::streamsize(header_len));
  if (!f) return false;

  const std::size_t open = header.find('(');
  check::require(open != std::string::npos, p.string() + ": npy header missing '(' character");
  const std::size_t close = header.find(')', open + 1);
  check::require(close != std::string::npos, p.string() + ": unclosed ')' after '('");
  const std::string inner = header.substr(open + 1, close - open - 1);

  std::stringstream ss(inner);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    std::size_t i = 0, j = tok.size();
    while (i < j && isspace(static_cast<unsigned char>(tok[i]))) ++i;
    while (j > i && isspace(static_cast<unsigned char>(tok[j - 1]))) --j;
    if (j > i) shape_out.push_back(std::stoll(tok.substr(i, j - i)));
  }
  check::require(!shape_out.empty(), p.string() + ": parsed zero dimensions from shape tuple");
  const std::size_t n = data_size(shape_out);
  data_out.resize(n);
  f.read(reinterpret_cast<char*>(data_out.data()), std::streamsize(n * sizeof(float)));
  if (!f) throw std::runtime_error(p.string() + ": truncated npy payload");
  return true;
}

std::vector<float> load_npy_or_throw(const fs::path& dir, const std::string& name) {
  const fs::path p = dir / name;
  std::vector<std::int64_t> shape;
  std::vector<float> data;
  check::require(fs::exists(p), "missing GT fixture " + p.string());
  if (!read_npy_f32(p, shape, data)) throw std::runtime_error("npy parse failed: " + p.string());
  return data;
}

struct Metrics {
  double rel_l2 = 0.0;   // sqrt(sum d^2 / sum gt^2)
  double cos_min = 1.0;  // per-row cosine minimum
  double cos_mean = 0.0;
  double nat_rms = 0.0, gt_rms = 0.0;
  int rows_with_cos_lt_99 = 0;
};

Metrics diff_rows(const std::vector<float>& got, const std::vector<float>& want, int rows, int cols) {
  check::require(got.size() == want.size() && rows * cols == static_cast<int>(got.size()),
                 "diff size mismatch");
  Metrics m;
  double sq = 0, norm = 0, cos_sum = 0;
  for (int r = 0; r < rows; ++r) {
    double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0;
    for (int j = 0; j < cols; ++j) {
      const double a = got[std::size_t(r) * cols + j], b = want[std::size_t(r) * cols + j];
      dot += a * b;
      na += a * a;
      nb += b * b;
      d2 += (a - b) * (a - b);
    }
    sq += d2;
    norm += nb;
    m.nat_rms += na;
    m.gt_rms += nb;
    const double denom = std::sqrt(na) * std::sqrt(nb);
    const double c = denom > 0 ? dot / denom : (na == 0 && nb == 0 ? 1.0 : 0.0);
    m.cos_min = std::min(m.cos_min, c);
    cos_sum += c;
    if (c < 0.99) ++m.rows_with_cos_lt_99;
  }
  m.rel_l2 = norm > 0 ? std::sqrt(sq / norm) : std::sqrt(sq);
  m.cos_mean = rows > 0 ? cos_sum / rows : 0.0;
  const double n = static_cast<double>(rows) * cols;
  m.nat_rms = std::sqrt(m.nat_rms / n);
  m.gt_rms = std::sqrt(m.gt_rms / n);
  return m;
}

void print_row_metrics(const char* tag, const Metrics& m) {
  std::printf(
      "[dit-gt %s] rel_l2=%.4e cos_min=%.6f cos_mean=%.6f rms nat=%.5f gt=%.5f rows(cos<0.99)=%d\n", tag, m.rel_l2,
      m.cos_min, m.cos_mean, m.nat_rms, m.gt_rms, m.rows_with_cos_lt_99);
  std::fflush(stdout);
}

// Video-row extraction helper: h_dev carries [video_tokens||text_len] rows of dim fp32.
std::vector<float> video_rows(const std::vector<float>& h, int video_tokens, int /*seq*/, int dim) {
  std::vector<float> out(std::size_t(video_tokens) * dim);
  for (int r = 0; r < video_tokens; ++r)
    for (int j = 0; j < dim; ++j) out[std::size_t(r) * dim + j] = h[std::size_t(r) * dim + j];
  return out;
}

}  // namespace

int main() {
  return check::run("moss_dit_gt_diff_probe", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    const fs::path gt_dir = check::repo(".scratch/T2C-FIX/dit_gt");
    if (!fs::is_directory(gt_dir)) throw check::Skip{"missing GT fixture dir " + gt_dir.string()};
    const fs::path tree = check::repo(".scratch/T2A/moss/transformer");
    if (!fs::is_directory(tree)) throw check::Skip{"missing transformer tree " + tree.string()};

    const std::vector<float> hidden = load_npy_or_throw(gt_dir, "hidden_f32.npy");     // [1,128,8,8]
    const std::vector<float> ctx_hf = load_npy_or_throw(gt_dir, "ctx_hf.npy");         // [16,4096]
    const std::vector<float> x_in_b0 = load_npy_or_throw(gt_dir, "x_in_block0.npy");   // [1,80,3072]
    const std::vector<float> mod_hf = load_npy_or_throw(gt_dir, "mod_hf.npy");         // [6*dim]
    const std::vector<float> head_hf = load_npy_or_throw(gt_dir, "head_hf.npy");       // [2*dim]
    const std::vector<float> x0_gt = load_npy_or_throw(gt_dir, "x0_velocity_chw.npy"); // [128,8,8] CHW
    {                                                                                    // meta: timestep
      std::ifstream f(gt_dir / "meta.txt");
      check::require(f.good(), "missing meta.txt");
      double ts = 0;
      f >> ts;
      std::printf("[dit-gt] fixture timestep=%.1f hidden_elems=%zu ctx_elems=%zu\n", ts, hidden.size(),
                  ctx_hf.size());
    }

    const auto st_shared = std::make_shared<Safetensors>(Safetensors::resolve_checkpoint_path(tree));
    auto arch = moss::probe_arch(*st_shared);
    check::require(arch.has_value(), "probe_arch failed on the real transformer checkpoint");
    check::require(arch->dim == 3072 && arch->heads == 24 && arch->layers == 42 && arch->text_dim == 4096 &&
                       arch->latent_channels == 128,
                   "real arch dims disagree with released defaults");
    const int d = arch->dim;
    constexpr int Hgt = 8, Wdt = 8, S_text = 16;
    const int n_tok = Hgt * Wdt;             // 64 video tokens
    const int seq = n_tok + S_text;          // 80 joint rows
    check::require(hidden.size() == std::size_t(arch->latent_channels) * n_tok, "hidden geometry mismatch");
    check::require(ctx_hf.size() == std::size_t(S_text) * arch->text_dim, "ctx geometry mismatch");
    check::require(x_in_b0.size() == std::size_t(seq) * d, "block-0 input geometry mismatch");
    check::require(mod_hf.size() == std::size_t(6) * d && head_hf.size() == std::size_t(2) * d,
                   "modulation geometry mismatch");

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      moss::MossDit dit;
      dit.load(st_shared, *arch, 0, stream);
      check::require(dit.loaded(), "DiT failed to load");

      constexpr std::size_t k_scratch_bytes = 256ull << 20;
      DevBuf scratch, z_dev, ctx_dev, rope_dev, h_dev, txt_dev, mod_dev, head_dev, v_out;
      scratch.alloc(k_scratch_bytes);
      z_dev.alloc(hidden.size() * sizeof(float));
      ctx_dev.alloc(ctx_hf.size() * sizeof(__nv_bfloat16));
      rope_dev.alloc(std::size_t(seq) * arch->head_dim * sizeof(__nv_bfloat16));
      h_dev.alloc(std::size_t(seq) * d * sizeof(float));
      txt_dev.alloc(std::size_t(S_text) * d * sizeof(__nv_bfloat16));
      mod_dev.alloc(std::size_t(6) * d * sizeof(__nv_bfloat16));
      head_dev.alloc(std::size_t(2) * d * sizeof(__nv_bfloat16));
      v_out.alloc(std::size_t(arch->latent_channels) * n_tok * sizeof(float));

      nn::Ctx c = nn::Ctx::over(scratch.ptr, k_scratch_bytes, stream);

      // ---- Leg A: time-modulation chain -------------------------------------------------------
      {
        double ts = 0;
        {
          std::ifstream f(gt_dir / "meta.txt");
          f >> ts;
        }
        dit.compute_modulations(c, ts, static_cast<__nv_bfloat16*>(mod_dev.ptr),
                                static_cast<__nv_bfloat16*>(head_dev.ptr), stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto mod_bf = download(static_cast<const __nv_bfloat16*>(mod_dev.ptr), std::size_t(6) * d, stream);
        const auto head_bf = download(static_cast<const __nv_bfloat16*>(head_dev.ptr), std::size_t(2) * d, stream);
        std::vector<float> mod(std::size_t(6) * d), head(std::size_t(2) * d);
        for (std::size_t i = 0; i < mod.size(); ++i) mod[i] = to_f32(mod_bf[i]);
        for (std::size_t i = 0; i < head.size(); ++i) head[i] = to_f32(head_bf[i]);
        print_row_metrics("A/mod chain (1 row)", diff_rows(mod, mod_hf, 1, mod.size()));
        print_row_metrics("A/head chain (1 row)", diff_rows(head, head_hf, 1, head.size()));
      }

      // ---- Inputs: rope table + latents + HF context ------------------------------------------
      const std::vector<float> bands = moss::rope_bands_f32(arch->num_bands(), arch->rope_base);
      std::vector<__nv_bfloat16> table;
      moss::build_rope_table_bf16(Hgt, Wdt, S_text, bands, table);
      upload(static_cast<__nv_bfloat16*>(rope_dev.ptr), table.data(), table.size(), stream);
      upload(z_dev.as<float>(), hidden.data(), hidden.size(), stream);
      {  // HF fp32 context -> bf16 on device (release weight dtype; embed_text casts at :120).
        std::vector<__nv_bfloat16> ctx_bf(ctx_hf.size());
        for (std::size_t i = 0; i < ctx_hf.size(); ++i) ctx_bf[i] = __float2bfloat16(ctx_hf[i]);
        upload(ctx_dev.as<__nv_bfloat16>(), ctx_bf.data(), ctx_bf.size(), stream);
      }

      moss::BranchState br{.h_dev = h_dev.as<float>(),
                           .rope_dev = rope_dev.as<__nv_bfloat16>(),
                           .ctx_in_dev = ctx_dev.as<__nv_bfloat16>(),
                           .txt_dev = txt_dev.as<__nv_bfloat16>(),
                           .video_tokens = n_tok,
                           .text_len = S_text};

      // ---- Video embed leg (shared input to both sides; feeds block-0 x video rows) ------------
      dit.embed_video(c, z_dev.as<float>(), Hgt, Wdt, h_dev.as<float>(), stream);
      dit.embed_text_branch(c, br, stream);
      CUDA_OK(cudaStreamSynchronize(stream));

      // ---- Leg B: text projection vs block-0-input text tail rows ------------------------------
      {
        const auto h_after_embed = download(h_dev.as<float>(), std::size_t(seq) * d, stream);
        std::vector<float> nat_tail(std::size_t(S_text) * d), gt_tail(std::size_t(S_text) * d);
        for (int r = 0; r < S_text; ++r) {
          for (int j = 0; j < d; ++j) {
            nat_tail[std::size_t(r) * d + j] = h_after_embed[std::size_t(n_tok + r) * d + j];
            gt_tail[std::size_t(r) * d + j] = x_in_b0[std::size_t(n_tok + r) * d + j];
          }
        }
        print_row_metrics("B/text-proj tail rows", diff_rows(nat_tail, gt_tail, S_text, d));
      }

      // ---- Leg C: main blocks 0..41 sequentially -----------------------------------------------
      int first_bad_block = -1;
      for (int idx = 0; idx < arch->layers; ++idx) {
        dit.run_main_block_one(c, idx, br, static_cast<const __nv_bfloat16*>(mod_dev.ptr), stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto h_got = download(h_dev.as<float>(), std::size_t(seq) * d, stream);
        char name[32];
        std::snprintf(name, sizeof(name), "block_in%02d.npy", idx);
        const std::vector<float> gt_full = load_npy_or_throw(gt_dir, name);
        check::require(gt_full.size() == std::size_t(seq) * d, "GT block geometry mismatch");
        const Metrics m_all = diff_rows(h_got, gt_full, seq, d);                       // joint stream
        const Metrics m_vid = diff_rows(video_rows(h_got, n_tok, seq, d), video_rows(gt_full, n_tok, seq, d), n_tok,
                                        d);                                              // video tokens only
        if (m_all.rel_l2 >= 5e-2 && first_bad_block < 0) first_bad_block = idx;
        std::printf("[dit-gt %s] joint rel_l2=%.4e cos_min=%.6f | video-only rel_l2=%.4e cos_min=%.6f\n", name,
                    m_all.rel_l2, m_all.cos_min, m_vid.rel_l2, m_vid.cos_min);
        if ((idx & 7) == 7 || idx == arch->layers - 1) std::fflush(stdout);
      }
      std::printf(first_bad_block >= 0 ? "[dit-gt] first block with joint rel_l2>=5e-2: %d\n"
                                       : "[dit-gt] all 42 blocks below rel_l2 5e-2\n",
                  first_bad_block);

      // ---- Leg D: head leg vs GT velocity ------------------------------------------------------
      dit.run_head(c, br, static_cast<const __nv_bfloat16*>(head_dev.ptr), Hgt, Wdt, v_out.as<float>(), stream);
      CUDA_OK(cudaStreamSynchronize(stream));
      const auto v_got = download(v_out.as<float>(), std::size_t(arch->latent_channels) * n_tok, stream);
      // GT layout check: x0_velocity_chw.npy was saved from sample [C,H,W]; native v is CHW too.
      print_row_metrics("D/head velocity (CHW flattened)", diff_rows(v_got, x0_gt, 1, v_got.size()));
      std::printf("moss_dit_gt_diff_probe done\n");
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
    cudaStreamDestroy(stream);
    return 0;
  });
}
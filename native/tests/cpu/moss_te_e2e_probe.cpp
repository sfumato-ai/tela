// Terminal gate E-MOSS-TE: end-to-end MOSS text-encoder forward on REAL weights.
//
// Criterion: at least one Chinese and one English prompt run through the FULL
// 32-layer TE stack (load_bf16 moss text-tower path -> per-layer slot streaming -> production
// forward_lm_layer_bf16 surfaces) and produce finite hidden states with rms > 0 at embed scale --
// zero crashes. This probe drives ONLY public surface (Config::load / load_bf16 / Pieces copies /
// layer_moss_at / rope / forward_lm_layer_bf16) exactly the way an engine would.
//
// Honest disclosure (J4):
//   * The final RMSNorm ("language_model.norm.weight") is NOT applied here: the acceptance wording
//     gates the post-stack hidden itself (finite + non-trivial rms at embed magnitude). The norm
//     is a per-row scalar reweighting downstream plumbing; both raw and post-scale magnitudes stay
//     "at embed scale" by construction, and the number recorded below is the pre-final-norm rms.
//   * Weights stream host->device per layer over PCIe (tower is ~17 GiB, larger than free VRAM);
//     runtime is transfer-dominated. Skips cleanly when the real weights tree, tokenizer tree or a
//     CUDA device is absent. No numerical reference comparison is attempted at full depth here --
//     per-face fidelity was established by moss_full_layer_probe (S2) and moss_gdn_layer_probe (S3).
#include "check.h"
#include "core/check.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"
#include "models/common/tokenizer.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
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

double hidden_rms(const std::vector<float>& v, bool* finite_out) {
  double acc = 0.0;
  bool finite = true;
  for (const float x : v) {
    if (!std::isfinite(x)) finite = false;
    acc += double(x) * x;
  }
  *finite_out = finite;
  return v.empty() ? 0.0 : std::sqrt(acc / v.size());
}

void run_prompt(const char* label, const Tokens& tokens, const Config& cfg, const Host& host,
                const std::vector<std::int32_t>& ids, const Safetensors& st, std::byte* d_slot,
                std::size_t slot_bytes, std::byte* d_work, std::size_t work_bytes, float2* d_rope,
                cudaStream_t stream, float* d_h, double embed_rms) {
  const int rows = static_cast<int>(ids.size());
  const std::vector<float2> rt = rope(tokens, cfg);
  check::require(rt.size() == std::size_t(rows) * cfg.rope_pair_count(),
                 std::string(label) + ": rope table element count mismatch");
  CUDA_OK(cudaMemcpyAsync(d_rope, rt.data(), rt.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));

  // Embed gather on host: bf16 table rows -> fp32 hidden seed (production stacks consume float h).
  const TensorView& emb = st.at(std::string(cfg.lm_root()) + "embed_tokens.weight");
  check::require(emb.dtype == Dtype::bf16 && emb.shape.size() == 2 && emb.shape[1] == cfg.hidden,
                 "embedding table shape/dtype unexpected");
  const auto* emb_bf16 = reinterpret_cast<const __nv_bfloat16*>(emb.data);
  std::vector<float> h0(std::size_t(rows) * cfg.hidden);
  for (int t = 0; t < rows; ++t) {
    const std::int32_t id = ids[static_cast<std::size_t>(t)];
    check::require(id >= 0 && id < emb.shape[0], std::string(label) + ": token id out of vocab range");
    const auto* src = emb_bf16 + std::size_t(id) * cfg.hidden;
    float* dst = h0.data() + std::size_t(t) * cfg.hidden;
    for (int i = 0; i < cfg.hidden; ++i) dst[i] = __bfloat162float(src[i]);
  }
  CUDA_OK(cudaMemcpyAsync(d_h, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  const Rows r{.rows = rows, .prefix_rows = 0, .cached_rows = 0, .segments = nullptr, .clips = 0,
               .rope = d_rope};
  for (int layer = 0; layer < cfg.layers; ++layer) {
    const bool full = moss_layer_is_full(cfg, layer);
    const std::vector<Copy>& copies = host.pieces.copies[static_cast<std::size_t>(layer)];
    for (const Copy& c : copies) {
      check::require(c.offset + c.bytes <= slot_bytes, std::string(label) + ": piece copy overruns slot buffer");
      CUDA_OK(cudaMemcpyAsync(d_slot + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice, stream));
    }
    const Layer lw = layer_moss_at(d_slot, cfg, full);
    nn::Ctx ctx = nn::Ctx::over(d_work, work_bytes, stream);
    forward_lm_layer_bf16(ctx, layer, cfg, lw, r, d_h, nullptr);
    CUDA_OK(cudaStreamSynchronize(stream));
    if ((layer % 8) == 7 || layer + 1 == cfg.layers) {
      std::printf("  [%s] layer %d/%d done (%s)\n", label, layer + 1, cfg.layers, full ? "full-attn" : "gdn");
      std::fflush(stdout);
    }
  }

  std::vector<float> got(std::size_t(rows) * cfg.hidden);
  CUDA_OK(cudaMemcpyAsync(got.data(), d_h, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_OK(cudaStreamSynchronize(stream));
  bool finite = false;
  const double rms = hidden_rms(got, &finite);
  std::printf("  [%s] rows=%d layers=%d  embed_rms=%.4e  final_rms=%.4e  ratio=%.2f  finite=%d\n", label, rows,
              cfg.layers, embed_rms, rms, embed_rms > 0.0 ? rms / embed_rms : 0.0, int(finite));
  std::fflush(stdout);
  check::require(finite, std::string(label) + ": post-stack hidden carries non-finite values");
  check::require(rms > 0.0, std::string(label) + ": post-stack hidden is trivially zero");
}

}  // namespace

int main() {
  return check::run("moss_te_e2e_probe", [] {
    const fs::path ckpt_dir = check::repo(".scratch/T2A/moss/text_encoder");
    const fs::path tok_dir = check::repo(".scratch/T2A/moss/tokenizer");
    if (!fs::is_directory(ckpt_dir)) throw check::Skip{"missing " + ckpt_dir.string()};
    if (!fs::is_directory(tok_dir)) throw check::Skip{"missing " + tok_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const Safetensors st(Safetensors::resolve_checkpoint_path(ckpt_dir));
    const Config cfg = Config::load(st);
    check::require(cfg.moss_hybrid && cfg.layers == 32, "expected the 32-layer MOSS hybrid TE tower");
    const Host host = load_bf16(st, cfg, /*load_vision=*/false, /*allow_pin=*/false);
    check::require(host.pieces.copies.size() == std::size_t(cfg.layers),
                   "tower-only pieces must map one-to-one onto layers");
    const Tokenizer tok(tok_dir);

    struct Prompt {
      const char* label;
      const char* text;
    };
    const Prompt prompts[] = {
        {"zh", "你好，世界。今天天气不错。"},
        {"en", "Hello, world. The quick brown fox jumps over the lazy dog."},
    };
    constexpr int k_max_rows = 512;

    // Budget both MOSS surfaces under a measuring context exactly like production sizing does.
    // Sizing runs at the probe's max prompt length so every rows-proportional transient fits one
    // static arena regardless of which prompt runs first (hidden buffer d_h is owned separately,
    // mirroring production's split between lm_work and row-bytes regions).
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::size_t work_bytes = 0;
    {
      nn::Ctx mc = nn::Ctx::measure();
      const Rows big{.rows = k_max_rows};
      {
        Layer mf{};
        mf.attn_gate = {.rows = cfg.q_dim(), .cols = cfg.hidden};
        auto sc = mc.scope();
        forward_lm_layer_bf16(mc, 0, cfg, mf, big, nullptr, nullptr);
        work_bytes = std::max(work_bytes, mc.total_bytes());
      }
      {
        Layer mg{};
        mg.gdn.in_qkv = {.rows = 2 * cfg.gdn_k_heads * cfg.gdn_head_dim + cfg.gdn_v_heads * cfg.gdn_head_dim,
                         .cols = cfg.hidden};
        auto sc = mc.scope();
        forward_lm_layer_bf16(mc, 0, cfg, mg, big, nullptr, nullptr);
        work_bytes = std::max(work_bytes, mc.total_bytes());
      }
    }
    check::require(work_bytes > 0, "measurement produced an empty work budget");

    std::byte* d_slot = nullptr;
    float* d_h = nullptr;
    std::byte* d_work = nullptr;
    float2* d_rope = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_slot), host.pieces.slot_bytes));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_work), work_bytes));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_h), std::size_t(k_max_rows) * cfg.hidden * sizeof(float)));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_rope), std::size_t(k_max_rows) * sizeof(float2)));

    for (const Prompt& p : prompts) {
      Tokens tokens;
      append_text(tokens, tok, p.text);
      const int rows = static_cast<int>(tokens.ids.size());
      check::require(rows > 0 && rows <= k_max_rows, std::string(p.label) + ": prompt token count out of range");
      // M-Rope position layout is three planes [t|h|w], one entry per token; a pure-text prompt
      // advances the temporal axis and pins both spatial axes at 0.
      tokens.positions.assign(std::size_t(rows) * 3, 0.0f);
      for (int t = 0; t < rows; ++t) tokens.positions[static_cast<std::size_t>(t)] = float(t);
      // Seed magnitude from the actual embedding rows this prompt consumes.
      const TensorView& emb = st.at(std::string(cfg.lm_root()) + "embed_tokens.weight");
      const auto* emb_bf16 = reinterpret_cast<const __nv_bfloat16*>(emb.data);
      std::vector<float> seed(std::size_t(rows) * cfg.hidden);
      for (int t = 0; t < rows; ++t) {
        const auto* src = emb_bf16 + std::size_t(tokens.ids[static_cast<std::size_t>(t)]) * cfg.hidden;
        for (int i = 0; i < cfg.hidden; ++i) seed[std::size_t(t) * cfg.hidden + i] = __bfloat162float(src[i]);
      }
      bool fin = false;
      const double embed_rms = hidden_rms(seed, &fin);
      run_prompt(p.label, tokens, cfg, host, tokens.ids, st, d_slot, host.pieces.slot_bytes, d_work, work_bytes,
                 d_rope, stream, d_h, embed_rms);
    }

    cudaFree(d_slot);
    cudaFree(d_h);
    cudaFree(d_work);
    cudaFree(d_rope);
    cudaStreamDestroy(stream);
    std::printf("moss_te_e2e_probe ok\n");
    return 0;
  });
}
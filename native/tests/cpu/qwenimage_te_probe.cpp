// QwenImage-2.1 text encoder rides the EXISTING qwen3vl face -- zero
// product-code changes required (read_embed_meta accepts the convrot-256 i8 embed table
// explicitly).
//
// Real legs use the released Qwen3-VL int8 checkpoint plus its tokenizer directory;
// skip cleanly when either is absent or no CUDA.
// Criterion: Config::load reads vocab 151936 / hidden 4096 / layers 36 with moss_hybrid=false;
// the production open() + encode() path turns one Chinese and one English prompt into finite
// non-trivial-RMS hidden states of exactly rows*hidden elements. Vision tower stays out of scope
// (text-only conditioning), hence load_vision=false.
#include "check.h"
#include "core/check.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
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

}  // namespace

int main() {
  return check::run("qwenimage_te_probe", [] {
    const fs::path ckpt = check::repo(".scratch/T3A/comfy-org/qwen3vl_8b_int8_convrot.safetensors");
    const fs::path tok_dir = check::repo(".scratch/T3A/qwen-image-2.1/processor");
    if (!fs::exists(ckpt)) throw check::Skip{"missing " + ckpt.string()};
    if (!fs::is_directory(tok_dir)) throw check::Skip{"missing " + tok_dir.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    // ---- header-level config truth -----------------------------------------------------------
    {
      const Safetensors st(ckpt);
      const Config cfg = Config::load(st);
      check::require(cfg.vocab == 151936, "TE vocab must be 151936 for the QI text tower");
      check::require(cfg.hidden == 4096 && cfg.layers == 36, "TE hidden/layers disagree with the release");
      check::require(!cfg.moss_hybrid, "QI TE must ride the plain attention stack, not the MOSS hybrid");
      std::printf("[te] config ok: vocab=%d hidden=%d layers=%d heads=%d/%d ffn=%d\n", cfg.vocab, cfg.hidden,
                  cfg.layers, cfg.q_heads, cfg.kv_heads, cfg.ffn);
    }

    // ---- production open() + encode() over zh/en prompts --------------------------------------
    OpenOptions opts{};
    opts.load_vision = false;  // text-only conditioning; vision tower is out of this ticket's scope
    auto enc = open(ckpt, tok_dir, opts);
    check::require(enc != nullptr, "text_encoder::open failed on the real QI TE checkpoint");
    const Config& cfg = config(*enc);
    check::require(cfg.vocab == 151936 && cfg.hidden == 4096 && cfg.layers == 36 && !cfg.moss_hybrid,
                   "runtime config drifted from the header-level reading");

    Tokenizer tok(tok_dir);
    struct PromptCase {
      const char* label;
      const char* text;
    };
    const PromptCase prompts[] = {
        {"zh", "一只橘猫坐在窗台上，阳光洒进房间。"},
        {"en", "A ginger cat sits on the windowsill while sunlight fills the room."},
    };
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      for (const PromptCase& p : prompts) {
        Tokens tokens;
        append_text(tokens, tok, p.text);
        const int rows = static_cast<int>(tokens.ids.size());
        check::require(rows > 0, std::string(p.label) + ": tokenized to zero rows");
        for (const std::int32_t id : tokens.ids)
          check::require(id >= 0 && id < cfg.vocab, std::string(p.label) + ": token id outside vocab range");
        const TokenBatch batch{.ids = std::span<const std::int32_t>(tokens.ids)};
        const std::vector<__nv_bfloat16> states = encode(*enc, batch, stream);
        check::require(states.size() == std::size_t(rows) * cfg.hidden,
                       std::string(p.label) + ": state element count != rows*hidden");
        bool finite = true;
        double acc = 0.0;
        for (const __nv_bfloat16 v : states) {
          const float f = __bfloat162float(v);
          if (!std::isfinite(f)) finite = false;
          acc += double(f) * f;
        }
        const double rms = states.empty() ? 0.0 : std::sqrt(acc / states.size());
        std::printf("  [%s] rows=%d dims=%zu rms=%.4e finite=%d\n", p.label, rows, states.size(), rms, int(finite));
        std::fflush(stdout);
        check::require(finite, std::string(p.label) + ": encode output carries non-finite values");
        check::require(rms > 0.0, std::string(p.label) + ": encode output is trivially zero");
      }
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
    cudaStreamDestroy(stream);
    std::printf("qwenimage_te_probe ok\n");
    return 0;
  });
}
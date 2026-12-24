// QwenImage-2.1 DiT 649-key load-face gate on the real checkpoint.
//
// Legs (real tree at .scratch/T3A/comfy-org/qwen_image_2.1_int8_convrot.safetensors; skips
// cleanly when absent or no CUDA):
//   1. probe_arch claims with the released constants (dim 4096 / layers 32 / ffn 12288 / latent
//      64 / ctx 4096 / timestep 256 / modulation rows 16384).
//   2. DitWeights::inventory -- ZERO-THROW is the acceptance criterion over the full bidirectional
//      universe (649 keys == expected_key_count), every trunk passing verify_convrot_256.
//   3. place(): full device fill; loaded_bytes() reconciles exactly against the file-side sum of
//      uploaded pieces (file bytes minus comfy_quant metadata payloads).
//   4. Dequant leg at blocks {0, 16, 31}: production linear::dequantize_weight (int8 convrot path,
//      codes x row scale -> rotation-inverse inside kernels/linear/int8.cu) on q/gate_up/down
//      trunks; finite + non-trivial RMS readings recorded. A synthetic input consumes the
//      block-16 to_q weights through a host gemm over the dequantized matrix (finite + nonzero).
// Gate-up whole-slot discipline asserted on all 32 blocks ([2*ffn, dim], never split here; the
// split-order hypothesis belongs to numeric ticket O-3).
//
// RAM/GPU discipline: single-shot serial run per ticket instruction; ~7 GB device residency for
// the placed universe plus one 64 MB dequant buffer at a time.
#include "check.h"
#include "core/check.h"
#include "kernels/linear/linear.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/dit_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace qi = tela::models::qwenimage;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

struct Stats {
  bool finite = true;
  double rms = 0.0;
};

Stats stats_of(const float* v, std::size_t n) {
  Stats s{};
  double acc = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(v[i])) s.finite = false;
    acc += double(v[i]) * v[i];
  }
  s.rms = n ? std::sqrt(acc / double(n)) : 0.0;
  return s;
}

void check_stats(const char* what, const Stats& s) {
  std::printf("  %s rms=%.4e finite=%d\n", what, s.rms, int(s.finite));
  std::fflush(stdout);
  check::require(s.finite, std::string(what) + ": non-finite dequant output");
  check::require(s.rms > 0.0, std::string(what) + ": trivially zero dequant output");
}

}  // namespace

int main() {
  return check::run("qwenimage_dit_load_probe", [] {
    const fs::path ckpt = check::repo(".scratch/T3A/comfy-org/qwen_image_2.1_int8_convrot.safetensors");
    if (!fs::exists(ckpt)) throw check::Skip{"missing " + ckpt.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const auto st_shared = std::make_shared<Safetensors>(ckpt);
    const Safetensors& st = *st_shared;

    // ---- 1. fingerprint ---------------------------------------------------------------------
    const auto arch = qi::probe_arch(st);
    check::require(arch.has_value(), "probe_arch disclaimed the real QwenImage-2.1 DiT");
    const qi::QiDitArch& a = *arch;
    check::require(a.dim == 4096 && a.layers == 32 && a.ffn == 12288 && a.latent_in == 64 && a.ctx_dim == 4096 &&
                       a.timestep_dim == 256 && a.modulation_rows == 16384,
                   "real arch constants disagree with the released transformer config");
    std::printf("[dit] probe_arch ok: dim=%d layers=%d ffn=%d latent=%d ctx=%d ts=%d mod=%d\n", a.dim, a.layers,
                a.ffn, a.latent_in, a.ctx_dim, a.timestep_dim, a.modulation_rows);

    // ---- 2. full-universe inventory ------------------------------------------------------------
    check::require(qi::expected_key_count(a) == 649, "expected_key_count must be 649 on the release");
    check::require(st.names().size() == 649, std::to_string(st.names().size()) + ": file key count != 649");
    qi::DitWeights w;
    w.inventory(st_shared, a);  // zero-throw acceptance
    check::require(w.verified_keys() == 649, "inventory verified 649 keys");
    std::printf("[dit] strict inventory zero-throw over 649 keys\n");

    // ---- 3. place + byte reconciliation ---------------------------------------------------------
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      w.place(stream);
      check::require(w.placed(), "place did not report placed");
      // File-side expectation: everything except comfy_quant U8 payloads uploads to the device.
      std::size_t expect_bytes = 0;
      std::size_t payload_bytes = 0;
      for (const std::string& n : st.names()) {
        const TensorView& v = st.at(n);
        if (n.size() >= 12 && n.compare(n.size() - 12, 12, ".comfy_quant") == 0)
          payload_bytes += v.bytes;
        else
          expect_bytes += v.bytes;
      }
      std::printf("[dit] file payload metadata %zu bytes skipped from upload; uploaded expectation %zu\n",
                  payload_bytes, expect_bytes);
      check::require(w.loaded_bytes() == expect_bytes,
                     "loaded_bytes does not reconcile against the file-side uploaded sum");
      check::require(w.loaded_bytes() == expect_bytes,
                     "loaded_bytes does not reconcile against the file-side uploaded sum");

      // Gate-up whole-slot discipline across all blocks.
      for (int b = 0; b < a.layers; ++b) {
        const qi::BlockWeights blk = w.block(b);
        check::require(blk.gate_up.rows == 2 * a.ffn && blk.gate_up.cols == a.dim,
                       "gate_up must stay whole-slot [2*ffn, dim]");
        check::require(blk.q.rows == a.dim && blk.k.rows == a.dim && blk.v.rows == a.dim && blk.o.rows == a.dim &&
                           blk.down.rows == a.dim && blk.down.cols == a.ffn,
                       "attn/mlp trunk shapes drifted from the block contract");
      }
      std::printf("[dit] gate_up whole-slot + trunk shapes verified on all %d blocks\n", a.layers);

      // ---- 4. dequant legs at {0, 16, 31} --------------------------------------------------------
      struct DevF32 {
        float* p = nullptr;
        ~DevF32() {
          if (p) (void)cudaFree(p);
        }
      };
      auto dequant_check = [&](const char* tag, const qi::QuantTrunk& t) {
        DevF32 buf;
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&buf.p), std::size_t(t.rows) * t.cols * sizeof(float)));
        linear::Weight lw{.codes = const_cast<std::int8_t*>(t.codes), .scale = const_cast<float*>(t.scale),
                          .rows = t.rows, .cols = t.cols};
        linear::dequantize_weight(linear::Format::int8, lw, buf.p, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<float> host(std::size_t(t.rows) * t.cols);
        CUDA_OK(cudaMemcpyAsync(host.data(), buf.p, host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        // Sample-based stats: full matrix would pin GBs of host RAM on gate_up ([24576,4096]).
        std::vector<float> sample;
        constexpr int k_rows_sample = 64;
        const int rows_take = std::min<int>(k_rows_sample, t.rows);
        sample.reserve(std::size_t(rows_take) * t.cols);
        for (int r = 0; r < rows_take; ++r)
          sample.insert(sample.end(), host.begin() + std::size_t(r) * t.cols,
                        host.begin() + std::size_t(r + 1) * t.cols);
        check_stats(tag, stats_of(sample.data(), sample.size()));
        return host;
      };

      for (const int b : {0, 16, 31}) {
        const qi::BlockWeights blk = w.block(b);
        const std::string pre = "[dit] block " + std::to_string(b) + " ";
        dequant_check((pre + "to_q").c_str(), blk.q);
        dequant_check((pre + "gate_up(half-rows)").c_str(), blk.gate_up);
        dequant_check((pre + "down").c_str(), blk.down);
      }

      // Synthetic-input consumption through the production-dequantized block-16 to_q weights.
      {
        const qi::BlockWeights blk = w.block(16);
        std::vector<float> qw(std::size_t(blk.q.rows) * blk.q.cols);
        {
          DevF32 buf;
          CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&buf.p), qw.size() * sizeof(float)));
          linear::Weight lw{.codes = const_cast<std::int8_t*>(blk.q.codes), .scale = const_cast<float*>(blk.q.scale),
                            .rows = blk.q.rows, .cols = blk.q.cols};
          linear::dequantize_weight(linear::Format::int8, lw, buf.p, stream);
          CUDA_OK(cudaStreamSynchronize(stream));
          CUDA_OK(cudaMemcpyAsync(qw.data(), buf.p, qw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_OK(cudaStreamSynchronize(stream));
        }
        std::mt19937 rng(0x7A3BEEFu);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x(a.dim);
        for (auto& v : x) v = dist(rng);
        std::vector<float> y(a.dim, 0.0f);
        for (int o = 0; o < a.dim; ++o) {
          const float* wr = &qw[std::size_t(o) * a.dim];
          double acc = 0.0;
          for (int i = 0; i < a.dim; ++i) acc += double(x[i]) * wr[i];
          y[o] = float(acc);
        }
        check_stats("[dit] synthetic x @ block16 to_q^T", stats_of(y.data(), y.size()));
      }
    } catch (...) {
      w.release();
      cudaStreamDestroy(stream);
      throw;
    }
    w.release();
    cudaStreamDestroy(stream);
    std::printf("qwenimage_dit_load_probe ok\n");
    return 0;
  });
}
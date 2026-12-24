// QiDit forward face gate on the real Comfy-Org int8_convrot checkpoint.
//
// Legs (real tree at .scratch/T3A/comfy-org/qwen_image_2.1_int8_convrot.safetensors; skips cleanly
// when absent or no CUDA):
//   A. Empirical point #2 -- ConvRot direction contract, OPERATIONAL closure:
//      block-0 attn.to_q through production linear::dequantize_weight(int8) vs a HOST rebuild
//      (codes x row-scale then quant::convrot_256_inplace over each 256 window). Parity within fp32
//      accumulation slack proves the consume path matches the reconstruct model; a second host
//      convrot application returning the first result proves R^2 = I (the self-inverse collapse of
//      any "direction" ambiguity). Readings are printed below.
//   B. Synthetic small geometry (lat 8x8 -> T=64 tokens, S=13 text rows) driven through ALL 32
//      real-weight blocks: output finite, non-degenerate RMS band, and BITWISE deterministic across
//      two independent arena runs (stability-first ticket clause).
// GPU discipline: single serial process; ~7 GB placed universe + ~0.85 GB slot arena; one stream.
#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/common/quantize.h"
#include "models/qwenimage/dit.h"
#include "models/qwenimage/dit_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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

}  // namespace

int main() {
  return check::run("qwenimage_dit_fwd_probe", [] {
    const fs::path ckpt = check::repo(".scratch/T3A/comfy-org/qwen_image_2.1_int8_convrot.safetensors");
    if (!fs::exists(ckpt)) throw check::Skip{"missing " + ckpt.string()};
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const auto st_shared = std::make_shared<Safetensors>(ckpt);
    const Safetensors& st = *st_shared;
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    qi::QiDit dit;
    dit.load(st_shared, 0, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::printf("[fwd] loaded: expected universe %d keys on the released geometry\n",
                dit.arch().layers * 20 + 9);

    // ---- Leg A: convrot direction contract ------------------------------------------------------
    {
      constexpr int k_rows = 4096, k_cols = 4096;
      const std::string stem = "transformer_blocks.0.attn.to_q";
      const TensorView& code_v = st.at(stem + ".weight");
      check::require(code_v.dtype == Dtype::i8 && code_v.shape.size() == 2 && code_v.shape[0] == k_rows &&
                         code_v.shape[1] == k_cols,
                     "block-0 to_q must be I8[4096,4096] on the release");
      const std::int8_t* host_codes = reinterpret_cast<const std::int8_t*>(code_v.data);
      std::vector<float> scales(k_rows);
      quant::read_int8_row_scales(st, stem, k_rows, scales.data());

      // Device leg: production dequant (codes x scale, rotation inverse inside kernels/linear/int8.cu).
      std::vector<float> dev_out(std::size_t(k_rows) * k_cols);
      {
        // Re-run the exact consumption the DiT forward uses: place into the same buffers via the
        // load face's trunk view is private, so reproduce with linear::dequantize_weight over a
        // Weight pointing at DEVICE copies of codes+scale uploaded here.
        void* dev_codes = nullptr;
        CUDA_OK(cudaMalloc(&dev_codes, std::size_t(k_rows) * k_cols));
        CUDA_OK(cudaMemcpy(dev_codes, host_codes, std::size_t(k_rows) * k_cols, cudaMemcpyHostToDevice));
        float* dev_scale = nullptr;
        CUDA_OK(cudaMalloc(&dev_scale, k_rows * sizeof(float)));
        CUDA_OK(cudaMemcpy(dev_scale, scales.data(), k_rows * sizeof(float), cudaMemcpyHostToDevice));
        linear::Weight wt{};
        wt.codes = dev_codes;
        wt.scale = dev_scale;
        wt.rows = k_rows;
        wt.cols = k_cols;
        float* dev_buf = nullptr;
        CUDA_OK(cudaMalloc(&dev_buf, std::size_t(k_rows) * k_cols * sizeof(float)));
        linear::dequantize_weight(linear::Format::int8, wt, dev_buf, stream);
        CUDA_OK(cudaMemcpy(dev_out.data(), dev_buf, std::size_t(k_rows) * k_cols * sizeof(float),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(dev_buf));
        CUDA_OK(cudaFree(dev_codes));
        CUDA_OK(cudaFree(dev_scale));
      }

      // Host leg: codes x row-scale, then one convrot_256 application per row window. Three sample
      // rows keep their PRE-transform snapshot for the involution regression below.
      std::vector<float> host_out(dev_out.size());
      std::vector<float> raw_sample(3 * k_cols);
      for (int r = 0; r < k_rows; ++r) {
        const std::int8_t* crow = host_codes + std::size_t(r) * k_cols;
        float* orow = host_out.data() + std::size_t(r) * k_cols;
        for (int j = 0; j < k_cols; ++j) orow[j] = float(crow[j]) * scales[std::size_t(r)];
        if (r < 3) std::memcpy(raw_sample.data() + std::size_t(r) * k_cols, orow, k_cols * sizeof(float));
        quant::convrot_256_inplace(orow, k_cols);
      }

      // Self-inverse regression: the SAME transform applied a second time must return the pre-transform
      // values (R^2 = I collapse of any direction ambiguity). Baseline is RAW, not the once-rotated row.
      std::vector<float> twice = raw_sample;
      for (int r = 0; r < 3; ++r) {
        quant::convrot_256_inplace(twice.data() + std::size_t(r) * k_cols, k_cols);
        quant::convrot_256_inplace(twice.data() + std::size_t(r) * k_cols, k_cols);
      }
      double inv_err = 0.0;
      for (std::size_t i = 0; i < twice.size(); ++i)
        inv_err = std::max(inv_err, double(std::fabs(twice[i] - raw_sample[i])));

      Stats dev_stats = stats_of(dev_out.data(), dev_out.size());
      Stats host_stats = stats_of(host_out.data(), host_out.size());
      double parity_err = 0.0;
      for (std::size_t i = 0; i < dev_out.size(); ++i)
        parity_err = std::max(parity_err, double(std::fabs(dev_out[i] - host_out[i])));
      std::printf("[fwd][A] dev rms=%.4e host rms=%.4e parity max|diff|=%.3e self-inv max|diff|=%.3e\n",
                  dev_stats.rms, host_stats.rms, parity_err, inv_err);
      check::require(dev_stats.finite && host_stats.finite, "leg A produced non-finite weights");
      check::require(parity_err <= 1e-4 * dev_stats.rms + 1e-7,
                     "device dequant disagrees with host convrot reconstruct beyond fp32 slack");
      check::require(inv_err <= 1e-6 * host_stats.rms + 1e-9, "convrot is not self-inverse on sample rows");
    }

    // ---- Leg B: full-stack synthetic forward ------------------------------------------------------
    constexpr int k_lat_h = 8, k_lat_w = 8, k_S = 13;
    const int T = k_lat_h * k_lat_w;
    std::mt19937 rng(20261220);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> z_host(std::size_t(64) * T);
    for (float& v : z_host) v = ndist(rng);
    std::vector<__nv_bfloat16> ctx_host(std::size_t(k_S) * 4096);
    for (auto& v : ctx_host) v = __float2bfloat16(ndist(rng) * 0.1f);

    float* z_dev = nullptr;
    float* v_dev = nullptr;
    __nv_bfloat16* ctx_dev = nullptr;
    CUDA_OK(cudaMalloc(&z_dev, z_host.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&v_dev, z_host.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&ctx_dev, ctx_host.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMemcpy(z_dev, z_host.data(), z_host.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(ctx_dev, ctx_host.data(), ctx_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    qi::QiFwdArgs args{};
    args.z_chw = z_dev;
    args.lat_h = k_lat_h;
    args.lat_w = k_lat_w;
    args.ctx = ctx_dev;
    args.text_rows = k_S;
    args.timestep = 620.0f;  // an interior sigma*1000 value from the production grid

    std::vector<float> v_run1(z_host.size()), v_run2(z_host.size());
    for (int run = 0; run < 2; ++run) {
      const std::size_t bytes = qi::QiDit::scratch_bytes(k_S, T);
      void* arena = nullptr;
      CUDA_OK(cudaMalloc(&arena, bytes));
      CUDA_OK(cudaMemset(v_dev, 0, z_host.size() * sizeof(float)));
      nn::Ctx c = nn::Ctx::over(arena, bytes, stream);
      dit.forward(args, v_dev, c, stream);
      CUDA_OK(cudaStreamSynchronize(stream));
      CUDA_OK(cudaMemcpy((run == 0 ? v_run1 : v_run2).data(), v_dev, z_host.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
      CUDA_OK(cudaFree(arena));
      const Stats s = stats_of((run == 0 ? v_run1 : v_run2).data(), v_run1.size());
      std::printf("[fwd][B.%d] velocity rms=%.4e finite=%d (peak scratch %.1f MB)\n", run, s.rms, int(s.finite),
                  double(bytes) / (1024.0 * 1024.0));
      check::require(s.finite, "full 32-block forward produced non-finite velocity");
      check::require(s.rms > 1e-8 && s.rms < 1e4, "velocity RMS outside the non-degenerate band");
    }
    bool identical = true;
    for (std::size_t i = 0; i < v_run1.size(); ++i)
      if (std::memcmp(&v_run1[i], &v_run2[i], 4) != 0) { identical = false; break; }
    std::printf("[fwd][B] bitwise determinism across runs: %s\n", identical ? "YES" : "NO");
    check::require(identical, "forward is not bitwise deterministic across independent arenas");

    CUDA_OK(cudaFree(z_dev));
    CUDA_OK(cudaFree(v_dev));
    CUDA_OK(cudaFree(ctx_dev));
    CUDA_OK(cudaStreamDestroy(stream));
    return 0;
  });
}
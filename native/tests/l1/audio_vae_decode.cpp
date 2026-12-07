#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/audio_vae.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

using namespace h3;

int main() {
  return test_gpu::run("audio_vae_decode", [] {
    const char* env = std::getenv("H3_AUDIO_VAE");
    const char* models_env = std::getenv("H3_MODELS");
    const char* home = std::getenv("HOME");
    const std::filesystem::path models_dir =
        models_env && *models_env ? std::filesystem::path(models_env)
                                  : (home && *home ? std::filesystem::path(home) / "ComfyUI/models" : std::filesystem::path{});
    const std::filesystem::path weights =
        env && *env ? std::filesystem::path(env) : (models_dir / "vae/minimax_h3_audio_vae_fp32.safetensors");
    const char* oracle_env = std::getenv("H3_AUDIO_DEC_ORACLE");
    const char* data_env = std::getenv("H3_DATA");
    const std::filesystem::path oracle_path =
        oracle_env && *oracle_env ? std::filesystem::path(oracle_env)
                                  : (data_env && *data_env ? std::filesystem::path(data_env) / "tmp/s506-audio-dec-oracle.safetensors"
                                                           : std::filesystem::path{});
    const std::filesystem::path resolved_weights =
        std::filesystem::exists(weights) ? weights : check::model("vae/minimax_h3_audio_vae_fp32.safetensors");

    auto dec = audio_vae::DecoderHostModel::load(resolved_weights, audio_vae::Math::fp32);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    Arena arena;

    if (std::filesystem::exists(oracle_path)) {
      const Safetensors oracle(oracle_path);
      const std::vector<float> z = check::read<float>(oracle, "z");        // [32, 2, steps]
      const std::vector<float> ref = check::read<float>(oracle, "wav");    // [2, steps * 800] planar
      const int steps = int(z.size() / (audio_vae::k_channels * audio_vae::k_streams));
      const int samples = steps * audio_vae::k_step_samples;
      check::require(int(ref.size()) == audio_vae::k_streams * samples, "oracle wav shape mismatch");

      const std::size_t scratch = audio_vae::decode_scratch_bytes(*dec, steps);
      arena.resize(scratch);

      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<float> pcm = audio_vae::decode(*dec, z.data(), steps, arena.at(0), stream);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      check::require(int(pcm.size()) == audio_vae::k_streams * samples, "decoded pcm size mismatch");
      double diff = 0, norm = 0, max_abs = 0;
      for (int s = 0; s < audio_vae::k_streams; ++s) {
        for (int i = 0; i < samples; ++i) {
          const double got = pcm[std::size_t(i) * audio_vae::k_streams + s];
          const double want = ref[std::size_t(s) * samples + i];
          const double d = got - want;
          diff += d * d;
          norm += want * want;
          max_abs = std::max(max_abs, std::abs(d));
        }
      }
      const double rel_l2 = std::sqrt(diff / norm);
      std::printf("audio_vae_decode: steps=%d samples=%d scratch_mib=%.1f ms=%.1f rel_l2=%.3e max_abs=%.3e\n",
                  steps, samples, double(scratch) / (1024.0 * 1024.0), ms, rel_l2, max_abs);
      check::require(rel_l2 < 1e-5, "BigVGAN decoder rel_l2 " + std::to_string(rel_l2) + " exceeds 1e-5 bar");
    } else {
      std::printf("audio_vae_decode: oracle missing (%s), running chunk seam + 60s VRAM checks\n",
                  oracle_path.string().c_str());
    }

    const std::size_t sb_10s = audio_vae::decode_scratch_bytes(*dec, 400);
    const std::size_t sb_30s = audio_vae::decode_scratch_bytes(*dec, 1200);
    const std::size_t sb_60s = audio_vae::decode_scratch_bytes(*dec, 2400);
    std::printf("Chunked BigVGAN scratch: 10s=%.1f MiB  30s=%.1f MiB  60s=%.1f MiB\n",
                double(sb_10s) / 1048576.0, double(sb_30s) / 1048576.0, double(sb_60s) / 1048576.0);
    check::require(sb_10s <= (std::size_t(800) << 20), "10s BigVGAN scratch exceeded 800 MiB");
    check::require(sb_60s == sb_10s, "BigVGAN scratch grew past 10s");
    arena.resize(sb_60s);

    auto make_lat = [](int steps) {
      std::vector<float> z(std::size_t(audio_vae::k_channels) * audio_vae::k_streams * steps);
      for (int c = 0; c < audio_vae::k_channels; ++c)
        for (int s = 0; s < audio_vae::k_streams; ++s)
          for (int t = 0; t < steps; ++t)
            z[(std::size_t(c) * audio_vae::k_streams + s) * steps + t] =
                0.5f * std::sin(0.07f * float(t) + 0.31f * float(c) + 0.5f * float(s));
      return z;
    };

    const auto z400 = make_lat(400);
    constexpr int win_lo = 160, win_steps = 192, cmp_lo = 224, cmp_hi = 288;
    std::vector<float> z_win(std::size_t(audio_vae::k_channels) * audio_vae::k_streams * win_steps);
    for (int c = 0; c < audio_vae::k_channels; ++c)
      for (int s = 0; s < audio_vae::k_streams; ++s)
        for (int t = 0; t < win_steps; ++t)
          z_win[(std::size_t(c) * audio_vae::k_streams + s) * win_steps + t] =
              z400[(std::size_t(c) * audio_vae::k_streams + s) * 400 + (win_lo + t)];
    const auto pcm_win = audio_vae::decode(*dec, z_win.data(), win_steps, arena.at(0), stream);
    const auto t10 = std::chrono::steady_clock::now();
    const auto pcm_400 = audio_vae::decode(*dec, z400.data(), 400, arena.at(0), stream);
    const double ms_10s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t10).count();
    const std::size_t stride_f = std::size_t(audio_vae::k_step_samples) * audio_vae::k_streams;
    const std::size_t cmp_floats = std::size_t(cmp_hi - cmp_lo) * stride_f;
    double diff = 0, norm = 0, max_abs = 0;
    for (std::size_t i = 0; i < cmp_floats; ++i) {
      const double a = double(pcm_400[std::size_t(cmp_lo) * stride_f + i]);
      const double b = double(pcm_win[std::size_t(cmp_lo - win_lo) * stride_f + i]);
      diff += (a - b) * (a - b);
      norm += b * b;
      max_abs = std::max(max_abs, std::abs(a - b));
    }
    const double seam_rel_l2 = std::sqrt(diff / norm);
    std::printf("10s BigVGAN seam [224..287] vs unchunked window: rel_l2=%.3e  max_abs=%.3e  10s_ms=%.1f\n",
                seam_rel_l2, max_abs, ms_10s);
    check::require(seam_rel_l2 < 1e-4, "BigVGAN chunked seam rel_l2 exceeded 1e-4");

    const auto z2400 = make_lat(2400);
    const auto t60 = std::chrono::steady_clock::now();
    const auto pcm_60 = audio_vae::decode(*dec, z2400.data(), 2400, arena.at(0), stream);
    const double ms_60s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t60).count();
    check::require(pcm_60.size() == std::size_t(2400) * audio_vae::k_step_samples * audio_vae::k_streams, "60s pcm size");
    for (float v : pcm_60) check::require(std::isfinite(v), "60s BigVGAN produced non-finite sample");
    std::printf("60s BigVGAN decode (2400 steps, 1.92M samples): %.1f ms inside %.1f MiB scratch (OK)\n",
                ms_60s, double(sb_60s) / 1048576.0);

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}

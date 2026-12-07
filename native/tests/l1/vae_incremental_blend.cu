#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "models/h3/video_vae.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

using namespace h3;
using check::require;

std::filesystem::path find_video_vae() {
  const std::string home = os::env_var("HOME");
  const std::vector<std::filesystem::path> cands{
      std::filesystem::path(home) / ".tela/models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
      std::filesystem::path(home) / ".tela/models/vae/minimax_h3_video_vae_fp16.safetensors",
  };
  for (const auto& p : cands)
    if (std::filesystem::is_regular_file(p)) return p;
  return {};
}

}

int main() {
  return test_gpu::run("vae_incremental_blend", [] {
    const std::filesystem::path vae_path = find_video_vae();
    if (vae_path.empty()) throw check::Skip{"video VAE checkpoint not found"};

    test_gpu::VramScope vram;
    auto stream = gpu::Stream::create(false, true);
    {
    auto dec = vae::Decoder::load(vae_path, vae::DecodePrecision::int8);

    constexpr int t = 2, h = 68, w = 120;
    test_gpu::Rng rng(99);
    const std::vector<float> h_lat = test_gpu::rand_f32(rng, std::size_t(24) * t * h * w, 0.5);
    dec->set_vram_budget(std::size_t(2500) << 20);
    const std::size_t scratch_full = dec->scratch_bytes(t, h, w);
    Arena arena;
    arena.resize(scratch_full);
    const std::vector<std::uint8_t> rgb_full = dec->decode(h_lat.data(), t, h, w, arena.at(0), scratch_full, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    dec->set_vram_budget(std::size_t(1900) << 20);
    const std::size_t scratch_inc = dec->scratch_bytes(t, h, w);
    std::printf("  VAE 1080p scratch: full=%.1f MiB, incremental=%.1f MiB\n",
                double(scratch_full) / (1024.0 * 1024.0), double(scratch_inc) / (1024.0 * 1024.0));
    require(scratch_inc < scratch_full, "incremental_blend must strictly reduce scratch_bytes()");

    arena.release();
    arena.resize(scratch_inc);
    const std::vector<std::uint8_t> rgb_inc = dec->decode(h_lat.data(), t, h, w, arena.at(0), scratch_inc, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    require(rgb_full.size() == rgb_inc.size() && !rgb_full.empty(), "decoded frame size mismatch");
    int max_abs_u8 = 0;
    for (std::size_t i = 0; i < rgb_full.size(); ++i)
      max_abs_u8 = std::max(max_abs_u8, std::abs(int(rgb_full[i]) - int(rgb_inc[i])));
    std::printf("  [PASS] VAE incremental_blend max_abs_u8=%d\n", max_abs_u8);
    require(max_abs_u8 == 0, "incremental_blend must be bit-exact (max_abs_u8 == 0)");

    arena.release();
    }
    vram.check_clean("vae_incremental_blend");
  });
}

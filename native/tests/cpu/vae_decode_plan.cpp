#include "check.h"
#include "models/vae/video/decode_kernels.h"
#include "models/vae/video/vae.h"

#include <cstdio>
#include <vector>

using namespace h3::vae;

namespace {

void test_decode_tuning() {
  const auto defaults = parse_decode_tuning("", "");
  check::require(defaults.attn == DecAttnMode::bf16 && defaults.tileshare_start == 0,
                 "INT8 decoder defaults must use BF16 attention and independent tiles");
  const auto int8 = parse_decode_tuning("int8", "");
  check::require(int8.attn == DecAttnMode::int8 && int8.tileshare_start == 0,
                 "INT8 attention must leave TileShare disabled by default");
  const auto fp8 = parse_decode_tuning("FP8", "6");
  check::require(fp8.attn == DecAttnMode::fp8 && fp8.tileshare_start == 6,
                 "FP8 and TileShare should be enabled together when requested");
  const auto bf16 = parse_decode_tuning("bf16", "0");
  check::require(bf16.attn == defaults.attn && bf16.tileshare_start == defaults.tileshare_start,
                 "explicit BF16 with TileShare off must match defaults");

  const auto reject = [](std::string_view attn, std::string_view split, std::string_view key) {
    const std::string error = check::error_of([&] { parse_decode_tuning(attn, split); });
    check::require(error.starts_with(key), "expected a configuration error for " + std::string(key));
  };
  reject("i8", "0", "TELA_VAE_ATTN_MODE");
  for (const char* split : {"-1", "36", "6x", "9999999999999999999999"})
    reject("int8", split, "TELA_VAE_TILESHARE_START");
  reject("", "6", "TELA_VAE_TILESHARE_START");
}

}

int main() {
  return check::run("vae_decode_plan", [] {
    test_decode_tuning();
    // 736x1312 (0.92 MP, 73f) tile geometry invariants.
    const Tiles ty = split_tiles(736, 32);
    const Tiles tx = split_tiles(1312, 32);
    check::require(ty.start == std::vector<int>({0, 160, 320, 480}), "736px tile starts mismatch");
    check::require(ty.overlap == std::vector<int>({96, 96, 96}), "736px tile overlaps mismatch");
    check::require(tx.start == std::vector<int>({0, 208, 416, 624, 832, 1056}), "1312px tile starts mismatch");
    check::require(tx.overlap == std::vector<int>({48, 48, 48, 48, 32}), "1312px tile overlaps mismatch");

    const int total_tiles = int(ty.start.size() * tx.start.size());
    const int tiled_patches = total_tiles * 16 * 16;
    const int unique_patches = (736 / 16) * (1312 / 16);
    check::require(total_tiles == 24 && tiled_patches == 6144 && unique_patches == 3772,
                   "736x1312 TileShare patch count mismatch");

    // Output frame counts across single still and multi-chunk video clips.
    check::require(Decoder::output_frames(1) == 1, "still output_frames mismatch");
    check::require(Decoder::output_frames(5) == 17, "1-block output_frames mismatch");
    check::require(Decoder::output_frames(10) == 34, "2-block output_frames mismatch");
    check::require(Decoder::output_frames(22) == 73, "73f output_frames mismatch");

    // Attention micro-batch workspace (B=4, S=1797) must fit comfortably inside 64 MiB L2 cache.
    const std::size_t ws_b1 = dec_attn_workspace_bytes(1, 1797);
    const std::size_t ws_b4 = dec_attn_workspace_bytes(4, 1797);
    const std::size_t ws_b24 = dec_attn_workspace_bytes(24, 1797);
    check::require(ws_b1 > 0 && ws_b4 > ws_b1 && ws_b24 > ws_b4, "dec_attn_workspace_bytes not monotonic");
    check::require(ws_b4 < (std::size_t(56) << 20), "B=4 attention workspace exceeds 56 MiB L2 budget");
    std::printf("vae_decode_plan: tiles=%d unique=%d/%d (%.1f%% saved) ws_b4=%.2f MiB\n",
                total_tiles, unique_patches, tiled_patches,
                100.0 * (1.0 - double(unique_patches) / double(tiled_patches)),
                double(ws_b4) / 1048576.0);
  });
}

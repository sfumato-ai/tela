#include "common/test_support.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/latents.h"
#include "models/seedvr2/vae.h"
#include "models/seedvr2/window.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::seedvr2;
namespace fs = std::filesystem;

struct SyntheticVae {
  fs::path path;
  ~SyntheticVae() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};

SyntheticVae build_synthetic_vae(const fs::path& path) {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.04f, 0.04f);
  std::vector<std::vector<float>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_tensor = [&](std::string name, std::vector<std::int64_t> shape, float fill = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> buf(n);
    if (fill != 999.0f) {
      std::fill(buf.begin(), buf.end(), fill);
    } else {
      for (float& v : buf) v = dist(rng);
    }
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    TensorView tv{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                  back.size() * sizeof(float)};
    entries.emplace_back(std::move(name), std::move(tv));
  };

  auto add_norm = [&](const std::string& p, int c) {
    add_tensor(p + ".weight", {c}, 1.0f);
    add_tensor(p + ".bias", {c}, 0.0f);
  };
  auto add_conv = [&](const std::string& p, int co, int ci, int kt, int kh, int kw) {
    add_tensor(p + ".weight", {co, ci, kt, kh, kw});
    add_tensor(p + ".bias", {co}, 0.0f);
  };
  auto add_resnet = [&](const std::string& p, int ci, int co) {
    add_norm(p + ".norm1", ci);
    add_conv(p + ".conv1", co, ci, 3, 3, 3);
    add_norm(p + ".norm2", co);
    add_conv(p + ".conv2", co, co, 3, 3, 3);
    if (ci != co) add_conv(p + ".conv_shortcut", co, ci, 1, 1, 1);
  };
  auto add_mid = [&](const std::string& p, int c) {
    add_resnet(p + ".resnets.0", c, c);
    add_norm(p + ".attentions.0.group_norm", c);
    add_conv(p + ".attentions.0.to_q", c, c, 1, 1, 1);
    add_conv(p + ".attentions.0.to_k", c, c, 1, 1, 1);
    add_conv(p + ".attentions.0.to_v", c, c, 1, 1, 1);
    add_conv(p + ".attentions.0.to_out.0", c, c, 1, 1, 1);
    add_resnet(p + ".resnets.1", c, c);
  };

  constexpr int enc_ch[4] = {128, 256, 512, 512};
  add_conv("encoder.conv_in", enc_ch[0], 3, 3, 3, 3);
  int ci = enc_ch[0];
  for (int i = 0; i < 4; ++i) {
    const int co = enc_ch[i];
    const std::string bp = "encoder.down_blocks." + std::to_string(i);
    add_resnet(bp + ".resnets.0", ci, co);
    add_resnet(bp + ".resnets.1", co, co);
    if (i < 3) {
      const int kt = (i >= 1) ? 3 : 1;
      add_conv(bp + ".downsamplers.0.conv", co, co, kt, 3, 3);
    }
    ci = co;
  }
  add_mid("encoder.mid_block", enc_ch[3]);
  add_norm("encoder.conv_norm_out", enc_ch[3]);
  add_conv("encoder.conv_out", 2 * k_latent_channels, enc_ch[3], 3, 3, 3);

  constexpr int dec_ch[4] = {512, 512, 256, 128};
  add_conv("decoder.conv_in", dec_ch[0], k_latent_channels, 3, 3, 3);
  add_mid("decoder.mid_block", dec_ch[0]);
  ci = dec_ch[0];
  for (int i = 0; i < 4; ++i) {
    const int co = dec_ch[i];
    const std::string bp = "decoder.up_blocks." + std::to_string(i);
    add_resnet(bp + ".resnets.0", ci, co);
    add_resnet(bp + ".resnets.1", co, co);
    add_resnet(bp + ".resnets.2", co, co);
    if (i < 3) {
      const int tr = (i < 2) ? 2 : 1;
      add_conv(bp + ".upsamplers.0.upscale_conv", co * 4 * tr, co, 1, 1, 1);
      add_conv(bp + ".upsamplers.0.conv", co, co, 3, 3, 3);
    }
    ci = co;
  }
  add_norm("decoder.conv_norm_out", dec_ch[3]);
  add_conv("decoder.conv_out", 3, dec_ch[3], 3, 3, 3);

  write_safetensors(path, entries);
  return SyntheticVae{path};
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v)
    if (!std::isfinite(x)) return false;
  return !v.empty();
}

std::vector<float> encode_vec(SeedVr2Vae& vae, const std::vector<std::uint8_t>& rgb, int t_in, int h, int w,
                              int tile_px, int tile_ov, std::size_t vram_budget, cudaStream_t stream,
                              bool* used_tiling = nullptr) {
  const auto [h_pad, w_pad] = pad_spatial_dims(h, w, 16);
  const int h_lat = h_pad / 8;
  const int w_lat = w_pad / 8;
  const std::size_t frame_bytes = std::size_t(h) * w * 3u;
  int cursor = 0;
  auto read_batch = [&](int max_frames, std::uint8_t* dst) -> int {
    const int n = std::min(max_frames, t_in - cursor);
    if (n <= 0) return 0;
    std::memcpy(dst, rgb.data() + std::size_t(cursor) * frame_bytes, std::size_t(n) * frame_bytes);
    cursor += n;
    return n;
  };
  auto reset_source = [&] { cursor = 0; };

  LatentStore store(k_latent_channels, h_lat, w_lat, std::size_t(1) << 30, {});
  const int got_t = vae.encode(
      EncodeStreamConfig{
          .frame_count_hint = t_in,
          .height = h,
          .width = w,
          .tile_px = tile_px,
          .tile_overlap_px = tile_ov,
          .vram_budget_bytes = vram_budget,
          .latent_ram_budget_bytes = std::size_t(1) << 30,
      },
      read_batch, reset_source, store, stream, used_tiling);
  require(got_t == t_in, "encode returned exact t_in");
  std::vector<float> cthw(std::size_t(k_latent_channels) * store.frame_count() * h_lat * w_lat);
  store.read_chunk_cthw(0, store.frame_count(), cthw.data());
  return cthw;
}

std::vector<float> decode_vec(SeedVr2Vae& vae, const std::vector<float>& lat_cthw, int t_lat, int h_lat, int w_lat,
                              int t_out, int h_out, int w_out, int tile_px, int tile_ov, std::size_t vram_budget,
                              cudaStream_t stream, bool* used_tiling = nullptr) {
  const std::size_t hw_l = std::size_t(h_lat) * w_lat;
  auto read_lat = [&](int l_start, int l_count, float* dst_cthw) {
    for (int c = 0; c < k_latent_channels; ++c) {
      const float* s = lat_cthw.data() + (std::size_t(c) * t_lat + l_start) * hw_l;
      float* d = dst_cthw + std::size_t(c) * l_count * hw_l;
      std::memcpy(d, s, std::size_t(l_count) * hw_l * sizeof(float));
    }
  };
  const std::size_t frame_elems = std::size_t(h_out) * w_out * 3u;
  std::vector<float> out(std::size_t(t_out) * frame_elems);
  auto on_frame = [&](int frame_idx, const DecodedFrameView& view) {
    require(view.width == w_out && view.height == h_out, "DecodedFrameView dims");
    float* dst = out.data() + std::size_t(frame_idx) * frame_elems;
    if (view.is_device) {
      CUDA_CHECK(cudaMemcpyAsync(dst, view.rgb, frame_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
    } else if (view.row_stride_pixels == view.width) {
      std::memcpy(dst, view.rgb, frame_elems * sizeof(float));
    } else {
      for (int y = 0; y < view.height; ++y) {
        std::memcpy(dst + std::size_t(y) * view.width * 3u, view.rgb + std::size_t(y) * view.row_stride_pixels * 3u,
                    std::size_t(view.width) * 3u * sizeof(float));
      }
    }
  };
  vae.decode(
      DecodeStreamConfig{
          .t_lat = t_lat,
          .h_lat = h_lat,
          .w_lat = w_lat,
          .t_out = t_out,
          .target_h = h_out,
          .target_w = w_out,
          .tile_px = tile_px,
          .tile_overlap_px = tile_ov,
          .vram_budget_bytes = vram_budget,
          .host_headroom_bytes = std::size_t(8) << 30,
          .is_streamed_sink = true,
      },
      read_lat, on_frame, stream, used_tiling);
  return out;
}

}

int main(int argc, char** argv) {
  const bool fast = (argc > 1 && std::string(argv[1]) == "--fast");
  return check::run("seedvr2_vae", [&] {
    gpu::Stream stream = gpu::Stream::create(false);
    const fs::path tmp = fs::temp_directory_path() / "tela_test_seedvr2_vae.safetensors";
    SyntheticVae synth = build_synthetic_vae(tmp);
    const Safetensors st(synth.path);

    SeedVr2Vae vae;
    vae.set_device(0);
    vae.load_encoder(st, stream);
    vae.load_decoder(st, stream);

    const int H = fast ? 16 : 32;
    const int W = fast ? 16 : 32;
    std::vector<std::uint8_t> img1(std::size_t(H) * W * 3);
    for (std::size_t i = 0; i < img1.size(); ++i) img1[i] = static_cast<std::uint8_t>((i * 37u) & 255u);

    const std::vector<float> lat1 = encode_vec(vae, img1, 1, H, W, 0, 0, 0, stream);
    require(lat1.size() == std::size_t(k_latent_channels) * 1 * (H / 8) * (W / 8), "T=1 latent shape");
    require(all_finite(lat1), "T=1 encode finite");

    const std::vector<float> dec1 = decode_vec(vae, lat1, 1, H / 8, W / 8, 1, H, W, 0, 0, 0, stream);
    require(dec1.size() == std::size_t(H) * W * 3, "T=1 decode shape");
    require(all_finite(dec1), "T=1 decode finite");

    constexpr int T5 = 5;
    std::vector<std::uint8_t> vid5(std::size_t(T5) * H * W * 3);
    for (std::size_t i = 0; i < vid5.size(); ++i) vid5[i] = static_cast<std::uint8_t>((i * 53u + 11u) & 255u);

    const std::vector<float> lat5_a = encode_vec(vae, vid5, T5, H, W, 0, 0, 0, stream);
    require(lat5_a.size() == std::size_t(k_latent_channels) * 2 * (H / 8) * (W / 8), "T=5 latent shape");
    require(all_finite(lat5_a), "T=5 encode finite");

    const std::vector<float> dec5_a = decode_vec(vae, lat5_a, 2, H / 8, W / 8, T5, H, W, 0, 0, 0, stream);
    require(dec5_a.size() == std::size_t(T5) * H * W * 3, "T=5 decode shape");
    require(all_finite(dec5_a), "T=5 decode finite");

    if (fast) {
      vae.release_vram();
      return;
    }

    const std::vector<float> lat1_again = encode_vec(vae, img1, 1, H, W, 0, 0, 0, stream);
    const std::vector<float> lat5_again = encode_vec(vae, vid5, T5, H, W, 0, 0, 0, stream);
    double diff1 = 0.0, diff5 = 0.0;
    for (std::size_t i = 0; i < lat1.size(); ++i) diff1 = std::max(diff1, std::abs(double(lat1[i]) - lat1_again[i]));
    for (std::size_t i = 0; i < lat5_a.size(); ++i) diff5 = std::max(diff5, std::abs(double(lat5_a[i]) - lat5_again[i]));
    require(diff1 == 0.0, "T=1 weights immutable");
    require(diff5 == 0.0, "T=5 after T=1 weights immutable");

    constexpr int T9 = 9;
    std::vector<std::uint8_t> vid9(std::size_t(T9) * H * W * 3);
    for (std::size_t i = 0; i < vid9.size(); ++i) vid9[i] = static_cast<std::uint8_t>((i * 29u + 7u) & 255u);
    const std::vector<float> lat9 = encode_vec(vae, vid9, T9, H, W, 0, 0, std::size_t(3) << 30, stream);
    require(lat9.size() == std::size_t(k_latent_channels) * 3 * (H / 8) * (W / 8), "T=9 tight-slice latent shape");
    require(all_finite(lat9), "T=9 encode finite");

    const std::vector<float> dec9 = decode_vec(vae, lat9, 3, H / 8, W / 8, T9, H, W, 0, 0, std::size_t(3) << 30, stream);
    require(dec9.size() == std::size_t(T9) * H * W * 3, "T=9 decode shape");
    require(all_finite(dec9), "T=9 decode finite");

    bool tiled_enc = false, tiled_dec = false;
    constexpr int HT = 80, WT = 80;
    std::vector<std::uint8_t> img_t(std::size_t(HT) * WT * 3, 128);
    const std::vector<float> lat_t = encode_vec(vae, img_t, 1, HT, WT, 64, 16, 0, stream, &tiled_enc);
    require(tiled_enc, "spatial tile encode activated");
    require(all_finite(lat_t), "spatial tile encode finite");
    const std::vector<float> dec_t = decode_vec(vae, lat_t, 1, HT / 8, WT / 8, 1, HT, WT, 64, 16, 0, stream, &tiled_dec);
    require(tiled_dec, "spatial tile decode activated");
    require(all_finite(dec_t), "spatial tile decode finite");

    vae.release_vram();
  });
}

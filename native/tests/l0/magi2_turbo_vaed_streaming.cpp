#include "common/l0_harness.h"

#include "core/admission.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/magi2/decode.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/turbo_vaed.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace wv = tela::wan_vae;
using tela::test::l0::DeviceArray;
using tela::test::l0::GpuContext;
using tela::test::l0::run_gpu;
using test_gpu::VramScope;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* prefix) {
    std::random_device rd;
    const std::uint64_t tag = (std::uint64_t(rd()) << 32) ^ std::uint64_t(rd());
    dir = fs::temp_directory_path() / (std::string(prefix) + "_" + std::to_string(tag));
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct StoredF32 {
  std::string name;
  std::vector<std::int64_t> shape;
  std::vector<float> vals;
};

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

fs::path write_mini_turbo_ckpt(const fs::path& dir, int first_chunk, int step_size, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> norm(0.0, 1.0);
  constexpr int z_dim = wv::k_default_z_dim;
  const std::array<int, 4> stage_out = {32, 16, 16, 16};
  const std::array<bool, 4> stage_cin = {false, true, false, false};
  const std::array<bool, 4> has_up = {true, true, true, false};
  const std::array<bool, 4> has_t = {true, true, false, false};

  std::vector<StoredF32> store;
  auto push_conv = [&](const std::string& pfx, int co, int ci, int kt, int kh, int kw, bool is_3d, double sc) {
    const std::size_t n = std::size_t(co) * ci * kt * kh * kw;
    std::vector<float> w(n);
    for (std::size_t i = 0; i < n; ++i) {
      w[i] = tela::bf16::to_f32(tela::bf16::from_f32(static_cast<float>(norm(rng) * sc)));
    }
    std::vector<float> b(static_cast<std::size_t>(co));
    for (int i = 0; i < co; ++i) b[static_cast<std::size_t>(i)] = static_cast<float>(norm(rng) * 0.02);
    const std::vector<std::int64_t> sh =
        is_3d ? std::vector<std::int64_t>{co, ci, kt, kh, kw} : std::vector<std::int64_t>{co, ci, kh, kw};
    store.push_back({pfx + ".weight", sh, std::move(w)});
    store.push_back({pfx + ".bias", {co}, std::move(b)});
  };
  auto push_res = [&](const std::string& pfx, int ic, int oc) {
    push_conv(pfx + ".conv1.conv", oc, ic, 3, 3, 3, true, 0.025);
    push_conv(pfx + ".conv2.conv", oc, oc, 3, 3, 3, true, 0.015);
    if (ic != oc) push_conv(pfx + ".conv_shortcut.conv", oc, ic, 1, 1, 1, true, 0.05);
  };

  push_conv("decoder.conv_in.conv", stage_out[0], z_dim, 3, 3, 3, true, 0.025);
  push_res("decoder.mid_block.resnets.0", stage_out[0], stage_out[0]);
  int prev_c = stage_out[0];
  for (int s = 0; s < 4; ++s) {
    const auto su = static_cast<std::size_t>(s);
    const std::string sp = "decoder.up_blocks." + std::to_string(s) + ".";
    const int oc = stage_out[su];
    if (stage_cin[su]) push_res(sp + "conv_in", prev_c, oc);
    if (has_up[su]) {
      push_conv(sp + "upsamplers.0.resample.1", oc, oc, 1, 3, 3, false, 0.02);
      if (has_t[su]) push_conv(sp + "upsamplers.0.time_conv.conv", oc * 2, oc, 3, 1, 1, true, 0.025);
    }
    push_res(sp + "resnets.0", oc, oc);
    prev_c = oc;
  }
  push_conv("decoder.conv_out.conv", wv::k_patch_channels, prev_c, 3, 3, 3, true, 0.025);

  std::vector<std::pair<std::string, tela::TensorView>> views;
  views.reserve(store.size());
  for (const StoredF32& t : store) {
    views.push_back({t.name, tela::TensorView{tela::Dtype::f32, t.shape,
                                              reinterpret_cast<const std::byte*>(t.vals.data()),
                                              t.vals.size() * sizeof(float), 0}});
  }
  const fs::path ckpt_path = dir / "turbo_vaed.safetensors";
  tela::write_safetensors(ckpt_path, views);
  const nlohmann::json cfg_json = {
      {"first_chunk_size", first_chunk},
      {"step_size", step_size},
      {"resnet_norm_eps", 1e-6},
      {"decoder_causal", false},
      {"use_unpatchify", true},
  };
  {
    std::ofstream f(dir / "config.json");
    f << cfg_json.dump(2);
  }
  return ckpt_path;
}

std::vector<float> make_latent(int z_dim, int lat_t, int lat_h, int lat_w) {
  std::vector<float> out(std::size_t(z_dim) * lat_t * lat_h * lat_w);
  for (int c = 0; c < z_dim; ++c) {
    for (int t = 0; t < lat_t; ++t) {
      for (int h = 0; h < lat_h; ++h) {
        for (int w = 0; w < lat_w; ++w) {
          const float v = 0.6f * std::sin(0.37f * float(t) + 0.21f * float(c) + 0.13f * float(h)) +
                          0.4f * std::cos(0.29f * float(w) - 0.17f * float(t));
          out[((std::size_t(c) * lat_t + t) * lat_h + h) * lat_w + w] =
              tela::bf16::to_f32(tela::bf16::from_f32(v));
        }
      }
    }
  }
  return out;
}

void verify_bit_exact_and_bounds(const GpuContext& ctx, const tela::magi2::TurboVAED& vae, int lat_h, int lat_w,
                                 int tile_px) {
  constexpr int z_dim = wv::k_default_z_dim;
  const int full_h = lat_h * vae.config().spatial_compression_ratio;
  const int full_w = lat_w * vae.config().spatial_compression_ratio;
  const std::size_t frame_elems = std::size_t(3) * full_h * full_w;
  const std::size_t stream_ws = vae.streaming_scratch_bytes(lat_h, lat_w, tile_px);

  for (int lat_t : {1, 5, 9, 17, 33}) {
    const std::size_t exact_ws = vae.scratch_bytes(lat_t, lat_h, lat_w, tile_px);
    TELA_TEST_CHECK(stream_ws >= exact_ws);
  }

  for (int lat_t : {5, 9, 17, 33}) {
    const int out_t = tela::magi2::TurboVAED::output_frames(lat_t);
    const auto h_lat = make_latent(z_dim, lat_t, lat_h, lat_w);
    auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
    d_lat.upload(h_lat);

    tela::Arena arena_dec;
    arena_dec.resize(vae.scratch_bytes(lat_t, lat_h, lat_w, tile_px));
    auto d_ref = DeviceArray<float>::guarded(std::size_t(out_t) * frame_elems, 4096);
    d_ref.poison_nan();
    auto c_dec = tela::nn::Ctx::over(arena_dec.at(0), arena_dec.capacity(), ctx.stream.get());
    vae.decode(c_dec, d_lat.get(), lat_t, lat_h, lat_w, d_ref.get(), ctx.stream.get(), tile_px);
    ctx.sync();
    d_ref.check_guards("stream.ref");
    const auto h_ref = d_ref.download();

    tela::Arena arena_str;
    arena_str.resize(stream_ws);
    std::vector<float> h_str(std::size_t(out_t) * frame_elems, -999.0f);
    std::vector<float> chunk_tmp;
    int seen_frames = 0;
    int chunk_count = 0;
    auto on_chunk = [&](const tela::magi2::DecodeChunk& ch) {
      TELA_TEST_EQ(ch.frame_begin, seen_frames);
      TELA_TEST_CHECK(ch.frame_count > 0 && ch.frame_begin + ch.frame_count <= out_t);
      TELA_TEST_CHECK(ch.rgb_tchw_dev != nullptr);
      const std::size_t elems = std::size_t(ch.frame_count) * frame_elems;
      chunk_tmp.resize(elems);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tmp.data(), ch.rgb_tchw_dev, elems * sizeof(float), cudaMemcpyDeviceToHost,
                                 ctx.stream.get()));
      ctx.sync();
      std::memcpy(h_str.data() + std::size_t(ch.frame_begin) * frame_elems, chunk_tmp.data(), elems * sizeof(float));
      seen_frames += ch.frame_count;
      ++chunk_count;
    };
    auto c_str = tela::nn::Ctx::over(arena_str.at(0), arena_str.capacity(), ctx.stream.get());
    vae.decode_streaming(c_str, d_lat.get(), lat_t, lat_h, lat_w, on_chunk, ctx.stream.get(), tile_px);
    ctx.sync();
    d_lat.check_guards("stream.lat");

    TELA_TEST_EQ(seen_frames, out_t);
    TELA_TEST_CHECK(chunk_count >= 1);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < h_ref.size(); ++i) {
      max_abs = std::max(max_abs, std::abs(double(h_ref[i]) - double(h_str[i])));
    }
    TELA_TEST_EQ(max_abs, 0.0);
    TELA_TEST_EQ(std::memcmp(h_ref.data(), h_str.data(), h_ref.size() * sizeof(float)), 0);
    std::printf("turbo_vaed_streaming parity (first=%d step=%d tile=%d T=%2d -> %3d frames, %2d chunks): max_abs=0.0 bit-exact\n",
                vae.config().first_chunk_size, vae.config().step_size, tile_px, lat_t, out_t, chunk_count);
  }
}

void test_turbo_vaed_streaming_lifecycle(const GpuContext& ctx) {
  constexpr int z_dim = wv::k_default_z_dim;
  TempDir tmp_prod("tela_turbo_stream_prod");
  TempDir tmp_mini("tela_turbo_stream_mini");
  const fs::path prod_ckpt = write_mini_turbo_ckpt(tmp_prod.dir, 7, 7, 0x57EA1001ULL);
  const fs::path mini_ckpt = write_mini_turbo_ckpt(tmp_mini.dir, 2, 2, 0x57EA1002ULL);

  {
    auto warm = tela::magi2::TurboVAED::load(mini_ckpt, ctx.stream.get());
    tela::Arena a;
    a.resize(warm->streaming_scratch_bytes(8, 8, 0));
    auto d_lat = DeviceArray<float>::guarded(std::size_t(z_dim) * 8u * 8u, 4096);
    d_lat.upload(std::vector<float>(std::size_t(z_dim) * 8u * 8u, 0.05f));
    auto noop = [&](const tela::magi2::DecodeChunk&) {};
    auto c = tela::nn::Ctx::over(a.at(0), a.capacity(), ctx.stream.get());
    warm->decode_streaming(c, d_lat.get(), 1, 8, 8, noop, ctx.stream.get(), 0);
    ctx.sync();
    warm->free_vram(ctx.stream.get());
  }

  const std::size_t owned0 = ledger_device_owned_bytes();
  VramScope vram_all;

  {
    auto vae_prod = tela::magi2::TurboVAED::load(prod_ckpt, ctx.stream.get());
    verify_bit_exact_and_bounds(ctx, *vae_prod, 8, 8, 0);
    verify_bit_exact_and_bounds(ctx, *vae_prod, 16, 16, 160);

    {
      constexpr int lat_t = 9;
      constexpr int lat_h = 8;
      constexpr int lat_w = 8;
      constexpr int tail = 3;
      const int out_t = tela::magi2::TurboVAED::output_frames(lat_t);
      const int full_h = lat_h * vae_prod->config().spatial_compression_ratio;
      const int full_w = lat_w * vae_prod->config().spatial_compression_ratio;
      const std::size_t hw = std::size_t(full_h) * full_w;
      const auto h_lat = make_latent(z_dim, lat_t, lat_h, lat_w);
      auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
      d_lat.upload(h_lat);

      tela::Arena codec_arena;
      tela::PinnedUploader stage("test_turbo_stream_decode");
      const auto vid = tela::models::magi2::decode::video_latent(*vae_prod, d_lat.get(), lat_t, lat_h, lat_w, tail,
                                                                  codec_arena, stage, ctx.stream.get());
      TELA_TEST_EQ(vid.frame_count, out_t + tail);
      TELA_TEST_EQ(vid.height, full_h);
      TELA_TEST_EQ(vid.width, full_w);

      tela::Arena ref_arena;
      ref_arena.resize(vae_prod->scratch_bytes(lat_t, lat_h, lat_w, 0));
      auto d_ref = DeviceArray<float>::guarded(std::size_t(out_t) * 3u * hw, 4096);
      auto cr = tela::nn::Ctx::over(ref_arena.at(0), ref_arena.capacity(), ctx.stream.get());
      vae_prod->decode(cr, d_lat.get(), lat_t, lat_h, lat_w, d_ref.get(), ctx.stream.get(), 0);
      ctx.sync();
      const auto h_ref = d_ref.download();
      std::vector<std::uint8_t> ref_rgb(std::size_t(out_t + tail) * hw * 3u);
      for (int f = 0; f < out_t; ++f) {
        const float* src = h_ref.data() + std::size_t(f) * 3u * hw;
        std::uint8_t* dst = ref_rgb.data() + std::size_t(f) * hw * 3u;
        for (std::size_t i = 0; i < hw; ++i) {
          for (int c = 0; c < 3; ++c) {
            const float v = std::clamp(src[std::size_t(c) * hw + i] * 0.5f + 0.5f, 0.0f, 1.0f);
            dst[i * 3u + std::size_t(c)] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
          }
        }
      }
      for (int extra = 0; extra < tail; ++extra) {
        std::memcpy(ref_rgb.data() + std::size_t(out_t + extra) * hw * 3u,
                    ref_rgb.data() + std::size_t(out_t - 1) * hw * 3u, hw * 3u);
      }
      TELA_TEST_EQ(std::memcmp(vid.frames.data(), ref_rgb.data(), ref_rgb.size()), 0);
      codec_arena.release();
    }

    {
      constexpr int lat_h = 8;
      constexpr int lat_w = 8;
      const std::size_t s17 = vae_prod->scratch_bytes(17, lat_h, lat_w, 0);
      const std::size_t s33 = vae_prod->scratch_bytes(33, lat_h, lat_w, 0);
      const std::size_t stream_s = vae_prod->streaming_scratch_bytes(lat_h, lat_w, 0);
      TELA_TEST_EQ(s17, stream_s);
      TELA_TEST_EQ(s33, stream_s);

      auto measure_peak_vram = [&](int lat_t) -> std::pair<std::size_t, std::size_t> {
        const auto h_lat = make_latent(z_dim, lat_t, lat_h, lat_w);
        auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
        d_lat.upload(h_lat);
        ctx.sync();
        const std::size_t owned_base = ledger_device_owned_bytes();
        std::size_t free_before = 0, total_mem = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));

        tela::Arena arena;
        arena.resize(stream_s);
        std::size_t peak_owned = 0;
        std::size_t peak_used = 0;
        auto on_chunk = [&](const tela::magi2::DecodeChunk&) {
          const std::size_t owned_now = ledger_device_owned_bytes();
          if (owned_now > owned_base) peak_owned = std::max(peak_owned, owned_now - owned_base);
          std::size_t free_now = 0, tot = 0;
          CUDA_CHECK(cudaMemGetInfo(&free_now, &tot));
          if (free_before > free_now) peak_used = std::max(peak_used, free_before - free_now);
        };
        auto c = tela::nn::Ctx::over(arena.at(0), arena.capacity(), ctx.stream.get());
        vae_prod->decode_streaming(c, d_lat.get(), lat_t, lat_h, lat_w, on_chunk, ctx.stream.get(), 0);
        ctx.sync();
        return {peak_owned, peak_used};
      };
      const auto [owned17, peak17] = measure_peak_vram(17);
      const auto [owned33, peak33] = measure_peak_vram(33);
      const std::size_t delta = peak33 > peak17 ? (peak33 - peak17) : (peak17 - peak33);
      std::printf(
          "turbo_vaed_streaming O(1) VRAM: scratch(17)=%zu scratch(33)=%zu owned17=%zu owned33=%zu peak17=%zu peak33=%zu delta=%zu B\n",
          s17, s33, owned17, owned33, peak17, peak33, delta);
      TELA_TEST_EQ(owned17, owned33);
      TELA_TEST_CHECK(delta <= (std::size_t(4) << 20));
    }

    {
      VramScope vram_throw;
      const std::size_t owned_before_throw = ledger_device_owned_bytes();
      constexpr int lat_t = 17;
      constexpr int lat_h = 8;
      constexpr int lat_w = 8;
      const auto h_lat = make_latent(z_dim, lat_t, lat_h, lat_w);
      auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
      d_lat.upload(h_lat);

      bool caught = false;
      int seen_chunks = 0;
      try {
        tela::Arena arena;
        arena.resize(vae_prod->streaming_scratch_bytes(lat_h, lat_w, 0));
        auto throwing_cb = [&](const tela::magi2::DecodeChunk&) {
          const int idx = seen_chunks++;
          if (idx == 1) throw std::runtime_error("injected_chunk1_abort");
        };
        auto c = tela::nn::Ctx::over(arena.at(0), arena.capacity(), ctx.stream.get());
        vae_prod->decode_streaming(c, d_lat.get(), lat_t, lat_h, lat_w, throwing_cb, ctx.stream.get(), 0);
      } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "injected_chunk1_abort");
      }
      ctx.sync();
      TELA_TEST_CHECK(caught);
      TELA_TEST_EQ(seen_chunks, 2);
      d_lat = DeviceArray<float>{};
      vram_throw.check_clean("turbo_vaed_streaming_throw_unwind");
      TELA_TEST_EQ(ledger_device_owned_bytes(), owned_before_throw);
      std::printf("turbo_vaed_streaming throw-unwind: caught on chunk 1, 0 B VRAM leak\n");
    }

    vae_prod->free_vram(ctx.stream.get());
  }

  {
    auto vae_mini = tela::magi2::TurboVAED::load(mini_ckpt, ctx.stream.get());
    verify_bit_exact_and_bounds(ctx, *vae_mini, 16, 16, 160);
    vae_mini->free_vram(ctx.stream.get());
  }

  vram_all.check_clean("turbo_vaed_streaming_lifecycle");
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
  tela::cuda::memory_ledger().verify();
  TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
  std::printf("turbo_vaed_streaming lifecycle: 0 B leaked, ledger healthy\n");
}

void test_f32_tchw_to_u8_thwc(const GpuContext& ctx) {
  auto cpu_ref = [](const std::vector<float>& src, int frames, int h, int w) -> std::vector<std::uint8_t> {
    const std::size_t hw = std::size_t(h) * std::size_t(w);
    std::vector<std::uint8_t> out(std::size_t(frames) * hw * 3u);
    for (int f = 0; f < frames; ++f) {
      const float* sf = src.data() + std::size_t(f) * 3u * hw;
      std::uint8_t* df = out.data() + std::size_t(f) * 3u * hw;
      for (std::size_t p = 0; p < hw; ++p) {
        for (int c = 0; c < 3; ++c) {
          const float raw = sf[std::size_t(c) * hw + p];
          const float u = std::isnan(raw) ? 0.0f : std::clamp(raw * 0.5f + 0.5f, 0.0f, 1.0f);
          df[p * 3u + std::size_t(c)] = static_cast<std::uint8_t>(std::lround(u * 255.0f));
        }
      }
    }
    return out;
  };

  const std::array<float, 16> edges = {
      -2.0f,
      -1.5f,
      -1.0f,
      -0.5f,
      0.0f,
      0.5f,
      1.0f,
      1.5f,
      2.0f,
      2.0f * (0.5f / 255.0f) - 1.0f,
      2.0f * (1.5f / 255.0f) - 1.0f,
      2.0f * (2.5f / 255.0f) - 1.0f,
      2.0f * (254.5f / 255.0f) - 1.0f,
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };

  struct Case {
    int frames;
    int h;
    int w;
  };
  const std::array<Case, 3> cases = {{{3, 16, 24}, {5, 7, 5}, {2, 13, 11}}};
  for (const Case& tc : cases) {
    const std::size_t n = std::size_t(tc.frames) * 3u * std::size_t(tc.h) * std::size_t(tc.w);
    std::vector<float> h_src(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (i < edges.size()) {
        h_src[i] = edges[i];
      } else {
        const float t = static_cast<float>(i % 1021u) / 1020.0f;
        h_src[i] = -2.0f + 4.0f * t;
      }
    }
    auto d_src = DeviceArray<float>::guarded(n, 4096);
    auto d_dst = DeviceArray<std::uint8_t>::guarded(n, 4096);
    d_src.upload(h_src);
    d_dst.poison(0xCD);
    tela::magi2::ops::f32_tchw_to_u8_thwc(d_src.get(), d_dst.get(), tc.frames, tc.h, tc.w, ctx.stream.get());
    ctx.sync();
    d_src.check_guards("f32_to_u8.src");
    d_dst.check_guards("f32_to_u8.dst");
    const std::vector<std::uint8_t> got = d_dst.download();
    const std::vector<std::uint8_t> ref = cpu_ref(h_src, tc.frames, tc.h, tc.w);
    TELA_TEST_EQ(std::memcmp(got.data(), ref.data(), n), 0);
  }

  // Zero-frame no-op and overlap fail-closed checks.
  tela::magi2::ops::f32_tchw_to_u8_thwc(nullptr, nullptr, 0, 8, 8, ctx.stream.get());
  auto d_buf = DeviceArray<float>::guarded(64u * 3u, 4096);
  bool threw_overlap = false;
  try {
    tela::magi2::ops::f32_tchw_to_u8_thwc(d_buf.get(), reinterpret_cast<std::uint8_t*>(d_buf.get()), 1, 8, 8,
                                          ctx.stream.get());
  } catch (const std::exception&) {
    threw_overlap = true;
  }
  TELA_TEST_CHECK(threw_overlap);
  std::printf("f32_tchw_to_u8_thwc parity (vec4 + odd scalar + edges/NaN/overlap): bit-exact PASS\n");
}

}  // namespace

int main() {
  return run_gpu("magi2_turbo_vaed_streaming", [] {
    GpuContext ctx;
    test_f32_tchw_to_u8_thwc(ctx);
    test_turbo_vaed_streaming_lifecycle(ctx);
  });
}

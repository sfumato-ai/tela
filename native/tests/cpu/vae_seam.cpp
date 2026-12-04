#include "check.h"
#include "vae_seam_metric.h"
#include "models/common/fit.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace h3;

float tile_pixel(int ti, int tj, int y, int x, int c, int H, int W, float amp = 6.f) {
  const float base = 128.f + 35.f * (float(y) / float(H)) + 25.f * (float(x) / float(W)) +
                     40.f * std::sin(0.11f * float(x + c * 7)) * std::cos(0.09f * float(y + c * 5));
  const float bias = ((ti + tj) & 1) ? amp : -amp;
  return std::clamp(base + bias, 0.f, 255.f);
}

std::vector<std::uint8_t> render_reference(int H, int W) {
  std::vector<std::uint8_t> out(std::size_t(H) * W * 3, 0);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int c = 0; c < 3; ++c)
        out[(std::size_t(y) * W + x) * 3 + c] = static_cast<std::uint8_t>(std::lround(tile_pixel(0, 0, y, x, c, H, W, 0.f)));
  return out;
}

std::vector<std::uint8_t> stitch_voronoi(int H, int W) {
  const auto ty = vae::split_tiles(H, 32);
  const auto tx = vae::split_tiles(W, 32);
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  std::vector<std::uint8_t> out(std::size_t(H) * W * 3, 0);
  auto owner = [](const vae::Tiles& t, int n, int patch_idx) {
    int best = 0;
    float best_w = -1.f;
    for (int i = 0; i < n; ++i) {
      const int s0 = t.start[i] / 16, len = t.length[i] / 16;
      if (patch_idx < s0 || patch_idx >= s0 + len) continue;
      const int u = patch_idx - s0;
      const int ov_prev = i > 0 ? t.overlap[i - 1] / 16 : 0;
      const int ov_next = i < n - 1 ? t.overlap[i] / 16 : 0;
      float w = 1.f;
      if (i > 0 && u < ov_prev) w *= (float(u) + 0.5f) / float(ov_prev);
      if (i < n - 1 && u >= len - ov_next) w *= (float(len - 1 - u) + 0.5f) / float(ov_next);
      if (w > best_w) { best_w = w; best = i; }
    }
    return best;
  };
  for (int y = 0; y < H; ++y) {
    const int ti = owner(ty, ny, y / 16);
    for (int x = 0; x < W; ++x) {
      const int tj = owner(tx, nx, x / 16);
      for (int c = 0; c < 3; ++c)
        out[(std::size_t(y) * W + x) * 3 + c] = static_cast<std::uint8_t>(std::lround(tile_pixel(ti, tj, y, x, c, H, W)));
    }
  }
  return out;
}

std::vector<std::uint8_t> stitch_feathered_2d(int H, int W) {
  const auto ty = vae::split_tiles(H, 32);
  const auto tx = vae::split_tiles(W, 32);
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  const int th = ty.length[0], tw = tx.length[0];
  std::vector<float> canvas(std::size_t(3) * H * W, 0.f);
  const int max_oy = ty.overlap.empty() ? 1 : *std::max_element(ty.overlap.begin(), ty.overlap.end());
  const int max_ox = tx.overlap.empty() ? 1 : *std::max_element(tx.overlap.begin(), tx.overlap.end());
  std::vector<float> strip(std::size_t(3) * max_oy * W, 0.f);
  std::vector<float> new_strip(std::size_t(3) * max_oy * W, 0.f);
  std::vector<float> left(std::size_t(3) * th * max_ox, 0.f);
  std::vector<float> tile(std::size_t(3) * th * tw, 0.f);

  int out_y = 0;
  for (int i = 0; i < ny; ++i) {
    int out_x = 0;
    const int oy_prev = i > 0 ? ty.overlap[i - 1] : 0;
    const int oy_next = i < ny - 1 ? ty.overlap[i] : 0;
    const int keep_h = th - oy_next;
    for (int j = 0; j < nx; ++j) {
      const int ox_prev = j > 0 ? tx.overlap[j - 1] : 0;
      const int ox_next = j < nx - 1 ? tx.overlap[j] : 0;
      const int keep_w = tw - ox_next;
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < th; ++y)
          for (int x = 0; x < tw; ++x)
            tile[(std::size_t(c) * th + y) * tw + x] = tile_pixel(i, j, ty.start[i] + y, tx.start[j] + x, c, H, W);
      if (i > 0) {
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < oy_prev; ++y) {
            const float wb = float(y) / float(oy_prev), wa = 1.f - wb;
            for (int x = 0; x < tw; ++x) {
              float& dst = tile[(std::size_t(c) * th + y) * tw + x];
              dst = strip[(std::size_t(c) * oy_prev + y) * W + tx.start[j] + x] * wa + dst * wb;
            }
          }
      }
      if (j > 0) {
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < th; ++y)
            for (int x = 0; x < ox_prev; ++x) {
              const float wb = float(x) / float(ox_prev), wa = 1.f - wb;
              float& dst = tile[(std::size_t(c) * th + y) * tw + x];
              dst = left[(std::size_t(c) * th + y) * ox_prev + x] * wa + dst * wb;
            }
      }
      if (j < nx - 1) {
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < th; ++y)
            for (int x = 0; x < ox_next; ++x)
              left[(std::size_t(c) * th + y) * ox_next + x] = tile[(std::size_t(c) * th + y) * tw + keep_w + x];
      }
      if (i < ny - 1) {
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < oy_next; ++y)
            for (int x = 0; x < keep_w; ++x)
              new_strip[(std::size_t(c) * oy_next + y) * W + out_x + x] = tile[(std::size_t(c) * th + keep_h + y) * tw + x];
      }
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < keep_h; ++y)
          for (int x = 0; x < keep_w; ++x)
            canvas[(std::size_t(c) * H + out_y + y) * W + out_x + x] = tile[(std::size_t(c) * th + y) * tw + x];
      out_x += keep_w;
    }
    std::swap(strip, new_strip);
    out_y += keep_h;
  }

  std::vector<std::uint8_t> out(std::size_t(H) * W * 3, 0);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x)
      for (int c = 0; c < 3; ++c)
        out[(std::size_t(y) * W + x) * 3 + c] = static_cast<std::uint8_t>(std::lround(canvas[(std::size_t(c) * H + y) * W + x]));
  return out;
}

}  // namespace

int main() {
  return check::run("vae_seam", [] {
    for (const auto& [H, W, tag] : std::vector<std::tuple<int, int, const char*>>{{1312, 736, "c092"}, {960, 544, "c05"}}) {
      const auto ref = render_reference(H, W);
      const auto vor = stitch_voronoi(H, W);
      const auto fth = stitch_feathered_2d(H, W);
      const double ref_ratio = h3::test::seam_grad_ratio(ref.data(), 1, H, W, 1);
      const double vor_ratio = h3::test::seam_grad_ratio(vor.data(), 1, H, W, 1);
      const double fth_ratio = h3::test::seam_grad_ratio(fth.data(), 1, H, W, 1);
      std::printf("%s (%dx%d): ref_seam=%.3f voronoi_seam=%.3f feathered_2d_seam=%.3f\n",
                  tag, W, H, ref_ratio, vor_ratio, fth_ratio);
      check::require(vor_ratio > ref_ratio + 1.0, std::string(tag) + ": Voronoi seam metric failed to flag hard tile seam");
      check::require(fth_ratio <= ref_ratio + 0.08, std::string(tag) + ": 2D feathered blend left tile boundary discontinuity");
    }

    for (const auto& [prec, tag] :
         std::vector<std::pair<vae::DecodePrecision, const char*>>{{vae::DecodePrecision::int8, "int8"},
                                                                   {vae::DecodePrecision::int4, "int4"}}) {
      const std::size_t def_3s = vae::Decoder::scratch_bytes(22, 82, 46, prec, 0);
      const std::size_t def_60s = vae::Decoder::scratch_bytes(360, 82, 46, prec, 0);
      const std::size_t low_3s = vae::Decoder::scratch_bytes(22, 82, 46, prec, std::size_t(1024) << 20);
      const std::size_t low_60s = vae::Decoder::scratch_bytes(360, 82, 46, prec, std::size_t(1024) << 20);
      const std::size_t tight_3s = vae::Decoder::scratch_bytes(22, 82, 46, prec, std::size_t(600) << 20);
      std::printf("scratch [%s] c092: default=%.1f MiB (60s=%.1f) 1GiB=%.1f MiB 600MiB=%.1f MiB\n",
                  tag, double(def_3s) / 1048576.0, double(def_60s) / 1048576.0,
                  double(low_3s) / 1048576.0, double(tight_3s) / 1048576.0);
      check::require(def_60s == def_3s, std::string(tag) + ": default decode scratch grew with video length");
      check::require(low_60s == low_3s, std::string(tag) + ": 1 GiB decode scratch grew with video length");
      check::require(low_3s <= (std::size_t(800) << 20), std::string(tag) + ": 1 GiB budget exceeded 800 MiB");
      check::require(tight_3s <= (std::size_t(600) << 20), std::string(tag) + ": 600 MiB budget exceeded 600 MiB");
    }
  });
}

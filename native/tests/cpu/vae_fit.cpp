#include "check.h"
// vae::fit_guide and fit_sheet give the reference's bytes: crush's first 8 guide frames through ImageScale "area" and the
// H3 node's Lanczos, and the sheet through the Lanczos, made by the reference's own code (native/tools/capture/vae_fit_golden.py, branch
// r3vae) into $H3_DATA/r3vae/fit.
#include "models/h3/video_vae.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::filesystem::path data() {
  const std::filesystem::path root = check::data_root();
  return root.empty() ? std::filesystem::path{} : (root / "r3vae" / "fit");
}

std::vector<std::uint8_t> load(const std::string& name) {
  std::ifstream f(data() / name, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

bool same(const char* what, const std::vector<std::uint8_t>& ours, const std::vector<std::uint8_t>& ref) {
  std::size_t differ = ours.size() == ref.size() ? 0 : ref.size();
  for (std::size_t i = 0; i < ref.size() && i < ours.size(); ++i) differ += ours[i] != ref[i];
  std::printf("%s: %zu of %zu bytes differ\n", what, differ, ref.size());
  return differ == 0;
}

bool check_fit_cover() {
  constexpr int w_in = 160, h_in = 80, w_out = 64, h_out = 64;
  std::vector<std::uint8_t> wide(std::size_t(h_in) * w_in * 3, 0);
  for (int y = 0; y < h_in; ++y)
    for (int x = 40; x < 120; ++x) {
      wide[(std::size_t(y) * w_in + x) * 3 + 0] = 200;
      wide[(std::size_t(y) * w_in + x) * 3 + 1] = 100;
      wide[(std::size_t(y) * w_in + x) * 3 + 2] = 50;
    }
  const auto wide_out = h3::vae::fit_cover(wide.data(), w_in, h_in, w_out, h_out);
  for (std::size_t i = 0; i < std::size_t(h_out) * w_out; ++i) {
    if (wide_out[i * 3 + 0] != 200 || wide_out[i * 3 + 1] != 100 || wide_out[i * 3 + 2] != 50) {
      std::printf("fit_cover wide crop leaked border pixel at %zu\n", i);
      return false;
    }
  }

  constexpr int tw = 80, th = 160;
  std::vector<std::uint8_t> tall(std::size_t(th) * tw * 3, 0);
  for (int y = 40; y < 120; ++y)
    for (int x = 0; x < tw; ++x) {
      tall[(std::size_t(y) * tw + x) * 3 + 0] = 30;
      tall[(std::size_t(y) * tw + x) * 3 + 1] = 180;
      tall[(std::size_t(y) * tw + x) * 3 + 2] = 90;
    }
  const auto tall_out = h3::vae::fit_cover(tall.data(), tw, th, w_out, h_out);
  for (std::size_t i = 0; i < std::size_t(h_out) * w_out; ++i) {
    if (tall_out[i * 3 + 0] != 30 || tall_out[i * 3 + 1] != 180 || tall_out[i * 3 + 2] != 90) {
      std::printf("fit_cover tall crop leaked border pixel at %zu\n", i);
      return false;
    }
  }
  const auto eq_cover = h3::vae::fit_cover(tall_out.data(), w_out, h_out, w_out, h_out);
  const auto eq_sheet = h3::vae::fit_sheet(tall_out.data(), w_out, h_out, w_out, h_out);
  if (eq_cover != eq_sheet) {
    std::printf("fit_cover equal aspect differed from fit_sheet\n");
    return false;
  }
  std::vector<std::uint8_t> multi_in;
  std::vector<std::uint8_t> multi_want;
  for (int f = 0; f < 4; ++f) {
    std::vector<std::uint8_t> frame = wide;
    for (std::uint8_t& px : frame) px = std::uint8_t((int(px) + f * 7) % 256);
    multi_in.insert(multi_in.end(), frame.begin(), frame.end());
    const auto want_f = h3::vae::fit_cover(frame.data(), w_in, h_in, w_out, h_out);
    multi_want.insert(multi_want.end(), want_f.begin(), want_f.end());
  }
  if (h3::vae::fit_guide_cover(multi_in.data(), 4, w_in, h_in, w_out, h_out) != multi_want) {
    std::printf("fit_guide_cover differed from per-frame fit_cover\n");
    return false;
  }
  std::printf("fit_cover & fit_guide_cover: wide, tall, equal-aspect, and multi-frame bit-exact ok\n");
  return true;
}

}  // namespace

int main() {
  if (!check_fit_cover()) return 1;
  if (!std::filesystem::exists(data() / "guide_fit.u8")) {
    std::printf("missing %s\n", data().string().c_str());
    return 77;
  }
  const auto guide = load("guide_in.u8"), sheet = load("sheet_in.u8");
  bool ok = same("guide feed (area)", h3::vae::fit_guide(guide.data(), 8, 720, 1280, 368, 656, 368, 656), load("guide_fed.u8"));
  ok &= same("guide canvas (area, Lanczos)", h3::vae::fit_guide(guide.data(), 8, 720, 1280, 368, 656, 384, 640), load("guide_fit.u8"));
  ok &= same("sheet canvas (Lanczos)", h3::vae::fit_sheet(sheet.data(), 2836, 3544, 864, 1088), load("sheet_fit.u8"));
  return ok ? 0 : 1;
}

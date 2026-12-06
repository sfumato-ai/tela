#include "check.h"
#include "models/h3/video_vae.h"

#include <cstddef>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace h3;

int main() {
  return check::run("vae_seam", [] {
    for (const auto& [prec, tag] :
         std::vector<std::pair<vae::DecodePrecision, const char*>>{{vae::DecodePrecision::int8, "int8"},
                                                                   {vae::DecodePrecision::int8_bf16, "int8:bf16"},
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

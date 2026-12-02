#include "check.h"
// CPU unit test for HSVDQuant W4A4 v3 (group=256, rank=32) invariants: weight_bytes, coded_bytes, and SHA-256 cache key.
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

std::filesystem::path write_tmp(const std::filesystem::path& dir, const std::string& name, const std::string& content) {
  const auto p = dir / name;
  std::ofstream f(p, std::ios::binary);
  f.write(content.data(), static_cast<std::streamsize>(content.size()));
  return p;
}

}  // namespace

int main() {
  using namespace h3::linear;
  // 1. Default HSVDQuant v3 constants & upper-bound coded_bytes
  require(h3::linear::int4::default_group_size == 256, "default_group_size must be 256");
  require(h3::linear::int4::default_rank == 32, "default_rank must be 32");
  require(h3::linear::int4::max_rank == 64, "max_rank must be 64");

  // 2. Weight bytes shrink monotonically with larger group_size & smaller rank
  const std::size_t wb_g128_r64 = h3::linear::int4::weight_bytes(21504, 5376, 64, 128);
  const std::size_t wb_g256_r32 = h3::linear::int4::weight_bytes(21504, 5376, 32, 256);
  require(wb_g256_r32 < wb_g128_r64, "g=256 r=32 weight_bytes must be smaller than g=128 r=64");
  require(weight_bytes(Format::int4, 21504, 5376) == wb_g256_r32, "weight_bytes(int4) must use default g=256 r=32");

  // 3. Default coded_bytes(Format::int4) must cover legacy g=64/128 r=64 AND new g=256 r=32
  const std::size_t cb_default = coded_bytes(Format::int4, Input::plain, 30310, 5376);
  require(cb_default >= h3::linear::int4::coded_bytes(Input::plain, 30310, 5376, 64, 64), "coded_bytes upper bound covers r=64 g=64");
  require(cb_default >= h3::linear::int4::coded_bytes(Input::plain, 30310, 5376, 32, 256), "coded_bytes upper bound covers r=32 g=256");

  // 4. Cache key determinism, LoRA fold-order & content sensitivity, and version isolation from v2_g128
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / ("h3_test_hsvd_" + std::to_string(h3::os::process_id()));
  std::filesystem::create_directories(tmp_dir / "d1");
  std::filesystem::create_directories(tmp_dir / "d2");
  try {
    const auto ckpt = write_tmp(tmp_dir, "base.safetensors", "dummy-checkpoint-payload-0123456789");
    const auto scales = write_tmp(tmp_dir, "scales.safetensors", "dummy-act-scales-payload-9876543210");
    const auto l1 = write_tmp(tmp_dir / "d1", "same.safetensors", "lora-payload-alpha-0123456789");
    const auto l2 = write_tmp(tmp_dir / "d2", "same.safetensors", "lora-payload-bravo-0123456789");
    h3::linear::int4::CacheKeyInputs a{.checkpoint = ckpt,
                           .fold_loras = {{"b.safetensors", 1.5f, 100}, {"a.safetensors", 1.0f, 50}},
                           .act_scales = scales};
    h3::linear::int4::CacheKeyInputs b{.checkpoint = ckpt,
                           .fold_loras = {{"a.safetensors", 1.0f, 50}, {"b.safetensors", 1.5f, 100}},
                           .act_scales = scales};
    h3::linear::int4::CacheKeyInputs c = b;
    c.fold_loras[0].strength = 0.5f;
    h3::linear::int4::CacheKeyInputs d1{.checkpoint = ckpt,
                            .fold_loras = {{"same.safetensors", 1.0f, 29, l1}},
                            .act_scales = scales};
    h3::linear::int4::CacheKeyInputs d2{.checkpoint = ckpt,
                            .fold_loras = {{"same.safetensors", 1.0f, 29, l2}},
                            .act_scales = scales};

    const std::string ka = h3::linear::int4::compute_cache_key(a);
    const std::string kb = h3::linear::int4::compute_cache_key(b);
    const std::string kc = h3::linear::int4::compute_cache_key(c);
    require(ka.size() == 16, "cache key must be 16 hex chars");
    require(ka != kb, "cache key must preserve non-commutative LoRA fold order");
    require(ka != kc, "cache key must change when LoRA strength changes");
    require(h3::linear::int4::compute_cache_key(d1) != h3::linear::int4::compute_cache_key(d2),
            "cache key must hash fold LoRA content when filename and size match");
    require(ka != "e38f4820c0320894", "cache key must not collide with legacy v2_g128");
    const std::string kn0 = h3::linear::int4::compute_cache_key(a, "h3_nvfp4_sq_awq_4over6_v2|hadamard=none|");
    const std::string kn16 = h3::linear::int4::compute_cache_key(a, "h3_nvfp4_sq_awq_4over6_v2|hadamard=16|");
    require(kn0.size() == 16 && kn16.size() == 16, "nvfp4 cache key must be 16 hex chars");
    require(kn0 != ka && kn0 != kn16, "nvfp4 cache keys must be distinct from w4a4 and across hadamard modes");
    require(h3::linear::int4::default_cache_path(kn0, "nvfp4").parent_path().filename() == "nvfp4",
            "nvfp4 cache path must use nvfp4 subdirectory");
  } catch (...) {
    std::filesystem::remove_all(tmp_dir);
    throw;
  }
  std::filesystem::remove_all(tmp_dir);
  std::printf("linear_int4_hsvd ok\n");
  return 0;
}

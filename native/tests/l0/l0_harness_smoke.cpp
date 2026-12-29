#include "common/l0_harness.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace {

using namespace tela::test::l0;

void test_device_array_and_guards() {
  VramScope vram;
  GpuContext ctx;
  TELA_TEST_CHECK(ctx.facts.cc > 0);
  TELA_TEST_CHECK(static_cast<bool>(ctx.stream));

  auto uninit_arr = DeviceArray<float>::uninit(32);
  TELA_TEST_EQ(uninit_arr.count(), std::size_t{32});
  TELA_TEST_EQ(uninit_arr.bytes(), std::size_t{32} * sizeof(float));

  auto zero_arr = DeviceArray<float>::zeroed(32);
  const std::vector<float> zero_host = zero_arr.download();
  for (float v : zero_host) TELA_TEST_EQ(v, 0.0f);

  Rng rng(0x12345678ULL);
  const std::vector<float> src = randn(rng, 64, 0.5);
  auto guarded_arr = DeviceArray<float>::guarded(src.size(), 512, 0xA5);
  TELA_TEST_CHECK(guarded_arr.is_guarded());
  guarded_arr.upload(src);
  guarded_arr.check_guards("l0_harness_smoke::guarded");

  const std::vector<float> dst = guarded_arr.download();
  const std::vector<double> ref = to_f64(src);
  TELA_TEST_NEAR(max_abs(dst, ref), 0.0, 0.0);
  TELA_TEST_NEAR(rel_l2(dst, ref), 0.0, 0.0);
  TELA_TEST_NEAR(cosine(dst, ref), 1.0, 1e-12);
  TELA_TEST_NEAR(rms_ratio(dst, ref), 1.0, 1e-12);

  OracleCheck checker{"roundtrip", 0.0, 0.0, 0.0};
  TELA_TEST_CHECK(checker(dst, ref));

  Fnv64 h1;
  Fnv64 h2;
  h1.add(src);
  h2.add(dst);
  TELA_TEST_EQ(h1.value(), h2.value());

  ctx.sync();
  vram.check_clean("l0_harness_smoke");
}

}  // namespace

int main() {
  return run_gpu("l0_harness_smoke", [] {
    test_device_array_and_guards();
  });
}

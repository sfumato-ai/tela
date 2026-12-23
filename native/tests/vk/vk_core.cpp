#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check_cond(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

void test_buffer_roundtrip(tela::vk::Context& ctx, tela::vk::MemoryUsage usage, const char* label) {
  constexpr std::size_t k_count = 4096;
  std::vector<std::uint32_t> src(k_count);
  for (std::size_t i = 0; i < k_count; ++i) {
    src[i] = static_cast<std::uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
  }
  std::vector<std::uint32_t> dst(k_count, 0u);

  tela::vk::Buffer buf(ctx, k_count * sizeof(std::uint32_t), usage);
  check_cond(buf.valid(), label);
  buf.upload(ctx, src.data(), src.size() * sizeof(std::uint32_t));
  buf.download(ctx, dst.data(), dst.size() * sizeof(std::uint32_t));
  check_cond(src == dst, label);

  tela::vk::Buffer copy(ctx, k_count * sizeof(std::uint32_t), tela::vk::MemoryUsage::device_local);
  copy.copy_from(ctx, buf, k_count * sizeof(std::uint32_t));
  std::fill(dst.begin(), dst.end(), 0u);
  copy.download(ctx, dst.data(), dst.size() * sizeof(std::uint32_t));
  check_cond(src == dst, label);

  copy.fill_zero(ctx);
  copy.download(ctx, dst.data(), dst.size() * sizeof(std::uint32_t));
  for (std::uint32_t v : dst) check_cond(v == 0u, "fill_zero left non-zero byte");

  tela::vk::Buffer moved = std::move(copy);
  check_cond(!copy.valid() && moved.valid(), "Buffer move semantics failed");
  moved.reset();
  check_cond(!moved.valid(), "Buffer reset failed");
}

void test_bounds_checks(tela::vk::Context& ctx) {
  tela::vk::Buffer buf(ctx, 64, tela::vk::MemoryUsage::device_local);
  std::uint32_t data[32] = {};
  bool threw = false;
  try {
    buf.upload(ctx, data, sizeof(data));
  } catch (const std::out_of_range&) {
    threw = true;
  }
  check_cond(threw, "Buffer::upload out-of-bounds must throw");

  threw = false;
  try {
    buf.download(ctx, data, sizeof(data));
  } catch (const std::out_of_range&) {
    threw = true;
  }
  check_cond(threw, "Buffer::download out-of-bounds must throw");

  threw = false;
  try {
    buf.upload(ctx, nullptr, 16);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_cond(threw, "Buffer::upload null source must throw");

  tela::vk::Buffer empty(ctx, 0, tela::vk::MemoryUsage::device_local);
  check_cond(!empty.valid() && empty.size_bytes() == 0, "0-byte Buffer must stay empty");
}

void test_negative_device_index() {
  bool threw = false;
  try {
    tela::vk::Context bad(-1);
    (void)bad;
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_cond(threw, "Context(-1) must throw");
}

void test_arena_timer_batch(tela::vk::Context& ctx) {
  tela::vk::Arena arena(ctx, 4096, tela::vk::MemoryUsage::device_local);
  check_cond(arena.capacity() == 4096, "Arena capacity mismatch");
  {
    auto scope = arena.scope();
    const auto a = arena.alloc(100);
    const auto b = arena.alloc(200);
    check_cond(a.offset == 0 && a.range == 100, "Arena first slice mismatch");
    check_cond((b.offset % arena.align_bytes()) == 0 && b.offset >= 100, "Arena alignment mismatch");
    check_cond(arena.used() > 200, "Arena used mismatch");
  }
  check_cond(arena.used() == 0, "Arena scope rewind failed");

  bool threw = false;
  try {
    (void)arena.alloc(8192);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check_cond(threw, "Arena overflow must throw");

  tela::vk::Timer timer(ctx);
  {
    tela::vk::Batch batch(ctx, &timer);
    batch.barrier();
    batch.submit();
  }
  if (timer.valid()) {
    const double ms = timer.elapsed_ms();
    check_cond(ms >= 0.0, "Timer elapsed_ms must be non-negative");
  }

  // Test batched uploads + coalesced raw copies + fill_zero on Batch.
  std::vector<std::uint32_t> a_host(256), b_host(256);
  for (std::size_t i = 0; i < 256; ++i) {
    a_host[i] = static_cast<std::uint32_t>(i * 17u + 3u);
    b_host[i] = static_cast<std::uint32_t>(i * 31u + 9u);
  }
  tela::vk::Buffer ba(ctx, 256 * sizeof(std::uint32_t), tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer bb(ctx, 256 * sizeof(std::uint32_t), tela::vk::MemoryUsage::device_local);
  tela::vk::Buffer bc(ctx, 512 * sizeof(std::uint32_t), tela::vk::MemoryUsage::device_local);
  {
    auto up = ctx.batch_uploads();
    ba.upload(ctx, a_host.data(), a_host.size() * sizeof(std::uint32_t));
    bb.upload(ctx, b_host.data(), b_host.size() * sizeof(std::uint32_t));
    up.flush();
  }
  {
    tela::vk::Batch batch(ctx);
    batch.fill_zero({&bc, 0, bc.size_bytes()}, bc.size_bytes());
    batch.compute_to_transfer_barrier();
    batch.copy_buffer_raw({&ba, 0, ba.size_bytes()}, {&bc, 0, ba.size_bytes()}, ba.size_bytes());
    batch.copy_buffer_raw({&bb, 0, bb.size_bytes()}, {&bc, ba.size_bytes(), bb.size_bytes()}, bb.size_bytes());
    batch.transfer_to_compute_barrier();
    batch.submit();
  }
  std::vector<std::uint32_t> c_got(512, 0u);
  bc.download(ctx, c_got.data(), c_got.size() * sizeof(std::uint32_t));
  for (std::size_t i = 0; i < 256; ++i) {
    check_cond(c_got[i] == a_host[i], "batched upload / raw copy part A mismatch");
    check_cond(c_got[256 + i] == b_host[i], "batched upload / raw copy part B mismatch");
  }
}

void test_dtype_and_safetensors() {
  const std::vector<float> vals = {0.0f, -0.0f, 1.0f, -3.25f, 42.5f, 1234.0f, -0.0625f};
  for (float v : vals) {
    const float rb = tela::host_dtype::bf16_to_float(tela::host_dtype::float_to_bf16(v));
    const float rf = tela::host_dtype::fp16_to_float(tela::host_dtype::float_to_fp16(v));
    check_cond(std::abs(rb - v) <= std::max(1e-3f, std::abs(v) * 0.01f), "BF16 roundtrip mismatch");
    check_cond(std::abs(rf - v) <= std::max(1e-3f, std::abs(v) * 0.002f), "FP16 roundtrip mismatch");
  }

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_st_" + std::to_string(tela::os::process_id()) + ".safetensors");
  std::vector<tela::BF16> bf(vals.size());
  for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = tela::host_dtype::float_to_bf16(vals[i]);
  std::vector<std::pair<std::string, tela::TensorView>> tensors = {
      {"f32_w", {tela::Dtype::f32, {static_cast<std::int64_t>(vals.size())},
                 reinterpret_cast<const std::byte*>(vals.data()), vals.size() * sizeof(float), 0}},
      {"bf16_w", {tela::Dtype::bf16, {static_cast<std::int64_t>(bf.size())},
                  reinterpret_cast<const std::byte*>(bf.data()), bf.size() * sizeof(tela::BF16), 0}},
  };
  tela::write_safetensors(tmp, tensors);
  {
    tela::Safetensors st(tmp);
    const auto got_bf = tela::read_as<tela::BF16>(st, "f32_w");
    const auto got_f = tela::read_as<float>(st, "bf16_w");
    check_cond(got_bf.size() == bf.size() && got_f.size() == vals.size(), "safetensors size mismatch");
    for (std::size_t i = 0; i < bf.size(); ++i) {
      check_cond(got_bf[i].bits == bf[i].bits, "safetensors f32->bf16 mismatch");
      check_cond(got_f[i] == tela::host_dtype::bf16_to_float(bf[i]), "safetensors bf16->f32 mismatch");
    }
  }
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
}

}

int main() {
  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_core: Vulkan loader not available (skip)\n");
    return 77;
  }
  const auto devices = tela::vk::enumerate_devices();
  if (devices.empty()) {
    std::fprintf(stderr, "vk_core: no Vulkan compute devices found (skip)\n");
    return 77;
  }

  test_negative_device_index();
  test_dtype_and_safetensors();

  tela::vk::Context ctx(0, true);
  check_cond(ctx.valid(), "Context must be valid");
  check_cond(!ctx.info().name.empty(), "Device name must be non-empty");
  check_cond(ctx.info().api_version >= VK_API_VERSION_1_0, "Invalid API version");

  const tela::vk::MemoryInfo mem_before = ctx.memory_info();
  check_cond(mem_before.total_bytes > 0, "Device memory total must be positive");

  test_buffer_roundtrip(ctx, tela::vk::MemoryUsage::device_local, "device_local roundtrip");
  test_buffer_roundtrip(ctx, tela::vk::MemoryUsage::host_upload, "host_upload roundtrip");
  test_buffer_roundtrip(ctx, tela::vk::MemoryUsage::host_readback, "host_readback roundtrip");
  test_buffer_roundtrip(ctx, tela::vk::MemoryUsage::unified, "unified roundtrip");
  test_bounds_checks(ctx);
  test_arena_timer_batch(ctx);

  for (int i = 0; i < 32; ++i) {
    tela::vk::Buffer tmp(ctx, 1024 * 1024, tela::vk::MemoryUsage::device_local);
    check_cond(tmp.valid(), "repeated 1 MiB allocation");
  }

  tela::vk::Context moved = std::move(ctx);
  check_cond(!ctx.valid() && moved.valid(), "Context move semantics failed");
  moved.reset();
  check_cond(!moved.valid(), "Context reset failed");

  std::printf("vk_core OK: device='%s' api=%s driver='%s' coop_mat_fp16=%s coop_mat_int8=%s\n",
              devices[0].name.c_str(), tela::vk::format_api_version(devices[0].api_version).c_str(),
              devices[0].driver_name.c_str(), devices[0].has_coop_mat_fp16 ? "on" : "off",
              devices[0].has_coop_mat_int8 ? "on" : "off");
  return 0;
}

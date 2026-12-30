#include "common/l0_harness.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "kernels/attn/reuse.h"
#include "plan/cache.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using tela::test::l0::DeviceArray;
using tela::test::l0::VramScope;

std::vector<std::uint16_t> quant_dequant_ref_bf16(const std::vector<std::uint16_t>& src, int rows, int active_rows,
                                                  int kv_heads, int head_dim, long long stride) {
  std::vector<std::uint16_t> out = src;
  for (int r = active_rows; r < rows; ++r) {
    for (int h = 0; h < kv_heads; ++h) {
      const std::size_t base = std::size_t(r) * std::size_t(stride) + std::size_t(h) * head_dim;
      double absmax = 0.0;
      for (int d = 0; d < head_dim; ++d) absmax = std::max(absmax, std::fabs(double(bf16::to_f32(src[base + d]))));
      const float inv = absmax > 0.0 ? float(127.0 / absmax) : 0.0f;
      const float sc = float(absmax / 127.0);
      for (int d = 0; d < head_dim; ++d) {
        const float qf = std::nearbyint(bf16::to_f32(src[base + d]) * inv);
        const auto qi = static_cast<std::int8_t>(std::clamp(int(qf), -127, 127));
        out[base + d] = bf16::from_f32(float(qi) * sc);
      }
    }
  }
  return out;
}

double rel_l2_tail(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref, int rows,
                   int active_rows, int kv_heads, int head_dim, long long stride) {
  double diff2 = 0.0, ref2 = 0.0;
  for (int r = active_rows; r < rows; ++r) {
    for (int h = 0; h < kv_heads; ++h) {
      const std::size_t base = std::size_t(r) * std::size_t(stride) + std::size_t(h) * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        const double g = double(bf16::to_f32(got[base + d]));
        const double t = double(bf16::to_f32(ref[base + d]));
        diff2 += (g - t) * (g - t);
        ref2 += t * t;
      }
    }
  }
  return std::sqrt(diff2 / std::max(ref2, 1e-30));
}

void test_gqa_64_8_mhc_reuse_roundtrip() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int k_blocks = 4;
  constexpr int k_reuse_blocks = 2;
  constexpr int k_q_heads = 64;
  constexpr int k_kv_heads = 8;
  constexpr int k_head_dim = 128;
  constexpr int k_hidden = 6144;
  constexpr int k_boundary_dim = 4 * k_hidden;
  constexpr int k_rows = 48;
  constexpr int k_active = 16;
  constexpr int k_reusable = k_rows - k_active;
  constexpr long long k_kv_stride = static_cast<long long>(k_kv_heads * k_head_dim + 16);

  plan::Layout lay;
  lay.rows = k_rows;
  lay.reusable_begin = k_active;
  lay.segments = {{0, k_active, false}, {k_active, k_rows, false}};
  lay.engine_row.resize(k_rows);
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);

  plan::Settings sc;
  require(plan::set(sc, "reuse-blocks", std::to_string(k_reuse_blocks), k_blocks), "reuse-blocks setup");

  const plan::ModelDims dims_gqa{
      .blocks = k_blocks,
      .heads = k_q_heads,
      .head_dim = k_head_dim,
      .hidden = k_hidden,
      .kv_heads = k_kv_heads,
      .boundary_dim = k_boundary_dim,
  };
  const std::size_t gqa_slot = plan::ReuseCache::slot_bytes(k_reusable, k_kv_heads, k_head_dim);
  const std::size_t mha_slot = plan::ReuseCache::slot_bytes(k_reusable, k_q_heads, k_head_dim);
  require(mha_slot == 8 * gqa_slot, "GQA 64:8 slot_bytes must be exactly 8x smaller than MHA 64");

  const std::size_t base_state = round_up(plan::dense_state_bytes(lay, k_q_heads), std::size_t(256));
  const std::size_t gqa_state_bytes = plan::state_bytes(sc, lay, dims_gqa);
  require(gqa_state_bytes == base_state + gqa_slot, "plan::state_bytes must size ReuseCache slot by effective_kv_heads");

  plan::Resources res = plan::open(sc);
  auto d_state = DeviceArray<std::byte>::guarded(gqa_state_bytes);
  plan::begin(sc, lay, dims_gqa, res, d_state.get(), stream, false);
  require(res.cache && res.cache->heads() == k_kv_heads && res.cache->hidden() == k_boundary_dim,
          "ReuseCache prepared with kv_heads=8 and boundary_dim=24576");

  const std::size_t q_elems = std::size_t(k_rows) * k_q_heads * k_head_dim;
  const std::size_t kv_elems = std::size_t(k_rows) * std::size_t(k_kv_stride);
  const std::size_t h_elems = std::size_t(k_rows) * k_boundary_dim;

  auto d_q = DeviceArray<std::uint16_t>::guarded(q_elems);
  auto d_k = DeviceArray<std::uint16_t>::guarded(kv_elems);
  auto d_v = DeviceArray<std::uint16_t>::guarded(kv_elems);
  auto d_h = DeviceArray<std::uint16_t>::guarded(h_elems);

  std::vector<std::uint16_t> h_q(q_elems);
  for (std::size_t i = 0; i < q_elems; ++i) h_q[i] = bf16::from_f32(0.25f * std::sin(float(i % 97) * 0.1f));
  d_q.upload(h_q);

  std::vector<std::vector<std::uint16_t>> block_k(k_reuse_blocks, std::vector<std::uint16_t>(kv_elems, 0));
  std::vector<std::vector<std::uint16_t>> block_v(k_reuse_blocks, std::vector<std::uint16_t>(kv_elems, 0));
  for (int blk = 0; blk < k_reuse_blocks; ++blk) {
    for (int r = 0; r < k_rows; ++r) {
      for (int h = 0; h < k_kv_heads; ++h) {
        const std::size_t base = std::size_t(r) * std::size_t(k_kv_stride) + std::size_t(h) * k_head_dim;
        for (int d = 0; d < k_head_dim; ++d) {
          const float ang = float((blk + 1) * 13 + r * 7 + h * 19 + d) * 0.037f;
          block_k[blk][base + d] = bf16::from_f32((1.5f + 0.3f * blk) * std::sin(ang));
          block_v[blk][base + d] = bf16::from_f32((1.2f + 0.4f * blk) * std::cos(ang * 1.3f));
        }
      }
      const std::size_t pad = std::size_t(r) * std::size_t(k_kv_stride) + std::size_t(k_kv_heads) * k_head_dim;
      for (int p = 0; p < 16; ++p) {
        block_k[blk][pad + p] = 0x3c00u;
        block_v[blk][pad + p] = 0x3c00u;
      }
    }
  }

  std::vector<std::uint16_t> h_boundary_ref(h_elems);
  for (std::size_t i = 0; i < h_elems; ++i)
    h_boundary_ref[i] = static_cast<std::uint16_t>(((i * 2654435761u) >> 16) & 0x7fffu);

  attn::Args args{};
  args.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
  args.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
  args.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
  args.rows = k_rows;
  args.heads = k_q_heads;
  args.kv_heads = k_kv_heads;
  args.q_row_stride = static_cast<long long>(k_q_heads * k_head_dim);
  args.kv_row_stride = k_kv_stride;

  for (int blk = 0; blk < k_blocks; ++blk) {
    const plan::Position at{0, 4, blk, k_blocks, &lay};
    if (blk == k_reuse_blocks) d_h.upload(h_boundary_ref);
    const attn::Rows rows =
        plan::begin_block(sc, at, res, d_state.get(), reinterpret_cast<__nv_bfloat16*>(d_h.get()), stream);
    if (blk < k_reuse_blocks) {
      require(rows.reuse == attn::Reuse::store && rows.active_rows == k_rows, "step 0 store");
      d_k.upload(block_k[blk]);
      d_v.upload(block_v[blk]);
    } else {
      require(rows.reuse == attn::Reuse::none && rows.active_rows == k_rows, "step 0 past depth");
    }
    (void)plan::make(sc, at, rows, args, res, d_state.get(), nullptr, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::vector<std::uint16_t>> step1_k(k_reuse_blocks), step1_v(k_reuse_blocks);
  for (int step = 1; step <= 2; ++step) {
    d_h.poison_nan(stream);
    for (int blk = 0; blk < k_blocks; ++blk) {
      const plan::Position at{step, 4, blk, k_blocks, &lay};
      const attn::Rows rows =
          plan::begin_block(sc, at, res, d_state.get(), reinterpret_cast<__nv_bfloat16*>(d_h.get()), stream);
      if (blk < k_reuse_blocks) {
        require(rows.reuse == attn::Reuse::load && rows.active_rows == k_active, "load step rows");
        std::vector<std::uint16_t> k_in = block_k[blk];
        std::vector<std::uint16_t> v_in = block_v[blk];
        const std::size_t tail_off = std::size_t(k_active) * std::size_t(k_kv_stride);
        std::fill(k_in.begin() + std::ptrdiff_t(tail_off), k_in.end(), std::uint16_t(0x7fc0u));
        std::fill(v_in.begin() + std::ptrdiff_t(tail_off), v_in.end(), std::uint16_t(0x7fc0u));
        for (int r = k_active; r < k_rows; ++r) {
          const std::size_t pad = std::size_t(r) * std::size_t(k_kv_stride) + std::size_t(k_kv_heads) * k_head_dim;
          for (int p = 0; p < 16; ++p) {
            k_in[pad + p] = 0x3c00u;
            v_in[pad + p] = 0x3c00u;
          }
        }
        d_k.upload(k_in);
        d_v.upload(v_in);
        (void)plan::make(sc, at, rows, args, res, d_state.get(), nullptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto got_k = d_k.download();
        const auto got_v = d_v.download();
        require(std::memcmp(got_k.data(), block_k[blk].data(), tail_off * sizeof(std::uint16_t)) == 0,
                "active K rows must be bit-exact untouched");
        require(std::memcmp(got_v.data(), block_v[blk].data(), tail_off * sizeof(std::uint16_t)) == 0,
                "active V rows must be bit-exact untouched");
        for (int r = k_active; r < k_rows; ++r) {
          const std::size_t pad = std::size_t(r) * std::size_t(k_kv_stride) + std::size_t(k_kv_heads) * k_head_dim;
          for (int p = 0; p < 16; ++p) {
            require(got_k[pad + p] == 0x3c00u && got_v[pad + p] == 0x3c00u,
                    "stride padding past kv_heads*D must remain untouched");
          }
        }
        const auto ref_k = quant_dequant_ref_bf16(block_k[blk], k_rows, k_active, k_kv_heads, k_head_dim, k_kv_stride);
        const auto ref_v = quant_dequant_ref_bf16(block_v[blk], k_rows, k_active, k_kv_heads, k_head_dim, k_kv_stride);
        const double k_orig_rel =
            rel_l2_tail(got_k, block_k[blk], k_rows, k_active, k_kv_heads, k_head_dim, k_kv_stride);
        const double v_orig_rel =
            rel_l2_tail(got_v, block_v[blk], k_rows, k_active, k_kv_heads, k_head_dim, k_kv_stride);
        const double k_ref_rel = rel_l2_tail(got_k, ref_k, k_rows, k_active, k_kv_heads, k_head_dim, k_kv_stride);
        const double v_ref_rel = rel_l2_tail(got_v, ref_v, k_rows, k_active, k_kv_heads, k_head_dim, k_kv_stride);
        require(k_orig_rel <= 5e-3 && v_orig_rel <= 5e-3,
                "GQA INT8 reuse K/V rel_l2 vs original exceeds 5e-3: k=" + std::to_string(k_orig_rel) +
                    " v=" + std::to_string(v_orig_rel));
        require(k_ref_rel <= 1e-3 && v_ref_rel <= 1e-3,
                "GQA INT8 reuse K/V rel_l2 vs FP64 quant oracle exceeds 1e-3: k=" + std::to_string(k_ref_rel) +
                    " v=" + std::to_string(v_ref_rel));
        if (step == 1) {
          step1_k[blk] = got_k;
          step1_v[blk] = got_v;
        } else {
          require(std::memcmp(got_k.data(), step1_k[blk].data(), kv_elems * sizeof(std::uint16_t)) == 0,
                  "step 2 K replay must be bit-exact vs step 1 (rel_l2 == 0.0)");
          require(std::memcmp(got_v.data(), step1_v[blk].data(), kv_elems * sizeof(std::uint16_t)) == 0,
                  "step 2 V replay must be bit-exact vs step 1 (rel_l2 == 0.0)");
        }
      } else {
        (void)plan::make(sc, at, rows, args, res, d_state.get(), nullptr, stream);
        if (blk == k_reuse_blocks) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const auto got_h = d_h.download();
          const std::size_t h_tail_off = std::size_t(k_active) * k_boundary_dim;
          const std::size_t h_tail_bytes = std::size_t(k_reusable) * k_boundary_dim * sizeof(std::uint16_t);
          require(std::memcmp(got_h.data() + h_tail_off, h_boundary_ref.data() + h_tail_off, h_tail_bytes) == 0,
                  "4-stream mHC boundary_dim=24576 tail restore must be bit-exact");
        }
      }
    }
  }

  const auto got_q = d_q.download();
  require(std::memcmp(got_q.data(), h_q.data(), q_elems * sizeof(std::uint16_t)) == 0,
          "Q buffer must remain bit-exact untouched across GQA split reuse");

  d_q.check_guards("d_q");
  d_k.check_guards("d_k");
  d_v.check_guards("d_v");
  d_h.check_guards("d_h");
  d_state.check_guards("d_state");

  plan::release_caches(res);
  require(res.cache->host_bytes() == 0, "release_caches must drop ReuseCache host_bytes to 0");
  plan::close(res);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  d_q = {};
  d_k = {};
  d_v = {};
  d_h = {};
  d_state = {};
  vram.check_clean("gqa_64_8_mhc_reuse_roundtrip");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger snapshot must stay healthy");
  std::printf("  [PASS] gqa_64_8_mhc_reuse_roundtrip (8x smaller KV, 24576-dim mHC bit-exact, 0 OOB)\n");
}

void test_gqa_fail_fast_guards() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  plan::Layout lay;
  lay.rows = 32;
  lay.reusable_begin = 16;
  lay.segments = {{0, 16, false}, {16, 32, false}};
  lay.engine_row.resize(32);
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);

  plan::Settings sc;
  require(plan::set(sc, "reuse-blocks", "2", 4), "reuse-blocks=2");
  const plan::ModelDims dims_gqa{.blocks = 4, .heads = 64, .head_dim = 128, .hidden = 512, .kv_heads = 8};

  plan::Resources res = plan::open(sc);
  auto d_state = DeviceArray<std::byte>::guarded(plan::state_bytes(sc, lay, dims_gqa));
  plan::begin(sc, lay, dims_gqa, res, d_state.get(), stream, false);

  auto d_q = DeviceArray<std::uint16_t>::guarded(std::size_t(32) * 64 * 128);
  auto d_k = DeviceArray<std::uint16_t>::guarded(std::size_t(32) * 8 * 128);
  auto d_v = DeviceArray<std::uint16_t>::guarded(std::size_t(32) * 8 * 128);

  const plan::Position at{0, 4, 0, 4, &lay};
  const attn::Rows store_rows{32, attn::Reuse::store};
  const attn::Rows load_rows{16, attn::Reuse::load};

  {
    attn::Args bad_div{};
    bad_div.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    bad_div.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    bad_div.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    bad_div.rows = 32;
    bad_div.heads = 64;
    bad_div.kv_heads = 7;
    require(!check::error_of([&] { (void)plan::make(sc, at, store_rows, bad_div, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "non-divisible heads/kv_heads must throw");
  }
  {
    attn::Args bad_mismatch{};
    bad_mismatch.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    bad_mismatch.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    bad_mismatch.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    bad_mismatch.rows = 32;
    bad_mismatch.heads = 64;
    bad_mismatch.kv_heads = 4;
    require(!check::error_of(
                 [&] { (void)plan::make(sc, at, store_rows, bad_mismatch, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "cache kv_heads mismatch must throw");
  }
  {
    attn::Args bad_packed_gqa{};
    bad_packed_gqa.qkv = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    bad_packed_gqa.rows = 32;
    bad_packed_gqa.heads = 64;
    bad_packed_gqa.kv_heads = 8;
    require(!check::error_of(
                 [&] { (void)plan::make(sc, at, store_rows, bad_packed_gqa, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "packed qkv reuse store with GQA must fail fast");
    require(!check::error_of(
                 [&] { (void)plan::make(sc, at, load_rows, bad_packed_gqa, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "packed qkv reuse load with GQA must fail fast");
  }
  {
    attn::Args bad_spark_gqa{};
    bad_spark_gqa.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    bad_spark_gqa.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    bad_spark_gqa.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    bad_spark_gqa.rows = 32;
    bad_spark_gqa.heads = 64;
    bad_spark_gqa.kv_heads = 8;
    require(!check::error_of([&] {
              (void)plan::spark::make(sc, at, {32, attn::Reuse::none}, bad_spark_gqa, nullptr, d_state.get(), nullptr,
                                      stream);
            }).empty(),
            "plan::spark::make with GQA must fail fast");
  }
  {
    attn::ReuseDst bad_dim{
        .layout = attn::ReuseLayout::split_kv,
        .k = reinterpret_cast<__nv_bfloat16*>(d_k.get()),
        .v = reinterpret_cast<__nv_bfloat16*>(d_v.get()),
        .head_dim = 64,
    };
    require(!check::error_of([&] {
              attn::fill_reuse_kv(bad_dim, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "fill_reuse_kv with head_dim != 128 must fail fast");
  }
  {
    attn::ReuseDst overlap_kv{
        .layout = attn::ReuseLayout::split_kv,
        .k = reinterpret_cast<__nv_bfloat16*>(d_k.get()),
        .v = reinterpret_cast<__nv_bfloat16*>(d_k.get()),
    };
    require(!check::error_of([&] {
              attn::fill_reuse_kv(overlap_kv, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "fill_reuse_kv with overlapping k and v must fail fast");
  }
  {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const os::HostBudget b = cuda::probe_host_budget(dev);
    const std::size_t bud0 = plan::host_pin_budget_bytes(0, dev);
    const std::size_t bud1 = plan::host_pin_budget_bytes(std::size_t(64) << 20, dev);
    if (!b.allow_pin) {
      require(bud0 == 0 && bud1 == 0, "allow_pin=false must yield 0 pin budget");
    } else if (b.total_bytes > 0) {
      require(bud0 <= b.pin_free_bytes, "pin budget must not exceed probe_host_budget pin_free_bytes");
      require(bud1 >= bud0, "pin budget must be monotonic in current_owned_bytes");
    }
  }

  plan::close(res);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  d_q = {};
  d_k = {};
  d_v = {};
  d_state = {};
  vram.check_clean("gqa_fail_fast_guards");
  std::printf("  [PASS] gqa_fail_fast_guards\n");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("plan_gqa_reuse_oracle", [] {
    test_gqa_64_8_mhc_reuse_roundtrip();
    test_gqa_fail_fast_guards();
  });
}

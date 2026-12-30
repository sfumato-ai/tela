#include "common/l0_harness.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "gpu/profile.h"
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
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const gpu::Facts facts = gpu::read(dev);
  const attn::Path attn_path = attn::Path::mma_int8;
  const std::size_t ws_bytes = attn::workspace_bytes(attn_path, k_rows, k_q_heads, 0, k_kv_heads);

  auto d_q = DeviceArray<std::uint16_t>::guarded(q_elems);
  auto d_k = DeviceArray<std::uint16_t>::guarded(kv_elems);
  auto d_v = DeviceArray<std::uint16_t>::guarded(kv_elems);
  auto d_h = DeviceArray<std::uint16_t>::guarded(h_elems);
  auto d_out = DeviceArray<std::uint16_t>::guarded(q_elems);
  auto d_ws = DeviceArray<std::byte>::guarded(ws_bytes);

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
  args.device = gpu::device(facts);
  args.path = attn_path;
  args.workspace = d_ws.get();
  args.workspace_bytes = ws_bytes;
  args.out = reinterpret_cast<__nv_bfloat16*>(d_out.get());

  std::vector<std::vector<std::uint16_t>> step0_out(k_reuse_blocks);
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
    const attn::Plan plan = plan::make(sc, at, rows, args, res, d_state.get(), nullptr, stream);
    require(plan.keys == attn::Keys::all && plan.order == nullptr && plan.inverse == nullptr,
            "GQA dense plan::make must return order==nullptr and inverse==nullptr");
    d_out.poison_nan(stream);
    attn::attend(args, plan, stream);
    if (blk < k_reuse_blocks) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      step0_out[blk] = d_out.download();
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::vector<std::uint16_t>> step1_k(k_reuse_blocks), step1_v(k_reuse_blocks);
  std::vector<std::vector<std::uint16_t>> step1_out(k_reuse_blocks);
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
        const attn::Plan plan = plan::make(sc, at, rows, args, res, d_state.get(), nullptr, stream);
        require(plan.keys == attn::Keys::all && plan.order == nullptr && plan.inverse == nullptr,
                "GQA load plan::make must return order==nullptr and inverse==nullptr");
        d_out.poison_nan(stream);
        attn::attend(args, plan, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto got_k = d_k.download();
        const auto got_v = d_v.download();
        const auto got_out = d_out.download();
        const double out_rel = rel_l2_tail(got_out, step0_out[blk], k_active, 0, k_q_heads, k_head_dim,
                                           static_cast<long long>(k_q_heads * k_head_dim));
        require(std::isfinite(out_rel) && out_rel <= 1e-2,
                "end-to-end plan::make -> attn::attend GQA reuse output rel_l2 exceeds 1e-2: " +
                    std::to_string(out_rel));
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
          step1_out[blk] = got_out;
        } else {
          require(std::memcmp(got_k.data(), step1_k[blk].data(), kv_elems * sizeof(std::uint16_t)) == 0,
                  "step 2 K replay must be bit-exact vs step 1 (rel_l2 == 0.0)");
          require(std::memcmp(got_v.data(), step1_v[blk].data(), kv_elems * sizeof(std::uint16_t)) == 0,
                  "step 2 V replay must be bit-exact vs step 1 (rel_l2 == 0.0)");
          const std::size_t active_out_bytes = std::size_t(k_active) * k_q_heads * k_head_dim * sizeof(std::uint16_t);
          require(std::memcmp(got_out.data(), step1_out[blk].data(), active_out_bytes) == 0,
                  "step 2 attend output must be bit-exact vs step 1");
        }
      } else {
        const attn::Plan plan = plan::make(sc, at, rows, args, res, d_state.get(), nullptr, stream);
        require(plan.keys == attn::Keys::all && plan.order == nullptr && plan.inverse == nullptr,
                "GQA non-reuse plan::make must return order==nullptr and inverse==nullptr");
        attn::attend(args, plan, stream);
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
  d_out.check_guards("d_out");
  d_ws.check_guards("d_ws");
  d_state.check_guards("d_state");

  plan::release_caches(res);
  require(res.cache->host_bytes() == 0, "release_caches must drop ReuseCache host_bytes to 0");
  plan::close(res);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  d_q = {};
  d_k = {};
  d_v = {};
  d_h = {};
  d_out = {};
  d_ws = {};
  d_state = {};
  vram.check_clean("gqa_64_8_mhc_reuse_roundtrip");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger snapshot must stay healthy");
  std::printf("  [PASS] gqa_64_8_mhc_reuse_roundtrip (end-to-end attend, 8x smaller KV, 24576-dim mHC bit-exact, 0 OOB)\n");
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
    plan::Layout non_id = lay;
    std::swap(non_id.engine_row[0], non_id.engine_row[1]);
    plan::Resources tmp_res = plan::open(sc);
    require(!check::error_of([&] { plan::begin(sc, non_id, dims_gqa, tmp_res, d_state.get(), stream, false); })
                 .empty(),
            "plan::begin with GQA and non-identity engine_row must fail fast");
    const plan::Position non_id_at{0, 4, 0, 4, &non_id};
    attn::Args gqa_args{};
    gqa_args.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    gqa_args.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    gqa_args.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    gqa_args.rows = 32;
    gqa_args.heads = 64;
    gqa_args.kv_heads = 8;
    require(!check::error_of([&] { (void)plan::dense::make(non_id_at, gqa_args, d_state.get()); }).empty(),
            "dense::make with GQA and non-identity engine_row must fail fast");
    plan::close(tmp_res);
  }
  {
    plan::Resources tmp_res = plan::open(sc);
    plan::ModelDims bad_kv = dims_gqa;
    bad_kv.kv_heads = -8;
    require(!check::error_of([&] { plan::begin(sc, lay, bad_kv, tmp_res, d_state.get(), stream, false); }).empty(),
            "plan::begin with negative kv_heads must fail fast");
    plan::ModelDims bad_bdim = dims_gqa;
    bad_bdim.boundary_dim = -1;
    require(!check::error_of([&] { plan::begin(sc, lay, bad_bdim, tmp_res, d_state.get(), stream, false); }).empty(),
            "plan::begin with negative boundary_dim must fail fast");
    plan::ModelDims bad_hd = dims_gqa;
    bad_hd.head_dim = 64;
    require(!check::error_of([&] { plan::begin(sc, lay, bad_hd, tmp_res, d_state.get(), stream, false); }).empty(),
            "plan::begin with head_dim != 128 and reusable > 0 must fail fast");
    plan::close(tmp_res);
  }
  {
    attn::Args row_args{};
    row_args.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    row_args.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    row_args.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    row_args.rows = 32;
    row_args.heads = 64;
    row_args.kv_heads = 8;

    plan::Position null_lay = at;
    null_lay.layout = nullptr;
    require(!check::error_of([&] { (void)plan::make(sc, null_lay, store_rows, row_args, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with null layout must fail fast");

    attn::Args bad_rows = row_args;
    bad_rows.rows = 16;
    require(!check::error_of([&] { (void)plan::make(sc, at, store_rows, bad_rows, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with args.rows != layout.rows must fail fast");

    attn::Args bad_kv_rows = row_args;
    bad_kv_rows.kv_rows = 16;
    require(!check::error_of([&] { (void)plan::make(sc, at, store_rows, bad_kv_rows, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with args.kv_rows != 0 && != args.rows must fail fast");

    const attn::Rows bad_load_rows{8, attn::Reuse::load};
    require(!check::error_of([&] { (void)plan::make(sc, at, bad_load_rows, row_args, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make reuse load with active_rows != reusable_begin must fail fast");

    plan::Layout alt_lay = lay;
    alt_lay.reusable_begin = 8;
    const plan::Position alt_at{0, 2, 0, 2, &alt_lay};
    require(!check::error_of([&] { (void)plan::make(sc, alt_at, store_rows, row_args, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with ReuseCache reusable_rows mismatch must fail fast");
  }
  {
    attn::Args neg_kv{};
    neg_kv.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    neg_kv.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    neg_kv.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    neg_kv.rows = 32;
    neg_kv.heads = 64;
    neg_kv.kv_heads = -8;
    require(!check::error_of([&] { (void)plan::make(sc, at, store_rows, neg_kv, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with negative kv_heads must fail fast");
    require(!check::error_of([&] {
              (void)plan::spark::make(sc, at, {32, attn::Reuse::none}, neg_kv, nullptr, d_state.get(), nullptr, stream);
            }).empty(),
            "plan::spark::make with negative kv_heads must fail fast");
    neg_kv.heads = 0;
    neg_kv.kv_heads = 0;
    require(!check::error_of([&] {
              (void)plan::spark::make(sc, at, {32, attn::Reuse::none}, neg_kv, nullptr, d_state.get(), nullptr, stream);
            }).empty(),
            "plan::spark::make with heads <= 0 must fail fast");
  }
  {
    attn::Args neg_stride{};
    neg_stride.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    neg_stride.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    neg_stride.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    neg_stride.rows = 32;
    neg_stride.heads = 64;
    neg_stride.kv_heads = 8;
    neg_stride.kv_row_stride = -128;
    require(!check::error_of(
                 [&] { (void)plan::make(sc, at, store_rows, neg_stride, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with negative kv_row_stride must fail fast");
    neg_stride.kv_row_stride = 0;
    neg_stride.q_row_stride = -128;
    require(!check::error_of(
                 [&] { (void)plan::make(sc, at, store_rows, neg_stride, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with negative q_row_stride must fail fast");

    attn::Source bad_src{};
    bad_src.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    bad_src.v = reinterpret_cast<const __nv_bfloat16*>(d_v.get());
    bad_src.row_stride = 8 * 128;
    bad_src.head_stride = 128;
    bad_src.input = attn::Input::normed;
    bad_src.kv_row_stride = -128;
    require(!check::error_of([&] {
              attn::extract_reuse_kv(bad_src, 16, 32, 8, reinterpret_cast<__nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "extract_reuse_kv with negative kv_row_stride must fail fast");

    bad_src.kv_row_stride = 8 * 128 + 2;
    require(!check::error_of([&] {
              attn::extract_reuse_kv(bad_src, 16, 32, 8, reinterpret_cast<__nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "extract_reuse_kv with non-multiple-of-4 kv_row_stride must fail fast");

    bad_src.kv_row_stride = 8 * 128;
    require(!check::error_of([&] {
              attn::extract_reuse_kv(bad_src, 33, 32, 8, reinterpret_cast<__nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "extract_reuse_kv with active_rows > rows must fail fast");

    require(!check::error_of([&] {
              attn::extract_reuse_kv(bad_src, 16, 32, 8, reinterpret_cast<__nv_bfloat16*>(d_k.get()), stream);
            }).empty(),
            "extract_reuse_kv with reuse_kv overlapping k must fail fast");

    attn::Source unaligned_src = bad_src;
    unaligned_src.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get()) + 1;
    require(!check::error_of([&] {
              attn::extract_reuse_kv(unaligned_src, 16, 32, 8, reinterpret_cast<__nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "extract_reuse_kv with unaligned k must fail fast");

    require(!check::error_of([&] {
              attn::extract_reuse_kv(bad_src, 16, 32, 8, reinterpret_cast<__nv_bfloat16*>(d_state.get()) + 1, stream);
            }).empty(),
            "extract_reuse_kv with unaligned reuse_kv must fail fast");

    attn::ReuseDst neg_dst{
        .layout = attn::ReuseLayout::split_kv,
        .k = reinterpret_cast<__nv_bfloat16*>(d_k.get()),
        .v = reinterpret_cast<__nv_bfloat16*>(d_v.get()),
        .kv_row_stride = -128,
    };
    require(!check::error_of([&] {
              attn::fill_reuse_kv(neg_dst, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "fill_reuse_kv with negative kv_row_stride must fail fast");

    neg_dst.kv_row_stride = 8 * 128 + 2;
    require(!check::error_of([&] {
              attn::fill_reuse_kv(neg_dst, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "fill_reuse_kv with non-multiple-of-4 kv_row_stride must fail fast");

    neg_dst.kv_row_stride = 8 * 128;
    require(!check::error_of([&] {
              attn::fill_reuse_kv(neg_dst, 33, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "fill_reuse_kv with active_rows > rows must fail fast");

    require(!check::error_of([&] {
              attn::fill_reuse_kv(neg_dst, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_k.get()), stream);
            }).empty(),
            "fill_reuse_kv with reuse_kv overlapping k must fail fast");

    attn::ReuseDst unaligned_dst = neg_dst;
    unaligned_dst.v = reinterpret_cast<__nv_bfloat16*>(d_v.get()) + 1;
    require(!check::error_of([&] {
              attn::fill_reuse_kv(unaligned_dst, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()),
                                  stream);
            }).empty(),
            "fill_reuse_kv with unaligned v must fail fast");

    attn::ReuseDst bad_enum = neg_dst;
    bad_enum.layout = static_cast<attn::ReuseLayout>(99);
    require(!check::error_of([&] {
              attn::fill_reuse_kv(bad_enum, 16, 32, 8, reinterpret_cast<const __nv_bfloat16*>(d_state.get()), stream);
            }).empty(),
            "fill_reuse_kv with unknown ReuseLayout enum must fail fast");
  }
  {
    attn::Args null_all{};
    null_all.rows = 32;
    null_all.heads = 64;
    null_all.kv_heads = 8;
    require(!check::error_of([&] { (void)plan::make(sc, at, store_rows, null_all, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make reuse store with null q/k/v/qkv must fail fast");
    require(!check::error_of([&] { (void)plan::make(sc, at, load_rows, null_all, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make reuse load with null q/k/v/qkv must fail fast");
    null_all.q = reinterpret_cast<const __nv_bfloat16*>(d_q.get());
    require(!check::error_of([&] { (void)plan::make(sc, at, store_rows, null_all, res, d_state.get(), nullptr, stream); })
                 .empty(),
            "plan::make with partial q!=nullptr, k==nullptr must fail fast");

    attn::Args spark_null{};
    spark_null.rows = 32;
    spark_null.heads = 64;
    spark_null.kv_heads = 64;
    require(!check::error_of([&] {
              (void)plan::spark::make(sc, at, {32, attn::Reuse::none}, spark_null, nullptr, d_state.get(), nullptr,
                                      stream);
            }).empty(),
            "plan::spark::make with null q/k/v/qkv must fail fast");
    spark_null.k = reinterpret_cast<const __nv_bfloat16*>(d_k.get());
    require(!check::error_of([&] {
              (void)plan::spark::make(sc, at, {32, attn::Reuse::none}, spark_null, nullptr, d_state.get(), nullptr,
                                      stream);
            }).empty(),
            "plan::spark::make with partial k!=nullptr, q==nullptr must fail fast");
  }
  {
    res.cache->prepare(0, 16, 8, 128, 512, d_state.get(), stream);
    require(res.cache->copy_bytes() == 0 && res.cache->host_bytes() == 0 && res.cache->heads() == 0,
            "ReuseCache::prepare with blocks<=0 must clear copy_bytes and host_bytes");
    plan::ReblockCache rb;
    rb.prepare(-1, 16, 8);
    require(rb.host_bytes() == 0, "ReblockCache::prepare with negative blocks must cleanly stay empty");
  }
  {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    (void)plan::host_pin_budget_bytes(0, dev);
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

void test_reuse_cache_prepare_grow_and_recap() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int k_kv_heads = 8;
  constexpr int k_head_dim = 128;
  constexpr int k_hidden = 512;
  const std::size_t max_slot = plan::ReuseCache::slot_bytes(16, k_kv_heads, k_head_dim);
  auto d_slot = DeviceArray<std::byte>::guarded(max_slot);
  auto d_kv = DeviceArray<std::uint16_t>::guarded(std::size_t(32) * k_kv_heads * k_head_dim);

  plan::ReuseCache cache;
  cache.prepare(1, 8, k_kv_heads, k_head_dim, k_hidden, d_slot.get(), stream);
  require(cache.blocks() == 1 && cache.reusable_rows() == 8 && cache.heads() == k_kv_heads &&
              cache.head_dim() == k_head_dim && cache.host_bytes() > 0,
          "ReuseCache initial prepare(1, 8) state mismatch");
  const std::size_t first_host = cache.host_bytes();

  std::vector<std::uint16_t> h_pat(std::size_t(32) * k_kv_heads * k_head_dim);
  for (std::size_t i = 0; i < h_pat.size(); ++i) h_pat[i] = bf16::from_f32(0.5f * std::sin(float(i % 131) * 0.07f));
  d_kv.upload(h_pat);

  attn::Source src{};
  src.k = reinterpret_cast<const __nv_bfloat16*>(d_kv.get());
  src.v = reinterpret_cast<const __nv_bfloat16*>(d_kv.get());
  src.row_stride = static_cast<long long>(k_kv_heads * k_head_dim);
  src.head_stride = k_head_dim;
  src.kv_row_stride = src.row_stride;
  src.input = attn::Input::normed;

  __nv_bfloat16* slot = cache.acquire_store(0, stream);
  attn::extract_reuse_kv(src, 8, 16, k_kv_heads, slot, stream);
  cache.commit_store(0, stream);

  cache.prepare(2, 16, k_kv_heads, k_head_dim, k_hidden, d_slot.get(), stream);
  require(cache.blocks() == 2 && cache.reusable_rows() == 16 && cache.host_bytes() > first_host,
          "ReuseCache in-place grow prepare(2, 16) state mismatch");
  for (int blk = 0; blk < 2; ++blk) {
    __nv_bfloat16* s = cache.acquire_store(blk, stream);
    attn::extract_reuse_kv(src, 16, 32, k_kv_heads, s, stream);
    cache.commit_store(blk, stream);
  }
  cache.begin_load_step(stream);
  for (int blk = 0; blk < 2; ++blk) {
    const __nv_bfloat16* s = cache.acquire_load(blk, stream);
    require(s != nullptr, "ReuseCache load slot after grow must be non-null");
    cache.release_load(blk, stream, blk + 1 < 2);
  }

  cache.prepare(1, 8, k_kv_heads, k_head_dim, k_hidden, d_slot.get(), stream);
  require(cache.blocks() == 1 && cache.reusable_rows() == 8 && cache.host_bytes() >= first_host,
          "ReuseCache in-place shrink prepare(1, 8) state mismatch");

  cache.prepare(0, 8, k_kv_heads, k_head_dim, k_hidden, d_slot.get(), stream);
  require(cache.blocks() == 0 && cache.reusable_rows() == 0 && cache.host_bytes() == 0 && cache.copy_bytes() == 0,
          "ReuseCache prepare(0, ...) must release pinned buffer and clear state");

  cache.release();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  d_slot.check_guards("d_slot");
  d_kv.check_guards("d_kv");
  d_slot = {};
  d_kv = {};
  vram.check_clean("reuse_cache_prepare_grow_and_recap");
  std::printf("  [PASS] reuse_cache_prepare_grow_and_recap\n");
}

void test_adaptive_boundary_mhc_24576() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int k_blocks = 10;
  constexpr int k_q_heads = 64;
  constexpr int k_kv_heads = 8;
  constexpr int k_head_dim = 128;
  constexpr int k_hidden = 6144;
  constexpr int k_boundary_dim = 4 * k_hidden;
  constexpr int k_rows = 32;
  constexpr int k_active = 16;
  constexpr int k_reusable = k_rows - k_active;

  const int b_step1 = plan::scaled_blocks(plan::k_adaptive_step1_ratio, k_blocks);
  const int b_step2 = plan::scaled_blocks(plan::k_adaptive_step2_ratio, k_blocks);
  const int b_max = plan::scaled_blocks(plan::k_adaptive_max_ratio, k_blocks);
  require(b_step1 == 5 && b_step2 == 6 && b_max == 7, "adaptive boundary depths for 10 blocks must be 5, 6, 7");

  plan::Layout lay;
  lay.rows = k_rows;
  lay.reusable_begin = k_active;
  lay.segments = {{0, k_active, false}, {k_active, k_rows, false}};
  lay.engine_row.resize(k_rows);
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);

  plan::Settings sc;
  require(plan::set(sc, "step-cache", "reuse", k_blocks), "step-cache=reuse adaptive setup");

  const plan::ModelDims dims{
      .blocks = k_blocks,
      .heads = k_q_heads,
      .head_dim = k_head_dim,
      .hidden = k_hidden,
      .kv_heads = k_kv_heads,
      .boundary_dim = k_boundary_dim,
  };
  const std::size_t state_b = plan::state_bytes(sc, lay, dims);
  auto d_state = DeviceArray<std::byte>::guarded(state_b);
  plan::Resources res = plan::open(sc);
  plan::begin(sc, lay, dims, res, d_state.get(), stream, false);
  require(res.cache && res.cache->blocks() == b_max && res.cache->hidden() == k_boundary_dim &&
              res.adaptive_boundaries != nullptr,
          "adaptive ReuseCache + AdaptiveBoundary must prepare for 4-stream mHC boundary_dim=24576");

  const std::size_t h_elems = std::size_t(k_rows) * k_boundary_dim;
  const std::size_t h_tail_off = std::size_t(k_active) * k_boundary_dim;
  const std::size_t h_tail_bytes = std::size_t(k_reusable) * k_boundary_dim * sizeof(std::uint16_t);
  auto d_h = DeviceArray<std::uint16_t>::guarded(h_elems);

  auto make_boundary = [&](std::uint32_t salt) {
    std::vector<std::uint16_t> buf(h_elems);
    for (std::size_t i = 0; i < h_elems; ++i)
      buf[i] = static_cast<std::uint16_t>((((i + salt) * 2654435761u) >> 16) & 0x7fffu);
    return buf;
  };
  const auto ref_b1 = make_boundary(101u);
  const auto ref_b2 = make_boundary(202u);
  const auto ref_bmax = make_boundary(303u);

  for (int blk = 0; blk < k_blocks; ++blk) {
    if (blk == b_step1 || blk == b_step2 || blk == b_max) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      d_h.upload(blk == b_step1 ? ref_b1 : (blk == b_step2 ? ref_b2 : ref_bmax));
    }
    const plan::Position at{0, 6, blk, k_blocks, &lay};
    const attn::Rows rows =
        plan::begin_block(sc, at, res, d_state.get(), reinterpret_cast<__nv_bfloat16*>(d_h.get()), stream);
    require(rows.reuse == (blk < b_max ? attn::Reuse::store : attn::Reuse::none), "step 0 adaptive store schedule");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int expected_depths[3] = {b_step1, b_step2, b_max};
  const std::vector<std::uint16_t>* expected_refs[3] = {&ref_b1, &ref_b2, &ref_bmax};
  for (int idx = 0; idx < 3; ++idx) {
    const int step = idx + 1;
    const int target_blk = expected_depths[idx];
    d_h.poison_nan(stream);
    for (int blk = 0; blk <= target_blk; ++blk) {
      const plan::Position at{step, 6, blk, k_blocks, &lay};
      const attn::Rows rows =
          plan::begin_block(sc, at, res, d_state.get(), reinterpret_cast<__nv_bfloat16*>(d_h.get()), stream);
      require(rows.reuse == (blk < target_blk ? attn::Reuse::load : attn::Reuse::none),
              "adaptive load step depth mismatch");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_h = d_h.download();
    require(std::memcmp(got_h.data() + h_tail_off, expected_refs[idx]->data() + h_tail_off, h_tail_bytes) == 0,
            "AdaptiveBoundary 4-stream mHC boundary_dim=24576 restore mismatch at step " + std::to_string(step));
  }

  plan::begin(sc, lay, dims, res, d_state.get(), stream, false);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  d_h.check_guards("d_h");
  d_state.check_guards("d_state");
  plan::release_caches(res);
  plan::close(res);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  d_h = {};
  d_state = {};
  vram.check_clean("adaptive_boundary_mhc_24576");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger must remain clean after AdaptiveBoundary mHC test");
  std::printf("  [PASS] adaptive_boundary_mhc_24576\n");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("plan_gqa_reuse_oracle", [] {
    test_gqa_64_8_mhc_reuse_roundtrip();
    test_gqa_fail_fast_guards();
    test_reuse_cache_prepare_grow_and_recap();
    test_adaptive_boundary_mhc_24576();
  });
}

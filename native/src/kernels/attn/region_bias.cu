#include "kernels/attn/region_bias.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::attn {
namespace {

constexpr int k_dim = 128;
constexpr int k_tile = 64;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;
constexpr int k_br = k_warps * 16;
constexpr int k_chunks = k_dim / 8;
constexpr int k_iters = k_dim / 16;
constexpr int k_out_tiles = k_dim / 8;
constexpr int k_row_bytes = k_dim * 2;
constexpr int k_half_bytes = k_tile * k_row_bytes;
constexpr int k_smem_bytes = 3 * k_half_bytes;
constexpr float k_log2_e = 1.4426950408889634f;
constexpr float k_neg_sentinel = -3e38f;
constexpr float k_valid_floor = -1e30f;

static_assert(k_smem_bytes == 49152 && k_smem_bytes <= 49152, "3 half-tiles of 64x128 bf16 fit inside 48 KB SMEM");

using namespace tela::attn::ptx;

__device__ __forceinline__ std::uint32_t swiz128(int r, int c) { return swizzle_xor8(r, c, k_row_bytes); }

__device__ __forceinline__ void dot_qk_bf16(std::uint32_t k_smem, const std::uint32_t (&qa)[k_iters][4], int lane,
                                            float (&s)[8][4]) {
  const int k_key_in_16 = (lane >> 4) * 8 + (lane & 7);
  const int k_chunk_half = (lane >> 3) & 1;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
  std::uint32_t b[2][4];
  ldsm4(b[0], k_smem + swiz128(k_key_in_16, k_chunk_half));
#pragma unroll
  for (int kc = 0; kc < k_iters; ++kc) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      const int cur = (kc * 4 + nt2) & 1;
      const int nxt = kc * 4 + nt2 + 1;
      if (nxt < k_iters * 4) {
        const int nkc = nxt >> 2;
        const int nnt2 = nxt & 3;
        ldsm4(b[cur ^ 1], k_smem + swiz128(nnt2 * 16 + k_key_in_16, 2 * nkc + k_chunk_half));
      }
      mma_bf16(s[2 * nt2], qa[kc], b[cur][0], b[cur][1]);
      mma_bf16(s[2 * nt2 + 1], qa[kc], b[cur][2], b[cur][3]);
    }
  }
}

__device__ __forceinline__ void accumulate_pv_packed(std::uint32_t v_smem, const std::uint32_t (&pa)[4][4], int lane,
                                                     float (&o)[k_out_tiles][4]) {
  const int v_key = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_half = lane >> 4;
  std::uint32_t b[2][4];
  ldsm4_t(b[0], v_smem + swiz128(v_key, v_half));
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
    for (int dp = 0; dp < k_iters; ++dp) {
      const int cur = dp & 1;
      const int nxt = cur ^ 1;
      if (dp + 1 < k_iters) {
        ldsm4_t(b[nxt], v_smem + swiz128(16 * kk + v_key, 2 * (dp + 1) + v_half));
      } else if (kk + 1 < 4) {
        ldsm4_t(b[nxt], v_smem + swiz128(16 * (kk + 1) + v_key, v_half));
      }
      mma_bf16(o[2 * dp], pa[kk], b[cur][0], b[cur][1]);
      mma_bf16(o[2 * dp + 1], pa[kk], b[cur][2], b[cur][3]);
    }
  }
}

__device__ __forceinline__ void issue_kv_tile(const __nv_bfloat16* src_base, int k0, int row_limit,
                                              std::int64_t row_stride, std::uint32_t slot_base, int tid) {
  constexpr int kv_chunks = k_tile * k_chunks;
  constexpr int kv_steps = kv_chunks / k_threads;
  const bool full_rows = (k0 + k_tile <= row_limit);
  const __nv_bfloat16* tile_ptr = src_base + std::int64_t(k0) * row_stride;
#pragma unroll
  for (int st = 0; st < kv_steps; ++st) {
    const int idx = tid + st * k_threads;
    const int r = idx / k_chunks;
    const int c = idx - r * k_chunks;
    const bool valid = full_rows || (k0 + r < row_limit);
    const __nv_bfloat16* src = valid ? (tile_ptr + std::int64_t(r) * row_stride + c * 8) : src_base;
    cp_async16_z(slot_base + swiz128(r, c), src, valid ? 16 : 0);
  }
}

__device__ __forceinline__ void apply_text_bias_tile(const RegionBiasPlan& pl, int k0, int text_end, int t4,
                                                     float scale_log2, int v_idx0, int v_idx1, float (&s)[8][4]) {
  const bool has_v0 = v_idx0 >= 0;
  const bool has_v1 = v_idx1 >= 0;
  const bool has_table = (pl.text_col_to_slot != nullptr && pl.bias_table_log2 != nullptr && pl.active_text_count > 0);
  const float* bias_row0 =
      (has_v0 && has_table) ? (pl.bias_table_log2 + std::int64_t(v_idx0) * pl.active_text_count) : nullptr;
  const float* bias_row1 =
      (has_v1 && has_table) ? (pl.bias_table_log2 + std::int64_t(v_idx1) * pl.active_text_count) : nullptr;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = k0 + nt * 8 + 2 * t4;
    const int c1 = c0 + 1;
    const bool v0 = (c0 < text_end);
    const bool v1 = (c1 < text_end);
    float b00 = 0.f, b01 = 0.f, b10 = 0.f, b11 = 0.f;
    if (v0 && (has_v0 || has_v1)) {
      const float sb = pl.text_bias_log2 != nullptr ? pl.text_bias_log2[c0] : 0.f;
      const int sl = has_table ? pl.text_col_to_slot[c0] : -1;
      if (has_v0) b00 = sb + (sl >= 0 ? bias_row0[sl] : 0.f);
      if (has_v1) b10 = sb + (sl >= 0 ? bias_row1[sl] : 0.f);
    }
    if (v1 && (has_v0 || has_v1)) {
      const float sb = pl.text_bias_log2 != nullptr ? pl.text_bias_log2[c1] : 0.f;
      const int sl = has_table ? pl.text_col_to_slot[c1] : -1;
      if (has_v0) b01 = sb + (sl >= 0 ? bias_row0[sl] : 0.f);
      if (has_v1) b11 = sb + (sl >= 0 ? bias_row1[sl] : 0.f);
    }
    s[nt][0] = v0 ? (s[nt][0] * scale_log2 + b00) : -INFINITY;
    s[nt][1] = v1 ? (s[nt][1] * scale_log2 + b01) : -INFINITY;
    s[nt][2] = v0 ? (s[nt][2] * scale_log2 + b10) : -INFINITY;
    s[nt][3] = v1 ? (s[nt][3] * scale_log2 + b11) : -INFINITY;
  }
}

template <bool BiasedText>
__device__ __forceinline__ void run_range_flash(const __nv_bfloat16* k_head, const __nv_bfloat16* v_head,
                                                long long kv_row_stride, int range_begin, int range_end,
                                                const RegionBiasPlan& pl, const std::uint32_t (&qa)[k_iters][4],
                                                std::uint32_t base, float scale_log2, int tid, int v_idx0, int v_idx1,
                                                float (&m)[2], float (&l)[2], float (&o)[k_out_tiles][4]) {
  if (range_begin >= range_end) return;
  const int lane = tid & 31;
  const int t4 = lane & 3;
  const int n_tiles = (range_end - range_begin + k_tile - 1) / k_tile;
  issue_kv_tile(k_head, range_begin, range_end, kv_row_stride, base, tid);
  cp_commit();
  issue_kv_tile(v_head, range_begin, range_end, kv_row_stride, base + k_half_bytes, tid);
  cp_commit();

  int sk = 0, sv = 1, sf = 2;
  for (int t = 0; t < n_tiles; ++t) {
    cp_wait<1>();
    __syncthreads();
    if (t + 1 < n_tiles) {
      issue_kv_tile(k_head, range_begin + (t + 1) * k_tile, range_end, kv_row_stride,
                    base + std::uint32_t(sf * k_half_bytes), tid);
    }
    cp_commit();

    std::uint32_t pa[4][4];
    {
      float s[8][4];
      dot_qk_bf16(base + std::uint32_t(sk * k_half_bytes), qa, lane, s);
      const int k0 = range_begin + t * k_tile;
      if constexpr (BiasedText) {
        apply_text_bias_tile(pl, k0, range_end, t4, scale_log2, v_idx0, v_idx1, s);
      } else {
        const bool has_tail = (k0 + k_tile > range_end);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          const int c1 = c0 + 1;
          const bool v0 = !has_tail || (c0 < range_end);
          const bool v1 = !has_tail || (c1 < range_end);
          s[nt][0] = v0 ? (s[nt][0] * scale_log2) : -INFINITY;
          s[nt][1] = v1 ? (s[nt][1] * scale_log2) : -INFINITY;
          s[nt][2] = v0 ? (s[nt][2] * scale_log2) : -INFINITY;
          s[nt][3] = v1 ? (s[nt][3] * scale_log2) : -INFINITY;
        }
      }
      online_softmax_rescale<k_out_tiles>(s, 1.f, m, l, o);
      float sum[2] = {0.f, 0.f};
      const float ref0 = -m[0], ref1 = -m[1];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) pack_p_chunk<pack_bf16>(s, kk, 1.f, ref0, ref1, sum, pa[kk]);
      l[0] += sum[0];
      l[1] += sum[1];
    }

    cp_wait<1>();
    __syncthreads();
    if (t + 1 < n_tiles) {
      issue_kv_tile(v_head, range_begin + (t + 1) * k_tile, range_end, kv_row_stride,
                    base + std::uint32_t(sk * k_half_bytes), tid);
    }
    cp_commit();

    accumulate_pv_packed(base + std::uint32_t(sv * k_half_bytes), pa, lane, o);
    const int old_sk = sk, old_sv = sv, old_sf = sf;
    sk = old_sf;
    sv = old_sk;
    sf = old_sv;
  }
  cp_wait<0>();
  __syncthreads();
}

__device__ __forceinline__ void run_record_pass(const RegionBiasArgs& a, const __nv_bfloat16* k_head,
                                                const std::uint32_t (&qa)[k_iters][4], std::uint32_t base,
                                                float scale_log2, int tid, int v_idx0, int v_idx1,
                                                const float (&lse)[2]) {
  const int lane = tid & 31;
  const int t4 = lane & 3;
  const int text_end = min(a.plan.text_rows, a.kv_rows);
  const int n_tiles = (text_end + k_tile - 1) / k_tile;
  const float inv_h = 1.f / float(a.q_heads);
  const bool has_v0 = (v_idx0 >= 0) && (lse[0] > k_valid_floor);
  const bool has_v1 = (v_idx1 >= 0) && (lse[1] > k_valid_floor);

  issue_kv_tile(k_head, 0, text_end, a.kv_row_stride, base, tid);
  cp_commit();
  int cur = 0;
  for (int t = 0; t < n_tiles; ++t) {
    cp_wait<0>();
    __syncthreads();
    const int nxt = cur ^ 1;
    if (t + 1 < n_tiles) {
      issue_kv_tile(k_head, (t + 1) * k_tile, text_end, a.kv_row_stride, base + std::uint32_t(nxt * k_half_bytes), tid);
    }
    cp_commit();

    if (__any_sync(0xffffffffu, has_v0 || has_v1)) {
      float s[8][4];
      dot_qk_bf16(base + std::uint32_t(cur * k_half_bytes), qa, lane, s);
      const int k0 = t * k_tile;
      apply_text_bias_tile(a.plan, k0, text_end, t4, scale_log2, has_v0 ? v_idx0 : -1, has_v1 ? v_idx1 : -1, s);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c0 = k0 + nt * 8 + 2 * t4;
        const int c1 = c0 + 1;
        if (c0 < text_end) {
          const int rec = a.plan.record_col_to_rec[c0];
          if (rec >= 0 && rec < a.plan.num_records) {
            if (has_v0) {
              atomicAdd(a.plan.record_mass + std::size_t(rec) * std::size_t(a.plan.video_rows) + std::size_t(v_idx0),
                        ex2(s[nt][0] - lse[0]) * inv_h);
            }
            if (has_v1) {
              atomicAdd(a.plan.record_mass + std::size_t(rec) * std::size_t(a.plan.video_rows) + std::size_t(v_idx1),
                        ex2(s[nt][2] - lse[1]) * inv_h);
            }
          }
        }
        if (c1 < text_end) {
          const int rec = a.plan.record_col_to_rec[c1];
          if (rec >= 0 && rec < a.plan.num_records) {
            if (has_v0) {
              atomicAdd(a.plan.record_mass + std::size_t(rec) * std::size_t(a.plan.video_rows) + std::size_t(v_idx0),
                        ex2(s[nt][1] - lse[0]) * inv_h);
            }
            if (has_v1) {
              atomicAdd(a.plan.record_mass + std::size_t(rec) * std::size_t(a.plan.video_rows) + std::size_t(v_idx1),
                        ex2(s[nt][3] - lse[1]) * inv_h);
            }
          }
        }
      }
    }
    cur = nxt;
  }
  cp_wait<0>();
}

template <bool WithRecord>
__global__ void __launch_bounds__(k_threads, 2)
    attend_region_bias_kernel(TELA_GRID_CONSTANT RegionBiasArgs a, float scale_log2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  tela::kernels::pdl_wait();
  extern __shared__ __align__(128) unsigned char smem[];
  const std::uint32_t base = to_smem(smem);
  const int tid = int(threadIdx.x);

  {
    const int q_block0 = int(blockIdx.x) * k_br;
    const __nv_bfloat16* q_head = a.q + std::int64_t(int(blockIdx.y)) * a.head_stride;
    constexpr int q_chunks = k_br * k_chunks;
#pragma unroll
    for (int idx = tid; idx < q_chunks; idx += k_threads) {
      const int r = idx / k_chunks;
      const int c = idx - r * k_chunks;
      const int qr = q_block0 + r;
      const bool valid = qr < a.q_rows;
      const __nv_bfloat16* src = valid ? (q_head + std::int64_t(qr) * a.q_row_stride + c * 8) : q_head;
      cp_async16_z(base + swiz128(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  std::uint32_t qa[k_iters][4];
  {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_iters; ++kc) ldsm4(qa[kc], base + swiz128(warp * 16 + row_in_16, 2 * kc + half));
  }
  __syncthreads();

  const int kv_h = int(blockIdx.y) / (a.q_heads / a.kv_heads);
  const __nv_bfloat16* k_head = a.k + std::int64_t(kv_h) * a.head_stride;
  const __nv_bfloat16* v_head = a.v + std::int64_t(kv_h) * a.head_stride;

  float o[k_out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < k_out_tiles; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {k_neg_sentinel, k_neg_sentinel};
  float l[2] = {0.f, 0.f};

  const int text_end = min(a.plan.text_rows, a.kv_rows);
  run_range_flash<false>(k_head, v_head, a.kv_row_stride, text_end, a.kv_rows, a.plan, qa, base, scale_log2, tid, -1,
                         -1, m, l, o);

  const int q_row0 = int(blockIdx.x) * k_br + (tid >> 5) * 16 + ((tid & 31) >> 2);
  const int q_row1 = q_row0 + 8;
  const int v_end = a.plan.video_begin + a.plan.video_rows;
  const int v_idx0 = (q_row0 < a.q_rows && q_row0 >= a.plan.video_begin && q_row0 < v_end) ? (q_row0 - a.plan.video_begin) : -1;
  const int v_idx1 = (q_row1 < a.q_rows && q_row1 >= a.plan.video_begin && q_row1 < v_end) ? (q_row1 - a.plan.video_begin) : -1;

  run_range_flash<true>(k_head, v_head, a.kv_row_stride, 0, text_end, a.plan, qa, base, scale_log2, tid, v_idx0, v_idx1,
                        m, l, o);

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
  {
    const int t4 = tid & 3;
    const int h = int(blockIdx.y);
    const int q_rows_pair[2] = {q_row0, q_row1};
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int qr = q_rows_pair[rr];
      if (qr >= a.q_rows) continue;
      const float inv = l[rr] > 0.f ? (1.f / l[rr]) : 0.f;
      __nv_bfloat16* dst = a.out + std::int64_t(qr) * a.out_row_stride + std::int64_t(h) * a.head_stride + 2 * t4;
#pragma unroll
      for (int nt = 0; nt < k_out_tiles; ++nt) {
        *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
            __floats2bfloat162_rn(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
      }
    }
  }

  if constexpr (WithRecord) {
    if (__syncthreads_or(v_idx0 >= 0 || v_idx1 >= 0)) {
      const float lse[2] = {
          (l[0] > 0.f && m[0] > k_valid_floor) ? (m[0] + log2f(l[0])) : k_neg_sentinel,
          (l[1] > 0.f && m[1] > k_valid_floor) ? (m[1] + log2f(l[1])) : k_neg_sentinel,
      };
      run_record_pass(a, k_head, qa, base, scale_log2, tid, v_idx0, v_idx1, lse);
    }
  }
  tela::kernels::pdl_launch_dependents();
#else
  (void)a;
  (void)scale_log2;
  __trap();
#endif
}

std::size_t strided_bf16_span_bytes(int rows, long long stride, int heads, long long head_stride) {
  if (rows <= 0) return 0;
  return (std::size_t(rows - 1) * std::size_t(stride) + std::size_t(heads - 1) * std::size_t(head_stride) +
          std::size_t(k_dim)) *
         sizeof(__nv_bfloat16);
}

}  // namespace

void region_bias(const RegionBiasArgs& args, cudaStream_t stream) {
  TELA_CHECK(args.q_rows >= 0 && args.kv_rows >= 0, "attn::region_bias: row counts must be non-negative");
  if (args.q_rows == 0) return;
  TELA_CHECK(tela::kernels::device_cc() >= 80, "attn::region_bias: requires Ampere (sm_80) or newer for BF16 MMA");
  TELA_CHECK(args.q && args.k && args.v && args.out, "attn::region_bias: null q, k, v, or out pointer");
  TELA_CHECK(args.head_dim == k_dim, "attn::region_bias: unsupported head_dim " + std::to_string(args.head_dim));
  const int kv_rows = args.kv_rows > 0 ? args.kv_rows : args.q_rows;
  TELA_CHECK(args.kv_heads >= 0, "attn::region_bias: kv_heads must be non-negative");
  const int kv_heads = args.kv_heads > 0 ? args.kv_heads : args.q_heads;
  TELA_CHECK(kv_rows > 0, "attn::region_bias: kv_rows must be positive");
  TELA_CHECK(args.q_heads > 0 && kv_heads > 0 && args.q_heads % kv_heads == 0,
             "attn::region_bias: invalid q_heads/kv_heads");
  TELA_CHECK(args.head_stride >= 0 && args.q_row_stride >= 0 && args.kv_row_stride >= 0 && args.out_row_stride >= 0,
             "attn::region_bias: strides must be non-negative");

  RegionBiasArgs norm = args;
  norm.kv_rows = kv_rows;
  norm.kv_heads = kv_heads;
  if (norm.head_stride == 0) norm.head_stride = k_dim;
  if (norm.q_row_stride == 0) norm.q_row_stride = 1LL * norm.q_heads * norm.head_stride;
  if (norm.kv_row_stride == 0) norm.kv_row_stride = 1LL * norm.kv_heads * norm.head_stride;
  if (norm.out_row_stride == 0) norm.out_row_stride = 1LL * norm.q_heads * norm.head_stride;
  TELA_CHECK(norm.head_stride >= k_dim, "attn::region_bias: head_stride smaller than head_dim");
  TELA_CHECK(norm.q_row_stride >= 1LL * norm.q_heads * norm.head_stride &&
                 norm.kv_row_stride >= 1LL * norm.kv_heads * norm.head_stride &&
                 norm.out_row_stride >= 1LL * norm.q_heads * norm.head_stride,
             "attn::region_bias: row stride smaller than heads * head_stride");
  TELA_CHECK((norm.head_stride % 8) == 0 && (norm.q_row_stride % 8) == 0 && (norm.kv_row_stride % 8) == 0 &&
                 (norm.out_row_stride % 2) == 0,
             "attn::region_bias: q/kv/head strides must be multiples of 8 elements and out_row_stride a multiple of 2");
  TELA_CHECK(tela::kernels::is_aligned16(norm.q) && tela::kernels::is_aligned16(norm.k) &&
                 tela::kernels::is_aligned16(norm.v) && (reinterpret_cast<std::uintptr_t>(norm.out) & 3u) == 0u,
             "attn::region_bias: q, k, v must be 16-byte aligned and out 4-byte aligned");

  const std::size_t q_bytes = strided_bf16_span_bytes(norm.q_rows, norm.q_row_stride, norm.q_heads, norm.head_stride);
  const std::size_t kv_bytes = strided_bf16_span_bytes(norm.kv_rows, norm.kv_row_stride, norm.kv_heads, norm.head_stride);
  const std::size_t out_bytes =
      strided_bf16_span_bytes(norm.q_rows, norm.out_row_stride, norm.q_heads, norm.head_stride);
  TELA_CHECK(!overlaps(norm.out, out_bytes, norm.q, q_bytes) && !overlaps(norm.out, out_bytes, norm.k, kv_bytes) &&
                 !overlaps(norm.out, out_bytes, norm.v, kv_bytes),
             "attn::region_bias: out must be disjoint from q, k, and v");

  const RegionBiasPlan& pl = norm.plan;
  TELA_CHECK(pl.text_rows >= 0 && pl.text_rows <= norm.kv_rows, "attn::region_bias: text_rows out of [0, kv_rows]");
  TELA_CHECK(pl.video_begin >= 0 && pl.video_rows >= 0 && pl.video_begin + pl.video_rows <= norm.q_rows,
             "attn::region_bias: video query span out of [0, q_rows]");
  if (pl.active_text_count > 0) {
    TELA_CHECK(pl.text_col_to_slot != nullptr && pl.bias_table_log2 != nullptr,
               "attn::region_bias: active_text_count > 0 requires text_col_to_slot and bias_table_log2");
  }
  if (pl.num_records > 0) {
    TELA_CHECK(pl.record_mass != nullptr && pl.record_col_to_rec != nullptr,
               "attn::region_bias: num_records > 0 requires record_mass and record_col_to_rec");
  }

  TELA_CHECK(std::isfinite(norm.scale) && norm.scale >= 0.f,
             "attn::region_bias: scale must be finite and non-negative");
  const float eff_scale = norm.scale > 0.f ? norm.scale : (1.f / std::sqrt(float(k_dim)));
  const float scale_log2 = eff_scale * k_log2_e;

  const dim3 grid(std::uint32_t(div_up(norm.q_rows, k_br)), std::uint32_t(norm.q_heads));
  const bool want_rec = pl.has_record() && pl.text_rows > 0 && pl.video_rows > 0;
  if (want_rec) {
    configure_smem<attend_region_bias_kernel<true>, true>(k_smem_bytes);
    CUDA_CHECK(tela::kernels::pdl_launch(attend_region_bias_kernel<true>, grid, dim3(k_threads), k_smem_bytes, stream,
                                         tela::kernels::device_supports_pdl(), norm, scale_log2));
  } else {
    configure_smem<attend_region_bias_kernel<false>, true>(k_smem_bytes);
    CUDA_CHECK(tela::kernels::pdl_launch(attend_region_bias_kernel<false>, grid, dim3(k_threads), k_smem_bytes, stream,
                                         tela::kernels::device_supports_pdl(), norm, scale_log2));
  }
}

}  // namespace tela::attn

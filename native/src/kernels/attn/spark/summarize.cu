#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/common/launch.cuh"

#include "core/check.h"

namespace tela::attn::spark {
namespace {

constexpr int warps = 8, threads = warps * 32;

// XOR-swizzled bf16x2 SMEM + padded scores[4][17] + bank-free uint4 vt + head-major grid eliminate conflicts & L2 thrash.
template <bool is_qkv, bool is_fp8_v, bool fuse_pool>
__global__ void __launch_bounds__(threads, 4)
    quantize_summarize_kv_kernel(const Source src, Buffers b, const std::int32_t* key_permutation,
                                 const std::int32_t* order, int rows, int tiles, int padded, int video_tokens,
                                 int heads) {
  __shared__ __align__(16) union {
    __nv_bfloat162 bf16[tile][head_dim / 2];
    uint4 vt[head_dim * 4];
  } smem;
  __shared__ float scores[4][17];
  __shared__ int e_row[tile];
  __shared__ float warp_red[warps];
  __shared__ float warp_kmax[warps];
  __shared__ float warp_pmax[warps];
  __shared__ __align__(16) std::int8_t sm_kbytes[head_dim];
  __shared__ __align__(16) std::int8_t sm_pbytes[head_dim];
  __shared__ float smax, sden;
  tela::kernels::pdl_wait();

  const int h = int(blockIdx.x);
  const int kb = int(blockIdx.y);
  if (h >= heads || kb >= tiles) return;
  const long long kv_stride = src.kv_row_stride > 0 ? src.kv_row_stride : src.row_stride;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, rows - t0);

  const float4 km4 = *reinterpret_cast<const float4*>(b.k_mean + h * head_dim + 4 * lane);
  const float4 an4 = *reinterpret_cast<const float4*>(b.anchor + h * head_dim + 4 * lane);

  const std::size_t k_first = std::size_t(h) * tiles * tile + std::size_t(kb) * tile;
  for (int p = warp; p < tile; p += warps) {
    const int s = key_of(p);
    if (s < len) {
      const int e = map_row(t0 + s, key_permutation, order, rows, video_tokens, h);
      if (lane == 0) e_row[s] = e;
      uint2 packed;
      float x[4];
      if constexpr (is_qkv) {
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
        packed = pack_bf16x4(x);
        unpack_bf16x4(packed, x);
      } else {
        packed = l2::load_u32x2_cs(src.k + std::size_t(e) * kv_stride + h * src.head_stride + 4 * lane);
        unpack_bf16x4(packed, x);
      }
      const int col_pair = (2 * lane) ^ ((s >> 4) << 3);
      *reinterpret_cast<uint2*>(&smem.bf16[s][col_pair]) = packed;
      const float d0 = x[0] - km4.x, d1 = x[1] - km4.y, d2 = x[2] - km4.z, d3 = x[3] - km4.w;
      float a = fmaxf(fmaxf(fabsf(d0), fabsf(d1)), fmaxf(fabsf(d2), fabsf(d3)));
      float dot = fmaf(x[0], an4.x, fmaf(x[1], an4.y, fmaf(x[2], an4.z, x[3] * an4.w)));
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        dot += __shfl_xor_sync(0xffffffffu, dot, o);
      }
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) {
        b.k_scale[k_first + p] = make_float2(scale, 0.f);
        scores[s >> 4][s & 15] = dot * k_scale_log2;
      }
      const float inv = 1.f / scale;
      l2::store_u32_cs(b.k + (k_first + p) * head_dim + permute_dim(4 * lane),
                       pack_clamped_s8x4(d0, d1, d2, d3, inv));
    } else {
      if (lane == 0) b.k_scale[k_first + p] = make_float2(0.f, k_neg);
      l2::store_u32_cs(b.k + (k_first + p) * head_dim + permute_dim(4 * lane), 0u);
    }
  }
  __syncthreads();

  if (tid < 32) {
    const int i0 = tid, i1 = tid + 32;
    const float s0 = i0 < len ? scores[i0 >> 4][i0 & 15] : k_neg;
    const float s1 = i1 < len ? scores[i1 >> 4][i1 & 15] : k_neg;
    float m = fmaxf(s0, s1);
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    const float e0 = i0 < len ? exp2f(s0 - m) : 0.f;
    const float e1 = i1 < len ? exp2f(s1 - m) : 0.f;
    if (i0 < len) scores[i0 >> 4][i0 & 15] = e0;
    if (i1 < len) scores[i1 >> 4][i1 & 15] = e1;
    float den = e0 + e1;
#pragma unroll
    for (int off = 16; off; off >>= 1) den += __shfl_xor_sync(0xffffffffu, den, off);
    if (tid == 0) smax = m, sden = den;
  }
  __syncthreads();

  const int q_slice = tid & 3;
  const int ch2 = tid >> 2;
  const int col_swz = ch2 ^ (q_slice << 3);
  const int i_beg = q_slice * 16;
  const int i_end = min(i_beg + 16, len);
  float sk0 = 0.f, sk1 = 0.f, pm0 = 0.f, pm1 = 0.f;
#pragma unroll 4
  for (int i = i_beg; i < i_end; ++i) {
    const float2 kf = __bfloat1622float2(smem.bf16[i][col_swz]);
    const float sc_i = scores[q_slice][i - i_beg];
    sk0 = fmaf(sc_i, kf.x, sk0);
    sk1 = fmaf(sc_i, kf.y, sk1);
    if constexpr (fuse_pool) {
      pm0 += kf.x;
      pm1 += kf.y;
    }
  }
  sk0 += __shfl_xor_sync(0xffffffffu, sk0, 1);
  sk0 += __shfl_xor_sync(0xffffffffu, sk0, 2);
  sk1 += __shfl_xor_sync(0xffffffffu, sk1, 1);
  sk1 += __shfl_xor_sync(0xffffffffu, sk1, 2);
  if constexpr (fuse_pool) {
    pm0 += __shfl_xor_sync(0xffffffffu, pm0, 1);
    pm0 += __shfl_xor_sync(0xffffffffu, pm0, 2);
    pm1 += __shfl_xor_sync(0xffffffffu, pm1, 1);
    pm1 += __shfl_xor_sync(0xffffffffu, pm1, 2);
  }

  const float sden_v = sden;
  const float2 km2 = *reinterpret_cast<const float2*>(b.k_mean + h * head_dim + 2 * ch2);
  const float2 an2 = *reinterpret_cast<const float2*>(b.anchor + h * head_dim + 2 * ch2);
  const float sk_n0 = sk0 / sden_v, sk_n1 = sk1 / sden_v;
  const float sk_q0 = __bfloat162float(__float2bfloat16(sk_n0)) - km2.x;
  const float sk_q1 = __bfloat162float(__float2bfloat16(sk_n1)) - km2.y;
  float prod = (q_slice == 0) ? fmaf(an2.x, sk_n0, an2.y * sk_n1) : 0.f;
  float kmax = (q_slice == 0) ? fmaxf(fabsf(sk_q0), fabsf(sk_q1)) : 0.f;
  float pm_q0 = 0.f, pm_q1 = 0.f, pmax = 0.f;
  if constexpr (fuse_pool) {
    const float inv_len = 1.f / static_cast<float>(len);
    pm_q0 = pm0 * inv_len - km2.x;
    pm_q1 = pm1 * inv_len - km2.y;
    pmax = (q_slice == 0) ? fmaxf(fabsf(pm_q0), fabsf(pm_q1)) : 0.f;
  }
#pragma unroll
  for (int off = 4; off < 32; off <<= 1) {
    prod += __shfl_xor_sync(0xffffffffu, prod, off);
    kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, off));
    if constexpr (fuse_pool) pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, off));
  }
  if (lane == 0) {
    warp_red[warp] = prod;
    warp_kmax[warp] = kmax;
    if constexpr (fuse_pool) warp_pmax[warp] = pmax;
  }
  __syncthreads();

  float tot_kmax = warp_kmax[0];
  float tot_pmax = 0.f;
  if constexpr (fuse_pool) tot_pmax = warp_pmax[0];
#pragma unroll
  for (int w = 1; w < warps; ++w) {
    tot_kmax = fmaxf(tot_kmax, warp_kmax[w]);
    if constexpr (fuse_pool) tot_pmax = fmaxf(tot_pmax, warp_pmax[w]);
  }
  const float k_scale = fmaxf(tot_kmax / 127.0f, 1e-8f);
  const float p_scale = fmaxf(tot_pmax / 127.0f, 1e-12f);
  const int physical = (kb / tile) * tile + slot_of(kb % tile);
  if (tid == 0) {
    float tot_prod = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w) tot_prod += warp_red[w];
    const float slm_val = smax + log2f(sden) - tot_prod * k_scale_log2;
    b.summary_scale[std::size_t(h) * padded + physical] = make_float2(k_scale, slm_val);
    if constexpr (fuse_pool) b.pool_scale[std::size_t(h) * padded + kb] = p_scale;
  }
  if (q_slice == 0) {
    const float inv_ks = 1.f / k_scale;
    sm_kbytes[permute_dim(2 * ch2)] = to_int8(sk_q0, inv_ks);
    sm_kbytes[permute_dim(2 * ch2 + 1)] = to_int8(sk_q1, inv_ks);
    if constexpr (fuse_pool) {
      const float inv_ps = 1.f / p_scale;
      sm_pbytes[permute_dim(2 * ch2)] = to_int8(pm_q0, inv_ps);
      sm_pbytes[permute_dim(2 * ch2 + 1)] = to_int8(pm_q1, inv_ps);
    }
  }

  for (int i = warp; i < len; i += warps) {
    const int e = e_row[i];
    const int col_pair = (2 * lane) ^ ((i >> 4) << 3);
    *reinterpret_cast<uint2*>(&smem.bf16[i][col_pair]) =
        l2::load_u32x2_cs(src.v + std::size_t(e) * kv_stride + h * src.head_stride + 4 * lane);
  }
  __syncthreads();

  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  if (tid < head_dim / 16) {
    l2::st16<l2::Evict::first>(b.summary_k + (std::size_t(h) * padded + physical) * head_dim + tid * 16,
                               reinterpret_cast<const uint4*>(sm_kbytes)[tid], pol);
    if constexpr (fuse_pool) {
      l2::st16<l2::Evict::first>(b.pool_k + (std::size_t(h) * padded + kb) * head_dim + tid * 16,
                                 reinterpret_cast<const uint4*>(sm_pbytes)[tid], pol);
    }
  }

  const float2 vs2 = *reinterpret_cast<const float2*>(b.v_scale + h * head_dim + 2 * ch2);
  const float inv_vs0 = 1.f / vs2.x, inv_vs1 = 1.f / vs2.y;
  uint32_t vq0[4], vq1[4];
  float sv0 = 0.f, sv1 = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    uint32_t w0 = 0u, w1 = 0u;
    const int base_i = i_beg + g * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = base_i + j;
      if (i < len) {
        const float2 vf = __bfloat1622float2(smem.bf16[i][col_swz]);
        const float sc_i = scores[q_slice][g * 4 + j];
        sv0 = fmaf(sc_i, vf.x, sv0);
        sv1 = fmaf(sc_i, vf.y, sv1);
        w0 |= static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(vf.x, inv_vs0))) << (j * 8);
        w1 |= static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(vf.y, inv_vs1))) << (j * 8);
      }
    }
    if constexpr (is_fp8_v) {
      w0 = s8x4_to_e4m3x4(w0);
      w1 = s8x4_to_e4m3x4(w1);
    }
    vq0[g] = w0;
    vq1[g] = w1;
  }
  __syncthreads();

  const uint4 uq0 = make_uint4(vq0[0], vq0[1], vq0[2], vq0[3]);
  const uint4 uq1 = make_uint4(vq1[0], vq1[1], vq1[2], vq1[3]);
  const int odd = ch2 & 1;
  smem.vt[(2 * ch2 + odd) * 4 + q_slice] = odd ? uq1 : uq0;
  smem.vt[(2 * ch2 + (odd ^ 1)) * 4 + q_slice] = odd ? uq0 : uq1;

  sv0 += __shfl_xor_sync(0xffffffffu, sv0, 1);
  sv0 += __shfl_xor_sync(0xffffffffu, sv0, 2);
  sv1 += __shfl_xor_sync(0xffffffffu, sv1, 1);
  sv1 += __shfl_xor_sync(0xffffffffu, sv1, 2);
  if (q_slice == 0) {
    auto store_sv = [&](int ch_idx, float sv_sum, float inv_vs) {
      const __nv_bfloat16 sv_bf = __float2bfloat16(sv_sum / sden_v);
      std::int8_t sv_q = to_int8(__bfloat162float(sv_bf), inv_vs);
      if constexpr (is_fp8_v) sv_q = s8_to_e4m3(sv_q);
      std::int8_t* sv_row = b.summary_v + ((std::size_t(h) * (padded / tile) + (kb / tile)) * head_dim + ch_idx) * tile;
      sv_row[kb % tile] = sv_q;
      if (kb == tiles - 1) {
        const int rem = tiles % tile;
        if (rem != 0) {
          for (int col = rem; col < tile; ++col) sv_row[col] = 0;
        }
      }
    };
    store_sv(2 * ch2, sv0, inv_vs0);
    store_sv(2 * ch2 + 1, sv1, inv_vs1);
  }
  __syncthreads();

  std::int8_t* v_dst = b.v_t + (std::size_t(h) * tiles + kb) * (head_dim * tile);
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int c_out = rep * 64 + c_sub;
    l2::st16<l2::Evict::first>(v_dst + c_out * tile + q4 * 16, smem.vt[c_out * 4 + q4], pol);
  }

  if (kb == tiles - 1) {
    const int rem = tiles % tile;
    if (rem != 0) {
      const int g_base = (kb / tile) * tile;
      for (int col = rem; col < tile; ++col) {
        const int pad_phys = g_base + slot_of(col);
        if (tid < head_dim / 16) {
          *reinterpret_cast<uint4*>(b.summary_k + (std::size_t(h) * padded + pad_phys) * head_dim + tid * 16) =
              make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid == 0) b.summary_scale[std::size_t(h) * padded + pad_phys] = make_float2(0.f, k_neg);
      }
    }
  }
  tela::kernels::pdl_launch_dependents();
}

template <bool is_qkv, bool is_fp8_v, bool fuse_pool>
void launch_summarize(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                      const std::int32_t* order, const Buffers& b, cudaStream_t stream) {
  const int kv_heads = dims.eff_kv_heads();
  kernels::configure_smem<quantize_summarize_kv_kernel<is_qkv, is_fp8_v, fuse_pool>, true>(0);
  quantize_summarize_kv_kernel<is_qkv, is_fp8_v, fuse_pool>
      <<<dim3(kv_heads, dims.tiles), threads, 0, stream>>>(
          src, b, key_permutation, order, dims.rows, dims.tiles, dims.padded, dims.video_tokens, kv_heads);
  CUDA_CHECK(cudaGetLastError());
}

}

void quantize_and_summarize_kv(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                               const std::int32_t* order, const Buffers& b, cudaStream_t stream,
                               bool is_fp8_v, bool fuse_pool) {
  const bool qkv = (src.input == Input::qkv);
  auto run = [&]<bool Q, bool F, bool P>() {
    launch_summarize<Q, F, P>(src, dims, key_permutation, order, b, stream);
  };
  auto run_fp = [&]<bool Q, bool F>() { fuse_pool ? run.template operator()<Q, F, true>() : run.template operator()<Q, F, false>(); };
  auto run_q = [&]<bool Q>() { is_fp8_v ? run_fp.template operator()<Q, true>() : run_fp.template operator()<Q, false>(); };
  qkv ? run_q.template operator()<true>() : run_q.template operator()<false>();
}

}

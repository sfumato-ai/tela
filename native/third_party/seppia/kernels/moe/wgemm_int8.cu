#include "cuda/check.h"
#include "core/check.h"
#include "kernels/common/numerics.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {

bool wgemm_int8_block32_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                                  const LaunchConfig& policy, const Shape& shape) noexcept;
bool wgemm_int8_bf16_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                               const LaunchConfig& policy, const Shape& shape) noexcept;

namespace {

using namespace detail;

constexpr float k_e2m1_int_scale = 20.0f;

template <bool k_is_fp8>
__device__ __forceinline__ uint2 pack_8bit_x8(const float (&f)[8], float inv_s) {
    if constexpr (k_is_fp8) {
        return make_uint2(
            fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
    } else {
        return make_uint2(f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                          f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
    }
}

template <bool k_is_fp8, int k_cols, int k_lanes>
__global__ void __launch_bounds__(256)
quantize_8bit_row_kernel(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ out,
                         float* __restrict__ scales) {
    static_assert(k_cols % (8 * k_lanes) == 0);
    constexpr int k_u4 = k_cols / (8 * k_lanes);
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * (256 / k_lanes) + (tid / k_lanes);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * k_cols);
    uint4 buf[k_u4];
    __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        const uint4 v = pdl_load_gpu_relaxed_u4(xr + i * k_lanes + lane);
        buf[i] = v;
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w)));
    }
    const float2 fm = __bfloat1622float2(vmax);
    float amax = fmaxf(fm.x, fm.y);
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }
    float scale = 0.0f;
    float inv_s = 0.0f;
    const bool valid = valid_quant_amax(amax);
    quant_scale_pair(amax, k_qmax, scale, inv_s);
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * k_cols);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        if (!valid) {
            qr[i * k_lanes + lane] = make_uint2(0u, 0u);
            continue;
        }
        float f[8];
        unpack_bf16x8(buf[i], f);
        qr[i * k_lanes + lane] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <bool k_is_fp8>
__global__ void __launch_bounds__(256)
quantize_8bit_generic_kernel(const uint16_t* __restrict__ x, int rows, int cols,
                             uint8_t* __restrict__ out, float* __restrict__ scales) {
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(pdl_load_gpu_relaxed_u4(xr + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    float scale = 0.0f;
    float inv_s = 0.0f;
    const bool valid = valid_quant_amax(amax);
    quant_scale_pair(amax, k_qmax, scale, inv_s);
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * cols);
    for (int i = lane; i < cols8; i += 32) {
        if (!valid) {
            qr[i] = make_uint2(0u, 0u);
            continue;
        }
        float f[8];
        unpack_bf16x8(pdl_load_gpu_relaxed_u4(xr + i), f);
        qr[i] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

__device__ const uint8_t k_e4m3_to_s8_q4[256] = {
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x02u, 0x02u, 0x02u, 0x02u,
    0x02u, 0x02u, 0x03u, 0x03u, 0x03u, 0x03u, 0x04u, 0x04u, 0x04u, 0x05u, 0x05u, 0x06u, 0x06u, 0x07u, 0x07u, 0x08u,
    0x08u, 0x09u, 0x0Au, 0x0Bu, 0x0Cu, 0x0Du, 0x0Eu, 0x0Fu, 0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1Au, 0x1Cu, 0x1Eu,
    0x20u, 0x24u, 0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x48u, 0x50u, 0x58u, 0x60u, 0x68u, 0x70u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFEu, 0xFEu, 0xFEu, 0xFEu,
    0xFEu, 0xFEu, 0xFDu, 0xFDu, 0xFDu, 0xFDu, 0xFCu, 0xFCu, 0xFCu, 0xFBu, 0xFBu, 0xFAu, 0xFAu, 0xF9u, 0xF9u, 0xF8u,
    0xF8u, 0xF7u, 0xF6u, 0xF5u, 0xF4u, 0xF3u, 0xF2u, 0xF1u, 0xF0u, 0xEEu, 0xECu, 0xEAu, 0xE8u, 0xE6u, 0xE4u, 0xE2u,
    0xE0u, 0xDCu, 0xD8u, 0xD4u, 0xD0u, 0xCCu, 0xC8u, 0xC4u, 0xC0u, 0xB8u, 0xB0u, 0xA8u, 0xA0u, 0x98u, 0x90u, 0x00u,
};

__device__ __forceinline__ uint32_t e4m3x4_to_s8x4_lut(uint32_t u) {
    const uint32_t b0 = __ldg(&k_e4m3_to_s8_q4[u & 0xFFu]);
    const uint32_t b1 = __ldg(&k_e4m3_to_s8_q4[(u >> 8) & 0xFFu]);
    const uint32_t b2 = __ldg(&k_e4m3_to_s8_q4[(u >> 16) & 0xFFu]);
    const uint32_t b3 = __ldg(&k_e4m3_to_s8_q4[u >> 24]);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

constexpr int int8_smem_bytes(int fmt, int k, int tm) noexcept {
    if (tm <= 32) {
        const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
        const int w_stages = 3;
        const int sc_bytes = fmt == k_fmt_nvfp4 ? 0 : k_tn * (k / 32);
        return a_stages * tm * 128 + w_stages * k_tn * 80 + sc_bytes;
    }
    const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stride = fmt == k_fmt_nvfp4 ? 48 : 80;
    return a_stages * tm * 64 + w_stages * k_tn * w_stride;
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmInt8Cfg {
    static constexpr int k_bk = k_tm <= 32 ? 128 : 64;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_mt_max = k_tm / 16;
    static constexpr int k_as = k_fmt == k_fmt_nvfp4 ? 3 : 2;
    static constexpr int k_ws = (k_fmt == k_fmt_nvfp4 || k_tm <= 32) ? 3 : 2;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = (k_tm <= 32 || k_fmt == k_fmt_mxfp8) ? 64 : 32;
    static constexpr int k_wstride_bytes = (k_tm > 32 && k_fmt == k_fmt_nvfp4) ? 48 : 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes =
        (k_tm <= 32 && k_fmt == k_fmt_mxfp8) ? (k_tn * k_scale_row_bytes) : 0;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static constexpr int k_min_blocks = 2;
    static_assert((k_k == 0 || (k_k % 128 == 0 && k_scale_row_bytes % 4 == 0)) &&
                  k_smem_bytes <= 49152);
};

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, GatedAct k_act,
          bool k_split = false, bool k_nongated = false>
__global__ void __launch_bounds__(k_nt, WgemmInt8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_int8_kernel(const Wgemm8BitArgs<int8_t> g) {
    static_assert(!(k_split && k_nongated));
    static_assert(!k_nongated || k_mode == WgemmMode::up);
    static_assert(kH == 0 || k_act != GatedAct::swiglu7);
    using C = WgemmInt8Cfg<k_fmt, k_k, k_tm>;
    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_mode == WgemmMode::up ? (k_nongated ? inter : 2 * inter) : hidden;
    const int ntiles_n = ne / k_tn;
    const int code_row_bytes =
        k_k > 0 ? C::k_code_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 2 : k_cols);
    const int scale_row_bytes =
        k_k > 0 ? C::k_scale_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 16 : k_cols / 32);
    const int sc_bytes = (k_tm <= 32 && k_fmt == k_fmt_mxfp8) ? (k_tn * scale_row_bytes) : 0;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileArgs tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int w_n0 = (k_mode == WgemmMode::up && k_split) ? (n_tile * 64) : n0;
    const int64_t exp_row0 = static_cast<int64_t>(e) * ne;
    const uint8_t* code_tile = g.codes + (exp_row0 + w_n0) * code_row_bytes;
    const int64_t second_half_bytes = (k_mode == WgemmMode::up && k_split)
                                          ? (static_cast<int64_t>(inter) * code_row_bytes)
                                          : (static_cast<int64_t>(64) * code_row_bytes);
    const uint8_t* scales_base = static_cast<const uint8_t*>(g.scales);
    const int64_t second_half_scale_rows =
        (k_mode == WgemmMode::up && k_split) ? static_cast<int64_t>(inter) : int64_t{64};

    if constexpr (k_tm <= 32 && k_fmt == k_fmt_mxfp8) {
        const int sc_shift = g.sc_row_shift;
        for (int id = tid; id < sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / scale_row_bytes;
            const int col = (id * 4) % scale_row_bytes;
            const int64_t g_row =
                exp_row0 + w_n0 +
                ((row < 64) ? static_cast<int64_t>(row)
                            : (static_cast<int64_t>(row - 64) + second_half_scale_rows));
            cp_async4(sc_smem + id * 4,
                      scales_base + (g_row >> sc_shift) * scale_row_bytes + col);
        }
    }

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 =
        C::k_bk == 64 ? swizzle_a64(tid >> 2, tid & 3)
                      : static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    const uint32_t a_off0 =
        C::k_bk == 64 ? swizzle_a64(lane & 15, lane >> 4)
                      : static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const int w_r = tid / k_cpr;
    const uint8_t* wsrc =
        code_tile +
        ((w_r < 64) ? (static_cast<int64_t>(w_r) * code_row_bytes)
                    : (static_cast<int64_t>(w_r - 64) * code_row_bytes + second_half_bytes)) +
        (tid % k_cpr) * 16;
    const uint32_t wdst0 =
        static_cast<uint32_t>(w_r * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const int64_t s_row =
        exp_row0 + w_n0 + ((tid < 64) ? static_cast<int64_t>(tid)
                                      : (static_cast<int64_t>(tid - 64) + second_half_scale_rows));
    const uint8_t* ssrc =
        (k_fmt == k_fmt_nvfp4) ? (scales_base + s_row * scale_row_bytes) : nullptr;

    constexpr int k_a_iters = C::k_bk == 64 ? (k_tm / 64) : (k_tm / 32);
    constexpr int k_a_rstep = C::k_bk == 64 ? 64 : 32;
    const int8_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = (C::k_bk == 64 ? (tid >> 2) : (tid >> 3)) + k_a_rstep * i;
        const int rr = r < n ? r : 0;
        const int8_t* arow = k_mode == WgemmMode::up
                                 ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols)
                                 : (g.a + static_cast<std::size_t>(pb + rr) * k_cols);
        asrc[i] = arow + (C::k_bk == 64 ? (tid & 3) : (tid & 7)) * 16;
        if (r < n) asz_mask |= (1u << i);
    }
    auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * k_a_rstep * C::k_bk),
                       asrc[i], (asz_mask & (1u << i)) ? 16 : 0);
            asrc[i] += C::k_bk;
        }
    };
    auto load_w = [&](uint32_t w_slot) SEPPIA_INLINE_LAMBDA {
        unsigned char* ws = w_smem + w_slot;
        cp_async16(ws + wdst0, wsrc);
        if constexpr (k_cpr == 4) {
            cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * C::k_wstride_bytes),
                       wsrc + second_half_bytes);
        }
        wsrc += C::k_wcode_bytes;
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                if constexpr (k_tm <= 32) {
                    cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 8;
                } else {
                    cp_async4(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 4;
                }
            }
        }
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    if constexpr (k_fmt == k_fmt_nvfp4) {
        if (n_ks > 1) {
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
        }
        cp_async_commit();
    } else if constexpr (k_tm <= 32) {
        load_w(static_cast<uint32_t>(C::k_w_bytes));
        cp_async_commit();
    }

    const int mact = min((n + 15) / 16, C::k_mt_max);
    float acc[C::k_mt_max][2][4];
    zero_acc(acc);

    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;

    uint32_t a_rd = 0u;
    uint32_t w_rd = 0u;
    uint32_t a_wr = static_cast<uint32_t>((C::k_as - 1) * C::k_a_bytes);
    uint32_t w_wr = static_cast<uint32_t>((C::k_ws - 1) * C::k_w_bytes);

    auto run_nvfp4_64 = [&](uint32_t a_stage, const unsigned char* ws, int half) SEPPIA_INLINE_LAMBDA {
        const int my_nt = c >> 1;
        const int my_row = (k_mode == WgemmMode::up && k_split)
                               ? (my_nt * 64 + warp * 8 + (lane >> 2))
                               : (warp * 16 + my_nt * 8 + (lane >> 2));
        const uint32_t my_sc = *reinterpret_cast<const uint32_t*>(
            ws + my_row * C::k_wstride_bytes + C::k_wcode_bytes + half * 4);
        const uint32_t smax_b = max_u8x4(my_sc);
        const float smax_f = e4m3_pos_to_f32(smax_b);
        const float my_inv = smax_f > 0.0f ? (k_e2m1_int_scale * __frcp_rn(smax_f)) : 0.0f;
        const float row_inv[2] = {
            __shfl_sync(0xFFFFFFFFu, my_inv, base_lane | 0),
            __shfl_sync(0xFFFFFFFFu, my_inv, base_lane | 2),
        };
        const uint32_t sc_w[2] = {
            __shfl_sync(0xFFFFFFFFu, my_sc, base_lane | 0),
            __shfl_sync(0xFFFFFFFFu, my_sc, base_lane | 2),
        };
        const float2 sm[2] = {
            make_float2(__shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 0),
                        __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 0)),
            make_float2(__shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 2),
                        __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 2)),
        };

        uint32_t b0[2][2], b1[2][2];
#pragma unroll
        for (int lkk = 0; lkk < 2; ++lkk) {
            const int kk = half * 2 + lkk;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t shift = (lkk * 16) + ((c & 2) ? 8 : 0);
                const uint32_t sb_cur = (sc_w[nt] >> shift) & 0xFFu;
                const float r = e4m3_pos_to_f32(sb_cur) * row_inv[nt];
                const uint32_t lut = e2m1_lut_u8x4(lut_m0, lut_m1, lut_m2, lut_m3, r);
                const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                const int row = (k_mode == WgemmMode::up && k_split)
                                    ? (nt * 64 + warp * 8 + (lane >> 2))
                                    : (warp * 16 + nt * 8 + (lane >> 2));
                const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                    ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                    ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                b0[lkk][nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                b1[lkk][nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
            }
        }

        const uint32_t a_kk0 = a_stage + (a_off0 ^ static_cast<uint32_t>((half * 2) << 5));
        const uint32_t a_kk1 = a_stage + (a_off0 ^ static_cast<uint32_t>((half * 2 + 1) << 5));
        uint32_t af0[4];
        ldmatrix_x4(af0, a_kk0);
#pragma unroll
        for (int mt = 0; mt < C::k_mt_max; ++mt) {
            if (mt < mact) {
                uint32_t af1[4];
                ldmatrix_x4(af1, a_kk1 + static_cast<uint32_t>(mt * 16 * C::k_bk));
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, af0, b0[0][0], b1[0][0]);
                mma_m16n8k32_s8_bias(t1, af0, b0[0][1], b1[0][1]);
                if (mt + 1 < mact) {
                    ldmatrix_x4(af0, a_kk0 + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
                mma_m16n8k32_s8(t0, af1, b0[1][0], b1[1][0]);
                mma_m16n8k32_s8(t1, af1, b0[1][1], b1[1][1]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
    };

    auto run_mxfp8_kk = [&](uint32_t a_kk, const uint32_t (&b0)[2], const uint32_t (&b1)[2],
                            const float2 (&sm)[2]) SEPPIA_INLINE_LAMBDA {
        uint32_t a0[4], a1[4];
        ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < C::k_mt_max; ++mt) {
            if (mt < mact) {
                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                if (mt + 1 < mact) {
                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, ac, b0[0], b1[0]);
                mma_m16n8k32_s8_bias(t1, ac, b0[1], b1[1]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
    };

    auto run_mxfp8_64 = [&](uint32_t a_stage, const unsigned char* ws, int kk_base,
                            int sc_base) SEPPIA_INLINE_LAMBDA {
#pragma unroll 1
        for (int lkk = 0; lkk < 2; ++lkk) {
            uint32_t b0[2], b1[2];
            float2 sm[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = (k_mode == WgemmMode::up && k_split)
                                    ? (nt * 64 + warp * 8 + (lane >> 2))
                                    : (warp * 16 + nt * 8 + (lane >> 2));
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                b0[nt] = e4m3x4_to_s8x4_lut(r0);
                b1[nt] = e4m3x4_to_s8x4_lut(r1);
                const int col0 = (k_mode == WgemmMode::up && k_split)
                                     ? (nt * 64 + warp * 8 + c * 2)
                                     : (warp * 16 + nt * 8 + c * 2);
                const int sc_col = sc_base + lkk;
                if constexpr (k_tm <= 32) {
                    sm[nt] = make_float2(
                        e8m0_to_f32(sc_smem[col0 * scale_row_bytes + sc_col]),
                        e8m0_to_f32(sc_smem[(col0 + 1) * scale_row_bytes + sc_col]));
                } else {
                    const int64_t g_row0 =
                        exp_row0 + w_n0 +
                        ((col0 < 64)
                             ? static_cast<int64_t>(col0)
                             : (static_cast<int64_t>(col0 - 64) + second_half_scale_rows));
                    const int sc_shift = g.sc_row_shift;
                    sm[nt] = make_float2(
                        e8m0_to_f32(__ldg(scales_base + (g_row0 >> sc_shift) * scale_row_bytes +
                                          sc_col)),
                        e8m0_to_f32(__ldg(scales_base +
                                          ((g_row0 + 1) >> sc_shift) * scale_row_bytes + sc_col)));
                }
            }
            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>((kk_base + lkk) << 5));
            run_mxfp8_kk(a_kk, b0, b1, sm);
        }
    };

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        if constexpr (k_fmt == k_fmt_nvfp4) {
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 2 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();

            const uint32_t a_stage = a_smem_addr + a_rd;
            const unsigned char* ws = w_smem + w_rd;
            run_nvfp4_64(a_stage, ws, 0);
            if constexpr (C::k_bk == 128) run_nvfp4_64(a_stage, ws, 1);

            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
        } else if constexpr (k_tm <= 32) {
            const uint32_t a_stage = a_smem_addr + a_rd;
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr ^= static_cast<uint32_t>(C::k_a_bytes);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            run_mxfp8_64(a_stage, w_smem + w_rd, 0, ks * 4);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

            cp_async_wait<1>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_w(w_wr);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            run_mxfp8_64(a_stage, w_smem + w_rd, 2, ks * 4 + 2);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            a_rd ^= static_cast<uint32_t>(C::k_a_bytes);
        } else {
            cp_async_wait<0>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr ^= static_cast<uint32_t>(C::k_a_bytes);
                w_wr ^= static_cast<uint32_t>(C::k_w_bytes);
            }
            cp_async_commit();

            run_mxfp8_64(a_smem_addr + a_rd, w_smem + w_rd, 0, ks * 2);
            a_rd ^= static_cast<uint32_t>(C::k_a_bytes);
            w_rd ^= static_cast<uint32_t>(C::k_w_bytes);
        }
    }
    cp_async_wait<0>();

    const float factor =
        k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / k_e2m1_int_scale))
                             : (expert_factor(g.factors, e) * 4.0f);
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_act, k_split, k_nongated>(
        acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out, hidden, inter);
}

__global__ void __launch_bounds__(256)
quantize_int8_block32_kernel(const uint16_t* __restrict__ x, int64_t total_blocks,
                             int8_t* __restrict__ out_i8, float* __restrict__ out_scales) {
    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & 3;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const bool active = blk < total_blocks;

    float f[8] = {};
    float amax = 0.0f;
    if (active) {
        const auto* src = reinterpret_cast<const uint4*>(x + blk * 32 + gl * 8);
        unpack_bf16x8(pdl_load_gpu_relaxed_u4(src), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    float scale = 0.0f;
    float inv_scale = 0.0f;
    const bool valid = valid_quant_amax(amax);
    quant_scale_pair(amax, 127.0f, scale, inv_scale);

    int q[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = valid ? min(127, max(-127, __float2int_rn(f[i] * inv_scale))) : 0;
    }
    if (active) {
        const uint32_t w0 = (static_cast<uint32_t>(q[0]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
        const uint32_t w1 = (static_cast<uint32_t>(q[4]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[5]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[6]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[7]) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(out_i8 + blk * 32 + gl * 8) = make_uint2(w0, w1);
        if (gl == 0) out_scales[blk] = scale;
    }
}

template <int k_tm>
struct WgemmInt8Block32Cfg {
    static constexpr int k_bk = 64;
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_bk;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_s = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_scale_stage = k_tm * 2 * static_cast<int>(sizeof(float));
    static constexpr int k_smem_bytes = k_off_s + k_as * k_scale_stage;
    static_assert(k_smem_bytes <= 49152);
};

template <int kH, int kI, WgemmMode k_mode, int k_tm, GatedAct k_act, bool k_split>
__global__ void __launch_bounds__(k_nt, k_tm <= 32 ? 2 : 1)
wgemm_int8_block32_kernel(const Wgemm8BitArgs<int8_t> g) {
    static_assert(!k_split || k_mode == WgemmMode::up);
    using C = WgemmInt8Block32Cfg<k_tm>;
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    constexpr int k_mt = k_tm / 16;
    constexpr int k_a_chunks = k_tm * 4;
    constexpr int k_a_iters = (k_a_chunks + k_nt - 1) / k_nt;

    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = g.k;
    const int ne = k_is_up ? (2 * inter) : hidden;
    const int ntiles_n = ne / k_tn;
    const int n_ks = k_cols / C::k_bk;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    float* a_scale_smem = reinterpret_cast<float*>(smem + C::k_off_s);
    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t w_smem_addr = smem_addr(w_smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;
    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileArgs tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int pairs = tile.pairs;
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int pair_n0 = k_split ? (n0 >> 1) : n0;
    const int mact = min((pairs + 15) / 16, k_mt);

    const int8_t* a_src[k_a_iters];
    uint32_t a_dst[k_a_iters];
    uint32_t a_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int idx = tid + i * k_nt;
        const int r = idx >> 2;
        const int ch = idx & 3;
        const bool in_range = idx < k_a_chunks;
        const int rr = (in_range && r < pairs) ? r : 0;
        const int token_row = k_is_up ? g.w.pair_token[pb + rr] : (pb + rr);
        a_src[i] = g.a + static_cast<std::size_t>(token_row) * k_cols + ch * 16;
        a_dst[i] = in_range ? swizzle_a64(r, ch) : 0u;
        if (in_range && r < pairs) a_mask |= (1u << i);
    }

    const int8_t* w_src[2];
    uint32_t w_dst[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * k_nt;
        const int r = idx >> 2;
        const int ch = idx & 3;
        int w_row = 0;
        if constexpr (k_is_up && k_split) {
            w_row = (r < 64) ? (pair_n0 + r) : (inter + pair_n0 + (r - 64));
        } else {
            w_row = n0 + r;
        }
        const int safe_row = w_row < ne ? w_row : 0;
        w_src[i] = reinterpret_cast<const int8_t*>(g.codes) +
                   (static_cast<std::size_t>(e) * ne + safe_row) * k_cols + ch * 16;
        w_dst[i] = swizzle_a64(r, ch);
    }

    auto load_stage = [&](int stage, int ks) SEPPIA_INLINE_LAMBDA {
        const uint32_t a_base = a_smem_addr + static_cast<uint32_t>(stage * C::k_a_bytes);
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int idx = tid + i * k_nt;
            if (idx < k_a_chunks) {
                cp_async16(a_base + a_dst[i], a_src[i] + ks * C::k_bk,
                           (a_mask & (1u << i)) ? 16 : 0);
            }
        }
        const uint32_t w_base = w_smem_addr + static_cast<uint32_t>(stage * C::k_w_bytes);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(w_base + w_dst[i], w_src[i] + ks * C::k_bk);
        }
        if (tid < k_tm) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            if (tid < pairs) {
                const int token_row = k_is_up ? g.w.pair_token[pb + tid] : (pb + tid);
                const float* row_scales =
                    g.a_scales + static_cast<std::size_t>(token_row) * (k_cols / 32) + ks * 2;
                s0 = pdl_load_gpu_relaxed_f32(row_scales);
                s1 = pdl_load_gpu_relaxed_f32(row_scales + 1);
            }
            float* scale_stage = a_scale_smem + stage * (k_tm * 2);
            scale_stage[tid * 2] = s0;
            scale_stage[tid * 2 + 1] = s1;
        }
    };

    float acc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const uint32_t a_off0 = swizzle_a64(lane & 15, lane >> 4);
    const int b_row = (k_is_up && k_split)
                          ? ((lane >> 4) * 64 + warp * 8 + (lane & 7))
                          : (warp * 16 + ((lane >> 4) << 3) + (lane & 7));
    const uint32_t b_off0 = swizzle_a64(b_row, (lane >> 3) & 1);

    load_stage(0, 0);
    cp_async_commit();
#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < n_ks) {
            load_stage(cur ^ 1, ks + 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t a_stage = a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes);
        const uint32_t w_stage = w_smem_addr + static_cast<uint32_t>(cur * C::k_w_bytes);
        const float* scale_stage = a_scale_smem + cur * (k_tm * 2);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t bf[4];
            ldmatrix_x4(bf, w_stage + (b_off0 ^ static_cast<uint32_t>(kk << 5)));
            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
#pragma unroll
            for (int mt = 0; mt < k_mt; ++mt) {
                if (mt >= mact) break;
                uint32_t af[4];
                ldmatrix_x4(af, a_kk + static_cast<uint32_t>(mt * 16 * C::k_bk));
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, af, bf[0], bf[1]);
                mma_m16n8k32_s8_bias(t1, af, bf[2], bf[3]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                const int row = mt * 16 + (lane >> 2);
                const float s0 = scale_stage[row * 2 + kk];
                const float s8 = scale_stage[(row + 8) * 2 + kk];
                acc[mt][0][0] = fmaf(f0[0], s0, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(f0[1], s0, acc[mt][0][1]);
                acc[mt][0][2] = fmaf(f0[2], s8, acc[mt][0][2]);
                acc[mt][0][3] = fmaf(f0[3], s8, acc[mt][0][3]);
                acc[mt][1][0] = fmaf(f1[0], s0, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(f1[1], s0, acc[mt][1][1]);
                acc[mt][1][2] = fmaf(f1[2], s8, acc[mt][1][2]);
                acc[mt][1][3] = fmaf(f1[3], s8, acc[mt][1][3]);
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
        if (ks + 1 < n_ks) __syncthreads();
    }
    cp_async_wait<0>();

    const float* w_scales = static_cast<const float*>(g.scales) + static_cast<std::size_t>(e) * ne;
    const float factor = expert_factor(g.factors, e);
    if constexpr (k_is_up && k_split) {
        const int col0 = pair_n0 + warp * 8 + c * 2;
        const float wg0 = __ldg(w_scales + col0) * factor;
        const float wg1 = __ldg(w_scales + col0 + 1) * factor;
        const float wu0 = __ldg(w_scales + inter + col0) * factor;
        const float wu1 = __ldg(w_scales + inter + col0 + 1) * factor;
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            if (mt >= mact) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= pairs) continue;
                const float g0 = acc[mt][0][2 * half] * wg0;
                const float g1 = acc[mt][0][2 * half + 1] * wg1;
                const float u0 = acc[mt][1][2 * half] * wu0;
                const float u1 = acc[mt][1][2 * half + 1] * wu1;
                *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(pb + row) * inter + col0) =
                    pack_bf16x2(swiglu_act<k_act>(g0, u0, g.w.shape.swiglu_limit),
                                swiglu_act<k_act>(g1, u1, g.w.shape.swiglu_limit));
            }
        }
    } else {
        const int col_a = warp * 16 + c * 2;
        const int col_b = col_a + 8;
        const float w0 = __ldg(w_scales + n0 + col_a) * factor;
        const float w1 = __ldg(w_scales + n0 + col_a + 1) * factor;
        const float w2 = __ldg(w_scales + n0 + col_b) * factor;
        const float w3 = __ldg(w_scales + n0 + col_b + 1) * factor;
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            if (mt >= mact) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= pairs) continue;
                const int dst = g.w.pair_dst[pb + row];
                const float a0 = acc[mt][0][2 * half] * w0;
                const float a1 = acc[mt][0][2 * half + 1] * w1;
                const float b0 = acc[mt][1][2 * half] * w2;
                const float b1 = acc[mt][1][2 * half + 1] * w3;
                *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * hidden + n0 + col_a) =
                    pack_bf16x2(a0, a1);
                *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * hidden + n0 + col_b) =
                    pack_bf16x2(b0, b1);
            }
        }
    }
}

template <int kH, int kI, WgemmMode k_mode, GatedAct k_act, bool k_split>
void launch_wgemm_int8_block32(const Wgemm8BitArgs<int8_t>& g, int grid, int tr,
                               cudaStream_t stream) {
    dispatch_bool(tr == 32, [&](auto tr32_c) {
        constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
        launch_dyn_smem(wgemm_int8_block32_kernel<kH, kI, k_mode, k_tm, k_act, k_split>, grid,
                        WgemmInt8Block32Cfg<k_tm>::k_smem_bytes, stream, g);
    });
}

template <WgemmMode k_mode, GatedAct k_act, bool k_split>
void run_wgemm_int8_block32(const void* codes, const void* scales, const float* factors,
                            QuantFormat fmt, GateUpLayout layout, const int8_t* a_i8,
                            const float* a_scales, int tokens, const RouteWork& work,
                            uint16_t* out_bf16, const LaunchConfig& policy, cudaStream_t stream,
                            const char* tag) {
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_block32_supported(fmt, layout, k_mode == WgemmMode::up, policy, work.shape), tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_i8, a_scales, out_bf16, tokens,
                                                       work, tr, tag);
    const Wgemm8BitArgs<int8_t> g{static_cast<const uint8_t*>(codes),
                                  scales,
                                  factors,
                                  a_i8,
                                  a_scales,
                                  work,
                                  out_bf16,
                                  work.shape.hidden,
                                  work.shape.inter,
                                  k_mode == WgemmMode::up ? work.shape.hidden : work.shape.inter,
                                  0};
    launch_wgemm_int8_block32<0, 0, k_mode, k_act, k_split>(g, grid, tr, stream);
}

struct WgemmInt8Bf16Args {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    const float* factors = nullptr;
    const uint16_t* a = nullptr;
    const uint16_t* decoded = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

__device__ __forceinline__ uint32_t decode_int8_bf16x2(uint16_t raw, float sc) {
    const int lo = static_cast<int>(static_cast<int8_t>(raw & 0xFFu));
    const int hi = static_cast<int>(static_cast<int8_t>(raw >> 8));
    return pack_bf16x2(static_cast<float>(lo) * sc, static_cast<float>(hi) * sc);
}

__global__ void __launch_bounds__(256)
predecode_int8_bf16_kernel(const int8_t* __restrict__ codes, const float* __restrict__ scales,
                           uint16_t* __restrict__ out, int rows, int cols) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) return;
    const int pairs = cols / 2;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(codes + static_cast<std::size_t>(row) * cols);
    uint32_t* dst = reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(row) * cols);
    const float sc = __ldg(scales + row);
    for (int p = lane; p < pairs; p += 32) {
        dst[p] = decode_int8_bf16x2(__ldg(src + p), sc);
    }
}

template <int k_tm, WgemmMode k_mode, GatedAct k_act, bool k_predecoded>
__global__ void __launch_bounds__(k_nt, k_tm <= 32 ? 2 : 1)
wgemm_int8_bf16_kernel(const WgemmInt8Bf16Args g) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    constexpr int k_bk = 64;
    constexpr int k_kch = k_bk / 8;
    constexpr int k_mt = k_tm / 16;
    constexpr int k_a_iters = k_tm / 32;

    const int hidden = g.hidden;
    const int inter = g.inter;
    const int k_cols = g.k;
    const int ne = k_is_up ? (2 * inter) : hidden;
    const int ntiles_n = ne / k_tn;
    const int n_ks = k_cols / k_bk;

    __shared__ __align__(128) uint16_t a_smem[k_tm * k_bk];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;
    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileArgs tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int pairs = tile.pairs;
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int mact = min((pairs + 15) / 16, k_mt);

    int local_row[2];
    const int pair_row = n_tile * 64 + warp * 8 + (lane >> 2);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if constexpr (k_is_up) {
            local_row[nt] = nt == 0 ? pair_row : (inter + pair_row);
        } else {
            local_row[nt] = n0 + warp * 16 + nt * 8 + (lane >> 2);
        }
    }

    const int8_t* w_row[2];
    const uint16_t* w_bf16[2];
    float w_scale[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const std::size_t global_row = static_cast<std::size_t>(e) * ne + local_row[nt];
        if constexpr (k_predecoded) {
            w_bf16[nt] = g.decoded + global_row * k_cols;
            w_row[nt] = nullptr;
            w_scale[nt] = 0.0f;
        } else {
            w_row[nt] = reinterpret_cast<const int8_t*>(g.codes) + global_row * k_cols;
            w_bf16[nt] = nullptr;
            w_scale[nt] = __ldg(g.scales + global_row);
        }
    }

    const uint16_t* arow[k_a_iters];
    if constexpr (k_is_up) {
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int rr = r < pairs ? r : 0;
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols;
        }
    } else {
        arow[0] = g.a + static_cast<std::size_t>(pb) * k_cols;
    }

    const uint32_t a_off0 = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, lane >> 4));
    const uint32_t a_smem_addr = smem_addr(a_smem);

    float acc[k_mt][2][4];
    zero_acc(acc);

    for (int ks = 0; ks < n_ks; ++ks) {
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int ch = tid & 7;
            auto* dst = reinterpret_cast<uint4*>(a_smem + swizzle_chunk<k_kch>(r, ch));
            if (r < pairs) {
                const uint16_t* src_row = k_is_up ? arow[i] : (arow[0] + static_cast<std::size_t>(r) * k_cols);
                *dst = *reinterpret_cast<const uint4*>(src_row + ks * k_bk + ch * 8);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int chunk32 = ks * 2 + sub;
            const int k_off = chunk32 * 32 + 2 * c;
            uint32_t bw0[4];
            uint32_t bw1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (k_predecoded) {
                    bw0[j] = __ldg(reinterpret_cast<const uint32_t*>(w_bf16[0] + k_off + j * 8));
                    bw1[j] = __ldg(reinterpret_cast<const uint32_t*>(w_bf16[1] + k_off + j * 8));
                } else {
                    bw0[j] = decode_int8_bf16x2(
                        __ldg(reinterpret_cast<const uint16_t*>(w_row[0] + k_off + j * 8)), w_scale[0]);
                    bw1[j] = decode_int8_bf16x2(
                        __ldg(reinterpret_cast<const uint16_t*>(w_row[1] + k_off + j * 8)), w_scale[1]);
                }
            }
#pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                const int kk = sub * 2 + sk;
                const uint32_t a_kk = a_smem_addr + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                const uint32_t b00 = bw0[sk * 2];
                const uint32_t b01 = bw0[sk * 2 + 1];
                const uint32_t b10 = bw1[sk * 2];
                const uint32_t b11 = bw1[sk * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    if (mt >= mact) break;
                    uint32_t a_frag[4];
                    ldmatrix_x4(a_frag, a_kk + static_cast<uint32_t>(mt * 16 * k_bk * 2));
                    mma_m16n8k16_bf16(acc[mt][0], a_frag, b00, b01);
                    mma_m16n8k16_bf16(acc[mt][1], a_frag, b10, b11);
                }
            }
        }
        __syncthreads();
    }

    const float wf = expert_factor(g.factors, e);
    if constexpr (k_is_up) {
        const int pair_base = n_tile * 64 + warp * 8 + c * 2;
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            if (mt >= mact) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= pairs) continue;
                const float g0 = acc[mt][0][2 * half] * wf;
                const float u0 = acc[mt][1][2 * half] * wf;
                const float g1 = acc[mt][0][2 * half + 1] * wf;
                const float u1 = acc[mt][1][2 * half + 1] * wf;
                uint16_t* dst = g.out + static_cast<std::size_t>(pb + row) * inter + pair_base;
                dst[0] = f32_to_bf16_bits(swiglu_act<k_act>(g0, u0, g.w.shape.swiglu_limit));
                dst[1] = f32_to_bf16_bits(swiglu_act<k_act>(g1, u1, g.w.shape.swiglu_limit));
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            if (mt >= mact) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= pairs) continue;
                const int dst_row = g.w.pair_dst[pb + row];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half] * wf;
                    const float c1 = acc[mt][nt][2 * half + 1] * wf;
                    *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst_row) * hidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <WgemmMode k_mode, GatedAct k_act, bool k_predecoded>
void launch_wgemm_int8_bf16(const WgemmInt8Bf16Args& g, int grid, int tr, cudaStream_t stream) {
    dispatch_bool(tr == 32, [&](auto tr32_c) {
        constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
        wgemm_int8_bf16_kernel<k_tm, k_mode, k_act, k_predecoded>
            <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <WgemmMode k_mode, GatedAct k_act>
void run_wgemm_int8_bf16(const void* codes, const void* scales, const float* factors,
                         QuantFormat fmt, GateUpLayout layout, const uint16_t* a_bf16, int tokens,
                         const RouteWork& work, uint16_t* out_bf16, const LaunchConfig& policy,
                         const uint16_t* decoded_bf16, cudaStream_t stream, const char* tag) {
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_bf16_supported(fmt, layout, k_mode == WgemmMode::up, policy, work.shape), tag);
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && a_bf16 != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_mode == WgemmMode::up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode>(tokens, work, tr, tag, layout);
    const WgemmInt8Bf16Args g{static_cast<const uint8_t*>(codes),
                              static_cast<const float*>(scales),
                              factors,
                              a_bf16,
                              decoded_bf16,
                              work,
                              out_bf16,
                              work.shape.hidden,
                              work.shape.inter,
                              k_mode == WgemmMode::up ? work.shape.hidden : work.shape.inter};
    if (decoded_bf16 != nullptr) {
        launch_wgemm_int8_bf16<k_mode, k_act, true>(g, grid, tr, stream);
    } else {
        launch_wgemm_int8_bf16<k_mode, k_act, false>(g, grid, tr, stream);
    }
}

template <int kH, int kI, WgemmMode k_mode, GatedAct k_act, bool k_split = false,
          bool k_nongated = false>
void run_wgemm_int8(const void* codes, const void* scales, const float* factors,
                    QuantFormat fmt, GateUpLayout layout, const int8_t* a_i8,
                    const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    const LaunchConfig& policy, cudaStream_t stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    const int k_val = k_k > 0 ? k_k : (k_mode == WgemmMode::up ? work.shape.hidden : work.shape.inter);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_supported(fmt, layout, k_mode == WgemmMode::up, policy, work.shape),
                 tag);
    if (fmt == QuantFormat::nvfp4) SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode, k_nongated>(
        codes, scales, a_i8, a_scales, out_bf16, tokens, work, tr, tag);
    const Wgemm8BitArgs<int8_t> g{static_cast<const uint8_t*>(codes),
                                  scales,
                                  factors,
                                  a_i8,
                                  a_scales,
                                  work,
                                  out_bf16,
                                  work.shape.hidden,
                                  work.shape.inter,
                                  k_val,
                                  fmt == QuantFormat::mxfp8_block32 ? 5 : 0};
    dispatch_bool(fmt == QuantFormat::nvfp4, [&](auto nvfp4_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(nvfp4_c)>::value ? k_fmt_nvfp4 : k_fmt_mxfp8;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            const int smem =
                k_k > 0 ? WgemmInt8Cfg<k_f, k_k, k_tm>::k_smem_bytes
                        : int8_smem_bytes(k_f, k_val, k_tm);
            launch_dyn_smem(
                wgemm_int8_kernel<kH, kI, k_f, k_mode, k_k, k_tm, k_act, k_split, k_nongated>, grid,
                smem, stream, g);
        });
    });
}

template <bool k_is_fp8>
void launch_quantize_8bit(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_8bit,
                          float* out_scales, cudaStream_t stream, const char* shape_tag,
                          const char* null_tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0), shape_tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_8bit != nullptr && out_scales != nullptr, null_tag);
    if (cols == 2304) {
        quantize_8bit_row_kernel<k_is_fp8, 2304, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 2048) {
        quantize_8bit_row_kernel<k_is_fp8, 2048, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 1152) {
        quantize_8bit_row_kernel<k_is_fp8, 1152, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else if (cols == 512) {
        quantize_8bit_row_kernel<k_is_fp8, 512, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else {
        quantize_8bit_generic_kernel<k_is_fp8>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, cols,
                                                                        out_8bit, out_scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

namespace detail {

void launch_quantize_8bit(bool is_fp8, const uint16_t* x_bf16, int rows, int cols,
                          uint8_t* out_8bit, float* out_scales, cudaStream_t stream,
                          const char* shape_tag, const char* null_tag) {
    if (is_fp8) {
        ::seppia::kernels::moe::launch_quantize_8bit<true>(x_bf16, rows, cols, out_8bit,
                                                           out_scales, stream, shape_tag, null_tag);
    } else {
        ::seppia::kernels::moe::launch_quantize_8bit<false>(x_bf16, rows, cols, out_8bit,
                                                            out_scales, stream, shape_tag,
                                                            null_tag);
    }
}

}  // namespace detail

bool wgemm_int8_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                          const LaunchConfig& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (is_up && !is_supported_moe_act_layout(layout, shape.act)) return false;
    if (format != QuantFormat::nvfp4 && format != QuantFormat::mxfp8 &&
        format != QuantFormat::mxfp8_block32) {
        return false;
    }
    if (format == QuantFormat::mxfp8_block32 && is_up && layout == GateUpLayout::interleaved) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? w13_rows(layout, shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    const int fmt = format == QuantFormat::nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8;
    const int need_smem = std::max(int8_smem_bytes(fmt, k, 32), int8_smem_bytes(fmt, k, 128));
    return need_smem <= 49152 && fast_smem_fits(policy, need_smem);
}


void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, cudaStream_t stream) {
    detail::launch_quantize_8bit(false, x_bf16, rows, cols, reinterpret_cast<uint8_t*>(out_i8),
                                 out_scales, stream, "moe::quantize_int8: invalid shape",
                                 "moe::quantize_int8: null pointer");
}

void wgemm_gate_up_int8(const Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const LaunchConfig& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_layout == ExpertLayout::row_major,
                 "moe::wgemm_gate_up_int8: unsupported expert layout");
    if (expert.gate_up == GateUpLayout::nongated) {
        run_wgemm_int8<0, 0, WgemmMode::up, GatedAct::swiglu, false, true>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_i8, x_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_int8: invalid arguments");
        return;
    }
    if (expert.gate_up == GateUpLayout::split) {
        dispatch_gated_act(resolve_gated_act(work.shape), [&](auto act_c) {
            run_wgemm_int8<0, 0, WgemmMode::up, std::decay_t<decltype(act_c)>::value, true, false>(
                expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
                x_i8, x_scales, tokens, work, act_bf16, policy, stream,
                "moe::wgemm_gate_up_int8: invalid arguments");
        });
        return;
    }
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto act_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(act_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_i8, x_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_int8: invalid arguments");
    });
}

void wgemm_down_int8(const Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const LaunchConfig& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_int8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto act_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(act_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_i8, act_scales, tokens, work, down_bf16, policy,
            stream, "moe::wgemm_down_int8: invalid arguments");
    });
}

bool wgemm_int8_block32_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                                  const LaunchConfig& policy, const Shape& shape) noexcept {
    if (policy.cc < 80 || format != QuantFormat::int8) return false;
    if (is_up && (layout != GateUpLayout::split || !is_supported_moe_act_layout(layout, shape.act))) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? w13_rows(layout, shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 64) != 0 || (n % k_tn) != 0) return false;
    const int need_smem = std::max(WgemmInt8Block32Cfg<32>::k_smem_bytes,
                                   WgemmInt8Block32Cfg<128>::k_smem_bytes);
    return need_smem <= 49152 && fast_smem_fits(policy, need_smem);
}

void quantize_int8_block32(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                           float* out_block_scales, cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32) == 0,
                 "moe::quantize_int8_block32: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_block_scales != nullptr,
                 "moe::quantize_int8_block32: null pointer");
    const int64_t total_blocks = static_cast<int64_t>(rows) * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_int8_block32_kernel<<<grid, 256, 0, stream>>>(
        x_bf16, total_blocks, out_i8, out_block_scales);
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_int8_block32(const Expert& expert, const int8_t* x_i8,
                                const float* x_block_scales, int tokens, const RouteWork& work,
                                uint16_t* act_bf16, const LaunchConfig& policy,
                                cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_layout == ExpertLayout::row_major &&
                     expert.gate_up == GateUpLayout::split,
                 "moe::wgemm_gate_up_int8_block32: unsupported expert layout");
    dispatch_gated_act(resolve_gated_act(work.shape), [&](auto act_c) {
        run_wgemm_int8_block32<WgemmMode::up, std::decay_t<decltype(act_c)>::value, true>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_i8, x_block_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_int8_block32: invalid arguments");
    });
}

void wgemm_down_int8_block32(const Expert& expert, const int8_t* act_i8,
                             const float* act_block_scales, int tokens, const RouteWork& work,
                             uint16_t* down_bf16, const LaunchConfig& policy,
                             cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_int8_block32: unsupported expert layout");
    run_wgemm_int8_block32<WgemmMode::down, GatedAct::swiglu, false>(
        expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
        GateUpLayout::interleaved, act_i8, act_block_scales, tokens, work, down_bf16, policy,
        stream, "moe::wgemm_down_int8_block32: invalid arguments");
}

bool wgemm_int8_bf16_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                               const LaunchConfig& policy, const Shape& shape) noexcept {
    if (policy.cc < 80 || format != QuantFormat::int8) return false;
    if (is_up && (layout != GateUpLayout::split || !is_supported_moe_act_layout(layout, shape.act))) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? w13_rows(layout, shape.inter) : shape.hidden;
    return k > 0 && n > 0 && (k % 64) == 0 && (n % k_tn) == 0;
}

void wgemm_gate_up_int8_bf16(const Expert& expert, const uint16_t* x_bf16, int tokens,
                             const RouteWork& work, uint16_t* act_bf16,
                             const LaunchConfig& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_format == QuantFormat::int8 &&
                     expert.w13_layout == ExpertLayout::row_major &&
                     expert.gate_up == GateUpLayout::split,
                 "moe::wgemm_gate_up_int8_bf16: unsupported expert layout");
    dispatch_gated_act(resolve_gated_act(work.shape), [&](auto act_c) {
        run_wgemm_int8_bf16<WgemmMode::up, std::decay_t<decltype(act_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_bf16, tokens, work, act_bf16, policy, nullptr, stream,
            "moe::wgemm_gate_up_int8_bf16: invalid arguments");
    });
}

void wgemm_down_int8_bf16(const Expert& expert, const uint16_t* act_bf16, int tokens,
                          const RouteWork& work, uint16_t* down_bf16,
                          const LaunchConfig& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_format == QuantFormat::int8 &&
                     expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_int8_bf16: unsupported expert layout");
    run_wgemm_int8_bf16<WgemmMode::down, GatedAct::swiglu>(
        expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format, GateUpLayout::interleaved,
        act_bf16, tokens, work, down_bf16, policy, nullptr, stream,
        "moe::wgemm_down_int8_bf16: invalid arguments");
}

std::size_t predecode_int8_bf16_bytes(const Expert& expert, const Shape& shape, bool is_up) noexcept {
    const int rows = is_up ? w13_rows(expert.gate_up, shape.inter) : shape.hidden;
    const int cols = is_up ? shape.hidden : shape.inter;
    if (shape.experts <= 0 || rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(shape.experts) * static_cast<std::size_t>(rows) *
           static_cast<std::size_t>(cols) * sizeof(uint16_t);
}

void predecode_int8_bf16(const Expert& expert, const Shape& shape, bool is_up, uint16_t* out,
                         cudaStream_t stream) {
    const QuantFormat fmt = is_up ? expert.w13_format : expert.w2_format;
    const ExpertLayout layout = is_up ? expert.w13_layout : expert.w2_layout;
    SEPPIA_CHECK(fmt == QuantFormat::int8 && layout == ExpertLayout::row_major,
                 "moe::predecode_int8_bf16: unsupported expert layout");
    const int rows = is_up ? w13_rows(expert.gate_up, shape.inter) : shape.hidden;
    const int cols = is_up ? shape.hidden : shape.inter;
    const int total_rows = shape.experts * rows;
    SEPPIA_CHECK(shape.experts > 0 && rows > 0 && cols > 0 && (cols % 2) == 0,
                 "moe::predecode_int8_bf16: invalid shape");
    SEPPIA_CHECK(out != nullptr, "moe::predecode_int8_bf16: null pointer");
    const void* codes = is_up ? expert.w13 : expert.w2;
    const float* scales = static_cast<const float*>(is_up ? expert.w13_scale : expert.w2_scale);
    SEPPIA_CHECK(codes != nullptr && scales != nullptr, "moe::predecode_int8_bf16: null weight");
    predecode_int8_bf16_kernel<<<static_cast<unsigned>((total_rows + 7) / 8), 256, 0, stream>>>(
        static_cast<const int8_t*>(codes), scales, out, total_rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_int8_bf16_predecoded(const Expert& expert, const uint16_t* decoded,
                                        const uint16_t* x_bf16, int tokens, const RouteWork& work,
                                        uint16_t* act_bf16, const LaunchConfig& policy,
                                        cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_format == QuantFormat::int8 &&
                     expert.w13_layout == ExpertLayout::row_major &&
                     expert.gate_up == GateUpLayout::split,
                 "moe::wgemm_gate_up_int8_bf16_predecoded: unsupported expert layout");
    SEPPIA_CHECK(decoded != nullptr,
                 "moe::wgemm_gate_up_int8_bf16_predecoded: null decoded weight");
    dispatch_gated_act(resolve_gated_act(work.shape), [&](auto act_c) {
        run_wgemm_int8_bf16<WgemmMode::up, std::decay_t<decltype(act_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_bf16, tokens, work, act_bf16, policy, decoded, stream,
            "moe::wgemm_gate_up_int8_bf16_predecoded: invalid arguments");
    });
}

void wgemm_down_int8_bf16_predecoded(const Expert& expert, const uint16_t* decoded,
                                     const uint16_t* act_bf16, int tokens, const RouteWork& work,
                                     uint16_t* down_bf16, const LaunchConfig& policy,
                                     cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_format == QuantFormat::int8 &&
                     expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_int8_bf16_predecoded: unsupported expert layout");
    SEPPIA_CHECK(decoded != nullptr,
                 "moe::wgemm_down_int8_bf16_predecoded: null decoded weight");
    run_wgemm_int8_bf16<WgemmMode::down, GatedAct::swiglu>(
        expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format, GateUpLayout::interleaved,
        act_bf16, tokens, work, down_bf16, policy, decoded, stream,
        "moe::wgemm_down_int8_bf16_predecoded: invalid arguments");
}

}  // namespace seppia::kernels::moe

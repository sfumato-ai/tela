#include "wgemm_int8_bf16.h"

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/common/numerics.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::kernels::moe {
namespace {

namespace smoe = seppia::kernels::moe;
namespace sw = seppia::weights;

using smoe::Expert;
using smoe::GateUpLayout;
using smoe::LaunchConfig;
using smoe::QuantFormat;
using smoe::RouteWork;
using smoe::Shape;
using smoe::TileArgs;
using seppia::kernels::moe::detail::GatedAct;
using seppia::kernels::moe::detail::WgemmMode;
using namespace seppia::kernels::moe::detail;
using seppia::kernels::f32_to_bf16_bits;
using seppia::kernels::ldmatrix_x4;
using seppia::kernels::mma_m16n8k16_bf16;
using seppia::kernels::pack_bf16x2;
using seppia::kernels::smem_addr;
using seppia::kernels::swizzle_chunk;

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

bool wgemm_int8_bf16_supported(QuantFormat format, GateUpLayout layout, bool is_up,
                               const LaunchConfig& policy, const Shape& shape) noexcept {
    if (policy.cc < 80 || format != QuantFormat::int8) return false;
    if (is_up && (layout != GateUpLayout::split || !sw::is_supported_moe_act_layout(layout, shape.act))) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? sw::w13_rows(layout, shape.inter) : shape.hidden;
    return k > 0 && n > 0 && (k % 64) == 0 && (n % k_tn) == 0;
}

template <WgemmMode k_mode, GatedAct k_act, bool k_predecoded>
void launch_bf16_kernel(const WgemmInt8Bf16Args& g, int grid, int tr, cudaStream_t stream) {
    seppia::kernels::dispatch_bool(tr == 32, [&](auto tr32_c) {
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
        launch_bf16_kernel<k_mode, k_act, true>(g, grid, tr, stream);
    } else {
        launch_bf16_kernel<k_mode, k_act, false>(g, grid, tr, stream);
    }
}
}  // namespace

bool int8_bf16_supported(const LaunchConfig& policy, const sw::Expert& expert,
                         const sw::MoeShape& shape, bool is_up) noexcept {
  const QuantFormat fmt = is_up ? expert.w13_format : expert.w2_format;
  const sw::ExpertLayout layout = is_up ? expert.w13_layout : expert.w2_layout;
  const GateUpLayout gu = is_up ? expert.gate_up : GateUpLayout::interleaved;
  if (policy.cc < 80 || fmt != QuantFormat::int8 || layout != sw::ExpertLayout::row_major) return false;
  return wgemm_int8_bf16_supported(fmt, gu, is_up, policy, shape);
}

void wgemm_up_int8_bf16(const sw::Expert& expert, const std::uint16_t* x_bf16, int tokens,
                        const smoe::RouteWork& work, std::uint16_t* act_bf16,
                        const smoe::LaunchConfig& policy, cudaStream_t stream) {
  SEPPIA_CHECK(expert.w13_format == QuantFormat::int8 &&
                 expert.w13_layout == sw::ExpertLayout::row_major &&
                 expert.gate_up == GateUpLayout::split,
             "moe::wgemm_up_int8_bf16: unsupported expert layout");
  dispatch_gated_act(resolve_gated_act(work.shape), [&](auto act_c) {
    run_wgemm_int8_bf16<WgemmMode::up, std::decay_t<decltype(act_c)>::value>(
        expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
        x_bf16, tokens, work, act_bf16, policy, nullptr, stream,
        "moe::wgemm_up_int8_bf16: invalid arguments");
  });
}

void wgemm_down_int8_bf16(const sw::Expert& expert, const std::uint16_t* act_bf16, int tokens,
                          const smoe::RouteWork& work, std::uint16_t* down_bf16,
                          const smoe::LaunchConfig& policy, cudaStream_t stream) {
  SEPPIA_CHECK(expert.w2_format == QuantFormat::int8 &&
                 expert.w2_layout == sw::ExpertLayout::row_major,
             "moe::wgemm_down_int8_bf16: unsupported expert layout");
  run_wgemm_int8_bf16<WgemmMode::down, GatedAct::swiglu>(
      expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format, GateUpLayout::interleaved,
      act_bf16, tokens, work, down_bf16, policy, nullptr, stream,
      "moe::wgemm_down_int8_bf16: invalid arguments");
}

std::size_t predecode_int8_bf16_bytes(const sw::Expert& expert, const sw::MoeShape& shape,
                                      bool is_up) noexcept {
  const int rows = is_up ? sw::w13_rows(expert.gate_up, shape.inter) : shape.hidden;
  const int cols = is_up ? shape.hidden : shape.inter;
  if (shape.experts <= 0 || rows <= 0 || cols <= 0) return 0;
  return static_cast<std::size_t>(shape.experts) * static_cast<std::size_t>(rows) *
         static_cast<std::size_t>(cols) * sizeof(std::uint16_t);
}

void predecode_int8_bf16(const sw::Expert& expert, const smoe::Shape& shape, bool is_up,
                         std::uint16_t* out, cudaStream_t stream) {
  const QuantFormat fmt = is_up ? expert.w13_format : expert.w2_format;
  const sw::ExpertLayout layout = is_up ? expert.w13_layout : expert.w2_layout;
  SEPPIA_CHECK(fmt == QuantFormat::int8 && layout == sw::ExpertLayout::row_major,
             "moe::predecode_int8_bf16: unsupported expert layout");
  const int rows = is_up ? sw::w13_rows(expert.gate_up, shape.inter) : shape.hidden;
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

void wgemm_up_predecoded_int8_bf16(const smoe::LaunchConfig& policy, const sw::Expert& expert,
                                   const std::uint16_t* decoded, const std::uint16_t* x_bf16, int tokens,
                                   const smoe::RouteWork& work, std::uint16_t* act_bf16, cudaStream_t stream) {
  SEPPIA_CHECK(expert.w13_format == QuantFormat::int8 &&
                 expert.w13_layout == sw::ExpertLayout::row_major &&
                 expert.gate_up == GateUpLayout::split,
             "moe::wgemm_up_predecoded_int8_bf16: unsupported expert layout");
  SEPPIA_CHECK(decoded != nullptr, "moe::wgemm_up_predecoded_int8_bf16: null decoded weight");
  dispatch_gated_act(resolve_gated_act(work.shape), [&](auto act_c) {
    run_wgemm_int8_bf16<WgemmMode::up, std::decay_t<decltype(act_c)>::value>(
        expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
        x_bf16, tokens, work, act_bf16, policy, decoded, stream,
        "moe::wgemm_up_predecoded_int8_bf16: invalid arguments");
  });
}

void wgemm_down_predecoded_int8_bf16(const smoe::LaunchConfig& policy, const sw::Expert& expert,
                                     const std::uint16_t* decoded, const std::uint16_t* act_bf16, int tokens,
                                     const smoe::RouteWork& work, std::uint16_t* down_bf16, cudaStream_t stream) {
  SEPPIA_CHECK(expert.w2_format == QuantFormat::int8 &&
                 expert.w2_layout == sw::ExpertLayout::row_major,
             "moe::wgemm_down_predecoded_int8_bf16: unsupported expert layout");
  SEPPIA_CHECK(decoded != nullptr, "moe::wgemm_down_predecoded_int8_bf16: null decoded weight");
  run_wgemm_int8_bf16<WgemmMode::down, GatedAct::swiglu>(
      expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format, GateUpLayout::interleaved,
      act_bf16, tokens, work, down_bf16, policy, decoded, stream,
      "moe::wgemm_down_predecoded_int8_bf16: invalid arguments");
}

}  // namespace tela::kernels::moe

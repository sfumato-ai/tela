// Fused W4A8 FC1 DualSwiGLU -> FC2 smooth + H_256 + symmetric INT8 quantize + r=32 lora_down.
// Reuses the 3-stage single-barrier W4A8 mainloop (59.6 KB) + sX0[128*128] BF16 (32 KB) + sSc[128] FP16 (256 B) = 92,672 B.
#include "kernels/linear/int4_common.cuh"

#include <atomic>
#include <stdexcept>

namespace h3::linear::w4a8 {
namespace {

using namespace detail;

constexpr int kRank32 = 32;
constexpr std::size_t kSwiGLUSmem = sizeof(SmemMain) + kBM * 128 * sizeof(__nv_bfloat16) + kBM * sizeof(__half);
static_assert(sizeof(SmemMain) == 59648 && kSwiGLUSmem == 92672 && kSwiGLUSmem <= 101376);

struct SwiGLUQuantArgs {
  const std::int8_t* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* fc2_smooth;
  const __nv_bfloat16* fc2_lora_down;
  std::int8_t* fc2_codes;
  __half* fc2_s_x;
  float* fc2_lora_t_f32;
  int M, N_half, K, s_x_stride, fc2_s_stride, fc1_rank;
  bool n_serpentine;
};

__device__ __forceinline__ uint2 quantize_s8_pack_256(const float (&v)[8], __half& scale_out) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) amax = fmaxf(amax, __shfl_xor_sync(kAllLanes, amax, mask));
  const __half s_h = __float2half_rn(fminf(fmaxf(amax * (1.f / 127.f), 1e-7f), 65504.f));
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);
  std::uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float c0 = fminf(fmaxf(v[j] * inv_s, -127.f), 127.f);
    const float c1 = fminf(fmaxf(v[j + 4] * inv_s, -127.f), 127.f);
    lo |= (__float_as_uint(__fadd_rn(c0, 12582912.0f)) & 0xFFu) << (8 * j);
    hi |= (__float_as_uint(__fadd_rn(c1, 12582912.0f)) & 0xFFu) << (8 * j);
  }
  return make_uint2(lo, hi);
}

__device__ __noinline__ void quantize_and_lora_down(std::uint8_t* smem_raw, const __nv_bfloat16* fc2_smooth,
                                                    const __nv_bfloat16* fc2_lora_down, std::int8_t* fc2_codes,
                                                    __half* fc2_s_x, float* fc2_lora_t_f32, int M, int N_half,
                                                    int fc2_s_stride, int bm, int bn_grp, int tg) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  auto* sX0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + sizeof(SmemMain));
  auto* sX1 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  auto* sL0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
  auto* sL1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 40960);
  auto* sSc = reinterpret_cast<__half*>(smem_raw + sizeof(SmemMain) + 32768);

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * kThreads, r = idx >> 4, c = (idx & 15) << 3;
    cp_async_cg_16(&sL0[swz_bf16_128(r, c)], fc2_lora_down + std::size_t(r) * N_half + bn_grp + c, true);
    cp_async_cg_16(&sL1[swz_bf16_128(r, c)], fc2_lora_down + std::size_t(r) * N_half + bn_grp + 128 + c, true);
  }
  cp_async_commit();

  float inv_sm[8];
  load_inv_smooth(fc2_smooth, bn_grp + lane * 8, inv_sm);
  const __nv_bfloat16* sX_src = (lane < 16) ? sX0 : sX1;
  const int c_x = (lane & 15) << 3;

#pragma unroll 1
  for (int ri = 0; ri < 16; ++ri) {
    const int lr = warp + ri * 8;
    const int g_row = bm + lr;
    float v[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(sX_src + swz_bf16_128(lr, c_x)), v);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
    walsh_hadamard<256>(v, lane);
    __half s_h;
    const uint2 pk = quantize_s8_pack_256(v, s_h);
    if (g_row < M) {
      *reinterpret_cast<uint2*>(fc2_codes + std::size_t(g_row) * N_half + bn_grp + lane * 8) = pk;
      if (lane == 0) sSc[lr] = s_h;
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  if (tid < kBM && bm + tid < fc2_s_stride)
    fc2_s_x[std::size_t(bn_grp >> 8) * fc2_s_stride + bm + tid] = (bm + tid < M) ? sSc[tid] : __float2half(0.f);

  epilogue_lora_down_r32(sX0, sX1, sL0, sL1, fc2_lora_t_f32, M, bm, tg, warp, lane);
}

__global__ void __launch_bounds__(kThreads, 1) swiglu_quant256_r32_kernel(SwiGLUQuantArgs a) {
  extern __shared__ std::uint8_t smem_raw[];

  int tm = 0, tg = 0;
  map_cta(blockIdx.x, (a.M + kBM - 1) / kBM, a.N_half / 256, a.n_serpentine, tm, tg);
  const int bm = tm * kBM;
  const int bn_grp = tg * 256;

  auto& main = *reinterpret_cast<SmemMain*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int gid = lane >> 2, t4 = lane & 3;
  const int N = a.N_half * 2;

#pragma unroll 1
  for (int sub_out = 0; sub_out < 2; ++sub_out) {
    const int bn = bn_grp + sub_out * 128;
    float acc[4][8][4];
    run_mainloop<true, 256>(main, a.q_x, a.s_x, a.q_w, a.w_scale, a.M, N, a.K, a.s_x_stride, bm, bn, acc);

    if (a.fc1_rank == kRank32 && a.lora_t != nullptr && a.lora_up != nullptr)
      add_svd_r32<true>(smem_raw, a.lora_t, a.lora_up, a.M, N, bm, bn, acc);

    auto* sX_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + (sub_out == 0 ? sizeof(SmemMain) : 0));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const float o0 = swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
        const float o1 = swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
        const float o2 = swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
        const float o3 = swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
        const int col = wn * 32 + ni * 8 + t4 * 2;
        const int c_blk = col >> 3, c_in = col & 7;
        *reinterpret_cast<__nv_bfloat162*>(sX_dst + r0 * 128 + ((c_blk ^ (r0 & 7)) << 3) + c_in) =
            __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(sX_dst + r1 * 128 + ((c_blk ^ (r1 & 7)) << 3) + c_in) =
            __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncthreads();
  }

  quantize_and_lora_down(smem_raw, a.fc2_smooth, a.fc2_lora_down, a.fc2_codes, a.fc2_s_x, a.fc2_lora_t_f32, a.M, a.N_half,
                         a.fc2_s_stride, bm, bn_grp, tg);
}

}  // namespace

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream) {
  if (x.cols != fc1.cols)
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: x.cols != fc1.cols");
  if (fc1.group_size != 256 || fc2.group_size != 256 || fc2.rank != 32 || (fc1.rank != 0 && fc1.rank != 32))
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: requires g=256 and r=32");
  if (fc1.rows != 2 * fc2.cols || fc2.cols % 256 != 0 || fc1.cols % 256 != 0 || fc2.lora_down == nullptr ||
      fc1.bias != nullptr)
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: invalid dimensions, lora_down, or bias");

  const int rows = x.rows;
  const int cols = fc2.cols;
  const int stride = align_stride(rows);
  Bump bump{static_cast<std::uint8_t*>(fc2_codes_mem)};
  auto* codes = bump.take<std::int8_t>(std::size_t(rows) * cols);
  auto* s_x = bump.take<__half>(std::size_t(cols / 256) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * fc2.rank);

  if (rows > 0) {
    static std::atomic<std::uint64_t> smem_mask{0};
    const int dev = configure_smem(swiglu_quant256_r32_kernel, kSwiGLUSmem, smem_mask);
    auto* lora_t_f32 = static_cast<float*>(scratch_f32);
    const int m_tiles = (rows + kBM - 1) / kBM;
    const int g_tiles = cols / 256;
    SwiGLUQuantArgs args{
        .q_x = static_cast<const std::int8_t*>(x.codes),
        .s_x = x.group_scale,
        .lora_t = x.lora_t,
        .q_w = static_cast<const std::uint8_t*>(fc1.codes),
        .w_scale = fc1.w_scale,
        .lora_up = fc1.lora_up,
        .fc2_smooth = fc2.smooth_scale,
        .fc2_lora_down = fc2.lora_down,
        .fc2_codes = codes,
        .fc2_s_x = s_x,
        .fc2_lora_t_f32 = lora_t_f32,
        .M = rows,
        .N_half = cols,
        .K = fc1.cols,
        .s_x_stride = x.scale_stride,
        .fc2_s_stride = stride,
        .fc1_rank = fc1.rank,
        .n_serpentine = use_n_serpentine_swizzle(dev),
    };
    swiglu_quant256_r32_kernel<<<m_tiles * g_tiles, kThreads, kSwiGLUSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    launch_reduce_lora_t_r32(lora_t_f32, lora_t, rows, g_tiles, stream);
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, fc2.rank, 256};
}

}  // namespace h3::linear::w4a8

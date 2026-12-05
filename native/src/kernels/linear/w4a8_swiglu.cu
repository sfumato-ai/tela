#include "kernels/linear/int4_common.cuh"

#include <stdexcept>

namespace h3::linear::w4a8 {
namespace {

using namespace detail;

constexpr int kRank32 = 32;
constexpr int kMaxBranches = 4;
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
  __nv_bfloat16* act_out;
  SwiGLUBranch branches[kMaxBranches];
  int branch_count;
  int M, N_half, K, s_x_stride, fc2_s_stride, fc1_rank;
  bool n_serpentine;
};

template <bool EmitAct>
__device__ __noinline__ void quantize_and_lora_down(std::uint8_t* smem_raw, const __nv_bfloat16* fc2_smooth,
                                                    const __nv_bfloat16* fc2_lora_down, std::int8_t* fc2_codes,
                                                    __half* fc2_s_x, float* fc2_lora_t_f32, __nv_bfloat16* act_out,
                                                    int M, int N_half, int fc2_s_stride, int bm, int bn_grp, int tg) {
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
  const std::uint64_t st_pol = l2::policy<l2::Evict::first>();

#pragma unroll 1
  for (int ri = 0; ri < 16; ++ri) {
    const int lr = warp + ri * 8;
    const int g_row = bm + lr;
    float v[8];
    const uint4 raw = *reinterpret_cast<const uint4*>(sX_src + swz_bf16_128(lr, c_x));
    if constexpr (EmitAct) {
      if (g_row < M) l2::st16<l2::Evict::first>(act_out + std::size_t(g_row) * N_half + bn_grp + lane * 8, raw, st_pol);
    }
    unpack_bf16(raw, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
    walsh_hadamard_unscaled<256>(v, lane);
    __half s_h;
    const uint2 pk = quantize_group_s8_pack<256, true>(v, s_h);
    if (g_row < M) {
      l2::st8<l2::Evict::first>(fc2_codes + std::size_t(g_row) * N_half + bn_grp + lane * 8, pk, st_pol);
      if (lane == 0) sSc[lr] = s_h;
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  if (tid < kBM && bm + tid < fc2_s_stride)
    fc2_s_x[std::size_t(bn_grp >> 8) * fc2_s_stride + bm + tid] = (bm + tid < M) ? sSc[tid] : __float2half(0.f);

  epilogue_lora_down_r32(sX0, sX1, sL0, sL1, fc2_lora_t_f32, M, bm, tg, warp, lane);
}

template <bool HasBranch, bool EmitAct>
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
    if constexpr (HasBranch) {
#pragma unroll
      for (int bi = 0; bi < kMaxBranches; ++bi) {
        if (bi < a.branch_count)
          add_lowrank_bf16<true>(smem_raw, a.branches[bi].mid, a.branches[bi].up, a.M, N, a.branches[bi].rank, bm, bn, acc);
      }
    }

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

  quantize_and_lora_down<EmitAct>(smem_raw, a.fc2_smooth, a.fc2_lora_down, a.fc2_codes, a.fc2_s_x, a.fc2_lora_t_f32,
                                  a.act_out, a.M, a.N_half, a.fc2_s_stride, bm, bn_grp, tg);
}

}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream,
                               const SwiGLUBranch* branches, int branch_count, __nv_bfloat16* act_out) {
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

  if (branch_count < 0 || branch_count > kMaxBranches)
    throw std::runtime_error("w4a8 multiply_swiglu_quantize: branch_count out of range");
  if (rows > 0) {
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
        .act_out = act_out,
        .branches = {},
        .branch_count = branch_count,
        .M = rows,
        .N_half = cols,
        .K = fc1.cols,
        .s_x_stride = x.scale_stride,
        .fc2_s_stride = stride,
        .fc1_rank = fc1.rank,
        .n_serpentine = false,
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
    auto launch = [&]<bool HasBr, bool EmitA>() {
      const int dev = configure_smem<swiglu_quant256_r32_kernel<HasBr, EmitA>>(kSwiGLUSmem);
      args.n_serpentine = use_n_serpentine_swizzle(dev);
      swiglu_quant256_r32_kernel<HasBr, EmitA><<<m_tiles * g_tiles, kThreads, kSwiGLUSmem, stream>>>(args);
    };
    if (branch_count > 0) {
      if (act_out) launch.template operator()<true, true>();
      else launch.template operator()<true, false>();
    } else {
      if (act_out) launch.template operator()<false, true>();
      else launch.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
    launch_reduce_lora_t_r32(lora_t_f32, lora_t, rows, g_tiles, stream);
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, fc2.rank, 256};
}

}

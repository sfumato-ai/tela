#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

#include <atomic>
#include <stdexcept>
#include <string>

namespace h3::linear {

namespace {

constexpr int group = 256;
constexpr int warps = 7;
constexpr int half_warps = warps * 2;
constexpr int max_passes = 8;
constexpr int max_norm_groups_per_warp = 8;
constexpr int smem_group_stride = 16 * 17;  // 272 floats per half-warp: gcd(17,32)=1 and 272%32=16 -> 0 bank conflicts across warp
constexpr unsigned all_lanes = 0xffffffffu;

// rotate_group16 (half-warp = 1 group, 16 elems/lane, 2 zero-bank-conflict smem transposes) halves LSU traffic.
__device__ void rotate_group16(float (&v)[16], float* sm, int t, unsigned half_mask) {
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3, v[d2 + 4] = s - 2.f * a2, v[d2 + 8] = s - 2.f * a1, v[d2 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3, v[q + 1] = s - 2.f * a2, v[q + 2] = s - 2.f * a1, v[q + 3] = s - 2.f * a0;
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3, v[d0 + 4] = s - 2.f * a2, v[d0 + 8] = s - 2.f * a1, v[d0 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f, v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f, v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

__device__ void rotate_group8(float (&x)[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t = x[j] + __shfl_xor_sync(all_lanes, x[j], 8), s = t + __shfl_xor_sync(all_lanes, t, 16);
    x[j] = s - 2.f * __shfl_xor_sync(all_lanes, x[j], 24);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t = x[j] + __shfl_xor_sync(all_lanes, x[j], 4), s = t + __shfl_xor_sync(all_lanes, t, 2);
    x[j] = s - 2.f * __shfl_xor_sync(all_lanes, x[j], 6);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float p = x[j] + x[j + 4], s = p + __shfl_xor_sync(all_lanes, p, 1);
    const float other_low = __shfl_xor_sync(all_lanes, x[j + 4], 1), other_high = __shfl_xor_sync(all_lanes, x[j], 1);
    x[j] = s - 2.f * other_low, x[j + 4] = s - 2.f * other_high;
  }
#pragma unroll
  for (int q = 0; q < 8; q += 4) {
    const float s = (x[q] + x[q + 1]) + (x[q + 2] + x[q + 3]);
    const float a0 = x[q], a1 = x[q + 1], a2 = x[q + 2], a3 = x[q + 3];
    x[q] = (s - 2.f * a3) * 0.0625f, x[q + 1] = (s - 2.f * a2) * 0.0625f;
    x[q + 2] = (s - 2.f * a1) * 0.0625f, x[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

struct Activations {
  Input input;
  const __nv_bfloat16* x;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    float a[8], b[8];
    read_input8(input, x, row, col, cols, a);
    read_input8(input, x, row, col + 8, cols, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = a[i], v[i + 8] = b[i];
  }
};
struct Weights {
  const float* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const float4* p = reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = p[i];
      v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
  }
};

__device__ float noise(std::uint64_t i, std::uint64_t seed) {
  const std::uint64_t key = i + seed;
  const std::uint32_t state = (std::uint32_t(key) ^ std::uint32_t(key >> 32)) * 747796405u + 2891336453u;
  const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float(((word >> 22u) ^ word) >> 8) * 0x1.0p-24f;
}

template <int Passes, class Load>
__global__ void __launch_bounds__(warps * 32)
    quantize_rows(Load load, std::int8_t* codes, float* scale, int cols, bool is_stochastic, std::uint64_t seed) {
  __shared__ float warp_peak[warps];
  __shared__ float scratch[half_warps * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * half_warps;
    if (g >= n_groups) continue;
    load(row, g * group + 16 * t, cols, v[p]);
    rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * half_warps;
    if (g >= n_groups) continue;
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    std::int8_t out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float scaled = v[p][j] * inverse;
      const float rounded = is_stochastic ? floorf(scaled + noise(at + j, seed)) : rintf(scaled);
      out[j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rounded)));
    }
    *reinterpret_cast<uint4*>(codes + at) = *reinterpret_cast<const uint4*>(out);
  }
}

template <int Passes = 1, class Load>
void launch_quantize_rows(int passes, Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic,
                          std::uint64_t seed, cudaStream_t stream) {
  if (passes <= Passes) {
    quantize_rows<Passes><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, is_stochastic, seed);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < max_passes) {
    launch_quantize_rows<Passes + 1>(passes, load, codes, scale, rows, cols, is_stochastic, seed, stream);
  } else {
    throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns exceed the quantizer's " + std::to_string(group * half_warps * max_passes));
  }
}

template <class Load>
void quantize_to(Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic, std::uint64_t seed, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  if (rows == 0) return;
  const int n_groups = cols / group;
  launch_quantize_rows(div_up(n_groups, half_warps), load, codes, scale, rows, cols, is_stochastic, seed, stream);
}

__global__ void __launch_bounds__(warps * 32) dequantize_rows(const std::int8_t* codes, const float* scale, float* out, int cols) {
  __shared__ float scratch[half_warps * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const float row_scale = scale[row];
  for (int g = hw; g < n_groups; g += half_warps) {
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    const uint4 raw = *reinterpret_cast<const uint4*>(codes + at);
    const std::int8_t* c = reinterpret_cast<const std::int8_t*>(&raw);
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = float(c[j]) * row_scale;
    rotate_group16(v, sm, t, half_mask);
    float4* o = reinterpret_cast<float4*>(out + at);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]};
  }
}

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
};

__device__ void pack_bf16(const float (&v)[8], uint4& raw) {
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
}

__device__ void load_floats8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

template <int Groups, bool HasResidual>
__global__ void __launch_bounds__(warps * 32)
    quantize_norm_rows(NormArgs a, __nv_bfloat16* x, int begin, std::int8_t* codes, float* scale, int cols) {
  extern __shared__ uint4 staged[];
  __shared__ float warp_peak[warps], row_inverse;
  const int index = blockIdx.x, row = begin + index, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  int mod = 0;
  for (int r = 0; r < a.count; ++r)
    if (row >= a.ranges[r].begin && row < a.ranges[r].end) mod = a.ranges[r].mod;
  const std::size_t base = std::size_t(row) * cols;
  uint4 held[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const int group_index = warp + g * warps;
    if (group_index >= n_groups) continue;
    const int col = group_index * group + 8 * lane;
    held[g] = *reinterpret_cast<const uint4*>(x + base + col);
    if constexpr (HasResidual) {
      float h[8], y[8], gate[8];
      unpack_bf16(held[g], h);
      unpack_bf16(*reinterpret_cast<const uint4*>(a.y + base + col), y);
      load_floats8(a.gate + std::size_t(mod) * a.stride + col, gate);
#pragma unroll
      for (int k = 0; k < 8; ++k) h[k] = fmaf(y[k], gate[k], h[k]);
      pack_bf16(h, held[g]);
      *reinterpret_cast<uint4*>(x + base + col) = held[g];
    }
    staged[group_index * 32 + lane] = held[g];
  }
  __syncthreads();
  if (warp == 0) {
    float sum = 0.f;
    for (int g = 0; g < n_groups; ++g) {
      float v[8];
      unpack_bf16(staged[g * 32 + lane], v);
#pragma unroll
      for (int k = 0; k < 8; ++k) sum = fmaf(v[k], v[k], sum);
    }
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) row_inverse = rsqrtf(sum / float(cols) + a.eps);
  }
  __syncthreads();
  const float inverse = row_inverse;
  const float *row_shift = a.shift + std::size_t(mod) * a.stride, *row_scale = a.scale + std::size_t(mod) * a.stride;
  float v[Groups][8];
  float peak = 0.f;
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const int group_index = warp + g * warps;
    if (group_index >= n_groups) continue;
    const int col = group_index * group + 8 * lane;
    float h[8], w[8], sh[8], sc[8];
    unpack_bf16(held[g], h);
    unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), w);
    load_floats8(row_shift + col, sh);
    load_floats8(row_scale + col, sc);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[g][k] = fmaf(h[k] * inverse * w[k], 1.f + sc[k], sh[k]);
    uint4 rounded;
    pack_bf16(v[g], rounded);
    unpack_bf16(rounded, v[g]);
    rotate_group8(v[g]);
#pragma unroll
    for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(v[g][j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
  if (threadIdx.x == 0) scale[index] = top / 127.f;
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const int group_index = warp + g * warps;
    if (group_index >= n_groups) continue;
    std::int8_t out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[g][j] * inv_scale))));
    *reinterpret_cast<uint2*>(codes + std::size_t(index) * cols + group_index * group + 8 * lane) = *reinterpret_cast<const uint2*>(out);
  }
}

template <int Groups = 1>
void launch_quantize_norm(int groups_per_warp, const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                          std::int8_t* codes, float* scale, int cols, cudaStream_t stream) {
  if (groups_per_warp <= Groups) {
    const std::size_t shared = std::size_t(cols) * sizeof(__nv_bfloat16);
    if (has_residual) quantize_norm_rows<Groups, true><<<rows, warps * 32, shared, stream>>>(a, x, begin, codes, scale, cols);
    else quantize_norm_rows<Groups, false><<<rows, warps * 32, shared, stream>>>(a, x, begin, codes, scale, cols);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Groups < max_norm_groups_per_warp) {
    launch_quantize_norm<Groups + 1>(groups_per_warp, a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else {
    throw std::runtime_error("int8 quantize_norm: " + std::to_string(cols) + " columns exceed its " + std::to_string(group * warps * max_norm_groups_per_warp));
  }
}

template <class ThreadMap>
struct VisitorGateGather {
  struct Arguments {
    const float* table = nullptr;
    int stride = 0;
    const norm::Range* ranges = nullptr;
    int count = 0, begin = 0;
  };
  using Params = Arguments;
  struct SharedStorage {};

  static constexpr int Stages = ThreadMap::Stages;
  static constexpr int vec_bits = ThreadMap::kElementsPerAccess * cutlass::sizeof_bits<float>::value;
  using VecType = cutlass::uint_bit_t<cute::min(128, vec_bits)>;
  static constexpr int VecLength = sizeof(VecType) / sizeof(float);

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  CUTLASS_HOST_DEVICE VisitorGateGather() {}
  CUTLASS_HOST_DEVICE VisitorGateGather(Params const& params, SharedStorage const&) : params_ptr(&params) {}

  Params const* params_ptr = nullptr;

  template <class RTensor, class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CUTLASS_DEVICE Callbacks(RTensor&& r_gate, CTensor&& c_gate, ProblemShape problem_shape, Params const* params_ptr)
        : r_gate(cute::forward<RTensor>(r_gate)), c_gate(cute::forward<CTensor>(c_gate)),
          problem_shape(problem_shape), params_ptr(params_ptr) {}

    RTensor r_gate;
    CTensor c_gate;
    ProblemShape problem_shape;
    Params const* params_ptr;

    CUTLASS_DEVICE void begin_step(int step_idx) {
      using namespace cute;
      clear(r_gate(_, _, _, step_idx % Stages));
      auto coord_v = filter(c_gate(_, _, _, step_idx));
      auto dst_v = filter(r_gate(_, _, _, step_idx % Stages));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(dst_v); ++i) {
        const auto c = coord_v(i);
        const bool guard = elem_less(c, problem_shape);
        int mod = 0;
        if (guard) {
          const int row = params_ptr->begin + int(get<0>(c));
          for (int r = 0; r < params_ptr->count; ++r)
            if (row >= params_ptr->ranges[r].begin && row < params_ptr->ranges[r].end) mod = params_ptr->ranges[r].mod;
        }
        const void* src = params_ptr->table + std::size_t(mod) * params_ptr->stride + int(get<1>(c));
        cutlass::arch::global_load<VecType, sizeof(VecType)>(dst_v(i), src, guard);
      }
    }

    template <class ElementAccumulator, int FragmentSize>
    CUTLASS_DEVICE auto visit(int iter_idx, int, int, int frg_idx, cutlass::Array<ElementAccumulator, FragmentSize> const&) {
      using namespace cute;
      auto r_frg = recast<cutlass::Array<float, FragmentSize>>(coalesce(r_gate(_, _, _, iter_idx % Stages)));
      return r_frg(frg_idx);
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord threadblock_tile_offset, int thread_idx, ProblemShape problem_shape) {
    using namespace cute;
    auto m_dummy = make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), problem_shape,
                               make_stride(int64_t(get<1>(problem_shape)), _1{}, int64_t(0)));
    auto t_g_dummy = recast<VecType>(group_modes<3, 6>(ThreadMap::partition(m_dummy, thread_idx, threadblock_tile_offset)));
    auto r_gate = make_tensor<VecType>(make_layout(flatten(make_shape(take<0, 3>(t_g_dummy.shape()), Int<Stages>{}))));
    auto c_id = make_identity_tensor(problem_shape);
    auto c_gate = outer_partition(group_modes<3, 6>(ThreadMap::partition(c_id, thread_idx, threadblock_tile_offset)),
                                  Shape<Int<VecLength>>{}, (_0{}));
    return Callbacks<decltype(r_gate), decltype(c_gate), ProblemShape>(cute::move(r_gate), cute::move(c_gate), problem_shape, params_ptr);
  }
};

struct GemmBase {
  using Output = cutlass::bfloat16_t;
  using Layout = cutlass::layout::RowMajor;
  static constexpr int align = 16;
  static constexpr int align_out = 128 / cutlass::sizeof_bits<Output>::value;
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, WarpTile, Output, align_out, 1>;
  using Accumulator = cutlass::epilogue::threadblock::VisitorAccFetch;
  using RowScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, float, cute::Stride<cute::_1, cute::_0, int32_t>>;
  using ColumnScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, Output, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Times = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Plus = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
                                                                cute::Stride<int64_t, cute::_1, int64_t>>;
  using ByRow = cutlass::epilogue::threadblock::Sm80EVT<Times, Accumulator, RowScale>;
  using ByColumn = cutlass::epilogue::threadblock::Sm80EVT<Times, ByRow, ColumnScale>;
  using WithBias = cutlass::epilogue::threadblock::Sm80EVT<Plus, ByColumn, Bias>;

  template <class Epilogue, int SwizzleN = 8>
  using AdapterFor = cutlass::gemm::device::GemmUniversalAdapter<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      std::int8_t, Layout, cutlass::ComplexTransform::kNone, align,
      std::int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, align,
      Output, Layout, align_out, std::int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, WarpTile,
      Instruction, Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>, 3,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel>;
};

template <int SwizzleN>
struct Gemm : GemmBase {
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, WithBias>;
  using Adapter = AdapterFor<Epilogue, SwizzleN>;
};

struct GemmGate : GemmBase {
  using AuxLoadH = cutlass::epilogue::threadblock::VisitorAuxLoad<ThreadMap, Output, cute::Stride<int64_t, cute::_1, int64_t>>;
  using GateGather = VisitorGateGather<ThreadMap>;
  using MulAdd = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiply_add, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Fused = cutlass::epilogue::threadblock::Sm80EVT<MulAdd, WithBias, GateGather, AuxLoadH>;
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, Fused>;
  using Adapter = AdapterFor<Epilogue, 8>;
};

// Cached per-device L2 cache size in bytes so runtime swizzle dispatch follows hardware facts without #ifs.
std::size_t device_l2_bytes() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  static std::atomic<std::size_t> cache[32]{};
  if (dev >= 0 && dev < 32) {
    const std::size_t hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int l2 = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
  const std::size_t bytes = l2 > 0 ? std::size_t(l2) : 0;
  if (dev >= 0 && dev < 32) cache[dev].store(bytes, std::memory_order_relaxed);
  return bytes;
}

struct DualSwiGLU {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

  static_assert(IteratorB::ThreadMap::Iterations::kContiguous == 1, "expected contiguous-1 B thread map");
  static_assert(IteratorB::ThreadMap::Delta::kStrided * IteratorB::ThreadMap::Iterations::kStrided == 32,
                "expected 32-col warp-raked B map so no thread straddles the 128-col gate/up split");

  static constexpr int epi_stride = 132;  // 128 + 4 float padding eliminates shared-memory bank conflicts
  struct EpiStorage {
    float gate[32][epi_stride];
    float up[32][epi_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiStorage epi;
  };
  static_assert(sizeof(EpiStorage) <= sizeof(typename Mma::SharedStorage), "epilogue must reuse mainloop smem");
};

__global__ void __launch_bounds__(256, 1)
dual_swiglu_kernel(int m, int h, int k,
                   const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                   const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                   const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                   int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DualSwiGLU::SharedStorage*>(smem_raw);

  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 128 >= h) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DualSwiGLU::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DualSwiGLU::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DualSwiGLU::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  const int c0_b = DualSwiGLU::IteratorB::ThreadMap::initial_offset(tid).strided();
  const std::int8_t* ptr_b = c0_b >= 128 ? (w + std::int64_t(h - 128) * k) : w;
  DualSwiGLU::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                               cutlass::MatrixCoord(0, bn * 128));

  DualSwiGLU::Mma mma(smem.main_loop, tid, warp, lane);
  DualSwiGLU::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1, is_up = wn >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
  float (*dst_tile)[DualSwiGLU::epi_stride] = is_up ? smem.epi.up : smem.epi.gate;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    const float2 ws = *reinterpret_cast<const float2*>(w_scale + col);
    ws0[ni] = ws.x, ws1[ni] = ws.y;
    if (bias) {
      const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
      b0[ni] = bp.x, b1[ni] = bp.y;
    } else {
      b0[ni] = 0.f, b1[ni] = 0.f;
    }
  }

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
  const int row_in_step = tid >> 4, col_vec = (tid & 15) * 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<float2*>(&dst_tile[r0_loc][c_loc]) = {float(d[0]) * xs0 * ws0[ni] + b0[ni],
                                                              float(d[1]) * xs0 * ws1[ni] + b1[ni]};
      *reinterpret_cast<float2*>(&dst_tile[r1_loc][c_loc]) = {float(d[2]) * xs1 * ws0[ni] + b0[ni],
                                                              float(d[3]) * xs1 * ws1[ni] + b1[ni]};
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const int r_loc = w * 16 + row_in_step;
      const int r_glob = bm * 128 + w * 64 + mi * 16 + row_in_step;
      if (r_glob < m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec]);
        const float4 g1 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec + 4]);
        const float4 u0 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec]);
        const float4 u1 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec + 4]);
        uint4 vo;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        po[0] = __floats2bfloat162_rn(__fdividef(g0.x, 1.f + __expf(-g0.x)) * u0.x,
                                      __fdividef(g0.y, 1.f + __expf(-g0.y)) * u0.y);
        po[1] = __floats2bfloat162_rn(__fdividef(g0.z, 1.f + __expf(-g0.z)) * u0.z,
                                      __fdividef(g0.w, 1.f + __expf(-g0.w)) * u0.w);
        po[2] = __floats2bfloat162_rn(__fdividef(g1.x, 1.f + __expf(-g1.x)) * u1.x,
                                      __fdividef(g1.y, 1.f + __expf(-g1.y)) * u1.y);
        po[3] = __floats2bfloat162_rn(__fdividef(g1.z, 1.f + __expf(-g1.z)) * u1.z,
                                      __fdividef(g1.w, 1.f + __expf(-g1.w)) * u1.w);
        *reinterpret_cast<uint4*>(y + std::size_t(r_glob) * h + bn * 128 + col_vec) = vo;
      }
    }
    if (mi < 3) __syncthreads();
  }
}

template <class Adapter>
void run_gemm(const typename Adapter::Arguments& args, cudaStream_t stream, const char* what) {
  Adapter gemm;
  if (const cutlass::Status status = gemm.can_implement(args); status != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(status));
  if (const cutlass::Status run = gemm(args, nullptr, stream); run != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(run));
  CUDA_CHECK(cudaGetLastError());
}

}

namespace int8 {

std::size_t coded_bytes(Input, int rows, int cols) {
  return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * sizeof(float), 256);
}

CodedBuf coded_at(void* memory, int rows, int cols) {
  auto* codes = static_cast<std::int8_t*>(memory);
  auto* scale = reinterpret_cast<float*>(codes + round_up(std::size_t(rows) * cols, 256));
  return {.codes = codes, .scale = scale, .rows = rows, .cols = cols};
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  const CodedBuf out = coded_at(memory, rows, cols);
  quantize_to(Activations{input, x}, out.codes, out.scale, rows, cols, false, 0, stream);
  return out.view();
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                        static_cast<const void*>(norm.scale)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: rows and tables must be 16-byte aligned");
  if (norm.residual) {
    for (const void* p : {static_cast<const void*>(norm.residual->y), static_cast<const void*>(norm.residual->gate)})
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: residual rows and gate must be 16-byte aligned");
  }
  if (norm.stride % 8 != 0) throw std::invalid_argument("int8 quantize_norm: the table stride must be a multiple of 8");
  const CodedBuf out = coded_at(memory, rows, cols);
  if (rows > 0) {
    const NormArgs args{.weight = norm.weight, .eps = norm.eps, .shift = norm.shift, .scale = norm.scale,
                        .gate = norm.residual ? norm.residual->gate : nullptr, .y = norm.residual ? norm.residual->y : nullptr,
                        .stride = norm.stride, .count = norm.count, .ranges = norm.ranges};
    const int n_groups = cols / group;
    launch_quantize_norm(div_up(n_groups, warps), args, norm.residual.has_value(), x, begin, rows, out.codes, out.scale, cols, stream);
  }
  return out.view();
}

template <int SwizzleN>
void launch_multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  using G = Gemm<SwizzleN>;
  using Epilogue = typename G::Epilogue;
  const int m = x.rows, n = w.rows, k = w.cols;
  typename Epilogue::Arguments epilogue{
      {{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
       {const_cast<typename G::Output*>(reinterpret_cast<const typename G::Output*>(w.bias)), typename G::Output(0), {cute::_0{}, cute::_1{}, n}},
       {}},
      {reinterpret_cast<typename G::Output*>(y), {int64_t(n), cute::_1{}, int64_t(m) * n}}};
  const typename G::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                            nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<typename G::Adapter>(args, stream, "int8 multiply");
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (x.rows == 0) return;
  // Smaller-L2 GPUs (< 32 MiB, e.g. 3090 6 MiB) prefer Swizzle<4> on tall/large-M projections to avoid L2 thrash,
  // while large-L2 GPUs (>= 32 MiB, e.g. 4090 72 MiB) saturate L2 reuse with Swizzle<8>. Numerically bit-identical.
  if (device_l2_bytes() < (32ull << 20) && x.rows >= 8192) launch_multiply<4>(x, w, y, stream);
  else launch_multiply<8>(x, w, y, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_gate: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 8 != 0 || gate.stride % 8 != 0) throw std::invalid_argument("int8 multiply_gate: width and table stride must be multiples of 8");
  for (const void* p : {static_cast<const void*>(gate.h), static_cast<const void*>(gate.table)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 multiply_gate: h and table must be 16-byte aligned");
  if (x.rows == 0) return;
  using Epilogue = GemmGate::Epilogue;
  const int m = x.rows, n = w.rows, k = w.cols;
  auto* h_at = reinterpret_cast<GemmGate::Output*>(gate.h + std::size_t(gate.begin) * n);
  const cute::Stride<int64_t, cute::_1, int64_t> h_stride{int64_t(n), cute::_1{}, int64_t(m) * n};
  Epilogue::Arguments epilogue{
      {{{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
        {const_cast<GemmGate::Output*>(reinterpret_cast<const GemmGate::Output*>(w.bias)), GemmGate::Output(0), {cute::_0{}, cute::_1{}, n}},
        {}},
       {gate.table, gate.stride, gate.ranges, gate.count, gate.begin},
       {h_at, GemmGate::Output(0), h_stride},
       {}},
      {h_at, h_stride}};
  const GemmGate::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                          nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<GemmGate::Adapter>(args, stream, "int8 multiply_gate");
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 256 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight rows must be a multiple of 256");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight cols must be a multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(y) % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: output must be 16-byte aligned");
  if (x.rows == 0) return;
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  constexpr std::size_t smem_bytes = sizeof(DualSwiGLU::SharedStorage);
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  static std::atomic<std::uint64_t> configured_mask{0};
  if (dev < 0 || dev >= 64 || ((configured_mask.load(std::memory_order_relaxed) >> dev) & 1ull) == 0) {
    CUDA_CHECK(cudaFuncSetAttribute(dual_swiglu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes)));
    if (dev >= 0 && dev < 64) configured_mask.fetch_or(1ull << dev, std::memory_order_relaxed);
  }
  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, h, k}, {128, 128, 64}, 1);
  const dim3 grid = swizzle.get_grid_shape(grid_shape);
  const int log_tile = swizzle.get_log_tile(grid_shape);
  dual_swiglu_kernel<<<grid, 256, smem_bytes, stream>>>(m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale,
                                                        static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, y, log_tile);
  CUDA_CHECK(cudaGetLastError());
}

void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to(Weights{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  if (w.cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(w.cols) + " columns are not a multiple of " + std::to_string(group));
  if (w.rows == 0) return;
  dequantize_rows<<<w.rows, warps * 32, 0, stream>>>(static_cast<const std::int8_t*>(w.codes), w.scale, out, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

}

}

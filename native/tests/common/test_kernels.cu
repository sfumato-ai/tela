#include "common/test_kernels.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/int4_common.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace test_kernels {
namespace {

constexpr int k_threads = 256;

__global__ void transpose_f64_kernel(const double* __restrict__ src, double* __restrict__ dst, int rows, int cols) {
  __shared__ double tile[16][17];
  const int x = blockIdx.x * 16 + threadIdx.x;
  const int y = blockIdx.y * 16 + threadIdx.y;
  if (y < rows && x < cols) tile[threadIdx.y][threadIdx.x] = src[std::size_t(y) * cols + x];
  __syncthreads();
  const int tx = blockIdx.y * 16 + threadIdx.x;
  const int ty = blockIdx.x * 16 + threadIdx.y;
  if (ty < cols && tx < rows) dst[std::size_t(ty) * rows + tx] = tile[threadIdx.x][threadIdx.y];
}

__global__ void symmetrize_f64_kernel(double* __restrict__ a, int k) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(k) * k) return;
  const int r = static_cast<int>(idx / std::size_t(k));
  const int c = static_cast<int>(idx % std::size_t(k));
  if (r < c) {
    const double v = 0.5 * (a[std::size_t(r) * k + c] + a[std::size_t(c) * k + r]);
    a[std::size_t(r) * k + c] = v;
    a[std::size_t(c) * k + r] = v;
  }
}

__global__ void frob_diff_eye_sq_f64_kernel(const double* __restrict__ a, int k, double* __restrict__ out) {
  __shared__ double smem[k_threads / 32];
  const std::size_t total = std::size_t(k) * k;
  double acc = 0.0;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += std::size_t(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(i / std::size_t(k));
    const int c = static_cast<int>(i % std::size_t(k));
    const double d = a[i] - (r == c ? 1.0 : 0.0);
    acc += d * d;
  }
  const double block_total = tela::kernels::block_reduce_sum<k_threads, false>(acc, smem);
  if (threadIdx.x == 0) atomicAdd(out, block_total);
}

template <int GroupSize>
__global__ void __launch_bounds__(k_threads)
    quantize_residual_weight_kernel(const float* __restrict__ residual, int rows, int cols, float clip_ratio,
                                    std::uint8_t* __restrict__ q_weight, __half* __restrict__ w_scale_nk) {
  constexpr int k_lanes_per_grp = GroupSize / 8;
  constexpr int k_grps_per_block = k_threads / k_lanes_per_grp;
  const int groups = cols / GroupSize;
  const int grp_global = blockIdx.x * k_grps_per_block + (threadIdx.x / k_lanes_per_grp);
  if (grp_global >= rows * groups) return;
  const int row = grp_global / groups;
  const int g = grp_global % groups;
  const int tg = threadIdx.x & (k_lanes_per_grp - 1);
  const int col = g * GroupSize + tg * 8;

  const auto* p4 = reinterpret_cast<const float4*>(residual + std::size_t(row) * cols + col);
  const float4 a = p4[0];
  const float4 b = p4[1];
  float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  tela::linear::int4::detail::walsh_hadamard<GroupSize>(v, tg);
  __half s_h;
  const std::uint32_t packed = tela::linear::int4::detail::quantize_group_pack<GroupSize>(v, clip_ratio, s_h);
  *reinterpret_cast<std::uint32_t*>(q_weight + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (tg == 0) w_scale_nk[std::size_t(row) * groups + g] = s_h;
}

__global__ void accumulate_col_sq_bf16_kernel(const __nv_bfloat16* __restrict__ x, int rows, int cols,
                                              double* __restrict__ sum_sq) {
  const int col = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (col >= cols) return;
  double acc = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double v = double(__bfloat162float(x[std::size_t(r) * cols + col]));
    acc += v * v;
  }
  sum_sq[col] += acc;
}

__global__ void hmax2_f16_oracle_kernel(const std::uint16_t* __restrict__ vals, int count,
                                        std::uint16_t* __restrict__ out_emulated,
                                        std::uint16_t* __restrict__ out_native) {
  const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  const int total = count * count;
  if (idx >= total) return;
  const int i = idx / count;
  const int j = idx % count;
  const __half a_lo = __ushort_as_half(vals[i]);
  const __half a_hi = __ushort_as_half(vals[j]);
  const __half b_lo = __ushort_as_half(vals[j]);
  const __half b_hi = __ushort_as_half(vals[i]);
  const __half2 ha = __halves2half2(a_lo, a_hi);
  const __half2 hb = __halves2half2(b_lo, b_hi);
  const __half2 emu = tela::kernels::detail::hmax2_f16_emulated(ha, hb);
  const __half2 nat = tela::kernels::hmax2_f16(ha, hb);
  out_emulated[2 * idx + 0] = __half_as_ushort(__low2half(emu));
  out_emulated[2 * idx + 1] = __half_as_ushort(__high2half(emu));
  out_native[2 * idx + 0] = __half_as_ushort(__low2half(nat));
  out_native[2 * idx + 1] = __half_as_ushort(__high2half(nat));
}

}  // namespace

void transpose_f64(const double* src, double* dst, int rows, int cols, cudaStream_t stream) {
  TELA_CHECK(src != nullptr && dst != nullptr && rows > 0 && cols > 0, "test_kernels::transpose_f64: invalid args");
  const dim3 blk(16, 16);
  const dim3 grd(tela::div_up(cols, 16), tela::div_up(rows, 16));
  transpose_f64_kernel<<<grd, blk, 0, stream>>>(src, dst, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void symmetrize_f64(double* a, int k, cudaStream_t stream) {
  TELA_CHECK(a != nullptr && k > 0, "test_kernels::symmetrize_f64: invalid args");
  symmetrize_f64_kernel<<<tela::blocks_for(std::size_t(k) * k, k_threads), k_threads, 0, stream>>>(a, k);
  CUDA_CHECK(cudaGetLastError());
}

double frob_diff_eye_rel_f64(const double* a, int k, cudaStream_t stream) {
  TELA_CHECK(a != nullptr && k > 0, "test_kernels::frob_diff_eye_rel_f64: invalid args");
  tela::Arena scalar_arena;
  scalar_arena.resize(sizeof(double));
  auto* d_scalar = reinterpret_cast<double*>(scalar_arena.at(0));
  CUDA_CHECK(cudaMemsetAsync(d_scalar, 0, sizeof(double), stream));
  const int red_blocks = std::min(1024, static_cast<int>(tela::blocks_for(std::size_t(k) * k, k_threads)));
  frob_diff_eye_sq_f64_kernel<<<red_blocks, k_threads, 0, stream>>>(a, k, d_scalar);
  CUDA_CHECK(cudaGetLastError());
  double sq = 0.0;
  CUDA_CHECK(cudaMemcpyAsync(&sq, d_scalar, sizeof(double), cudaMemcpyDeviceToHost, stream));
  tela::gpu::sync_download(stream);
  return std::sqrt(sq) / std::sqrt(double(k));
}

void quantize_residual_weight(const float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                              __half* w_scale_nk, cudaStream_t stream, int group) {
  TELA_CHECK(rows > 0 && cols > 0 && (group == 64 || group == 128 || group == 256) && (cols % group) == 0,
             "test_kernels::quantize_residual_weight: invalid args");
  const auto launch = [&]<int G>() {
    const int total_grps = rows * (cols / G);
    const int blocks = tela::div_up(total_grps, k_threads / (G / 8));
    quantize_residual_weight_kernel<G><<<blocks, k_threads, 0, stream>>>(residual, rows, cols, clip_ratio, q_weight,
                                                                         w_scale_nk);
  };
  if (group == 256) launch.template operator()<256>();
  else if (group == 128) launch.template operator()<128>();
  else launch.template operator()<64>();
  CUDA_CHECK(cudaGetLastError());
}

void accumulate_col_sq_bf16(const __nv_bfloat16* x, int rows, int cols, double* sum_sq, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(x != nullptr && sum_sq != nullptr, "test_kernels::accumulate_col_sq_bf16: null pointer");
  accumulate_col_sq_bf16_kernel<<<tela::blocks_for(cols, k_threads), k_threads, 0, stream>>>(x, rows, cols, sum_sq);
  CUDA_CHECK(cudaGetLastError());
}

void check_hmax2_f16_oracle(cudaStream_t stream) {
  constexpr std::array<std::uint16_t, 13> k_edge_f16 = {
      0xFC00u,  // -Inf
      0xFBFFu,  // -65504
      0xFBF0u,  // -65024 (~-65000)
      0xBE00u,  // -1.5
      0x8001u,  // -subnormal
      0x8000u,  // -0.0
      0x0000u,  // +0.0
      0x0001u,  // +subnormal
      0x3E00u,  // +1.5
      0x7BF0u,  // +65024 (~+65000)
      0x7BFFu,  // +65504
      0x7C00u,  // +Inf
      0x7E00u,  // qNaN
  };
  constexpr int k_count = static_cast<int>(k_edge_f16.size());
  constexpr int k_pairs = k_count * k_count;
  constexpr std::size_t k_out_elems = static_cast<std::size_t>(k_pairs) * 2u;

  tela::Arena arena;
  const std::size_t vals_off = 0u;
  const std::size_t emu_off = tela::round_up(k_edge_f16.size() * sizeof(std::uint16_t), std::size_t{256});
  const std::size_t nat_off = emu_off + tela::round_up(k_out_elems * sizeof(std::uint16_t), std::size_t{256});
  arena.resize(nat_off + tela::round_up(k_out_elems * sizeof(std::uint16_t), std::size_t{256}));

  auto* d_vals = reinterpret_cast<std::uint16_t*>(arena.at(vals_off));
  auto* d_emu = reinterpret_cast<std::uint16_t*>(arena.at(emu_off));
  auto* d_nat = reinterpret_cast<std::uint16_t*>(arena.at(nat_off));
  CUDA_CHECK(cudaMemcpyAsync(d_vals, k_edge_f16.data(), k_edge_f16.size() * sizeof(std::uint16_t),
                             cudaMemcpyHostToDevice, stream));
  hmax2_f16_oracle_kernel<<<tela::blocks_for(k_pairs, k_threads), k_threads, 0, stream>>>(d_vals, k_count, d_emu,
                                                                                          d_nat);
  CUDA_CHECK(cudaGetLastError());

  std::vector<std::uint16_t> h_emu(k_out_elems);
  std::vector<std::uint16_t> h_nat(k_out_elems);
  CUDA_CHECK(cudaMemcpyAsync(h_emu.data(), d_emu, k_out_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_nat.data(), d_nat, k_out_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
  tela::gpu::sync_download(stream);

  auto is_f16_nan = [](std::uint16_t bits) noexcept { return (bits & 0x7C00u) == 0x7C00u && (bits & 0x03FFu) != 0u; };
  auto is_f16_zero = [](std::uint16_t bits) noexcept { return (bits & 0x7FFFu) == 0u; };

  for (std::size_t idx = 0; idx < k_out_elems; ++idx) {
    const std::uint16_t eb = h_emu[idx];
    const std::uint16_t nb = h_nat[idx];
    const bool match = (eb == nb) || (is_f16_nan(eb) && is_f16_nan(nb)) || (is_f16_zero(eb) && is_f16_zero(nb));
    TELA_CHECK(match, "test_kernels::check_hmax2_f16_oracle: mismatch at lane " + std::to_string(idx) +
                          " emu=" + std::to_string(eb) + " native=" + std::to_string(nb));
  }
}

}  // namespace test_kernels

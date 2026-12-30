#include "kernels/attn/reuse.h"
#include "kernels/attn/rows.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cstdint>
#include <stdexcept>

namespace tela::attn {
namespace {

constexpr int warps = 8;

bool is_aligned_ptr(const void* ptr, std::size_t align) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) % align) == 0;
}

std::size_t kv_slot_bytes(std::size_t rh) noexcept {
  return rh * (2 * std::size_t(head_dim) * sizeof(std::int8_t) + 2 * sizeof(float));
}

__global__ void __launch_bounds__(warps * 32)
    extract_kv_kernel(const Source src, int active_rows, int kv_heads, std::size_t rh, std::int8_t* __restrict__ base) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= kv_heads) return;
  const int e = active_rows + r;
  const long long kv_stride = kv_stride_of(src);
  float kx[4], vx[4];
  load_head_row(src.k, src.k_norm, src, e, h, lane, kx);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + std::size_t(e) * std::size_t(kv_stride) +
                                                std::size_t(h) * std::size_t(src.head_stride) + 4 * lane),
                vx);
  store_reuse_kv_row(base, rh, std::size_t(r) * kv_heads + h, lane, kx, vx);
}

__global__ void __launch_bounds__(warps * 32)
    fill_qkv_tail_kernel(int active_rows, int heads, std::size_t rh, const std::int8_t* __restrict__ base,
                         __nv_bfloat16* __restrict__ qkv) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= heads) return;
  const int e = active_rows + r;
  const std::size_t width = std::size_t(heads) * head_dim;
  const std::size_t row_base = std::size_t(e) * 3 * width + std::size_t(h) * head_dim + 4 * lane;
  const std::size_t row_idx = std::size_t(r) * heads + h;
  float kx[4], vx[4];
  load_reuse_kv_part(base, rh, row_idx, 0, lane, kx);
  load_reuse_kv_part(base, rh, row_idx, 1, lane, vx);
  *reinterpret_cast<uint2*>(qkv + row_base) = make_uint2(0u, 0u);
  *reinterpret_cast<uint2*>(qkv + row_base + width) = pack_bf16x4(kx);
  *reinterpret_cast<uint2*>(qkv + row_base + 2 * width) = pack_bf16x4(vx);
}

__global__ void __launch_bounds__(warps * 32)
    fill_split_kv_tail_kernel(int active_rows, int kv_heads, long long kv_row_stride, std::size_t rh,
                              const std::int8_t* __restrict__ base, __nv_bfloat16* __restrict__ k_dst,
                              __nv_bfloat16* __restrict__ v_dst) {
  const int r = blockIdx.x, h = blockIdx.y * warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (h >= kv_heads) return;
  const int e = active_rows + r;
  const std::size_t off = std::size_t(e) * std::size_t(kv_row_stride) + std::size_t(h) * head_dim + 4 * lane;
  const std::size_t row_idx = std::size_t(r) * kv_heads + h;
  float kx[4], vx[4];
  load_reuse_kv_part(base, rh, row_idx, 0, lane, kx);
  load_reuse_kv_part(base, rh, row_idx, 1, lane, vx);
  *reinterpret_cast<uint2*>(k_dst + off) = pack_bf16x4(kx);
  *reinterpret_cast<uint2*>(v_dst + off) = pack_bf16x4(vx);
}

__global__ void __launch_bounds__(256)
    compact_perm_kernel(const std::int32_t* key_perm, const std::int32_t* order, int rows, int sparse_rows,
                        int active_rows, std::int32_t* query_perm) {
  constexpr int threads = 256, nwarps = threads / 32;
  __shared__ int warp_active[nwarps], warp_inactive[nwarps];
  __shared__ int total_active;
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const std::int32_t* kp = key_perm + std::size_t(h) * sparse_rows;
  const std::int32_t* ord = order + std::size_t(h) * rows;
  std::int32_t* qp = query_perm + std::size_t(h) * sparse_rows;

  int count = 0;
  for (int i = tid; i < sparse_rows; i += threads) count += ord[kp[i]] < active_rows;
#pragma unroll
  for (int o = 16; o; o >>= 1) count += __shfl_xor_sync(0xffffffffu, count, o);
  if (lane == 0) warp_active[warp] = count;
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    for (int w = 0; w < nwarps; ++w) sum += warp_active[w];
    total_active = sum;
  }
  __syncthreads();

  int active_base = 0, inactive_base = total_active;
  const unsigned lower_mask = (1u << lane) - 1u;
  for (int base = 0; base < sparse_rows; base += threads) {
    const int i = base + tid;
    const bool valid = i < sparse_rows;
    const std::int32_t p = valid ? kp[i] : 0;
    const bool active = valid && ord[p] < active_rows;
    const bool inactive = valid && !active;
    const unsigned amask = __ballot_sync(0xffffffffu, active);
    const unsigned imask = __ballot_sync(0xffffffffu, inactive);
    if (lane == 0) {
      warp_active[warp] = __popc(amask);
      warp_inactive[warp] = __popc(imask);
    }
    __syncthreads();
    int a_off = active_base + __popc(amask & lower_mask);
    int i_off = inactive_base + __popc(imask & lower_mask);
    for (int w = 0; w < warp; ++w) a_off += warp_active[w], i_off += warp_inactive[w];
    if (active) qp[a_off] = p;
    else if (inactive) qp[i_off] = p;
    for (int w = 0; w < nwarps; ++w) active_base += warp_active[w], inactive_base += warp_inactive[w];
    __syncthreads();
  }
}

}  // namespace

void extract_reuse_kv(const Source& src, int active_rows, int rows, int kv_heads, __nv_bfloat16* reuse_kv,
                      cudaStream_t stream) {
  TELA_CHECK(active_rows >= 0 && rows >= active_rows, "extract_reuse_kv: invalid row bounds");
  const int reusable = rows - active_rows;
  if (reusable == 0) return;
  TELA_CHECK(kv_heads > 0, "extract_reuse_kv: kv_heads must be positive");
  TELA_CHECK(src.k != nullptr && src.v != nullptr && reuse_kv != nullptr, "extract_reuse_kv: null buffer");
  TELA_CHECK(src.head_stride == head_dim, "extract_reuse_kv: head_stride must equal 128");
  TELA_CHECK(src.kv_row_stride >= 0, "extract_reuse_kv: kv_row_stride must be non-negative");
  const long long kv_stride = src.kv_row_stride > 0 ? src.kv_row_stride : src.row_stride;
  TELA_CHECK(kv_stride >= 1LL * kv_heads * head_dim && (kv_stride % 4) == 0,
             "extract_reuse_kv: invalid kv_row_stride");
  TELA_CHECK(is_aligned_ptr(src.k, alignof(uint2)) && is_aligned_ptr(src.v, alignof(uint2)),
             "extract_reuse_kv: k/v must be 8-byte aligned");
  TELA_CHECK(is_aligned_ptr(reuse_kv, alignof(float)), "extract_reuse_kv: reuse_kv must be 4-byte aligned");
  if (src.input == Input::qkv && !(src.reuse_tail && active_rows >= src.queries)) {
    TELA_CHECK(src.k_norm != nullptr && src.rope != nullptr, "extract_reuse_kv: qkv mode requires k_norm and rope");
  }
  const std::size_t rh = std::size_t(reusable) * std::size_t(kv_heads);
  const std::size_t kv_out_bytes = kv_slot_bytes(rh);
  const std::size_t tail_bytes = strided_bf16_span_bytes(reusable, kv_stride, kv_heads);
  const __nv_bfloat16* k_tail = src.k + std::size_t(active_rows) * std::size_t(kv_stride);
  const __nv_bfloat16* v_tail = src.v + std::size_t(active_rows) * std::size_t(kv_stride);
  TELA_CHECK(!overlaps(reuse_kv, kv_out_bytes, k_tail, tail_bytes), "extract_reuse_kv: reuse_kv overlaps k");
  TELA_CHECK(!overlaps(reuse_kv, kv_out_bytes, v_tail, tail_bytes), "extract_reuse_kv: reuse_kv overlaps v");
  extract_kv_kernel<<<dim3(reusable, div_up(kv_heads, warps)), warps * 32, 0, stream>>>(
      src, active_rows, kv_heads, rh, reinterpret_cast<std::int8_t*>(reuse_kv));
  CUDA_CHECK(cudaGetLastError());
}

void fill_reuse_kv(const ReuseDst& dst, int active_rows, int rows, int kv_heads, const __nv_bfloat16* reuse_kv,
                   cudaStream_t stream) {
  TELA_CHECK(active_rows >= 0 && rows >= active_rows, "fill_reuse_kv: invalid row bounds");
  const int reusable = rows - active_rows;
  if (reusable == 0) return;
  TELA_CHECK(kv_heads > 0 && reuse_kv != nullptr, "fill_reuse_kv: kv_heads must be positive and reuse_kv non-null");
  TELA_CHECK(dst.head_dim == head_dim, "fill_reuse_kv: head_dim must equal 128");
  TELA_CHECK(is_aligned_ptr(reuse_kv, alignof(float)), "fill_reuse_kv: reuse_kv must be 4-byte aligned");
  const std::size_t rh = std::size_t(reusable) * std::size_t(kv_heads);
  const std::size_t kv_in_bytes = kv_slot_bytes(rh);
  switch (dst.layout) {
    case ReuseLayout::packed_qkv: {
      TELA_CHECK(dst.qkv != nullptr && is_aligned_ptr(dst.qkv, alignof(uint2)),
                 "fill_reuse_kv: qkv must be non-null and 8-byte aligned");
      const std::size_t width = std::size_t(kv_heads) * head_dim;
      const std::size_t tail_bytes = std::size_t(reusable) * 3 * width * sizeof(__nv_bfloat16);
      const __nv_bfloat16* qkv_tail = dst.qkv + std::size_t(active_rows) * 3 * width;
      TELA_CHECK(!overlaps(qkv_tail, tail_bytes, reuse_kv, kv_in_bytes), "fill_reuse_kv: qkv overlaps reuse_kv");
      fill_qkv_tail_kernel<<<dim3(reusable, div_up(kv_heads, warps)), warps * 32, 0, stream>>>(
          active_rows, kv_heads, rh, reinterpret_cast<const std::int8_t*>(reuse_kv), dst.qkv);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    case ReuseLayout::split_kv: {
      TELA_CHECK(dst.k != nullptr && dst.v != nullptr, "fill_reuse_kv: split_kv requires non-null k and v");
      TELA_CHECK(is_aligned_ptr(dst.k, alignof(uint2)) && is_aligned_ptr(dst.v, alignof(uint2)),
                 "fill_reuse_kv: k/v must be 8-byte aligned");
      TELA_CHECK(dst.kv_row_stride >= 0, "fill_reuse_kv: kv_row_stride must be non-negative");
      const long long kv_stride = dst.kv_row_stride > 0 ? dst.kv_row_stride : 1LL * kv_heads * head_dim;
      TELA_CHECK(kv_stride >= 1LL * kv_heads * head_dim && (kv_stride % 4) == 0,
                 "fill_reuse_kv: invalid kv_row_stride");
      const std::size_t tail_bytes = strided_bf16_span_bytes(reusable, kv_stride, kv_heads);
      const __nv_bfloat16* k_tail = dst.k + std::size_t(active_rows) * std::size_t(kv_stride);
      const __nv_bfloat16* v_tail = dst.v + std::size_t(active_rows) * std::size_t(kv_stride);
      TELA_CHECK(!overlaps(k_tail, tail_bytes, reuse_kv, kv_in_bytes), "fill_reuse_kv: k overlaps reuse_kv");
      TELA_CHECK(!overlaps(v_tail, tail_bytes, reuse_kv, kv_in_bytes), "fill_reuse_kv: v overlaps reuse_kv");
      TELA_CHECK(!overlaps(k_tail, tail_bytes, v_tail, tail_bytes), "fill_reuse_kv: k overlaps v");
      fill_split_kv_tail_kernel<<<dim3(reusable, div_up(kv_heads, warps)), warps * 32, 0, stream>>>(
          active_rows, kv_heads, kv_stride, rh, reinterpret_cast<const std::int8_t*>(reuse_kv), dst.k, dst.v);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  throw std::invalid_argument("fill_reuse_kv: unknown ReuseLayout");
}

void compact_query_permutation(const std::int32_t* key_permutation, const std::int32_t* order, int rows,
                               int sparse_rows, int heads, int active_rows, std::int32_t* query_permutation,
                               cudaStream_t stream) {
  if (sparse_rows <= 0 || heads <= 0) return;
  compact_perm_kernel<<<heads, 256, 0, stream>>>(key_permutation, order, rows, sparse_rows, active_rows,
                                                 query_permutation);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::attn

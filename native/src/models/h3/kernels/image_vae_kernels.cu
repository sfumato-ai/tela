#include "models/h3/kernels/image_vae_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "models/h3/video_vae_config.h"

#include <cuda_bf16.h>

#include <numbers>

namespace h3::vae {

namespace {

constexpr int k_img_block = 256;
constexpr int k_f16_vec = 8;

static_assert(k_img_dim == 1024 && k_img_ff_dim == 4096 && k_img_ff_w1_dim == 8192);
static_assert(k_vae_ratio == 16 && k_img_proj_dim % k_f16_vec == 0);

__global__ void __launch_bounds__(k_img_block)
build_rope_2d_kernel(int batch_tiles, int h_lat, int w_lat, float2* __restrict__ rope,
                     std::int32_t* __restrict__ segs) {
  const int num_patches = h_lat * w_lat;
  const int seq_len = num_patches + k_img_suffix_tokens;
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row <= batch_tiles) segs[row] = row * seq_len;
  if (row >= batch_tiles * seq_len) return;

  const int local_r = row % seq_len;
  float2* out = rope + std::size_t(row) * k_img_rope_pairs;
  if (local_r >= num_patches) {
    for (int p = 0; p < k_img_rope_pairs; ++p) out[p] = make_float2(1.f, 0.f);
    return;
  }
  const float coords[2] = {2.f * ((float(local_r / w_lat) + 0.5f) / float(h_lat)) - 1.f,
                           2.f * ((float(local_r % w_lat) + 0.5f) / float(w_lat)) - 1.f};
  for (int axis = 0; axis < 2; ++axis) {
    for (int k = 0; k < 8; ++k) {
      const float angle =
          2.f * std::numbers::pi_v<float> * coords[axis] * powf(k_img_rope_theta, -float(k) * 0.125f);
      float s = 0.f, c = 1.f;
      sincosf(angle, &s, &c);
      out[axis * 8 + k] = make_float2(c, s);
    }
  }
}

__global__ void __launch_bounds__(k_img_block)
embed_image_tiles_kernel(const float* __restrict__ z, int batch_tiles, int h_lat, int w_lat,
                         const float* __restrict__ post_q_w, const float* __restrict__ post_q_b,
                         const float* __restrict__ x_emb_w, const float* __restrict__ x_emb_b,
                         const float* __restrict__ reg_tokens, __half* __restrict__ x_out) {
  const int num_patches = h_lat * w_lat;
  const int seq_len = num_patches + k_img_suffix_tokens;
  const int row = int(blockIdx.x);
  if (row >= batch_tiles * seq_len) return;
  const int b = row / seq_len, local_r = row % seq_len, tid = int(threadIdx.x);

  __shared__ float tok24[k_latent_channels];
  if (local_r < num_patches && tid < k_latent_channels) {
    const std::size_t tile_base = std::size_t(b) * k_latent_channels * num_patches;
    float acc = post_q_b[tid];
    const float* wrow = post_q_w + tid * k_latent_channels;
    for (int c = 0; c < k_latent_channels; ++c)
      acc = fmaf(z[tile_base + std::size_t(c) * num_patches + local_r], wrow[c], acc);
    tok24[tid] = __half2float(__float2half_rn(acc));
  }
  __syncthreads();

  __half* dst = x_out + std::size_t(row) * k_img_dim;
  if (local_r < num_patches) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = tid + i * k_img_block;
      const float* wrow = x_emb_w + std::size_t(c) * k_latent_channels;
      float acc = x_emb_b[c];
      for (int k = 0; k < k_latent_channels; ++k) acc = fmaf(tok24[k], wrow[k], acc);
      dst[c] = __float2half_rn(acc);
    }
  } else if (local_r < num_patches + k_img_reg_tokens) {
    const float* reg = reg_tokens + std::size_t(local_r - num_patches) * k_img_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[tid + i * k_img_block] = __float2half_rn(reg[tid + i * k_img_block]);
  } else {
    const __half zero = __float2half_rn(0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[tid + i * k_img_block] = zero;
  }
}

template <bool F16ToBf16>
__global__ void __launch_bounds__(k_img_block) cast_fp16_bf16_inplace_kernel(void* buf, std::size_t pairs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  if constexpr (F16ToBf16) {
    reinterpret_cast<__nv_bfloat162*>(buf)[idx] =
        __float22bfloat162_rn(__half22float2(reinterpret_cast<const __half2*>(buf)[idx]));
  } else {
    reinterpret_cast<__half2*>(buf)[idx] =
        __float22half2_rn(__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(buf)[idx]));
  }
}

__global__ void __launch_bounds__(k_img_block)
add_scaled_f16_vec8_kernel(uint4* __restrict__ x, const uint4* __restrict__ y, const float4* __restrict__ scale,
                           std::size_t n_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vecs) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const int vc = int(idx & 127u);
  const uint4 x_raw = l2::ld_rw<l2::Evict::first>(x + idx, pol);
  const uint4 y_raw = l2::ld_stream<l2::Evict::first>(y + idx, pol);
  const float4 s0 = scale[vc * 2];
  const float4 s1 = scale[vc * 2 + 1];
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  const auto* xp = reinterpret_cast<const __half2*>(&x_raw);
  const auto* yp = reinterpret_cast<const __half2*>(&y_raw);
  uint4 dst;
  auto* op = reinterpret_cast<__half2*>(&dst);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 xv = __half22float2(xp[k]);
    const float2 yv = __half22float2(yp[k]);
    op[k] = __float22half2_rn(make_float2(fmaf(yv.x, sv[2 * k], xv.x), fmaf(yv.y, sv[2 * k + 1], xv.y)));
  }
  l2::st16<l2::Evict::first>(x + idx, dst, pol);
}

__global__ void __launch_bounds__(k_img_block)
add_scaled_f16_kernel(__half* __restrict__ x, const __half* __restrict__ y, const float* __restrict__ scale,
                      int rows) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * k_img_dim) return;
  x[idx] = __float2half_rn(fmaf(__half2float(y[idx]), scale[idx & (k_img_dim - 1)], __half2float(x[idx])));
}

__global__ void __launch_bounds__(k_img_block)
swiglu_f16_vec8_kernel(const uint4* __restrict__ in, std::size_t n_vecs, uint4* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vecs) return;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t row = idx >> 9;
  const std::size_t vc = idx & 511u;
  const uint4* r = in + (row << 10);
  const uint4 g_raw = l2::ld_stream<l2::Evict::first>(r + vc, pol);
  const uint4 u_raw = l2::ld_stream<l2::Evict::first>(r + 512u + vc, pol);
  const auto* gp = reinterpret_cast<const __half2*>(&g_raw);
  const auto* up = reinterpret_cast<const __half2*>(&u_raw);
  uint4 dst;
  auto* op = reinterpret_cast<__half2*>(&dst);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 g = __half22float2(gp[k]);
    const float2 u = __half22float2(up[k]);
    const float r0 = (g.x / (1.f + __expf(-g.x))) * u.x;
    const float r1 = (g.y / (1.f + __expf(-g.y))) * u.y;
    op[k] = __float22half2_rn(make_float2(r0, r1));
  }
  l2::st16<l2::Evict::first>(out + idx, dst, pol);
}

__global__ void __launch_bounds__(k_img_block)
swiglu_f16_kernel(const __half* __restrict__ in, int rows, __half* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * k_img_ff_dim) return;
  const __half* r = in + (idx >> 12) * k_img_ff_w1_dim;
  const int c = int(idx & (k_img_ff_dim - 1));
  const float gate = __half2float(r[c]);
  out[idx] = __float2half_rn((gate / (1.f + __expf(-gate))) * __half2float(r[k_img_ff_dim + c]));
}

__global__ void __launch_bounds__(k_img_block)
unpatchify_image_tiles_vec8_kernel(const uint4* __restrict__ proj, int batch_tiles, int th_lat, int tw_lat,
                                   uint4* __restrict__ tiles_px) {
  constexpr int k_proj_vecs = k_img_proj_dim / k_f16_vec;
  const int th = th_lat * k_vae_ratio, tw_vecs = tw_lat * 2;
  const std::size_t hw_vecs = std::size_t(th) * tw_vecs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(batch_tiles) * k_rgb_channels * hw_vecs) return;

  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const int b = int(idx / (k_rgb_channels * hw_vecs));
  const std::size_t rem = idx % (k_rgb_channels * hw_vecs);
  const int c = int(rem / hw_vecs);
  const std::size_t px_idx = rem % hw_vecs;
  const int px_h = int(px_idx / tw_vecs), px_wv = int(px_idx % tw_vecs);
  const std::size_t patch_row = (std::size_t(b) * th_lat + (px_h >> 4)) * tw_lat + (px_wv >> 1);
  const int src_vec = (c * k_vae_ratio + (px_h & 15)) * 2 + (px_wv & 1);
  l2::st16<l2::Evict::first>(tiles_px + idx,
                             l2::ld_stream<l2::Evict::first>(proj + patch_row * k_proj_vecs + src_vec, pol), pol);
}

__global__ void __launch_bounds__(k_img_block)
unpatchify_image_tiles_kernel(const __half* __restrict__ proj, int batch_tiles, int th_lat, int tw_lat,
                              __half* __restrict__ tiles_px) {
  const int th = th_lat * k_vae_ratio, tw = tw_lat * k_vae_ratio;
  const std::size_t hw = std::size_t(th) * tw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(batch_tiles) * k_rgb_channels * hw) return;

  const int b = int(idx / (k_rgb_channels * hw));
  const std::size_t rem = idx % (k_rgb_channels * hw);
  const int c = int(rem / hw);
  const std::size_t px_idx = rem % hw;
  const int px_h = int(px_idx / tw), px_w = int(px_idx % tw);
  const std::size_t patch_row = (std::size_t(b) * th_lat + (px_h >> 4)) * tw_lat + (px_w >> 4);
  tiles_px[idx] = proj[patch_row * k_img_proj_dim + (c * k_vae_ratio + (px_h & 15)) * k_vae_ratio + (px_w & 15)];
}

}

void launch_build_rope_2d(int batch_tiles, int h_lat, int w_lat, float2* rope, std::int32_t* segs,
                          cudaStream_t stream) {
  const std::size_t rows = std::size_t(batch_tiles) * (h_lat * w_lat + k_img_suffix_tokens);
  build_rope_2d_kernel<<<blocks_for(rows + 1, k_img_block), k_img_block, 0, stream>>>(batch_tiles, h_lat, w_lat,
                                                                                       rope, segs);
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_image_tiles(const float* z, int batch_tiles, int h_lat, int w_lat, const float* post_q_w,
                              const float* post_q_b, const float* x_emb_w, const float* x_emb_b,
                              const float* reg_tokens, __half* x_out, cudaStream_t stream) {
  const int rows = batch_tiles * (h_lat * w_lat + k_img_suffix_tokens);
  embed_image_tiles_kernel<<<rows, k_img_block, 0, stream>>>(z, batch_tiles, h_lat, w_lat, post_q_w, post_q_b,
                                                             x_emb_w, x_emb_b, reg_tokens, x_out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_cast_fp16_bf16_inplace(void* buf, std::size_t pairs, bool f16_to_bf16, cudaStream_t stream) {
  const std::size_t grid = blocks_for(pairs, k_img_block);
  if (f16_to_bf16) cast_fp16_bf16_inplace_kernel<true><<<grid, k_img_block, 0, stream>>>(buf, pairs);
  else cast_fp16_bf16_inplace_kernel<false><<<grid, k_img_block, 0, stream>>>(buf, pairs);
  CUDA_CHECK(cudaGetLastError());
}

void launch_add_scaled_f16(__half* x, const __half* y, const float* scale, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  const bool aligned16 = (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(y) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(scale) % 16 == 0);
  if (aligned16) {
    const std::size_t n_vecs = std::size_t(rows) * (k_img_dim / k_f16_vec);
    add_scaled_f16_vec8_kernel<<<blocks_for(n_vecs, k_img_block), k_img_block, 0, stream>>>(
        reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(y), reinterpret_cast<const float4*>(scale), n_vecs);
  } else {
    add_scaled_f16_kernel<<<blocks_for(std::size_t(rows) * k_img_dim, k_img_block), k_img_block, 0, stream>>>(
        x, y, scale, rows);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_swiglu_f16(const __half* in, int rows, __half* out, cudaStream_t stream) {
  if (rows <= 0) return;
  const bool aligned16 = (reinterpret_cast<std::uintptr_t>(in) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(out) % 16 == 0);
  if (aligned16) {
    const std::size_t n_vecs = std::size_t(rows) * (k_img_ff_dim / k_f16_vec);
    swiglu_f16_vec8_kernel<<<blocks_for(n_vecs, k_img_block), k_img_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(in), n_vecs, reinterpret_cast<uint4*>(out));
  } else {
    swiglu_f16_kernel<<<blocks_for(std::size_t(rows) * k_img_ff_dim, k_img_block), k_img_block, 0, stream>>>(
        in, rows, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_image_tiles(const __half* proj, int batch_tiles, int th_lat, int tw_lat, __half* tiles_px,
                                   cudaStream_t stream) {
  const bool aligned16 = (reinterpret_cast<std::uintptr_t>(proj) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(tiles_px) % 16 == 0);
  if (aligned16) {
    const std::size_t n_vecs =
        std::size_t(batch_tiles) * k_rgb_channels * (th_lat * k_vae_ratio) * (tw_lat * 2);
    unpatchify_image_tiles_vec8_kernel<<<blocks_for(n_vecs, k_img_block), k_img_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(proj), batch_tiles, th_lat, tw_lat, reinterpret_cast<uint4*>(tiles_px));
  } else {
    const std::size_t elems =
        std::size_t(batch_tiles) * k_rgb_channels * (th_lat * k_vae_ratio) * (tw_lat * k_vae_ratio);
    unpatchify_image_tiles_kernel<<<blocks_for(elems, k_img_block), k_img_block, 0, stream>>>(
        proj, batch_tiles, th_lat, tw_lat, tiles_px);
  }
  CUDA_CHECK(cudaGetLastError());
}

}

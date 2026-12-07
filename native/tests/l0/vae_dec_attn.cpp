#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/flash/flash.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace h3;
using namespace h3::vae;

void verify_dec_attn(cudaStream_t stream) {
  constexpr int B = 4, T = 2, th = 4, tw = 4, S = T * th * tw + k_dec_suffix_tokens;
  oracle::Random rng(20261203ULL);
  std::vector<__nv_bfloat16> qkv(std::size_t(B) * S * k_dec_qkv_dim);
  for (auto& v : qkv) v = __float2bfloat16(float(rng.gaussian() * 0.5));

  oracle::Buffer<__nv_bfloat16> d_qkv(qkv), d_qkv_ref(qkv), d_ref(std::size_t(B) * S * k_dec_dim),
      d_i8(std::size_t(B) * S * k_dec_dim);
  oracle::Buffer<float2> d_rope_one(std::size_t(S) * k_dec_rope_pairs),
      d_rope_all(std::size_t(B) * S * k_dec_rope_pairs);
  oracle::Buffer<std::int32_t> d_segs(B + 1);
  oracle::Buffer<std::byte> d_ws(dec_attn_workspace_bytes(B, S));

  launch_build_rope(1, T, th, tw, d_rope_one.pointer, nullptr, stream);
  launch_build_rope(B, T, th, tw, d_rope_all.pointer, d_segs.pointer, stream);
  flash::attend({.q = d_qkv_ref.pointer, .k = d_qkv_ref.pointer + k_dec_head_dim,
                 .v = d_qkv_ref.pointer + 2 * k_dec_head_dim, .row_stride = k_dec_qkv_dim,
                 .head_stride = 3 * k_dec_head_dim, .rows = B * S, .q_heads = k_dec_heads, .kv_heads = k_dec_heads,
                 .head_dim = k_dec_head_dim, .norm = flash::Norm::rms, .eps = k_dec_eps, .rope = d_rope_all.pointer,
                 .rope_pairs = k_dec_rope_pairs, .mask = flash::Mask::full, .segments = d_segs.pointer,
                 .segment_count = B, .out = d_ref.pointer},
                stream);
  launch_dec_attend_bf16(d_qkv.pointer, d_rope_one.pointer, B, S, d_ws.pointer, d_i8.pointer, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto ref = d_ref.download(), i8 = d_i8.download();
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = double(__bfloat162float(i8[i])), b = double(__bfloat162float(ref[i]));
    dot += a * b; na += a * a; nb += b * b;
  }
  check::require(dot / std::sqrt(na * nb) >= 0.999, "INT8 decoder attention cosine below 0.999");
}

void verify_dec_attn_quad_overflow(cudaStream_t stream) {
  constexpr int B = 1, S = 1024;
  oracle::Random rng(20261207ULL);
  std::vector<__nv_bfloat16> qkv(std::size_t(B) * S * k_dec_qkv_dim);
  for (int s = 0; s < S; ++s) {
    const bool lane0_key = (s & 7) < 2;
    const float tile_phase = (s < S / 2) ? 1.0f : -0.75f;
    const float lane_sign = lane0_key ? 1.0f : -0.6f;
    for (int h = 0; h < k_dec_heads; ++h) {
      __nv_bfloat16* base = qkv.data() + std::size_t(s) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
      for (int d = 0; d < k_dec_head_dim; ++d) {
        const float qv = (d < 32 ? 1.0f : 0.0f) + 0.05f * float(rng.gaussian());
        const float kv = (d < 32 ? (lane0_key ? 1.0f : 0.2f) : (lane0_key ? 0.0f : 1.0f)) + 0.05f * float(rng.gaussian());
        const float vv = (0.7f * tile_phase + 0.4f * lane_sign) * std::cos(0.19f * float(d) + 0.5f * float(h)) +
                         0.1f * float(rng.gaussian());
        base[d] = __float2bfloat16(qv);
        base[k_dec_head_dim + d] = __float2bfloat16(kv);
        base[2 * k_dec_head_dim + d] = __float2bfloat16(vv);
      }
    }
  }

  std::vector<float2> id_rope(std::size_t(S) * k_dec_rope_pairs, make_float2(1.0f, 0.0f));
  std::vector<std::int32_t> segs = {0, S};
  oracle::Buffer<__nv_bfloat16> d_qkv(qkv), d_qkv_ref(qkv), d_ref(std::size_t(B) * S * k_dec_dim),
      d_out(std::size_t(B) * S * k_dec_dim);
  oracle::Buffer<float2> d_rope(id_rope);
  oracle::Buffer<std::int32_t> d_segs(segs);
  oracle::Buffer<std::byte> d_ws(dec_attn_workspace_bytes(B, S));

  flash::attend({.q = d_qkv_ref.pointer,
                 .k = d_qkv_ref.pointer + k_dec_head_dim,
                 .v = d_qkv_ref.pointer + 2 * k_dec_head_dim,
                 .row_stride = k_dec_qkv_dim,
                 .head_stride = 3 * k_dec_head_dim,
                 .rows = S,
                 .q_heads = k_dec_heads,
                 .kv_heads = k_dec_heads,
                 .head_dim = k_dec_head_dim,
                 .norm = flash::Norm::rms,
                 .eps = k_dec_eps,
                 .rope = d_rope.pointer,
                 .rope_pairs = k_dec_rope_pairs,
                 .mask = flash::Mask::full,
                 .segments = d_segs.pointer,
                 .segment_count = B,
                 .out = d_ref.pointer},
                stream);
  launch_dec_attend_bf16(d_qkv.pointer, d_rope.pointer, B, S, d_ws.pointer, d_out.pointer, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto ref = d_ref.download(), got = d_out.download();
  double diff = 0.0, norm = 0.0, max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = double(__bfloat162float(got[i])), b = double(__bfloat162float(ref[i]));
    const double e = a - b;
    diff += e * e;
    norm += b * b;
    max_abs = std::max(max_abs, std::fabs(e));
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const double rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : 0.0;
  const double cos_sim = dot / std::sqrt(na * nb);
  std::printf("vae_dec_attn_quad_asym (S=%d): rel L2 %.4e (bar 2.5e-2), max abs %.4e (bar 6.0e-2), cos %.6f\n", S,
              rel_l2, max_abs, cos_sim);
  check::require(rel_l2 <= 2.5e-2 && max_abs <= 6.0e-2 && cos_sim >= 0.999,
                 "VAE decoder attention quad-overflow drift exceeded tolerance");
}

}

int main() {
  return test_gpu::run("vae_dec_attn", [] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    verify_dec_attn(stream);
    verify_dec_attn_quad_overflow(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}

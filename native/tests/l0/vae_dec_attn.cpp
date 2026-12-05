#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/flash/flash.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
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
  oracle::Buffer<float2> d_rope_one(std::size_t(S) * k_dec_rope_pairs);
  oracle::Buffer<std::byte> d_ws(dec_attn_workspace_bytes(B, S));

  launch_build_rope(T, th, tw, d_rope_one.pointer, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto rope_one = d_rope_one.download();
  std::vector<float2> rope_all(std::size_t(B) * rope_one.size());
  for (int b = 0; b < B; ++b)
    std::copy(rope_one.begin(), rope_one.end(), rope_all.begin() + std::ptrdiff_t(b * rope_one.size()));
  std::vector<std::int32_t> segs(B + 1);
  for (int b = 0; b <= B; ++b) segs[b] = b * S;

  oracle::Buffer<float2> d_rope_all(rope_all);
  oracle::Buffer<std::int32_t> d_segs(segs);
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

}

int main() {
  return test_gpu::run("vae_dec_attn", [] {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    verify_dec_attn(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}

#pragma once

#include "kernels/attn/chunked.h"
#include "models/h3/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::model::tst {

inline constexpr int k_max_frames = 64;

struct VideoSpan {
  int begin = 0;
  int frames = 0;
  int rows_per_frame = 0;
  int end() const noexcept { return begin + frames * rows_per_frame; }
  bool active() const noexcept { return frames >= 2 && frames <= k_max_frames && rows_per_frame > 0; }
};

inline VideoSpan find_video_span(const layout::Layout& layout) noexcept {
  for (const layout::Segment& s : layout.segments) {
    if (s.kind != layout::Kind::video) continue;
    const int n = s.end - s.begin;
    if (s.t >= 2 && s.h > 0 && s.w > 0 && n == s.t * s.h * s.w && s.begin < int(layout.engine_row.size())) {
      return {.begin = layout.engine_row[s.begin], .frames = s.t, .rows_per_frame = s.h * s.w};
    }
  }
  return {};
}

inline float layer_weight(int block, int blocks) noexcept {
  if (blocks <= 1) return 1.f;
  constexpr double k_pi = 3.14159265358979323846;
  return static_cast<float>(0.5 - 0.5 * std::cos(k_pi * double(block) / double(blocks - 1)));
}

inline float step_weight(int step, int steps) noexcept {
  if (steps <= 1 || step < 0) return 1.f;
  constexpr double k_pi = 3.14159265358979323846;
  return static_cast<float>(0.5 + 0.5 * std::cos(k_pi * double(step) / double(steps - 1)));
}

inline float effective_tau(float tau, int block, int blocks, int step, int steps) noexcept {
  return tau * layer_weight(block, blocks) * step_weight(step, steps);
}

inline std::size_t workspace_bytes(int heads, int max_frames) noexcept {
  if (heads <= 0 || max_frames < 2) return 0;
  const int f = max_frames > k_max_frames ? k_max_frames : max_frames;
  const std::size_t sum_bytes = std::size_t(heads) * std::size_t(f) * 128u * sizeof(float);
  const std::size_t gamma_bytes = std::size_t(heads) * sizeof(float);
  return ((2u * sum_bytes + 255u) & ~std::size_t(255)) + ((gamma_bytes + 255u) & ~std::size_t(255));
}

struct Workspace {
  float* q_sum = nullptr;
  float* k_sum = nullptr;
  float* gamma = nullptr;
  int max_frames = 0;

  static Workspace bind(void* ptr, int heads, int max_frames) noexcept {
    if (!ptr || heads <= 0 || max_frames < 2) return {};
    const int f = max_frames > k_max_frames ? k_max_frames : max_frames;
    const std::size_t sum_floats = std::size_t(heads) * std::size_t(f) * 128u;
    const std::size_t both_bytes = (2u * sum_floats * sizeof(float) + 255u) & ~std::size_t(255);
    auto* base = static_cast<char*>(ptr);
    return {
        .q_sum = reinterpret_cast<float*>(base),
        .k_sum = reinterpret_cast<float*>(base) + sum_floats,
        .gamma = reinterpret_cast<float*>(base + both_bytes),
        .max_frames = f,
    };
  }
};

void reset_accumulators(const Workspace& ws, int heads, int frames, cudaStream_t stream);

void accumulate_chunk(const attn::chunked::QkvChunkView& qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                      const __nv_bfloat16* rope, float eps, int chunk_r0, int chunk_len, const VideoSpan& video,
                      int heads, const Workspace& ws, cudaStream_t stream);

void compute_gamma(const Workspace& ws, int heads, int frames, int rows_per_frame, float tau_eff, cudaStream_t stream);

void scale_dense_q_scale(float* q_scale, const std::int32_t* dense_inv, int rows, int heads, int video_begin,
                         int video_end, const float* gamma, cudaStream_t stream);

void scale_spark_eng_q_scale(float* q_scale_eng, int heads, int video_begin, int video_end, const float* gamma,
                             cudaStream_t stream);

void scale_spark_ordered_q_scale(float* q_scale, const std::int32_t* inv_q, int rows, int heads, int video_begin,
                                 int video_end, const float* gamma, cudaStream_t stream);

void norm_rope_scale_qkv_inplace(__nv_bfloat16* qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                 const __nv_bfloat16* rope, float eps, int active_rows, int heads, int video_begin,
                                 int video_end, const float* gamma, cudaStream_t stream);

}  // namespace tela::model::tst

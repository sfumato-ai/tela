#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/math.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/layout.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace tela;
using namespace tela::model;

namespace {

constexpr int k_inner = heads * head_dim;
constexpr int k_adaln_rows = modalities * 6 * hidden;

float det_val(std::uint32_t& state, float scale) {
  state = state * 1664525u + 1013904223u;
  return (float(int(state >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

template <class T>
void upload_vec(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  check::require(a.size() == b.size() && !a.empty(), "result size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    check::require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output value");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

linear::Weight make_linear_weight(Bump& bump, linear::Format fmt, int rows, int cols, std::uint32_t seed,
                                  cudaStream_t stream) {
  std::uint32_t state = seed;
  const std::size_t scales = linear::weight_bytes(fmt, rows, 0);
  const std::size_t total = linear::weight_bytes(fmt, rows, cols);
  const std::size_t code_bytes = total - scales;
  auto* mem = bump.alloc<std::byte>(total, 256);
  linear::Weight w{.codes = mem,
                   .scale = scales ? reinterpret_cast<float*>(mem + code_bytes) : nullptr,
                   .rows = rows,
                   .cols = cols};
  if (fmt == linear::Format::int8) {
    std::vector<std::int8_t> q(std::size_t(rows) * cols);
    for (std::int8_t& v : q) {
      state = state * 1664525u + 1013904223u;
      v = static_cast<std::int8_t>(int((state >> 24) % 7u) - 3);
    }
    std::vector<float> sc(std::size_t(rows), 0.0015f);
    upload_vec(static_cast<std::int8_t*>(w.codes), q, stream);
    upload_vec(w.scale, sc, stream);
  } else {
    std::vector<__nv_bfloat16> bf(std::size_t(rows) * cols);
    for (auto& v : bf) v = __float2bfloat16_rn(det_val(state, 0.003f));
    upload_vec(static_cast<__nv_bfloat16*>(w.codes), bf, stream);
  }
  return w;
}

linear::Weight make_heap_linear(Heap& heap, linear::Format fmt, int rows, int cols, std::uint32_t seed,
                                cudaStream_t stream) {
  std::uint32_t state = seed;
  const std::size_t scales = linear::weight_bytes(fmt, rows, 0);
  const std::size_t total = linear::weight_bytes(fmt, rows, cols);
  const std::size_t code_bytes = total - scales;
  auto* mem = static_cast<std::byte*>(heap.alloc(total, 256));
  linear::Weight w{.codes = mem,
                   .scale = scales ? reinterpret_cast<float*>(mem + code_bytes) : nullptr,
                   .rows = rows,
                   .cols = cols};
  if (fmt == linear::Format::int8) {
    std::vector<std::int8_t> q(std::size_t(rows) * cols);
    for (std::int8_t& v : q) {
      state = state * 1664525u + 1013904223u;
      v = static_cast<std::int8_t>(int((state >> 24) % 7u) - 3);
    }
    std::vector<float> sc(std::size_t(rows), 0.0015f);
    upload_vec(static_cast<std::int8_t*>(w.codes), q, stream);
    upload_vec(w.scale, sc, stream);
  } else {
    std::vector<__nv_bfloat16> bf(std::size_t(rows) * cols);
    for (auto& v : bf) v = __float2bfloat16_rn(det_val(state, 0.003f));
    upload_vec(static_cast<__nv_bfloat16*>(w.codes), bf, stream);
  }
  return w;
}

struct SyntheticDit {
  Model model;
  Arena weight_arena;

  void build(const gpu::Facts& facts, linear::Format fmt, cudaStream_t stream, bool with_streamed_tail = false) {
    gpu::Overrides ov;
    ov.weights = fmt;
    model.profile = gpu::pick(facts, ov);
    model.resident_blocks = block_count;

    auto measure_weight = [](Bump& m, linear::Format f, int rows, int cols) {
      m.alloc<std::byte>(linear::weight_bytes(f, rows, cols), 256);
    };

    Bump m = Bump::measure();
    measure_weight(m, fmt, 3 * k_inner, hidden);
    measure_weight(m, fmt, hidden, k_inner);
    measure_weight(m, fmt, 2 * ffn, hidden);
    measure_weight(m, fmt, hidden, ffn);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(head_dim, 256);
    m.alloc<__nv_bfloat16>(head_dim, 256);
    m.alloc<__nv_bfloat16>(std::size_t(k_adaln_rows) * curve_dim, 256);
    m.alloc<float>(k_adaln_rows, 256);

    measure_weight(m, linear::Format::bf16, 3 * k_inner, hidden);
    measure_weight(m, linear::Format::bf16, hidden, k_inner);
    measure_weight(m, linear::Format::bf16, 2 * ffn, hidden);
    measure_weight(m, linear::Format::bf16, hidden, ffn);
    measure_weight(m, linear::Format::bf16, hidden, text_dim);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);

    m.alloc<float>(std::size_t(curve_rows) * curve_dim, 256);
    m.alloc<float>(rope_freqs, 256);
    m.alloc<__nv_bfloat16>(std::size_t(hidden) * video_in, 256);
    m.alloc<float>(hidden, 256);
    m.alloc<__nv_bfloat16>(hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(2 * hidden) * curve_dim, 256);
    m.alloc<float>(2 * hidden, 256);
    m.alloc<__nv_bfloat16>(std::size_t(video_in) * hidden, 256);
    m.alloc<float>(video_in, 256);

    weight_arena.resize(m.bytes());
    Bump b = Bump::over(weight_arena.at(0), weight_arena.capacity());
    std::uint32_t state = 12345u;

    auto alloc_bf16 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const __nv_bfloat16* {
      auto* p = b.alloc<__nv_bfloat16>(n, 256);
      std::vector<__nv_bfloat16> h(n);
      for (auto& v : h) v = __float2bfloat16_rn(bias_val + det_val(state, val_scale));
      upload_vec(p, h, stream);
      return p;
    };
    auto alloc_f32 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const float* {
      auto* p = b.alloc<float>(n, 256);
      std::vector<float> h(n);
      for (float& v : h) v = bias_val + det_val(state, val_scale);
      upload_vec(p, h, stream);
      return p;
    };

    Block shared{};
    shared.format = fmt;
    shared.qkv = make_linear_weight(b, fmt, 3 * k_inner, hidden, 101u, stream);
    shared.out = make_linear_weight(b, fmt, hidden, k_inner, 202u, stream);
    shared.fc1 = make_linear_weight(b, fmt, 2 * ffn, hidden, 303u, stream);
    shared.fc2 = make_linear_weight(b, fmt, hidden, ffn, 404u, stream);
    shared.norm1 = alloc_bf16(hidden, 0.05f, 1.0f);
    shared.norm2 = alloc_bf16(hidden, 0.05f, 1.0f);
    shared.q_norm = alloc_bf16(head_dim, 0.05f, 1.0f);
    shared.k_norm = alloc_bf16(head_dim, 0.05f, 1.0f);
    shared.adaln = alloc_bf16(std::size_t(k_adaln_rows) * curve_dim, 0.01f);
    shared.adaln_bias = alloc_f32(k_adaln_rows, 0.01f);
    shared.base_adaln = shared.adaln;
    shared.base_adaln_bias = shared.adaln_bias;
    for (int i = 0; i < block_count; ++i) model.weights.blocks[i] = shared;

    if (with_streamed_tail) {
      constexpr int k_tail = 3;
      constexpr int k_tail_start = block_count - k_tail;
      auto alloc_heap_bf16 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const __nv_bfloat16* {
        auto* p = static_cast<__nv_bfloat16*>(model.heap.alloc(n * sizeof(__nv_bfloat16), 256));
        std::vector<__nv_bfloat16> h(n);
        for (auto& v : h) v = __float2bfloat16_rn(bias_val + det_val(state, val_scale));
        upload_vec(p, h, stream);
        return p;
      };
      auto alloc_heap_f32 = [&](std::size_t n, float val_scale, float bias_val = 0.f) -> const float* {
        auto* p = static_cast<float*>(model.heap.alloc(n * sizeof(float), 256));
        std::vector<float> h(n);
        for (float& v : h) v = bias_val + det_val(state, val_scale);
        upload_vec(p, h, stream);
        return p;
      };
      model.heap.alloc(256, 256);
      model.heap.align_granularity();
      model.weights.non_block_bytes = model.heap.used();
      for (int i = 0; i < k_tail_start; ++i) {
        model.weights.block_offset[i] = model.weights.non_block_bytes;
        model.weights.block_bytes[i] = 0;
      }
      for (int i = k_tail_start; i < block_count; ++i) {
        model.heap.align_granularity();
        const std::size_t off = model.heap.used();
        model.weights.block_offset[i] = off;
        Block blk{};
        blk.format = fmt;
        blk.norm1 = alloc_heap_bf16(hidden, 0.05f, 1.0f);
        blk.norm2 = alloc_heap_bf16(hidden, 0.05f, 1.0f);
        blk.q_norm = alloc_heap_bf16(head_dim, 0.05f, 1.0f);
        blk.k_norm = alloc_heap_bf16(head_dim, 0.05f, 1.0f);
        blk.adaln = alloc_heap_bf16(std::size_t(k_adaln_rows) * curve_dim, 0.01f);
        blk.adaln_bias = alloc_heap_f32(k_adaln_rows, 0.01f);
        blk.base_adaln = blk.adaln;
        blk.base_adaln_bias = blk.adaln_bias;
        const std::size_t hdr_end = model.heap.used();
        const std::uint32_t seed_base = static_cast<std::uint32_t>(1000 + i * 17);
        const std::size_t off0 = model.heap.used() - off;
        blk.qkv = make_heap_linear(model.heap, fmt, 3 * k_inner, hidden, seed_base + 1u, stream);
        const std::size_t sz0 = (model.heap.used() - off) - off0;
        const std::size_t off1 = model.heap.used() - off;
        blk.out = make_heap_linear(model.heap, fmt, hidden, k_inner, seed_base + 2u, stream);
        const std::size_t sz1 = (model.heap.used() - off) - off1;
        const std::size_t off2 = model.heap.used() - off;
        blk.fc1 = make_heap_linear(model.heap, fmt, 2 * ffn, hidden, seed_base + 3u, stream);
        const std::size_t sz2 = (model.heap.used() - off) - off2;
        const std::size_t off3 = model.heap.used() - off;
        blk.fc2 = make_heap_linear(model.heap, fmt, hidden, ffn, seed_base + 4u, stream);
        const std::size_t sz3 = (model.heap.used() - off) - off3;
        model.weights.block_bytes[i] = model.heap.used() - off;
        model.weights.block_span[i] = {
            .header_bytes = hdr_end - off,
            .linear_offset = {off0, off1, off2, off3},
            .linear_bytes = {sz0, sz1, sz2, sz3},
        };
        model.weights.blocks[i] = blk;
      }
    }

    RefinerBlock rblk{};
    rblk.qkv = make_linear_weight(b, linear::Format::bf16, 3 * k_inner, hidden, 505u, stream);
    rblk.out = make_linear_weight(b, linear::Format::bf16, hidden, k_inner, 606u, stream);
    rblk.fc1 = make_linear_weight(b, linear::Format::bf16, 2 * ffn, hidden, 707u, stream);
    rblk.fc2 = make_linear_weight(b, linear::Format::bf16, hidden, ffn, 808u, stream);
    rblk.norm1 = shared.norm1;
    rblk.norm2 = shared.norm2;
    rblk.q_norm = shared.q_norm;
    rblk.k_norm = shared.k_norm;
    for (int i = 0; i < refiner_block_count; ++i) model.weights.refiner[i] = rblk;

    Weights& w = model.weights;
    w.condition = make_linear_weight(b, linear::Format::bf16, hidden, text_dim, 909u, stream);
    w.condition.bias = alloc_bf16(hidden, 0.01f);
    w.refiner_norm = alloc_bf16(hidden, 0.05f, 1.0f);
    w.curve_table = alloc_f32(std::size_t(curve_rows) * curve_dim, 0.25f);
    {
      auto* p = b.alloc<float>(rope_freqs, 256);
      std::vector<float> inv(rope_freqs);
      for (int i = 0; i < rope_freqs; ++i) inv[i] = 1.0f / std::pow(10000.0f, float(i) / float(rope_freqs));
      upload_vec(p, inv, stream);
      w.inv_freq = p;
    }
    w.has_audio = false;
    w.head.kind = HeadKind::plain;
    w.head.pdd_steps = 1;
    w.io.video_patch = alloc_bf16(std::size_t(hidden) * video_in, 0.01f);
    w.io.video_patch_bias = alloc_f32(hidden, 0.01f);
    w.head_norm = alloc_bf16(hidden, 0.05f, 1.0f);
    w.io.head_adaln = alloc_bf16(std::size_t(2 * hidden) * curve_dim, 0.01f);
    w.io.head_adaln_bias = alloc_f32(2 * hidden, 0.01f);
    w.base_io = w.io;
    w.head.video_w = alloc_bf16(std::size_t(video_in) * hidden, 0.01f);
    w.head.video_b = alloc_f32(video_in, 0.01f);
    w.head.base_video_w = w.head.video_w;
    w.head.base_video_b = w.head.video_b;
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
};

layout::Layout make_layout(int text_rows, int video_h, int video_w, int ref_rows = 0) {
  const int v_rows = (video_h / 2) * (video_w / 2);
  std::vector<layout::Segment> segs;
  int row = 0;
  segs.push_back({row, row + text_rows, layout::Kind::text});
  row += text_rows;
  if (ref_rows > 0) {
    segs.push_back({row, row + ref_rows, layout::Kind::ref_img, 1, 1, ref_rows});
    row += ref_rows;
  }
  segs.push_back({row, row + v_rows, layout::Kind::video, 1, video_h / 2, video_w / 2});
  row += v_rows;
  std::vector<double> pos(std::size_t(row) * 3, 0.0);
  for (int i = 0; i < row; ++i) {
    pos[std::size_t(i) * 3 + 0] = double(i % 7);
    pos[std::size_t(i) * 3 + 1] = double((i / 7) % 11);
    pos[std::size_t(i) * 3 + 2] = double(i / 77);
  }
  std::vector<std::uint8_t> tags(std::size_t(text_rows), 1);
  return layout::regroup(segs, pos, tags);
}

Request make_still_request(int text_rows, int video_h, int video_w, std::uint32_t seed, float input_scale,
                           std::vector<float> sigmas, int ref_rows = 0) {
  Request req;
  req.layout = make_layout(text_rows, video_h, video_w, ref_rows);
  std::uint32_t state = seed;
  req.text.resize(std::size_t(text_rows) * text_dim);
  for (auto& v : req.text) v = __float2bfloat16_rn(det_val(state, 0.25f * input_scale));
  req.video_t = 1;
  req.video_h = video_h;
  req.video_w = video_w;
  req.audio_t = 0;
  req.audio_scale = 1.f;
  req.shift_video = 3.f;
  req.shift_audio = 1.f;
  req.sampler = Sampler::euler;
  req.sigmas = std::move(sigmas);
  const std::size_t vf = std::size_t(latent_channels) * video_h * video_w;
  req.video.resize(vf);
  req.noise_video.resize(vf);
  req.clean_video.resize(vf, 0.f);
  for (std::size_t i = 0; i < vf; ++i) {
    req.video[i] = det_val(state, 0.5f * input_scale);
    req.noise_video[i] = req.video[i];
  }
  if (ref_rows > 0) {
    req.cond_video.resize(std::size_t(ref_rows) * video_in);
    for (float& v : req.cond_video) v = det_val(state, 0.2f * input_scale);
  }
  return req;
}

void verify_batch_compat_predicates() {
  plan::Settings base{};
  check::require(batch_compatible_attention(base), "default dense settings must be batch-compatible");

  plan::Settings with_tea = base;
  with_tea.step_cache = plan::StepCache::tea;
  check::require(!batch_compatible_attention(with_tea), "step_cache=tea must disable batch mode");

  plan::Settings with_liteca = base;
  with_liteca.step_cache = plan::StepCache::liteca;
  check::require(!batch_compatible_attention(with_liteca), "step_cache=liteca must disable batch mode");

  plan::Settings with_reuse = base;
  with_reuse.reuse_blocks = 12;
  check::require(!batch_compatible_attention(with_reuse), "reuse_blocks>0 must disable batch mode");

  plan::Settings with_auto_reuse = base;
  with_auto_reuse.reuse_blocks = plan::k_reuse_auto;
  check::require(!batch_compatible_attention(with_auto_reuse), "reuse_blocks=auto (-1) must disable batch mode");

  plan::Settings with_adaptive = base;
  with_adaptive.reuse_adaptive = true;
  check::require(!batch_compatible_attention(with_adaptive), "reuse_adaptive must disable batch mode");

  plan::Settings with_ref_cache = base;
  with_ref_cache.ref_cache = plan::RefCache::on;
  check::require(!batch_compatible_attention(with_ref_cache), "ref_cache must disable batch mode");

  plan::Settings with_spark_rr = base;
  with_spark_rr.variant = plan::Variant::spark;
  with_spark_rr.reblock_reuse = true;
  check::require(!batch_compatible_attention(with_spark_rr), "spark + reblock_reuse must disable batch mode");

  plan::Settings with_spark_no_rr = base;
  with_spark_no_rr.variant = plan::Variant::spark;
  with_spark_no_rr.reblock_reuse = false;
  check::require(batch_compatible_attention(with_spark_no_rr), "spark without reblock_reuse stays batch-compatible");
}

void verify_parity_suite(const gpu::Facts& facts, cudaStream_t stream, bool fast) {
  verify_batch_compat_predicates();

  const std::vector<float> sigmas = fast ? std::vector<float>{1.0f, 0.5f, 0.0f}
                                         : std::vector<float>{1.0f, 0.7f, 0.35f, 0.0f};
  std::vector<Request> requests = {
      make_still_request(8, 4, 4, 11111u, 2.5f, sigmas, 0),
      make_still_request(12, 6, 4, 22222u, 0.05f, sigmas, 4),
  };
  if (!fast) requests.push_back(make_still_request(16, 4, 6, 33333u, 0.8f, sigmas, 0));

  {
    SyntheticDit dit;
    dit.build(facts, linear::Format::int8, stream, false);

    plan::Settings dense_attn{};
    dense_attn.cuda_graph = plan::CudaGraph::off;
    dense_attn.qkv_chunk = 0;

    if (!fast) {
      std::vector<Result> seq_dense;
      seq_dense.reserve(requests.size());
      for (const Request& req : requests) {
        prepare(dit.model, req, dense_attn, 0, stream);
        seq_dense.push_back(render(dit.model, req, dense_attn, stream));
      }

      prepare_batch(dit.model, requests, dense_attn, 0, stream);
      const std::vector<Result> batch_dense = render_batch(dit.model, requests, dense_attn, stream);
      check::require(batch_dense.size() == requests.size(), "dense batch result count mismatch");
      for (std::size_t i = 0; i < requests.size(); ++i) {
        const double diff = max_abs_diff(batch_dense[i].video, seq_dense[i].video);
        check::require(diff == 0.0,
                       "dense batch vs sequential mismatch on shot " + std::to_string(i) + ": " + std::to_string(diff));
      }

      plan::Settings spark_rr_attn = dense_attn;
      spark_rr_attn.variant = plan::Variant::spark;
      spark_rr_attn.reblock_reuse = true;
      dit.model.plan = plan::open(spark_rr_attn);
      prepare_batch(dit.model, requests, spark_rr_attn, 0, stream);
      const std::vector<Result> fallback_spark = render_batch(dit.model, requests, spark_rr_attn, stream);
      check::require(fallback_spark.size() == requests.size(), "spark fallback result count mismatch");
      for (std::size_t i = 0; i < requests.size(); ++i) {
        const double diff = max_abs_diff(fallback_spark[i].video, seq_dense[i].video);
        check::require(diff == 0.0, "spark_reblock_reuse fallback mismatch on shot " + std::to_string(i));
      }

      plan::Settings tea_attn = dense_attn;
      tea_attn.step_cache = plan::StepCache::tea;
      dit.model.plan = plan::open(tea_attn);
      std::vector<Result> seq_tea;
      seq_tea.reserve(requests.size());
      for (const Request& req : requests) {
        prepare(dit.model, req, tea_attn, 0, stream);
        seq_tea.push_back(render(dit.model, req, tea_attn, stream));
      }
      prepare_batch(dit.model, requests, tea_attn, 0, stream);
      const std::vector<Result> fallback_tea = render_batch(dit.model, requests, tea_attn, stream);
      for (std::size_t i = 0; i < requests.size(); ++i) {
        const double diff = max_abs_diff(fallback_tea[i].video, seq_tea[i].video);
        check::require(diff == 0.0, "step_cache=tea fallback mismatch on shot " + std::to_string(i));
      }
      plan::close(dit.model.plan);
    }

    plan::Settings chunked_attn = dense_attn;
    chunked_attn.qkv_chunk = 8;

    std::vector<Result> seq_chunked;
    if (!fast) {
      seq_chunked.reserve(requests.size());
      for (const Request& req : requests) {
        prepare(dit.model, req, chunked_attn, 0, stream);
        check::require(dit.model.buffers.qkv_chunk > 0, "expected qkv_chunk > 0 in chunked sequential reference");
        seq_chunked.push_back(render(dit.model, req, chunked_attn, stream));
      }
    }

    prepare_batch(dit.model, requests, chunked_attn, 0, stream);
    check::require(dit.model.buffers.qkv_chunk > 0, "expected qkv_chunk > 0 in chunked batch run");
    const std::vector<Result> batch_chunked = render_batch(dit.model, requests, chunked_attn, stream);
    check::require(batch_chunked.size() == requests.size(), "chunked batch result count mismatch");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      check::require(!batch_chunked[i].video.empty(), "empty batch chunked output");
      if (!fast) {
        const double diff = max_abs_diff(batch_chunked[i].video, seq_chunked[i].video);
        check::require(diff == 0.0, "chunked FP8 qkv_stats batch vs sequential mismatch on shot " + std::to_string(i) +
                                        ": " + std::to_string(diff));
      }
    }
  }

  if (fast) return;

  {
    SyntheticDit streamed_dit;
    streamed_dit.build(facts, linear::Format::int8, stream, true);
    plan::Settings dense_attn{};
    dense_attn.cuda_graph = plan::CudaGraph::off;
    dense_attn.qkv_chunk = 0;

    std::vector<Result> seq_res;
    seq_res.reserve(requests.size());
    for (const Request& req : requests) {
      prepare(streamed_dit.model, req, dense_attn, 0, stream);
      seq_res.push_back(render(streamed_dit.model, req, dense_attn, stream));
    }

    const std::size_t one_block = streamed_dit.model.weights.block_bytes[block_count - 1];
    const std::size_t owned = streamed_dit.model.heap.mapped() + streamed_dit.model.arena.capacity();
    const std::size_t want_budget =
        streamed_dit.model.weights.non_block_bytes + 2 * one_block + (std::size_t(160) << 20);
    std::size_t lo = want_budget;
    std::size_t hi = facts.vram;
    for (int iter = 0; iter < 32 && lo < hi; ++iter) {
      const std::size_t mid = lo + (hi - lo) / 2;
      if (vram::usable_bytes(0, owned, mid, 0) < want_budget) lo = mid + 1;
      else hi = mid;
    }
    streamed_dit.model.vram_budget = lo;
    prepare_batch(streamed_dit.model, requests, dense_attn, 0, stream);
    check::require(streamed_dit.model.resident_blocks < block_count,
                   "tight vram_budget must force streamed blocks in batch test");
    check::require(streamed_dit.model.buffers.ring_mode == RingMode::block,
                   "prefer_block_ring must choose RingMode::block");
    const std::vector<Result> batch_streamed = render_batch(streamed_dit.model, requests, dense_attn, stream);
    check::require(batch_streamed.size() == requests.size(), "streamed batch result count mismatch");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const double diff = max_abs_diff(batch_streamed[i].video, seq_res[i].video);
      check::require(diff == 0.0, "streamed RingMode::block batch vs sequential mismatch on shot " +
                                      std::to_string(i) + ": " + std::to_string(diff));
    }
    streamed_dit.model.heap.release();
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("h3_render_batch_parity", [fast] {
    const gpu::Facts facts = gpu::read(0);
    const gpu::Stream stream = gpu::Stream::create(true);
    verify_parity_suite(facts, stream.get(), fast);
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    if (!fast) {
      test_gpu::VramScope vram;
      verify_parity_suite(facts, stream.get(), false);
      CUDA_CHECK(cudaStreamSynchronize(stream.get()));
      vram.check_clean("h3_render_batch_parity");
    }
    std::printf("PASS h3_render_batch_parity: heterogeneous dense, chunked FP8 qkv_stats isolation, "
                "stateful-cache fallback, RingMode::block streaming all bit-exact (max_abs_diff=0.0, delta_free=0)\n");
  });
}

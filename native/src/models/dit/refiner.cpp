// condition_proj and the token refiner: refines text encoder states once per render.
#include "models/dit/model.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/attn.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace h3::model {

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream) {
  using bf16 = __nv_bfloat16;
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const linear::Format format = linear::Format::bf16;
  const linear::Path path = model.profile.precision.linear;
  bf16* x = b.h;
  run_linear(model, format, w.condition, w.condition_branch, states, rows, b.codes_qkv, x, stream);

  const attn::Plan plan{.keys = attn::Keys::all, .order = b.text_order, .inverse = b.text_order,
                        .rows = {rows, attn::Reuse::none}};
  const auto ws_base = reinterpret_cast<std::uintptr_t>(b.attn_workspace);
  const auto qkv_at = reinterpret_cast<std::uintptr_t>(b.qkv);
  const std::size_t prefix_bytes =
      qkv_at > ws_base && qkv_at - ws_base < b.attn_workspace_bytes ? qkv_at - ws_base : b.attn_workspace_bytes;

  const bool offloaded = model.refiner_pinned != nullptr;
  const std::size_t n1_bytes = round_up(std::size_t(hidden) * sizeof(bf16), 256);
  const std::size_t qk_bytes = round_up(std::size_t(head_dim) * sizeof(bf16), 256);
  const std::size_t norm_bytes = 2 * n1_bytes + 2 * qk_bytes;
  bf16 *d_norm1 = nullptr, *d_norm2 = nullptr, *d_q_norm = nullptr, *d_k_norm = nullptr;
  std::byte* d_lin = nullptr;
  std::size_t avail_lin = 0;

  if (offloaded) {
    std::size_t max_lin_bytes = 0;
    for (const RefinerBlock& block : w.refiner)
      for (const linear::Weight* lw : {&block.qkv, &block.out, &block.fc1, &block.fc2})
        max_lin_bytes = std::max(max_lin_bytes, linear::weight_bytes(format, lw->rows, lw->cols));
    const std::size_t ring_bytes = model.stream_pieces.slot_bytes * 2;
    if (b.stream_ring == nullptr || ring_bytes < norm_bytes + max_lin_bytes)
      throw std::logic_error("run_refiner: arena stream_ring not prepared for offloaded refiner");
    auto* stage = static_cast<std::byte*>(b.stream_ring);
    d_norm1 = reinterpret_cast<bf16*>(stage);
    d_norm2 = reinterpret_cast<bf16*>(stage + n1_bytes);
    d_q_norm = reinterpret_cast<bf16*>(stage + 2 * n1_bytes);
    d_k_norm = reinterpret_cast<bf16*>(stage + 2 * n1_bytes + qk_bytes);
    d_lin = stage + norm_bytes;
    avail_lin = ring_bytes - norm_bytes;
  }

  auto stage_weight = [&](const linear::Weight& hw, std::byte* dst) {
    const std::size_t bytes = linear::weight_bytes(format, hw.rows, hw.cols);
    CUDA_CHECK(cudaMemcpyAsync(dst, hw.codes, bytes, cudaMemcpyHostToDevice, stream));
    linear::Weight dw = hw;
    dw.codes = dst;
    return dw;
  };

  for (const RefinerBlock& block : w.refiner) {
    const bf16 *norm1 = block.norm1, *norm2 = block.norm2, *q_norm = block.q_norm, *k_norm = block.k_norm;
    if (offloaded) {
      CUDA_CHECK(cudaMemcpyAsync(d_norm1, block.norm1, std::size_t(hidden) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_norm2, block.norm2, std::size_t(hidden) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_q_norm, block.q_norm, std::size_t(head_dim) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_k_norm, block.k_norm, std::size_t(head_dim) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
      norm1 = d_norm1, norm2 = d_norm2, q_norm = d_q_norm, k_norm = d_k_norm;
    }

    norm::modulate(x, norm1, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, b.h1, stream);
    run_linear(model, format, offloaded ? stage_weight(block.qkv, d_lin) : block.qkv, block.branch[0], b.h1, rows, b.codes_qkv, b.qkv, stream);
    const attn::Args args{.qkv = b.qkv, .q_norm = q_norm, .k_norm = k_norm, .rope = b.text_rope, .eps = eps,
                          .rows = rows, .heads = heads, .device = gpu::device(model.profile.facts),
                          .path = model.profile.precision.dense,
                          .workspace = b.attn_workspace, .workspace_bytes = prefix_bytes, .out = b.attn};
    attn::attend(args, plan, stream);
    run_linear(model, format, offloaded ? stage_weight(block.out, d_lin) : block.out, block.branch[1], b.attn, rows, b.codes_out, b.y, stream);
    norm::gate(x, b.y, b.ones, 0, b.text_range, 1, hidden, stream);
    norm::modulate(x, norm2, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, b.h2, stream);

    const std::size_t fc1_b = round_up(linear::weight_bytes(format, block.fc1.rows, block.fc1.cols), 256);
    const std::size_t fc2_b = round_up(linear::weight_bytes(format, block.fc2.rows, block.fc2.cols), 256);
    if (!offloaded) {
      run_mlp(model, format, block.fc1, block.fc2, block.branch[2], block.branch[3], b.h2, rows, b.y, stream);
    } else if (avail_lin >= fc1_b + fc2_b) {
      // Lift both MLP weight uploads outside the chunk loop so multi-chunk prompts never re-upload 441 MiB per chunk.
      const linear::Weight fc1 = stage_weight(block.fc1, d_lin);
      const linear::Weight fc2 = stage_weight(block.fc2, d_lin + fc1_b);
      run_mlp(model, format, fc1, fc2, block.branch[2], block.branch[3], b.h2, rows, b.y, stream);
    } else {
      for (int begin = 0; begin < rows; begin += mlp_rows) {
        const int n = std::min(mlp_rows, rows - begin);
        bf16* out = b.y + std::size_t(begin) * block.fc2.rows;
        run_linear(model, format, stage_weight(block.fc1, d_lin), block.branch[2],
                   b.h2 + std::size_t(begin) * block.fc1.cols, n, b.codes_fc1, b.fc1, stream);
        const linear::Weight fc2 = stage_weight(block.fc2, d_lin);
        const linear::Coded coded = linear::quantize(format, path, linear::Input::swiglu, b.fc1, n, fc2.cols, b.codes_fc2, stream, &fc2);
        linear::multiply(format, path, coded, fc2, out, stream);
        if (!block.branch[3].empty())  // perf-lint-ok: refiner BF16 branch delta
          lora::branch(block.branch[3], linear::Input::swiglu, b.fc1, n, fc2.cols, out, b.branch_scratch, stream);
      }
    }
    norm::gate(x, b.y, b.ones, 0, b.text_range, 1, hidden, stream);
  }
  norm::modulate(x, w.refiner_norm, eps, b.zeros, b.zeros, 0, b.text_range, 1, hidden, text, stream);
}

}  // namespace h3::model

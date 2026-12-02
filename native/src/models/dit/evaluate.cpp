#include "models/dit/sampler.h"

#include "core/check.h"
#include "kernels/embed/embed.h"
#include "models/dit/graph.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace h3::plan {
void blend_pdd_head_gpu(const __nv_bfloat16* head_bank, const float* bias_bank, std::size_t one_w, std::size_t one_b,
                        int start, int count, const float* host_weights, __nv_bfloat16* out_w, float* out_b,
                        cudaStream_t stream);
}

namespace h3::model {
namespace {

std::vector<float> build_pdd_grid(int n, float flow_shift) {
  std::vector<float> grid(std::size_t(n) + 1);
  const float shift = flow_shift > 0.f ? flow_shift : 1.f;
  for (int k = 0; k <= n; ++k)
    grid[std::size_t(k)] = shift_sigma(float(n - k) / float(n), 1.f, shift);
  return grid;
}

std::pair<const __nv_bfloat16*, const float*> select_video_head(const Weights& w, const Request& request,
                                                                int step, cudaStream_t stream) {
  if (w.pdd_steps <= 1) return {w.video_head, w.video_head_bias};
  const float cur_sigma = request.sigmas[step];
  const float next_sigma = request.sigmas[std::min(step + 1, int(request.sigmas.size()) - 1)];
  std::vector<float> fallback;
  std::span<const float> grid = w.pdd_sigmas;
  if (int(grid.size()) < w.pdd_steps + 1) {
    fallback = build_pdd_grid(w.pdd_steps, request.shift_video);
    grid = fallback;
  }
  const PddSpan span = pdd_span(grid, w.pdd_steps, cur_sigma, next_sigma);
  const std::size_t one_w = std::size_t(video_in) * hidden;
  const std::size_t one_b = std::size_t(video_in);
  if (span.stop == span.start + 1) {
    return {w.video_head + std::size_t(span.start) * one_w,
            w.video_head_bias + std::size_t(span.start) * one_b};
  }

  const int count = span.stop - span.start;
  float weights[64];
  float dt_sum = 0.f;
  for (int k = 0; k < count && k < 64; ++k) {
    weights[k] = grid[span.start + k] - grid[span.start + k + 1];
    dt_sum += weights[k];
  }
  if (!(dt_sum > 0.f)) throw std::runtime_error("select_video_head: non-positive dt span");
  for (int k = 0; k < count && k < 64; ++k) weights[k] /= dt_sum;
  plan::blend_pdd_head_gpu(w.video_head, w.video_head_bias, one_w, one_b, span.start, count, weights,
                           w.video_head_dyn, w.video_head_dyn_bias, stream);
  return {w.video_head_dyn, w.video_head_dyn_bias};
}

void embed_layout_inputs(const Weights& w, const Buffers& b, const Request& request, float sigma, const float* x_in,
                         cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const float* x_audio = x_in + b.latents.video_floats;
  const float sigma_v = std::max(sigma, 1e-6f);
  const float carry =
      request.audio_scale == 1.f ? 1.f : shift_sigma(sigma_v, request.shift_video, request.shift_audio) / sigma_v;
  embed::patchify(x_in, request.video_t, request.video_h, request.video_w, b.video_rows, stream);
  if (request.audio_t > 0) embed::pack_audio(x_audio, request.audio_t, carry, b.audio_rows, stream);

  int cond_video = 0, cond_audio = 0;
  for (const layout::Segment& segment : layout.segments) {
    const int n = segment.end - segment.begin;
    __nv_bfloat16* to = b.h + std::size_t(layout.engine_row[segment.begin]) * hidden;
    switch (segment.kind) {
      case layout::Kind::text:
        CUDA_CHECK(cudaMemcpyAsync(to, b.text, std::size_t(n) * hidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   stream));
        break;
      case layout::Kind::cond:
      case layout::Kind::ref_img:
        embed::project(b.cond_video + std::size_t(cond_video) * video_in, n, video_in, w.video_patch,
                       w.video_patch_bias, to, stream);
        cond_video += n;
        break;
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio:
        if (!w.audio_patch)
          throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
        embed::project(b.cond_audio + std::size_t(cond_audio) * audio_in, n, audio_in, w.audio_patch,
                       w.audio_patch_bias, to, stream);
        cond_audio += n;
        break;
      case layout::Kind::audio:
        if (!w.audio_patch)
          throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
        embed::project(b.audio_rows, n, audio_in, w.audio_patch, w.audio_patch_bias, to, stream);
        break;
      case layout::Kind::video:
        embed::project(b.video_rows, n, video_in, w.video_patch, w.video_patch_bias, to, stream);
        break;
    }
  }
}

void run_dit_blocks_eager(Model& model, const Request& request, int step, const Modulation& mod,
                          const plan::Settings& attention, bool allow_block_progress, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const layout::Layout& layout = request.layout;
  const int steps = int(request.sigmas.size()) - 1;
  std::optional<Ring> ring;
  if (model.resident_blocks < block_count) {
    if (b.stream_ring == nullptr ||
        model.stream_pieces.copies.size() != std::size_t(block_count - model.resident_blocks)) {
      throw std::logic_error("evaluate: stream_ring or stream_pieces not prepared for streamed blocks");
    }
    ring.emplace(model.stream_pieces, 2, static_cast<std::byte*>(b.stream_ring), stream);
    ring->prefetch();
  }
  for (int block = 0; block < block_count; ++block) {
    const plan::Position at{.step = step, .steps = steps, .block = block, .layout = &layout};
    if (block < model.resident_blocks) {
      run_block(model, w.blocks[block], at, mod, attention, b.h, stream);
    } else {
      const int piece = block - model.resident_blocks;
      const std::byte* slot = ring->acquire(piece);
      const Block local = rebase_block(w.blocks[block], model.heap.base_address() + w.block_offset[block], std::uintptr_t(slot));
      run_block(model, local, at, mod, attention, b.h, stream);
      ring->release(piece);
    }
    if (allow_block_progress && model.progress && model.progress->on_block &&
        (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, step, steps, block + 1, block_count, stream);
    }
  }
}

void run_dit_blocks(Model& model, const Request& request, int step, const Modulation& mod,
                    const plan::Settings& attention, cudaStream_t stream) {
  struct EagerCtx {
    Model* model;
    const Request* request;
    int step;
    const Modulation* mod;
    const plan::Settings* attention;
    cudaStream_t stream;
  };
  EagerCtx ctx{&model, &request, step, &mod, &attention, stream};
  const int steps = int(request.sigmas.size()) - 1;
  dispatch_dit_blocks(
      model, request, step, steps, attention, stream,
      [](void* raw, bool allow_block_progress) {
        auto* c = static_cast<EagerCtx*>(raw);
        run_dit_blocks_eager(*c->model, *c->request, c->step, *c->mod, *c->attention, allow_block_progress, c->stream);
      },
      &ctx);
}

void capture_head_outputs(const Weights& w, const Buffers& b, const Request& request, int step, float sigma,
                          const Modulation& mod, const float* x_in, float* denoised, const DwdCapture* capture,
                          cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const auto video = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::video; });
  const float* curve = b.curve + std::size_t(step) * b.timesteps * curve_dim;
  if (capture != nullptr) {
    const int v_rows = video->end - video->begin;
    const __nv_bfloat16* vh = b.h + std::size_t(layout.engine_row[video->begin]) * hidden;
    if (capture->video_h)
      CUDA_CHECK(cudaMemcpyAsync(capture->video_h, vh, std::size_t(v_rows) * hidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    if (capture->t_emb)
      CUDA_CHECK(cudaMemcpyAsync(capture->t_emb, curve + std::size_t(mod.video_t) * curve_dim,
                                 std::size_t(curve_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  norm::project_adaln(curve, int(mod.timesteps.size()), w.head_adaln, w.head_adaln_bias,
                      2 * hidden, b.head_adaln, stream);
  const float* shift = b.head_adaln + std::size_t(mod.video_t) * 2 * hidden;
  const auto [vh_ptr, vb_ptr] = select_video_head(w, request, step, stream);
  embed::run_head(b.h + std::size_t(layout.engine_row[video->begin]) * hidden, video->end - video->begin,
                  w.head_norm, eps, shift, shift + hidden, vh_ptr, vb_ptr, video_in, b.head_rows, stream);
  embed::denoise(b.head_rows, request.video_t, request.video_h, request.video_w, x_in, sigma, denoised, stream);
  if (request.audio_t <= 0) return;

  const float* x_audio = x_in + b.latents.video_floats;
  const bool audio_forced =
      !request.mask_audio.empty() && std::all_of(request.mask_audio.begin(), request.mask_audio.end(), [](float m) { return m == 0.f; });
  if (audio_forced) {
    CUDA_CHECK(cudaMemcpyAsync(denoised + b.latents.video_floats, x_audio,
                               (b.latents.floats - b.latents.video_floats) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  const auto audio = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::audio; });
  const float* ashift = b.head_adaln + std::size_t(mod.audio_t) * 2 * hidden;
  embed::run_head(b.h + std::size_t(layout.engine_row[audio->begin]) * hidden, audio->end - audio->begin,
                  w.head_norm, eps, ashift, ashift + hidden, w.audio_head, w.audio_head_bias, audio_in, b.head_rows, stream);
  const float sigma_v = std::max(sigma, 1e-6f);
  const float sigma_a = request.audio_scale == 1.f ? sigma_v : shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  embed::denoise_audio(b.head_rows, request.audio_t, x_audio, sigma, sigma_a, request.audio_scale,
                       denoised + b.latents.video_floats, stream);
}

}

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream) {
  evaluate_with_capture(model, request, step, attention, x_in, denoised, nullptr, stream);
}

void evaluate_with_capture(Model& model, const Request& request, int step, const plan::Settings& attention,
                           const float* x_in, float* denoised, const DwdCapture* capture, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  if (!w.has_audio && (request.audio_t > 0 || !request.cond_audio.empty()))
    throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
  const float sigma = request.sigmas[step];
  const Modulation mod = assign_modulation(request, sigma);
  embed_layout_inputs(w, b, request, sigma, x_in, stream);
  run_dit_blocks(model, request, step, mod, attention, stream);
  capture_head_outputs(w, b, request, step, sigma, mod, x_in, denoised, capture, stream);
}

}

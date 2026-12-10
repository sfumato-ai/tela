#include "engine/engine_internal.h"

#include <exception>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string open_error;

template <class Call>
int guarded(std::string& error, Call&& call) {
  try {
    error.clear();
    call();
    return 0;
  } catch (const std::exception& failure) {
    error = failure.what();
  } catch (...) {
    error = "unknown error";
  }
  return 1;
}

}

extern "C" {

uint32_t h3_abi_version(void) { return H3_ABI_VERSION; }
size_t h3_inputs_bytes(void) { return sizeof(h3_inputs); }
size_t h3_outputs_bytes(void) { return sizeof(h3_outputs); }
size_t h3_picture_bytes(void) { return sizeof(h3_picture); }
size_t h3_video_bytes(void) { return sizeof(h3_video); }
size_t h3_output_spec_bytes(void) { return sizeof(h3_output_spec); }
size_t h3_progress_event_bytes(void) { return sizeof(h3_progress_event); }
size_t h3_audio_ref_bytes(void) { return sizeof(h3_audio_ref); }

h3_engine* h3_open_ex(const char* const* options, int count, h3_progress_fn fn, void* ctx) {
  h3_engine* engine = nullptr;
  return guarded(open_error, [&] { engine = h3::engine::detail::open(options, count, fn, ctx); }) ? nullptr : engine;
}

h3_engine* h3_open(const char* const* options, int count) {
  return h3_open_ex(options, count, nullptr, nullptr);
}

int h3_set(h3_engine* engine, const char* const* options, int count) {
  if (!engine) return guarded(open_error, [] { throw std::runtime_error("h3_set: no engine"); });
  return guarded(engine->error, [&] { h3::engine::detail::set(*engine, options, count); });
}

int h3_render(h3_engine* engine, const h3_inputs* inputs, h3_outputs* outputs) {
  if (!engine) return guarded(open_error, [] { throw std::runtime_error("h3_render: no engine"); });
  return guarded(engine->error, [&] {
    if (!inputs || !outputs) throw std::runtime_error("h3_render: inputs and outputs must not be NULL");
    h3::engine::detail::render(*engine, *inputs, *outputs);
  });
}

void h3_close(h3_engine* engine) { delete engine; }
const char* h3_error(const h3_engine* engine) { return (engine ? engine->error : open_error).c_str(); }

void h3_set_progress(h3_engine* engine, h3_progress_fn fn, void* ctx) {
  if (!engine) return;
  engine->progress_fn = fn;
  engine->progress_ctx = ctx;
}

int h3_preview_mode(const h3_engine* engine) {
  if (!engine) return 0;
  return static_cast<int>(engine->options.preview);
}

int h3_free_vram(h3_engine* engine) {
  if (!engine) return guarded(open_error, [] { throw std::runtime_error("h3_free_vram: no engine"); });
  return guarded(engine->error, [&] { h3::engine::detail::free_vram(*engine); });
}

int h3_quantize_checkpoint(const char* const* options, int count, const char* out_path,
                           h3_progress_fn fn, void* ctx) {
  return guarded(open_error, [&] { h3::engine::detail::quantize_checkpoint(options, count, out_path, fn, ctx); });
}

int h3_get_output_spec(const h3_engine* engine, h3_output_spec* spec) {
  if (!engine || !spec) {
    return guarded(open_error, [] { throw std::runtime_error("h3_get_output_spec: engine and spec must not be NULL"); });
  }
  *spec = engine->last_spec;
  return 0;
}

void h3_cancel(h3_engine* engine) {
  if (engine) engine->cancelled.store(true, std::memory_order_release);
}

int h3_get_audio_latent(const h3_engine* engine, const float** data, size_t* floats, int shape[4], int* ndim) {
  if (!engine || !data) {
    return guarded(open_error, [] { throw std::runtime_error("h3_get_audio_latent: engine and data must not be NULL"); });
  }
  const auto& r = engine->last_result;
  if (r.audio_latent.empty() || r.audio_latent_ndim <= 0) {
    *data = nullptr;
    if (floats) *floats = 0;
    if (shape) shape[0] = shape[1] = shape[2] = shape[3] = 0;
    if (ndim) *ndim = 0;
    return 0;
  }
  *data = r.audio_latent.data();
  if (floats) *floats = r.audio_latent.size();
  if (shape) {
    for (int i = 0; i < 4; ++i) shape[i] = r.audio_latent_shape[std::size_t(i)];
  }
  if (ndim) *ndim = r.audio_latent_ndim;
  return 0;
}

}

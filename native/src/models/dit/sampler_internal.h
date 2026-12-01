#pragma once

#include "core/check.h"
#include "models/dit/sampler.h"

#include <cuda_runtime.h>

#include <vector>

namespace h3::model::detail {

StepKind step_kind_of(Sampler sampler);
int text_rows(const Request& request);
bool is_all(const std::vector<float>& values, float value);

template <class T>
void upload(T* to, const std::vector<T>& from, cudaStream_t stream) {
  if (from.empty()) return;
  CUDA_CHECK(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

void init_text_tables(Model& model, int n_text, cudaStream_t stream);
void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}

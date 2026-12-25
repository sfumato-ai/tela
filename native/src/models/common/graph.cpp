#include "models/common/graph.h"

#include "core/capacity.h"

#include <cstring>

namespace tela::model::detail {

bool is_capture_exception(const std::exception& e) noexcept {
  const char* msg = e.what();
  return msg && (std::strstr(msg, "Capture") != nullptr || std::strstr(msg, "capture") != nullptr);
}

cudaError_t instantiate_graph(cudaGraphExec_t* out_exec, cudaGraph_t graph, cudaStream_t stream) noexcept {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return cudaGraphInstantiate(out_exec, graph, 0); }
  cudaError_t inst_err = cudaErrorUnknown;
  try {
    cuda::memory_ledger().opaque([stream] { gpu::sync_setup(stream); }, cuda::observe_memory,
                                 [&] { inst_err = cudaGraphInstantiate(out_exec, graph, 0); },
                                 admission::Resource{admission::ResourceKind::device, dev});
  } catch (const admission::Exhausted&) {
    if (*out_exec) { cudaGraphExecDestroy(*out_exec); *out_exec = nullptr; }
    return cudaErrorMemoryAllocation;
  } catch (...) {
    const cudaError_t last = cudaGetLastError();
    return inst_err == cudaSuccess ? (last == cudaSuccess ? cudaErrorUnknown : last) : inst_err;
  }
  return inst_err;
}

}

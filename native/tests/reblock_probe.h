#pragma once

#include "kernels/attn/spark/reblock.h"

namespace h3::attn {

void reblock_probed(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch, std::int32_t* query_permutation,
                    std::int32_t* key_permutation, float* margin, const std::int32_t* teacher, cudaStream_t stream,
                    bool force_global = false);

}  // namespace h3::attn

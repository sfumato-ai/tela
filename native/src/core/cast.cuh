#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

#ifdef __CUDACC__
#define H3_CAST_HD __host__ __device__ __forceinline__
#else
#define H3_CAST_HD inline
#endif

namespace h3 {

H3_CAST_HD float to_f32(float v) { return v; }
H3_CAST_HD float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
H3_CAST_HD float to_f32(__half v) { return __half2float(v); }

template <class T>
H3_CAST_HD T from_f32(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(v);
  else return __float2half_rn(v);
}

}

#undef H3_CAST_HD

#include "gpu/profile.h"

#include "core/check.h"
#include "core/parse.h"

#include <stdexcept>

namespace h3::gpu {
namespace {

std::string_view label(linear::Format format) { return parse::name_of(linear::format_names, format); }
std::string_view label(linear::Path path) { return parse::name_of(linear::path_names, path); }
std::string_view label(attn::Path path) { return parse::name_of(attn::path_names, path); }

template <class T>
T choose(const char* key, const std::optional<T>& override_, T fallback, const Facts& facts) {
  if (!override_) return fallback;
  if (!supported(*override_, facts))
    throw std::runtime_error(std::string(key) + "=" + std::string(label(*override_)) + " is not supported on compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10));
  return *override_;
}

}

std::string name(const Precision& p) {
  return std::string(label(p.weights)) + "." + std::string(label(p.linear)) + "." + std::string(label(p.dense)) + "." +
         std::string(label(p.sparse));
}

Facts read(int device) {
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  Facts facts;
  facts.cc = props.major * 10 + props.minor;
  facts.sms = props.multiProcessorCount;
  facts.l2 = props.l2CacheSize;
  facts.smem_per_sm = props.sharedMemPerMultiprocessor;
  facts.smem = props.sharedMemPerBlockOptin;
  facts.vram = props.totalGlobalMem;
  facts.has_fp8 = facts.cc >= 89;
  return facts;
}

attn::Device device(const Facts& facts) { return {.sms = facts.sms, .smem_per_sm = facts.smem_per_sm, .l2 = facts.l2}; }

Profile pick(const Facts& facts, const Overrides& overrides) {
  const bool tested = facts.cc == 86 || facts.cc == 89;
  Profile profile{.facts = facts, .support = tested ? Support::tested : Support::untested};
  Precision& p = profile.precision;
  p.weights = choose("weights", overrides.weights, linear::Format::int4, facts);
  p.linear = choose("linear", overrides.linear, linear::Path::base, facts);
  p.dense = choose("dense", overrides.dense, facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8, facts);
  p.sparse = choose("sparse", overrides.sparse, facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8, facts);
  profile.residency = overrides.residency.value_or(Residency::keep);
  return profile;
}

bool supported(linear::Format, const Facts&) { return true; }
bool supported(linear::Path, const Facts&) { return true; }
bool supported(attn::Path path, const Facts& facts) { return path != attn::Path::mma_fp8 || facts.has_fp8; }

}

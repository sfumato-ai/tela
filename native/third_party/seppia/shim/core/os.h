#pragma once

#include "../../../../src/core/os.h"
#include "../../../../src/core/parse.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::os {

using CpuTopology = ::tela::os::CpuTopology;
using MappedFile = ::tela::os::MappedFile;

inline CpuTopology probe_cpu_topology() noexcept {
  return ::tela::os::probe_cpu_topology();
}

inline int effective_cpu_count() noexcept {
  const CpuTopology t = probe_cpu_topology();
  if (t.cgroup_cpu_quota > 0) return std::max(1, t.cgroup_cpu_quota);
  if (t.usable_physical_cores > 0) return t.usable_physical_cores;
  return std::max(1, t.logical_cpus);
}

inline std::string path_utf8(const std::filesystem::path& path) {
  return ::tela::parse::utf8_from_path(path);
}

}  // namespace seppia::os

namespace seppia::env {

inline std::optional<int> integer(const char* name) noexcept {
  const std::string raw = ::tela::os::env_var(name);
  if (raw.empty()) return std::nullopt;
  int out = 0;
  const char* const begin = raw.data();
  const char* const end = begin + raw.size();
  const auto res = std::from_chars(begin, end, out, 10);
  if (res.ec != std::errc{} || res.ptr != end) return std::nullopt;
  return out;
}

}  // namespace seppia::env

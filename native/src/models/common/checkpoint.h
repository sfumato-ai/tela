#pragma once

#include "core/safetensors.h"
#include "seppia_shim/gguf.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string_view>
#include <variant>

namespace tela::checkpoint {

struct SafetensorsMeta {
  Safetensors file;
};

struct GgufMeta {
  seppia::weights::gguf::File file;
};

struct Exl3Meta {
  Safetensors file;
  int min_bpw = 0;
  int max_bpw = 0;
  std::size_t trellis_count = 0;
};

using Meta = std::variant<SafetensorsMeta, GgufMeta, Exl3Meta>;

bool has_gguf_magic(const std::filesystem::path& path) noexcept;
int validate_exl3_module(const Safetensors& st, std::string_view stem);
Meta probe(const std::filesystem::path& path);
const Safetensors* as_safetensors(const Meta& meta) noexcept;
std::uint64_t total_bytes(const Meta& meta) noexcept;

}  // namespace tela::checkpoint

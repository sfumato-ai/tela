#include "models/common/checkpoint.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tela::checkpoint {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_trellis_suffix = ".trellis";

bool is_gguf_extension(const fs::path& path) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(path.extension()));
  return ext == ".gguf";
}

void check_exl3_vec(const TensorView& v, std::int64_t experts, std::int64_t expect_len, std::string_view tag) {
  if (v.dtype != Dtype::f16) {
    throw std::runtime_error("exl3: " + std::string(tag) + " must be F16, got " + dtype_name(v.dtype));
  }
  if (experts < 0) {
    if (v.shape.size() != 1 || v.shape[0] != expect_len) {
      throw std::runtime_error("exl3: " + std::string(tag) + " expected 1D [" + std::to_string(expect_len) +
                               "], got " + format_shape(v.shape));
    }
    const std::size_t expect_bytes = static_cast<std::size_t>(expect_len) * sizeof(std::uint16_t);
    if (v.bytes != expect_bytes) {
      throw std::runtime_error("exl3: " + std::string(tag) + " byte size mismatch");
    }
  } else {
    if (v.shape.size() != 2 || v.shape[0] != experts || v.shape[1] != expect_len) {
      throw std::runtime_error("exl3: " + std::string(tag) + " expected 2D [" + std::to_string(experts) + ", " +
                               std::to_string(expect_len) + "], got " + format_shape(v.shape));
    }
    const std::size_t expect_bytes =
        static_cast<std::size_t>(experts) * static_cast<std::size_t>(expect_len) * sizeof(std::uint16_t);
    if (v.bytes != expect_bytes) {
      throw std::runtime_error("exl3: " + std::string(tag) + " byte size mismatch");
    }
  }
}

fs::path find_dir_gguf(const fs::path& dir) {
  std::error_code ec;
  fs::path found;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec || !entry.is_regular_file(ec)) continue;
    if (is_gguf_extension(entry.path())) {
      if (!found.empty()) return {};
      found = entry.path();
    }
  }
  return found;
}

}  // namespace

bool has_gguf_magic(const fs::path& path) noexcept {
  try {
    os::FileReader reader(path);
    if (reader.size_bytes() < 4) return false;
    std::array<std::byte, 4> hdr{};
    if (reader.read_some(hdr) < 4) return false;
    return hdr[0] == std::byte{'G'} && hdr[1] == std::byte{'G'} && hdr[2] == std::byte{'U'} &&
           hdr[3] == std::byte{'F'};
  } catch (...) {
    return false;
  }
}

int validate_exl3_module(const Safetensors& st, std::string_view stem) {
  const std::string base(stem);
  const TensorView& tr = st.at(base + ".trellis");
  if (tr.dtype != Dtype::i16) {
    throw std::runtime_error("exl3: " + base + ".trellis must be I16, got " + dtype_name(tr.dtype));
  }
  const bool is_moe = (tr.shape.size() == 4);
  if (tr.shape.size() != 3 && !is_moe) {
    throw std::runtime_error("exl3: " + base + ".trellis expected 3D or 4D shape, got " + format_shape(tr.shape));
  }
  const std::int64_t experts = is_moe ? tr.shape[0] : -1;
  if (is_moe && experts <= 0) {
    throw std::runtime_error("exl3: " + base + ".trellis expert count must be positive");
  }
  const std::int64_t kt = tr.shape[is_moe ? 1 : 0];
  const std::int64_t nt = tr.shape[is_moe ? 2 : 1];
  const std::int64_t packed = tr.shape[is_moe ? 3 : 2];
  if (kt <= 0 || nt <= 0 || (kt % 8) != 0 || (nt % 8) != 0) {
    throw std::runtime_error("exl3: " + base + ".trellis tile dims must be positive multiples of 8 (128 elems)");
  }
  if (packed <= 0 || (packed % 16) != 0) {
    throw std::runtime_error("exl3: " + base + ".trellis last dim must be positive multiple of 16");
  }
  const std::int64_t bits64 = packed / 16;
  if (bits64 < 2 || bits64 > 4) {
    throw std::runtime_error("exl3: " + base + ".trellis unsupported bitrate K=" + std::to_string(bits64) +
                             " (expected K in {2, 3, 4})");
  }
  const int bits = static_cast<int>(bits64);
  const std::int64_t cols = kt * 16;
  const std::int64_t rows = nt * 16;
  const std::string suh_name = base + ".suh";
  const std::string svh_name = base + ".svh";
  if (!st.has(suh_name) || !st.has(svh_name)) {
    throw std::runtime_error("exl3: " + base + " missing required .suh/.svh scale vectors");
  }
  check_exl3_vec(st.at(suh_name), experts, cols, suh_name);
  check_exl3_vec(st.at(svh_name), experts, rows, svh_name);
  return bits;
}

Meta probe(const fs::path& path) {
  if (path.empty()) throw std::runtime_error("checkpoint: path is empty");
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {
    if (is_gguf_extension(path) || has_gguf_magic(path)) {
      return GgufMeta{seppia::weights::gguf::File(path)};
    }
  } else if (fs::is_directory(path, ec)) {
    if (!Safetensors::try_resolve_checkpoint_path(path).has_value()) {
      if (const fs::path gguf_path = find_dir_gguf(path); !gguf_path.empty()) {
        return GgufMeta{seppia::weights::gguf::File(gguf_path)};
      }
    }
  }

  Safetensors st(path);
  int min_bpw = 0;
  int max_bpw = 0;
  std::size_t trellis_count = 0;
  for (const std::string& name : st.names()) {
    if (name.size() <= k_trellis_suffix.size() || !name.ends_with(k_trellis_suffix)) continue;
    const std::string_view stem(name.data(), name.size() - k_trellis_suffix.size());
    const int bits = validate_exl3_module(st, stem);
    min_bpw = (trellis_count == 0) ? bits : std::min(min_bpw, bits);
    max_bpw = (trellis_count == 0) ? bits : std::max(max_bpw, bits);
    ++trellis_count;
  }
  if (trellis_count > 0) {
    return Exl3Meta{std::move(st), min_bpw, max_bpw, trellis_count};
  }
  return SafetensorsMeta{std::move(st)};
}

const Safetensors* as_safetensors(const Meta& meta) noexcept {
  if (const auto* s = std::get_if<SafetensorsMeta>(&meta)) return &s->file;
  if (const auto* e = std::get_if<Exl3Meta>(&meta)) return &e->file;
  return nullptr;
}

std::uint64_t total_bytes(const Meta& meta) noexcept {
  if (const auto* s = std::get_if<SafetensorsMeta>(&meta)) return static_cast<std::uint64_t>(s->file.total_bytes());
  if (const auto* e = std::get_if<Exl3Meta>(&meta)) return static_cast<std::uint64_t>(e->file.total_bytes());
  const auto& g = std::get<GgufMeta>(meta);
  return g.file.mapped_file() ? static_cast<std::uint64_t>(g.file.mapped_file()->size()) : 0;
}

}  // namespace tela::checkpoint

#include "models/common/cache.h"

#include "core/checked.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tela::cache {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_edge_probe_bytes = std::size_t{64} << 10;
constexpr std::size_t k_interior_probe_bytes = std::size_t{16} << 10;
constexpr std::size_t k_interior_probe_count = 4;
constexpr std::size_t k_dir_meta_content_max_bytes = std::size_t{4} << 20;

}  // namespace

void hash_bulk(Sha256& out, const void* data, std::size_t bytes) {
  if (bytes == 0) return;
  if (data == nullptr) throw std::invalid_argument("cache::hash_bulk: null data pointer");
  if (bytes < k_bulk_parallel_threshold_bytes) {
    out.update(data, bytes);
    return;
  }

  constexpr std::size_t k_threads = 8;
  const auto* base = static_cast<const std::uint8_t*>(data);
  std::array<Digest, k_threads> parts{};
  const std::size_t stride = checked::ceil_div(bytes, k_threads);
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads - 1u);
    for (std::size_t t = 1; t < k_threads; ++t) {
      const std::size_t offset = std::min(bytes, t * stride);
      const std::size_t length = std::min(stride, bytes - offset);
      pool.emplace_back([&, t, offset, length]() noexcept {
        parts[t] = Sha256::bytes(base + offset, length);
      });
    }
    parts[0] = Sha256::bytes(base, std::min(stride, bytes));
  }
  out.update_val(static_cast<std::uint64_t>(bytes));
  for (const Digest& part : parts) out.update_val(part);
}

void hash_f64(Sha256& out, double value) noexcept {  // dead-wiring-ok: spec3-foundation-api
  constexpr std::uint64_t k_canonical_qnan_bits = 0x7ff8000000000000ULL;
  std::uint64_t bits = 0;
  if (std::isnan(value)) {
    bits = k_canonical_qnan_bits;
  } else if (value == 0.0) {
    bits = 0ULL;
  } else {
    bits = std::bit_cast<std::uint64_t>(value);
  }
  out.update_val(bits);
}

void hash_file_identity(Sha256& out, const fs::path& path) {  // dead-wiring-ok: spec3-foundation-api
  if (path.empty()) {
    out.update_val(std::uint8_t{'M'}).update_len_str("");
    return;
  }
  fs::path norm = path.lexically_normal();
  if (norm.filename().empty() && norm.has_parent_path()) norm = norm.parent_path();
  const std::string label_name = parse::utf8_from_path(norm.filename());
  std::error_code ec;
  const fs::file_status st = fs::status(path, ec);
  if (ec || !fs::exists(st)) {
    out.update_val(std::uint8_t{'M'}).update_len_str(label_name);
    return;
  }
  if (fs::is_regular_file(st)) {
    const os::MappedFile mapped(path);
    const std::uint64_t size_bytes = static_cast<std::uint64_t>(mapped.size());
    if (mapped.size() <= k_full_file_hash_max_bytes) {
      out.update_val(std::uint8_t{'F'}).update_len_str(label_name).update_val(size_bytes);
      if (mapped.size() > 0) hash_bulk(out, mapped.data(), mapped.size());
      return;
    }

    out.update_val(std::uint8_t{'L'}).update_len_str(label_name).update_val(size_bytes);
    out.update(mapped.data(), k_edge_probe_bytes);
    out.update(mapped.data() + (mapped.size() - k_edge_probe_bytes), k_edge_probe_bytes);

    const std::size_t interior_begin = k_edge_probe_bytes;
    const std::size_t interior_span = mapped.size() - 2u * k_edge_probe_bytes - k_interior_probe_bytes;
    const std::size_t step = interior_span / (k_interior_probe_count + 1u);
    for (std::size_t probe = 0; probe < k_interior_probe_count; ++probe) {
      const std::size_t offset = interior_begin + step * (probe + 1u);
      out.update_val(static_cast<std::uint64_t>(offset));
      out.update(mapped.data() + offset, k_interior_probe_bytes);
    }
    return;
  }
  if (fs::is_directory(st)) {
    out.update_val(std::uint8_t{'D'}).update_len_str(label_name);
    struct DirEntry {
      std::string name_utf8;
      fs::path path;
      std::uint8_t kind = 'O';
      std::uint64_t size_bytes = 0;
    };

    std::vector<DirEntry> entries;
    std::error_code dir_ec;
    fs::directory_iterator it(path, dir_ec);
    if (dir_ec) {
      throw std::runtime_error("cache::hash_file_identity: cannot read directory '" + parse::utf8_from_path(path) +
                               "': " + dir_ec.message());
    }
    for (const fs::directory_iterator end; it != end; it.increment(dir_ec)) {
      if (dir_ec) break;
      const auto& entry = *it;
      std::error_code st_ec;
      const fs::file_status entry_st = entry.status(st_ec);
      if (st_ec) {
        throw std::runtime_error("cache::hash_file_identity: cannot stat '" + parse::utf8_from_path(entry.path()) +
                                 "': " + st_ec.message());
      }
      DirEntry item{};
      item.name_utf8 = parse::utf8_from_path(entry.path().filename());
      item.path = entry.path();
      if (fs::is_regular_file(entry_st)) {
        item.kind = 'F';
        const auto sz = entry.file_size(st_ec);
        if (st_ec) {
          throw std::runtime_error("cache::hash_file_identity: cannot stat size of '" +
                                   parse::utf8_from_path(entry.path()) + "': " + st_ec.message());
        }
        item.size_bytes = static_cast<std::uint64_t>(sz);
      } else if (fs::is_directory(entry_st)) {
        item.kind = 'D';
      }
      entries.push_back(std::move(item));
    }
    if (dir_ec) {
      throw std::runtime_error("cache::hash_file_identity: error iterating directory '" +
                               parse::utf8_from_path(path) + "': " + dir_ec.message());
    }

    std::sort(entries.begin(), entries.end(),
              [](const DirEntry& a, const DirEntry& b) { return a.name_utf8 < b.name_utf8; });

    out.update_val(static_cast<std::uint64_t>(entries.size()));
    for (const DirEntry& item : entries) {
      out.update_len_str(item.name_utf8).update_val(item.kind).update_val(item.size_bytes);
      const std::string lower = parse::ascii_lower(item.name_utf8);
      if (item.kind == 'F' && item.size_bytes <= k_dir_meta_content_max_bytes &&
          (lower.ends_with(".json") || lower.ends_with(".txt"))) {
        const os::MappedFile mapped(item.path);
        if (mapped.size() <= k_dir_meta_content_max_bytes) {
          out.update_val(static_cast<std::uint64_t>(mapped.size()));
          if (mapped.size() > 0) hash_bulk(out, mapped.data(), mapped.size());
        }
      }
    }
    return;
  }
  out.update_val(std::uint8_t{'O'}).update_len_str(label_name);
}

}  // namespace tela::cache

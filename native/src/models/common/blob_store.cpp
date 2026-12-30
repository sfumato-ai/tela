#include "models/common/blob_store.h"

#include "core/capacity_host.h"
#include "core/checked.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/sha256.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <format>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace tela {
namespace {

namespace fs = std::filesystem;
constexpr char k_magic[8] = {'T', 'E', 'L', 'A', 'B', 'L', 'B', '2'};
constexpr std::size_t k_version_offset = 8;
constexpr std::size_t k_key_offset = 12;
constexpr std::size_t k_bytes_offset = 44;
constexpr std::size_t k_sha_offset = 52;
static_assert(BlobStore::k_header_bytes == k_sha_offset + 32);

struct FileGuard {
  std::FILE* fp = nullptr;
  ~FileGuard() noexcept {
    if (fp) std::fclose(fp);
  }
};

enum class ReadStatus : std::uint8_t {
  ok,
  not_opened,
  corrupt,
  oversize,
};

bool decode_key(std::string_view hex, std::array<std::uint8_t, 32>& out) noexcept {
  if (hex.size() != 64) return false;
  auto nib = [](char c) noexcept {
    return (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
  };
  for (std::size_t i = 0; i < 32; ++i) {
    const int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
  }
  return true;
}

bool read_exact(os::FileReader& reader, std::span<std::byte> dst) {
  std::size_t off = 0;
  while (off < dst.size()) {
    const std::size_t n = reader.read_some(dst.subspan(off));
    if (n == 0) return false;
    off += n;
  }
  return true;
}

ReadStatus read_entry(const fs::path& path, const std::array<std::uint8_t, 32>& key,
                      std::uint32_t version, std::size_t max_blob_bytes,
                      std::vector<std::byte>& out) {
  os::FileReader in;
  try {
    in = os::FileReader(path);
  } catch (const std::exception&) {
    return ReadStatus::not_opened;
  }
  const std::size_t file_size = in.size_bytes();
  if (file_size < BlobStore::k_header_bytes) return ReadStatus::corrupt;

  std::array<std::byte, BlobStore::k_header_bytes> hdr{};
  if (!read_exact(in, hdr)) return ReadStatus::corrupt;

  std::uint32_t stored_version = 0;
  std::uint64_t payload_bytes = 0;
  std::memcpy(&stored_version, hdr.data() + k_version_offset, sizeof(stored_version));
  std::memcpy(&payload_bytes, hdr.data() + k_bytes_offset, sizeof(payload_bytes));

  if (std::memcmp(hdr.data(), k_magic, sizeof(k_magic)) != 0 || stored_version != version ||
      std::memcmp(hdr.data() + k_key_offset, key.data(), key.size()) != 0) {
    return ReadStatus::corrupt;
  }
  if (payload_bytes != static_cast<std::uint64_t>(file_size - BlobStore::k_header_bytes)) {
    return ReadStatus::corrupt;
  }
  if (payload_bytes > static_cast<std::uint64_t>(max_blob_bytes)) {
    return ReadStatus::oversize;
  }

  std::vector<std::byte> buf(static_cast<std::size_t>(payload_bytes));
  if (payload_bytes > 0 && !read_exact(in, buf)) return ReadStatus::corrupt;

  const Sha256::Digest got_sha = Sha256::bytes(buf.data(), buf.size());
  if (std::memcmp(hdr.data() + k_sha_offset, got_sha.data(), got_sha.size()) != 0) {
    return ReadStatus::corrupt;
  }
  out = std::move(buf);
  return ReadStatus::ok;
}

bool has_win32_error_token(std::string_view message, std::string_view code) noexcept {
  constexpr std::string_view k_prefix = "win32 error ";
  std::size_t pos = 0;
  while ((pos = message.find(k_prefix, pos)) != std::string_view::npos) {
    pos += k_prefix.size();
    if (message.substr(pos).starts_with(code)) {
      const std::size_t after = pos + code.size();
      if (after == message.size() || !std::isdigit(static_cast<unsigned char>(message[after]))) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

bool BlobStore::is_transient_sharing_error(std::string_view message) noexcept {
  if (has_win32_error_token(message, "32") || has_win32_error_token(message, "33")) {
    return true;
  }
  try {
    static const std::string k_busy = std::make_error_code(std::errc::device_or_resource_busy).message();
    return !k_busy.empty() && message.find(k_busy) != std::string_view::npos;
  } catch (...) {
    return false;
  }
}

void BlobStore::sweep_once() const noexcept {
  if (swept_.load(std::memory_order_acquire)) return;
  std::unique_lock lock(mu_);
  if (!swept_.exchange(true, std::memory_order_acq_rel)) {
    os::sweep_stale_temps(dir_, "blob_store");
  }
}

bool BlobStore::load(std::string_view key_hex, std::vector<std::byte>& out) const noexcept {
  out.clear();
  std::array<std::uint8_t, 32> key{};
  if (!enabled() || !decode_key(key_hex, key)) return false;
  sweep_once();
  const fs::path path = entry_path(key_hex);

  std::shared_lock shared(mu_);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) || ec) return false;
  ReadStatus status = ReadStatus::not_opened;
  try {
    status = read_entry(path, key, format_version_, max_blob_bytes_, out);
  } catch (...) {
    status = ReadStatus::not_opened;
  }
  if (status == ReadStatus::ok) {
    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
    return true;
  }
  if (status != ReadStatus::corrupt) return false;

  shared.unlock();
  std::unique_lock exclusive(mu_);
  ReadStatus recheck = ReadStatus::not_opened;
  try {
    recheck = read_entry(path, key, format_version_, max_blob_bytes_, out);
  } catch (...) {
    recheck = ReadStatus::not_opened;
  }
  if (recheck == ReadStatus::ok) {
    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
    return true;
  }
  if (recheck == ReadStatus::corrupt) {
    std::error_code rem_ec;
    fs::remove(path, rem_ec);
    if (!corrupt_logged_.exchange(true, std::memory_order_acq_rel)) {
      perf::state().note("blob_store_corrupt_evict", "corrupt_entry_unlinked");
    }
  }
  return false;
}

void BlobStore::store(std::string_view key_hex, std::span<const std::byte> payload) const noexcept {
  std::array<std::uint8_t, 32> key{};
  if (!enabled() || !decode_key(key_hex, key)) return;
  if (payload.size() > max_blob_bytes_) {
    if (!oversize_logged_.exchange(true, std::memory_order_acq_rel)) {
      perf::state().note("blob_store_oversize", "payload_exceeds_max_blob_bytes");
    }
    return;
  }
  sweep_once();

  const Sha256::Digest payload_sha = Sha256::bytes(payload.data(), payload.size());
  static std::atomic<std::uint64_t> s_seq{0};
  const fs::path final_path = entry_path(key_hex);
  const fs::path tmp_path = dir_ / std::format("{}.blob.tmp.{}.{}", key_hex, os::process_id(),
                                               s_seq.fetch_add(1, std::memory_order_relaxed));

  std::unique_lock exclusive(mu_);
  try {
    fs::create_directories(dir_);
    const std::size_t total_bytes = checked::add(k_header_bytes, payload.size());
    admission::Ledger::Grant disk_grant = cuda::reserve_disk(dir_, total_bytes);
    (void)disk_grant;

    std::array<std::byte, k_header_bytes> hdr{};
    const std::uint64_t bytes = payload.size();
    std::memcpy(hdr.data(), k_magic, sizeof(k_magic));
    std::memcpy(hdr.data() + k_version_offset, &format_version_, sizeof(format_version_));
    std::memcpy(hdr.data() + k_key_offset, key.data(), key.size());
    std::memcpy(hdr.data() + k_bytes_offset, &bytes, sizeof(bytes));
    std::memcpy(hdr.data() + k_sha_offset, payload_sha.data(), payload_sha.size());

    FileGuard fg{os::open_file_write(tmp_path)};
    if (!fg.fp || std::fwrite(hdr.data(), 1, hdr.size(), fg.fp) != hdr.size() ||
        (!payload.empty() && std::fwrite(payload.data(), 1, payload.size(), fg.fp) != payload.size()) ||
        std::fflush(fg.fp) != 0) {
      throw std::runtime_error("write failed");
    }
    os::sync_file(fg.fp, tmp_path);
    if (std::fclose(std::exchange(fg.fp, nullptr)) != 0) throw std::runtime_error("fclose failed");
    os::atomic_replace(tmp_path, final_path, true);
  } catch (const std::exception& e) {
    std::error_code ec;
    fs::remove(tmp_path, ec);
    if (is_transient_sharing_error(e.what())) return;
    if (!skip_logged_.exchange(true, std::memory_order_acq_rel)) {
      perf::state().note("blob_store_skip", "write_failed");
      log("blob_store", std::format("skip write_failed dir={}", parse::utf8_from_path(dir_)));
    }
    return;
  }
  evict_over_cap_locked(final_path);
}

void BlobStore::evict_over_cap_locked(const fs::path& keep) const noexcept {
  if (cap_bytes_ == 0) return;
  try {
    std::error_code ec;
    struct Item {
      fs::path path;
      std::size_t bytes;
      fs::file_time_type mtime;
    };
    std::vector<Item> items;
    std::size_t total = 0;
    for (const auto& de : fs::directory_iterator(dir_, ec)) {
      if (ec) break;
      std::error_code fec;
      if (!de.is_regular_file(fec) || fec || de.path().extension() != ".blob") continue;
      const auto sz = de.file_size(fec);
      if (fec) continue;
      const auto mt = de.last_write_time(fec);
      if (fec) continue;
      total = vram::sat_add(total, static_cast<std::size_t>(sz));
      items.push_back({de.path(), static_cast<std::size_t>(sz), mt});
    }
    if (total <= cap_bytes_) return;
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
      return a.mtime != b.mtime ? a.mtime < b.mtime : a.path < b.path;
    });
    const fs::path keep_name = keep.filename();
    for (const Item& it : items) {
      if (total <= cap_bytes_) break;
      if (it.path.filename() == keep_name) continue;
      std::error_code rec;
      if (fs::remove(it.path, rec) || !fs::exists(it.path, rec)) {
        total -= std::min(total, it.bytes);
      }
    }
  } catch (...) {}
}

}  // namespace tela

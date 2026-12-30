#include "common/test_support.h"
#include "core/admission.h"
#include "core/capacity_host.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/sha256.h"
#include "models/common/blob_store.h"
#include "models/common/cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::require;
using check::ScratchDir;

void write_raw(const fs::path& path, const void* data, std::size_t bytes) {
  fs::create_directories(path.parent_path());
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "cannot open " + parse::utf8_from_path(path));
  const bool ok = bytes == 0 || std::fwrite(data, 1, bytes, fp) == bytes;
  const int closed = std::fclose(fp);
  require(ok && closed == 0, "write failed on " + parse::utf8_from_path(path));
}

void write_text(const fs::path& path, std::string_view text) { write_raw(path, text.data(), text.size()); }

std::vector<std::byte> read_raw(const fs::path& path) {
  os::FileReader reader(path);
  std::vector<std::byte> buf(reader.size_bytes());
  std::size_t offset = 0;
  while (offset < buf.size()) {
    const std::size_t got = reader.read_some(std::span<std::byte>(buf).subspan(offset));
    require(got > 0, "short read on " + parse::utf8_from_path(path));
    offset += got;
  }
  return buf;
}

std::vector<std::byte> make_bytes(std::size_t count, std::uint8_t seed) {
  std::vector<std::byte> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = static_cast<std::byte>((i * 131u + seed * 17u + (i >> 5)) & 0xffu);
  }
  return out;
}

cache::Digest digest_of(std::string_view label) { return Sha256::bytes(label.data(), label.size()); }

std::string key_for(std::string_view label) { return Sha256::hex_of(digest_of(label)); }

cache::Digest file_identity_digest(const fs::path& path) {
  Sha256 sha;
  cache::hash_file_identity(sha, path);
  return sha.digest();
}

void test_sha256_extensions() {
  const std::vector<std::byte> ab = {std::byte{'a'}, std::byte{'b'}};
  const std::vector<std::byte> c = {std::byte{'c'}};
  const std::vector<std::byte> a = {std::byte{'a'}};
  const std::vector<std::byte> bc = {std::byte{'b'}, std::byte{'c'}};

  Sha256 left;
  left.update_len_bytes(ab).update_len_bytes(c);
  Sha256 right;
  right.update_len_bytes(a).update_len_bytes(bc);
  require(left.digest() != right.digest(), "update_len_bytes must frame boundaries");

  Sha256 empty_span;
  empty_span.update_len_bytes({});
  const cache::Digest empty_d = empty_span.snapshot_digest();
  require(Sha256::hex_of(empty_d) == empty_span.hex(), "hex_of(Digest) must match hex()");
  require(Sha256::hex_of(empty_d, 8).size() == 16, "hex_of(Digest, 8) must return 16 hex chars");

  Sha256 running;
  running.update_str("prefix-");
  const cache::Digest mid = running.snapshot_digest();
  const cache::Digest ref_mid = Sha256::bytes("prefix-", 7);
  require(mid == ref_mid, "snapshot_digest must match intermediate digest");

  running.update_str("suffix");
  const cache::Digest full = running.digest();
  const cache::Digest ref_full = Sha256::bytes("prefix-suffix", 13);
  require(full == ref_full, "snapshot_digest must not mutate Sha256 state");
}

void test_piece_track() {
  constexpr std::size_t k_pieces = 4;
  cache::PieceTrack<k_pieces> track;

  const std::array<cache::Digest, k_pieces> wanted_a = {
      digest_of("prompt_a"),
      digest_of("img_a"),
      digest_of("vid_a"),
      digest_of("aud_a"),
  };
  const std::array<cache::Digest, k_pieces> wanted_b = {
      digest_of("prompt_b"),
      digest_of("img_a"),
      digest_of("vid_a"),
      digest_of("aud_a"),
  };

  auto decision = track.check(wanted_a, false);
  require(!decision.all_hit, "initial PieceTrack must not hit");
  for (std::size_t i = 0; i < k_pieces; ++i) require(decision.miss[i], "initial piece must miss");

  for (std::size_t i = 0; i < k_pieces; ++i) track.commit(i, wanted_a[i]);
  decision = track.check(wanted_a, false);
  require(decision.all_hit, "committed PieceTrack must hit all pieces");
  for (std::size_t i = 0; i < k_pieces; ++i) require(!decision.miss[i], "committed piece must hit");

  decision = track.check(wanted_b, false);
  require(!decision.all_hit && decision.miss[0] && !decision.miss[1] && !decision.miss[2] && !decision.miss[3],
          "changing piece 0 must miss only piece 0");

  const auto bypass_decision = track.check(wanted_b, true);
  require(!bypass_decision.all_hit, "bypass=true must mark all_hit=false");
  for (std::size_t i = 0; i < k_pieces; ++i) require(bypass_decision.miss[i], "bypass=true must mark every piece miss");
  track.invalidate_all();
  const auto after_bypass = track.check(wanted_a, false);
  require(!after_bypass.all_hit, "after bypass overwrite, previous wanted_a must NOT false-hit");
  for (std::size_t i = 0; i < k_pieces; ++i) require(after_bypass.miss[i], "every invalidated piece must miss");

  for (std::size_t i = 0; i < k_pieces; ++i) track.commit(i, wanted_a[i]);
  bool threw = false;
  try {
    track.invalidate(0);
    throw std::runtime_error("simulated mid-encode OOM");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "simulated throw must be caught");
  const auto after_throw = track.check(wanted_a, false);
  require(!after_throw.all_hit && after_throw.miss[0] && !after_throw.miss[1],
          "mid-encode throw must leave piece 0 invalidated and other pieces intact");

  track.invalidate(999);
  track.commit(999, wanted_a[0]);
}

void test_hash_f64_canonicalization() {
  auto digest_f64 = [](double value) {
    Sha256 sha;
    cache::hash_f64(sha, value);
    return sha.digest();
  };

  const cache::Digest pos_zero = digest_f64(+0.0);
  const cache::Digest neg_zero = digest_f64(-0.0);
  require(pos_zero == neg_zero, "-0.0 must canonicalize identically to +0.0");

  const double qnan_std = std::numeric_limits<double>::quiet_NaN();
  const double qnan_neg = -std::numeric_limits<double>::quiet_NaN();
  const double qnan_payload_a = std::bit_cast<double>(std::uint64_t{0x7ff8000000000001ULL});
  const double qnan_payload_b = std::bit_cast<double>(std::uint64_t{0xfff800000000deadULL});
  const double snan_bits = std::bit_cast<double>(std::uint64_t{0x7ff0000000000001ULL});

  const cache::Digest nan_ref = digest_f64(qnan_std);
  require(digest_f64(qnan_neg) == nan_ref, "negative NaN must collapse to canonical quiet NaN");
  require(digest_f64(qnan_payload_a) == nan_ref, "payload NaN A must collapse to canonical quiet NaN");
  require(digest_f64(qnan_payload_b) == nan_ref, "payload NaN B must collapse to canonical quiet NaN");
  require(digest_f64(snan_bits) == nan_ref, "signaling NaN must collapse to canonical quiet NaN");

  const cache::Digest pos_inf = digest_f64(std::numeric_limits<double>::infinity());
  const cache::Digest neg_inf = digest_f64(-std::numeric_limits<double>::infinity());
  require(pos_inf != neg_inf && pos_inf != nan_ref && pos_zero != nan_ref,
          "+inf, -inf, NaN, and 0.0 must remain distinct");
}

void test_hash_bulk_boundaries() {
  Sha256 noop;
  cache::hash_bulk(noop, nullptr, 0);
  require(noop.digest() == Sha256::bytes("", 0), "0-byte hash_bulk must be a no-op");

  bool threw = false;
  try {
    Sha256 bad;
    cache::hash_bulk(bad, nullptr, 16);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "non-zero hash_bulk with null pointer must throw");

  const std::size_t thresh = cache::k_bulk_parallel_threshold_bytes;
  auto buf = make_bytes(thresh + 1, 9);

  auto seq_bulk_ref = [](const std::byte* data, std::size_t len) -> cache::Digest {
    Sha256 out;
    if (len < cache::k_bulk_parallel_threshold_bytes) {
      out.update(data, len);
      return out.digest();
    }
    constexpr std::size_t k_shards = 8;
    const std::size_t stride = (len + k_shards - 1u) / k_shards;
    out.update_val(static_cast<std::uint64_t>(len));
    for (std::size_t t = 0; t < k_shards; ++t) {
      const std::size_t off = std::min(len, t * stride);
      const std::size_t part_len = std::min(stride, len - off);
      out.update_val(Sha256::bytes(data + off, part_len));
    }
    return out.digest();
  };

  for (const std::size_t len : {std::size_t{0}, thresh - 1u, thresh, thresh + 1u}) {
    Sha256 got;
    cache::hash_bulk(got, buf.data(), len);
    const cache::Digest d_got = got.digest();
    const cache::Digest d_ref = seq_bulk_ref(buf.data(), len);
    require(d_got == d_ref, "hash_bulk must match sequential reference at boundary len=" + std::to_string(len));
    if (len > 0) {
      for (const std::size_t pos : {std::size_t{0}, len / 2, len - 1u}) {
        buf[pos] ^= std::byte{0x80};
        Sha256 mut;
        cache::hash_bulk(mut, buf.data(), len);
        require(mut.digest() != d_got, "hash_bulk must detect 1-bit flip at boundary");
        buf[pos] ^= std::byte{0x80};
      }
    }
  }
}

void test_hash_file_identity(const fs::path& root) {
  const cache::Digest d_empty_path = file_identity_digest({});
  const cache::Digest d_missing = file_identity_digest(root / "does_not_exist.bin");
  require(d_empty_path != d_missing, "empty path and named missing path must differ");
  require(d_missing == file_identity_digest(root / "does_not_exist.bin"), "missing path hash must be deterministic");

  const fs::path zero_file = root / "empty.bin";
  write_raw(zero_file, nullptr, 0);
  const cache::Digest d_zero = file_identity_digest(zero_file);
  require(d_zero != d_missing && d_zero != d_empty_path, "existing 0-byte file must differ from missing");

  const fs::path reg_file = root / "weights.bin";
  auto reg_bytes = make_bytes(8192, 5);
  write_raw(reg_file, reg_bytes.data(), reg_bytes.size());
  const auto saved_mtime = fs::last_write_time(reg_file);
  const cache::Digest d_reg_before = file_identity_digest(reg_file);

  reg_bytes[4097] ^= std::byte{0x40};
  write_raw(reg_file, reg_bytes.data(), reg_bytes.size());
  fs::last_write_time(reg_file, saved_mtime);
  const cache::Digest d_reg_after = file_identity_digest(reg_file);
  require(d_reg_after != d_reg_before, "same-size in-place edit with identical mtime must invalidate digest");

  const fs::path utf8_file = root / parse::path_from_utf8("caf\xC3\xA9_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E.bin");
  write_text(utf8_file, "utf8-payload-v1");
  const cache::Digest d_utf8_v1 = file_identity_digest(utf8_file);
  write_text(utf8_file, "utf8-payload-v2");
  const cache::Digest d_utf8_v2 = file_identity_digest(utf8_file);
  require(d_utf8_v1 != d_utf8_v2, "non-ASCII UTF-8 file must hash cleanly and detect edits");

  auto flip_sparse_at = [](const fs::path& file_path, std::size_t offset, const cache::Digest& base,
                           const char* label) {
    const std::size_t aligned_off = offset & ~std::size_t{4095};
    const std::size_t in_page = offset - aligned_off;
    std::vector<std::byte> page(4096, std::byte{0});
    {
      const os::MappedFile mapped(file_path);
      std::memcpy(page.data(), mapped.data() + aligned_off, page.size());
    }
    page[in_page] ^= std::byte{0x5a};
    std::fstream rw(file_path, std::ios::binary | std::ios::in | std::ios::out);
    require(rw.is_open(), std::string("cannot open sparse file for ") + label);
    rw.seekp(static_cast<std::streamoff>(aligned_off), std::ios::beg);
    rw.write(reinterpret_cast<const char*>(page.data()), static_cast<std::streamsize>(page.size()));
    rw.flush();
    require(bool(rw), std::string("write failed for ") + label);
    rw.close();
    const cache::Digest d_mut = file_identity_digest(file_path);
    require(d_mut != base, std::string("file identity must detect edit at ") + label);
    page[in_page] ^= std::byte{0x5a};
    std::fstream restore(file_path, std::ios::binary | std::ios::in | std::ios::out);
    restore.seekp(static_cast<std::streamoff>(aligned_off), std::ios::beg);
    restore.write(reinterpret_cast<const char*>(page.data()), static_cast<std::streamsize>(page.size()));
    restore.close();
    require(file_identity_digest(file_path) == base, "restoring file must restore exact digest");
  };

  // Exact 64 MiB boundary (<= 64 MiB): full content hash catches interior byte between probe offsets.
  const fs::path boundary_file = root / "exact_64mib.safetensors";
  constexpr std::size_t k_exact_64m = cache::k_full_file_hash_max_bytes;
  {
    os::DirectWriter writer(boundary_file, k_exact_64m, /*allow_sparse=*/true);
    const std::array<std::uint8_t, 4096> seed_page{};
    writer.write_at(0, seed_page.data(), seed_page.size());
    writer.close();
  }
  const cache::Digest d_64m_base = file_identity_digest(boundary_file);
  flip_sparse_at(boundary_file, (std::size_t{32} << 20) + 123, d_64m_base, "exact 64 MiB midpoint");

  // > 64 MiB boundary (64 MiB + 4096): probed head/tail/interior path catches edits at all probe regions.
  const fs::path big_file = root / "large_ckpt.safetensors";
  constexpr std::size_t k_big_size = cache::k_full_file_hash_max_bytes + 4096;
  constexpr std::size_t k_edge = std::size_t{64} << 10;
  constexpr std::size_t k_probe = std::size_t{16} << 10;
  const std::size_t interior_step = (k_big_size - 2u * k_edge - k_probe) / 5u;
  const std::size_t probe2_offset = k_edge + interior_step * 2u;
  {
    os::DirectWriter writer(big_file, k_big_size, /*allow_sparse=*/true);
    const std::array<std::uint8_t, 4096> seed_page{};
    writer.write_at(0, seed_page.data(), seed_page.size());
    writer.close();
  }
  const cache::Digest d_big_base = file_identity_digest(big_file);
  require(d_big_base != d_64m_base, "64 MiB and 64 MiB + 4096 files must differ");
  flip_sparse_at(big_file, 123, d_big_base, "head");
  flip_sparse_at(big_file, probe2_offset + 512, d_big_base, "interior probe");
  flip_sparse_at(big_file, k_big_size - 77, d_big_base, "tail");

  const fs::path ckpt_dir = root / "sharded_magi2";
  fs::create_directories(ckpt_dir / "nested_subdir");
  write_text(ckpt_dir / "config.json", "{\"hidden\":3072,\"layers\":28}");
  write_text(ckpt_dir / "model.safetensors.index.json", "{\"weight_map\":{\"a\":\"shard-01.safetensors\"}}");
  write_raw(ckpt_dir / "shard-01.safetensors", make_bytes(1024, 1).data(), 1024);
  write_raw(ckpt_dir / "shard-02.safetensors", make_bytes(2048, 2).data(), 2048);

  const cache::Digest d_dir_base = file_identity_digest(ckpt_dir);
  require(d_dir_base == file_identity_digest(ckpt_dir), "directory identity must be deterministic");

  write_text(ckpt_dir / "config.json", "{\"hidden\":3072,\"layers\":29}");
  require(file_identity_digest(ckpt_dir) != d_dir_base, "in-place config.json edit must invalidate dir digest");
  write_text(ckpt_dir / "config.json", "{\"hidden\":3072,\"layers\":28}");
  require(file_identity_digest(ckpt_dir) == d_dir_base, "restored config.json must restore dir digest");

  write_raw(ckpt_dir / "shard-02.safetensors", make_bytes(2052, 2).data(), 2052);
  require(file_identity_digest(ckpt_dir) != d_dir_base, "shard size change must invalidate dir digest");
}

void test_blob_store_integrity_and_limits(const fs::path& root) {
  require(BlobStore::is_transient_sharing_error("foo.tmp: MoveFileExW failed (win32 error 32)"),
          "Windows ERROR_SHARING_VIOLATION (32) must classify as transient");
  require(BlobStore::is_transient_sharing_error("foo.tmp: MoveFileExW failed (win32 error 33)"),
          "Windows ERROR_LOCK_VIOLATION (33) must classify as transient");
  const std::string busy_msg = std::make_error_code(std::errc::device_or_resource_busy).message();
  require(BlobStore::is_transient_sharing_error("rename failed: " + busy_msg),
          "POSIX EBUSY must classify as transient");
  require(!BlobStore::is_transient_sharing_error("rename failed: Permission denied"),
          "Permission denied must NOT classify as transient");
  require(!BlobStore::is_transient_sharing_error("write failed: No space left on device"),
          "ENOSPC must NOT classify as transient");

  const fs::path dir = root / "blob_hardened";
  const BlobStore store(dir, 5, BlobStore::k_default_cap_bytes, 16 * 1024);
  const std::string key = key_for("payload_sha_test");
  const auto payload = make_bytes(4096 + 19, 11);
  const fs::path entry = store.entry_path(key);

  store.store(key, payload);
  std::vector<std::byte> loaded;
  require(store.load(key, loaded) && loaded == payload, "round-trip payload must match bit-exact");

  const std::vector<std::byte> raw = read_raw(entry);
  require(raw.size() == BlobStore::k_header_bytes + payload.size(), "envelope must be 84 + payload bytes");

  {
    std::vector<std::byte> flipped = raw;
    flipped[BlobStore::k_header_bytes + 123] ^= std::byte{0x04};
    write_raw(entry, flipped.data(), flipped.size());
    std::vector<std::byte> out;
    require(!store.load(key, out) && out.empty(), "payload bit-flip must fail SHA-256 check");
    require(!fs::exists(entry), "bit-flipped blob must be unlinked on load");
  }

  {
    std::vector<std::byte> bad_sha = raw;
    bad_sha[52 + 7] ^= std::byte{0x10};
    write_raw(entry, bad_sha.data(), bad_sha.size());
    std::vector<std::byte> out;
    require(!store.load(key, out) && out.empty(), "header SHA bit-flip must fail load");
    require(!fs::exists(entry), "header SHA mismatch must unlink entry");
  }

  {
    std::vector<std::byte> giant_hdr = raw;
    const std::uint64_t giant_bytes = std::uint64_t{1} << 40;
    std::memcpy(giant_hdr.data() + 44, &giant_bytes, sizeof(giant_bytes));
    write_raw(entry, giant_hdr.data(), giant_hdr.size());
    std::vector<std::byte> out;
    require(!store.load(key, out) && out.empty(), "oversized corrupt header must fail closed without OOM");
    require(!fs::exists(entry), "oversized corrupt header must be unlinked");
  }

  store.store(key, payload);
  {
    const BlobStore small_cap_reader(dir, 5, BlobStore::k_default_cap_bytes, 1024);
    std::vector<std::byte> out;
    require(!small_cap_reader.load(key, out) && out.empty(),
            "blob exceeding configured max_blob_bytes must be rejected");
  }

  {
    const std::string over_key = key_for("too_large");
    const auto over_payload = make_bytes(20 * 1024, 3);
    store.store(over_key, over_payload);
    require(!fs::exists(store.entry_path(over_key)), "oversized store payload must not write to disk");
  }
}

void test_blob_fuzz_corpus_host(const fs::path& root) {
  const fs::path corpus_dir = fs::path(TELA_FUZZ_CORPUS_DIR) / "refmod_blob";
  require(fs::is_directory(corpus_dir), "missing refmod_blob fuzz corpus directory");
  const BlobStore store(root / "fuzz_replay", 1u);
  const std::string key = "000000000000000000000000000000000000000000000000deadbeef00000001";
  std::size_t blob_seeds = 0;
  for (const auto& entry : fs::directory_iterator(corpus_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".blob") continue;
    ++blob_seeds;
    const fs::path dst = store.entry_path(key);
    fs::create_directories(dst.parent_path());
    fs::copy_file(entry.path(), dst, fs::copy_options::overwrite_existing);
    std::vector<std::byte> out;
    const bool ok = store.load(key, out);
    require(!ok && out.empty(), "corrupt fuzz blob seed must fail closed: " + parse::utf8_from_path(entry.path().filename()));
    require(!fs::exists(dst), "corrupt fuzz blob seed must be auto-evicted: " + parse::utf8_from_path(entry.path().filename()));
  }
  require(blob_seeds >= 6, "expected both legacy and v2 corrupt .blob fuzz seeds");
}

void test_blob_store_concurrent_tsan(const fs::path& root) {
  const fs::path dir = root / "blob_concurrent";
  const std::array<std::string, 4> keys = {key_for("t0"), key_for("t1"), key_for("t2"), key_for("t3")};
  const std::array<std::vector<std::byte>, 2> variants = {make_bytes(2048, 17), make_bytes(2048, 41)};
  const BlobStore store(dir, 9, (BlobStore::k_header_bytes + 2048) * 3, 64 * 1024);

  constexpr int k_threads = 8;
  constexpr int k_iters = 40;
  std::atomic<int> errors{0};
  {
    std::barrier start_bar(k_threads);
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      threads.emplace_back([&, t] {
        try {
          start_bar.arrive_and_wait();
          std::vector<std::byte> out;
          for (int i = 0; i < k_iters; ++i) {
            const std::string& key = keys[static_cast<std::size_t>(t + i) % keys.size()];
            const auto& want = variants[static_cast<std::size_t>(t + i) & 1u];
            store.store(key, want);
            if (store.load(key, out)) {
              if (out != variants[0] && out != variants[1]) {
                errors.fetch_add(1, std::memory_order_relaxed);
              }
            }
          }
        } catch (...) {
          errors.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (std::thread& th : threads) th.join();
  }
  require(errors.load() == 0, "concurrent 8-thread store/load/evict must observe zero torn bytes or exceptions");

  // Barrier-synchronized concurrent corrupt-blob lock-upgrade across 8 threads.
  const std::string corrupt_key = key_for("concurrent_corrupt_upgrade");
  store.store(corrupt_key, variants[0]);
  const fs::path corrupt_path = store.entry_path(corrupt_key);
  const std::vector<std::byte> valid_raw = read_raw(corrupt_path);
  std::vector<std::byte> flipped = valid_raw;
  flipped[BlobStore::k_header_bytes + 17] ^= std::byte{0x20};
  write_raw(corrupt_path, flipped.data(), flipped.size());

  std::atomic<int> corrupt_hits{0};
  {
    std::barrier upgrade_bar(k_threads);
    std::vector<std::thread> readers;
    readers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      readers.emplace_back([&] {
        upgrade_bar.arrive_and_wait();
        std::vector<std::byte> out;
        if (store.load(corrupt_key, out)) corrupt_hits.fetch_add(1, std::memory_order_relaxed);
      });
    }
    for (std::thread& th : readers) th.join();
  }
  require(corrupt_hits.load() == 0, "corrupt entry must never hit under concurrent lock-upgrade");
  require(!fs::exists(corrupt_path), "corrupt entry must be unlinked after concurrent lock-upgrade");

  // Barrier-synchronized TOCTOU race: 7 readers hitting a corrupt blob while 1 writer stores a fresh valid blob.
  constexpr int k_toctou_rounds = 20;
  const std::string race_key = key_for("toctou_corrupt_vs_store");
  const fs::path race_path = store.entry_path(race_key);
  store.store(race_key, variants[0]);
  const std::vector<std::byte> race_good_raw = read_raw(race_path);
  std::vector<std::byte> race_bad_raw = race_good_raw;
  race_bad_raw[BlobStore::k_header_bytes + 31] ^= std::byte{0x01};

  for (int round = 0; round < k_toctou_rounds; ++round) {
    write_raw(race_path, race_bad_raw.data(), race_bad_raw.size());
    std::barrier race_bar(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      workers.emplace_back([&, t] {
        try {
          race_bar.arrive_and_wait();
          if (t == 0) {
            store.store(race_key, variants[1]);
          } else {
            std::vector<std::byte> out;
            if (store.load(race_key, out) && out != variants[1]) {
              errors.fetch_add(1, std::memory_order_relaxed);
            }
          }
        } catch (...) {
          errors.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (std::thread& th : workers) th.join();
  }
  require(errors.load() == 0, "TOCTOU corrupt-load vs fresh-store race must never observe invalid bytes");
  store.store(race_key, variants[1]);
  std::vector<std::byte> final_out;
  require(store.load(race_key, final_out) && final_out == variants[1],
          "fresh store after TOCTOU rounds must load bit-exact");
}

void test_chief_round1_regressions(const fs::path& root) {
  const fs::path dir = root / "slash_dir";
  fs::create_directories(dir);
  write_text(dir / "config.json", R"({"ok":true})");
  Sha256 d1, d2;
  cache::hash_file_identity(d1, dir);
  cache::hash_file_identity(d2, dir / "");
  require(d1.digest() == d2.digest(), "hash_file_identity must normalize trailing slash on directories");

#ifndef _WIN32
  const fs::path no_read = root / "unreadable_dir";
  fs::create_directories(no_read);
  fs::permissions(no_read, fs::perms::none, fs::perm_options::replace);
  bool threw_unreadable = false;
  try {
    Sha256 du;
    cache::hash_file_identity(du, no_read);
  } catch (const std::runtime_error&) {
    threw_unreadable = true;
  }
  fs::permissions(no_read, fs::perms::owner_all, fs::perm_options::replace);
  if (geteuid() != 0) {
    require(threw_unreadable, "unreadable directory must fail closed instead of colliding with empty directory");
  }
#endif

  require(BlobStore::is_transient_sharing_error("os::atomic_replace failed (win32 error 32)"),
          "win32 error 32 must be transient");
  require(BlobStore::is_transient_sharing_error("os::atomic_replace failed (win32 error 33)"),
          "win32 error 33 must be transient");
  require(!BlobStore::is_transient_sharing_error("os::atomic_replace failed (win32 error 320)"),
          "win32 error 320 must NOT false-match win32 error 32");
  require(!BlobStore::is_transient_sharing_error("os::atomic_replace failed (win32 error 331)"),
          "win32 error 331 must NOT false-match win32 error 33");

  const BlobStore store(root / "dirty_out_store", 1, std::size_t{4} << 20);
  const std::string k_hit = Sha256::hex_of(Sha256::bytes("k_hit", 5));
  const std::string k_miss = Sha256::hex_of(Sha256::bytes("k_miss", 6));
  const std::vector<std::byte> payload = {std::byte{0x41}, std::byte{0x42}, std::byte{0x43}};
  store.store(k_hit, payload);
  std::vector<std::byte> out;
  require(store.load(k_hit, out) && out == payload, "pre-condition load hit");
  require(!store.load(k_miss, out) && out.empty(), "BlobStore::load miss must clear caller out vector");

  {
    const fs::path budget_dir = root / "disk_budget_store";
    fs::create_directories(budget_dir);
    const BlobStore bstore(budget_dir, 1, std::size_t{4} << 20);
    const admission::Ledger::Budget tight(
        cuda::memory_ledger(),
        {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::disk, 0}, 0, std::size_t{16}}});
    const std::string k_cap = Sha256::hex_of(Sha256::bytes("k_cap", 5));
    bstore.store(k_cap, payload);
    std::vector<std::byte> cap_out;
    require(!bstore.load(k_cap, cap_out) && cap_out.empty(), "tight disk ledger cap must skip store cleanly");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "disk ledger must stay healthy after tight-cap skip");
  }
}

}  // namespace

int main() {
  return check::run("common_cache", [] {
    const ScratchDir tmp("common_cache");
    test_sha256_extensions();
    test_piece_track();
    test_hash_f64_canonicalization();
    test_hash_bulk_boundaries();
    test_hash_file_identity(tmp.dir);
    test_blob_store_integrity_and_limits(tmp.dir);
    test_blob_fuzz_corpus_host(tmp.dir);
    test_blob_store_concurrent_tsan(tmp.dir);
    test_chief_round1_regressions(tmp.dir);
  });
}

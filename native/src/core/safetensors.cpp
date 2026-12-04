#include "core/safetensors.h"

#include "core/check.h"
#include "core/os.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <io.h>
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace h3 {
namespace {

struct DtypeInfo {
  Dtype dtype;
  const char* name;
  std::size_t size;
};
constexpr std::array<DtypeInfo, 9> kDtypes = {{
    {Dtype::f32, "F32", 4},
    {Dtype::f16, "F16", 2},
    {Dtype::bf16, "BF16", 2},
    {Dtype::i8, "I8", 1},
    {Dtype::u8, "U8", 1},
    {Dtype::i32, "I32", 4},
    {Dtype::i64, "I64", 8},
    {Dtype::f64, "F64", 8},
    {Dtype::f8_e4m3, "F8_E4M3", 1},
}};

const DtypeInfo& info(Dtype dtype) { return kDtypes[static_cast<std::size_t>(dtype)]; }

[[noreturn]] void fail(const std::filesystem::path& file, const std::string& message) {
  throw std::runtime_error(file.string() + ": " + message);
}

bool byte_size_checked(const std::vector<std::int64_t>& shape, std::size_t elem_bytes, std::size_t& out) {
  std::size_t bytes = elem_bytes;
  for (std::int64_t dim : shape) {
    if (dim < 0) return false;
    const auto u = static_cast<std::size_t>(dim);
    if (u != 0 && bytes > std::size_t(-1) / u) return false;
    bytes *= u;
  }
  out = bytes;
  return true;
}

const TensorView& require_elems(const Safetensors& file, std::string_view name, std::size_t count,
                                std::size_t elem_bytes) {
  const TensorView& v = file.at(name);
  if (v.bytes != count * elem_bytes)
    throw std::runtime_error(std::string(name) + ": got " + std::to_string(v.bytes) + " bytes, expected " +
                             std::to_string(count * elem_bytes));
  return v;
}

}

Safetensors::Safetensors(const std::filesystem::path& file) : file_(file), map_(file) {
  if (map_.size() < 8) fail(file, "not a safetensors file (shorter than the 8-byte header length)");
  const std::size_t map_bytes = map_.size();
  const std::byte* bytes = map_.data();
  std::uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, bytes, 8);
  if (header_bytes > map_bytes - 8)
    fail(file, "header length " + std::to_string(header_bytes) + " runs past the file");
  const std::byte* data = bytes + 8 + header_bytes;
  const std::size_t data_bytes = map_bytes - 8 - static_cast<std::size_t>(header_bytes);

  const auto header = nlohmann::ordered_json::parse(reinterpret_cast<const char*>(bytes + 8),
                                                    reinterpret_cast<const char*>(data), nullptr, false);
  if (!header.is_object()) fail(file, "malformed header");
  for (const auto& [name, entry] : header.items()) {
    if (name == "__metadata__") {
      if (entry.is_object()) {
        for (const auto& [k, v] : entry.items()) {
          if (v.is_string()) metadata_.emplace(k, v.get<std::string>());
          else if (v.is_number() || v.is_boolean()) metadata_.emplace(k, v.dump());
        }
      }
      continue;
    }
    const std::string who = "tensor " + name + ": ";
    if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") || !entry.contains("data_offsets") ||
        !entry["dtype"].is_string() || !entry["shape"].is_array() || !entry["data_offsets"].is_array() ||
        entry["data_offsets"].size() != 2)
      fail(file, who + "malformed entry");

    const std::string dtype_str = entry["dtype"];
    const auto found =
        std::find_if(kDtypes.begin(), kDtypes.end(), [&](const DtypeInfo& d) { return dtype_str == d.name; });
    if (found == kDtypes.end()) fail(file, who + "unsupported dtype " + dtype_str);

    TensorView view{.dtype = found->dtype};
    for (const auto& dim : entry["shape"]) {
      if (!dim.is_number_unsigned()) fail(file, who + "malformed shape");
      view.shape.push_back(dim.get<std::int64_t>());
    }
    const auto& offsets = entry["data_offsets"];
    if (!offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned()) fail(file, who + "malformed data_offsets");
    const std::size_t begin = offsets[0], end = offsets[1];
    if (begin > end || end > data_bytes) fail(file, who + "data_offsets run past the file");
    view.bytes = end - begin;
    std::size_t expected_bytes = 0;
    if (!byte_size_checked(view.shape, found->size, expected_bytes) || view.bytes != expected_bytes)
      fail(file, who + "data_offsets disagree with shape and dtype");
    view.data = data + begin;

    names_.push_back(name);
    tensors_.emplace(name, std::move(view));
  }
}

Safetensors::~Safetensors() = default;

Safetensors::Safetensors(Safetensors&& other) noexcept = default;

const char* dtype_name(Dtype dtype) { return info(dtype).name; }

bool Safetensors::has(std::string_view name) const {
  return tensors_.find(std::string(name)) != tensors_.end();
}

const TensorView& Safetensors::at(std::string_view name) const {
  const auto found = tensors_.find(std::string(name));
  if (found == tensors_.end()) fail(file_, "no tensor " + std::string(name));
  return found->second;
}

ByteSource Safetensors::slice(const TensorView& v) const noexcept { return slice_from_ptr(v.data, v.bytes); }

ByteSource Safetensors::slice_from_ptr(const void* ptr, std::size_t bytes) const noexcept {
  ByteSource src{static_cast<const std::byte*>(ptr), bytes, nullptr, 0};
  if (const auto off = map_.offset_of(ptr, bytes)) {
    src.file = &map_;
    src.offset_bytes = *off;
  }
  return src;
}

void Safetensors::advise_dontneed(const std::byte* data, std::size_t bytes) const noexcept {
  if (map_.empty()) return;
  if (!data) {
    map_.advise_dontneed();
    return;
  }
  if (const auto off = map_.offset_of(data, bytes)) map_.advise_dontneed(*off, bytes);
}

struct Checkpoint::ShardCache {
  std::mutex mu;
  std::unordered_map<std::string, std::unique_ptr<Safetensors>> map;
};

Checkpoint::Checkpoint(const std::filesystem::path& path) : path_(path), shards_(std::make_unique<ShardCache>()) {
  if (path.extension() == ".json") {
    std::ifstream in(path);
    if (!in) fail(path, "cannot open shard index");
    const auto doc = nlohmann::ordered_json::parse(in, nullptr, false);
    if (!doc.is_object() || !doc.contains("weight_map") || !doc["weight_map"].is_object())
      fail(path, "malformed safetensors index.json");
    base_dir_ = path.parent_path();
    for (const auto& [name, shard] : doc["weight_map"].items()) {
      if (!shard.is_string() || shard.get_ref<const std::string&>().empty())
        fail(path, "malformed shard entry for " + name);
      names_.push_back(name);
      weight_map_.emplace(name, shard.get<std::string>());
    }
  } else {
    single_ = std::make_unique<Safetensors>(path);
    names_ = single_->names();
  }
}

Checkpoint::~Checkpoint() = default;
Checkpoint::Checkpoint(Checkpoint&& other) noexcept = default;
Checkpoint& Checkpoint::operator=(Checkpoint&& other) noexcept = default;

bool Checkpoint::has(std::string_view name) const {
  return single_ ? single_->has(name) : (weight_map_.find(std::string(name)) != weight_map_.end());
}

const Safetensors& Checkpoint::open_shard(const std::string& filename) const {
  {
    std::lock_guard<std::mutex> lock(shards_->mu);
    if (const auto it = shards_->map.find(filename); it != shards_->map.end()) return *it->second;
  }
  auto st = std::make_unique<Safetensors>(base_dir_ / filename);
  std::lock_guard<std::mutex> lock(shards_->mu);
  auto [it, inserted] = shards_->map.emplace(filename, std::move(st));
  return *it->second;
}

const Safetensors& Checkpoint::shard_of(std::string_view name) const {
  if (single_) return *single_;
  const auto it = weight_map_.find(std::string(name));
  if (it == weight_map_.end()) fail(path_, "no tensor " + std::string(name));
  return open_shard(it->second);
}

const TensorView& Checkpoint::at(std::string_view name) const { return shard_of(name).at(name); }

ByteSource Checkpoint::slice(std::string_view name) const {
  const Safetensors& shard = shard_of(name);
  return shard.slice(shard.at(name));
}

void write_safetensors(const std::filesystem::path& file, std::span<const std::pair<std::string, TensorView>> tensors,
                       std::span<const std::pair<std::string, std::string>> metadata) {
  std::vector<const std::pair<std::string, TensorView>*> order;
  for (const auto& tensor : tensors) order.push_back(&tensor);
  std::stable_sort(order.begin(), order.end(),
                   [](auto* a, auto* b) { return info(a->second.dtype).size > info(b->second.dtype).size; });

  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  if (!metadata.empty()) {
    nlohmann::ordered_json meta = nlohmann::ordered_json::object();
    for (const auto& [k, v] : metadata) meta[k] = v;
    header["__metadata__"] = std::move(meta);
  }
  std::size_t offset = 0;
  for (const auto* tensor : order) {
    const auto& [name, view] = *tensor;
    std::size_t expected_bytes = 0;
    if (!byte_size_checked(view.shape, info(view.dtype).size, expected_bytes) || view.bytes != expected_bytes)
      fail(file, "tensor " + name + ": bytes disagree with shape and dtype");
    header[name] = {{"dtype", info(view.dtype).name}, {"shape", view.shape}, {"data_offsets", {offset, offset + view.bytes}}};
    offset += view.bytes;
  }
  std::string text = header.dump();
  text.resize((text.size() + 7) / 8 * 8, ' ');

  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  const std::uint64_t header_bytes = text.size();
  out.write(reinterpret_cast<const char*>(&header_bytes), 8);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  for (const auto* tensor : order)
    out.write(reinterpret_cast<const char*>(tensor->second.data), static_cast<std::streamsize>(tensor->second.bytes));
  out.close();
  if (!out) fail(file, "cannot write");
}

namespace {

std::atomic<std::uint64_t> g_stream_writer_seq{0};

void sync_file(std::FILE* fp, const std::filesystem::path& path) {
#ifdef _WIN32
  const int fd = ::_fileno(fp);
  if (fd < 0 || ::_commit(fd) != 0) fail(path, "_commit failed");
#else
  const int fd = ::fileno(fp);
  if (fd < 0 || ::fsync(fd) != 0) fail(path, "fsync failed");
#endif
}

void publish_atomic(const std::filesystem::path& tmp_path, const std::filesystem::path& final_path) {
#ifdef _WIN32
  if (::MoveFileExW(tmp_path.c_str(), final_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return;
  const DWORD err = ::GetLastError();
  std::error_code ec;
  const bool race_err = err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION || err == ERROR_ALREADY_EXISTS;
  if (race_err && std::filesystem::is_regular_file(final_path, ec) && std::filesystem::file_size(final_path, ec) >= 8 &&
      !ec) {
    std::filesystem::remove(tmp_path, ec);
    return;
  }
  fail(tmp_path, "MoveFileExW failed (error " + std::to_string(err) + ")");
#else
  std::error_code ec;
  std::filesystem::rename(tmp_path, final_path, ec);
  if (ec) fail(tmp_path, "rename failed: " + ec.message());
#endif
}

}

SafetensorsStreamWriter::SafetensorsStreamWriter(const std::filesystem::path& final_path,
                                                 std::span<const TensorSpec> specs,
                                                 std::span<const std::pair<std::string, std::string>> metadata)
    : final_path_(final_path) {
  if (!final_path_.parent_path().empty()) std::filesystem::create_directories(final_path_.parent_path());
  const std::uint64_t seq = g_stream_writer_seq.fetch_add(1, std::memory_order_relaxed) + 1;
  tmp_path_ = final_path_;
  tmp_path_ += ".tmp." + std::to_string(os::process_id()) + "." + std::to_string(seq);

  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  if (!metadata.empty()) {
    nlohmann::ordered_json meta = nlohmann::ordered_json::object();
    for (const auto& [k, v] : metadata) meta[k] = v;
    header["__metadata__"] = std::move(meta);
  }
  std::uint64_t off = 0;
  for (const TensorSpec& s : specs) {
    header[s.name] = {{"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {off, off + s.bytes}}};
    off += s.bytes;
  }
  expected_bytes_ = off;
  std::string text = header.dump();
  text.resize((text.size() + 7) / 8 * 8, ' ');

  try {
    fp_ = std::fopen(tmp_path_.string().c_str(), "wb");
    if (!fp_) fail(tmp_path_, "cannot open for write");
    io_buf_.resize(4ull << 20);
    std::setvbuf(fp_, io_buf_.data(), _IOFBF, io_buf_.size());
    const std::uint64_t hdr_len = text.size();
    if (std::fwrite(&hdr_len, 8, 1, fp_) != 1 || std::fwrite(text.data(), 1, text.size(), fp_) != text.size())
      fail(tmp_path_, "failed writing header");
  } catch (...) {
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
    throw;
  }
}

SafetensorsStreamWriter::~SafetensorsStreamWriter() {
  if (fp_) std::fclose(fp_);
  if (!finished_ && !tmp_path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
  }
}

void SafetensorsStreamWriter::write_host(const void* data, std::size_t bytes) {
  if (bytes == 0) return;
  if (std::fwrite(data, 1, bytes, fp_) != bytes) fail(tmp_path_, "write failed");
  bytes_written_ += bytes;
}

void SafetensorsStreamWriter::write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (dev_stage_.size() < bytes) dev_stage_.resize(bytes);
  CUDA_CHECK(cudaMemcpyAsync(dev_stage_.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  write_host(dev_stage_.data(), bytes);
}

void SafetensorsStreamWriter::finish() {
  if (finished_) return;
  if (bytes_written_ != expected_bytes_) {
    fail(tmp_path_, "byte count mismatch (wrote " + std::to_string(bytes_written_) + ", expected " +
                        std::to_string(expected_bytes_) + ")");
  }
  if (std::fflush(fp_) != 0) fail(tmp_path_, "fflush failed");
  sync_file(fp_, tmp_path_);
  if (std::fclose(fp_) != 0) {
    fp_ = nullptr;
    fail(tmp_path_, "fclose failed");
  }
  fp_ = nullptr;
  publish_atomic(tmp_path_, final_path_);
  finished_ = true;
}

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == Dtype::f32) {
    require_elems(file, name, count, 4);
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __half*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __half2float(src[i]);
  } else if (v.dtype == Dtype::bf16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __bfloat162float(src[i]);
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for float read");
  }
}

void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == Dtype::f16) {
    require_elems(file, name, count, 2);
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    require_elems(file, name, count, 4);
    const auto* src = reinterpret_cast<const float*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2half_rn(src[i]);
  } else if (v.dtype == Dtype::bf16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2half_rn(__bfloat162float(src[i]));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for fp16 read");
  }
}

void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == Dtype::bf16) {
    require_elems(file, name, count, 2);
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    require_elems(file, name, count, 4);
    const auto* src = reinterpret_cast<const float*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(src[i]);
  } else if (v.dtype == Dtype::f16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __half*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for bf16 read");
  }
}

void read_into(const Safetensors& file, std::string_view name, std::int8_t* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype != Dtype::i8) throw std::runtime_error(std::string(name) + ": expected I8 tensor");
  require_elems(file, name, count, 1);
  std::memcpy(dst, v.data, v.bytes);
}

namespace {
std::string format_shape(std::span<const std::int64_t> shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += ']';
  return out;
}

bool same_shape(const std::vector<std::int64_t>& a, std::span<const std::int64_t> b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}
}

const TensorView& expect_tensor(const Safetensors& file, std::string_view name, Dtype dtype,
                                std::span<const std::int64_t> shape) {
  const TensorView& view = file.at(name);
  if (view.dtype != dtype)
    throw std::runtime_error(file.path().string() + ": " + std::string(name) + " has dtype " +
                             dtype_name(view.dtype) + ", expected " + dtype_name(dtype));
  if (!same_shape(view.shape, shape))
    throw std::runtime_error(file.path().string() + ": " + std::string(name) + " has shape " +
                             format_shape(view.shape) + ", expected " + format_shape(shape));
  return view;
}

const TensorView& expect_float(const Safetensors& file, std::string_view name,
                               std::span<const std::int64_t> shape) {
  const TensorView& view = file.at(name);
  if (view.dtype != Dtype::f32 && view.dtype != Dtype::bf16 && view.dtype != Dtype::f16)
    throw std::runtime_error(file.path().string() + ": " + std::string(name) + " has non-float dtype " +
                             dtype_name(view.dtype));
  if (!same_shape(view.shape, shape))
    throw std::runtime_error(file.path().string() + ": " + std::string(name) + " has shape " +
                             format_shape(view.shape) + ", expected " + format_shape(shape));
  return view;
}

}

#pragma once

#include "core/os.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3 {

enum class Dtype : std::uint8_t { f32, f16, bf16, i8, u8, i32, i64, f64, f8_e4m3 };
const char* dtype_name(Dtype dtype);

struct TensorView {
  Dtype dtype;
  std::vector<std::int64_t> shape;
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
};

class Safetensors {
 public:
  explicit Safetensors(const std::filesystem::path& file);
  ~Safetensors();
  Safetensors(const Safetensors&) = delete;
  Safetensors& operator=(const Safetensors&) = delete;
  Safetensors(Safetensors&& other) noexcept;

  bool has(std::string_view name) const;
  const TensorView& at(std::string_view name) const;
  const os::MappedFile& mapped() const noexcept { return map_; }
  ByteSource slice(const TensorView& v) const noexcept;
  ByteSource slice(const void* ptr, std::size_t bytes) const noexcept;
  const std::filesystem::path& path() const noexcept { return file_; }
  const std::vector<std::string>& names() const { return names_; }
  const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }
  void advise_dontneed(const std::byte* data = nullptr, std::size_t bytes = 0) const noexcept;

 private:
  std::filesystem::path file_;
  os::MappedFile map_;
  std::vector<std::string> names_;
  std::unordered_map<std::string, TensorView> tensors_;
  std::unordered_map<std::string, std::string> metadata_;
};

class Checkpoint {
 public:
  explicit Checkpoint(const std::filesystem::path& path);
  ~Checkpoint();
  Checkpoint(const Checkpoint&) = delete;
  Checkpoint& operator=(const Checkpoint&) = delete;
  Checkpoint(Checkpoint&& other) noexcept;
  Checkpoint& operator=(Checkpoint&& other) noexcept;

  bool has(std::string_view name) const;
  const TensorView& at(std::string_view name) const;
  ByteSource slice(std::string_view name) const;
  const Safetensors& shard_of(std::string_view name) const;
  const std::filesystem::path& path() const noexcept { return path_; }
  const std::vector<std::string>& names() const noexcept { return names_; }

 private:
  const Safetensors& open_shard(const std::string& filename) const;

  std::filesystem::path path_;
  std::filesystem::path base_dir_;
  std::unique_ptr<Safetensors> single_;
  std::vector<std::string> names_;
  struct ShardCache;
  std::unordered_map<std::string, std::string> weight_map_;
  std::unique_ptr<ShardCache> shards_;
};

const TensorView& expect_tensor(const Safetensors& file, std::string_view name, Dtype dtype,
                                std::span<const std::int64_t> shape);
inline const TensorView& expect_tensor(const Safetensors& file, std::string_view name, Dtype dtype,
                                       std::initializer_list<std::int64_t> shape) {
  return expect_tensor(file, name, dtype, std::span<const std::int64_t>(shape.begin(), shape.size()));
}
const TensorView& expect_float(const Safetensors& file, std::string_view name,
                               std::span<const std::int64_t> shape);
inline const TensorView& expect_float(const Safetensors& file, std::string_view name,
                                      std::initializer_list<std::int64_t> shape) {
  return expect_float(file, name, std::span<const std::int64_t>(shape.begin(), shape.size()));
}

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, std::int8_t* dst, std::size_t count);

template <class T>
std::vector<T> read_as(const Safetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
  std::vector<T> out(count);
  read_into(file, name, out.data(), count);
  return out;
}

template <class T>
void queue_or_convert(const Safetensors& file, std::string_view name, std::span<const std::int64_t> shape, T* dst,
                      std::vector<HostCopy>& batch) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>,
                "queue_or_convert: unsupported float type");
  constexpr Dtype target =
      std::is_same_v<T, float> ? Dtype::f32 : (std::is_same_v<T, __half> ? Dtype::f16 : Dtype::bf16);
  const TensorView& v = expect_float(file, name, shape);
  if (v.dtype == target) {
    batch.push_back({dst, file.slice(v)});
  } else {
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
    read_into(file, name, dst, count);
  }
}

template <class T>
void queue_or_convert(const Safetensors& file, std::string_view name, std::initializer_list<std::int64_t> shape, T* dst,
                      std::vector<HostCopy>& batch) {
  queue_or_convert(file, name, std::span<const std::int64_t>(shape.begin(), shape.size()), dst, batch);
}

void write_safetensors(const std::filesystem::path& file, std::span<const std::pair<std::string, TensorView>> tensors,
                       std::span<const std::pair<std::string, std::string>> metadata = {});

struct TensorSpec {
  std::string name;
  const char* dtype = "BF16";
  std::vector<std::int64_t> shape;
  std::uint64_t bytes = 0;
};

class SafetensorsStreamWriter {
 public:
  SafetensorsStreamWriter(const std::filesystem::path& final_path, std::span<const TensorSpec> specs,
                          std::span<const std::pair<std::string, std::string>> metadata = {});
  ~SafetensorsStreamWriter();
  SafetensorsStreamWriter(const SafetensorsStreamWriter&) = delete;
  SafetensorsStreamWriter& operator=(const SafetensorsStreamWriter&) = delete;

  void write_host(const void* data, std::size_t bytes);
  void write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream);
  void finish();

 private:
  std::filesystem::path final_path_, tmp_path_;
  std::FILE* fp_ = nullptr;
  std::vector<char> io_buf_;
  std::vector<std::byte> dev_stage_;
  std::uint64_t expected_bytes_ = 0;
  std::uint64_t bytes_written_ = 0;
  bool finished_ = false;
};

}

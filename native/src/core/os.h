#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace h3::os {

class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  void advise_sequential() const noexcept;
  void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;

 private:
  void close() noexcept;
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

class Process {
 public:
  Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr = false);
  ~Process();
  Process(const Process&) = delete;
  Process& operator=(const Process&) = delete;

  void write_all(const void* data, std::size_t bytes) const;
  std::vector<std::uint8_t> read_all() const;
  int finish();

 private:
  std::string name_;
#ifdef _WIN32
  void* process_ = nullptr;
  void* in_ = nullptr;
  void* out_ = nullptr;
#else
  std::int64_t pid_ = 0;
  int in_ = -1;
  int out_ = -1;
#endif
};

void* alloc_hugepage(std::size_t bytes);
void free_hugepage(void* ptr, std::size_t bytes) noexcept;

std::size_t host_mem_available_bytes() noexcept;
std::size_t host_mem_total_bytes() noexcept;
bool is_tty(int fd) noexcept;
int terminal_cols(int fd) noexcept;
std::filesystem::path executable_dir();
std::filesystem::path home_dir();
std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);
std::uint64_t process_id() noexcept;
bool is_executable(const std::filesystem::path& path) noexcept;

std::FILE* popen_cmd(const char* cmd, const char* mode) noexcept;
int pclose_cmd(std::FILE* pipe) noexcept;

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes);

}

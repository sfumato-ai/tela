#pragma once

#include "core/os.h"
#include "serve/transport.h"

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>

namespace tela::serve {

inline constexpr std::size_t k_stream_chunk_bytes = std::size_t{64} << 10;

struct FileReadOps {
    std::function<std::size_t(os::FileReader&, std::span<std::byte>)> read_some;
    std::function<void()> on_file_closed;
    std::function<void()> on_release;
};

class FileReleaseGuard {
  public:
    FileReleaseGuard() noexcept = default;
    explicit FileReleaseGuard(std::function<void()> fn_in) noexcept : fn_(std::move(fn_in)) {}
    ~FileReleaseGuard() noexcept { run(); }

    FileReleaseGuard(const FileReleaseGuard&) = delete;
    FileReleaseGuard& operator=(const FileReleaseGuard&) = delete;
    FileReleaseGuard(FileReleaseGuard&& other) noexcept : fn_(std::move(other.fn_)) {
        other.fn_ = nullptr;
    }
    FileReleaseGuard& operator=(FileReleaseGuard&& other) noexcept {
        if (this != &other) {
            run();
            fn_ = std::move(other.fn_);
            other.fn_ = nullptr;
        }
        return *this;
    }

  private:
    void run() noexcept {
        if (fn_) {
            try {
                fn_();
            } catch (...) {
            }
            fn_ = nullptr;
        }
    }

    std::function<void()> fn_;
};

struct FileReadState {
    FileReleaseGuard release;
    os::FileReader file;
    TaskPool* io_pool = nullptr;
    std::function<std::size_t(os::FileReader&, std::span<std::byte>)> read_some;
    std::function<void()> on_file_closed;
    std::mutex mu;
    std::array<std::string, 2> bufs;
    std::array<std::size_t, 2> offsets{0, 0};
    int active_slot = 0;
    int ready_count = 0;
    bool cancelled = false;
    bool eof = false;
    bool io_error = false;
    bool read_in_flight = false;
    AsyncResponseHandle handle;

    FileReadState(TaskPool& io_pool_in, os::FileReader file_in, AsyncResponseHandle handle_in,
                  FileReadOps ops_in = {});
    ~FileReadState() noexcept;

    FileReadState(const FileReadState&) = delete;
    FileReadState& operator=(const FileReadState&) = delete;
};

class FileBodyStream final : public ResponseStream {
  public:
    FileBodyStream(TaskPool& io_pool_in, os::FileReader file_in, AsyncResponseHandle handle_in,
                   FileReadOps ops_in = {});
    ~FileBodyStream() noexcept override;

    PumpStatus pump(std::string& out, std::size_t max_bytes) override;
    void on_close() noexcept override;

  private:
    static void kick_read_locked(const std::shared_ptr<FileReadState>& state) noexcept;

    std::shared_ptr<FileReadState> state_;
};

}  // namespace tela::serve

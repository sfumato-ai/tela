#include "serve/protocol.h"

#include <algorithm>
#include <utility>

namespace tela::serve {

FileReadState::FileReadState(TaskPool& io_pool_in, os::FileReader file_in,
                             AsyncResponseHandle handle_in, FileReadOps ops_in)
    : release(std::move(ops_in.on_release)),
      file(std::move(file_in)),
      io_pool(&io_pool_in),
      read_some(std::move(ops_in.read_some)),
      on_file_closed(std::move(ops_in.on_file_closed)),
      handle(std::move(handle_in)) {}

FileReadState::~FileReadState() noexcept {
    // Win32 HANDLE/POSIX fd closes before FileReleaseGuard invokes on_release.
    file.close();
    if (on_file_closed) {
        try {
            on_file_closed();
        } catch (...) {
        }
    }
}

FileBodyStream::FileBodyStream(TaskPool& io_pool_in, os::FileReader file_in,
                               AsyncResponseHandle handle_in, FileReadOps ops_in)
    : state_(std::make_shared<FileReadState>(io_pool_in, std::move(file_in), std::move(handle_in),
                                             std::move(ops_in))) {}

FileBodyStream::~FileBodyStream() noexcept { on_close(); }

void FileBodyStream::kick_read_locked(const std::shared_ptr<FileReadState>& state) noexcept {
    if (!state || state->cancelled || state->eof || state->io_error || state->read_in_flight ||
        state->ready_count >= 2 || state->io_pool == nullptr) {
        return;
    }
    const int fill_slot = (state->active_slot + state->ready_count) & 1;
    state->read_in_flight = true;
    bool submitted = false;
    try {
        submitted = state->io_pool->submit([state, fill_slot]() mutable {
            std::string& slot = state->bufs[static_cast<std::size_t>(fill_slot)];
            slot.resize(k_stream_chunk_bytes);
            std::size_t got = 0;
            bool failed = false;
            try {
                const std::span<std::byte> dst(reinterpret_cast<std::byte*>(slot.data()),
                                               slot.size());
                got = state->read_some ? state->read_some(state->file, dst)
                                       : state->file.read_some(dst);
            } catch (...) {
                failed = true;
            }
            bool should_wake = false;
            {
                std::lock_guard lk(state->mu);
                state->read_in_flight = false;
                if (failed) {
                    slot.clear();
                    state->io_error = true;
                } else if (got == 0) {
                    slot.clear();
                    state->eof = true;
                } else {
                    slot.resize(got);
                    state->offsets[static_cast<std::size_t>(fill_slot)] = 0;
                    state->ready_count += 1;
                    if (!state->cancelled && state->ready_count < 2) {
                        kick_read_locked(state);
                    }
                }
                should_wake = !state->cancelled;
            }
            if (should_wake) state->handle.wake_stream();
        });
    } catch (...) {
        submitted = false;
    }
    if (!submitted) {
        state->read_in_flight = false;
        state->io_error = true;
    }
}

PumpStatus FileBodyStream::pump(std::string& out, std::size_t max_bytes) {
    if (!state_) return PumpStatus::abort_close;
    std::lock_guard lk(state_->mu);
    if (state_->cancelled || state_->io_error) return PumpStatus::abort_close;
    if (state_->ready_count > 0) {
        const auto slot_idx = static_cast<std::size_t>(state_->active_slot);
        std::string& slot = state_->bufs[slot_idx];
        std::size_t& off = state_->offsets[slot_idx];
        const std::size_t avail = slot.size() - off;
        const std::size_t take = std::min(avail, max_bytes);
        if (take > 0) {
            out.append(slot.data() + off, take);
            off += take;
        }
        if (off >= slot.size()) {
            slot.clear();
            off = 0;
            state_->active_slot ^= 1;
            state_->ready_count -= 1;
            kick_read_locked(state_);
        }
        if (state_->ready_count > 0) return PumpStatus::more;
        if (state_->io_error) return PumpStatus::abort_close;
        if (state_->eof && !state_->read_in_flight) return PumpStatus::eof_clean;
        return PumpStatus::wait;
    }
    if (state_->eof && !state_->read_in_flight) return PumpStatus::eof_clean;
    kick_read_locked(state_);
    return state_->io_error ? PumpStatus::abort_close : PumpStatus::wait;
}

void FileBodyStream::on_close() noexcept {
    std::shared_ptr<FileReadState> local = std::move(state_);
    if (!local) return;
    {
        std::lock_guard lk(local->mu);
        local->cancelled = true;
    }
}

}  // namespace tela::serve

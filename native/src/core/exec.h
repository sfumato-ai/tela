#pragma once

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace tela::core {

template <class Index, class Fn>
  requires std::is_integral_v<Index> &&
           (std::invocable<Fn&, Index> || std::invocable<Fn&, Index, Index>)
void parallel_for(Index count, int threads, Fn&& fn) {
  if constexpr (std::is_signed_v<Index>) {
    if (count <= 0) return;
  } else {
    if (count == 0) return;
  }
  const int req_threads =
      threads > 0 ? threads : std::min(8, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
  const std::size_t total = static_cast<std::size_t>(count);
  const std::size_t n_threads = std::min(total, static_cast<std::size_t>(std::max(1, req_threads)));
  if (n_threads <= 1) {
    if constexpr (std::invocable<Fn&, Index, Index>) {
      fn(Index{0}, count);
    } else {
      for (Index i = 0; i < count; ++i) fn(i);
    }
    return;
  }

  std::mutex err_mu;
  std::exception_ptr first_err;
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> next{0};

  auto capture_err = [&]() noexcept {
    std::lock_guard<std::mutex> lk(err_mu);
    if (!first_err) first_err = std::current_exception();
    failed.store(true, std::memory_order_release);
  };

  {
    std::vector<std::jthread> workers;
    workers.reserve(n_threads);
    if constexpr (std::invocable<Fn&, Index, Index>) {
      const std::size_t chunk = (total + n_threads - 1) / n_threads;
      for (std::size_t t = 0; t < n_threads; ++t) {
        const std::size_t begin = t * chunk;
        const std::size_t end = std::min(total, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([&, begin, end] {
          try {
            fn(static_cast<Index>(begin), static_cast<Index>(end));
          } catch (...) {
            capture_err();
          }
        });
      }
    } else {
      for (std::size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&] {
          try {
            for (;;) {
              if (failed.load(std::memory_order_acquire)) break;
              const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
              if (idx >= total) break;
              fn(static_cast<Index>(idx));
            }
          } catch (...) {
            capture_err();
          }
        });
      }
    }
  }

  if (first_err) std::rethrow_exception(first_err);
}

}  // namespace tela::core

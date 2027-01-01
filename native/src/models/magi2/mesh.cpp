#include "models/magi2/mesh.h"

#include "core/check.h"

#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace tela::models::magi2 {

void run_parallel(int count, const std::function<void(int)>& fn) {
  TELA_CHECK(count >= 0, "magi2: run_parallel negative count");
  if (count == 0) return;

  std::exception_ptr worker_error;
  std::mutex error_mutex;
  {
    std::vector<std::jthread> workers;
    workers.reserve(static_cast<std::size_t>(count - 1));
    for (int i = 1; i < count; ++i) {
      workers.emplace_back([&, i] {
        try {
          fn(i);
        } catch (...) {
          std::lock_guard<std::mutex> lock(error_mutex);
          if (!worker_error) worker_error = std::current_exception();
        }
      });
    }
    fn(0);
  }
  if (worker_error) std::rethrow_exception(worker_error);
}

}  // namespace tela::models::magi2

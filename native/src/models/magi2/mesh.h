#pragma once

#include <functional>

namespace tela::models::magi2 {

void run_parallel(int count, const std::function<void(int)>& fn);

}  // namespace tela::models::magi2

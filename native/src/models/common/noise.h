#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::noise {

std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream);

}

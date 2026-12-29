#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace tela::rope {

// One rotary axis's inverse frequencies: `dim / 2` of them, the j-th being `theta^(-2j/dim)`.
// Double, not float: an entry's angle is a position times one of these, so float's 24 mantissa
// bits round the frequency before the multiply and the phase error grows with the position.
inline std::vector<double> axis_inv_freqs(int dim, float theta) {
  std::vector<double> inv(std::size_t(dim / 2));
  for (std::size_t j = 0; j < inv.size(); ++j)
    inv[j] = 1.0 / std::pow(double(theta), double(2 * j) / double(dim));
  return inv;
}

}

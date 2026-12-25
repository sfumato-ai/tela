#pragma once

#include <vector>

namespace tela::krea2 {

std::vector<float> plan_sigmas(int steps, int image_tokens, bool distilled);

std::vector<float> plan_edit_sigmas(const std::vector<float>& knots, int steps, int image_tokens,
                                    bool distilled, float denoise);

}

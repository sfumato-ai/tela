#include "models/qwenimage/lora_fold.h"

#include "kernels/linear/linear.h"

#include <stdexcept>

namespace tela::fold {

std::size_t fold_values_bytes(const Ref& ref) {
  return std::size_t(ref.rows) * std::size_t(ref.cols) * sizeof(float);
}

void patch(const lora::Stack& stack, const Ref& ref, Arena& values, Arena& factors,
           cudaStream_t stream) {
  const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::fold, ref.key);
  if (bytes == 0) return;
  if (values.capacity() < fold_values_bytes(ref) || factors.capacity() < bytes)
    throw std::runtime_error("qwenimage::fold::patch: arenas were not pre-sized by plan_fold_arenas");
  auto* widened = reinterpret_cast<float*>(values.at(0));

  linear::Weight w{};
  w.codes = ref.at->w.codes;
  w.rows = ref.rows;
  w.cols = ref.cols;
  linear::dequantize_weight(linear::Format::bf16, w, widened, stream);
  lora::fold(widened, ref.rows, ref.cols,
             lora::read_factors(stack, lora::Apply::fold, ref.key, factors.at(0), stream), stream);
  linear::quantize_weight(linear::Format::bf16, widened, lora::seed_of(ref.key), w, stream);
}

void check(std::string_view who, const Ref& ref) {
  const std::string where = std::string(who) + "::load: " + ref.key;
  if (ref.at == nullptr || ref.at->w.codes == nullptr)
    throw std::runtime_error(where + " is listed but was never loaded");
  if (ref.at->w.rows != ref.rows || ref.at->w.cols != ref.cols)
    throw std::runtime_error(where + " loaded as " + std::to_string(ref.at->w.rows) + " x " +
                             std::to_string(ref.at->w.cols) + ", listed as " + std::to_string(ref.rows) +
                             " x " + std::to_string(ref.cols));
}

}

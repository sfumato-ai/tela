#include "models/common/stage.h"

#include <cstring>
#include <stdexcept>

namespace tela::stage {

namespace {

std::size_t elems_of(const TensorView& view) {
  std::size_t count = 1;
  for (std::int64_t d : view.shape) count *= std::size_t(d);
  return count;
}

}

std::vector<__nv_bfloat16> Staging::narrow(const std::string& name, const TensorView& view) {
  std::vector<float> raw(elems_of(view));
  read_into(st, name, raw.data(), raw.size());
  std::vector<__nv_bfloat16> out(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) out[i] = __float2bfloat16_rn(raw[i]);
  return out;
}

void* Staging::carve(const std::string& name, std::initializer_list<std::int64_t> shape) {
  const TensorView& view = expect_float(st, name, shape);
  if (view.dtype != Dtype::bf16) return const_cast<__nv_bfloat16*>(adopt(narrow(name, view)));
  void* dst = heap.alloc(view.bytes, k_align_bytes);
  batch.push_back({dst, st.slice(view)});
  return dst;
}

nn::Linear Staging::linear(const std::string& name, std::int64_t rows, std::int64_t cols) {
  nn::Linear out{};
  out.w.codes = carve(name, {rows, cols});
  out.w.rows = int(rows);
  out.w.cols = int(cols);
  out.format = linear::Format::bf16;
  return out;
}

nn::Linear Staging::rope_linear(const std::string& name, std::int64_t rows, std::int64_t cols,
                                int head_dim) {
  nn::Linear out{};
  out.w.codes = const_cast<__nv_bfloat16*>(rope_paired(name, rows, cols, head_dim));
  out.w.rows = int(rows);
  out.w.cols = int(cols);
  out.format = linear::Format::bf16;
  return out;
}

Stacked Staging::stacked(const std::string& first, const std::string& second, std::int64_t rows,
                         std::int64_t cols) {
  const TensorView& a = expect_float(st, first, {rows, cols});
  const TensorView& b = expect_float(st, second, {rows, cols});
  const std::size_t half = std::size_t(rows) * std::size_t(cols) * sizeof(__nv_bfloat16);
  std::byte* base = nullptr;
  if (a.dtype == Dtype::bf16 && b.dtype == Dtype::bf16) {
    base = static_cast<std::byte*>(heap.alloc(2 * half, k_align_bytes));
    batch.push_back({base, st.slice(a)});
    batch.push_back({base + half, st.slice(b)});
  } else {
    std::vector<__nv_bfloat16> both = narrow(first, a);
    const std::vector<__nv_bfloat16> rest = narrow(second, b);
    both.insert(both.end(), rest.begin(), rest.end());
    base = reinterpret_cast<std::byte*>(const_cast<__nv_bfloat16*>(adopt(std::move(both))));
  }

  auto view = [&](void* at, std::int64_t r) {
    nn::Linear out{};
    out.w.codes = at;
    out.w.rows = int(r);
    out.w.cols = int(cols);
    out.format = linear::Format::bf16;
    return out;
  };
  return {view(base, 2 * rows), view(base, rows), view(base + half, rows)};
}

Stacked Staging::halves(const nn::Linear& both) {
  const int rows = both.w.rows / 2, cols = both.w.cols;
  if (both.w.rows % 2 != 0 || rows <= 0)
    throw std::runtime_error("stage::halves: a fused plane has an even number of rows, got " +
                            std::to_string(both.w.rows));
  auto view = [&](std::size_t offset) {
    nn::Linear out = both;
    out.w.codes = static_cast<std::byte*>(both.w.codes) + offset;
    out.w.rows = rows;
    return out;
  };
  return {both, view(0), view(std::size_t(rows) * std::size_t(cols) * sizeof(__nv_bfloat16))};
}

const __nv_bfloat16* Staging::vector(const std::string& name, std::int64_t elems) {
  return static_cast<const __nv_bfloat16*>(carve(name, {elems}));
}

const __nv_bfloat16* Staging::table(const std::string& name, std::int64_t rows, std::int64_t cols) {
  return static_cast<const __nv_bfloat16*>(carve(name, {rows, cols}));
}

const __nv_bfloat16* Staging::adopt(std::vector<__nv_bfloat16>&& host) {
  owned.push_back(std::move(host));
  const std::vector<__nv_bfloat16>& kept = owned.back();
  const std::size_t bytes = kept.size() * sizeof(__nv_bfloat16);
  void* dst = heap.alloc(bytes, k_align_bytes);
  batch.push_back({dst, ByteSource{reinterpret_cast<const std::byte*>(kept.data()), bytes}});
  return static_cast<const __nv_bfloat16*>(dst);
}

// The flash kernel rotates channel `d` against `d + head_dim/2`, while these checkpoints pair `2j`
// with `2j+1`. Permuting the rows once here makes the two agree at no runtime cost: q and k get the
// same permutation so their dot product is unchanged, v is left alone, and the output projection
// consumes v's layout, not q's. A per-head q/k norm rides along as a single column.
const __nv_bfloat16* Staging::rope_paired(const std::string& name, std::int64_t rows,
                                          std::int64_t cols, int head_dim) {
  const TensorView& view =
      cols == 1 ? expect_float(st, name, {rows}) : expect_float(st, name, {rows, cols});
  if (rows % head_dim != 0)
    throw std::runtime_error(st.path().string() + ": " + name + " has " + std::to_string(rows) +
                             " rows, not a whole number of heads of " + std::to_string(head_dim));

  const std::size_t width = std::size_t(cols);
  const int half = head_dim / 2;
  // The permutation reads bf16, so an f32 checkpoint is narrowed before it is reordered.
  const std::vector<__nv_bfloat16> narrowed =
      view.dtype == Dtype::bf16 ? std::vector<__nv_bfloat16>{} : narrow(name, view);
  std::vector<__nv_bfloat16> dst(std::size_t(rows) * width);
  const auto* src = view.dtype == Dtype::bf16 ? reinterpret_cast<const __nv_bfloat16*>(view.data)
                                              : narrowed.data();

  for (std::int64_t h = 0; h < rows / head_dim; ++h) {
    const std::size_t base = std::size_t(h) * std::size_t(head_dim) * width;
    for (int j = 0; j < half; ++j) {
      std::memcpy(&dst[base + std::size_t(j) * width], src + base + std::size_t(2 * j) * width,
                  width * sizeof(__nv_bfloat16));
      std::memcpy(&dst[base + std::size_t(half + j) * width], src + base + std::size_t(2 * j + 1) * width,
                  width * sizeof(__nv_bfloat16));
    }
  }
  return adopt(std::move(dst));
}

std::vector<__nv_bfloat16> Staging::fold_zero_centered(const std::string& name, std::int64_t elems) {
  expect_float(st, name, {elems});
  std::vector<float> raw(static_cast<std::size_t>(elems));
  read_into(st, name, raw.data(), raw.size());
  std::vector<__nv_bfloat16> folded(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) folded[i] = __float2bfloat16_rn(raw[i] + 1.0f);
  return folded;
}

const __nv_bfloat16* Staging::zero_centered(const std::string& name, std::int64_t elems) {
  return adopt(fold_zero_centered(name, elems));
}

const __nv_bfloat16* Staging::zero_centered_paired(const std::string& name, std::int64_t head_dim) {
  const std::vector<__nv_bfloat16> folded = fold_zero_centered(name, head_dim);
  const std::size_t half = folded.size() / 2;
  if (head_dim % 2 != 0)
    throw std::runtime_error(st.path().string() + ": " + name + " has an odd head_dim " +
                             std::to_string(head_dim) + ", which no rotary pairing can split");
  std::vector<__nv_bfloat16> paired(folded.size());
  for (std::size_t j = 0; j < half; ++j) {
    paired[j] = folded[2 * j];
    paired[half + j] = folded[2 * j + 1];
  }
  return adopt(std::move(paired));
}

}

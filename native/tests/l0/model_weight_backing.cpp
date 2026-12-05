#include "check.h"
#include "core/check.h"
#include "models/h3/dit_weights_internal.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace h3;

namespace {

constexpr int side = 64, rank = 8;
constexpr std::size_t elements = side * side, bytes = elements * sizeof(std::uint16_t);
const lora::Linear lin{"diffusion_model.blocks.0.mlp.fc1", side, side};
const std::string key = "blocks.0.mlp.fc1.weight";

using Tensors = std::vector<std::pair<std::string, TensorView>>;
TensorView view(const std::vector<std::uint16_t>& data, Dtype type, int rows, int cols) {
  return {type, {rows, cols}, reinterpret_cast<const std::byte*>(data.data()), data.size() * sizeof(data[0])};
}

void check_weights(const std::filesystem::path& base, const Safetensors* overlay, const lora::Stack& stack,
                   bool borrowed, std::uint16_t first_half, std::uint16_t second_half) {
  auto owner = std::make_shared<Safetensors>(base);
#ifndef _WIN32
  borrowed = false;
#endif
  Heap heap, scratch;
  heap.alloc(256);
  heap.align_granularity();
  const std::size_t start = heap.used();
  heap.reserve_host(start + 256 + bytes);
  model::detail::Load load{.path = base, .file = *owner, .stack = stack, .heap = heap, .stream = nullptr,
                           .checkpoint_owner = owner, .root = "", .overlay_path = overlay ? &overlay->path() : nullptr,
                           .overlay = overlay};
  const std::size_t factors = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
  if (!stack.files.empty()) check::require(factors > 0, "fold fixture must bind to the tested linear");
  load.block_host_direct = factors == 0;
  load.block_base_offset = start;
  load.block_stage_bytes = 256 + bytes;
  if (factors) {
    load.block_stage = static_cast<std::byte*>(scratch.alloc(load.block_stage_bytes));
    load.stage = scratch.alloc(bytes);
    load.values = static_cast<float*>(scratch.alloc(elements * sizeof(float)));
    load.factors = scratch.alloc(factors);
  }
  load.alloc(256);
  const auto loaded = model::detail::load_linear(load, lin, linear::Format::bf16);
  check::require(heap.borrowed_bytes() == (borrowed ? bytes : 0), "unexpected checkpoint alias");
  std::vector<std::uint16_t> result(elements);
  if (factors) {
    CUDA_CHECK(cudaMemcpy(result.data(), loaded.codes, bytes, cudaMemcpyDeviceToHost));
  } else {
    const auto copies = heap.host_copies(start + 256, bytes);
    check::require(copies.size() == 1 && (copies.front().file != nullptr) == borrowed, "unexpected heap backing");
    if (borrowed) check::require(copies.front().host == owner->at(key).data, "must alias checkpoint payload");
    std::memcpy(result.data(), copies.front().host, bytes);
  }
  for (std::size_t i = 0; i < elements; ++i)
    check::require(result[i] == (i < elements / 2 ? first_half : second_half), "wrong BF16 output bytes");
}

void check_failed_reload(const std::filesystem::path& checkpoint) {
  model::Model model;
  auto file = std::make_shared<os::MappedFile>(checkpoint);
  std::weak_ptr<os::MappedFile> owner = file;
  model.heap.alloc_unmapped(1, 256, std::move(file));
  model.stream_pieces.slot_bytes = 1;
  model.stream_pieces.copies.push_back(model.heap.host_copies(0, 1));
  const auto error = check::error_of([&] { model::load(model, checkpoint, {}, nullptr, {}); });
  check::require(error.find("blocks.0.attn.qkv_proj.weight") != std::string::npos, error);
  check::require(owner.expired() && model.heap.used() == 0, "reload must have reset the old heap");
  check::require(model.stream_pieces.copies.empty() && model.stream_pieces.slot_bytes == 0,
                 "failed reload retained old file-backed pieces");
}

}

int main() {
  return check::run("model_weight_backing", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    const auto base = check::scratch("backing_base.safetensors");
    const auto alt = check::scratch("backing_overlay.safetensors");
    const auto lora_path = check::scratch("backing_fold.safetensors");
    std::vector<std::uint16_t> data(elements, 0x3f80);  // BF16 1
    write_safetensors(base, Tensors{{key, view(data, Dtype::bf16, side, side)}});
    check_failed_reload(base);
    check_weights(base, nullptr, {}, true, 0x3f80, 0x3f80);

    std::fill_n(data.begin(), elements / 2, 0x4000);  // BF16 2
    write_safetensors(alt, Tensors{{"transformer_blocks.0.ff.net.0.proj.weight", view(data, Dtype::bf16, side, side)}});
    {
      const Safetensors overlay(alt);
      check_weights(base, &overlay, {}, false, 0x3f80, 0x4000);
    }

    const std::vector<std::uint16_t> ab(rank * side, 0x3f80);
    write_safetensors(lora_path, Tensors{{"blocks.0.mlp.fc1.lora_A.weight", view(ab, Dtype::bf16, rank, side)},
                                        {"blocks.0.mlp.fc1.lora_B.weight", view(ab, Dtype::bf16, side, rank)}});
    check_weights(base, nullptr, lora::open(std::array{lora::File{lora_path, 1.f, lora::Apply::fold}},
                                           std::span(&lin, 1)), false, 0x4110, 0x4110);

    std::fill(data.begin(), data.end(), 0x4200);  // F16 3 must convert to BF16 0x4040
    write_safetensors(base, Tensors{{key, view(data, Dtype::f16, side, side)}});
    check_weights(base, nullptr, {}, false, 0x4040, 0x4040);
    for (const auto& file : {base, alt, lora_path}) std::filesystem::remove(file);
  });
}

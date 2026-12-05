#include "check.h"
#include "core/safetensors.h"
#include "core/sha256.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

using namespace h3;

int main() {
  return check::run("core_safetensors", [] {
    const std::filesystem::path checkpoint = check::checkpoint();
    Safetensors file(checkpoint);

    check::require(file.names().size() == 932, "932 tensors, got " + std::to_string(file.names().size()));
    const std::string block0 = "model.diffusion_model.blocks.0.";
    const auto& qkv = file.at(block0 + "attn.qkv_proj.weight");
    check::require(qkv.dtype == Dtype::i8 && qkv.shape == std::vector<std::int64_t>{21504, 5376} && qkv.bytes == 21504ull * 5376, "qkv weight is I8 [21504, 5376]");
    const auto& bias = file.at(block0 + "adaln_proj.linear.bias");
    check::require(bias.dtype == Dtype::f16 && bias.shape == std::vector<std::int64_t>{96768}, "AdaLN bias is F16 [96768]");

    struct Hash {
      std::string name, sha;
    };
    for (const Hash& h : {Hash{block0 + "attn.qkv_proj.weight", "b5d2e88aac35dcf46fd0cd60d3bfe03717888cca040900d8335bd8a70d748720"},
                          Hash{block0 + "adaln_proj.linear.bias", "01ac183afd4036d683219f876df8cb15fdb0cb41de50eca73f08d2be38e0d9e9"},
                          Hash{"model.diffusion_model.blocks.49.norm2.weight", "830b5f31ca8ba962cf05844318f1eef4278a6b03258500fa6bcc13f34e62f6df"}}) {
      const auto& t = file.at(h.name);
      check::require(Sha256::hex_of(t.data, t.bytes) == h.sha, "sha256 of " + h.name);
    }

    const std::string missing = check::error_of([&] { file.at("no.such.tensor"); });
    check::require(missing.find(checkpoint.string()) != std::string::npos && missing.find("no.such.tensor") != std::string::npos,
           "a missing name names the file and the tensor, got: " + missing);
    check::require(!check::error_of([] { Safetensors("/no/such/file.safetensors"); }).empty(), "a missing file throws");

    const std::filesystem::path written = check::scratch("roundtrip.safetensors");
    std::byte odd[3] = {std::byte{1}, std::byte{2}, std::byte{3}};
    std::vector<std::pair<std::string, TensorView>> tensors = {
        {"odd", {Dtype::i8, {3}, odd, 3}},
        {"bias", bias},
        {"norm", file.at("model.diffusion_model.blocks.49.norm2.weight")},
        {"scale", file.at(block0 + "attn.qkv_proj.weight_scale")},
        {"quant", file.at(block0 + "attn.qkv_proj.comfy_quant")}};
    write_safetensors(written, tensors);
    {
      Safetensors back(written);
      check::require(back.names().size() == tensors.size(), "round trip keeps every tensor");
      for (const auto& [name, view] : tensors) {
        const auto& got = back.at(name);
        check::require(got.dtype == view.dtype && got.shape == view.shape && got.bytes == view.bytes &&
                   std::memcmp(got.data, view.data, view.bytes) == 0,
               "round trip bytes of " + name);
        const std::size_t size = view.dtype == Dtype::f32 || view.dtype == Dtype::i32 ? 4 : view.dtype == Dtype::f64 ? 8 : view.dtype == Dtype::i8 || view.dtype == Dtype::u8 ? 1 : 2;
        check::require(reinterpret_cast<std::uintptr_t>(got.data) % size == 0, "aligned data of " + name);
      }
    }
    std::filesystem::resize_file(written, std::filesystem::file_size(written) - 1);
    check::require(!check::error_of([&] { Safetensors truncated(written); }).empty(), "a truncated file throws");
    std::filesystem::remove(written);

    const std::filesystem::path overflow = check::scratch("overflow.safetensors");
    {
      const std::string hdr = R"({"bad":{"dtype":"I8","shape":[4294967296,4294967296],"data_offsets":[0,0]}})";
      const std::uint64_t n = hdr.size();
      std::FILE* fp = std::fopen(overflow.string().c_str(), "wb");
      check::require(fp != nullptr, "open overflow scratch");
      check::require(std::fwrite(&n, 8, 1, fp) == 1 && std::fwrite(hdr.data(), 1, n, fp) == n, "write overflow");
      std::fclose(fp);
      check::require(!check::error_of([&] { Safetensors bad(overflow); }).empty(), "shape overflow throws");
      std::filesystem::remove(overflow);
    }
  });
}

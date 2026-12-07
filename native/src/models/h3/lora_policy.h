#pragma once

#include "lora/lora.h"

#include <filesystem>
#include <optional>
#include <string_view>

namespace h3::model {

std::optional<lora::Alias> h3_lora_alias(std::string_view raw_key);
bool is_h3_overlay_tensor(std::string_view tensor_name);
bool is_h3_basis_tensor(std::string_view tensor_name) noexcept;
lora::KeyPolicy lora_policy() noexcept;

bool has_dit_overlay_tensors(const std::filesystem::path& path);
bool has_dit_adapter_tensors(const std::filesystem::path& path);
bool has_h3_basis_head(const std::filesystem::path& path);

}

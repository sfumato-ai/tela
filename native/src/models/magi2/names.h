#pragma once

#include "lora/types.h"
#include "models/magi2/config.h"

#include <string_view>
#include <vector>

namespace tela::models::magi2 {

std::vector<lora::Alias> lora_aliases(std::string_view raw_key);
lora::KeyOps lora_key_ops() noexcept;
std::vector<lora::Linear> lora_linears(const Config& cfg);

}  // namespace tela::models::magi2

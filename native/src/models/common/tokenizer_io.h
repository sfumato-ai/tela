#pragma once

#include "text/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>

namespace tela::tokenizer_io {

seppia::text::Tokenizer load(
    const std::filesystem::path& path,
    std::span<const std::pair<std::string_view, std::int32_t>> extra_added = {});

std::int32_t require_token_id(const seppia::text::Tokenizer& tokenizer, std::string_view token);

}  // namespace tela::tokenizer_io

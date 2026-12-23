#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace tela::engine::media_detail {

std::string unique_tmp_tag();
bool probe_png_rgba_dimensions(const std::filesystem::path& src, int& width, int& height);
void embed_webp_metadata(const std::filesystem::path& file, int width, int height, std::string_view metadata_json);
std::optional<std::string> read_webp_metadata(const std::filesystem::path& file);

}

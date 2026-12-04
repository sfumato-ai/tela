#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::text_encoder {

class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& dir,
                     std::span<const std::pair<std::string_view, std::int32_t>> extra_added = {});
  std::vector<std::int32_t> encode(std::string_view text) const;

 private:
  std::unordered_map<std::string, std::int32_t> vocab_;
  std::unordered_map<std::string, int> ranks_;
  std::vector<std::pair<std::string, std::int32_t>> added_;
};

}

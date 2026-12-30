#include "models/common/tokenizer_io.h"

#include "core/os.h"
#include "core/parse.h"
#include "models/common/checkpoint.h"

#include <cstddef>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>

namespace tela::tokenizer_io {
namespace {

namespace fs = std::filesystem;

std::string read_tokenizer_file(const fs::path& path) {
  constexpr std::size_t k_max_bytes = std::size_t(64) << 20;
  return os::read_file_bounded(path, k_max_bytes, "tokenizer");
}

bool is_gguf_file(const fs::path& path) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(path.extension()));
  return ext == ".gguf" || checkpoint::has_gguf_magic(path);
}

}  // namespace

seppia::text::Tokenizer load(
    const fs::path& path,
    std::span<const std::pair<std::string_view, std::int32_t>> extra_added) {
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {
    if (is_gguf_file(path)) {
      if (!extra_added.empty()) {
        throw std::invalid_argument("tokenizer: extra_added tokens are not supported with GGUF tokenizer: " +
                                    parse::utf8_from_path(path));
      }
      const seppia::weights::gguf::File gguf(path);
      return seppia::text::Tokenizer::from_gguf(gguf);
    }
    return seppia::text::Tokenizer::from_json(read_tokenizer_file(path), extra_added);
  }
  if (!fs::is_directory(path, ec)) {
    throw std::runtime_error("tokenizer: path does not exist: " + parse::utf8_from_path(path));
  }
  const fs::path tok_json = path / "tokenizer.json";
  if (fs::is_regular_file(tok_json, ec)) {
    return seppia::text::Tokenizer::from_json(read_tokenizer_file(tok_json), extra_added);
  }
  const fs::path vocab_json = path / "vocab.json";
  const fs::path merges_txt = path / "merges.txt";
  if (fs::is_regular_file(vocab_json, ec) && fs::is_regular_file(merges_txt, ec)) {
    const std::string vocab = read_tokenizer_file(vocab_json);
    const std::string merges = read_tokenizer_file(merges_txt);
    const fs::path cfg_json = path / "tokenizer_config.json";
    const std::string cfg = fs::is_regular_file(cfg_json, ec) ? read_tokenizer_file(cfg_json) : "";
    return seppia::text::Tokenizer::from_vocab_merges(vocab, merges, cfg, extra_added);
  }
  throw std::runtime_error("tokenizer: missing tokenizer.json or vocab.json+merges.txt in " +
                           parse::utf8_from_path(path));
}

std::int32_t require_token_id(const seppia::text::Tokenizer& tokenizer, std::string_view token) {
  if (const auto id = tokenizer.token_id(token)) return *id;
  throw std::runtime_error("tokenizer: unknown special token: " + std::string(token));
}

}  // namespace tela::tokenizer_io

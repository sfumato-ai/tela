// Qwen2 + H3 tokenizer against ComfyUI's reference goldens: eval prompts, H3 labels, >= 300 stress strings, error
// handling, and single-core construction + crush prompt encode timing.
#include "check.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::filesystem::path repo(const std::filesystem::path& relative) {
  return std::filesystem::weakly_canonical(std::filesystem::path(__FILE__)).parent_path().parent_path().parent_path().parent_path() /
         relative;
}

std::string format_ids(const std::vector<std::int32_t>& ids) {
  std::string s = "[";
  for (std::size_t i = 0; i < std::min<std::size_t>(ids.size(), 12); ++i) {
    if (i) s += ", ";
    s += std::to_string(ids[i]);
  }
  if (ids.size() > 12) s += ", ...";
  return s + "] (len " + std::to_string(ids.size()) + ")";
}

void check_case(const h3::text_encoder::Tokenizer& tok, const std::string& label, const std::string& text,
                const std::vector<std::int32_t>& want) {
  const std::vector<std::int32_t> got = tok.encode(text);
  check::require(got == want, label + ": got " + format_ids(got) + " != want " + format_ids(want));
}

}  // namespace

int main() {
  return check::run("text_encoder_tokenizer", [] {
    const std::filesystem::path asset_dir = repo("native/assets/qwen2-tokenizer");
    {
      const h3::text_encoder::Tokenizer base_tok(asset_dir);
      const h3::text_encoder::Tokenizer h3_tok(asset_dir, h3::text_encoder::h3_added_tokens());
      check::require(base_tok.encode("<d>") != std::vector<std::int32_t>{151669},
                     "base Tokenizer must not hardcode H3 added tokens");
      for (const auto& [text, id] : h3::text_encoder::h3_added_tokens()) {
        check::require(h3_tok.encode(text) == std::vector<std::int32_t>{id},
                       "h3_added_tokens entry mismatch for " + std::string(text));
      }
    }
    const std::filesystem::path golden_path = repo("results/R3-TE/tokenizer-goldens.json");
    if (!std::filesystem::exists(golden_path)) throw check::Skip{"missing " + golden_path.string()};
    std::ifstream in(golden_path);
    check::require(bool(in), "missing " + golden_path.string());
    const auto goldens = nlohmann::json::parse(in);

    const std::string crush_text = goldens.at("eval_prompts").at("crush-prompt.txt").at("text").get<std::string>();
    const auto crush_want = goldens.at("eval_prompts").at("crush-prompt.txt").at("ids").get<std::vector<std::int32_t>>();

    // Measure cold Tokenizer construction + crush prompt encode on one core.
    const auto t0 = std::chrono::steady_clock::now();
    const h3::text_encoder::Tokenizer tok(asset_dir, h3::text_encoder::h3_added_tokens());
    const auto t1 = std::chrono::steady_clock::now();
    const std::vector<std::int32_t> crush_got = tok.encode(crush_text);
    const auto t2 = std::chrono::steady_clock::now();
    const double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("text_encoder_tokenizer: open=%.2f ms, encode(crush)=%.2f ms, total=%.2f ms\n",
                open_ms, encode_ms, open_ms + encode_ms);
    check::require(crush_got == crush_want, "crush-prompt.txt: ids differ from reference");

    for (const auto& [name, entry] : goldens.at("eval_prompts").items()) {
      check_case(tok, "eval/" + name, entry.at("text").get<std::string>(), entry.at("ids").get<std::vector<std::int32_t>>());
    }
    for (const auto& entry : goldens.at("h3_labels")) {
      const std::string text = entry.at("text").get<std::string>();
      check_case(tok, "label/" + text, text, entry.at("ids").get<std::vector<std::int32_t>>());
    }
    const auto& stress = goldens.at("stress");
    check::require(stress.size() >= 300, "expected >= 300 stress strings, got " + std::to_string(stress.size()));
    for (std::size_t i = 0; i < stress.size(); ++i) {
      check_case(tok, "stress[" + std::to_string(i) + "]", stress[i].at("text").get<std::string>(),
                 stress[i].at("ids").get<std::vector<std::int32_t>>());
    }

    const std::string err = check::error_of([&] { h3::text_encoder::Tokenizer bad(repo("native/assets/does-not-exist")); });
    check::require(!err.empty(), "missing tokenizer directory did not throw");
    std::printf("text_encoder_tokenizer: %zu eval, %zu labels, %zu stress all exact\n",
                goldens.at("eval_prompts").size(), goldens.at("h3_labels").size(), stress.size());
  });
}

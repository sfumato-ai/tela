#include "check.h"
#include "models/common/tokenizer.h"
#include "models/h3/prompt_format.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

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

}

int main() {
  return check::run("text_encoder_tokenizer", [] {
    const std::filesystem::path asset_dir = check::repo("native/assets/qwen2-tokenizer");
    {
      const h3::text_encoder::Tokenizer base_tok(asset_dir);
      const auto h3_tokens = h3::model::prompt_format::added_tokens();
      check::require(h3_tokens.size() == 7, "H3 prompt_format::added_tokens must return 7 tokens");
      const h3::text_encoder::Tokenizer h3_tok(asset_dir, h3_tokens);

      check::require(base_tok.special_id("<|vision_start|>") == 151652, "special_id <|vision_start|> mismatch");
      check::require(base_tok.special_id("<|vision_end|>") == 151653, "special_id <|vision_end|> mismatch");
      check::require(base_tok.special_id("<|image_pad|>") == 151655, "special_id <|image_pad|> mismatch");
      check::require(base_tok.special_id("<|im_start|>") == 151644, "special_id <|im_start|> mismatch");
      check::require(!base_tok.find_special_id("<|does_not_exist|>").has_value(), "missing special token must return nullopt");
      check::require(!check::error_of([&] { (void)base_tok.special_id("<|does_not_exist|>"); }).empty(),
                     "missing special_id must throw");
      check::require(!base_tok.find_special_id("<d>").has_value(), "base Tokenizer must not define H3 <d>");
      check::require(base_tok.encode("<d>") != std::vector<std::int32_t>{151669},
                     "base Tokenizer must not hardcode H3 added tokens");
      for (const auto& [text, id] : h3_tokens) {
        check::require(h3_tok.special_id(text) == id, "special_id mismatch for " + std::string(text));
        check::require(h3_tok.encode(text) == std::vector<std::int32_t>{id},
                       "added_tokens encode mismatch for " + std::string(text));
      }

      check::require(h3_tok.encode("").empty(), "empty string encodes to empty ids");
      const auto hello = h3_tok.encode("Hello, world!");
      check::require(hello.size() >= 3 && hello == h3_tok.encode("Hello, world!"),
                     "BPE encoding must be non-empty and deterministic");
      const auto dialog = h3_tok.encode("<d>[English] Hello world!</d>");
      check::require(dialog.size() >= 4 && dialog.front() == h3_tok.special_id("<d>") &&
                         dialog.back() == h3_tok.special_id("</d>"),
                     "H3 dialog special tokens must delimit BPE content");
      const std::string zh_dialog =
          "(S1) \xe7\xac\x91\xe7\x9d\x80\xe8\xaf\xb4\xef\xbc\x9a<d>[Chinese] "
          "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81"
          "\xe2\x80\x9c\xe4\xbb\x8a\xe5\xa4\xa9\xe5\xa4\xa9\xe6\xb0\x94\xe7\x9c\x9f\xe5\xa5\xbd\xef\xbc\x8c"
          "\xe6\x88\x91\xe4\xbb\xac\xe5\x8e\xbb\xe6\x95\xa3\xe6\xad\xa5\xe5\x90\xa7\xe3\x80\x82\xe2\x80\x9d</d>";
      const auto zh_ids = h3_tok.encode(zh_dialog);
      const std::int32_t d_open = h3_tok.special_id("<d>");
      const std::int32_t d_close = h3_tok.special_id("</d>");
      const auto open_it = std::find(zh_ids.begin(), zh_ids.end(), d_open);
      const auto close_it = std::find(zh_ids.begin(), zh_ids.end(), d_close);
      check::require(open_it != zh_ids.end() && close_it != zh_ids.end() && close_it > open_it + 3 &&
                         zh_ids.back() == d_close && zh_ids == h3_tok.encode(zh_dialog),
                     "Chinese dialogue with full-width punctuation must preserve <d>...</d> boundaries");
      const auto fffd_ids = h3_tok.encode("\xef\xbf\xbd");
      check::require(!fffd_ids.empty() &&
                         std::search(zh_ids.begin(), zh_ids.end(), fffd_ids.begin(), fffd_ids.end()) == zh_ids.end(),
                     "Valid UTF-8 Chinese dialogue must not produce U+FFFD replacement tokens");
      h3::text_encoder::Clip zh_clip;
      zh_clip.prompt = zh_dialog;
      const h3::text_encoder::Tokens zh_fmt =
          h3::model::prompt_format::format_clip(h3_tok, zh_clip, h3::text_encoder::Config{}, 0, 0.f);
      check::require(zh_fmt.ids == zh_ids, "prompt_format::format_clip must preserve Chinese dialogue tokens");
      const auto utf8_ids = h3_tok.encode("Caff\xc3\xa8 \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\xac");
      check::require(utf8_ids.size() >= 4 && utf8_ids == base_tok.encode("Caff\xc3\xa8 \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\xac"),
                     "UTF-8 multibyte text encodes consistently");
      const std::string err =
          check::error_of([&] { h3::text_encoder::Tokenizer bad(check::repo("native/assets/does-not-exist")); });
      check::require(!err.empty(), "missing tokenizer directory did not throw");
    }

    const std::filesystem::path golden_path = check::repo("results/R3-TE/tokenizer-goldens.json");
    if (std::filesystem::exists(golden_path)) {
      std::ifstream in(golden_path);
      check::require(bool(in), "missing " + golden_path.string());
      const auto goldens = nlohmann::json::parse(in);

      const std::string crush_text = goldens.at("eval_prompts").at("crush-prompt.txt").at("text").get<std::string>();
      const auto crush_want =
          goldens.at("eval_prompts").at("crush-prompt.txt").at("ids").get<std::vector<std::int32_t>>();

      const auto t0 = std::chrono::steady_clock::now();
      const h3::text_encoder::Tokenizer tok(asset_dir, h3::model::prompt_format::added_tokens());
      const auto t1 = std::chrono::steady_clock::now();
      const std::vector<std::int32_t> crush_got = tok.encode(crush_text);
      const auto t2 = std::chrono::steady_clock::now();
      const double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
      std::printf("text_encoder_tokenizer: open=%.2f ms, encode(crush)=%.2f ms, total=%.2f ms\n", open_ms, encode_ms,
                  open_ms + encode_ms);
      check::require(crush_got == crush_want, "crush-prompt.txt: ids differ from reference");

      for (const auto& [name, entry] : goldens.at("eval_prompts").items()) {
        check_case(tok, "eval/" + name, entry.at("text").get<std::string>(),
                   entry.at("ids").get<std::vector<std::int32_t>>());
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
      std::printf("text_encoder_tokenizer: %zu eval, %zu labels, %zu stress all exact\n",
                  goldens.at("eval_prompts").size(), goldens.at("h3_labels").size(), stress.size());
    }
  });
}

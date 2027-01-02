#include "common/test_support.h"
#include "core/check.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/region_bias.h"
#include "spec/render_spec.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace rb = tela::model::rb;

std::vector<std::int32_t> mock_tokenize(std::string_view sv) {
  std::vector<std::int32_t> out;
  std::size_t i = 0;
  while (i < sv.size()) {
    while (i < sv.size() && sv[i] == ' ') ++i;
    if (i >= sv.size()) break;
    std::size_t j = i;
    while (j < sv.size() && sv[j] != ' ') ++j;
    std::uint32_t h = 2166136261u;
    for (std::size_t k = i; k < j; ++k) {
      unsigned char ch = static_cast<unsigned char>(sv[k]);
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<unsigned char>(ch - 'A' + 'a');
      h = (h ^ ch) * 16777619u;
    }
    out.push_back(std::int32_t(h & 0x7FFFFFFFu));
    i = j;
  }
  return out;
}

void test_rule_parser_and_errors() {
  require(rb::is_clear_token("off") && rb::is_clear_token("NONE") && !rb::is_clear_token("umbrella:in=2"),
          "clear token detection");

  const rb::Rule r_masked =
      rb::parse_rule("region-bias", "crimson umbrella:mask.png:in=2.5:out=-2.0:steps=0..4:layers=0..11", 42);
  require(r_masked.phrase == "crimson umbrella" && r_masked.mask_path == std::filesystem::path("mask.png") &&
              std::fabs(r_masked.inside - 2.5f) < 1e-6f && std::fabs(r_masked.outside - (-2.0f)) < 1e-6f &&
              r_masked.active_at_step(0) && r_masked.active_at_step(4) && !r_masked.active_at_step(5) &&
              ((r_masked.layer_mask >> 0) & 1ull) != 0ull && ((r_masked.layer_mask >> 11) & 1ull) != 0ull &&
              ((r_masked.layer_mask >> 12) & 1ull) == 0ull && !r_masked.record_only,
          "masked region-bias spec parses all fields");

  const rb::Rule r_win = rb::parse_rule("region-bias", "umbrella:C:\\masks\\m.png:in=1.5:out=-1.0", 42);
  require(r_win.mask_path == std::filesystem::path("C:\\masks\\m.png"), "Windows drive-letter mask path parses cleanly");

  const rb::Rule r_scalar = rb::parse_rule("region-bias", "neon sign:in=1.25:steps=1,3", 42);
  require(!r_scalar.has_mask() && std::fabs(r_scalar.inside - 1.25f) < 1e-6f && !r_scalar.active_at_step(0) &&
              r_scalar.active_at_step(1) && !r_scalar.active_at_step(2) && r_scalar.active_at_step(3),
          "scalar maskless reweight parses cleanly");

  const rb::Rule r_rec = rb::parse_rule("region-bias", "red jacket:record:steps=0..2", 42);
  require(r_rec.record_only && r_rec.inside == 0.f && r_rec.outside == 0.f && r_rec.active_at_step(2),
          "record-only rule defaults bias to zero");

  for (const char* bad : {
           "",
           ":in=2.0",
           "umbrella:out=-2.0",
           "umbrella:in=99.0",
           "umbrella:in=2.0:in=3.0",
           "umbrella:steps=0..64",
           "umbrella:layers=0..42",
           "umbrella:bogus=1",
           "umbrella:in=2.0:",
       }) {
    require(!check::error_of([&] { (void)rb::parse_rule("region-bias", bad, 42); }).empty(),
            std::string("parse_rule rejects invalid spec: ") + bad);
  }
}

void test_phrase_matching_and_compilation() {
  const std::vector<std::int32_t> prompt_ids = {10, 20, 30, 40, 50, 30, 40};
  const std::vector<std::int32_t> phrase_ids = {30, 40};
  const std::vector<std::int32_t> sub = rb::resolve_subsequence_rows(prompt_ids, phrase_ids, 2, 10);
  require(sub == std::vector<std::int32_t>({4, 5, 7, 8}), "resolve_subsequence_rows finds all occurrences with offset");

  const std::vector<std::int32_t> rows =
      rb::resolve_phrase_token_rows(mock_tokenize, "A woman holds a crimson umbrella in rain", "crimson umbrella", 16);
  require(rows == std::vector<std::int32_t>({4, 5}), "resolve_phrase_token_rows locates exact phrase token rows");

  rb::Spec spec;
  spec.rules.push_back(rb::parse_rule("region-bias", "crimson umbrella:mask.png:in=2.0:out=-4.0:steps=0..2:layers=0..7", 42));
  spec.rules.push_back(rb::parse_rule("region-bias", "rain:in=1.0:steps=0..1:layers=4..11", 42));
  spec.rules.push_back(rb::parse_rule("region-bias", "crimson umbrella:record:steps=0..2:layers=0..7", 42));

  const std::vector<std::vector<std::int32_t>> r_rows = {{4, 5}, {7}, {4, 5}};
  const std::vector<std::vector<float>> r_masks = {{1.f, 0.f, 0.5f, 1.f}, {}, {}};
  const rb::Compiled comp = rb::compile(spec, r_rows, r_masks, 10, 12, 4, 5, 42);
  require(comp.active() && comp.text_rows == 10 && comp.video_begin == 12 && comp.video_rows == 4,
          "compiled metadata matches layout");
  require(comp.step_to_config.size() == 5 && comp.step_to_config[0] == comp.step_to_config[1] &&
              comp.step_to_config[0] >= 0 && comp.step_to_config[2] >= 0 &&
              comp.step_to_config[2] != comp.step_to_config[0] && comp.step_to_config[3] == -1 &&
              comp.step_to_config[4] == -1,
          "identical step sets share compiled config while inactive steps map to -1");

  const rb::CompiledStep& s0 = comp.configs[std::size_t(comp.step_to_config[0])];
  require(s0.active_text_count == 2 && s0.num_records == 1 && s0.text_col_to_slot[4] == 0 &&
              s0.text_col_to_slot[5] == 1 && s0.text_col_to_slot[7] == -1 &&
              std::fabs(s0.text_bias_log2[7] - 1.0f * rb::k_log2_e) < 1e-5f,
          "compaction allocates only active masked text columns and converts bias to log2");
  require(std::fabs(s0.bias_table_log2[0 * 2 + 0] - 2.0f * rb::k_log2_e) < 1e-5f &&
              std::fabs(s0.bias_table_log2[1 * 2 + 0] - (-4.0f * rb::k_log2_e)) < 1e-5f &&
              std::fabs(s0.bias_table_log2[2 * 2 + 0] - (-1.0f * rb::k_log2_e)) < 1e-5f,
          "soft mask interpolates inside/outside bias linearly in log2 units");
  require(s0.record_col_to_rec[4] == 0 && s0.record_col_to_rec[5] == 0 && s0.record_col_to_rec[0] == -1,
          "record_col_to_rec tags only recorded phrase columns");

  const std::size_t v_comp = rb::vram_bytes(comp);
  const std::size_t v_est = rb::estimate_vram_bytes(spec, 10, 4);
  require(v_comp > 0 && v_est > 0, "VRAM SSOT estimates are positive");
}

void test_attention_policy_and_http_security() {
  const model::StepCacheCheck sc{.steps = 20, .sampler = model::Sampler::euler, .has_region_bias = true};
  const char* reason = model::liteca_disable_reason(sc);
  require(reason != nullptr && std::string(reason) == "region_bias", "region_bias disables LiteCa");

  plan::Settings base{};
  base.qkv_chunk = 8192;
  base.reuse_blocks = 12;
  base.ref_cache = plan::RefCache::on;
  const plan::Settings eff = model::effective_step_attention(sc, base, false);
  require(eff.qkv_chunk == 0 && eff.reuse_blocks == 0 && eff.ref_cache == plan::RefCache::off,
          "effective_step_attention disables qkv_chunk, reuse, and ref_cache when region_bias is active");

  cli::RenderSpec http_ok;
  cli::apply_spec_field(http_ok, "region-bias", "crimson umbrella:in=1.5:steps=0..4", cli::SpecMode::http_upload);
  cli::apply_spec_field(http_ok, "region-bias", "crimson umbrella:record:steps=0..2", cli::SpecMode::http_upload);
  cli::apply_spec_field(http_ok, "region-bias", "off", cli::SpecMode::http_upload);
  require(http_ok.options.size() == 3, "HTTP accepts maskless scalar, record, and off region-bias rules");

  for (const char* unsafe : {
           "umbrella:/etc/passwd:in=2.0",
           "umbrella:mask=/etc/passwd:in=2.0",
           "umbrella:../secret.png:in=2.0",
       }) {
    require(!check::error_of([&] {
              cli::RenderSpec bad;
              cli::apply_spec_field(bad, "region-bias", unsafe, cli::SpecMode::http_upload);
            }).empty(),
            std::string("HTTP rejects raw masked region-bias string: ") + unsafe);
  }

  cli::RenderSpec trusted;
  cli::apply_spec_field(trusted, "region-bias", "umbrella:mask=/tmp/resolved_upload.png:in=2.0:out=-2.0",
                        cli::SpecMode::http_upload, nullptr, nullptr, true);
  require(trusted.options.size() == 1, "HTTP accepts resolved mask path when trusted_upload_path=true");

  const std::vector<std::string_view> two_rules = {"region-bias=umbrella:in=2.0", "region-bias=rain:in=1.0"};
  const model::Options parsed = model::parse(two_rules);
  require(parsed.pack.region_bias.rules.size() == 2, "model::parse accumulates repeatable --region-bias rules");
  const model::Options via_eng = model::parse(engine::parse(two_rules));
  require(via_eng.pack.region_bias.rules.size() == 2, "engine::parse -> model::parse preserves repeatable rules");
  const std::vector<std::string_view> clear_rules = {"region-bias=umbrella:in=2.0", "region-bias=off"};
  const model::Options cleared = model::parse(clear_rules);
  require(!cleared.pack.region_bias.active(), "--region-bias off clears accumulated rules");
}

}  // namespace

int main() {
  return check::run("h3_region_bias", [] {
    test_rule_parser_and_errors();
    test_phrase_matching_and_compilation();
    test_attention_policy_and_http_security();
    std::printf("h3_region_bias: parser, phrase matcher, compiler, VRAM SSOT, LiteCa/cache policy, HTTP security ok\n");
  });
}

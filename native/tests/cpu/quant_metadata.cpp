#include "check.h"

#include "models/h3/quant_schema.h"
#include "tela/engine.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using tela::model::schema::QuantFields;
using Kv = std::vector<std::pair<std::string, std::string>>;

std::string value_of(const Kv& kv, std::string_view key) {
  for (const auto& [k, v] : kv)
    if (k == key) return v;
  return {};
}

std::vector<std::string> keys_of(const Kv& kv) {
  std::vector<std::string> out;
  for (const auto& [k, v] : kv) out.push_back(k);
  std::sort(out.begin(), out.end());
  return out;
}

void expect_keys(const Kv& kv, const std::vector<std::string>& expected) {
  const std::vector<std::string> got = keys_of(kv);
  require(got == expected, "tela key set drifted: got " + std::to_string(got.size()) + " keys");
  for (const auto& [k, v] : kv) require(k.starts_with("tela."), "non-namespaced key emitted: " + k);
}

QuantFields int4_fields() {
  QuantFields f;
  f.format = "tela_w4a4_v1";
  f.group_size = 256;
  f.rank = 32;
  f.hadamard = "walsh";
  f.calibrator = "native_full_hessian_gptq";
  f.av_lambda = "0.25";
  f.keep_int8_blocks = "3-5";
  return f;
}

QuantFields nvfp4_fields() {
  QuantFields f;
  f.nvfp4 = true;
  f.format = "nvfp4";
  f.block_size = 16;
  f.rank = 32;
  f.hadamard = "16";
  f.calibration = "nvfp4_smoothquant_awq_v2";
  return f;
}

}  // namespace

int main() {
  int status = 0;
  auto step = [&](const char* name, auto&& body) {
    const int code = check::run(name, body);
    status = code == 1 ? 1 : (status == 0 ? code : status);
  };

  step("int4_keys", [] {
    const Kv kv = tela::model::schema::tela_keys(int4_fields());
    expect_keys(kv, {"tela.arch.audio_streams", "tela.arch.blocks",  "tela.arch.ffn",
                     "tela.arch.head_dim",     "tela.arch.heads",   "tela.arch.hidden",
                     "tela.arch.latent_channels", "tela.arch.patch", "tela.arch.refiner_blocks",
                     "tela.arch.text_dim",     "tela.family",       "tela.quant.av_lambda",
                     "tela.quant.calibrator",  "tela.quant.format", "tela.quant.group_size",
                     "tela.quant.hadamard",    "tela.quant.keep_int8_blocks", "tela.quant.rank",
                     "tela.role",              "tela.schema",       "tela.version"});
  });

  step("nvfp4_keys", [] {
    const Kv kv = tela::model::schema::tela_keys(nvfp4_fields());
    expect_keys(kv, {"tela.arch.audio_streams", "tela.arch.blocks",  "tela.arch.ffn",
                     "tela.arch.head_dim",     "tela.arch.heads",   "tela.arch.hidden",
                     "tela.arch.latent_channels", "tela.arch.patch", "tela.arch.refiner_blocks",
                     "tela.arch.text_dim",     "tela.family",       "tela.quant.block_size",
                     "tela.quant.calibration", "tela.quant.format", "tela.quant.hadamard",
                     "tela.quant.rank",        "tela.quant.svd_rank", "tela.role",
                     "tela.schema",            "tela.version"});
    require(value_of(kv, "tela.quant.calibrator").empty(), "nvfp4 must not claim an INT4 calibrator");
    require(value_of(kv, "tela.quant.group_size").empty(), "nvfp4 must not claim an INT4 group");
  });

  step("values", [] {
    const Kv kv = tela::model::schema::tela_keys(int4_fields());
    require(value_of(kv, "tela.schema") == "1", "schema tag must stay 1");
    require(value_of(kv, "tela.version") == TELA_VERSION, "tela.version must come from the build macro");
    require(value_of(kv, "tela.family") == "h3" && value_of(kv, "tela.role") == "dit", "family and role");
    require(value_of(kv, "tela.quant.rank") == "32", "rank mirrors the quant config");
    require(value_of(kv, "tela.quant.av_lambda") == "0.25", "av_lambda mirrors the quant config");
    require(std::stoi(value_of(kv, "tela.arch.hidden")) == tela::model::hidden, "hidden comes from config.h");
    require(std::stoi(value_of(kv, "tela.arch.blocks")) == tela::model::block_count, "blocks come from config.h");
    require(std::stoi(value_of(kv, "tela.arch.heads")) == tela::model::heads, "heads come from config.h");
    require(value_of(kv, "tela.source").empty() && value_of(kv, "tela.license").empty(),
            "source and license stay absent unless supplied");
  });

  return status;
}

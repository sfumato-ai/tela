#include "cli.h"
#include "core/fetch.h"
#include "engine/options.h"
#include "preview.h"
#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli {
namespace {

struct QuantizeCli {
  std::filesystem::path input, output;
  std::vector<std::string> options;
  bool dry_run = false;
};

QuantizeCli parse_args(const std::vector<std::string>& args) {
  QuantizeCli q;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "in" || key == "checkpoint") {
      q.input = cur.need(key, eq);
      q.options.push_back("checkpoint=" + q.input.string());
    } else if (key == "output") q.output = cur.need(key, eq);
    else if (key == "format") q.options.push_back("format=" + cur.need(key, eq));
    else if (key == "offline") fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    else if (key == "dry-run") q.dry_run = eq ? parse::toggle(key, *eq) : true;
    else push_engine_opt(q.options, key, cur.opt(eq));
  }
  if (q.input.empty()) usage("quantize: --in <checkpoint> is missing");
  if (q.output.empty()) usage("quantize: -o <out.safetensors> is missing");
  return q;
}

}

namespace quantize {

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::printf("%s\n", usage_text().c_str());
      return 0;
    }
  }
  const QuantizeCli q = parse_args(args);
  if (q.dry_run) {
    std::vector<std::string_view> views(q.options.begin(), q.options.end());
    engine::Options parsed = engine::parse(views);
    clear_checkpoint_for_dry_run(parsed);
    preflight_validate_parsed(parsed, nullptr, nullptr);
    const nlohmann::json out = {
        {"dry_run", true},
        {"command", "quantize"},
        {"input", parse::utf8_from_path(q.input)},
        {"output", parse::utf8_from_path(q.output)},
        {"options", q.options},
    };
    const std::string text = out.dump(2) + "\n";
    std::fwrite(text.data(), 1, text.size(), stdout);
    return 0;
  }
  std::vector<const char*> ptrs;
  ptrs.reserve(q.options.size());
  for (const std::string& o : q.options) ptrs.push_back(o.c_str());
  std::unique_ptr<PreviewHud> hud;
  if (is_preview_enabled(requested_preview_mode(q.options), 2))
    hud = std::make_unique<PreviewHud>(q.output.filename().string());
  const std::string out_str = q.output.string();
  const int rc = tela_quantize_checkpoint(ptrs.data(), int(ptrs.size()), out_str.c_str(),
                                          hud ? PreviewHud::callback : nullptr, hud.get());
  if (hud) hud->finish();
  if (rc != 0) throw std::runtime_error(tela_error(nullptr));
  return 0;
}

}

}

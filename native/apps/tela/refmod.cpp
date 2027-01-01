#include "cli.h"
#include "core/fetch.h"
#include "core/parse.h"
#include "engine/options.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {
namespace {

constexpr const char* k_refmod_usage =
    "usage: tela refmod --ref <path>[:<size>|:match|:max] ... -o <name|path>\n"
    "                   [--checkpoint <path>] [--family <name>] [--name <label>] [--mask <path>]\n"
    "                   [--concept <type>] [--description <text>] [--retention <0..1|preset>]\n"
    "                   [--max-seconds <sec>] [--frames <n>] [--size <float>mp|WxH]\n"
    "                   [--dtype f32|f16|bf16] [--models <dir>] [--device <n>]\n";

double parse_size_mp(std::string_view flag, std::string_view val) {
  const std::optional<SizeSpec> sz = parse_size(val);
  if (!sz) throw std::runtime_error("refmod: " + std::string(flag) + " size must be <float>mp or WxH");
  if (!sz->is_wh) {
    if (!(sz->mp > 0.0)) throw std::runtime_error("refmod: " + std::string(flag) + " megapixels must be positive");
    return sz->mp;
  }
  if (sz->w <= 0 || sz->h <= 0) throw std::runtime_error("refmod: " + std::string(flag) + " WxH must be positive");
  return double(sz->w) * double(sz->h) / (1024.0 * 1024.0);
}

engine::RefModSource parse_source(const std::string& spec) {
  const ParsedRef ref = parse_ref_entry(spec);
  if (ref.window_mask != 0)
    throw std::runtime_error("refmod: --ref does not accept a :w<spec> window-scope suffix in '" + spec + "'");
  if (ref.prompt_only)
    throw std::runtime_error("refmod: --ref does not accept :prompt in '" + spec + "'; refmod needs VAE latents");
  const engine::RefModKind kind = ref.kind == RefKind::video ? engine::RefModKind::video
                                                             : (ref.kind == RefKind::audio ? engine::RefModKind::audio
                                                                                           : engine::RefModKind::image);
  return {kind, ref.path, ref.mp, ref.short_edge};
}

}

namespace refmod {

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fputs(k_refmod_usage, stdout);
      return 0;
    }
  }
  engine::RefModBuild req;
  bool dry_run = false;
  std::size_t i = 0;
  auto need = [&](std::string_view flag, const std::optional<std::string>& eq) -> std::string {
    if (eq) return *eq;
    if (i >= args.size()) throw std::runtime_error("refmod: --" + std::string(flag) + " requires a value");
    return args[i++];
  };
  while (i < args.size()) {
    const std::string_view raw = args[i++];
    std::string key;
    std::optional<std::string> eq;
    if (raw == "-o") key = "output";
    else if (raw.starts_with("--")) {
      const std::string_view body = raw.substr(2);
      const std::size_t pos = body.find('=');
      key = std::string(body.substr(0, pos));
      if (pos != std::string_view::npos) eq = std::string(body.substr(pos + 1));
    } else {
      throw std::runtime_error("refmod: unexpected argument '" + std::string(raw) + "'");
    }
    if (key == "ref") req.sources.push_back(parse_source(need(key, eq)));
    else if (key == "output") req.output = need(key, eq);
    else if (key == "name") req.name = need(key, eq);
    else if (key == "concept" || key == "concept-type") req.concept_type = need(key, eq);
    else if (key == "description") req.description = need(key, eq);
    else if (key == "mask") req.mask = parse::path_from_utf8(need(key, eq));
    else if (key == "checkpoint" || key == "family") req.options.push_back(key + "=" + need(key, eq));
    else if (key == "retention") {
      const std::string val = need(key, eq);
      if (const auto preset = engine::parse_refmod_retention(val)) req.retention = *preset;
      else if (req.retention = parse::number<float>("--retention", val, val);
               !(req.retention >= 0.f && req.retention <= 1.f))
        throw std::runtime_error("refmod: --retention must be in [0, 1]");
    } else if (key == "max-seconds") {
      const std::string val = need(key, eq);
      req.max_seconds = parse::positive<double>("--max-seconds", val, val);
    } else if (key == "frames") {
      const std::string val = need(key, eq);
      req.max_frames = parse::number<int>("--frames", val, val);
      if (req.max_frames < 0) throw std::runtime_error("refmod: --frames must be 0 or more");
    } else if (key == "dtype") {
      static constexpr std::pair<std::string_view, Dtype> k_dtypes[] = {
          {"f32", Dtype::f32}, {"fp32", Dtype::f32}, {"f16", Dtype::f16}, {"fp16", Dtype::f16}, {"bf16", Dtype::bf16},
      };
      const std::string val = need(key, eq);
      req.dtype = parse::named("--dtype", val, k_dtypes, parse::ascii_lower(val));
    } else if (key == "size") {
      const std::string val = need(key, eq);
      req.options.push_back("megapixels=" + std::to_string(parse_size_mp("--size", val)));
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (key == "dry-run") {
      dry_run = eq ? parse::toggle(key, *eq) : true;
    } else {
      const std::string val = eq ? *eq : (i < args.size() && !args[i].starts_with("-") ? args[i++] : "");
      req.options.push_back(val.empty() ? key : (key + "=" + val));
    }
  }
  if (req.sources.empty()) throw std::runtime_error("refmod: at least one --ref <path> is required");
  if (req.output.empty()) throw std::runtime_error("refmod: -o <name|path> is missing");
  if (dry_run) {
    std::string family_name;
    std::vector<std::string> check_opts;
    check_opts.reserve(req.options.size());
    for (const std::string& entry : req.options) {
      const auto [k, raw_val, has_eq] = parse::split_pair(entry, true);
      if (k == "family") {
        const std::string_view val = parse::trim(raw_val);
        if (!has_eq || val.empty())
          throw parse::ValidationError("refmod: --family requires a non-empty model family name", "family");
        family_name = parse::ascii_lower(val);
        continue;
      }
      if (k == "checkpoint") continue;
      check_opts.push_back(entry);
    }
    const engine::Family* target = nullptr;
    if (!family_name.empty()) {
      target = find_family(family_name);
      if (!target) throw parse::ValidationError("refmod: unknown model family '" + family_name + "'", "family");
      if (!target->build_refmod)
        throw parse::ValidationError("refmod: model family '" + family_name + "' does not support tela refmod", "family");
    }
    std::vector<std::string_view> views(check_opts.begin(), check_opts.end());
    engine::Options parsed = engine::parse(views);
    clear_checkpoint_for_dry_run(parsed);
    preflight_validate_parsed(parsed, target, nullptr);
    const nlohmann::json out = {
        {"dry_run", true},
        {"command", "refmod"},
        {"family", target && target->name ? std::string(target->name) : std::string{}},
        {"sources", req.sources.size()},
        {"output", req.output},
        {"retention", req.retention},
    };
    const std::string text = out.dump(2) + "\n";
    std::fwrite(text.data(), 1, text.size(), stdout);
    return 0;
  }

  const engine::RefModSummary s = engine::build_refmod(req);
  std::printf("saved %s (v%d, %d item%s, %d tokens, %.1f ms)\n", parse::utf8_from_path(s.path).c_str(),
              s.format_version, s.item_count, s.item_count == 1 ? "" : "s", s.token_count, s.elapsed_ms);
  return 0;
}

}

}

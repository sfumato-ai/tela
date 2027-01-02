#include "cli.h"
#include "core/fetch.h"
#include "core/os.h"
#include "doctor.h"
#include "engine/options.h"
#include "preview.h"
#include "tela/engine.h"
#include "tela/version.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view k_render_flags[] = {
    "audio",        "cfg",           "crf",          "dry-run",      "explain",      "family",
    "frames",       "from",          "guide",        "guides",       "height",       "help",
    "input",        "metadata",      "model",        "name",         "offline",      "output",
    "pix-fmt",      "preview-out",   "preview-scale","prompt",       "prompt-neg",   "ref",
    "request",      "save-latent",   "seconds",      "seed",         "sheet",        "shots",
    "size",         "stop-preview",  "video-codec",  "video-preset", "width",
};

constexpr std::string_view k_serve_flags[] = {
    "allow-legacy-render", "allow-local-paths", "api-key",      "api-key-file",        "cors-origin",
    "crf",                 "device",            "drain-timeout-s","dry-run",           "help",
    "idle-unload-seconds", "io-threads",        "job-ttl",      "job-ttl-s",           "listen",
    "log-format",          "max-body-mb",       "max-connections","max-queue",         "max-work-mb",
    "no-preload-codecs",   "offline",           "parse-threads","pix-fmt",             "port",
    "reactor-shards",      "start-free",        "video-codec",  "video-preset",        "work-dir",
};

constexpr std::string_view k_decode_flags[] = {
    "crf",     "device",      "dry-run",    "fps",         "help",    "models",
    "offline", "out",         "output",     "overlap",     "pix-fmt", "quant",
    "ram-budget", "spill-dir","video-codec","video-preset","vram-budget",
};

constexpr std::string_view k_refmod_flags[] = {
    "checkpoint", "concept", "concept-type", "description", "dry-run", "dtype",
    "family",     "frames",  "help",         "mask",        "max-seconds", "name",
    "offline",    "output",  "ref",          "retention",   "size",
};

constexpr std::string_view k_quantize_flags[] = {
    "checkpoint", "dry-run", "format", "help", "in", "offline", "output",
};

constexpr std::string_view k_pull_flags[] = {
    "dry-run", "gpu", "help", "list", "models", "offline", "quant", "yes",
};

constexpr std::string_view k_doctor_flags[] = {
    "device", "dry-run", "help", "json", "models",
};

nlohmann::json sorted_json_array(const std::set<std::string>& items) {
  nlohmann::json arr = nlohmann::json::array();
  for (const std::string& item : items) arr.push_back(item);
  return arr;
}

std::set<std::string> flag_set(std::span<const std::string_view> flags) {
  std::set<std::string> out;
  for (const std::string_view f : flags) out.emplace(f);
  return out;
}

int print_cli_schema() {
  std::set<std::string> engine_opts;
  std::set<std::string> decode_flags = flag_set(k_decode_flags);
  auto collect_vae = [&](std::span<const tela::engine::OptionDef> defs) {
    for (const tela::engine::OptionDef& def : defs) {
      if (def.kind == tela::engine::OptionKind::model_asset && def.model_subdir &&
          std::string_view(def.model_subdir) == "vae") {
        decode_flags.emplace(def.key);
      }
    }
  };
  for (const tela::engine::OptionDef& def : tela::engine::option_defs()) engine_opts.emplace(def.key);
  collect_vae(tela::engine::option_defs());

  nlohmann::json families = nlohmann::json::object();
  for (const tela::engine::Family& fam : tela::engine::families()) {
    if (!fam.name || !*fam.name) continue;
    std::set<std::string> fam_opts;
    if (fam.options) {
      const auto defs = fam.options();
      for (const tela::engine::OptionDef& def : defs) fam_opts.emplace(def.key);
      collect_vae(defs);
    }
    families[fam.name] = sorted_json_array(fam_opts);
  }

  const nlohmann::json schema = {
      {"subcommands",
       {
           {"decode", sorted_json_array(decode_flags)},
           {"doctor", sorted_json_array(flag_set(k_doctor_flags))},
           {"pull", sorted_json_array(flag_set(k_pull_flags))},
           {"quantize", sorted_json_array(flag_set(k_quantize_flags))},
           {"refmod", sorted_json_array(flag_set(k_refmod_flags))},
           {"render", sorted_json_array(flag_set(k_render_flags))},
           {"serve", sorted_json_array(flag_set(k_serve_flags))},
       }},
      {"engine_options", sorted_json_array(engine_opts)},
      {"families", std::move(families)},
  };
  const std::string out = schema.dump(2) + "\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  tela::os::init_console_utf8();
  tela::cli::install_cli_signal_handlers();
  if (tela::os::env_var("TELA_RAM_BUDGET").empty()) {
    if (const std::string legacy = tela::os::env_var("H3_HOST_RAM_MB"); !legacy.empty()) {
      char* end = nullptr;
      const long long mb = std::strtoll(legacy.c_str(), &end, 10);
      if (end != legacy.c_str() && *end == '\0' && mb > 0)
        tela::os::set_env("TELA_RAM_BUDGET", (std::to_string(mb) + "mb").c_str());
    }
  }
  if (tela::os::env_var("TELA_HOST_PIN_LIMIT_MB").empty()) {
    if (const std::string legacy = tela::os::env_var("H3_HOST_PIN_LIMIT_MB"); !legacy.empty())
      tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", legacy.c_str());
  }
  try {
    const std::vector<std::string> args = tela::os::command_line_args(argc, argv);
    std::size_t cmd_i = 1;
    while (cmd_i < args.size()) {
      const std::string_view a = args[cmd_i];
      if (a == "--offline") { tela::fetch::set_offline(true); ++cmd_i; continue; }
      if (a.starts_with("--offline=")) {
        tela::fetch::set_offline(tela::parse::toggle("offline", a.substr(10)));
        ++cmd_i;
        continue;
      }
      break;
    }
    if (cmd_i >= args.size())
      tela::cli::usage("the command is `render`, `decode`, `refmod`, `serve`, `doctor`, `quantize`, or `pull`");
    const std::string& cmd = args[cmd_i];
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela %s (abi v%u)\n", TELA_VERSION, tela_abi_version());
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela %s (abi v%u)\n%s\n", TELA_VERSION, tela_abi_version(), tela::cli::usage_text().c_str());
      return 0;
    }
    if (cmd == "--cli-schema") return print_cli_schema();
    const std::vector<std::string> rest(args.begin() + static_cast<std::ptrdiff_t>(cmd_i + 1), args.end());
    if (cmd == "render") return tela::cli::render::run(rest);
    if (cmd == "decode") return tela::cli::decode::run(rest);
    if (cmd == "refmod") return tela::cli::refmod::run(rest);
    if (cmd == "serve") return tela::cli::http::run(rest);
    if (cmd == "doctor") return tela::cli::doctor::run(rest);
    if (cmd == "quantize") return tela::cli::quantize::run(rest);
    if (cmd == "pull") return tela::cli::pull::run(rest);
    tela::cli::usage("the command is `render`, `decode`, `refmod`, `serve`, `doctor`, `quantize`, or `pull`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}

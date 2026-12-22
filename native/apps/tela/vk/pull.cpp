#include "commands.h"

#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "core/vk.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr std::string_view k_pull_usage =
    "usage: tela pull <recipe> [--models <dir>] [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>] [--yes]\n"
    "                 [--offline]\n"
    "       tela pull --list\n";

constexpr const char* k_hf_default = "https://huggingface.co";

std::string need_string(const json& obj, const char* key, const std::string& where) {
  if (!obj.contains(key) || !obj[key].is_string() || obj[key].get<std::string>().empty()) {
    throw std::runtime_error("pull: " + where + "." + key + " must be a non-empty string");
  }
  return obj[key].get<std::string>();
}

bool is_sha256_hex(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_name_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
         c == '-' || c == '+' || c == '~';
}

bool is_safe_segment(std::string_view seg) {
  if (seg.empty() || seg == "." || seg == "..") return false;
  for (char c : seg) {
    if (!is_name_char(c)) return false;
  }
  return true;
}

bool is_safe_rel_path(std::string_view path) {
  if (path.empty() || path.front() == '/' || path.find('\\') != std::string_view::npos) return false;
  const auto parts = parse::split(path, '/');
  if (parts.empty()) return false;
  for (std::string_view p : parts) {
    if (!is_safe_segment(p)) return false;
  }
  return true;
}

struct Variant {
  std::string format, repo, rev = "main", path, dest, sha256;
  std::uint64_t bytes = 0;
};

struct Component {
  std::string name, default_format;
  std::vector<Variant> variants;
  std::vector<std::pair<std::string, std::string>> auto_pack;
};

struct Recipe {
  std::string name, description;
  std::vector<Component> components;
};

fs::path find_recipes_path() {
  if (const std::string env = os::env_var("TELA_RECIPES"); !env.empty()) return parse::path_from_utf8(env);
  std::error_code ec;
  const fs::path exe_dir = os::executable_dir();
  const fs::path candidates[] = {
      exe_dir / "presets" / "recipes.json",
      exe_dir / ".." / "presets" / "recipes.json",
      exe_dir / ".." / "native" / "presets" / "recipes.json",
      exe_dir / ".." / ".." / "presets" / "recipes.json",
      fs::current_path(ec) / "native" / "presets" / "recipes.json",
      fs::current_path(ec) / "presets" / "recipes.json",
  };
  for (const fs::path& p : candidates) {
    if (fs::is_regular_file(p, ec)) return p;
  }
  throw std::runtime_error("pull: presets/recipes.json not found (set TELA_RECIPES=<path>)");
}

std::vector<Recipe> load_recipes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot open " + path.string());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const json doc = json::parse(text);
  if (!doc.contains("recipes") || !doc["recipes"].is_object()) {
    throw std::runtime_error("pull: " + path.string() + " missing 'recipes' object");
  }
  std::vector<Recipe> out;
  for (auto it = doc["recipes"].begin(); it != doc["recipes"].end(); ++it) {
    Recipe r;
    r.name = it.key();
    const json& obj = it.value();
    if (obj.contains("description") && obj["description"].is_string()) {
      r.description = obj["description"].get<std::string>();
    }
    if (!obj.contains("components") || !obj["components"].is_array()) {
      throw std::runtime_error("pull: recipes." + r.name + ".components must be an array");
    }
    for (const json& cj : obj["components"]) {
      Component c;
      const std::string cw = "recipes." + r.name + ".components";
      c.name = need_string(cj, "name", cw);
      c.default_format = need_string(cj, "default", cw);
      if (!cj.contains("variants") || !cj["variants"].is_array() || cj["variants"].empty()) {
        throw std::runtime_error("pull: " + cw + "." + c.name + ".variants must be non-empty");
      }
      for (const json& vj : cj["variants"]) {
        Variant v;
        const std::string vw = cw + "." + c.name;
        v.format = need_string(vj, "format", vw);
        v.repo = need_string(vj, "repo", vw);
        if (vj.contains("rev")) v.rev = need_string(vj, "rev", vw);
        v.path = need_string(vj, "path", vw);
        v.dest = need_string(vj, "dest", vw);
        v.sha256 = need_string(vj, "sha256", vw);
        if (!is_safe_rel_path(v.path) || !is_safe_rel_path(v.dest) || !is_safe_segment(v.rev)) {
          throw std::runtime_error("pull: unsafe path or rev in " + vw);
        }
        if (!is_sha256_hex(v.sha256)) {
          throw std::runtime_error("pull: invalid sha256 in " + vw);
        }
        if (!vj.contains("bytes") || !vj["bytes"].is_number_unsigned() || vj["bytes"] == 0) {
          throw std::runtime_error("pull: invalid byte count in " + vw);
        }
        v.bytes = vj["bytes"].get<std::uint64_t>();
        c.variants.push_back(std::move(v));
      }
      if (cj.contains("auto") && cj["auto"].is_object()) {
        for (auto ait = cj["auto"].begin(); ait != cj["auto"].end(); ++ait) {
          if (ait.value().is_string()) c.auto_pack.push_back({ait.key(), ait.value().get<std::string>()});
        }
      }
      r.components.push_back(std::move(c));
    }
    out.push_back(std::move(r));
  }
  return out;
}

std::string sha256_file_hex(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot open " + path.string());
  Sha256 h;
  std::vector<char> buf(1 << 20);
  while (in) {
    in.read(buf.data(), std::streamsize(buf.size()));
    const std::streamsize n = in.gcount();
    if (n > 0) h.update(buf.data(), std::size_t(n));
  }
  return h.hex();
}

std::string human_bytes(std::uint64_t b) {
  const double gib = double(b) / (1024.0 * 1024.0 * 1024.0);
  if (gib >= 1.0) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", gib);
    return buf;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.1f MiB", double(b) / (1024.0 * 1024.0));
  return buf;
}

std::string arch_from_sm(int cc) {
  if (cc == 120 || cc == 121) return "blackwell";
  if (cc == 89) return "ada";
  if (cc == 86) return "ampere";
  if (cc == 75) return "turing";
  return {};
}

std::string variant_url(std::string_view endpoint, const Variant& v) {
  std::string base = endpoint.empty() ? std::string(k_hf_default) : std::string(endpoint);
  while (!base.empty() && base.back() == '/') base.pop_back();
  return base + "/" + v.repo + "/resolve/" + v.rev + "/" + v.path;
}

}

namespace pull {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_pull_usage.data(), 1, k_pull_usage.size(), stdout);
      return 0;
    }
  }

  bool list_only = false;
  bool yes = false;
  bool offline = fetch::is_offline();
  std::string recipe_name;
  std::string gpu_mode = "off";
  fs::path models_dir;
  std::vector<std::pair<std::string, std::string>> quant_overrides;

  for (vk_flags::FlagCursor cur{args, "pull", 0, false}; !cur.done();) {
    if (cur.peek()) {
      const std::string next = cur.args[cur.i++];
      if (!recipe_name.empty()) {
        throw std::runtime_error("pull: expected one recipe, got '" + recipe_name + "' and '" + next + "'");
      }
      recipe_name = next;
      continue;
    }
    auto [key, eq] = cur.next();
    if (key == "list") {
      cur.require_no_value(key, eq);
      list_only = true;
    } else if (key == "yes") {
      cur.require_no_value(key, eq);
      yes = true;
    } else if (key == "offline") {
      cur.require_no_value(key, eq);
      offline = true;
    } else if (key == "models") {
      const std::string value = cur.need(key, eq);
      if (parse::trim(value).empty()) {
        throw std::runtime_error("pull: --models needs a directory, got an empty value");
      }
      models_dir = parse::path_from_utf8(value);
    } else if (key == "gpu") {
      gpu_mode = parse::ascii_lower(parse::trim(cur.need(key, eq)));
    } else if (key == "quant") {
      const std::string kv = cur.need(key, eq);
      const std::size_t pos = kv.find('=');
      if (pos == std::string::npos || pos == 0 || pos + 1 >= kv.size()) {
        throw std::runtime_error("pull: --quant expects <component>=<format>, got '" + kv + "'");
      }
      quant_overrides.push_back({kv.substr(0, pos), kv.substr(pos + 1)});
    } else {
      throw std::runtime_error("pull: unknown flag '--" + key + "'");
    }
  }

  if (list_only && !recipe_name.empty()) throw std::runtime_error("pull: --list takes no recipe");
  if (!list_only && recipe_name.empty()) throw std::runtime_error("pull: missing <recipe> name (use --list to inspect)");

  const auto recipes = load_recipes(find_recipes_path());
  if (list_only) {
    for (const Recipe& r : recipes) {
      std::printf("%-16s %s\n", r.name.c_str(), r.description.c_str());
    }
    return 0;
  }

  const Recipe* recipe = nullptr;
  for (const Recipe& r : recipes) {
    if (r.name == recipe_name) {
      recipe = &r;
      break;
    }
  }
  if (!recipe) throw std::runtime_error("pull: unknown recipe '" + recipe_name + "' (use --list)");
  for (const auto& [comp_name, fmt] : quant_overrides) {
    bool known = false;
    for (const Component& c : recipe->components) known = known || (c.name == comp_name);
    if (!known) {
      throw std::runtime_error("pull: recipe " + recipe->name + " has no component '" + comp_name +
                               "' (--quant " + comp_name + "=" + fmt + ")");
    }
  }

  std::string arch;
  if (gpu_mode == "auto") {
    const auto devs = vk::enumerate_devices();
    if (!devs.empty()) {
      std::printf("pull: detected Vulkan device '%s'; keeping recipe defaults\n", devs[0].name.c_str());
    } else {
      std::printf("pull: no GPU device detected; keeping recipe defaults\n");
    }
  } else if (gpu_mode.starts_with("sm_") && gpu_mode.size() > 3) {
    const std::string_view digits = std::string_view(gpu_mode).substr(3);
    int cc = 0;
    if (!vk_flags::read_integer(digits, cc) || cc <= 0) {
      throw std::runtime_error("pull: --gpu must be auto, off, or sm_<n>");
    }
    arch = arch_from_sm(cc);
  } else if (gpu_mode != "off") {
    throw std::runtime_error("pull: --gpu must be auto, off, or sm_<n>");
  }

  const fs::path root = parse::writable_models_dir(models_dir);
  if (root.empty()) throw std::runtime_error("pull: no writable models root (pass --models <dir>)");

  struct Planned {
    const Component* comp = nullptr;
    const Variant* var = nullptr;
    fs::path dest;
    bool present = false;
  };
  std::vector<Planned> plan;
  std::uint64_t missing_bytes = 0;

  std::printf("pull: recipe '%s' -> %s\n", recipe->name.c_str(), root.string().c_str());
  for (const Component& c : recipe->components) {
    std::string chosen = c.default_format;
    if (!arch.empty()) {
      for (const auto& [k, fmt] : c.auto_pack) {
        if (k == arch) chosen = fmt;
      }
    }
    for (const auto& [k, fmt] : quant_overrides) {
      if (k == c.name) chosen = fmt;
    }
    const Variant* var = nullptr;
    for (const Variant& v : c.variants) {
      if (v.format == chosen) {
        var = &v;
        break;
      }
    }
    if (!var) {
      throw std::runtime_error("pull: component '" + c.name + "' has no variant '" + chosen + "'");
    }
    const fs::path dest = root / var->dest;
    std::error_code ec;
    bool present = false;
    if (fs::is_regular_file(dest, ec) && !ec && fs::file_size(dest, ec) == var->bytes && !ec) {
      present = (sha256_file_hex(dest) == var->sha256);
    }
    if (!present) missing_bytes += var->bytes;
    std::printf("  %-12s %-8s %10s  %s  [%s]\n", c.name.c_str(), var->format.c_str(),
                human_bytes(var->bytes).c_str(), var->dest.c_str(), present ? "ok" : "fetch");
    plan.push_back({&c, var, dest, present});
  }

  if (missing_bytes == 0) {
    std::printf("pull: all files verified\n");
    return 0;
  }
  if (offline) {
    std::fprintf(stderr, "pull: --offline set and %s missing or failed verification\n",
                 human_bytes(missing_bytes).c_str());
    return 1;
  }
  if (!yes && !os::is_tty(0)) {
    throw std::runtime_error("pull: refusing to download " + human_bytes(missing_bytes) +
                             " non-interactively without --yes");
  }
  if (!yes) {
    std::printf("download %s? [y/N] ", human_bytes(missing_bytes).c_str());
    std::fflush(stdout);
    char reply[16] = {};
    if (!std::fgets(reply, sizeof(reply), stdin) || (reply[0] != 'y' && reply[0] != 'Y')) {
      std::printf("pull: cancelled\n");
      return 1;
    }
  }

  fetch::set_offline(false);
  for (const Planned& p : plan) {
    if (p.present) continue;
    std::error_code ec;
    fs::create_directories(p.dest.parent_path(), ec);
    if (ec) throw std::runtime_error("pull: failed to create " + p.dest.parent_path().string());
    const fs::path part = p.dest.string() + ".part";
    const std::string url = variant_url(os::env_var("HF_ENDPOINT"), *p.var);
    std::printf("pull: %s <- %s\n", p.dest.string().c_str(), url.c_str());
    fetch::download_to_part(url, p.var->repo + "/" + p.var->path, fetch::ParsedUrl::Host::huggingface, part);
    const std::string got_sha = sha256_file_hex(part);
    if (got_sha != p.var->sha256) {
      fs::remove(part, ec);
      throw std::runtime_error("pull: sha256 mismatch for " + p.dest.string());
    }
    os::atomic_replace(part, p.dest);
  }
  std::printf("pull: complete\n");
  return 0;
}
}

}

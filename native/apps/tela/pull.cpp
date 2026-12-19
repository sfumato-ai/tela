#include "pull.h"

#include "cli.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "engine/options.h"
#include "gpu/profile.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::pull {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr const char* k_pull_usage =
    "usage: tela pull <recipe> [--models <dir>] [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>] [--yes]\n"
    "                 [--offline]\n"
    "       tela pull --list [--models <dir>]\n"
    "       Recipes live in presets/recipes.json. Each entry names a Hugging Face repo, a file, the dest under the\n"
    "       models root, the upstream LFS sha256 and the byte count. --quant picks an alternate weight file for one\n"
    "       component (dit, text, vae-video, vae-audio); --models overrides the write root; --offline verifies what\n"
    "       is on disk without touching the network; --yes skips the confirmation prompt (required when not a TTY).\n"
    "       --gpu auto picks the recipe's per-architecture pack from the local device (off keeps the recipe default,\n"
    "       sm_<n> forces an architecture class, e.g. sm_89).\n"
    "env:   HF_TOKEN (optional bearer token), HF_ENDPOINT (default https://huggingface.co, e.g. https://hf-mirror.com),\n"
    "       TELA_RECIPES (override the recipes.json path)\n";

[[noreturn]] void bad(const std::string& problem) { throw std::runtime_error(problem + "\n" + k_pull_usage); }

std::string need_string(const json& obj, const char* key, const std::string& where) {
  if (!obj.contains(key) || !obj[key].is_string() || obj[key].get<std::string>().empty())
    throw std::runtime_error("pull: " + where + "." + key + " must be a non-empty string");
  return obj[key].get<std::string>();
}

bool is_sha256_hex(const std::string& value) {
  if (value.size() != 64) return false;
  for (const char c : value)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}

// Recipe pack arch classes.
int arch_rank(std::string_view arch) {
  if (arch == "turing") return 0;
  if (arch == "ampere") return 1;
  if (arch == "ada") return 2;
  if (arch == "blackwell") return 3;
  return -1;
}

Variant parse_variant(const json& obj, const std::string& where) {
  if (!obj.is_object()) throw std::runtime_error("pull: " + where + " must be an object");
  Variant v;
  v.format = need_string(obj, "format", where);
  v.repo = need_string(obj, "repo", where);
  v.path = need_string(obj, "path", where);
  v.dest = need_string(obj, "dest", where);
  if (v.dest.find('\\') != std::string::npos)
    throw std::runtime_error("pull: " + where + ".dest must use '/' separators, not '\\'");
  v.sha256 = need_string(obj, "sha256", where);
  if (!is_sha256_hex(v.sha256)) throw std::runtime_error("pull: " + where + ".sha256 must be 64 lowercase hex digits");
  if (!obj.contains("bytes") || !obj["bytes"].is_number_unsigned() || obj["bytes"] == 0)
    throw std::runtime_error("pull: " + where + ".bytes must be a positive integer");
  v.bytes = obj["bytes"].get<std::uint64_t>();
  return v;
}

Component parse_component(const json& obj, const std::string& where) {
  if (!obj.is_object()) throw std::runtime_error("pull: " + where + " must be an object");
  Component c;
  c.name = need_string(obj, "name", where);
  c.default_format = need_string(obj, "default", where);
  if (!obj.contains("variants") || !obj["variants"].is_array() || obj["variants"].empty())
    throw std::runtime_error("pull: " + where + ".variants must be a non-empty array");
  for (const json& raw : obj["variants"])
    c.variants.push_back(parse_variant(raw, where + ".variants[" + std::to_string(c.variants.size()) + "]"));
  for (std::size_t i = 0; i < c.variants.size(); ++i)
    for (std::size_t j = i + 1; j < c.variants.size(); ++j)
      if (c.variants[i].format == c.variants[j].format)
        throw std::runtime_error("pull: " + where + " repeats format '" + c.variants[i].format + "'");
  bool has_default = false;
  for (const Variant& v : c.variants) has_default = has_default || v.format == c.default_format;
  if (!has_default) throw std::runtime_error("pull: " + where + ".default '" + c.default_format + "' is not a variant");
  if (obj.contains("auto")) {
    if (!obj["auto"].is_object()) throw std::runtime_error("pull: " + where + ".auto must map an architecture to a format");
    for (auto it = obj["auto"].begin(); it != obj["auto"].end(); ++it) {
      const std::string at = where + ".auto." + it.key();
      if (arch_rank(it.key()) < 0)
        throw std::runtime_error("pull: " + at + " names an unknown architecture (turing, ampere, ada, blackwell)");
      if (!it.value().is_string() || it.value().get<std::string>().empty())
        throw std::runtime_error("pull: " + at + " must be a format name");
      const std::string format = it.value().get<std::string>();
      bool known = false;
      for (const Variant& v : c.variants) known = known || v.format == format;
      if (!known) throw std::runtime_error("pull: " + at + " '" + format + "' is not a variant");
      c.auto_pack.push_back({it.key(), format});
    }
  }
  return c;
}

Recipe parse_recipe(const json& obj, const std::string& name) {
  if (!obj.is_object()) throw std::runtime_error("pull: recipes." + name + " must be an object");
  Recipe r;
  r.name = name;
  if (obj.contains("description") && obj["description"].is_string()) r.description = obj["description"].get<std::string>();
  if (!obj.contains("license") || !obj["license"].is_object())
    throw std::runtime_error("pull: recipes." + name + ".license must be an object with name and url");
  r.license_name = need_string(obj["license"], "name", "recipes." + name + ".license");
  r.license_url = need_string(obj["license"], "url", "recipes." + name + ".license");
  if (!obj.contains("components") || !obj["components"].is_array() || obj["components"].empty())
    throw std::runtime_error("pull: recipes." + name + ".components must be a non-empty array");
  for (const json& raw : obj["components"])
    r.components.push_back(parse_component(raw, "recipes." + name + ".components[" + std::to_string(r.components.size()) + "]"));
  for (std::size_t i = 0; i < r.components.size(); ++i)
    for (std::size_t j = i + 1; j < r.components.size(); ++j)
      if (r.components[i].name == r.components[j].name)
        throw std::runtime_error("pull: recipes." + name + " repeats component '" + r.components[i].name + "'");
  std::vector<std::string> dests;
  for (const Component& c : r.components)
    for (const Variant& v : c.variants) {
      for (const std::string& seen : dests)
        if (seen == v.dest) throw std::runtime_error("pull: recipes." + name + " writes " + v.dest + " twice");
      dests.push_back(v.dest);
    }
  return r;
}

std::string read_text(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot read " + parse::utf8_from_path(file));
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::uint64_t file_size_or_zero(const fs::path& file) {
  std::error_code ec;
  const auto size = fs::file_size(file, ec);
  return ec ? 0 : static_cast<std::uint64_t>(size);
}

std::string trimmed(std::string_view raw) {
  const std::size_t begin = raw.find_first_not_of(" \t\r\n");
  if (begin == std::string_view::npos) return {};
  const std::size_t end = raw.find_last_not_of(" \t\r\n");
  return std::string(raw.substr(begin, end - begin + 1));
}

std::string hf_endpoint() {
  std::string value = trimmed(os::env_var("HF_ENDPOINT"));
  if (value.empty()) value = "https://huggingface.co";
  while (value.size() > 1 && value.back() == '/') value.pop_back();
  return value;
}

std::string hf_token() {
  std::string token = trimmed(os::env_var("HF_TOKEN"));
  if (token.empty()) token = trimmed(os::env_var("HUGGING_FACE_HUB_TOKEN"));
  return token;
}

const char* curl_binary() { return os::k_is_windows ? "curl.exe" : "curl"; }

fs::path part_path(const fs::path& dest) {
  fs::path part = dest;
  part += ".part";
  return part;
}

void fetch(const Variant& variant, const fs::path& dest) {
  const fs::path part = part_path(dest);
  std::string config = "url = \"" + hf_endpoint() + "/" + variant.repo + "/resolve/main/" + variant.path + "?download=true\"\n";
  const std::string token = hf_token();
  if (!token.empty()) config += "header = \"Authorization: Bearer " + token + "\"\n";
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::vector<std::string> args{curl_binary(), "-L", "--fail", "--retry", "3", "--retry-delay", "2"};
    const bool resume = fs::is_regular_file(part);
    if (resume) args.emplace_back("-C"), args.emplace_back("-");
    args.emplace_back("-K"), args.emplace_back("-"), args.emplace_back("-o"), args.emplace_back(parse::utf8_from_path(part));
    os::Process proc(args, true, false);
    proc.write_all(config.data(), config.size());
    const int rc = proc.finish();
    if (rc == 0) return;
    std::error_code ec;
    if (rc != 33 || attempt > 0)
      throw std::runtime_error("pull: curl exited " + std::to_string(rc) + " for " + variant.repo + "/" + variant.path +
                               "; the partial file " + parse::utf8_from_path(part) + " is kept for the next run");
    fs::remove(part, ec);
  }
}

bool confirm(std::uint64_t missing_bytes) {
  if (!os::is_tty(0)) return false;
  std::printf("pull: download %.2f GB now? [y/N] ", double(missing_bytes) / 1e9);
  std::fflush(stdout);
  char buf[64];
  if (!std::fgets(buf, sizeof buf, stdin)) return false;
  const std::string answer = trimmed(buf);
  return answer == "y" || answer == "Y" || answer == "yes";
}

struct Plan {
  Item item;
  fs::path dest;
  bool present = false;
};

struct PullCli {
  std::vector<std::pair<std::string, std::string>> quant;
  fs::path models;
  std::string recipe;
  std::string gpu = "auto";
  bool list = false;
  bool yes = false;
  bool offline = false;
};

bool valid_gpu(const std::string& value) {
  if (value == "auto" || value == "off") return true;
  if (!value.starts_with("sm_") || value.size() == 3) return false;
  for (const char c : value.substr(3))
    if (c < '0' || c > '9') return false;
  return true;
}

PullCli parse_args(const std::vector<std::string>& args) {
  PullCli cli;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    if (cur.peek()) {
      const std::string next = cur.args[cur.i++];
      if (!cli.recipe.empty()) bad("pull: expected one recipe, got '" + cli.recipe + "' and '" + next + "'");
      cli.recipe = next;
      continue;
    }
    auto [key, eq] = cur.next();
    if (key == "list") cli.list = true;
    else if (key == "yes") cli.yes = true;
    else if (key == "offline") cli.offline = true;
    else if (key == "models") cli.models = parse::path_from_utf8(cur.need(key, eq));
    else if (key == "gpu") {
      cli.gpu = cur.need(key, eq);
      if (!valid_gpu(cli.gpu)) bad("pull: --gpu wanted auto, off or sm_<n>, got '" + cli.gpu + "'");
    } else if (key == "quant") {
      const std::string spec = cur.need(key, eq);
      const std::size_t at = spec.find('=');
      if (at == std::string::npos || at == 0 || at + 1 == spec.size())
        bad("pull: --quant wanted <component>=<format>, got '" + spec + "'");
      cli.quant.emplace_back(spec.substr(0, at), spec.substr(at + 1));
    } else bad("pull: unknown flag --" + key);
  }
  return cli;
}

std::string auto_chain(const Component& component) {
  std::string out;
  for (const ArchPick& pick : component.auto_pack)
    out += (out.empty() ? "" : ", ") + pick.arch + "=" + pick.format;
  return out;
}

void print_list(const std::vector<Recipe>& recipes) {
  for (const Recipe& r : recipes) {
    std::printf("%s\n", r.name.c_str());
    if (!r.description.empty()) std::printf("  %s\n", r.description.c_str());
    std::printf("  license: %s (%s)\n", r.license_name.c_str(), r.license_url.c_str());
    for (const Component& c : r.components) {
      for (const Variant& v : c.variants)
        std::printf("  %-10s %-8s %10s  %s%s\n", c.name.c_str(), v.format.c_str(), human_bytes(v.bytes).c_str(),
                    v.dest.c_str(), v.format == c.default_format ? "  (default)" : "");
      if (!c.auto_pack.empty()) std::printf("  %-10s auto: %s\n", c.name.c_str(), auto_chain(c).c_str());
    }
  }
  std::printf("\nfetch with: tela pull <recipe> [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>]\n");
}

}

std::vector<Recipe> parse_recipes(std::string_view json_text) {
  json doc;
  try {
    doc = json::parse(json_text);
  } catch (const json::exception& error) {
    throw std::runtime_error(std::string("pull: recipes.json is not valid JSON: ") + error.what());
  }
  if (!doc.is_object() || !doc.contains("recipes") || !doc["recipes"].is_object())
    throw std::runtime_error("pull: recipes.json wanted an object with a \"recipes\" map");
  std::vector<Recipe> recipes;
  for (auto it = doc["recipes"].begin(); it != doc["recipes"].end(); ++it) recipes.push_back(parse_recipe(it.value(), it.key()));
  if (recipes.empty()) throw std::runtime_error("pull: recipes.json declares no recipes");
  return recipes;
}

const Recipe& find_recipe(const std::vector<Recipe>& recipes, std::string_view name) {
  for (const Recipe& r : recipes)
    if (r.name == name) return r;
  std::string known;
  for (const Recipe& r : recipes) known += (known.empty() ? "" : ", ") + r.name;
  throw std::runtime_error("pull: no recipe named '" + std::string(name) + "' (known: " + known + ")");
}

Item select(const Recipe& recipe, const Component& component, std::string_view format) {
  const std::string want = format.empty() ? component.default_format : std::string(format);
  for (const Variant& v : component.variants)
    if (v.format == want) return {&component, &v};
  std::string available;
  for (const Variant& v : component.variants) available += (available.empty() ? "" : "|") + v.format;
  throw std::runtime_error("pull: recipe " + recipe.name + " has no " + component.name + " format '" + want +
                           "' (available: " + available + ")");
}

std::string arch_name(int cc) {
  if (cc >= 100) return "blackwell";
  if (cc >= 90) return {};
  if (cc == 89) return "ada";
  if (cc >= 80) return "ampere";
  if (cc == 75) return "turing";
  return {};
}

std::string resolve_format(const Component& component, std::string_view explicit_format, std::string_view arch) {
  if (!explicit_format.empty()) return std::string(explicit_format);
  if (!arch.empty())
    for (const ArchPick& pick : component.auto_pack)
      if (pick.arch == arch) return pick.format;
  return component.default_format;
}

namespace {

// Roots are host-specific.
// Reject "C:/x", `\\share\x`, and host roots alike, so a Linux build cannot write them under the models root.
bool looks_rooted(std::string_view text) {
  const std::size_t first = text.find_first_not_of(" \t");
  if (first == std::string_view::npos) return false;
  const std::string_view s = text.substr(first);
  if (s.size() >= 3 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':' &&
      (s[2] == '/' || s[2] == '\\'))
    return true;
  return s.starts_with("\\") || s.starts_with("//");
}

}  // namespace

std::filesystem::path child_path(const std::filesystem::path& root, std::string_view dest) {
  const fs::path relative = parse::path_from_utf8(dest);
  if (relative.empty()) throw std::runtime_error("pull: a recipe entry has an empty dest");
  if (looks_rooted(dest) || relative.is_absolute() || relative.has_root_name() || relative.has_root_directory())
    throw std::runtime_error("pull: dest '" + std::string(dest) + "' must be relative to the models root");
  for (const fs::path& part : relative)
    if (part == ".." || part == ".")
      throw std::runtime_error("pull: dest '" + std::string(dest) + "' must not contain '..' or '.'");
  if (root.empty()) return relative;
  const fs::path out = root / relative;
  std::error_code ec;
  const fs::path base = fs::weakly_canonical(root, ec);
  const fs::path target = fs::weakly_canonical(out, ec);
  const std::string b = base.string(), s = target.string();
  const bool inside = !b.empty() && s.starts_with(b) &&
                      (s.size() == b.size() || s[b.size()] == '/' || s[b.size()] == fs::path::preferred_separator);
  if (!inside) throw std::runtime_error("pull: dest '" + std::string(dest) + "' escapes " + parse::utf8_from_path(root));
  return out;
}

std::string sha256_of_file(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot read " + parse::utf8_from_path(file));
  Sha256 hasher;
  std::vector<char> buf(std::size_t(4) << 20);
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::size_t got = static_cast<std::size_t>(in.gcount());
    if (got == 0) break;
    hasher.update(buf.data(), got);
  }
  return hasher.hex();
}

std::string human_bytes(std::uint64_t bytes) {
  char out[32];
  if (bytes >= 1000000000ull) std::snprintf(out, sizeof out, "%.2f GB", double(bytes) / 1e9);
  else if (bytes >= 1000000ull) std::snprintf(out, sizeof out, "%.1f MB", double(bytes) / 1e6);
  else std::snprintf(out, sizeof out, "%.0f kB", double(bytes) / 1e3);
  return out;
}

std::filesystem::path recipes_path() {
  if (const std::string env = trimmed(os::env_var("TELA_RECIPES")); !env.empty()) return parse::path_from_utf8(env);
  const fs::path found = engine::find_data_file("recipes.json");
  if (found.empty()) throw std::runtime_error("pull: recipes.json was not found next to the binary or under native/presets");
  return found;
}

namespace {

// --gpu sm_<n> wins.
std::string detect_arch(const std::string& gpu) {
  if (gpu == "off") return {};
  if (gpu.starts_with("sm_")) return arch_name(std::stoi(gpu.substr(3)));
  try {
    return arch_name(gpu::read(0).cc);
  } catch (const std::exception&) {
    std::printf("pull: no CUDA device on this host, keeping the recipe defaults\n");
    return {};
  }
}

bool from_pack(const Component& component, std::string_view explicit_format, std::string_view arch) {
  if (!explicit_format.empty() || arch.empty()) return false;
  for (const ArchPick& pick : component.auto_pack)
    if (pick.arch == arch) return true;
  return false;
}

}

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args)
    if (arg == "--help" || arg == "-h") {
      std::fputs(k_pull_usage, stdout);
      return 0;
    }
  const PullCli cli = parse_args(args);
  const std::vector<Recipe> recipes = parse_recipes(read_text(recipes_path()));
  if (cli.list) {
    if (!cli.recipe.empty()) bad("pull: --list takes no recipe");
    print_list(recipes);
    return 0;
  }
  if (cli.recipe.empty()) bad("pull: name a recipe (see tela pull --list)");
  const Recipe& recipe = find_recipe(recipes, cli.recipe);
  for (const auto& [component, format] : cli.quant) {
    bool known = false;
    for (const Component& c : recipe.components) known = known || c.name == component;
    if (!known) throw std::runtime_error("pull: recipe " + recipe.name + " has no component '" + component + "'");
  }
  const fs::path root = parse::writable_models_dir(cli.models);
  if (root.empty()) throw std::runtime_error("pull: cannot resolve a models root; pass --models <dir>");
  const std::string arch = detect_arch(cli.gpu);
  std::printf("pull: recipe %s into %s (%s)\n", recipe.name.c_str(), parse::utf8_from_path(root).c_str(), hf_endpoint().c_str());
  std::printf("  gpu        %s%s\n", arch.empty() ? "recipe defaults" : arch.c_str(),
              arch.empty() ? "" : " pack (--quant still wins)");
  std::vector<Plan> plan;
  std::uint64_t missing_bytes = 0;
  for (const Component& c : recipe.components) {
    std::string format;
    for (const auto& [name, fmt] : cli.quant)
      if (name == c.name) format = fmt;
    Plan entry;
    entry.item = select(recipe, c, resolve_format(c, format, arch));
    entry.dest = child_path(root, entry.item.variant->dest);
    const std::uint64_t present_bytes = file_size_or_zero(entry.dest);
    if (present_bytes == entry.item.variant->bytes) {
      if (sha256_of_file(entry.dest) != entry.item.variant->sha256)
        throw std::runtime_error("pull: " + parse::utf8_from_path(entry.dest) +
                                 " has a different sha256 than the recipe; remove it to re-download");
      entry.present = true;
    } else if (present_bytes != 0) {
      throw std::runtime_error("pull: " + parse::utf8_from_path(entry.dest) + " is " + std::to_string(present_bytes) +
                               " bytes, expected " + std::to_string(entry.item.variant->bytes) + "; remove it to re-download");
    }
    if (!entry.present) missing_bytes += entry.item.variant->bytes;
    std::printf("  %-10s %-8s %10s  %s%s%s\n", c.name.c_str(), entry.item.variant->format.c_str(),
                human_bytes(entry.item.variant->bytes).c_str(), entry.item.variant->dest.c_str(),
                entry.present ? "  [ok]" : "  [fetch]",
                from_pack(c, format, arch) ? ("  (auto " + arch + ")").c_str() : "");
    plan.push_back(std::move(entry));
  }
  if (missing_bytes == 0) {
    std::printf("pull: all %zu files already present, nothing to fetch\n  license: %s (%s)\n", plan.size(),
                recipe.license_name.c_str(), recipe.license_url.c_str());
    return 0;
  }
  std::printf("  total to fetch: %s\n  license: %s (%s)\n", human_bytes(missing_bytes).c_str(), recipe.license_name.c_str(),
              recipe.license_url.c_str());
  if (cli.offline || fetch::is_offline()) throw std::runtime_error("pull: --offline, but " + human_bytes(missing_bytes) + " of weights are missing");
  if (!cli.yes && !confirm(missing_bytes))
    throw std::runtime_error("pull: nothing downloaded; pass --yes to fetch without a prompt");
  for (const Plan& entry : plan) {
    if (entry.present) continue;
    const Variant& variant = *entry.item.variant;
    std::printf("pull: %s <- %s/%s\n", parse::utf8_from_path(entry.dest).c_str(), variant.repo.c_str(), variant.path.c_str());
    std::fflush(stdout);
    std::error_code ec;
    fs::create_directories(entry.dest.parent_path(), ec);
    fetch(variant, entry.dest);
    const fs::path part = part_path(entry.dest);
    const std::string actual = sha256_of_file(part);
    if (actual != variant.sha256) {
      fs::remove(part, ec);
      throw std::runtime_error("pull: sha256 mismatch for " + parse::utf8_from_path(entry.dest) + "\n  expected " +
                               variant.sha256 + "\n  actual   " + actual + "\n  the partial file was removed");
    }
    if (file_size_or_zero(part) != variant.bytes)
      throw std::runtime_error("pull: " + parse::utf8_from_path(part) + " has the wrong byte count after the download");
    os::atomic_replace(part, entry.dest);
  }
  std::printf("pull: done, %s installed under %s\n", human_bytes(missing_bytes).c_str(), parse::utf8_from_path(root).c_str());
  return 0;
}

}

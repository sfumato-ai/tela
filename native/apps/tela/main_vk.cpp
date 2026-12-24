#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/vk.h"
#include "engine/media.h"
#include "preview.h"
#include "pull.h"
#include "tela/engine.h"
#include "vk/commands.h"
#include "vk/flags.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_usage =
    "usage: tela doctor [--json] [--device <n>] [--models <dir>]\n"
    "       tela pull <recipe> [--models <dir>] [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>] [--yes] [--offline]\n"
    "       tela pull --list\n"
    "       tela quantize --in <checkpoint.safetensors> -o <out.safetensors> [--format int4|int8|nvfp4] [--group-size <n>] [--lora <spec>] [--keep-int8-blocks <csv>] [--av-lambda <f>] [--hadamard [on|off|16]] [--models <dir>] [--device <n>] [--offline]\n"
    "       tela refmod --ref <image|video|audio|latent.safetensors>[:<size>|:match|:max] ... -o <name|path> [--name <label>] [--concept <type>] [--description <text>] [--mask <path>] [--size <WxH|Xmp>] [--frames <n>] [--max-seconds <f>] [--retention <0..1|preset>] [--dtype f32|f16|bf16] [--vae <path>] [--audio-vae <path>] [--models <dir>] [--device <n>] [--offline]\n"
    "       tela decode <seg1.safetensors> [<seg2.safetensors>[:overlap=<N|auto>] ...] -o <out.mp4|out.png|out.safetensors> [--overlap <auto|N>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p] [--video-codec <codec>] [--video-preset <preset>] [--models <dir>] [--device <n>] [--video-vae-decode <path>] [--image-vae auto|off|<path>] [--audio-vae <path>] [--quant <spec>] [--offline [on|off]]\n"
    "       tela render [--preset <name>] [--checkpoint <model.safetensors>] [--size <0.92mp|WxH> | --width <w> --height <h>] [--frames <n> | --seconds <f>] [--steps <n>] [--sampler <name>] [--knots <csv>] [--seed <n|-1>] [--shift <vid/aud|f>] [--cfg <f>] [--prompt-neg <text>] [--guidance <spec>] [--slg <spec>] [--step-cache <spec>] [--quant <part>=<type> ...] [--spark [on|off]] [--lora <spec>] [--dial <spec>] [--ref <spec>] [--refmod <spec>] [--first-frame <p>] [--last-frame <p>] [--extend <spec>] [--canvas <p>] [--mask <spec>] [--denoise <f>] [--facefix] [--dub <p>] [--window-frames <n>] [--window-overlap <n>] [--window-rope local|global] [--window-blend <spec>] [--shots <@json>] [--upscaler <spec>] [-i <media>] [--preview <auto|on|off|linear|vae|path>[:fps=<N>]] [--preview-scale <0.5..4>] [--from <file>] [--metadata embed|sidecar|none] [--dry-run] [--explain] [-o <out>]\n"
    "       tela serve [--models <dir>] [--checkpoint <file>] [--port 8765 | --listen 127.0.0.1:8765] [--device <n>] [--quant <part>=<type> ...] [--preview <auto|on|off|linear|vae|path>[:fps=<N>]] [--allow-local-paths] [--allow-legacy-render] [--cors-origin <o>] [--api-key <key> | --api-key-file <path>] [--offline]\n"
    "       tela --version\n"
    "       tela --help\n"
    "\n"
    "Built with TELA_BACKEND=vulkan (diffusion_vk, h3, ideogram4, seedvr2, relayvsr, qwen3vl_vk).\n";

std::string fmt_gib(std::uint64_t bytes) {
  return std::format("{:.1f} GiB", double(bytes) / (1024.0 * 1024.0 * 1024.0));
}

std::vector<std::string> scan_folder_models(std::span<const tela::parse::ModelRoot> roots, std::string_view subdir) {
  std::set<std::string> names;
  for (const auto& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path dir = rt.dir / subdir;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      std::error_code f_ec;
      if (!fs::is_regular_file(entry.path(), f_ec)) continue;
      if (tela::parse::ascii_lower(entry.path().extension().string()) == ".safetensors") {
        names.insert(entry.path().filename().string());
      }
    }
  }
  return {names.begin(), names.end()};
}

std::vector<std::string> discover_presets() {
  std::set<std::string> out;
  std::vector<fs::path> dirs;
  if (const fs::path exe = tela::os::executable_dir(); !exe.empty()) {
    for (const char* rel : {"presets", "../presets", "../../presets", "../../native/presets", "../native/presets"}) {
      dirs.push_back(exe / rel);
    }
  }
#ifdef TELA_ASSETS_DIR
  dirs.push_back(tela::parse::path_from_utf8(TELA_ASSETS_DIR) / "../presets");
#endif
  std::error_code ec;
  dirs.push_back(fs::current_path(ec) / "native" / "presets");
  for (const fs::path& d : dirs) {
    if (!fs::is_directory(d, ec)) continue;
    for (const auto& e : fs::directory_iterator(d, ec)) {
      if (fs::is_regular_file(e.path(), ec) && tela::parse::ascii_lower(e.path().extension().string()) == ".txt") {
        out.insert(e.path().stem().string());
      }
    }
  }
  return {out.begin(), out.end()};
}

int run_doctor(const std::vector<std::string>& args) {
  bool as_json = false;
  int device = 0;
  fs::path models_dir;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    const std::size_t eq = arg.find('=');
    const std::string_view flag = (eq == std::string_view::npos) ? arg : arg.substr(0, eq);
    auto need_val = [&]() -> std::string {
      if (eq != std::string_view::npos) return std::string(arg.substr(eq + 1));
      if (i + 1 >= args.size() || args[i + 1].starts_with("--")) {
        throw std::runtime_error("doctor: missing value for " + std::string(flag));
      }
      return args[++i];
    };
    if (flag == "--json" && eq == std::string_view::npos) {
      as_json = true;
    } else if (flag == "--device") {
      if (!tela::cli::vk_flags::read_integer(need_val(), device) || device < 0) {
        throw std::runtime_error("doctor: --device must be a non-negative integer");
      }
    } else if (flag == "--models") {
      models_dir = need_val();
      if (models_dir.empty()) throw std::runtime_error("doctor: missing value for --models");
    } else {
      throw std::runtime_error("doctor: unknown flag '" + std::string(arg) +
                               "' (supported: --json, --device <n>, --models <dir>)");
    }
  }

  const std::vector<tela::vk::DeviceInfo> devices = tela::vk::enumerate_devices();
  const bool has_device = device >= 0 && std::size_t(device) < devices.size();
  const tela::vk::DeviceInfo* dev = has_device ? &devices[std::size_t(device)] : nullptr;
  const bool unified = dev && dev->is_integrated;
  const tela::os::HostBudget host = tela::os::probe_host_budget(!unified);
  const auto roots = tela::parse::model_search_roots(models_dir);
  const auto ffmpeg = tela::engine::find_media_tool("ffmpeg");
  const auto ffprobe = tela::engine::find_media_tool("ffprobe");
  const auto dits = scan_folder_models(roots, "diffusion_models");
  const auto tes = scan_folder_models(roots, "text_encoders");
  const auto vaes = scan_folder_models(roots, "vae");
  const auto loras = scan_folder_models(roots, "loras");
  const auto refmods = scan_folder_models(roots, "refmods");
  const auto upscalers = scan_folder_models(roots, "upscale_models");
  const auto presets = discover_presets();

  if (as_json) {
    nlohmann::json dev_list = nlohmann::json::array();
    for (const auto& d : devices) {
      dev_list.push_back({
          {"index", d.index},
          {"name", d.name},
          {"type", tela::vk::device_type_name(d.device_type)},
          {"driver", d.driver_name},
          {"driver_info", d.driver_info},
          {"api_version", tela::vk::format_api_version(d.api_version)},
          {"vendor_id", d.vendor_id},
          {"device_id", d.device_id},
          {"subgroup_size", d.subgroup_size},
          {"shared_mem_bytes", d.max_shared_mem_bytes},
          {"vram_free_mb", d.vram_free_bytes >> 20},
          {"vram_total_mb", d.vram_total_bytes >> 20},
          {"unified", d.is_integrated},
          {"features",
           {{"fp16", d.has_fp16},
            {"int8", d.has_int8},
            {"storage_16bit", d.has_storage_16bit},
            {"storage_8bit", d.has_storage_8bit},
            {"cooperative_matrix", d.has_coop_mat},
            {"coop_mat_fp16_16x16x16", d.has_coop_mat_fp16},
            {"coop_mat_int8_16x16x16", d.has_coop_mat_int8},
            {"buffer_device_address", d.has_bda},
            {"timeline_semaphore", d.has_timeline_semaphore},
            {"synchronization2", d.has_sync2},
            {"memory_budget", d.has_memory_budget}}},
      });
    }
    nlohmann::json roots_json = nlohmann::json::array();
    std::error_code ec;
    for (const auto& rt : roots) {
      roots_json.push_back({
          {"path", rt.dir.string()},
          {"source", rt.source ? rt.source : ""},
          {"exists", fs::is_directory(rt.dir, ec)},
      });
    }
    nlohmann::json doc = {
        {"ok", has_device},
        {"version", TELA_VERSION},
        {"abi_version", TELA_ABI_VERSION},
        {"backend", "vulkan"},
        {"render_supported", true},
        {"diffusion_vk", true},
        {"upstream_families_supported", true},
        {"families", nlohmann::json::array({"diffusion_vk", "h3", "ideogram4", "seedvr2", "relayvsr", "qwen3vl_vk"})},
        {"samplers", nlohmann::json::array({"lcm", "euler", "piflow", "res_multistep", "res_2s", "er_sde",
                                            "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde"})},
        {"vulkan_loader", tela::os::has_vulkan_driver()},
        {"media", {{"ffmpeg", ffmpeg.has_value()}, {"ffprobe", ffprobe.has_value()}}},
        {"presets", presets},
        {"gpu",
         has_device ? nlohmann::json{{"ok", true},
                                     {"device", dev->index},
                                     {"name", dev->name},
                                     {"type", tela::vk::device_type_name(dev->device_type)},
                                     {"driver", dev->driver_name},
                                     {"driver_info", dev->driver_info},
                                     {"api_version", tela::vk::format_api_version(dev->api_version)},
                                     {"vram_free_mb", dev->vram_free_bytes >> 20},
                                     {"vram_total_mb", dev->vram_total_bytes >> 20},
                                     {"unified", dev->is_integrated}}
                    : nlohmann::json{{"ok", false}, {"device", device}}},
        {"devices", std::move(dev_list)},
        {"host",
         {{"os", tela::os::k_is_windows ? "windows" : "linux"},
          {"ram_total_mb", host.total_bytes >> 20},
          {"ram_avail_mb", host.avail_bytes >> 20},
          {"unified", unified}}},
        {"models",
         {{"roots", std::move(roots_json)},
          {"diffusion_models", dits},
          {"text_encoders", tes},
          {"vae", vaes},
          {"loras", loras},
          {"refmods", refmods},
          {"upscale_models", upscalers}}},
    };
    const std::string text = doc.dump(2) + "\n";
    std::fwrite(text.data(), 1, text.size(), stdout);
    return has_device ? 0 : 1;
  }

  std::string out = std::format("  .:=#  sfumato - tela doctor  v{} (abi v{}, backend=vulkan)\n", TELA_VERSION,
                                TELA_ABI_VERSION);
  if (dev) {
    out += std::format("  .:=#  gpu         {} ({}) | {} / {} free | vk {} | {} {}\n", dev->name,
                       tela::vk::device_type_name(dev->device_type), fmt_gib(dev->vram_free_bytes),
                       fmt_gib(dev->vram_total_bytes), tela::vk::format_api_version(dev->api_version),
                       dev->driver_name, dev->driver_info);
    out += std::format(
        "        caps        subgroup={} | smem={} KiB | fp16={} int8={} coop_mat={} (fp16={} int8={}) bda={} sync2={} budget={}\n",
        dev->subgroup_size, dev->max_shared_mem_bytes >> 10, dev->has_fp16 ? "on" : "off",
        dev->has_int8 ? "on" : "off", dev->has_coop_mat ? "on" : "off", dev->has_coop_mat_fp16 ? "on" : "off",
        dev->has_coop_mat_int8 ? "on" : "off", dev->has_bda ? "on" : "off", dev->has_sync2 ? "on" : "off",
        dev->has_memory_budget ? "on" : "off");
  } else {
    out += std::format("  .:=#  gpu         not detected (Vulkan loader={}, requested device={})\n",
                       tela::os::has_vulkan_driver() ? "ok" : "missing", device);
  }
  out += std::format("        host        {} / {} free RAM | os={} | ffmpeg={} ffprobe={}\n", fmt_gib(host.avail_bytes),
                     fmt_gib(host.total_bytes), tela::os::k_is_windows ? "windows" : "linux",
                     ffmpeg ? "ok" : "missing", ffprobe ? "ok" : "missing");
  out += std::format("        models      dit={} text={} vae={} lora={} refmod={} upscaler={} presets={}\n",
                     dits.size(), tes.size(), vaes.size(), loras.size(), refmods.size(), upscalers.size(),
                     presets.size());
  out += "        samplers    lcm euler piflow res_multistep res_2s er_sde euler_ancestral dpmpp_2m dpmpp_2m_sde dpmpp_3m_sde\n";
  out += "        models_vk   diffusion_vk h3_vk(w4a4/int8+convrot/int4/nvfp4/bf16+enc/dec) ideogram4_vk(+snapback) seedvr2_vk relayvsr_vk qwen3vl_vk\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
  return has_device ? 0 : 1;
}

}

int main(int argc, char** argv) {
  tela::os::init_console_utf8();
  tela::cli::install_cli_signal_handlers();
  try {
    const std::vector<std::string> args = tela::os::command_line_args(argc, argv);
    std::size_t cmd_i = 1;
    while (cmd_i < args.size()) {
      const std::string_view a = args[cmd_i];
      if (a == "--offline") {
        tela::fetch::set_offline(true);
        ++cmd_i;
        continue;
      }
      if (a.starts_with("--offline=")) {
        tela::fetch::set_offline(tela::parse::toggle("offline", a.substr(10)));
        ++cmd_i;
        continue;
      }
      break;
    }
    if (cmd_i >= args.size()) {
      std::fprintf(stderr, "tela: the command is `render`, `decode`, `refmod`, `serve`, `doctor`, `quantize`, or `pull`\n%.*s",
                   int(k_usage.size()), k_usage.data());
      return 1;
    }
    const std::string& cmd = args[cmd_i];
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela %s (abi v%u, backend=vulkan)\n", TELA_VERSION, TELA_ABI_VERSION);
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela %s (abi v%u, backend=vulkan)\n%.*s", TELA_VERSION, TELA_ABI_VERSION,
                  int(k_usage.size()), k_usage.data());
      return 0;
    }
    const std::vector<std::string> rest(args.begin() + static_cast<std::ptrdiff_t>(cmd_i + 1), args.end());
    if (cmd == "doctor") return run_doctor(rest);
    if (cmd == "decode") return tela::cli::vk_cmd::decode::run(rest);
    if (cmd == "pull") return tela::cli::pull::run(rest);
    if (cmd == "quantize") return tela::cli::vk_cmd::quantize::run(rest);
    if (cmd == "refmod") return tela::cli::vk_cmd::refmod::run(rest);
    if (cmd == "render") return tela::cli::vk_cmd::render::run(rest);
    if (cmd == "serve") return tela::cli::vk_cmd::serve::run(rest);
    std::fprintf(stderr, "tela: unknown command '%s'\n%.*s", cmd.c_str(), int(k_usage.size()), k_usage.data());
    return 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}

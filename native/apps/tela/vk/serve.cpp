#include "commands.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/diffusion_vk.h"
#include "models/h3/vk.h"
#include "models/ideogram4/vk.h"
#include "models/qwen3vl/vk.h"
#include "models/relayvsr/vk.h"
#include "models/seedvr2/vk.h"
#include "nn/vk.h"
#include "serve/auth.h"
#include "tela/engine.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr std::string_view k_serve_usage =
    "usage: tela serve [--models <dir>] [--checkpoint <file>] [--port 8765 | --listen 127.0.0.1:8765]\n"
    "                  [--device <n>] [--quant <part>=<type> ...] [--group-size <n>]\n"
    "                  [--api-key <key> | --api-key-file <path>] [--offline]\n"
    "routes: GET /health, GET /devices, POST /v1/encode, POST /v1/quantize, POST /v1/render, POST /free\n"
    "env:    TELA_LISTEN, TELA_API_KEY\n";

std::atomic<httplib::Server*> g_active_server{nullptr};

void handle_signal(int) noexcept {
  if (httplib::Server* svr = g_active_server.load(std::memory_order_acquire)) {
    svr->stop();
  }
}

bool check_auth(const httplib::Request& req, const std::string& expected) {
  if (expected.empty()) return true;
  const std::string x_key = req.has_header("X-API-Key") ? req.get_header_value("X-API-Key") : std::string{};
  const std::string auth_hdr = req.has_header("Authorization") ? req.get_header_value("Authorization") : std::string{};
  const std::string_view presented = auth::presented_key(x_key, auth_hdr);
  return !presented.empty() && auth::keys_match(presented, expected);
}

void write_json(httplib::Response& res, int status, const json& body) {
  res.status = status;
  res.set_content(body.dump() + "\n", "application/json");
}

struct ServerState {
  std::mutex mu;
  int device = 0;
  std::string quant = "bf16";
  int group_size = 32;
  fs::path checkpoint;
  std::unique_ptr<vk::Context> ctx;
  std::unique_ptr<vk_ops::Kernels> ops;
  std::unique_ptr<qwen3vl_vk::Encoder> encoder;

  void ensure_ctx() {
    if (!ctx) ctx = std::make_unique<vk::Context>(device);
    if (!ops) ops = std::make_unique<vk_ops::Kernels>(*ctx);
  }

  void ensure_loaded(const fs::path& ckpt, const std::string& qfmt, int gsz) {
    ensure_ctx();
    if (encoder && checkpoint == ckpt && quant == qfmt && group_size == gsz) return;
    encoder = std::make_unique<qwen3vl_vk::Encoder>(
        qwen3vl_vk::Encoder::load(*ctx, ckpt, parse_weight_format(qfmt), gsz));
    checkpoint = ckpt;
    quant = qfmt;
    group_size = gsz;
  }

  void free_vram() noexcept {
    encoder.reset();
    ops.reset();
    ctx.reset();
  }
};

}

namespace serve {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_serve_usage.data(), 1, k_serve_usage.size(), stdout);
      return 0;
    }
  }

  std::string host = "127.0.0.1";
  int port = 8765;
  if (const std::string ls = os::env_var("TELA_LISTEN"); !ls.empty()) {
    std::tie(host, port) = vk_flags::parse_listen_addr(ls);
  }
  int device = 0;
  fs::path checkpoint, models_dir;
  std::string quant = "bf16";
  int group_size = 32;
  bool has_api_key = false;
  bool has_api_key_file = false;
  std::string raw_api_key;
  std::string api_key_file;

  for (vk_flags::FlagCursor cur{args, "serve", 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, port) || port <= 0 || port > 65535) {
        throw std::runtime_error("serve: --port must be in 1..65535");
      }
    } else if (key == "listen") {
      std::tie(host, port) = vk_flags::parse_listen_addr(cur.need(key, eq));
    } else if (key == "device") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, device) || device < 0) {
        throw std::runtime_error("serve: --device must be a non-negative integer");
      }
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "checkpoint") {
      checkpoint = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "quant") {
      const std::string val = cur.need(key, eq);
      const vk_flags::QuantChoice qc = vk_flags::parse_quant_spec(val);
      if (qc.part == "dit" || qc.part == "text") quant = val;
    } else if (key == "group-size") {
      const std::string val = cur.need(key, eq);
      group_size = parse::number<int>("--group-size", val, val);
    } else if (key == "api-key") {
      has_api_key = true;
      raw_api_key = cur.need(key, eq);
    } else if (key == "api-key-file") {
      has_api_key_file = true;
      api_key_file = cur.need(key, eq);
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (vk_flags::is_cuda_only_serve_flag(key)) {
      vk_flags::reject_cuda_only_flag("serve", key);
    } else {
      throw std::runtime_error("serve: unknown flag '--" + key + "'");
    }
  }
  const std::string api_key =
      auth::resolve_key(has_api_key, raw_api_key, has_api_key_file, api_key_file, os::env_var("TELA_API_KEY"));
  if (!checkpoint.empty() && !models_dir.empty() && !fs::exists(checkpoint)) {
    const auto roots = parse::model_search_roots(models_dir);
    checkpoint = parse::resolve_model(checkpoint, "diffusion_models", roots, "checkpoint", true, false);
  }

  ServerState state;
  state.device = device;
  state.quant = quant;
  state.group_size = group_size;
  state.checkpoint = checkpoint;

  if (!checkpoint.empty()) {
    std::lock_guard<std::mutex> lk(state.mu);
    state.ensure_loaded(checkpoint, quant, group_size);
  }

  httplib::Server svr;
  svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(state.mu);
    const auto devs = vk::enumerate_devices();
    json gpu = json::object();
    if (state.ctx && state.ctx->valid()) {
      const auto mem = state.ctx->memory_info();
      gpu = {
          {"ok", true},
          {"name", state.ctx->info().name},
          {"driver", state.ctx->info().driver_name},
          {"api_version", vk::format_api_version(state.ctx->info().api_version)},
          {"vram_free_mb", mem.free_bytes >> 20},
          {"vram_total_mb", mem.total_bytes >> 20},
          {"coop_mat_fp16", state.ctx->info().has_coop_mat_fp16},
          {"coop_mat_int8", state.ctx->info().has_coop_mat_int8},
      };
    } else if (device >= 0 && std::size_t(device) < devs.size()) {
      const auto& d = devs[std::size_t(device)];
      gpu = {
          {"ok", true},
          {"name", d.name},
          {"driver", d.driver_name},
          {"api_version", vk::format_api_version(d.api_version)},
          {"vram_free_mb", d.vram_free_bytes >> 20},
          {"vram_total_mb", d.vram_total_bytes >> 20},
          {"coop_mat_fp16", d.has_coop_mat_fp16},
          {"coop_mat_int8", d.has_coop_mat_int8},
      };
    } else {
      gpu = {{"ok", false}};
    }
    write_json(res, 200,
               {{"ok", true},
                {"version", TELA_VERSION},
                {"abi_version", TELA_ABI_VERSION},
                {"backend", "vulkan"},
                {"loaded", state.encoder != nullptr},
                {"checkpoint", state.checkpoint.string()},
                {"quant", state.quant},
                {"gpu", std::move(gpu)}});
  });

  svr.Get("/devices", [&](const httplib::Request&, httplib::Response& res) {
    json list = json::array();
    for (const auto& d : vk::enumerate_devices()) {
      list.push_back({{"index", d.index},
                      {"name", d.name},
                      {"type", vk::device_type_name(d.device_type)},
                      {"driver", d.driver_name},
                      {"api_version", vk::format_api_version(d.api_version)},
                      {"vram_free_mb", d.vram_free_bytes >> 20},
                      {"vram_total_mb", d.vram_total_bytes >> 20},
                      {"coop_mat_fp16", d.has_coop_mat_fp16},
                      {"coop_mat_int8", d.has_coop_mat_int8}});
    }
    write_json(res, 200, {{"devices", std::move(list)}});
  });

  svr.Post("/v1/encode", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, api_key)) {
      write_json(res, 401, {{"error", "unauthorized"}});
      return;
    }
    try {
      const json body = json::parse(req.body);
      if (!body.contains("tokens") || !body["tokens"].is_array() || body["tokens"].empty()) {
        write_json(res, 400, {{"error", "missing non-empty 'tokens' integer array"}});
        return;
      }
      std::vector<std::int32_t> ids;
      ids.reserve(body["tokens"].size());
      for (const auto& t : body["tokens"]) ids.push_back(t.get<std::int32_t>());
      const bool kv_flag = body.value("kv_cache", false);
      const bool ret_vals = body.value("return_values", false);

      std::lock_guard<std::mutex> lk(state.mu);
      const fs::path ckpt = body.contains("checkpoint") ? parse::path_from_utf8(body["checkpoint"].get<std::string>())
                                                        : state.checkpoint;
      if (ckpt.empty()) {
        write_json(res, 400, {{"error", "no checkpoint loaded; pass --checkpoint or JSON 'checkpoint'"}});
        return;
      }
      const std::string qfmt = body.value("quant", state.quant);
      const int gsz = body.value("group_size", state.group_size);
      state.ensure_loaded(ckpt, qfmt, gsz);

      const auto t0 = std::chrono::steady_clock::now();
      std::vector<BF16> out;
      if (kv_flag) {
        vk_nn::KVCache kv(*state.ctx, state.encoder->config().layers, static_cast<int>(ids.size()),
                          state.encoder->config().kv_heads, state.encoder->config().head_dim);
        out = state.encoder->encode(*state.ctx, *state.ops, ids, &kv);
      } else {
        out = state.encoder->encode(*state.ctx, *state.ops, ids);
      }
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      double sum = 0.0, sq = 0.0;
      for (BF16 v : out) {
        const double f = double(host_dtype::bf16_to_float(v));
        sum += f;
        sq += f * f;
      }
      json reply = {
          {"ok", true},
          {"backend", "vulkan"},
          {"model", "qwen3vl_vk"},
          {"seq_len", ids.size()},
          {"hidden", state.encoder->config().hidden},
          {"dtype", "bf16"},
          {"elapsed_ms", elapsed_ms},
          {"mean", out.empty() ? 0.0 : (sum / double(out.size()))},
          {"norm_l2", std::sqrt(sq)},
      };
      if (ret_vals) {
        json arr = json::array();
        for (BF16 v : out) arr.push_back(host_dtype::bf16_to_float(v));
        reply["hidden_states"] = std::move(arr);
      }
      write_json(res, 200, reply);
    } catch (const std::exception& e) {
      write_json(res, 500, {{"error", e.what()}});
    }
  });

  svr.Post("/v1/quantize", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, api_key)) {
      write_json(res, 401, {{"error", "unauthorized"}});
      return;
    }
    try {
      const json body = json::parse(req.body);
      const fs::path in_p = body.at("in").get<std::string>();
      const fs::path out_p = body.at("out").get<std::string>();
      const std::string fmt = body.value("format", "int8");
      const int gsz = body.value("group_size", 32);
      const QuantizeSummary s = quantize_checkpoint(in_p, out_p, fmt, gsz);
      write_json(res, 200,
                 {{"ok", true},
                  {"output", s.output.string()},
                  {"format", s.format},
                  {"quantized_tensors", s.quantized_tensors},
                  {"copied_tensors", s.copied_tensors},
                  {"input_bytes", s.input_bytes},
                  {"output_bytes", s.output_bytes}});
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", e.what()}});
    }
  });

  svr.Post("/free", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, api_key)) {
      write_json(res, 401, {{"error", "unauthorized"}});
      return;
    }
    std::lock_guard<std::mutex> lk(state.mu);
    state.free_vram();
    write_json(res, 200, {{"ok", true}, {"freed", true}});
  });

  svr.Post("/v1/render", [&](const httplib::Request& req, httplib::Response& res) {
    if (!check_auth(req, api_key)) {
      write_json(res, 401, {{"error", "unauthorized"}});
      return;
    }
    try {
      const json body = json::parse(req.body);
      std::lock_guard<std::mutex> lk(state.mu);
      const fs::path ckpt = body.contains("checkpoint") ? parse::path_from_utf8(body["checkpoint"].get<std::string>())
                                                        : state.checkpoint;
      if (ckpt.empty()) {
        write_json(res, 501,
                   {{"error", "pass a Vulkan diffusion_vk 'checkpoint', or build with -DTELA_BACKEND=cuda for upstream families"}});
        return;
      }
      bool is_diff = false;
      const char* family = nullptr;
      {
        Safetensors probe(ckpt);
        if (diffusion_vk::Config::matches(probe)) is_diff = true;
        else if (h3_vk::Config::matches(probe)) family = "h3";
        else if (ideogram4_vk::Config::matches(probe)) family = "ideogram4";
        else if (seedvr2_vk::Config::matches(probe)) family = "seedvr2";
        else if (relayvsr_vk::Config::matches(probe)) family = "relayvsr";
        if (!is_diff && !family) {
          write_json(res, 400, {{"error", "unrecognized checkpoint family"}});
          return;
        }
      }
      if (family) {
        const fs::path out_p = parse::path_from_utf8(body.value("output", "out.safetensors"));
        const int w = body.value("width", 64);
        const int h = body.value("height", 64);
        const int f = body.value("frames", 1);
        state.ensure_ctx();
        std::vector<float> lat;
        std::vector<std::int64_t> shape;
        const auto t0 = std::chrono::steady_clock::now();
        if (std::string_view(family) == "h3") {
          const auto dit = h3_vk::Dit::load(*state.ctx, ckpt);
          const int lc = dit.config().video_in / 4, lh = std::max(2, h / 16), lw = std::max(2, w / 16);
          lat = dit.forward_latent(*state.ctx, *state.ops, std::vector<float>(std::size_t(lc) * f * lh * lw, 0.0f), {},
                                   f, lh, lw, 1.0f, 0);
          shape = {lc, f, lh, lw};
        } else if (std::string_view(family) == "ideogram4") {
          const auto dit = ideogram4_vk::Dit::load(*state.ctx, ckpt);
          const int gh = std::max(1, h / 16), gw = std::max(1, w / 16);
          lat = dit.forward_latent(*state.ctx, *state.ops,
                                   std::vector<float>(std::size_t(gh) * gw * dit.config().in_channels, 0.0f),
                                   std::vector<float>(std::size_t(dit.config().llm_features_dim), 0.0f), gh, gw, 0.5f);
          shape = {gh * gw, dit.config().in_channels};
        } else if (std::string_view(family) == "seedvr2") {
          const auto dit = seedvr2_vk::Dit::load(*state.ctx, ckpt);
          const int lh = std::max(2, h / 16), lw = std::max(2, w / 16);
          const int vr = f * (lh / 2) * (lw / 2);
          lat = dit.forward_latent(*state.ctx, *state.ops, std::vector<float>(std::size_t(vr) * dit.config().vid_in_cols, 0.0f),
                                   f, lh, lw, 1000.0f, false);
          shape = {vr, dit.config().vid_out_rows};
        } else {
          const auto dit = relayvsr_vk::Dit::load(*state.ctx, ckpt);
          const int lh = std::max(2, h / 16), lw = std::max(2, w / 16);
          lat = dit.forward_latent(*state.ctx, *state.ops,
                                   std::vector<float>(std::size_t(dit.config().in_channels) * f * lh * lw, 0.0f), {}, f,
                                   lh, lw, 1000.0f);
          shape = {dit.config().out_channels, f, lh, lw};
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::error_code ec;
        if (!out_p.parent_path().empty()) fs::create_directories(out_p.parent_path(), ec);
        const std::vector<std::pair<std::string, TensorView>> tensors = {
            {"video", {Dtype::f32, shape, reinterpret_cast<const std::byte*>(lat.data()), lat.size() * 4, 0}},
        };
        const std::vector<std::pair<std::string, std::string>> meta = {
            {"format", "tela_av_latent_v1"}, {"backend", "vulkan"}, {"family", family}};
        write_safetensors(out_p, tensors, meta);
        write_json(res, 200, {{"ok", true}, {"backend", "vulkan"}, {"family", family}, {"output", out_p.string()},
                              {"total_ms", ms}});
        return;
      }
      const std::string qfmt = body.value("quant", state.quant);
      const int gsz = body.value("group_size", state.group_size);
      const fs::path out_p = parse::path_from_utf8(body.value("output", "out.png"));
      const double fps = body.value("fps", 24.0);

      diffusion_vk::RenderRequest rreq;
      rreq.width = body.value("width", 64);
      rreq.height = body.value("height", 64);
      rreq.frames = body.value("frames", 1);
      rreq.steps = body.value("steps", 4);
      rreq.seed = body.value("seed", std::uint64_t{0});
      rreq.shift = body.value("shift", 1.0f);
      rreq.cfg_scale = body.value("cfg", 1.0f);

      state.ensure_ctx();
      const auto pipe = diffusion_vk::Pipeline::load(*state.ctx, ckpt, parse_weight_format(qfmt), gsz);
      const auto out = pipe.render(*state.ctx, *state.ops, rreq);
      save_diffusion_output(out, out_p, fps);

      write_json(res, 200,
                 {{"ok", true},
                  {"backend", "vulkan"},
                  {"output", out_p.string()},
                  {"width", out.width},
                  {"height", out.height},
                  {"frames", out.frames},
                  {"steps", rreq.steps},
                  {"seed", rreq.seed},
                  {"dit_ms", out.dit_ms},
                  {"vae_ms", out.vae_ms},
                  {"total_ms", out.total_ms}});
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", e.what()}});
    }
  });

  g_active_server.store(&svr, std::memory_order_release);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  int bound_port = port;
  if (port == 0) {
    bound_port = svr.bind_to_any_port(host);
    if (bound_port <= 0) {
      g_active_server.store(nullptr, std::memory_order_release);
      throw std::runtime_error("serve: failed to bind " + host + ":0");
    }
  } else if (!svr.bind_to_port(host, port)) {
    g_active_server.store(nullptr, std::memory_order_release);
    throw std::runtime_error("serve: failed to bind " + host + ":" + std::to_string(port));
  }
  std::printf("tela serve (vulkan) listening on http://%s:%d\n", host.c_str(), bound_port);
  std::fflush(stdout);
  const bool ok = svr.listen_after_bind();
  g_active_server.store(nullptr, std::memory_order_release);
  return ok ? 0 : 1;
}
}

}

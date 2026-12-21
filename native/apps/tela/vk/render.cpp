#include "commands.h"

#include "core/dtype.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/qwen3vl/vk.h"
#include "nn/vk.h"

#include <chrono>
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

constexpr std::string_view k_render_usage =
    "usage: tela render --checkpoint <qwen3vl.safetensors> --tokens <id0,id1,...|@file>\n"
    "                   [--quant bf16|int8|int4|nvfp4] [--group-size <n>] [--kv-cache]\n"
    "                   [--device <n>] [-o <hidden_states.safetensors>]\n"
    "note:  On the Vulkan backend, render runs Qwen3VL text hidden-state encoding.\n"
    "       Full image/video diffusion rendering (H3/Ideogram4/SeedVR2/RelayVSR) requires -DTELA_BACKEND=cuda.\n";

std::vector<std::int32_t> parse_tokens(std::string_view spec) {
  std::string body;
  if (spec.starts_with("@")) {
    const fs::path p(spec.substr(1));
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("render: cannot open tokens file " + p.string());
    body.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  } else {
    body.assign(spec);
  }
  std::vector<std::int32_t> ids;
  std::size_t i = 0;
  while (i < body.size()) {
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n' ||
                               body[i] == ',')) {
      ++i;
    }
    if (i >= body.size()) break;
    std::size_t j = i;
    while (j < body.size() && body[j] != ',' && body[j] != ' ' && body[j] != '\t' && body[j] != '\r' &&
           body[j] != '\n') {
      ++j;
    }
    ids.push_back(parse::number<std::int32_t>("--tokens", body.substr(i, j - i), body.substr(i, j - i)));
    i = j;
  }
  if (ids.empty()) throw std::runtime_error("render: --tokens must contain at least one integer token ID");
  return ids;
}

}

namespace render {
int run(const std::vector<std::string>& args) {
  fs::path checkpoint, output = "hidden_states.safetensors";
  std::string tokens_spec;
  std::string quant = "bf16";
  int group_size = 32;
  int device = 0;
  bool use_kv_cache = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_render_usage.data(), 1, k_render_usage.size(), stdout);
      return 0;
    }
    if (arg == "-o") {
      if (i + 1 >= args.size()) throw std::runtime_error("render: -o requires a path");
      output = args[++i];
      continue;
    }
    const std::size_t eq = arg.find('=');
    const std::string_view flag = eq == std::string_view::npos ? arg : arg.substr(0, eq);
    auto need_val = [&]() -> std::string {
      if (eq != std::string_view::npos) return std::string(arg.substr(eq + 1));
      if (i + 1 >= args.size()) throw std::runtime_error("render: missing value for " + std::string(flag));
      return args[++i];
    };
    if (flag == "--checkpoint") checkpoint = need_val();
    else if (flag == "--tokens") tokens_spec = need_val();
    else if (flag == "--quant") quant = need_val();
    else if (flag == "--group-size") {
      const std::string val = need_val();
      group_size = parse::number<int>("--group-size", val, val);
    } else if (flag == "--device") {
      const std::string val = need_val();
      device = parse::number<int>("--device", val, val);
    }
    else if (flag == "--kv-cache") use_kv_cache = eq == std::string_view::npos ? true : parse::toggle("kv-cache", need_val());
    else if (flag == "--output") output = need_val();
    else if (flag == "--prompt" || flag == "--size" || flag == "--frames" || flag == "--steps") {
      throw std::runtime_error(
          "render: diffusion flag '" + std::string(flag) +
          "' requires a CUDA build (-DTELA_BACKEND=cuda); on Vulkan pass --checkpoint <qwen3vl.safetensors> --tokens <csv>");
    } else {
      throw std::runtime_error("render: unknown flag '" + std::string(arg) + "'");
    }
  }

  if (checkpoint.empty()) {
    throw std::runtime_error("render: --checkpoint <qwen3vl.safetensors> is required on the Vulkan backend");
  }
  if (tokens_spec.empty()) {
    throw std::runtime_error("render: --tokens <id0,id1,...|@file> is required on the Vulkan backend");
  }

  const auto fmt = parse_weight_format(quant);
  const auto ids = parse_tokens(tokens_spec);

  vk::Context ctx(device);
  vk_ops::Kernels ops(ctx);
  const auto t_load0 = std::chrono::steady_clock::now();
  const auto enc = qwen3vl_vk::Encoder::load(ctx, checkpoint, fmt, group_size);
  const double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

  const auto t_enc0 = std::chrono::steady_clock::now();
  std::vector<BF16> hidden;
  if (use_kv_cache) {
    vk_nn::KVCache kv(ctx, enc.config().layers, static_cast<int>(ids.size()), enc.config().kv_heads,
                      enc.config().head_dim);
    hidden = enc.encode(ctx, ops, ids, &kv);
  } else {
    hidden = enc.encode(ctx, ops, ids);
  }
  const double enc_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

  std::error_code ec;
  if (!output.parent_path().empty()) fs::create_directories(output.parent_path(), ec);
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"hidden_states",
       {Dtype::bf16,
        {static_cast<std::int64_t>(ids.size()), static_cast<std::int64_t>(enc.config().hidden)},
        reinterpret_cast<const std::byte*>(hidden.data()),
        hidden.size() * sizeof(BF16),
        0}},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {
      {"backend", "vulkan"},
      {"device", ctx.info().name},
      {"model", "qwen3vl_vk"},
      {"quant", parse::ascii_lower(quant)},
      {"kv_cache", use_kv_cache ? "true" : "false"},
  };
  write_safetensors(output, tensors, meta);
  std::printf("saved %s (tokens=%zu, hidden=%d, quant=%s, load=%.1f ms, encode=%.2f ms, gpu=%s)\n",
              output.string().c_str(), ids.size(), enc.config().hidden, parse::ascii_lower(quant).c_str(), load_ms,
              enc_ms, ctx.info().name.c_str());
  return 0;
}
}

}

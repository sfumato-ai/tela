#include "commands.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "lora/vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

constexpr std::string_view k_quantize_usage =
    "usage: tela quantize --in <checkpoint.safetensors> -o <out.safetensors>\n"
    "                     [--format int4|int8|nvfp4] [--group-size <n>] [--lora <file>[:strength[:fold]]]\n"
    "                     [--keep-int8-blocks <csv>] [--av-lambda <f>] [--hadamard [on|off|16]]\n"
    "                     [--models <dir>] [--device <n>] [--offline]\n";

constexpr float k_e2m1_max = 6.0f;
constexpr float k_ue4m3_max = 448.0f;
constexpr float k_scale_min = 1e-12f;

void fwht16_inplace(float* x) noexcept {
  for (int len = 1; len < 16; len <<= 1) {
    for (int i = 0; i < 16; i += len * 2) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  for (int i = 0; i < 16; ++i) x[i] *= 0.25f;
}

std::uint8_t quant_encode_e2m1(float x) noexcept {
  const std::uint32_t bits = host_dtype::f32_bits(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 28u) & 0x8u);
  const float a = host_dtype::bits_f32(bits & 0x7FFFFFFFu);
  if (!(a >= 0.0f)) return sign;
  std::uint8_t mag = 7u;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a <= 5.0f) mag = 6u;
  return static_cast<std::uint8_t>(sign | mag);
}

std::uint8_t quant_encode_ue4m3(float x) noexcept {
  if (!(x > 0.0f)) return 0u;
  if (x >= k_ue4m3_max) return 0x7Eu;
  const std::uint32_t bits = host_dtype::f32_bits(x);
  const int fp32_exp = static_cast<int>((bits >> 23u) & 0xFFu) - 127;
  if (fp32_exp < -6) {
    const int mant = static_cast<int>(std::lround(x * 512.0f));
    if (mant <= 0) return 0u;
    if (mant >= 8) return 0x08u;
    return static_cast<std::uint8_t>(mant);
  }
  const int e = fp32_exp + 7;
  const float mant_norm = x / std::ldexp(1.0f, fp32_exp);
  int m = static_cast<int>(std::lround((mant_norm - 1.0f) * 8.0f));
  int exp_out = e;
  if (m >= 8) {
    m = 0;
    ++exp_out;
  }
  if (exp_out >= 15 && m >= 7) return 0x7Eu;
  if (exp_out > 15) return 0x7Eu;
  return static_cast<std::uint8_t>((exp_out << 3) | m);
}

bool should_quantize_tensor(std::string_view name, const TensorView& tv) {
  if (tv.shape.size() != 2) return false;
  if (tv.dtype != Dtype::f32 && tv.dtype != Dtype::f16 && tv.dtype != Dtype::bf16) return false;
  if (name.find("embed_tokens") != std::string_view::npos) return false;
  if (name.find("norm") != std::string_view::npos) return false;
  return name.ends_with(".weight");
}

std::string replace_suffix(std::string_view name, std::string_view old_suf, std::string_view new_suf) {
  if (name.ends_with(old_suf)) {
    return std::string(name.substr(0, name.size() - old_suf.size())) + std::string(new_suf);
  }
  return std::string(name) + std::string(new_suf);
}

int extract_block_index(std::string_view name) noexcept {
  for (std::string_view tag : {"blocks.", "layers."}) {
    const std::size_t pos = name.find(tag);
    if (pos == std::string_view::npos) continue;
    const std::size_t start = pos + tag.size();
    std::size_t end = start;
    while (end < name.size() && name[end] >= '0' && name[end] <= '9') ++end;
    if (end > start) {
      int idx = -1;
      if (vk_flags::read_integer(name.substr(start, end - start), idx)) return idx;
    }
  }
  return -1;
}

}

QuantizeSummary quantize_checkpoint(const std::filesystem::path& input, const std::filesystem::path& output,
                                    std::string_view format_in, int group_size) {
  QuantizeOptions opts;
  opts.format = std::string(format_in);
  opts.group_size = group_size;
  return quantize_checkpoint(input, output, opts);
}

QuantizeSummary quantize_checkpoint(const std::filesystem::path& input, const std::filesystem::path& output,
                                    const QuantizeOptions& opts) {
  const std::string fmt = parse::ascii_lower(opts.format);
  if (fmt != "int8" && fmt != "int4" && fmt != "nvfp4") {
    throw std::invalid_argument("quantize: unsupported format '" + opts.format +
                                "' (expected int8, int4, or nvfp4)");
  }
  if (fmt == "int4" && opts.group_size <= 0) {
    throw std::invalid_argument("quantize: --group-size must be positive");
  }

  const vk_lora::Stack lora_stack = opts.loras.empty() ? vk_lora::Stack{} : vk_lora::Stack::load(opts.loras);

  Safetensors st(input);
  QuantizeSummary sum;
  sum.output = output;
  sum.format = fmt;
  sum.input_bytes = st.total_bytes();

  std::vector<std::vector<std::byte>> owned;
  std::vector<std::pair<std::string, TensorView>> out_tensors;
  out_tensors.reserve(st.names().size() * 3);

  for (const std::string& name : st.names()) {
    const TensorView& tv = st.at(name);
    if (!should_quantize_tensor(name, tv)) {
      out_tensors.push_back({name, tv});
      ++sum.copied_tensors;
      continue;
    }

    const int rows = static_cast<int>(tv.shape[0]);
    const int cols = static_cast<int>(tv.shape[1]);
    std::vector<float> vals = read_as<float>(st, name);
    if (!lora_stack.empty()) {
      std::vector<BF16> w_bf16(vals.size());
      for (std::size_t i = 0; i < vals.size(); ++i) w_bf16[i] = host_dtype::float_to_bf16(vals[i]);
      if (lora_stack.fold_into_bf16(name, w_bf16, rows, cols)) {
        for (std::size_t i = 0; i < vals.size(); ++i) vals[i] = host_dtype::bf16_to_float(w_bf16[i]);
        ++sum.folded_lora_tensors;
      }
    }

    const int blk_idx = extract_block_index(name);
    const bool keep_i8 = (blk_idx >= 0 && blk_idx < 64 && ((opts.keep_int8_blocks_mask >> blk_idx) & 1ULL) != 0ULL);
    const std::string eff_fmt = keep_i8 ? std::string("int8") : fmt;
    if (keep_i8) ++sum.kept_int8_tensors;
    ++sum.quantized_tensors;

    if (eff_fmt == "int8") {
      owned.emplace_back(std::size_t(rows) * std::size_t(cols));
      auto* q = reinterpret_cast<std::int8_t*>(owned.back().data());
      owned.emplace_back(std::size_t(rows) * sizeof(float));
      auto* scales = reinterpret_cast<float*>(owned.back().data());

      for (int r = 0; r < rows; ++r) {
        const float* row = vals.data() + std::size_t(r) * std::size_t(cols);
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::abs(row[c]));
        const float sc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        scales[r] = sc;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int c = 0; c < cols; ++c) {
          const int v = static_cast<int>(std::lround(row[c] * inv));
          q[std::size_t(r) * std::size_t(cols) + std::size_t(c)] =
              static_cast<std::int8_t>(std::clamp(v, -127, 127));
        }
      }
      out_tensors.push_back(
          {name, {Dtype::i8, {rows, cols}, owned[owned.size() - 2].data(), owned[owned.size() - 2].size(), 0}});
      out_tensors.push_back({replace_suffix(name, ".weight", ".weight_scale"),
                             {Dtype::f32, {rows}, owned.back().data(), owned.back().size(), 0}});
    } else if (eff_fmt == "int4") {
      if (opts.hadamard && (cols % 16) == 0) {
        for (int r = 0; r < rows; ++r) {
          float* row = vals.data() + std::size_t(r) * std::size_t(cols);
          for (int c = 0; c < cols; c += 16) fwht16_inplace(row + c);
        }
      }
      const int groups = static_cast<int>(div_up(cols, opts.group_size));
      const std::size_t row_words = div_up(std::size_t(cols), std::size_t(8));
      const std::size_t row_bytes = row_words * sizeof(std::uint32_t);
      owned.emplace_back(std::size_t(rows) * row_bytes, std::byte{0});
      auto* words = reinterpret_cast<std::uint32_t*>(owned.back().data());
      owned.emplace_back(std::size_t(rows) * std::size_t(groups) * sizeof(float));
      auto* scales = reinterpret_cast<float*>(owned.back().data());

      for (int r = 0; r < rows; ++r) {
        const float* row = vals.data() + std::size_t(r) * std::size_t(cols);
        std::uint32_t* dst_row = words + std::size_t(r) * row_words;
        for (int g = 0; g < groups; ++g) {
          const int c0 = g * opts.group_size;
          const int c1 = std::min(c0 + opts.group_size, cols);
          float amax = 0.0f;
          for (int c = c0; c < c1; ++c) amax = std::max(amax, std::abs(row[c]));
          const float sc = amax > 0.0f ? (amax / 7.0f) : 1.0f;
          scales[std::size_t(r) * std::size_t(groups) + std::size_t(g)] = sc;
          const float inv = amax > 0.0f ? (7.0f / amax) : 0.0f;
          for (int c = c0; c < c1; ++c) {
            const int v = std::clamp(static_cast<int>(std::lround(row[c] * inv)), -7, 7);
            dst_row[std::size_t(c) >> 3u] |=
                (std::uint32_t(static_cast<std::int8_t>(v)) & 0xFu) << ((std::size_t(c) & 7u) * 4u);
          }
        }
      }
      out_tensors.push_back(
          {name,
           {Dtype::u8, {rows, static_cast<std::int64_t>(row_bytes)}, owned[owned.size() - 2].data(),
            owned[owned.size() - 2].size(), 0}});
      out_tensors.push_back({replace_suffix(name, ".weight", ".weight_scale"),
                             {Dtype::f32, {rows, groups}, owned.back().data(), owned.back().size(), 0}});
    } else {
      const int blocks = static_cast<int>(div_up(cols, 16));
      float global_amax = 0.0f;
      for (float v : vals) global_amax = std::max(global_amax, std::abs(v));
      const float gscale =
          global_amax > 0.0f ? std::max(global_amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;

      const std::size_t row_words = div_up(std::size_t(cols), std::size_t(8));
      const std::size_t row_bytes = row_words * sizeof(std::uint32_t);
      const std::size_t bs_bytes = std::size_t(rows) * std::size_t(blocks);
      owned.emplace_back(std::size_t(rows) * row_bytes, std::byte{0});
      auto* words = reinterpret_cast<std::uint32_t*>(owned.back().data());
      owned.emplace_back(bs_bytes, std::byte{0});
      auto* bscales = reinterpret_cast<std::uint8_t*>(owned.back().data());
      owned.emplace_back(sizeof(float), std::byte{0});
      std::memcpy(owned.back().data(), &gscale, sizeof(float));

      for (int r = 0; r < rows; ++r) {
        const float* row = vals.data() + std::size_t(r) * std::size_t(cols);
        std::uint32_t* dst_row = words + std::size_t(r) * row_words;
        for (int b = 0; b < blocks; ++b) {
          const int c0 = b * 16;
          const int c1 = std::min(c0 + 16, cols);
          float bamax = 0.0f;
          for (int c = c0; c < c1; ++c) bamax = std::max(bamax, std::abs(row[c]));
          const float want_bs = (gscale > 0.0f && bamax > 0.0f) ? (bamax / (k_e2m1_max * gscale)) : 0.0f;
          const std::uint8_t bs_code = quant_encode_ue4m3(want_bs);
          bscales[std::size_t(r) * std::size_t(blocks) + std::size_t(b)] = bs_code;
          const float actual_bs = host_dtype::e4m3_to_float(bs_code) * gscale;
          const float inv = actual_bs > 0.0f ? (1.0f / actual_bs) : 0.0f;
          for (int c = c0; c < c1; ++c) {
            const std::uint8_t q = quant_encode_e2m1(row[c] * inv);
            dst_row[std::size_t(c) >> 3u] |= (std::uint32_t(q) & 0xFu) << ((std::size_t(c) & 7u) * 4u);
          }
        }
      }
      out_tensors.push_back({name,
                             {Dtype::u8, {rows, static_cast<std::int64_t>(row_bytes)},
                              owned[owned.size() - 3].data(), owned[owned.size() - 3].size(), 0}});
      out_tensors.push_back({replace_suffix(name, ".weight", ".weight_scale"),
                             {Dtype::u8, {rows, blocks}, owned[owned.size() - 2].data(),
                              owned[owned.size() - 2].size(), 0}});
      out_tensors.push_back({replace_suffix(name, ".weight", ".weight_global_scale"),
                             {Dtype::f32, {1}, owned.back().data(), sizeof(float), 0}});
    }
  }

  std::vector<std::pair<std::string, std::string>> meta = {
      {"tela_backend", "vulkan"},
      {"tela_quant_format", fmt},
      {"tela_quant_method", "rtn_absmax"},
      {"tela_hadamard", (fmt == "int4" && opts.hadamard) ? "16" : "off"},
  };
  if (fmt == "int4") meta.emplace_back("tela_quant_group_size", std::to_string(opts.group_size));

  std::error_code ec;
  if (!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path(), ec);
  write_safetensors(output, out_tensors, meta);
  sum.output_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(output, ec));
  return sum;
}

namespace quantize {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_quantize_usage.data(), 1, k_quantize_usage.size(), stdout);
      return 0;
    }
  }

  std::filesystem::path input, output, models_dir;
  QuantizeOptions opts;
  int device = 0;

  for (vk_flags::FlagCursor cur{args, "quantize", 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "in" || key == "checkpoint") {
      input = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "output") {
      output = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "format") {
      opts.format = cur.need(key, eq);
    } else if (key == "group-size") {
      const std::string val = cur.need(key, eq);
      opts.group_size = parse::number<int>("--group-size", val, val);
    } else if (key == "av-lambda") {
      const std::string val = cur.need(key, eq);
      opts.av_lambda = parse::number<float>("--av-lambda", val, val);
      if (!std::isfinite(opts.av_lambda) || opts.av_lambda < 0.0f) {
        throw std::runtime_error("quantize: --av-lambda must be >= 0");
      }
    } else if (key == "hadamard") {
      const std::string low = parse::ascii_lower(cur.opt(eq));
      if (low == "off" || low == "none" || low == "0" || low == "false") opts.hadamard = false;
      else if (low == "on" || low == "16" || low == "1" || low == "true") opts.hadamard = true;
      else throw std::runtime_error("quantize: --hadamard must be on, off, or 16");
    } else if (key == "keep-int8-blocks") {
      opts.keep_int8_blocks_mask = vk_flags::parse_keep_int8_blocks_spec(cur.need(key, eq));
    } else if (key == "lora") {
      const std::string val = cur.need(key, eq);
      const std::string low = parse::ascii_lower(val);
      if (low == "none" || low == "off") opts.loras.clear();
      else opts.loras.push_back(vk_lora::parse_spec(val));
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "device") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, device) || device < 0) {
        throw std::runtime_error("quantize: --device must be a non-negative integer");
      }
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (vk_flags::is_cuda_only_quantize_flag(key)) {
      vk_flags::reject_cuda_only_flag("quantize", key);
    } else {
      throw std::runtime_error("quantize: unknown flag '--" + key + "'");
    }
  }

  if (input.empty()) throw std::runtime_error("quantize: --in <checkpoint.safetensors> is missing");
  if (output.empty()) throw std::runtime_error("quantize: -o <out.safetensors> is missing");
  const auto roots = parse::model_search_roots(models_dir);
  if (!std::filesystem::exists(input)) {
    input = parse::resolve_model(input, "diffusion_models", roots, "checkpoint", true, false);
  }
  for (auto& spec : opts.loras) {
    if (!std::filesystem::exists(spec.path)) {
      spec.path = parse::resolve_model(spec.path, "loras", roots, "lora", true, false);
    }
  }
  (void)device;

  const QuantizeSummary s = quantize_checkpoint(input, output, opts);
  std::printf(
      "quantized %s -> %s (format=%s, tensors=%d quantized / %d copied, kept_int8=%d, lora_folded=%d, %.2f MiB -> %.2f MiB)\n",
      input.string().c_str(), s.output.string().c_str(), s.format.c_str(), s.quantized_tensors, s.copied_tensors,
      s.kept_int8_tensors, s.folded_lora_tensors, double(s.input_bytes) / (1024.0 * 1024.0),
      double(s.output_bytes) / (1024.0 * 1024.0));
  return 0;
}
}

}

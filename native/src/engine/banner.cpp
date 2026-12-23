#include "engine/banner.h"

#include "core/os.h"
#include "tela/engine.h"

#include <format>
#include <string_view>
#include <vector>

namespace tela::engine {
namespace {

constexpr int k_label_width = 9;
constexpr int k_mark_rows = 5;

std::string scale_text(double scale) {
  std::string text = std::format("{:g}", scale);
  return text.find('.') == std::string::npos ? text + ".0" : text;
}

template <class Item>
std::string join(const std::vector<Item>& items, std::string_view sep, auto&& text) {
  std::string joined;
  for (const Item& item : items) {
    if (!joined.empty()) joined += sep;
    joined += text(item);
  }
  return joined;
}

std::string gib(std::size_t bytes) { return std::format("{:.1f} GiB", double(bytes) / double(std::size_t(1) << 30)); }

#ifndef TELA_BACKEND_VULKAN
std::string_view support_note(const Banner& b) noexcept {
  if (!b.kernel_image_ok) return " unsupported: no kernel image in this build";
  switch (b.profile.support) {
    case gpu::Support::unsupported: return " unsupported";
    case gpu::Support::untested:    return " untested (self-built, not verified)";
    case gpu::Support::tested:      return "";
  }
  return "";
}
#endif

std::string bayer_row_colour(int row) {
  if ((row & 1) == 0) {
    return std::format("  {}\xc2\xb7 {}\xe2\x96\x91 {}\xe2\x96\x92 {}\xe2\x96\x93{}\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88{}   ",
                       palette::smoke600, palette::smoke500, palette::smoke400, palette::smoke300, palette::bone100,
                       palette::reset);
  }
  return std::format("   {}\xe2\x96\x91 {}\xe2\x96\x92 {}\xe2\x96\x93{}\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88{}   ",
                     palette::smoke500, palette::smoke400, palette::smoke300, palette::bone100, palette::reset);
}

std::string_view bayer_row_ascii(int row) {
  return (row & 1) == 0 ? std::string_view("  . : = +###   ") : std::string_view("   : = +####   ");
}

}

bool has_colour(int fd) { return os::is_tty(fd) && os::env_var("NO_COLOR").empty(); }

std::string banner(const BannerSpec& b) {
  const std::string_view sep = b.is_colour ? " \xc2\xb7 " : " | ";
  std::string gpu = b.arch_tag.empty() ? std::format("{} ({}){}", b.gpu, gib(b.vram_bytes), b.support_note)
                                       : std::format("{} ({}, {}){}", b.gpu, b.arch_tag, gib(b.vram_bytes), b.support_note);
  if (!b.precision.empty()) gpu += std::format("{}{}", sep, b.precision);
  if (b.power_limit_w) gpu += std::format("{}{} W", sep, *b.power_limit_w);

  const std::string residency_text = b.residency.empty() ? std::string("resident") : b.residency;
  const std::string weights = std::format("{}{}{} {}", b.model, sep, gib(b.weights_bytes), residency_text);
  const std::string loras = b.loras.empty() ? "none" : join(b.loras, sep, [](const BannerLora& l) {
    return std::format("{} {} {}", l.name, scale_text(l.strength), l.is_branch ? "branch" : "fold");
  });
  std::string attention =
      b.is_spark ? std::format("Spark fidelity{}top-k {:.0f} %{}{} dense steps", sep, b.spark_topk * 100.0f, sep,
                               b.dense_steps)
                 : std::string("dense");
  if (!b.attention_extra.empty()) attention += std::format("{}{}", sep, b.attention_extra);
  const std::string memory =
      std::format("{} of {} in use{}arena {}", gib(b.peak_bytes), gib(b.vram_bytes), sep, gib(b.arena_bytes));
  const std::string license = std::format("BUSL-1.1 (free < $1M){}enterprise@scrapegraphai.com", sep);

  std::vector<std::pair<std::string_view, std::string>> fields;
  fields.reserve(7);
  fields.emplace_back("gpu", std::move(gpu));
  if (!b.preset.empty()) fields.emplace_back("preset", b.preset);
  fields.emplace_back("weights", std::move(weights));
  fields.emplace_back("LoRAs", std::move(loras));
  fields.emplace_back("attention", std::move(attention));
  fields.emplace_back("memory", std::move(memory));
  fields.emplace_back("license", std::move(license));

  constexpr std::string_view k_blank = "               ";
  auto gutter = [&](int row) -> std::string {
    if (row >= k_mark_rows) return std::string(k_blank);
    return b.is_colour ? bayer_row_colour(row) : std::string(bayer_row_ascii(row));
  };

  std::string text;
  if (b.is_colour) {
    text += std::format("{}{}sfumato \xc2\xb7 tela v{}{}  {}ready in {:.1f} s{}\n",
                        gutter(0), palette::bone_bold, TELA_VERSION, palette::reset, palette::smoke400, b.ready_s, palette::reset);
  } else {
    text += std::format("{}sfumato - tela v{}  ready in {:.1f} s\n", gutter(0), TELA_VERSION, b.ready_s);
  }

  for (std::size_t i = 0; i < fields.size(); ++i) {
    const std::string g = gutter(int(i + 1));
    const auto& [label, value] = fields[i];
    if (b.is_colour) {
      const std::string_view val_colour = label == "license" ? palette::smoke400 : palette::bone100;
      text += std::format("{}{}{:<{}}{}  {}{}{}", g, palette::smoke500, label, k_label_width, palette::reset,
                          val_colour, value, palette::reset);
    } else {
      text += std::format("{}{:<{}}  {}", g, label, k_label_width, value);
    }
    if (i + 1 < fields.size()) text += "\n";
  }
  return text;
}

#ifndef TELA_BACKEND_VULKAN
std::string banner(const Banner& b) {
  BannerSpec spec;
  spec.model = b.model;
  spec.preset = b.preset;
  spec.ready_s = b.ready_s;
  spec.gpu = b.gpu;
  spec.arch_tag = std::format("sm_{}", b.profile.facts.cc);
  spec.support_note = std::string(support_note(b));
  spec.precision = gpu::name(b.profile.precision);
  spec.power_limit_w = b.power_limit_w;
  spec.residency = b.profile.residency == gpu::Residency::park ? "parked" : "resident";
  if (b.total_blocks > 0) {
    if (b.resident_blocks < b.total_blocks) {
      spec.residency = std::format("streamed ({}/{})", b.resident_blocks, b.total_blocks);
    } else if (b.profile.residency != gpu::Residency::park) {
      spec.residency = std::format("resident ({}/{})", b.resident_blocks, b.total_blocks);
    }
  }
  spec.loras.reserve(b.loras.size());
  for (const lora::File& l : b.loras) {
    spec.loras.push_back({l.path.stem().string(), double(l.strength), l.apply == lora::Apply::branch});
  }
  const plan::Settings& a = b.attention;
  spec.is_spark = a.variant == plan::Variant::spark;
  spec.spark_topk = a.topk;
  spec.dense_steps = b.dense_steps;
  if (a.ref_cache != plan::RefCache::off) {
    spec.attention_extra = std::format("ref-cache {}", plan::ref_cache_mode_label(a));
  } else if (a.reuse_blocks > 0) {
    spec.attention_extra = std::format("reuse blocks 0-{}", a.reuse_blocks - 1);
  }
  spec.weights_bytes = b.weights_bytes;
  spec.arena_bytes = b.arena_bytes;
  spec.peak_bytes = b.peak_bytes;
  spec.vram_bytes = b.vram_bytes;
  spec.is_colour = b.is_colour;
  return banner(spec);
}
#endif

std::string render_line(const RenderLine& r) {
  std::string stages = std::format("DiT {:.1f}", r.dit_s);
  double other = r.total_s - r.dit_s;
  if (r.encode_s) stages += std::format(" \xc2\xb7 encode {:.1f}", *r.encode_s), other -= *r.encode_s;
  if (r.decode_s) stages += std::format(" \xc2\xb7 decode {:.1f}", *r.decode_s), other -= *r.decode_s;
  stages += std::format(" \xc2\xb7 other {:.1f}", other);
  const bool is_still = r.frames == 1 || r.output_s <= 0.0;
  std::string line = is_still
                         ? std::format("render \xc2\xb7 {} \xc2\xb7 still at {:.2f} MP \xc2\xb7 {:.1f} s ({})",
                                       r.name, r.megapixels, r.total_s, stages)
                         : std::format("render \xc2\xb7 {} \xc2\xb7 {:.1f} s at {:.2f} MP \xc2\xb7 {:.1f} s ({})",
                                       r.name, r.output_s, r.megapixels, r.total_s, stages);
  if (r.joules) line += std::format(" \xc2\xb7 {:.1f} kJ", *r.joules / 1000);
  if (!is_still) line += std::format(" \xc2\xb7 {:.1f} s per output second", r.total_s / r.output_s);
  if (!r.vae.empty()) line += std::format(" \xc2\xb7 vae {}", r.vae);
  return line;
}

}

#include "models/common/guidance_vk.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tela::vk_model {
namespace {

void tcfg_stream(const float* x, const float* cond, float* uncond, std::size_t count) {
  double uu = 0.0, cc = 0.0, uc = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double u = double(x[i]) - double(uncond[i]);
    const double c = double(x[i]) - double(cond[i]);
    uu += u * u;
    cc += c * c;
    uc += u * c;
  }
  const double tr = uu + cc;
  const double diff = uu - cc;
  const double lam1 = 0.5 * (tr + std::sqrt(diff * diff + 4.0 * uc * uc));
  double a = 0.0, b = 0.0;
  if (std::fabs(uc) > 1e-12) {
    a = lam1 - cc;
    b = uc;
  } else if (uu >= cc) {
    a = 1.0;
  } else {
    b = 1.0;
  }
  const double vn2 = a * a * uu + 2.0 * a * b * uc + b * b * cc;
  double ku = 1.0, kc = 0.0;
  if (vn2 > 1e-24) {
    const double proj = (a * uu + b * uc) / vn2;
    ku = proj * a;
    kc = proj * b;
  }
  for (std::size_t i = 0; i < count; ++i) {
    const double xi = double(x[i]);
    const double u = xi - double(uncond[i]);
    const double c = xi - double(cond[i]);
    uncond[i] = float(xi - (ku * u + kc * c));
  }
}

void zero_star_stream(const float* x, float* cond, const float* uncond, float cfg_scale, bool init_zero,
                      bool first_eval, std::size_t count) {
  if (init_zero && first_eval) {
    std::memcpy(cond, x, count * sizeof(float));
    return;
  }
  double dot = 0.0, den = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double vc = double(x[i]) - double(cond[i]);
    const double vu = double(x[i]) - double(uncond[i]);
    dot += vc * vu;
    den += vu * vu;
  }
  const double alpha = dot / (den + 1e-8);
  const double s = double(cfg_scale);
  for (std::size_t i = 0; i < count; ++i) {
    cond[i] = float(s * double(cond[i]) + (1.0 - s) * (alpha * double(uncond[i]) + (1.0 - alpha) * double(x[i])));
  }
}

void apg_stream(float* cond, const float* uncond, float cfg_scale, float eta, float norm_thresh, float momentum,
                float* mom_buf, bool has_mom, std::size_t count) {
  if (mom_buf) {
    for (std::size_t i = 0; i < count; ++i) {
      const float d = cond[i] - uncond[i];
      mom_buf[i] = has_mom ? (d + momentum * mom_buf[i]) : d;
    }
  }
  double dd = 0.0, dc = 0.0, cc = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double c = double(cond[i]);
    const double d = mom_buf ? double(mom_buf[i]) : (c - double(uncond[i]));
    dd += d * d;
    dc += d * c;
    cc += c * c;
  }
  const double nd = std::sqrt(dd);
  const double scale = (norm_thresh > 0.0f && nd > double(norm_thresh)) ? (double(norm_thresh) / (nd + 1e-8)) : 1.0;
  const double par_c = (cc > 0.0) ? ((scale * dc) / (cc + 1e-8)) : 0.0;
  const double g = double(cfg_scale) - 1.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double c = double(cond[i]);
    const double d = scale * (mom_buf ? double(mom_buf[i]) : (c - double(uncond[i])));
    const double pp = par_c * c;
    cond[i] = float(c + g * (double(eta) * pp + (d - pp)));
  }
}

void cfg_norm_stream(const float* cond, float* out, float strength, bool pre_cfg, int channels, std::size_t spatial) {
  if (channels <= 0 || spatial == 0 || strength <= 0.0f) return;
  for (std::size_t pos = 0; pos < spatial; ++pos) {
    double nc2 = 0.0, no2 = 0.0;
    for (int c = 0; c < channels; ++c) {
      const std::size_t idx = std::size_t(c) * spatial + pos;
      nc2 += double(cond[idx]) * double(cond[idx]);
      no2 += double(out[idx]) * double(out[idx]);
    }
    const double nc = std::sqrt(nc2);
    const double no = std::sqrt(no2);
    const double mult = pre_cfg ? (double(strength) * (nc / std::max(no, 1e-12)) + (1.0 - double(strength)))
                                : (std::min(1.0, nc / (no + 1e-8)) * double(strength));
    for (int c = 0; c < channels; ++c) {
      const std::size_t idx = std::size_t(c) * spatial + pos;
      out[idx] = float(double(out[idx]) * mult);
    }
  }
}

}

void parse_guidance_spec(GuidanceConfig& dst, std::string_view value) {
  const std::string low = parse::ascii_lower(parse::trim(value));
  if (low.empty()) {
    throw std::runtime_error("--guidance: wanted off, linear, zero-star[:zero-init], apg[:eta[:norm_thresh[:momentum]]], tcfg, or norm=<f>[:pre|:post]");
  }
  GuidanceConfig parsed;
  const auto tokens = parse::split(low, ',');
  bool has_mode = false, has_tcfg = false, has_norm = false;
  for (const std::string_view raw_tok : tokens) {
    const std::string_view tok = parse::trim(raw_tok);
    if (tok.empty()) throw std::runtime_error("--guidance: empty stage token");
    if (tok == "off" || tok == "none") {
      if (tokens.size() > 1) throw std::runtime_error("--guidance: 'off' cannot be combined with other stages");
      break;
    }
    if (tok == "tcfg") {
      if (has_tcfg) throw std::runtime_error("--guidance: duplicate 'tcfg' stage");
      parsed.tcfg = true;
      has_tcfg = true;
    } else if (tok.starts_with("norm=")) {
      if (has_norm) throw std::runtime_error("--guidance: duplicate 'norm' stage");
      const auto parts = parse::split(tok.substr(5), ':');
      if (parts.empty() || parts.size() > 2 || parts[0].empty()) {
        throw std::runtime_error("--guidance: wanted norm=<strength>[:pre|:post]");
      }
      const float s = parse::number<float>("--guidance", value, parts[0]);
      if (!(s >= 0.0f)) throw std::runtime_error("--guidance: norm strength must be >= 0");
      if (parts.size() == 2) {
        if (parts[1] == "pre") parsed.cfg_norm_pre = true;
        else if (parts[1] != "post") throw std::runtime_error("--guidance: norm modifier must be :pre or :post");
      }
      parsed.cfg_norm_strength = s;
      has_norm = true;
    } else {
      const auto parts = parse::split(tok, ':');
      if (parts[0] == "linear") {
        if (has_mode || parts.size() > 1) throw std::runtime_error("--guidance: invalid linear stage");
        parsed.mode = CfgMode::linear;
        has_mode = true;
      } else if (parts[0] == "zero-star" || parts[0] == "zero_star") {
        if (has_mode || parts.size() > 2) throw std::runtime_error("--guidance: invalid zero-star stage");
        if (parts.size() == 2 && parts[1] != "zero-init" && parts[1] != "zero_init") {
          throw std::runtime_error("--guidance: unknown zero-star modifier (wanted :zero-init)");
        }
        parsed.mode = CfgMode::zero_star;
        parsed.zero_star_init_zero = (parts.size() == 2);
        has_mode = true;
      } else if (parts[0] == "apg") {
        if (has_mode || parts.size() > 4) throw std::runtime_error("--guidance: wanted apg[:eta[:norm_thresh[:momentum]]]");
        parsed.mode = CfgMode::apg;
        parsed.apg_eta = parts.size() >= 2 ? parse::number<float>("--guidance", value, parts[1]) : 1.0f;
        parsed.apg_norm_threshold = parts.size() >= 3 ? parse::number<float>("--guidance", value, parts[2]) : 5.0f;
        parsed.apg_momentum = parts.size() >= 4 ? parse::number<float>("--guidance", value, parts[3]) : 0.0f;
        if (parsed.apg_norm_threshold < 0.0f) throw std::runtime_error("--guidance: apg norm_threshold must be >= 0");
        has_mode = true;
      } else {
        throw std::runtime_error("--guidance: unknown stage '" + std::string(tok) + "'");
      }
    }
  }
  dst.mode = parsed.mode;
  dst.zero_star_init_zero = parsed.zero_star_init_zero;
  dst.apg_eta = parsed.apg_eta;
  dst.apg_norm_threshold = parsed.apg_norm_threshold;
  dst.apg_momentum = parsed.apg_momentum;
  dst.tcfg = parsed.tcfg;
  dst.cfg_norm_strength = parsed.cfg_norm_strength;
  dst.cfg_norm_pre = parsed.cfg_norm_pre;
}

void parse_slg_spec(GuidanceConfig& dst, std::string_view value, int max_blocks) {
  const std::string low = parse::ascii_lower(parse::trim(value));
  if (low.empty()) {
    throw std::runtime_error("--slg: wanted off or <blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]");
  }
  GuidanceConfig parsed;
  if (low != "off" && low != "none") {
    const auto parts = parse::split(low, ':');
    const std::string_view bsv = parse::trim(parts[0]);
    if (bsv.empty() || bsv == "off" || bsv == "none") {
      throw std::runtime_error("--slg: missing block indices before ':'");
    }
    const int cap = std::clamp(max_blocks, 1, 64);
    for (const std::string_view raw_tok : parse::split(bsv, ',')) {
      const std::string_view tok = parse::trim(raw_tok);
      if (tok.empty()) throw std::runtime_error("--slg: empty block index");
      const std::size_t dots = tok.find("..");
      int lo = 0, hi = 0;
      if (dots == std::string_view::npos) {
        lo = hi = parse::number<int>("--slg", value, tok);
      } else {
        if (tok.find("..", dots + 2) != std::string_view::npos) throw std::runtime_error("--slg: invalid block range");
        lo = parse::number<int>("--slg", value, parse::trim(tok.substr(0, dots)));
        hi = parse::number<int>("--slg", value, parse::trim(tok.substr(dots + 2)));
        if (lo > hi) throw std::runtime_error("--slg: block range must satisfy start <= end");
      }
      if (lo < 0 || hi >= cap) throw std::runtime_error("--slg: block index out of range");
      for (int b = lo; b <= hi; ++b) parsed.slg_block_mask |= (std::uint64_t{1} << b);
    }
    parsed.slg_scale = 3.0f;
    for (std::size_t i = 1; i < parts.size(); ++i) {
      const std::string_view mod = parse::trim(parts[i]);
      const std::size_t eq = mod.find('=');
      if (mod.empty() || eq == std::string_view::npos || eq == 0 || eq + 1 == mod.size()) {
        throw std::runtime_error("--slg: wanted key=value modifier (scale, range, rescale)");
      }
      const std::string_view mk = parse::trim(mod.substr(0, eq));
      const std::string_view mv = parse::trim(mod.substr(eq + 1));
      if (mk == "scale") {
        parsed.slg_scale = parse::number<float>("--slg", value, mv);
        if (!(parsed.slg_scale >= 0.0f)) throw std::runtime_error("--slg: scale must be >= 0");
      } else if (mk == "range") {
        const std::size_t sep = mv.find("..");
        if (sep == std::string_view::npos || mv.find("..", sep + 2) != std::string_view::npos) {
          throw std::runtime_error("--slg: range must be <start>..<end> in [0, 1]");
        }
        parsed.slg_start = parse::number<float>("--slg", value, parse::trim(mv.substr(0, sep)));
        parsed.slg_end = parse::number<float>("--slg", value, parse::trim(mv.substr(sep + 2)));
        if (!(parsed.slg_start >= 0.0f && parsed.slg_end <= 1.0f && parsed.slg_start <= parsed.slg_end)) {
          throw std::runtime_error("--slg: range must satisfy 0 <= start <= end <= 1");
        }
      } else if (mk == "rescale") {
        parsed.slg_rescale = parse::number<float>("--slg", value, mv);
        if (!(parsed.slg_rescale >= 0.0f && parsed.slg_rescale <= 1.0f)) {
          throw std::runtime_error("--slg: rescale must be in [0, 1]");
        }
      } else {
        throw std::runtime_error("--slg: unknown modifier '" + std::string(mk) + "'");
      }
    }
  }
  dst.slg_block_mask = parsed.slg_block_mask;
  dst.slg_scale = parsed.slg_scale;
  dst.slg_start = parsed.slg_start;
  dst.slg_end = parsed.slg_end;
  dst.slg_rescale = parsed.slg_rescale;
}

void apply_cfg_guidance(const GuidanceConfig& cfg, const float* x, float* cond_io, float* uncond_io,
                        float* saved_cond_out, float cfg_scale, bool first_eval,
                        std::span<const GuidanceStream> streams, GuidanceState& state) {
  std::size_t total = 0;
  for (const auto& s : streams) total = std::max(total, s.offset + s.count);
  if (total == 0) return;
  if (saved_cond_out) std::memcpy(saved_cond_out, cond_io, total * sizeof(float));

  if (cfg.tcfg) {
    for (const auto& s : streams) {
      if (s.count > 0) tcfg_stream(x + s.offset, cond_io + s.offset, uncond_io + s.offset, s.count);
    }
  }
  switch (cfg.mode) {
    case CfgMode::linear:
      if (cfg_scale != 1.0f) {
        for (std::size_t i = 0; i < total; ++i) {
          cond_io[i] = uncond_io[i] + cfg_scale * (cond_io[i] - uncond_io[i]);
        }
      }
      break;
    case CfgMode::zero_star:
      for (const auto& s : streams) {
        if (s.count > 0) {
          zero_star_stream(x + s.offset, cond_io + s.offset, uncond_io + s.offset, cfg_scale,
                           cfg.zero_star_init_zero, first_eval, s.count);
        }
      }
      break;
    case CfgMode::apg:
      if (cfg.apg_momentum != 0.0f && state.apg_momentum.size() < total) {
        state.apg_momentum.assign(total, 0.0f);
        state.has_momentum = false;
      }
      for (const auto& s : streams) {
        if (s.count > 0) {
          float* mom = (cfg.apg_momentum != 0.0f) ? (state.apg_momentum.data() + s.offset) : nullptr;
          apg_stream(cond_io + s.offset, uncond_io + s.offset, cfg_scale, cfg.apg_eta, cfg.apg_norm_threshold,
                     cfg.apg_momentum, mom, state.has_momentum, s.count);
        }
      }
      if (cfg.apg_momentum != 0.0f) state.has_momentum = true;
      break;
  }
  if (cfg.cfg_norm_strength > 0.0f && saved_cond_out) {
    for (const auto& s : streams) {
      cfg_norm_stream(saved_cond_out + s.offset, cond_io + s.offset, cfg.cfg_norm_strength, cfg.cfg_norm_pre,
                      s.channels, s.spatial);
    }
  }
}

void apply_slg_guidance(const float* cond, const float* slg, float* out_io, float slg_scale, float slg_rescale,
                        std::span<const GuidanceStream> streams) {
  if (!(slg_scale > 0.0f)) return;
  for (const auto& s : streams) {
    if (s.count == 0) continue;
    const float* c = cond + s.offset;
    const float* g = slg + s.offset;
    float* o = out_io + s.offset;
    for (std::size_t i = 0; i < s.count; ++i) {
      o[i] = float(double(o[i]) + (double(c[i]) - double(g[i])) * double(slg_scale));
    }
    if (slg_rescale > 0.0f) {
      double sc = 0.0, sc2 = 0.0, so = 0.0, so2 = 0.0;
      for (std::size_t i = 0; i < s.count; ++i) {
        sc += double(c[i]);
        sc2 += double(c[i]) * double(c[i]);
        so += double(o[i]);
        so2 += double(o[i]) * double(o[i]);
      }
      const double inv = 1.0 / double(s.count);
      const double mc = sc * inv, mo = so * inv;
      const double std_c = std::sqrt(std::max(0.0, sc2 * inv - mc * mc));
      const double std_o = std::sqrt(std::max(0.0, so2 * inv - mo * mo));
      const double factor = double(slg_rescale) * (std_c / std::max(std_o, 1e-8)) + (1.0 - double(slg_rescale));
      for (std::size_t i = 0; i < s.count; ++i) o[i] = float(double(o[i]) * factor);
    }
  }
}

}

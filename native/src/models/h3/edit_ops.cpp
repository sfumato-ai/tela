#include "models/h3/edit_ops.h"

#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela::model::edit {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::number;
using parse::split;
using parse::trim;

std::size_t align256(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }

std::size_t checked_elems(int c, int t, int h, int w) {
  if (c <= 0 || t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("edit: dimensions must be positive");
  return std::size_t(c) * std::size_t(t) * std::size_t(h) * std::size_t(w);
}

FillMode parse_fill_mode(std::string_view key, std::string_view value, std::string_view raw) {
  const std::string low = ascii_lower(trim(raw));
  if (low.empty() || low == "auto") return FillMode::auto_;
  if (low == "plate") return FillMode::plate;
  if (low == "knn") return FillMode::knn;
  fail(key, value, "fill must be auto, plate, or knn");
}

OpKind parse_op_kind(std::string_view key, std::string_view value, std::string_view raw) {
  const std::string low = ascii_lower(trim(raw));
  if (low == "move") return OpKind::move;
  if (low == "remove") return OpKind::remove;
  if (low == "mirror") return OpKind::mirror;
  if (low == "retime") return OpKind::retime;
  if (low == "renoise") return OpKind::renoise;
  if (low == "zoom") return OpKind::zoom;
  fail(key, value, "unknown edit op type '" + std::string(raw) + "'");
}

float frame_param(float scalar, const std::vector<float>& frames, int fi) noexcept {
  if (frames.empty()) return scalar;
  const std::size_t idx = std::min<std::size_t>(std::size_t(std::max(0, fi)), frames.size() - 1u);
  return frames[idx];
}

void parse_float_or_series(const nlohmann::json& j, const char* name, float& scalar_out, std::vector<float>& vec_out,
                           std::string_view key, std::string_view value) {
  if (!j.contains(name) || j[name].is_null()) return;
  const auto& v = j[name];
  if (v.is_number()) {
    const float f = v.get<float>();
    if (!std::isfinite(f)) fail(key, value, std::string(name) + " must be finite");
    scalar_out = f;
    vec_out.clear();
  } else if (v.is_array()) {
    vec_out.clear();
    for (const auto& item : v) {
      if (!item.is_number()) fail(key, value, std::string(name) + " array entries must be numbers");
      const float f = item.get<float>();
      if (!std::isfinite(f)) fail(key, value, std::string(name) + " entries must be finite");
      vec_out.push_back(f);
    }
    if (vec_out.empty()) fail(key, value, std::string(name) + " array must not be empty");
    scalar_out = vec_out.front();
  } else {
    fail(key, value, std::string(name) + " must be a number or number array");
  }
}

EditPlan parse_edit_json(std::string_view key, std::string_view value, std::string_view text) {
  nlohmann::json root;
  try {
    root = nlohmann::json::parse(text);
  } catch (const std::exception& e) {
    fail(key, value, std::string("invalid JSON: ") + e.what());
  }
  if (!root.is_object()) fail(key, value, "edit JSON must be an object");

  EditPlan plan;
  if (root.contains("mode") && !root["mode"].is_null()) {
    if (!root["mode"].is_string()) fail(key, value, "mode must be a string");
    const std::string m = ascii_lower(trim(root["mode"].get<std::string>()));
    if (m == "none" || m == "off") plan.mode = Mode::none;
    else if (m == "branch") plan.mode = Mode::branch;
    else if (m == "flowedit") {
      plan.mode = Mode::flowedit;
      plan.flowedit.enabled = true;
    } else {
      fail(key, value, "mode must be none, branch, or flowedit");
    }
  }
  if (root.contains("start_step") && !root["start_step"].is_null()) {
    if (!root["start_step"].is_number_integer()) fail(key, value, "start_step must be an integer");
    plan.start_step = root["start_step"].get<int>();
  }
  if (root.contains("blend_until") && !root["blend_until"].is_null()) {
    if (!root["blend_until"].is_number_integer()) fail(key, value, "blend_until must be an integer");
    plan.blend_until = root["blend_until"].get<int>();
  }
  if (root.contains("held_t") && !root["held_t"].is_null()) {
    if (!root["held_t"].is_number()) fail(key, value, "held_t must be a number");
    plan.held_t = root["held_t"].get<float>();
  }
  if (root.contains("margin") && !root["margin"].is_null()) {
    const auto& mj = root["margin"];
    if (!mj.is_object()) fail(key, value, "margin must be an object");
    if (mj.contains("width") && !mj["width"].is_null()) {
      if (!mj["width"].is_number_integer()) fail(key, value, "margin.width must be an integer");
      plan.margin.width = mj["width"].get<int>();
    }
    if (mj.contains("ramp") && !mj["ramp"].is_null()) {
      if (!mj["ramp"].is_boolean()) fail(key, value, "margin.ramp must be a boolean");
      plan.margin.ramp = mj["ramp"].get<bool>();
    }
    if (mj.contains("weights") && !mj["weights"].is_null()) {
      if (!mj["weights"].is_object()) fail(key, value, "margin.weights must be an object");
      for (const auto& [sk, sv] : mj["weights"].items()) {
        const int step = number<int>(key, value, sk);
        if (!sv.is_number()) fail(key, value, "margin.weights values must be numbers");
        plan.margin.step_weights.emplace_back(step, sv.get<float>());
      }
      std::sort(plan.margin.step_weights.begin(), plan.margin.step_weights.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
  }
  if (root.contains("coarse_lock") && !root["coarse_lock"].is_null()) {
    const auto& cj = root["coarse_lock"];
    if (!cj.is_object()) fail(key, value, "coarse_lock must be an object");
    if (cj.contains("at_step") && !cj["at_step"].is_null()) {
      if (!cj["at_step"].is_number_integer()) fail(key, value, "coarse_lock.at_step must be an integer");
      plan.coarse_lock.at_step = cj["at_step"].get<int>();
    }
    if (cj.contains("blur") && !cj["blur"].is_null()) {
      if (!cj["blur"].is_number_integer()) fail(key, value, "coarse_lock.blur must be an integer");
      plan.coarse_lock.blur = cj["blur"].get<int>();
    }
  }
  if (root.contains("flowedit") && !root["flowedit"].is_null()) {
    const auto& fj = root["flowedit"];
    if (!fj.is_object()) fail(key, value, "flowedit must be an object");
    if (fj.contains("enabled") && !fj["enabled"].is_null()) {
      if (!fj["enabled"].is_boolean()) fail(key, value, "flowedit.enabled must be a boolean");
      plan.flowedit.enabled = fj["enabled"].get<bool>();
      if (plan.flowedit.enabled) plan.mode = Mode::flowedit;
    }
    if (fj.contains("redraw_strength") && !fj["redraw_strength"].is_null()) {
      if (!fj["redraw_strength"].is_number()) fail(key, value, "flowedit.redraw_strength must be a number");
      plan.flowedit.redraw_strength = fj["redraw_strength"].get<float>();
    }
    if (fj.contains("seed") && !fj["seed"].is_null()) {
      if (!fj["seed"].is_number_integer()) fail(key, value, "flowedit.seed must be an integer");
      const std::int64_t s = fj["seed"].get<std::int64_t>();
      if (s < 0) fail(key, value, "flowedit.seed must be >= 0");
      plan.flowedit.seed = static_cast<std::uint64_t>(s);
    }
  }
  if (root.contains("ops") && !root["ops"].is_null()) {
    if (!root["ops"].is_array()) fail(key, value, "ops must be an array");
    for (const auto& oj : root["ops"]) {
      if (!oj.is_object()) fail(key, value, "each edit op must be an object");
      if (!oj.contains("type") || !oj["type"].is_string()) fail(key, value, "edit op requires string 'type'");
      EditOp op;
      op.kind = parse_op_kind(key, value, oj["type"].get<std::string>());
      if (oj.contains("mask") && !oj["mask"].is_null()) {
        if (!oj["mask"].is_string()) fail(key, value, "op.mask must be a string");
        op.mask_path = parse::path_from_utf8(oj["mask"].get<std::string>());
      }
      if (oj.contains("protect") && !oj["protect"].is_null()) {
        if (!oj["protect"].is_string()) fail(key, value, "op.protect must be a string");
        op.protect_path = parse::path_from_utf8(oj["protect"].get<std::string>());
      }
      parse_float_or_series(oj, "dx", op.dx, op.dx_frames, key, value);
      parse_float_or_series(oj, "dy", op.dy, op.dy_frames, key, value);
      parse_float_or_series(oj, "scale", op.scale, op.scale_frames, key, value);
      if (oj.contains("fill") && !oj["fill"].is_null()) {
        if (!oj["fill"].is_string()) fail(key, value, "op.fill must be a string");
        op.fill = parse_fill_mode(key, value, oj["fill"].get<std::string>());
      }
      if (oj.contains("knn_row_weight") && !oj["knn_row_weight"].is_null())
        op.knn_row_weight = oj["knn_row_weight"].get<float>();
      if (oj.contains("knn_max_rings") && !oj["knn_max_rings"].is_null())
        op.knn_max_rings = oj["knn_max_rings"].get<int>();
      if (oj.contains("strength") && !oj["strength"].is_null())
        op.renoise_strength = oj["strength"].get<float>();
      if (oj.contains("keep_low") && !oj["keep_low"].is_null())
        op.keep_low = oj["keep_low"].get<float>();
      if (oj.contains("blur_inside") && !oj["blur_inside"].is_null())
        op.blur_inside = oj["blur_inside"].get<int>();
      if (oj.contains("speed") && !oj["speed"].is_null())
        op.retime_speed = oj["speed"].get<float>();
      if (oj.contains("flip_x") && !oj["flip_x"].is_null())
        op.flip_x = oj["flip_x"].get<bool>();
      if (oj.contains("flip_y") && !oj["flip_y"].is_null())
        op.flip_y = oj["flip_y"].get<bool>();
      if (oj.contains("seed") && !oj["seed"].is_null()) {
        const std::int64_t s = oj["seed"].get<std::int64_t>();
        if (s < 0) fail(key, value, "op.seed must be >= 0");
        op.seed = static_cast<std::uint64_t>(s);
      }
      plan.ops.push_back(std::move(op));
    }
    if (!plan.ops.empty() && plan.mode == Mode::none) plan.mode = Mode::branch;
  }
  if (root.contains("probe") && root["probe"].is_object()) {
    const auto& pj = root["probe"];
    if (pj.contains("preview_steps") && pj["preview_steps"].is_array()) {
      for (const auto& sv : pj["preview_steps"]) {
        if (!sv.is_number_integer()) fail(key, value, "probe.preview_steps entries must be integers");
        const int st = sv.get<int>();
        if (st < 0) fail(key, value, "probe.preview_steps entries must be >= 0");
        plan.preview_steps.push_back(st);
      }
      std::sort(plan.preview_steps.begin(), plan.preview_steps.end());
      plan.preview_steps.erase(std::unique(plan.preview_steps.begin(), plan.preview_steps.end()),
                               plan.preview_steps.end());
    }
  }
  validate_plan(plan);
  return plan;
}

float frame_std_masked(std::span<const float> z, std::span<const std::uint8_t> known, int c, int t, int ti, int h,
                       int w) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  double sum = 0.0, sum2 = 0.0;
  std::size_t count = 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t p = std::size_t(y) * std::size_t(w) + std::size_t(x);
      if (!known[p]) continue;
      for (int ch = 0; ch < c; ++ch) {
        const double v = double(z[(std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p]);
        sum += v;
        sum2 += v * v;
        ++count;
      }
    }
  }
  if (count <= 1) return 1.f;
  const double mean = sum / double(count);
  const double var = std::max(0.0, (sum2 / double(count)) - mean * mean);
  return float(std::sqrt(var));
}

void box_blur_plane_h(const float* src, float* dst, int h, int w, int r) {
  const float inv = 1.f / float(2 * r + 1);
  for (int y = 0; y < h; ++y) {
    const float* row = src + std::size_t(y) * std::size_t(w);
    float* out = dst + std::size_t(y) * std::size_t(w);
    for (int x = 0; x < w; ++x) {
      double acc = 0.0;
      for (int dx = -r; dx <= r; ++dx) acc += double(row[std::clamp(x + dx, 0, w - 1)]);
      out[x] = float(acc * double(inv));
    }
  }
}

void box_blur_plane_v(const float* src, float* dst, int h, int w, int r) {
  const float inv = 1.f / float(2 * r + 1);
  for (int y = 0; y < h; ++y) {
    float* out = dst + std::size_t(y) * std::size_t(w);
    for (int x = 0; x < w; ++x) {
      double acc = 0.0;
      for (int dy = -r; dy <= r; ++dy) acc += double(src[std::size_t(std::clamp(y + dy, 0, h - 1)) * std::size_t(w) + x]);
      out[x] = float(acc * double(inv));
    }
  }
}

MoveResult fill_vacated_region(std::span<float> x_io, std::span<float> eps_io, std::span<const float> clean_src,
                               float sigma, std::span<const std::uint8_t> old_mask,
                               std::span<const std::uint8_t> new_mask, std::span<const std::uint8_t> exclude_mask,
                               const EditOp& op, int c, int t, int h, int w, std::span<const float> fresh_eps,
                               std::vector<float>& plate_clean_out, std::vector<float>& plate_noise_out,
                               std::vector<std::uint8_t>& plate_mask_out) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  MoveResult res;
  res.moved_mask.assign(new_mask.begin(), new_mask.end());
  res.vacated_mask.assign(thw, 0u);
  bool any_vacated = false;
  for (std::size_t i = 0; i < thw; ++i) {
    if (old_mask[i] != 0u && new_mask[i] == 0u) {
      res.vacated_mask[i] = 1u;
      any_vacated = true;
    }
  }
  if (!any_vacated) {
    res.resolved_fill = op.fill == FillMode::plate ? FillMode::plate : FillMode::knn;
    return res;
  }

  std::size_t bg_pairs = 0;
  double bg_diff_sum = 0.0;
  double bg_norm_sum = 0.0;
  for (int ti = 1; ti < t; ++ti) {
    for (std::size_t p = 0; p < hw; ++p) {
      const std::size_t idx0 = std::size_t(ti - 1) * hw + p;
      const std::size_t idx1 = std::size_t(ti) * hw + p;
      if (old_mask[idx0] != 0u || old_mask[idx1] != 0u) continue;
      for (int ch = 0; ch < c; ++ch) {
        const double a = double(clean_src[(std::size_t(ch) * std::size_t(t) + std::size_t(ti - 1)) * hw + p]);
        const double b = double(clean_src[(std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p]);
        bg_diff_sum += std::fabs(b - a);
        bg_norm_sum += std::fabs(a) + std::fabs(b) + 1e-6;
        ++bg_pairs;
      }
    }
  }
  res.background_change = bg_pairs > 0 ? float(bg_diff_sum / bg_norm_sum) : 1.f;

  std::size_t vac_total = 0, vac_seen = 0;
  for (std::size_t p = 0; p < hw; ++p) {
    bool ever_free = false;
    for (int ti = 0; ti < t; ++ti)
      if (old_mask[std::size_t(ti) * hw + p] == 0u) ever_free = true;
    for (int ti = 0; ti < t; ++ti) {
      if (res.vacated_mask[std::size_t(ti) * hw + p] != 0u) {
        ++vac_total;
        if (ever_free) ++vac_seen;
      }
    }
  }
  res.seen_share = vac_total > 0 ? float(double(vac_seen) / double(vac_total)) : 0.f;

  if (op.fill == FillMode::plate) res.resolved_fill = FillMode::plate;
  else if (op.fill == FillMode::knn) res.resolved_fill = FillMode::knn;
  else res.resolved_fill = (res.background_change < 0.15f && res.seen_share >= 0.5f) ? FillMode::plate : FillMode::knn;

  std::vector<float> fill_clean(clean_src.begin(), clean_src.end());
  if (res.resolved_fill == FillMode::plate) {
    background_fill_chunked(clean_src, old_mask, fill_clean, c, t, h, w);
    plate_clean_out = fill_clean;
    plate_noise_out.assign(fresh_eps.begin(), fresh_eps.end());
    plate_mask_out = res.vacated_mask;
  } else {
    knn_fill_rings_cpu(fill_clean, res.vacated_mask, exclude_mask, c, t, h, w, op.knn_row_weight, op.knn_max_rings);
  }

  std::vector<float> noised_fill;
  noised_state(fill_clean, fresh_eps, sigma, noised_fill);
  for (int ti = 0; ti < t; ++ti) {
    for (std::size_t p = 0; p < hw; ++p) {
      if (res.vacated_mask[std::size_t(ti) * hw + p] == 0u) continue;
      for (int ch = 0; ch < c; ++ch) {
        const std::size_t idx = (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p;
        eps_io[idx] = fresh_eps[idx];
        x_io[idx] = noised_fill[idx];
      }
    }
  }
  return res;
}

}  // namespace

EditPlan parse_edit_spec(std::string_view key, std::string_view value, bool allow_at_file) {
  const std::string_view trimmed = trim(value);
  if (trimmed.empty())
    fail(key, value,
         "wanted off, flowedit[:redraw=<0..1>][:start=<k>][:seed=<n>], "
         "branch[:blend-until=<k>][:margin=<w>[:ramp]][:coarse-lock=<step>[:blur=<r>]][:start=<k>], "
         "inline JSON {...}, or @<plan.json>");
  const std::string low = ascii_lower(trimmed);
  if (low == "off" || low == "none") return {};
  if (trimmed.front() == '@') {
    if (!allow_at_file) fail(key, value, "@file edit plans are not allowed over HTTP; pass inline JSON or shorthand");
    const std::string_view fpath = trim(trimmed.substr(1));
    if (fpath.empty()) fail(key, value, "@ requires a JSON plan file path");
    std::ifstream in{parse::path_from_utf8(fpath)};
    if (!in) fail(key, value, "cannot read edit plan '" + std::string(fpath) + "'");
    const std::string buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_edit_json(key, value, buf);
  }
  if (trimmed.front() == '{') return parse_edit_json(key, value, trimmed);

  EditPlan plan;
  const std::vector<std::string_view> parts = split(low, ':');
  if (parts.empty() || parts[0].empty()) fail(key, value, "missing edit mode");
  std::size_t idx = 0;
  const std::string_view first = trim(parts[0]);
  if (first == "flowedit") {
    plan.mode = Mode::flowedit;
    plan.flowedit.enabled = true;
    idx = 1;
  } else if (first == "branch") {
    plan.mode = Mode::branch;
    idx = 1;
  } else {
    plan.mode = Mode::branch;
  }

  for (; idx < parts.size(); ++idx) {
    const std::string_view tok = trim(parts[idx]);
    if (tok.empty()) fail(key, value, "empty modifier after ':'");
    if (tok == "ramp") {
      if (plan.margin.width <= 0) fail(key, value, "ramp requires margin=<width>");
      plan.margin.ramp = true;
      continue;
    }
    const std::size_t eq = tok.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1u == tok.size())
      fail(key, value, "unknown edit token '" + std::string(tok) + "'");
    const std::string_view mk = trim(tok.substr(0, eq));
    const std::string_view mv = trim(tok.substr(eq + 1u));
    if (mk == "start" || mk == "start-step") {
      plan.start_step = number<int>(key, value, mv);
    } else if (mk == "blend-until" || mk == "until") {
      plan.blend_until = number<int>(key, value, mv);
    } else if (mk == "held-t") {
      plan.held_t = number<float>(key, value, mv);
    } else if (mk == "margin") {
      plan.margin.width = number<int>(key, value, mv);
    } else if (mk == "coarse-lock") {
      plan.coarse_lock.at_step = number<int>(key, value, mv);
    } else if (mk == "blur") {
      plan.coarse_lock.blur = number<int>(key, value, mv);
    } else if (mk == "redraw" || mk == "redraw-strength") {
      plan.flowedit.redraw_strength = number<float>(key, value, mv);
    } else if (mk == "seed") {
      const std::int64_t s = number<std::int64_t>(key, value, mv);
      if (s < 0) fail(key, value, "seed must be >= 0");
      plan.flowedit.seed = static_cast<std::uint64_t>(s);
    } else {
      fail(key, value, "unknown edit modifier '" + std::string(mk) + "'");
    }
  }
  validate_plan(plan);
  return plan;
}

std::vector<int> parse_preview_steps(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty() || low == "off" || low == "none" || low == "all") return {};
  std::vector<int> out;
  for (const std::string_view raw_tok : split(low, ',')) {
    const std::string_view tok = trim(raw_tok);
    if (tok.empty()) fail(key, value, "empty step index in --preview-steps");
    const int s = number<int>(key, value, tok);
    if (s < 0) fail(key, value, "preview step index must be >= 0");
    out.push_back(s);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

void validate_plan(const EditPlan& plan, int total_steps) {
  if (plan.start_step < 0) throw std::invalid_argument("edit: start_step must be >= 0");
  if (plan.blend_until < 0) throw std::invalid_argument("edit: blend_until must be >= 0");
  if (!std::isfinite(plan.held_t) || plan.held_t < 0.f || plan.held_t > 1.f)
    throw std::invalid_argument("edit: held_t must be finite in [0, 1]");
  if (plan.margin.width < 0 || plan.margin.width > 32)
    throw std::invalid_argument("edit: margin width must be in [0, 32]");
  for (const auto& [st, w] : plan.margin.step_weights) {
    if (st < 0 || !std::isfinite(w) || w < 0.f || w > 1.f)
      throw std::invalid_argument("edit: margin step weights must have step >= 0 and weight in [0, 1]");
  }
  if (plan.coarse_lock.at_step < -1) throw std::invalid_argument("edit: coarse_lock.at_step must be >= -1");
  if (plan.coarse_lock.blur < 0 || plan.coarse_lock.blur > 16)
    throw std::invalid_argument("edit: coarse_lock.blur must be in [0, 16]");
  if (!std::isfinite(plan.flowedit.redraw_strength) || plan.flowedit.redraw_strength < 0.f ||
      plan.flowedit.redraw_strength > 1.f)
    throw std::invalid_argument("edit: flowedit.redraw_strength must be finite in [0, 1]");
  if (total_steps > 0) {
    if (plan.start_step >= total_steps)
      throw std::invalid_argument("edit: start_step must be < total steps");
    if (plan.blend_until > total_steps)
      throw std::invalid_argument("edit: blend_until must be <= total steps");
    if (plan.coarse_lock.at_step >= total_steps)
      throw std::invalid_argument("edit: coarse_lock.at_step must be < total steps");
  }
  for (const EditOp& op : plan.ops) {
    if (!std::isfinite(op.dx) || !std::isfinite(op.dy) || !std::isfinite(op.scale) || op.scale <= 0.f)
      throw std::invalid_argument("edit: op dx/dy must be finite and scale must be > 0");
    if (!std::isfinite(op.knn_row_weight) || op.knn_row_weight < 0.f)
      throw std::invalid_argument("edit: knn_row_weight must be finite and >= 0");
    if (op.knn_max_rings < 1 || op.knn_max_rings > 512)
      throw std::invalid_argument("edit: knn_max_rings must be in [1, 512]");
    if (!std::isfinite(op.renoise_strength) || op.renoise_strength < 0.f || op.renoise_strength > 1.f)
      throw std::invalid_argument("edit: renoise strength must be in [0, 1]");
    if (!std::isfinite(op.keep_low) || op.keep_low < 0.f || op.keep_low > 1.f)
      throw std::invalid_argument("edit: keep_low must be in [0, 1]");
    if (op.blur_inside < 0 || op.blur_inside > 16)
      throw std::invalid_argument("edit: blur_inside must be in [0, 16]");
    if (!std::isfinite(op.retime_speed) || op.retime_speed <= 0.f)
      throw std::invalid_argument("edit: retime_speed must be finite and > 0");
  }
}

std::size_t vram_bytes(const EditPlan& plan, std::size_t video_floats, std::size_t total_floats, bool has_plate,
                       bool has_margin, std::size_t knn_scratch) noexcept {
  if (!plan.has_sampler_edit() || video_floats == 0) return 0;
  const std::size_t eff_total = std::max(video_floats, total_floats);
  const std::size_t v_slot = align256(video_floats * sizeof(float));
  const std::size_t t_slot = align256(eff_total * sizeof(float));
  std::size_t total = align256(knn_scratch);
  if (plan.coarse_lock.active()) total += 3u * v_slot;
  if (has_margin || plan.margin.active()) total += v_slot;
  if (has_plate) total += 2u * v_slot + align256(video_floats);
  if (plan.is_flowedit()) {
    total += 2u * v_slot + t_slot;
    if (plan.flowedit.redraw_strength > 0.f) total += t_slot;
  }
  return total;
}

void signal_from_state(std::span<const float> x, std::span<const float> eps, float sigma, std::vector<float>& m_out) {
  if (x.size() != eps.size()) throw std::invalid_argument("edit: signal_from_state size mismatch");
  if (!std::isfinite(sigma) || sigma < 0.f || sigma >= 1.f - 1e-6f)
    throw std::invalid_argument("edit: signal_from_state requires sigma in [0, 1)");
  const double inv = 1.0 / (1.0 - double(sigma));
  m_out.resize(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    m_out[i] = float((double(x[i]) - double(sigma) * double(eps[i])) * inv);
}

void noised_state(std::span<const float> m, std::span<const float> eps, float sigma, std::vector<float>& x_out) {
  if (m.size() != eps.size()) throw std::invalid_argument("edit: noised_state size mismatch");
  if (!std::isfinite(sigma) || sigma < 0.f || sigma > 1.f)
    throw std::invalid_argument("edit: noised_state requires sigma in [0, 1]");
  const double one_m = 1.0 - double(sigma);
  x_out.resize(m.size());
  for (std::size_t i = 0; i < m.size(); ++i)
    x_out[i] = float(one_m * double(m[i]) + double(sigma) * double(eps[i]));
}

void harmonic_fill_jacobi(std::span<float> z_frame, std::span<const std::uint8_t> hole, int c, int h, int w,
                          int iters) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  if (z_frame.size() != std::size_t(c) * hw || hole.size() != hw)
    throw std::invalid_argument("edit: harmonic_fill_jacobi shape mismatch");
  if (iters <= 0) return;
  bool any_hole = false;
  for (std::uint8_t v : hole)
    if (v != 0u) {
      any_hole = true;
      break;
    }
  if (!any_hole) return;

  std::vector<float> cur(hw), nxt(hw);
  for (int ch = 0; ch < c; ++ch) {
    float* plane = z_frame.data() + std::size_t(ch) * hw;
    std::copy_n(plane, hw, cur.begin());
    for (int it = 0; it < iters; ++it) {
      nxt = cur;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const std::size_t p = std::size_t(y) * std::size_t(w) + std::size_t(x);
          if (hole[p] == 0u) continue;
          double acc = 0.0;
          int cnt = 0;
          if (y > 0) {
            acc += double(cur[p - std::size_t(w)]);
            ++cnt;
          }
          if (y + 1 < h) {
            acc += double(cur[p + std::size_t(w)]);
            ++cnt;
          }
          if (x > 0) {
            acc += double(cur[p - 1u]);
            ++cnt;
          }
          if (x + 1 < w) {
            acc += double(cur[p + 1u]);
            ++cnt;
          }
          if (cnt > 0) nxt[p] = float(acc / double(cnt));
        }
      }
      std::swap(cur, nxt);
    }
    std::copy_n(cur.begin(), hw, plane);
  }
}

void background_fill_chunked(std::span<const float> m, std::span<const std::uint8_t> subject_mask,
                             std::vector<float>& out, int c, int t, int h, int w, int chunk_t, int jacobi_iters) {
  const std::size_t elems = checked_elems(c, t, h, w);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (m.size() != elems || subject_mask.size() != thw || chunk_t <= 0)
    throw std::invalid_argument("edit: background_fill_chunked shape mismatch");

  out.assign(m.begin(), m.end());
  std::vector<double> sum_a(std::size_t(c) * hw, 0.0), sum_b(std::size_t(c) * hw, 0.0);
  std::vector<int> cnt_a(hw, 0), cnt_b(hw, 0);

  for (int ti = 0; ti < t; ++ti) {
    const bool is_anchor = (ti % chunk_t) == 0;
    for (std::size_t p = 0; p < hw; ++p) {
      if (subject_mask[std::size_t(ti) * hw + p] != 0u) continue;
      if (is_anchor) ++cnt_a[p];
      else ++cnt_b[p];
      for (int ch = 0; ch < c; ++ch) {
        const double v = double(m[(std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p]);
        if (is_anchor) sum_a[std::size_t(ch) * hw + p] += v;
        else sum_b[std::size_t(ch) * hw + p] += v;
      }
    }
  }

  std::vector<std::uint8_t> perm_hole(hw, 0u);
  bool any_perm = false;
  for (std::size_t p = 0; p < hw; ++p) {
    if (cnt_a[p] == 0 && cnt_b[p] == 0) {
      perm_hole[p] = 1u;
      any_perm = true;
    }
  }

  for (int ti = 0; ti < t; ++ti) {
    const bool is_anchor = (ti % chunk_t) == 0;
    for (std::size_t p = 0; p < hw; ++p) {
      if (subject_mask[std::size_t(ti) * hw + p] == 0u || perm_hole[p] != 0u) continue;
      const int na = cnt_a[p], nb = cnt_b[p];
      for (int ch = 0; ch < c; ++ch) {
        double val = 0.0;
        if (is_anchor && na > 0) val = sum_a[std::size_t(ch) * hw + p] / double(na);
        else if (!is_anchor && nb > 0) val = sum_b[std::size_t(ch) * hw + p] / double(nb);
        else val = (sum_a[std::size_t(ch) * hw + p] + sum_b[std::size_t(ch) * hw + p]) / double(na + nb);
        out[(std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p] = float(val);
      }
    }
  }

  if (any_perm) {
    std::vector<float> frame_buf(std::size_t(c) * hw);
    for (int ti = 0; ti < t; ++ti) {
      for (int ch = 0; ch < c; ++ch) {
        const float* src = out.data() + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
        std::copy_n(src, hw, frame_buf.data() + std::size_t(ch) * hw);
      }
      harmonic_fill_jacobi(frame_buf, perm_hole, c, h, w, jacobi_iters);
      for (int ch = 0; ch < c; ++ch) {
        float* dst = out.data() + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
        std::copy_n(frame_buf.data() + std::size_t(ch) * hw, hw, dst);
      }
    }
  }
}

void knn_fill_rings_cpu(std::span<float> z_io, std::span<const std::uint8_t> hole_mask,
                        std::span<const std::uint8_t> exclude_mask, int c, int t, int h, int w, float row_weight,
                        int max_rings) {
  const std::size_t elems = checked_elems(c, t, h, w);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (z_io.size() != elems || hole_mask.size() != thw)
    throw std::invalid_argument("edit: knn_fill_rings_cpu shape mismatch");
  if (!exclude_mask.empty() && exclude_mask.size() != thw)
    throw std::invalid_argument("edit: knn_fill_rings_cpu exclude_mask shape mismatch");
  const int fdim = 2 * c + 1;
  std::vector<std::uint8_t> todo(hw), known(hw), edge(hw);
  std::vector<float> feat(hw * std::size_t(fdim));
  std::vector<int> cands;
  cands.reserve(hw);

  for (int ti = 0; ti < t; ++ti) {
    bool any_todo = false;
    for (std::size_t p = 0; p < hw; ++p) {
      todo[p] = hole_mask[std::size_t(ti) * hw + p] != 0u ? 1u : 0u;
      known[p] = todo[p] == 0u ? 1u : 0u;
      if (todo[p] != 0u) any_todo = true;
    }
    if (!any_todo) continue;

    const float scale = frame_std_masked(z_io, known, c, t, ti, h, w);
    const float y_scale = row_weight * scale / float(std::max(1, h));

    for (int ring = 0; ring < max_rings; ++ring) {
      std::fill(edge.begin(), edge.end(), 0u);
      bool any_edge = false;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const std::size_t p = std::size_t(y) * std::size_t(w) + std::size_t(x);
          if (todo[p] == 0u) continue;
          bool touches = false;
          for (int dy = -1; dy <= 1 && !touches; ++dy) {
            const int ny = y + dy;
            if (ny < 0 || ny >= h) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              const int nx = x + dx;
              if (nx < 0 || nx >= w) continue;
              if (known[std::size_t(ny) * std::size_t(w) + std::size_t(nx)] != 0u) {
                touches = true;
                break;
              }
            }
          }
          if (touches) {
            edge[p] = 1u;
            any_edge = true;
          }
        }
      }
      if (!any_edge) break;

      cands.clear();
      for (std::size_t p = 0; p < hw; ++p) {
        const bool excl = !exclude_mask.empty() && exclude_mask[std::size_t(ti) * hw + p] != 0u;
        if (todo[p] == 0u && !excl) cands.push_back(int(p));
      }
      if (cands.empty()) break;

      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const std::size_t p = std::size_t(y) * std::size_t(w) + std::size_t(x);
          const bool need = (edge[p] != 0u) ||
                            (todo[p] == 0u && (exclude_mask.empty() || exclude_mask[std::size_t(ti) * hw + p] == 0u));
          if (!need) continue;
          float* frow = feat.data() + p * std::size_t(fdim);
          for (int rad_idx = 0; rad_idx < 2; ++rad_idx) {
            const int r = rad_idx == 0 ? 1 : 3;
            int kcnt = 0;
            for (int dy = -r; dy <= r; ++dy) {
              const int ny = y + dy;
              if (ny < 0 || ny >= h) continue;
              for (int dx = -r; dx <= r; ++dx) {
                const int nx = x + dx;
                if (nx < 0 || nx >= w) continue;
                if (known[std::size_t(ny) * std::size_t(w) + std::size_t(nx)] != 0u) ++kcnt;
              }
            }
            const float inv = kcnt > 0 ? (1.f / float(kcnt)) : 0.f;
            for (int ch = 0; ch < c; ++ch) {
              double acc = 0.0;
              if (kcnt > 0) {
                const float* plane = z_io.data() + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
                for (int dy = -r; dy <= r; ++dy) {
                  const int ny = y + dy;
                  if (ny < 0 || ny >= h) continue;
                  for (int dx = -r; dx <= r; ++dx) {
                    const int nx = x + dx;
                    if (nx < 0 || nx >= w) continue;
                    const std::size_t np = std::size_t(ny) * std::size_t(w) + std::size_t(nx);
                    if (known[np] != 0u) acc += double(plane[np]);
                  }
                }
              }
              frow[rad_idx * c + ch] = float(acc * double(inv));
            }
          }
          frow[2 * c] = float(y) * y_scale;
        }
      }

      std::vector<int> donors(hw, -1);
      for (std::size_t p = 0; p < hw; ++p) {
        if (edge[p] == 0u) continue;
        const float* qf = feat.data() + p * std::size_t(fdim);
        double best_d2 = std::numeric_limits<double>::infinity();
        int best_c = cands.front();
        for (int cp : cands) {
          const float* cf = feat.data() + std::size_t(cp) * std::size_t(fdim);
          double d2 = 0.0;
          for (int d = 0; d < fdim; ++d) {
            const double diff = double(qf[d]) - double(cf[d]);
            d2 += diff * diff;
          }
          if (d2 < best_d2) {
            best_d2 = d2;
            best_c = cp;
          }
        }
        donors[p] = best_c;
      }

      for (std::size_t p = 0; p < hw; ++p) {
        if (edge[p] == 0u || donors[p] < 0) continue;
        const std::size_t dp = std::size_t(donors[p]);
        for (int ch = 0; ch < c; ++ch) {
          float* plane = z_io.data() + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
          plane[p] = plane[dp];
        }
        todo[p] = 0u;
        known[p] = 1u;
      }
    }
  }
}

void box_blur_2d_cpu(std::span<const float> src, std::vector<float>& dst, int c, int t, int h, int w, int radius) {
  const std::size_t elems = checked_elems(c, t, h, w);
  if (src.size() != elems || radius < 0) throw std::invalid_argument("edit: box_blur_2d_cpu invalid args");
  dst.resize(elems);
  if (radius == 0) {
    std::copy(src.begin(), src.end(), dst.begin());
    return;
  }
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  std::vector<float> tmp(hw);
  for (int ch = 0; ch < c; ++ch) {
    for (int ti = 0; ti < t; ++ti) {
      const std::size_t off = (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
      box_blur_plane_h(src.data() + off, tmp.data(), h, w, radius);
      box_blur_plane_v(tmp.data(), dst.data() + off, h, w, radius);
    }
  }
}

std::vector<float> compute_margin_band(std::span<const float> editable_mask, int t, int h, int w, int width) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (t <= 0 || h <= 0 || w <= 0 || editable_mask.size() != thw || width < 0)
    throw std::invalid_argument("edit: compute_margin_band invalid args");
  std::vector<float> band(thw, 0.f);
  if (width == 0) return band;
  for (int ti = 0; ti < t; ++ti) {
    const float* em = editable_mask.data() + std::size_t(ti) * hw;
    float* out = band.data() + std::size_t(ti) * hw;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t p = std::size_t(y) * std::size_t(w) + std::size_t(x);
        if (em[p] > 0.5f) continue;
        int min_d2 = width * width + 1;
        for (int dy = -width; dy <= width; ++dy) {
          const int ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          for (int dx = -width; dx <= width; ++dx) {
            const int nx = x + dx;
            if (nx < 0 || nx >= w) continue;
            if (em[std::size_t(ny) * std::size_t(w) + std::size_t(nx)] > 0.5f)
              min_d2 = std::min(min_d2, dx * dx + dy * dy);
          }
        }
        if (min_d2 <= width * width) out[p] = 1.f - float(std::sqrt(double(min_d2))) / float(width + 1);
      }
    }
  }
  return band;
}

float margin_weight_at(const MarginSpec& margin, int step, int blend_until) noexcept {
  if (!margin.active()) return 0.f;
  for (const auto& [s, w] : margin.step_weights)
    if (s == step) return std::clamp(w, 0.f, 1.f);
  if (!margin.ramp || blend_until <= 1) return 1.f;
  if (step >= blend_until) return 0.f;
  return std::clamp(1.f - float(step) / float(blend_until), 0.f, 1.f);
}

MoveResult apply_move_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const float> clean_src,
                             float sigma, std::span<const std::uint8_t> mask,
                             std::span<const std::uint8_t> protect_mask, const EditOp& op, int c, int t, int h, int w,
                             std::span<const float> fresh_eps, std::vector<float>& plate_clean_out,
                             std::vector<float>& plate_noise_out, std::vector<std::uint8_t>& plate_mask_out) {
  const std::size_t elems = checked_elems(c, t, h, w);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (x_io.size() != elems || eps_io.size() != elems || clean_src.size() != elems || fresh_eps.size() != elems ||
      mask.size() != thw)
    throw std::invalid_argument("edit: apply_move_op_cpu shape mismatch");

  std::vector<float> x_orig(x_io.begin(), x_io.end());
  std::vector<float> eps_orig(eps_io.begin(), eps_io.end());
  std::vector<std::uint8_t> moved_mask(thw, 0u);

  for (int ti = 0; ti < t; ++ti) {
    int y_min = h, y_max = -1, x_min = w, x_max = -1;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        if (mask[std::size_t(ti) * hw + std::size_t(y) * std::size_t(w) + std::size_t(x)] != 0u) {
          y_min = std::min(y_min, y);
          y_max = std::max(y_max, y);
          x_min = std::min(x_min, x);
          x_max = std::max(x_max, x);
        }
      }
    }
    if (x_max < x_min) continue;
    const float cx = 0.5f * float(x_min + x_max);
    const float cy = 0.5f * float(y_min + y_max);
    const float dx_px = frame_param(op.dx, op.dx_frames, ti) * float(w);
    const float dy_px = frame_param(op.dy, op.dy_frames, ti) * float(h);
    const float sc = std::max(1e-4f, frame_param(op.scale, op.scale_frames, ti));
    const float inv_sc = 1.f / sc;

    std::vector<float> warped_x(std::size_t(c) * hw, 0.f);
    std::vector<float> warped_eps(std::size_t(c) * hw, 0.f);
    std::vector<std::uint8_t> dst_cov(hw, 0u);

    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t p = std::size_t(y) * std::size_t(w) + std::size_t(x);
        if (!protect_mask.empty() && protect_mask[std::size_t(ti) * hw + p] != 0u) continue;
        const float sx = (float(x) - cx - dx_px) * inv_sc + cx;
        const float sy = (float(y) - cy - dy_px) * inv_sc + cy;
        if (sx < -0.5f || sy < -0.5f || sx > float(w) - 0.5f || sy > float(h) - 0.5f) continue;

        const int x0 = std::clamp(int(std::floor(sx)), 0, w - 1);
        const int y0 = std::clamp(int(std::floor(sy)), 0, h - 1);
        const int x1 = std::min(x0 + 1, w - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const float fx = std::clamp(sx - float(x0), 0.f, 1.f);
        const float fy = std::clamp(sy - float(y0), 0.f, 1.f);
        const float w00 = (1.f - fx) * (1.f - fy);
        const float w01 = fx * (1.f - fy);
        const float w10 = (1.f - fx) * fy;
        const float w11 = fx * fy;

        const std::size_t p00 = std::size_t(y0) * std::size_t(w) + std::size_t(x0);
        const std::size_t p01 = std::size_t(y0) * std::size_t(w) + std::size_t(x1);
        const std::size_t p10 = std::size_t(y1) * std::size_t(w) + std::size_t(x0);
        const std::size_t p11 = std::size_t(y1) * std::size_t(w) + std::size_t(x1);
        const float m00 = mask[std::size_t(ti) * hw + p00] != 0u ? 1.f : 0.f;
        const float m01 = mask[std::size_t(ti) * hw + p01] != 0u ? 1.f : 0.f;
        const float m10 = mask[std::size_t(ti) * hw + p10] != 0u ? 1.f : 0.f;
        const float m11 = mask[std::size_t(ti) * hw + p11] != 0u ? 1.f : 0.f;
        const float cover = w00 * m00 + w01 * m01 + w10 * m10 + w11 * m11;
        if (cover <= 0.5f) continue;

        dst_cov[p] = 1u;
        moved_mask[std::size_t(ti) * hw + p] = 1u;
        const int nx = std::clamp(int(std::lround(sx)), 0, w - 1);
        const int ny = std::clamp(int(std::lround(sy)), 0, h - 1);
        const std::size_t pnn = std::size_t(ny) * std::size_t(w) + std::size_t(nx);

        for (int ch = 0; ch < c; ++ch) {
          const float* xp = x_orig.data() + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
          const float* ep = eps_orig.data() + (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
          const float val =
              (w00 * m00 * xp[p00] + w01 * m01 * xp[p01] + w10 * m10 * xp[p10] + w11 * m11 * xp[p11]) / cover;
          warped_x[std::size_t(ch) * hw + p] = val;
          warped_eps[std::size_t(ch) * hw + p] = ep[pnn];
        }
      }
    }

    double ref_sum = 0.0, ref_sum2 = 0.0, got_sum = 0.0, got_sum2 = 0.0;
    std::size_t ref_cnt = 0, got_cnt = 0;
    for (std::size_t p = 0; p < hw; ++p) {
      if (mask[std::size_t(ti) * hw + p] != 0u) {
        for (int ch = 0; ch < c; ++ch) {
          const double v = double(x_orig[(std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p]);
          ref_sum += v;
          ref_sum2 += v * v;
          ++ref_cnt;
        }
      }
      if (dst_cov[p] != 0u) {
        for (int ch = 0; ch < c; ++ch) {
          const double v = double(warped_x[std::size_t(ch) * hw + p]);
          got_sum += v;
          got_sum2 += v * v;
          ++got_cnt;
        }
      }
    }
    double var_gain = 1.0, ref_mean = 0.0, got_mean = 0.0;
    if (ref_cnt > 1 && got_cnt > 1) {
      ref_mean = ref_sum / double(ref_cnt);
      got_mean = got_sum / double(got_cnt);
      const double ref_std = std::sqrt(std::max(0.0, ref_sum2 / double(ref_cnt) - ref_mean * ref_mean));
      const double got_std = std::sqrt(std::max(0.0, got_sum2 / double(got_cnt) - got_mean * got_mean));
      if (got_std > 1e-6) var_gain = std::clamp(ref_std / got_std, 0.5, 2.0);
    }

    for (std::size_t p = 0; p < hw; ++p) {
      if (dst_cov[p] == 0u) continue;
      for (int ch = 0; ch < c; ++ch) {
        const std::size_t idx = (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p;
        const double v = (double(warped_x[std::size_t(ch) * hw + p]) - got_mean) * var_gain + got_mean;
        x_io[idx] = float(v);
        eps_io[idx] = warped_eps[std::size_t(ch) * hw + p];
      }
    }
  }

  return fill_vacated_region(x_io, eps_io, clean_src, sigma, mask, moved_mask, moved_mask, op, c, t, h, w, fresh_eps,
                             plate_clean_out, plate_noise_out, plate_mask_out);
}

MoveResult apply_remove_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const float> clean_src,
                               float sigma, std::span<const std::uint8_t> mask, const EditOp& op, int c, int t, int h,
                               int w, std::span<const float> fresh_eps, std::vector<float>& plate_clean_out,
                               std::vector<float>& plate_noise_out, std::vector<std::uint8_t>& plate_mask_out) {
  const std::size_t thw = std::size_t(t) * std::size_t(h) * std::size_t(w);
  std::vector<std::uint8_t> empty_moved(thw, 0u);
  return fill_vacated_region(x_io, eps_io, clean_src, sigma, mask, empty_moved, mask, op, c, t, h, w, fresh_eps,
                             plate_clean_out, plate_noise_out, plate_mask_out);
}

void apply_mirror_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const std::uint8_t> mask,
                         const EditOp& op, int c, int t, int h, int w) {
  const std::size_t elems = checked_elems(c, t, h, w);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (x_io.size() != elems || eps_io.size() != elems || (!mask.empty() && mask.size() != thw))
    throw std::invalid_argument("edit: apply_mirror_op_cpu shape mismatch");

  std::vector<float> x_src(x_io.begin(), x_io.end()), e_src(eps_io.begin(), eps_io.end());
  for (int ti = 0; ti < t; ++ti) {
    int y_min = 0, y_max = h - 1, x_min = 0, x_max = w - 1;
    if (!mask.empty()) {
      y_min = h, y_max = -1, x_min = w, x_max = -1;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          if (mask[std::size_t(ti) * hw + std::size_t(y) * std::size_t(w) + std::size_t(x)] != 0u) {
            y_min = std::min(y_min, y);
            y_max = std::max(y_max, y);
            x_min = std::min(x_min, x);
            x_max = std::max(x_max, x);
          }
      if (x_max < x_min) continue;
    }
    for (int y = y_min; y <= y_max; ++y) {
      const int sy = op.flip_y ? (y_min + y_max - y) : y;
      for (int x = x_min; x <= x_max; ++x) {
        const std::size_t dp = std::size_t(y) * std::size_t(w) + std::size_t(x);
        if (!mask.empty() && mask[std::size_t(ti) * hw + dp] == 0u) continue;
        const int sx = op.flip_x ? (x_min + x_max - x) : x;
        const std::size_t sp = std::size_t(sy) * std::size_t(w) + std::size_t(sx);
        for (int ch = 0; ch < c; ++ch) {
          const std::size_t base = (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw;
          x_io[base + dp] = x_src[base + sp];
          eps_io[base + dp] = e_src[base + sp];
        }
      }
    }
  }
}

void apply_retime_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const std::uint8_t> mask,
                         const EditOp& op, int c, int t, int h, int w) {
  const std::size_t elems = checked_elems(c, t, h, w);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (x_io.size() != elems || eps_io.size() != elems || (!mask.empty() && mask.size() != thw))
    throw std::invalid_argument("edit: apply_retime_op_cpu shape mismatch");
  if (t <= 1 || std::fabs(op.retime_speed - 1.f) <= 1e-6f) return;

  std::vector<float> x_src(x_io.begin(), x_io.end()), e_src(eps_io.begin(), eps_io.end());
  for (int ti = 0; ti < t; ++ti) {
    const float st = std::clamp(float(ti) * op.retime_speed, 0.f, float(t - 1));
    const int t0 = int(std::floor(st));
    const int t1 = std::min(t0 + 1, t - 1);
    const float frac = st - float(t0);
    const int tnn = std::clamp(int(std::lround(st)), 0, t - 1);
    for (std::size_t p = 0; p < hw; ++p) {
      if (!mask.empty() && mask[std::size_t(ti) * hw + p] == 0u) continue;
      for (int ch = 0; ch < c; ++ch) {
        const std::size_t c_base = std::size_t(ch) * std::size_t(t) * hw;
        x_io[c_base + std::size_t(ti) * hw + p] =
            (1.f - frac) * x_src[c_base + std::size_t(t0) * hw + p] + frac * x_src[c_base + std::size_t(t1) * hw + p];
        eps_io[c_base + std::size_t(ti) * hw + p] = e_src[c_base + std::size_t(tnn) * hw + p];
      }
    }
  }
}

void apply_renoise_op_cpu(std::span<float> x_io, std::span<float> eps_io, float sigma,
                          std::span<const std::uint8_t> mask, const EditOp& op, int c, int t, int h, int w,
                          std::span<const float> fresh_eps) {
  const std::size_t elems = checked_elems(c, t, h, w);
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t thw = std::size_t(t) * hw;
  if (x_io.size() != elems || eps_io.size() != elems || fresh_eps.size() != elems ||
      (!mask.empty() && mask.size() != thw))
    throw std::invalid_argument("edit: apply_renoise_op_cpu shape mismatch");

  std::vector<float> sig;
  signal_from_state(x_io, eps_io, sigma, sig);
  if (op.blur_inside > 0) {
    std::vector<float> blurred;
    box_blur_2d_cpu(sig, blurred, c, t, h, w, op.blur_inside);
    for (int ti = 0; ti < t; ++ti) {
      for (std::size_t p = 0; p < hw; ++p) {
        if (!mask.empty() && mask[std::size_t(ti) * hw + p] == 0u) continue;
        for (int ch = 0; ch < c; ++ch) {
          const std::size_t idx = (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p;
          sig[idx] = blurred[idx];
        }
      }
    }
  }

  std::vector<float> low_old, low_new;
  const int low_r = op.keep_low > 0.f ? std::max(1, int(std::lround(1.f / std::max(op.keep_low, 0.05f)))) : 0;
  if (low_r > 0) {
    box_blur_2d_cpu(eps_io, low_old, c, t, h, w, low_r);
    box_blur_2d_cpu(fresh_eps, low_new, c, t, h, w, low_r);
  }

  const float a = std::clamp(op.renoise_strength, 0.f, 1.f);
  const float ca = std::sqrt(std::max(0.f, 1.f - a * a));
  for (int ti = 0; ti < t; ++ti) {
    for (std::size_t p = 0; p < hw; ++p) {
      if (!mask.empty() && mask[std::size_t(ti) * hw + p] == 0u) continue;
      for (int ch = 0; ch < c; ++ch) {
        const std::size_t idx = (std::size_t(ch) * std::size_t(t) + std::size_t(ti)) * hw + p;
        const float e_mix = low_r > 0
                                ? (low_old[idx] + (fresh_eps[idx] - low_new[idx]))
                                : (ca * eps_io[idx] + a * fresh_eps[idx]);
        eps_io[idx] = e_mix;
        x_io[idx] = (1.f - sigma) * sig[idx] + sigma * e_mix;
      }
    }
  }
}

}  // namespace tela::model::edit

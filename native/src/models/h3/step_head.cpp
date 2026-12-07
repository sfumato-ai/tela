#include "models/h3/step_head.h"

#include "core/log.h"
#include "models/common/sampler.h"
#include "models/h3/config.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/h3/lora_policy.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::model {
namespace {

static_assert(video_in >= audio_in);

PddConfig probe_checkpoint_pdd(const Safetensors& ckpt, bool& has_audio) {
  const std::string root = ckpt.has("adaln_t_table") ? "" : "model.diffusion_model.";
  has_audio = ckpt.has(root + "audio_patch_proj.weight");
  auto rows_of = [&](std::string_view rel) -> std::int64_t {
    const std::string full = root + std::string(rel);
    if (!ckpt.has(full)) return 0;
    const TensorView& v = ckpt.at(full);
    return v.shape.size() == 2 ? v.shape[0] : 0;
  };
  const auto cfg_it = ckpt.metadata().find("config");
  const std::string_view cfg_json =
      cfg_it != ckpt.metadata().end() ? std::string_view(cfg_it->second) : std::string_view{};
  return parse_pdd_config(cfg_json, rows_of("final_layer.video_out.weight"), rows_of("final_layer.audio_out.weight"));
}

void check_head_conflicts(const std::filesystem::path& ckpt_path, int pdd_steps, bool ckpt_basis,
                          const std::filesystem::path& basis_lora, const std::filesystem::path& dwd_adapter = {},
                          const std::filesystem::path& overlay = {}) {
  if (pdd_steps > 1 && ckpt_basis) {
    throw std::runtime_error(ckpt_path.string() +
                             ": checkpoint contains both PDD multi-head weights and AnyFlow 2.0 basis_proj tensors");
  }
  const bool has_overlay = !dwd_adapter.empty() || !overlay.empty();
  const std::string ov = has_overlay ? (dwd_adapter.empty() ? overlay : dwd_adapter).filename().string() : std::string{};
  if (!basis_lora.empty()) {
    if (pdd_steps > 1) {
      throw std::runtime_error("AnyFlow 2.0 LoRA (" + basis_lora.filename().string() +
                               ") cannot be combined with a PDD multi-head checkpoint (pdd_steps=" +
                               std::to_string(pdd_steps) + "); use a stock single-head H3 checkpoint");
    }
    if (ckpt_basis) {
      throw std::runtime_error("AnyFlow 2.0 LoRA (" + basis_lora.filename().string() +
                               ") cannot be stacked on a checkpoint that already embeds AnyFlow 2.0 basis heads");
    }
    if (has_overlay) {
      throw std::runtime_error("AnyFlow 2.0 LoRA (" + basis_lora.filename().string() +
                               ") cannot be combined with DiT adapter overlay / --dwd-adapter (" + ov + ")");
    }
  } else if (ckpt_basis && has_overlay) {
    throw std::runtime_error(ckpt_path.filename().string() +
                             ": self-contained AnyFlow 2.0 checkpoint cannot be combined with DiT adapter overlay / "
                             "--dwd-adapter (" + ov + ")");
  }
}

}

std::size_t StepHead::dyn_weight_elems() const noexcept {
  return is_dynamic() ? std::size_t(video_in) * std::size_t(hidden) : 0;
}

std::size_t StepHead::dyn_bias_elems() const noexcept {
  return (has_output_head() && kind == HeadKind::pdd) ? std::size_t(video_in) : 0;
}

std::size_t StepHead::scratch_bytes() const noexcept {
  if (!has_output_head() || kind != HeadKind::horizon_basis) return 0;
  const std::size_t v =
      basis::scratch_bytes(video_basis.out_dim, video_basis.rank, video_basis.basis_count);
  const std::size_t a =
      basis::scratch_bytes(audio_basis.out_dim, audio_basis.rank, audio_basis.basis_count);
  return std::max(v, a);
}

std::array<basis::StreamSpec, 2> basis_streams(bool require_audio) noexcept {
  return {{
      {k_video_basis_stem, video_in, hidden, true},
      {k_audio_basis_stem, audio_in, hidden, require_audio},
  }};
}

PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows, std::int64_t audio_out_rows) {
  PddConfig out;
  if (!config_json.empty()) {
    const nlohmann::json root = nlohmann::json::parse(config_json);
    const nlohmann::json* node = &root;
    if (root.is_object() && root.contains("transformer") && root.at("transformer").is_object())
      node = &root.at("transformer");
    if (node->is_object()) {
      if (node->contains("pdd_steps") && !node->at("pdd_steps").is_null())
        out.steps = node->at("pdd_steps").get<int>();
      if (node->contains("pdd_sigmas") && node->at("pdd_sigmas").is_array())
        for (const auto& v : node->at("pdd_sigmas")) out.sigmas.push_back(v.get<float>());
    }
  }
  if (out.steps < 1) throw std::runtime_error("pdd: pdd_steps must be at least 1");
  if (out.steps == 1 && out.sigmas.size() >= 3) out.steps = int(out.sigmas.size()) - 1;
  if (video_out_rows > 0) {
    if (video_out_rows % video_in != 0)
      throw std::runtime_error("pdd: final_layer.video_out rows (" + std::to_string(video_out_rows) +
                               ") is not a multiple of " + std::to_string(video_in));
    const int inferred = int(video_out_rows / video_in);
    if (out.steps == 1 && inferred > 1) out.steps = inferred;
    else if (inferred != out.steps)
      throw std::runtime_error("pdd: metadata pdd_steps (" + std::to_string(out.steps) +
                               ") disagrees with final_layer.video_out rows (" + std::to_string(video_out_rows) + ")");
  }
  if (audio_out_rows > 0) {
    if (audio_out_rows % audio_in != 0)
      throw std::runtime_error("pdd: final_layer.audio_out rows (" + std::to_string(audio_out_rows) +
                               ") is not a multiple of " + std::to_string(audio_in));
    const int inferred = int(audio_out_rows / audio_in);
    if (inferred == 1) out.audio_steps = 1;
    else if (out.steps > 1 && inferred == out.steps) out.audio_steps = inferred;
    else
      throw std::runtime_error("pdd: final_layer.audio_out rows (" + std::to_string(audio_out_rows) +
                               ") disagrees with pdd_steps (" + std::to_string(out.steps) + ")");
  }
  if (!out.sigmas.empty()) {
    if (int(out.sigmas.size()) != out.steps + 1)
      throw std::runtime_error("pdd: pdd_sigmas has " + std::to_string(out.sigmas.size()) +
                               " values, need pdd_steps + 1 (" + std::to_string(out.steps + 1) + ")");
    for (std::size_t i = 1; i < out.sigmas.size(); ++i)
      if (!(out.sigmas[i] < out.sigmas[i - 1]))
        throw std::runtime_error("pdd: pdd_sigmas must strictly decrease");
  }
  return out;
}

std::vector<float> pdd_grid(int pdd_steps, float flow_shift) {
  if (pdd_steps < 1) throw std::runtime_error("pdd_grid: pdd_steps must be positive");
  std::vector<float> grid(std::size_t(pdd_steps) + 1);
  const float shift = flow_shift > 0.f ? flow_shift : 1.f;
  for (int k = 0; k <= pdd_steps; ++k) grid[std::size_t(k)] = shift_sigma(float(pdd_steps - k) / float(pdd_steps), 1.f, shift);
  return grid;
}

PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
  if (pdd_steps < 1) throw std::runtime_error("pdd_span: pdd_steps must be positive");
  const int gsz = std::min(pdd_steps + 1, int(grid.size()));
  if (gsz < 2) throw std::runtime_error("pdd_span: grid needs at least 2 sigmas");
  auto nearest = [&](float s) {
    int best = 0;
    float best_d = std::fabs(grid[0] - s);
    for (int k = 1; k < gsz; ++k) {
      const float d = std::fabs(grid[k] - s);
      if (d < best_d) { best_d = d; best = k; }
    }
    return best;
  };
  const int start = std::min(nearest(sigma), pdd_steps - 1);
  const int stop = std::min(std::max(nearest(sigma_next), start + 1), pdd_steps);
  return {start, stop};
}

PddBlend plan_pdd_blend(std::span<const float> pdd_sigmas, int pdd_steps, float cur_v, float next_v,
                        float shift_from, float shift_to) {
  const bool shifted = shift_from > 0.f && shift_to > 0.f && shift_to != shift_from;
  const float cur = shifted ? shift_sigma(cur_v, shift_from, shift_to) : cur_v;
  const float next = shifted ? shift_sigma(next_v, shift_from, shift_to) : next_v;
  std::vector<float> owned;
  std::span<const float> grid = pdd_sigmas;
  if (int(pdd_sigmas.size()) < pdd_steps + 1) {
    owned = pdd_grid(pdd_steps, shifted ? shift_to : shift_from);
    grid = owned;
  } else if (shifted) {
    owned.resize(pdd_sigmas.size());
    for (std::size_t i = 0; i < pdd_sigmas.size(); ++i) owned[i] = shift_sigma(pdd_sigmas[i], shift_from, shift_to);
    grid = owned;
  }
  const PddSpan span = pdd_span(grid, pdd_steps, cur, next);
  const int count = span.stop - span.start;
  if (count > 64) throw std::runtime_error("pdd: span count exceeds max 64");
  PddBlend out{.start = span.start, .count = count};
  if (count == 1) return out;
  float dt_sum = 0.f;
  for (int k = 0; k < count; ++k) {
    out.weights[k] = grid[span.start + k] - grid[span.start + k + 1];
    dt_sum += out.weights[k];
  }
  if (!(dt_sum > 0.f)) throw std::runtime_error("pdd: non-positive dt span");
  for (int k = 0; k < count; ++k) out.weights[k] /= dt_sum;
  return out;
}

void validate_head_compat(const std::filesystem::path& checkpoint, std::span<const lora::File> eff_loras,
                          const std::filesystem::path& dwd_adapter, const std::filesystem::path& overlay) {
  const Safetensors ckpt(checkpoint);
  bool has_audio = true;
  const PddConfig pdd = probe_checkpoint_pdd(ckpt, has_audio);
  const auto streams = basis_streams(has_audio);
  const bool ckpt_basis = basis::has_any_stream(ckpt, streams);
  check_head_conflicts(checkpoint, pdd.steps, ckpt_basis, {}, dwd_adapter, overlay);
  if (ckpt_basis) {
    basis::validate_streams(ckpt, checkpoint, streams, 1.f);
    (void)basis::parse_meta(ckpt, checkpoint);
  }

  std::filesystem::path basis_lora;
  for (const lora::File& f : eff_loras) {
    if (!std::isfinite(f.strength))
      throw std::runtime_error(f.path.string() + ": non-finite LoRA strength");
    if (f.strength == 0.f) continue;
    const Safetensors st(f.path);
    if (!basis::has_any_stream(st, streams)) continue;
    basis::validate_streams(st, f.path, streams, f.strength);
    (void)basis::parse_meta(st, f.path);
    if (!basis_lora.empty()) {
      throw std::runtime_error("conflicting AnyFlow 2.0 basis heads: " + basis_lora.filename().string() + " and " +
                               f.path.filename().string() + " (only one AnyFlow 2.0 adapter may be active)");
    }
    basis_lora = f.path;
  }

  check_head_conflicts(checkpoint, pdd.steps, ckpt_basis, basis_lora, dwd_adapter, overlay);
}

std::optional<BasisSource> find_basis_source(const lora::Stack& stack, std::optional<lora::Apply> filter,
                                             bool require_audio) {
  const auto streams = basis_streams(require_audio);
  std::optional<BasisSource> found;
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    const lora::File& f = stack.files[i];
    if (filter && f.apply != *filter) continue;
    if (!std::isfinite(f.strength))
      throw std::runtime_error(f.path.string() + ": non-finite LoRA strength");
    if (f.strength == 0.f) continue;
    if (!basis::has_any_stream(stack.maps[i], streams)) continue;
    if (found) {
      throw std::runtime_error("conflicting AnyFlow 2.0 basis heads: " + found->path.filename().string() + " and " +
                               f.path.filename().string() + " (only one AnyFlow 2.0 adapter may be active)");
    }
    found = BasisSource{&stack.maps[i], f.path, f.strength};
  }
  return found;
}

std::optional<BasisSource> resolve_folded_basis(const Safetensors& ckpt, const std::filesystem::path& ckpt_path,
                                                const lora::Stack& stack, int pdd_steps, bool has_audio) {
  const bool ckpt_basis = basis::has_any_stream(ckpt, basis_streams(has_audio));
  const auto fold_basis = find_basis_source(stack, lora::Apply::fold, has_audio);
  check_head_conflicts(ckpt_path, pdd_steps, ckpt_basis, fold_basis ? fold_basis->path : std::filesystem::path{});
  if (fold_basis) return fold_basis;
  if (ckpt_basis) return BasisSource{&ckpt, ckpt_path, 1.f};
  return std::nullopt;
}

std::optional<BasisSource> resolve_branch_basis(const lora::Stack& stack, const StepHead& head, bool has_audio) {
  const auto branch_basis = find_basis_source(stack, lora::Apply::branch, has_audio);
  if (!branch_basis) return std::nullopt;
  const int pdd_steps = head.kind == HeadKind::pdd ? head.pdd_steps : 1;
  check_head_conflicts({}, pdd_steps, head.basis_in_main_heap, branch_basis->path);
  basis::validate_streams(*branch_basis->file, branch_basis->path, basis_streams(has_audio), branch_basis->strength);
  (void)basis::parse_meta(*branch_basis->file, branch_basis->path);
  return branch_basis;
}

void load_basis_head(const BasisSource& src, Heap& dst_heap, bool has_audio, StepHead& head, bool in_main_heap,
                     cudaStream_t stream, PinnedUploader* uploader) {
  const auto streams = basis_streams(has_audio);
  basis::validate_streams(*src.file, src.path, streams, src.strength);
  const basis::Meta meta = basis::parse_meta(*src.file, src.path);
  const auto active = std::span<const basis::StreamSpec>(streams).subspan(0, has_audio ? 2 : 1);
  const std::size_t bytes = basis::factor_bytes(*src.file, active);
  void* mem = dst_heap.alloc(bytes, 256);
  const std::vector<basis::Factors> factors =
      basis::load_factors(*src.file, src.path, active, src.strength, mem, stream, uploader);

  StepHead next = head;
  next.kind = HeadKind::horizon_basis;
  next.basis_kind = meta.kind;
  next.video_basis = factors[0];
  next.audio_basis = (has_audio && factors.size() > 1) ? factors[1] : basis::Factors{};
  next.basis_in_main_heap = in_main_heap;
  next.default_final_step_scale = meta.final_step_scale;
  next.default_steps = meta.default_steps;
  head = std::move(next);

  log("anyflow2",
      std::format("loaded horizon basis head: basis={} rank={} v_scale={:.3f} a_scale={:.3f} heap={} ({:.2f} MiB)",
                  head.video_basis.basis_count, head.video_basis.rank, head.video_basis.scale,
                  has_audio ? head.audio_basis.scale : 0.f, in_main_heap ? "main" : "branch",
                  double(bytes) / (1024.0 * 1024.0)));
}

HeadView select_head(const StepHead& head, bool is_audio, const StepInterval& iv, const HeadScratch& scratch,
                     cudaStream_t stream) {
  const __nv_bfloat16* base_w = is_audio ? head.audio_w : head.video_w;
  const float* base_b = is_audio ? head.audio_b : head.video_b;
  const int out_dim = is_audio ? audio_in : video_in;
  if (head.kind == HeadKind::plain) return {base_w, base_b};

  if (head.kind == HeadKind::pdd) {
    const int steps = is_audio ? head.pdd_audio_steps : head.pdd_steps;
    if (steps <= 1) return {base_w, base_b};
    const PddBlend blend = plan_pdd_blend(head.pdd_sigmas, steps, iv.sigma, iv.sigma_next, iv.shift_from, iv.shift_to);
    const std::size_t one_w = std::size_t(out_dim) * std::size_t(hidden);
    const std::size_t one_b = std::size_t(out_dim);
    if (blend.count == 1)
      return {base_w + std::size_t(blend.start) * one_w, base_b + std::size_t(blend.start) * one_b};
    if (!scratch.dyn_w || !scratch.dyn_b)
      throw std::invalid_argument("select_head: PDD multi-bin blend requires dyn_w and dyn_b scratch");
    embed::blend_pdd_head_gpu(base_w, base_b, one_w, one_b, blend.start, blend.count, blend.weights.data(),
                              scratch.dyn_w, scratch.dyn_b, stream);
    return {scratch.dyn_w, scratch.dyn_b};
  }

  const basis::Factors& f = is_audio ? head.audio_basis : head.video_basis;
  if (!f.a || !f.b) return {base_w, base_b};
  if (!scratch.dyn_w) throw std::invalid_argument("select_head: horizon_basis requires dyn_w scratch");
  float stack_c[256];
  std::vector<float> heap_c;
  std::span<float> c;
  if (f.basis_count <= 256) {
    c = std::span<float>(stack_c, std::size_t(f.basis_count));
  } else {
    heap_c.resize(std::size_t(f.basis_count));
    c = heap_c;
  }
  const float base_scale = basis::coeffs(head.basis_kind, iv.sigma, iv.sigma_next, iv.shift_from, c, iv.shift_to);
  basis::materialize(base_w, f, c, base_scale, scratch.dyn_w, scratch.scratch, scratch.scratch_bytes, stream);
  return {scratch.dyn_w, base_b};
}

}

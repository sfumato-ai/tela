#include "models/common/horizon_basis.h"

#include "core/check.h"
#include "core/math.h"
#include "core/parse.h"
#include "kernels/linear/blas.h"
#include "lora/lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::basis {
namespace {

constexpr int k_coeff_tile = 256;
constexpr int k_threads = 256;
constexpr std::size_t k_align = 256;
constexpr std::size_t k_gemm_ws_bytes = std::size_t(4) << 20;

struct CoeffTile {
  float c[k_coeff_tile];
  int count;
};

__global__ void blend_basis_kernel(const __nv_bfloat16* __restrict__ b, std::size_t elems, CoeffTile tile,
                                   float* __restrict__ accum, __nv_bfloat16* __restrict__ out, bool is_first,
                                   bool is_last) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  float acc = is_first ? 0.f : accum[i];
  for (int k = 0; k < tile.count; ++k)
    acc = fmaf(tile.c[k], __bfloat162float(b[std::size_t(k) * elems + i]), acc);
  if (is_last) out[i] = __float2bfloat16_rn(acc);
  else accum[i] = acc;
}

double raw_time(double s, double shift) noexcept {
  return s / (shift - (shift - 1.0) * s);
}

double segment_integral(double l, double r, double slope, double vl, double shift, double k) noexcept {
  const double len = r - l;
  if (!(len > 0.0)) return 0.0;
  const double zl = 1.0 + k * (1.0 - l);
  const double zr = zl - k * len;
  const double mass = (shift * len) / (zl * zr);
  const double beta = (k * len) / zl;
  const double f = (std::abs(beta) < 1e-3)
                       ? (0.5 + beta * (1.0 / 6.0 + beta * (1.0 / 12.0 + beta * (1.0 / 20.0))))
                       : ((beta + (1.0 - beta) * std::log(1.0 - beta)) / (beta * beta));
  return mass * (vl + slope * len * f);
}

bool is_float_dtype(Dtype d) noexcept {
  return d == Dtype::bf16 || d == Dtype::f16 || d == Dtype::f32;
}

std::string shape_text(const TensorView& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.shape.size(); ++i) out += (i ? ", " : "") + std::to_string(v.shape[i]);
  return out + "]";
}

std::optional<std::string> find_stream_stem(const Safetensors& st, std::string_view canonical_stem) noexcept {
  static constexpr std::string_view k_downs[] = {".lora_A.weight", ".lora_down.weight"};
  for (const std::string& name : st.names()) {
    const std::string_view sv(name);
    for (std::string_view sfx : k_downs) {
      if (!sv.ends_with(sfx)) continue;
      const std::string_view raw = sv.substr(0, sv.size() - sfx.size());
      if (lora::strip_prefixes(raw) == canonical_stem) return std::string(raw);
    }
  }
  return std::nullopt;
}

std::optional<std::string_view> peft_stem_prefix(std::string_view name) noexcept {
  static constexpr std::string_view k_infixes[] = {".lora_A.", ".lora_B.", ".lora_down.", ".lora_up."};
  for (std::string_view infix : k_infixes) {
    const std::size_t pos = name.find(infix);
    if (pos != std::string_view::npos && name.substr(pos + infix.size()) != "weight") return name.substr(0, pos);
  }
  return std::nullopt;
}

std::optional<std::string_view> orphan_stem_prefix(std::string_view name) noexcept {
  static constexpr std::string_view k_tails[] = {".lora_B.weight", ".lora_up.weight", ".alpha"};
  for (std::string_view tail : k_tails) {
    if (name.ends_with(tail)) return name.substr(0, name.size() - tail.size());
  }
  return std::nullopt;
}

bool matches_any_spec(std::string_view raw_stem, std::span<const StreamSpec> specs) noexcept {
  const std::string_view bare = lora::strip_prefixes(raw_stem);
  for (const StreamSpec& sp : specs)
    if (bare == sp.stem) return true;
  return false;
}

std::optional<std::string_view> find_meta(const Safetensors& st, std::string_view primary, std::string_view alias) {
  const auto& m = st.metadata();
  if (const auto it = m.find(std::string(primary)); it != m.end() && !it->second.empty()) return it->second;
  if (!alias.empty()) {
    if (const auto it = m.find(std::string(alias)); it != m.end() && !it->second.empty()) return it->second;
  }
  return std::nullopt;
}

std::vector<std::byte> to_bf16_bytes(const Safetensors& st, const std::string& name, const TensorView& v) {
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<std::byte> out(count * sizeof(__nv_bfloat16));
  if (v.dtype == Dtype::bf16) {
    std::memcpy(out.data(), v.data, out.size());
  } else {
    read_into(st, name, reinterpret_cast<__nv_bfloat16*>(out.data()), count);
  }
  return out;
}

}

float coeffs(Kind kind, float sigma, float sigma_next, float shift_from, std::span<float> out, float shift_to) {
  if (kind != Kind::triangular) throw std::invalid_argument("horizon_basis: unsupported basis kind");
  if (out.empty()) throw std::invalid_argument("horizon_basis: basis_count must be positive");
  if (!std::isfinite(shift_from) || !(shift_from > 0.f))
    throw std::invalid_argument("horizon_basis: invalid shift");
  if (shift_to != 0.f && (!std::isfinite(shift_to) || !(shift_to > 0.f)))
    throw std::invalid_argument("horizon_basis: invalid shift_to");
  if (!std::isfinite(sigma) || !std::isfinite(sigma_next) || sigma < -1e-5f || sigma > 1.f + 1e-5f ||
      sigma_next < -1e-5f || sigma_next > 1.f + 1e-5f || sigma_next > sigma + 1e-5f)
    throw std::invalid_argument("horizon_basis: invalid descending sigma interval");

  const double s_cur = std::clamp(double(sigma), 0.0, 1.0);
  const double s_next = std::clamp(double(sigma_next), 0.0, s_cur);
  const double u0 = std::clamp(1.0 - raw_time(s_cur, double(shift_from)), 0.0, 1.0);
  const double u1 = std::clamp(1.0 - raw_time(s_next, double(shift_from)), u0, 1.0);
  const double shift = double(shift_to > 0.f ? shift_to : shift_from);

  const int count = int(out.size());
  if (count == 1) {
    out[0] = 1.f;
    return 1.f;
  }

  const double h = 1.0 / double(count - 1);
  if (u1 - u0 < 1e-6) {
    for (int i = 0; i < count; ++i) {
      const double mu = double(i) * h;
      out[std::size_t(i)] = float(std::max(0.0, 1.0 - std::abs(u0 - mu) / h));
    }
  } else {
    const double k = shift - 1.0;
    const double delta = (shift * (u1 - u0)) / ((1.0 + k * (1.0 - u0)) * (1.0 + k * (1.0 - u1)));
    const double inv_h = 1.0 / h;
    for (int i = 0; i < count; ++i) {
      const double mu = double(i) * h;
      const double lp = std::max(u0, mu - h), rp = std::min(u1, mu);
      const double ri = segment_integral(lp, rp, inv_h, 1.0 + (lp - mu) * inv_h, shift, k);
      const double lm = std::max(u0, mu), rm = std::min(u1, mu + h);
      const double di = segment_integral(lm, rm, -inv_h, 1.0 - (lm - mu) * inv_h, shift, k);
      out[std::size_t(i)] = float((ri + di) / delta);
    }
  }

  double sum = 0.0;
  for (float v : out) sum += double(v);
  return float(sum);
}

std::size_t scratch_bytes(int out_dim, int rank, int basis_count) noexcept {
  if (out_dim <= 0 || rank <= 0 || basis_count <= 0) return 0;
  const std::size_t elems = std::size_t(out_dim) * std::size_t(rank);
  const std::size_t b_eff = round_up(elems * sizeof(__nv_bfloat16), k_align);
  const std::size_t accum = basis_count > k_coeff_tile ? round_up(elems * sizeof(float), k_align) : 0;
  return b_eff + accum + k_gemm_ws_bytes;
}

void materialize(const __nv_bfloat16* base_w, const Factors& factors, std::span<const float> c, float base_scale,
                 __nv_bfloat16* out_w, void* scratch, std::size_t scratch_n, cudaStream_t stream) {
  if (!base_w || !out_w || !factors.a || !factors.b)
    throw std::invalid_argument("horizon_basis: null weight or factor pointer");
  if (out_w == base_w) throw std::invalid_argument("horizon_basis: out_w must not alias base_w");
  if (factors.out_dim <= 0 || factors.in_dim <= 0 || factors.rank <= 0 || factors.basis_count <= 0)
    throw std::invalid_argument("horizon_basis: non-positive factor dimensions");
  if (c.size() != std::size_t(factors.basis_count))
    throw std::invalid_argument("horizon_basis: coefficient count does not match basis_count");
  if (!std::isfinite(factors.scale) || !std::isfinite(base_scale))
    throw std::invalid_argument("horizon_basis: non-finite scale");
  for (float v : c) {
    if (!std::isfinite(v)) throw std::invalid_argument("horizon_basis: non-finite coefficient");
  }

  const std::size_t out_bytes = std::size_t(factors.out_dim) * std::size_t(factors.in_dim) * sizeof(__nv_bfloat16);
  if (factors.scale == 0.f && base_scale == 1.f) {
    CUDA_CHECK(cudaMemcpyAsync(out_w, base_w, out_bytes, cudaMemcpyDeviceToDevice, stream));
    return;
  }

  const std::size_t need = scratch_bytes(factors.out_dim, factors.rank, factors.basis_count);
  if (!scratch || scratch_n < need)
    throw std::invalid_argument("horizon_basis: scratch buffer too small for materialize");

  const std::size_t elems = std::size_t(factors.out_dim) * std::size_t(factors.rank);
  const std::size_t b_eff_bytes = round_up(elems * sizeof(__nv_bfloat16), k_align);
  const std::size_t accum_bytes =
      factors.basis_count > k_coeff_tile ? round_up(elems * sizeof(float), k_align) : 0;
  auto* at = static_cast<std::byte*>(scratch);
  auto* b_eff = reinterpret_cast<__nv_bfloat16*>(at);
  at += b_eff_bytes;
  auto* accum = accum_bytes > 0 ? reinterpret_cast<float*>(at) : nullptr;
  at += accum_bytes;
  void* ws = at;

  const unsigned grid = blocks_for(elems, k_threads);
  for (int off = 0; off < factors.basis_count; off += k_coeff_tile) {
    CoeffTile tile{};
    tile.count = std::min(k_coeff_tile, factors.basis_count - off);
    for (int k = 0; k < tile.count; ++k) tile.c[k] = c[std::size_t(off + k)];
    const __nv_bfloat16* b_slice = factors.b + std::size_t(off) * elems;
    blend_basis_kernel<<<grid, k_threads, 0, stream>>>(
        b_slice, elems, tile, accum, b_eff, off == 0, off + tile.count == factors.basis_count);
    CUDA_CHECK(cudaGetLastError());
  }

  CUDA_CHECK(cudaMemcpyAsync(out_w, base_w, out_bytes, cudaMemcpyDeviceToDevice, stream));
  linear::DenseGemm g{};
  g.w = factors.a;
  g.x = b_eff;
  g.y = out_w;
  g.m = factors.out_dim;
  g.n = factors.in_dim;
  g.k = factors.rank;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.alpha = factors.scale;
  g.beta = base_scale;
  g.workspace = ws;
  g.workspace_bytes = k_gemm_ws_bytes;
  g.trans_w = false;
  g.trans_x = false;
  linear::dense_gemm(g, stream);
}

Meta parse_meta(const Safetensors& st, const std::filesystem::path& path) {
  Meta out{};
  if (const auto kind_sv = find_meta(st, "horizon_basis", "")) {
    if (*kind_sv == "triangular") out.kind = Kind::triangular;
    else
      throw std::runtime_error(path.string() + ": unsupported __metadata__.horizon_basis '" + std::string(*kind_sv) +
                               "' (expected 'triangular')");
  }
  if (const auto scale_sv = find_meta(st, "horizon_final_step_scale", "anyflow2_final_step_size_scale")) {
    try {
      std::size_t end = 0;
      const std::string s(*scale_sv);
      const float v = std::stof(s, &end);
      if (end != s.size() || !std::isfinite(v) || !(v > 0.f)) throw std::invalid_argument("range");
      out.final_step_scale = v;
    } catch (const std::exception&) {
      throw std::runtime_error(path.string() + ": invalid __metadata__.horizon_final_step_scale '" +
                               std::string(*scale_sv) + "'");
    }
  } else {
    out.final_step_scale =
        parse::ascii_lower(path.filename().string()).find("ref2va") != std::string::npos ? 0.6f : 0.5f;
  }
  if (const auto steps_sv = find_meta(st, "horizon_steps", "anyflow2_steps")) {
    try {
      std::size_t end = 0;
      const std::string s(*steps_sv);
      const int v = std::stoi(s, &end);
      if (end != s.size() || v < 1) throw std::invalid_argument("range");
      out.default_steps = v;
    } catch (const std::exception&) {
      throw std::runtime_error(path.string() + ": invalid __metadata__.horizon_steps '" + std::string(*steps_sv) +
                               "'");
    }
  }
  return out;
}

bool has_any_stream(const Safetensors& st, std::span<const StreamSpec> specs) noexcept {
  for (const StreamSpec& sp : specs) {
    if (find_stream_stem(st, sp.stem).has_value()) return true;
  }
  for (const std::string& name : st.names()) {
    if (const auto p = peft_stem_prefix(name); p && matches_any_spec(*p, specs)) return true;
    if (const auto p = orphan_stem_prefix(name); p && matches_any_spec(*p, specs)) return true;
  }
  return false;
}

void validate_streams(const Safetensors& st, const std::filesystem::path& path, std::span<const StreamSpec> specs,
                      float strength) {
  if (!std::isfinite(strength)) throw std::runtime_error(path.string() + ": non-finite LoRA strength");
  for (const std::string& name : st.names()) {
    if (const auto p = peft_stem_prefix(name); p && matches_any_spec(*p, specs)) {
      throw std::runtime_error(path.string() + ": unconverted PEFT adapter infix in '" + name +
                               "'; convert with scripts/convert_anyflow2.py");
    }
    if (const auto p = orphan_stem_prefix(name); p && matches_any_spec(*p, specs)) {
      if (!lora::find_suffix_pair(st, *p).has_value()) {
        throw std::runtime_error(path.string() + ": orphaned basis_proj tensor '" + name +
                                 "' has no matching lora_A/lora_down");
      }
    }
  }

  for (const StreamSpec& sp : specs) {
    const auto stem_opt = find_stream_stem(st, sp.stem);
    if (!stem_opt) {
      if (sp.required) {
        throw std::runtime_error(path.string() + ": AnyFlow 2.0 H3 LoRA is missing " + std::string(sp.stem) +
                                 ".lora_{A,B}.weight");
      }
      continue;
    }
    const auto pair = lora::find_suffix_pair(st, *stem_opt);
    const std::string a_name = *stem_opt + std::string(pair->down);
    const std::string b_name = *stem_opt + std::string(pair->up);
    if (!st.has(b_name)) {
      throw std::runtime_error(path.string() + ": " + a_name + " has no matching " + b_name);
    }
    const TensorView &a = st.at(a_name), &b = st.at(b_name);
    const bool ok = is_float_dtype(a.dtype) && is_float_dtype(b.dtype) && a.shape.size() == 2 &&
                    b.shape.size() == 2 && a.shape[0] >= 1 && a.shape[1] == sp.in_dim && b.shape[1] == a.shape[0] &&
                    b.shape[0] >= sp.out_dim && (b.shape[0] % sp.out_dim) == 0;
    if (!ok) {
      throw std::runtime_error(path.string() + ": " + std::string(sp.stem) + " shape/dtype mismatch (A=" +
                               shape_text(a) + ", B=" + shape_text(b) + ", need in_dim=" + std::to_string(sp.in_dim) +
                               ", B rows divisible by " + std::to_string(sp.out_dim) + ")");
    }
    (void)lora::resolve_scale(st, path, *stem_opt, int(a.shape[0]), strength);
  }
}

std::size_t factor_bytes(const Safetensors& st, std::span<const StreamSpec> specs) {
  std::size_t total = 0;
  for (const StreamSpec& sp : specs) {
    const auto stem_opt = find_stream_stem(st, sp.stem);
    if (!stem_opt) continue;
    const auto pair = lora::find_suffix_pair(st, *stem_opt);
    const TensorView& a = st.at(*stem_opt + std::string(pair->down));
    const TensorView& b = st.at(*stem_opt + std::string(pair->up));
    total += round_up(std::size_t(a.shape[0]) * std::size_t(a.shape[1]) * sizeof(__nv_bfloat16), k_align);
    total += round_up(std::size_t(b.shape[0]) * std::size_t(b.shape[1]) * sizeof(__nv_bfloat16), k_align);
  }
  return total;
}

std::vector<Factors> load_factors(const Safetensors& st, const std::filesystem::path& path,
                                  std::span<const StreamSpec> specs, float strength, void* dev_mem,
                                  cudaStream_t stream, PinnedUploader* uploader) {
  std::vector<Factors> out(specs.size());
  std::vector<DevCopy> batch;
  std::vector<std::vector<__nv_bfloat16>> conv_bufs;
  bool needs_sync = false;
  auto* at = static_cast<std::byte*>(dev_mem);

  auto upload = [&](const std::string& name, const TensorView& v) -> const __nv_bfloat16* {
    const std::size_t count = std::size_t(v.shape[0]) * std::size_t(v.shape[1]);
    const std::size_t bytes = count * sizeof(__nv_bfloat16);
    if (v.dtype == Dtype::bf16) {
      if (uploader) batch.push_back({at, st.slice(v)});
      else CUDA_CHECK(cudaMemcpyAsync(at, v.data, bytes, cudaMemcpyHostToDevice, stream));
    } else {
      conv_bufs.emplace_back(count);
      read_into(st, name, conv_bufs.back().data(), count);
      if (uploader) {
        batch.push_back({at, ByteSource{reinterpret_cast<const std::byte*>(conv_bufs.back().data()), bytes, nullptr, 0}});
      } else {
        CUDA_CHECK(cudaMemcpyAsync(at, conv_bufs.back().data(), bytes, cudaMemcpyHostToDevice, stream));
        needs_sync = true;
      }
    }
    const auto* dev = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(bytes, k_align);
    return dev;
  };

  for (std::size_t i = 0; i < specs.size(); ++i) {
    const StreamSpec& sp = specs[i];
    const auto stem_opt = find_stream_stem(st, sp.stem);
    if (!stem_opt) continue;
    const auto pair = lora::find_suffix_pair(st, *stem_opt);
    const std::string a_name = *stem_opt + std::string(pair->down);
    const std::string b_name = *stem_opt + std::string(pair->up);
    const TensorView &a = st.at(a_name), &b = st.at(b_name);
    const int rank = int(a.shape[0]);
    const float scale = lora::resolve_scale(st, path, *stem_opt, rank, strength);
    out[i] = {
        .a = upload(a_name, a),
        .b = upload(b_name, b),
        .basis_count = int(b.shape[0] / sp.out_dim),
        .out_dim = sp.out_dim,
        .in_dim = sp.in_dim,
        .rank = rank,
        .scale = scale,
    };
  }
  if (uploader && !batch.empty()) uploader->upload_batch(batch, stream);
  else if (needs_sync) gpu::sync_setup(stream);
  return out;
}

ExportData prepare_export(const Safetensors& st, const std::filesystem::path& path, std::span<const StreamSpec> specs,
                          float strength, std::string_view dst_root) {
  const Meta m = parse_meta(st, path);
  ExportData out;
  out.metadata = {
      {"horizon_basis", "triangular"},
      {"horizon_final_step_scale", std::format("{:g}", m.final_step_scale)},
      {"horizon_steps", std::to_string(m.default_steps)},
  };
  for (const StreamSpec& sp : specs) {
    const auto stem_opt = find_stream_stem(st, sp.stem);
    if (!stem_opt) continue;
    const auto pair = lora::find_suffix_pair(st, *stem_opt);
    const std::string a_name = *stem_opt + std::string(pair->down);
    const std::string b_name = *stem_opt + std::string(pair->up);
    const TensorView &a = st.at(a_name), &b = st.at(b_name);
    const int rank = int(a.shape[0]);
    const float scale = lora::resolve_scale(st, path, *stem_opt, rank, strength);
    const std::string dst_stem = std::string(dst_root) + std::string(sp.stem);

    std::vector<std::byte> a_bytes = to_bf16_bytes(st, a_name, a);
    out.specs.push_back({dst_stem + ".lora_A.weight", "BF16", a.shape, a_bytes.size()});
    out.payloads.push_back(std::move(a_bytes));

    std::vector<std::byte> b_bytes = to_bf16_bytes(st, b_name, b);
    out.specs.push_back({dst_stem + ".lora_B.weight", "BF16", b.shape, b_bytes.size()});
    out.payloads.push_back(std::move(b_bytes));

    if (std::fabs(scale - 1.f) > 1e-6f) {
      const float alpha = float(double(scale) * double(rank));
      std::vector<std::byte> alpha_bytes(sizeof(float));
      std::memcpy(alpha_bytes.data(), &alpha, sizeof(float));
      out.specs.push_back({dst_stem + ".alpha", "F32", {}, sizeof(float)});
      out.payloads.push_back(std::move(alpha_bytes));
    }
  }
  return out;
}

}

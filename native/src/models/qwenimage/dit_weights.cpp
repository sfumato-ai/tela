#include "models/qwenimage/dit_weights.h"

#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace tela::models::qwenimage {
namespace {

using tela::dtype_name;
using tela::format_shape;
using tela::Dtype;
using tela::Safetensors;
using tela::TensorView;
using tela::quant::verify_convrot_256;

constexpr std::int64_t k_triple_aux = 3;  // weight + weight_scale + comfy_quant

bool shape_eq(const TensorView& v, std::span<const std::int64_t> want) {
  if (v.shape.size() != want.size()) return false;
  for (std::size_t i = 0; i < want.size(); ++i)
    if (v.shape[i] != want[i]) return false;
  return true;
}

// Brace-list convenience: MSVC cannot implicitly convert {...} to std::span.
bool shape_eq(const TensorView& v, std::initializer_list<std::int64_t> want) {
  return shape_eq(v, std::span<const std::int64_t>(want.begin(), want.size()));
}

std::string block_prefix(int i) { return "transformer_blocks." + std::to_string(i) + "."; }

// All stems inside block i whose bundle must be verified as int8 convrot gs256.
std::vector<std::string> block_stems(int i) {
  const std::string p = block_prefix(i);
  std::vector<std::string> out;
  for (const char* s : k_attn_trunks) out.push_back(p + s);
  out.push_back(p + k_gate_up_stem);
  out.push_back(p + k_down_stem);
  return out;
}

// ---- Expected universe ---------------------------------------------------------------

struct Expected {
  std::string key;
  Dtype dtype;
  std::vector<std::int64_t> shape;  // empty => rank-only
};

struct QuantSpec {
  std::string stem;
  std::int64_t rows = 0, cols = 0;
};

std::vector<QuantSpec> block_quant_specs(int i, const QiDitArch& a) {
  const std::string p = block_prefix(i);
  std::vector<QuantSpec> out;
  const std::int64_t d = a.dim;
  out.push_back({p + "attn.to_q", d, d});
  out.push_back({p + "attn.to_k", d, d});
  out.push_back({p + "attn.to_v", d, d});
  out.push_back({p + "attn.to_out.0", d, d});
  out.push_back({p + "img_mlp.gate_up", 2 * a.ffn, d});
  out.push_back({p + "img_mlp.out", d, a.ffn});
  return out;
}

std::vector<Expected> build_expected(const QiDitArch& a) {
  std::vector<Expected> out;
  const auto add = [&out](std::string k, Dtype dt, std::vector<std::int64_t> s) {
    out.push_back(Expected{std::move(k), dt, std::move(s)});
  };
  // Roots, in k_root_keys order (dit-keys.tsv idx 0..5 / 646..648).
  const std::int64_t d = a.dim, lc = a.latent_in, cx = a.ctx_dim, ts = a.timestep_dim;
  add("img_in.weight", Dtype::bf16, {d, lc});
  add("modulation.1.weight", Dtype::bf16, {a.modulation_rows, d});
  add("norm_out.linear.weight", Dtype::bf16, {d, d});
  add("proj_out.weight", Dtype::bf16, {lc, d});
  add("time_text_embed.timestep_embedder.linear_1.weight", Dtype::bf16, {d, ts});
  add("time_text_embed.timestep_embedder.linear_2.weight", Dtype::bf16, {d, d});
  add("txt_in.in_layer.weight", Dtype::bf16, {cx, cx});
  add("txt_in.out_layer.weight", Dtype::bf16, {cx, cx});
  add("txt_in.text_norm.weight", Dtype::bf16, {cx});
  for (int i = 0; i < a.layers; ++i) {
    const std::string p = block_prefix(i);
    add(p + "attn.norm_q.weight", Dtype::bf16, {k_dit_head_dim});
    add(p + "attn.norm_k.weight", Dtype::bf16, {k_dit_head_dim});
    for (const QuantSpec& qs : block_quant_specs(i, a)) {
      add(qs.stem + ".weight", Dtype::i8, {qs.rows, qs.cols});
      add(qs.stem + ".weight_scale", Dtype::f32, {qs.rows, 1});
      add(qs.stem + ".comfy_quant", Dtype::u8, {});  // payload: 1D U8 1..4096 bytes (contract-checked)
    }
  }
  return out;
}

}  // namespace

namespace {
// Opt-in fingerprint trace: QI_DIT_PROBE_TRACE set => each disclaimer reason hits stderr.
// Purely diagnostic; semantics (never throws, optional return) are unchanged.
bool probe_trace_on() {
  static const bool on = [] {
    const char* e = std::getenv("QI_DIT_PROBE_TRACE");
    return e && *e && std::strcmp(e, "0") != 0;
  }();
  return on;
}
void probe_disclaim(const char* why) {
  if (probe_trace_on()) std::fprintf(stderr, "[probe_arch disclaim] %s\n", why);
}
}  // namespace

std::optional<QiDitArch> probe_arch(const Safetensors& st) {
  try {
    QiDitArch a{};
    // Anchor: img_in [dim, latent] with latent == z_dim 64 signature of this family.
    if (!st.has("img_in.weight")) { probe_disclaim("no img_in.weight"); return std::nullopt; }
    const TensorView& ii = st.at("img_in.weight");
    if (ii.dtype != Dtype::bf16 || ii.shape.size() != 2 || ii.shape[1] != k_dit_latent_in) {
      probe_disclaim("img_in anchor dtype/rank/latent mismatch");
      return std::nullopt;
    }
    a.dim = int(ii.shape[0]);
    a.latent_in = k_dit_latent_in;

    // modulation.1 rows must be exactly 4*dim (adaLN shift/scale/gate quad packing measured on the file).
    if (!st.has("modulation.1.weight")) { probe_disclaim("no modulation.1.weight"); return std::nullopt; }
    const TensorView& mod = st.at("modulation.1.weight");
    if (mod.dtype != Dtype::bf16 || mod.shape.size() != 2 || mod.shape[0] != 4 * a.dim) {
      probe_disclaim("modulation rows/dtype mismatch");
      return std::nullopt;
    }
    a.modulation_rows = int(mod.shape[0]);

    // proj_out closes the loop: [latent, dim].
    if (!st.has("proj_out.weight")) { probe_disclaim("no proj_out.weight"); return std::nullopt; }
    const TensorView& po = st.at("proj_out.weight");
    if (po.dtype != Dtype::bf16 || !shape_eq(po, {k_dit_latent_in, a.dim})) {
      probe_disclaim("proj_out shape/dtype mismatch");
      return std::nullopt;
    }

    // Count transformer_blocks.N.attn.norm_q.weight keys with purely-digit middle segment.
    int layers = 0;
    constexpr std::string_view suffix = "attn.norm_q.weight";
    // Layout contract: "transformer_blocks." [digits] "." suffix -- the segment between index 19
    // and the separator dot before the suffix must be purely decimal (guards against dotted
    // sub-paths leaking in through names()).
    for (const std::string& n : st.names()) {
      if (n.rfind("transformer_blocks.", 0) != 0) continue;
      const std::size_t body = n.size() - suffix.size() - 1;  // exclude separator dot
      if (body <= 19) continue;                               // need >=1 digit char
      if (n[body] != '.') continue;
      if (n.compare(body + 1, suffix.size(), suffix) != 0) continue;
      bool digits_only = true;
      for (std::size_t i = 19; i < body; ++i)
        if (n[i] < '0' || n[i] > '9') digits_only = false;
      if (digits_only) ++layers;
    }
    if (layers <= 0) { probe_disclaim("no digit-indexed transformer_blocks.N.attn.norm_q keys"); return std::nullopt; }
    a.layers = layers;

    // Block-0 fused gate_up fixes ffn = rows/2; cols must equal dim.
    const std::string gu_key = block_prefix(0) + "img_mlp.gate_up.weight";
    if (!st.has(gu_key)) { probe_disclaim("no block-0 img_mlp.gate_up.weight"); return std::nullopt; }
    const TensorView& gu = st.at(gu_key);
    if (gu.dtype != Dtype::i8 || gu.shape.size() != 2 || gu.shape[0] % 2 != 0 || gu.shape[1] != a.dim) {
      probe_disclaim("gate_up dtype/rank/rows-parity/cols mismatch");
      return std::nullopt;
    }
    a.ffn = int(gu.shape[0] / 2);

    // ctx / timestep dims from the root trio + embedder pair.
    if (!st.has("txt_in.text_norm.weight")) { probe_disclaim("no txt_in.text_norm.weight"); return std::nullopt; }
    const TensorView& tn = st.at("txt_in.text_norm.weight");
    if (tn.dtype != Dtype::bf16 || tn.shape.size() != 1) { probe_disclaim("text_norm rank/dtype"); return std::nullopt; }
    a.ctx_dim = int(tn.shape[0]);
    const std::string te1_key = "time_text_embed.timestep_embedder.linear_1.weight";
    if (!st.has(te1_key)) { probe_disclaim("no timestep_embedder.linear_1.weight"); return std::nullopt; }
    const TensorView& te1 = st.at(te1_key);
    if (te1.dtype != Dtype::bf16 || te1.shape.size() != 2 || te1.shape[0] != a.dim) {
      probe_disclaim("timestep embedder shape/dtype");
      return std::nullopt;
    }
    a.timestep_dim = int(te1.shape[1]);

    // The load face only accepts int8 convrot gs256 checkpoints -- enforce it here on the anchor
    // trunks (to_q and down span both attn and mlp families of trunks). Any contract violation
    // (BF16-only QwenImage builds, wrong group size, missing bundle) disclaims the checkpoint.
    try {
      verify_convrot_256(st, block_prefix(0) + "attn.to_q", a.dim);
      verify_convrot_256(st, block_prefix(0) + "img_mlp.out", a.ffn);
    } catch (const std::exception& e) {
      probe_disclaim(e.what());
      return std::nullopt;
    }
    const TensorView& qs = st.at(block_prefix(0) + "attn.to_q.weight_scale");
    if (qs.dtype != Dtype::f32 || !shape_eq(qs, {a.dim, 1})) {
      probe_disclaim("to_q weight_scale dtype/shape");
      return std::nullopt;
    }

    if (!a.valid()) { probe_disclaim("arch failed valid()"); return std::nullopt; }
    if (probe_trace_on())
      std::fprintf(stderr, "[probe_arch accept] dim=%d layers=%d ffn=%d latent=%d ctx=%d ts=%d mod=%d\n", a.dim,
                   a.layers, a.ffn, a.latent_in, a.ctx_dim, a.timestep_dim, a.modulation_rows);
    return a;
  } catch (const std::exception& e) {
    probe_disclaim(e.what());
    return std::nullopt;
  }
}

DitWeights::~DitWeights() { release(); }

void DitWeights::inventory(std::shared_ptr<const Safetensors> st_owner, const QiDitArch& arch) {
  if (!st_owner) throw std::runtime_error("qwenimage::DitWeights::inventory: null safetensors owner");
  if (!arch.valid()) throw std::runtime_error("qwenimage::DitWeights::inventory: invalid architecture");
  release();
  st_ = std::move(st_owner);
  arch_ = arch;
  path_ = st_->path().string();

  const std::vector<Expected> expected = build_expected(arch);
  std::vector<std::string> missing;
  std::vector<std::string> bad;
  std::size_t verified = 0;
  for (const Expected& e : expected) {
    pieces_.push_back(Piece{e.key, 0, nullptr});
    if (!st_->has(e.key)) {
      missing.push_back(e.key);
      continue;
    }
    const TensorView& v = st_->at(e.key);
    if (v.dtype != e.dtype) {
      bad.push_back(e.key + ": dtype " + dtype_name(v.dtype) + " != " + dtype_name(e.dtype));
      continue;
    }
    if (!e.shape.empty() && !shape_eq(v, e.shape)) {
      bad.push_back(e.key + ": shape mismatch got " + format_shape(v.shape) + ", want " + format_shape(e.shape));
      continue;
    }
    if (e.dtype == Dtype::u8) {
      // comfy_quant payload contract (rank/size enforced inside read_int8_convrot_groupsize).
      if (v.shape.size() != 1 || v.bytes == 0 || v.bytes > 4096) {
        bad.push_back(e.key + ": comfy_quant must be 1D U8 with 1..4096 bytes");
        continue;
      }
    }
    ++verified;
  }
  // Quantized-trunk contract closure: every stem's bundle passes verify_convrot_256 (JSON parse,
  // int8_tensorwise format, convrot=true, groupsize power-of-four dividing cols). This is the same
  // decision set h3 applies in check_linear. Collected per-stem so one diagnostic lists all failures.
  std::vector<std::string> contract_fail;
  for (int i = 0; i < arch.layers; ++i) {
    for (const QuantSpec& qs : block_quant_specs(i, arch)) {
      try {
        verify_convrot_256(*st_, qs.stem, int(qs.cols));
      } catch (const std::exception& err) {
        contract_fail.push_back(err.what());
      }
    }
  }

  // Reverse coverage: strict load_state_dict(strict=True) semantics.
  std::unordered_map<std::string, std::size_t> index;
  for (std::size_t i = 0; i < pieces_.size(); ++i) index[pieces_[i].key] = i;
  std::vector<std::string> unexpected;
  for (const std::string& n : st_->names()) {
    if (index.find(n) == index.end()) unexpected.push_back(n);
  }

  if (!missing.empty() || !bad.empty() || !unexpected.empty() || !contract_fail.empty()) {
    std::ostringstream os;
    os << "qwenimage inventory failed for " << path_ << ":";
    for (const std::string& m : missing) os << "\n  missing: " << m;
    for (const std::string& b : bad) os << "\n  bad: " << b;
    for (const std::string& u : unexpected) os << "\n  unexpected: " << u;
    for (const std::string& c : contract_fail) os << "\n  contract: " << c;
    throw std::runtime_error(os.str());
  }

  // Byte accounting per piece (device fill sizes). Roots first (k_root_keys order), then blocks.
  root_base_ = 0;
  const std::int64_t d_i = arch_.dim, lc_i = arch_.latent_in, cx_i = arch_.ctx_dim,
                     ts_i = arch_.timestep_dim;
  const struct {
    std::int64_t rows, cols;
  } root_dims[] = {{d_i, lc_i}, {arch_.modulation_rows, d_i}, {d_i, d_i}, {lc_i, d_i}, {d_i, ts_i}, {d_i, d_i},
                   {cx_i, cx_i}, {cx_i, cx_i}, {1, cx_i}};
  for (std::size_t i = 0; i < k_root_keys.size(); ++i)
    pieces_[i].bytes = static_cast<std::size_t>(root_dims[i].rows) * static_cast<std::size_t>(root_dims[i].cols) *
                       sizeof(__nv_bfloat16);
  std::size_t off = k_root_keys.size();
  for (int i = 0; i < arch.layers; ++i) {
    const std::string p = block_prefix(i);
    pieces_[off++].bytes = static_cast<std::size_t>(k_dit_head_dim) * sizeof(__nv_bfloat16);   // norm_q
    pieces_[off++].bytes = static_cast<std::size_t>(k_dit_head_dim) * sizeof(__nv_bfloat16);   // norm_k
    for (const QuantSpec& qs : block_quant_specs(i, arch)) {
      pieces_[off++].bytes = static_cast<std::size_t>(qs.rows) * static_cast<std::size_t>(qs.cols);  // i8 codes
      pieces_[off++].bytes = static_cast<std::size_t>(qs.rows) * sizeof(float);                       // scales
      pieces_[off++].bytes = st_->at(qs.stem + ".comfy_quant").bytes;                                 // payload echo
      pieces_[off - 1].upload = false;
    }
  }
  block_offsets_.clear();
  block_piece_count_ = 2 + static_cast<std::size_t>(block_stems(0).size()) * k_triple_aux;
  for (int i = 0; i < arch.layers; ++i) block_offsets_.push_back(k_root_keys.size() + std::size_t(i) * block_piece_count_);
  verified_keys_ = expected.size();
}

void DitWeights::release() noexcept {
  for (Piece& p : pieces_) {
    if (p.dev) {
      (void)cudaFree(p.dev);
      p.dev = nullptr;
    }
  }
  placed_ = false;
  loaded_bytes_ = 0;
}

void DitWeights::place(cudaStream_t stream) {
  if (!st_ || pieces_.empty()) throw std::runtime_error("qwenimage::DitWeights::place: run inventory first");
  release();
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  gpu::DeviceGuard dg(device);
  for (Piece& p : pieces_) {
    if (p.bytes == 0 || !p.upload) continue;
    CUDA_CHECK(cudaMalloc(&p.dev, p.bytes));
    const ByteSource src = st_->slice(st_->at(p.key));
    if (src.bytes != p.bytes)
      throw std::runtime_error(std::format("qwenimage place: byte mismatch on {}: slice {} vs piece {}", p.key,
                                           src.bytes, p.bytes));
    CUDA_CHECK(cudaMemcpyAsync(p.dev, src.ptr(), src.bytes, cudaMemcpyHostToDevice, stream));
    loaded_bytes_ += p.bytes;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Root views (fixed order).
  auto root_view = [&](std::size_t i) { return static_cast<const __nv_bfloat16*>(pieces_[root_base_ + i].dev); };
  root_.img_in = root_view(0);
  root_.modulation = root_view(1);
  root_.norm_out_linear = root_view(2);
  root_.proj_out = root_view(3);
  root_.timestep_embedder_l1 = root_view(4);
  root_.timestep_embedder_l2 = root_view(5);
  root_.txt_in_layer = root_view(6);
  root_.txt_out_layer = root_view(7);
  root_.txt_norm = root_view(8);
  placed_ = true;
}

BlockWeights DitWeights::block(int idx) const {
  if (idx < 0 || idx >= int(block_offsets_.size())) throw std::out_of_range("qwenimage::DitWeights::block: idx");
  if (!placed_) throw std::runtime_error("qwenimage::DitWeights::block: place() has not run");
  // Triple bundle order per trunk: codes / weight_scale / comfy_quant echo. rows/cols are stated by
  // the mount decision: gate_up whole-slot [2*ffn, dim] -- the split-order hypothesis (O-3) belongs
  // to the numeric ticket and this face deliberately never splits.
  auto trunk_at = [&](std::size_t off, int rows, int cols) {
    return QuantTrunk{static_cast<const std::int8_t*>(pieces_[off].dev),
                      static_cast<const float*>(pieces_[off + 1].dev), rows, cols};
  };
  const std::size_t base = block_offsets_[static_cast<std::size_t>(idx)];
  const int d = arch_.dim;
  BlockWeights out{};
  out.norm_q = static_cast<const __nv_bfloat16*>(pieces_[base].dev);
  out.norm_k = static_cast<const __nv_bfloat16*>(pieces_[base + 1].dev);
  std::size_t off = base + 2;
  out.q = trunk_at(off, d, d);
  off += k_triple_aux;
  out.k = trunk_at(off, d, d);
  off += k_triple_aux;
  out.v = trunk_at(off, d, d);
  off += k_triple_aux;
  out.o = trunk_at(off, d, d);
  off += k_triple_aux;
  out.gate_up = trunk_at(off, 2 * arch_.ffn, d);
  off += k_triple_aux;
  out.down = trunk_at(off, d, arch_.ffn);
  return out;
}

}  // namespace tela::models::qwenimage
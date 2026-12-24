#include "models/moss/dit_weights.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <format>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace tela::models::moss {
namespace {


// Minimal numeric-field extractor for transformer/config.json ("key": number). Sufficient
// because the released file is machine-generated flat JSON; anything fancier is out of scope.
double json_number(const std::string& body, const char* key, bool* found) {
  *found = false;
  const std::string pat = std::string("\"") + key + "\"";
  const auto p = body.find(pat);
  if (p == std::string::npos) return 0.0;
  auto c = body.find(':', p + pat.size());
  if (c == std::string::npos) return 0.0;
  ++c;
  while (c < body.size() && (body[c] == ' ' || body[c] == '\t')) ++c;
  char* end = nullptr;
  const double v = std::strtod(body.c_str() + c, &end);
  if (end == body.c_str() + c) return 0.0;
  *found = true;
  return v;
}

struct Shape {
  std::int64_t d[2] = {0, 0};
  int rank = 0;
};

bool shape_ok(const TensorView& v, std::span<const std::int64_t> want) {
  if (v.shape.size() != want.size()) return false;
  std::size_t i = 0;
  for (std::int64_t w : want) {
    if (i >= v.shape.size()) return false;
    if (v.shape[i] != w) return false;
    ++i;
  }
  return true;
}

}  // namespace

std::optional<MossArch> probe_arch(const Safetensors& st) {
  MossArch arch;
  // Anchor shapes (:189-209 constructor linear layer declarations).
  if (st.has("video_embedder.weight")) {
    const TensorView& v = st.at("video_embedder.weight");
    if (v.shape.size() != 2) return std::nullopt;
    arch.dim = int(v.shape[0]);
    arch.latent_channels = int(v.shape[1]);
  } else if (st.has("layers.0.norm1.weight")) {
    // Fall back: dim from a block norm row.
    arch.dim = int(st.at("layers.0.norm1.weight").shape.at(0));
  } else {
    return std::nullopt;
  }
  if (st.has("text_embedder.proj.weight")) {
    const TensorView& v = st.at("text_embedder.proj.weight");
    if (v.shape.size() != 2) return std::nullopt;
    arch.text_dim = int(v.shape[1]);
    if (int(v.shape[0]) != arch.dim) return std::nullopt;
  }
  if (st.has("time_embedding.0.weight")) {
    const TensorView& v = st.at("time_embedding.0.weight");
    if (v.shape.size() != 2) return std::nullopt;
    arch.freq_dim = int(v.shape[1]);
  }
  if (st.has("layers.0.proj.ffn_up_gate.weight")) {
    const TensorView& v = st.at("layers.0.proj.ffn_up_gate.weight");
    if (v.shape.size() != 2 || v.shape[0] % 2 != 0) return std::nullopt;
    arch.ffn_dim = int(v.shape[0] / 2);
  }
  // Count layers.N.norm1.weight keys exactly.
  int layers = 0;
  for (const std::string& n : st.names()) {
    constexpr std::string_view suffix = ".norm1.weight";
    if (n.rfind("layers.", 0) == 0 && n.size() > suffix.size() &&
        n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
      // Ensure the middle is purely digits (no nested dotted members).
      // Middle segment lives strictly inside [7, n.size()-suffix.size()); suffix itself
      // carries non-digit characters that must not poison the scan.
      bool digits_only = true;
      const std::size_t mid_end = n.size() - suffix.size();
      for (std::size_t i = 7; i < mid_end; ++i)
        if (n[i] < '0' || n[i] > '9') digits_only = false;
      if (digits_only) ++layers;
    }
  }
  if (layers <= 0) return std::nullopt;
  arch.layers = layers;

  // heads / rope_base are not derivable from shapes alone; read transformer/config.json when
  // present and cross-check declared dims against the tensor shapes (fail-fast contract).
  const std::filesystem::path cfg_path = st.path().parent_path() / "config.json";
  std::ifstream f(cfg_path);
  if (f.good()) {
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string body = ss.str();
    bool found = false;
    const double heads = json_number(body, "num_heads", &found);
    if (found && heads > 0) arch.heads = int(heads);
    const double base = json_number(body, "rope_base", &found);
    if (found && base > 0) arch.rope_base = base;
    struct Xcheck {
      const char* key;
      int* value;
    };
    const Xcheck checks[] = {{"dim", &arch.dim},          {"ffn_dim", &arch.ffn_dim},
                             {"num_layers", &arch.layers}, {"text_dim", &arch.text_dim},
                             {"freq_dim", &arch.freq_dim}, {"latent_channels", &arch.latent_channels}};
    for (const Xcheck& xc : checks) {
      const double v = json_number(body, xc.key, &found);
      if (found && int(v) != *xc.value) return std::nullopt;  // config vs tensors disagreement
    }
  }
  arch.head_dim = arch.dim / std::max(1, arch.heads);
  if (!arch.valid()) return std::nullopt;
  return arch;
}

DitWeights::~DitWeights() { release(); }

tela::PinnedUploader& DitWeights::ensure_uploader() {
  if (!uploader_) uploader_ = std::make_unique<tela::PinnedUploader>("moss_dit_stream");
  return *uploader_;
}

void DitWeights::release() noexcept {
  uploader_.reset();
  {
    auto free_units = [](std::vector<std::vector<Piece>>& units) {
      for (auto& unit : units)
        for (Piece& p : unit)
          if (p.dev) {
            (void)cudaFree(p.dev);
            p.dev = nullptr;
          }
    };
    free_units(block_pieces_);
    free_units(textblock_pieces_);
  }
  resident_arena_.release();
  resident_ = ResidentW{};
  block_ = BlockW{};
  text_block_ = TextBlockW{};
  block_pieces_.clear();
  textblock_pieces_.clear();
  keys_.clear();
  st_.reset();
}

// ---- Expected key universe --------------------------------------------------------------
// The released checkpoint holds exactly 463 keys for the default arch: 42 blocks x 10 + 43
// non-layer keys. build_expected enumerates them in canonical order from the arch; strict
// coverage compares set equality both ways so load_state_dict(strict=True) semantics (:217)
// hold without carrying the torch loader around.

namespace {

struct Expected {
  std::string key;
  std::vector<std::int64_t> shape;  // empty => rank-only check (rope.bands)
};

std::vector<Expected> build_expected(const MossArch& a) {
  std::vector<Expected> out;
  const auto add = [&out](std::string k, std::vector<std::int64_t> s) {
    out.push_back(Expected{std::move(k), std::move(s)});
  };
  const int d = a.dim, f = a.ffn_dim, hd = a.head_dim, td = a.text_dim, fd = a.freq_dim, lc = a.latent_channels;
  add("video_embedder.weight", {d, lc});
  add("video_embedder.bias", {d});
  add("text_embedder.proj.weight", {d, td});
  add("text_embedder.proj.bias", {d});
  for (int b = 0; b < a.text_blocks; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    add(p + "norm1.weight", {d});
    add(p + "norm2.weight", {d});
    add(p + "q_norm.weight", {hd});
    add(p + "k_norm.weight", {hd});
    add(p + "qkv.weight", {3 * d, d});
    add(p + "qkv.bias", {3 * d});
    add(p + "proj.weight", {d, d});
    add(p + "proj.bias", {d});
    add(p + "ffn_gate.weight", {f, d});
    add(p + "ffn_gate.bias", {f});
    add(p + "ffn_up.weight", {f, d});
    add(p + "ffn_up.bias", {f});
    add(p + "ffn_down.weight", {d, f});
    add(p + "ffn_down.bias", {d});
  }
  add("time_embedding.0.weight", {d, fd});
  add("time_embedding.0.bias", {d});
  add("time_embedding.2.weight", {d, d});
  add("time_embedding.2.bias", {d});
  add("shared_block_modulation.weight", {6 * d, d});
  add("shared_block_modulation.bias", {6 * d});
  for (int i = 0; i < a.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    add(p + "norm1.weight", {d});
    add(p + "norm2.weight", {d});
    add(p + "q_norm.weight", {hd});
    add(p + "k_norm.weight", {hd});
    add(p + "proj.q.weight", {d, d});
    add(p + "proj.k.weight", {d, d});
    add(p + "proj.v.weight", {d, d});
    add(p + "proj.o.weight", {d, d});
    add(p + "proj.ffn_up_gate.weight", {2 * f, d});
    add(p + "proj.ffn_down.weight", {d, f});
  }
  add("final_norm_video.weight", {d});
  add("final_linear_video.weight", {lc, d});
  add("video_head_modulation.weight", {2 * d, d});
  add("video_head_modulation.bias", {2 * d});
  // rope.bands is a derived constant kept only for checkpoint compatibility (:169-172): its
  // values are recomputed host-side; we require presence and rank but deliberately never read
  // the stored frequencies (probes cross-check them instead).
  add("rope.bands", {});  // empty shape spec => rank-only check (num_bands entries, F32)
  return out;
}

}  // namespace

void DitWeights::inventory(std::shared_ptr<const Safetensors> st_owner, const MossArch& arch) {
  TELA_CHECK(st_owner, "moss::DitWeights::inventory: null safetensors owner");
  if (!arch.valid()) throw std::runtime_error("moss::DitWeights::inventory: invalid architecture");
  release();
  st_ = st_owner;
  arch_ = arch;

  const std::vector<Expected> expected = build_expected(arch);
  std::vector<std::string> missing;
  std::vector<std::string> bad;
  for (const Expected& e : expected) {
    keys_.push_back(e.key);
    if (!st_->has(e.key)) {
      missing.push_back(e.key);
      continue;
    }
    const TensorView& v = st_->at(e.key);
    if (e.key == "rope.bands") {
      if (v.dtype != Dtype::f32 || v.shape.size() != 1 || v.shape[0] != arch.num_bands())
        bad.push_back(e.key + ": rope.bands must be F32[" + std::to_string(arch.num_bands()) + "]");
      continue;
    }
    if (v.dtype != Dtype::bf16)
      bad.push_back(e.key + ": dtype " + std::string(dtype_name(v.dtype)) + " != BF16");
    else if (e.shape.size() > 0 && !shape_ok(v, e.shape))
      bad.push_back(e.key + ": shape mismatch got " + format_shape(v.shape));
  }
  // Reverse coverage: no tensor left behind (strict=True contract).
  std::vector<bool> seen(keys_.size(), false);
  std::unordered_map<std::string, std::size_t> index;
  for (std::size_t i = 0; i < keys_.size(); ++i) index[keys_[i]] = i;
  std::vector<std::string> unexpected;
  for (const std::string& n : st_->names()) {
    auto it = index.find(n);
    if (it == index.end()) unexpected.push_back(n);
    else seen[it->second] = true;
  }
  if (!missing.empty() || !bad.empty() || !unexpected.empty()) {
    std::ostringstream os;
    os << "moss inventory failed for " << st_->path().string() << ":";
    for (const std::string& m : missing) os << "\n  missing: " << m;
    for (const std::string& b : bad) os << "\n  bad: " << b;
    for (const std::string& u : unexpected) os << "\n  unexpected: " << u;
    throw std::runtime_error(os.str());
  }

  // Build streaming piece layouts for main blocks and text blocks. Every unit gets its own
  // piece vector; device allocations are created per-piece in place_resident().
  block_pieces_.clear();
  textblock_pieces_.clear();
  const std::size_t d = std::size_t(arch.dim), f = std::size_t(arch.ffn_dim), hd = std::size_t(arch.head_dim);
  const std::size_t dd = d * d;
  auto layout = [](const std::vector<std::pair<std::string, std::size_t>>& spec) {
    std::vector<Piece> pieces;
    pieces.reserve(spec.size());
    for (const auto& [key, elems] : spec) pieces.push_back(Piece{key, elems, nullptr});
    return pieces;
  };
  for (int i = 0; i < arch.layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    block_pieces_.push_back(layout({{p + "norm1.weight", d},
                                    {p + "norm2.weight", d},
                                    {p + "q_norm.weight", hd},
                                    {p + "k_norm.weight", hd},
                                    {p + "proj.q.weight", dd},
                                    {p + "proj.k.weight", dd},
                                    {p + "proj.v.weight", dd},
                                    {p + "proj.o.weight", dd},
                                    {p + "proj.ffn_up_gate.weight", 2 * f * d},
                                    {p + "proj.ffn_down.weight", d * f}}));
  }
  for (int b = 0; b < arch.text_blocks; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    textblock_pieces_.push_back(layout({{p + "norm1.weight", d},
                                        {p + "norm2.weight", d},
                                        {p + "q_norm.weight", hd},
                                        {p + "k_norm.weight", hd},
                                        {p + "qkv.weight", 3 * dd},
                                        {p + "qkv.bias", 3 * d},
                                        {p + "proj.weight", dd},
                                        {p + "proj.bias", d},
                                        {p + "ffn_gate.weight", f * d},
                                        {p + "ffn_gate.bias", f},
                                        {p + "ffn_up.weight", f * d},
                                        {p + "ffn_up.bias", f},
                                        {p + "ffn_down.weight", d * f},
                                        {p + "ffn_down.bias", d}}));
  }
  n_blocks_ = arch.layers;
  n_text_blocks_ = arch.text_blocks;
}

void DitWeights::place_resident(int device, cudaStream_t stream) {
  TELA_CHECK(st_ && stream, "moss::DitWeights::place_resident: invalid state");
  gpu::DeviceGuard dg(device);
  const int d = arch_.dim;
  struct Spec {
    std::string key;
    std::size_t elems;
    const __nv_bfloat16** dst;
  };
  const Spec specs[] = {
      {"video_embedder.weight", std::size_t(d) * arch_.latent_channels, &resident_.video_emb_w},
      {"video_embedder.bias", static_cast<std::size_t>(d), &resident_.video_emb_b},
      {"text_embedder.proj.weight", std::size_t(d) * arch_.text_dim, &resident_.text_proj_w},
      {"text_embedder.proj.bias", static_cast<std::size_t>(d), &resident_.text_proj_b},
      {"time_embedding.0.weight", std::size_t(d) * arch_.freq_dim, &resident_.time_in_w},
      {"time_embedding.0.bias", static_cast<std::size_t>(d), &resident_.time_in_b},
      {"time_embedding.2.weight", std::size_t(d) * d, &resident_.time_out_w},
      {"time_embedding.2.bias", static_cast<std::size_t>(d), &resident_.time_out_b},
      {"shared_block_modulation.weight", static_cast<std::size_t>(6) * d * d, &resident_.mod_w},
      {"shared_block_modulation.bias", static_cast<std::size_t>(6) * d, &resident_.mod_b},
      {"video_head_modulation.weight", static_cast<std::size_t>(2) * d * d, &resident_.head_w},
      {"video_head_modulation.bias", static_cast<std::size_t>(2) * d, &resident_.head_b},
      {"final_norm_video.weight", static_cast<std::size_t>(d), &resident_.final_norm_w},
      {"final_linear_video.weight", std::size_t(arch_.latent_channels) * d, &resident_.final_lin_w},
  };
  constexpr std::size_t k_n_specs = sizeof(specs) / sizeof(specs[0]);
  constexpr std::size_t k_align = 256;
  std::size_t cur = 0;
  std::vector<std::size_t> offsets(k_n_specs);
  auto advance = [&cur](std::size_t bytes) noexcept {
    cur = (cur + k_align - 1) & ~(k_align - 1);
    const std::size_t off = cur;
    cur += bytes;
    return off;
  };
  for (std::size_t i = 0; i < k_n_specs; ++i)
    offsets[i] = advance(specs[i].elems * sizeof(__nv_bfloat16));
  const std::size_t total = cur;
  resident_arena_.resize(total);
  TELA_CHECK(resident_arena_.capacity() >= total, "moss place_resident: arena resize failed");
  // Dedicated per-piece device allocations for every streamed tensor. One allocation per
  // piece (base-offset copies) sidesteps the driver-side rejection of interior-offset H2D
  // copies observed on this stack during S1 bring-up; VRAM footprint is unchanged.
  auto alloc_pieces = [](std::vector<std::vector<Piece>>& units) {
    for (auto& unit : units)
      for (Piece& p : unit) CUDA_CHECK(cudaMalloc(&p.dev, p.elems * sizeof(__nv_bfloat16)));
  };
  alloc_pieces(block_pieces_);
  alloc_pieces(textblock_pieces_);
  std::vector<DevCopy> copies;
  copies.reserve(k_n_specs);
  for (std::size_t i = 0; i < k_n_specs; ++i) {
    const TensorView& v = st_->at(specs[i].key);
    copies.push_back({resident_arena_.at(offsets[i]), st_->slice(v)});
    *specs[i].dst = reinterpret_cast<const __nv_bfloat16*>(resident_arena_.at(offsets[i]));
  }
  ensure_uploader().upload_batch(copies, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void DitWeights::stream_block(int idx, cudaStream_t stream) {
  TELA_CHECK(st_ && !block_pieces_.empty() && idx >= 0 && idx < n_blocks_, "moss stream_block: invalid state");
  const std::vector<Piece>& ps = block_pieces_[static_cast<std::size_t>(idx)];
  std::vector<DevCopy> copies;
  copies.reserve(ps.size());
  for (const Piece& p : ps) {
    const TensorView& v = st_->at(p.key);
    copies.push_back({p.dev, st_->slice(v)});
  }
  ensure_uploader().upload_batch(copies, stream);
  BlockW bw{};
  auto view = [&](std::size_t piece_idx) noexcept {
    return static_cast<const __nv_bfloat16*>(ps[piece_idx].dev);
  };
  bw.norm1 = view(0);
  bw.norm2 = view(1);
  bw.q_norm = view(2);
  bw.k_norm = view(3);
  bw.proj_q = view(4);
  bw.proj_k = view(5);
  bw.proj_v = view(6);
  bw.proj_o = view(7);
  bw.ffn_up_gate = view(8);
  bw.ffn_down = view(9);
  block_ = bw;
}

void DitWeights::stream_text_block(int idx, cudaStream_t stream) {
  TELA_CHECK(st_ && !textblock_pieces_.empty() && idx >= 0 && idx < n_text_blocks_,
             "moss stream_text_block: invalid state");
  const std::vector<Piece>& ps = textblock_pieces_[static_cast<std::size_t>(idx)];
  std::vector<DevCopy> copies;
  copies.reserve(ps.size());
  for (const Piece& p : ps) {
    const TensorView& v = st_->at(p.key);
    copies.push_back({p.dev, st_->slice(v)});
  }
  ensure_uploader().upload_batch(copies, stream);
  TextBlockW tw{};
  auto view = [&](std::size_t piece_idx) noexcept {
    return static_cast<const __nv_bfloat16*>(ps[piece_idx].dev);
  };
  tw.norm1 = view(0);
  tw.norm2 = view(1);
  tw.q_norm = view(2);
  tw.k_norm = view(3);
  tw.qkv_w = view(4);
  tw.qkv_b = view(5);
  tw.proj_w = view(6);
  tw.proj_b = view(7);
  tw.ffn_gate_w = view(8);
  tw.ffn_gate_b = view(9);
  tw.ffn_up_w = view(10);
  tw.ffn_up_b = view(11);
  tw.ffn_down_w = view(12);
  tw.ffn_down_b = view(13);
  text_block_ = tw;
}

}
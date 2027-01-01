#include "models/common/checkpoint.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::checkpoint {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_trellis_suffix = ".trellis";

constexpr std::array<std::string_view, 3> k_out_hidden_kv_keys = {
    "clip.vision.projection_dim",
    "clip.vision.out_hidden_size",
    "clip.projector.embedding_length",
};

constexpr std::array<std::string_view, 10> k_projector_2d_names = {
    "mm.2.weight",
    "mm.proj_out.weight",
    "model.visual.merger.linear_fc2.weight",
    "visual.merger.linear_fc2.weight",
    "model.vision_projection.weight",
    "vision_projection.weight",
    "vision_language_adapter.w_out.weight",
    "vision_language_projection.2.weight",
    "aligner.fc2.weight",
    "mm.model.mlp.2.weight",
};

constexpr std::array<std::string_view, 3> k_projector_1d_names = {
    "mm.2.bias",
    "model.visual.merger.linear_fc2.bias",
    "visual.merger.linear_fc2.bias",
};

constexpr std::array<std::string_view, 11> k_vision_tensor_prefixes = {
    "v.",
    "mm.",
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
    "vision_encoder.",
    "vision_language_adapter.",
    "vision_language_projection.",
    "model.vision_projection",
    "aligner.",
};

int mmproj_quant_rank(std::string_view lower_filename) noexcept {
  if (lower_filename.find("bf16") != std::string_view::npos) return 0;
  if (lower_filename.find("f16") != std::string_view::npos) return 1;
  if (lower_filename.find("q8_0") != std::string_view::npos) return 2;
  if (lower_filename.find("f32") != std::string_view::npos) return 3;
  return 4;
}

bool is_gguf_extension(const fs::path& path) {
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(path.extension()));
  return ext == ".gguf";
}

void check_exl3_vec(const TensorView& v, std::int64_t experts, std::int64_t expect_len, std::string_view tag) {
  if (v.dtype != Dtype::f16) {
    throw std::runtime_error("exl3: " + std::string(tag) + " must be F16, got " + dtype_name(v.dtype));
  }
  if (experts < 0) {
    if (v.shape.size() != 1 || v.shape[0] != expect_len) {
      throw std::runtime_error("exl3: " + std::string(tag) + " expected 1D [" + std::to_string(expect_len) +
                               "], got " + format_shape(v.shape));
    }
    const std::size_t expect_bytes = static_cast<std::size_t>(expect_len) * sizeof(std::uint16_t);
    if (v.bytes != expect_bytes) {
      throw std::runtime_error("exl3: " + std::string(tag) + " byte size mismatch");
    }
  } else {
    if (v.shape.size() != 2 || v.shape[0] != experts || v.shape[1] != expect_len) {
      throw std::runtime_error("exl3: " + std::string(tag) + " expected 2D [" + std::to_string(experts) + ", " +
                               std::to_string(expect_len) + "], got " + format_shape(v.shape));
    }
    const std::size_t expect_bytes =
        static_cast<std::size_t>(experts) * static_cast<std::size_t>(expect_len) * sizeof(std::uint16_t);
    if (v.bytes != expect_bytes) {
      throw std::runtime_error("exl3: " + std::string(tag) + " byte size mismatch");
    }
  }
}

fs::path find_dir_gguf(const fs::path& dir) {
  std::error_code ec;
  fs::path found;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code f_ec;
    if (!it->is_regular_file(f_ec) || f_ec) continue;
    const fs::path cand = it->path();
    if (is_gguf_extension(cand)) {
      const std::string lower = parse::ascii_lower(parse::utf8_from_path(cand.filename()));
      if (is_mmproj_gguf(lower)) continue;
      if (!found.empty()) return {};
      found = cand;
    }
  }
  return found;
}

}  // namespace

bool has_gguf_magic(const fs::path& path) noexcept {
  try {
    os::FileReader reader(path);
    if (reader.size_bytes() < 4) return false;
    std::array<std::byte, 4> hdr{};
    if (reader.read_some(hdr) < 4) return false;
    return hdr[0] == std::byte{'G'} && hdr[1] == std::byte{'G'} && hdr[2] == std::byte{'U'} &&
           hdr[3] == std::byte{'F'};
  } catch (...) {
    return false;
  }
}

bool is_mmproj_gguf(std::string_view lower_filename) noexcept {
  return lower_filename.ends_with(".gguf") && lower_filename.find("mmproj") != std::string_view::npos;
}

bool has_vision_markers(const seppia::weights::gguf::File& file) noexcept {
  if (file.kv_bool("clip.has_vision_encoder").value_or(false)) return true;
  if (const auto blocks = file.kv_i64("clip.vision.block_count"); blocks.has_value() && *blocks > 0) {
    return true;
  }
  for (const seppia::weights::gguf::TensorInfo& ti : file.tensors()) {
    for (const std::string_view pfx : k_vision_tensor_prefixes) {
      if (ti.name.starts_with(pfx)) return true;
    }
  }
  return false;
}

int mmproj_out_hidden_size(const seppia::weights::gguf::File& file) noexcept {
  for (const std::string_view key : k_out_hidden_kv_keys) {
    if (const auto v = file.kv_i64(key); v.has_value() && *v > 0 && *v <= std::numeric_limits<int>::max()) {
      return static_cast<int>(*v);
    }
  }
  for (const std::string_view name : k_projector_2d_names) {
    if (const auto* ti = file.find(name);
        ti != nullptr && ti->ne.size() == 2 && ti->ne[1] > 0 && ti->ne[1] <= std::numeric_limits<int>::max()) {
      return static_cast<int>(ti->ne[1]);
    }
  }
  for (const std::string_view name : k_projector_1d_names) {
    if (const auto* ti = file.find(name);
        ti != nullptr && ti->ne.size() == 1 && ti->ne[0] > 0 && ti->ne[0] <= std::numeric_limits<int>::max()) {
      return static_cast<int>(ti->ne[0]);
    }
  }
  return 0;
}

std::optional<fs::path> find_compatible_mmproj(const fs::path& model_path, int expected_out_hidden,
                                               GgufCheckFn require_fn) {
  if (model_path.empty()) return std::nullopt;
  std::error_code ec;
  const fs::path logical_abs = fs::absolute(model_path, ec).lexically_normal();
  if (ec || logical_abs.empty()) return std::nullopt;
  const bool logical_is_dir = fs::is_directory(logical_abs, ec);
  ec.clear();
  const fs::path model_file = logical_is_dir ? fs::path{} : logical_abs;
  fs::path logical_dir = logical_is_dir ? logical_abs : logical_abs.parent_path();
  if (logical_dir.empty()) logical_dir = fs::current_path(ec);

  std::error_code c_ec;
  const fs::path canonical_abs = fs::weakly_canonical(model_path, c_ec);
  fs::path canonical_dir;
  if (!c_ec && !canonical_abs.empty()) {
    std::error_code d_ec;
    const bool canon_is_dir = fs::is_directory(canonical_abs, d_ec);
    canonical_dir = (!d_ec && canon_is_dir) ? canonical_abs : canonical_abs.parent_path();
  }

  auto scan_dir = [&](const fs::path& dir) -> std::optional<fs::path> {
    std::error_code dir_ec;
    if (dir.empty() || !fs::is_directory(dir, dir_ec) || dir_ec) return std::nullopt;
    struct Candidate {
      int rank = 4;
      std::string lower;
      fs::path path;
    };
    std::vector<Candidate> candidates;
    for (fs::directory_iterator it(dir, dir_ec), end; !dir_ec && it != end; it.increment(dir_ec)) {
      std::error_code f_ec;
      if (!it->is_regular_file(f_ec) || f_ec) continue;
      const fs::path cand = it->path();
      if (!model_file.empty()) {
        std::error_code eq_ec;
        if (cand == model_file || (fs::equivalent(cand, model_file, eq_ec) && !eq_ec)) continue;
      }
      const std::string lower = parse::ascii_lower(parse::utf8_from_path(cand.filename()));
      if (!is_mmproj_gguf(lower)) continue;
      candidates.push_back(Candidate{mmproj_quant_rank(lower), lower, cand});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
      if (a.rank != b.rank) return a.rank < b.rank;
      return a.lower < b.lower;
    });
    for (const Candidate& cand : candidates) {
      try {
        const seppia::weights::gguf::File gf(cand.path);
        if (!has_vision_markers(gf)) continue;
        const int out_hidden = mmproj_out_hidden_size(gf);
        if (out_hidden <= 0) continue;
        if (expected_out_hidden > 0 && out_hidden != expected_out_hidden) continue;
        if (require_fn != nullptr && !require_fn(gf)) continue;
        return cand.path;
      } catch (...) {
      }
    }
    return std::nullopt;
  };

  if (auto found = scan_dir(logical_dir)) return found;
  if (!canonical_dir.empty() && canonical_dir != logical_dir) {
    std::error_code eq_ec;
    if (!fs::equivalent(canonical_dir, logical_dir, eq_ec) || eq_ec) {
      return scan_dir(canonical_dir);
    }
  }
  return std::nullopt;
}

int validate_exl3_module(const Safetensors& st, std::string_view stem) {
  const std::string base(stem);
  const TensorView& tr = st.at(base + ".trellis");
  if (tr.dtype != Dtype::i16) {
    throw std::runtime_error("exl3: " + base + ".trellis must be I16, got " + dtype_name(tr.dtype));
  }
  const bool is_moe = (tr.shape.size() == 4);
  if (tr.shape.size() != 3 && !is_moe) {
    throw std::runtime_error("exl3: " + base + ".trellis expected 3D or 4D shape, got " + format_shape(tr.shape));
  }
  const std::int64_t experts = is_moe ? tr.shape[0] : -1;
  if (is_moe && experts <= 0) {
    throw std::runtime_error("exl3: " + base + ".trellis expert count must be positive");
  }
  const std::int64_t kt = tr.shape[is_moe ? 1 : 0];
  const std::int64_t nt = tr.shape[is_moe ? 2 : 1];
  const std::int64_t packed = tr.shape[is_moe ? 3 : 2];
  if (kt <= 0 || nt <= 0 || (kt % 8) != 0 || (nt % 8) != 0) {
    throw std::runtime_error("exl3: " + base + ".trellis tile dims must be positive multiples of 8 (128 elems)");
  }
  if (packed <= 0 || (packed % 16) != 0) {
    throw std::runtime_error("exl3: " + base + ".trellis last dim must be positive multiple of 16");
  }
  const std::int64_t bits64 = packed / 16;
  if (bits64 < 2 || bits64 > 4) {
    throw std::runtime_error("exl3: " + base + ".trellis unsupported bitrate K=" + std::to_string(bits64) +
                             " (expected K in {2, 3, 4})");
  }
  const int bits = static_cast<int>(bits64);
  const std::int64_t cols = kt * 16;
  const std::int64_t rows = nt * 16;
  const std::string suh_name = base + ".suh";
  const std::string svh_name = base + ".svh";
  if (!st.has(suh_name) || !st.has(svh_name)) {
    throw std::runtime_error("exl3: " + base + " missing required .suh/.svh scale vectors");
  }
  check_exl3_vec(st.at(suh_name), experts, cols, suh_name);
  check_exl3_vec(st.at(svh_name), experts, rows, svh_name);
  return bits;
}

Meta probe(const fs::path& path) {
  if (path.empty()) throw std::runtime_error("checkpoint: path is empty");
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {
    if (is_gguf_extension(path) || has_gguf_magic(path)) {
      return GgufMeta{seppia::weights::gguf::File(path)};
    }
  } else if (fs::is_directory(path, ec)) {
    if (!Safetensors::try_resolve_checkpoint_path(path).has_value()) {
      if (const fs::path gguf_path = find_dir_gguf(path); !gguf_path.empty()) {
        return GgufMeta{seppia::weights::gguf::File(gguf_path)};
      }
    }
  }

  Safetensors st(path);
  int min_bpw = 0;
  int max_bpw = 0;
  std::size_t trellis_count = 0;
  for (const std::string& name : st.names()) {
    if (name.size() <= k_trellis_suffix.size() || !name.ends_with(k_trellis_suffix)) continue;
    const std::string_view stem(name.data(), name.size() - k_trellis_suffix.size());
    const int bits = validate_exl3_module(st, stem);
    min_bpw = (trellis_count == 0) ? bits : std::min(min_bpw, bits);
    max_bpw = (trellis_count == 0) ? bits : std::max(max_bpw, bits);
    ++trellis_count;
  }
  if (trellis_count > 0) {
    return Exl3Meta{std::move(st), min_bpw, max_bpw, trellis_count};
  }
  return SafetensorsMeta{std::move(st)};
}

const Safetensors* as_safetensors(const Meta& meta) noexcept {
  if (const auto* s = std::get_if<SafetensorsMeta>(&meta)) return &s->file;
  if (const auto* e = std::get_if<Exl3Meta>(&meta)) return &e->file;
  return nullptr;
}

std::uint64_t total_bytes(const Meta& meta) noexcept {
  if (const auto* s = std::get_if<SafetensorsMeta>(&meta)) return static_cast<std::uint64_t>(s->file.total_bytes());
  if (const auto* e = std::get_if<Exl3Meta>(&meta)) return static_cast<std::uint64_t>(e->file.total_bytes());
  const auto& g = std::get<GgufMeta>(meta);
  return g.file.mapped_file() ? static_cast<std::uint64_t>(g.file.mapped_file()->size()) : 0;
}

}  // namespace tela::checkpoint

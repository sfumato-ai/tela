#include "models/magi2/config.h"

#include "core/json.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "models/common/quant_meta.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_max_config_bytes = std::size_t(32) << 20;

int json_int(const nlohmann::json& obj, const char* key, int fallback) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->is_null()) return fallback;
  if (!it->is_number_integer()) {
    throw std::runtime_error(std::string("magi2 config.json: ") + key + " must be an integer");
  }
  return it->get<int>();
}

std::optional<float> parse_global_gain_metadata(const Safetensors& st) {
  const auto& meta = st.metadata();
  auto it = meta.find("gain");
  if (it == meta.end()) it = meta.find("global_gain");
  if (it == meta.end() || it->second.empty()) return std::nullopt;
  std::size_t pos = 0;
  double val = 0.0;
  try {
    val = std::stod(it->second, &pos);
  } catch (const std::exception&) {
    throw std::runtime_error("magi2: invalid RBA NVFP4 gain metadata '" + it->second + "'");
  }
  while (pos < it->second.size() && (it->second[pos] == ' ' || it->second[pos] == '\t')) ++pos;
  const float fval = static_cast<float>(val);
  if (pos != it->second.size() || !std::isfinite(fval) || fval <= 0.0f || !std::isfinite(1.0f / fval)) {
    throw std::runtime_error("magi2: RBA NVFP4 gain metadata must be finite with finite reciprocal > 0, got '" +
                             it->second + "'");
  }
  return fval;
}

WeightFormat validate_quant_tensor(const Safetensors& st, std::string_view prefix, int expected_rows,
                                   int expected_cols, int expected_heads, int expected_experts_per_head,
                                   int& convrot_gs_out) {
  const std::string base(prefix);
  const std::string weight_key = base + ".weight";
  const std::string trellis_key = base + ".trellis";
  const bool has_cq = quant::has_comfy_quant(st, prefix);
  const int expected_experts = expected_heads * expected_experts_per_head;

  if (st.has(trellis_key)) {
    const TensorView& tr = st.at(trellis_key);
    if (tr.shape.size() != 3 && tr.shape.size() != 4) {
      throw std::runtime_error("magi2: invalid EXL3 trellis rank for " + trellis_key);
    }
    if (!st.has(base + ".suh") || !st.has(base + ".svh")) {
      throw std::runtime_error("magi2: EXL3 tensor missing .suh/.svh for " + base);
    }
    return WeightFormat::exl3;
  }

  if (expected_heads > 0 && !st.has(weight_key) && !st.has(base)) {
    if (probe_partitioned_nvfp4_moe(st, prefix, expected_heads, expected_experts_per_head, expected_rows,
                                    expected_cols)
            .has_value()) {
      return WeightFormat::nvfp4;
    }
  }

  const std::string raw_key = st.has(weight_key) ? weight_key : base;
  if (!st.has(raw_key)) {
    throw std::runtime_error("magi2: missing weight tensor " + weight_key);
  }
  const TensorView& w = st.at(raw_key);

  if (!has_cq) {
    if (w.dtype == Dtype::bf16 || w.dtype == Dtype::f32 || w.dtype == Dtype::f16) {
      return WeightFormat::bf16;
    }
    if (w.dtype == Dtype::f8_e4m3) {
      return WeightFormat::fp8_e4m3;
    }
    throw std::runtime_error("magi2: quantized tensor " + raw_key + " (" + dtype_name(w.dtype) +
                             ") is missing .comfy_quant metadata");
  }

  const auto spec = quant::parse_comfy_quant(st, prefix);
  if (!spec.has_value()) {
    throw std::runtime_error("magi2: missing .comfy_quant spec for " + base);
  }
  if (spec->group_size != 0 && (spec->group_size <= 0 || !is_pow2(static_cast<std::size_t>(spec->group_size)))) {
    throw std::runtime_error("magi2: invalid group_size for " + base);
  }

  const bool is_3d = expected_experts > 0;
  auto expect_dims = [&](const TensorView& v, std::string_view tag, std::int64_t d0, std::int64_t d1) {
    if (is_3d) {
      if (v.shape.size() != 3 || v.shape[0] != expected_experts || v.shape[1] != d0 || v.shape[2] != d1) {
        throw std::runtime_error("magi2: shape mismatch for " + std::string(tag) + ": got " + format_shape(v.shape));
      }
    } else {
      if (v.shape.size() != 2 || v.shape[0] != d0 || v.shape[1] != d1) {
        throw std::runtime_error("magi2: shape mismatch for " + std::string(tag) + ": got " + format_shape(v.shape));
      }
    }
  };

  if (spec->format == "int8_tensorwise" || spec->format == "int8_rowwise") {
    if (w.dtype != Dtype::i8) {
      throw std::runtime_error("magi2: " + raw_key + " expected I8 for " + spec->format + ", got " +
                               dtype_name(w.dtype));
    }
    expect_dims(w, raw_key, expected_rows, expected_cols);
    const int gs = quant::require_convrot_groupsize(st, prefix, expected_cols, spec->format);
    if (gs != 0) {
      if (gs != 256) {
        throw std::runtime_error("magi2: " + base + " requires convrot_groupsize=256, got " + std::to_string(gs));
      }
      convrot_gs_out = gs;
    }
    const std::string scale_key = base + ".weight_scale";
    if (!st.has(scale_key)) {
      throw std::runtime_error("magi2: missing scale tensor " + scale_key);
    }
    const TensorView& sc = st.at(scale_key);
    if (!is_float_dtype(sc.dtype)) {
      throw std::runtime_error("magi2: scale " + scale_key + " must be float dtype, got " + dtype_name(sc.dtype));
    }
    const bool scalar_ok = sc.shape.empty() || (sc.shape.size() == 1 && sc.shape[0] == 1);
    const bool rowwise_ok =
        is_3d ? (sc.shape.size() == 2 && sc.shape[0] == expected_experts && sc.shape[1] == expected_rows)
              : (sc.shape.size() == 1 && sc.shape[0] == expected_rows) ||
                    (sc.shape.size() == 2 && sc.shape[0] == expected_rows && sc.shape[1] == 1);
    if (!scalar_ok && !rowwise_ok) {
      throw std::runtime_error("magi2: scale shape mismatch for " + scale_key + ": got " + format_shape(sc.shape));
    }
    return WeightFormat::int8_convrot;
  }

  if (spec->format == "asym_w4a8_int8" || spec->format == "w3a8_int8") {
    const bool is_w3 = (spec->format == "w3a8_int8");
    const int bits = is_w3 ? 3 : 4;
    const int expected_cb = is_w3 ? 8 : 16;
    const std::string& fmt = spec->format;
    if (w.dtype != Dtype::i8 && w.dtype != Dtype::u8) {
      throw std::runtime_error("magi2: " + raw_key + " expected I8/U8 packed weights for " + fmt);
    }
    if ((expected_cols % 256) != 0) {
      throw std::runtime_error("magi2: " + fmt + " requires cols % 256 == 0 for " + base);
    }
    if (spec->convrot.has_value() && !*spec->convrot) {
      throw std::runtime_error("magi2: asym_w4a8_int8 requires convrot=true for " + base);
    }
    if (spec->convrot_groupsize != 256) {
      throw std::runtime_error("magi2: " + fmt + " requires convrot_groupsize=256 for " + base + ", got " +
                               std::to_string(spec->convrot_groupsize));
    }
    const int gs = (spec->group_size > 0) ? spec->group_size : 16;
    if ((gs % 16) != 0 || (expected_cols % gs) != 0) {
      throw std::runtime_error("magi2: " + fmt + " invalid group_size=" + std::to_string(gs) + " for " + base);
    }
    convrot_gs_out = 256;
    expect_dims(w, raw_key, expected_rows, (static_cast<std::int64_t>(expected_cols) * bits) / 8);

    const std::string srel_key = base + ".weight_s_rel";
    const std::string sch_key = base + ".weight_s_channel";
    const std::string cb_key = base + ".weight_codebook";
    if (!st.has(srel_key) || !st.has(sch_key) || !st.has(cb_key)) {
      throw std::runtime_error("magi2: " + fmt + " missing weight_s_rel/weight_s_channel/weight_codebook for " + base);
    }
    const TensorView& srel = st.at(srel_key);
    if (srel.dtype != Dtype::f8_e4m3) {
      throw std::runtime_error("magi2: " + srel_key + " must be F8_E4M3, got " + dtype_name(srel.dtype));
    }
    expect_dims(srel, srel_key, expected_rows, expected_cols / gs);

    const TensorView& sch = st.at(sch_key);
    if (sch.dtype != Dtype::f32) {
      throw std::runtime_error("magi2: " + sch_key + " must be F32, got " + dtype_name(sch.dtype));
    }
    const bool sch_ok =
        is_3d ? (sch.shape.size() == 2 && sch.shape[0] == expected_experts && sch.shape[1] == expected_rows)
              : (sch.shape.size() == 1 && sch.shape[0] == expected_rows);
    if (!sch_ok) {
      throw std::runtime_error("magi2: " + sch_key + " shape mismatch: got " + format_shape(sch.shape));
    }

    const TensorView& cb = st.at(cb_key);
    if (cb.dtype != Dtype::f32 || cb.shape.size() != 1 || cb.shape[0] != expected_cb) {
      throw std::runtime_error("magi2: " + cb_key + " must be F32 [" + std::to_string(expected_cb) + "]");
    }
    return is_w3 ? WeightFormat::w3a8_int8 : WeightFormat::asym_w4a8_int8;
  }

  if (spec->format == "convrot_w4a4") {
    if (w.dtype != Dtype::i8 && w.dtype != Dtype::u8) {
      throw std::runtime_error("magi2: " + raw_key + " expected I8/U8 packed weights for convrot_w4a4");
    }
    if ((expected_cols % 256) != 0) {
      throw std::runtime_error("magi2: convrot_w4a4 requires cols % 256 == 0 for " + base);
    }
    if (spec->convrot.has_value() && !*spec->convrot) {
      throw std::runtime_error("magi2: convrot_w4a4 requires convrot=true for " + base);
    }
    if (spec->convrot_groupsize != 256) {
      throw std::runtime_error("magi2: convrot_w4a4 requires convrot_groupsize=256 for " + base + ", got " +
                               std::to_string(spec->convrot_groupsize));
    }
    convrot_gs_out = 256;
    expect_dims(w, raw_key, expected_rows, expected_cols / 2);

    const std::string scale_key = base + ".weight_scale";
    if (!st.has(scale_key)) {
      throw std::runtime_error("magi2: convrot_w4a4 missing weight_scale for " + base);
    }
    const TensorView& sc = st.at(scale_key);
    if (!is_float_dtype(sc.dtype)) {
      throw std::runtime_error("magi2: convrot_w4a4 " + scale_key + " must be float dtype, got " +
                               dtype_name(sc.dtype));
    }
    const bool rowwise_ok =
        is_3d ? (sc.shape.size() == 2 && sc.shape[0] == expected_experts && sc.shape[1] == expected_rows)
              : (sc.shape.size() == 1 && sc.shape[0] == expected_rows) ||
                    (sc.shape.size() == 2 && sc.shape[0] == expected_rows && sc.shape[1] == 1);
    if (!rowwise_ok) {
      throw std::runtime_error("magi2: convrot_w4a4 scale shape mismatch for " + scale_key + ": got " +
                               format_shape(sc.shape));
    }
    return WeightFormat::convrot_w4a4;
  }

  if (spec->format == "nvfp4") {
    if (w.dtype != Dtype::u8) {
      throw std::runtime_error("magi2: " + raw_key + " expected U8 packed weights for nvfp4, got " +
                               dtype_name(w.dtype));
    }
    if ((expected_cols % 16) != 0) {
      throw std::runtime_error("magi2: nvfp4 requires cols % 16 == 0 for " + base);
    }
    expect_dims(w, raw_key, expected_rows, expected_cols / 2);
    const std::string sc_key = base + ".weight_scale";
    const std::string sc2_key = base + ".weight_scale_2";
    if (!st.has(sc_key) || !st.has(sc2_key)) {
      throw std::runtime_error("magi2: nvfp4 missing weight_scale/weight_scale_2 for " + base);
    }
    const TensorView& sc = st.at(sc_key);
    if (sc.dtype != Dtype::f8_e4m3 && sc.dtype != Dtype::u8) {
      throw std::runtime_error("magi2: nvfp4 " + sc_key + " must be F8_E4M3 or U8");
    }
    const TensorView& sc2 = st.at(sc2_key);
    if (sc2.dtype != Dtype::f32) {
      throw std::runtime_error("magi2: nvfp4 " + sc2_key + " must be F32");
    }
    return WeightFormat::nvfp4;
  }

  if (spec->format == "float8_e4m3fn" || spec->format == "fp8_e4m3") {
    if (w.dtype != Dtype::f8_e4m3) {
      throw std::runtime_error("magi2: " + raw_key + " expected F8_E4M3, got " + dtype_name(w.dtype));
    }
    expect_dims(w, raw_key, expected_rows, expected_cols);
    return WeightFormat::fp8_e4m3;
  }

  throw std::runtime_error("magi2: unsupported .comfy_quant format '" + spec->format + "' for " + base);
}

}  // namespace

void validate(const Config& cfg) {
  if (cfg.num_layers <= 0 || cfg.num_layers > 256) {
    throw std::runtime_error("magi2: num_layers out of range");
  }
  if (cfg.hidden <= 0 || (cfg.hidden % 256) != 0) {
    throw std::runtime_error("magi2: hidden must be a positive multiple of 256");
  }
  if (cfg.head_dim <= 0 || cfg.q_heads <= 0 || cfg.kv_heads <= 0 || (cfg.q_heads % cfg.kv_heads) != 0) {
    throw std::runtime_error("magi2: invalid attention head configuration");
  }
  if (cfg.rope_dim() <= 0 || (cfg.rope_dim() % 8) != 0 || cfg.rope_bands() <= 0 || cfg.rope_dim() > cfg.head_dim) {
    throw std::runtime_error("magi2: hidden / q_heads must be a positive multiple of 8 and <= head_dim");
  }
  if (cfg.mhc_streams != 4) {
    throw std::runtime_error("magi2: mhc_streams must be 4");
  }
  if (cfg.video_in_channels <= 0 || cfg.audio_in_channels <= 0 || cfg.text_in_channels <= 0) {
    throw std::runtime_error("magi2: adapter channel widths must be positive");
  }
  if (cfg.intermediate_size <= 0) {
    throw std::runtime_error("magi2: intermediate_size must be positive");
  }
  if (cfg.moe_experts > 0) {
    if (cfg.moe_heads <= 0 || cfg.moe_top_k <= 0 || cfg.moe_top_k > cfg.moe_experts ||
        !std::isfinite(cfg.moe_route_scale) || cfg.moe_route_scale <= 0.0f) {
      throw std::runtime_error("magi2: invalid MoE router parameters");
    }
    if (cfg.split_merge_intermediate <= 0 || (cfg.split_merge_intermediate % cfg.moe_heads) != 0) {
      throw std::runtime_error("magi2: split_merge_intermediate must be a positive multiple of moe_heads");
    }
    if (cfg.expert_intermediate <= 0 || cfg.shared_intermediate <= 0 || cfg.modality_intermediate <= 0) {
      throw std::runtime_error("magi2: MoE FFN intermediate sizes must be positive");
    }
  }
}

Config Config::load_json(const fs::path& config_json) {
  const std::string text = os::read_file_bounded(config_json, k_max_config_bytes, "magi2 config.json");
  if (text.empty()) {
    throw std::runtime_error("magi2: empty file: " + parse::utf8_from_path(config_json));
  }
  const nlohmann::json root = parse::json_checked(text);
  if (!root.is_object()) {
    throw std::runtime_error("magi2 config.json: root must be a JSON object");
  }
  const nlohmann::json& arch =
      (root.contains("arch_config") && root["arch_config"].is_object()) ? root["arch_config"] : root;

  Config cfg = Config::magi2_482b();
  cfg.num_layers = json_int(arch, "num_layers", cfg.num_layers);
  cfg.hidden = json_int(arch, "hidden_size", cfg.hidden);
  cfg.head_dim = json_int(arch, "head_dim", cfg.head_dim);
  cfg.q_heads = json_int(arch, "num_heads_q", cfg.q_heads);
  cfg.kv_heads = json_int(arch, "num_heads_kv", cfg.kv_heads);
  cfg.video_in_channels = json_int(arch, "video_in_channels", cfg.video_in_channels);
  cfg.audio_in_channels = json_int(arch, "audio_in_channels", cfg.audio_in_channels);
  cfg.text_in_channels = json_int(arch, "text_in_channels", cfg.text_in_channels);
  cfg.intermediate_size = json_int(arch, "intermediate_size", cfg.intermediate_size);
  if (const auto it = arch.find("use_multimodal_rope"); it != arch.end() && !it->is_null()) {
    if (!it->is_boolean()) throw std::runtime_error("magi2 config.json: use_multimodal_rope must be boolean");
    cfg.use_multimodal_rope = it->get<bool>();
  }
  if (const auto it = arch.find("mm_layers"); it != arch.end() && !it->is_null()) {
    if (!it->is_array() || it->size() > cfg.mm_layers.size()) {
      throw std::runtime_error("magi2 config.json: mm_layers must be an array of <= 4 integers");
    }
    cfg.mm_layer_count = static_cast<int>(it->size());
    for (std::size_t i = 0; i < it->size(); ++i) {
      if (!(*it)[i].is_number_integer()) throw std::runtime_error("magi2 config.json: mm_layers entries must be int");
      cfg.mm_layers[i] = (*it)[i].get<int>();
    }
  }
  if (const auto it = arch.find("mhc_config"); it != arch.end() && it->is_object()) {
    cfg.mhc_streams = json_int(*it, "num_stream", cfg.mhc_streams);
  }
  if (const auto it = arch.find("moe_config"); it != arch.end() && it->is_object()) {
    const nlohmann::json& moe = *it;
    cfg.moe_experts = json_int(moe, "num_experts", cfg.moe_experts);
    cfg.moe_top_k = json_int(moe, "top_k", cfg.moe_top_k);
    if (const auto rs = moe.find("route_scale"); rs != moe.end() && !rs->is_null()) {
      if (!rs->is_number()) throw std::runtime_error("magi2 config.json: route_scale must be numeric");
      cfg.moe_route_scale = rs->get<float>();
    }
    cfg.moe_heads = json_int(moe, "num_heads", cfg.moe_heads);
    cfg.expert_intermediate = json_int(moe, "expert_intermediate_size", cfg.expert_intermediate);
    cfg.shared_intermediate = json_int(moe, "shared_expert_intermediate_size", cfg.shared_intermediate);
    cfg.modality_intermediate =
        json_int(moe, "modality_specific_expert_intermediate_size", cfg.modality_intermediate);
    cfg.split_merge_intermediate = json_int(moe, "split_merge_intermediate_size", cfg.hidden);
    if (const auto ml = moe.find("moe_layers"); ml != moe.end() && !ml->is_null()) {
      if (!ml->is_array() || ml->empty()) throw std::runtime_error("magi2 config.json: moe_layers must be non-empty");
      std::set<int> seen;
      int lo = 0;
      int hi = 0;
      for (std::size_t i = 0; i < ml->size(); ++i) {
        const auto& elem = (*ml)[i];
        if (!elem.is_number_integer()) throw std::runtime_error("magi2 config.json: moe_layers entries must be int");
        const int v = elem.get<int>();
        if (!seen.insert(v).second) throw std::runtime_error("magi2 config.json: moe_layers contains duplicates");
        if (i == 0) {
          lo = hi = v;
        } else {
          lo = std::min(lo, v);
          hi = std::max(hi, v);
        }
      }
      if (static_cast<std::int64_t>(seen.size()) != static_cast<std::int64_t>(hi) - static_cast<std::int64_t>(lo) + 1) {
        throw std::runtime_error("magi2 config.json: moe_layers must be a contiguous range");
      }
      cfg.moe_first_layer = lo;
      cfg.moe_last_layer = hi;
    }
  }
  validate(cfg);
  return cfg;
}

bool is_magi2_checkpoint(const Safetensors& st) noexcept {
  return st.has("block.layers.0.mhc_attn.proj.weight") && st.has("block.layers.0.attention.sinks") &&
         st.has("pre_adapter.video_embedder.weight") && st.has("post_adapter.final_linear_audio.weight");
}

std::optional<PartitionedNvfp4Info> probe_partitioned_nvfp4_moe(const Safetensors& st, std::string_view prefix,
                                                                int total_heads, int experts_per_head,
                                                                int expected_rows, int expected_cols) {
  const std::string base(prefix);
  const std::string p0_qw = base + ".part_0.qweight";
  if (!st.has(p0_qw)) return std::nullopt;

  if (total_heads <= 0 || experts_per_head <= 0 || expected_rows <= 0 || expected_cols <= 0 ||
      (expected_rows % 128) != 0 || (expected_cols % 64) != 0) {
    throw std::runtime_error("magi2: partitioned NVFP4 requires rows % 128 == 0 and cols % 64 == 0 for " + base);
  }
  const int total_experts = total_heads * experts_per_head;
  const TensorView& qw0 = st.at(p0_qw);
  if (qw0.dtype != Dtype::u8 || qw0.shape.size() != 3 || qw0.shape[0] <= 0 || qw0.shape[0] > total_experts ||
      qw0.shape[1] != expected_rows || qw0.shape[2] != expected_cols / 2) {
    throw std::runtime_error("magi2: invalid RBA NVFP4 qweight shape/dtype for " + p0_qw + ": " +
                             dtype_name(qw0.dtype) + " " + format_shape(qw0.shape));
  }
  const int part_experts = static_cast<int>(qw0.shape[0]);
  if ((part_experts % experts_per_head) != 0 || (total_experts % part_experts) != 0) {
    throw std::runtime_error("magi2: RBA NVFP4 part experts (" + std::to_string(part_experts) +
                             ") must be a multiple of experts_per_head dividing total_experts for " + base);
  }
  const int num_parts = total_experts / part_experts;
  const int heads_per_part = part_experts / experts_per_head;
  const int scale_cols = expected_cols / 16;
  const std::int64_t flat_scale_cols = static_cast<std::int64_t>(expected_rows) * static_cast<std::int64_t>(scale_cols);
  const std::size_t expected_sc_bytes =
      static_cast<std::size_t>(part_experts) * static_cast<std::size_t>(flat_scale_cols);

  for (int p = 0; p < num_parts; ++p) {
    const std::string pfx = base + ".part_" + std::to_string(p);
    const std::string qw_key = pfx + ".qweight";
    const std::string sc_key = pfx + ".scales_swizzled";
    if (!st.has(qw_key) || !st.has(sc_key)) {
      throw std::runtime_error("magi2: RBA NVFP4 missing part " + std::to_string(p) + " tensors for " + base);
    }
    const TensorView& qw = st.at(qw_key);
    if (qw.dtype != Dtype::u8 || qw.shape.size() != 3 || qw.shape[0] != part_experts ||
        qw.shape[1] != expected_rows || qw.shape[2] != expected_cols / 2) {
      throw std::runtime_error("magi2: RBA NVFP4 qweight mismatch for " + qw_key + ": " + format_shape(qw.shape));
    }
    const TensorView& sc = st.at(sc_key);
    const bool sc_dtype_ok = (sc.dtype == Dtype::u8 || sc.dtype == Dtype::f8_e4m3);
    const bool sc_2d_ok = (sc.shape.size() == 2 && sc.shape[0] == part_experts && sc.shape[1] == flat_scale_cols);
    const bool sc_3d_ok = (sc.shape.size() == 3 && sc.shape[0] == part_experts && sc.shape[1] == expected_rows &&
                           sc.shape[2] == scale_cols);
    if (!sc_dtype_ok || (!sc_2d_ok && !sc_3d_ok) || sc.bytes != expected_sc_bytes) {
      throw std::runtime_error("magi2: RBA NVFP4 scales_swizzled mismatch for " + sc_key + ": " +
                               dtype_name(sc.dtype) + " " + format_shape(sc.shape));
    }
  }
  if (st.has(base + ".part_" + std::to_string(num_parts) + ".qweight")) {
    throw std::runtime_error("magi2: unexpected extra RBA NVFP4 part_" + std::to_string(num_parts) + " for " + base);
  }
  return PartitionedNvfp4Info{num_parts, heads_per_part, parse_global_gain_metadata(st).value_or(1024.0f)};
}

void validate_quant_metadata(const Safetensors& st, const Config& cfg, QuantSummary* quant_out) {
  validate(cfg);

  QuantSummary qsum{};
  int convrot_gs = 0;

  const std::string l0_qkv = "block.layers.0.attention.linear_qkv";
  const int l0_mods = cfg.attn_modalities(0);
  qsum.dense_format = validate_quant_tensor(st, l0_qkv, l0_mods * cfg.qkv_rows(), cfg.hidden, 0, 0, convrot_gs);
  qsum.moe_w13_format = qsum.dense_format;
  qsum.moe_w2_format = qsum.dense_format;

  if (cfg.moe_experts > 0) {
    for (int l = cfg.moe_first_layer; l <= cfg.moe_last_layer; ++l) {
      const std::string w13 = "block.layers." + std::to_string(l) + ".mlp.moe_mlp.W_gate_up";
      const std::string w2 = "block.layers." + std::to_string(l) + ".mlp.moe_mlp.W_down";
      if (st.has(w13) || st.has(w13 + ".weight") || st.has(w13 + ".trellis") || st.has(w13 + ".part_0.qweight")) {
        qsum.moe_w13_format = validate_quant_tensor(st, w13, 2 * cfg.expert_intermediate, cfg.moe_d_head(),
                                                    cfg.moe_heads, cfg.moe_experts, convrot_gs);
      }
      if (st.has(w2) || st.has(w2 + ".weight") || st.has(w2 + ".trellis") || st.has(w2 + ".part_0.qweight")) {
        qsum.moe_w2_format = validate_quant_tensor(st, w2, cfg.moe_d_head(), cfg.expert_intermediate, cfg.moe_heads,
                                                   cfg.moe_experts, convrot_gs);
      }
    }
  }

  constexpr std::string_view k_cq_suffix = ".comfy_quant";
  for (const std::string& name : st.names()) {
    if (name.size() <= k_cq_suffix.size() || !name.ends_with(k_cq_suffix)) continue;
    const std::string_view pfx(name.data(), name.size() - k_cq_suffix.size());
    const auto spec = quant::parse_comfy_quant(st, pfx);
    if (!spec.has_value()) {
      throw std::runtime_error("magi2: failed to parse " + name);
    }
    if (spec->format != "int8_tensorwise" && spec->format != "int8_rowwise" && spec->format != "asym_w4a8_int8" &&
        spec->format != "w3a8_int8" && spec->format != "convrot_w4a4" && spec->format != "nvfp4" &&
        spec->format != "float8_e4m3fn" && spec->format != "fp8_e4m3") {
      throw std::runtime_error("magi2: unknown .comfy_quant format '" + spec->format + "' in " + name);
    }
    if (spec->format == "convrot_w4a4" || spec->format == "asym_w4a8_int8" || spec->format == "w3a8_int8") {
      if (!spec->convrot.value_or(true) || spec->convrot_groupsize != 256) {
        throw std::runtime_error("magi2: " + spec->format + " requires convrot=true and convrot_groupsize=256 in " +
                                 name);
      }
    } else if (spec->convrot.value_or(false) && spec->convrot_groupsize != 256) {
      throw std::runtime_error("magi2: unsupported convrot_groupsize=" + std::to_string(spec->convrot_groupsize) +
                               " in " + name);
    }
  }

  qsum.convrot_groupsize = convrot_gs;
  if (quant_out) *quant_out = qsum;
}

Config Config::load(const Safetensors& st, QuantSummary* quant_out, const fs::path& config_json_override) {
  if (!is_magi2_checkpoint(st)) {
    throw std::runtime_error("magi2: checkpoint is missing required MAGI-2 tensors");
  }

  Config cfg = Config::magi2_482b();
  const fs::path sidecar = st.config_dir() / "config.json";
  std::error_code ec;
  if (!config_json_override.empty()) {
    cfg = Config::load_json(config_json_override);
  } else if (fs::is_regular_file(sidecar, ec)) {
    cfg = Config::load_json(sidecar);
  } else {
    const TensorView& pre_v = st.at("pre_adapter.video_embedder.weight");
    const TensorView& pre_a = st.at("pre_adapter.audio_embedder.weight");
    const TensorView& pre_t = st.at("pre_adapter.text_embedder.weight");
    if (pre_v.shape.size() != 2 || pre_a.shape.size() != 2 || pre_t.shape.size() != 2) {
      throw std::runtime_error("magi2: pre_adapter embedder weights must be 2D");
    }
    cfg.video_in_channels = static_cast<int>(pre_v.shape[1]);
    cfg.audio_in_channels = static_cast<int>(pre_a.shape[1]);
    cfg.text_in_channels = static_cast<int>(pre_t.shape[1]);
    cfg.hidden = static_cast<int>(pre_v.shape[0] / cfg.mhc_streams);

    const TensorView& sinks = st.at("block.layers.0.attention.sinks");
    if (sinks.shape.size() != 1) throw std::runtime_error("magi2: attention.sinks must be 1D");
    cfg.q_heads = static_cast<int>(sinks.shape[0]);

    int max_layer = -1;
    std::vector<int> mm_found;
    int moe_lo = -1;
    int moe_hi = -1;
    for (int l = 0; l < 256; ++l) {
      const std::string pfx = "block.layers." + std::to_string(l) + ".";
      if (!st.has(pfx + "attention.sinks")) break;
      max_layer = l;
      if (st.has(pfx + "mlp.moe_mlp.router.weight")) {
        if (moe_lo < 0) moe_lo = l;
        moe_hi = l;
      } else {
        mm_found.push_back(l);
      }
    }
    if (max_layer < 0) throw std::runtime_error("magi2: no transformer layers found");
    cfg.num_layers = max_layer + 1;
    if (mm_found.size() > cfg.mm_layers.size()) {
      throw std::runtime_error("magi2: more than 4 dense MM layers found");
    }
    cfg.mm_layer_count = static_cast<int>(mm_found.size());
    for (std::size_t i = 0; i < mm_found.size(); ++i) cfg.mm_layers[i] = mm_found[i];

    const int l0_mods = cfg.attn_modalities(0);
    if (st.has("block.layers.0.attention.q_norm.weight")) {
      const TensorView& qn = st.at("block.layers.0.attention.q_norm.weight");
      if (qn.shape.size() == 1 && qn.shape[0] > 0 && (qn.shape[0] % l0_mods) == 0) {
        cfg.head_dim = static_cast<int>(qn.shape[0] / l0_mods);
      }
    }
    if (st.has("block.layers.0.attention.linear_qkv.weight")) {
      const TensorView& qkv = st.at("block.layers.0.attention.linear_qkv.weight");
      if (qkv.shape.size() == 2 && (qkv.shape[0] % (l0_mods * cfg.head_dim)) == 0) {
        const int total_heads = static_cast<int>(qkv.shape[0] / (std::int64_t(l0_mods) * cfg.head_dim));
        const int rem = total_heads - cfg.q_heads;
        if (rem > 0 && (rem % 2) == 0) cfg.kv_heads = rem / 2;
      }
    }
    if (st.has("block.layers.0.mlp.gate_up_proj.weight")) {
      const TensorView& gu = st.at("block.layers.0.mlp.gate_up_proj.weight");
      if (gu.shape.size() == 2 && (gu.shape[0] % 6) == 0) cfg.intermediate_size = static_cast<int>(gu.shape[0] / 6);
    }

    if (moe_lo >= 0) {
      cfg.moe_first_layer = moe_lo;
      cfg.moe_last_layer = moe_hi;
      const std::string mpfx = "block.layers." + std::to_string(moe_lo) + ".";
      const TensorView& rw = st.at(mpfx + "mlp.moe_mlp.router.weight");
      if (rw.shape.size() == 3) {
        cfg.moe_heads = static_cast<int>(rw.shape[0]);
        cfg.moe_experts = static_cast<int>(rw.shape[1]);
        cfg.split_merge_intermediate = cfg.moe_heads * static_cast<int>(rw.shape[2]);
      } else if (rw.shape.size() == 2) {
        const int d_head = static_cast<int>(rw.shape[1]);
        if (d_head <= 0) throw std::runtime_error("magi2: invalid moe router.weight d_head");
        int heads = cfg.moe_heads;
        if (st.has(mpfx + "mlp.split_linear.weight")) {
          const TensorView& sp = st.at(mpfx + "mlp.split_linear.weight");
          if (sp.shape.size() == 2 && sp.shape[0] > 0 && (sp.shape[0] % d_head) == 0) {
            heads = static_cast<int>(sp.shape[0] / d_head);
          }
        }
        if (heads <= 0 || rw.shape[0] <= 0 || (rw.shape[0] % heads) != 0) {
          throw std::runtime_error("magi2: 2D moe router.weight rows must be divisible by moe_heads");
        }
        cfg.moe_heads = heads;
        cfg.moe_experts = static_cast<int>(rw.shape[0] / heads);
        cfg.split_merge_intermediate = heads * d_head;
      } else {
        throw std::runtime_error("magi2: moe router.weight must be 2D [H*E, d_head] or 3D [H, E, d_head]");
      }
      if (cfg.moe_top_k > cfg.moe_experts) cfg.moe_top_k = cfg.moe_experts;
      if (st.has(mpfx + "mlp.shared_gate_up_proj.weight")) {
        const TensorView& sh = st.at(mpfx + "mlp.shared_gate_up_proj.weight");
        if (sh.shape.size() == 2 && (sh.shape[0] % 2) == 0) cfg.shared_intermediate = static_cast<int>(sh.shape[0] / 2);
      }
      if (st.has(mpfx + "mlp.modality_gate_up_proj.weight")) {
        const TensorView& md = st.at(mpfx + "mlp.modality_gate_up_proj.weight");
        if (md.shape.size() == 2 && (md.shape[0] % 6) == 0) cfg.modality_intermediate = static_cast<int>(md.shape[0] / 6);
      }
      const std::string w13 = mpfx + "mlp.moe_mlp.W_gate_up";
      const std::string w13_key = st.has(w13 + ".weight") ? (w13 + ".weight")
                                  : st.has(w13 + ".part_0.qweight") ? (w13 + ".part_0.qweight")
                                                                    : w13;
      if (st.has(w13_key)) {
        const TensorView& ew = st.at(w13_key);
        if (ew.shape.size() == 3 && (ew.shape[1] % 2) == 0) cfg.expert_intermediate = static_cast<int>(ew.shape[1] / 2);
      }
    } else {
      cfg.moe_experts = 0;
    }
  }

  validate_quant_metadata(st, cfg, quant_out);
  return cfg;
}

void validate_index_shards(const fs::path& index_json) {
  const std::string text = os::read_file_bounded(index_json, k_max_config_bytes, "magi2 index.json");
  if (text.empty()) {
    throw std::runtime_error("magi2: empty file: " + parse::utf8_from_path(index_json));
  }
  const nlohmann::json root = parse::json_checked(text);
  if (!root.is_object() || !root.contains("weight_map") || !root["weight_map"].is_object()) {
    throw std::runtime_error("magi2: invalid safetensors index (missing weight_map): " +
                             parse::utf8_from_path(index_json));
  }
  const nlohmann::json& wmap = root["weight_map"];
  if (wmap.empty()) {
    throw std::runtime_error("magi2: empty weight_map in " + parse::utf8_from_path(index_json));
  }
  std::set<std::string> shards;
  for (const auto& [key, val] : wmap.items()) {
    if (!val.is_string() || val.get_ref<const std::string&>().empty()) {
      throw std::runtime_error("magi2: invalid shard entry for tensor " + key);
    }
    const std::string& s = val.get_ref<const std::string&>();
    if (s.find("..") != std::string::npos || s.find('/') != std::string::npos || s.find('\\') != std::string::npos) {
      throw std::runtime_error("magi2: unsafe shard filename in index: " + s);
    }
    shards.insert(s);
  }
  const fs::path dir = index_json.parent_path();
  std::error_code ec;
  for (const std::string& shard : shards) {
    const fs::path p = dir / parse::path_from_utf8(shard);
    if (!fs::is_regular_file(p, ec) || fs::file_size(p, ec) < 8) {
      throw std::runtime_error("magi2: missing or truncated shard referenced by index: " + parse::utf8_from_path(p));
    }
  }
}

}  // namespace tela::models::magi2

#pragma once

#include "core/safetensors.h"
#include "models/magi2/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::magi2 {

inline constexpr std::size_t k_max_hessian_bytes = std::size_t(8) << 30;

enum class QuantProfile : std::uint8_t {
  int8_convrot,
  dynamic_nvfp4,
  ud_exl3_3_0,
  ud_exl3_2_5,
  ud_exl3_2_0,
};

enum class TensorPrecision : std::uint8_t {
  bf16,
  int8_convrot,
  nvfp4,
  exl3_2b,
  exl3_3b,
  exl3_4b,
};

struct ProfileAudit {
  int total_tensors = 0;
  int critical_bf16 = 0;  // dead-wiring-ok: Wave M4 quant profile audit report field
  int dense_int8_convrot = 0;  // dead-wiring-ok: Wave M4 quant profile audit report field
  int moe_w13 = 0;
  int moe_w2 = 0;
  double avg_moe_bpw = 0.0;  // dead-wiring-ok: Wave M4 quant profile audit report field
};

struct ShardWriteSpec {
  std::string filename;
  std::vector<std::pair<std::string, TensorView>> tensors;
};

std::optional<QuantProfile> parse_quant_profile(std::string_view name) noexcept;
std::string_view quant_profile_name(QuantProfile profile) noexcept;
int parse_layer_index(std::string_view tensor_name) noexcept;
bool is_outer_moe_layer(int layer) noexcept;
int exl3_bits_of(TensorPrecision prec) noexcept;
TensorPrecision classify_tensor(std::string_view tensor_name, QuantProfile profile);
std::vector<std::string> canonical_856_tensor_names(const Config& cfg = Config::magi2_482b());
ProfileAudit audit_profile(std::span<const std::string> tensor_names, QuantProfile profile);

inline constexpr std::string_view k_calib_dataset_repo = "sfumato-ai/tela-calibration-suite";
inline constexpr std::string_view k_calib_family_path = "families/magi2";
inline constexpr std::string_view k_calib_dataset_rev = "4e813d19c7c54674d7aa37dc80933f427682aae0";
inline constexpr int k_convrot_hessian_block = 256;

struct HessianProvenance {
  std::string dataset_repo;
  std::string family_path;
  std::string manifest_sha256;
  std::string dataset_rev;
};

std::size_t estimate_hessian_bytes(const Config& cfg) noexcept;
std::size_t packed_upper_tri_elems(int dim) noexcept;
std::vector<int> select_stratified_steps(int total_steps, int max_capture_steps = 6);
void validate_hessian_output_dir(const std::filesystem::path& out_dir, std::string_view checkpoint_hash);
bool damp_and_cholesky_f64(std::span<double> h_row_major, int dim, double delta = 0.01, double min_diag_floor = 1e-6);

void write_bytes_atomic(const std::filesystem::path& final_path, std::string_view bytes);
void write_sharded_checkpoint_atomic(const std::filesystem::path& out_dir, std::span<const ShardWriteSpec> shards,
                                     std::string_view profile_tag, int fail_after_shard = -1);

}  // namespace tela::models::magi2

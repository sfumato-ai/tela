#pragma once

#include "core/dtype.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tela::vk_lora {

enum class ApplyMode : std::uint8_t { fold, branch };

struct FileSpec {
  std::filesystem::path path;
  float strength = 1.0f;
  ApplyMode apply = ApplyMode::fold;
};

struct AdapterPair {
  std::string key;
  int out_features = 0;
  int in_features = 0;
  int rank = 0;
  float scale = 1.0f;
  ApplyMode apply = ApplyMode::fold;
  std::vector<BF16> down;
  std::vector<BF16> up;
};

struct GpuBranch {
  int out_features = 0;
  int in_features = 0;
  int rank = 0;
  vk::Buffer down{};
  vk::Buffer up{};
  vk::Buffer scale_vec{};
};

FileSpec parse_spec(std::string_view raw);
std::string canonical_key(std::string_view raw) noexcept;

class Stack {
 public:
  Stack() noexcept = default;
  static Stack load(const std::vector<FileSpec>& specs);

  bool empty() const noexcept { return pairs_.empty(); }
  std::size_t pair_count() const noexcept { return pairs_.size(); }
  const std::vector<AdapterPair>& pairs() const noexcept { return pairs_; }

  bool fold_into_bf16(std::string_view target_key, std::vector<BF16>& w_bf16, int out_features, int in_features) const;
  std::vector<GpuBranch> upload_branches(vk::Context& ctx, std::string_view target_key, int out_features,
                                         int in_features, bool include_fold = false) const;

 private:
  std::vector<AdapterPair> pairs_;
};

std::size_t branches_scratch_bytes(const std::vector<GpuBranch>& branches, int rows,
                                   std::size_t align_bytes = 256) noexcept;

void record_branches(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, const std::vector<GpuBranch>& branches,
                     vk::BufferBinding x, vk::BufferBinding y, int rows);

}

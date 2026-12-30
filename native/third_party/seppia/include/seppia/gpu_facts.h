#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::gpu {

struct Facts {
    std::array<char, 128> name{};
    std::array<char, 32> pci_bus_id{};
    int cc_major = 0;
    int cc_minor = 0;
    int sms = 0;
    int smem_per_sm_bytes = 0;
    int smem_block_bytes = 0;
    int smem_block_optin_bytes = 0;
    int sm_clock_khz = 0;
    int cuda_toolkit_version = 0;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
    std::size_t l2_bytes = 0;
    std::size_t persisting_l2_max_bytes = 0;
    std::size_t access_policy_max_window_bytes = 0;
    std::size_t vram_bytes = 0;
    std::size_t mem_bw_gbps = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool has_pdl = false;
    bool has_l2_hints_compiled = false;
    bool has_l2_evict_first = false;
    bool has_coop_launch = false;
    bool has_graph_conditionals = false;
    bool has_block_scaled_mma = false;
    bool can_map_host_memory = false;
    bool is_unified_memory = false;
    bool is_wddm = false;
    int max_cluster_size = 1;

    constexpr int cc() const noexcept { return cc_major * 10 + cc_minor; }
};

inline constexpr int k_l2_hints_min_runtime = 12040;

struct FactsFlagInput {
    int cc_major = 0;
    int cc_minor = 0;
    int cuda_toolkit_version = 0;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
    bool has_coop_launch = false;
    bool has_cluster_attr = false;
    int max_potential_cluster_size = 0;
    bool has_l2_hints_compiled = false;
    bool has_graph_conditionals_compiled = false;
    bool has_sm120a_image = false;
};

static_assert(std::is_trivially_copyable_v<FactsFlagInput>);

inline void fill_facts_flags(Facts& facts, const FactsFlagInput& in) noexcept {
    constexpr int k_min_cluster_size = 16;
    constexpr int k_graph_cond_min_cuda = 12080;
    facts.cc_major = in.cc_major;
    facts.cc_minor = in.cc_minor;
    const int cc = facts.cc();
    facts.cuda_toolkit_version = in.cuda_toolkit_version;
    facts.cuda_runtime_version = in.cuda_runtime_version;
    facts.cuda_driver_version = in.cuda_driver_version;
    facts.has_coop_launch = in.has_coop_launch;
    facts.has_fp8 = (cc >= 89);
    facts.has_pdl = (cc >= 90);
    facts.has_l2_hints_compiled = in.has_l2_hints_compiled;
    facts.has_l2_evict_first = in.has_l2_hints_compiled && (cc >= 80) &&
                               (in.cuda_runtime_version >= k_l2_hints_min_runtime) &&
                               (in.cuda_driver_version >= k_l2_hints_min_runtime);
    const int max_cluster =
        (cc >= 90 && in.has_cluster_attr) ? (in.max_potential_cluster_size > 1 ? in.max_potential_cluster_size : 1) : 1;
    facts.max_cluster_size = max_cluster;
    facts.has_clusters = (max_cluster >= k_min_cluster_size);
    facts.has_graph_conditionals = in.has_graph_conditionals_compiled &&
                                   (in.cuda_runtime_version >= k_graph_cond_min_cuda) &&
                                   (in.cuda_driver_version >= k_graph_cond_min_cuda);
    facts.has_block_scaled_mma = in.has_sm120a_image;
}

constexpr bool is_wddm_driver(bool is_windows, bool is_wsl, bool is_integrated,
                              int tcc_driver) noexcept {
    if (is_integrated) return false;
    return is_wsl || (is_windows && tcc_driver == 0);
}

bool has_sm120a_image(int cc) noexcept;

constexpr bool prefers_pinned_prefill_gemm(const Facts& facts) noexcept {
    return facts.cc() == 89;
}

enum class AttnPath : uint8_t { atomic_reduce, cluster_reduce };
enum class DenseM1Path : uint8_t { auto_pick, cuda_core, tensor_core };
enum class DenseMmaPath : uint8_t { bf16_dequant, block_scaled_120a };
enum class MoeDownPath : uint8_t { fused_persistent, split_k };
enum class MoeMmaPath : uint8_t { bf16_dequant, block_scaled_120a };
enum class PrefillGemmPath : uint8_t { heuristic, pinned_algo };
enum class SlidingPrefillPath : uint8_t { whole_chunk, split_1024_l2 };
enum class GatesRouterPath : uint8_t { coop_grid, non_coop, cluster_reduce };
enum class VisionMode : uint8_t { off, resident, dynamic };
enum class VisionPreference : uint8_t {
    auto_pick = 0,
    enabled = 1,
    resident = 2,
    dynamic = 3,
    off = 4,
};
enum class KvResidentMode : uint8_t { off, auto_pick, fixed };

struct Paths {
    AttnPath attn = AttnPath::atomic_reduce;
    DenseM1Path dense_m1 = DenseM1Path::auto_pick;
    DenseMmaPath dense_mma = DenseMmaPath::bf16_dequant;
    MoeDownPath moe_down = MoeDownPath::split_k;
    MoeMmaPath moe_mma = MoeMmaPath::bf16_dequant;
    PrefillGemmPath prefill_gemm = PrefillGemmPath::heuristic;
    SlidingPrefillPath sliding_prefill = SlidingPrefillPath::whole_chunk;
    GatesRouterPath gates_router = GatesRouterPath::non_coop;
    bool l2_evict_first = false;
    bool l2_persist_state = false;
    bool pdl = false;

    constexpr bool operator==(const Paths&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<Facts>);
static_assert(std::is_trivially_copyable_v<Paths>);

}  // namespace seppia::gpu

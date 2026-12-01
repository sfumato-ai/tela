#pragma once

namespace h3::text_encoder {

inline constexpr int hidden = 5120, layers = 50, q_heads = 64, kv_heads = 8, head_dim = 128, ffn = 25600;
inline constexpr int qkv_rows = (q_heads + 2 * kv_heads) * head_dim;
inline constexpr float eps = 1e-6f, rope_theta = 5e6f;

inline constexpr int mrope_hw_pairs = 60;

inline constexpr int vision_hidden = 1152, vision_heads = 16, vision_head_dim = 72, vision_ffn = 4304, vision_blocks = 27;
inline constexpr int patch = 16, temporal_patch = 2, merge = 2, pos_grid = 48;
inline constexpr int patch_cols = 3 * temporal_patch * patch * patch;
inline constexpr int merged_cols = vision_hidden * merge * merge;
inline constexpr int deepstack_blocks[3] = {8, 16, 24};
inline constexpr float vision_eps = 1e-6f, vision_rope_theta = 10000.f;

inline constexpr int vision_start = 151652, vision_end = 151653;

}

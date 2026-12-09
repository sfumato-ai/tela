#include "models/qwenimage/weights.h"

#include "core/arena.h"
#include "models/qwenimage/lora_fold.h"
#include "models/qwenimage/stage.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::qwenimage {

namespace {

std::string block_key(int index, std::string_view leaf) {
  return "transformer_blocks." + std::to_string(index) + "." + std::string(leaf);
}

Block load_block(stage::Staging& s, const Config& cfg, int index) {
  const std::int64_t square = cfg.q_dim();
  const std::int64_t hidden = cfg.hidden;
  Block b{};
  b.to_q = s.rope_linear(block_key(index, "attn.to_q.weight"), square, hidden, cfg.head_dim);
  b.to_k = s.rope_linear(block_key(index, "attn.to_k.weight"), square, hidden, cfg.head_dim);
  b.to_v = s.linear(block_key(index, "attn.to_v.weight"), square, hidden);
  b.to_out = s.linear(block_key(index, "attn.to_out.0.weight"), square, hidden);
  b.gate_up = s.linear(block_key(index, "img_mlp.gate_up.weight"), 2 * std::int64_t(cfg.ffn), hidden);
  const stage::Stacked mlp_in = stage::Staging::halves(b.gate_up);
  b.gate = mlp_in.first;
  b.up = mlp_in.second;
  b.mlp_out = s.linear(block_key(index, "img_mlp.out.weight"), hidden, cfg.ffn);
  b.q_norm = s.rope_paired(block_key(index, "attn.norm_q.weight"), cfg.head_dim, 1, cfg.head_dim);
  b.k_norm = s.rope_paired(block_key(index, "attn.norm_k.weight"), cfg.head_dim, 1, cfg.head_dim);
  return b;
}

using LinearRef = fold::Ref;

template <class Fn>
void each_linear(const Config& cfg, const Weights* w, Fn&& fn) {
  const int hidden = cfg.hidden;
  auto one = [&](std::string key, int rows, int cols, int rope_head_dim, const nn::Linear* at) {
    fn(LinearRef{std::move(key), rows, cols, rope_head_dim, at});
  };

  one("img_in", hidden, cfg.patch_elems(), 0, w ? &w->img_in : nullptr);
  one("proj_out", cfg.patch_elems(), hidden, 0, w ? &w->proj_out : nullptr);
  one("modulation.1", cfg.mod_rows(), hidden, 0, w ? &w->modulation : nullptr);
  one("txt_in.in_layer", hidden, cfg.context_dim, 0, w ? &w->txt_in : nullptr);
  one("txt_in.out_layer", hidden, hidden, 0, w ? &w->txt_out : nullptr);
  one("norm_out.linear", hidden, hidden, 0, w ? &w->norm_out : nullptr);
  one("time_text_embed.timestep_embedder.linear_1", hidden, k_timestep_dim, 0, w ? &w->time_1 : nullptr);
  one("time_text_embed.timestep_embedder.linear_2", hidden, hidden, 0, w ? &w->time_2 : nullptr);

  for (int i = 0; i < cfg.blocks; ++i) {
    const Block* b = w ? &w->blocks[std::size_t(i)] : nullptr;
    const std::string prefix = block_key(i, "");
    one(prefix + "attn.to_q", cfg.q_dim(), hidden, cfg.head_dim, b ? &b->to_q : nullptr);
    one(prefix + "attn.to_k", cfg.q_dim(), hidden, cfg.head_dim, b ? &b->to_k : nullptr);
    one(prefix + "attn.to_v", cfg.q_dim(), hidden, 0, b ? &b->to_v : nullptr);
    one(prefix + "attn.to_out.0", cfg.q_dim(), hidden, 0, b ? &b->to_out : nullptr);
    one(prefix + "img_mlp.gate_layer", cfg.ffn, hidden, 0, b ? &b->gate : nullptr);
    one(prefix + "img_mlp.proj", cfg.ffn, hidden, 0, b ? &b->up : nullptr);
    one(prefix + "img_mlp.out", hidden, cfg.ffn, 0, b ? &b->mlp_out : nullptr);
  }
}

}

std::vector<lora::Linear> linears(const Config& cfg) {
  std::vector<lora::Linear> out;
  each_linear(cfg, nullptr, [&](const LinearRef& ref) {
    out.push_back(lora::Linear{
        .key = ref.key, .rows = ref.rows, .cols = ref.cols, .rope_head_dim = ref.rope_head_dim});
  });
  return out;
}

Weights load(const Safetensors& st, const Config& cfg, const lora::Stack& stack, Heap& heap,
             PinnedUploader& uploader, cudaStream_t stream) {
  if (cfg.blocks <= 0) throw std::runtime_error("qwenimage::load: configure the model first");

  const std::int64_t hidden = cfg.hidden;
  stage::Staging s{st, heap};
  s.batch.reserve(std::size_t(cfg.blocks) * 8 + 9);

  Weights w{};
  w.img_in = s.linear("img_in.weight", hidden, cfg.patch_elems());
  w.proj_out = s.linear("proj_out.weight", cfg.patch_elems(), hidden);
  w.modulation = s.linear("modulation.1.weight", cfg.mod_rows(), hidden);
  w.txt_in = s.linear("txt_in.in_layer.weight", hidden, cfg.context_dim);
  w.txt_out = s.linear("txt_in.out_layer.weight", hidden, hidden);
  w.norm_out = s.linear("norm_out.linear.weight", hidden, hidden);
  w.time_1 = s.linear("time_text_embed.timestep_embedder.linear_1.weight", hidden, k_timestep_dim);
  w.time_2 = s.linear("time_text_embed.timestep_embedder.linear_2.weight", hidden, hidden);
  w.txt_norm = s.zero_centered("txt_in.text_norm.weight", cfg.context_dim);

  w.blocks.reserve(std::size_t(cfg.blocks));
  for (int i = 0; i < cfg.blocks; ++i) w.blocks.push_back(load_block(s, cfg, i));

  each_linear(cfg, &w, [](const LinearRef& ref) { fold::check("qwenimage", ref); });
  uploader.upload_batch(s.batch, stream);

  if (!stack.maps.empty()) {
    std::size_t max_values = 0, max_factors = 0;
    each_linear(cfg, &w, [&](const LinearRef& ref) {
      if (lora::factor_bytes(stack, lora::Apply::fold, ref.key) == 0) return;
      max_values = std::max(max_values, fold::fold_values_bytes(ref));
      max_factors = std::max(max_factors, lora::factor_bytes(stack, lora::Apply::fold, ref.key));
    });
    Arena values, factors;
    values.resize(max_values);
    factors.resize(max_factors);
    each_linear(cfg, &w, [&](const LinearRef& ref) { fold::patch(stack, ref, values, factors, stream); });
  }
  return w;
}

}

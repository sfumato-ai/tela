#include "check.h"
#include "models/h3/pipeline/internal.h"

#include <filesystem>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace hp = h3::models::h3;
using h3::gpu::Precision;
using h3::linear::Format;
using h3::linear::Path;
using h3::lora::Apply;
using h3::lora::File;
using h3::model::HeadKind;
using h3::model::Options;

Options base_options() {
  Options o;
  o.device = 0;
  o.checkpoint = "/models/diffusion_models/h3_int8.safetensors";
  o.text_encoder = "/models/text_encoders/qwen3vl_int8.safetensors";
  o.video_vae = "/models/vae/video_vae_fp16.safetensors";
  o.video_vae_decode = "/models/vae/video_vae_int8.safetensors";
  o.image_vae = "/models/vae/ostris_h3_image_vae_fp16.safetensors";
  o.audio_vae = "/models/vae/audio_vae_fp32.safetensors";
  return o;
}

hp::ConfigureState ready_state(const Options& opts, Precision prec, std::vector<File> loras = {},
                               bool has_audio = true, HeadKind head = HeadKind::plain) {
  return {
      .configured = true,
      .is_ready = true,
      .has_audio = has_audio,
      .head_kind = head,
      .options = opts,
      .precision = prec,
      .effective_loras = std::move(loras),
  };
}

void check_first_configure() {
  const Options next = base_options();
  const Precision int8{.weights = Format::int8, .linear = Path::base};
  const hp::ConfigurePlan p = hp::plan_configure(hp::ConfigureState{}, next, int8, {});
  require(p.first_configure, "unconfigured state must set first_configure");
  require(p.weights == hp::WeightAction::reload_same_device, "first configure must reload weights on target device");
  require(p.reloads_weights(), "first configure reloads_weights must be true");
  require(p.attention_plan == hp::PlanAction::reopen, "first configure must open attention plan");
  require(p.codecs == hp::CodecAction::keep, "first configure must not classify codecs as reset");
  require(p.ref_lora == hp::RefLoraAction::reload, "first configure must load ref_lora state");
  require(p.cache == hp::CacheAction::reset, "first configure must initialize cache");
  require(!p.had_prev_branches, "unconfigured state has no previous branches");
}

void check_idempotent_reconfigure() {
  const Options opts = base_options();
  const Precision int8{.weights = Format::int8, .linear = Path::base};
  const hp::ConfigurePlan p = hp::plan_configure(ready_state(opts, int8), opts, int8, {});
  require(!p.first_configure, "second configure must not set first_configure");
  require(p.weights == hp::WeightAction::keep, "identical options must keep weights");
  require(!p.reloads_weights(), "identical options must not reload weights");
  require(p.attention_plan == hp::PlanAction::keep, "identical options must keep attention plan");
  require(p.codecs == hp::CodecAction::keep, "identical options must keep codecs");
  require(p.ref_lora == hp::RefLoraAction::keep, "identical options must keep ref_lora");
  require(p.cache == hp::CacheAction::keep, "identical options must keep cache");
}

void check_same_gpu_swap_and_device_switch() {
  const Options cur_opts = base_options();
  const Precision int8{.weights = Format::int8, .linear = Path::base};
  const hp::ConfigureState cur = ready_state(cur_opts, int8);

  Options swapped = cur_opts;
  swapped.checkpoint = "/models/diffusion_models/h3_v2_int8.safetensors";
  const hp::ConfigurePlan swap = hp::plan_configure(cur, swapped, int8, {});
  require(swap.weights == hp::WeightAction::reload_same_device, "same-GPU checkpoint swap must reload_same_device");
  require(swap.attention_plan == hp::PlanAction::keep, "same-GPU swap keeps attention plan when attention unchanged");
  require(swap.codecs == hp::CodecAction::keep, "same-GPU swap keeps codecs when codec paths unchanged");
  require(swap.ref_lora == hp::RefLoraAction::reload, "same-GPU swap reloads ref_lora");
  require(swap.cache == hp::CacheAction::reset, "same-GPU swap resets cache");

  hp::ConfigureState unready = cur;
  unready.is_ready = false;
  const hp::ConfigurePlan recover = hp::plan_configure(unready, cur_opts, int8, {});
  require(recover.weights == hp::WeightAction::reload_same_device, "unready state must force reload_same_device");
  require(recover.attention_plan == hp::PlanAction::reopen, "unready recovery must reopen attention plan");

  Options dev1 = cur_opts;
  dev1.device = 1;
  const hp::ConfigurePlan moved = hp::plan_configure(cur, dev1, int8, {});
  require(moved.weights == hp::WeightAction::reload_new_device, "device change must reload_new_device");
  require(moved.attention_plan == hp::PlanAction::reopen, "device change must reopen attention plan");
  require(moved.codecs == hp::CodecAction::reset, "device change must reset codecs");
  require(moved.ref_lora == hp::RefLoraAction::reload, "device change must reload ref_lora");
  require(moved.cache == hp::CacheAction::reset, "device change must reset cache");
}

void check_branch_and_fold_loras() {
  const Options opts = base_options();
  const Precision int8{.weights = Format::int8, .linear = Path::base};
  const std::vector<File> branch_a = {{.path = "/loras/a.safetensors", .strength = 1.f, .apply = Apply::branch}};
  const std::vector<File> branch_b = {{.path = "/loras/b.safetensors", .strength = 0.8f, .apply = Apply::branch}};
  const std::vector<File> fold_a = {{.path = "/loras/f.safetensors", .strength = 1.f, .apply = Apply::fold}};

  const hp::ConfigurePlan add_branch = hp::plan_configure(ready_state(opts, int8), opts, int8, branch_a);
  require(add_branch.weights == hp::WeightAction::rebranch, "adding :branch LoRA must rebranch without reload");
  require(!add_branch.had_prev_branches, "adding first branch must record had_prev_branches=false");
  require(add_branch.codecs == hp::CodecAction::keep && add_branch.cache == hp::CacheAction::keep,
          "rebranch must preserve codecs and cache");

  const hp::ConfigurePlan swap_branch = hp::plan_configure(ready_state(opts, int8, branch_a), opts, int8, branch_b);
  require(swap_branch.weights == hp::WeightAction::rebranch, "swapping :branch LoRA must rebranch");
  require(swap_branch.had_prev_branches, "swapping branch must record had_prev_branches=true");

  const hp::ConfigurePlan add_fold = hp::plan_configure(ready_state(opts, int8), opts, int8, fold_a);
  require(add_fold.weights == hp::WeightAction::reload_same_device, "adding :fold LoRA must reload_same_device");
}

void check_pdd_auto_image_vae_preservation() {
  const Options cur_opts = base_options();
  const Precision int8{.weights = Format::int8, .linear = Path::base};
  const hp::ConfigureState pdd_img = ready_state(cur_opts, int8, {}, false, HeadKind::pdd);

  Options auto_next = cur_opts;
  auto_next.image_vae = "auto";
  auto_next.has_explicit_image_vae = false;
  const hp::ConfigurePlan keep = hp::plan_configure(pdd_img, auto_next, int8, {});
  require(keep.effective_image_vae == cur_opts.image_vae, "PDD image-only auto must inherit resolved image_vae");
  require(keep.codecs == hp::CodecAction::keep, "PDD image-only auto must not spuriously reset codecs");
  require(keep.cache == hp::CacheAction::keep, "PDD image-only auto must not spuriously reset cache");

  Options explicit_off = cur_opts;
  explicit_off.image_vae.clear();
  explicit_off.has_explicit_image_vae = true;
  const hp::ConfigurePlan drop = hp::plan_configure(pdd_img, explicit_off, int8, {});
  require(drop.effective_image_vae.empty(), "explicit --image-vae off must not inherit previous image_vae");
  require(drop.codecs == hp::CodecAction::reset && drop.cache == hp::CacheAction::reset,
          "explicit --image-vae off must reset codecs and cache");

  const hp::ConfigureState video_pdd = ready_state(cur_opts, int8, {}, true, HeadKind::pdd);
  const hp::ConfigurePlan video_auto = hp::plan_configure(video_pdd, auto_next, int8, {});
  require(video_auto.effective_image_vae == fs::path("auto"), "audio checkpoint must not apply image-only PDD inheritance");
  require(video_auto.codecs == hp::CodecAction::reset, "changing image_vae on audio checkpoint must reset codecs");
}

void check_codec_attention_ref_lora_and_cache_deltas() {
  const Options cur_opts = base_options();
  const Precision int8{.weights = Format::int8, .linear = Path::base};
  const hp::ConfigureState cur = ready_state(cur_opts, int8);

  Options preload_toggle = cur_opts;
  preload_toggle.is_preload_codecs = !cur_opts.is_preload_codecs;
  const hp::ConfigurePlan p_preload = hp::plan_configure(cur, preload_toggle, int8, {});
  require(p_preload.codecs == hp::CodecAction::reconfigure_preload, "toggling preload must reconfigure_preload");
  require(p_preload.weights == hp::WeightAction::keep && p_preload.cache == hp::CacheAction::keep,
          "toggling preload must keep weights and cache");

  Options codec_path = cur_opts;
  codec_path.video_vae_decode = "/models/vae/video_vae_fp16.safetensors";
  const hp::ConfigurePlan p_codec = hp::plan_configure(cur, codec_path, int8, {});
  require(p_codec.codecs == hp::CodecAction::reset && p_codec.cache == hp::CacheAction::reset,
          "changing codec path must reset codecs and cache");
  require(p_codec.weights == hp::WeightAction::keep, "changing codec path must keep DiT weights");

  Options pcrg = cur_opts;
  pcrg.codec_opsd.mode = h3::engine::RefTokensMode::pcrg;
  const hp::ConfigurePlan p_pcrg = hp::plan_configure(cur, pcrg, int8, {});
  require(p_pcrg.attention_plan == hp::PlanAction::reopen, "enabling PCRG must reopen attention plan");
  require(p_pcrg.cache == hp::CacheAction::reset, "enabling PCRG must reset cache");
  require(p_pcrg.weights == hp::WeightAction::keep, "enabling PCRG must keep DiT weights");

  Options ref_lora = cur_opts;
  ref_lora.codec_opsd.lora = "/loras/codecopsd.safetensors";
  const hp::ConfigurePlan p_ref = hp::plan_configure(cur, ref_lora, int8, {});
  require(p_ref.ref_lora == hp::RefLoraAction::reload, "changing ref_lora path must reload ref_lora");
  require(p_ref.weights == hp::WeightAction::keep && p_ref.codecs == hp::CodecAction::keep,
          "changing ref_lora must keep weights and codecs");

  Options win_only = cur_opts;
  win_only.window_frames = 85;
  const hp::ConfigurePlan p_win = hp::plan_configure(cur, win_only, int8, {});
  require(p_win.cache == hp::CacheAction::reset, "changing window_frames must reset cache");
  require(p_win.weights == hp::WeightAction::keep && p_win.attention_plan == hp::PlanAction::keep &&
              p_win.codecs == hp::CodecAction::keep && p_win.ref_lora == hp::RefLoraAction::keep,
          "changing window_frames must only reset cache");
}

}

int main() {
  return check::run("pipeline_configure_plan", [] {
    check_first_configure();
    check_idempotent_reconfigure();
    check_same_gpu_swap_and_device_switch();
    check_branch_and_fold_loras();
    check_pdd_auto_image_vae_preservation();
    check_codec_attention_ref_lora_and_cache_deltas();
  });
}

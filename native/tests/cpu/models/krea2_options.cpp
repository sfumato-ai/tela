#include "common/test_support.h"
#include "models/krea2/options.h"

#include <string>
#include <string_view>
#include <vector>

namespace {

using check::require;
namespace engine = tela::engine;
namespace krea2 = tela::models::krea2;

// The shared parser claims what it knows and leaves the rest in `extra` as `key=value`; this is
// what a family's `resolve` actually sees.
krea2::Options resolve(std::vector<std::string> extra, engine::Options base = {}) {
  base.extra = std::move(extra);
  return krea2::resolve(base);
}

std::string refusal(std::vector<std::string> extra) {
  return check::error_of([&] { (void)resolve(std::move(extra)); });
}

void test_defaults_come_from_the_turbo_checkpoint() {
  const krea2::Options opts = resolve({});
  require(opts.steps == krea2::k_default_steps, "an unset --steps takes the distilled checkpoint's eight");
  require(opts.megapixels == krea2::k_default_megapixels, "an unset --size takes a megapixel");
  require(opts.cfg_scale == krea2::k_default_cfg, "an unset --cfg takes the reference's own scale");
  require(opts.text_encoder == krea2::k_text_bf16_file, "an unset --text-encoder takes the 4B encoder");
  require(opts.vae == krea2::k_vae_file, "an unset --vae takes Wan 2.1's autoencoder");
  require(opts.sampler_name == "euler", "the family samples with euler");
  require(opts.distilled, "the default checkpoint is the distilled one, so the shift is fixed");
  require(opts.extra.empty(), "resolve consumes the family's own options rather than passing them on");
}

void test_an_explicit_value_wins() {
  engine::Options base;
  base.steps = 28;
  base.megapixels = 2.25;
  base.cfg_scale = 4.f;
  base.has_explicit_cfg = true;
  base.text_encoder = "my_encoder.safetensors";
  base.has_explicit_text_encoder = true;
  const krea2::Options opts = resolve({"vae=/models/elsewhere.safetensors", "distilled=off"}, base);
  require(opts.steps == 28, "an explicit --steps is kept");
  require(opts.megapixels == 2.25, "an explicit --size is kept");
  require(opts.cfg_scale == 4.f, "an explicit --cfg is kept");
  require(opts.text_encoder == "my_encoder.safetensors", "an explicit --text-encoder is kept");
  require(opts.vae == "/models/elsewhere.safetensors", "--vae takes a path");
  require(!opts.distilled, "--distilled off switches the schedule to the base weights' shift");
}

// Every spelling the shared parser accepts elsewhere, so a flag does not mean one thing here and
// another there.
void test_the_boolean_spellings() {
  for (const char* yes : {"distilled=on", "distilled=true", "distilled=1"})
    require(resolve({yes}).distilled, std::string(yes) + " turns it on");
  for (const char* no : {"distilled=off", "distilled=false", "distilled=0"})
    require(!resolve({no}).distilled, std::string(no) + " turns it off");
}

// The official eight-step ladder a distilled Qwen-Image/Krea checkpoint ships, which no formula
// over the token count reproduces -- which is the whole reason the option exists.
constexpr const char* k_turbo_ladder =
    "knots=1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0";

void test_an_explicit_ladder_is_the_schedule() {
  const krea2::Options opts = resolve({k_turbo_ladder});
  require(opts.knots.size() == 9, "every sigma is kept, got " + std::to_string(opts.knots.size()));
  require(opts.steps == 8, "the ladder says how many steps there are, got " + std::to_string(opts.steps));
  require(opts.knots.front() == 1.f && opts.knots.back() == 0.f, "it runs from one down to zero");
  require(opts.knots[6] > 0.70f && opts.knots[6] < 0.71f, "the values are the ones given, not resampled");

  // A step count given alongside it would only disagree with it.
  engine::Options base;
  base.steps = 40;
  require(resolve({k_turbo_ladder}, base).steps == 8, "the ladder wins over an explicit --steps");
}

void test_what_is_refused() {
  // Too short, not decreasing, repeated, out of range, not a number, and -- the one that would
  // otherwise render a half-denoised image -- a ladder that stops above zero.
  for (const char* bad : {"knots=0.5", "knots=0.2,0.8,0", "knots=1.0,1.0,0", "knots=2.0,0.5,0",
                          "knots=1.0,abc,0", "knots=0.9,0.5"}) {
    const std::string message = refusal({bad});
    require(!message.empty(), std::string(bad) + " is refused");
    require(message.find("knots") != std::string::npos,
            std::string(bad) + " is refused by name, got \"" + message + "\"");
  }

  const std::string unknown = refusal({"step-cache=reuse"});
  require(unknown.find("step-cache") != std::string::npos,
          "an option this family does not read is refused by name, got \"" + unknown + "\"");
  const std::string bad_bool = refusal({"distilled=maybe"});
  require(bad_bool.find("on or off") != std::string::npos,
          "--distilled says what it wanted, got \"" + bad_bool + "\"");
  const std::string empty_vae = refusal({"vae="});
  require(empty_vae.find("vae") != std::string::npos,
          "an empty --vae is refused rather than silently clearing the default, got \"" + empty_vae + "\"");

  // A mask says which part of a picture to repaint, so without one to repaint it means nothing.
  // Accepting it and painting the whole frame would be the worst of the three answers.
  engine::Options masked{};
  masked.mask.path = "m.png";
  const std::string lone_mask = check::error_of([&] { (void)krea2::resolve(masked); });
  require(lone_mask.find("mask") != std::string::npos && lone_mask.find("canvas") != std::string::npos,
          "--mask without --canvas names both, got \"" + lone_mask + "\"");
}

void test_how_references_reach_the_blocks() {
  require(!resolve({}).ref_kv_cache,
          "references ride in the sequence unless asked otherwise, which is the reference's default");
  require(resolve({"ref-kv-cache=on"}).ref_kv_cache, "--ref-kv-cache on caches them instead");
  require(!resolve({"ref-kv-cache=off"}).ref_kv_cache, "--ref-kv-cache off says so explicitly");
  const std::string bad = refusal({"ref-kv-cache=cached"});
  require(bad.find("on or off") != std::string::npos,
          "--ref-kv-cache says what it wanted, got \"" + bad + "\"");

  require(resolve({}).ref_megapixels == krea2::k_default_ref_megapixels,
          "an unset --ref-megapixels matches what the adapters were trained under");
  require(resolve({"ref-megapixels=2.3"}).ref_megapixels == 2.3,
          "--ref-megapixels lifts the cap a canvas needs to share a grid with its reference");
  for (const char* bad_mp : {"ref-megapixels=0", "ref-megapixels=-1", "ref-megapixels=17", "ref-megapixels=x"})
    require(refusal({bad_mp}).find("ref-megapixels") != std::string::npos,
            std::string(bad_mp) + " is refused by name");

  require(resolve({}).ref_boost == 1.0f && resolve({}).ref_boost_a == 1.0f,
          "unset, the references count for what they were trained to count for");
  require(resolve({"ref-boost=2.5"}).ref_boost == 2.5f, "--ref-boost weights the subject");
  require(resolve({"ref-boost=2.5"}).ref_boost_a == 1.0f, "and leaves the scene where it was");
  require(resolve({"ref-boost-a=0.4"}).ref_boost_a == 0.4f, "--ref-boost-a weights the scene");
  // Zero is a reference the image cannot see, which is worth being able to ask for.
  require(resolve({"ref-boost=0"}).ref_boost == 0.0f, "a weight of zero is a weight, not an unset flag");
  for (const char* bad_w : {"ref-boost=-1", "ref-boost=1001", "ref-boost=x", "ref-boost-a=-0.5"})
    require(refusal({bad_w}).find("ref-boost") != std::string::npos,
            std::string(bad_w) + " is refused by name");

  require(resolve({}).ref_place == tela::krea2::Place::aligned &&
              resolve({}).ref_place_a == tela::krea2::Place::aligned,
          "unset, every reference sits where the adapters were trained to find it");
  require(resolve({"ref-place=beside"}).ref_place == tela::krea2::Place::beside,
          "--ref-place moves the subject off the target's grid");
  require(resolve({"ref-place=beside"}).ref_place_a == tela::krea2::Place::aligned,
          "and leaves the scene aligned");
  require(resolve({"ref-place-a=bag"}).ref_place_a == tela::krea2::Place::bag,
          "--ref-place-a discards the scene's own layout");
  for (const char* bad_p : {"ref-place=left", "ref-place=", "ref-place-a=ALIGNED"})
    require(refusal({bad_p}).find("ref-place") != std::string::npos,
            std::string(bad_p) + " is refused by name");
}

}

int main() {
  return check::run("krea2_options", [] {
    test_defaults_come_from_the_turbo_checkpoint();
    test_an_explicit_value_wins();
    test_the_boolean_spellings();
    test_an_explicit_ladder_is_the_schedule();
    test_what_is_refused();
  test_how_references_reach_the_blocks();
  });
}

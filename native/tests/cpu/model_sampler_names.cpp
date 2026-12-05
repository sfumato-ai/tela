#include "check.h"
#include "core/parse.h"
#include "models/h3/dit.h"

using namespace h3::model;

int main() {
  return check::run("model_sampler_names", [] {
    check::require(h3::parse::named("sampler", "lcm", sampler_names) == Sampler::lcm, "sampler_names does not parse \"lcm\" as Sampler::lcm");
    check::require(h3::parse::name_of(sampler_names, Sampler::lcm) == "lcm", "sampler_names does not print Sampler::lcm as \"lcm\"");
    check::require(h3::parse::named("sampler", "euler", sampler_names) == Sampler::euler, "sampler_names does not parse \"euler\" as Sampler::euler");
    check::require(h3::parse::name_of(sampler_names, Sampler::euler) == "euler", "sampler_names does not print Sampler::euler as \"euler\"");
    check::require(h3::parse::named("sampler", "piflow", sampler_names) == Sampler::piflow, "sampler_names does not parse \"piflow\" as Sampler::piflow");
    check::require(h3::parse::name_of(sampler_names, Sampler::piflow) == "piflow", "sampler_names does not print Sampler::piflow as \"piflow\"");
    const std::string refused = check::error_of([] { h3::parse::named("sampler", "heun", sampler_names); });
    check::require(refused.find("heun") != std::string::npos && refused.find("lcm") != std::string::npos,
                   "an unknown sampler must throw naming it and the samplers there are; it said: '" + refused + "'");
    check::require(!check::error_of([] { h3::parse::named("sampler", "", sampler_names); }).empty(), "an empty sampler must throw");

    check::require(noise_count(Sampler::lcm, 6) == 5, "noise_count(lcm, 6) != 5");
    check::require(noise_count(Sampler::lcm, 1) == 0, "noise_count(lcm, 1) != 0");
    check::require(!check::error_of([] { noise_count(Sampler::lcm, 0); }).empty(), "noise_count(lcm, 0) must throw");
  });
}

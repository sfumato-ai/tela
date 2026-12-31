#pragma once

#include "engine/options.h"
#include "engine/pipeline_types.h"

namespace tela::models::magi2 {

engine::Family family();
engine::RefModSummary build_refmod(const engine::RefModBuild& req);

}  // namespace tela::models::magi2

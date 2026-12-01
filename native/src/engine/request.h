#pragma once

#include "models/dit/model.h"

#include <filesystem>

namespace h3::engine {

model::Request read_request(const std::filesystem::path& file);
void write_request(const model::Request& request, const std::filesystem::path& file);

}

#pragma once

#include "engine/media.h"

#include <filesystem>
#include <memory>

namespace tela::nvenc {

struct Api;

bool is_available(const Api* api = nullptr) noexcept;

std::unique_ptr<engine::FrameSink> make_video_sink(std::filesystem::path output_path,
                                                   engine::VideoWriterOptions opts = {},
                                                   int device = 0,
                                                   const Api* api = nullptr);

}

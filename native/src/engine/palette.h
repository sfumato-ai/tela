#pragma once

#include <string_view>

namespace tela::engine::palette {

inline constexpr std::string_view smoke700 = "\x1b[38;2;57;52;49m";
inline constexpr std::string_view smoke600 = "\x1b[38;2;89;84;80m";
inline constexpr std::string_view smoke500 = "\x1b[38;2;132;127;122m";
inline constexpr std::string_view smoke400 = "\x1b[38;2;163;157;152m";
inline constexpr std::string_view smoke300 = "\x1b[38;2;200;195;189m";
inline constexpr std::string_view bone100 = "\x1b[38;2;244;239;231m";
inline constexpr std::string_view bone_bold = "\x1b[1;38;2;244;239;231m";
inline constexpr std::string_view reset = "\x1b[0m";
inline constexpr std::string_view sfumato_mark =
    "\x1b[38;2;132;127;122m\xe2\x96\x91"
    "\x1b[38;2;163;157;152m\xe2\x96\x92"
    "\x1b[38;2;200;195;189m\xe2\x96\x93"
    "\x1b[38;2;244;239;231m\xe2\x96\x88\x1b[0m";

}

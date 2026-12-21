# Converts a SPIR-V binary into a C++20 header defining k_<NAME>_spv[].
# Usage: cmake -DIN=<file.spv> -DOUT=<file.h> -DNAME=<symbol> -P embed_spirv.cmake

if(NOT DEFINED IN OR NOT DEFINED OUT OR NOT DEFINED NAME)
  message(FATAL_ERROR "embed_spirv.cmake requires -DIN, -DOUT, -DNAME")
endif()

file(READ "${IN}" _hex HEX)
string(LENGTH "${_hex}" _hex_len)
math(EXPR _rem "${_hex_len} % 8")
if(NOT _rem EQUAL 0)
  message(FATAL_ERROR "SPIR-V binary '${IN}' size is not a multiple of 4 bytes")
endif()
math(EXPR _words "${_hex_len} / 8")

set(_lines "")
set(_col 0)
set(_idx 0)
while(_idx LESS _hex_len)
  string(SUBSTRING "${_hex}" ${_idx} 2 _b0)
  math(EXPR _p1 "${_idx} + 2")
  string(SUBSTRING "${_hex}" ${_p1} 2 _b1)
  math(EXPR _p2 "${_idx} + 4")
  string(SUBSTRING "${_hex}" ${_p2} 2 _b2)
  math(EXPR _p3 "${_idx} + 6")
  string(SUBSTRING "${_hex}" ${_p3} 2 _b3)
  string(APPEND _lines "0x${_b3}${_b2}${_b1}${_b0}u,")
  math(EXPR _col "${_col} + 1")
  if(_col EQUAL 8)
    string(APPEND _lines "\n  ")
    set(_col 0)
  else()
    string(APPEND _lines " ")
  endif()
  math(EXPR _idx "${_idx} + 8")
endwhile()

set(_content
"#pragma once

#include <cstdint>

namespace tela::vk_shaders {

alignas(4) inline constexpr std::uint32_t k_${NAME}_spv[${_words}] = {
  ${_lines}
};

}
")
file(WRITE "${OUT}" "${_content}")

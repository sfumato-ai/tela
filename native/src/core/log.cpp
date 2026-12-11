#include "core/log.h"

#include <cstdio>
#include <string>

namespace tela {

void log(std::string_view word, std::string_view fields) {

  std::string line(word);
  if (!fields.empty()) {
    line += ' ';
    line += fields;
  }
  line += '\n';
  std::fwrite(line.data(), 1, line.size(), stderr);
}

}

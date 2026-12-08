#include "core/os.h"

#ifdef _WIN32
#  include <io.h>
#else
#  include <unistd.h>
#endif

namespace h3::os {

bool is_tty(int fd) noexcept {
  if (fd < 0) return false;
#ifdef _WIN32
  return ::_isatty(fd) != 0;
#else
  return ::isatty(fd) != 0;
#endif
}

}

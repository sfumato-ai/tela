#include "cli.h"
#include "core/os.h"
#include "doctor.h"
#include "h3/engine.h"
#include "preview.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  h3::os::init_console_utf8();
  h3::cli::install_cli_signal_handlers();
  try {
    const std::vector<std::string> args = h3::os::command_line_args(argc, argv);
    if (args.size() < 2) h3::cli::usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
    const std::string& cmd = args[1];
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela %s (abi v%u)\n", H3_VERSION, h3_abi_version());
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela %s (abi v%u)\n%s\n", H3_VERSION, h3_abi_version(), h3::cli::usage_text().c_str());
      return 0;
    }
    const std::vector<std::string> rest(args.begin() + 2, args.end());
    if (cmd == "render") return h3::cli::render::run(rest);
    if (cmd == "refmod") return h3::cli::refmod::run(rest);
    if (cmd == "serve") return h3::cli::http::run(rest);
    if (cmd == "doctor") return h3::cli::doctor::run(rest);
    if (cmd == "quantize") return h3::cli::quantize::run(rest);
    h3::cli::usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}

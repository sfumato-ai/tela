#include "cli.h"
#include "core/os.h"
#include "doctor.h"
#include "tela/engine.h"
#include "preview.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  tela::os::init_console_utf8();
  tela::cli::install_cli_signal_handlers();
  try {
    const std::vector<std::string> args = tela::os::command_line_args(argc, argv);
    if (args.size() < 2) tela::cli::usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
    const std::string& cmd = args[1];
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela %s (abi v%u)\n", TELA_VERSION, tela_abi_version());
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela %s (abi v%u)\n%s\n", TELA_VERSION, tela_abi_version(), tela::cli::usage_text().c_str());
      return 0;
    }
    const std::vector<std::string> rest(args.begin() + 2, args.end());
    if (cmd == "render") return tela::cli::render::run(rest);
    if (cmd == "refmod") return tela::cli::refmod::run(rest);
    if (cmd == "serve") return tela::cli::http::run(rest);
    if (cmd == "doctor") return tela::cli::doctor::run(rest);
    if (cmd == "quantize") return tela::cli::quantize::run(rest);
    tela::cli::usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}

#include "check.h"
#include "core/check.h"

#include <cstdio>
#include <string>

namespace {

using check::require;

void check_oom_table_with_other_processes() {
  h3::GpuVramSnapshot snap;
  snap.device = 0;
  snap.name = "RTX 3090";
  snap.used_mib = 23873;
  snap.free_mib = 703;
  snap.total_mib = 24576;
  snap.processes = {
      {3524001, 20696, "seppia serve"},
      {3524786, 3092, "fast-embeddinggemma serve"},
      {1542, 9, "Xorg"},
  };
  const std::string msg = h3::format_oom(snap, "preflight", 999999);
  require(msg.find("GPU 0 (RTX 3090) out of memory: 0.7 / 24.0 GiB free (23.3 GiB used) [preflight]") != std::string::npos,
          "header mismatch: " + msg);
  require(msg.find("PID") != std::string::npos && msg.find("VRAM") != std::string::npos && msg.find("PROCESS") != std::string::npos,
          "table columns missing: " + msg);
  require(msg.find("3524001") != std::string::npos && msg.find("20,696 MiB") != std::string::npos &&
              msg.find("seppia serve") != std::string::npos,
          "top process row missing: " + msg);
  require(msg.find("3524786") != std::string::npos && msg.find("3,092 MiB") != std::string::npos,
          "second process row missing: " + msg);
  require(msg.find("3524001") < msg.find("3524786"), "process order mismatch");
  require(msg.find("kill 3524001") != std::string::npos || msg.find("taskkill /PID 3524001 /F") != std::string::npos,
          "actionable kill hint missing: " + msg);
}

void check_oom_table_self_only() {
  h3::GpuVramSnapshot snap;
  snap.device = 1;
  snap.name = "RTX PRO 6000";
  snap.used_mib = 94000;
  snap.free_mib = 2000;
  snap.total_mib = 96000;
  snap.processes = {{4242, 94000, "tela render"}};
  const std::string msg = h3::format_oom(snap, "cudaMalloc", 4242);
  require(msg.find("tela render (this process)") != std::string::npos, "self tag missing: " + msg);
  require(msg.find("lower --vram-budget") != std::string::npos, "self-OOM budget hint missing: " + msg);
}

void check_oom_no_smi_fallback() {
  h3::GpuVramSnapshot snap;
  snap.device = 0;
  const std::string msg = h3::format_oom(snap, "cudaSetDevice", 100);
  require(msg == "GPU 0 out of memory [cudaSetDevice]", "fallback mismatch: " + msg);
}

}

int main() {
  return check::run("core_oom_report", [] {
    check_oom_table_with_other_processes();
    check_oom_table_self_only();
    check_oom_no_smi_fallback();
  });
}

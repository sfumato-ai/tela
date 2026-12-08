#include "check.h"
#include "core/check.h"
#include "core/os.h"

#include <filesystem>
#include <fstream>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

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

void check_preflight_oom_wddm_unaccounted() {
  h3::GpuVramSnapshot wddm_busy;
  wddm_busy.total_mib = 16303;
  wddm_busy.used_mib = 12800;
  wddm_busy.free_mib = 3503;
  wddm_busy.processes = {{9001, 0, "python.exe"}};
  require(h3::is_preflight_oom(wddm_busy, 4096, 4242),
          "WDDM N/A per-process VRAM must still fail fast when external usage leaves < 4 GiB free");

  h3::GpuVramSnapshot empty_4gb;
  empty_4gb.total_mib = 4096;
  empty_4gb.used_mib = 200;
  empty_4gb.free_mib = 3896;
  require(!h3::is_preflight_oom(empty_4gb, 4096, 4242),
          "idle 4 GiB GPU must not false-positive preflight OOM");

  h3::GpuVramSnapshot self_held;
  self_held.total_mib = 8192;
  self_held.used_mib = 5200;
  self_held.free_mib = 2992;
  self_held.processes = {{4242, 5000, "tela"}};
  require(!h3::is_preflight_oom(self_held, 4096, 4242),
          "VRAM held by this process must not trigger external-process preflight OOM");

  h3::GpuVramSnapshot exact_min;
  exact_min.total_mib = 16384;
  exact_min.used_mib = 12288;
  exact_min.free_mib = 4096;
  exact_min.processes = {{9001, 0, "dwm.exe"}};
  require(!h3::is_preflight_oom(exact_min, 4096, 4242),
          "free_mib == min_free_mib must not false-positive preflight OOM");

  h3::GpuVramSnapshot unknown_total;
  unknown_total.total_mib = 0;
  unknown_total.free_mib = 0;
  require(!h3::is_preflight_oom(unknown_total, 4096, 4242),
          "total_mib == 0 must not false-positive preflight OOM");
}

void check_nvidia_smi_csv_parser_fixtures() {
#ifndef _WIN32
  check::ScratchDir scratch("oom_smi_csv");
  const std::filesystem::path fake_smi = scratch.dir / "nvidia-smi";
  {
    std::ofstream out(fake_smi);
    out << "#!/bin/sh\n"
        << "case \"$*\" in\n"
        << "  *--query-gpu=*)\n"
        << "    printf 'malformed,line\\n'\n"
        << "    printf '99, 00000000:FF:00.0, GPU-fake-uuid, NVIDIA GeForce RTX 4070, 11800, 480, 12288\\n'\n"
        << "    ;;\n"
        << "  *--query-compute-apps=*)\n"
        << "    printf 'bad_row\\n'\n"
        << "    printf 'GPU-fake-uuid, 7777, /usr/bin/python.exe, [N/A]\\n'\n"
        << "    printf 'GPU-fake-uuid, 8888, /usr/bin/blender, 0\\n'\n"
        << "    printf 'GPU-fake-uuid, 9999, /usr/bin/worker, 10240\\n'\n"
        << "    ;;\n"
        << "esac\n";
  }
  ::chmod(fake_smi.c_str(), 0755);
  const std::string prev_path = h3::os::env_var("PATH");
  check::EnvGuard path_guard("PATH", scratch.dir.string() + ":" + prev_path);
  check::EnvGuard vis_guard("CUDA_VISIBLE_DEVICES", "");

  const std::string msg = h3::oom_message(99, "wddm_csv");
  require(msg.find("RTX 4070") != std::string::npos, "CSV parser extracted GPU name: " + msg);
  require(msg.find("10,240 MiB") != std::string::npos && msg.find("worker") != std::string::npos,
          "CSV parser extracted numeric process MiB: " + msg);
  require(msg.find("7777") != std::string::npos && msg.find("python.exe") != std::string::npos,
          "CSV parser tolerated WDDM [N/A] VRAM row: " + msg);
#endif
}

}

int main() {
  return check::run("core_oom_report", [] {
    check_oom_table_with_other_processes();
    check_oom_table_self_only();
    check_oom_no_smi_fallback();
    check_preflight_oom_wddm_unaccounted();
    check_nvidia_smi_csv_parser_fixtures();
  });
}

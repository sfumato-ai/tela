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
using h3::parse::is_valid_utf8;

void check_short_process_name_utf8_and_gbk() {
  static_assert(noexcept(h3::short_process_name(std::string_view{})));

  const std::string gbk_wechat = h3::short_process_name("D:\\\xC8\xED\xBC\xFE\\WeChat.exe");
  require(gbk_wechat == "WeChat.exe" && is_valid_utf8(gbk_wechat),
          "GBK parent dir path yields clean basename: " + gbk_wechat);

  const std::string gbk_trail_dir = h3::short_process_name("C:\\\x8B\x5C\\app.exe");
  require(gbk_trail_dir == "app.exe" && is_valid_utf8(gbk_trail_dir),
          "GBK 0x5C trail byte in parent dir yields app.exe: " + gbk_trail_dir);

  const std::string gbk_trail_file = h3::short_process_name("C:\\dir\\\x8B\x5C.exe");
  require(!gbk_trail_file.empty() && gbk_trail_file.ends_with(".exe") && is_valid_utf8(gbk_trail_file),
          "GBK 0x5C trail byte in filename produces valid UTF-8: " + gbk_trail_file);

  const std::string bad_utf8 = h3::short_process_name("\xFF\xFE/foo/\x80\x81.exe");
  require(!bad_utf8.empty() && bad_utf8.ends_with(".exe") && is_valid_utf8(bad_utf8),
          "invalid UTF-8 bytes replaced cleanly without throwing: " + bad_utf8);

  const std::string utf8_cjk = h3::short_process_name("E:\\\xE8\xBD\xAF\xE4\xBB\xB6\\\xE5\xBA\x94\xE7\x94\xA8.exe");
  require(utf8_cjk == "\xE5\xBA\x94\xE7\x94\xA8.exe" && is_valid_utf8(utf8_cjk),
          "valid UTF-8 CJK basename preserved: " + utf8_cjk);

  require(h3::short_process_name("C:\\Windows\\System32\\dwm.exe") == "dwm.exe", "Windows path basename");
  require(h3::short_process_name("/usr/local/bin/python3") == "python3", "POSIX path basename");
  require(h3::short_process_name("  tela.exe \r\n") == "tela.exe", "trimmed bare filename");
  require(h3::short_process_name("") == "?", "empty path returns ?");
  require(h3::short_process_name("   \t\r\n") == "?", "whitespace-only path returns ?");

  h3::GpuVramSnapshot snap;
  snap.device = 0;
  snap.name = "RTX 4090";
  snap.used_mib = 20000;
  snap.free_mib = 4576;
  snap.total_mib = 24576;
  snap.processes = {
      {1001, 2048, gbk_wechat},
      {1002, 1024, gbk_trail_file},
      {1003, 512, bad_utf8},
  };
  const std::string msg = h3::format_oom(snap, "preflight", 999999);
  require(is_valid_utf8(msg), "format_oom with GBK-derived process names is valid UTF-8");
  require(msg.find("WeChat.exe") != std::string::npos, "format_oom includes GBK-derived WeChat.exe");
}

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
  const std::filesystem::path apps_called = scratch.dir / "apps_called";
  {
    std::ofstream out(fake_smi);
    out << "#!/bin/sh\n"
        << "case \"$*\" in\n"
        << "  *--query-gpu=*)\n"
        << "    printf 'malformed,line\\n'\n"
        << "    printf '99, 00000000:FF:00.0, GPU-fake-uuid, NVIDIA GeForce RTX 4070, 11800, 480, 12288\\n'\n"
        << "    printf '98, 00000000:FE:00.0, GPU-healthy-uuid, NVIDIA GeForce RTX 4090, 1024, 23552, 24576\\n'\n"
        << "    ;;\n"
        << "  *--query-compute-apps=*)\n"
        << "    printf 'called\\n' > '" << apps_called.string() << "'\n"
        << "    printf 'bad_row\\n'\n"
        << "    printf 'GPU-fake-uuid, 7777, /usr/bin/python.exe, [N/A]\\n'\n"
        << "    printf 'GPU-fake-uuid, 8888, D:\\\\\\310\\355\\274\\376\\\\WeChat.exe, 0\\n'\n"
        << "    printf 'GPU-fake-uuid, 9999, /usr/bin/worker, 10240\\n'\n"
        << "    ;;\n"
        << "esac\n";
  }
  ::chmod(fake_smi.c_str(), 0755);
  const std::string prev_path = h3::os::env_var("PATH");
  check::EnvGuard path_guard("PATH", scratch.dir.string() + ":" + prev_path);
  check::EnvGuard vis_guard("CUDA_VISIBLE_DEVICES", "");

  h3::require_free_vram(98, 4096);
  require(!std::filesystem::exists(apps_called),
          "require_free_vram skips --query-compute-apps when GPU has sufficient free VRAM");

  const std::string msg = h3::oom_message(99, "wddm_csv");
  require(is_valid_utf8(msg), "oom_message output is valid UTF-8 even with raw GBK process paths");
  require(msg.find("RTX 4070") != std::string::npos, "CSV parser extracted GPU name: " + msg);
  require(msg.find("10,240 MiB") != std::string::npos && msg.find("worker") != std::string::npos,
          "CSV parser extracted numeric process MiB: " + msg);
  require(msg.find("7777") != std::string::npos && msg.find("python.exe") != std::string::npos,
          "CSV parser tolerated WDDM [N/A] VRAM row: " + msg);
  require(msg.find("8888") != std::string::npos && msg.find("WeChat.exe") != std::string::npos,
          "CSV parser tolerated raw GBK path in process_name: " + msg);
#endif
}

}

int main() {
  return check::run("core_oom_report", [] {
    check_short_process_name_utf8_and_gbk();
    check_oom_table_with_other_processes();
    check_oom_table_self_only();
    check_oom_no_smi_fallback();
    check_preflight_oom_wddm_unaccounted();
    check_nvidia_smi_csv_parser_fixtures();
  });
}

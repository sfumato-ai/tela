#include "check.h"
#include "core/os.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

namespace {

namespace fs = std::filesystem;
namespace os = tela::os;
using check::require;

constexpr std::size_t GiB = std::size_t(1) << 30;
constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();

void write_text(const fs::path& p, const std::string& content) {
  fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out << content;
  require(static_cast<bool>(out), "write synthetic cgroup file: " + p.string());
}

void test_cgroup_v2_parser() {
  const check::ScratchDir tmp("cgroup_mem_v2");
  const fs::path root = tmp.dir / "cg2";
  const fs::path proc_cg = tmp.dir / "proc_cg2";
  write_text(proc_cg, "0::/kubepods/burstable/pod1\n");
  write_text(root / "kubepods" / "memory.max", std::to_string(64 * GiB) + "\n");
  write_text(root / "kubepods" / "memory.current", std::to_string(10 * GiB) + "\n");
  write_text(root / "kubepods" / "burstable" / "pod1" / "memory.max", std::to_string(24 * GiB) + "\n");
  write_text(root / "kubepods" / "burstable" / "pod1" / "memory.current", std::to_string(6 * GiB) + "\n");
  write_text(root / "kubepods" / "burstable" / "pod1" / "memory.stat",
             "anon 4294967296\ninactive_file " + std::to_string(2 * GiB) + "\n");

  const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, root);
  require(cap.limit == 24 * GiB, "cgroup v2 parses 24 GiB memory.max");
  require(cap.available == 20 * GiB, "cgroup v2 computes (24 - 6 + 2) = 20 GiB available");

  const fs::path root_u = tmp.dir / "cg2_unlimited";
  const fs::path proc_u = tmp.dir / "proc_cg2_unlimited";
  write_text(proc_u, "0::/open\n");
  write_text(root_u / "memory.max", "max\n");
  write_text(root_u / "open" / "memory.max", "max\n");
  const os::detail::CgroupMemCap uncapped = os::detail::read_cgroup_v2_mem_at(proc_u, root_u);
  require(uncapped.limit == k_max && uncapped.available == k_max, "cgroup v2 max sentinel ignored");
}

void test_cgroup_v1_parser() {
  const check::ScratchDir tmp("cgroup_mem_v1");

  {
    const fs::path root = tmp.dir / "cg1_combined";
    const fs::path proc_cg = tmp.dir / "proc_cg1_combined";
    write_text(proc_cg,
               "11:blkio:/kubepods/pod1\n"
               "4:cpu,memory:/kubepods/pod1\n"
               "2:cpuset:/kubepods/pod1\n");
    write_text(root / "memory" / "kubepods" / "memory.limit_in_bytes", std::to_string(48 * GiB) + "\n");
    write_text(root / "memory" / "kubepods" / "memory.usage_in_bytes", std::to_string(8 * GiB) + "\n");
    write_text(root / "memory" / "kubepods" / "pod1" / "memory.limit_in_bytes", std::to_string(24 * GiB) + "\n");
    write_text(root / "memory" / "kubepods" / "pod1" / "memory.usage_in_bytes", std::to_string(6 * GiB) + "\n");
    write_text(root / "memory" / "kubepods" / "pod1" / "memory.stat",
               "inactive_file " + std::to_string(1 * GiB) + "\ntotal_inactive_file " + std::to_string(2 * GiB) + "\n");

    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == 24 * GiB, "cgroup v1 comma-separated cpu,memory parses 24 GiB limit");
    require(cap.available == 20 * GiB, "cgroup v1 prefers total_inactive_file -> 20 GiB available");
  }

  {
    const fs::path root = tmp.dir / "cg1_fallback_root";
    const fs::path proc_cg = tmp.dir / "proc_cg1_fallback";
    write_text(proc_cg, "5:memory:/app\n");
    write_text(root / "app" / "memory.limit_in_bytes", std::to_string(16 * GiB) + "\n");
    write_text(root / "app" / "memory.usage_in_bytes", std::to_string(5 * GiB) + "\n");
    write_text(root / "app" / "memory.stat", "inactive_file " + std::to_string(1 * GiB) + "\n");

    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == 16 * GiB && cap.available == 12 * GiB,
            "cgroup v1 falls back to <cgroup_root>/<rel> and inactive_file");
  }

  {
    const fs::path root = tmp.dir / "cg1_sentinels";
    const fs::path proc_cg = tmp.dir / "proc_cg1_sentinels";
    write_text(proc_cg, "6:memory:/unlimited\n");
    write_text(root / "memory" / "unlimited" / "memory.limit_in_bytes", "9223372036854771712\n");
    write_text(root / "memory" / "unlimited" / "memory.usage_in_bytes", std::to_string(4 * GiB) + "\n");

    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == k_max && cap.available == k_max, "cgroup v1 9223372036854771712 sentinel ignored");

    write_text(root / "memory" / "unlimited" / "memory.limit_in_bytes", std::to_string(64 * GiB) + "\n");
    const os::detail::CgroupMemCap cap_ge_host = os::detail::read_cgroup_v1_mem_at(proc_cg, root, 64 * GiB);
    require(cap_ge_host.limit == k_max, "cgroup v1 limit >= host_total ignored");
  }

  {
    const fs::path root = tmp.dir / "cg1_substring_nomatch";
    const fs::path proc_cg = tmp.dir / "proc_cg1_nomatch";
    write_text(proc_cg, "7:memory_extra,cpu:/fake\n");
    write_text(root / "memory" / "fake" / "memory.limit_in_bytes", std::to_string(8 * GiB) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == k_max, "cgroup v1 requires exact memory controller token");
  }
}

}

int main() {
  return check::run("cgroup_mem", [] {
    test_cgroup_v2_parser();
    test_cgroup_v1_parser();
  });
}

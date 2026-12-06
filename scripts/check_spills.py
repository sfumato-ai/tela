#!/usr/bin/env python3
"""Law 4 Zero-Spill Gate (cuobjdump --dump-resource-usage + --dump-sass)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ARCH_RE = re.compile(r"^\s*arch\s*=\s*(sm_\w+)\s*$")
RES_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:\s*$")
RES_LINE_RE = re.compile(
    r"REG:(\d+).*?STACK:(\d+).*?SHARED:(\d+).*?LOCAL:(\d+)"
)
SASS_CODE_RE = re.compile(r"^\s*code for\s+(sm_\w+)\s*$")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
SASS_OP_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]+)")

COLD_ALLOWLIST_SUBSTRS = (
    "calibrate_",
    "hessian_",
    "gptq",
    "quantize_weight",
    "dequantize_weight",
    "quantize_residual_weight",
    "add_dequant_residual_weight",
    "quantize_res_err",
    "eval_weight_mse",
    "eval_act_mse",
    "quantize_w4",
    "pack_weight_scales",
    "unpack_weight_scales",
    "fold_smooth",
    "build_rope",
    "stream_read_f4",
    "stream_copy_f4",
    "fill_pattern_u32",
    "fill_bf16_small",
    "fill_f16_small",
    "fill_f32_const",
    "fill_identity_i32",
    "test_",
)

HOT_INCLUDE_SUBSTRS = (
    "h3::linear::",
    "h3::attn::",
    "h3::norm::",
    "h3::flash::",
    "h3::lora::",
    "h3::conv::",
    "h3::vae::",
    "h3::audio_vae::",
    "h3::text_encoder::",
    "h3::model::",
    "swiglu",
    "gemm",
    "quantize",
    "norm",
    "attend",
    "exact_sparse",
    "exact_dense",
    "spark",
    "snake",
    "lora",
    "cutlass",
)


@dataclass
class KernelSpill:
    file: str
    arch: str
    mangled: str
    name: str
    regs: int
    smem: int
    stack: int
    local: int
    stl: int
    ldl: int
    hot: bool
    allowlisted: bool

    @property
    def has_spill(self) -> bool:
        return self.stack > 0 or self.local > 0 or self.stl > 0 or self.ldl > 0


def find_tool(name: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/usr/local/cuda/bin", "/usr/bin"):
        cand = Path(prefix) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise FileNotFoundError(f"Required tool '{name}' not found in PATH or /usr/local/cuda/bin")


def discover_targets(paths: list[str], include_tests: bool) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
            continue
        for obj in sorted(p.rglob("*.cu.o")):
            posix = obj.as_posix()
            if not include_tests and ("/test_" in posix or "CMakeFiles/test_" in posix):
                continue
            rp = obj.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
    return out


def parse_resource_usage(text: str) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    res: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    arch = "unknown"
    cur_func: str | None = None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch = m.group(1)
            cur_func = None
            continue
        if m := RES_FUNC_RE.match(line):
            cur_func = m.group(1)
            continue
        if cur_func is not None:
            if m := RES_LINE_RE.search(line):
                regs, stack, smem, local = (int(m.group(i)) for i in range(1, 5))
                res[(arch, cur_func)] = (regs, smem, stack, local)
                cur_func = None
    return res


def parse_sass_spills(text: str) -> dict[tuple[str, str], tuple[int, int]]:
    counts: dict[tuple[str, str], list[int]] = {}
    arch = "unknown"
    cur_func: str | None = None
    for line in text.splitlines():
        if m := ARCH_RE.match(line):
            arch = m.group(1)
            cur_func = None
            continue
        if m := SASS_CODE_RE.match(line):
            arch = m.group(1)
            cur_func = None
            continue
        if m := SASS_FUNC_RE.match(line):
            cur_func = m.group(1)
            counts.setdefault((arch, cur_func), [0, 0])
            continue
        if cur_func is not None:
            if m := SASS_OP_RE.search(line):
                op = m.group(1)
                root = op.split(".", 1)[0]
                if root == "STL":
                    counts[(arch, cur_func)][0] += 1
                elif root == "LDL":
                    counts[(arch, cur_func)][1] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def inspect_file(cuobjdump: str, path: Path, base_dir: Path | None) -> list[dict]:
    rel = str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else path.name
    res_proc = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res_proc.returncode != 0 and not res_proc.stdout:
        return []
    res_map = parse_resource_usage(res_proc.stdout)
    sass_proc = subprocess.run(
        [cuobjdump, "--dump-sass", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    sass_map = parse_sass_spills(sass_proc.stdout) if sass_proc.stdout else {}
    keys = sorted(set(res_map.keys()) | set(sass_map.keys()))
    rows: list[dict] = []
    for arch, mangled in keys:
        regs, smem, stack, local = res_map.get((arch, mangled), (0, 0, 0, 0))
        stl, ldl = sass_map.get((arch, mangled), (0, 0))
        rows.append(
            {
                "file": rel,
                "arch": arch,
                "mangled": mangled,
                "regs": regs,
                "smem": smem,
                "stack": stack,
                "local": local,
                "stl": stl,
                "ldl": ldl,
            }
        )
    return rows


def demangle_batch(symbols: list[str]) -> dict[str, str]:
    unique = sorted(set(symbols))
    if not unique:
        return {}
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return {s: s for s in unique}
    proc = subprocess.run(
        [cppfilt],
        input="\n".join(unique) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {s: s for s in unique}
    out_lines = proc.stdout.splitlines()
    if len(out_lines) != len(unique):
        return {s: s for s in unique}
    return dict(zip(unique, out_lines))


def shorten_symbol(name: str) -> str:
    clean = name.replace("(anonymous namespace)::", "")
    clean = re.sub(r"_GLOBAL__N_[A-Za-z0-9_]+::", "", clean)
    depth = 0
    for i, ch in enumerate(clean):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif ch == "(" and depth == 0:
            clean = clean[:i]
            break
    clean = re.sub(r"^void\s+", "", clean.strip())
    return clean


def classify_kernel(demangled: str, file_label: str) -> tuple[bool, bool]:
    low = f"{demangled} {file_label}".lower()
    if any(tok in low for tok in COLD_ALLOWLIST_SUBSTRS):
        return False, True
    if any(tok in low for tok in HOT_INCLUDE_SUBSTRS):
        return True, False
    return True, False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Law 4 zero-spill gate: inspects cuobjdump resource usage and SASS STL/LDL across embedded SM arches."
    )
    parser.add_argument("paths", nargs="+", help=".cu.o files, binaries, or build directories to scan")
    parser.add_argument("--strict-hot", action="store_true", help="Exit 1 if any hot kernel spills")
    parser.add_argument("--strict-all", action="store_true", help="Exit 1 if any kernel (including cold) spills")
    parser.add_argument("--include-tests", action="store_true", help="Include test_*.cu.o when scanning build directories")
    parser.add_argument("--arch", action="append", default=[], help="Filter to specific arch (e.g. sm_89); repeatable")
    parser.add_argument("--filter", default="", help="Substring filter on demangled kernel name or file")
    parser.add_argument("--all", action="store_true", help="Print all inspected kernels, not just spilling ones")
    parser.add_argument("--json", dest="json_path", default="", help="Write JSON report to path")
    parser.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    parser.add_argument("--jobs", type=int, default=min(16, max(1, os.cpu_count() or 4)), help="Parallel workers")
    args = parser.parse_args(argv)

    cuobjdump = find_tool("cuobjdump", args.cuobjdump)
    targets = discover_targets(args.paths, args.include_tests)
    if not targets:
        print("check_spills: no CUDA objects or binaries found", file=sys.stderr)
        return 2

    base_dir = Path(args.paths[0]).resolve() if len(args.paths) == 1 and Path(args.paths[0]).is_dir() else None
    raw_rows: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(inspect_file, cuobjdump, t, base_dir) for t in targets]
        for fut in concurrent.futures.as_completed(futs):
            raw_rows.extend(fut.result())

    demangled = demangle_batch([r["mangled"] for r in raw_rows])
    arch_filter = set(args.arch)
    records: list[KernelSpill] = []
    for r in raw_rows:
        if arch_filter and r["arch"] not in arch_filter:
            continue
        full_name = demangled.get(r["mangled"], r["mangled"])
        short_name = shorten_symbol(full_name)
        if args.filter and args.filter.lower() not in f"{short_name} {r['file']}".lower():
            continue
        hot, allowlisted = classify_kernel(short_name, r["file"])
        records.append(
            KernelSpill(
                file=r["file"],
                arch=r["arch"],
                mangled=r["mangled"],
                name=short_name,
                regs=r["regs"],
                smem=r["smem"],
                stack=r["stack"],
                local=r["local"],
                stl=r["stl"],
                ldl=r["ldl"],
                hot=hot,
                allowlisted=allowlisted,
            )
        )

    records.sort(key=lambda k: (-(k.stack + k.local), -(k.stl + k.ldl), k.arch, k.name))
    spilling = [k for k in records if k.has_spill]
    hot_spills = [k for k in spilling if k.hot]
    cold_spills = [k for k in spilling if not k.hot]
    arches = sorted({k.arch for k in records})

    print(
        f"## Law 4 Zero-Spill Audit (`cuobjdump`) — {len(targets)} target(s), "
        f"{len(records)} kernel-arch entries ({', '.join(arches) or 'none'})\n"
    )
    shown = records if args.all else spilling
    if shown:
        print("| Status | Arch | Kernel | File | REGS | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |")
        print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for k in shown:
            if not k.has_spill:
                status = "PASS"
            elif k.hot:
                status = "FAIL(hot)"
            else:
                status = "ALLOWLIST(cold)"
            print(
                f"| {status} | `{k.arch}` | `{k.name}` | `{k.file}` | {k.regs} | {k.smem} | "
                f"**{k.stack}** | **{k.local}** | **{k.stl}** | **{k.ldl}** |"
            )
        print("")
    else:
        print("All inspected kernels compiled with `STACK:0 LOCAL:0 0 STL/LDL`.\n")

    print(
        f"Summary: **{len(hot_spills)}** hot spill(s), **{len(cold_spills)}** allowlisted cold spill(s), "
        f"**{len(records)}** total kernel-arch entries checked."
    )

    if args.json_path:
        payload = {
            "targets": len(targets),
            "arches": arches,
            "total_entries": len(records),
            "hot_spill_count": len(hot_spills),
            "cold_spill_count": len(cold_spills),
            "spills": [asdict(k) for k in spilling],
            "all": [asdict(k) for k in records] if args.all else None,
        }
        out_p = Path(args.json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.strict_all and spilling:
        return 1
    if args.strict_hot and hot_spills:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Static performance & correctness linter for tela (native/src/ + native/apps/).

Fails (exit 1) on any unannotated violation with zero file-level exemptions.
Justify genuine cold-path exceptions inline with `// perf-lint-ok: <reason>`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOTS = (ROOT / "native" / "src", ROOT / "native" / "apps", ROOT / "native" / "include")
HOT_DIRS = (
    "native/src/models/",
    "native/src/kernels/",
    "native/src/lora/",
    "native/src/plan/",
    "native/src/nn/",
)
PIN_DIRS = (
    "native/src/models/",
    "native/src/plan/",
    "native/src/lora/",
    "native/src/nn/",
    "native/src/core/pinned_uploader.",
)
DIT_PREFIXES = ("native/src/models/h3/dit", "native/src/models/common/", "native/src/nn/")
LAYER_BOUNDARY_DIRS = ("native/src/kernels/", "native/src/nn/")

ALLOW_RE = re.compile(r"//\s*(?:perf-lint-ok:\s*(.+)|perf-lint:\s*allow\s*\(([^)]+)\))")
INLINE_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/")
STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(
    r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree|cudaMallocAsync|cudaFreeAsync|cudaMallocManaged)\s*\("
)
RAW_HOST_PIN_RE = re.compile(r"\b(cudaHostAlloc|cudaMallocHost)\s*\(")
STATIC_DEV_MAILBOX_RE = re.compile(
    r"\bstatic\s+(?:"
    r"(?:void|char|int|unsigned|float|double|std::(?:byte|u?int\d+_t)|__nv_bfloat16|__half)\s*\*\s*(?:d_|dev_)\w*"
    r"|__device__\s+(?!__forceinline__|__noinline__)(?:volatile\s+)?[\w:]+\s+\w+\s*(?:=|;|\[)"
    r")"
)
STICKY_CUDA_ERR_RE = re.compile(r"(?:!=\s*cudaSuccess\b|\bcudaSuccess\s*!=)")
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\bstd::getenv\s*\(")
UNBOUNDED_PIN_RE = re.compile(r"(?:\bPinned(?:\s+\w+)?\s*\(|\bmake_unique\s*<\s*Pinned\s*>\s*\(|\bcudaHostRegister\s*\()")
FUSION_GATE_RE = re.compile(
    r"(?:\b(?:block|blk)\.branch\[\d+\]\.empty\s*\(|\b\w+_branch\.empty\s*\(|\b(?:fc1|fc2|target|w)\.branch\.empty\s*\(|\bcan_swiglu\s*\(|\bcan_fuse_\w+\s*=|\bcan_chunk_qkv\s*=\s*false)"
)
BRANCH_GATE_RE = re.compile(
    r"(?:\b(?:block|blk)\.branch\[\d+\]\.empty\s*\(|\b\w+_branch\.empty\s*\(|\b(?:fc1|fc2|target|w)\.branch\.empty\s*\()"
)
MAGIC_FRAME_RE = re.compile(r"\bguide_frames\s*>\s*([1-9]\d+)\b")
CODEC_EVICT_RE = re.compile(r"\b(?:impl_->(?:text|audio|video_enc)\.reset\s*\(\)|impl_->evict_video_enc\s*\(\))")
OPT_VEC_DATA_RE = re.compile(
    r"\b(?:slice_(?:video|audio)_window|std::memcpy|memcpy|cudaMemcpy(?:Async)?)\s*\([^;\n]*"
    r"\b(?:base|request)\.(noise_video|noise_audio|clean_video|clean_audio|mask_video|mask_audio"
    r"|step_noise_video(?:\[[^\]]+\])?|step_noise_audio(?:\[[^\]]+\])?)\.data\s*\(\)"
)
PIN_CALL_START_RE = re.compile(r"(?:\btry_pin|\bmake_unique\s*<\s*Pinned\s*>)\s*\(")
BAD_TRIM_GATE_RE = re.compile(r"direct_align_bytes\s*\(\s*\)\s*==\s*0[^\n]*trim_working_set")
ADVISE_DONTNEED_RE = re.compile(r"(?:\.|->)advise_dontneed\s*\(")
WIN32_NARROW_IO_RE = re.compile(r"(?:(?:\bstd::|(?<!\w)::)\s*fopen\s*\(|\b(?:std::filesystem|fs)::rename\s*\()")
LAYER_INCLUDE_LEAK_RE = re.compile(r'#\s*include\s*["<](?:models/|engine/|h3/engine\.h)')
MODEL_PRED_LEAK_RE = re.compile(
    r"\bis_(?:h3|qwen\w*|pih3|dit|vae|minimax|wan\w*|flux\w*|magi\w*|hunyuan\w*|ltx\w*)\s*\(",
    re.IGNORECASE,
)
MODEL_NAME_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"minimax|qwen\w*|pih3|pi_h3|ostris|bigvgan|vit3d|fl2va|ref2va|singularity|pika|taomate|"
    r"wan\d\w*|flux\w*|magi\w*|h3-act-scales|transformer_blocks|diffusion_model|refiner_blocks|"
    r"video_patch_proj|audio_patch_proj|adaln_t_table"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


def has_zero_headroom_pin(code: str) -> bool:
    for m in PIN_CALL_START_RE.finditer(code):
        i = m.end()
        depth = 1
        args: list[str] = []
        start = i
        while i < len(code) and depth > 0:
            ch = code[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(code[start:i].strip())
            elif ch == "," and depth == 1:
                args.append(code[start:i].strip())
                start = i + 1
            i += 1
        if depth != 0:
            continue
        if len(args) == 1 and args[0]:
            return True
        if len(args) >= 2 and re.fullmatch(r"0(?:u|ul|ull|l|ll)?", args[1], re.IGNORECASE):
            return True
    return False


def is_allowed(lines: list[str], idx: int) -> bool:
    for j in (idx, idx - 1):
        if 0 <= j < len(lines) and (m := ALLOW_RE.search(lines[j])) and any(g and g.strip() for g in m.groups()):
            return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    return any(any(t in lines[j] for t in tokens) for j in range(max(0, idx - window), min(len(lines), idx + window + 1)))


def has_sticky_clear(lines: list[str], idx: int) -> bool:
    for j in range(idx, min(len(lines), idx + 9)):
        if "cudaGetLastError" in lines[j]:
            return True
    for j in range(idx, min(len(lines), idx + 3)):
        if "CUDA_CHECK(" in lines[j] or "throw " in lines[j]:
            return True
    return False


def is_telemetry_reason(lines: list[str], idx: int) -> bool:
    return any(
        0 <= j < len(lines)
        and any(t in lines[j] for t in ("perf::state()", "_reason =", "short_seq ="))
        and (j == idx or not lines[j].rstrip().endswith(";"))
        for j in (idx, idx - 1, idx - 2)
    )


def scan_file(path: Path) -> list[Finding]:
    rel = path.relative_to(ROOT).as_posix()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[Finding] = []
    in_block = in_encode = False
    is_hot, is_dit, is_pin = rel.startswith(HOT_DIRS), rel.startswith(DIT_PREFIXES), rel.startswith(PIN_DIRS)
    is_layer_core = rel.startswith(LAYER_BOUNDARY_DIRS)
    is_codecs = rel == "native/src/models/h3/codecs.cpp"

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if in_block:
            in_block = "*/" not in s
            continue
        if s.startswith("/*"):
            in_block = "*/" not in s
            continue
        if not s or s.startswith("//"):
            continue
        no_comment = INLINE_BLOCK_COMMENT_RE.sub("", raw.split("//", 1)[0])
        code = STRING_RE.sub('""', no_comment)
        if not code.strip():
            continue

        if is_codecs:
            if re.match(r"^[\w:<>\s]+Codecs::encode_\w+\s*\(", code):
                in_encode = True
            elif re.match(r"^[\w:<>\s]+Codecs::(?!encode_)\w+\s*\(", code):
                in_encode = False

        if is_allowed(lines, idx):
            continue

        ln = idx + 1
        if is_layer_core:
            if m := LAYER_INCLUDE_LEAK_RE.search(no_comment):
                out.append(Finding(rel, ln, "layer-include-leak", f"forbidden upper-layer include '{m.group(0).strip()}' in kernels/nn"))
            if m := MODEL_PRED_LEAK_RE.search(no_comment):
                out.append(Finding(rel, ln, "model-leak-identifier", f"model-specific predicate '{m.group(0).strip()}' in kernels/nn"))
            elif m := MODEL_NAME_LEAK_RE.search(no_comment):
                out.append(Finding(rel, ln, "model-leak-identifier", f"model-specific identifier/key '{m.group(1)}' in kernels/nn"))
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if m := RAW_HOST_PIN_RE.search(code):
            out.append(Finding(rel, ln, "raw-host-pin", f"{m.group(1)}() bypasses core::Pinned budget/headroom"))
        if STATIC_DEV_MAILBOX_RE.search(code):
            out.append(Finding(rel, ln, "static-dev-mailbox", "static device pointer/global mailbox breaks multi-stream/graph safety"))
        if STICKY_CUDA_ERR_RE.search(code) and not has_sticky_clear(lines, idx):
            out.append(Finding(rel, ln, "sticky-cuda-error", "!= cudaSuccess without cudaGetLastError() within 8 lines leaks sticky CUDA error"))
        if is_hot:
            if m := HOT_SYNC_ALLOC_RE.search(code):
                out.append(Finding(rel, ln, "hot-path-sync-alloc", f"{m.group(1)}() in hot-path file"))
            if path.name != "blas.cpp" and LT_HEURISTIC_RE.search(code):
                out.append(Finding(rel, ln, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside blas.cpp"))
            if HOT_GETENV_RE.search(code):
                out.append(Finding(rel, ln, "hot-getenv", "uncached std::getenv() in hot kernel/model path"))
        if is_pin and UNBOUNDED_PIN_RE.search(code):
            ctor = "explicit Pinned(" in code or code.lstrip().startswith(("Pinned(", "explicit "))
            if not ctor and not has_nearby(lines, idx, ("host_mem_available_bytes", "host_mem_info", "try_pin"), 25):
                out.append(Finding(rel, ln, "unbounded-pin", "Pinned host alloc without host_mem_info()/host_mem_available_bytes() check"))
        if is_pin and has_zero_headroom_pin(code):
            out.append(Finding(rel, ln, "zero-headroom-pin", "try_pin/Pinned without explicit headroom (use os::host_pin_headroom_bytes())"))
        if BAD_TRIM_GATE_RE.search(code):
            out.append(Finding(rel, ln, "bad-trim-gate", "trim_working_set() gated on direct_align_bytes() == 0"))
        if (rel.startswith("native/src/models/") or rel.startswith("native/src/engine/")) and ADVISE_DONTNEED_RE.search(code):
            if not has_nearby(lines, idx, ("trim_working_set",), 3):
                out.append(Finding(rel, ln, "advise-without-trim", "advise_dontneed() without nearby os::trim_working_set()"))
        if rel != "native/src/core/os.cpp" and not rel.startswith("native/src/core/os/") and WIN32_NARROW_IO_RE.search(code):
            out.append(Finding(rel, ln, "win32-narrow-fopen-or-rename", "use os::open_file_write() / os::atomic_replace() instead of raw fopen/fs::rename"))
        if is_dit and FUSION_GATE_RE.search(code):
            nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
            if not (
                code.lstrip().startswith("bool can_swiglu(")
                or "bool has_branch(" in code
                or "lora::branch(" in raw
                or "lora::branch(" in nxt
                or "lora::branch_gate(" in raw
                or "lora::branch_gate(" in nxt
                or "needs_full_" in raw
                or is_telemetry_reason(lines, idx)
            ):
                if not has_nearby(lines, idx, ("perf::state()", "used_fused"), 12):
                    out.append(Finding(rel, ln, "silent-fusion-bypass", "fusion bypass without nearby perf::state() telemetry"))
                elif BRANCH_GATE_RE.search(code):
                    out.append(Finding(rel, ln, "branch-fusion-fallback", "branch LoRA disables fused kernel"))
        if m := MAGIC_FRAME_RE.search(code):
            out.append(Finding(rel, ln, "magic-eviction-heuristic", f"hardcoded guide_frames > {m.group(1)} threshold"))
        if is_codecs and in_encode and CODEC_EVICT_RE.search(code):
            out.append(Finding(rel, ln, "per-encode-eviction", "codec evicted inside encode stage"))
        if is_dit and (m := OPT_VEC_DATA_RE.search(code)):
            vec = m.group(1).split("[")[0]
            guard = re.compile(rf"\b{re.escape(vec)}\.(?:empty|size)\s*\(")
            if not any(guard.search(lines[j]) for j in range(max(0, idx - 15), idx + 1)):
                out.append(Finding(rel, ln, "unguarded-optional-data", f"{vec}.data() read without .empty()/.size() guard"))
    return out


def scan_tree() -> tuple[list[Finding], dict[str, int]]:
    counts = {
        "h3_dit_files": 0,
        "nn_files": 0,
        "kernel_files": 0,
        "common_files": 0,
        "hot_files": 0,
        "pin_files": 0,
        "codecs_files": 0,
    }
    findings: list[Finding] = []
    for root in SCAN_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("native/src/models/h3/dit"):
                counts["h3_dit_files"] += 1
            if rel.startswith("native/src/nn/"):
                counts["nn_files"] += 1
            if rel.startswith("native/src/kernels/"):
                counts["kernel_files"] += 1
            if rel.startswith("native/src/models/common/"):
                counts["common_files"] += 1
            if rel.startswith(HOT_DIRS):
                counts["hot_files"] += 1
            if rel.startswith(PIN_DIRS):
                counts["pin_files"] += 1
            if rel == "native/src/models/h3/codecs.cpp":
                counts["codecs_files"] += 1
            findings.extend(scan_file(path))
    return findings, counts


def print_findings(findings: list[Finding], header: str) -> None:
    print(f"{header}: {len(findings)} violation(s)")
    for rule, count in sorted(Counter(f.rule for f in findings).items()):
        print(f"  - {rule}: {count}")
    if findings:
        print("By file:")
        for fname, count in sorted(Counter(f.file for f in findings).items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {fname}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for tela")
    parser.add_argument("--report", action="store_true", help="Print full breakdown by rule & file and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any violation (default)")
    args = parser.parse_args(argv)
    findings, counts = scan_tree()
    missing = [k for k, v in counts.items() if v == 0]
    if missing:
        print(f"perf-lint SELF-CHECK FAILED: empty category counts: {missing} (counts={counts})", file=sys.stderr)
        return 1
    if args.report and not args.strict:
        print_findings(findings, "perf-lint report")
        return 0
    if findings:
        print_findings(findings, "perf-lint FAILED")
        print("\nFix the violation or justify cold-path usage with `// perf-lint-ok: <reason>`.")
        return 1
    print(f"perf-lint OK (0 violations; {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

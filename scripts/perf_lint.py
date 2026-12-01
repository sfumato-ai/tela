#!/usr/bin/env python3
"""Static performance & correctness linter for tela (native/src/).

Catches GPU syncs/allocs in hot paths, uncached cuBLASLt heuristics, hot-path
std::getenv, unbounded pinned RAM allocations, silent fusion bypasses, magic
eviction heuristics / per-encode codec evictions, and unguarded optional-vector
.data() traps. Stdlib-only, runs in <1s.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "native" / "src"
DEFAULT_BASELINE = Path(__file__).resolve().parent / "perf_lint_baseline.json"

ALLOW_RE = re.compile(r"//\s*(?:perf-lint:\s*allow\s*\(([^)]+)\)|perf-lint-ok:\s*(.+))")
STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')

HOT_DIRS = ("native/src/models/", "native/src/kernels/", "native/src/lora/", "native/src/plan/")
HOT_SYNC_EXCLUDES = {
    "native/src/kernels/linear/calibrate_int4.cu",  # offline one-time calibration
    "native/src/models/dit/weights.cpp",            # load-time weight staging
    "native/src/models/dit/weights_w4a4.cpp",       # load-time W4A4 staging
    "native/src/models/text/weights.cpp",           # load-time text weight staging
}

DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree)\s*\(")
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\bstd::getenv\s*\(")
UNBOUNDED_PIN_RE = re.compile(
    r"(?:\bPinned(?:\s+\w+)?\s*\(|\bmake_unique\s*<\s*Pinned\s*>\s*\(|\bcudaHostRegister\s*\()"
)

FUSION_GATE_RE = re.compile(
    r"(?:"
    r"\b(?:block|blk)\.branch\[\d+\]\.empty\s*\(\)"
    r"|\b\w+_branch\.empty\s*\(\)"
    r"|\bcan_swiglu\s*\("
    r"|\bcan_fuse_\w+\s*="
    r"|\bcan_chunk_qkv\s*=\s*false"
    r")"
)
BRANCH_GATE_RE = re.compile(r"(?:\b(?:block|blk)\.branch\[\d+\]\.empty\s*\(\)|\b\w+_branch\.empty\s*\(\))")
MAGIC_FRAME_RE = re.compile(r"\bguide_frames\s*>\s*([1-9]\d+)\b")
CODEC_EVICT_RE = re.compile(r"\b(?:impl_->(?:text|audio|video_enc)\.reset\s*\(\)|impl_->evict_video_enc\s*\(\))")
OPT_VEC_DATA_RE = re.compile(
    r"\b(?:slice_(?:video|audio)_window|std::memcpy|memcpy|cudaMemcpy(?:Async)?)\s*\([^;\n]*"
    r"\b(?:base|request)\.(noise_video|noise_audio|clean_video|clean_audio|mask_video|mask_audio"
    r"|step_noise_video(?:\[[^\]]+\])?|step_noise_audio(?:\[[^\]]+\])?)\.data\s*\(\)"
)


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    rule: str
    message: str
    code: str

    def key(self) -> tuple[str, str, str]:
        return (self.file, self.rule, self.code)


def normalize_code(line: str) -> str:
    return " ".join(line.split())


def strip_line_comment_and_strings(line: str) -> str:
    idx = line.find("//")
    no_comment = line if idx == -1 else line[:idx]
    return STRING_LIT_RE.sub('""', no_comment)


def is_allowed(lines: list[str], idx: int) -> bool:
    for j in (idx, idx - 1):
        if 0 <= j < len(lines):
            m = ALLOW_RE.search(lines[j])
            if m and ((m.group(1) and m.group(1).strip()) or (m.group(2) and m.group(2).strip())):
                return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    lo = max(0, idx - window)
    hi = min(len(lines), idx + window + 1)
    return any(any(tok in lines[j] for tok in tokens) for j in range(lo, hi))


def is_telemetry_reason_line(lines: list[str], idx: int) -> bool:
    for j in (idx, idx - 1, idx - 2):
        if 0 <= j < len(lines) and any(tok in lines[j] for tok in ("perf::state()", "_reason =", "short_seq =")):
            if j == idx or not lines[j].rstrip().endswith(";"):
                return True
    return False


def is_post_lora_call(lines: list[str], idx: int) -> bool:
    cur = lines[idx]
    nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
    return "lora::branch(" in cur or "lora::branch(" in nxt or "needs_full_" in cur


def scan_file(path: Path) -> list[Finding]:
    rel = path.relative_to(ROOT).as_posix()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    findings: list[Finding] = []
    in_block_comment = False
    is_hot_dir = rel.startswith(HOT_DIRS)
    is_hot_sync = is_hot_dir and rel not in HOT_SYNC_EXCLUDES
    is_dit = rel.startswith("native/src/models/dit/")
    is_codecs = rel == "native/src/engine/codecs.cpp"
    is_pin_checked = rel.startswith(("native/src/models/", "native/src/plan/", "native/src/lora/"))
    in_encode_fn = False

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_block_comment = True
            continue
        if stripped.startswith("//") or not stripped:
            continue

        code_only = strip_line_comment_and_strings(raw)
        if not code_only.strip():
            continue

        if is_codecs:
            if re.match(r"^[\w:<>\s]+Codecs::encode_\w+\s*\(", code_only):
                in_encode_fn = True
            elif re.match(r"^[\w:<>\s]+Codecs::(?!encode_)\w+\s*\(", code_only):
                in_encode_fn = False

        if is_allowed(lines, idx):
            continue

        norm = normalize_code(code_only)

        # 1a. Global device sync anywhere in native/src/
        if DEVICE_SYNC_RE.search(code_only):
            findings.append(
                Finding(rel, idx + 1, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams", norm)
            )

        # 1b. Stream sync / raw malloc / free in runtime hot-path files
        if is_hot_sync:
            m = HOT_SYNC_ALLOC_RE.search(code_only)
            if m:
                findings.append(
                    Finding(rel, idx + 1, "hot-path-sync-alloc", f"{m.group(1)}() inside hot-path file", norm)
                )

        # 1c. Uncached cuBLASLt heuristic outside blas.cpp, hot-path std::getenv, unbounded Pinned()
        if is_hot_dir:
            if path.name != "blas.cpp" and LT_HEURISTIC_RE.search(code_only):
                findings.append(
                    Finding(rel, idx + 1, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside blas.cpp", norm)
                )
            if HOT_GETENV_RE.search(code_only):
                findings.append(
                    Finding(rel, idx + 1, "hot-getenv", "uncached std::getenv() in hot kernel/model path", norm)
                )
        if is_pin_checked and UNBOUNDED_PIN_RE.search(code_only):
            is_ctor_decl = "explicit Pinned(" in code_only or "Pinned(" in code_only and code_only.lstrip().startswith(("Pinned(", "explicit "))
            if not is_ctor_decl and not has_nearby(lines, idx, ("host_mem_available_bytes", "try_pin"), window=25):
                findings.append(
                    Finding(rel, idx + 1, "unbounded-pin", "Pinned host allocation without host_mem_available_bytes() check", norm)
                )

        # 2. Fusion bypass checks in DiT
        if is_dit and FUSION_GATE_RE.search(code_only):
            is_fn_def = code_only.lstrip().startswith("bool can_swiglu(")
            if not is_fn_def and not is_post_lora_call(lines, idx) and not is_telemetry_reason_line(lines, idx):
                if not has_nearby(lines, idx, ("perf::state()", "used_fused"), window=12):
                    findings.append(
                        Finding(
                            rel,
                            idx + 1,
                            "silent-fusion-bypass",
                            "fusion bypass check without nearby perf::state() telemetry",
                            norm,
                        )
                    )
                elif BRANCH_GATE_RE.search(code_only):
                    findings.append(
                        Finding(
                            rel,
                            idx + 1,
                            "branch-fusion-fallback",
                            "branch LoRA check disables fused kernel (logged in telemetry, still unfused)",
                            norm,
                        )
                    )

        # 3. Hardcoded magic frame eviction thresholds & per-encode codec evictions
        m_magic = MAGIC_FRAME_RE.search(code_only)
        if m_magic:
            findings.append(
                Finding(
                    rel,
                    idx + 1,
                    "magic-eviction-heuristic",
                    f"hardcoded guide_frames > {m_magic.group(1)} threshold instead of memory-budget calculation",
                    norm,
                )
            )
        if is_codecs and in_encode_fn and CODEC_EVICT_RE.search(code_only):
            findings.append(
                Finding(
                    rel,
                    idx + 1,
                    "per-encode-eviction",
                    "codec evicted immediately inside encode stage (causes cold reload on next render)",
                    norm,
                )
            )

        # 4. Unguarded optional-vector .data() passed to slice / memcpy
        if is_dit:
            m_opt = OPT_VEC_DATA_RE.search(code_only)
            if m_opt:
                vec_name = m_opt.group(1).split("[")[0]
                ctx_lo = max(0, idx - 15)
                guarded = any(
                    re.search(rf"\b{re.escape(vec_name)}\.(?:empty|size)\s*\(", lines[j])
                    for j in range(ctx_lo, idx + 1)
                )
                if not guarded:
                    findings.append(
                        Finding(
                            rel,
                            idx + 1,
                            "unguarded-optional-data",
                            f"{vec_name}.data() read without .empty()/.size() guard",
                            norm,
                        )
                    )

    return findings


def scan_tree(src_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in sorted(src_root.rglob("*")):
        if path.suffix in {".cpp", ".cu", ".h", ".cuh"} and path.is_file():
            findings.extend(scan_file(path))
    return findings


def load_baseline(path: Path) -> Counter[tuple[str, str, str]]:
    if not path.exists():
        return Counter()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Counter((e["file"], e["rule"], e["code"]) for e in raw)


def save_baseline(path: Path, findings: list[Finding]) -> None:
    entries = [{"file": f.file, "rule": f.rule, "code": f.code} for f in findings]
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def filter_new(findings: list[Finding], baseline: Counter[tuple[str, str, str]]) -> list[Finding]:
    remaining = Counter(baseline)
    new_findings: list[Finding] = []
    for f in findings:
        k = f.key()
        if remaining[k] > 0:
            remaining[k] -= 1
        else:
            new_findings.append(f)
    return new_findings


def print_findings(findings: list[Finding], header: str) -> None:
    by_rule = Counter(f.rule for f in findings)
    print(f"{header}: {len(findings)} finding(s)")
    for rule, count in sorted(by_rule.items()):
        print(f"  - {rule}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for tela native/src/")
    parser.add_argument("--report", action="store_true", help="List all findings (known debt + new) and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any NEW un-baselined finding")
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline file in --strict mode")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="Path to baseline JSON")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON")
    args = parser.parse_args(argv)

    findings = scan_tree(SRC_ROOT)

    if args.update_baseline:
        save_baseline(args.baseline, findings)
        print(f"Updated baseline {args.baseline.relative_to(ROOT)} with {len(findings)} entries.")
        return 0

    if args.strict:
        baseline = Counter() if args.no_baseline else load_baseline(args.baseline)
        new_findings = filter_new(findings, baseline)
        if new_findings:
            print_findings(new_findings, "perf-lint STRICT FAILED (new un-annotated violations)")
            print("\nFix the issue or justify with `// perf-lint: allow (<reason>)`.")
            return 1
        print(f"perf-lint STRICT OK (0 new violations; {len(findings)} baselined known-debt items).")
        return 0

    print_findings(findings, "perf-lint report")
    return 0


if __name__ == "__main__":
    sys.exit(main())

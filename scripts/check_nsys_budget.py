#!/usr/bin/env python3
"""Nsight Systems SQLite fast-path budget gate for tela.

Audits steady-state CUDA traces (scoped by NVTX range such as `dit_step` or an
explicit time window) for forbidden hot-path regressions:
  - cudaMalloc / cudaFree / cudaMallocAsync / cudaFreeAsync / cudaMallocManaged
  - Pageable host-to-device memcpy (CUPTI_ACTIVITY_KIND_MEMCPY HTOD + PAGEABLE)
  - cudaDeviceSynchronize / cudaStreamSynchronize / cudaEventSynchronize
  - Live cudaGraphInstantiate* and inactive CUDA graphs (cudaGraphLaunch == 0)
  - Optional GPU / wall-time regression diff against a saved JSON baseline.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _cols(con: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})")}


def _api_match(name: str, base: str) -> bool:
    return name == base or name.startswith(base + "_") or name.startswith(base + "With")


def _in_spans(ts: int, spans: list[tuple[int, int]]) -> bool:
    for lo, hi in spans:
        if lo <= ts <= hi:
            return True
    return False


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _query_nvtx_spans(con: sqlite3.Connection, range_name: str) -> list[tuple[int, int]]:
    if not range_name or not _has_table(con, "NVTX_EVENTS"):
        return []
    cols = _cols(con, "NVTX_EVENTS")
    if not {"start", "end"} <= cols:
        return []
    spans: list[tuple[int, int]] = []
    if "text" in cols:
        for s, e in con.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL AND end > start ORDER BY start",
            (range_name,),
        ):
            spans.append((int(s), int(e)))
    if "textId" in cols and _has_table(con, "StringIds"):
        for s, e in con.execute(
            "SELECT n.start, n.end FROM NVTX_EVENTS n JOIN StringIds s ON n.textId=s.id "
            "WHERE s.value=? AND n.end IS NOT NULL AND n.end > n.start ORDER BY n.start",
            (range_name,),
        ):
            spans.append((int(s), int(e)))
    return _merge_intervals(spans)


def _trace_bounds_ns(con: sqlite3.Connection) -> tuple[int, int]:
    lo: int | None = None
    hi: int | None = None
    for tbl in (
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "NVTX_EVENTS",
    ):
        if not _has_table(con, tbl):
            continue
        cols = _cols(con, tbl)
        if not {"start", "end"} <= cols:
            continue
        row = con.execute(
            f"SELECT MIN(start), MAX(end) FROM {tbl} WHERE start IS NOT NULL AND end IS NOT NULL AND end >= start"
        ).fetchone()
        if row and row[0] is not None and row[1] is not None:
            s, e = int(row[0]), int(row[1])
            lo = s if lo is None else min(lo, s)
            hi = e if hi is None else max(hi, e)
    if lo is None or hi is None:
        return 0, 0
    return lo, hi


def _resolve_memcpy_enums(con: sqlite3.Connection) -> tuple[int, int]:
    htod_kind = 1
    pageable_kind = 0
    if _has_table(con, "ENUM_CUDA_MEMCPY_OPER"):
        hit = con.execute(
            "SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name='CUDA_MEMCPY_KIND_HTOD'"
        ).fetchone()
        if hit is not None:
            htod_kind = int(hit[0])
    if _has_table(con, "ENUM_CUDA_MEM_KIND"):
        hit = con.execute(
            "SELECT id FROM ENUM_CUDA_MEM_KIND WHERE name='CUDA_MEMOPR_MEMORY_KIND_PAGEABLE'"
        ).fetchone()
        if hit is not None:
            pageable_kind = int(hit[0])
    return htod_kind, pageable_kind


def analyze_sqlite(
    sqlite_path: Path,
    *,
    nvtx_range: str | None = "dit_step",
    skip_first_nvtx: int = 0,
    require_nvtx_range: bool = False,
    window_start_s: float | None = None,
    window_end_s: float | None = None,
    max_cuda_alloc: int = 0,
    max_pageable_h2d: int = 0,
    max_device_sync: int = 0,
    max_stream_sync: int | None = None,
    max_event_sync_ms: float | None = None,
    max_live_graph_inst: int = 0,
    max_eager_launches: int | None = None,
    require_graph: bool = True,
    min_gpu_busy_pct: float | None = None,
) -> dict[str, Any]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")
    if skip_first_nvtx < 0:
        raise ValueError("skip_first_nvtx must be >= 0")

    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        t0, t1 = _trace_bounds_ns(con)
        spans: list[tuple[int, int]] = []
        window_mode = "full_trace"
        nvtx_matched = 0

        if window_start_s is not None or window_end_s is not None:
            w0 = t0 + int((window_start_s or 0.0) * 1e9)
            w1 = t0 + int(window_end_s * 1e9) if window_end_s is not None else t1
            if w1 < w0:
                raise ValueError(f"window_end_s ({window_end_s}) < window_start_s ({window_start_s})")
            spans = [(w0, w1)]
            window_mode = "explicit_window"
        elif nvtx_range:
            raw_spans = _query_nvtx_spans(con, nvtx_range)
            nvtx_matched = len(raw_spans)
            if raw_spans:
                if skip_first_nvtx >= len(raw_spans):
                    raise ValueError(
                        f"skip_first_nvtx={skip_first_nvtx} >= matched NVTX ranges ({len(raw_spans)}) for '{nvtx_range}'"
                    )
                spans = raw_spans[skip_first_nvtx:]
                window_mode = f"nvtx:{nvtx_range}"
            elif require_nvtx_range:
                raise ValueError(f"NVTX range '{nvtx_range}' not found in {sqlite_path}")
            else:
                spans = [(t0, t1)]
                window_mode = "full_trace_fallback"
        else:
            spans = [(t0, t1)]
            window_mode = "full_trace"

        span_min = spans[0][0]
        span_max = spans[-1][1]
        wall_ns = sum(max(0, e - s) for s, e in spans)
        wall_ms = wall_ns / 1e6

        has_kernel = _has_table(con, "CUPTI_ACTIVITY_KIND_KERNEL")
        krows: list[tuple[int, int, str, int]] = []
        if has_kernel:
            kcols = _cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = "shortName" if "shortName" in kcols else ("demangledName" if "demangledName" in kcols else None)
            gid_expr = "COALESCE(k.graphNodeId, 0)" if "graphNodeId" in kcols else "0"
            if name_col and _has_table(con, "StringIds"):
                q = (
                    f"SELECT k.start, k.end, COALESCE(s.value, ''), {gid_expr} "
                    f"FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.{name_col}=s.id "
                    "WHERE k.start >= ? AND k.start <= ? ORDER BY k.start"
                )
            else:
                q = (
                    f"SELECT k.start, k.end, '', {gid_expr} "
                    "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                    "WHERE k.start >= ? AND k.start <= ? ORDER BY k.start"
                )
            for s, e, nm, gid in con.execute(q, (span_min, span_max)):
                si, ei = int(s), int(e)
                if _in_spans(si, spans):
                    krows.append((si, ei, str(nm or ""), int(gid)))

        kernel_intervals: list[tuple[int, int]] = []
        kernel_stats: dict[str, list[Any]] = {}
        gpu_sum_ns = 0
        graph_k = 0
        eager_k = 0
        for s, e, nm, gid in krows:
            dur = max(0, e - s)
            gpu_sum_ns += dur
            kernel_intervals.append((s, e))
            if gid != 0:
                graph_k += 1
            else:
                eager_k += 1
            st = kernel_stats.get(nm)
            if st is None:
                kernel_stats[nm] = [dur, 1, 0 if gid != 0 else 1]
            else:
                st[0] += dur
                st[1] += 1
                if gid == 0:
                    st[2] += 1

        merged_k = _merge_intervals(kernel_intervals)
        busy_ns = sum(max(0, e - s) for s, e in merged_k)
        gpu_sum_ms = gpu_sum_ns / 1e6
        gpu_busy_ms = busy_ns / 1e6
        gpu_busy_pct = (100.0 * busy_ns / wall_ns) if wall_ns > 0 else 0.0

        top_k = [
            {
                "name": nm or "<unknown>",
                "total_ms": round(st[0] / 1e6, 3),
                "pct_gpu": round((100.0 * st[0] / gpu_sum_ns) if gpu_sum_ns > 0 else 0.0, 2),
                "calls": st[1],
                "eager_calls": st[2],
            }
            for nm, st in sorted(kernel_stats.items(), key=lambda kv: (-kv[1][0], kv[0]))[:10]
        ]

        api_keys = (
            "cuda_alloc",
            "device_sync",
            "stream_sync",
            "event_sync",
            "live_graph_inst",
            "graph_launch",
            "eager_launch",
        )
        api = {k: 0 for k in api_keys}
        api_ms = {f"{k}_ms": 0.0 for k in api_keys}
        has_rt = _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
        if has_rt and _has_table(con, "StringIds"):
            matchers = (
                ("cuda_alloc", ("cudaMalloc", "cudaFree", "cudaMallocAsync", "cudaFreeAsync", "cudaMallocManaged")),
                ("device_sync", ("cudaDeviceSynchronize",)),
                ("stream_sync", ("cudaStreamSynchronize",)),
                ("event_sync", ("cudaEventSynchronize",)),
                ("live_graph_inst", ("cudaGraphInstantiate",)),
                ("graph_launch", ("cudaGraphLaunch",)),
                ("eager_launch", ("cudaLaunchKernelExC", "cudaLaunchKernel")),
            )
            for s, e, nm in con.execute(
                "SELECT r.start, r.end, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id WHERE r.start >= ? AND r.start <= ?",
                (span_min, span_max),
            ):
                si, ei = int(s), int(e)
                if not _in_spans(si, spans):
                    continue
                name = str(nm or "")
                dur_ms = max(0, ei - si) / 1e6
                for key, bases in matchers:
                    if any(_api_match(name, b) for b in bases):
                        api[key] += 1
                        api_ms[f"{key}_ms"] += dur_ms
                        break

        has_memcpy = _has_table(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
        pageable_h2d_count = 0
        pageable_h2d_bytes = 0
        pageable_h2d_ms = 0.0
        if has_memcpy:
            mcols = _cols(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
            if {"start", "end", "copyKind", "srcKind"} <= mcols:
                htod_kind, pageable_kind = _resolve_memcpy_enums(con)
                b_col = "COALESCE(bytes, 0)" if "bytes" in mcols else "0"
                for s, e, nb in con.execute(
                    f"SELECT start, end, {b_col} FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                    "WHERE start >= ? AND start <= ? AND copyKind=? AND srcKind=?",
                    (span_min, span_max, htod_kind, pageable_kind),
                ):
                    si, ei = int(s), int(e)
                    if not _in_spans(si, spans):
                        continue
                    pageable_h2d_count += 1
                    pageable_h2d_bytes += int(nb or 0)
                    pageable_h2d_ms += max(0, ei - si) / 1e6
    finally:
        con.close()

    viols: list[dict[str, str]] = []
    if api["cuda_alloc"] > max_cuda_alloc:
        viols.append(
            {
                "gate": "cuda_alloc",
                "detail": f"cudaMalloc/cudaFree={api['cuda_alloc']} ({api_ms['cuda_alloc_ms']:.2f} ms) > max {max_cuda_alloc}",
            }
        )
    if has_memcpy and pageable_h2d_count > max_pageable_h2d:
        viols.append(
            {
                "gate": "pageable_h2d",
                "detail": (
                    f"pageable H2D memcpy={pageable_h2d_count} ({pageable_h2d_bytes} B, "
                    f"{pageable_h2d_ms:.2f} ms) > max {max_pageable_h2d}"
                ),
            }
        )
    if api["device_sync"] > max_device_sync:
        viols.append(
            {
                "gate": "device_sync",
                "detail": f"cudaDeviceSynchronize={api['device_sync']} ({api_ms['device_sync_ms']:.2f} ms) > max {max_device_sync}",
            }
        )
    if max_stream_sync is not None and api["stream_sync"] > max_stream_sync:
        viols.append(
            {
                "gate": "stream_sync",
                "detail": f"cudaStreamSynchronize={api['stream_sync']} ({api_ms['stream_sync_ms']:.2f} ms) > max {max_stream_sync}",
            }
        )
    if max_event_sync_ms is not None and api_ms["event_sync_ms"] > max_event_sync_ms:
        viols.append(
            {
                "gate": "event_sync_ms",
                "detail": f"cudaEventSynchronize={api_ms['event_sync_ms']:.2f} ms > max {max_event_sync_ms:.2f} ms",
            }
        )
    if api["live_graph_inst"] > max_live_graph_inst:
        viols.append(
            {
                "gate": "live_graph_inst",
                "detail": (
                    f"live cudaGraphInstantiate*={api['live_graph_inst']} "
                    f"({api_ms['live_graph_inst_ms']:.2f} ms) > max {max_live_graph_inst}"
                ),
            }
        )
    if has_rt and require_graph and (krows or api["eager_launch"] > 0) and api["graph_launch"] == 0:
        viols.append(
            {
                "gate": "graph_inactive",
                "detail": f"cudaGraphLaunch=0 in active window ({api['eager_launch']} eager launches)",
            }
        )
    if has_rt and max_eager_launches is not None and api["eager_launch"] > max_eager_launches:
        viols.append(
            {
                "gate": "eager_launch",
                "detail": f"eager kernel launches={api['eager_launch']} > max {max_eager_launches}",
            }
        )
    if min_gpu_busy_pct is not None and gpu_busy_pct < min_gpu_busy_pct:
        viols.append(
            {
                "gate": "gpu_busy_pct",
                "detail": f"gpu_busy={gpu_busy_pct:.1f}% < min {min_gpu_busy_pct:.1f}%",
            }
        )

    win = {
        "mode": window_mode,
        "nvtx_range": nvtx_range or "",
        "nvtx_matched": nvtx_matched,
        "spans": len(spans),
        "window_start_s": round((span_min - t0) / 1e9, 4) if t1 >= t0 else 0.0,
        "window_end_s": round((span_max - t0) / 1e9, 4) if t1 >= t0 else 0.0,
        "wall_ms": round(wall_ms, 3),
    }
    api_out = {
        **api,
        **{k: round(v, 3) for k, v in api_ms.items()},
        "has_runtime_table": has_rt,
        "has_memcpy_table": has_memcpy,
        "pageable_h2d_count": pageable_h2d_count,
        "pageable_h2d_bytes": pageable_h2d_bytes,
        "pageable_h2d_ms": round(pageable_h2d_ms, 3),
    }
    return {
        "sqlite": str(sqlite_path),
        "window": win,
        "total_kernels": len(krows),
        "graph_kernels": graph_k,
        "eager_kernels": eager_k,
        "gpu_sum_ms": round(gpu_sum_ms, 3),
        "gpu_busy_ms": round(gpu_busy_ms, 3),
        "gpu_busy_pct": round(gpu_busy_pct, 2),
        "api": api_out,
        "top_kernels": top_k,
        "violations": viols,
        "passed": len(viols) == 0,
    }


def compare_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_regress_pct: float = 3.0,
    min_regress_ms: float = 0.05,
) -> dict[str, Any]:
    regressions: list[dict[str, Any]] = []
    deltas: dict[str, dict[str, float]] = {}
    for key, cur_v, base_v in (
        ("wall_ms", float(current["window"]["wall_ms"]), float(baseline["window"]["wall_ms"])),
        ("gpu_sum_ms", float(current["gpu_sum_ms"]), float(baseline["gpu_sum_ms"])),
    ):
        diff_ms = cur_v - base_v
        pct = (100.0 * diff_ms / base_v) if base_v > 0.0 else 0.0
        deltas[key] = {"base_ms": round(base_v, 3), "cur_ms": round(cur_v, 3), "diff_ms": round(diff_ms, 3), "pct": round(pct, 2)}
        if base_v > 0.0 and diff_ms >= min_regress_ms and pct > max_regress_pct:
            regressions.append(
                {
                    "metric": key,
                    "detail": f"{key} regressed +{pct:.2f}% (+{diff_ms:.3f} ms: {base_v:.3f} -> {cur_v:.3f} ms) > max {max_regress_pct:.2f}%",
                }
            )
    return {"deltas": deltas, "regressions": regressions, "passed": len(regressions) == 0}


def format_report(r: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
    w = r["window"]
    a = r["api"]
    lines = [
        f"SQLite     : {r['sqlite']}",
        f"Window     : mode={w['mode']} [{w['window_start_s']:.3f}s .. {w['window_end_s']:.3f}s] spans={w['spans']} wall={w['wall_ms']:.2f} ms",
        f"GPU        : kernels={r['total_kernels']} (graph={r['graph_kernels']}, eager={r['eager_kernels']}) | gpu_sum={r['gpu_sum_ms']:.2f} ms | busy={r['gpu_busy_pct']:.1f}% ({r['gpu_busy_ms']:.2f} ms)",
        (
            f"CUDA API   : graph={a['graph_launch']} ({a['graph_launch_ms']:.2f} ms) | "
            f"eager={a['eager_launch']} | inst={a['live_graph_inst']} | "
            f"alloc={a['cuda_alloc']} ({a['cuda_alloc_ms']:.2f} ms) | "
            f"pageable_h2d={a['pageable_h2d_count']} ({a['pageable_h2d_bytes']} B, {a['pageable_h2d_ms']:.2f} ms) | "
            f"dev_sync={a['device_sync']} | stream_sync={a['stream_sync']} | "
            f"ev_sync={a['event_sync']} ({a['event_sync_ms']:.2f} ms)"
        ),
    ]
    if r["top_kernels"]:
        lines.append("\nTop Kernels:")
        for k in r["top_kernels"][:5]:
            lines.append(
                f"  {k['name'][:56]:<56} {k['total_ms']:8.2f} ms ({k['pct_gpu']:5.1f}%) calls={k['calls']} eager={k['eager_calls']}"
            )
    if diff is not None:
        lines.append("\nBaseline Diff:")
        for metric, d in diff["deltas"].items():
            lines.append(
                f"  {metric:<12} base={d['base_ms']:.3f} ms -> cur={d['cur_ms']:.3f} ms ({d['diff_ms']:+.3f} ms, {d['pct']:+.2f}%)"
            )
        for reg in diff["regressions"]:
            lines.append(f"  REGRESSION: {reg['detail']}")
    if r["violations"]:
        lines.append(f"\nViolations ({len(r['violations'])}):")
        for v in r["violations"]:
            lines.append(f"  - [{v['gate']}] {v['detail']}")
    else:
        lines.append("\nBudget Gate: PASS (0 violations)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nsight Systems SQLite fast-path budget gate for tela")
    ap.add_argument("--sqlite", required=True, help="Path to nsys exported .sqlite trace")
    ap.add_argument("--nvtx-range", default="dit_step", help="NVTX range name to scope (default: dit_step; empty for full trace)")
    ap.add_argument("--skip-first-nvtx", type=int, default=0, help="Skip first N matched NVTX ranges (e.g. warmup/capture steps)")
    ap.add_argument("--require-nvtx-range", action="store_true", help="Fail if --nvtx-range is not present in NVTX_EVENTS")
    ap.add_argument("--window-start-s", type=float, default=None, help="Explicit window start offset in seconds from trace start")
    ap.add_argument("--window-end-s", type=float, default=None, help="Explicit window end offset in seconds from trace start")
    ap.add_argument("--max-cuda-alloc", type=int, default=0)
    ap.add_argument("--max-pageable-h2d", type=int, default=0)
    ap.add_argument("--max-device-sync", type=int, default=0)
    ap.add_argument("--max-stream-sync", type=int, default=None)
    ap.add_argument("--max-event-sync-ms", type=float, default=None)
    ap.add_argument("--max-live-graph-inst", type=int, default=0)
    ap.add_argument("--max-eager-launches", type=int, default=None)
    ap.add_argument("--no-require-graph", action="store_true", help="Allow cudaGraphLaunch == 0")
    ap.add_argument("--min-gpu-busy-pct", type=float, default=None)
    ap.add_argument("--baseline", default=None, help="Baseline JSON report to compare against")
    ap.add_argument("--save-baseline", default=None, help="Save current JSON report as baseline")
    ap.add_argument("--max-regress-pct", type=float, default=3.0)
    ap.add_argument("--json", default=None, help="Write JSON report to path")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on any budget violation or baseline regression")
    a = ap.parse_args(argv)

    try:
        rep = analyze_sqlite(
            Path(a.sqlite),
            nvtx_range=a.nvtx_range,
            skip_first_nvtx=a.skip_first_nvtx,
            require_nvtx_range=a.require_nvtx_range,
            window_start_s=a.window_start_s,
            window_end_s=a.window_end_s,
            max_cuda_alloc=a.max_cuda_alloc,
            max_pageable_h2d=a.max_pageable_h2d,
            max_device_sync=a.max_device_sync,
            max_stream_sync=a.max_stream_sync,
            max_event_sync_ms=a.max_event_sync_ms,
            max_live_graph_inst=a.max_live_graph_inst,
            max_eager_launches=a.max_eager_launches,
            require_graph=not a.no_require_graph,
            min_gpu_busy_pct=a.min_gpu_busy_pct,
        )
        diff: dict[str, Any] | None = None
        if a.baseline:
            base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
            diff = compare_baseline(rep, base, max_regress_pct=a.max_regress_pct)
            rep["baseline_diff"] = diff
            if not diff["passed"]:
                rep["passed"] = False
    except (FileNotFoundError, ValueError, sqlite3.Error, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if a.save_baseline:
        Path(a.save_baseline).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(format_report(rep, diff))
    if a.strict and not rep["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

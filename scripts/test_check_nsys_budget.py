#!/usr/bin/env python3
"""Self-tests for scripts/check_nsys_budget.py; no GPU or Nsight CLI required."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_nsys_budget as cnb  # noqa: E402


def _make_nsys_db(
    path: Path,
    *,
    kernels: list[tuple[int, int, str, int]],
    runtimes: list[tuple[int, int, str]],
    memcpys: list[tuple[int, int, int, int, int]] | None = None,
    nvtx_ranges: list[tuple[int, int, str]] | None = None,
    use_nvtx_text_id: bool = False,
) -> Path:
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, shortName INTEGER, graphNodeId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            start INTEGER, end INTEGER, nameId INTEGER
        );
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES
            (1, 'CUDA_MEMCPY_KIND_HTOD', 'Host-to-Device'),
            (2, 'CUDA_MEMCPY_KIND_DTOH', 'Device-to-Host'),
            (8, 'CUDA_MEMCPY_KIND_DTOD', 'Device-to-Device');
        INSERT INTO ENUM_CUDA_MEM_KIND VALUES
            (0, 'CUDA_MEMOPR_MEMORY_KIND_PAGEABLE', 'Pageable'),
            (1, 'CUDA_MEMOPR_MEMORY_KIND_PINNED', 'Pinned'),
            (2, 'CUDA_MEMOPR_MEMORY_KIND_DEVICE', 'Device');
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER, srcKind INTEGER
        );
        CREATE TABLE NVTX_EVENTS (
            start INTEGER, end INTEGER, text TEXT, textId INTEGER
        );
        """
    )
    str_map: dict[str, int] = {}

    def sid(val: str) -> int:
        if val not in str_map:
            idx = len(str_map) + 1
            str_map[val] = idx
            con.execute("INSERT INTO StringIds VALUES (?, ?)", (idx, val))
        return str_map[val]

    for s, e, kname, gid in kernels:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
            (s, e, sid(kname), gid),
        )
    for s, e, api in runtimes:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)",
            (s, e, sid(api)),
        )
    for s, e, nbytes, ckind, skind in memcpys or []:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)",
            (s, e, nbytes, ckind, skind),
        )
    for s, e, label in nvtx_ranges or []:
        if use_nvtx_text_id:
            con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?)", (s, e, sid(label)))
        else:
            con.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL)", (s, e, label))
    con.commit()
    con.close()
    return path


def _build_dit_trace(
    path: Path,
    *,
    steps: int = 3,
    step_ms: int = 10,
    extra_step_apis: list[tuple[str, int]] | None = None,
    extra_step_memcpys: list[tuple[int, int, int]] | None = None,
    include_cold_encode_alloc: bool = True,
    use_graph: bool = True,
    use_nvtx_text_id: bool = False,
) -> Path:
    t = 1_000_000_000
    kernels: list[tuple[int, int, str, int]] = []
    runtimes: list[tuple[int, int, str]] = []
    memcpys: list[tuple[int, int, int, int, int]] = []
    nvtx: list[tuple[int, int, str]] = []

    if include_cold_encode_alloc:
        # Cold encode phase outside dit_step has cudaMalloc + pageable H2D (must NOT fail dit_step window!)
        nvtx.append((t, t + 5_000_000, "encode"))
        runtimes.append((t + 100_000, t + 500_000, "cudaMalloc_v3020"))
        memcpys.append((t + 600_000, t + 700_000, 4096, 1, 0))
        t += 10_000_000

    for st in range(steps):
        s0 = t
        s1 = t + step_ms * 1_000_000
        nvtx.append((s0, s1, "dit_step"))
        if use_graph:
            runtimes.append((s0 + 10_000, s0 + 50_000, "cudaGraphLaunch_v10000"))
            kernels.append((s0 + 100_000, s0 + (step_ms - 1) * 1_000_000, "int8_gemm_kernel", 42))
        else:
            runtimes.append((s0 + 10_000, s0 + 30_000, "cudaLaunchKernel_v7000"))
            kernels.append((s0 + 100_000, s0 + (step_ms - 1) * 1_000_000, "int8_gemm_kernel", 0))
        # Pinned H2D (srcKind=1) is legal in steady-state dit_step
        memcpys.append((s0 + 5_000, s0 + 8_000, 512, 1, 1))
        if st == steps - 1:
            for api, us in extra_step_apis or []:
                runtimes.append((s0 + 200_000, s0 + 200_000 + us * 1000, api))
            for nb, ck, sk in extra_step_memcpys or []:
                memcpys.append((s0 + 300_000, s0 + 350_000, nb, ck, sk))
        t = s1 + 1_000_000

    return _make_nsys_db(
        path,
        kernels=kernels,
        runtimes=runtimes,
        memcpys=memcpys,
        nvtx_ranges=nvtx,
        use_nvtx_text_id=use_nvtx_text_id,
    )


def test_clean_dit_step_ignores_cold_encode_allocs() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_clean_") as td:
        db = _build_dit_trace(Path(td) / "clean.sqlite", steps=3, include_cold_encode_alloc=True)
        rep = cnb.analyze_sqlite(db)
        assert rep["passed"], f"expected clean pass, got {rep['violations']}"
        assert rep["window"]["mode"] == "nvtx:dit_step"
        assert rep["window"]["spans"] == 3
        assert rep["api"]["cuda_alloc"] == 0
        assert rep["api"]["pageable_h2d_count"] == 0
        assert rep["api"]["graph_launch"] == 3
        assert cnb.main(["--sqlite", str(db), "--strict"]) == 0

        # Also verify StringIds textId NVTX resolution
        db_tid = _build_dit_trace(Path(td) / "clean_tid.sqlite", steps=2, use_nvtx_text_id=True)
        assert cnb.main(["--sqlite", str(db_tid), "--require-nvtx-range", "--strict"]) == 0


def test_catches_cuda_alloc_pageable_h2d_sync_and_live_inst() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_bad_") as td:
        db = _build_dit_trace(
            Path(td) / "broken.sqlite",
            steps=3,
            extra_step_apis=[
                ("cudaMalloc_v3020", 400),
                ("cudaFree_v3020", 200),
                ("cudaDeviceSynchronize", 150),
                ("cudaStreamSynchronize", 80),
                ("cudaGraphInstantiateWithFlags", 900),
            ],
            extra_step_memcpys=[(64, 1, 0), (128, 1, 0)],  # HTOD + Pageable
        )
        rep = cnb.analyze_sqlite(db, max_stream_sync=0)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"cuda_alloc", "pageable_h2d", "device_sync", "stream_sync", "live_graph_inst"} <= gates, gates
        assert rep["api"]["cuda_alloc"] == 2
        assert rep["api"]["pageable_h2d_count"] == 2
        assert rep["api"]["pageable_h2d_bytes"] == 192
        assert rep["api"]["device_sync"] == 1
        assert rep["api"]["stream_sync"] == 1
        assert rep["api"]["live_graph_inst"] == 1
        assert cnb.main(["--sqlite", str(db), "--max-stream-sync", "0", "--strict"]) == 1
        # Non-strict mode reports violations and exits 0
        assert cnb.main(["--sqlite", str(db)]) == 0


def test_graph_inactive_and_eager_budget() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_eager_") as td:
        db = _build_dit_trace(Path(td) / "eager.sqlite", steps=2, use_graph=False)
        rep = cnb.analyze_sqlite(db, max_eager_launches=1)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"graph_inactive", "eager_launch"} <= gates, gates
        assert cnb.main(["--sqlite", str(db), "--strict"]) == 1
        assert cnb.main(["--sqlite", str(db), "--no-require-graph", "--strict"]) == 0


def test_skip_first_nvtx_and_explicit_window() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_win_") as td:
        # Put a live cudaGraphInstantiate inside step 0, clean replays on steps 1 & 2
        db = _build_dit_trace(Path(td) / "warmup.sqlite", steps=3, include_cold_encode_alloc=False)
        con = sqlite3.connect(str(db))
        sid = con.execute("SELECT MAX(id) FROM StringIds").fetchone()[0] + 1
        con.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, "cudaGraphInstantiate_v12000"))
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (1_000_500_000, 1_000_900_000, sid))
        con.commit()
        con.close()

        assert cnb.main(["--sqlite", str(db), "--strict"]) == 1
        assert cnb.main(["--sqlite", str(db), "--skip-first-nvtx", "1", "--strict"]) == 0
        # Explicit window scoping to steady-state steps [0.011s .. 0.035s]
        assert cnb.main(["--sqlite", str(db), "--window-start-s", "0.011", "--window-end-s", "0.035", "--strict"]) == 0


def test_baseline_save_compare_and_errors() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_base_") as td:
        base_db = _build_dit_trace(Path(td) / "base.sqlite", steps=3, step_ms=10)
        slow_db = _build_dit_trace(Path(td) / "slow.sqlite", steps=3, step_ms=12)
        base_json = Path(td) / "base.json"
        assert cnb.main(["--sqlite", str(base_db), "--save-baseline", str(base_json), "--strict"]) == 0
        assert cnb.main(["--sqlite", str(base_db), "--baseline", str(base_json), "--strict"]) == 0
        assert cnb.main(["--sqlite", str(slow_db), "--baseline", str(base_json), "--max-regress-pct", "3.0", "--strict"]) == 1
        assert cnb.main(["--sqlite", str(Path(td) / "missing.sqlite")]) == 2
        assert cnb.main(["--sqlite", str(base_db), "--nvtx-range", "missing_range", "--require-nvtx-range"]) == 2


def main() -> int:
    test_clean_dit_step_ignores_cold_encode_allocs()
    test_catches_cuda_alloc_pageable_h2d_sync_and_live_inst()
    test_graph_inactive_and_eager_budget()
    test_skip_first_nvtx_and_explicit_window()
    test_baseline_save_compare_and_errors()
    print("PASS test_check_nsys_budget (5/5)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

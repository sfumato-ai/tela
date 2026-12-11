#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_paired as bench


def test_mean_of_skips_nan() -> None:
    assert bench.mean_of([1.0, float("nan"), 3.0]) == 2.0
    value = bench.mean_of([float("nan")])
    assert value != value


def test_paired_table_reports_ratio_and_sd() -> None:
    rows = [
        {"seed": 1, "a": {"acutance": [1.0, 1.0]}, "b": {"acutance": [1.1, 1.1]}},
        {"seed": 2, "a": {"acutance": [2.0]}, "b": {"acutance": [1.9]}},
    ]
    table = bench.paired_table(rows, "acutance")
    assert "| 1 | 1.000 | 1.100 | 1.100 |" in table
    assert "| 2 | 2.000 | 1.900 | 0.950 |" in table
    assert "1.025" in table and "sd 0.106" in table


def test_time_table_marks_missing() -> None:
    rows = [{"seed": 7, "a": {"lapvar": [2.0, float("nan")]}, "b": {"lapvar": [1.0, 3.0]}}]
    table = bench.time_table(rows, [0.4, 2.2], "lapvar")
    assert "| 7 | 0.50 | n/a |" in table


def main() -> int:
    cases = [test_mean_of_skips_nan, test_paired_table_reports_ratio_and_sd, test_time_table_marks_missing]
    for case in cases:
        case()
        print("PASS  %s" % case.__name__)
    print("Summary: %d/%d passed" % (len(cases), len(cases)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

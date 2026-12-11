#!/usr/bin/env python3
"""Paired A/B benchmark for tela renders.

Runs two command templates across the same seeds, then reports two sharpness
lenses plus motion:

* `lapvar`  - variance of the Laplacian (the number used in issue #226).
* `acutance` - mean |Laplacian| / mean |gradient|; texture-normalised, so a busy
  background no longer reads as "sharp". A Gaussian blur drops it (sigma 1.5
  takes 1.32 -> 0.65 on a test frame), while a change of background texture
  barely moves it.

Absolute sharpness still moves with content, so only same-seed pairs are
comparable; the paired delta is the result.

Example:
    python3 scripts/bench_paired.py --seeds 9201,9202 \
        --a "tela render --checkpoint int8.safetensors --seed {seed} -o {out} ..." \
        --b "tela render --checkpoint bf16.safetensors --seed {seed} -o {out} ..." \
        --times 0.4,2.2,4.0,5.8,7.6,9.2

Requires `ffmpeg` on PATH; `numpy` is needed for the metrics, not for `--help`.
"""
from __future__ import annotations

import argparse
import json

import statistics
import subprocess
import sys
import time
from pathlib import Path

MOTION_SIZE = (336, 192)
MOTION_FPS = 8


def run_template(template: str, seed: int, out: str) -> float:
    command = template.format(seed=seed, out=out)
    started = time.perf_counter()
    proc = subprocess.run(command, shell=True)
    if proc.returncode != 0:
        raise SystemExit("command failed (%d): %s" % (proc.returncode, command))
    return time.perf_counter() - started


def probe_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout.strip()
    width, height = out.split(",")[:2]
    return int(width), int(height)


def gray_frame(video: Path, at: float, width: int, height: int):
    import numpy as np
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    if len(raw) != width * height:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width).astype("float32")


def crop(frame, roi):
    if roi is None:
        return frame
    height, width = frame.shape
    x0, y0, x1, y1 = roi
    return frame[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]


def lap_var(frame) -> float:
    lap = (-4 * frame[1:-1, 1:-1] + frame[:-2, 1:-1] + frame[2:, 1:-1]
           + frame[1:-1, :-2] + frame[1:-1, 2:])
    return float(lap.var())


def acutance(frame) -> float:
    import numpy as np
    gx = frame[:, 1:] - frame[:, :-1]
    gy = frame[1:, :] - frame[:-1, :]
    grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    lap = (-4 * frame[1:-1, 1:-1] + frame[:-2, 1:-1] + frame[2:, 1:-1]
           + frame[1:-1, :-2] + frame[1:-1, 2:])
    return float(np.abs(lap).mean() / (grad.mean() + 1e-6))


def sharpness(video: Path, times: list[float], roi=None) -> dict[str, list[float]]:
    width, height = probe_size(video)
    out = {"lapvar": [], "acutance": []}
    for at in times:
        frame = gray_frame(video, at, width, height)
        if frame is None:
            out["lapvar"].append(float("nan"))
            out["acutance"].append(float("nan"))
            continue
        frame = crop(frame, roi)
        out["lapvar"].append(lap_var(frame))
        out["acutance"].append(acutance(frame))
    return out


def motion(video: Path) -> float:
    import numpy as np
    width, height = MOTION_SIZE
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", "fps=%d,scale=%d:%d" % (MOTION_FPS, width, height),
         "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    count = len(raw) // (width * height)
    if count < 2:
        return 0.0
    frames = np.frombuffer(raw[:count * width * height], dtype=np.uint8)
    frames = frames.reshape(count, height, width).astype("float32")
    return float(np.abs(np.diff(frames, axis=0)).mean())


def mean_of(values: list[float]) -> float:
    clean = [v for v in values if v == v]
    return statistics.fmean(clean) if clean else float("nan")


def paired_table(rows: list[dict], key: str) -> str:
    lines = ["| seed | A %s | B %s | B / A |" % (key, key), "|---|---:|---:|---:|"]
    ratios = []
    for row in rows:
        a, b = mean_of(row["a"][key]), mean_of(row["b"][key])
        ratio = b / a if a else float("nan")
        ratios.append(ratio)
        lines.append("| %d | %.3f | %.3f | %.3f |" % (row["seed"], a, b, ratio))
    valid = [r for r in ratios if r == r]
    if valid:
        spread = statistics.stdev(valid) if len(valid) > 1 else 0.0
        lines.append("| **mean** | | | **%.3f** (sd %.3f) |" % (statistics.fmean(valid), spread))
    return "\n".join(lines)


def time_table(rows: list[dict], times: list[float], key: str) -> str:
    lines = ["| seed | " + " | ".join("%.1fs" % t for t in times) + " |",
             "|---|" + "---:|" * len(times)]
    for row in rows:
        cells = ["n/a" if a != a or b != b else "%.2f" % (b / a)
                 for a, b in zip(row["a"][key], row["b"][key])]
        lines.append("| %d | %s |" % (row["seed"], " | ".join(cells)))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired A/B sharpness + motion benchmark")
    parser.add_argument("--seeds", default="9201", help="comma-separated seeds")
    parser.add_argument("--a", required=True, help="command template for arm A; {seed} and {out} are substituted")
    parser.add_argument("--b", required=True, help="command template for arm B; {seed} and {out} are substituted")
    parser.add_argument("--a-out", default="out/a_{seed}.mp4", help="output path template for arm A")
    parser.add_argument("--b-out", default="out/b_{seed}.mp4", help="output path template for arm B")
    parser.add_argument("--times", default="0.4,2.2,4.0,5.8,7.6,9.2", help="sample times in seconds")
    parser.add_argument("--roi", default="", help="optional crop as x0,y0,x1,y1 in 0..1")
    parser.add_argument("--json", default="", help="write raw metrics to this path")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    times = [float(t) for t in args.times.split(",") if t.strip()]
    roi = tuple(float(v) for v in args.roi.split(",")) if args.roi else None
    rows = []
    for seed in seeds:
        row = {"seed": seed}
        for arm, template, out_template in (("a", args.a, args.a_out), ("b", args.b, args.b_out)):
            out = out_template.format(seed=seed)
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            wall = run_template(template, seed, out)
            row[arm] = sharpness(Path(out), times, roi)
            row[arm + "_wall"] = round(wall, 1)
            row[arm + "_motion"] = round(motion(Path(out)), 2)
            print("seed=%d arm=%s wall=%.1fs" % (seed, arm.upper(), wall), file=sys.stderr, flush=True)
        rows.append(row)

    for key in ("lapvar", "acutance"):
        print("%s (B/A paired):" % key)
        print(paired_table(rows, key))
        print()
        print(time_table(rows, times, key))
        print()

    print("| seed | A wall | B wall | motion A | motion B |")
    print("|---|---:|---:|---:|---:|")
    for row in rows:
        print("| %d | %.1fs | %.1fs | %.2f | %.2f |" % (
            row["seed"], row["a_wall"], row["b_wall"], row["a_motion"], row["b_motion"]))
    if args.json:
        Path(args.json).write_text(json.dumps({"times": times, "rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

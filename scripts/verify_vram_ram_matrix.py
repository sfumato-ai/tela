#!/usr/bin/env python3
"""Lower-bound VRAM x RAM x Pin verification matrix runner built on scripts/profile_mem.py.

Exercises Butcher's M0..M5 real-GPU envelopes for MAGI-2 (and any tela family),
checking VRAM/RSS/swap/leak gates, strict-fastpath pin-starvation rejection,
POST /free zero-leak teardown, and latent cosine parity against the M5 baseline.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROFILE_MEM = SCRIPT_DIR / "profile_mem.py"

STRICT_REJECT_TOKENS = (
    "--strict-fastpath",
    "[tela:perf:strict]",
    "tier1_slab_pin_exhausted",
    "pinned_alloc_failed",
    "uploader_unpinned",
    "host_pin_pageable",
)


@dataclasses.dataclass(frozen=True)
class CellSpec:
    name: str
    desc: str
    vram_balloon: str | None
    ram_cap: str | None
    pin_limit_mb: int | None
    repeat: int
    max_vram_mb: float | None
    extra_args: tuple[str, ...]
    approx_cache: bool = False
    check_strict_reject: bool = False
    check_serve_free: bool = False


CELLS: dict[str, CellSpec] = {
    "M0": CellSpec(
        name="M0",
        desc="4G VRAM / 16G RAM / 2G Pin stream-only (--vram-budget 0)",
        vram_balloon="4G",
        ram_cap="16G",
        pin_limit_mb=2048,
        repeat=1,
        max_vram_mb=4096.0,
        extra_args=("--vram-budget", "0"),
    ),
    "M1": CellSpec(
        name="M1",
        desc="8G VRAM / 16G RAM / 4G Pin tight Tier-2 streaming",
        vram_balloon="8G",
        ram_cap="16G",
        pin_limit_mb=4096,
        repeat=1,
        max_vram_mb=8192.0,
        extra_args=(),
    ),
    "M2": CellSpec(
        name="M2",
        desc="12G VRAM / 32G RAM / 14G WDDM-pin mixed Tier-1+Tier-2 (--repeat 2)",
        vram_balloon="12G",
        ram_cap="32G",
        pin_limit_mb=14336,
        repeat=2,
        max_vram_mb=12288.0,
        extra_args=(),
    ),
    "M3": CellSpec(
        name="M3",
        desc="16G VRAM / 64G RAM / 32G Pin + reuse+tea/ref caches (--repeat 2)",
        vram_balloon="16G",
        ram_cap="64G",
        pin_limit_mb=32768,
        repeat=2,
        max_vram_mb=16384.0,
        extra_args=("--step-cache", "reuse+tea", "--ref-cache", "auto"),
        approx_cache=True,
    ),
    "M4": CellSpec(
        name="M4",
        desc="8G VRAM / 16G RAM / 256M pin-starved fallback + --strict-fastpath guard",
        vram_balloon="8G",
        ram_cap="16G",
        pin_limit_mb=256,
        repeat=1,
        max_vram_mb=8192.0,
        extra_args=(),
        check_strict_reject=True,
    ),
    "M5": CellSpec(
        name="M5",
        desc="Uncapped 24G baseline (--repeat 2) + POST /free zero-leak check",
        vram_balloon=None,
        ram_cap=None,
        pin_limit_mb=None,
        repeat=2,
        max_vram_mb=None,
        extra_args=(),
        check_serve_free=True,
    ),
}


def read_safetensors_floats(path: Path) -> dict[str, list[float]]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"truncated safetensors file: {path}")
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data_base = 8 + hdr_len
    out: dict[str, list[float]] = {}
    for key, meta in hdr.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        dtype = meta.get("dtype")
        start, end = meta["data_offsets"]
        buf = memoryview(raw)[data_base + start : data_base + end]
        if dtype == "F32":
            n = len(buf) // 4
            out[key] = list(struct.unpack(f"<{n}f", buf))
        elif dtype == "BF16":
            n = len(buf) // 2
            u16 = struct.unpack(f"<{n}H", buf)
            out[key] = [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in u16]
        elif dtype == "F16":
            n = len(buf) // 2
            out[key] = list(struct.unpack(f"<{n}e", buf))
    return out


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            return float("nan")
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def compare_latents(ref_path: Path, cand_path: Path) -> dict[str, float]:
    ref_t = read_safetensors_floats(ref_path)
    cand_t = read_safetensors_floats(cand_path)
    scores: dict[str, float] = {}
    for key in sorted(ref_t.keys()):
        if key in cand_t and len(ref_t[key]) == len(cand_t[key]):
            scores[key] = round(cosine_similarity(ref_t[key], cand_t[key]), 6)
    if not scores or "video" not in scores:
        raise ValueError(
            f"latent comparison missing required 'video' tensor (ref={sorted(ref_t)}, cand={sorted(cand_t)})"
        )
    return scores


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(body) if body.strip() else {})
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(body)
        except json.JSONDecodeError:
            return err.code, {"error": body}


def _common_model_args(args: argparse.Namespace) -> list[str]:
    out = [
        "--device",
        str(args.gpu_index),
        "--checkpoint",
        str(args.checkpoint),
    ]
    if args.models:
        out.extend(["--models", str(args.models)])
    if args.text_encoder:
        out.extend(["--text-encoder", str(args.text_encoder)])
    if args.tokenizer:
        out.extend(["--tokenizer", str(args.tokenizer)])
    if args.turbo_vae:
        out.extend(["--turbo-vae", str(args.turbo_vae)])
    if args.audio_vae:
        out.extend(["--audio-vae", str(args.audio_vae)])
    if args.audio_latent_stats:
        out.extend(["--audio-latent-stats", str(args.audio_latent_stats)])
    for item in args.extra:
        if "=" in item:
            k, v = item.split("=", 1)
            k = k.lstrip("-")
            out.extend([f"--{k}", v])
        else:
            out.append(item if item.startswith("-") else f"--{item}")
    return out


def build_render_cmd(args: argparse.Namespace, spec: CellSpec, out_path: Path, extra_override: list[str] | None = None) -> list[str]:
    cmd = [
        str(args.tela_bin),
        "render",
        *_common_model_args(args),
        "--prompt",
        args.prompt,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--output",
        str(out_path),
    ]
    if args.seconds is not None:
        cmd.extend(["--seconds", str(args.seconds)])
    cmd.extend(spec.extra_args)
    if extra_override:
        cmd.extend(extra_override)
    return cmd


def build_serve_cmd(args: argparse.Namespace, port: int) -> list[str]:
    return [
        str(args.tela_bin),
        "serve",
        "--listen",
        f"127.0.0.1:{port}",
        *_common_model_args(args),
    ]


def build_profile_cmd(args: argparse.Namespace, spec: CellSpec, render_cmd: list[str], report_json: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(PROFILE_MEM),
        "--gpu-index",
        str(args.gpu_index),
        "--repeat",
        str(spec.repeat),
        "--forbid-oom",
        "--forbid-orphans",
        "--forbid-nonzero",
        "--max-vram-leak-mb",
        str(args.max_vram_leak_mb),
        "--json",
        str(report_json),
    ]
    if spec.vram_balloon is not None and not args.no_vram_balloon:
        cmd.extend(["--vram-balloon", spec.vram_balloon])
        if args.balloon_bin:
            cmd.extend(["--balloon-bin", str(args.balloon_bin)])
    if spec.ram_cap is not None and not args.no_ram_cap:
        cmd.extend(["--ram-cap", spec.ram_cap])
    if spec.max_vram_mb is not None and not args.no_vram_balloon:
        cmd.extend(["--max-vram-mb", str(spec.max_vram_mb)])
    if args.timeout_s is not None:
        cmd.extend(["--timeout-s", str(args.timeout_s)])
    cmd.append("--")
    cmd.extend(render_cmd)
    return cmd


def run_serve_free_check(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    srv_cmd = build_serve_cmd(args, port)

    log_path = out_dir / "M5_serve.log"
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(srv_cmd, stdout=logf, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"tela serve exited early with code {proc.returncode} (see {log_path})")
            try:
                code, body = http_json(f"{base}/health", timeout=5.0)
                if code == 200 and body.get("ready") is True:
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"tela serve failed to become healthy within 180s (see {log_path})")

        render_req: dict[str, Any] = {
            "prompt": args.prompt,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "seed": args.seed,
        }
        if args.seconds is not None:
            render_req["seconds"] = args.seconds
        v_code, v_body = http_json(f"{base}/v1/videos", method="POST", payload=render_req, timeout=60.0)
        failures: list[str] = []
        job_state: dict[str, Any] = {}
        if v_code not in (200, 202) or not v_body.get("id"):
            failures.append(f"POST /v1/videos returned HTTP {v_code}: {v_body}")
        else:
            job_id = str(v_body["id"])
            poll_deadline = time.monotonic() + (args.timeout_s or 600.0)
            while time.monotonic() < poll_deadline:
                p_code, job_state = http_json(f"{base}/v1/videos/{job_id}", timeout=15.0)
                st = job_state.get("status")
                if p_code != 200:
                    failures.append(f"GET /v1/videos/{job_id} returned HTTP {p_code}: {job_state}")
                    break
                if st == "completed":
                    break
                if st in ("failed", "cancelled"):
                    failures.append(f"video job {job_id} ended with status={st}: {job_state.get('error')}")
                    break
                time.sleep(0.5)
            else:
                failures.append(f"video job {job_id} timed out (last={job_state.get('status')})")

        h_before_code, h_before = http_json(f"{base}/health", timeout=15.0)
        f_code, f_body = http_json(f"{base}/free", method="POST", payload={}, timeout=60.0)
        h_after_code, h_after = http_json(f"{base}/health", timeout=15.0)

        res_after = h_after.get("residency") or {}
        host_after = int(res_after.get("host_resident_bytes", -1))
        vram_loaded_after = h_after.get("vram_loaded")
        if h_before_code != 200:
            failures.append(f"GET /health (before /free) returned HTTP {h_before_code}")
        if f_code != 200:
            failures.append(f"POST /free returned HTTP {f_code}: {f_body}")
        if h_after_code != 200:
            failures.append(f"GET /health (after /free) returned HTTP {h_after_code}")
        if vram_loaded_after is not False:
            failures.append(f"POST /free left vram_loaded={vram_loaded_after!r} (expected False)")
        if host_after != 0:
            failures.append(f"POST /free left non-zero residency.host_resident_bytes: {host_after} B")
        return {
            "passed": not failures,
            "failures": failures,
            "job": job_state,
            "health_before": h_before,
            "health_after": h_after,
            "log_path": str(log_path),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run lower-bound VRAM x RAM x Pin matrix (M0..M5) via profile_mem.py.")
    ap.add_argument("--cells", default="M0,M1,M2,M3,M4,M5", help="Comma-separated cell list (subset of M0..M5)")
    ap.add_argument("--tela-bin", type=Path, default=Path("build/tela"), help="Path to tela CLI binary")
    ap.add_argument("--balloon-bin", type=Path, default=Path("build/vram_balloon"), help="Path to vram_balloon binary")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint path (.safetensors / .gguf / index.json)")
    ap.add_argument("--models", type=Path, default=None, help="Models root directory (forwarded as --models)")
    ap.add_argument("--text-encoder", type=Path, default=None, help="Text encoder checkpoint path")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Tokenizer path")
    ap.add_argument("--turbo-vae", type=Path, default=None, help="MAGI-2 TurboVAED path")
    ap.add_argument("--audio-vae", type=Path, default=None, help="MAGI-2 AudioVae path")
    ap.add_argument("--audio-latent-stats", type=Path, default=None, help="MAGI-2 audio latent stats path")
    ap.add_argument("--prompt", default="A cinematic shot of waves crashing on a rocky coast at dusk.")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=896)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--decode", action="store_true", help="Enable VAE decode (.mp4 output instead of .safetensors latent)")
    ap.add_argument("--max-vram-leak-mb", type=float, default=16.0)
    ap.add_argument("--min-cosine", type=float, default=0.999, help="Min latent cosine for exact cells (M0,M1,M2,M4 vs M5)")
    ap.add_argument("--min-approx-cosine", type=float, default=0.95, help="Min latent cosine for approximate-cache cells (M3 vs M5)")
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--no-ram-cap", action="store_true", help="Skip systemd-run --ram-cap enforcement")
    ap.add_argument("--no-vram-balloon", action="store_true", help="Skip vram_balloon enforcement")
    ap.add_argument("--skip-serve", action="store_true", help="Skip M5 tela serve POST /free check")
    ap.add_argument("--extra", action="append", default=[], help="Additional key=value forwarded as --key value to tela")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for cell artifacts")
    ap.add_argument("--json", dest="json_path", type=Path, default=None, help="Write aggregate JSON report here")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands and exit 0 without running GPU jobs")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cell_names = [c.strip().upper() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in cell_names if c not in CELLS]
    if unknown:
        print(f"error: unknown cells {unknown} (expected subset of {list(CELLS)})", file=sys.stderr)
        return 2

    tmp_ctx = None
    if args.out_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="tela_vram_ram_matrix_")
        out_dir = Path(tmp_ctx.name)
    else:
        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    ext = ".mp4" if args.decode else ".safetensors"
    results: dict[str, dict[str, Any]] = {}
    all_passed = True

    try:
        for name in cell_names:
            spec = CELLS[name]
            out_path = out_dir / f"{name}_out{ext}"
            rep_json = out_dir / f"{name}_profile.json"
            render_cmd = build_render_cmd(args, spec, out_path)
            prof_cmd = build_profile_cmd(args, spec, render_cmd, rep_json)
            env = os.environ.copy()
            if spec.pin_limit_mb is not None:
                env["TELA_HOST_PIN_LIMIT_MB"] = str(spec.pin_limit_mb)
            else:
                env.pop("TELA_HOST_PIN_LIMIT_MB", None)

            if args.dry_run:
                pin_tag = f"TELA_HOST_PIN_LIMIT_MB={spec.pin_limit_mb} " if spec.pin_limit_mb is not None else ""
                print(f"[DRY-RUN {name}] {spec.desc}")
                print(f"  {pin_tag}{' '.join(prof_cmd)}")
                results[name] = {"cell": name, "desc": spec.desc, "dry_run": True, "command": prof_cmd}
                continue

            print(f"\n=== [{name}] {spec.desc} ===", flush=True)
            rc = subprocess.run(prof_cmd, env=env).returncode
            prof_data = json.loads(rep_json.read_text(encoding="utf-8")) if rep_json.is_file() else {}
            failures = list(prof_data.get("failures", []))
            if rc != 0 and not failures:
                failures.append(f"profile_mem exited with code {rc}")

            strict_res: dict[str, Any] | None = None
            if spec.check_strict_reject:
                strict_out = out_dir / f"{name}_strict{ext}"
                strict_cmd = build_render_cmd(args, spec, strict_out, extra_override=["--strict-fastpath"])
                s_proc = subprocess.run(strict_cmd, env=env, capture_output=True, text=True, timeout=args.timeout_s)
                combined = f"{s_proc.stdout}\n{s_proc.stderr}"
                matched = [tok for tok in STRICT_REJECT_TOKENS if tok in combined]
                strict_rejected = s_proc.returncode != 0 and bool(matched)
                strict_res = {
                    "rejected": strict_rejected,
                    "exit_code": s_proc.returncode,
                    "matched_tokens": matched,
                }
                if s_proc.returncode == 0:
                    failures.append("M4 --strict-fastpath unexpectedly succeeded under 256 MiB pin starvation")
                elif not matched:
                    tail = combined.strip().splitlines()[-3:]
                    failures.append(
                        f"M4 --strict-fastpath failed for unrelated reason (rc={s_proc.returncode}, tail={tail})"
                    )

            serve_res: dict[str, Any] | None = None
            if spec.check_serve_free and not args.skip_serve:
                serve_res = run_serve_free_check(args, out_dir)
                if not serve_res["passed"]:
                    failures.extend(serve_res["failures"])

            cell_ok = not failures
            if not cell_ok:
                all_passed = False
            results[name] = {
                "cell": name,
                "desc": spec.desc,
                "passed": cell_ok,
                "failures": failures,
                "output_path": str(out_path) if out_path.is_file() else None,
                "profile": prof_data,
                "strict_fastpath": strict_res,
                "serve_free": serve_res,
            }

        # Cosine parity vs M5 baseline when .safetensors latents are available.
        if not args.dry_run and not args.decode and "M5" in results and results["M5"].get("output_path"):
            ref_path = Path(results["M5"]["output_path"])
            for name, entry in results.items():
                if name == "M5" or not entry.get("output_path"):
                    continue
                spec = CELLS[name]
                thresh = args.min_approx_cosine if spec.approx_cache else args.min_cosine
                try:
                    scores = compare_latents(ref_path, Path(entry["output_path"]))
                except ValueError as err:
                    entry["failures"].append(str(err))
                    entry["passed"] = False
                    all_passed = False
                    continue
                entry["parity_cosine"] = scores
                for k, cos_v in scores.items():
                    if not math.isfinite(cos_v) or cos_v < thresh:
                        kind = "approx-cache" if spec.approx_cache else "exact"
                        entry["failures"].append(f"latent parity ({kind}) {k}: cos={cos_v:.6f} < {thresh}")
                        entry["passed"] = False
                        all_passed = False

        print("\n=== VRAM x RAM x Pin Matrix Summary ===")
        for name in cell_names:
            r = results[name]
            status = "DRY-RUN" if args.dry_run else ("PASS" if r["passed"] else "FAIL")
            parity = r.get("parity_cosine")
            parity_s = f" parity={parity}" if parity else ""
            print(f"  {name}: {status} — {r['desc']}{parity_s}")
            for f in r.get("failures", []):
                print(f"    FAIL -> {f}")

        if args.json_path is not None:
            args.json_path.parent.mkdir(parents=True, exist_ok=True)
            args.json_path.write_text(
                json.dumps({"schema_version": 1, "passed": all_passed, "cells": results}, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0 if all_passed else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

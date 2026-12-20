#!/usr/bin/env python3
"""Tier-3 Pairwise Canonical-Scene Real-Weights Pre-Tag GPU Gate for Tela.

Executes a pairwise canonical-scene suite over locked assets from
`docs/calibration/canonical_scenes.md`, verifies:
  - Golden latent (`tela_av_latent_v1`) and request (`--save-request`) parity via
    `scripts/compare_latents.py`
  - Zero unexpected `[tela:perf:warn]` fast-path fallbacks (fail-closed)
  - 0 MiB VRAM leak & 0 orphans via `scripts/profile_mem.py`
  - Stage timing / residency ratchet against a previous-tag JSON baseline

Exit codes:
  0 = PASS
  1 = REGRESSION / GATE FAILURE
  2 = ENV / CONFIG / MISSING-ASSET ERROR (fail closed)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compare_latents as cl  # noqa: E402

SCHEMA_VERSION = 1

DEFAULT_RATCHET_POLICY: dict[str, float] = {
    "max_dit_ratio": 1.08,
    "max_total_ratio": 1.10,
    "max_vram_leak_mb": 0.0,
    "max_orphans": 0,
    "max_heap_parks": 0,
    "max_text_evictions": 1,
}

CASE_ALLOWED_WARN_TAGS: dict[str, frozenset[str]] = {
    "C1_h3_tight_12g_streaming": frozenset({"streamed_blocks", "heap_parks"}),
}

CASE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "A1_h3_ref2va_crush_int8",
        "tiers": ("quick", "release"),
        "scene": "Scene 1 · 2 · crush (Ref2VA, seed 1489)",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        "optional_slots": ("pika_lora",),
        "compare_mode": "tight",
        "save_request": True,
        "seed": 1489,
    },
    {
        "id": "A2_h3_ref2va_nightcar_int8",
        "tiers": ("release",),
        "scene": "Scene 2 · 3 · Night Car (Ref2VA, seed 1490)",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_nightcar", "prompt_02_nightcar"),
        "optional_slots": ("pika_lora",),
        "compare_mode": "tight",
        "save_request": True,
        "seed": 1490,
    },
    {
        "id": "A3_h3_ugc_cara_quant_parity",
        "tiers": ("quick", "release"),
        "scene": "Scene 4 · Cara Bed Whisper (UGC speech quant parity, seed 42)",
        "required_slots": ("h3_ckpt", "cara_face", "prompt_04_cara"),
        "optional_slots": ("h3_ckpt_quant",),
        "compare_mode": "quant",
        "save_request": True,
        "seed": 42,
    },
    {
        "id": "B1_h3_image_diner_16mp",
        "tiers": ("quick", "release"),
        "scene": "H3-Image 1 · ig_01_diner_cara (16.82 MP, seed 101)",
        "required_slots": ("h3_image_ckpt", "cara_face", "prompt_05_diner"),
        "optional_slots": (),
        "compare_mode": "tight",
        "save_request": True,
        "seed": 101,
    },
    {
        "id": "B2_h3_image_t2i_16mp",
        "tiers": ("release",),
        "scene": "H3-Image 5 · ig_03_golden_hallway_t2i (16.82 MP T2I, seed 303)",
        "required_slots": ("h3_image_ckpt", "prompt_09_hallway_t2i"),
        "optional_slots": (),
        "compare_mode": "tight",
        "save_request": True,
        "seed": 303,
    },
    {
        "id": "C1_h3_tight_12g_streaming",
        "tiers": ("release",),
        "scene": "Scene 1 · 2 · crush under --vram-budget 12gb streaming",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        "optional_slots": ("pika_lora",),
        "compare_mode": "tight",
        "save_request": False,
        "seed": 1489,
    },
    {
        "id": "D1_ideogram4_decode_off",
        "tiers": ("release",),
        "scene": "Ideogram 4.6 --decode=off latent parity (1024x1024, seed 101)",
        "required_slots": ("ideogram4_ckpt", "prompt_09_hallway_t2i"),
        "optional_slots": ("ideogram4_vae", "ideogram4_text_encoder"),
        "compare_mode": "tight",
        "save_request": False,
        "seed": 101,
    },
    {
        "id": "E1_mem_leak_and_request_replay",
        "tiers": ("quick", "release"),
        "scene": "profile_mem 0 MiB VRAM leak + --request replay latent parity",
        "required_slots": ("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        "optional_slots": ("pika_lora",),
        "compare_mode": "tight",
        "save_request": True,
        "seed": 1489,
    },
)

PERF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
WARN_KEY_RE = re.compile(r"^([A-Za-z0-9_]+)(?:=|\()")


def _strip_suffix_float(raw: str, suffix: str) -> float | None:
    s = raw[: -len(suffix)] if suffix and raw.endswith(suffix) else raw
    try:
        return float(s)
    except ValueError:
        return None


def parse_perf_lines(stderr_text: str) -> dict[str, Any]:
    """Parse canonical [tela:perf] and [tela:perf:warn] lines from stderr."""
    records: list[dict[str, Any]] = []
    warns: list[str] = []
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if "[tela:perf:warn]" in line:
            _, _, body = line.partition("[tela:perf:warn]")
            msg = body.strip()
            if msg:
                warns.append(msg)
            continue
        if "[tela:perf]" not in line:
            continue
        _, _, body = line.partition("[tela:perf]")
        fields = dict(PERF_KV_RE.findall(body))
        streamed = 0
        total_blocks = 0
        if "streamed_blocks" in fields and "/" in fields["streamed_blocks"]:
            s_part, t_part = fields["streamed_blocks"].split("/", 1)
            if s_part.isdigit() and t_part.isdigit():
                streamed = int(s_part)
                total_blocks = int(t_part)
        rec: dict[str, Any] = {
            "qkv_chunk": fields.get("qkv_chunk", "N/A"),
            "quant_norm": fields.get("quant_norm", "N/A"),
            "attn_gate": fields.get("attn_gate", "N/A"),
            "swiglu_quant": fields.get("swiglu_quant", "N/A"),
            "mlp_gate": fields.get("mlp_gate", "N/A"),
            "text_evictions": int(fields["text_evictions"]) if fields.get("text_evictions", "").isdigit() else 0,
            "heap_parks": int(fields["heap_parks"]) if fields.get("heap_parks", "").isdigit() else 0,
            "streamed_blocks": streamed,
            "total_blocks": total_blocks,
            "overlap_encode": fields.get("overlap_encode", "N/A"),
            "enc_s": _strip_suffix_float(fields.get("enc", ""), "s") or 0.0,
            "dit_s": _strip_suffix_float(fields.get("dit", ""), "s") or 0.0,
            "vae_s": _strip_suffix_float(fields.get("vae", ""), "s") or 0.0,
            "total_s": _strip_suffix_float(fields.get("total", ""), "s") or 0.0,
            "vram_plan": fields.get("vram_plan", ""),
        }
        records.append(rec)
    return {"records": records, "perf_warns": warns}


def filter_unexpected_perf_warns(
    warns: list[str],
    allowed_tags: frozenset[str] = frozenset(),
) -> list[str]:
    """Split semicolon-delimited [tela:perf:warn] items and reject any unexpected tag."""
    unexpected: list[str] = []
    for raw in warns:
        for part in str(raw).split(";"):
            item = part.strip()
            if not item:
                continue
            m = WARN_KEY_RE.match(item)
            if m and m.group(1) in allowed_tags:
                continue
            unexpected.append(item)
    return unexpected


def evaluate_case_floors(
    case_id: str,
    metrics: dict[str, Any],
    policy: dict[str, float] | None = None,
) -> list[str]:
    """Evaluate non-negotiable release floors on one case result (fail-closed)."""
    pol = {**DEFAULT_RATCHET_POLICY, **(policy or {})}
    failures: list[str] = []

    if metrics.get("status") == "ERROR":
        return [f"{case_id}: execution error: {metrics.get('error', 'unknown')}"]

    allowed_tags = CASE_ALLOWED_WARN_TAGS.get(case_id, frozenset())
    unexpected_warns = filter_unexpected_perf_warns(metrics.get("perf_warns") or [], allowed_tags)
    if unexpected_warns:
        failures.append(f"{case_id}: unexpected [tela:perf:warn]: {unexpected_warns}")

    if "heap_parks" in metrics and "heap_parks" not in allowed_tags:
        if int(metrics["heap_parks"]) > int(pol["max_heap_parks"]):
            failures.append(
                f"{case_id}: heap_parks={int(metrics['heap_parks'])} > {int(pol['max_heap_parks'])}"
            )

    if "latent_compare" in metrics and metrics["latent_compare"] is not None:
        lc = metrics["latent_compare"]
        if not bool(lc.get("passed")):
            failures.append(f"{case_id}: latent comparison failed: {lc.get('failures', [])}")

    if "request_compare" in metrics and metrics["request_compare"] is not None:
        rc = metrics["request_compare"]
        if not bool(rc.get("passed")):
            failures.append(f"{case_id}: request comparison failed: {rc.get('failures', [])}")

    if "vram_leak_mb" in metrics and metrics["vram_leak_mb"] is not None:
        leak = float(metrics["vram_leak_mb"])
        if leak > float(pol["max_vram_leak_mb"]):
            failures.append(f"{case_id}: vram_leak_mb={leak:.2f} > {float(pol['max_vram_leak_mb']):.2f}")

    if "orphan_count" in metrics and metrics["orphan_count"] is not None:
        if int(metrics["orphan_count"]) > int(pol["max_orphans"]):
            failures.append(f"{case_id}: orphan_count={int(metrics['orphan_count'])} > {int(pol['max_orphans'])}")

    if metrics.get("oom_killed"):
        failures.append(f"{case_id}: cgroup OOM kill detected")

    return failures


def compare_against_baseline(
    current_cases: dict[str, dict[str, Any]],
    baseline_doc: dict[str, Any],
    policy_override: dict[str, float] | None = None,
) -> list[str]:
    """Compare current run results against a recorded JSON baseline (fail-closed)."""
    if int(baseline_doc.get("schema_version") or 0) != SCHEMA_VERSION:
        return [f"baseline schema_version={baseline_doc.get('schema_version')!r} != {SCHEMA_VERSION}"]
    if baseline_doc.get("dry_run"):
        return ["baseline JSON was produced by --dry-run (refusing non-measured baseline)"]
    base_cases = baseline_doc.get("cases")
    if not isinstance(base_cases, dict) or not base_cases:
        return ["baseline JSON missing non-empty 'cases' object"]

    pol = {
        **DEFAULT_RATCHET_POLICY,
        **(baseline_doc.get("ratchet_policy") or {}),
        **(policy_override or {}),
    }
    failures: list[str] = []

    for cid, b in base_cases.items():
        if cid not in current_cases:
            failures.append(f"{cid}: present in baseline but missing from current run")
            continue
        cur = current_cases[cid]
        if cur.get("status") == "SKIPPED":
            failures.append(f"{cid}: present in baseline but skipped in current run")
            continue

        if "dit_s" in b and float(b["dit_s"]) > 0.0:
            base_v = float(b["dit_s"])
            cur_v = float(cur.get("dit_s") or 0.0)
            limit = base_v * float(pol["max_dit_ratio"])
            if cur_v > limit:
                failures.append(
                    f"{cid}: dit_s={cur_v:.3f}s > {pol['max_dit_ratio']:.2f}x baseline ({base_v:.3f}s, max={limit:.3f}s)"
                )

        if "total_s" in b and float(b["total_s"]) > 0.0:
            base_v = float(b["total_s"])
            cur_v = float(cur.get("total_s") or 0.0)
            limit = base_v * float(pol["max_total_ratio"])
            if cur_v > limit:
                failures.append(
                    f"{cid}: total_s={cur_v:.3f}s > {pol['max_total_ratio']:.2f}x baseline ({base_v:.3f}s, max={limit:.3f}s)"
                )

        if "streamed_blocks" in b and cur.get("streamed_blocks") is not None:
            if int(cur["streamed_blocks"]) > int(b["streamed_blocks"]):
                failures.append(
                    f"{cid}: streamed_blocks={int(cur['streamed_blocks'])} > baseline {int(b['streamed_blocks'])}"
                )

        base_lat = b.get("latent_path")
        cur_lat = cur.get("latent_path")
        if base_lat and cur_lat and Path(base_lat).is_file() and Path(cur_lat).is_file():
            mode = str(cur.get("compare_mode") or b.get("compare_mode") or "tight")
            rep = cl.compare_files(Path(base_lat), Path(cur_lat), mode=mode)
            cur["baseline_latent_compare"] = rep
            if not rep["passed"]:
                failures.append(f"{cid}: golden latent drift vs baseline ({mode}): {rep['failures']}")

        base_req = b.get("request_path")
        cur_req = cur.get("request_path")
        if base_req and cur_req and Path(base_req).is_file() and Path(cur_req).is_file():
            rep_req = cl.compare_files(Path(base_req), Path(cur_req), mode="tight")
            cur["baseline_request_compare"] = rep_req
            if not rep_req["passed"]:
                failures.append(f"{cid}: golden request/text drift vs baseline: {rep_req['failures']}")

    return failures


def load_and_resolve_manifest(manifest_path: Path) -> dict[str, Path]:
    """Load asset/checkpoint manifest JSON and expand env vars and ~."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    slots = raw.get("assets", raw.get("models", raw)) if isinstance(raw, dict) else {}
    if not isinstance(slots, dict):
        raise ValueError("manifest JSON must be an object mapping slot -> path")
    resolved: dict[str, Path] = {}
    for k, v in slots.items():
        if not isinstance(v, str) or not v.strip():
            continue
        resolved[str(k)] = Path(os.path.expanduser(os.path.expandvars(v.strip())))
    return resolved


def select_cases(tier: str, filter_ids: list[str] | None = None) -> list[dict[str, Any]]:
    wanted = {c.strip() for c in (filter_ids or []) if c.strip()}
    selected: list[dict[str, Any]] = []
    for spec in CASE_SPECS:
        if tier not in spec["tiers"] and not wanted:
            continue
        if wanted and spec["id"] not in wanted:
            continue
        selected.append(spec)
    return selected


def validate_manifest_for_cases(
    manifest: dict[str, Path],
    cases: list[dict[str, Any]],
    *,
    tier: str,
    allow_missing: bool,
    check_exists: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Validate required manifest slots for selected cases (fail closed in release mode)."""
    runnable: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    errors: list[str] = []

    if tier == "release" and allow_missing:
        errors.append("--allow-missing is forbidden with --tier release (must fail closed)")
        return [], {}, errors

    for spec in cases:
        missing: list[str] = []
        for slot in spec["required_slots"]:
            p = manifest.get(slot)
            if p is None:
                missing.append(f"{slot} (not in manifest)")
            elif check_exists and not p.exists():
                missing.append(f"{slot} (missing path: {p})")
        if missing:
            reason = "missing required assets: " + ", ".join(missing)
            if allow_missing and tier == "quick":
                skipped[spec["id"]] = reason
            else:
                errors.append(f"{spec['id']}: {reason}")
        else:
            runnable.append(spec)
    return runnable, skipped, errors


def build_case_commands(
    spec: dict[str, Any],
    manifest: dict[str, Path],
    tela_bin: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Construct exact canonical `tela render` command(s) for a release-gate case."""
    cid = spec["id"]
    out_lat = work_dir / f"{cid}_latent.safetensors"
    out_req = work_dir / f"{cid}_request.safetensors"
    models_args: list[str] = []
    if "models_dir" in manifest:
        models_args = ["--models", str(manifest["models_dir"])]

    if cid in ("A1_h3_ref2va_crush_int8", "C1_h3_tight_12g_streaming"):
        cmd = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_ckpt"]),
            "--quant",
            "dit=int8",
            "--quant",
            "text=int8",
            "--ref",
            f"{manifest['dama_sheet']}:0.92mp",
            "--ref",
            str(manifest["guide_crush"]),
            "--prompt",
            f"@{manifest['prompt_01_crush']}",
            "--size",
            "0.92mp",
            "--frames",
            "73",
            "--audio",
            "forced",
            "--seed",
            "1489",
            "--spark",
            "on",
            "--knots",
            "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
            "--strict-fastpath",
            "on",
            "--decode=off",
            "-o",
            str(out_lat),
        ]
        if "pika_lora" in manifest:
            cmd.extend(["--lora", f"{manifest['pika_lora']}:1.0"])
        if spec.get("save_request"):
            cmd.extend(["--save-request", str(out_req)])
        if cid == "C1_h3_tight_12g_streaming":
            cmd.extend(["--vram-budget", "12gb"])
        return {"commands": [cmd], "latent_path": out_lat, "request_path": out_req if spec.get("save_request") else None}

    if cid == "A2_h3_ref2va_nightcar_int8":
        cmd = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_ckpt"]),
            "--quant",
            "dit=int8",
            "--quant",
            "text=int8",
            "--ref",
            f"{manifest['dama_sheet']}:0.92mp",
            "--ref",
            str(manifest["guide_nightcar"]),
            "--prompt",
            f"@{manifest['prompt_02_nightcar']}",
            "--size",
            "0.92mp",
            "--frames",
            "73",
            "--audio",
            "forced",
            "--seed",
            "1490",
            "--spark",
            "on",
            "--knots",
            "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
            "--strict-fastpath",
            "on",
            "--decode=off",
            "--save-request",
            str(out_req),
            "-o",
            str(out_lat),
        ]
        if "pika_lora" in manifest:
            cmd.extend(["--lora", f"{manifest['pika_lora']}:1.0"])
        return {"commands": [cmd], "latent_path": out_lat, "request_path": out_req}

    if cid == "A3_h3_ugc_cara_quant_parity":
        cmd = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_ckpt"]),
            "--quant",
            "dit=int8",
            "--quant",
            "text=int8",
            "--ref",
            str(manifest["cara_face"]),
            "--ref-tokens",
            "full",
            "--prompt",
            f"@{manifest['prompt_04_cara']}",
            "--size",
            "736x1312",
            "--frames",
            "73",
            "--audio",
            "generate",
            "--seed",
            "42",
            "--strict-fastpath",
            "on",
            "--decode=off",
            "--save-request",
            str(out_req),
            "-o",
            str(out_lat),
        ]
        return {"commands": [cmd], "latent_path": out_lat, "request_path": out_req}

    if cid == "B1_h3_image_diner_16mp":
        cmd = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_image_ckpt"]),
            "--quant",
            "text=int8",
            "--lora",
            "none",
            "--image-vae",
            "auto",
            "--spark",
            "on",
            "--ref",
            f"{manifest['cara_face']}:640x768",
            "--prompt",
            f"@{manifest['prompt_05_diner']}",
            "--size",
            "3552x4736",
            "--frames",
            "1",
            "--audio",
            "none",
            "--seed",
            "101",
            "--strict-fastpath",
            "on",
            "--decode=off",
            "--save-request",
            str(out_req),
            "-o",
            str(out_lat),
        ]
        return {"commands": [cmd], "latent_path": out_lat, "request_path": out_req}

    if cid == "B2_h3_image_t2i_16mp":
        cmd = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_image_ckpt"]),
            "--quant",
            "text=int8",
            "--lora",
            "none",
            "--image-vae",
            "auto",
            "--spark",
            "on",
            "--prompt",
            f"@{manifest['prompt_09_hallway_t2i']}",
            "--size",
            "3552x4736",
            "--frames",
            "1",
            "--audio",
            "none",
            "--seed",
            "303",
            "--strict-fastpath",
            "on",
            "--decode=off",
            "--save-request",
            str(out_req),
            "-o",
            str(out_lat),
        ]
        return {"commands": [cmd], "latent_path": out_lat, "request_path": out_req}

    if cid == "D1_ideogram4_decode_off":
        cmd = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["ideogram4_ckpt"]),
            "--prompt",
            f"@{manifest['prompt_09_hallway_t2i']}",
            "--size",
            "1024x1024",
            "--seed",
            "101",
            "--decode=off",
            "-o",
            str(out_lat),
        ]
        if "ideogram4_vae" in manifest:
            cmd.extend(["--vae", str(manifest["ideogram4_vae"])])
        if "ideogram4_text_encoder" in manifest:
            cmd.extend(["--text-encoder", str(manifest["ideogram4_text_encoder"])])
        return {"commands": [cmd], "latent_path": out_lat, "request_path": None}

    if cid == "E1_mem_leak_and_request_replay":
        replay_lat = work_dir / f"{cid}_replay_latent.safetensors"
        mem_json = work_dir / f"{cid}_profile_mem.json"
        cmd_gen = [
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_ckpt"]),
            "--quant",
            "dit=int8",
            "--quant",
            "text=int8",
            "--ref",
            f"{manifest['dama_sheet']}:0.92mp",
            "--ref",
            str(manifest["guide_crush"]),
            "--prompt",
            f"@{manifest['prompt_01_crush']}",
            "--size",
            "0.92mp",
            "--frames",
            "73",
            "--audio",
            "forced",
            "--seed",
            "1489",
            "--spark",
            "on",
            "--knots",
            "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
            "--strict-fastpath",
            "on",
            "--decode=off",
            "--save-request",
            str(out_req),
            "-o",
            str(out_lat),
        ]
        if "pika_lora" in manifest:
            cmd_gen.extend(["--lora", f"{manifest['pika_lora']}:1.0"])
        cmd_replay = [
            sys.executable,
            str(ROOT / "scripts/profile_mem.py"),
            "--max-vram-leak-mb",
            "0",
            "--forbid-nonzero",
            "--forbid-oom",
            "--forbid-orphans",
            "--json",
            str(mem_json),
            "--",
            str(tela_bin),
            "render",
            *models_args,
            "--checkpoint",
            str(manifest["h3_ckpt"]),
            "--quant",
            "dit=int8",
            "--request",
            str(out_req),
            "-o",
            str(replay_lat),
        ]
        return {
            "commands": [cmd_gen, cmd_replay],
            "latent_path": out_lat,
            "replay_latent_path": replay_lat,
            "request_path": out_req,
            "profile_mem_json": mem_json,
        }

    raise ValueError(f"unknown release gate case id: {cid}")


def run_case(
    spec: dict[str, Any],
    manifest: dict[str, Path],
    tela_bin: Path,
    work_dir: Path,
    *,
    dry_run: bool,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Execute one release gate case (or construct its dry-run plan)."""
    cid = spec["id"]
    plan = build_case_commands(spec, manifest, tela_bin, work_dir)
    base: dict[str, Any] = {
        "id": cid,
        "scene": spec["scene"],
        "compare_mode": spec["compare_mode"],
        "commands": plan["commands"],
        "latent_path": str(plan["latent_path"]),
        "request_path": str(plan["request_path"]) if plan.get("request_path") else None,
    }
    if dry_run:
        base["status"] = "DRY_RUN"
        return base

    all_warns: list[str] = []
    last_perf: dict[str, Any] = {}
    for cmd in plan["commands"]:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            base["status"] = "ERROR"
            base["error"] = f"command failed to launch: {exc}"
            return base
        parsed = parse_perf_lines(proc.stderr)
        all_warns.extend(parsed["perf_warns"])
        if parsed["records"]:
            last_perf = parsed["records"][-1]
        if proc.returncode != 0:
            base["status"] = "ERROR"
            base["error"] = f"rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[-400:]}"
            base["perf_warns"] = all_warns
            return base

    base.update(last_perf)
    base["perf_warns"] = all_warns

    if plan.get("profile_mem_json") and Path(plan["profile_mem_json"]).is_file():
        pm_doc = json.loads(Path(plan["profile_mem_json"]).read_text(encoding="utf-8"))
        runs = pm_doc.get("runs") or []
        if runs:
            r0 = runs[-1]
            base["vram_leak_mb"] = r0.get("vram_leak_mb")
            base["peak_vram_mb"] = r0.get("peak_vram_mb")
            base["orphan_count"] = r0.get("orphan_count", 0)
            base["oom_killed"] = bool(r0.get("oom_killed", False))

    if plan.get("replay_latent_path") and Path(plan["replay_latent_path"]).is_file():
        rep = cl.compare_files(
            Path(plan["latent_path"]),
            Path(plan["replay_latent_path"]),
            mode=spec["compare_mode"],
            explicit_tensors=["video"],
        )
        base["latent_compare"] = rep

    base["status"] = "PASS"
    return base


def _git_rev() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tier-3 Pairwise Canonical-Scene GPU Release Gate for Tela.")
    p.add_argument("--manifest", required=True, type=Path, help="JSON mapping canonical asset/checkpoint slots to paths")
    p.add_argument(
        "--tela-bin",
        type=Path,
        default=ROOT / "native/build/sm89/tela",
        help="Path to built `tela` CLI binary",
    )
    p.add_argument("--tier", choices=("quick", "release"), default="quick", help="Case suite tier (default: quick)")
    p.add_argument("--case", action="append", default=None, help="Filter to specific case ID(s)")
    p.add_argument("--work-dir", type=Path, default=None, help="Directory for golden latents/requests (default: temp)")
    p.add_argument("--dry-run", action="store_true", help="Validate manifest and print commands without launching GPU")
    p.add_argument("--allow-missing", action="store_true", help="Skip missing assets in --tier quick (forbidden in release)")
    p.add_argument("--record-baseline", type=Path, default=None, help="Write measured baseline JSON to this path")
    p.add_argument("--compare-baseline", type=Path, default=None, help="Ratchet results against a previous baseline JSON")
    p.add_argument("--json-out", type=Path, default=None, help="Write full gate receipt JSON to this path")
    p.add_argument("--timeout-s", type=float, default=900.0, help="Per-command timeout in seconds")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.record_baseline and args.dry_run:
        print("release_gate_gpu: error: --record-baseline cannot be used with --dry-run", file=sys.stderr)
        return 2

    try:
        manifest = load_and_resolve_manifest(args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"release_gate_gpu: error loading manifest: {exc}", file=sys.stderr)
        return 2

    selected = select_cases(args.tier, args.case)
    if not selected:
        print("release_gate_gpu: error: no matching cases selected", file=sys.stderr)
        return 2

    runnable, skipped, manifest_errors = validate_manifest_for_cases(
        manifest,
        selected,
        tier=args.tier,
        allow_missing=args.allow_missing,
        check_exists=not args.dry_run,
    )
    if manifest_errors:
        for err in manifest_errors:
            print(f"release_gate_gpu: manifest error: {err}", file=sys.stderr)
        return 2

    if not args.dry_run and not args.tela_bin.is_file():
        print(f"release_gate_gpu: error: tela binary not found: {args.tela_bin}", file=sys.stderr)
        return 2

    tmp_ctx = tempfile.TemporaryDirectory(prefix="tela_release_gate_") if args.work_dir is None else None
    work_dir = args.work_dir if args.work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        cases_out: dict[str, dict[str, Any]] = {}
        failures: list[str] = []
        for cid, reason in skipped.items():
            cases_out[cid] = {"id": cid, "status": "SKIPPED", "reason": reason}

        for spec in runnable:
            res = run_case(spec, manifest, args.tela_bin, work_dir, dry_run=args.dry_run, timeout_s=args.timeout_s)
            if not args.dry_run:
                case_fails = evaluate_case_floors(spec["id"], res)
                if case_fails:
                    res["status"] = "FAIL"
                    res["failures"] = case_fails
                    failures.extend(case_fails)
            cases_out[spec["id"]] = res

        if args.compare_baseline is not None and not args.dry_run:
            try:
                base_doc = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"release_gate_gpu: error reading baseline: {exc}", file=sys.stderr)
                return 2
            failures.extend(compare_against_baseline(cases_out, base_doc))

        receipt: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_rev": _git_rev(),
            "tier": args.tier,
            "dry_run": bool(args.dry_run),
            "ratchet_policy": DEFAULT_RATCHET_POLICY,
            "passed": len(failures) == 0,
            "cases": cases_out,
            "failures": failures,
        }

        for cid, res in cases_out.items():
            print(f"[release_gate_gpu] {cid:<32} status={res['status']}")
            if args.dry_run and res.get("commands"):
                for cmd in res["commands"]:
                    print(f"    $ {' '.join(cmd)}")
        if failures:
            print("[release_gate_gpu] FAILURES:")
            for msg in failures:
                print(f"  - {msg}")

        for out_path in (args.json_out, args.record_baseline):
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
                tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, out_path)

        return 0 if not failures else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

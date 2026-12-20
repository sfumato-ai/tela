#!/usr/bin/env python3
"""Standalone golden latent & request safetensors comparator (zero torch dependency).

Uses numpy for vectorized speed when installed and falls back cleanly to pure Python
stdlib (`struct`/`array`/`math`) when numpy is absent. Compares `tela_av_latent_v1`
outputs (`video`, `audio`) and dumped `request.safetensors` bundles (`text`,
`cond_video`, `cond_audio`, `video`, `audio`) across `exact`, `tight`, and `quant`.

Exit codes:
  0 = PASS
  1 = FAIL (threshold breach, missing/shape-mismatched tensor, or NaN/Inf)
  2 = ERROR (invalid CLI arguments, unreadable or malformed safetensors file)
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - covered on minimal stdlib-only hosts
    np = None

SCHEMA_VERSION = 1
MAX_HEADER_BYTES = 128 * 1024 * 1024
GOLDEN_TENSOR_KEYS: tuple[str, ...] = ("video", "audio", "text", "cond_video", "cond_audio")

MODE_THRESHOLDS: dict[str, dict[str, Any]] = {
    "exact": {
        "require_sha256": True,
        "require_same_dtype": True,
        "max_abs": 0.0,
        "rmse": 0.0,
        "rel_l2": 0.0,
        "global_cos": 1.0,
        "min_row_cos": 1.0,
    },
    "tight": {
        "require_sha256": False,
        "require_same_dtype": False,
        "max_abs": 1e-2,
        "max_abs_lowprec": 6.25e-2,
        "rmse": 2e-3,
        "rel_l2": 5e-3,
        "global_cos": 0.9999,
        "min_row_cos": 0.999,
    },
    "quant": {
        "require_sha256": False,
        "require_same_dtype": False,
        "max_abs": 0.5,
        "rmse": 5e-2,
        "rel_l2": 8e-2,
        "global_cos": 0.995,
        "min_row_cos": 0.99,
    },
}

_DTYPE_SPECS: dict[str, tuple[int, str, str | None]] = {
    "BOOL": (1, "?", "bool"),
    "U8": (1, "B", "<u1"),
    "I8": (1, "b", "<i1"),
    "U16": (2, "H", "<u2"),
    "I16": (2, "h", "<i2"),
    "F16": (2, "e", "<f2"),
    "BF16": (2, "H", None),
    "U32": (4, "I", "<u4"),
    "I32": (4, "i", "<i4"),
    "F32": (4, "f", "<f4"),
    "U64": (8, "Q", "<u8"),
    "I64": (8, "q", "<i8"),
    "F64": (8, "d", "<f8"),
}


class SafetensorsFormatError(ValueError):
    """Raised when a safetensors file is truncated, corrupt, or unsupported."""


def decode_bf16_list(raw: bytes) -> list[float]:
    """Decode little-endian IEEE-754 BF16 bytes into a list of Python floats (stdlib)."""
    if not raw:
        return []
    n = len(raw) // 2
    u16 = array.array("H")
    u16.frombytes(raw)
    if sys.byteorder != "little":
        u16.byteswap()
    u32 = array.array("I", (v << 16 for v in u16))
    if sys.byteorder != "little":
        u32.byteswap()
    return list(struct.unpack(f"<{n}f", u32.tobytes()))


def encode_bf16_values(values: list[float] | tuple[float, ...] | Any) -> bytes:
    """Round float32 values to IEEE-754 BF16 (round-to-nearest-even) bytes."""
    if np is not None and isinstance(values, np.ndarray):
        f32 = np.ascontiguousarray(values, dtype="<f4")
        u32 = f32.view("<u4").astype(np.uint64, copy=False)
        is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
        lsb = (u32 >> 16) & 1
        rounded = (u32 + 0x7FFF + lsb) >> 16
        nan_bits = (u32 >> 16) | 0x0040
        return np.where(is_nan, nan_bits, rounded).astype("<u2").tobytes()
    flat = [float(x) for x in values]
    if not flat:
        return b""
    f32_bytes = struct.pack(f"<{len(flat)}f", *flat)
    u32s = struct.unpack(f"<{len(flat)}I", f32_bytes)
    out = array.array("H")
    for u in u32s:
        if (u & 0x7FFFFFFF) > 0x7F800000:
            out.append(((u >> 16) | 0x0040) & 0xFFFF)
        else:
            lsb = (u >> 16) & 1
            out.append(((u + 0x7FFF + lsb) >> 16) & 0xFFFF)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _decode_to_f64_numpy(raw: bytes, dtype: str, shape: tuple[int, ...]) -> Any:
    assert np is not None
    if not raw:
        return np.empty(shape, dtype=np.float64)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view("<f4").reshape(shape).astype(np.float64)
    _, _, np_code = _DTYPE_SPECS[dtype]
    assert np_code is not None
    return np.frombuffer(raw, dtype=np.dtype(np_code)).reshape(shape).astype(np.float64)


def _decode_to_f64_stdlib(raw: bytes, dtype: str) -> list[float]:
    if not raw:
        return []
    if dtype == "BF16":
        return decode_bf16_list(raw)
    elem_size, fmt_char, _ = _DTYPE_SPECS[dtype]
    n = len(raw) // elem_size
    vals = struct.unpack(f"<{n}{fmt_char}", raw)
    return [float(v) for v in vals]


def load_safetensors(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Read a safetensors file into metadata and per-tensor descriptors + raw bytes."""
    if not path.is_file():
        raise SafetensorsFormatError(f"file not found: {path}")
    data = path.read_bytes()
    if len(data) < 8:
        raise SafetensorsFormatError(f"{path}: truncated header length ({len(data)} bytes)")
    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > len(data):
        raise SafetensorsFormatError(f"{path}: invalid header length {header_len}")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsFormatError(f"{path}: malformed JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsFormatError(f"{path}: header must be a JSON object")

    payload = memoryview(data)[8 + header_len :]
    payload_len = len(payload)
    metadata: dict[str, str] = {}
    tensors: dict[str, dict[str, Any]] = {}

    for key, entry in header.items():
        if key == "__metadata__":
            if isinstance(entry, dict):
                metadata = {str(k): str(v) for k, v in entry.items()}
            continue
        if not isinstance(entry, dict):
            raise SafetensorsFormatError(f"{path}: tensor {key!r} entry must be an object")
        dtype = str(entry.get("dtype", "")).upper()
        if dtype not in _DTYPE_SPECS:
            raise SafetensorsFormatError(f"{path}: tensor {key!r} has unsupported dtype {dtype!r}")
        shape_raw = entry.get("shape")
        if not isinstance(shape_raw, list) or any(not isinstance(d, int) or d < 0 for d in shape_raw):
            raise SafetensorsFormatError(f"{path}: tensor {key!r} has invalid shape {shape_raw!r}")
        shape = tuple(int(d) for d in shape_raw)
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) for x in offsets)
        ):
            raise SafetensorsFormatError(f"{path}: tensor {key!r} has invalid data_offsets {offsets!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_len:
            raise SafetensorsFormatError(
                f"{path}: tensor {key!r} offsets [{start}, {end}] out of range [0, {payload_len}]"
            )
        elem_size, _, _ = _DTYPE_SPECS[dtype]
        numel = math.prod(shape) if shape else 1
        expected_bytes = numel * elem_size
        if (end - start) != expected_bytes:
            raise SafetensorsFormatError(
                f"{path}: tensor {key!r} byte length {end - start} != expected {expected_bytes}"
            )
        raw = bytes(payload[start:end])
        tensors[str(key)] = {
            "dtype": dtype,
            "shape": list(shape),
            "numel": int(numel),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "raw": raw,
        }
    return tensors, metadata


def write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...] | list[int], Any]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a safetensors file from (dtype, shape, flat_values_or_ndarray) entries."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_raw, shape_in, values) in tensors.items():
        dtype = dtype_raw.upper()
        if dtype not in _DTYPE_SPECS:
            raise ValueError(f"unsupported dtype {dtype!r}")
        shape = [int(d) for d in shape_in]
        elem_size, fmt_char, np_code = _DTYPE_SPECS[dtype]
        if dtype == "BF16":
            raw = encode_bf16_values(values)
        elif np is not None and isinstance(values, np.ndarray):
            assert np_code is not None
            raw = np.ascontiguousarray(values, dtype=np.dtype(np_code)).tobytes()
        elif isinstance(values, (bytes, bytearray, memoryview)):
            raw = bytes(values)
        else:
            seq = list(values)
            raw = struct.pack(f"<{len(seq)}{fmt_char}", *seq) if seq else b""
        expected = (math.prod(shape) if shape else 1) * elem_size
        if len(raw) != expected:
            raise ValueError(f"tensor {name!r}: byte length {len(raw)} != expected {expected} for {dtype} {shape}")
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    os.replace(tmp_path, path)


def _metrics_numpy(
    raw_b: bytes, dtype_b: str, raw_a: bytes, dtype_a: str, shape: tuple[int, ...]
) -> tuple[dict[str, Any] | None, str | None]:
    arr_b = _decode_to_f64_numpy(raw_b, dtype_b, shape)
    arr_a = _decode_to_f64_numpy(raw_a, dtype_a, shape)
    nf_b = int(arr_b.size - np.count_nonzero(np.isfinite(arr_b)))
    nf_a = int(arr_a.size - np.count_nonzero(np.isfinite(arr_a)))
    if nf_b > 0 or nf_a > 0:
        return None, f"non-finite values detected (before={nf_b}, after={nf_a})"
    if arr_b.size == 0:
        return {
            "max_abs": 0.0,
            "rmse": 0.0,
            "rel_l2": 0.0,
            "global_cos": 1.0,
            "min_row_cos": 1.0 if len(shape) == 2 else None,
        }, None
    diff = arr_a - arr_b
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    norm_b = float(np.linalg.norm(arr_b))
    norm_a = float(np.linalg.norm(arr_a))
    norm_d = float(np.linalg.norm(diff))
    rel_l2 = (0.0 if norm_d == 0.0 else float("inf")) if norm_b == 0.0 else (norm_d / norm_b)
    if max_abs == 0.0 or (norm_b == 0.0 and norm_a == 0.0):
        global_cos = 1.0
    elif norm_b == 0.0 or norm_a == 0.0:
        global_cos = 0.0
    else:
        global_cos = float(np.clip(np.dot(arr_b.ravel(), arr_a.ravel()) / (norm_b * norm_a), -1.0, 1.0))

    min_row_cos: float | None = None
    if len(shape) == 2:
        rows, cols = shape
        if rows == 0 or cols == 0 or max_abs == 0.0:
            min_row_cos = 1.0
        else:
            row_eq = np.all(arr_b == arr_a, axis=1)
            dots = np.sum(arr_b * arr_a, axis=1)
            nb = np.linalg.norm(arr_b, axis=1)
            na = np.linalg.norm(arr_a, axis=1)
            denom = nb * na
            both_zero = (nb == 0.0) & (na == 0.0)
            one_zero = (denom == 0.0) & (~both_zero)
            cos = np.empty(rows, dtype=np.float64)
            nz = denom > 0.0
            cos[nz] = np.clip(dots[nz] / denom[nz], -1.0, 1.0)
            cos[both_zero | row_eq] = 1.0
            cos[one_zero & (~row_eq)] = 0.0
            min_row_cos = float(np.min(cos))
    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "global_cos": global_cos,
        "min_row_cos": min_row_cos,
    }, None


def _metrics_stdlib(
    raw_b: bytes, dtype_b: str, raw_a: bytes, dtype_a: str, shape: tuple[int, ...]
) -> tuple[dict[str, Any] | None, str | None]:
    vals_b = _decode_to_f64_stdlib(raw_b, dtype_b)
    vals_a = _decode_to_f64_stdlib(raw_a, dtype_a)
    nf_b = sum(1 for v in vals_b if not math.isfinite(v))
    nf_a = sum(1 for v in vals_a if not math.isfinite(v))
    if nf_b > 0 or nf_a > 0:
        return None, f"non-finite values detected (before={nf_b}, after={nf_a})"
    n = len(vals_b)
    if n == 0:
        return {
            "max_abs": 0.0,
            "rmse": 0.0,
            "rel_l2": 0.0,
            "global_cos": 1.0,
            "min_row_cos": 1.0 if len(shape) == 2 else None,
        }, None
    max_abs = 0.0
    sum_d2 = 0.0
    sum_b2 = 0.0
    sum_a2 = 0.0
    dot_ba = 0.0
    for vb, va in zip(vals_b, vals_a):
        d = va - vb
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad
        sum_d2 += d * d
        sum_b2 += vb * vb
        sum_a2 += va * va
        dot_ba += vb * va
    rmse = math.sqrt(sum_d2 / n)
    norm_b = math.sqrt(sum_b2)
    norm_a = math.sqrt(sum_a2)
    norm_d = math.sqrt(sum_d2)
    rel_l2 = (0.0 if norm_d == 0.0 else float("inf")) if norm_b == 0.0 else (norm_d / norm_b)
    if max_abs == 0.0 or (norm_b == 0.0 and norm_a == 0.0):
        global_cos = 1.0
    elif norm_b == 0.0 or norm_a == 0.0:
        global_cos = 0.0
    else:
        global_cos = max(-1.0, min(1.0, dot_ba / (norm_b * norm_a)))

    min_row_cos: float | None = None
    if len(shape) == 2:
        rows, cols = shape
        if rows == 0 or cols == 0 or max_abs == 0.0:
            min_row_cos = 1.0
        else:
            min_rc = 1.0
            for r in range(rows):
                off = r * cols
                rb2 = 0.0
                ra2 = 0.0
                rdot = 0.0
                all_eq = True
                for c in range(cols):
                    vb = vals_b[off + c]
                    va = vals_a[off + c]
                    if vb != va:
                        all_eq = False
                    rb2 += vb * vb
                    ra2 += va * va
                    rdot += vb * va
                if all_eq or (rb2 == 0.0 and ra2 == 0.0):
                    rc = 1.0
                elif rb2 == 0.0 or ra2 == 0.0:
                    rc = 0.0
                else:
                    rc = max(-1.0, min(1.0, rdot / (math.sqrt(rb2) * math.sqrt(ra2))))
                if rc < min_rc:
                    min_rc = rc
            min_row_cos = min_rc

    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "global_cos": global_cos,
        "min_row_cos": min_row_cos,
    }, None


def compare_tensor(
    name: str,
    before_entry: dict[str, Any] | None,
    after_entry: dict[str, Any] | None,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Compare one tensor entry and evaluate mode thresholds (fail-closed)."""
    reasons: list[str] = []
    if before_entry is None:
        return {
            "name": name,
            "status": "FAIL",
            "reasons": ["missing in --before"],
            "sha256_before": None,
            "sha256_after": after_entry["sha256"] if after_entry else None,
        }
    if after_entry is None:
        return {
            "name": name,
            "status": "FAIL",
            "reasons": ["missing in --after"],
            "sha256_before": before_entry["sha256"],
            "sha256_after": None,
        }

    sha_b = str(before_entry["sha256"])
    sha_a = str(after_entry["sha256"])
    shape_b = list(before_entry["shape"])
    shape_a = list(after_entry["shape"])
    dtype_b = str(before_entry["dtype"])
    dtype_a = str(after_entry["dtype"])

    base: dict[str, Any] = {
        "name": name,
        "dtype_before": dtype_b,
        "dtype_after": dtype_a,
        "shape_before": shape_b,
        "shape_after": shape_a,
        "numel": int(before_entry["numel"]),
        "sha256_before": sha_b,
        "sha256_after": sha_a,
        "sha256_match": sha_b == sha_a,
        "max_abs": None,
        "rmse": None,
        "rel_l2": None,
        "global_cos": None,
        "min_row_cos": None,
    }

    if shape_b != shape_a:
        base["status"] = "FAIL"
        base["reasons"] = [f"shape mismatch: before={shape_b} after={shape_a}"]
        return base

    shape_tup = tuple(shape_b)
    if np is not None:
        metrics, err = _metrics_numpy(before_entry["raw"], dtype_b, after_entry["raw"], dtype_a, shape_tup)
    else:
        metrics, err = _metrics_stdlib(before_entry["raw"], dtype_b, after_entry["raw"], dtype_a, shape_tup)
    if err is not None or metrics is None:
        base["status"] = "FAIL"
        base["reasons"] = [err or "metric computation failed"]
        return base

    base.update(metrics)
    max_abs = float(metrics["max_abs"])
    rmse = float(metrics["rmse"])
    rel_l2 = float(metrics["rel_l2"])
    global_cos = float(metrics["global_cos"])
    min_row_cos = metrics["min_row_cos"]

    is_lowprec = dtype_b in ("BF16", "F16") or dtype_a in ("BF16", "F16")
    max_abs_limit = float(
        thresholds["max_abs_lowprec"]
        if (is_lowprec and "max_abs_lowprec" in thresholds and not thresholds.get("_max_abs_override"))
        else thresholds["max_abs"]
    )

    if thresholds.get("require_same_dtype") and dtype_b != dtype_a:
        reasons.append(f"dtype mismatch: before={dtype_b} after={dtype_a}")
    if thresholds.get("require_sha256") and sha_b != sha_a:
        reasons.append("sha256 mismatch in exact mode")
    if max_abs > max_abs_limit:
        reasons.append(f"max_abs={max_abs:.6g} > {max_abs_limit:.6g}")
    if rmse > float(thresholds["rmse"]):
        reasons.append(f"rmse={rmse:.6g} > {thresholds['rmse']:.6g}")
    if not math.isfinite(rel_l2) or rel_l2 > float(thresholds["rel_l2"]):
        reasons.append(f"rel_l2={rel_l2:.6g} > {thresholds['rel_l2']:.6g}")
    if global_cos < float(thresholds["global_cos"]):
        reasons.append(f"global_cos={global_cos:.6f} < {thresholds['global_cos']:.6f}")
    if min_row_cos is not None and float(min_row_cos) < float(thresholds["min_row_cos"]):
        reasons.append(f"min_row_cos={float(min_row_cos):.6f} < {thresholds['min_row_cos']:.6f}")

    base["status"] = "PASS" if not reasons else "FAIL"
    base["reasons"] = reasons
    return base


def select_tensor_keys(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    explicit_tensors: list[str] | None = None,
    all_tensors: bool = False,
) -> list[str]:
    """Select ordered tensor keys to compare (fail closed if none exist)."""
    if explicit_tensors:
        out: list[str] = []
        seen: set[str] = set()
        for raw in explicit_tensors:
            for item in raw.split(","):
                name = item.strip()
                if name and name not in seen:
                    seen.add(name)
                    out.append(name)
        return out
    if all_tensors:
        return sorted(set(before.keys()) | set(after.keys()))
    union = set(before.keys()) | set(after.keys())
    return [k for k in GOLDEN_TENSOR_KEYS if k in union]


def compare_files(
    before_path: Path,
    after_path: Path,
    *,
    mode: str = "tight",
    explicit_tensors: list[str] | None = None,
    all_tensors: bool = False,
    threshold_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compare two safetensors files and return a structured comparison report."""
    if mode not in MODE_THRESHOLDS:
        raise ValueError(f"unknown mode {mode!r} (expected one of {', '.join(MODE_THRESHOLDS)})")
    thresholds = dict(MODE_THRESHOLDS[mode])
    if threshold_overrides:
        for k, v in threshold_overrides.items():
            if v is not None:
                thresholds[k] = float(v)
                if k == "max_abs":
                    thresholds["_max_abs_override"] = True

    before_tensors, before_meta = load_safetensors(before_path)
    after_tensors, after_meta = load_safetensors(after_path)
    keys = select_tensor_keys(before_tensors, after_tensors, explicit_tensors, all_tensors)

    failures: list[str] = []
    results: list[dict[str, Any]] = []
    if not keys:
        failures.append(
            f"no comparable golden tensors found (expected any of {', '.join(GOLDEN_TENSOR_KEYS)})"
        )
    else:
        for key in keys:
            res = compare_tensor(key, before_tensors.get(key), after_tensors.get(key), thresholds)
            results.append(res)
            if res["status"] != "PASS":
                for r in res["reasons"]:
                    failures.append(f"{key}: {r}")

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "before": str(before_path),
        "after": str(after_path),
        "before_format": before_meta.get("format", ""),
        "after_format": after_meta.get("format", ""),
        "thresholds": thresholds,
        "passed": len(failures) == 0,
        "tensors": results,
        "failures": failures,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format a compact human-readable table for terminal logs."""
    lines = [
        f"[compare_latents] mode={report['mode']} status={'PASS' if report['passed'] else 'FAIL'}",
        f"  before: {report['before']}",
        f"  after : {report['after']}",
        (
            f"  {'tensor':<12} {'dtype':<9} {'shape':<20} {'sha256':<15} "
            f"{'max_abs':>10} {'rmse':>10} {'rel_l2':>10} {'global_cos':>10} {'min_row_cos':>11} {'res':>4}"
        ),
    ]
    for t in report["tensors"]:
        dtype_s = (
            t.get("dtype_before", "-")
            if t.get("dtype_before") == t.get("dtype_after")
            else f"{t.get('dtype_before', '-')}/{t.get('dtype_after', '-')}"
        )
        shape_s = str(t.get("shape_before", t.get("shape_after", "-")))
        sha_b = (t.get("sha256_before") or "-")[:12]
        sha_tag = f"{sha_b}{'=' if t.get('sha256_match') else '!'}" if t.get("sha256_before") else "missing"

        def _fmt(val: Any, fmt: str) -> str:
            if val is None:
                return "-"
            return format(float(val), fmt)

        lines.append(
            f"  {t['name']:<12} {dtype_s:<9} {shape_s:<20} {sha_tag:<15} "
            f"{_fmt(t.get('max_abs'), '.3e'):>10} {_fmt(t.get('rmse'), '.3e'):>10} "
            f"{_fmt(t.get('rel_l2'), '.3e'):>10} {_fmt(t.get('global_cos'), '.6f'):>10} "
            f"{_fmt(t.get('min_row_cos'), '.6f'):>11} {t['status']:>4}"
        )
    if report["failures"]:
        lines.append("  failures:")
        for msg in report["failures"]:
            lines.append(f"    - {msg}")
    return "\n".join(lines)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare tela_av_latent_v1 or request.safetensors bundles without torch."
    )
    p.add_argument("--before", required=True, type=Path, help="Reference/baseline .safetensors file")
    p.add_argument("--after", required=True, type=Path, help="Candidate .safetensors file")
    p.add_argument(
        "--mode",
        choices=tuple(MODE_THRESHOLDS.keys()),
        default="tight",
        help="Comparison strictness (default: tight)",
    )
    p.add_argument(
        "--tensors",
        action="append",
        default=None,
        help="Explicit tensor name(s) to require and compare (comma-separated or repeatable)",
    )
    p.add_argument(
        "--all-tensors",
        action="store_true",
        help="Compare every tensor in both files instead of only golden keys",
    )
    p.add_argument("--max-abs", type=float, default=None, help="Override max_abs threshold")
    p.add_argument("--max-rmse", type=float, default=None, help="Override rmse threshold")
    p.add_argument("--max-rel-l2", type=float, default=None, help="Override rel_l2 threshold")
    p.add_argument("--min-cos", type=float, default=None, help="Override global_cos floor")
    p.add_argument("--min-row-cos", type=float, default=None, help="Override min_row_cos floor")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON report to this path")
    p.add_argument("--quiet", action="store_true", help="Suppress stdout table (still prints errors)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = {
        "max_abs": args.max_abs,
        "rmse": args.max_rmse,
        "rel_l2": args.max_rel_l2,
        "global_cos": args.min_cos,
        "min_row_cos": args.min_row_cos,
    }
    try:
        report = compare_files(
            args.before,
            args.after,
            mode=args.mode,
            explicit_tensors=args.tensors,
            all_tensors=args.all_tensors,
            threshold_overrides=overrides,
        )
    except (SafetensorsFormatError, OSError, ValueError) as exc:
        print(f"compare_latents: error: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(format_report(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.json_out.with_name(f"{args.json_out.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(_json_safe(report), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.json_out)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

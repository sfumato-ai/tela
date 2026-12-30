#!/usr/bin/env python3
"""Verify 1:1 byte-identical SHA-256 sync of vendored seppia files."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = Path("native/third_party/seppia.sha256")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')
FORBIDDEN_INCLUDE_PREFIXES = ("mem/",)
FORBIDDEN_INCLUDES = {
    "cuda/buffer.h",
    "weights/io/safetensors.h",
    "weights/io/checkpoint.h",
    "weights/bundle.h",
}
NO_LOADER_GUARDED_INCLUDES = {
    ("native/third_party/seppia/text/tokenizer.cpp", "weights/io/checkpoint.h"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def parse_manifest(manifest_path: Path) -> list[tuple[str, str, str | None]]:
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest: {manifest_path}")
    entries: list[tuple[str, str, str | None]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) not in (2, 3):
            raise ValueError(f"{manifest_path}:{lineno}: expected '<sha256> <tela-path> [<seppia-path>]'")
        digest = parts[0].lower()
        if not SHA256_RE.match(digest):
            raise ValueError(f"{manifest_path}:{lineno}: invalid sha256 digest '{parts[0]}'")
        tela_rel = parts[1]
        seppia_rel = parts[2] if len(parts) == 3 else None
        for label, rel in (("tela", tela_rel), ("seppia", seppia_rel)):
            if rel is None:
                continue
            p = Path(rel)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"{manifest_path}:{lineno}: unsafe {label} path '{rel}'")
        if tela_rel in seen:
            raise ValueError(f"{manifest_path}:{lineno}: duplicate tela path '{tela_rel}'")
        seen.add(tela_rel)
        entries.append((digest, tela_rel, seppia_rel))
    if not entries:
        raise ValueError(f"{manifest_path}: manifest contains 0 entries")
    return entries


def check_includes_and_untracked(
    root: Path,
    entries: list[tuple[str, str, str | None]],
) -> list[str]:
    errors: list[str] = []
    tracked_seppia = {tela_rel for _, tela_rel, _ in entries if tela_rel.startswith("native/third_party/seppia/")}
    seppia_root = root / "native/third_party/seppia"
    if seppia_root.is_dir():
        for path in sorted(seppia_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel.startswith("native/third_party/seppia/shim/"):
                continue
            if rel not in tracked_seppia:
                errors.append(f"UNTRACKED file under native/third_party/seppia/ outside shim/: {rel}")

    for _, tela_rel, _ in entries:
        if not tela_rel.startswith("native/third_party/seppia/"):
            continue
        tela_file = root / tela_rel
        if not tela_file.is_file():
            continue
        no_loader_depth = 0
        for lineno, line in enumerate(tela_file.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            stripped = line.strip()
            if no_loader_depth == 0:
                if re.match(r"^#\s*ifndef\s+SEPPIA_TEXT_NO_LOADER\b", stripped) or re.match(
                    r"^#\s*if\s+!\s*defined\s*\(\s*SEPPIA_TEXT_NO_LOADER\s*\)", stripped
                ):
                    no_loader_depth = 1
            else:
                if re.match(r"^#\s*if(?:def|ndef)?\b", stripped):
                    no_loader_depth += 1
                elif re.match(r"^#\s*endif\b", stripped):
                    no_loader_depth -= 1
            m = INCLUDE_RE.match(line)
            if not m:
                continue
            inc = m.group(1)
            if no_loader_depth > 0 and (tela_rel, inc) in NO_LOADER_GUARDED_INCLUDES:
                continue
            if inc in FORBIDDEN_INCLUDES or any(inc.startswith(p) for p in FORBIDDEN_INCLUDE_PREFIXES):
                errors.append(f"FORBIDDEN include in {tela_rel}:{lineno}: \"{inc}\"")
    return errors


def verify(
    root: Path,
    manifest_path: Path,
    seppia_dir: Path | None = None,
    prefixes: list[str] | None = None,
    check_includes: bool = False,
) -> tuple[int, list[str]]:
    errors: list[str] = []
    try:
        all_entries = parse_manifest(manifest_path)
    except ValueError as exc:
        return 0, [str(exc)]

    entries = all_entries
    if prefixes:
        entries = [e for e in all_entries if any(e[1].startswith(p) for p in prefixes)]
        if not entries:
            return 0, [f"{manifest_path}: no entries match prefixes {prefixes}"]

    for expected, tela_rel, seppia_rel in entries:
        tela_file = root / tela_rel
        if not tela_file.is_file():
            errors.append(f"MISSING tela file: {tela_rel}")
            continue
        actual = sha256_file(tela_file)
        if actual != expected:
            errors.append(f"SHA-256 MISMATCH for {tela_rel}: expected {expected}, got {actual}")

        if seppia_dir is not None:
            if not seppia_rel:
                errors.append(f"MISSING seppia upstream mapping for {tela_rel} in {manifest_path}")
                continue
            seppia_file = seppia_dir / seppia_rel
            if not seppia_file.is_file():
                errors.append(f"MISSING seppia file: {seppia_file}")
                continue
            upstream = sha256_file(seppia_file)
            if upstream != expected:
                errors.append(
                    f"UPSTREAM DRIFT for {tela_rel} vs {seppia_rel}: manifest {expected}, seppia {upstream}"
                )

    if check_includes:
        errors.extend(check_includes_and_untracked(root, all_entries))

    return len(entries), errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify SHA-256 sync of vendored seppia files.")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root directory")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to seppia.sha256 manifest (default: <root>/native/third_party/seppia.sha256)",
    )
    ap.add_argument(
        "--seppia-dir",
        type=Path,
        default=None,
        help="Optional local seppia checkout to cross-check byte-identical upstream digests",
    )
    ap.add_argument(
        "--prefix",
        action="append",
        default=None,
        help="Optional tela-path prefix filter (repeatable), e.g. native/third_party/seppia/",
    )
    ap.add_argument(
        "--check-includes",
        action="store_true",
        help="Forbid mem/, cuda/buffer.h, weights/io/{safetensors,checkpoint}.h, weights/bundle.h and untracked seppia files",
    )
    args = ap.parse_args(argv)
    root = args.root.resolve()
    manifest = args.manifest if args.manifest is not None else (root / DEFAULT_MANIFEST)
    if not manifest.is_absolute():
        manifest = (root / manifest).resolve()
    seppia_dir = args.seppia_dir.resolve() if args.seppia_dir is not None else None

    count, errors = verify(root, manifest, seppia_dir, args.prefix, args.check_includes)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    extra = f" against {seppia_dir}" if seppia_dir is not None else ""
    print(f"OK: verified {count} seppia-synced files ({manifest.name}){extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

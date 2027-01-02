#!/usr/bin/env python3
"""Verify Markdown docs and standalone Agent Skills against the real tela CLI."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATHS = ("docs", "skills", "README.md")
SUBPROCESS_TIMEOUT_S = 30
SUBCOMMANDS = ("decode", "doctor", "pull", "quantize", "refmod", "render", "serve")
ENGINE_OPT_SUBCOMMANDS = frozenset(("render", "serve", "refmod", "quantize"))
STATEFUL_SAMPLERS = frozenset(
    ("dpmpp_2m", "res_2s", "unipc", "dpmpp_2m_sde", "dpmpp_3m_sde", "er_sde", "res_multistep")
)
STD_ENV_EXACT = frozenset(
    (
        "HOME", "PATH", "USER", "PWD", "SHELL", "TMPDIR", "TEMP", "TMP",
        "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
        "CIVITAI_TOKEN", "HF_ENDPOINT",
    )
)
STD_ENV_PREFIXES = ("TELA_", "HF_", "COMFYUI_", "CUDA_", "XDG_")
AUDIO_MODES = frozenset(("forced", "generate", "none", "off"))
TOGGLE_WORDS = frozenset(("on", "off", "1", "0", "true", "false"))
NO_ARG_FLAGS = frozenset(("yes", "list", "json", "help", "version", "no-preload-codecs"))
TOGGLE_FLAGS = frozenset(
    ("dry-run", "explain", "facefix", "offline", "allow-local-paths", "allow-legacy-render", "start-free", "reset")
)
VALUE_ALLOW_DASH_FLAGS = frozenset(
    ("prompt", "prompt-neg", "seed", "description", "name", "api-key", "cors-origin", "output", "input")
)
MEDIA_VALUE_FLAGS = frozenset(
    (
        "i", "input", "ref", "guide", "sheet", "first-frame", "last-frame",
        "canvas", "mask", "dub", "extend", "control", "ref-mask", "audio",
    )
)
VIDEO_DEFAULT_FLAGS = frozenset(("dub", "extend", "guide"))
OUTPUT_PATH_FLAGS = frozenset(("o", "output", "out", "stop-preview", "preview-out", "save-latent"))
DIR_PATH_FLAGS = frozenset(("models", "work-dir", "spill-dir", "resume-dir", "capture-hessians", "hessians"))
BUILTIN_PRESETS = frozenset(("default", "anyflow2-ref2va", "anyflow2-t2va", "viggle-remake", "ideogram4.6"))
SHORT_FLAGS = {"-o": "output", "-i": "input", "-h": "help", "-V": "version"}
_STATIC_TEMP_FILES: dict[str, tuple[str, bytes]] = {
    "from": ("from.json", b'{"prompt": "placeholder"}\n'),
    "request": ("req.safetensors", b"x"),
    "api-key-file": ("api.key", b"placeholder-key\n"),
}
_DUMMY_AV_LATENT_HDR = json.dumps(
    {
        "__metadata__": {"format": "tela_av_latent_v1"},
        "video": {"dtype": "F32", "shape": [24, 2, 2, 2], "data_offsets": [0, 768]},
    },
    separators=(",", ":"),
).encode("utf-8")
_DUMMY_AV_LATENT_BYTES = struct.pack("<Q", len(_DUMMY_AV_LATENT_HDR)) + _DUMMY_AV_LATENT_HDR + (b"\x00" * 768)

_CPP_COMMENT_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.S)
_FENCE_RE = re.compile(r"^\s*([`~]{3,})\s*([^\s`~]*)\s*$")
_SKIP_HTML_RE = re.compile(r"^\s*<!--\s*docs-cli:\s*skip(?:\s*\(([^)]*)\))?\s*-->\s*$")
_SKIP_BASH_RE = re.compile(r"#\s*docs-cli:\s*skip(?:\s*\(([^)]*)\))?\s*$")
_ARRAY_START_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=\((.*)$")
_PURE_ASSIGN_RE = re.compile(r'^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
_FOR_RE = re.compile(r"^\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.*)$")
_READ_RE = re.compile(r"\bread\b(?:\s+-[A-Za-z]+|\s+-d\s+\S+)*\s+([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)*)")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_REF_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)")
_HTML_HREF_RE = re.compile(r"""<(?:a|img)\b[^>]*?\b(?:href|src)\s*=\s*["']([^"']+)["']""", re.I)


def _strip_cpp_comments(text: str) -> str:
    return _CPP_COMMENT_RE.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "", text)


def _extract_brace_block(text: str, open_pos: int) -> str:
    depth, in_str, esc = 0, False, False
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_pos + 1 : idx]
    return ""


def _extract_option_defs(cpp_text: str) -> tuple[list[str], list[str]]:
    clean = _strip_cpp_comments(cpp_text)
    keys, vae_keys = set(), set()
    pat = re.compile(r"(?:OptionDef\s+\w+\s*\[\s*\]|std::array<\s*(?:engine::)?OptionDef\s*,\s*\d+\s*>\s*\w+)\s*=\s*\{")
    for match in pat.finditer(clean):
        body = _extract_brace_block(clean, match.end() - 1)
        if body.strip().startswith("{") and "std::array" in match.group(0):
            body = _extract_brace_block(body, body.find("{"))
        pos = 0
        while (open_idx := body.find("{", pos)) >= 0:
            entry = _extract_brace_block(body, open_idx)
            pos = open_idx + len(entry) + 2
            km = re.search(r'(?:\.key\s*=\s*|^)\s*"([a-z0-9-]+)"', entry.strip())
            if km:
                keys.add(km.group(1))
                if '"vae"' in entry and "model_asset" in entry:
                    vae_keys.add(km.group(1))
    return sorted(keys), sorted(vae_keys)


def extract_static_cli_schema(repo_root: Path = ROOT) -> dict:
    clean_main = _strip_cpp_comments((repo_root / "native/apps/tela/main.cpp").read_text(encoding="utf-8"))
    subcommands: dict[str, set[str]] = {}
    for sub in SUBCOMMANDS:
        m = re.search(rf"k_{sub}_flags\s*\[\s*\]\s*=\s*\{{", clean_main)
        if not m:
            raise RuntimeError(f"static schema: missing k_{sub}_flags in native/apps/tela/main.cpp")
        flags = set(re.findall(r'"([a-z0-9-]+)"', _extract_brace_block(clean_main, m.end() - 1)))
        if not flags:
            raise RuntimeError(f"static schema: empty k_{sub}_flags in native/apps/tela/main.cpp")
        subcommands[sub] = flags

    engine_opts, engine_vae = _extract_option_defs((repo_root / "native/src/engine/options.cpp").read_text(encoding="utf-8"))
    if not engine_opts:
        raise RuntimeError("static schema: extracted 0 engine options")
    subcommands["decode"].update(engine_vae)

    reg_cpp = _strip_cpp_comments((repo_root / "native/src/engine/registry.cpp").read_text(encoding="utf-8"))
    reg_families = sorted(set(re.findall(r"models::([a-zA-Z0-9_]+)::family\(\)", reg_cpp)))
    if not reg_families:
        raise RuntimeError("static schema: extracted 0 registered families")

    families: dict[str, list[str]] = {}
    for fam in reg_families:
        fam_keys: set[str] = set()
        for cpp in sorted((repo_root / "native/src/models" / fam).glob("*.cpp")):
            k_list, vae_list = _extract_option_defs(cpp.read_text(encoding="utf-8"))
            fam_keys.update(k_list)
            subcommands["decode"].update(vae_list)
        families[fam] = sorted(fam_keys)

    return {
        "subcommands": {k: sorted(v) for k, v in sorted(subcommands.items())},
        "engine_options": engine_opts,
        "families": families,
    }


def _hermetic_env(tmp_dir: Path) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "TELA_OFFLINE": "1",
        "TELA_MODELS": str(tmp_dir / "models"),
        "COMFYUI_MODELS": "off",
        "HF_HUB_CACHE": "off",
        "HF_HOME": "off",
        "TELA_CACHE": str(tmp_dir / "cache"),
        "TELA_SPILL_DIR": str(tmp_dir / "spill"),
        "HOME": str(tmp_dir / "home"),
        "USERPROFILE": str(tmp_dir / "home"),
        "CUDA_VISIBLE_DEVICES": "",
    }
    for win_key in ("SYSTEMROOT", "COMSPEC", "WINDIR"):
        if win_key in os.environ:
            env[win_key] = os.environ[win_key]
    for sub in ("models", "cache", "spill", "home"):
        (tmp_dir / sub).mkdir(parents=True, exist_ok=True)
    return env


def run_tela_cli_schema(tela_bin: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="tela_schema_") as td:
        proc = subprocess.run(
            [str(tela_bin), "--cli-schema"],
            env=_hermetic_env(Path(td)),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=SUBPROCESS_TIMEOUT_S,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"tela --cli-schema failed (rc={proc.returncode}): {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    for key in ("subcommands", "engine_options", "families"):
        if key not in data or not isinstance(data[key], (dict, list)):
            raise RuntimeError(f"tela --cli-schema missing '{key}'")
    return data


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"non-finite JSON constant '{tok}'")


def _reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key '{k}'")
        out[k] = v
    return out


def _is_std_env(name: str) -> bool:
    return name in STD_ENV_EXACT or name.startswith(STD_ENV_PREFIXES)


def _split_shell_chain(cmd: str) -> list[str]:
    parts, buf = [], []
    in_sq = in_dq = esc = False
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if esc:
            buf.append(ch)
            esc = False
        elif in_sq:
            in_sq = ch != "'"
            buf.append(ch)
        elif ch == "\\":
            buf.append(ch)
            esc = True
        elif ch == '"':
            in_dq = not in_dq
            buf.append(ch)
        elif ch == "'" and not in_dq:
            in_sq = True
            buf.append(ch)
        elif not in_dq and ch == "#" and (not buf or buf[-1].isspace()):
            break
        elif not in_dq and (cmd[i : i + 2] in ("&&", "||") or ch in (";", "|")):
            if seg := "".join(buf).strip():
                parts.append(seg)
            buf = []
            i += 2 if cmd[i : i + 2] in ("&&", "||") else 1
            continue
        else:
            buf.append(ch)
        i += 1
    if seg := "".join(buf).strip():
        parts.append(seg)
    return parts


def _expand_shell_command(
    cmd: str, scalars: dict[str, str], arrays: dict[str, list[str]], local_env: set[str]
) -> tuple[list[str], list[str]]:
    errors, out = [], []
    in_sq = in_dq = False
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\" and not in_sq and i + 1 < n:
            out.append(cmd[i : i + 2])
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            out.append(ch)
            i += 1
            continue
        arr_m = None
        if not in_sq:
            if ch == '"' and not in_dq:
                arr_m = re.match(r'^"\$\{([A-Za-z_][A-Za-z0-9_]*)\[[@*]\]\}"', cmd[i:])
            elif ch == "$":
                arr_m = re.match(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\[[@*]\]\}", cmd[i:])
        if arr_m:
            name = arr_m.group(1)
            if name not in arrays:
                errors.append(f"undefined shell array '${{{name}[@]}}'")
            else:
                out.append(" ".join(shlex.quote(x) for x in arrays[name]))
            i += arr_m.end()
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            out.append(ch)
            i += 1
            continue
        if ch == "$" and not in_sq:
            if cmd[i : i + 2] == "$(":
                depth, j = 1, i + 2
                while j < n and depth > 0:
                    depth += (cmd[j] == "(") - (cmd[j] == ")")
                    j += 1
                out.append("placeholder")
                i = j
                continue
            if m := re.match(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-|-|:=)([^}]*)\}", cmd[i:]):
                out.append(scalars.get(m.group(1), m.group(2) or "placeholder"))
                i += m.end()
                continue
            if m := re.match(r"^\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))", cmd[i:]):
                name = m.group(1) or m.group(2)
                if name in scalars:
                    out.append(scalars[name])
                elif name in local_env or _is_std_env(name):
                    out.append(f"placeholder_{name.lower()}")
                else:
                    errors.append(f"undefined shell variable '{m.group(0)}'")
                i += m.end()
                continue
        out.append(ch)
        i += 1
    if errors:
        return [], errors
    try:
        return shlex.split("".join(out), posix=True), []
    except ValueError as exc:
        return [], [f"shell parse error: {exc}"]


def _is_tela_exe(tok: str) -> bool:
    return tok.lower().replace("\\", "/").rsplit("/", 1)[-1] in ("tela", "tela.exe")


def _strip_inline_envs(cmd: str) -> tuple[str, set[str]]:
    local_env: set[str] = set()
    rest = cmd.strip()
    while m := re.match(r'^([A-Za-z_][A-Za-z0-9_]*)=(?:"[^"]*"|\'[^\']*\'|\S+)\s+(.*)$', rest):
        local_env.add(m.group(1))
        rest = m.group(2).strip()
    return rest, local_env


def _parse_fences(
    lines: list[str],
) -> tuple[list[tuple[str, int, list[str], str | None]], list[tuple[int, str]], list[str]]:
    blocks, plain_lines, errors = [], [], []
    in_fence = False
    fence_char, fence_len, fence_lang, fence_start = "", 0, "", 0
    fence_lines: list[str] = []
    pending_skip: str | None = None
    for lineno, line in enumerate(lines, 1):
        if not in_fence:
            if sm := _SKIP_HTML_RE.match(line):
                reason = (sm.group(1) or "").strip()
                if not reason:
                    errors.append(f"line {lineno}: docs-cli: skip requires a non-empty (reason)")
                pending_skip = reason or None
            elif fm := _FENCE_RE.match(line):
                in_fence, fence_char, fence_len = True, fm.group(1)[0], len(fm.group(1))
                fence_lang, fence_start, fence_lines = fm.group(2).lower(), lineno + 1, []
            else:
                plain_lines.append((lineno, line))
                if line.strip():
                    pending_skip = None
        else:
            stripped = line.strip()
            if stripped and set(stripped) == {fence_char} and len(stripped) >= fence_len:
                blocks.append((fence_lang, fence_start, fence_lines, pending_skip))
                in_fence, pending_skip = False, None
            else:
                fence_lines.append(line)
    if in_fence:
        errors.append(f"line {fence_start - 1}: unclosed code fence")
    return blocks, plain_lines, errors


def _join_logical_lines(lines: list[str], start_lineno: int) -> list[tuple[int, str]]:
    out, cur, cur_line = [], [], start_lineno
    for offset, raw in enumerate(lines):
        stripped = raw.rstrip()
        if not cur:
            cur_line = start_lineno + offset
        if stripped.endswith("\\") and not stripped.endswith("\\\\"):
            cur.append(stripped[:-1] + " ")
        else:
            cur.append(stripped)
            out.append((cur_line, "".join(cur).strip()))
            cur = []
    if cur:
        out.append((cur_line, "".join(cur).strip()))
    return out


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _tokenize_argv(argv: list[str]) -> list[tuple[str, str, str, str | None]]:
    items: list[tuple[str, str, str, str | None]] = []
    i, n = 0, len(argv)
    while i < n:
        tok = argv[i]
        if tok in SHORT_FLAGS:
            key = SHORT_FLAGS[tok]
            if tok in ("-o", "-i") and i + 1 < n:
                items.append(("short", tok, key, argv[i + 1]))
                i += 2
            else:
                items.append(("bare", tok, key, None))
                i += 1
        elif tok.startswith("--") and len(tok) > 2:
            body = tok[2:]
            if "=" in body:
                raw_k, raw_v = body.split("=", 1)
                items.append(("eq", f"--{raw_k}", raw_k.lower().replace("_", "-"), raw_v))
                i += 1
            else:
                key = body.lower().replace("_", "-")
                nxt = argv[i + 1] if i + 1 < n else None
                takes_val = False
                if nxt is not None and key not in NO_ARG_FLAGS:
                    if key in VALUE_ALLOW_DASH_FLAGS:
                        takes_val = True
                    elif key in TOGGLE_FLAGS:
                        takes_val = nxt.lower() in TOGGLE_WORDS
                    else:
                        takes_val = (not nxt.startswith("-")) or bool(re.match(r"^-\d", nxt))
                if takes_val:
                    items.append(("sep", tok, key, nxt))
                    i += 2
                else:
                    items.append(("bare", tok, key, None))
                    i += 1
        elif tok.startswith("-") and len(tok) > 1 and not re.match(r"^-\d", tok):
            items.append(("bad_short", tok, tok, None))
            i += 1
        else:
            items.append(("pos", tok, "", tok))
            i += 1
    return items


def _collect_flag_values(items: list[tuple[str, str, str, str | None]]) -> dict[str, list[str]]:
    vals: dict[str, list[str]] = {}
    for kind, _, key, val in items:
        if kind in ("short", "eq", "sep", "bare"):
            vals.setdefault(key, []).append(val or "")
    return vals


def _infer_family(
    items: list[tuple[str, str, str, str | None]],
    doc_path: Path,
    schema: dict,
    unique_flag_to_family: dict[str, str],
) -> str | None:
    families = sorted(schema["families"].keys())
    flag_vals = _collect_flag_values(items)
    if flag_vals.get("family"):
        return flag_vals["family"][-1].lower()
    for key in ("checkpoint", "model", "preset"):
        for val in flag_vals.get(key, ()):
            nv = _norm_token(val)
            hits = [fam for fam in families if _norm_token(fam) in nv]
            if len(hits) == 1:
                return hits[0]
    unique_hits = {unique_flag_to_family[k] for k in flag_vals if k in unique_flag_to_family}
    if len(unique_hits) == 1:
        return next(iter(unique_hits))
    if "upscaler" in flag_vals and "checkpoint" not in flag_vals and "prompt" not in flag_vals:
        return None
    if "checkpoint" not in flag_vals and "preset" not in flag_vals and "upscaler" not in flag_vals:
        np = _norm_token(doc_path.name)
        hits = [fam for fam in families if _norm_token(fam) in np]
        if len(hits) == 1:
            return hits[0]
    return None


def _check_static_flags(
    sub: str, items: list[tuple[str, str, str, str | None]], family_hint: str | None, schema: dict
) -> list[str]:
    errors: list[str] = []
    allowed = set(schema["subcommands"][sub])
    if sub in ENGINE_OPT_SUBCOMMANDS:
        allowed.update(schema["engine_options"])
        if sub == "render" and family_hint in schema["families"]:
            allowed.update(schema["families"][family_hint])
        else:
            for fam_opts in schema["families"].values():
                allowed.update(fam_opts)

    for kind, raw_tok, key, _ in items:
        if kind == "bad_short" or (kind in ("short", "eq", "sep", "bare") and key not in allowed):
            errors.append(f"unknown flag '{raw_tok}' for 'tela {sub}'")

    if sub != "render":
        return errors

    fvals = _collect_flag_values(items)
    if "steps" in fvals and "knots" in fvals:
        errors.append("invalid combination: cannot pass both --steps and --knots")
    if "window-frames" in fvals:
        wf = int(fvals["window-frames"][-1]) if fvals["window-frames"][-1].lstrip("-").isdigit() else 0
        blend = (fvals.get("window-blend") or ["average"])[-1].lower()
        sampler = (fvals.get("sampler") or [""])[-1].lower()
        if wf > 0 and not blend.startswith("pin") and sampler in STATEFUL_SAMPLERS:
            errors.append(
                f"invalid combination: --window-frames {wf} with --window-blend {blend} is incompatible with stateful sampler '{sampler}'"
            )
    if (family_hint is None or family_hint == "h3") and "cfg" in fvals:
        try:
            cfg = float(fvals["cfg"][-1])
        except ValueError:
            cfg = 0.0
        if cfg > 1.0 and not (fvals.get("prompt-neg") and fvals["prompt-neg"][-1].strip()):
            errors.append("invalid combination: --cfg > 1.0 on h3 requires a non-empty --prompt-neg")
    return errors


def _split_path_and_modifiers(val: str) -> tuple[str, str]:
    colon = val.find(":", 2 if _DRIVE_RE.match(val) else 0)
    return (val, "") if colon < 0 else (val[:colon], val[colon:])


def _safe_filename(raw: str, default_ext: str, idx: int) -> str:
    base = re.sub(r"[<>:\"|?*]", "_", raw.replace("\\", "/").rsplit("/", 1)[-1]).strip(" .")
    if not base or base in (".", ".."):
        base = f"placeholder_{idx}{default_ext}"
    return f"p{idx}_{base if '.' in base else base + default_ext}"


def _write_temp(parent: Path, name: str, data: bytes) -> Path:
    p = parent / name
    p.write_bytes(data)
    return p


def _materialize_dry_run_argv(
    sub: str, items: list[tuple[str, str, str, str | None]], family_hint: str | None, tmp_dir: Path
) -> list[str]:
    media_dir, out_dir = tmp_dir / "media", tmp_dir / "out"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rewritten, idx, has_dry_run, has_family = [], 0, False, False

    def rewrite_val(key: str, val: str) -> str:
        nonlocal idx
        idx += 1
        low = val.lower()
        if key in _STATIC_TEMP_FILES:
            suffix, payload = _STATIC_TEMP_FILES[key]
            return str(_write_temp(media_dir, f"p{idx}_{suffix}", payload))
        if key in ("prompt", "prompt-neg") and val.startswith("@"):
            return "@" + str(_write_temp(media_dir, _safe_filename(val[1:], ".txt", idx), b"placeholder prompt\n"))
        if key == "shots":
            raw_path = val[1:] if val.startswith("@") else val
            if raw_path.startswith("["):
                return val
            p = _write_temp(media_dir, _safe_filename(raw_path, ".json", idx), b'[{"prompt": "placeholder shot", "frames": 25}]\n')
            return ("@" if val.startswith("@") else "") + str(p)
        if key == "guides":
            clip = _write_temp(media_dir, f"p{idx}_guide.mp4", b"x")
            return str(_write_temp(media_dir, f"p{idx}_guides.txt", f"{clip}\n".encode("utf-8")))
        if key == "preset":
            if low in BUILTIN_PRESETS or (low.endswith(".txt") and Path(val).stem.lower() in BUILTIN_PRESETS):
                return val
            return str(_write_temp(media_dir, _safe_filename(val, ".txt", idx), b""))
        if key in MEDIA_VALUE_FLAGS:
            if low in ("off", "none"):
                return val
            head, mods = _split_path_and_modifiers(val)
            if key == "audio" and head.lower() in AUDIO_MODES:
                return val
            ext = ".wav" if key == "audio" else (".mp4" if key in VIDEO_DEFAULT_FLAGS else ".png")
            fname = _safe_filename(head, ext, idx)
            payload = _DUMMY_AV_LATENT_BYTES if fname.lower().endswith(".safetensors") else b"x"
            return str(_write_temp(media_dir, fname, payload)) + mods
        if key in OUTPUT_PATH_FLAGS:
            if val.endswith(("/", "\\")):
                d = out_dir / f"dir_{idx}"
                d.mkdir(parents=True, exist_ok=True)
                return f"{d}/"
            return str(out_dir / _safe_filename(val, ".mp4", idx))
        if key in DIR_PATH_FLAGS:
            d = tmp_dir / f"dir_{idx}"
            d.mkdir(parents=True, exist_ok=True)
            return str(d)
        return re.sub(r"[<>]", "_", val) if ("<" in val or ">" in val) else val

    for kind, raw_tok, key, val in items:
        if key == "dry-run":
            has_dry_run = True
        elif key == "family":
            has_family = True
        if kind == "eq":
            assert val is not None
            rewritten.append(f"{raw_tok}={val if key in ('dry-run', 'family') else rewrite_val(key, val)}")
        elif kind in ("short", "sep"):
            assert val is not None
            rewritten.extend((raw_tok, val if key in ("dry-run", "family") else rewrite_val(key, val)))
        elif kind == "pos" and sub == "decode":
            head, mods = _split_path_and_modifiers(raw_tok)
            idx += 1
            rewritten.append(str(media_dir / _safe_filename(head, ".safetensors", idx)) + mods)
        else:
            rewritten.append(raw_tok)

    if not has_dry_run:
        rewritten.append("--dry-run")
    if sub == "render" and family_hint and not has_family:
        rewritten.extend(("--family", family_hint))
    return rewritten


def _run_dry_run(
    tela_bin: Path, sub: str, items: list[tuple[str, str, str, str | None]], family_hint: str | None, repo_root: Path
) -> list[str]:
    with tempfile.TemporaryDirectory(prefix="tela_docs_dry_") as td:
        tmp_dir = Path(td)
        full_argv = [str(tela_bin), sub] + _materialize_dry_run_argv(sub, items, family_hint, tmp_dir)
        try:
            proc = subprocess.run(
                full_argv, cwd=repo_root, env=_hermetic_env(tmp_dir), capture_output=True,
                text=True, encoding="utf-8", timeout=SUBPROCESS_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return [f"tela {sub} --dry-run timed out after {SUBPROCESS_TIMEOUT_S}s"]
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return [f"tela {sub} --dry-run failed (rc={proc.returncode}): {lines[0] if lines else proc.returncode}"]
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return [f"tela {sub} --dry-run returned invalid JSON: {exc}"]
    if payload.get("dry_run") is not True:
        return [f"tela {sub} --dry-run JSON missing dry_run=true"]
    if sub == "render" and family_hint and not payload.get("family"):
        return [f"tela render --dry-run JSON returned empty family (expected '{family_hint}')"]
    return []


def _check_skill_links(skill_root: Path, md_files: list[Path], repo_root: Path) -> list[str]:
    errors, resolved_root = [], skill_root.resolve()
    skill_md = skill_root / "SKILL.md"
    if skill_md.is_file():
        rel = skill_md.relative_to(repo_root) if skill_md.is_relative_to(repo_root) else skill_md
        fm = re.match(r"^---\r?\n(.*?)\r?\n---", skill_md.read_text(encoding="utf-8"), flags=re.S)
        if not fm:
            errors.append(f"{rel}:1: SKILL.md missing YAML frontmatter")
        else:
            nm = re.search(r"^name:\s*(.+)$", fm.group(1), flags=re.M)
            dm = re.search(r"^description:\s*(.+)$", fm.group(1), flags=re.M)
            if not nm or nm.group(1).strip().strip("\"'") != "tela":
                errors.append(f"{rel}:1: SKILL.md frontmatter must set 'name: tela'")
            if not dm or not dm.group(1).strip().strip("\"'"):
                errors.append(f"{rel}:1: SKILL.md frontmatter must set a non-empty 'description'")

    for md in md_files:
        if not md.resolve().is_relative_to(resolved_root):
            continue
        rel = md.relative_to(repo_root) if md.is_relative_to(repo_root) else md
        _, plain_lines, _ = _parse_fences(md.read_text(encoding="utf-8").splitlines())
        for lineno, line in plain_lines:
            targets = [m.group(1).strip() for m in _LINK_RE.finditer(line)]
            if rm := _REF_LINK_RE.match(line):
                targets.append(rm.group(1).strip())
            targets.extend(hm.group(1).strip() for hm in _HTML_HREF_RE.finditer(line))
            for raw_target in targets:
                target = raw_target.split()[0].strip("<>") if raw_target else ""
                if not target:
                    errors.append(f"{rel}:{lineno}: empty markdown link target")
                    continue
                if target.lower().startswith(("http://", "https://", "mailto:", "#")):
                    continue
                clean_path = target.split("#", 1)[0].split("?", 1)[0]
                if not clean_path:
                    continue
                resolved = (md.parent / clean_path).resolve()
                if not resolved.is_relative_to(resolved_root):
                    errors.append(f"{rel}:{lineno}: link '{target}' escapes {skill_root.name}/")
                elif not resolved.exists():
                    errors.append(f"{rel}:{lineno}: broken link target '{target}'")
    return errors


def _consume_bash_skip(text: str, rel: Path, lineno: int, errors: list[str]) -> tuple[bool, bool]:
    sm = _SKIP_BASH_RE.search(text)
    if not sm:
        return False, False
    if not (sm.group(1) or "").strip():
        errors.append(f"{rel}:{lineno}: docs-cli: skip requires a non-empty (reason)")
        return True, False
    return True, True


def _verify_markdown_file(
    md: Path, repo_root: Path, schema: dict, unique_flag_to_family: dict[str, str], tela_bin: Path | None
) -> list[str]:
    rel = md.relative_to(repo_root) if md.is_relative_to(repo_root) else md
    blocks, _, fence_errs = _parse_fences(md.read_text(encoding="utf-8").splitlines())
    errors = [f"{rel}: {e}" for e in fence_errs]
    scalars: dict[str, str] = {}
    arrays: dict[str, list[str]] = {}

    for lang, start_line, block_lines, skip_reason in blocks:
        if skip_reason:
            continue
        if lang == "json":
            try:
                json.loads("\n".join(block_lines), parse_constant=_reject_nonfinite, object_pairs_hook=_reject_dup_keys)
            except ValueError as exc:
                errors.append(f"{rel}:{start_line}: invalid JSON block: {exc}")
            continue
        if lang not in ("bash", "sh"):
            continue

        logical, skip_next, idx = _join_logical_lines(block_lines, start_line), False, 0
        while idx < len(logical):
            lineno, stmt = logical[idx]
            idx += 1
            if not stmt:
                continue
            if stmt.startswith("#"):
                found, valid = _consume_bash_skip(stmt, rel, lineno, errors)
                if found and valid:
                    skip_next = True
                continue
            found, _ = _consume_bash_skip(stmt, rel, lineno, errors)
            if found:
                skip_next = False
                continue
            if am := _ARRAY_START_RE.match(stmt):
                name, rest = am.group(1), am.group(2)
                buf = [rest]
                while ")" not in rest and idx < len(logical):
                    _, rest = logical[idx]
                    idx += 1
                    buf.append(rest)
                joined = " ".join(buf)
                inner = re.sub(r"(?m)#[^\n]*", "", joined[: joined.rfind(")")] if ")" in joined else joined)
                vals, exp_errs = _expand_shell_command(inner, scalars, arrays, set())
                if exp_errs:
                    errors.extend(f"{rel}:{lineno}: {e}" for e in exp_errs)
                else:
                    arrays[name] = vals
                skip_next = False
                continue
            if skip_next:
                skip_next = False
                continue

            for segment in _split_shell_chain(stmt):
                if fm := _FOR_RE.match(segment):
                    scalars[fm.group(1)] = "placeholder.mp4"
                    continue
                if (segment.startswith("while ") or segment.startswith("read ")) and (rm := _READ_RE.search(segment)):
                    for var_name in rm.group(1).split():
                        scalars[var_name] = "placeholder"
                    continue
                if segment in ("do", "done", "then", "fi", "else"):
                    continue
                if segment.startswith("do "):
                    segment = segment[3:].strip()
                rest, local_env = _strip_inline_envs(segment)
                if not rest:
                    continue
                if not _is_tela_exe(rest.split(None, 1)[0]):
                    if am := _PURE_ASSIGN_RE.match(rest):
                        rhs = am.group(2).strip()
                        if len(rhs) >= 2 and rhs[0] == rhs[-1] and rhs[0] in ("'", '"'):
                            rhs = rhs[1:-1]
                        scalars[am.group(1)] = rhs if rhs and not rhs.startswith("$(") else f"placeholder_{am.group(1).lower()}"
                    continue
                tokens, exp_errs = _expand_shell_command(rest, scalars, arrays, local_env)
                if exp_errs:
                    errors.extend(f"{rel}:{lineno}: {e}" for e in exp_errs)
                    continue
                pos = 1
                while pos < len(tokens) and (tokens[pos] == "--offline" or tokens[pos].startswith("--offline=")):
                    pos += 1
                if pos >= len(tokens):
                    continue
                sub = tokens[pos]
                if sub in ("--version", "-V", "version", "--help", "-h", "help", "--cli-schema"):
                    continue
                if sub not in schema["subcommands"]:
                    errors.append(f"{rel}:{lineno}: unknown tela subcommand '{sub}'")
                    continue
                sub_argv = tokens[pos + 1 :]
                if "--help" in sub_argv or "-h" in sub_argv:
                    continue
                items = _tokenize_argv(sub_argv)
                family_hint = _infer_family(items, rel, schema, unique_flag_to_family) if sub == "render" else None
                static_errs = _check_static_flags(sub, items, family_hint, schema)
                errors.extend(f"{rel}:{lineno}: {e}" for e in static_errs)
                if not static_errs and tela_bin is not None:
                    errors.extend(f"{rel}:{lineno}: {e}" for e in _run_dry_run(tela_bin, sub, items, family_hint, repo_root))
    return errors


def verify_paths(
    paths: list[Path], repo_root: Path = ROOT, tela_bin: Path | None = None, schema: dict | None = None
) -> list[str]:
    active_schema = schema or (run_tela_cli_schema(tela_bin) if tela_bin else extract_static_cli_schema(repo_root))
    render_common = set(active_schema["subcommands"]["render"]) | set(active_schema["engine_options"])
    owners: dict[str, list[str]] = {}
    for fam, opts in active_schema["families"].items():
        for opt in opts:
            if opt not in render_common:
                owners.setdefault(opt, []).append(fam)
    unique_flag_to_family = {opt: fams[0] for opt, fams in owners.items() if len(fams) == 1}

    md_files, seen = [], set()
    for p in paths:
        target = p if p.is_absolute() else (repo_root / p)
        cands = [target] if target.is_file() and target.suffix.lower() == ".md" else (sorted(target.rglob("*.md")) if target.is_dir() else [])
        for md in cands:
            rp = md.resolve()
            if rp not in seen:
                seen.add(rp)
                md_files.append(md)

    errors, skill_roots = [], set()
    for md in md_files:
        errors.extend(_verify_markdown_file(md, repo_root, active_schema, unique_flag_to_family, tela_bin))
        for anc in [md.parent, *md.parents]:
            if anc.name == "tela" and anc.parent.name == "skills" and (anc / "SKILL.md").is_file():
                skill_roots.add(anc)
                break
    for sroot in sorted(skill_roots):
        errors.extend(_check_skill_links(sroot, md_files, repo_root))
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Markdown docs and skills against the tela CLI")
    ap.add_argument("paths", nargs="*", help="Files or directories to scan (default: docs skills README.md)")
    ap.add_argument("--tela-bin", type=Path, default=None, help="Path to built tela binary for live --dry-run checks")
    ap.add_argument("--static-only", action="store_true", help="Run static checks only (no tela binary required)")
    args = ap.parse_args(argv)
    if args.static_only and args.tela_bin is not None:
        ap.error("--static-only cannot be combined with --tela-bin")
    tela_bin = None if args.static_only else args.tela_bin
    if tela_bin is not None and not tela_bin.is_file():
        print(f"check_docs_cli: --tela-bin not found: {tela_bin}", file=sys.stderr)
        return 2
    scan_paths = [Path(p) for p in args.paths] if args.paths else [Path(p) for p in DEFAULT_PATHS]
    errors = verify_paths(scan_paths, repo_root=ROOT, tela_bin=tela_bin)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        print(f"\ncheck_docs_cli: {len(errors)} error(s) found", file=sys.stderr)
        return 1
    print(f"check_docs_cli: OK ({f'live ({tela_bin})' if tela_bin else 'static-only'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

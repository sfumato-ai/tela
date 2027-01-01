#!/usr/bin/env python3
"""Zero-skip unit and live-binary integration tests for scripts/check_docs_cli.py."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_docs_cli as cdc  # noqa: E402

TELA_BIN: Path | None = None


def _write_md(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_python_shim(tmp_dir: Path, body: str) -> Path:
    shim = tmp_dir / ("tela_shim.cmd" if os.name == "nt" else "tela_shim.py")
    py_script = tmp_dir / "tela_shim_impl.py"
    py_script.write_text(body, encoding="utf-8")
    if os.name == "nt":
        shim.write_text(f'@"{sys.executable}" "{py_script}" %*\r\n', encoding="utf-8")
    else:
        shim.write_text(f"#!/usr/bin/env python3\n{body}", encoding="utf-8")
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim


class CheckDocsCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = cdc.extract_static_cli_schema(cdc.ROOT)

    def test_undefined_shell_var_and_array_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            md = _write_md(
                root,
                "docs/bug5.md",
                (
                    "# BUG-5 repro\n"
                    "```bash\n"
                    'tela render "${MAGI2_COMMON[@]}" --prompt "hi" -o out.mp4\n'
                    'tela render --checkpoint $UNDEF_CKPT --prompt "hi" -o out.mp4\n'
                    'tela render --checkpoint "${USE_BEFORE_DEF}" --prompt "hi" -o out.mp4\n'
                    "USE_BEFORE_DEF=magi2_482b.safetensors\n"
                    "```\n"
                ),
            )
            errs = cdc.verify_paths([md], repo_root=root, schema=self.schema)
            self.assertEqual(len(errs), 3, errs)
            self.assertIn("docs/bug5.md:3:", errs[0])
            self.assertIn("MAGI2_COMMON", errs[0])
            self.assertIn("docs/bug5.md:4:", errs[1])
            self.assertIn("UNDEF_CKPT", errs[1])
            self.assertIn("docs/bug5.md:5:", errs[2])
            self.assertIn("USE_BEFORE_DEF", errs[2])

    def test_inline_env_prefix_array_rhs_and_unclosed_fence_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            md = _write_md(
                root,
                "docs/regressions.md",
                (
                    "```bash\n"
                    'TELA_VRAM_BUDGET=12gb tela render --bogus-inline-env --prompt "hi" -o a.mp4\n'
                    'ARR=(--checkpoint "$UNDEF_IN_ARR")\n'
                    "```\n"
                    "```bash\n"
                    'tela render --prompt "unclosed" -o b.mp4\n'
                ),
            )
            errs = cdc.verify_paths([md], repo_root=root, schema=self.schema)
            joined = "\n".join(errs)
            self.assertEqual(len(errs), 3, errs)
            self.assertIn("bogus-inline-env", joined)
            self.assertIn("UNDEF_IN_ARR", joined)
            self.assertIn("unclosed code fence", joined)

    def test_flag_value_starting_with_dash_and_cross_family_static_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok = _write_md(
                root,
                "docs/dash_val.md",
                '```bash\ntela render --prompt "--not-a-flag" --seed -1 -o out.mp4\n```\n',
            )
            self.assertEqual(cdc.verify_paths([ok], repo_root=root, schema=self.schema), [])

            bad = _write_md(
                root,
                "docs/cross_family.md",
                '```bash\ntela render --checkpoint magi2_482b.safetensors --snapback on --prompt "hi" -o out.mp4\n```\n',
            )
            errs = cdc.verify_paths([bad], repo_root=root, schema=self.schema)
            self.assertEqual(len(errs), 1, errs)
            self.assertIn("--snapback", errs[0])

    def test_defined_shell_vars_multiline_arrays_loops_quoting_and_windows_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            md = _write_md(
                root,
                "docs/ok.md",
                (
                    "# Valid shell idioms\n"
                    "```bash\n"
                    "export CKPT=minimax_h3_ref2va_pruned_int8_convrot.safetensors\n"
                    "COMMON=(\n"
                    "  --checkpoint \"$CKPT\"\n"
                    "  --quant dit=int8\n"
                    ")\n"
                    'for clip in a.mp4 b.mp4; do\n'
                    '  TELA_VRAM_BUDGET=12gb tela render "${COMMON[@]}" --ref "$clip:0.92mp:w0" '
                    "--prompt '$LITERAL_NO_EXPAND' --seed ${SEED:-42} -o <out>.mp4 && tela doctor --json\n"
                    "done\n"
                    "while IFS= read -r line; do\n"
                    '  tela render --checkpoint "$CKPT" --prompt "$line" -o out.mp4\n'
                    "done < prompts.txt\n"
                    'tela render --checkpoint C:\\models\\minimax_h3.safetensors --prompt "win" -o out.mp4\n'
                    "```\n"
                ),
            )
            errs = cdc.verify_paths([md], repo_root=root, schema=self.schema)
            self.assertEqual(errs, [])

    def test_static_invalid_flag_combos(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = _write_md(
                root,
                "docs/bad_combos.md",
                (
                    "```bash\n"
                    'tela render --steps 8 --knots 1.0,0.5,0.0 --prompt "hi" -o a.mp4\n'
                    'tela render --window-frames 125 --window-blend average --sampler unipc --prompt "hi" -o b.mp4\n'
                    'tela render --checkpoint minimax_h3_fl2va.safetensors --cfg 3.0 --prompt "hi" -o c.mp4\n'
                    "```\n"
                ),
            )
            errs = cdc.verify_paths([bad], repo_root=root, schema=self.schema)
            self.assertEqual(len(errs), 3, errs)
            self.assertIn("--steps and --knots", errs[0])
            self.assertIn("stateful sampler 'unipc'", errs[1])
            self.assertIn("--prompt-neg", errs[2])

            ok = _write_md(
                root,
                "docs/ok_combos.md",
                (
                    "```bash\n"
                    'tela render --window-frames 125 --window-blend pin --sampler unipc --prompt "hi" -o a.mp4\n'
                    'tela render --checkpoint magi2_482b_nvfp4.safetensors --cfg 5.0 --prompt "hi" -o b.mp4\n'
                    "```\n"
                ),
            )
            self.assertEqual(cdc.verify_paths([ok], repo_root=root, schema=self.schema), [])

    def test_subcommand_scoped_flag_lexicon(self) -> None:
        self.assertEqual(set(self.schema["subcommands"].keys()), set(cdc.SUBCOMMANDS))
        self.assertGreater(len(self.schema["engine_options"]), 20)
        for fam in ("h3", "ideogram4", "magi2", "relayvsr", "seedvr2"):
            self.assertIn(fam, self.schema["families"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = _write_md(
                root,
                "docs/bad_flags.md",
                (
                    "```bash\n"
                    'tela render --smpler euler --prompt "hi" -o a.mp4\n'
                    'tela render --start-free --prompt "hi" -o b.mp4\n'
                    "tela doctor --sampler euler\n"
                    'tela decode a.safetensors --prompt "hi" -o c.mp4\n'
                    "tela pull ref2va --bogus\n"
                    "```\n"
                ),
            )
            errs = cdc.verify_paths([bad], repo_root=root, schema=self.schema)
            self.assertEqual(len(errs), 5, errs)

            ok = _write_md(
                root,
                "docs/ok_flags.md",
                (
                    "```bash\n"
                    'tela render --checkpoint minimax_h3_ref2va.safetensors --spark on --prompt "hi" -o a.mp4\n'
                    'tela render --checkpoint magi2_482b.safetensors --resolution 720p --tier1 on --prompt "hi" -o b.mp4\n'
                    'tela render --checkpoint ideogram_4.6.safetensors --snapback on --prompt "hi" -o c.png\n'
                    "tela render -i clip.mp4 --upscaler relayvsr -o d.mp4\n"
                    "tela render -i clip.mp4 --upscaler seedvr2-7b -o e.mp4\n"
                    "```\n"
                ),
            )
            self.assertEqual(cdc.verify_paths([ok], repo_root=root, schema=self.schema), [])

    def test_json_blocks_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = _write_md(
                root,
                "docs/bad_json.md",
                (
                    '```json\n{"a": 1,}\n```\n'
                    '```json\n{"a": NaN}\n```\n'
                    '```json\n{"a": Infinity}\n```\n'
                    '```json\n{"k": 1, "k": 2}\n```\n'
                ),
            )
            errs = cdc.verify_paths([bad], repo_root=root, schema=self.schema)
            self.assertEqual(len(errs), 4, errs)

            ok = _write_md(
                root,
                "skills/tela/models/magi2.md",
                (
                    '```json\n{"overall_caption": "rainy neon street", "shots": [{"duration": 5}]}\n```\n'
                ),
            )
            self.assertEqual(cdc.verify_paths([ok], repo_root=root, schema=self.schema), [])

    def test_skills_link_integrity_and_escape_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_md(root, "docs/MAGI2_PROMPT_GUIDE.md", "# outside\n")
            _write_md(root, "outside.png", "png")
            _write_md(root, "skills/tela/models/ok.md", "# ok\n")
            _write_md(
                root,
                "skills/tela/SKILL.md",
                (
                    "---\nname: wrong\ndescription:\n---\n"
                    "[escape1](../../docs/MAGI2_PROMPT_GUIDE.md)\n"
                    "[missing](models/missing.md)\n"
                    "![img](../../outside.png)\n"
                    "[anchor](#section)\n"
                    "[ext](https://example.com/x)\n"
                    "[good](models/ok.md#top)\n"
                    "```markdown\n[ignored](../../docs/MAGI2_PROMPT_GUIDE.md)\n```\n"
                ),
            )
            _write_md(
                root,
                "skills/tela/tasks/deep.md",
                "[escape2](../../../docs/MAGI2_PROMPT_GUIDE.md)\n",
            )
            sym = root / "skills/tela/models/sym_escape.md"
            try:
                sym.symlink_to(root / "docs/MAGI2_PROMPT_GUIDE.md")
                _write_md(root, "skills/tela/tasks/sym.md", "[sym](../models/sym_escape.md)\n")
                has_sym = True
            except OSError:
                has_sym = False

            errs = cdc.verify_paths([root / "skills"], repo_root=root, schema=self.schema)
            joined = "\n".join(errs)
            self.assertIn("name: tela", joined)
            self.assertIn("non-empty 'description'", joined)
            self.assertIn("escapes tela/", joined)
            self.assertIn("broken link target 'models/missing.md'", joined)
            self.assertNotIn("ignored", joined)
            self.assertNotIn("example.com", joined)
            self.assertNotIn("models/ok.md", joined)
            if has_sym:
                self.assertIn("sym_escape.md", joined)

    def test_skip_pragma_requires_reason_and_is_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            md = _write_md(
                root,
                "docs/skips.md",
                (
                    "<!-- docs-cli: skip -->\n"
                    "```json\n{bad}\n```\n"
                    "<!-- docs-cli: skip (intentional ellipsis snippet) -->\n"
                    "```json\n{...}\n```\n"
                    "```bash\n"
                    "# docs-cli: skip\n"
                    'tela render --prompt "ok" -o a.mp4\n'
                    "# docs-cli: skip (illustrative undefined flag)\n"
                    'tela render --bogus-flag-skipped --prompt "ok" -o b.mp4\n'
                    'tela render --bogus-flag-caught --prompt "ok" -o c.mp4\n'
                    "```\n"
                ),
            )
            errs = cdc.verify_paths([md], repo_root=root, schema=self.schema)
            joined = "\n".join(errs)
            self.assertEqual(len(errs), 4, errs)
            self.assertIn("requires a non-empty (reason)", joined)
            self.assertIn("bogus-flag-caught", joined)
            self.assertNotIn("bogus-flag-skipped", joined)

    def test_dry_run_shim_fail_closed_and_hermetic_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env_log = tmp / "env.json"
            shim = _make_python_shim(
                tmp,
                f"""import json, os, sys, time
args = sys.argv[1:]
if args == ["--cli-schema"]:
    print(json.dumps({json.dumps(self.schema)}))
    sys.exit(0)
if "--hang-me" in args or "hang" in " ".join(args):
    time.sleep(5)
if "fail-me" in " ".join(args):
    print("checkpoint not found", file=sys.stderr)
    sys.exit(1)
if "empty-fam" in " ".join(args):
    print(json.dumps({{"dry_run": True, "family": ""}}))
    sys.exit(0)
with open({json.dumps(str(env_log))}, "w", encoding="utf-8") as fh:
    json.dump({{k: os.environ.get(k) for k in ("TELA_OFFLINE", "COMFYUI_MODELS", "HF_HUB_CACHE", "HF_HOME", "CUDA_VISIBLE_DEVICES")}}, fh)
fam = ""
if "--family" in args:
    fam = args[args.index("--family") + 1]
print(json.dumps({{"dry_run": True, "family": fam}}))
""",
            )
            md_ok = _write_md(
                tmp,
                "docs/shim_ok.md",
                '```bash\ntela render --checkpoint magi2_482b.safetensors --prompt "ok" -o out.mp4\n```\n',
            )
            self.assertEqual(cdc.verify_paths([md_ok], repo_root=tmp, tela_bin=shim, schema=self.schema), [])
            captured = json.loads(env_log.read_text(encoding="utf-8"))
            self.assertEqual(captured["TELA_OFFLINE"], "1")
            self.assertEqual(captured["COMFYUI_MODELS"], "off")
            self.assertEqual(captured["HF_HUB_CACHE"], "off")
            self.assertEqual(captured["HF_HOME"], "off")
            self.assertEqual(captured["CUDA_VISIBLE_DEVICES"], "")

            md_bad = _write_md(
                tmp,
                "docs/shim_bad.md",
                (
                    "```bash\n"
                    'tela render --checkpoint magi2_482b.safetensors --prompt "fail-me" -o a.mp4\n'
                    'tela render --checkpoint magi2_482b.safetensors --prompt "empty-fam" -o b.mp4\n'
                    'tela render --checkpoint magi2_482b.safetensors --prompt "hang" -o c.mp4\n'
                    "```\n"
                ),
            )
            with mock.patch.object(cdc, "SUBPROCESS_TIMEOUT_S", 0.3):
                errs = cdc.verify_paths([md_bad], repo_root=tmp, tela_bin=shim, schema=self.schema)
            self.assertEqual(len(errs), 3, errs)
            self.assertIn("checkpoint not found", errs[0])
            self.assertIn("empty family", errs[1])
            self.assertIn("timed out", errs[2])

    def test_real_tela_binary_dry_run_all_subcommands_and_schema_parity(self) -> None:
        if TELA_BIN is None:
            return
        live_schema = cdc.run_tela_cli_schema(TELA_BIN)
        self.assertEqual(self.schema, live_schema)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = cdc._hermetic_env(tmp)
            media = tmp / "sample.png"
            clip = tmp / "clip.mp4"
            media.write_bytes(b"x")
            clip.write_bytes(b"x")

            def run_tela(*argv: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [str(TELA_BIN), *argv],
                    cwd=cdc.ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )

            # All 7 subcommands --dry-run exit 0 fast with zero network/socket/GPU.
            ok_cases = [
                ("render", "--dry-run", "--family", "magi2", "--checkpoint", "dummy_magi2.safetensors",
                 "--audio-vae", "dummy_aud.st", "--audio-latent-stats", "dummy_stats.st", "--prompt", "hi"),
                ("render", "--dry-run", "--family", "h3", "--checkpoint", "dummy_h3.safetensors",
                 "--lora", "dummy_lora.st:1.0:fold", "--prompt", "hi"),
                ("serve", "--dry-run", "--checkpoint", "dummy_h3.safetensors", "--listen", "127.0.0.1:8765"),
                ("decode", "--dry-run", "seg1.safetensors", "seg2.safetensors:overlap=auto", "-o", str(tmp / "out.mp4")),
                ("refmod", "--dry-run", "--family", "h3", "--ref", f"{media}:1mp", "--retention", "0.5", "-o", "dama"),
                ("quantize", "--dry-run", "--in", "dummy.safetensors", "-o", str(tmp / "q.safetensors"), "--format", "int4"),
                ("pull", "--dry-run", "ref2va", "--yes"),
                ("pull", "--dry-run", "--list"),
                ("doctor", "--dry-run", "--json"),
            ]
            for argv in ok_cases:
                p = run_tela(*argv)
                self.assertEqual(p.returncode, 0, f"expected 0 for {argv}, got rc={p.returncode}: {p.stderr}")
                payload = json.loads(p.stdout)
                self.assertTrue(payload.get("dry_run"), f"missing dry_run=true for {argv}")

            # --family magi2 --dry-run must NOT inherit H3 presets/default.txt.
            p_magi = run_tela("render", "--dry-run", "--family", "magi2", "--prompt", "hi")
            self.assertEqual(p_magi.returncode, 0, p_magi.stderr)
            magi_plan = json.loads(p_magi.stdout)
            self.assertEqual(magi_plan["family"], "magi2")
            self.assertEqual(magi_plan["preset"], "")
            self.assertFalse(magi_plan["preset_auto"])

            # --family WITHOUT --dry-run MUST fail cleanly.
            p_nofam = run_tela("render", "--family", "magi2", "--prompt", "hi")
            self.assertNotEqual(p_nofam.returncode, 0)
            self.assertIn("--dry-run", p_nofam.stderr)

            # Real MAGI-2 and H3 invalid option combos MUST hard-fail!
            bad_cases = [
                ("render", "--dry-run", "--family", "magi2", "--sampler", "unipc", "--resume", "step.safetensors", "--prompt", "hi"),
                ("render", "--dry-run", "--family", "magi2", "--dub", str(clip), "--audio", "none", "--prompt", "hi"),
                ("render", "--dry-run", "--family", "magi2", "--resolution", "999p", "--prompt", "hi"),
                ("render", "--dry-run", "--family", "magi2", "--extend", str(clip), "--prompt", "hi"),
                ("render", "--dry-run", "--family", "magi2", "--step-cache", "liteca", "--prompt", "hi"),
                ("render", "--dry-run", "--family", "h3", "--spectral", "on", "--canvas", str(media), "--prompt", "hi"),
                ("render", "--dry-run", "--family", "ideogram4", "--cfg", "5.0", "--prompt-neg", "bad", "--prompt", "hi"),
                ("refmod", "--dry-run", "--family", "h3", "--ref", str(media), "--keep", "0.5", "-o", "bad"),
                ("pull", "--dry-run", "nonexistent_recipe"),
                ("pull", "--dry-run", "ref2va", "--quant", "dit=bogus_fmt"),
            ]
            for argv in bad_cases:
                p = run_tela(*argv)
                self.assertNotEqual(p.returncode, 0, f"expected non-zero for invalid combo {argv}")


def main(argv: list[str] | None = None) -> int:
    global TELA_BIN
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--tela-bin", type=Path, default=None)
    known, remaining = ap.parse_known_args(argv)
    TELA_BIN = known.tela_bin
    if TELA_BIN is not None and not TELA_BIN.is_file():
        print(f"test_check_docs_cli: --tela-bin not found: {TELA_BIN}", file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CheckDocsCliTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

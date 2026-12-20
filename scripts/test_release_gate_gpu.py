#!/usr/bin/env python3
"""Unit tests for scripts/release_gate_gpu.py (offline, zero GPU required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compare_latents as cl  # noqa: E402
import release_gate_gpu as rg  # noqa: E402


class ReleaseGateGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_release_gate_gpu_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_manifest(self, create_files: bool = True) -> Path:
        slots = {
            "h3_ckpt": self.tmp / "h3_int8.safetensors",
            "h3_image_ckpt": self.tmp / "h3_image_int4.safetensors",
            "ideogram4_ckpt": self.tmp / "ideogram4_int8.safetensors",
            "dama_sheet": self.tmp / "dama_sheet_final.png",
            "cara_face": self.tmp / "cara-face.png",
            "guide_crush": self.tmp / "guide-crush-3s.mp4",
            "guide_nightcar": self.tmp / "drive-car-night-3s.mp4",
            "prompt_01_crush": self.tmp / "01_crush.txt",
            "prompt_02_nightcar": self.tmp / "02_nightcar.txt",
            "prompt_04_cara": self.tmp / "04_cara.txt",
            "prompt_05_diner": self.tmp / "05_diner.txt",
            "prompt_09_hallway_t2i": self.tmp / "09_hallway.txt",
        }
        if create_files:
            for p in slots.values():
                p.write_text("stub", encoding="utf-8")
        mp = self.tmp / "manifest.json"
        mp.write_text(json.dumps({"assets": {k: str(v) for k, v in slots.items()}}, indent=2), encoding="utf-8")
        return mp

    def test_parse_perf_lines_and_warn_fail_closed(self) -> None:
        stderr = "\n".join(
            [
                "render · crush · 3.0 s at 0.92 MP · 12.4 s",
                "[tela:perf] qkv_chunk=ON quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON "
                "text_evictions=0 heap_parks=0 streamed_blocks=0/50 overlap_encode=ON "
                "enc=1.42s dit=8.50s vae=0.00s total=10.10s",
                "[tela:perf:warn] qkv_chunk=OFF(branch_lora); heap_parks=1 (evicted)",
            ]
        )
        parsed = rg.parse_perf_lines(stderr)
        self.assertEqual(len(parsed["records"]), 1)
        rec = parsed["records"][0]
        self.assertEqual(rec["streamed_blocks"], 0)
        self.assertEqual(rec["total_blocks"], 50)
        self.assertAlmostEqual(rec["dit_s"], 8.50)
        self.assertAlmostEqual(rec["total_s"], 10.10)
        self.assertEqual(len(parsed["perf_warns"]), 1)

        fails = rg.evaluate_case_floors("A1_h3_ref2va_crush_int8", {**rec, "perf_warns": parsed["perf_warns"]})
        self.assertTrue(any("[tela:perf:warn]" in f for f in fails))

        # Tight 12G case explicitly allows streamed_blocks/heap_parks tags only.
        allowed = rg.CASE_ALLOWED_WARN_TAGS["C1_h3_tight_12g_streaming"]
        self.assertEqual(rg.filter_unexpected_perf_warns(["streamed_blocks=12/50; heap_parks=1"], allowed), [])
        self.assertEqual(
            rg.filter_unexpected_perf_warns(["streamed_blocks=12/50; swiglu_quant=OFF(bug)"], allowed),
            ["swiglu_quant=OFF(bug)"],
        )

    def test_vram_leak_and_orphan_fail_closed(self) -> None:
        clean = {"perf_warns": [], "heap_parks": 0, "vram_leak_mb": 0.0, "orphan_count": 0, "oom_killed": False}
        self.assertEqual(rg.evaluate_case_floors("E1_mem_leak_and_request_replay", clean), [])

        leaked = {**clean, "vram_leak_mb": 12.5, "orphan_count": 1, "oom_killed": True}
        fails = rg.evaluate_case_floors("E1_mem_leak_and_request_replay", leaked)
        self.assertTrue(any("vram_leak_mb" in f for f in fails))
        self.assertTrue(any("orphan_count" in f for f in fails))
        self.assertTrue(any("OOM" in f for f in fails))

    def test_baseline_ratchet_and_golden_latent_compare(self) -> None:
        lat_base = self.tmp / "base_lat.safetensors"
        lat_ok = self.tmp / "cur_lat_ok.safetensors"
        lat_bad = self.tmp / "cur_lat_bad.safetensors"
        req_base = self.tmp / "base_req.safetensors"
        req_ok = self.tmp / "cur_req_ok.safetensors"

        vals = [0.25 * (i % 7 - 3) for i in range(24 * 1 * 2 * 2)]
        text_vals = [0.5 * ((i % 11) - 5) for i in range(8 * 16)]
        cl.write_safetensors(lat_base, {"video": ("F32", [24, 1, 2, 2], vals)})
        cl.write_safetensors(lat_ok, {"video": ("F32", [24, 1, 2, 2], [v + 1e-4 for v in vals])})
        cl.write_safetensors(lat_bad, {"video": ("F32", [24, 1, 2, 2], [v + 0.5 for v in vals])})
        cl.write_safetensors(req_base, {"text": ("BF16", [8, 16], text_vals)})
        cl.write_safetensors(req_ok, {"text": ("BF16", [8, 16], text_vals)})

        baseline_doc = {
            "schema_version": rg.SCHEMA_VERSION,
            "dry_run": False,
            "ratchet_policy": rg.DEFAULT_RATCHET_POLICY,
            "cases": {
                "A1_h3_ref2va_crush_int8": {
                    "dit_s": 10.0,
                    "total_s": 12.0,
                    "streamed_blocks": 0,
                    "compare_mode": "tight",
                    "latent_path": str(lat_base),
                    "request_path": str(req_base),
                }
            },
        }

        cur_ok = {
            "A1_h3_ref2va_crush_int8": {
                "status": "PASS",
                "dit_s": 10.5,
                "total_s": 12.5,
                "streamed_blocks": 0,
                "compare_mode": "tight",
                "latent_path": str(lat_ok),
                "request_path": str(req_ok),
            }
        }
        self.assertEqual(rg.compare_against_baseline(cur_ok, baseline_doc), [])

        cur_regressed = {
            "A1_h3_ref2va_crush_int8": {
                "status": "PASS",
                "dit_s": 12.0,
                "total_s": 14.0,
                "streamed_blocks": 4,
                "compare_mode": "tight",
                "latent_path": str(lat_bad),
                "request_path": str(req_ok),
            }
        }
        fails = rg.compare_against_baseline(cur_regressed, baseline_doc)
        self.assertTrue(any("dit_s" in f for f in fails))
        self.assertTrue(any("total_s" in f for f in fails))
        self.assertTrue(any("streamed_blocks" in f for f in fails))
        self.assertTrue(any("golden latent drift" in f for f in fails))

        dry_baseline = {**baseline_doc, "dry_run": True}
        self.assertTrue(any("dry-run" in f for f in rg.compare_against_baseline(cur_ok, dry_baseline)))

    def test_manifest_fail_closed_in_release_and_dry_run_cli(self) -> None:
        mp_full = self._make_manifest(create_files=True)
        out_json = self.tmp / "dry_receipt.json"
        r = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/release_gate_gpu.py"),
                "--manifest",
                str(mp_full),
                "--tier",
                "release",
                "--dry-run",
                "--json-out",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(doc["dry_run"])
        self.assertTrue(doc["passed"])
        self.assertEqual(len(doc["cases"]), len(rg.CASE_SPECS))
        self.assertIn("--save-request", doc["cases"]["A1_h3_ref2va_crush_int8"]["commands"][0])
        self.assertIn("--decode=off", doc["cases"]["D1_ideogram4_decode_off"]["commands"][0])

        # --record-baseline + --dry-run must fail closed with exit code 2.
        r_bad_rec = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/release_gate_gpu.py"),
                "--manifest",
                str(mp_full),
                "--dry-run",
                "--record-baseline",
                str(self.tmp / "base.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_bad_rec.returncode, 2)

        # --allow-missing is forbidden in --tier release.
        _, _, errs = rg.validate_manifest_for_cases(
            {}, rg.select_cases("release"), tier="release", allow_missing=True, check_exists=False
        )
        self.assertTrue(any("forbidden" in e for e in errs))


if __name__ == "__main__":
    unittest.main()

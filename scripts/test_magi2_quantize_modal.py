#!/usr/bin/env python3
"""Offline unit tests for tools/magi2_quantize_modal.py (zero GPU / zero Modal required)."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import magi2_quantize_modal as mq  # noqa: E402


def _parse_cpp_moe_rules(cpp_src: str) -> dict[str, dict[str, tuple[str, str]]]:
    """Parse W_gate_up / W_down switch cases from native/src/models/magi2/quant_policy.cpp."""
    profile_map = {
        "int8_convrot": "int8-convrot",
        "dynamic_nvfp4": "dynamic-nvfp4",
        "ud_exl3_3_0": "ud-exl3-3.0",
        "ud_exl3_2_5": "ud-exl3-2.5",
        "ud_exl3_2_0": "ud-exl3-2.0",
    }
    parsed: dict[str, dict[str, tuple[str, str]]] = {}
    for mat in ("W_gate_up", "W_down"):
        m = re.search(rf'ends_with\("\.mlp\.moe_mlp\.{mat}"\)\)\s*\{{(.*?)\n  \}}', cpp_src, re.S)
        assert m is not None, f"failed to locate {mat} block in quant_policy.cpp"
        block = m.group(1)
        mat_rules: dict[str, tuple[str, str]] = {}
        for cm in re.finditer(r"case\s+QuantProfile::([a-z0-9_]+):\s*return\s+([^;]+);", block):
            prof = profile_map[cm.group(1)]
            expr = cm.group(2).strip()
            tm = re.match(
                r"outer\s*\?\s*TensorPrecision::([a-z0-9_]+)\s*:\s*TensorPrecision::([a-z0-9_]+)",
                expr,
            )
            if tm:
                mat_rules[prof] = (tm.group(1), tm.group(2))
            else:
                sm = re.match(r"TensorPrecision::([a-z0-9_]+)", expr)
                assert sm is not None, f"unparsed expression in quant_policy.cpp: {expr}"
                mat_rules[prof] = (sm.group(1), sm.group(1))
        parsed[mat] = mat_rules
    return parsed


class Magi2QuantizeModalTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_magi2_quantize_modal_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_profile_bitmaps_match_cpp_quant_policy_1to1(self) -> None:
        cpp_path = ROOT / "native/src/models/magi2/quant_policy.cpp"
        cpp_src = cpp_path.read_text(encoding="utf-8")

        # 1. Verify outer MoE layer bounds match quant_policy.cpp exactly.
        self.assertIn("(layer >= 2 && layer <= 5) || (layer >= 34 && layer <= 37)", cpp_src)
        for layer in range(mq.NUM_LAYERS):
            expected_outer = (2 <= layer <= 5) or (34 <= layer <= 37)
            self.assertEqual(mq.is_outer_moe_layer(layer), expected_outer)

        # 2. Verify every profile's W_gate_up and W_down outer/inner classifications match quant_policy.cpp 1:1.
        cpp_rules = _parse_cpp_moe_rules(cpp_src)
        self.assertEqual(set(cpp_rules["W_gate_up"].keys()), set(mq.PROFILES))
        self.assertEqual(set(cpp_rules["W_down"].keys()), set(mq.PROFILES))

        for prof in mq.PROFILES:
            for layer in mq.MOE_LAYERS:
                outer = mq.is_outer_moe_layer(layer)
                for mat in ("W_gate_up", "W_down"):
                    expected = cpp_rules[mat][prof][0 if outer else 1]
                    got = mq.classify_tensor(f"block.layers.{layer}.mlp.moe_mlp.{mat}", prof)
                    self.assertEqual(got, expected, f"drift on profile={prof} layer={layer} {mat}")

        # 3. Verify all 856 canonical tensors match C++ critical/dense/MoE invariants.
        tensors = mq.canonical_856_tensors()
        self.assertEqual(len(tensors), 856)
        for prof in mq.PROFILES:
            for name, _, _ in tensors:
                prec = mq.classify_tensor(name, prof)
                is_critical = (
                    name.startswith(("pre_adapter.", "post_adapter."))
                    or ".mhc_attn." in name
                    or ".mhc_mlp." in name
                    or ".router." in name
                    or name.endswith(".sinks")
                    or ".attention.linear_g." in name
                    or "_norm." in name
                )
                if is_critical:
                    self.assertEqual(prec, "bf16", f"{prof}: critical tensor {name} must stay bf16, got {prec}")
                elif name.endswith((".mlp.moe_mlp.W_gate_up", ".mlp.moe_mlp.W_down")):
                    self.assertNotEqual(prec, "bf16")
                else:
                    self.assertEqual(prec, "int8_convrot", f"{prof}: dense tensor {name} must stay int8_convrot")

        with self.assertRaises(ValueError):
            mq.classify_tensor("block.layers.2.unknown_proj.weight", "ud-exl3-2.5")
        with self.assertRaises(ValueError):
            mq.parse_quant_profile("unknown-profile")

    def test_dry_run_plans_and_cli_across_all_profiles(self) -> None:
        sizes_gb: dict[str, float] = {}
        for prof in mq.PROFILES:
            json_out = self.tmp / f"plan_{prof}.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/magi2_quantize_modal.py"),
                    "--profile",
                    prof,
                    "--dry-run",
                    "--json-out",
                    str(json_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn(f"profile={prof} (DRY-RUN PLAN)", proc.stdout)
            plan = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(plan["profile"], prof)
            self.assertEqual(plan["total_tensors"], 856)
            self.assertEqual(plan["shard_count"], 41)
            self.assertEqual(len(plan["shards"]), 41)
            self.assertEqual(len(plan["layers"]), 40)
            self.assertLessEqual(plan["hessian_bytes"], mq.MAX_HESSIAN_BYTES)
            sizes_gb[prof] = float(plan["total_quant_gb"])

            if prof.startswith("ud-exl3-"):
                for row in plan["layers"]:
                    if row["kind"].startswith("moe_"):
                        self.assertIn(row["w13_bits"], (2, 3, 4))
                        self.assertIn(row["w2_bits"], (2, 3, 4))
                        self.assertGreaterEqual(row["w2_bits"], row["w13_bits"])

        # Verify strict size ordering and Master Spec ballpark GB targets.
        self.assertLess(sizes_gb["ud-exl3-2.0"], sizes_gb["ud-exl3-2.5"])
        self.assertLess(sizes_gb["ud-exl3-2.5"], sizes_gb["ud-exl3-3.0"])
        self.assertLess(sizes_gb["ud-exl3-3.0"], sizes_gb["dynamic-nvfp4"])
        self.assertLess(sizes_gb["dynamic-nvfp4"], sizes_gb["int8-convrot"])
        self.assertAlmostEqual(sizes_gb["dynamic-nvfp4"], 280.2, delta=1.0)
        self.assertAlmostEqual(sizes_gb["ud-exl3-3.0"], 199.6, delta=3.0)
        self.assertAlmostEqual(sizes_gb["ud-exl3-2.5"], 169.6, delta=3.0)
        self.assertAlmostEqual(sizes_gb["ud-exl3-2.0"], 141.6, delta=3.0)

    def test_parity_gate_thresholds_pass_and_fail_closed(self) -> None:
        good_metrics = {
            "min_layer_cos": 0.999,
            "v_video_cos": 0.998,
            "v_video_psnr_db": 31.5,
            "v_audio_cos": 0.998,
            "v_audio_psnr_db": 31.0,
            "rgb_psnr_db": 29.0,
            "audio_rms_dbfs": -24.0,
            "audio_comb_40hz_db": 0.4,
        }
        for prof in (*mq.PROFILES, "w4a8-convrot"):
            res = mq.verify_parity_gate(prof, good_metrics)
            self.assertTrue(res["passed"], f"{prof}: {res['failures']}")

        # Each individual §5.D metric violation must fail closed on ud-exl3-2.5.
        for key, bad_val in (
            ("min_layer_cos", 0.994),
            ("v_video_cos", 0.994),
            ("v_video_psnr_db", 26.9),
            ("v_audio_cos", 0.993),
            ("v_audio_psnr_db", 26.9),
            ("rgb_psnr_db", 25.9),
            ("audio_rms_dbfs", -65.0),
            ("audio_comb_40hz_db", 1.6),
        ):
            bad = {**good_metrics, key: bad_val}
            res = mq.verify_parity_gate("ud-exl3-2.5", bad)
            self.assertFalse(res["passed"], f"{key}={bad_val} must fail")
            self.assertTrue(any(key in f for f in res["failures"]), res["failures"])

        # Missing & non-finite metrics must fail closed.
        missing = {k: v for k, v in good_metrics.items() if k != "v_audio_psnr_db"}
        self.assertFalse(mq.verify_parity_gate("ud-exl3-2.5", missing)["passed"])
        nan_m = {**good_metrics, "v_video_cos": math.nan}
        self.assertFalse(mq.verify_parity_gate("ud-exl3-2.5", nan_m)["passed"])

        # CLI --verify-parity-json returns 0 on pass, 1 on fail, 2 on bad profile.
        ok_p = self.tmp / "parity_ok.json"
        bad_p = self.tmp / "parity_bad.json"
        ok_p.write_text(json.dumps(good_metrics), encoding="utf-8")
        bad_p.write_text(json.dumps({**good_metrics, "v_audio_cos": 0.95}), encoding="utf-8")
        r_ok = subprocess.run(
            [sys.executable, str(ROOT / "tools/magi2_quantize_modal.py"), "--profile", "ud-exl3-2.5", "--verify-parity-json", str(ok_p)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        r_bad = subprocess.run(
            [sys.executable, str(ROOT / "tools/magi2_quantize_modal.py"), "--profile", "ud-exl3-2.5", "--verify-parity-json", str(bad_p)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
        r_err = subprocess.run(
            [sys.executable, str(ROOT / "tools/magi2_quantize_modal.py"), "--profile", "bogus", "--verify-parity-json", str(ok_p)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_err.returncode, 2, r_err.stdout + r_err.stderr)


if __name__ == "__main__":
    unittest.main()

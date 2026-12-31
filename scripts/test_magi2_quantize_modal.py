#!/usr/bin/env python3
"""Offline unit tests for tools/magi2_quantize_modal.py (zero GPU / zero Modal required)."""

from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None

try:
    from safetensors.torch import save_file as st_save_file  # type: ignore[import-not-found]
except ImportError:
    st_save_file = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import magi2_quantize_modal as mq  # noqa: E402


def _parse_cpp_moe_rules(cpp_src: str) -> dict[str, dict[str, tuple[str, str]]]:
    """Parse W_gate_up / W_down switch cases from native/src/models/magi2/quant_plan.cpp."""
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
        assert m is not None, f"failed to locate {mat} block in quant_plan.cpp"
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
                assert sm is not None, f"unparsed expression in quant_plan.cpp: {expr}"
                mat_rules[prof] = (sm.group(1), sm.group(1))
        parsed[mat] = mat_rules
    return parsed


class Magi2QuantizeModalTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_magi2_quantize_modal_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_profile_bitmaps_match_cpp_quant_plan_1to1(self) -> None:
        cpp_path = ROOT / "native/src/models/magi2/quant_plan.cpp"
        cpp_src = cpp_path.read_text(encoding="utf-8")

        # 1. Verify outer MoE layer bounds match quant_plan.cpp exactly.
        self.assertIn("(layer >= 2 && layer <= 5) || (layer >= 34 && layer <= 37)", cpp_src)
        for layer in range(mq.NUM_LAYERS):
            expected_outer = (2 <= layer <= 5) or (34 <= layer <= 37)
            self.assertEqual(mq.is_outer_moe_layer(layer), expected_outer)

        # 2. Verify every profile's W_gate_up and W_down outer/inner classifications match quant_plan.cpp 1:1.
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
            self.assertEqual(mq.DEFAULT_HF_SRC_REPO, "sand-ai/MAGI-2")
            self.assertEqual(mq.DEFAULT_MODAL_HF_SECRET, "huggingface-secret")
            self.assertEqual(plan["calibration_suite"]["repo"], "sfumato-ai/tela-calibration-suite")
            self.assertEqual(plan["calibration_suite"]["family"], "families/magi2")
            self.assertRegex(plan["calibration_suite"]["rev"], r"^[0-9a-f]{40}$")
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

    def test_local_parity_validation_and_clobber_guard(self) -> None:
        # 1. load_and_validate_parity_metrics fails fast locally before remote GPU provisioning.
        with self.assertRaises(RuntimeError):
            mq.load_and_validate_parity_metrics("ud-exl3-2.5", None, out_repo="org/repo", skip_parity_gate=False)
        with self.assertRaises(FileNotFoundError):
            mq.load_and_validate_parity_metrics(
                "ud-exl3-2.5", self.tmp / "missing.json", out_repo="org/repo", skip_parity_gate=False
            )
        bad_p = self.tmp / "bad_parity.json"
        bad_p.write_text(json.dumps({"min_layer_cos": 0.90}), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            mq.load_and_validate_parity_metrics("ud-exl3-2.5", bad_p, out_repo="org/repo", skip_parity_gate=False)

        good_metrics = {
            "min_layer_cos": 0.997,
            "v_video_cos": 0.996,
            "v_video_psnr_db": 28.5,
            "v_audio_cos": 0.996,
            "v_audio_psnr_db": 28.0,
            "rgb_psnr_db": 27.0,
            "audio_rms_dbfs": -20.0,
            "audio_comb_40hz_db": 0.3,
        }
        ok_p = self.tmp / "ok_parity.json"
        ok_p.write_text(json.dumps(good_metrics), encoding="utf-8")
        loaded = mq.load_and_validate_parity_metrics("ud-exl3-2.5", ok_p, out_repo="org/repo", skip_parity_gate=False)
        self.assertEqual(loaded, good_metrics)
        self.assertIsNone(
            mq.load_and_validate_parity_metrics("ud-exl3-2.5", None, out_repo="org/repo", skip_parity_gate=True)
        )
        self.assertIsNone(
            mq.load_and_validate_parity_metrics("ud-exl3-2.5", None, out_repo=None, skip_parity_gate=False)
        )

        # 2. stream_quantize_checkpoint rejects src_dir == out_dir in-place clobber even without torch.
        same = self.tmp / "same_dir"
        same.mkdir()
        with self.assertRaises(ValueError):
            mq.stream_quantize_checkpoint(same, same, "dynamic-nvfp4")

    def test_unpack_head_hessians_offline(self) -> None:
        """Exercise _unpack_head_hessians for both 'H_tri' and legacy 'H' without requiring torch."""

        class _FakeTensor:
            def __init__(self, data: list[Any], shape: tuple[int, ...]) -> None:
                self.data = data
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = "float32"
                self.device = "cpu"

            def __setitem__(self, key: tuple[Any, ...], value: _FakeTensor) -> None:
                _, rows, cols = key
                for h_idx in range(self.shape[0]):
                    for k, (r_idx, c_idx) in enumerate(zip(rows, cols, strict=True)):
                        self.data[h_idx][r_idx][c_idx] = value.data[h_idx][k]

        class _FakeTorch:
            @staticmethod
            def triu_indices(rows: int, cols: int, device: str = "cpu") -> tuple[list[int], list[int]]:
                del device
                r_out, c_out = [], []
                for r_idx in range(rows):
                    for c_idx in range(r_idx, cols):
                        r_out.append(r_idx)
                        c_out.append(c_idx)
                return r_out, c_out

            @staticmethod
            def zeros(shape: tuple[int, int, int], dtype: str = "float32", device: str = "cpu") -> _FakeTensor:
                del dtype, device
                h_cnt, d0, d1 = shape
                return _FakeTensor([[[0.0 for _ in range(d1)] for _ in range(d0)] for _ in range(h_cnt)], shape)

        fake_torch = _FakeTorch()
        # 2 heads x D=3 upper-tri packed length = 6: [(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)]
        packed = _FakeTensor(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            ],
            (2, 6),
        )
        got = mq._unpack_head_hessians({"H_tri": packed}, fake_torch)
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got.shape, (2, 3, 3))
        self.assertEqual(
            got.data[0],
            [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]],
        )
        self.assertEqual(
            got.data[1],
            [[10.0, 20.0, 30.0], [20.0, 40.0, 50.0], [30.0, 50.0, 60.0]],
        )

        # Legacy full 'H' passes through unchanged, and 'H_tri' takes precedence when both exist.
        legacy = _FakeTensor([[[9.0, 0.0], [0.0, 9.0]]], (1, 2, 2))
        self.assertIs(mq._unpack_head_hessians({"H": legacy}, fake_torch), legacy)
        pref = mq._unpack_head_hessians({"H_tri": packed, "H": legacy}, fake_torch)
        self.assertIsNotNone(pref)
        assert pref is not None
        self.assertEqual(pref.shape, (2, 3, 3))
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"unexpected": packed}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": _FakeTensor([], (0, 6))}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": _FakeTensor([], (2, 0))}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": _FakeTensor([], (2, 3, 3))}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": _FakeTensor([], (2, 7))}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H": _FakeTensor([], (0, 3, 3))}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H": _FakeTensor([], (2, 0, 0))}, fake_torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H": _FakeTensor([], (2, 3, 4))}, fake_torch)

    def test_finalize_checkpoint_index_offline(self) -> None:
        """Exercise finalize_checkpoint_index fail-closed missing-shard guard and complete 41-shard index write."""
        out_dir = self.tmp / "fin_out"
        out_dir.mkdir()
        with self.assertRaises(FileNotFoundError):
            mq.finalize_checkpoint_index(out_dir, "ud-exl3-2.5", stage_dir=self.tmp / "fin_stage")

        # Write 41 minimal valid safetensors shards + sidecars.
        for idx in range(1, mq.SHARD_COUNT + 1):
            sname = f"model-{idx:05d}-of-{mq.SHARD_COUNT:05d}.safetensors"
            hdr = json.dumps({
                "__metadata__": {"tela_nvfp4_layout": "row_major_low_even"},
                f"t_{idx}": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            }).encode("utf-8")
            (out_dir / sname).write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00\x00\x00\x00")
        (out_dir / "config.json").write_text('{"hidden_size":6144}\n', encoding="utf-8")
        (out_dir / "audio_latent_stats.safetensors").write_bytes(b"stub")

        res = mq.finalize_checkpoint_index(out_dir, "ud-exl3-2.5", stage_dir=self.tmp / "fin_stage")
        self.assertEqual(res["shard_count"], mq.SHARD_COUNT)
        self.assertEqual(res["weight_map_entries"], mq.SHARD_COUNT)
        idx_doc = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.assertEqual(idx_doc["metadata"]["tela_nvfp4_layout"], "row_major_low_even")
        self.assertEqual(idx_doc["metadata"]["tela_quant_profile"], "ud-exl3-2.5")
        self.assertEqual(idx_doc["metadata"]["tela_exl3_codebook"], "mcg")
        self.assertEqual(idx_doc["weight_map"]["t_1"], f"model-00001-of-{mq.SHARD_COUNT:05d}.safetensors")
        self.assertEqual(idx_doc["weight_map"][f"t_{mq.SHARD_COUNT}"], f"model-{mq.SHARD_COUNT:05d}-of-{mq.SHARD_COUNT:05d}.safetensors")

    @unittest.skipIf(torch is None, "torch not installed in this Python interpreter")
    def test_torch_convrot_nvfp4_hessian_exl3_and_streaming_checkpoint(self) -> None:
        assert torch is not None
        cpu = torch.device("cpu")

        # 1. ConvRot-256 orthogonality (H @ H.T == I, symmetric Householder C4^{otimes 4}).
        h256 = mq._build_convrot_h256(torch, cpu)
        self.assertEqual(tuple(h256.shape), (256, 256))
        eye = torch.eye(256, dtype=torch.float32)
        self.assertLess(float((h256 @ h256.T - eye).abs().max().item()), 1e-5)
        self.assertLess(float((h256 - h256.T).abs().max().item()), 1e-6)

        # 2. Chunked INT8-ConvRot 2D + 3D reconstruction & .comfy_quant metadata.
        gen = torch.Generator().manual_seed(42)
        w2d = torch.randn((16, 512), generator=gen, dtype=torch.float32)
        with mock.patch.object(mq, "_MAX_GPU_CHUNK_ELEMS", 2048):
            q2d = mq._quantize_int8_convrot_gpu(w2d, h256, cpu, torch)
        self.assertEqual(tuple(q2d["weight"].shape), (16, 512))
        self.assertEqual(q2d["weight"].dtype, torch.int8)
        self.assertEqual(tuple(q2d["weight_scale"].shape), (16,))
        meta2d = json.loads(bytes(q2d["comfy_quant"].tolist()).decode("utf-8"))
        self.assertEqual(meta2d, {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
        # Inverse rotation recovers w2d accurately.
        rot_rec = q2d["weight"].to(torch.float32) * q2d["weight_scale"].unsqueeze(-1)
        w2d_rec = torch.matmul(rot_rec.reshape(-1, 256), h256.T).reshape(16, 512)
        cos2d = float(torch.nn.functional.cosine_similarity(w2d.ravel(), w2d_rec.ravel(), dim=0).item())
        self.assertGreater(cos2d, 0.9995)

        w3d_i8 = torch.randn((4, 8, 256), generator=gen, dtype=torch.float32)
        q3d_i8 = mq._quantize_int8_convrot_gpu(w3d_i8, h256, cpu, torch)
        meta3d_i8 = json.loads(bytes(q3d_i8["comfy_quant"].tolist()).decode("utf-8"))
        self.assertEqual(meta3d_i8["num_experts"], 4)

        # 3. E2M1 exact ties-to-even boundaries matching nvfp4_format.h:67-77.
        probe_vals = torch.tensor([0.0, 0.25, 0.26, 0.74, 0.75, 1.25, 1.26, 1.74, 1.75, 2.5, 2.51, 3.49, 3.5, 5.0, 5.01, -6.0])
        got_nib = mq._encode_e2m1_nibbles(probe_vals, torch).tolist()
        self.assertEqual(got_nib, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 15])

        # 4. Chunked NVFP4 3D MoE: row_major_low_even nibble packing + per-expert weight_scale_2 + chunk invariance.
        e2m1_lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
        w3d_nv = torch.randn((4, 8, 32), generator=gen, dtype=torch.float32)
        # Give each expert a distinct amplitude so per-expert weight_scale_2 must differ!
        for e_i in range(4):
            w3d_nv[e_i] *= float(e_i + 1) * 2.0
        q_nv_full = mq._quantize_nvfp4_gpu(w3d_nv, cpu, torch)
        with mock.patch.object(mq, "_MAX_GPU_CHUNK_ELEMS", 64):
            q_nv_chunked = mq._quantize_nvfp4_gpu(w3d_nv, cpu, torch)
        self.assertTrue(torch.equal(q_nv_full["weight"], q_nv_chunked["weight"]))
        self.assertTrue(torch.equal(q_nv_full["weight_scale"].view(torch.uint8), q_nv_chunked["weight_scale"].view(torch.uint8)))
        self.assertTrue(torch.equal(q_nv_full["weight_scale_2"], q_nv_chunked["weight_scale_2"]))
        self.assertEqual(tuple(q_nv_full["weight"].shape), (4, 8, 16))
        self.assertEqual(tuple(q_nv_full["weight_scale"].shape), (4, 8, 2))
        self.assertEqual(tuple(q_nv_full["weight_scale_2"].shape), (4,))
        self.assertGreater(float(q_nv_full["weight_scale_2"][3].item()), float(q_nv_full["weight_scale_2"][0].item()) * 2.0)
        meta_nv = json.loads(bytes(q_nv_full["comfy_quant"].tolist()).decode("utf-8"))
        self.assertEqual(meta_nv, {"format": "nvfp4", "group_size": 16, "num_experts": 4})

        # Unpack assuming row_major_low_even (lo = even K, hi = odd K) and verify high cosine!
        packed = q_nv_full["weight"]
        lo_even = packed & 0x0F
        hi_odd = (packed >> 4) & 0x0F
        unpacked_nib = torch.stack((lo_even, hi_odd), dim=-1).reshape(4, 8, 32)
        signs = torch.where((unpacked_nib & 8) != 0, -1.0, 1.0)
        mags = e2m1_lut[(unpacked_nib & 7).long()]
        eff_sc = q_nv_full["weight_scale"].to(torch.float32).repeat_interleave(16, dim=-1) * q_nv_full["weight_scale_2"].view(4, 1, 1)
        w3d_rec = signs * mags * eff_sc
        cos_nv = float(torch.nn.functional.cosine_similarity(w3d_nv.ravel(), w3d_rec.ravel(), dim=0).item())
        self.assertGreater(cos_nv, 0.99)

        # 5. _damp_hessian_f64 makes zero/singular matrix SPD and rejects NaN.
        h_zero = torch.zeros((16, 16), dtype=torch.float32)
        h_spd = mq._damp_hessian_f64(h_zero, delta=0.01, min_diag_floor=1e-6, torch=torch)
        self.assertEqual(h_spd.dtype, torch.float64)
        self.assertGreater(float(torch.diagonal(h_spd).min().item()), 0.0)
        h_nan = torch.eye(8, dtype=torch.float32)
        h_nan[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            mq._damp_hessian_f64(h_nan, delta=0.01, min_diag_floor=1e-6, torch=torch)

        # 5b. Canonical packed upper-tri "H_tri" [H, D*(D+1)/2] & legacy "H" [H, D, D] unpacker.
        dim_h = 16
        heads_h = 4
        tri_idx = torch.triu_indices(dim_h, dim_h)
        a_rand = torch.randn((heads_h, dim_h, dim_h), generator=gen, dtype=torch.float32)
        sym_ref = torch.matmul(a_rand, a_rand.transpose(-1, -2))
        packed_tri = sym_ref[:, tri_idx[0], tri_idx[1]].contiguous()
        self.assertEqual(tuple(packed_tri.shape), (heads_h, dim_h * (dim_h + 1) // 2))

        unpacked_tri = mq._unpack_head_hessians({"H_tri": packed_tri}, torch)
        self.assertIsNotNone(unpacked_tri)
        self.assertEqual(tuple(unpacked_tri.shape), (heads_h, dim_h, dim_h))
        self.assertTrue(torch.equal(unpacked_tri, sym_ref))
        self.assertTrue(torch.equal(unpacked_tri, unpacked_tri.transpose(-1, -2)))
        for h_i in range(heads_h):
            h_spd_i = mq._damp_hessian_f64(unpacked_tri[h_i], delta=0.01, min_diag_floor=1e-6, torch=torch)
            self.assertEqual(tuple(h_spd_i.shape), (dim_h, dim_h))

        # Legacy full "H" stays backwards-compatible, and "H_tri" wins if both are present.
        unpacked_legacy = mq._unpack_head_hessians({"H": sym_ref}, torch)
        self.assertTrue(torch.equal(unpacked_legacy, sym_ref))
        unpacked_pref = mq._unpack_head_hessians({"H_tri": packed_tri, "H": torch.zeros_like(sym_ref)}, torch)
        self.assertTrue(torch.equal(unpacked_pref, sym_ref))
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"bogus": packed_tri}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": torch.zeros((0, 6))}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": torch.zeros((4, 0))}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": torch.zeros((4, 10, 10))}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H_tri": torch.zeros((4, 7))}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H": torch.zeros((0, 8, 8))}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H": torch.zeros((4, 0, 0))}, torch)
        with self.assertRaises(ValueError):
            mq._unpack_head_hessians({"H": torch.zeros((4, 8, 9))}, torch)

        if st_save_file is not None:
            from safetensors.torch import load_file as st_load_file  # type: ignore[import-not-found]

            htri_path = self.tmp / "layer_02_w13.safetensors"
            st_save_file({"H_tri": packed_tri}, str(htri_path))
            reloaded = mq._unpack_head_hessians(st_load_file(str(htri_path), device="cpu"), torch)
            self.assertTrue(torch.equal(reloaded, sym_ref))

        # 6. Mocked turboderp-org/exllamav3 quantize_exl3 call contract.
        calls: list[dict[str, object]] = []

        def fake_quantize_exl3(w_kn, h_data, quant_args, return_weight_q=False):
            k_in, n_out = int(w_kn.shape[0]), int(w_kn.shape[1])
            bits = int(quant_args["K"])
            calls.append({
                "shape": (k_in, n_out),
                "w_device": w_kn.device,
                "h_device": h_data["H"].device,
                "h_dtype": h_data["H"].dtype,
                "h_count": h_data["count"],
                "bits": bits,
                "devices": quant_args["devices"],
                "apply_out_scales": quant_args["apply_out_scales"],
                "sigma_reg": quant_args["sigma_reg"],
                "mcg": quant_args["mcg"],
                "mul1": quant_args["mul1"],
                "return_weight_q": return_weight_q,
            })
            return (
                {
                    "trellis": torch.full((k_in // 16, n_out // 16, bits * 16), bits, dtype=torch.int16),
                    "suh": torch.ones((k_in,), dtype=torch.float16),
                    "svh": torch.ones((n_out,), dtype=torch.float16),
                },
                0.001,
            )

        w_exl3 = torch.randn((4, 128, 128), generator=gen, dtype=torch.float32)
        q_exl3 = mq._quantize_exl3_moe_gpu(
            w_exl3, bits=3, head_hessians=None, device=cpu, torch=torch, quantize_fn=fake_quantize_exl3, num_heads=2
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0]["shape"], (128, 128))
        self.assertEqual(calls[0]["w_device"], cpu)
        self.assertEqual(calls[0]["h_device"], cpu)
        self.assertEqual(calls[0]["h_dtype"], torch.float32)
        self.assertEqual(calls[0]["h_count"], 1)
        self.assertEqual(calls[0]["bits"], 3)
        self.assertEqual(calls[0]["devices"], [cpu])
        self.assertTrue(calls[0]["apply_out_scales"])
        self.assertAlmostEqual(float(calls[0]["sigma_reg"]), 0.025, places=6)
        self.assertTrue(calls[0]["mcg"])
        self.assertFalse(calls[0]["mul1"])
        self.assertFalse(calls[0]["return_weight_q"])
        self.assertEqual(tuple(q_exl3["trellis"].shape), (4, 8, 8, 48))
        self.assertEqual(q_exl3["trellis"].dtype, torch.int16)
        self.assertEqual(tuple(q_exl3["suh"].shape), (4, 128))
        self.assertEqual(tuple(q_exl3["svh"].shape), (4, 128))
        self.assertEqual(q_exl3["mcg"].dtype, torch.int32)
        self.assertEqual(int(q_exl3["mcg"].item()) & 0xFFFFFFFF, 0xCBAC1FED)

        with self.assertRaises(ValueError):
            mq._quantize_exl3_moe_gpu(
                w_exl3,
                bits=3,
                head_hessians=torch.eye(64, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1),
                device=cpu,
                torch=torch,
                quantize_fn=fake_quantize_exl3,
                num_heads=2,
            )

        # 7. End-to-end streaming shard quant verifies safetensors __metadata__ tela_nvfp4_layout + atomic index.
        if st_save_file is not None:
            src = self.tmp / "src_ckpt"
            dst = self.tmp / "dst_ckpt"
            src.mkdir()
            shard_name = "model-00004-of-00041.safetensors"
            st_save_file(
                {
                    "block.layers.2.attention.sinks": torch.zeros((64,), dtype=torch.float32),
                    "block.layers.2.attention.linear_proj.weight": torch.randn((16, 256), generator=gen, dtype=torch.float32),
                    "block.layers.2.mlp.moe_mlp.W_gate_up": torch.randn((4, 16, 32), generator=gen, dtype=torch.float32),
                },
                str(src / shard_name),
            )
            (src / "config.json").write_text('{"hidden_size":6144}\n', encoding="utf-8")
            (src / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "block.layers.2.attention.sinks": shard_name,
                        "block.layers.2.attention.linear_proj.weight": shard_name,
                        "block.layers.2.mlp.moe_mlp.W_gate_up": shard_name,
                    }
                }),
                encoding="utf-8",
            )
            summary = mq.stream_quantize_checkpoint(src, dst, "dynamic-nvfp4")
            self.assertEqual(summary["shards_written"], 1)
            self.assertTrue((dst / "config.json").is_file())
            idx_doc = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx_doc["metadata"]["tela_nvfp4_layout"], "row_major_low_even")
            with (dst / shard_name).open("rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hlen).decode("utf-8"))
            self.assertEqual(hdr["__metadata__"]["tela_nvfp4_layout"], "row_major_low_even")
            self.assertEqual(hdr["block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale_2"]["shape"], [4])

            # 8. HF shard-by-shard streaming (--hf-src-repo + --delete-src-shard) deletes staged BF16 shard & resumes cleanly.
            self.assertEqual(mq.DEFAULT_MODAL_GPU, "L40S")
            parsed_cli = mq.build_parser().parse_args([
                "--local", "--profile", "ud-exl3-2.5",
                "--hf-src-repo", "SandAI-org/MAGI-2",
                "--out-dir", str(self.tmp / "out_hf"),
                "--delete-src-shard",
            ])
            self.assertTrue(parsed_cli.local)
            self.assertTrue(parsed_cli.delete_src_shard)
            self.assertEqual(parsed_cli.gpu, "L40S")

            fetched: list[str] = []

            def fake_fetch(repo_id: str, filename: str, local_dir: Path) -> Path:
                fetched.append(filename)
                dst_p = local_dir / filename
                dst_p.write_bytes((src / filename).read_bytes())
                return dst_p

            dst_hf = self.tmp / "dst_hf_stream"
            sum1 = mq.stream_quantize_checkpoint(
                None,
                dst_hf,
                "dynamic-nvfp4",
                hf_src_repo="SandAI-org/MAGI-2",
                delete_src_shard=True,
                fetch_file_fn=fake_fetch,
            )
            self.assertEqual(sum1["shards_written"], 1)
            self.assertEqual(sum1["shards_resumed"], 0)
            self.assertIn(shard_name, fetched)
            # Staging dir & BF16 shard deleted immediately after commit!
            self.assertFalse((dst_hf / ".src_stage").exists())
            self.assertTrue((dst_hf / shard_name).is_file())
            self.assertTrue((dst_hf / "model.safetensors.index.json").is_file())

            # Resuming skips already-committed shard without re-downloading it.
            fetched.clear()
            sum2 = mq.stream_quantize_checkpoint(
                None,
                dst_hf,
                "dynamic-nvfp4",
                hf_src_repo="SandAI-org/MAGI-2",
                delete_src_shard=True,
                fetch_file_fn=fake_fetch,
            )
            self.assertEqual(sum2["shards_written"], 0)
            self.assertEqual(sum2["shards_resumed"], 1)
            self.assertNotIn(shard_name, fetched)


if __name__ == "__main__":
    unittest.main()

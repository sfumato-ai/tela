#!/usr/bin/env python3
"""Unit self-tests for scripts/gate_contract.py."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gate_contract as gc  # noqa: E402


class GateContractTest(unittest.TestCase):
    def test_verify_ctest_zero_skip_log_pass_and_fail_modes(self) -> None:
        ok_log = (
            "    Start 1: core_math\n"
            "1/2 Test #1: core_math ........................   Passed    0.05 sec\n"
            "    Start 2: core_parse\n"
            "2/2 Test #2: core_parse .......................   Passed    0.03 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        ok, _ = gc.verify_ctest_zero_skip_log(ok_log, expected=2, repeat=1, label="cpu")
        self.assertTrue(ok)

        skip_log = (
            "1/2 Test #1: core_math ........................***Skipped   0.01 sec\n"
            "2/2 Test #2: core_parse .......................   Passed    0.03 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        ok_skip, msg_skip = gc.verify_ctest_zero_skip_log(skip_log, expected=2, repeat=1, label="cpu")
        self.assertFalse(ok_skip)
        self.assertIn("skipped=True", msg_skip)

        not_run_log = (
            "1/2 Test #1: core_math ........................   Passed    0.01 sec\n"
            "2/2 Test #2: core_parse .......................***Not Run   0.00 sec\n"
            "100% tests passed, 0 tests failed out of 2\n"
        )
        self.assertFalse(gc.verify_ctest_zero_skip_log(not_run_log, expected=2, repeat=1, label="cpu")[0])
        self.assertFalse(gc.verify_ctest_zero_skip_log(ok_log, expected=2, repeat=3, label="mt")[0])
        self.assertFalse(gc.verify_ctest_zero_skip_log(ok_log, expected=0, repeat=1, label="cpu")[0])

    def test_verify_sanitizer_output_requires_zero_error_summary(self) -> None:
        st, summary = gc.verify_sanitizer_output(0, "========= ERROR SUMMARY: 0 errors\n")
        self.assertEqual(st, "PASS")
        self.assertIn("0 errors", summary)

        st_race, _ = gc.verify_sanitizer_output(0, "========= RACECHECK SUMMARY: 0 hazards displayed\n")
        self.assertEqual(st_race, "PASS")

        st_sync, _ = gc.verify_sanitizer_output(0, "========= SYNCCHECK SUMMARY: 0 errors\n")
        self.assertEqual(st_sync, "PASS")

        st_init, _ = gc.verify_sanitizer_output(0, "========= INITCHECK SUMMARY: 0 errors\n")
        self.assertEqual(st_init, "PASS")

        st_missing, msg_missing = gc.verify_sanitizer_output(0, "test passed\n")
        self.assertEqual(st_missing, "FAIL")
        self.assertIn("missing", msg_missing)

        st_nonzero, _ = gc.verify_sanitizer_output(0, "========= ERROR SUMMARY: 2 errors\n")
        self.assertEqual(st_nonzero, "FAIL")

        st_skip, _ = gc.verify_sanitizer_output(77, "SKIP: no GPU\n", skip_return_code=77)
        self.assertEqual(st_skip, "SKIP")

    def test_evaluate_sanitizer_totals_fail_closed_on_any_skip_or_zero_pass(self) -> None:
        self.assertTrue(gc.evaluate_sanitizer_totals(passed=4, skipped=0, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=4, skipped=1, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=0, skipped=0, failed=0))
        self.assertFalse(gc.evaluate_sanitizer_totals(passed=4, skipped=0, failed=1))

    def test_ctest_zero_skip_normalizes_relative_lsan_suppressions_and_fails_on_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            supp_rel = Path("scripts") / "lsan.supp"
            supp_abs = root / supp_rel
            supp_abs.parent.mkdir(parents=True, exist_ok=True)
            supp_abs.write_text("leak:test\n", encoding="utf-8")

            captured_env: dict[str, str] = {}

            class _FakeProc:
                def __init__(self, lines: list[str], rc: int = 0) -> None:
                    self.stdout = iter(lines)
                    self._rc = rc

                def wait(self) -> int:
                    return self._rc

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 0, stdout="Total Tests: 1\n", stderr="")

            def fake_popen(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return _FakeProc([
                    "1/1 Test #1: core_math ........................   Passed    0.01 sec\n",
                    "100% tests passed, 0 tests failed out of 1\n",
                ])

            with mock.patch.dict(
                os.environ,
                {"LSAN_OPTIONS": f"detect_leaks=1:suppressions={supp_rel.as_posix()}:print_suppressions=0"},
                clear=False,
            ), mock.patch.object(gc.subprocess, "run", side_effect=fake_run), mock.patch.object(
                gc.subprocess, "Popen", side_effect=fake_popen
            ):
                gc.ctest_zero_skip(build_dir, "cpu", hide_gpu=True, jobs=1, cwd=root)

            self.assertEqual(
                captured_env.get("LSAN_OPTIONS"),
                f"detect_leaks=1:suppressions={supp_abs.resolve()}:print_suppressions=0",
            )
            self.assertEqual(captured_env.get("CUDA_VISIBLE_DEVICES"), "")

            def fake_popen_skip(cmd, **kwargs):
                return _FakeProc([
                    "1/1 Test #1: l0_sm120 .........................***Skipped   0.01 sec\n",
                    "100% tests passed, 0 tests failed out of 1\n",
                ])

            with mock.patch.object(gc.subprocess, "run", side_effect=fake_run), mock.patch.object(
                gc.subprocess, "Popen", side_effect=fake_popen_skip
            ):
                with self.assertRaises(SystemExit) as ctx:
                    gc.ctest_zero_skip(build_dir, "l0", hide_gpu=False, jobs=1, cwd=root)
                self.assertEqual(ctx.exception.code, 1)

    def test_scan_public_headers_passes_repo_and_catches_abi_traps(self) -> None:
        self.assertEqual(gc.scan_public_headers(gc.ROOT / "native" / "include" / "tela"), [])

        with tempfile.TemporaryDirectory() as td:
            inc = Path(td)
            (inc / "good.h").write_text(
                "#pragma once\n"
                "namespace tela {\n"
                "enum class Mode : uint8_t { fast, safe };\n"
                "struct Plain {\n"
                "    int x = (std::min)(1, 2);\n"
                "    int y = (std::max)(3, 4);\n"
                "};\n"
                "#if defined(TELA_HAS_CUDA)\n"
                "void launch_free_fn();\n"
                "#endif\n"
                "}  // namespace tela\n",
                encoding="utf-8",
            )
            self.assertEqual(gc.scan_public_headers(inc), [])

            cases = [
                ("unparen_min.h", "int f(int a, int b) { return std::min(a, b); }\n", "unparenthesized min/max"),
                ("unparen_max.h", "int f(int a, int b) { return std::max(a, b); }\n", "unparenthesized min/max"),
                ("cuda_inc.h", "#include <cuda_runtime.h>\n", "must not include CUDA headers"),
                ("sm120_odr.h", "#ifdef TELA_HAS_SM120A\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("cudart_odr.h", "#if CUDART_VERSION >= 12080\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("cuda_ver_odr.h", "#if CUDA_VERSION >= 12080\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("enable_cuda_odr.h", "#ifdef TELA_ENABLE_CUDA\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                ("static_crt_odr.h", "#ifdef TELA_STATIC_CRT\ninline bool f() { return true; }\n#endif\n", "ODR skew"),
                (
                    "mutex_ctor_odr.h",
                    "#ifdef _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR\ninline bool f() { return true; }\n#endif\n",
                    "ODR skew",
                ),
                (
                    "struct_cuda_field.h",
                    "struct Bad {\n"
                    "    int a = 0;\n"
                    "#if defined(TELA_HAS_CUDA)\n"
                    "    void* dev = nullptr;\n"
                    "#endif\n"
                    "};\n",
                    "inside struct/class body",
                ),
            ]
            for fname, body, expected_substr in cases:
                sub = Path(td) / fname.replace(".", "_")
                sub.mkdir()
                (sub / fname).write_text(body, encoding="utf-8")
                errs = gc.scan_public_headers(sub)
                self.assertTrue(
                    any(expected_substr in e for e in errs),
                    f"expected {expected_substr!r} in errors for {fname}, got {errs}",
                )

    def test_verify_sdk_config_crt_guard_and_receipt_validators(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "TelaConfig.cmake"
            cfg.write_text(
                'set(TELA_STATIC_CRT "OFF")\n'
                'set(TELA_SDK_MSVC_CRT "MD")\n'
                "if(MSVC AND DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)\n"
                '  message(FATAL_ERROR "LNK2038")\n'
                "endif()\n"
                "foreach(_v IN ITEMS CMAKE_CXX_FLAGS)\n"
                "endforeach()\n",
                encoding="utf-8",
            )
            self.assertEqual(gc.verify_sdk_config_crt_guard(cfg), [])

            cfg.write_text(
                'set(TELA_STATIC_CRT "ON")\n'
                'set(TELA_SDK_MSVC_CRT "MD")\n'
                "CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_CXX_FLAGS FATAL_ERROR LNK2038\n",
                encoding="utf-8",
            )
            self.assertTrue(any("TELA_STATIC_CRT=ON" in e for e in gc.verify_sdk_config_crt_guard(cfg)))

            m_path = Path(td) / "matrix.json"
            m_path.write_text(
                json.dumps({"status": "PASS", "missing_cells": 0, "missing_binaries": [], "invalid_entries": 0, "total_entries": 5}),
                encoding="utf-8",
            )
            self.assertTrue(gc.validate_matrix_receipt(m_path)[0])

            p_doc = {
                "status": "PASS",
                "killed_by_old": 3,
                "killed_by_new": 3,
                "uncovered_by_new": [],
                "covered_branches_old": 10,
                "covered_branches_new": 10,
                "equiv_ok_before": 0,
                "equiv_ok_after": 0,
                "protected_ifdef_dropped": [],
            }
            p_doc["receipt_sha256"] = gc.compute_receipt_sha256(p_doc)
            p_path = Path(td) / "purge.json"
            p_path.write_text(json.dumps(p_doc), encoding="utf-8")
            self.assertTrue(gc.validate_purge_receipt(p_path)[0])

            p_doc["killed_by_new"] = 999
            p_path.write_text(json.dumps(p_doc), encoding="utf-8")
            self.assertFalse(gc.validate_purge_receipt(p_path)[0])

    def test_ci_and_release_sccache_and_sanitizer_contract(self) -> None:
        wf_dir = gc.ROOT / ".github" / "workflows"
        rel_text = (wf_dir / "release.yml").read_text(encoding="utf-8")
        cc_text = (wf_dir / "cuda-compile.yml").read_text(encoding="utf-8")
        ci_text = (wf_dir / "ci.yml").read_text(encoding="utf-8")
        cmake_text = (gc.ROOT / "native" / "CMakeLists.txt").read_text(encoding="utf-8")
        presets = json.loads((gc.ROOT / "native" / "CMakePresets.json").read_text(encoding="utf-8"))

        # 1. release.yml: push:main warm-cache trigger, least-privilege permissions, 86-real;89;120 fatbin.
        self.assertIn('tags:\n      - "v*"', rel_text)
        self.assertIn("branches:\n      - main", rel_text)
        self.assertIn("workflow_dispatch:", rel_text)
        for required_path in (
            '"native/src/**/*.cu"',
            '"native/include/**"',
            '"native/apps/**"',
            '"native/third_party/**"',
            '"native/assets/**"',
            '"native/presets/**"',
            '"native/CMakeLists.txt"',
            '"native/cmake/**"',
            '"scripts/build_codec_gazer.sh"',
            '".github/actions/**"',
            '".github/workflows/release.yml"',
        ):
            self.assertIn(required_path, rel_text)

        self.assertIn(
            "cancel-in-progress: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' }}",
            rel_text,
        )
        self.assertRegex(rel_text, r"(?m)^permissions:\n  contents: read\n  actions: read\s*$")
        self.assertRegex(
            rel_text,
            r"(?ms)^  release:\n(?:    [^\n]+\n)*?    permissions:\n      contents: write\s*$",
        )
        self.assertEqual(
            rel_text.count("!(github.event_name == 'push' && github.ref == 'refs/heads/main')"),
            6,
            "release.yml must gate Win ffmpeg, full ctest-cpu, Linux/Win packaging, upload-artifact, and release job off push: main",
        )

        m_rel_archs = re.search(r'-DCMAKE_CUDA_ARCHITECTURES="([^"]+)"', rel_text)
        self.assertIsNotNone(m_rel_archs)
        self.assertEqual(
            tuple(a.strip() for a in m_rel_archs.group(1).split(";") if a.strip()),
            ("86-real", "89", "120"),
        )
        self.assertIn("-DTELA_TESTS=ON", rel_text)
        self.assertNotIn("--parallel 4", rel_text)
        self.assertIn("prefix: tela-cuda-${{ runner.os == 'Linux' && 'linux' || 'win' }}-${{ matrix.cuda_tag }}", rel_text)

        # 2. cuda-compile.yml: R2 prefix parity, 86-real/89-real/120 archs, uniform -DTELA_TESTS=ON, uniform /MD CRT.
        self.assertIn("prefix: tela-cuda-linux-${{ matrix.cuda_tag }}", cc_text)
        self.assertIn("prefix: tela-cuda-win-${{ matrix.cuda_tag }}", cc_text)
        linux_block, win_block = cc_text.split("\n  windows-cuda:\n", 1)
        for name, block in (("linux-cuda", linux_block), ("windows-cuda", win_block)):
            self.assertIn("-DTELA_TESTS=ON", block, f"{name} must pass uniform -DTELA_TESTS=ON")
            self.assertNotIn("-DTELA_TESTS=${{", block, f"{name} must not toggle -DTELA_TESTS per matrix cell")
            self.assertNotIn("TELA_STATIC_CRT", block, f"{name} must preserve uniform /MD CRT parity with release.yml")
        self.assertNotIn("TELA_STATIC_CRT", rel_text)

        def parse_matrix_entries(block: str) -> list[dict[str, str]]:
            entries: list[dict[str, str]] = []
            cur: dict[str, str] | None = None
            for line in block.splitlines():
                m_new = re.match(r"^\s+-\s+cuda_tag:\s*\"?([^\"]+)\"?\s*$", line)
                if m_new:
                    cur = {"cuda_tag": m_new.group(1).strip()}
                    entries.append(cur)
                elif cur is not None:
                    m_kv = re.match(r"^\s+([a-z0-9_]+):\s*\"?([^\"]*)\"?\s*$", line)
                    if m_kv:
                        cur[m_kv.group(1)] = m_kv.group(2).strip()
                    elif re.match(r"^\s{4}[a-z_]+:", line):
                        cur = None
            return entries

        linux_entries = parse_matrix_entries(linux_block)
        win_entries = parse_matrix_entries(win_block)
        self.assertEqual(len(linux_entries), 7)
        for tag in ("cu128", "cu134"):
            for arch in ("86-real", "89-real", "120"):
                self.assertTrue(
                    any(
                        e.get("cuda_tag") == tag
                        and e.get("archs") == arch
                        and (arch != "120" or e.get("check_dead_kernels") == "true")
                        for e in linux_entries
                    ),
                    f"linux-cuda missing entry for ({tag}, {arch})",
                )
        self.assertTrue(
            any(
                e.get("cuda_tag") == "cu128"
                and e.get("archs") == "75-real"
                and e.get("check_sm75") == "true"
                for e in linux_entries
            ),
            "linux-cuda must include cu128 75-real sm_75 compile/stub-test leg",
        )
        self.assertEqual(len(win_entries), 4)
        for tag in ("cu128", "cu134"):
            for arch in ("89-real", "120"):
                self.assertTrue(
                    any(e.get("cuda_tag") == tag and e.get("archs") == arch for e in win_entries),
                    f"windows-cuda missing entry for ({tag}, {arch})",
                )
        self.assertTrue(
            any(
                e.get("cuda_tag") == "cu128"
                and e.get("archs") == "89-real"
                and e.get("run_dispatch_smoke") == "true"
                for e in win_entries
            ),
            "windows-cuda must keep cu128 sm_89 dispatch smoke job",
        )

        # 3. ci.yml + CMakeLists.txt + CMakePresets.json: fatbin R2 parity, slim ASan/TSan (-g1 + lld + tela_mt_tests).
        self.assertIn("prefix: tela-cuda-linux-cu134", ci_text)
        self.assertIn("prefix: tela-cuda-win-cu134", ci_text)
        self.assertEqual(
            ci_text.count('-DCMAKE_CUDA_ARCHITECTURES="86-real;89;120"'),
            2,
            "ci.yml Linux and Windows cu134 Release jobs must match release.yml 86-real;89;120 R2 keys",
        )
        self.assertNotIn('-DCMAKE_CUDA_ARCHITECTURES="86;89;120"', ci_text)

        asan_block = ci_text.split("\n  linux-cpu-asan:\n", 1)[1].split("\n  linux-cpu-tsan:\n", 1)[0]
        tsan_block = ci_text.split("\n  linux-cpu-tsan:\n", 1)[1].split("\n  windows-cpu-tests:\n", 1)[0]
        for name, block in (("linux-cpu-asan", asan_block), ("linux-cpu-tsan", tsan_block)):
            self.assertIn("lld", block, f"{name} must install lld")
            self.assertIn('-DCMAKE_C_FLAGS_RELWITHDEBINFO="-O2 -g1 -DNDEBUG"', block)
            self.assertIn('-DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O2 -g1 -DNDEBUG"', block)
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86-real", block)
        self.assertNotIn("matrix:", tsan_block, "linux-cpu-tsan must not duplicate TSan builds in a matrix")
        self.assertIn("--target tela_mt_tests", tsan_block)
        self.assertIn("--step ctest-mt --build build --repeat 5", tsan_block)

        self.assertIn("add_compile_definitions(TELA_NO_VERSION_INCLUDE)", cmake_text)
        self.assertIn("add_custom_target(tela_mt_tests)", cmake_text)
        self.assertIn("-fuse-ld=lld", cmake_text)
        self.assertNotRegex(
            cmake_text,
            r"target_compile_definitions\s*\([^)]*\bPUBLIC\b[^)]*SEPPIA_ENABLE_FAULT_INJECTION",
        )

        preset_by_name = {p["name"]: p["cacheVariables"] for p in presets["configurePresets"]}
        self.assertEqual(preset_by_name["dev"]["CMAKE_CUDA_ARCHITECTURES"], "86-real;89;120")
        for pname in ("cpu-asan", "cpu-tsan"):
            self.assertEqual(preset_by_name[pname]["CMAKE_C_FLAGS_RELWITHDEBINFO"], "-O2 -g1 -DNDEBUG")
            self.assertEqual(preset_by_name[pname]["CMAKE_CXX_FLAGS_RELWITHDEBINFO"], "-O2 -g1 -DNDEBUG")
            self.assertEqual(preset_by_name[pname]["CMAKE_CUDA_ARCHITECTURES"], "86-real")


if __name__ == "__main__":
    unittest.main()

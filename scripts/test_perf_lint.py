#!/usr/bin/env python3
"""Unit tests for scripts/perf_lint.py (msvc-nested-lambda-capture & PDL rules)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_lint as pl


class MsvcNestedLambdaCaptureTest(unittest.TestCase):
    def _scan(self, code: str) -> list[pl.Finding]:
        masked = pl.strip_comments_and_mask(code)
        if isinstance(masked, tuple):
            masked = masked[0]
        funcs = pl.index_cuda_functions("test.cu", masked)
        dev_spans = [(fn.start_line, fn.end_line) for fn in funcs]
        return pl.find_msvc_nested_lambda_captures("test.cu", masked, code.splitlines(), device_ranges=dev_spans)

    def test_catches_outer_constexpr_in_nested_lambda(self) -> None:
        code = """
void launch() {
  dispatch([&](auto tag) {
    constexpr int k_val = decltype(tag)::value;
    auto inner = [&]() { return k_val + 1; };
    inner();
  });
}
"""
        hits = self._scan(code)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].rule, "msvc-nested-lambda-capture")
        self.assertIn("k_val", hits[0].message)

    def test_allows_redeclared_constexpr_inside_inner_lambda(self) -> None:
        code = """
void launch() {
  dispatch([&](auto tag) {
    constexpr int k_val = decltype(tag)::value;
    auto inner = [&]() {
      constexpr int k_val = decltype(tag)::value;
      return k_val + 1;
    };
    inner();
  });
}
"""
        self.assertEqual(self._scan(code), [])

    def test_skips_device_kernel_body(self) -> None:
        code = """
__global__ void my_kernel() {
  auto outer = [&](auto tag) {
    constexpr int k_val = decltype(tag)::value;
    auto inner = [&]() { return k_val; };
    (void)inner();
  };
  outer(std::integral_constant<int, 1>{});
}
"""
        self.assertEqual(self._scan(code), [])

    def test_allows_non_generic_outer_lambda(self) -> None:
        code = """
void launch() {
  auto outer = [&](int x) {
    constexpr int k_val = 4;
    auto inner = [&]() { return x + k_val; };
    return inner();
  };
  (void)outer(1);
}
"""
        self.assertEqual(self._scan(code), [])

    def test_allows_perf_lint_ok_suppression(self) -> None:
        code = """
void launch() {
  dispatch([&](auto tag) {
    constexpr int k_val = decltype(tag)::value;
    auto inner = [&]() { return k_val + 1; }; // perf-lint-ok: intentional test
    inner();
  });
}
"""
        self.assertEqual(self._scan(code), [])


if __name__ == "__main__":
    unittest.main()

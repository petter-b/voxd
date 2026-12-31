#!/usr/bin/env python3
"""Regression tests for scripts/check-complexity.py fail-closed invariants."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "check_complexity", SCRIPTS_DIR / "check-complexity.py"
)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def make_unit_report(source_name: str, cyc: object = 1.0, cog: object = 0.0) -> dict:
    return {
        "name": source_name,
        "kind": "unit",
        "start_line": 1,
        "end_line": 3,
        "metrics": {
            "cyclomatic": {"sum": cyc},
            "cognitive": {"sum": cog},
        },
        "spaces": [
            {
                "name": "ok_fn",
                "kind": "function",
                "start_line": 1,
                "end_line": 3,
                "metrics": {
                    "cyclomatic": {"sum": cyc},
                    "cognitive": {"sum": cog},
                },
                "spaces": [],
            }
        ],
    }


class CheckComplexityUnitTests(unittest.TestCase):
    def test_rejects_duplicate_source_substituting_for_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.rs"
            b = root / "b.rs"
            a.write_text("fn ok_fn() {}\n", encoding="utf-8")
            b.write_text("fn ok_fn() {}\n", encoding="utf-8")

            r1 = root / "rep1.json"
            r2 = root / "rep2.json"
            r1.write_text(json.dumps(make_unit_report(str(a))), encoding="utf-8")
            r2.write_text(json.dumps(make_unit_report(str(a))), encoding="utf-8")

            with self.assertRaisesRegex(MOD.ReportError, "duplicate report"):
                MOD.validate_reports([r1, r2], [a, b], root)

    def test_rejects_unexpected_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.rs"
            extra = root / "extra.rs"
            a.write_text("fn ok_fn() {}\n", encoding="utf-8")
            extra.write_text("fn ok_fn() {}\n", encoding="utf-8")

            r1 = root / "a.json"
            r2 = root / "extra.json"
            r1.write_text(json.dumps(make_unit_report(str(a))), encoding="utf-8")
            r2.write_text(json.dumps(make_unit_report(str(extra))), encoding="utf-8")

            with self.assertRaisesRegex(MOD.ReportError, "unexpected report"):
                MOD.validate_reports([r1, r2], [a], root)

    def test_rejects_missing_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.rs"
            b = root / "b.rs"
            a.write_text("fn ok_fn() {}\n", encoding="utf-8")
            b.write_text("fn ok_fn() {}\n", encoding="utf-8")

            r1 = root / "a.json"
            r1.write_text(json.dumps(make_unit_report(str(a))), encoding="utf-8")

            with self.assertRaisesRegex(MOD.ReportError, "missing report"):
                MOD.validate_reports([r1], [a, b], root)

    def test_rejects_boolean_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.rs"
            a.write_text("fn ok_fn() {}\n", encoding="utf-8")

            for bad in (True, False):
                r = root / "a.json"
                r.write_text(json.dumps(make_unit_report(str(a), cyc=bad)), encoding="utf-8")
                with self.assertRaisesRegex(MOD.ReportError, "invalid cyclomatic.sum"):
                    MOD.validate_reports([r], [a], root)

    def test_rejects_nan_and_infinity_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "a.rs"
            a.write_text("fn ok_fn() {}\n", encoding="utf-8")

            for bad_token in ("NaN", "Infinity", "-Infinity"):
                r = root / "a.json"
                raw = (
                    '{"name": '
                    + json.dumps(str(a))
                    + ', "kind": "unit", "metrics": {"cyclomatic": {"sum": '
                    + bad_token
                    + '}, "cognitive": {"sum": 0.0}}, "spaces": []}'
                )
                r.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(MOD.ReportError, "non-finite"):
                    MOD.validate_reports([r], [a], root)

    def test_end_to_end_cli_violations_and_compliant(self) -> None:
        script = SCRIPTS_DIR / "check-complexity.py"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # High cyclomatic flat branches -> FAIL
            high_cyc = root / "high_cyc.rs"
            high_cyc.write_text(
                "fn f(x: i32) -> i32 {\n"
                + "".join(f"    if x == {i} {{ return {i}; }}\n" for i in range(1, 11))
                + "    0\n}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(script), str(high_cyc)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("CYCLOMATIC", res.stderr)

            # High cognitive hidden inside anonymous closure -> FAIL
            high_cog = root / "high_cog.rs"
            high_cog.write_text(
                "fn f(xs: &[i32]) -> i32 {\n"
                "    let g = || {\n"
                "        let mut s = 0;\n"
                "        for &x in xs {\n"
                "            if x > 0 {\n"
                "                for i in 0..x {\n"
                "                    if i % 2 == 0 {\n"
                "                        if i > 3 { s += i; }\n"
                "                    }\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "        s\n"
                "    };\n"
                "    g()\n"
                "}\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(script), str(high_cog)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("COGNITIVE", res.stderr)

            # Syntax error -> FAIL
            bad_syntax = root / "bad_syntax.rs"
            bad_syntax.write_text("fn broken( { let x = ; }\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(script), str(bad_syntax)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("ERROR", res.stderr)

            # Compliant -> PASS
            ok_src = root / "ok.rs"
            ok_src.write_text(
                "fn classify(x: i32) -> i32 { if (1..=10).contains(&x) { x } else { 0 } }\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(script), str(ok_src)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0)
            self.assertIn("PASSED", res.stdout)


if __name__ == "__main__":
    unittest.main()

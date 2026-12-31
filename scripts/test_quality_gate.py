"""Exercise the local tool trust boundary and Rust policy, including test code."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts import rust_policy

ROOT = Path(__file__).resolve().parents[1]
RCA = "rust-code-analysis-cli"
DESLOP = "deslop-please"


class ToolIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="voxd tools ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / ".tools/bin"
        self.bin.mkdir(parents=True)
        for path in (
            "scripts/install-tools.sh",
            "scripts/check-complexity.py",
            "scripts/check",
            "rust-toolchain.toml",
            "tools/rust-code-analysis.Cargo.lock",
            ".tools/rca-build.sha256",
        ):
            (self.root / path).parent.mkdir(exist_ok=True)
            shutil.copy(ROOT / path, self.root / path)
        for name in (RCA, DESLOP):
            shutil.copy(ROOT / ".tools/bin" / name, self.bin / name)
            self.write_command(self.root / name, "touch executed")
        self.env = dict(
            os.environ,
            PATH=f"{self.root}:{os.environ['PATH']}",
            RCA_BIN=str(self.root / RCA),
        )

    @staticmethod
    def write_command(path: Path, body: str) -> None:
        path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def reject(self, *command: str, message: str) -> None:
        result = subprocess.run(
            command,
            check=False,
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertFalse((self.root / "executed").exists())

    def test_missing_local_tool_never_falls_back_to_path_or_rca_bin(self) -> None:
        (self.bin / RCA).unlink()
        self.reject("./scripts/check", message=RCA)
        self.reject(sys.executable, "scripts/check-complexity.py", message=RCA)

    def test_binary_swap_rejected_before_execution_even_with_same_version(self) -> None:
        self.write_command(
            self.bin / DESLOP, "touch executed; echo deslop-please 0.3.0"
        )
        self.reject("./scripts/check", message="binary SHA-256 mismatch")
        shutil.copy(ROOT / ".tools/bin" / DESLOP, self.bin / DESLOP)
        self.write_command(self.bin / RCA, "touch executed")
        self.reject("./scripts/check", message="binary or build inputs changed")

    def test_build_receipt_binds_lockfile(self) -> None:
        (self.root / "tools/rust-code-analysis.Cargo.lock").write_bytes(b"changed")
        self.reject("./scripts/check", message="binary or build inputs changed")

    def test_failed_install_cleans_staging_and_keeps_verified_tools(self) -> None:
        self.write_command(
            self.root / "curl",
            'while [ "$1" != -o ]; do shift; done; printf corrupt > "$2"',
        )
        self.reject("./scripts/install-tools.sh", message="archive SHA-256 mismatch")
        self.assertFalse(list((self.root / ".tools").glob("install.*")))
        subprocess.run(
            ["./scripts/install-tools.sh", "--verify"], cwd=self.root, check=True
        )


class RustPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "tests.rs"
        self.parser = str(ROOT / ".tools/bin" / RCA)

    def test_inactive_and_nested_suppressions_ignored_tests_and_unsafe(self) -> None:
        self.source.write_text(
            "#![allow(dead_code)]\n"
            "#[cfg(any())]\n"
            "#[cfg_attr(test, cfg_attr(unix, expect(unused)))]\n"
            '#[ignore = "slow"]\n'
            "#[rustfmt::skip]\n"
            "#[ /* block */\nr#allow(clippy::all)]\n"
            "unsafe fn f() {}\n"
            "macro_rules! hidden { () => { #[allow(unused)] fn g() {} } }\n",
            encoding="utf-8",
        )
        violations = rust_policy.source_violations(self.source, self.parser)
        self.assertEqual(
            [int(error.split(":")[1]) for error in violations], [1, 3, 4, 5, 6, 8, 9]
        )

    def test_comments_literals_and_method_names_are_not_attributes(self) -> None:
        self.source.write_text(
            "/// unsafe #[ignore]\n/* /* nested */ #[expect(unused)] */\n"
            'fn example() { let s = r#"#[allow(unused)]"#; f().expect("unsafe"); }\n',
            encoding="utf-8",
        )
        self.assertEqual(rust_policy.source_violations(self.source, self.parser), [])

    def test_rejects_lint_downgrades_and_clippy_test_exceptions(self) -> None:
        (self.root / "Cargo.toml").write_text(
            '[lints.rust]\nunsafe_code="deny"\n[lints.clippy]\nall="deny"\npedantic={level="allow"}\n',
            encoding="utf-8",
        )
        (self.root / ".clippy.toml").write_text(
            "allow-unwrap-in-tests=true\n", encoding="utf-8"
        )
        errors = rust_policy.config_violations(self.root)
        self.assertEqual(len(errors), 3)
        for expected in ("unsafe_code", "pedantic", "allow-unwrap-in-tests"):
            self.assertIn(expected, "\n".join(errors))

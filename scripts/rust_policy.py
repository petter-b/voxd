"""Reject Rust lint exceptions, including in tests and inactive cfg branches."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


def repository_sources(root: Path) -> list[Path]:
    """Include tracked and new Rust sources, not Cargo build output or installed tools."""
    files = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "*.rs",
        ],
        cwd=root,
    )
    paths = {root / name for name in files.decode().split("\0") if name}
    # Local git excludes must not reduce coverage of Cargo's source directories.
    for directory in ("src", "tests", "examples", "benches"):
        paths.update((root / directory).rglob("*.rs"))
    return sorted(path for path in paths if path.is_file())


def config_violations(root: Path) -> list[str]:
    import tomllib

    errors = []
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    lints = manifest.get("lints", {})
    if lints.get("rust", {}).get("unsafe_code") != "forbid":
        errors.append("Cargo.toml: unsafe_code must be forbidden")
    clippy = lints.get("clippy", {})
    for group in ("all", "pedantic"):
        if group not in clippy:
            errors.append(f"Cargo.toml: missing clippy::{group}")
    for tool, rules in lints.items():
        for name, rule in rules.items():
            level = rule.get("level") if isinstance(rule, dict) else rule
            if level not in ("deny", "forbid"):
                errors.append(f"Cargo.toml: {tool}::{name} must be denied or forbidden")
    for name in ("clippy.toml", ".clippy.toml"):
        config = root / name
        if config.is_file():
            for key, value in tomllib.loads(config.read_text(encoding="utf-8")).items():
                if key.startswith(("allow-", "allowed-")) and value:
                    errors.append(f"{name}: Clippy exception {key}")
    return errors


# Use the pinned Rust parser's byte spans instead of guessing where strings,
# nested comments and raw literals end. Keep newlines for diagnostics.
SPAN = re.compile(r"from \((\d+), (\d+)\) to \((\d+), (\d+)\)")
ATTRIBUTE_START = r"#\s*!?\s*\[\s*"
CFG_ATTRIBUTE = r"(?:r#)?cfg_attr\s*\((?:[^\[\]]|\[[^\[\]]*\])*,\s*"
SUPPRESSION = r"(?:r#)?(?:allow|expect|ignore|rustfmt\s*::\s*(?:r#)?skip)\b"
FORBIDDEN = re.compile(rf"\bunsafe\b|{ATTRIBUTE_START}(?:{CFG_ATTRIBUTE})?{SUPPRESSION}")


def rust_code(source: Path, parser: str) -> str:
    data = bytearray(source.read_bytes())
    starts = [0, *(match.end() for match in re.finditer(rb"\n", data))]
    output = subprocess.check_output(
        [
            parser,
            "-f",
            "comment",
            "-f",
            "string",
            "-f",
            "char_literal",
            "-p",
            str(source),
        ],
        text=True,
    )
    for line in re.sub(r"\x1b\[[0-9;]*m", "", output).split("\n"):
        if not line.strip() or line.startswith("In file "):
            continue
        span = SPAN.search(line)
        if not span:
            raise ValueError(f"{source}: unrecognized rust-code-analysis span: {line}")
        row, column, end_row, end_column = map(int, span.groups())
        start = starts[row - 1] + column - 1
        end = starts[end_row - 1] + end_column - 1
        data[start:end] = re.sub(rb"[^\n]", b" ", data[start:end])
    # Rust treats both directional marks as whitespace; Python's \s does not.
    return data.decode().replace("\u200e", " ").replace("\u200f", " ")


def source_violations(source: Path, parser: str) -> list[str]:
    code = rust_code(source, parser)
    errors = []
    for match in FORBIDDEN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        errors.append(
            f"{source}:{line}: unsafe code or suppression: {match.group().strip()}"
        )
    return errors

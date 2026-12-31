#!/usr/bin/env python3
"""Enforce separate cyclomatic and cognitive complexity limits via rust-code-analysis-cli.

Rules:
- Every .rs file under the target directory (default: src/) must be parsed with zero
  tree-sitter ERROR nodes and present in the JSON report.
- Cyclomatic complexity (McCabe, own function/closure):
    rust-code-analysis reports `cyclomatic.sum` = own + sum(direct_child.cyclomatic.sum).
    Because every closure has base cyclomatic = 1.0 (even trivial `|e| ...` mappers),
    we compute each space's own cyclomatic = sum - sum(direct_child.sum) and enforce
    own_cyclomatic <= MAX_CYCLOMATIC on EVERY function AND EVERY closure.
- Cognitive complexity:
    We enforce cognitive <= MAX_COGNITIVE on EVERY function AND EVERY closure.
    For a function containing anonymous closures (`<anonymous>`), the closures' cognitive
    complexity rolls into the enclosing function so complexity cannot be hidden in
    anonymous closures; named nested `fn` items are evaluated independently.
- Any missing tool, parse error, missing file, or malformed JSON fails the gate.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_CYCLOMATIC = 10.0
MAX_COGNITIVE = 10.0


def find_rca_bin(repo_root: Path) -> str:
    local = repo_root / ".tools" / "bin" / "rust-code-analysis-cli"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    env_bin = os.environ.get("RCA_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("rust-code-analysis-cli")
    if found:
        return found
    sys.stderr.write(
        "ERROR: rust-code-analysis-cli not found. Run ./scripts/install-tools.sh first.\n"
    )
    sys.exit(2)


def collect_rs_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix == ".rs" else []
    return sorted(p for p in target.rglob("*.rs") if p.is_file())


def check_parse_errors(rca_bin: str, target: Path, cwd: Path) -> None:
    proc = subprocess.run(
        [rca_bin, "-f", "ERROR", "-p", str(target)],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(
            f"ERROR: rust-code-analysis-cli -f ERROR exited {proc.returncode}:\n{proc.stderr}\n"
        )
        sys.exit(2)
    if proc.stdout.strip():
        sys.stderr.write(
            f"ERROR: tree-sitter parse ERROR nodes detected by rust-code-analysis:\n{proc.stdout}\n"
        )
        sys.exit(1)


def extract_metric(space: dict, metric_name: str, field: str, source_file: str) -> float:
    metrics = space.get("metrics")
    if not isinstance(metrics, dict) or metric_name not in metrics:
        raise ValueError(f"{source_file}: missing metric '{metric_name}' on {space.get('name')}")
    val = metrics[metric_name].get(field)
    if not isinstance(val, (int, float)):
        raise ValueError(
            f"{source_file}: non-numeric {metric_name}.{field} on {space.get('name')}: {val!r}"
        )
    return float(val)


def evaluate_space(
    space: dict,
    source_file: str,
    violations: list[str],
    parent_chain: list[str],
) -> tuple[float, float, int]:
    """Return (cyclomatic.sum, cognitive.sum, analyzed_function_count)."""
    kind = space.get("kind")
    name = str(space.get("name", "<unknown>"))
    children = space.get("spaces")
    if not isinstance(children, list):
        raise ValueError(f"{source_file}: malformed 'spaces' list on {name}")

    cyc_sum = extract_metric(space, "cyclomatic", "sum", source_file)
    cog_sum = extract_metric(space, "cognitive", "sum", source_file)

    child_cyc_total = 0.0
    named_child_cog_total = 0.0
    fn_count = 0

    next_chain = parent_chain + [name] if kind == "function" else parent_chain
    for child in children:
        if not isinstance(child, dict):
            raise ValueError(f"{source_file}: non-dict child space under {name}")
        c_cyc, c_cog, c_fns = evaluate_space(child, source_file, violations, next_chain)
        child_cyc_total += c_cyc
        if child.get("kind") == "function" and child.get("name") != "<anonymous>":
            named_child_cog_total += c_cog
        fn_count += c_fns

    if kind == "function":
        fn_count += 1
        own_cyc = round(cyc_sum - child_cyc_total, 4)
        # Cognitive includes anonymous closures inside this function, excluding named nested fns.
        eff_cog = round(cog_sum - named_child_cog_total, 4)
        start = space.get("start_line", "?")
        end = space.get("end_line", "?")
        qual = "::".join(next_chain)

        if own_cyc < 0 or eff_cog < 0:
            raise ValueError(
                f"{source_file}:{start}-{end} {qual}: negative aggregated metric "
                f"(own_cyc={own_cyc}, eff_cog={eff_cog})"
            )

        if own_cyc > MAX_CYCLOMATIC:
            violations.append(
                f"CYCLOMATIC {source_file}:{start}-{end} `{qual}` = {own_cyc:g} (limit <= {MAX_CYCLOMATIC:g})"
            )
        if eff_cog > MAX_COGNITIVE:
            violations.append(
                f"COGNITIVE  {source_file}:{start}-{end} `{qual}` = {eff_cog:g} (limit <= {MAX_COGNITIVE:g})"
            )

    return cyc_sum, cog_sum, fn_count


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    target_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("src")
    target_path = target_arg if target_arg.is_absolute() else (repo_root / target_arg)
    if not target_path.exists():
        sys.stderr.write(f"ERROR: target path does not exist: {target_path}\n")
        return 2

    rca_bin = find_rca_bin(repo_root)
    expected_files = collect_rs_files(target_path)
    if not expected_files:
        sys.stderr.write(f"ERROR: no .rs files found under {target_path}\n")
        return 2

    # 1. Fail on any tree-sitter parse error.
    check_parse_errors(rca_bin, target_path, repo_root)

    # 2. Generate JSON metrics report.
    with tempfile.TemporaryDirectory(prefix="voxd-rca-") as tmpdir:
        proc = subprocess.run(
            [rca_bin, "-m", "-O", "json", "-o", tmpdir, "-p", str(target_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(
                f"ERROR: rust-code-analysis-cli -m exited {proc.returncode}:\n{proc.stderr}\n"
            )
            return 2

        json_files = sorted(Path(tmpdir).rglob("*.json"))
        if len(json_files) != len(expected_files):
            sys.stderr.write(
                f"ERROR: incomplete analysis: expected {len(expected_files)} JSON reports "
                f"for .rs files, got {len(json_files)}\n"
            )
            return 2

        violations: list[str] = []
        total_fns = 0
        for jf in json_files:
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("kind") != "unit":
                    raise ValueError(f"{jf.name}: root space is not kind='unit'")
                src_name = str(data.get("name", jf.name))
                _, _, fns = evaluate_space(data, src_name, violations, [])
                total_fns += fns
            except (json.JSONDecodeError, ValueError) as exc:
                sys.stderr.write(f"ERROR: malformed rust-code-analysis report: {exc}\n")
                return 2

        if total_fns == 0:
            sys.stderr.write("ERROR: rust-code-analysis reported 0 functions\n")
            return 2

        if violations:
            sys.stderr.write(
                f"Complexity gate FAILED ({len(violations)} violation(s) across "
                f"{len(json_files)} files / {total_fns} spaces):\n"
            )
            for v in violations:
                sys.stderr.write(f"  - {v}\n")
            return 1

        print(
            f"Complexity gate PASSED: {len(json_files)} files, {total_fns} functions/closures "
            f"(cyclomatic <= {MAX_CYCLOMATIC:g}, cognitive <= {MAX_COGNITIVE:g})"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

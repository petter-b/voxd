#!/usr/bin/env python3
"""Enforce separate cyclomatic and cognitive complexity limits via rust-code-analysis-cli.

Pass --repository to check Rust policy and complexity across the repository, including tests.

Rules:
- Every .rs file under the target directory (default: src/) must be parsed with zero
  tree-sitter ERROR nodes and matched one-to-one by canonical source identity in the
  JSON report (rejecting missing, duplicate, or unexpected source identities).
- All metric values must be finite numbers (rejecting bool, NaN, Infinity, -Infinity,
  strings, None, etc.).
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
- Any missing tool, parse error, incomplete/duplicate/unexpected report, or malformed
  JSON fails the gate.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_CYCLOMATIC = 10.0
MAX_COGNITIVE = 10.0


class ReportError(ValueError):
    """Raised when a rust-code-analysis report is malformed or incomplete."""


def verified_rca_bin(repo_root: Path) -> str:
    installer = repo_root / "scripts" / "install-tools.sh"
    if subprocess.run([str(installer), "--verify"], check=False).returncode:
        sys.exit(2)
    return str(repo_root / ".tools" / "bin" / "rust-code-analysis-cli")


def collect_rs_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target.resolve()] if target.suffix == ".rs" else []
    return sorted(p.resolve() for p in target.rglob("*.rs") if p.is_file())


def check_parse_errors(rca_bin: str, paths: list[str], cwd: Path) -> None:
    proc = subprocess.run(
        [rca_bin, "-f", "ERROR", *paths],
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
        raise ReportError(
            f"{source_file}: missing metric '{metric_name}' on {space.get('name')}"
        )
    metric_obj = metrics[metric_name]
    if not isinstance(metric_obj, dict) or field not in metric_obj:
        raise ReportError(
            f"{source_file}: missing field '{metric_name}.{field}' on {space.get('name')}"
        )
    val = metric_obj[field]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ReportError(
            f"{source_file}: invalid {metric_name}.{field} on {space.get('name')}: {val!r}"
        )
    num = float(val)
    if not math.isfinite(num):
        raise ReportError(
            f"{source_file}: non-finite {metric_name}.{field} on {space.get('name')}: {val!r}"
        )
    return num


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
        raise ReportError(f"{source_file}: malformed 'spaces' list on {name}")

    cyc_sum = extract_metric(space, "cyclomatic", "sum", source_file)
    cog_sum = extract_metric(space, "cognitive", "sum", source_file)

    child_cyc_total = 0.0
    named_child_cog_total = 0.0
    fn_count = 0

    next_chain = parent_chain + [name] if kind == "function" else parent_chain
    for child in children:
        if not isinstance(child, dict):
            raise ReportError(f"{source_file}: non-dict child space under {name}")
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

        if not (math.isfinite(own_cyc) and math.isfinite(eff_cog)):
            raise ReportError(
                f"{source_file}:{start}-{end} {qual}: non-finite aggregated metric "
                f"(own_cyc={own_cyc}, eff_cog={eff_cog})"
            )
        if own_cyc < 0 or eff_cog < 0:
            raise ReportError(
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


def resolve_reported_source(raw_name: object, base_dir: Path, report_name: str) -> Path:
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ReportError(f"{report_name}: missing or empty 'name' source identity")
    p = Path(raw_name)
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def validate_reports(
    json_files: list[Path],
    expected_files: list[Path],
    base_dir: Path,
) -> tuple[list[str], int]:
    """Validate all JSON reports against expected source identities.

    Returns (complexity_violations, total_analyzed_functions).
    Raises ReportError on any missing, duplicate, unexpected, or malformed report.
    """
    expected_set = {p.resolve() for p in expected_files}
    seen_sources: set[Path] = set()
    violations: list[str] = []
    total_fns = 0

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ReportError(f"{jf.name}: invalid JSON: {exc}") from exc

        if not isinstance(data, dict) or data.get("kind") != "unit":
            raise ReportError(f"{jf.name}: root space is not kind='unit'")

        source_path = resolve_reported_source(data.get("name"), base_dir, jf.name)
        if source_path in seen_sources:
            raise ReportError(f"duplicate report for source file: {source_path}")
        if source_path not in expected_set:
            raise ReportError(f"unexpected report for non-target source file: {source_path}")
        seen_sources.add(source_path)

        _, _, fns = evaluate_space(data, str(source_path), violations, [])
        total_fns += fns

    missing = sorted(expected_set - seen_sources)
    if missing:
        missing_list = ", ".join(str(p) for p in missing)
        raise ReportError(f"incomplete analysis: missing report(s) for: {missing_list}")

    if total_fns == 0:
        raise ReportError("rust-code-analysis reported 0 functions")

    return violations, total_fns


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Rust complexity limits.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("target", nargs="?", type=Path, default=Path("src"))
    scope.add_argument("--repository", action="store_true", help="Check all Rust files and lint policy")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    rca_bin = verified_rca_bin(repo_root)
    if args.repository:
        from rust_policy import config_violations, repository_sources, source_violations

        expected_files = repository_sources(repo_root)
    else:
        expected_files = collect_rs_files(repo_root / args.target)
    if not expected_files:
        sys.stderr.write("ERROR: no .rs files found for analysis\n")
        return 2

    paths = [arg for path in expected_files for arg in ("-p", str(path))]
    check_parse_errors(rca_bin, paths, repo_root)
    if args.repository:
        errors = config_violations(repo_root)
        for path in expected_files:
            errors.extend(source_violations(path, rca_bin))
        if errors:
            print("Rust policy violations:", *errors, sep="\n", file=sys.stderr)
            return 1

    # Generate JSON metrics report and validate 1:1 source coverage + metrics.
    with tempfile.TemporaryDirectory(prefix="voxd-rca-") as tmpdir:
        proc = subprocess.run(
            [rca_bin, "-m", "-O", "json", "-o", tmpdir, *paths],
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
        try:
            violations, total_fns = validate_reports(json_files, expected_files, repo_root)
        except ReportError as exc:
            sys.stderr.write(f"ERROR: {exc}\n")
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

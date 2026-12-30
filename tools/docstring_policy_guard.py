# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — required documentation scope guard

"""Check the policy cohort and public documentation of changed Python files."""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from tools.docstring_declarations import missing_docstrings
from tools.docstring_policy_git import (
    POLICY_PATH,
    baseline_commit,
    changed_python_paths,
    deleted_python_paths,
    explicit_baseline_commit,
    git_bytes,
)
from tools.docstring_policy_scope import (
    DocstringPolicy,
    PolicyError,
    compare_policies,
    parse_policy,
)
from tools.host_limits import time_limit


@dataclass(frozen=True)
class ScopeCheck:
    """Retain original and candidate policy hashes with actual scope diagnostics."""

    baseline_commit: str
    baseline_sha256: str
    candidate_sha256: str
    enrolled_files: int
    changed_files: int
    violations: tuple[str, ...]


def _numpy_findings(root: Path, path: str, source: bytes) -> list[str]:
    """Apply the full policy test's Ruff rules to the very bytes parsed from the index."""
    command = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        "--isolated",
        "--ignore-noqa",
        "--no-cache",
        "--config",
        'lint.pydocstyle.convention = "numpy"',
        "--select",
        "D,E902",
        "--quiet",
        "--output-format",
        "concise",
        "--stdin-filename",
        path,
        "-",
    ]
    try:
        result = subprocess.run(
            command, cwd=root, input=source, capture_output=True, timeout=time_limit(600)
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PolicyError(f"Could not run Ruff on {path}: {exc}") from exc
    if result.returncode == 0:
        return []
    if result.returncode == 1 and result.stdout.strip():
        return result.stdout.decode("utf-8", errors="replace").splitlines()
    reason = result.stderr.decode("utf-8", errors="replace").strip()
    raise PolicyError(f"Could not check {path} with Ruff: {reason}")


def _declaration_violations(
    root: Path, candidate: DocstringPolicy, baseline: DocstringPolicy, changed: set[str]
) -> list[str]:
    """Read the index so an unstaged correction cannot hide an invalid commit."""
    violations: list[str] = []
    for path, rule in candidate.files.items():
        if (
            path not in changed
            and baseline.files.get(path) == rule
            and candidate.minimum_chars == baseline.minimum_chars
        ):
            continue
        try:
            source = git_bytes(root, "show", f":{path}")
            tree = ast.parse(source.decode("utf-8"), filename=path)
        except (UnicodeDecodeError, SyntaxError) as exc:
            raise PolicyError(f"Cannot parse policy source {path}: {exc}") from exc
        missing = missing_docstrings(tree, rule, candidate.minimum_chars)
        if missing:
            violations.extend(f"{path}: {name}" for name in missing)
        else:
            violations.extend(_numpy_findings(root, path, source))
    return violations


def check_scope(
    root: Path, environment: Mapping[str, str] | None = None, since: str | None = None
) -> ScopeCheck:
    """Check the candidate policy and the declarations to which its rules now apply.

    A new or amended rule also checks the enrolled file when only the policy
    changed. Raising the minimum length therefore checks the whole cohort.

    Parameters
    ----------
    root : Path
        Exact repository root containing the candidate policy.
    environment : Mapping[str, str] | None, default=None
        CI event environment. The default reads the process environment.
    since : str | None, default=None
        Explicit local baseline revision, such as the base of a push, so that
        every Python file changed since it must be enrolled. Refused in CI.

    Returns
    -------
    ScopeCheck
        Provenance, scope, declaration and NumPy docstring violations.

    Raises
    ------
    PolicyError
        If the policy, Python source, Git history or CI inputs cannot be read,
        or Ruff cannot complete its check.
    """
    root = root.resolve()
    actual = os.environ if environment is None else environment
    commit = (
        baseline_commit(root, actual)
        if since is None
        else explicit_baseline_commit(root, since, actual)
    )
    baseline = parse_policy(git_bytes(root, "show", f"{commit}:{POLICY_PATH}"))
    try:
        candidate = parse_policy((root / POLICY_PATH).read_bytes())
    except OSError as exc:
        raise PolicyError("Candidate docstring policy could not be read.") from exc
    changed = changed_python_paths(root, commit)
    deleted = frozenset(deleted_python_paths(root, commit))
    violations = compare_policies(candidate, baseline, changed, deleted)
    for relative in candidate.files:
        source = root / relative
        if not source.is_file() or not source.resolve().is_relative_to(root):
            violations.append(f"Policy source is unavailable inside the repository: {relative}")
    if not violations:
        violations.extend(_declaration_violations(root, candidate, baseline, changed))
    return ScopeCheck(
        commit,
        baseline.sha256,
        candidate.sha256,
        len(candidate.files),
        len(changed),
        tuple(violations),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the scope guard with explicit refusal and unavailable-input exit codes.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command arguments. The default reads the process arguments.

    Returns
    -------
    int
        Zero for accepted scope, one for violations, two for unavailable inputs.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument(
        "--since",
        help="local baseline revision, such as the base of a push; refused in CI",
    )
    args = parser.parse_args(argv)
    try:
        result = check_scope(args.repo, since=args.since)
    except PolicyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if result.violations:
        print("\n".join(result.violations), file=sys.stderr)
        return 1
    print(
        f"Docstring scope accepted: {result.enrolled_files} files, "
        f"{result.changed_files} changed Python files; baseline {result.baseline_commit}; "
        f"policy SHA-256 {result.candidate_sha256}; baseline policy SHA-256 {result.baseline_sha256}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

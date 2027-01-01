#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lightweight security scanner runner

"""Run lightweight blocking security scanners and emit release packet artefacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.host_limits import time_limit

LIGHTWEIGHT_SCANNER_SCHEMA_VERSION = "sc-neurocore.lightweight-security-scanners.v1"
RunCommand = Callable[..., subprocess.CompletedProcess[str]]
#: Folders whose shell scripts ShellCheck reads. The scripts below ``results`` are records of runs.
SHELL_SCRIPT_FOLDERS = (".clusterfuzzlite", ".github", "benchmarks", "hdl", "src", "tools")
#: Folders of installed packages; what they hold is not ours to change.
INSTALLED = {".pixi", ".venv", "node_modules"}


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the lightweight scanner runner.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Run lightweight security scanners and write JSON artefacts."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_project_root(),
        help="Repository root to scan.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Packet root; scanner artefacts are written under its security/ child.",
    )
    return parser


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run(
    command: list[str],
    *,
    repo_root: Path,
    run_command: RunCommand,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    return run_command(
        command,
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _parse_actionlint_json_lines(stdout: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = {"message": stripped}
        if isinstance(payload, dict):
            findings.append(payload)
    return findings


def check_shell_scripts(
    repo_root: Path, output: Path, *, run_command: RunCommand = subprocess.run
) -> dict[str, Any]:
    """Let ShellCheck read every shell script of the maintained folders.

    Parameters
    ----------
    repo_root : Path
        Repository root to inspect.
    output : Path
        File that receives the findings as JSON.
    run_command : RunCommand, default=subprocess.run
        Subprocess runner callback.

    Returns
    -------
    dict[str, Any]
        Name, artefact, exit code and error text of the scanner. A tree without a shell script fails,
        because nothing was checked then.
    """
    scripts = sorted(
        str(script.relative_to(repo_root))
        for folder in SHELL_SCRIPT_FOLDERS
        for script in (repo_root / folder).rglob("*.sh")
        if not INSTALLED & set(script.parts)
    )
    result = {"name": "shellcheck", "artifact": str(output)}
    if not scripts:
        _write_json(output, [])
        return {**result, "returncode": 1, "stderr": "no shell script found"}
    # SC1091 only says that a file sourced at run time was not given to ShellCheck.
    ended = _run(
        ["shellcheck", "--format=json", "--exclude=SC1091", *scripts],
        repo_root=repo_root,
        run_command=run_command,
        timeout=time_limit(600),
    )
    _write_json(output, json.loads(ended.stdout or "[]"))
    return {**result, "returncode": ended.returncode, "stderr": ended.stderr}


def run_lightweight_scanners(
    *,
    repo_root: Path,
    output_dir: Path,
    run_command: RunCommand = subprocess.run,
) -> dict[str, Any]:
    """Run Ruff, Bandit, actionlint and ShellCheck and write JSON summaries under ``output_dir``.

    Parameters
    ----------
    repo_root : Path
        Repository root to inspect.
    output_dir : Path
        Packet directory receiving ``security/*.json`` artefacts.
    run_command : RunCommand, default=subprocess.run
        Subprocess runner callback, defaulting to :func:`subprocess.run`.

    Returns
    -------
    dict[str, Any]
        Structured summary payload including per-scanner exit codes.
    """
    security_dir = output_dir / "security"
    security_dir.mkdir(parents=True, exist_ok=True)

    scanner_results: list[dict[str, Any]] = []

    ruff_output = security_dir / "ruff.json"
    ruff = _run(
        [
            "ruff",
            "check",
            "--output-format",
            "json",
            "--output-file",
            str(ruff_output),
            "--cache-dir",
            str(security_dir / "ruff-cache"),
            "src",
            "tools",
            "tests",
        ],
        repo_root=repo_root,
        run_command=run_command,
        timeout=time_limit(600),
    )
    scanner_results.append(
        {
            "name": "ruff",
            "artifact": str(ruff_output),
            "returncode": ruff.returncode,
            "stderr": ruff.stderr,
        }
    )

    bandit_output = security_dir / "bandit.json"
    # Honour the repository's reviewed bandit policy (pyproject.toml [tool.bandit]
    # skips), identical to the preflight bandit gate. Without it the scanner uses
    # bandit's default policy and re-flags reviewed low-risk skips (such as B101
    # assertions and subprocess argument-vector invocations), yielding a false red.
    bandit = _run(
        [
            "bandit",
            "-q",
            "-c",
            "pyproject.toml",
            "-r",
            "src/sc_neurocore",
            "tools",
            "-x",
            "src/sc_neurocore/accel/mojo/.pixi",
            "--severity-level",
            "medium",
            "--format",
            "json",
            "--output",
            str(bandit_output),
        ],
        repo_root=repo_root,
        run_command=run_command,
        timeout=time_limit(1800),
    )
    scanner_results.append(
        {
            "name": "bandit",
            "artifact": str(bandit_output),
            "returncode": bandit.returncode,
            "stderr": bandit.stderr,
        }
    )

    actionlint_output = security_dir / "actionlint.json"
    actionlint = _run(
        [
            "actionlint",
            "-shellcheck",
            "shellcheck",
            "-pyflakes",
            "",
            "-format",
            "{{json .}}",
        ],
        repo_root=repo_root,
        run_command=run_command,
        timeout=time_limit(600),
    )
    _write_json(actionlint_output, _parse_actionlint_json_lines(actionlint.stdout))
    scanner_results.append(
        {
            "name": "actionlint",
            "artifact": str(actionlint_output),
            "returncode": actionlint.returncode,
            "stderr": actionlint.stderr,
        }
    )

    scanner_results.append(
        check_shell_scripts(repo_root, security_dir / "shellcheck.json", run_command=run_command)
    )

    failed = [scanner["name"] for scanner in scanner_results if scanner["returncode"] != 0]
    summary = {
        "schema_version": LIGHTWEIGHT_SCANNER_SCHEMA_VERSION,
        "passed": not failed,
        "failed_scanners": failed,
        "scanner_count": len(scanner_results),
        "scanners": scanner_results,
    }
    _write_json(security_dir / "lightweight_scanner_summary.json", summary)
    return summary


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., dict[str, Any]] = run_lightweight_scanners,
) -> int:
    """Parse arguments, run the lightweight scanner suite and return an exit status.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Explicit CLI argument vector, or ``None`` to read ``sys.argv``.
    runner : Callable[..., dict[str, Any]], default=run_lightweight_scanners
        Scanner execution callable, defaulting to :func:`run_lightweight_scanners`.

    Returns
    -------
    int
        ``0`` when all scanners pass, otherwise ``1``.
    """
    args = build_parser().parse_args(argv)
    summary = runner(repo_root=args.repo_root, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())

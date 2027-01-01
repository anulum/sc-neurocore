# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The lightweight scanner lane runs its scanners and fails on a finding

"""Check the lane that runs Ruff, Bandit, actionlint and ShellCheck before a release."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def _load_tool() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    tool_path = repo_root / "tools" / "security_scan" / "run_lightweight_security_scanners.py"
    spec = importlib.util.spec_from_file_location("run_lightweight_security_scanners", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_manifest_tool() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    tool_path = repo_root / "tools" / "security_scanner_manifest.py"
    spec = importlib.util.spec_from_file_location("security_scanner_manifest", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_runner_executes_lightweight_scanners_and_writes_summary(
    tmp_path: Path,
) -> None:
    """All four scanners run in order, and the summary names each."""
    tool = _load_tool()
    calls: list[list[str]] = []

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output, text, timeout, check
        calls.append(command)
        if command[0] == "actionlint":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "run.sh").write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    summary = tool.run_lightweight_scanners(
        repo_root=tmp_path,
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    assert [call[0] for call in calls] == ["ruff", "bandit", "actionlint", "shellcheck"]
    assert calls[-1][-1] == "tools/run.sh"
    assert summary["passed"] is True
    assert summary["scanner_count"] == 4
    assert [scanner["name"] for scanner in summary["scanners"]] == [
        "ruff",
        "bandit",
        "actionlint",
        "shellcheck",
    ]
    assert (tmp_path / "packet" / "security" / "lightweight_scanner_summary.json").exists()


def test_manifest_lightweight_commands_match_runner_contract() -> None:
    """The scanner manifest names the commands that the lane runs."""
    manifest_tool = _load_manifest_tool()
    manifest = manifest_tool.build_scanner_manifest()
    manifest_by_name = {scanner["name"]: scanner["command"] for scanner in manifest["scanners"]}

    assert manifest_by_name["ruff"].startswith("ruff check --output-format json")
    assert "security/ruff.json" in manifest_by_name["ruff"]
    assert "--cache-dir security/ruff-cache" in manifest_by_name["ruff"]
    assert "src tools tests" in manifest_by_name["ruff"]

    assert manifest_by_name["bandit"].startswith(
        "bandit -q -c pyproject.toml -r src/sc_neurocore tools"
    )
    assert "src/sc_neurocore/accel/mojo/.pixi" in manifest_by_name["bandit"]
    assert "security/bandit.json" in manifest_by_name["bandit"]

    assert manifest_by_name["actionlint"] == "actionlint -format '{{json .}}'"


def test_ruff_cache_is_written_under_packet_security_dir(tmp_path: Path) -> None:
    """Ruff keeps its cache in the packet and not in the checkout."""
    tool = _load_tool()
    calls: list[list[str]] = []

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output, text, timeout, check
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    tool.run_lightweight_scanners(
        repo_root=tmp_path,
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    ruff_command = calls[0]
    assert "--cache-dir" in ruff_command
    cache_dir = Path(ruff_command[ruff_command.index("--cache-dir") + 1])
    assert cache_dir == tmp_path / "packet" / "security" / "ruff-cache"


def test_runner_parses_actionlint_json_lines(tmp_path: Path) -> None:
    """A finding of actionlint reaches the report and fails the lane."""
    tool = _load_tool()
    actionlint_payload = {
        "message": "bad workflow",
        "filepath": ".github/workflows/ci.yml",
        "line": 12,
    }

    def fake_run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output, text, timeout, check
        if command[0] == "actionlint":
            return subprocess.CompletedProcess(
                command,
                1,
                stdout=json.dumps(actionlint_payload) + "\n",
                stderr="",
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "run.sh").write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    summary = tool.run_lightweight_scanners(
        repo_root=tmp_path,
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    actionlint_report = json.loads(
        (tmp_path / "packet" / "security" / "actionlint.json").read_text(encoding="utf-8")
    )
    assert actionlint_report == [actionlint_payload]
    assert summary["passed"] is False
    assert summary["failed_scanners"] == ["actionlint"]


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="ShellCheck is not installed")
def test_every_maintained_shell_script_is_read_and_clean(tmp_path: Path) -> None:
    """ShellCheck itself reads the scripts of the repository and has nothing to say."""
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "shellcheck.json"
    ended = _load_tool().check_shell_scripts(root, output)
    assert ended["returncode"] == 0, output.read_text(encoding="utf-8") + ended["stderr"]
    assert json.loads(output.read_text(encoding="utf-8")) == []


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="ShellCheck is not installed")
def test_a_fault_in_a_shell_script_fails_the_lane(tmp_path: Path) -> None:
    """An unquoted variable is found; scripts of installed packages and records are not read."""
    fault = "#!/bin/sh\nrm -r $1/build\n"
    for name in ("tools/clean.sh", "src/node_modules/other/clean.sh", "results/run/clean.sh"):
        script = tmp_path / name
        script.parent.mkdir(parents=True)
        script.write_text(fault, encoding="utf-8")
    output = tmp_path / "out" / "shellcheck.json"
    ended = _load_tool().check_shell_scripts(tmp_path, output)
    findings = json.loads(output.read_text(encoding="utf-8"))
    assert ended["returncode"] == 1
    assert [(finding["file"], finding["code"]) for finding in findings] == [
        ("tools/clean.sh", 2086)
    ]


def test_a_tree_without_a_shell_script_has_not_passed(tmp_path: Path) -> None:
    """Where nothing was read, nothing was checked."""
    ended = _load_tool().check_shell_scripts(tmp_path, tmp_path / "shellcheck.json")
    assert (ended["returncode"], ended["stderr"]) == (1, "no shell script found")


def test_cli_returns_nonzero_when_lightweight_scanner_fails(
    tmp_path: Path,
) -> None:
    """A summary that did not pass ends the command with 1."""
    tool = _load_tool()

    def fake_runner(*, repo_root: Path, output_dir: Path) -> dict[str, Any]:
        del repo_root, output_dir
        return {"passed": False}

    assert (
        tool.main(
            ["--repo-root", str(tmp_path), "--output-dir", str(tmp_path / "packet")],
            runner=fake_runner,
        )
        == 1
    )

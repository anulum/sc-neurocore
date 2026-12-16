# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rust security scanner regression tests

"""Check Rust report custody and scanner command declarations."""

from __future__ import annotations

import importlib.util
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def _load_tool() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    tool_path = repo_root / "tools" / "security_scan" / "run_rust_security_scanners.py"
    spec = importlib.util.spec_from_file_location("run_rust_security_scanners", tool_path)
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


def test_manifest_rust_commands_use_stdout_reports_not_lockfile_output() -> None:
    """Use the exported manifest's root options and retain stdout evidence capture."""
    manifest_tool = _load_manifest_tool()
    manifest = manifest_tool.build_scanner_manifest()
    commands = {scanner["name"]: scanner["command"] for scanner in manifest["scanners"]}

    assert commands["cargo-audit"] == "cargo audit --format json --file Cargo.lock"
    assert "security/cargo_audit.json" not in commands["cargo-audit"]

    assert commands["cargo-deny"].startswith(
        "cargo deny --format json --manifest-path engine/Cargo.toml "
        "--config engine/deny.toml --locked check"
    )
    assert "--config engine/deny.toml" in commands["cargo-deny"]
    assert commands["cargo-deny"].endswith("licenses")


def test_runner_captures_cargo_stdout_to_security_artifacts(tmp_path: Path) -> None:
    """Retain the executor's JSON output in both configured evidence paths."""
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
        return subprocess.CompletedProcess(command, 0, stdout='{"ok":true}', stderr="")

    summary = tool.run_rust_scanners(
        repo_root=tmp_path,
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    assert [call[:2] for call in calls] == [["cargo", "audit"], ["cargo", "deny"]]
    assert summary["passed"] is True
    assert summary["failed_scanners"] == []
    assert json.loads(
        (tmp_path / "packet" / "security" / "cargo_audit.json").read_text(encoding="utf-8")
    ) == {"ok": True}
    assert json.loads(
        (tmp_path / "packet" / "security" / "cargo_deny.json").read_text(encoding="utf-8")
    ) == {"ok": True}


def test_runner_records_invalid_json_as_raw_output(tmp_path: Path) -> None:
    """Preserve invalid output and both unsuccessful executor statuses."""
    tool = _load_tool()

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
        return subprocess.CompletedProcess(command, 1, stdout="not-json", stderr="failed")

    summary = tool.run_rust_scanners(
        repo_root=tmp_path,
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    assert summary["passed"] is False
    assert summary["failed_scanners"] == ["cargo-audit", "cargo-deny"]
    assert json.loads(
        (tmp_path / "packet" / "security" / "cargo_audit.json").read_text(encoding="utf-8")
    ) == {"raw_stdout": "not-json"}


def test_runner_captures_json_lines_from_stderr_when_stdout_is_empty(tmp_path: Path) -> None:
    """Retain structured stderr when a scanner supplies no stdout report."""
    tool = _load_tool()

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
        if command[:2] == ["cargo", "deny"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="",
                stderr='{"type":"diagnostic"}\n{"type":"summary"}\n',
            )
        return subprocess.CompletedProcess(command, 0, stdout='{"ok":true}', stderr="")

    tool.run_rust_scanners(
        repo_root=tmp_path,
        output_dir=tmp_path / "packet",
        run_command=fake_run,
    )

    assert json.loads(
        (tmp_path / "packet" / "security" / "cargo_deny.json").read_text(encoding="utf-8")
    ) == [{"type": "diagnostic"}, {"type": "summary"}]


@pytest.fixture
def cargo_without_extensions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose only the installed Cargo binary with a private, empty plugin directory."""
    cargo = shutil.which("cargo")
    assert cargo is not None
    (tmp_path / "cargo").symlink_to(cargo)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CARGO_HOME", str(tmp_path / "cargo-home"))


@pytest.mark.usefixtures("cargo_without_extensions")
def test_cli_preserves_both_missing_cargo_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report both failed native commands without changing the repository lockfile."""
    root = Path(__file__).resolve().parents[2]
    runner = root / "tools/security_scan/run_rust_security_scanners.py"
    lock = (root / "Cargo.lock").read_bytes()
    monkeypatch.setattr(sys, "argv", [str(runner), "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_status:
        runpy.run_path(str(runner), run_name="__main__")
    assert exit_status.value.code == 1
    summary = json.loads(capsys.readouterr().out)
    security = tmp_path / "security"
    assert summary == json.loads((security / "rust_scanner_summary.json").read_text())
    assert summary["failed_scanners"] == ["cargo-audit", "cargo-deny"]
    for record in summary["scanners"]:
        assert record["returncode"] != 0
        assert record["name"].removeprefix("cargo-") in record["stderr"]
        assert Path(record["artifact"]).is_file()
    assert (root / "Cargo.lock").read_bytes() == lock


@pytest.mark.usefixtures("cargo_without_extensions")
def test_mixed_cargo_diagnostics_retain_the_entire_error_stream(tmp_path: Path) -> None:
    """Keep plain Cargo errors after a structured executor log and blank separator."""

    def logged(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        """Run Cargo and prepend the executor's command record to its diagnostics."""
        result: subprocess.CompletedProcess[str] = subprocess.run(command, **options)
        assert result.returncode != 0 and result.stderr
        result.stderr = json.dumps({"command": command}) + "\n\n" + result.stderr
        return result

    summary = _load_tool().run_rust_scanners(
        repo_root=Path(__file__).resolve().parents[2], output_dir=tmp_path, run_command=logged
    )
    assert summary["failed_scanners"] == ["cargo-audit", "cargo-deny"]
    for record in summary["scanners"]:
        payload = json.loads(Path(record["artifact"]).read_text())
        assert payload == {"raw_stderr": record["stderr"]}
        header, error = payload["raw_stderr"].split("\n\n", 1)
        assert json.loads(header)["command"][1] == record["name"].removeprefix("cargo-")
        assert error.strip()

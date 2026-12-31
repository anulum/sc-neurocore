# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Icarus Verilog dependency contract tests

"""Tests for the Icarus Verilog co-simulation dependency contract."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.toolchain_support import require_executable
from tools import check_icarus_verilog
from tools.host_limits import time_limit
from tools.toolchain_manifest import MANIFEST, load_manifest
from tools.ci_workflow_inventory import ci_job

REPO_ROOT = Path(__file__).resolve().parents[2]


def _completed(
    command: Sequence[str], output: str, returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    """Return a typed completed process for fake version commands."""
    return subprocess.CompletedProcess(
        args=list(command),
        returncode=returncode,
        stdout=output,
        stderr="",
    )


def test_parse_iverilog_major_reads_stable_version() -> None:
    """The checker accepts the version banner emitted by Icarus Verilog 12."""
    assert (
        check_icarus_verilog.parse_iverilog_major("Icarus Verilog version 12.0 (stable) ()") == 12
    )


def test_parse_iverilog_major_returns_none_without_banner() -> None:
    """Unexpected command output does not produce a guessed version."""
    assert check_icarus_verilog.parse_iverilog_major("not an iverilog banner") is None


def test_run_command_captures_process_output() -> None:
    """The command runner captures text output from a version command."""
    result = check_icarus_verilog._run_command((sys.executable, "--version"))

    assert result.returncode == 0
    assert "Python" in result.stdout


def test_check_icarus_verilog_accepts_ci_floor() -> None:
    """The dependency check accepts Icarus Verilog 12 plus a working ``vvp``."""

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "iverilog":
            return _completed(command, "Icarus Verilog version 12.0 (stable) ()")
        return _completed(command, "Icarus Verilog VVP Code Generator 12.0")

    assert (
        check_icarus_verilog.check_icarus_verilog(
            minimum_major=12,
            runner=runner,
        )
        == []
    )


def test_check_icarus_verilog_requires_frontend() -> None:
    """The dependency check fails closed when ``iverilog`` is missing."""

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(command[0])

    assert check_icarus_verilog.check_icarus_verilog(
        minimum_major=12,
        runner=runner,
    ) == ["iverilog executable is not available on PATH"]


def test_check_icarus_verilog_reports_bad_frontend_output() -> None:
    """The dependency check reports failed or unparsable frontend output."""

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "iverilog":
            return _completed(command, "unexpected", returncode=2)
        return _completed(command, "Icarus Verilog VVP Code Generator 12.0")

    errors = check_icarus_verilog.check_icarus_verilog(
        minimum_major=12,
        runner=runner,
    )

    assert "iverilog -V failed with exit code 2" in errors
    assert "iverilog -V output did not include an Icarus Verilog version" in errors


def test_check_icarus_verilog_rejects_old_major() -> None:
    """The dependency check rejects an older Icarus Verilog major version."""

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "iverilog":
            return _completed(command, "Icarus Verilog version 11.0 (stable) ()")
        return _completed(command, "Icarus Verilog VVP Code Generator 11.0")

    errors = check_icarus_verilog.check_icarus_verilog(
        minimum_major=12,
        runner=runner,
    )

    assert "below the required 12.x floor" in errors[0]


def test_check_icarus_verilog_reports_vvp_failure() -> None:
    """The dependency check reports a failing ``vvp`` version command."""

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "iverilog":
            return _completed(command, "Icarus Verilog version 12.0 (stable) ()")
        return _completed(command, "vvp failed", returncode=3)

    assert check_icarus_verilog.check_icarus_verilog(
        minimum_major=12,
        runner=runner,
    ) == ["vvp -V failed with exit code 3"]


def test_check_icarus_verilog_requires_vvp() -> None:
    """The dependency check fails closed when ``vvp`` is missing."""

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command[0] == "iverilog":
            return _completed(command, "Icarus Verilog version 12.0 (stable) ()")
        raise FileNotFoundError(command[0])

    assert check_icarus_verilog.check_icarus_verilog(
        minimum_major=12,
        runner=runner,
    ) == ["vvp executable is not available on PATH"]


def _run_the_check(search: str) -> subprocess.CompletedProcess[str]:
    """Run the command as CI does, with the given search path."""
    return subprocess.run(
        [sys.executable, "tools/check_icarus_verilog.py", "--minimum-major", "12"],
        cwd=REPO_ROOT,
        env={**os.environ, "PATH": search},
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=False,
    )


def test_the_command_accepts_the_installed_simulator() -> None:
    """The command succeeds beside the installed Icarus Verilog."""
    require_executable("iverilog")
    done = _run_the_check(os.environ["PATH"])
    assert (done.returncode, done.stdout) == (
        0,
        "[OK] Icarus Verilog toolchain satisfies 12.x floor\n",
    )


@pytest.mark.parametrize("missing", ["iverilog", "vvp"])
def test_the_command_reports_what_is_missing(tmp_path: Path, missing: str) -> None:
    """The command fails and names the program that its search path does not hold."""
    if missing == "vvp":
        (tmp_path / "iverilog").symlink_to(require_executable("iverilog"))
    done = _run_the_check(str(tmp_path))
    assert (done.returncode, done.stdout) == (
        1,
        f"[FAIL] {missing} executable is not available on PATH\n",
    )


def test_ci_workflow_checks_icarus_verilog_after_install() -> None:
    """CI installs the manifest's pinned simulators and checks Icarus before the package tests."""
    steps = ci_job("test")["steps"]
    step_names = [step.get("name", "") for step in steps]

    install_index = step_names.index("Install HDL simulator")
    verify_index = step_names.index("Verify HDL simulator versions")
    package_index = step_names.index("Install package")

    install_run = steps[install_index]["run"]
    verify_run = steps[verify_index]["run"]
    apt = load_manifest(REPO_ROOT / MANIFEST).apt
    pinned = " ".join(
        [
            f"cvc5={apt['cvc5']}",
            "git",
            f"iverilog={apt['iverilog']}",
            "make",
            f"verilator={apt['verilator']}",
        ]
    )
    assert f"apt-get install -y -qq {pinned}" in install_run
    assert "hdl-toolchain" in ci_job("test")["needs"]
    assert "python tools/check_icarus_verilog.py --minimum-major 12" in verify_run
    assert install_index < verify_index < package_index


def test_fpga_toolchain_guide_documents_ci_floor() -> None:
    """The hardware guide records the Icarus version and CI check contract."""
    guide = (REPO_ROOT / "docs" / "hardware" / "FPGA_TOOLCHAIN_GUIDE.md").read_text(
        encoding="utf-8"
    )

    assert "Icarus Verilog 12.0 or newer" in guide
    assert "python tools/check_icarus_verilog.py --minimum-major 12" in guide
    assert "`iverilog -V`" in guide
    assert "`vvp -V`" in guide

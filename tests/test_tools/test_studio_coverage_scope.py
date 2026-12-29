# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio service coverage inventory acceptance

"""Exercise the union's file comparison with real Git and coverage.py reports."""

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from contextlib import chdir
from pathlib import Path

import coverage
import pytest

from tools.studio_coverage_scope import main

ROOT = Path(__file__).resolve().parents[2]
SERVICE = Path("src/sc_neurocore/studio")


def check_scope(checkout: Path) -> subprocess.CompletedProcess[str]:
    """Run the same inventory command as the coverage union.

    Parameters
    ----------
    checkout : Path
        Directory containing the Git index and coverage report.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Exit status and diagnostics from the inventory command.
    """
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/studio_coverage_scope.py")],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    )


def test_studio_union_requires_every_tracked_module(tmp_path: Path) -> None:
    """Reject a reduced report even when the omitted initialiser has no statements."""
    service = tmp_path / SERVICE
    service.mkdir(parents=True)
    for name in ("__init__.py", "setting_limits.py", "desktop/__init__.py"):
        (service / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / SERVICE / name, service / name)
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    report = tmp_path / "coverage.json"
    with chdir(tmp_path):
        measured = coverage.Coverage(config_file=False, data_file=None, source_dirs=[str(service)])
        with measured.collect():
            limits = runpy.run_path(str(service / "setting_limits.py"))
            limits["require_duration"](1, "timeout")
            with pytest.raises(ValueError, match="timeout"):
                limits["require_duration"](0, "timeout")
            limits["require_address_space"](1024, "memory")
            with pytest.raises(ValueError, match="memory"):
                limits["require_address_space"](0, "memory")
        measured.json_report(outfile=str(report))
        empty = check_scope(tmp_path)
        assert empty.returncode == 2
        assert "expected tracked Studio sources" in empty.stderr
        subprocess.run(
            ["git", "add", str(SERVICE / "__init__.py"), str(SERVICE / "desktop")], check=True
        )
        extra = check_scope(tmp_path)
        assert extra.returncode == 1
        assert (
            "Untracked Studio coverage path: src/sc_neurocore/studio/setting_limits.py"
            in extra.stderr
        )
        subprocess.run(["git", "add", str(SERVICE / "setting_limits.py")], check=True)
        result = check_scope(tmp_path)
        assert result.returncode == 0, result.stderr
        assert "all 3 tracked Python files" in result.stdout
        measured.json_report(outfile=str(report), omit=["*/studio/__init__.py"])
        missing = check_scope(tmp_path)
        assert missing.returncode == 1
        assert "Missing from Studio coverage: src/sc_neurocore/studio/__init__.py" in missing.stderr


def test_studio_union_refuses_an_unreadable_inventory(tmp_path: Path) -> None:
    """A missing checkout must not turn into a successful empty comparison."""
    result = check_scope(tmp_path)
    assert result.returncode == 2
    assert "Cannot verify Studio coverage scope" in result.stderr


def test_missing_union_report_is_an_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Name the missing report so the operator can distinguish it from incomplete coverage."""
    with chdir(tmp_path):
        subprocess.run(["git", "init", "--quiet"], check=True)
        assert main() == 2
    assert "coverage.json" in capsys.readouterr().err

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the writing run of a generator leaves on disk

"""A writing run renews a stale file with the present year and leaves a current one alone."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from typing import Any

import pytest

from tools.header_year import dated_text, end_years, present_year
from tools.runtime_lock import LOCK, PROFILE, write_export
from tools.security_scan.python_dependency_profiles import read_dependency_profile

ROOT = Path(__file__).resolve().parents[2]


def _run(script: Path, *arguments: str) -> str:
    """Start a script in the repository with the environment of the test and return its output."""
    done = subprocess.run(
        [sys.executable, "-P", str(script), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_accuracy_report_renews_only_the_page_that_is_stale(tmp_path: Path) -> None:
    """In a copy, the check refuses a page with a wrong sentence, and the run renews that page alone."""
    (tmp_path / "tools").mkdir()
    for name in ("header_year.py", "lut_accuracy_report.py"):
        shutil.copyfile(ROOT / "tools" / name, tmp_path / "tools" / name)
    pages = tmp_path / "docs" / "validation"
    pages.mkdir(parents=True)
    stale, current = pages / "lut_accuracy_v1.md", pages / "function_units_v2_accuracy.md"
    committed = {
        page: (ROOT / "docs" / "validation" / page.name).read_text(encoding="utf-8")
        for page in (stale, current)
    }
    stale.write_text(committed[stale].replace("measures.", "measured.", 1), encoding="utf-8")
    current.write_text(committed[current], encoding="utf-8")
    assert stale.read_text(encoding="utf-8") != committed[stale]
    untouched, before = current.stat().st_mtime_ns, present_year()
    script = tmp_path / "tools" / "lut_accuracy_report.py"
    refused = subprocess.run(
        [sys.executable, "-P", str(script), "--check"], cwd=ROOT, capture_output=True, text=True
    )
    assert refused.returncode == 1
    assert refused.stderr == f"{stale} is stale; run tools/lut_accuracy_report.py\n"

    _run(script)

    written = stale.read_text(encoding="utf-8")
    (year,) = end_years(written)
    assert before <= year <= present_year()
    assert written == dated_text(committed[stale], year)
    assert current.read_text(encoding="utf-8") == committed[current]
    assert current.stat().st_mtime_ns == untouched


def test_the_project_script_is_written_again_only_for_another_manifest(tmp_path: Path) -> None:
    """The command writes the script, leaves it alone, and writes it again for another clock."""
    (tmp_path / "top.sv").write_text("module top(input wire clk); endmodule\n", encoding="utf-8")
    (tmp_path / "top.xdc").write_text("create_clock [get_ports clk]\n", encoding="utf-8")
    manifest, script = tmp_path / "manifest.json", tmp_path / "out" / "project.tcl"

    def build(clock_mhz: int) -> dict[str, Any]:
        """Run the command for a clock and return what it reports."""
        design = {
            "top": "top",
            "sku": "zu3eg",
            "clock_mhz": clock_mhz,
            "sources": ["top.sv"],
            "xdc": ["top.xdc"],
            "output_dir": "build",
        }
        manifest.write_text(json.dumps(design), encoding="utf-8")
        report = _run(
            ROOT / "tools" / "gen_vivado_project.py",
            "--manifest",
            str(manifest),
            "--output",
            str(script),
        )
        return dict(json.loads(report))

    before = present_year()
    report = build(250)
    first, written = script.read_text(encoding="utf-8"), script.stat().st_mtime_ns
    (year,) = end_years(first)
    assert before <= year <= present_year()
    assert (report["output"], report["clock_mhz"]) == (str(script), 250)
    assert "set CLOCK_PERIOD_NS 4.000000" in first

    build(250)
    assert script.read_text(encoding="utf-8") == first
    assert script.stat().st_mtime_ns == written

    build(200)
    assert "set CLOCK_PERIOD_NS 5.000000" in script.read_text(encoding="utf-8")


def test_the_lock_is_written_once_and_never_from_a_refused_export(tmp_path: Path) -> None:
    """The committed packages give the committed lock; a changed version leaves it as it is."""
    committed = (ROOT / LOCK).read_text(encoding="utf-8")
    packages = tomllib.loads(committed)["packages"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    profile, target, before = (
        read_dependency_profile(ROOT, PROFILE),
        tmp_path / LOCK,
        present_year(),
    )

    assert write_export(target, packages, profile, project)
    written = target.read_text(encoding="utf-8")
    (year,) = end_years(written)
    assert before <= year <= present_year()
    assert written == dated_text(committed, year)
    assert not write_export(target, packages, profile, project)

    packages[0]["version"] += ".1"
    with pytest.raises(ValueError, match="version"):
        write_export(target, packages, profile, project)
    assert target.read_text(encoding="utf-8") == written

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for verify_hardware_link diagnostic tool

"""Tests for verify_hardware_link diagnostic tool."""

import importlib
import subprocess
import sys
from pathlib import Path

from sc_neurocore.drivers import verify_hardware_link
from sc_neurocore.drivers.verify_hardware_link import verify_link


def test_import():
    """The diagnostic entry function is importable from the drivers package."""
    assert verify_link is not None


def test_verify_link_runs_without_crash(capsys):
    """verify_link should complete gracefully even without hardware."""
    verify_link()
    captured = capsys.readouterr()
    assert "DIAGNOSTIC COMPLETE" in captured.out


def test_verify_link_reports_no_pynq(capsys):
    """On x86 dev machines, FPGA check should fail gracefully."""
    verify_link()
    captured = capsys.readouterr()
    # Either "SUCCESS" (unlikely on CI) or graceful failure message
    assert "Checking FPGA" in captured.out


def test_verify_link_handles_missing_evo2(capsys):
    """Genomic interface import should fail gracefully."""
    verify_link()
    captured = capsys.readouterr()
    assert "Checking Genomic Interface" in captured.out


def test_verify_link_handles_missing_opentrons(capsys):
    """Robotics link check should fail gracefully."""
    verify_link()
    captured = capsys.readouterr()
    assert "Checking Robotics Link" in captured.out


def test_no_sys_path_mutation():
    """Issue #31 fix: verify the module no longer mutates sys.path.

    The original audit required Path-based construction; the fix went
    further and removed sys.path manipulation entirely (callers now rely
    on PYTHONPATH for the optional extras-repo probes).
    """
    source = importlib.util.find_spec("sc_neurocore.drivers.verify_hardware_link")
    assert source is not None
    src_path = Path(source.origin)
    assert src_path.exists()
    content = src_path.read_text(encoding="utf-8")
    assert "sys.path.insert" not in content
    assert "sys.path.append" not in content


def test_module_level_logger_exists():
    """The module keeps a logger so callers can route the diagnostic's log records."""
    assert hasattr(verify_hardware_link, "logger")


def test_module_entry_point_prints_the_diagnostic():
    """``python -m sc_neurocore.drivers.verify_hardware_link`` runs the documented diagnostic table."""
    run = subprocess.run(
        [sys.executable, "-m", "sc_neurocore.drivers.verify_hardware_link"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "SCPN HARDWARE LINK DIAGNOSTIC TOOL" in run.stdout
    assert "Checking FPGA" in run.stdout
    assert run.stdout.rstrip().endswith("=" * 60)
    assert "DIAGNOSTIC COMPLETE" in run.stdout

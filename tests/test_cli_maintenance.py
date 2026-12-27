# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — cli maintenance tests
"""The maintenance commands run the tools of a source checkout and pass their status on."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.host_limits import time_limit

_REPOSITORY = Path(__file__).resolve().parents[1]


def _command(name: str, directory: Path) -> subprocess.CompletedProcess[str]:
    """Run a maintenance command as a user does, in a directory."""
    return subprocess.run(
        [sys.executable, "-m", "sc_neurocore.cli", name],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": str(_REPOSITORY / "src")},
        capture_output=True,
        text=True,
        timeout=time_limit(600.0),
    )


def test_the_benchmark_command_runs_the_suite() -> None:
    """Every group of the suite reports, and the suite says that it came to its end."""
    run = _command("benchmark", _REPOSITORY)
    assert run.returncode == 0, run.stderr
    assert "Mode: quick" in run.stdout
    for group in ("Scalar Primitives", "Dense Layer Forward", "Memory Footprint"):
        assert f"--- {group}" in run.stdout
    assert "24 benchmarks complete." in run.stdout


def test_the_preflight_command_asks_for_every_gate_and_the_suite(tmp_path: Path) -> None:
    """The status of the tool is the status of the command, and the tool knows its options."""
    (tmp_path / "tools").mkdir()
    script = "import json, sys\nprint(json.dumps(sys.argv))\nraise SystemExit(3)\n"
    (tmp_path / "tools" / "preflight.py").write_text(script, encoding="utf-8")
    run = _command("preflight", tmp_path)
    assert run.returncode == 3
    name, *options = json.loads(run.stdout)
    assert (name, options) == ("tools/preflight.py", ["--full-suite", "--all-gates"])
    # The tool refuses to combine them with --light after it has read all three.
    refused = subprocess.run(
        [sys.executable, _REPOSITORY / name, *options, "--light"],
        cwd=_REPOSITORY,
        capture_output=True,
        text=True,
        timeout=time_limit(60.0),
    )
    assert refused.returncode == 2
    assert "it cannot run with --all-gates or --full-suite" in refused.stderr


@pytest.mark.parametrize(
    ("name", "script"),
    [("benchmark", "benchmarks/benchmark_suite.py"), ("preflight", "tools/preflight.py")],
)
def test_a_maintenance_command_outside_a_checkout_says_what_it_needs(
    name: str, script: str, tmp_path: Path
) -> None:
    """The installed package holds neither of the two tools."""
    run = _command(name, tmp_path)
    assert (run.returncode, run.stdout) == (2, "")
    assert run.stderr == (
        f"Error: {script} is not below this directory. "
        "Run the command in the root of a source checkout of SC-NeuroCore.\n"
    )

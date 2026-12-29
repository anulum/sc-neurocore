# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark program of the fault injection kernels, started as a user starts it

"""What ``benchmarks/bench_fault_injection.py`` measures, and the result stored in the repository."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

import pytest

from sc_neurocore.fault_injection import FaultModel
from tests.studio_linked_installation import REPOSITORY
from tools.host_limits import time_limit

PROGRAM = Path("benchmarks/bench_fault_injection.py")
RECORD = REPOSITORY / "benchmarks/results/bench_fault_injection.json"
GO_LIBRARY = Path("src/sc_neurocore/accel/go/fault_injection/libfault.so")
LANES = ("python", "rust", "julia", "go", "mojo")
BITS = 1_000_000
#: Which share of a stream with as many ones as zeros each fault changes: every hit bit, every second hit bit, or
#: every bit that noise with the standard deviation 0.5 carries over the threshold half a unit away.
CHANGED = {
    "BIT_FLIP": 1.0e-3,
    "STUCK_AT_0": 0.5e-3,
    "STUCK_AT_1": 0.5e-3,
    "DROPOUT": 0.5e-3,
    "GAUSSIAN_NOISE": NormalDist(sigma=0.5).cdf(-0.5),
}


def _start(repository: Path, report: Path) -> subprocess.CompletedProcess[str]:
    """Start the program of a repository and let it write its report."""
    return subprocess.run(
        [sys.executable, str(repository / PROGRAM), "--json", str(report)],
        cwd=repository,
        capture_output=True,
        text=True,
        timeout=time_limit(900),
        check=False,
    )


def _fits(model: str, count: int) -> bool:
    """Say whether a number of changed bits lies within four standard deviations of its expectation."""
    share = CHANGED[model]
    return abs(count - BITS * share) <= 4.0 * math.sqrt(BITS * share * (1.0 - share))


def _expect_the_rows(report: dict[str, Any]) -> None:
    """Check that every lane of a report has a time and a fitting number of changed bits for every fault model."""
    assert [row["fault_model"] for row in report["rows"]] == list(CHANGED)
    measured = [lane for lane in LANES if report["backends"][lane]["available"]]
    assert measured[0] == "python"
    for row in report["rows"]:
        for lane in measured:
            assert row[f"{lane}_ms"] > 0.0
            assert _fits(row["fault_model"], row[f"{lane}_n_affected"]), (lane, row)
        assert row["parity_ok"] is True


def test_the_program_measures_every_fault_model(tmp_path: Path) -> None:
    """The run ends well, has a row for each fault model and says why a lane is missing."""
    completed = _start(REPOSITORY, tmp_path / "new" / "report.json")
    assert completed.returncode == 0, completed.stderr
    assert "DeprecationWarning" not in completed.stderr
    report = json.loads((tmp_path / "new" / "report.json").read_text(encoding="utf-8"))
    assert set(CHANGED) == {model.name for model in FaultModel}
    _expect_the_rows(report)
    for lane in LANES:
        if not report["backends"][lane]["available"]:
            assert report["backends"][lane]["reason"]
            assert [row[f"{lane}_ms"] for row in report["rows"]] == [None] * len(CHANGED)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Return a repository that has the program and no library yet."""
    (tmp_path / PROGRAM).parent.mkdir(parents=True)
    shutil.copy(REPOSITORY / PROGRAM, tmp_path / PROGRAM)
    (tmp_path / GO_LIBRARY).parent.mkdir(parents=True)
    return tmp_path


def _compile_the_go_library(repository: Path, status: int) -> None:
    """Put a library in the place of the Go one whose functions change no bit and return a status."""
    if shutil.which("cc") is None:
        pytest.skip("the C compiler is not installed")
    kernels = ("bitflip", "stuck_at_0", "stuck_at_1", "dropout", "gaussian")
    source = repository / "library.c"
    source.write_text(
        "".join(f"int inject_{kernel}_c() {{ return {status}; }}\n" for kernel in kernels),
        encoding="utf-8",
    )
    command = ["cc", "-shared", "-fPIC", "-o", str(repository / GO_LIBRARY), str(source)]
    subprocess.run(command, check=True, timeout=time_limit(120))


def test_a_kernel_that_changes_nothing_fails_the_parity_of_every_row(repository: Path) -> None:
    """The number of changed bits is compared for Gaussian noise as for the other fault models."""
    _compile_the_go_library(repository, status=0)
    completed = _start(repository, repository / "report.json")
    assert completed.returncode == 0, completed.stderr
    report = json.loads((repository / "report.json").read_text(encoding="utf-8"))
    assert report["backends"]["go"]["available"] is True
    assert {row["fault_model"]: row["parity_ok"] for row in report["rows"]} == dict.fromkeys(
        CHANGED, False
    )


def test_a_kernel_that_refuses_its_buffers_ends_the_program(repository: Path) -> None:
    """No time is written for a kernel that did not run."""
    _compile_the_go_library(repository, status=1)
    completed = _start(repository, repository / "report.json")
    assert completed.returncode == 1
    assert "inject_bitflip_c refused its buffers with status 1" in completed.stderr
    assert not (repository / "report.json").exists()


def test_the_stored_result_has_a_row_for_every_fault_model() -> None:
    """Every lane of the stored measurement changed as many bits as its fault model lets expect."""
    _expect_the_rows(json.loads(RECORD.read_text(encoding="utf-8")))

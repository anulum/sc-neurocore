# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the benchmark programs of two neuron maps, started as a user starts them
"""What the programs of the Ermentrout-Kopell and the Ibarz-Tanaka map measure and record.

The interpreter has neither the engine nor Julia. A Go or Mojo library that the checkout has built is measured too.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchmarks import bench_ermentrout_kopell_map, bench_ibarz_tanaka_map
from tests.benchmark_program_reports import expect_digests
from tests.studio_linked_installation import REPOSITORY
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter that finds neither the engine nor Julia."""
    root = tmp_path_factory.mktemp("maps") / "environment"
    return reduced_interpreter(root, withheld=["sc-neurocore-engine", "juliacall"])


def _start(
    interpreter: Path, program: str, report: Path, *options: str
) -> subprocess.CompletedProcess[str]:
    """Start a program of the checkout, which writes the report."""
    return subprocess.run(
        [str(interpreter), "-B", f"benchmarks/{program}.py", "--json", str(report), *options],
        cwd=REPOSITORY,
        env={**os.environ, "PYTHONPATH": f"{REPOSITORY / 'src'}{os.pathsep}{REPOSITORY}"},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )


def _digest(trace: npt.NDArray[np.float64]) -> str:
    """Return the digest of a trace as the programs take it."""
    return hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest()


def _theta_map() -> tuple[npt.NDArray[np.float64], int]:
    """Return the phases of the map at the current 0.1 and the number of times that they pass pi."""
    phases = np.empty(2_000_000)
    phase, events = 0.0, 0
    for step in range(phases.size):
        cosine = math.cos(phase)
        moved = phase + 0.1 * ((1.0 - cosine) + (1.0 + cosine) * 0.1)
        events += phase < math.pi <= moved
        phase = moved % (2.0 * math.pi)
        phases[step] = phase
    return phases, events


def test_the_theta_map_is_measured_and_every_source_stands_in_its_group(
    interpreter: Path, tmp_path: Path
) -> None:
    """Python gives the map as it is written out here, and an absent lane has a reason."""
    report = tmp_path / "new" / "report.json"
    run = _start(interpreter, "bench_ermentrout_kopell_map", report, "--allow-unavailable-backends")
    assert (run.returncode, run.stderr) == (0, "")
    assert run.stdout.endswith(f"Wrote {report}\n")
    written: dict[str, Any] = json.loads(report.read_text(encoding="utf-8"))
    lanes = written["backend_summary"]
    phases, events = _theta_map()
    assert lanes["python"]["spikes"] == events
    assert lanes["python"]["trace_sha256"] == _digest(phases)
    for lane, reason in (
        ("rust", "engine wheel lacks the symbol"),
        ("julia", "juliacall/.jl unavailable"),
    ):
        assert lanes[lane] == {"backend": lane, "skipped": True, "unavailable_reason": reason}
    declared = bench_ermentrout_kopell_map.SOURCE_HASH_PATHS
    expect_digests(written["source_hashes"], REPOSITORY, declared)


def _shilnikov_rulkov_map() -> tuple[npt.NDArray[np.float64], int, tuple[float, float]]:
    """Return the fast state of the map at the current 0.2, the number of its resets and the last state.

    The parameters are alpha = 1, mu = 0.001 and sigma = 0.1. The start is v = -1, u = -0.1. The map is sensitive to the
    last bit of a sum, so the sums stand in the order of the equations.
    """
    fast = np.empty(1_000)
    v, u, resets = -1.0, -0.1, 0
    for step in range(fast.size):
        drive = v + 1.0 - 0.1
        if v < -1.5:
            v = -1.25 + 0.2 + u
        elif v <= 0.0:
            v = v + (v + 1.0) * (v + 1.0) + 0.2 + u
        elif v < 1.0 + 0.2 + u:
            v = 1.0 + 0.2 + u
        else:
            v = -1.0
            resets += 1
        u -= 0.001 * drive
        fast[step] = v
    return fast, resets, (v, u)


def test_the_rulkov_map_is_measured_and_every_source_stands_in_its_group(
    interpreter: Path, tmp_path: Path
) -> None:
    """Python gives the map as it is written out here, and an absent lane has a reason."""
    report = tmp_path / "new" / "report.json"
    options = ("--allow-unpinned", "--allow-unavailable-backends")
    run = _start(interpreter, "bench_ibarz_tanaka_map", report, *options)
    assert (run.returncode, run.stderr) == (0, "")
    assert run.stdout.endswith(f"Wrote {report}\n")
    written: dict[str, Any] = json.loads(report.read_text(encoding="utf-8"))
    lanes = written["backends"]
    fast, resets, (v, u) = _shilnikov_rulkov_map()
    assert lanes["python"]["event_count"] == resets > 0
    assert lanes["python"]["trace_sha256"] == _digest(fast)
    assert lanes["python"]["final_state"] == {"v": v, "u": u}
    for lane, reason in (
        ("rust", "engine batch function unavailable"),
        ("julia", "juliacall or Julia module unavailable"),
    ):
        assert lanes[lane] == {"available": False, "used": False, "unavailable_reason": reason}
    assert all(lanes[lane]["parity_passed"] for lane in written["measured_order"])
    declared = bench_ibarz_tanaka_map.SOURCE_PATHS
    expect_digests(written["source_hashes"], REPOSITORY, declared)


@pytest.mark.parametrize(
    ("program", "sentence"),
    [
        ("bench_ermentrout_kopell_map", "Missing required Ermentrout-Kopell backend(s): "),
        ("bench_ibarz_tanaka_map", "Missing required backend(s): "),
    ],
)
def test_a_program_without_its_lanes_refuses_and_names_them(
    interpreter: Path, tmp_path: Path, program: str, sentence: str
) -> None:
    """Without the flag for absent lanes nothing is measured and no report is written."""
    report = tmp_path / "report.json"
    options = ["--allow-unpinned"] if program == "bench_ibarz_tanaka_map" else []
    run = _start(interpreter, program, report, *options)
    assert (run.returncode, run.stderr) == (2, "")
    refusal = run.stdout.splitlines()[-1]
    assert refusal.startswith(f"{sentence}rust, julia")
    assert not report.exists()

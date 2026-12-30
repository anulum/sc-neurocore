# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Checks for benchmark programs that need all five lanes for a passed verdict

"""Hold the reports of the programs that pass only with all five lanes against the public model and their host.

These programs measure what a host has and say in the report whether the set was complete and every lane agreed with
Python. Without a passed verdict two of them print the report and write no file, the third writes it with its verdict.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from benchmarks import bench_amari_field, bench_brunel_wang, bench_compte_wm
from sc_neurocore.accel import amari_field, brunel_wang, compte_wm
from sc_neurocore.neurons.models.amari_field import AmariNeuralField
from sc_neurocore.neurons.models.brunel_wang import BrunelWangNeuron
from sc_neurocore.neurons.models.compte_wm import CompteWMNeuron
from tests.benchmark_program import BenchmarkHost, ProgramRun
from tests.benchmark_program_batches import Batch, expect_runtimes
from tests.benchmark_program_reports import committed_record, expect_gated_sources, file_digest
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

LANES = ("python", "rust", "julia", "go", "mojo")
STEPS = 2_000
REPEATS = 2
SHORT = ("--steps", str(STEPS), "--repeats", str(REPEATS))


@dataclass(frozen=True)
class FullSet:
    """One program with the workload of its model.

    Attributes
    ----------
    batch : Batch
        The workload, its sources and the tolerance of each lane.
    exact : str
        The field that says whether the discrete result equals Python.
    counted : str
        The field with the sum of the discrete result.
    unfinished : int
        The exit code without a passed verdict.
    """

    batch: Batch
    exact: str
    counted: str
    unfinished: int


def _amari(steps: int) -> tuple[Mapping[str, Any], Mapping[str, float]]:
    """Return the field and its mean rates for the drive of the program."""
    time, sites = np.arange(steps)[:, None], np.arange(16)[None, :]
    drive = (
        0.08 * np.sin(time * 0.013 + sites * 0.21)
        + 0.025 * np.cos(time * 0.031 - sites * 0.17)
        - 0.02
    )
    field = AmariNeuralField(n=16)
    field.u = np.linspace(-0.25, 0.25, 16)
    states, rates = [], []
    for row in drive:
        rates.append(field.step(row))
        states.append(field.u.copy())
    return {"states": np.array(states), "discrete": np.array(rates)}, {}


def _brunel_wang(steps: int) -> tuple[Mapping[str, Any], Mapping[str, float]]:
    """Return the trajectory for the four gates of the program."""
    index = np.arange(steps, dtype=np.float64)
    result = BrunelWangNeuron().simulate(
        20.0 + 6.0 * np.sin(index * 0.071),
        40.0 + 12.0 * np.cos(index * 0.053),
        200.0 + 60.0 * np.sin(index * 0.037 + 0.2),
        25.0 + 10.0 * np.cos(index * 0.089),
        backend="python",
    )
    return {**result, "discrete": result["events"]}, {}


def _compte(steps: int) -> tuple[Mapping[str, Any], Mapping[str, float]]:
    """Return the trajectory for the current and the three rows of events of the program."""
    index = np.arange(steps)
    recurrent, external, inhibitory = (
        (index % period == 0).astype(np.int64) for period in (17, 11, 23)
    )
    current = 1.0 + 0.2 * np.sin(index * 0.03)
    result = CompteWMNeuron().simulate(current, recurrent, external, inhibitory, backend="python")
    return {**result, "discrete": result["events"]}, {}


_Workload = Callable[[int], tuple[Mapping[str, Any], Mapping[str, float]]]


def _batch(
    kernel: str, program: Any, backend: Any, traces: tuple[str, ...], workload: _Workload
) -> Batch:
    """Describe the batch of a program. The discrete result is its last column."""
    return Batch(
        kernel,
        program.SOURCE_PATHS,
        (*traces, "discrete"),
        workload,
        backend.PARITY_ATOL,
    )


FULL_SETS = {
    "amari_field": FullSet(
        _batch("amari_field", bench_amari_field, amari_field, ("states",), _amari),
        "mean_rates_exact",
        "active_site_rate_sum",
        3,
    ),
    "brunel_wang": FullSet(
        _batch(
            "brunel_wang", bench_brunel_wang, brunel_wang, ("voltages", "refractory"), _brunel_wang
        ),
        "events_exact",
        "event_count",
        3,
    ),
    "compte_wm": FullSet(
        _batch(
            "compte_wm",
            bench_compte_wm,
            compte_wm,
            ("voltages", "s_ampa", "s_nmda", "x_nmda", "s_gaba", "refractory"),
            _compte,
        ),
        "events_exact",
        "event_count",
        1,
    ),
}


def answer(run: ProgramRun) -> ProgramRun:
    """Return a run with its report, whether the program wrote or printed it.

    Parameters
    ----------
    run : ProgramRun
        A run that measured.

    Returns
    -------
    ProgramRun
        The same run. A printed report stands in the place of the file.
    """
    assert run.errors == "", run.errors
    if run.report is not None:
        return run
    return dataclasses.replace(run, report=json.loads(run.output))


def rows(report: Mapping[str, Any]) -> Mapping[str, dict[str, Any]]:
    """Return the row of each lane.

    Parameters
    ----------
    report : Mapping[str, Any]
        A report or a stored record.

    Returns
    -------
    Mapping[str, dict[str, Any]]
        The rows by the name of the lane.
    """
    found: Mapping[str, dict[str, Any]] = report.get("backends") or report["results"]
    assert set(found) == set(LANES)
    return found


def safety(report: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return what a report says about the Rust safety module.

    Parameters
    ----------
    report : Mapping[str, Any]
        A report or a stored record.

    Returns
    -------
    Mapping[str, Any]
        The command, the verdict, the exit code and the end of the output.
    """
    found: Mapping[str, Any] = report.get("verification", report)["rust_safety"]
    return found


def _expect_row(row: Mapping[str, Any], steps: int, repeats: int, tolerance: float) -> None:
    """Check the timings of one lane and its distance from Python."""
    samples = row["samples_ns"]
    assert row["available"] is True
    assert len(samples) == repeats
    assert min(samples) > 0
    assert row["median_ns"] == int(statistics.median(samples))
    if "ns_per_step" in row:
        assert row["ns_per_step"] == row["median_ns"] / steps
    else:
        assert row["ns_per_site_step"] == row["median_ns"] / (steps * 16)
    assert row["trace_matches_python"] is True
    assert row["parity_tolerance"] == tolerance
    gaps = [value for name, value in row.items() if name.endswith("max_abs_diff")]
    assert gaps
    assert 0.0 <= min(gaps) <= max(gaps) <= tolerance


def expect_full_set(report: Mapping[str, Any], full: FullSet) -> list[str]:
    """Check that every measured lane computed the workload of the public model.

    Parameters
    ----------
    report : Mapping[str, Any]
        A report or a stored record.
    full : FullSet
        The program.

    Returns
    -------
    list[str]
        The measured lanes, in the order of the measurement.
    """
    steps, repeats = (report["configuration"][name] for name in ("steps", "repeats"))
    traces, _ = full.batch.simulate(steps)
    columns = np.column_stack([traces[name] for name in full.batch.traces])
    lanes = rows(report)
    measured = [lane for lane in LANES if lanes[lane]["used"]]
    for lane in measured:
        _expect_row(lanes[lane], steps, repeats, full.batch.tolerances[lane])
        assert lanes[lane][full.exact] is True
        assert lanes[lane][full.counted] == np.sum(traces["discrete"]) > 0
    assert (
        lanes["python"]["trace_sha256"]
        == hashlib.sha256(columns.astype("<f8").tobytes()).hexdigest()
    )
    order = report.get("measured_order") or report["observed_order_fastest_first"]
    assert sorted(order) == sorted(measured)
    medians = [lanes[lane]["median_ns"] for lane in order]
    assert medians == sorted(medians)
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["evidence_class"] == "local_regression"
    assert report["production_speed_claim"] is report["hardware_measurement_claimed"] is False
    assert report["meta"]["exclusive_cpu_isolation_claimed"] is False
    return measured


def measure_full_set(host: BenchmarkHost, full: FullSet) -> ProgramRun:
    """Measure the lanes that a host has and check the verdict and the exit code.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    full : FullSet
        The program.

    Returns
    -------
    ProgramRun
        The run with its report.
    """
    host.provide_what_compiles()
    run = answer(host.run(*SHORT))
    report = run.written()
    absent = [lane for lane, row in rows(report).items() if not row["available"]]
    host.expect_absent(absent, run.output)
    assert safety(report)["passed"] is True
    assert report["passed"] is (not absent)
    assert run.returncode == (full.unfinished if absent else 0)
    return run


def expect_full_set_host(host: BenchmarkHost, run: ProgramRun, full: FullSet) -> None:
    """Check that a report describes the sources, the binaries, the runtimes and the host of its run.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    run : ProgramRun
        A run with its report.
    full : FullSet
        The program.
    """
    report = run.written()
    assert f"benchmarks/{host.program.name}" in full.batch.sources
    assert report["source_hashes"] == {
        source: file_digest(host.repository / source) for source in full.batch.sources
    }
    lanes = rows(report)
    expect_runtimes(host, run, [lane for lane in LANES if lanes[lane]["used"]])


def expect_stored_full_set(full: FullSet) -> None:
    """Check the stored record of a program: all lanes, the result of the model and the sources of its commit.

    Parameters
    ----------
    full : FullSet
        The program.
    """
    name = f"bench_{full.batch.kernel}.json"
    path = REPOSITORY / "benchmarks/results" / name
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(name)
    assert expect_full_set(record, full) == list(LANES)
    assert record["passed"] is safety(record)["passed"] is True
    assert record["meta"]["single_cpu_pinned"] is True
    assert set(record["binary_hashes"]) == {
        "rust_extension",
        "go_shared_library",
        "mojo_shared_library",
    }
    assert set(full.batch.sources) == set(record["source_hashes"])
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)
    expect_gated_sources(name, full.batch.sources)


__all__ = [
    "FULL_SETS",
    "LANES",
    "REPEATS",
    "SHORT",
    "STEPS",
    "FullSet",
    "answer",
    "expect_full_set",
    "expect_full_set_host",
    "expect_stored_full_set",
    "measure_full_set",
    "rows",
    "safety",
]

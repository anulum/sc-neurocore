# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the reports of the two rate benchmark programs have in common
"""Compare the reports of the sigmoid and the threshold-linear program with their samples and with the host."""

from __future__ import annotations

import platform
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

from tests.benchmark_program import BenchmarkHost, ProgramRun
from tests.benchmark_program_reports import (
    expect_binary_digests,
    expect_only_local_claims,
    expect_source_digests,
    tool_version,
)

_LANES = ("python", "rust", "julia", "go", "mojo")
#: The two names that the programs give the fastest lane beside Python. It is ``None`` where Python was alone.
_FASTEST = {"fastest_measured_native_backend", "lowest_median_native_backend"}


def expect_rate_order(report: Mapping[str, Any], *, repeats: int) -> list[str]:
    """Check the timings of the measured lanes and the order in which they are recommended.

    Parameters
    ----------
    report : Mapping[str, Any]
        A report or a stored record.
    repeats : int
        The number of measured calls of each lane.

    Returns
    -------
    list[str]
        The measured lanes, in the fixed order of the measurement.
    """
    lanes: Mapping[str, dict[str, Any]] = report["backends"]
    assert set(lanes) == set(_LANES)
    measured = [name for name in _LANES if lanes[name]["used"]]
    assert report["measured_order"] == measured
    for name in measured:
        row = lanes[name]
        samples = row["samples_ns"]
        assert row["available"] is True
        assert len(samples) == repeats
        assert row["median_call_ns"] == statistics.median(samples)
        assert (row["min_call_ns"], row["max_call_ns"]) == (min(samples), max(samples))
        steps = report["workload"]["n_steps"]
        assert row["median_ns_per_step"] == row["median_call_ns"] / steps
    native: list[str] = report["auto_backend_order"][:-1]
    assert report["auto_backend_order"][-1] == "python"
    assert sorted([*native, "python"]) == sorted(measured)
    medians = [lanes[name]["median_call_ns"] for name in native]
    assert medians == sorted(medians)
    (fastest,) = _FASTEST & set(report)
    assert report[fastest] == (native[0] if native else None)
    assert report["recommended_auto_backend"] == report["auto_backend_order"][0]
    expect_only_local_claims(report)
    assert report["meta"]["runtime_cpuset_shield_claimed"] is False
    return measured


def expect_rate_host(host: BenchmarkHost, run: ProgramRun, declared: Iterable[str]) -> None:
    """Check that a report describes the host, the sources and the binaries of its measurement.

    Parameters
    ----------
    host : BenchmarkHost
        The host of the program.
    run : ProgramRun
        A run that wrote a report.
    declared : Iterable[str]
        The paths of the sources below the repository.
    """
    report = run.written()
    environment = report["environment"]
    assert len(environment.pop("load_average")) == 3
    assert environment == {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "affinity": run.processors,
        "rustc": tool_version(host, "rust"),
        "go": tool_version(host, "go"),
        "julia": tool_version(host, "julia"),
        "mojo": tool_version(host, "mojo"),
    }
    assert report["meta"]["single_cpu_pinned"] is (len(run.processors) == 1)
    expect_source_digests(host, run, declared)
    expect_binary_digests(host, run)


__all__ = ["expect_rate_host", "expect_rate_order"]

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the adaptive exponential neuron

"""Start the benchmark of the AdEx neuron as its user does and compare every lane with the public model."""

from __future__ import annotations

import hashlib
import struct
from functools import cache
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_adex as program
from sc_neurocore.neurons.models.adex import AdExNeuron
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_this_host,
    file_digest,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "bench_adex.json"
STEPS = 100_000
ATOL = 5.0e-12


@cache
def _model() -> tuple[str, int, dict[str, float]]:
    """Return the digest of the whole packet, the number of events and the last state of the public model."""
    neuron = AdExNeuron()
    v, w, events = neuron.simulate_complete(STEPS, 500.0, backend="python")
    steps = zip(v.tolist(), w.tolist(), events.tolist(), strict=True)
    packet = b"".join(struct.pack("<ddB", *step) for step in steps)
    state = {"v": neuron.v, "w": neuron.w}
    return hashlib.sha256(packet).hexdigest(), int(np.count_nonzero(events)), state


def _expect_the_model(report: dict[str, Any], lanes: list[str]) -> None:
    """Check the workload, and each lane against the public model."""
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v2"
    assert report["kernel"] == "adex_baseline_euler_simulate"
    workload = report["workload"]
    assert (workload["n_steps"], workload["repeats"], workload["current"]) == (STEPS, 7, 500.0)
    digest, events, state = _model()
    assert events > 0
    for lane in lanes:
        row = report["backends"][lane]
        assert row["event_count"] == events
        assert row["event_count_matches_python"] is row["event_trace_matches_python"] is True
        assert row["final_state"] == {name: pytest.approx(state[name], abs=ATOL) for name in state}
        differences = [row["v_parity_max_abs_diff"], row["w_parity_max_abs_diff"]]
        assert 0.0 <= min(differences) <= max(differences) <= ATOL
        assert (row["complete_packet_sha256"] == digest) is (max(differences) == 0.0)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("adex"), "adex")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("adex_plain")
    return benchmark_host(root, "adex", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_computes_the_public_model(measured: ProgramRun) -> None:
    """Python has the packet of the model byte for byte, and no other lane leaves the tolerance."""
    assert (measured.returncode, measured.errors) == (0, "")
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    _expect_the_model(measured.written(), order)


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its two differences and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "AdEx benchmark: 100000 steps x 7 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        row = report["backends"][lane]
        voltage = f"max|dv|={row['v_parity_max_abs_diff']:.3e}"
        adaptation = f"max|dw|={row['w_parity_max_abs_diff']:.3e}"
        assert line.split(":")[0].strip() == lane
        assert line.endswith(f"{voltage}  {adaptation}  events={row['event_count']}")
    assert f"Measured order: {', '.join(order)}" in lines


def test_the_report_binds_its_sources_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the measured files, and the host is the one that the test finds."""
    assert f"benchmarks/{host.program.name}" in program.SOURCE_PATHS
    assert measured.written()["source_hashes"] == {
        path: file_digest(host.repository / path) for path in program.SOURCE_PATHS
    }
    expect_this_host(host, measured)


@pytest.mark.parametrize(
    ("change", "code", "voltage", "adaptation"),
    [
        ("events[0], spikes = 1, spikes+1", 3, 0.0, 0.0),
        ("events = append(events[1:], events[0])", 3, 0.0, 0.0),
        ("vTrace[0] += 1.0e-9", 4, 1.0e-9, 0.0),
        ("wTrace[0] += 1.0e-9", 4, 0.0, 1.0e-9),
    ],
    ids=["one event more", "events one step earlier", "another voltage", "another adaptation"],
)
def test_a_library_that_differs_ends_the_program_with_the_code_of_the_difference(
    plain: BenchmarkHost, change: str, code: int, voltage: float, adaptation: float
) -> None:
    """The steps of the events and both traces are compared each on their own."""
    written = "vOutput := unsafe.Slice((*float64)(unsafe.Pointer(vPtr)), int(n)+1)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert run.returncode == code, run.errors
    row = run.written()["backends"]["go"]
    assert row["event_trace_matches_python"] is (code == 4)
    assert row["v_parity_max_abs_diff"] == pytest.approx(voltage, abs=ATOL)
    assert row["w_parity_max_abs_diff"] == pytest.approx(adaptation, abs=ATOL)


def test_the_record_in_the_repository_holds_the_model_and_its_sources() -> None:
    """The stored measurement has all five lanes, the result of the model and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    _expect_the_model(record, record["measured_order"])
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the Chialvo map

"""Start the benchmark of the Chialvo map as its user does and compare every lane with the public model."""

from __future__ import annotations

import hashlib
import struct
from functools import cache
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_chialvo_map as program
from sc_neurocore.neurons.models.chialvo_map import ChialvoMapNeuron
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_reports import (
    committed_record,
    expect_measured_lanes,
    expect_this_host,
    file_digest,
)
from tests.studio_linked_installation import REPOSITORY
from tools.benchmark_evidence_gate import committed_source_hash_failures

RECORD = "bench_chialvo_map.json"
STEPS = 500_000


@cache
def _model() -> tuple[dict[str, str], int, dict[str, float]]:
    """Return the digests, the number of upward crossings and the last state of the public model."""
    neuron = ChialvoMapNeuron()
    x, y, crossings = neuron.simulate_complete(STEPS, 0.0, backend="python")
    before = np.concatenate(([0.0], x[:-1]))
    states = np.column_stack((x, y)).astype("<f8").tobytes()
    events = ((before < 1.0) & (x >= 1.0)).astype(np.uint8).tobytes()
    packet = states + events + struct.pack("<qdd", crossings, neuron.x, neuron.y)
    texts = {"state_trace": states, "event_trace": events, "output_packet": packet}
    digests = {f"{name}_sha256": hashlib.sha256(text).hexdigest() for name, text in texts.items()}
    return digests, crossings, {"x": neuron.x, "y": neuron.y}


def _expect_the_model(report: dict[str, Any], lanes: list[str]) -> None:
    """Check the workload, and each lane against the public model."""
    assert report["schema_version"] == "sc-neurocore.polyglot-benchmark.v1"
    assert report["kernel"] == "chialvo_map_simulate"
    assert report["workload"] == {
        "n_steps": STEPS,
        "repeats": 5,
        "current": 0.0,
        "parameters": "Chialvo source-paper defaults",
    }
    digests, crossings, state = _model()
    assert crossings > 0
    for lane in lanes:
        row, tolerance = report["backends"][lane], program.PARITY_ATOL[lane]
        assert row["event_count"] == crossings
        assert row["event_count_matches_python"] is row["event_trace_matches_python"] is True
        assert row["event_trace_sha256"] == digests["event_trace_sha256"]
        assert row["final_state_matches_python"] is True
        assert row["final_state"] == {
            name: pytest.approx(state[name], abs=max(tolerance, 1.0e-10)) for name in state
        }
        assert row["parity_atol"] == tolerance
        assert 0.0 <= row["parity_max_abs_diff"] <= tolerance
        assert row["parity_max_abs_diff"] == max(
            row["x_trace_max_abs_diff"], row["y_trace_max_abs_diff"]
        )


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("chialvo_map"), "chialvo_map")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here()


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with Python only, for which a test builds a library."""
    root = tmp_path_factory.mktemp("chialvo_map_plain")
    return benchmark_host(root, "chialvo_map", without=("rust", "julia", "go", "mojo"))


def test_every_lane_of_the_host_computes_the_public_model(measured: ProgramRun) -> None:
    """Python has the three digests of the model, and no other lane leaves its tolerance."""
    assert (measured.returncode, measured.errors) == (0, "")
    order = expect_measured_lanes(measured)
    assert {"python", "rust"} <= set(order)
    report = measured.written()
    _expect_the_model(report, order)
    python = report["backends"]["python"]
    digests, _, _ = _model()
    assert {name: python[name] for name in digests} == digests


def test_the_program_prints_what_it_wrote(measured: ProgramRun) -> None:
    """The text names the lanes in the measured order, each with its difference and its events."""
    report = measured.written()
    order = report["measured_order"]
    lines = measured.output.splitlines()
    assert lines[0] == "Chialvo benchmark: 500,000 iterations x 5 repeats"
    for line, lane in zip(lines[1:], order, strict=False):
        row = report["backends"][lane]
        assert line.split(":")[0].strip() == lane
        assert line.endswith(
            f"max|delta|={row['parity_max_abs_diff']:.3e}  events={row['event_count']}"
        )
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
    "change",
    ["xTrace[0] += 1.0e-6", "yTrace[0] += 1.0e-6", "state.Y += 1.0e-6", "spikes++"],
    ids=["another x", "another y", "another last state", "one event more"],
)
def test_a_library_that_differs_is_not_published(plain: BenchmarkHost, change: str) -> None:
    """Both traces, the last state and the number of events are compared each on their own."""
    written = "xOutput := unsafe.Slice((*float64)(unsafe.Pointer(xTracePointer)), n+1)"
    with plain.other_source("go", written, f"{change}\n\t{written}"):
        plain.build_library("go")
    run = plain.run("--allow-unavailable-backends")
    assert (run.returncode, run.report) == (3, None), run.errors
    sentence = "Chialvo fidelity failed; benchmark evidence was not written"
    assert run.output.splitlines()[-1] == sentence


def test_the_record_in_the_repository_holds_the_model_and_its_sources() -> None:
    """The stored measurement has all five lanes, the result of the model and the sources of its commit."""
    path = REPOSITORY / "benchmarks/results" / RECORD
    assert str(REPOSITORY) not in path.read_text(encoding="utf-8")
    record = committed_record(RECORD)
    assert sorted(record["measured_order"]) == ["go", "julia", "mojo", "python", "rust"]
    _expect_the_model(record, record["measured_order"])
    assert record["meta"]["single_cpu_pinned"] is True
    assert not committed_source_hash_failures(path, repo_root=REPOSITORY)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the resonate-and-fire neuron

"""Start the benchmark of the resonate-and-fire neuron as its user does and compare every lane with the public model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_model_resonate_and_fire as program
from sc_neurocore.accel.resonate_and_fire import PARITY_ATOL
from sc_neurocore.neurons.models.resonate_and_fire import ResonateAndFireNeuron
from tests.benchmark_program import BenchmarkHost, ProgramRun, benchmark_host
from tests.benchmark_program_batches import (
    SHORT,
    Batch,
    expect_batch,
    expect_batch_host,
    expect_stored_batch,
)


def _simulate(steps: int) -> tuple[Mapping[str, Any], Mapping[str, float]]:
    """Return the traces and the last state of the model for the drive of the program."""
    step = np.arange(steps, dtype=np.float64)
    current = 4.5 + 1.4 * np.sin(step * 0.037) + 0.3 * np.cos(step * 0.011)
    neuron = ResonateAndFireNeuron(x=0.13, y=-0.27, b=-0.8, omega=7.5, threshold=0.9, dt=0.006)
    result = neuron.simulate(current, backend="python")
    return result, {name: float(result[f"{name}_final"]) for name in ("x", "y")}


BATCH = Batch(
    "resonate_and_fire", program.SOURCE_PATHS, ("x", "y", "spikes"), _simulate, PARITY_ATOL
)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("resonate_and_fire"), "resonate_and_fire")


@pytest.fixture(scope="module")
def measured(host: BenchmarkHost) -> ProgramRun:
    """Measure every lane that this host has, once."""
    return host.measure_what_is_here(*SHORT)


def test_every_lane_computes_the_batch_of_the_public_model(measured: ProgramRun) -> None:
    """Python has the digest of the model, and the other lanes stay within their tolerance."""
    assert {"python", "rust"} <= set(expect_batch(measured, BATCH))


def test_the_report_binds_its_sources_its_binaries_and_its_host(
    host: BenchmarkHost, measured: ProgramRun
) -> None:
    """The digests are those of the files that were used, and the host is the one that the test finds."""
    expect_batch_host(host, measured, BATCH, measured.written()["measured_order"])


def test_the_record_in_the_repository_holds_the_result_of_the_model() -> None:
    """The stored measurement has all five lanes and the sources of its commit."""
    expect_stored_batch(BATCH)

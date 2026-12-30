# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the integrate-and-fire neuron with an adaptive threshold

"""Start the benchmark of the integrate-and-fire neuron with an adaptive threshold as its user does and compare every lane with the public model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_model_adaptive_threshold_if as program
from sc_neurocore.accel.adaptive_threshold_if import PARITY_ATOL
from sc_neurocore.neurons.models.adaptive_threshold_if import AdaptiveThresholdIFNeuron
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
    current = 22.0 + 6.0 * np.sin(step * 0.037) + 1.5 * np.cos(step * 0.011)
    neuron = AdaptiveThresholdIFNeuron(
        v=-63.5,
        theta=-52.5,
        v_rest=-68.0,
        v_reset=-67.0,
        theta_rest=-49.0,
        delta_theta=4.5,
        tau_m=8.0,
        tau_theta=42.0,
        dt=0.05,
    )
    result = neuron.simulate(current, backend="python")
    return result, {name: float(result[f"{name}_final"]) for name in ("v", "theta")}


BATCH = Batch(
    "adaptive_threshold_if", program.SOURCE_PATHS, ("v", "theta", "spikes"), _simulate, PARITY_ATOL
)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("adaptive_threshold_if"), "adaptive_threshold_if")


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

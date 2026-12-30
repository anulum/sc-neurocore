# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the dual alpha synapse

"""Start the benchmark of the dual alpha synapse as its user does and compare every lane with the public model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_model_alpha as program
from sc_neurocore.accel.alpha import PARITY_ATOL
from sc_neurocore.neurons.models.alpha import AlphaNeuron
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
    excitation = 2.0 + 0.8 * np.sin(step * 0.037) + 0.2 * np.cos(step * 0.011)
    inhibition = 0.7 + 0.3 * np.cos(step * 0.021)
    neuron = AlphaNeuron(
        v=0.15,
        a_exc=0.08,
        i_exc=0.05,
        a_inh=0.04,
        i_inh=0.03,
        v_rest=-0.5,
        v_threshold=1.2,
        tau_v=16.0,
        tau_exc=4.0,
        tau_inh=9.0,
        dt=0.5,
    )
    result = neuron.simulate(excitation, inhibition, backend="python")
    return result, {
        name: float(result[f"{name}_final"]) for name in ("v", "a_exc", "i_exc", "a_inh", "i_inh")
    }


BATCH = Batch(
    "alpha",
    program.SOURCE_PATHS,
    ("v", "a_exc", "i_exc", "a_inh", "i_inh", "spikes"),
    _simulate,
    PARITY_ATOL,
)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("alpha"), "alpha")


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

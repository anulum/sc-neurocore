# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the Wilson-Cowan population

"""Start the benchmark of the Wilson-Cowan population as its user does and compare every lane with the public model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from benchmarks import bench_wilson_cowan as program
from sc_neurocore.accel.wilson_cowan import PARITY_ATOL
from sc_neurocore.neurons.models.wilson_cowan import WilsonCowanUnit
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
    unit = WilsonCowanUnit(
        e=0.1,
        i=0.05,
        w_ee=10.0,
        w_ei=6.0,
        w_ie=10.0,
        w_ii=1.0,
        tau_e=1.0,
        tau_i=2.0,
        a=1.2,
        theta=4.0,
        dt=0.1,
    )
    excitatory, inhibitory = unit.simulate(steps, 1.5, backend="python")
    return {"e": excitatory, "i": inhibitory}, {"e": unit.e, "i": unit.i}


BATCH = Batch("wilson_cowan", program.SOURCE_PATHS, ("e", "i"), _simulate, PARITY_ATOL)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("wilson_cowan"), "wilson_cowan")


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

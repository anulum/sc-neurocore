# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the Jansen-Rit column

"""Start the benchmark of the Jansen-Rit column as its user does and compare every lane with the public model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_jansen_rit as program
from sc_neurocore.accel.jansen_rit import PARITY_ATOL
from sc_neurocore.neurons.models.jansen_rit import JansenRitUnit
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
    unit = JansenRitUnit(
        y0=0.1,
        y3=0.2,
        y1=0.3,
        y4=-0.4,
        y2=-0.1,
        y5=0.5,
        a_exc=3.4,
        b_exc=21.0,
        a_rate=95.0,
        b_rate=55.0,
        c=128.0,
        e0=2.4,
        v0=5.8,
        r=0.6,
        dt=0.00012,
    )
    drive = 220.0 + 80.0 * np.sin(step * 0.037) + 20.0 * np.cos(step * 0.011)
    result = unit.simulate(drive, backend="python")
    return result, {
        name: float(result[f"{name}_final"]) for name in ("y0", "y3", "y1", "y4", "y2", "y5")
    }


BATCH = Batch(
    "jansen_rit",
    program.SOURCE_PATHS,
    ("y0", "y3", "y1", "y4", "y2", "y5", "eeg"),
    _simulate,
    PARITY_ATOL,
)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("jansen_rit"), "jansen_rit")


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

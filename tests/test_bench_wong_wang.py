# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the benchmark program of the Wong-Wang decision unit

"""Start the benchmark of the Wong-Wang decision unit as its user does and compare every lane with the public model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from benchmarks import bench_wong_wang as program
from sc_neurocore.accel.wong_wang import PARITY_ATOL
from sc_neurocore.neurons.models.wong_wang import WongWangUnit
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
    unit = WongWangUnit(
        s1=0.24,
        s2=0.11,
        noise1=0.01,
        noise2=-0.02,
        tau_s=0.12,
        tau_ampa=0.003,
        gamma=0.7,
        j_n=0.28,
        j_cross=0.06,
        i_0=0.31,
        sigma=0.015,
        dt=0.0002,
    )
    result = unit.simulate(
        0.02 + 0.01 * np.sin(step * 0.07),
        -0.01 + 0.008 * np.cos(step * 0.11),
        np.sin(np.arange(2 * steps, dtype=np.float64) * 0.17),
        backend="python",
    )
    return result, {
        name: float(result[f"{name}_final"]) for name in ("s1", "s2", "noise1", "noise2")
    }


BATCH = Batch(
    "wong_wang",
    program.SOURCE_PATHS,
    ("s1", "s2", "noise1", "noise2", "r1", "r2"),
    _simulate,
    PARITY_ATOL,
)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with every lane that the checkout or its compilers can give."""
    return benchmark_host(tmp_path_factory.mktemp("wong_wang"), "wong_wang")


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

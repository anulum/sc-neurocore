# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — benchmark programs that refuse a measurement nobody may compare
"""The benchmark programs measure on one processor and with every lane, or say what is wrong and write nothing."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.benchmark_program import BenchmarkHost, benchmark_host

PROGRAMS = (
    "mcculloch_pitts",
    "poisson",
    "theta",
    "quadratic_if",
    "dpi_neuron",
    "lapicque",
    "coba_lif",
    "perfect_integrator",
    "escape_rate",
    "expif",
    "adex",
    "chialvo_map",
    "iqif",
)


@pytest.fixture(scope="module", params=PROGRAMS)
def bare(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BenchmarkHost:
    """Lay out a host with one of the programs and without any accelerated lane."""
    root: Path = tmp_path_factory.mktemp(request.param)
    return benchmark_host(root, request.param, without=("rust", "julia", "go", "mojo"))


def test_a_program_that_is_not_bound_to_one_processor_refuses(bare: BenchmarkHost) -> None:
    """The refusal names the processors, ends with code 2 and leaves no report."""
    run = bare.run(pinned=False)
    processors = sorted(os.sched_getaffinity(0))
    assert run.output == f"Refusing unpinned benchmark; affinity is {processors}\n"
    assert (run.returncode, run.errors, run.report) == (2, "", None)


@pytest.mark.parametrize("pinned", [True, False])
def test_a_program_without_its_lanes_refuses_and_names_them(
    bare: BenchmarkHost, pinned: bool
) -> None:
    """With the flag for an unbound program the lanes are still required."""
    run = bare.run(*([] if pinned else ["--allow-unpinned"]), pinned=pinned)
    assert run.output == "Missing required backend(s): rust, julia, go, mojo\n"
    assert (run.returncode, run.errors, run.report) == (2, "", None)

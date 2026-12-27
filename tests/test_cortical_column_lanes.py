# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the lanes of the cortical column on hosts that have and lack them

"""Every lane carries the same spikes, and a host without a lane says why.

The reference of the lanes is the column without stacked matrices: with one delay group it is the
same network with the same random draws, and it multiplies each pair of populations on its own.
"""

from __future__ import annotations

import pickle
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from sc_neurocore.network import _cortical_column_backends as lanes
from sc_neurocore.network.cortical_column import (
    BG_RATE,
    POPULATIONS,
    CorticalColumn,
)
from tests.bare_host import BareHost
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane
from tests.studio_linked_installation import linked_installation
from tests.studio_reduced_interpreter import reduced_interpreter

#: Step in milliseconds.
DT = 0.1
#: Steps in which a column of 1544 cells has some 1800 spikes, most of which arrive again.
STEPS = 120
LANES = ("python", "rust", "go", "mojo", "julia")
FOLDERS = {"go": "go/cortical_column", "mojo": "mojo/kernels", "julia": "julia/network"}


def _column(*, backend: str, stacked: bool, bins: int, drive: float = BG_RATE) -> CorticalColumn:
    """Build a small column whose synapses are drawn from one seed."""
    return CorticalColumn(
        scale=0.02,
        bg_rate=drive,
        scale_correction=False,
        n_delay_bins=bins,
        use_block_csr=stacked,
        seed=42,
        backend=backend,
    )


def _need(lane: str) -> None:
    """Skip a lane that this host does not have, unless the run requires it."""
    if lane == "rust":
        require_engine()
    if lane == "julia":
        require_julia()
    require_native_lane(lanes, lane, subject="the cortical column")


@pytest.mark.parametrize("lane", LANES)
def test_stacked_matrices_carry_the_spikes_of_the_pairs(lane: str) -> None:
    """With one delay group a stacked column runs as the column that multiplies pair by pair."""
    _need(lane)
    pairs = _column(backend="python", stacked=False, bins=1)
    stacked = _column(backend=lane, stacked=True, bins=1)
    assert (pairs.active_backend, stacked.active_backend) == ("python", lane)
    spikes = 0
    for _ in range(STEPS):
        expected, answer = pairs.step(DT), stacked.step(DT)
        for name in POPULATIONS:
            np.testing.assert_array_equal(answer[name], expected[name])
            # The pairs count in single precision, and a current has some thousand pA.
            np.testing.assert_allclose(stacked.i_syn[name], pairs.i_syn[name], rtol=2e-6, atol=1e-3)
            spikes += int(expected[name].sum())
    assert spikes > 100


@pytest.mark.parametrize("lane", LANES[1:])
def test_a_native_lane_agrees_with_scipy_on_five_delay_groups(lane: str) -> None:
    """The matrices of ten delay groups are added in one call as SciPy adds them one by one."""
    _need(lane)
    reference = _column(backend="python", stacked=True, bins=5)
    native = _column(backend=lane, stacked=True, bins=5)
    for _ in range(STEPS):
        expected, answer = reference.step(DT), native.step(DT)
        for name in POPULATIONS:
            np.testing.assert_array_equal(answer[name], expected[name])
            np.testing.assert_allclose(
                native.i_syn[name], reference.i_syn[name], rtol=1e-12, atol=1e-9
            )


def test_a_running_column_goes_on_after_it_was_stored() -> None:
    """A column with stacked matrices is pickled with the spikes that are still on their way."""
    column = _column(backend="auto", stacked=True, bins=5)
    column.simulate(3.0, DT)
    copy = pickle.loads(pickle.dumps(column))
    assert copy.active_backend == column.active_backend
    expected, answer = column.simulate(5.0, DT), copy.simulate(5.0, DT)
    assert sum(int(raster.sum()) for raster in expected.values()) > 100
    for name in POPULATIONS:
        np.testing.assert_array_equal(answer[name], expected[name])


@pytest.mark.parametrize("options", [{}, {"use_block_csr": True, "delay_distribution": False}])
def test_a_native_backend_without_stacked_matrices_is_named(options: dict[str, bool]) -> None:
    """The column says that SciPy computes it although another backend was asked for."""
    require_engine()
    settings: dict[str, Any] = {"scale": 0.02, "scale_correction": False, "seed": 42, **options}
    with pytest.warns(RuntimeWarning, match="backend='rust' multiplies stacked delay matrices"):
        column = CorticalColumn(backend="rust", **settings)
    assert (column.backend, column.active_backend) == ("rust", "python")
    assert CorticalColumn(**settings).active_backend == "python"


#: Build one column for each backend named, let it run and report what it says or computes.
_REPORT = """
import json
import sys

from sc_neurocore.network.cortical_column import CorticalColumn

answers = {}
for backend in sys.argv[1:]:
    try:
        column = CorticalColumn(
            scale=0.02, scale_correction=False, use_block_csr=True, seed=42, backend=backend
        )
    except Exception as error:
        answers[backend] = f"{type(error).__name__}: {error}"
    else:
        rasters = column.simulate(12.0)
        spikes = {name: int(raster.sum()) for name, raster in rasters.items()}
        answers[backend] = [column.active_backend, spikes]
print(json.dumps(answers))
"""


@pytest.fixture(scope="module")
def bare(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out a host without the engine, Julia and the libraries of the column."""
    root = tmp_path_factory.mktemp("column")
    source = linked_installation(
        root / "installed",
        real_files=["network/_cortical_column_backends.py"],
        withheld=[
            "accel/go/cortical_column/libcortical_column.so",
            "accel/go/cortical_column/libcortical_column.h",
            "accel/mojo/kernels/libcortical_column.so",
        ],
    )
    interpreter = reduced_interpreter(
        root / "environment", withheld=["sc-neurocore-engine", "juliacall"]
    )
    return BareHost("cortical_column", source, interpreter, FOLDERS)


@contextmanager
def _empty_afterwards(host: BareHost, *compiled: str) -> Iterator[None]:
    """Remove the libraries that the block builds."""
    try:
        yield
    finally:
        for lane in compiled:
            (host.folder(lane) / "libcortical_column.so").unlink(missing_ok=True)


def test_a_host_without_native_lanes_says_why_and_computes_with_scipy(bare: BareHost) -> None:
    """Each named backend is refused with its own reason, and the automatic one is SciPy."""
    answers = bare.run(_REPORT, "rust", "go", "mojo", "julia", "auto", "python")
    assert answers["auto"] == answers["python"]
    assert answers["python"][0] == "python"
    start = "RuntimeError: {} product for the cortical column is unavailable. "
    rust = start.format("Rust")
    assert answers["rust"] == f"{rust}No module named 'sc_neurocore_engine'"
    assert answers["julia"].startswith(start.format("Julia") + "The Julia backend needs juliacall")
    for lane in ("go", "mojo"):
        bare.expect_the_command(lane, answers[lane].removeprefix(start.format(lane.capitalize())))


def test_libraries_built_as_the_refusals_say_are_taken_in_their_order(bare: BareHost) -> None:
    """The automatic choice finds a library that was built later, Mojo before Go before SciPy."""
    for lane in ("go", "mojo"):
        if shutil.which(lane) is None:
            pytest.skip(f"the {lane} command is not installed")
    if refusal_for_host() is not None:
        pytest.skip("this processor does not run the Mojo libraries")
    refusals = bare.run(_REPORT, "go", "mojo", "python")
    scipy = refusals["python"][1]
    assert sum(scipy.values()) > 1000
    with _empty_afterwards(bare, "go", "mojo"):
        for lane in ("go", "mojo"):
            bare.build(lane, refusals[lane])
            assert bare.run(_REPORT, lane, "auto") == {lane: [lane, scipy], "auto": [lane, scipy]}


def test_an_engine_without_the_product_is_no_rust_lane(bare: BareHost) -> None:
    """A module of the engine's name that lacks the function is refused by its own reason."""
    engine = bare.source / "sc_neurocore_engine.py"
    engine.write_text('"""A module that is not the engine."""\n', encoding="utf-8")
    try:
        answers = bare.run(_REPORT, "rust", "auto")
    finally:
        engine.unlink()
    assert answers["rust"].endswith(
        "is unavailable. The installed engine has no product for stacked matrices"
    )
    assert answers["auto"][0] == "python"

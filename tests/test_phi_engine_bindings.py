# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The integrated information of the compiled engine

"""``py_phi_star`` of the installed engine: its values, its shapes and its refusals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.phi_estimation import phi_star
from tests.engine_requirement import require_engine

engine = require_engine()

Array = np.ndarray[Any, Any]


def _correlated(n_channels: int = 3) -> Array:
    """Return channels of unit noise that share a slow drive."""
    rng = np.random.default_rng(7)
    shared = np.convolve(rng.normal(size=204), np.ones(5) / 2.0, "valid")
    return shared * np.linspace(0.5, 1.5, n_channels)[:, None] + rng.normal(size=(n_channels, 200))


def test_the_function_keeps_its_name_and_signature() -> None:
    """The engine exports one function with the arguments ``data`` and ``tau``."""
    assert engine.py_phi_star.__name__ == "py_phi_star"
    assert engine.py_phi_star.__text_signature__ == "(data, tau)"
    assert "py_phi_star" in engine.__all__


@pytest.mark.parametrize("tau", [1, 2, 5])
@pytest.mark.parametrize("n_channels", [2, 3, 6])
def test_the_values_are_those_of_numpy(n_channels: int, tau: int) -> None:
    """The direct call and the dispatcher give the NumPy value and leave the data as they are."""
    data = _correlated(n_channels)
    original = data.copy()
    direct = engine.py_phi_star(data, tau)
    assert direct == pytest.approx(phi_star(data, tau, "python"), rel=1e-8, abs=1e-12)
    assert phi_star(data, tau, "rust") == phi_star(data, tau) == direct
    np.testing.assert_array_equal(data, original)


def test_systems_without_a_past_or_a_change_give_zero() -> None:
    """One channel, no channel, too few steps and a constant channel give 0."""
    constant = np.vstack([_correlated(), np.ones(200)])
    for data in (_correlated()[:1], np.empty((0, 3)), _correlated()[:, :2], constant):
        assert engine.py_phi_star(np.ascontiguousarray(data), 1) == 0.0


@pytest.mark.parametrize("order", ["strided", "fortran"])
def test_arrays_with_gaps_are_refused(order: str) -> None:
    """The engine takes C-contiguous arrays only."""
    data = np.arange(24, dtype=np.float64).reshape(4, 6)
    with pytest.raises(ValueError, match=r"^py_phi_star requires C-contiguous array input$"):
        engine.py_phi_star(data[:, ::2] if order == "strided" else np.asfortranarray(data), 1)


def test_other_types_and_shapes_are_refused() -> None:
    """Single precision, one dimension and lags that are no counts raise the errors of Python."""
    for data in (np.zeros((2, 6), dtype=np.float32), np.zeros(6)):
        with pytest.raises(TypeError, match=r"^'ndarray' object is not an instance of 'ndarray'"):
            engine.py_phi_star(data, 1)
    with pytest.raises(OverflowError, match="negative int"):
        engine.py_phi_star(_correlated(), -1)
    with pytest.raises(TypeError, match="'float' object"):
        engine.py_phi_star(_correlated(), 1.5)


def test_unusable_data_are_refused_as_in_python() -> None:
    """The engine and Python refuse the same data with the same message."""
    data = _correlated()
    endless = data.copy()
    endless[1, 4] = np.nan
    row = np.random.default_rng(6).integers(-3, 4, 64) * 2.0**30
    cases = ((data, 0), (endless, 1), (np.tile(data, (11, 1)), 1), (0.01 * data, 1))
    for unusable, tau in (*cases, (np.vstack([row, row]), 1)):
        with pytest.raises(ValueError) as python:
            phi_star(unusable, tau, "python")
        with pytest.raises(ValueError) as rust:
            engine.py_phi_star(unusable, tau)
        assert str(rust.value) == str(python.value)

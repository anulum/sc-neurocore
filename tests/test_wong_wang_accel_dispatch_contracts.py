# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wong-Wang dispatcher failure contracts

"""Validate measured-order selection, inputs, results, and atomic failures."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel import wong_wang as dispatch


def _valid_result(steps: int = 2) -> dict[str, object]:
    """Build one internally consistent backend mapping."""
    states = {
        "s1": np.linspace(0.1, 0.2, steps),
        "s2": np.linspace(0.1, 0.15, steps),
        "noise1": np.linspace(0.0, 0.01, steps),
        "noise2": np.linspace(0.0, -0.01, steps),
        "r1": np.linspace(2.0, 3.0, steps),
        "r2": np.linspace(1.0, 1.5, steps),
    }
    return {
        **states,
        "s1_final": 0.1 if steps == 0 else float(states["s1"][-1]),
        "s2_final": 0.1 if steps == 0 else float(states["s2"][-1]),
        "noise1_final": 0.0 if steps == 0 else float(states["noise1"][-1]),
        "noise2_final": 0.0 if steps == 0 else float(states["noise2"][-1]),
    }


def test_normaliser_accepts_complete_consistent_mapping() -> None:
    """Return contiguous typed traces only after all checks pass."""
    result = dispatch.normalise_result(_valid_result(), n_steps=2, initial=(0.1, 0.1, 0.0, 0.0))
    assert set(result) == {
        "s1",
        "s2",
        "noise1",
        "noise2",
        "r1",
        "r2",
        "s1_final",
        "s2_final",
        "noise1_final",
        "noise2_final",
    }
    for key in ("s1", "s2", "noise1", "noise2", "r1", "r2"):
        trace = result[key]
        assert isinstance(trace, np.ndarray)
        assert trace.flags.c_contiguous


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda result: result.pop("r2"), "invalid r2 trace"),
        (lambda result: result.__setitem__("s1", [[0.1], [0.2]]), "malformed s1 trace"),
        (lambda result: result.__setitem__("s2", [0.1]), "malformed s2 trace"),
        (lambda result: result.__setitem__("noise1", [0.0, np.nan]), "non-finite noise1"),
        (lambda result: result.__setitem__("s1", [0.1, 1.2]), "out-of-range s1"),
        (lambda result: result.__setitem__("r1", [2.0, -1.0]), "negative r1"),
        (lambda result: result.__setitem__("s2_final", object()), "invalid s2_final"),
        (lambda result: result.__setitem__("s1_final", 0.5), "s1_final disagrees"),
        (lambda result: result.__setitem__("noise2_final", np.inf), "non-finite noise2_final"),
    ),
)
def test_normaliser_rejects_malformed_results(
    mutation: Any,
    message: str,
) -> None:
    """Reject every externally observable shape and physics invariant."""
    result = _valid_result()
    mutation(result)
    with pytest.raises(FloatingPointError, match=message):
        dispatch.normalise_result(result, n_steps=2, initial=(0.1, 0.1, 0.0, 0.0))


@pytest.mark.parametrize(
    ("stim1", "stim2", "xi", "message"),
    (
        ([[0.0]], [0.0], [0.0, 0.0], "stim1 must be one-dimensional"),
        ([0.0], [[0.0]], [0.0, 0.0], "stim2 must be one-dimensional"),
        ([0.0], [0.0], [[0.0, 0.0]], "xi must be one-dimensional"),
        ([0.0, 0.0], [0.0], [0.0] * 4, "length mismatch"),
        ([0.0], [0.0], [0.0], "xi length"),
        ([np.nan], [0.0], [0.0, 0.0], "finite"),
    ),
)
def test_dispatcher_rejects_invalid_input_arrays(
    stim1: npt.ArrayLike,
    stim2: npt.ArrayLike,
    xi: npt.ArrayLike,
    message: str,
) -> None:
    """Fail before any runtime is selected or called."""
    with pytest.raises(ValueError, match=message):
        dispatch.simulate_wong_wang(stim1=stim1, stim2=stim2, xi=xi, backend="python")


def test_python_is_always_available_and_an_unknown_name_never() -> None:
    """The floor needs nothing but this package."""
    assert dispatch.backend_available("python")
    assert not dispatch.backend_available("cuda")


def test_unknown_backend_is_rejected() -> None:
    """Keep the backend name surface closed."""
    with pytest.raises(ValueError, match="unknown Wong-Wang backend"):
        dispatch.simulate_wong_wang(stim1=[], stim2=[], xi=[], backend="cuda")

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's GPFA against the Python functions

"""``py_gpfa``, ``py_gpfa_em`` and ``py_gpfa_transform`` against the Python functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import gpfa, gpfa_transform
from sc_neurocore.analysis.spike_stats.gpfa import gpfa_em, gpfa_pca_init
from tests.engine_requirement import require_engine

engine = require_engine()

Array = np.ndarray[Any, Any]


def _trains(n_neurons: int = 5, steps: int = 600) -> list[Array]:
    """Return trains of slightly different lengths whose rates rise and fall together."""
    rng = np.random.default_rng(4)
    drive = np.sin(np.arange(steps + n_neurons) / 40.0)
    weights = np.linspace(-0.2, 0.2, n_neurons)
    return [
        (rng.random(steps + i) < 0.25 + w * drive[: steps + i]).astype(np.int32)
        for i, w in enumerate(weights)
    ]


@pytest.mark.parametrize(("bin_ms", "dt"), [(20.0, 0.001), (2.5, 0.0002), (0.3, 0.0001)])
def test_a_fit_has_the_values_of_python(bin_ms: float, dt: float) -> None:
    """The same trains give the same parameters, trajectories and timescales."""
    trains = [train[: 30 * round(bin_ms / dt / 1000)] for train in _trains()]
    got = engine.py_gpfa(trains, 2, bin_ms, dt, 6, 1e-6)
    python = gpfa(trains, 2, bin_ms, dt, 6, 1e-6, backend="python")
    assert (got["n_neurons"], got["n_latents"], got["n_bins"]) == (5, 2, 30)
    for key in ("trajectories", "C", "d", "tau", "log_likelihoods"):
        expected = np.ravel(python[key])
        np.testing.assert_allclose(got[key], expected, rtol=1e-6, atol=1e-7, err_msg=key)
    np.testing.assert_allclose(got["R"], np.diag(python["R"]), rtol=1e-6)


def test_the_iterations_have_the_values_of_python() -> None:
    """Start values with an offset far from the mean give the same joint solution."""
    y = np.random.default_rng(5).poisson(2.0, (4, 25)).astype(np.float64)
    c0, d0, r0, tau = gpfa_pca_init(y, 2, 1.0)
    x, c, d, r, values = gpfa_em(y, c0, d0 + 1.0, r0, tau, 5, 0.0)
    got = engine.py_gpfa_em(y.ravel(), 4, 25, c0.ravel(), d0 + 1.0, np.diag(r0), tau, 2, 5, 0.0)
    expected: list[Any] = [x.ravel(), c.ravel(), d, np.diag(r), values]
    for one, other in zip(got, expected, strict=True):
        np.testing.assert_allclose(one, other, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("short", range(5))
def test_the_iterations_refuse_arrays_of_other_sizes(short: int) -> None:
    """One value less in any array is named, not read past its end."""
    arrays = [np.ones(size) for size in (12, 6, 3, 3, 2)]
    arrays[short] = arrays[short][1:]
    y, c0, d0, noise, tau = arrays
    with pytest.raises(ValueError, match="do not fit 3 neurons, 4 bins and 2 latents"):
        engine.py_gpfa_em(y, 3, 4, c0, d0, noise, tau, 2, 5, 0.0)


@pytest.mark.parametrize("sizes", [(0, 4, 2), (3, 0, 2), (3, 4, 0)])
def test_the_iterations_refuse_a_size_of_zero(sizes: tuple[int, int, int]) -> None:
    """Without neurons, bins or latents there is nothing to fit."""
    neurons, bins, latents = sizes
    shapes = (neurons * bins, neurons * latents, neurons, neurons, latents)
    y, c0, d0, noise, tau = (np.ones(size) for size in shapes)
    with pytest.raises(ValueError, match="must be at least 1, got"):
        engine.py_gpfa_em(y, neurons, bins, c0, d0, noise, tau, latents, 5, 0.0)


@pytest.mark.parametrize("bin_ms", [5.0, 20.0, 40.0])
def test_a_projection_has_the_values_of_python(bin_ms: float) -> None:
    """The timescales of a fit are times, whatever the width of the bins."""
    trains = _trains()
    fitted = gpfa(trains, 2, 20.0, max_iter=5, backend="python")
    c, noise = np.ravel(fitted["C"]), np.diag(fitted["R"])
    got = engine.py_gpfa_transform(trains, c, fitted["d"], noise, fitted["tau"], 2, bin_ms)
    expected = gpfa_transform(trains, fitted, bin_ms)
    np.testing.assert_allclose(got, expected.ravel(), rtol=1e-6, atol=1e-7)


def test_no_trains_give_nothing_and_the_seed_has_no_effect() -> None:
    """An empty list gives empty arrays, and two seeds give one result."""
    assert engine.py_gpfa([])["trajectories"].size == 0
    none = np.empty(0)
    assert engine.py_gpfa_transform([], none, none, none, none, 0).size == 0
    fits = [engine.py_gpfa(_trains(), max_iter=2, seed=seed) for seed in (1, 2)]
    np.testing.assert_array_equal(fits[0]["trajectories"], fits[1]["trajectories"])


def test_unusable_arguments_are_refused() -> None:
    """A step of zero has the message of Python; parameters of other trains are refused."""
    trains = _trains()
    for fit in (engine.py_gpfa, gpfa):
        with pytest.raises(ValueError, match=r"^cannot count steps of 0.0 in 20.0: "):
            fit(trains, dt=0.0)
    with pytest.raises(ValueError, match="do not fit 5 trains and 1 latents"):
        engine.py_gpfa_transform(trains, np.ones(3), np.ones(3), np.ones(3), np.ones(1), 1)

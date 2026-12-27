# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine's point process measures against the Python functions

"""Intensity, hazard, survivor function and renewal density of the engine against Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()


def _train(steps: int, probability: float) -> np.ndarray[Any, Any]:
    """Draw a train with independent spikes, always the same one for the same arguments."""
    rng = np.random.default_rng(steps)
    return (rng.random(steps) < probability).astype(np.int32)


def _train_of(intervals: list[int]) -> np.ndarray[Any, Any]:
    """Return a train that starts and ends with a spike and has these intervals in steps."""
    train = np.zeros(sum(intervals) + 1, dtype=np.int32)
    train[np.cumsum([0, *intervals])] = 1
    return train


@pytest.mark.parametrize("steps", [0, 1, 2, 60, 3000])
@pytest.mark.parametrize(
    ("dt", "window_ms"), [(0.001, 50.0), (0.0001, 0.3), (0.002, 1.0), (0.001, 0.0)]
)
def test_the_intensity_has_the_values_of_python(steps: int, dt: float, window_ms: float) -> None:
    """Every window gives the same values, NaN for the first step and nothing for no step."""
    train = _train(steps, 0.1)
    got = engine.py_conditional_intensity(train, dt, window_ms)
    python = spike_stats.conditional_intensity(train, dt, window_ms)
    np.testing.assert_allclose(got, python, rtol=1e-13)


@pytest.mark.parametrize(
    "name", ["isi_hazard_function", "isi_survivor_function", "renewal_density"]
)
@pytest.mark.parametrize("bins", [1, 4, 30, 1000])
@pytest.mark.parametrize("dt", [0.001, 0.0003, 2.0])
def test_the_curves_have_the_values_of_python(name: str, bins: int, dt: float) -> None:
    """Dense, sparse, regular and nearly silent trains give the same curves and centres."""
    measure = getattr(engine, f"py_{name}")
    reference = getattr(spike_stats, name)
    trains = [
        _train(4000, 0.05),
        _train(500, 0.6),
        _train_of([25] * 40),
        _train_of([4, 1, 6, 3, 2, 5]),
        _train_of([1, 2, 3, 4]),
        _train_of([7]),
        np.zeros(50, dtype=np.int32),
        np.zeros(0, dtype=np.int32),
    ]
    for train in trains:
        got, python = measure(train, dt, bins), reference(train, dt, bins)
        for one, other in zip(got, python, strict=True):
            np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-15)


def test_the_defaults_are_those_of_python() -> None:
    """Without further arguments each function uses the same step, window and number of bins."""
    train = _train(2000, 0.04)
    intensity = spike_stats.conditional_intensity(train)
    np.testing.assert_allclose(engine.py_conditional_intensity(train), intensity, rtol=1e-13)
    for name in ("isi_hazard_function", "isi_survivor_function", "renewal_density"):
        got = getattr(engine, f"py_{name}")(train)
        python = getattr(spike_stats, name)(train)
        for one, other in zip(got, python, strict=True):
            np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("name", ["isi_hazard_function", "renewal_density"])
@pytest.mark.parametrize(("dt", "bins"), [(0.0, 30), (-0.001, 30), (float("nan"), 30), (0.001, 0)])
def test_a_useless_step_or_number_of_bins_is_refused(name: str, dt: float, bins: int) -> None:
    """Both languages refuse a step that is not above zero and less than one bin."""
    train = _train_of([1, 2, 3, 4, 5])
    for function in (getattr(engine, f"py_{name}"), getattr(spike_stats, name)):
        with pytest.raises(ValueError, match="^dt must be above 0 and bins at least 1"):
            function(train, dt, bins)


def test_other_unusable_input_is_refused() -> None:
    """A window and a step need a length, a survivor function a finite step and a train one block."""
    train = _train(100, 0.3)
    for dt, window_ms in [(0.0, 50.0), (0.001, -1.0), (float("nan"), 50.0)]:
        for intensity in (engine.py_conditional_intensity, spike_stats.conditional_intensity):
            with pytest.raises(ValueError, match="^cannot count steps of"):
                intensity(train, dt, window_ms)
    for dt in (-0.001, float("inf")):
        for survivor in (engine.py_isi_survivor_function, spike_stats.isi_survivor_function):
            with pytest.raises(ValueError, match="^dt must be a finite non-negative real number"):
                survivor(train, dt)
    for name in ("isi_hazard_function", "isi_survivor_function", "renewal_density"):
        with pytest.raises(ValueError, match="^binary_train must be contiguous"):
            getattr(engine, f"py_{name}")(train[::2])
    with pytest.raises(ValueError, match="^binary_train must be contiguous"):
        engine.py_conditional_intensity(train[::2])

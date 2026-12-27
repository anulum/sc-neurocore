# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stimulus functions of the engine against Python

"""Spike-triggered stimuli, spatial information, place fields and tuning of the engine against Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()

BY_VALUE = ["spatial_information", "place_field_detection", "tuning_curve"]
BEFORE_SPIKES = ["spike_triggered_average", "spike_triggered_covariance"]


def _recording(steps: int, scale: float = 1.0) -> tuple[Any, Any]:
    """Return a train and a value at each step that never lies in the middle of its range."""
    rng = np.random.default_rng(steps)
    train = (rng.random(steps) < 0.2).astype(np.int32)
    values = np.where(rng.random(steps) < 0.5, rng.uniform(0, 3, steps), rng.uniform(7, 10, steps))
    return train, scale * values


@pytest.mark.parametrize("name", BEFORE_SPIKES)
@pytest.mark.parametrize("window", [1, 7, 50, 3000])
@pytest.mark.parametrize("steps", [0, 1, 60, 2000])
def test_the_stimulus_before_spikes_is_that_of_python(name: str, window: int, steps: int) -> None:
    """Every length and window gives the same numbers, NaN where there are too few spikes."""
    if window == 3000 and name.endswith("covariance"):
        window = 300
    train, stimulus = _recording(steps)

    got = getattr(engine, f"py_{name}")(stimulus, train, window)

    np.testing.assert_allclose(
        got, getattr(spike_stats, name)(stimulus, train, window), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("name", BY_VALUE)
@pytest.mark.parametrize("bins", [1, 5, 40])
@pytest.mark.parametrize("scale", [1.0, 0.0, 1e9])
@pytest.mark.parametrize("steps", [0, 1, 9, 2000])
def test_rates_by_value_are_those_of_python(name: str, bins: int, scale: float, steps: int) -> None:
    """Bins without a visit, one value for all steps and gaps in the values are answered alike."""
    train, values = _recording(steps, scale)
    values[3::11] = np.nan
    measure, reference = getattr(engine, f"py_{name}"), getattr(spike_stats, name)

    for more in ([bins], [bins, 0.5] if name == "place_field_detection" else [bins, 0.01]):
        got, python = measure(train, values, *more), reference(train, values, *more)
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(python).reshape(np.shape(got)), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        *[
            (name, (np.ones(9), np.ones(9, np.int32), window))
            for name in BEFORE_SPIKES
            for window in (0, -1)
        ],
        *[
            (name, (np.ones(9, np.int32), np.ones(9), bins))
            for name in BY_VALUE
            for bins in (0, -1)
        ],
        *[
            (name, (np.ones(9, np.int32), np.ones(9), 5, *more))
            for name, more in (
                ("spatial_information", (0.0,)),
                ("place_field_detection", (2.0, -0.001)),
                ("tuning_curve", (float("inf"),)),
            )
        ],
    ],
)
def test_both_refuse_with_the_same_words(name: str, arguments: tuple[Any, ...]) -> None:
    """No window, no bins and no step length are refused with the parameter and its value."""
    with pytest.raises(ValueError, match="must be") as python:
        getattr(spike_stats, name)(*arguments)
    with pytest.raises(ValueError, match="must be") as rust:
        getattr(engine, f"py_{name}")(*arguments)
    assert str(rust.value).removesuffix(".0") == str(python.value).removesuffix(".0")


def test_a_covariance_beyond_the_memory_is_refused() -> None:
    """A window of a million million steps raises an error and does not end the process."""
    with pytest.raises(ValueError, match="does not fit into memory"):
        engine.py_spike_triggered_covariance(np.ones(9), np.ones(9, np.int32), 10**12)


@pytest.mark.parametrize("name", [*BEFORE_SPIKES, *BY_VALUE])
def test_every_second_step_of_an_array_is_refused(name: str) -> None:
    """A view with gaps raises an error that names the array, where it ended in a panic before."""
    whole, view = np.ones(9, np.int32), np.ones(18)[::2]
    arguments = (view, whole) if name in BEFORE_SPIKES else (whole, view)

    with pytest.raises(ValueError, match="must be contiguous"):
        getattr(engine, f"py_{name}")(*arguments)

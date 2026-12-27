# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike times, intervals, rate, counts and spectrum of the engine

"""Spike times, intervals, rate, counts and power spectrum of the engine against Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.engine_requirement import require_engine

engine = require_engine()

TIMED = ["spike_times", "isi", "firing_rate", "power_spectrum"]


def _train(steps: int) -> np.ndarray[Any, Any]:
    """Draw a train with independent spikes, always the same one for the same length."""
    return (np.random.default_rng(steps).random(steps) < 0.3).astype(np.int32)


@pytest.mark.parametrize("name", TIMED)
@pytest.mark.parametrize("dt", [0.001, 0.0003, 2.0])
@pytest.mark.parametrize("steps", [0, 1, 2, 9, 1000])
def test_timed_functions_have_the_values_of_python(name: str, dt: float, steps: int) -> None:
    """Trains without steps, without spikes and long ones give the same numbers."""
    for train in (_train(steps), np.zeros(steps, np.int32)):
        got = getattr(engine, f"py_{name}")(train, dt)
        python = getattr(spike_stats, name)(train, dt)
        np.testing.assert_allclose(np.asarray(got), np.asarray(python), rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("steps", [0, 1, 7, 10, 1003])
def test_counts_have_the_values_of_python(steps: int) -> None:
    """The total and the counts of bins shorter and longer than the train are equal."""
    train = _train(steps)

    assert engine.py_spike_count(train) == spike_stats.spike_count(train)
    for size in (1, 3, 10, 2000):
        np.testing.assert_array_equal(
            engine.py_bin_spike_train(train, size), spike_stats.bin_spike_train(train, size)
        )


@pytest.mark.parametrize("name", TIMED)
@pytest.mark.parametrize("dt", [-0.001, float("nan"), float("inf")])
def test_a_step_length_without_a_meaning_is_refused(name: str, dt: float) -> None:
    """The engine refuses a negative and an endless step with the words of Python."""
    with pytest.raises(ValueError, match="dt must be a finite") as python:
        getattr(spike_stats, name)(_train(9), dt)
    with pytest.raises(ValueError, match="dt must be a finite") as rust:
        getattr(engine, f"py_{name}")(_train(9), dt)
    assert str(rust.value).lower() == str(python.value).lower()


def test_a_spectrum_needs_a_step_and_a_bin_needs_steps() -> None:
    """A step of no length has no frequencies, and a bin of no steps ended in a panic before."""
    with pytest.raises(ValueError, match="dt must be a finite positive real number, got 0"):
        engine.py_power_spectrum(_train(9), 0.0)
    for size in (0, -3):
        with pytest.raises(ValueError, match=f"bin_size must be a positive integer, got {size}"):
            engine.py_bin_spike_train(_train(9), size)


@pytest.mark.parametrize("name", [*TIMED, "spike_count", "bin_spike_train"])
def test_every_second_step_of_a_train_is_refused(name: str) -> None:
    """A view with gaps raises an error that names the array, where it ended in a panic before."""
    with pytest.raises(ValueError, match="binary_train must be contiguous"):
        getattr(engine, f"py_{name}")(_train(18)[::2])

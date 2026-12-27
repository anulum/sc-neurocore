# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the autocorrelation time

"""The autocorrelation time of a square wave against its closed form."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import autocorrelation_time


def _square_wave(half: int, steps: int) -> np.ndarray[Any, Any]:
    """Return a train that spikes for ``half`` steps and is silent for as many, over and over."""
    return np.tile(np.repeat([1, 0], half), steps // (2 * half))


@pytest.mark.parametrize(
    ("max_lag_ms", "lags"), [(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 3), (1000.0, 3)]
)
def test_it_sums_up_to_the_longest_lag_or_the_first_negative_value(
    max_lag_ms: float, lags: int
) -> None:
    """For lags k up to 7 a wave of 7 and 7 steps in 210 has r(k) = 1 - 2 k / 7 + k / 210."""
    wanted = sum(1 - 2 * k / 7 + k / 210 for k in range(1, lags + 1)) / 1000
    result = autocorrelation_time(_square_wave(7, 210), max_lag_ms=max_lag_ms)
    assert result == pytest.approx(wanted)


def test_the_time_scales_with_the_step() -> None:
    """The same train on steps ten times as short has a tenth of the time."""
    train = _square_wave(7, 210)
    fine = autocorrelation_time(train, dt=1e-4, max_lag_ms=10.0)
    assert fine == pytest.approx(autocorrelation_time(train) / 10)


@pytest.mark.parametrize("value", [0, 1])
def test_a_train_that_does_not_vary_has_no_time(value: int) -> None:
    """Silence and a spike at every step give 0."""
    assert autocorrelation_time(np.full(100, value, dtype=np.uint8)) == 0.0


@pytest.mark.parametrize(("dt", "max_lag_ms"), [(0.0, 5.0), (0.001, -1.0)])
def test_a_lag_needs_steps_and_a_length(dt: float, max_lag_ms: float) -> None:
    """A step of no length and a negative lag are refused."""
    with pytest.raises(ValueError, match="cannot count steps"):
        autocorrelation_time(_square_wave(5, 20), dt=dt, max_lag_ms=max_lag_ms)

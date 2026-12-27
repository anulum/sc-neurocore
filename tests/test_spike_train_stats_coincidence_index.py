# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the correlation index of two trains

"""The number of coincidences relative to chance, by hand and for independent trains."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import coincidence_index


def _train(spikes: list[int], steps: int = 1000) -> np.ndarray[Any, Any]:
    """Return a train with a spike at each of the steps."""
    train = np.zeros(steps, dtype=np.uint8)
    train[spikes] = 1
    return train


def test_it_is_the_ratio_to_the_number_by_chance() -> None:
    """Ten spikes each in 1000 steps meet 10 * 10 * 5 / 1000 = 0.5 times within two steps."""
    regular = list(range(50, 1000, 100))
    train = _train(regular)
    assert coincidence_index(train, train) == pytest.approx(10 / 0.5)
    half = _train([k + 2 if k < 500 else k + 3 for k in regular])
    assert coincidence_index(train, half) == pytest.approx(5 / 0.5)
    assert coincidence_index(half, train) == pytest.approx(5 / 0.5)
    assert coincidence_index(train, _train([k + 3 for k in regular])) == 0.0


def test_pairs_count_and_not_spikes() -> None:
    """One spike beside three of the other train makes three pairs of 1 * 3 * 5 / 1000."""
    index = coincidence_index(_train([500]), _train([498, 500, 502]))
    assert index == pytest.approx(3 / (3 * 5 / 1000))


@pytest.mark.parametrize("rates", [(0.02, 0.02), (0.02, 0.2), (0.2, 0.2)])
@pytest.mark.parametrize("window_ms", [0.0, 1.0, 5.0])
def test_independent_trains_give_one_at_any_rate(
    rates: tuple[float, float], window_ms: float
) -> None:
    """Chance gives 1 for slow and fast trains and for narrow and wide windows."""
    steps, width = 400_000, 2 * window_ms + 1
    draws = np.random.default_rng(41).random((2, steps))
    a, b = (draw < rate for draw, rate in zip(draws, rates, strict=True))
    # Variance of the mean over the steps: of the pairs themselves and of pairs that share a spike.
    shared = width * (rates[0] + rates[1]) + 1
    spread = math.sqrt(shared / (rates[0] * rates[1] * width * steps))
    assert coincidence_index(a, b, delta_ms=window_ms) == pytest.approx(1.0, abs=4 * spread)


def test_the_last_step_of_the_window_counts_at_every_time() -> None:
    """Spikes 2 ms apart coincide within 2 ms wherever they are."""
    values = [coincidence_index(_train([k]), _train([k + 2])) for k in range(900)]
    assert values == pytest.approx([1000 / 5] * 900)


def test_without_spikes_there_is_no_index() -> None:
    """A silent train has no coincidences and none by chance."""
    silent, active = _train([]), _train([5])
    assert math.isnan(coincidence_index(silent, active))
    assert math.isnan(coincidence_index(active, silent))


@pytest.mark.parametrize(("dt", "delta_ms"), [(0.0, 2.0), (0.001, -1.0)])
def test_a_window_needs_steps_and_a_length(dt: float, delta_ms: float) -> None:
    """A step of no length and a negative window are refused."""
    with pytest.raises(ValueError, match="cannot count steps"):
        coincidence_index(_train([5]), _train([5]), dt=dt, delta_ms=delta_ms)

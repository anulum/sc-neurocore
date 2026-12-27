# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the event synchronisation

"""The event synchronisation against its equations, worked out by hand and in a plain loop."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import event_synchronization


def _train(spikes: list[int], steps: int = 400) -> np.ndarray[Any, Any]:
    """Return a train with a spike at each of the steps."""
    train = np.zeros(steps, dtype=np.uint8)
    train[spikes] = 1
    return train


def _by_equations(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], tau: int) -> float:
    """Sum J of equation 2 over all pairs in both directions and divide as in equation 3."""

    def after(own: list[int], other: list[int]) -> float:
        pairs = [(i, j) for i in own for j in other]
        return sum(1.0 if 0 < i - j <= tau else 0.5 if i == j else 0.0 for i, j in pairs)

    a, b = (np.flatnonzero(train).tolist() for train in (x, y))
    return (after(a, b) + after(b, a)) / math.sqrt(len(a) * len(b))


def test_the_last_step_of_the_window_counts_at_every_time() -> None:
    """Spikes 5 ms apart coincide for a tau of 5 ms wherever they are, spikes 6 ms apart never."""
    near = {event_synchronization(_train([k]), _train([k + 5]), tau_ms=5.0) for k in range(300)}
    far = {event_synchronization(_train([k]), _train([k + 6]), tau_ms=5.0) for k in range(300)}
    assert (near, far) == ({1.0}, {0.0})


def test_the_count_is_divided_by_the_geometric_mean() -> None:
    """Two pairs among four and four spikes give 1/2, one among four and one the same."""
    train = _train([10, 50, 90, 130])
    assert event_synchronization(train, _train([12, 90, 200, 300])) == pytest.approx(0.5)
    assert event_synchronization(train, _train([12])) == pytest.approx(0.5)
    assert event_synchronization(train, train) == pytest.approx(1.0)


def test_it_follows_the_equations() -> None:
    """Random trains agree with the double sum of the paper, for a step of 0.1 ms too."""
    rng = np.random.default_rng(31)
    a, b = (rng.random((2, 400)) < 0.08).astype(np.uint8)
    for tau in range(8):
        wanted = _by_equations(a, b, tau)
        assert event_synchronization(a, b, tau_ms=float(tau)) == pytest.approx(wanted)
        assert event_synchronization(a, b, dt=1e-4, tau_ms=tau / 10) == pytest.approx(wanted)


def test_a_window_beyond_half_an_interval_counts_a_spike_twice() -> None:
    """One spike between two of the other train belongs to two pairs: 2 / sqrt(2)."""
    assert event_synchronization(_train([10]), _train([9, 11])) == pytest.approx(math.sqrt(2))


def test_a_silent_train_is_not_synchronous() -> None:
    """Without spikes in one of the trains there is no pair."""
    silent = _train([])
    assert event_synchronization(silent, _train([5])) == 0.0
    assert event_synchronization(_train([5]), silent) == 0.0


@pytest.mark.parametrize(("dt", "tau_ms"), [(0.0, 5.0), (0.001, -1.0)])
def test_a_window_needs_steps_and_a_length(dt: float, tau_ms: float) -> None:
    """A step of no length and a negative tau are refused."""
    with pytest.raises(ValueError, match="cannot count steps"):
        event_synchronization(_train([5]), _train([5]), dt=dt, tau_ms=tau_ms)

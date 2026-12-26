# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Phase-locking proxy of the TCBO demonstration

"""The proxy follows from the mean phase locking of all pairs."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.experiments.tcbo_demo_engine import h1_proxy


def _logistic(locking: float, tau: float = 0.72, beta: float = 8.0) -> float:
    """Return the value that belongs to a mean locking."""
    return float(1.0 / (1.0 + np.exp(-beta * (locking - tau + 0.3))))


def test_fixed_differences_are_full_locking() -> None:
    """Phases that move together are locked, whatever their distance is."""
    history = np.linspace(0.0, 40.0, 500)[:, None] + np.arange(16)
    assert h1_proxy(history) == pytest.approx(_logistic(1.0))


def test_whole_turns_are_no_locking() -> None:
    """Every pair drifts apart by whole turns within the window."""
    turns = 2.0 * np.pi * np.arange(500)[:, None] / 500.0
    assert h1_proxy(turns * np.arange(6)) == pytest.approx(_logistic(0.0))


def test_the_mean_is_that_of_all_pairs() -> None:
    """Three of four oscillators are locked, which makes three locked pairs of six."""
    turns = 2.0 * np.pi * np.arange(500)[:, None] / 500.0
    history = turns * np.array([1, 1, 1, 5])
    assert h1_proxy(history) == pytest.approx(_logistic(0.5))
    assert h1_proxy(history, tau_h1=0.5, beta=3.0) == pytest.approx(_logistic(0.5, 0.5, 3.0))


def test_a_drift_counts_by_its_angle() -> None:
    """A pair that drifts by an angle d is locked by sin(d / 2) / (d / 2)."""
    drift = np.linspace(0.0, 5.0, 100_001)
    history = np.column_stack((drift, np.zeros_like(drift)))
    assert h1_proxy(history) == pytest.approx(_logistic(np.sin(2.5) / 2.5), abs=1e-4)


def test_one_oscillator_has_no_pair() -> None:
    """Without a pair there is no locking and no warning."""
    assert h1_proxy(np.zeros((10, 1))) == 0.0


def test_nine_samples_are_too_few() -> None:
    """The value is 0 until there are ten samples."""
    assert h1_proxy(np.zeros((9, 16))) == 0.0
    assert h1_proxy(np.zeros((10, 16))) == pytest.approx(_logistic(1.0))

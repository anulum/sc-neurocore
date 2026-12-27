# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the third-order cumulant

"""The third-order cumulant of a train against a closed form and a plain mean."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import cubic_higher_order


@pytest.mark.parametrize("spikes", [1, 5, 10, 17])
def test_without_lags_it_is_the_third_central_moment(spikes: int) -> None:
    """A train with the share p of spikes has p (1 - p) (1 - 2 p) at the lags (0, 0)."""
    p = spikes / 20
    train = (np.arange(20) < spikes).astype(np.uint8)
    assert cubic_higher_order(train)[0, 0] == pytest.approx(p * (1 - p) * (1 - 2 * p))


def test_it_is_the_mean_of_the_triple_products() -> None:
    """Every pair of lags agrees with the mean over the steps where all three values exist."""
    train = (np.random.default_rng(61).random(40) < 0.3).astype(np.uint8)
    x = [float(value) - float(train.mean()) for value in train]
    result = cubic_higher_order(train, max_lag=6)
    assert result.shape == (6, 6)
    for j in range(6):
        for k in range(6):
            products = [x[t] * x[t + j] * x[t + k] for t in range(40 - max(j, k))]
            assert result[j, k] == pytest.approx(sum(products) / len(products))


def test_lags_beyond_the_train_are_zero() -> None:
    """A train of three steps has values up to a lag of 2 and zeros from 3 on."""
    result = cubic_higher_order(np.array([0, 1, 0], dtype=np.uint8), max_lag=20)
    assert result.shape == (20, 20)
    assert np.all(result[:3, :3] != 0.0)
    assert np.all(result[3:] == 0.0)
    assert np.all(result[:, 3:] == 0.0)


def test_the_length_of_a_step_does_not_matter() -> None:
    """The lags are numbers of steps, whatever a step lasts."""
    train = (np.random.default_rng(67).random(50) < 0.3).astype(np.uint8)
    slow, fast = (cubic_higher_order(train, dt=dt, max_lag=5) for dt in (0.001, 1e-4))
    assert slow.tolist() == fast.tolist()

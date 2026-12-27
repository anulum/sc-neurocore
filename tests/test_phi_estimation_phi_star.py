# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integrated information of a time series

"""``phi_star`` against regressions over all cuts and against systems solved by hand."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.phi_estimation import phi_star

Array = np.ndarray[Any, Any]


def _cuts(data: Array, tau: int) -> tuple[Array, Array]:
    """Return lost information and smaller entropy of every cut (equations 0.34 and 0.53).

    The information of a part is the logarithm of how much a linear regression on its present
    reduces the generalised variance of its past.
    """
    centred = [part - part.mean(axis=1, keepdims=True) for part in (data[:, :-tau], data[:, tau:])]

    def information(part: list[int]) -> float:
        past, present = (block[part].T for block in centred)
        residual = past - present @ np.linalg.lstsq(present, past, rcond=None)[0]
        spread = [np.linalg.slogdet(block.T @ block)[1] for block in (past, residual)]
        return float(spread[0] - spread[1]) / 2

    def entropy(part: list[int]) -> float:
        covariance = np.atleast_2d(np.cov(data[part]))
        return float(np.linalg.slogdet(2 * np.pi * np.e * covariance)[1]) / 2

    channels = list(range(len(data)))
    lost, scale = [], []
    for size in range(1, len(data) // 2 + 1):
        for first in map(list, combinations(channels, size)):
            second = [channel for channel in channels if channel not in first]
            lost.append(information(channels) - information(first) - information(second))
            scale.append(min(entropy(first), entropy(second)))
    return np.array(lost), np.array(scale)


def _network(n_channels: int, seed: int, steps: int = 400) -> Array:
    """Run a linear network with random couplings and noise of another size in each channel."""
    rng = np.random.default_rng(seed)
    coupling = rng.normal(size=(n_channels, n_channels))
    coupling *= 0.8 / np.abs(np.linalg.eigvals(coupling)).max()
    noise = rng.normal(size=(steps, n_channels)) * rng.uniform(1.0, 6.0, n_channels)
    states = np.zeros((steps, n_channels))
    for step in range(1, steps):
        states[step] = coupling @ states[step - 1] + noise[step]
    return states.T


def _pair(seed: int, steps: int = 20_000) -> Array:
    """Return noise and a channel that follows it one step later with the correlation 0.6."""
    source, own = np.random.default_rng(seed).normal(size=(2, steps))
    return np.vstack([source, 0.8 * own + 0.6 * np.roll(source, 1)])


@pytest.mark.parametrize("tau", [1, 3])
@pytest.mark.parametrize("n_channels", [2, 3, 4, 5])
def test_the_weakest_cut_of_all_is_taken(n_channels: int, tau: int) -> None:
    """The result is the loss at the cut with the smallest ratio of loss and entropy."""
    for seed in range(5):
        data = _network(n_channels, seed)
        lost, scale = _cuts(data, tau)
        expected = max(0.0, float(lost[np.argmin(lost / scale)]))
        assert phi_star(data, tau, "python") == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_the_entropy_of_the_parts_decides_between_cuts() -> None:
    """In some networks the cut with the smallest loss is not the weakest one."""
    larger = 0
    for seed in range(20):
        data = _network(4, seed)
        larger += phi_star(data, 1, "python") > 1.001 * _cuts(data, 1)[0].min()
    assert larger > 0


def test_a_channel_that_follows_another_shares_its_information() -> None:
    """The pair has ``-ln(1 - 0.36) / 2``; the standard error is 0.94 * 0.64 / sqrt(20000)."""
    value = phi_star(_pair(1), 1, "python")
    assert value == pytest.approx(-math.log(1 - 0.36) / 2, abs=5 * 0.0043)


@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (2, 0, 1)])
def test_a_channel_of_its_own_can_be_cut_off(order: tuple[int, ...]) -> None:
    """A third channel without couplings leaves nothing to integrate, wherever it stands.

    Four coefficients are estimated at the cut, so twice the number of steps times the result
    follows a chi-square distribution with four degrees of freedom; 50 has a chance of 4e-10.
    """
    alone = np.random.default_rng(2).normal(size=20_000)
    data = np.vstack([_pair(1), alone])[list(order)]
    assert phi_star(data, 1, "python") < 50 / 40_000


def test_two_pairs_come_apart_in_any_order() -> None:
    """Two pairs without a coupling between them give almost nothing, also when interleaved.

    Eight coefficients are estimated at the cut; a chi-square value of 60 has a chance of 5e-10.
    """
    data = np.vstack([_pair(3), _pair(4)])
    for order in ([0, 1, 2, 3], [0, 2, 1, 3], [3, 0, 1, 2]):
        assert phi_star(data[order], 1, "python") < 60 / 40_000


def test_the_order_of_the_channels_does_not_matter() -> None:
    """Every order of the channels of a network gives the same value."""
    data = _network(5, 7)
    expected = phi_star(data, 1, "python")
    for seed in range(4):
        order = np.random.default_rng(seed).permutation(5)
        assert phi_star(data[order], 1, "python") == pytest.approx(expected, rel=1e-9)


def test_parts_that_tell_more_than_the_whole_give_zero() -> None:
    """Two noisy copies of a slow signal hold the same information twice."""
    rng = np.random.default_rng(5)
    slow = np.zeros(5000)
    for step in range(1, slow.size):
        slow[step] = 0.95 * slow[step - 1] + rng.normal()
    data = slow + 0.1 * rng.normal(size=(2, slow.size))
    assert _cuts(data, 1)[0][0] < -0.5
    assert phi_star(data, 1, "python") == 0.0


def test_systems_without_a_past_or_a_change_give_zero() -> None:
    """A single channel, too few steps and a constant channel have nothing to integrate."""
    data = _network(3, 1, steps=40)
    assert phi_star(data[:1]) == 0.0
    assert phi_star(data[:, :6], tau=3) == 0.0
    assert phi_star(np.vstack([data, np.full(40, 2.0)])) == 0.0


def test_two_channels_need_no_scale() -> None:
    """A single cut is not compared with another, so small units do not matter."""
    data = _network(2, 3)
    value = phi_star(data, 1, "python")
    assert phi_star(0.01 * data, 1, "python") == pytest.approx(value, rel=1e-4)


def test_unusable_data_are_refused() -> None:
    """Lags below one, values without a size, too many channels and small units are refused."""
    data = _network(3, 1)
    with pytest.raises(ValueError, match=r"^tau must be a positive integer, got 0$"):
        phi_star(data, tau=0)
    with pytest.raises(ValueError, match="finite numbers"):
        phi_star(np.where(data > 5.0, np.inf, data))
    with pytest.raises(ValueError, match=r"^at most 32 channels .* got 33$"):
        phi_star(np.tile(data, (11, 1)))
    with pytest.raises(ValueError, match="entropy of a part is not above zero"):
        phi_star(0.01 * data, backend="python")
    with pytest.raises(ValueError, match="'cuda' is not available"):
        phi_star(data, backend="cuda")


def test_channels_that_repeat_others_are_refused() -> None:
    """A copy with large values has no positive definite covariance and no finite entropy."""
    row = np.random.default_rng(6).integers(-3, 4, 64) * 2.0**30
    with pytest.raises(ValueError, match="leave out channels that repeat others"):
        phi_star(np.vstack([row, row]), backend="python")

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the joint PSTH

"""The joint PSTH against an example by hand, the plain sum and trials with a known relation."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import joint_psth

#: Counts in bins of two steps: neuron A [2, 0] and [0, 2], neuron B [1, 0] and [1, 1].
NEURON_A = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
NEURON_B = np.array([[1, 0, 0, 0], [0, 1, 1, 0]], dtype=np.uint8)


def test_the_example_by_hand() -> None:
    """The mean of the products [[1, 0], [1, 1]] minus the product of [1, 1] and [1, 1/2]."""
    result = joint_psth(NEURON_A, NEURON_B, bin_size=2)
    assert result == pytest.approx(np.array([[0.0, -0.5], [0.0, 0.5]]))


def test_it_follows_the_definition() -> None:
    """Random trials agree with the mean product minus the product of the means of each pair."""
    rng = np.random.default_rng(43)
    a, b = (rng.random((2, 7, 24)) < 0.4).astype(np.uint8)
    wanted = np.zeros((6, 6))
    for u in range(6):
        for v in range(6):
            pairs = [(x[4 * u : 4 * u + 4].sum(), y[4 * v : 4 * v + 4].sum()) for x, y in zip(a, b)]
            product = sum(int(m) * int(n) for m, n in pairs) / 7
            wanted[u, v] = (
                product - sum(int(m) for m, _ in pairs) * sum(int(n) for _, n in pairs) / 49
            )
    assert joint_psth(a, b, bin_size=4) == pytest.approx(wanted)


def test_a_shared_stimulus_leaves_nothing() -> None:
    """Independent spikes on the same rate profile have no covariance from trial to trial."""
    rng = np.random.default_rng(47)
    trials, rate = 4000, np.array([0.1, 0.8, 0.1, 0.5])
    a, b = (rng.random((2, trials, 4)) < rate).astype(np.uint8)
    # Standard deviation of a covariance of independent counts: the root of the product of variances.
    variance = rate * (1 - rate)
    spread = np.sqrt(np.outer(variance, variance) / trials)
    assert np.all(np.abs(joint_psth(a, b, bin_size=1)) < 4 * spread)


def test_a_neuron_that_follows_another_stands_beside_the_diagonal() -> None:
    """B repeats a spike of A one bin later: covariance 1/4 at (u, u + 1) and 0 elsewhere."""
    rng = np.random.default_rng(53)
    a = (rng.random((4000, 5)) < 0.5).astype(np.uint8)
    b = np.zeros_like(a)
    b[:, 1:] = a[:, :-1]
    # Four standard deviations of the covariance of two independent fair coins, 1/4 / sqrt(4000).
    assert joint_psth(a, b, bin_size=1) == pytest.approx(np.eye(5, k=1) / 4, abs=0.016)


def test_one_trial_has_no_covariance() -> None:
    """A single trial is its own PSTH, so nothing is left to measure."""
    with pytest.raises(ValueError, match="at least two trials"):
        joint_psth(NEURON_A[0], NEURON_B[0])


def test_both_neurons_need_the_same_trials() -> None:
    """Different numbers of trials cannot be paired."""
    with pytest.raises(ValueError, match="same trials"):
        joint_psth(NEURON_A, NEURON_B[:1])

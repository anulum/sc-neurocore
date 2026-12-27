# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for triplet STDP

"""The triplet rule of Pfister and Gerstner (2006) against sums over the spike times."""

from __future__ import annotations

from math import exp

import pytest

from sc_neurocore.synapses.triplet_stdp import TripletSTDP

#: Table 3 of the paper, visual cortex, all-to-all interactions, full model; the two fast time
#: constants are those that the paper keeps for all models.
TABLE_3 = {
    "tau_plus": 16.8,
    "tau_minus": 33.7,
    "tau_x": 101.0,
    "tau_y": 125.0,
    "a2_plus": 5e-10,
    "a3_plus": 6.2e-3,
    "a2_minus": 7e-3,
    "a3_minus": 2.3e-4,
}


def _published_change(pre: list[int], post: list[int]) -> float:
    """Sum equations 3 and 4 of the paper over all spikes (ms); spikes never coincide."""

    def trace(spikes: list[int], now: int, tau: float) -> float:
        return sum(exp(-(now - earlier) / tau) for earlier in spikes if earlier < now)

    p = TABLE_3
    gained = sum(
        trace(pre, now, p["tau_plus"])
        * (p["a2_plus"] + p["a3_plus"] * trace(post, now, p["tau_y"]))
        for now in post
    )
    lost = sum(
        trace(post, now, p["tau_minus"])
        * (p["a2_minus"] + p["a3_minus"] * trace(pre, now, p["tau_x"]))
        for now in pre
    )
    return gained - lost


def _run(pre: list[int], post: list[int]) -> float:
    """Change of the weight of a new synapse after these spikes, in steps of 1 ms."""
    synapse = TripletSTDP()
    for now in range(max(pre + post) + 1):
        synapse.step(pre_spike=now in pre, post_spike=now in post)
    return synapse.weight - 0.5


def test_the_defaults_are_the_published_fit() -> None:
    """Every amplitude and time constant has the value of the paper's table."""
    synapse = TripletSTDP()
    assert {name: getattr(synapse, name) for name in TABLE_3} == TABLE_3


@pytest.mark.parametrize("lag", [10, -10])
@pytest.mark.parametrize("period", [20, 100, 1000])
def test_pairs_change_the_weight_as_published(period: int, lag: int) -> None:
    """Ten pairs at 50, 10 and 1 Hz, with either order of the two spikes."""
    pre = [20 + period * pair for pair in range(10)]
    post = [time + lag for time in pre]
    assert _run(pre, post) == pytest.approx(_published_change(pre, post), rel=1e-9)


@pytest.mark.parametrize(
    ("pre", "post"),
    [([10, 20], [15]), ([15], [10, 20]), ([5, 40, 47], [12, 44, 90])],
    ids=["pre-post-pre", "post-pre-post", "irregular"],
)
def test_triplets_change_the_weight_as_published(pre: list[int], post: list[int]) -> None:
    """Both triplets of the paper and an irregular sequence."""
    assert _run(pre, post) == pytest.approx(_published_change(pre, post), rel=1e-9)


def test_the_rate_of_the_pairs_decides_the_sign() -> None:
    """A postsynaptic spike 10 ms before each presynaptic one weakens at 1 Hz, strengthens at 50."""
    slow = [20 + 1000 * pair for pair in range(10)]
    fast = [20 + 20 * pair for pair in range(10)]
    assert _run(slow, [time - 10 for time in slow]) < -0.05
    assert _run(fast, [time - 10 for time in fast]) > 0.01


def test_the_weight_stays_within_its_bounds() -> None:
    """Strong amplitudes end at the bounds."""
    rising = TripletSTDP(weight=0.99, a2_plus=1.0)
    rising.step(pre_spike=True, post_spike=False)
    assert rising.step(pre_spike=False, post_spike=True) == 1.0
    falling = TripletSTDP(weight=0.01, a2_minus=1.0)
    falling.step(pre_spike=False, post_spike=True)
    assert falling.step(pre_spike=True, post_spike=False) == 0.0


def test_reset_forgets_the_spikes_and_keeps_the_weight() -> None:
    """After a reset an earlier spike has no effect."""
    synapse = TripletSTDP()
    synapse.step(pre_spike=False, post_spike=True)
    learnt = synapse.step(pre_spike=True, post_spike=False)
    assert learnt < 0.5
    synapse.reset()
    assert synapse.step(pre_spike=True, post_spike=True) == learnt

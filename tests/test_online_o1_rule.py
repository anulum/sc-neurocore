# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What one step of the fixed-point learning rule does

"""The rule of ``OnlineO1Synapse.step`` as its documentation states it."""

from __future__ import annotations

import pytest

from sc_neurocore.learning.online_o1 import OnlineO1Config, OnlineO1Synapse

CONFIG = OnlineO1Config(trace_bits=8, reward_bits=8, learning_shift=2, trace_decay_shift=3)


def _after(first: tuple[bool, bool], second: tuple[bool, bool]) -> int:
    """Return the eligibility after two steps without a reward.

    Parameters
    ----------
    first : tuple[bool, bool]
        Presynaptic and postsynaptic spike of the first step.
    second : tuple[bool, bool]
        The same for the second step.

    Returns
    -------
    int
        Eligibility after the second step.
    """
    synapse = OnlineO1Synapse(CONFIG)
    synapse.step(pre_spike=first[0], post_spike=first[1], reward=0)
    return synapse.step(pre_spike=second[0], post_spike=second[1], reward=0).eligibility


def test_the_order_of_two_spikes_gives_the_sign() -> None:
    """Pre before post adds the full trace and post before pre subtracts it, up to the bounds."""
    assert _after((True, False), (False, True)) == CONFIG.max_eligibility
    assert _after((False, True), (True, False)) == CONFIG.min_eligibility


def test_a_pair_in_one_step_counts_as_pre_right_before_post() -> None:
    """A simultaneous pair without a history gives the eligibility of a causal pair."""
    synapse = OnlineO1Synapse(CONFIG)
    together = synapse.step(pre_spike=True, post_spike=True, reward=0)

    assert together.eligibility == min(CONFIG.max_trace, CONFIG.max_eligibility)
    assert together.eligibility > 0


def test_a_trace_stops_below_the_power_of_its_shift() -> None:
    """The traces and the eligibility stay at a small value instead of reaching zero."""
    synapse = OnlineO1Synapse(CONFIG)
    synapse.step(pre_spike=True, post_spike=True, reward=0)
    for _ in range(200):
        settled = synapse.step(pre_spike=False, post_spike=False, reward=0)

    limit = 2**CONFIG.trace_decay_shift
    assert 0 < settled.pre_trace < limit
    assert 0 < settled.post_trace < limit
    assert 0 < settled.eligibility < limit
    assert synapse.step(pre_spike=False, post_spike=False, reward=0) == settled


@pytest.mark.parametrize(("reward", "change"), [(3, 5), (-3, -6)])
def test_the_weight_moves_by_the_shifted_product(reward: int, change: int) -> None:
    """The product of reward and eligibility is shifted right, towards minus infinity."""
    synapse = OnlineO1Synapse(CONFIG, initial_weight=1000)
    synapse.step(pre_spike=True, post_spike=True, reward=0)
    for _ in range(200):
        settled = synapse.step(pre_spike=False, post_spike=False, reward=0)

    assert settled.eligibility == 7
    assert synapse.step(pre_spike=False, post_spike=False, reward=reward).weight == 1000 + change

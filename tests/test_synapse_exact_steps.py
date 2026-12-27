# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the steps of the short-term and the dopamine synapse

"""The short-term plasticity and dopamine synapses follow their equations for every step."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.synapses import DopamineStdpSynapse, ShortTermPlasticitySynapse


@pytest.mark.parametrize("dt", [30.0, 300.0, 5000.0])
def test_resources_and_release_stay_between_zero_and_one(dt: float) -> None:
    """A step above both time constants keeps the state and the current within their range."""
    synapse = ShortTermPlasticitySynapse(u=0.1, u_base=0.1, tau_d=50.0, tau_f=20.0, dt=dt)
    for spike in (True, True, False, True, False, False):
        current = synapse.step(spike)
        assert 0.0 <= synapse.x <= 1.0
        assert 0.0 <= synapse.u <= 1.0
        assert 0.0 <= current <= 1.0


def test_recovery_follows_the_closed_form() -> None:
    """After a spike the resources and the release return exponentially to their rest values."""
    synapse = ShortTermPlasticitySynapse(u=0.5, u_base=0.5, tau_d=200.0, tau_f=20.0, dt=8.0)
    synapse.step(True)
    x, u = synapse.x, synapse.u
    assert u == pytest.approx(0.75)
    assert x == pytest.approx(0.25)
    for _ in range(5):
        synapse.step(False)
    assert synapse.x == pytest.approx(1.0 - (1.0 - x) * math.exp(-40.0 / 200.0), rel=1e-12)
    assert synapse.u == pytest.approx(0.5 + (u - 0.5) * math.exp(-40.0 / 20.0), rel=1e-12)


def test_a_synapse_at_rest_stays_at_rest() -> None:
    """Without spikes the rest state does not move at all."""
    synapse = ShortTermPlasticitySynapse.new_facilitating()
    for _ in range(100):
        assert synapse.step(False) == 0.0
    assert (synapse.x, synapse.u) == (1.0, 0.1)


@pytest.mark.parametrize("dt", [1.0, 50.0, 1000.0])
def test_dopamine_follows_the_closed_form(dt: float) -> None:
    """A constant reward fills the dopamine towards ``reward * tau_da``; afterwards it decays."""
    synapse = DopamineStdpSynapse(tau_da=200.0, dt=dt)
    steps = round(1000.0 / dt)
    for _ in range(steps):
        synapse.step(False, False, 0.25)
    filled = 0.25 * 200.0 * (1.0 - math.exp(-5.0))
    assert synapse.dopamine == pytest.approx(filled, rel=1e-10)
    for _ in range(steps):
        synapse.step(False, False, 0.0)
        assert synapse.dopamine > 0.0
    assert synapse.dopamine == pytest.approx(filled * math.exp(-5.0), rel=1e-10)


def test_the_weight_moves_by_dopamine_times_eligibility() -> None:
    """One step moves the weight by the rate, the dopamine, the eligibility and the step."""
    synapse = DopamineStdpSynapse(lr=0.01, dt=2.0, dopamine=1.0, eligibility=1.0)
    weight = synapse.step(False, False, 0.0)
    expected = 0.01 * math.exp(-2.0 / 200.0) * math.exp(-2.0 / 1000.0) * 2.0
    assert weight == pytest.approx(0.5 + expected, rel=1e-12)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for Clopath voltage-based STDP

"""The voltage-based rule of Clopath et al. (2010) against values worked out by hand."""

from __future__ import annotations

import math
from typing import Any

import pytest

from sc_neurocore.synapses.clopath_stdp import ClopathSTDP


def test_a_new_synapse_is_at_rest() -> None:
    """No presynaptic spike is remembered and both averages have the resting voltage."""
    synapse = ClopathSTDP(u_rest=-65.0)
    assert (synapse.x_bar, synapse.weight) == (0.0, 0.5)
    assert (synapse.u_bar_minus, synapse.u_bar_plus) == (-65.0, -65.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"a_ltd": -0.01},
        {"a_ltp": -0.01},
        {"tau_x": 0.0},
        {"tau_minus": 0.0},
        {"tau_plus": 0.0},
        {"theta_minus": math.nan},
        {"theta_plus": -80.0},
        {"w_min": 1.0, "w_max": 0.0},
        {"weight": -0.01},
        {"weight": 1.01},
        {"u_rest": math.inf},
    ],
)
def test_impossible_parameters_are_refused(changes: dict[str, float]) -> None:
    """Amplitudes, time constants, thresholds and bounds must have a meaning."""
    with pytest.raises(ValueError):
        ClopathSTDP(**changes)


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"pre_spike": 1}, TypeError),
        ({"u_post": math.nan}, ValueError),
        ({"dt": 0.0}, ValueError),
        ({"dt": math.inf}, ValueError),
    ],
)
def test_an_impossible_step_is_refused(changes: dict[str, Any], refusal: type[Exception]) -> None:
    """The spike is a truth value; voltage and time step are numbers. The synapse stays as it is."""
    synapse = ClopathSTDP()
    before = ClopathSTDP()
    with pytest.raises(refusal):
        synapse.step(**{"pre_spike": False, "u_post": -60.0, "dt": 1.0, **changes})
    assert synapse == before


def test_one_presynaptic_spike_weakens_a_depolarised_synapse() -> None:
    """The first spike already counts: the depression reads the spike and not its average."""
    synapse = ClopathSTDP(u_rest=-60.0)
    assert synapse.step(pre_spike=True, u_post=-60.0) == pytest.approx(0.5 - 14e-5 * 10.6)


def test_nothing_changes_at_rest() -> None:
    """Neither spikes at the resting voltage nor a new synapse without spikes move the weight."""
    synapse = ClopathSTDP()
    for step in range(100):
        synapse.step(pre_spike=step % 10 == 0, u_post=-70.6)
    assert synapse.weight == 0.5
    silent = ClopathSTDP()
    for _ in range(100):
        silent.step(pre_spike=False, u_post=-20.0)
    assert silent.weight == 0.5


@pytest.mark.parametrize("dt", [0.1, 0.5, 1.0, 5.0, 30.0])
def test_the_potentiation_does_not_depend_on_the_time_step(dt: float) -> None:
    """Under a held voltage the rule has a closed solution, which every step size must give."""
    synapse = ClopathSTDP(a_ltd=0.0, u_rest=-20.0)
    synapse.step(pre_spike=True, u_post=-20.0, dt=dt)
    for _ in range(round(30.0 / dt)):
        synapse.step(pre_spike=False, u_post=-20.0, dt=dt)
    gain = 8e-5 * (-20.0 + 45.3) * (-20.0 + 70.6) * (1.0 - math.exp(-30.0 / 15.0))
    assert synapse.weight == pytest.approx(0.5 + gain, rel=1e-12)


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_the_averages_follow_the_voltage_with_their_time_constants(dt: float) -> None:
    """After a voltage step each average covers 1 - exp(-t/tau) of it."""
    synapse = ClopathSTDP(u_rest=-70.0)
    for _ in range(round(10.0 / dt)):
        synapse.step(pre_spike=False, u_post=-50.0, dt=dt)
    assert synapse.u_bar_minus == pytest.approx(-70.0 + 20.0 * (1.0 - math.exp(-1.0)))
    assert synapse.u_bar_plus == pytest.approx(-70.0 + 20.0 * (1.0 - math.exp(-10.0 / 7.0)))


def _after_pairs(lag_ms: float) -> float:
    """Weight after 60 pairs at 5 Hz whose postsynaptic spike comes `lag_ms` after the other."""
    synapse, dt = ClopathSTDP(), 0.2
    for step in range(60 * 1000):
        time = (step % 1000) * dt
        since = time - 50.0 - lag_ms
        voltage = -70.6
        if 0.0 <= since < 1.0:
            voltage = 30.0
        elif since >= 1.0:
            voltage += 20.0 * math.exp(-(since - 1.0) / 20.0)
        synapse.step(pre_spike=step % 1000 == 250, u_post=voltage, dt=dt)
    return synapse.weight


def test_the_order_of_the_spikes_decides_the_sign() -> None:
    """A postsynaptic spike after the presynaptic one strengthens, before it weakens."""
    assert _after_pairs(10.0) > 0.52
    assert _after_pairs(-10.0) < 0.48


def test_the_weight_stays_within_its_bounds() -> None:
    """Strong depression ends at `w_min` and strong potentiation at `w_max`."""
    falling = ClopathSTDP(a_ltd=1.0, w_min=0.2, u_rest=-50.0)
    assert falling.step(pre_spike=True, u_post=-50.0) == 0.2
    rising = ClopathSTDP(a_ltd=0.0, a_ltp=1.0, w_max=0.8, u_rest=-20.0)
    rising.step(pre_spike=True, u_post=-20.0)
    assert rising.step(pre_spike=False, u_post=-20.0) == 0.8


def test_reset_forgets_the_history_and_keeps_the_weight() -> None:
    """A new trial starts at rest with the weight that was learnt."""
    synapse = ClopathSTDP(u_rest=-50.0)
    learnt = synapse.step(pre_spike=True, u_post=-30.0)
    assert synapse.x_bar == pytest.approx(1.0 / 15.0)
    synapse.reset()
    assert learnt < 0.5
    assert synapse == ClopathSTDP(weight=learnt, u_rest=-50.0)

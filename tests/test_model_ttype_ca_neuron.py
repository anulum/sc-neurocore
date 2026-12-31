# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — T-type source-model contracts

"""Exact source coverage for the WB base + low-voltage-activated IT model."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from sc_neurocore.neurons.models import TTypeCaNeuron as PublicTTypeCaNeuron
from sc_neurocore.neurons.models import ttype_ca_neuron as module
from sc_neurocore.neurons.models.ttype_ca_neuron import TTypeCaNeuron


def _state(neuron: TTypeCaNeuron) -> tuple[float, float, float, float]:
    """Return the state variables."""
    return neuron.v, neuron.h, neuron.n, neuron.s


def test_public_registry_defaults_and_nominal_anchor() -> None:
    """The public class starts from the documented state and one step gives the recorded values."""
    neuron = TTypeCaNeuron()
    assert PublicTTypeCaNeuron is TTypeCaNeuron
    assert _state(neuron) == (-65.0, 0.6, 0.32, 0.9)
    assert neuron._sub_steps == 50
    assert neuron.step(5.0) == 0
    assert _state(neuron) == pytest.approx(
        (-63.1681363402518, 0.6480432597760017, 0.23721689617272787, 0.8920254272047233),
        abs=1.0e-15,
    )


def test_rate_singularity_branches() -> None:
    """The rate has its limit at the singular voltage and stays positive beside it."""
    assert module._safe_rate(0.1, 35.0, -35.0, 10.0, 1.0) == 1.0
    assert module._safe_rate(0.1, 35.0, -34.0, 10.0, 1.0) > 0.0


def _open_share(voltage: float) -> float:
    """Return the activation of the T-type channel at a voltage.

    Two neurons that differ in the T-type conductance alone differ after one small step by the T-type current alone.
    """
    with_channel = TTypeCaNeuron(v=voltage, s=1.0, g_t=1.0, dt=0.001, _sub_steps=1)
    without = TTypeCaNeuron(v=voltage, s=1.0, g_t=0.0, dt=0.001, _sub_steps=1)
    with_channel.step(0.0)
    without.step(0.0)
    current = (with_channel.v - without.v) * with_channel.c_m / with_channel.dt
    return math.sqrt(current / (with_channel.s * (with_channel.e_ca - voltage)))


def test_t_type_gating_voltage_dependence() -> None:
    """Depolarisation opens the T-type channel, and only hyperpolarisation makes it available."""
    assert _open_share(-65.0) == pytest.approx(1.0 / (1.0 + math.exp(13.0 / 5.0)), abs=1.0e-6)
    assert _open_share(-40.0) == pytest.approx(1.0 / (1.0 + math.exp(-12.0 / 5.0)), abs=1.0e-6)
    resting = TTypeCaNeuron(v=-65.0, s=0.05, _sub_steps=1)
    hyperpolarised = TTypeCaNeuron(v=-90.0, s=0.05, _sub_steps=1)
    resting.step(0.0)
    hyperpolarised.step(0.0)
    assert resting.s < 0.05 < hyperpolarised.s


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("v", math.nan, ValueError),
        ("v", -100.1, ValueError),
        ("h", -0.1, ValueError),
        ("n", 1.1, ValueError),
        ("s", 1.1, ValueError),
        ("s", math.inf, ValueError),
        ("g_na", -0.1, ValueError),
        ("g_k", 100.1, ValueError),
        ("g_t", 20.1, ValueError),
        ("g_l", 5.1, ValueError),
        ("e_na", 29.9, ValueError),
        ("e_k", -69.9, ValueError),
        ("e_ca", 59.9, ValueError),
        ("e_l", -39.9, ValueError),
        ("c_m", 0.49, ValueError),
        ("phi", 10.1, ValueError),
        ("dt", 0.0, ValueError),
        ("v_threshold", 20.1, ValueError),
        ("gain", 10.1, ValueError),
        ("_sub_steps", 1.5, TypeError),
        ("_sub_steps", True, TypeError),
        ("_sub_steps", 0, ValueError),
    ],
)
def test_constructor_rejects_invalid_configuration(
    field: str, value: float | bool, error: type[Exception]
) -> None:
    """Each parameter outside its public bounds is refused when the neuron is made."""
    constructor: Callable[..., TTypeCaNeuron] = TTypeCaNeuron
    with pytest.raises(error):
        constructor(**{field: value})


@pytest.mark.parametrize("current", (math.nan, math.inf, -math.inf))
def test_non_finite_drive_is_rejected_atomically(current: float) -> None:
    """A current that is not a finite number is refused and changes nothing."""
    neuron = TTypeCaNeuron()
    before = _state(neuron)
    with pytest.raises(ValueError, match="current"):
        neuron.step(current)
    assert _state(neuron) == before


def test_infinite_drive_no_longer_emits_a_false_spike() -> None:
    """Reject infinite drive instead of emitting a false spike."""
    neuron = TTypeCaNeuron()
    with pytest.raises(ValueError, match="current"):
        neuron.step(math.inf)
    assert neuron.s == 0.9
    assert neuron.v == -65.0


def test_corrupted_runtime_configuration_is_rejected_atomically() -> None:
    """A parameter damaged after construction is refused at the next step and changes nothing."""
    neuron = TTypeCaNeuron()
    neuron.c_m = 0.0
    before = _state(neuron)
    with pytest.raises(ValueError, match="c_m"):
        neuron.step(1.0)
    assert _state(neuron) == before


def test_a_rate_beyond_the_number_range_is_rejected_atomically() -> None:
    """A current that carries the exponential of a rate beyond a float gets the same refusal."""
    neuron = TTypeCaNeuron()
    before = _state(neuron)
    with pytest.raises(ValueError, match="candidate state became non-finite"):
        neuron.step(-1.0e6)
    assert _state(neuron) == before


def test_non_finite_candidate_is_rejected_atomically() -> None:
    """A finite current that the gain carries beyond the number range changes nothing."""
    neuron = TTypeCaNeuron(gain=10.0)
    before = _state(neuron)
    with pytest.raises(ValueError, match="candidate"):
        neuron.step(1.7e308)
    assert _state(neuron) == before


def test_spike_collapses_t_type_inactivation() -> None:
    """The first spike leaves less of the T-type channel available."""
    neuron = TTypeCaNeuron()
    fired = 0
    for _ in range(2000):
        fired += neuron.step(5.0)
        if fired:
            break
    assert fired == 1
    assert neuron.s < 0.9


def test_hyperpolarisation_de_inactivates() -> None:
    """A current that hyperpolarises the neuron makes the T-type channel available again."""
    neuron = TTypeCaNeuron(s=0.2)
    for _ in range(400):
        neuron.step(-3.0)
    assert neuron.s > 0.2


def test_spike_path_bounds_and_reset_preserves_parameters() -> None:
    """After a spike the state stays within its bounds, and a reset keeps the parameters."""
    neuron = TTypeCaNeuron(g_t=0.5, v=-20.0)
    assert neuron.step(1.0e6) == 1
    assert -100.0 <= neuron.v <= 60.0
    assert all(0.0 <= gate <= 1.0 for gate in (neuron.h, neuron.n, neuron.s))
    neuron.reset()
    assert _state(neuron) == (-65.0, 0.6, 0.32, 0.9)
    assert neuron.g_t == 0.5

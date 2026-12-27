# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Izhikevich integrator path contracts

"""Contracts of the two integrators of the Izhikevich neuron."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.neurons.sc_izhikevich import SCIzhikevichNeuron
from tests.neuron_integrator_paths_support import as_untyped, count_spikes


def test_izhikevich_integrator_validation() -> None:
    """An unknown integrator is refused by its name."""
    with pytest.raises(ValueError, match="Unsupported integrator"):
        SCIzhikevichNeuron(integrator=as_untyped("bad-path"))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"a": np.nan}, "a"),
        ({"b": np.inf}, "b"),
        ({"c": np.nan}, "c"),
        ({"d": np.inf}, "d"),
        ({"dt": 0.0}, "dt"),
        ({"dt": np.nan}, "dt"),
        ({"noise_std": -0.1}, "noise_std"),
        ({"noise_std": np.nan}, "noise_std"),
    ],
)
def test_izhikevich_rejects_invalid_numerical_configuration(
    kwargs: dict[str, object], match: str
) -> None:
    """The refusal names the parameter that is not finite or out of its range."""
    with pytest.raises(ValueError, match=match):
        SCIzhikevichNeuron(**as_untyped(kwargs))


@pytest.mark.parametrize("integrator", ["baseline_half_euler", "rk4"])
def test_izhikevich_rejects_non_finite_input_current(integrator: str) -> None:
    """A NaN never reaches the state through the input."""
    neuron = SCIzhikevichNeuron(noise_std=0.0, dt=0.5, integrator=as_untyped(integrator))

    with pytest.raises(ValueError, match="input_current"):
        neuron.step(np.nan)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("integrator", "dt", "current"),
    [
        ("baseline_half_euler", 100.0, 1e308),
        ("baseline_half_euler", 1.0, 1e200),
        ("baseline_half_euler", 1.0, -1e308),
        ("rk4", 100.0, 1e308),
        ("rk4", 1000.0, 5.01e34),
        ("rk4", 1.0, 1e200),
    ],
)
def test_izhikevich_refuses_a_lost_state_and_goes_on_from_the_last_one(
    integrator: str, dt: float, current: float
) -> None:
    """Neither NaN, nor a spike of an infinite potential, nor half a step stays in the neuron."""
    neuron, untouched = (
        SCIzhikevichNeuron(dt=dt, integrator=as_untyped(integrator)) for _ in range(2)
    )
    with pytest.raises(FloatingPointError, match="^Izhikevich candidate state became non-finite$"):
        neuron.step(current)
    assert neuron.get_state() == {"v": -65.0, "u": -13.0}
    assert neuron.step(1.0) == untouched.step(1.0)
    assert neuron.get_state() == untouched.get_state()


@pytest.mark.parametrize("integrator", ["baseline_half_euler", "rk4"])
def test_izhikevich_refuses_a_reset_that_adds_the_recovery_beyond_the_numbers(
    integrator: str,
) -> None:
    """The potential reaches the threshold in range, and only ``u + d`` is not finite."""
    neuron = SCIzhikevichNeuron(a=0.0, d=1e308, integrator=as_untyped(integrator))
    neuron.v, neuron.u = 40.0, 1.5e308
    with pytest.raises(FloatingPointError, match="non-finite"):
        neuron.step(1.5e308)
    assert neuron.get_state() == {"v": 40.0, "u": 1.5e308}
    neuron.d = 0.0
    assert neuron.step(1.5e308) == 1
    assert neuron.get_state() == {"v": -65.0, "u": 1.5e308}


def test_izhikevich_rk4_regular_spiking_and_default_preserved() -> None:
    """The default path is the half-step one, and the other one spikes about as often."""
    baseline = SCIzhikevichNeuron(noise_std=0.0, dt=0.5, integrator="baseline_half_euler")
    candidate = SCIzhikevichNeuron(noise_std=0.0, dt=0.5, integrator="rk4")
    default = SCIzhikevichNeuron(noise_std=0.0, dt=0.5)

    baseline_spikes = count_spikes(baseline, 10.0, 1000)
    candidate_spikes = count_spikes(candidate, 10.0, 1000)
    default_spikes = count_spikes(default, 10.0, 1000)

    assert baseline_spikes == default_spikes
    assert baseline_spikes >= 5
    assert candidate_spikes >= 5
    assert abs(candidate_spikes - baseline_spikes) <= 5


def test_izhikevich_noise_injection_is_reachable_on_both_paths() -> None:
    """``noise_std > 0`` must perturb membrane on both integrator paths."""
    for integrator in ("baseline_half_euler", "rk4"):
        neuron = SCIzhikevichNeuron(noise_std=0.5, dt=0.5, seed=42, integrator=integrator)
        v0 = neuron.v
        neuron.step(5.0)
        assert neuron.v != v0


def test_izhikevich_get_state_reflects_running_v_and_u() -> None:
    """The state is a mapping of the two variables as they stand."""
    neuron = SCIzhikevichNeuron(noise_std=0.0, dt=0.5)
    state = neuron.get_state()
    assert set(state) == {"v", "u"}
    assert state["v"] == float(neuron.v)
    assert state["u"] == float(neuron.u)

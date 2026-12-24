# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Shared Python and Rust LIF defaults

"""Check the constants ledger and both Python neurons against the engine vectors."""

import tomllib
from pathlib import Path

import sc_neurocore.constants as constants
from sc_neurocore.neurons.fixed_point_lif import FixedPointLIFNeuron
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron

_VECTOR = Path(__file__).resolve().parents[1] / "engine/tests/lif_defaults.toml"
with _VECTOR.open("rb") as stream:
    _CASES = tomllib.load(stream)


def test_stochastic_defaults() -> None:
    """Exercise leak, threshold equality, consecutive spikes and negative voltage."""
    neuron = StochasticLIFNeuron()
    for name, value in _CASES["stochastic"].items():
        assert getattr(constants, "LIF_" + name.upper()) == value
        assert getattr(neuron, name) == value
    assert (neuron.v, neuron.refractory_counter) == (0.0, 0)
    for current, spike, voltage, remaining in _CASES["trace"]["stochastic"]:
        assert neuron.step(current) == spike
        assert (neuron.v, neuron.refractory_counter) == (voltage, remaining)
    neuron.reset_state()
    assert (neuron.v, neuron.refractory_counter) == (0.0, 0)


def test_fixed_defaults() -> None:
    """Exercise the Q8.8 threshold and the two steps that ignore large inputs."""
    neuron = FixedPointLIFNeuron()
    for name, value in _CASES["fixed"].items():
        if name not in ("v_rest", "v_reset"):
            assert getattr(constants, "FP_" + name.upper()) == value
        assert getattr(neuron, name) == value
    assert (neuron.v, neuron.refractory_counter) == (0, 0)
    for current, spike, voltage, remaining in _CASES["trace"]["fixed"]:
        assert neuron.step(64, 256, current, 0) == (spike, voltage)
        assert (neuron.v, neuron.refractory_counter) == (voltage, remaining)
    neuron.reset()
    assert (neuron.v, neuron.refractory_counter) == (0, 0)

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the equations that the neuron plugins state

"""Compare the equations of every built-in plugin with its own simulation."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.model_zoo.model_zoo import (
    AdExPlugin,
    HodgkinHuxleyPlugin,
    IzhikevichPlugin,
    LIFPlugin,
    NeuronPlugin,
)
from sc_neurocore.model_zoo.neuron_equations import NeuronEquations

# Plugin and the lowest and highest current of a trace, in the units of the plugin.
_PLUGINS = [
    pytest.param(LIFPlugin(), (-1e-9, 6e-9), id="LIF"),
    pytest.param(IzhikevichPlugin(), (-5.0, 60.0), id="Izhikevich"),
    pytest.param(AdExPlugin(), (-0.5, 4.0), id="AdEx"),
    pytest.param(HodgkinHuxleyPlugin(), (-10.0, 100.0), id="Hodgkin-Huxley"),
]


def _stated(plugin: NeuronPlugin) -> NeuronEquations:
    """Return the equations, which every built-in plugin has."""
    equations = plugin.equations()
    assert equations is not None
    return equations


def _run(
    equations: NeuronEquations, trace: np.ndarray, dt: float | None = None
) -> tuple[np.ndarray, list[int]]:
    """Step the equations over a trace of the plugin and return its voltages and spikes."""
    neuron = equations.neuron(dt)
    voltages, spikes = [], []
    for index, current in enumerate(trace):
        if neuron.step(float(current) * equations.scale("I")):
            spikes.append(index)
        voltages.append(neuron.state["V"] / equations.scale("V"))
    return np.array(voltages), spikes


@pytest.mark.parametrize(("plugin", "limits"), _PLUGINS)
@settings(max_examples=15, deadline=None)
@given(levels=st.lists(st.floats(0.0, 1.0), min_size=1, max_size=5))
def test_the_equations_are_those_of_the_simulation(
    plugin: NeuronPlugin, limits: tuple[float, float], levels: list[float]
) -> None:
    """For currents in steps both give the same spikes and the same voltage."""
    equations = _stated(plugin)
    low, high = limits
    trace = np.repeat([low + (high - low) * level for level in levels], 300)
    voltages, spikes = plugin.simulate(trace, dt=equations.dt)
    stated_voltages, stated_spikes = _run(equations, trace)
    assert stated_spikes == spikes
    np.testing.assert_allclose(
        stated_voltages * equations.scale("V"), voltages * equations.scale("V"), atol=1e-6
    )


@pytest.mark.parametrize(("plugin", "limits"), _PLUGINS)
def test_a_strong_current_makes_every_model_fire(
    plugin: NeuronPlugin, limits: tuple[float, float]
) -> None:
    """The comparison above is not one of silent neurons only."""
    equations = _stated(plugin)
    _, spikes = plugin.simulate(np.full(1500, limits[1]), dt=equations.dt)
    assert len(spikes) > 5


@pytest.mark.parametrize(("plugin", "limits"), _PLUGINS)
def test_every_state_has_an_equation_a_start_and_a_unit(
    plugin: NeuronPlugin, limits: tuple[float, float]
) -> None:
    """The names are those of the metadata, in the same order."""
    equations = _stated(plugin)
    states = plugin.meta().state_variables
    assert list(equations.derivatives) == list(equations.initial) == states
    assert list(equations.units) == ["I", *states]
    start = plugin.default_state().as_dict()
    assert {name: start[name] * equations.scale(name) for name in states} == equations.initial


def test_another_step_is_taken_in_seconds() -> None:
    """The step of the plugin is in seconds, that of the equations in milliseconds."""
    equations = _stated(LIFPlugin())
    trace = np.full(400, 3e-9)
    assert equations.neuron(2.5e-4).dt == pytest.approx(0.25)
    assert _run(equations, trace, 2.5e-4)[1] == LIFPlugin().simulate(trace, dt=2.5e-4)[1]


@pytest.mark.parametrize("dt", [0.0, -1e-3, float("nan")])
def test_a_step_that_is_not_positive_is_refused(dt: float) -> None:
    """Time only runs forward, and it does run."""
    with pytest.raises(ValueError, match="dt must be positive"):
        _stated(LIFPlugin()).neuron(dt)


def test_a_step_without_agreement_is_refused() -> None:
    """The plugin clamps the gates of Hodgkin-Huxley, which its equations do not."""
    equations = _stated(HodgkinHuxleyPlugin())
    with pytest.raises(ValueError, match="at most 1.5625e-05 s, got 3.125e-05"):
        equations.neuron(3.125e-5)

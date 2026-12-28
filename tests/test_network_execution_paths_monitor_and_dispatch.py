# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What keeps a network in the Python loop

"""A network with a part that the engine does not carry runs in Python.

Forced Rust refuses such a network and names the part.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from sc_neurocore.network import Network, Population, RateMonitor, StateMonitor, StepCurrent
from tests.engine_requirement import require_engine
from tests.network_loop_choice import loop_of_a_run

# Its whole state is v, so nothing but the part under test speaks against the engine.
MODEL = "SCLapicqueLIFNeuron"

#: The part that the engine does not carry, a network with it, and what its run asks for.
PARTS: dict[str, tuple[Callable[[Population], Network], dict[str, Any]]] = {
    "StateMonitor": (lambda population: Network(population, StateMonitor(population, ["v"])), {}),
    "RateMonitor": (lambda population: Network(population, RateMonitor(population)), {}),
    "spike_gating": (Network, {"spike_gating": True}),
    "fim_lambda": (lambda population: Network(population, fim_lambda=1.0), {}),
}


def test_a_network_without_such_a_part_runs_in_the_engine() -> None:
    """The engine receives the name of the model, not the label that the population has."""
    require_engine()
    for backend in ("auto", "rust"):
        network = Network(Population(MODEL, 2, label="exc"))
        assert loop_of_a_run(network, backend=backend) == "native"


@pytest.mark.parametrize("part", sorted(PARTS))
def test_the_automatic_choice_is_python(part: str) -> None:
    """The part alone moves the network of the test above into the Python loop.

    Parameters
    ----------
    part : str
        What the engine does not carry.
    """
    require_engine()
    build, options = PARTS[part]
    assert loop_of_a_run(build(Population(MODEL, 2, label="exc")), **options) == "python"


@pytest.mark.parametrize("part", sorted(PARTS))
def test_a_forced_engine_refuses_the_part_by_name(part: str) -> None:
    """The refusal names nothing but the part, and says what to use.

    Parameters
    ----------
    part : str
        What the engine does not carry.
    """
    build, options = PARTS[part]
    with pytest.raises(NotImplementedError) as refusal:
        build(Population(MODEL, 2)).run(0.003, dt=0.001, backend="rust", **options)
    assert str(refusal.value) == (
        f"Rust backend does not support {part}; use backend='python' or backend='auto'"
    )


def test_a_state_monitor_records_every_step_of_an_automatic_run() -> None:
    """The fallback fills the trace: one row per step, one column per neuron."""
    population = Population(MODEL, 2)
    monitor = StateMonitor(population, ["v"])
    Network(population, monitor).run(0.003, dt=0.001, backend="auto")
    assert monitor.traces["v"].tolist() == [[0.0, 0.0]] * 3
    assert monitor.t.tolist() == [0, 1, 2]


def test_a_monitor_takes_up_its_own_population_only() -> None:
    """Of two populations one fires in every step; the monitors of the other stay at rest.

    An input of 30 lifts the driven neurons from 0 by 30 * (1 - exp(-1 / 20)) = 1.46 in each step,
    which is above their threshold of 1. A spike per step of 1 ms is a rate of 1000 Hz.
    """
    driven, silent = Population(MODEL, 2, label="driven"), Population(MODEL, 2, label="silent")
    rates = {population.label: RateMonitor(population, bin_ms=1) for population in (driven, silent)}
    trace = StateMonitor(silent, ["v"])
    # Without a target the current goes into the first population.
    stimulus = StepCurrent(onset=0, offset=3, amplitude=30.0)
    Network(driven, silent, *rates.values(), trace, stimulus).run(0.003, dt=0.001)
    assert rates["driven"].rate.tolist() == pytest.approx([1000.0] * 3)
    assert rates["silent"].rate.tolist() == [0.0] * 3
    assert trace.traces["v"].tolist() == [[0.0, 0.0]] * 3

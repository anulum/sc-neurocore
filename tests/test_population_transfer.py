# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the state of a population moves to another copy of it

"""The state of a population moves to another copy of it, or the population is refused."""

from __future__ import annotations

import functools
import math
import pickle
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from sc_neurocore.network import Population
from sc_neurocore.network.population_transfer import PopulationTransfer, StateCannotTravel
from sc_neurocore.neurons import models
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron

NOISY_EQUATION: dict[str, Any] = {
    "equations": {"v": "(drive - v) / tau + I + 0.2 * randn()"},
    "parameters": {"tau": 5.0, "drive": 0.6},
    "state": {"v": 0.1},
    "threshold": "v > 0.5",
    "reset": {"v": "0"},
    "dt": 1.0,
}


#: Models that a population cannot step with the currents of :func:`drive`.
NOT_DRIVEN = {
    "CazellesMapNeuron": "leaves the domain of its map",
    "DendriticNMDANeuron": "takes the glutamate as a second input",
    "IntegerQIFNeuron": "takes integers",
    "LeakyCompeteFireNeuron": "has a voltage per unit",
    "McCullochPittsNeuron": "takes counts",
    "RallCableNeuron": "has a voltage per compartment",
    "SpiNNaker2Neuron": "takes integers",
}
CATALOGUE = [name for name in models.__all__ if "Neuron" in name and name not in NOT_DRIVEN]


@dataclass(slots=True, frozen=True)
class FrozenNeuron:
    """Keep the state in a list that a frozen instance refers to."""

    history: list[float] = field(default_factory=list)

    def step(self, current: float) -> int:
        """Append the input to the history."""
        self.history.append(current)
        return 0


class StatelessNeuron:
    """Spike on every input above zero."""

    def step(self, current: float) -> int:
        """Return whether there is an input."""
        return int(current > 0)


class ChoosingNeuron:
    """Choose one of its own methods as the step."""

    def __init__(self, switching: bool = False) -> None:
        self.v = 0.0
        self.switching = switching
        self.advance = self.add

    def add(self, current: float) -> int:
        """Add the input to the state and subtract the next one when switching."""
        self.v += current
        if self.switching:
            self.advance = self.subtract
        return 0

    def subtract(self, current: float) -> int:
        """Subtract the input from the state."""
        self.v -= current
        return 0

    def step(self, current: float) -> int:
        """Advance with the chosen method."""
        return self.advance(current)


class HandedNeuron:
    """Hold whatever it is given."""

    def __init__(self, held: Any) -> None:
        self.held = held

    def step(self, current: float) -> int:
        """Give the held value the input when it can be called."""
        self.held = self.held(current) if callable(self.held) else self.held
        return 0


class SlottedNeuron:
    """Add up the input in a slot, outside any dictionary of attributes."""

    __slots__ = ("v", "held")

    def __init__(self, held: Any = None) -> None:
        self.v = 0.0
        self.held = held

    def step(self, current: float) -> int:
        """Add the input and return no spike."""
        self.v += current
        return 0


class KeepingNeuron:
    """Take the state itself, and need all of it.

    Parameters
    ----------
    shape : Callable[[float], float], default=math.tanh
        What bends the input.
    """

    def __init__(self, shape: Callable[[float], float] = math.tanh) -> None:
        self.shape = shape
        self.v = 0.0

    def step(self, current: float) -> int:
        """Add the bent input to the state."""
        self.v += self.shape(current)
        return 0

    def __getstate__(self) -> dict[str, Any]:
        """Return both attributes under names of its own."""
        return {"bent by": self.shape, "sum": self.v}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Take both of them."""
        self.shape = state["bent by"]
        self.v = state["sum"]


class SilentNeuron:
    """Say that there is nothing to hand over."""

    def step(self, current: float) -> int:
        """Return whether there is an input."""
        return int(current > 0)

    def __getstate__(self) -> None:
        """Return no state."""

    def __setstate__(self, state: Any) -> None:
        """Refuse what the copy protocol never does."""
        raise AssertionError("a state arrived that was never given")


class ForgettingNeuron:
    """Delete an attribute, or a slot, when the first input arrives."""

    __slots__ = ("__dict__", "fresh", "v")

    def __init__(self, in_a_slot: bool = False) -> None:
        self.v = 0.0
        if in_a_slot:
            self.fresh = True
        else:
            self.new = True
        self.bend = math.tanh

    def step(self, current: float) -> int:
        """Add the input and forget that the neuron is new."""
        for name in ("fresh", "new"):
            if hasattr(self, name):
                delattr(self, name)
        self.v += self.bend(current)
        return 0


class CachingNeuron:
    """Leave an attribute out of the state it gives."""

    def __init__(self) -> None:
        self.v = 0.0
        self.unit = "mV"

    def step(self, current: float) -> int:
        """Add the input to the state."""
        self.v += current
        return 0

    def __getstate__(self) -> dict[str, Any]:
        """Return the sum alone, since every neuron has the unit."""
        return {"v": self.v}


def drive(population: Population, steps: int, seed: int) -> list[list[int]]:
    """Step a population with random currents and return its spikes."""
    currents = np.random.default_rng(seed).uniform(0.0, 3.0, (steps, population.n))
    return [population.step_all(row).tolist() for row in currents]


def moved(build: Callable[[], Population]) -> tuple[Population, Population]:
    """Return a population after some steps and a second one that took over its state."""
    stepped, other = build(), build()
    out, into = PopulationTransfer(stepped, pickle), PopulationTransfer(other, pickle)
    drive(stepped, 20, seed=1)
    into.unpack(out.pack())
    return stepped, other


@pytest.mark.parametrize("name", CATALOGUE)
def test_a_catalogue_population_goes_on_in_another_copy(name: str) -> None:
    """The copy has the voltages and gives the same spikes from there on."""
    stepped, other = moved(lambda: Population(name, 2))
    assert other.voltages.tolist() == stepped.voltages.tolist()
    state = np.random.get_state()
    expected = drive(stepped, 20, seed=2)
    np.random.set_state(state)
    assert drive(other, 20, seed=2) == expected
    np.testing.assert_array_equal(other.voltages, stepped.voltages)


@pytest.mark.parametrize(
    "build",
    [
        lambda: Population(EquationNeuron, 3, params=NOISY_EQUATION),
        lambda: Population(StochasticLIFNeuron, 3, params={"seed": 3, "noise_std": 0.4}),
    ],
    ids=["compiled functions", "a generator"],
)
def test_a_population_with_functions_or_draws_goes_on(build: Callable[[], Population]) -> None:
    """Compiled functions stay with the copy; the numbers and the draws move over."""
    stepped, other = moved(build)
    expected = drive(stepped, 40, seed=2)
    assert drive(other, 40, seed=2) == expected
    assert any(map(any, expected))
    assert other.voltages.tolist() == stepped.voltages.tolist()


def test_the_neurons_of_the_copy_stay_the_same_objects() -> None:
    """A reference to a neuron keeps showing the neuron of the population."""
    population = Population("AdExNeuron", 2)
    kept = population.neurons[1]
    source = Population("AdExNeuron", 2)
    transfer = PopulationTransfer(source, pickle)
    drive(source, 5, seed=1)
    PopulationTransfer(population, pickle).unpack(transfer.pack())
    assert population.neurons[1] is kept
    assert vars(kept) == vars(source.neurons[1])


def test_a_model_with_its_own_state_methods_uses_them() -> None:
    """A frozen neuron with slots cannot be assigned to, only given a state."""
    stepped, other = moved(lambda: Population(FrozenNeuron, 2))
    assert len(other.neurons[1].history) == 20
    assert [neuron.history for neuron in other.neurons] == [
        neuron.history for neuron in stepped.neurons
    ]


def test_a_model_that_takes_its_state_itself_gets_all_of_it() -> None:
    """A function in such a state is no attribute that could stay where it is."""
    stepped, other = moved(lambda: Population(KeepingNeuron, 2))
    assert [neuron.v for neuron in other.neurons] == [neuron.v for neuron in stepped.neurons]
    assert all(neuron.shape is math.tanh for neuron in other.neurons)


def test_a_model_that_gives_no_state_gets_none() -> None:
    """The copy protocol does not call ``__setstate__`` for it, and neither does the transfer."""
    stepped, other = moved(lambda: Population(SilentNeuron, 3))
    assert drive(other, 5, seed=2) == drive(stepped, 5, seed=2)


@pytest.mark.parametrize("in_a_slot", [False, True], ids=["an attribute", "a slot"])
def test_what_a_step_deletes_is_gone_in_the_other_copy(in_a_slot: bool) -> None:
    """The other neuron would do again what the stepped one does only once."""
    build = functools.partial(Population, ForgettingNeuron, 2, params={"in_a_slot": in_a_slot})
    stepped, other = moved(build)
    for population in (stepped, other):
        for neuron in population.neurons:
            assert not hasattr(neuron, "fresh") and not hasattr(neuron, "new")
            assert neuron.bend is math.tanh
    assert [neuron.v for neuron in other.neurons] == [neuron.v for neuron in stepped.neurons]


def test_what_a_model_leaves_out_of_its_state_stays() -> None:
    """The model says what travels, so an attribute it does not name was not deleted."""
    _, other = moved(lambda: Population(CachingNeuron, 2))
    assert [neuron.unit for neuron in other.neurons] == ["mV", "mV"]


def test_neurons_with_functions_in_other_places_are_refused_and_stay_as_they_are() -> None:
    """What stays on one rank and travels on the other would be lost or kept without a word."""
    bent = Population(HandedNeuron, 2, params={"held": math.tanh})
    plain = Population(HandedNeuron, 2, params={"held": 0.5})
    for source, target in ((bent, plain), (plain, bent)):
        arriving = PopulationTransfer(target, pickle)
        with pytest.raises(ValueError, match="another kind of neuron on the rank that steps it"):
            arriving.unpack(PopulationTransfer(source, pickle).pack())
    assert [neuron.held for neuron in plain.neurons] == [0.5, 0.5]
    assert [neuron.held for neuron in bent.neurons] == [math.tanh, math.tanh]


def test_the_slots_of_a_neuron_move() -> None:
    """A state without a dictionary arrives as well."""
    stepped, other = moved(lambda: Population(SlottedNeuron, 2))
    assert [neuron.v for neuron in other.neurons] == [neuron.v for neuron in stepped.neurons]
    assert other.neurons[0].v > 0.0


def test_a_neuron_without_state_moves_as_well() -> None:
    """There is nothing to put into the copy, and nothing is refused."""
    stepped, other = moved(lambda: Population(StatelessNeuron, 2))
    assert drive(other, 3, seed=2) == drive(stepped, 3, seed=2)


def constant_functions() -> list[Any]:
    """Return functions that close over numbers, a tuple, other functions and themselves."""
    scale, names = 2.0, ("a", 3)

    def countdown(value: int, *, step: int = 1) -> int:
        """Count to zero, calling itself."""
        return 0 if value <= 0 else countdown(value - step)

    def scaled(value: float, offset: float = 1.0) -> float:
        """Use everything around it."""
        return math.sin(value) * scale + offset + len(names) + countdown(2)

    return [scaled, countdown, np.sin, math.sin]


@pytest.mark.parametrize(
    "held",
    [
        lambda value: value,
        [lambda value: value, {"module": np, "type": HandedNeuron, "builtin": len}],
        (pickle, (lambda: 0,)),
        constant_functions(),
    ],
    ids=["function", "list", "tuple", "closures"],
)
def test_functions_classes_and_modules_stay(held: Any) -> None:
    """They are the same on every rank, so the copy keeps its own."""
    source, target = (Population(HandedNeuron, 1, params={"held": held}) for _ in range(2))
    PopulationTransfer(target, pickle).unpack(PopulationTransfer(source, pickle).pack())
    assert target.neurons[0].held is held


def test_a_method_of_the_neuron_stays_bound_to_it() -> None:
    """The copy steps itself and no second neuron."""
    stepped, other = moved(lambda: Population(ChoosingNeuron, 2))
    assert drive(other, 5, seed=2) == drive(stepped, 5, seed=2)
    assert other.neurons[1].v == stepped.neurons[1].v > 0.0
    assert other.neurons[1].advance.__self__ is other.neurons[1]


def drawing(generator: np.random.Generator) -> Callable[[], float]:
    """Return a function that hides a generator."""
    return lambda: float(generator.random())


def calling(draw: Callable[[], float]) -> Callable[[], float]:
    """Return a function that hides another one."""
    return lambda: draw()


@pytest.mark.parametrize(
    ("model", "held"),
    [
        (HandedNeuron, {"held": threading.Lock()}),
        (HandedNeuron, {"held": [len, threading.Lock()]}),
        (HandedNeuron, {"held": {"draw": (number for number in range(3))}}),
        (HandedNeuron, {"held": drawing(np.random.default_rng(1))}),
        (HandedNeuron, {"held": calling(drawing(np.random.default_rng(1)))}),
        (SlottedNeuron, {"held": threading.Lock()}),
        (complex, {"real": 1.0, "imag": 2.0}),
    ],
    ids=[
        "lock",
        "function and lock",
        "iterator",
        "hidden generator",
        "hidden twice",
        "slot",
        "constructor arguments",
    ],
)
def test_state_that_cannot_leave_the_process_is_refused(
    model: type[Any], held: dict[str, Any]
) -> None:
    """The refusal names the population and says what to do instead."""
    population = Population(model, 2, params=held, label="held")
    with pytest.raises(StateCannotTravel, match="population 'held' hold state") as refused:
        PopulationTransfer(population, pickle)
    assert "use backend='python'" in str(refused.value)
    assert isinstance(refused.value, NotImplementedError)


def test_the_method_of_a_generator_is_not_taken_for_a_function() -> None:
    """It arrives with its generator, so the copy draws the numbers that follow."""

    class Drawing(HandedNeuron):
        """Draw the state with a stored method of a generator."""

        def __init__(self) -> None:
            super().__init__(np.random.default_rng(4).random)
            self.v = 0.0

        def step(self, current: float) -> int:
            """Keep the next draw."""
            self.v = self.held()
            return 0

    stepped, other = moved(lambda: Population(Drawing, 1))
    drive(stepped, 1, seed=2)
    drive(other, 1, seed=2)
    assert other.voltages.tolist() == stepped.voltages.tolist()


def test_neurons_that_refer_to_each_other_are_refused() -> None:
    """The reference would arrive as a second neuron, which nobody steps."""
    population = Population(HandedNeuron, 2, params={"held": None}, label="ring")
    population.neurons[0].held = [population.neurons[1]]
    with pytest.raises(StateCannotTravel, match="population 'ring'"):
        PopulationTransfer(population, pickle)


@pytest.mark.parametrize(
    ("model", "given"),
    [
        (HandedNeuron, {"held": lambda first: lambda second: second}),
        (ChoosingNeuron, {"switching": True}),
    ],
    ids=["function", "method"],
)
def test_a_function_that_a_step_replaced_is_refused(
    model: type[Any], given: dict[str, Any]
) -> None:
    """The other ranks would go on with the function from before the run."""
    population = Population(model, 1, params=given, label="switched")
    transfer = PopulationTransfer(population, pickle)
    drive(population, 1, seed=1)
    with pytest.raises(StateCannotTravel, match="population 'switched'"):
        transfer.pack()

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — carry the state of a population between processes that hold the same network

"""Carry the state of a population between processes that hold the same network.

Every rank of a distributed run builds the whole network and steps a part of it.
Afterwards the rank that stepped a population tells the others where its neurons
are. What travels is what the standard copy protocol calls the state of an
object: its attributes, or what the model returns from ``__getstate__``. It is
put into the neurons the other rank already has, so references to them stay
valid.

A function, a class, a module or a method of the neuron itself does not travel.
An attribute that holds only such parts, like the compiled expressions of an
equation neuron, is the same on every rank and stays where it is, unless the
model takes its state itself with ``__setstate__``: it then gets all of it. Two kinds of
neurons are refused, because the other ranks would silently keep an old state or
get a second neuron: those with state that cannot leave its process (a lock, an
open file, the inside of a native object, what a function closes over) and those
whose state refers to a neuron of the population.
"""

from __future__ import annotations

import copy
from abc import abstractmethod
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
from typing import Any, Protocol

import numpy as np

from .population import Population

#: What a function may close over and still be the same in every process.
_CONSTANTS = (bool, int, float, complex, str, bytes, type(None), np.generic)


class StateCodec(Protocol):
    """Turn objects into bytes and back, as ``mpi4py.MPI.pickle`` and ``pickle`` do."""

    @abstractmethod
    def dumps(self, obj: object, /) -> bytes:
        """Return the bytes of an object, or raise when it cannot leave its process."""

    @abstractmethod
    def loads(self, data: bytes, /) -> Any:
        """Return the object of such bytes."""


class StateCannotTravel(NotImplementedError):
    """A population holds state that cannot be sent to another process."""


def _state_of(neuron: Any) -> Any:
    """Return the state of a neuron by the copy protocol.

    Parameters
    ----------
    neuron : Any
        A neuron of a population.

    Returns
    -------
    Any
        What the protocol would hand to a new instance: None, the attributes, the
        attributes and the slots, or whatever the model returns from ``__getstate__``.

    Raises
    ------
    TypeError
        If the protocol keeps a part of the neuron outside its state.
    """
    make, arguments, *rest = neuron.__reduce_ex__(4)
    state, *contents = (*rest, None, None, None)[:3]
    # The protocol itself knows its plain constructor by this name.
    if make.__name__ != "__newobj__" or len(arguments) != 1 or contents != [None, None]:
        raise TypeError("the model keeps state in the arguments of its constructor")
    return state


def _attributes_and_slots(state: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the two parts of a state that the protocol took by itself."""
    attributes, slots = state if isinstance(state, tuple) else (state, None)
    return attributes or {}, slots or {}


def _put_state(neuron: Any, state: Any, staying: dict[str, list[int]]) -> None:
    """Give a neuron the state another instance had, by the copy protocol.

    Parameters
    ----------
    neuron : Any
        The neuron of this process.
    state : Any
        What travelled from the same neuron of another process.
    staying : dict[str, list[int]]
        The attributes that do not travel and stay as they are.
    """
    if hasattr(neuron, "__setstate__"):
        if state is not None:
            neuron.__setstate__(state)
        return
    attributes, slots = _attributes_and_slots(state)
    model: Any = type(neuron)
    if model.__getstate__ is object.__getstate__:
        # The state names all that the other neuron has, so what is not in it was deleted there.
        held, held_slots = _attributes_and_slots(_state_of(neuron))
        for name in held.keys() - attributes.keys() - staying.keys():
            del vars(neuron)[name]
        for name in held_slots.keys() - slots.keys():
            delattr(neuron, name)
    if attributes:
        vars(neuron).update(attributes)
    for name, value in slots.items():
        setattr(neuron, name, value)


def _fixed_parts(value: object, neuron: object) -> list[int] | None:
    """Return the identities of the parts of a value that holds only fixed parts.

    Parameters
    ----------
    value : object
        The value of an attribute.
    neuron : object
        The neuron with this attribute.

    Returns
    -------
    list[int] | None
        One identity per function, class or module in the value, in the dictionaries,
        lists and tuples it consists of and in what its functions close over. Empty
        if there is none. None if the value holds anything else.
    """
    if isinstance(value, (type, ModuleType, np.ufunc)):
        return [id(value)]
    if isinstance(value, BuiltinFunctionType):
        # The method of a native object, a generator for one, has the object with it.
        return [id(value)] if isinstance(value.__self__, (ModuleType, type(None))) else None
    if isinstance(value, MethodType):
        return [id(value.__func__)] if value.__self__ is neuron else None
    if isinstance(value, FunctionType):
        return [id(value)] if _closes_over_constants(value, neuron, set()) else None
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, (list, tuple)):
        return None
    parts: list[int] = []
    for item in value:
        inside = _fixed_parts(item, neuron)
        if inside is None:
            return None
        parts += inside
    return parts


def _closes_over_constants(function: FunctionType, neuron: object, known: set[int]) -> bool:
    """Return whether a function is the same in every process that built it.

    Parameters
    ----------
    function : FunctionType
        A function or a lambda of a neuron.
    neuron : object
        The neuron it belongs to.
    known : set[int]
        Identities of the functions being read, since a function can close over itself.

    Returns
    -------
    bool
        True if it closes only over numbers, texts and functions of the same kind.
    """
    known.add(id(function))
    held = [cell.cell_contents for cell in function.__closure__ or ()]
    held += function.__defaults__ or ()
    held += (function.__kwdefaults__ or {}).values()
    while held:
        item = held.pop()
        if isinstance(item, tuple):
            held += item
        elif isinstance(item, FunctionType):
            if id(item) not in known and not _closes_over_constants(item, neuron, known):
                return False
        elif not isinstance(item, _CONSTANTS) and not _fixed_parts(item, neuron):
            return False
    return True


def _staying(state: object, neuron: object) -> dict[str, list[int]]:
    """Return the attributes that hold fixed parts only, with the identities of the parts."""
    if not isinstance(state, dict) or hasattr(neuron, "__setstate__"):
        return {}
    parts = {name: _fixed_parts(value, neuron) for name, value in state.items()}
    return {name: found for name, found in parts.items() if found}


class PopulationTransfer:
    """Send the state of one population and put it into another process's copy.

    Built before a run, on every rank alike, it finds out which attributes stay
    where they are and refuses a population whose state cannot travel, so that
    all ranks refuse it together and none has stepped anything.

    Parameters
    ----------
    population : Population
        The population of this process.
    codec : StateCodec
        What turns the state into bytes and back.

    Raises
    ------
    StateCannotTravel
        If a neuron holds state that cannot leave its process.
    """

    def __init__(self, population: Population, codec: StateCodec) -> None:
        self._population = population
        self._codec = codec
        self._refusal = (
            f"the neurons of population {population.label!r} hold state that cannot be sent to "
            "another rank; use backend='python'"
        )
        try:
            states = [_state_of(neuron) for neuron in population.neurons]
            self._staying = [
                _staying(state, neuron)
                for state, neuron in zip(states, population.neurons, strict=True)
            ]
            self._encoded(states)
        except Exception as error:
            raise StateCannotTravel(self._refusal) from error

    def _check_staying(self, states: list[Any]) -> None:
        """Refuse a population whose steps have replaced a function.

        Parameters
        ----------
        states : list[Any]
            The state of every neuron.

        Raises
        ------
        ValueError
            If a neuron holds another function than before the run.
        """
        for state, neuron, staying in zip(
            states, self._population.neurons, self._staying, strict=True
        ):
            if _staying(state, neuron) != staying:
                raise ValueError("a function of the neuron was replaced")

    def _encoded(self, states: list[Any]) -> bytes:
        """Return the bytes of the states without the attributes that stay.

        Parameters
        ----------
        states : list[Any]
            The state of every neuron.

        Returns
        -------
        bytes
            What travels, with the names of what stays and the voltages of the population.

        Raises
        ------
        ValueError
            If the states refer to a neuron of the population or to the population.
        """
        travelling = [
            {name: value for name, value in state.items() if name not in staying}
            if staying
            else state
            for state, staying in zip(states, self._staying, strict=True)
        ]
        left_out = [sorted(staying) for staying in self._staying]
        # The memo of a copy knows every object that the states reach.
        reached: dict[int, Any] = {}
        copy.deepcopy(travelling, reached)
        if any(id(item) in reached for item in (self._population, *self._population.neurons)):
            raise ValueError("a second neuron would arrive with the state")
        return self._codec.dumps((travelling, left_out, np.array(self._population.voltages)))

    def pack(self) -> bytes:
        """Return the state of this population for the other processes.

        Returns
        -------
        bytes
            The states of all neurons and the voltages of the population.

        Raises
        ------
        StateCannotTravel
            If the run gave a neuron state that cannot leave its process.
        """
        try:
            states = [_state_of(neuron) for neuron in self._population.neurons]
            self._check_staying(states)
            return self._encoded(states)
        except Exception as error:
            raise StateCannotTravel(self._refusal) from error

    def unpack(self, data: bytes) -> None:
        """Put the state another process packed into the neurons of this one.

        Parameters
        ----------
        data : bytes
            What :meth:`pack` returned for the same population there.

        Raises
        ------
        ValueError
            If a neuron there holds functions in other attributes than the one here.
        """
        states, left_out, voltages = self._codec.loads(data)
        if left_out != [sorted(staying) for staying in self._staying]:
            raise ValueError(
                f"population {self._population.label!r} has another kind of neuron "
                "on the rank that steps it"
            )
        for neuron, state, staying in zip(
            self._population.neurons, states, self._staying, strict=True
        ):
            _put_state(neuron, state, staying)
        np.copyto(self._population.voltages, voltages)


__all__ = ["PopulationTransfer", "StateCannotTravel", "StateCodec"]

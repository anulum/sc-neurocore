# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Weighted connection path resolution

"""Turn the paths between populations into the connections of a circuit.

Every node of the flattened graph is visited once, behind all nodes that it reads. What
arrives at a population becomes its connections, and what arrives at an output has to be
the spikes of a population, because a circuit sends nothing else.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np

from sc_neurocore.nir_bridge.neuron_graph_contracts import (
    ConnectionSpec,
    DelaySteps,
    NeuronSpec,
)
from sc_neurocore.nir_bridge.neuron_graph_dense import DenseRoom, _weight_matrix_and_bias
from sc_neurocore.nir_bridge.neuron_graph_metadata import (
    _delay_steps,
    _flatten_widths,
    _scale_vector,
    _threshold_vector,
)
from sc_neurocore.nir_bridge.neuron_graph_nodes import (
    _DELAY_NODE_NAME,
    _FLATTEN_NODE_NAME,
    _SC_NODE_TO_TYPE,
    _SC_WEIGHT_NODES,
    _SCALE_NODE_NAME,
    _THRESHOLD_NODE_NAME,
    _node_logical_width,
)
from sc_neurocore.nir_bridge.neuron_graph_signals import (
    Signal,
    SignalTerm,
    added,
    compared,
    delayed,
    looped,
    require_width,
    scaled,
    source_signal,
    threshold_key,
    weighted,
)
from .refusals import NirRefusal

Array = np.ndarray[Any, Any]

#: Types of release 4.3.0 for one end of a path. Nothing here returns them any more; they stay
#: for annotations that name them until the next major release.
ResolvedSource = tuple[str, DelaySteps, Array | None, int | None, Array | None]
ResolvedDestination = tuple[str, Array | None, int | None, Array | None, DelaySteps]


@dataclass(frozen=True)
class SignalWalk:
    """Follow the signals through the nodes of a flattened graph.

    Attributes
    ----------
    nodes : dict[str, Any]
        Parsed nodes by their name in the flattened graph.
    edges : list[tuple[str, str]]
        Edges of the graph without those that close a loop.
    topo_order : list[str]
        Names of the nodes, each behind those that it reads.
    recurrent_map : dict[str, str]
        Source of the loop edge for the delay node that stands for it.
    room : DenseRoom
        Limit of the weights, for the matrices of the nodes, for what the signals make of
        them and for the connections.
    """

    nodes: dict[str, Any]
    edges: list[tuple[str, str]]
    topo_order: list[str]
    recurrent_map: dict[str, str]
    room: DenseRoom

    @cached_property
    def _sources(self) -> dict[str, list[str]]:
        """Return the nodes that each node reads, in the order of the edges."""
        sources: dict[str, list[str]] = {}
        for source, destination in self.edges:
            sources.setdefault(destination, []).append(source)
        return sources

    @cached_property
    def _readers(self) -> Counter[str]:
        """Return how many edges start at each node."""
        return Counter(source for source, _ in self.edges)

    def sources_of(self, name: str) -> list[str]:
        """Return the nodes that a node reads, in the order of the edges."""
        return self._sources.get(name, [])

    def is_population(self, name: str) -> bool:
        """Whether a node becomes a neuron population of the circuit."""
        return type(self.nodes[name]).__name__ in _SC_NODE_TO_TYPE

    def signals(self) -> dict[str, Signal]:
        """Return what every node sends, computed behind the nodes that it reads.

        Returns
        -------
        dict[str, Signal]
            One signal for every node of the graph.

        Raises
        ------
        NirRefusal
            A loop passes no population, a node does something that no connection of a
            circuit computes, or the signals need more weights than the limit.
        """
        room = self.room.for_connections()
        known: dict[str, Signal] = {}
        waiting: dict[str, list[str]] = {}
        for first in self.topo_order:
            ready = [first]
            while ready:
                name = ready.pop()
                unknown = next((read for read in self._reads(name) if read not in known), None)
                if unknown is None:
                    known[name] = self._signal_of(name, known, room)
                    ready += waiting.pop(name, [])
                else:
                    waiting.setdefault(unknown, []).append(name)
        if waiting:
            loop = ", ".join(map(repr, self._loop_beside(known)))
            raise NirRefusal(
                f"the loop through {loop} passes no neuron population; a circuit keeps "
                "values from step to step only there"
            )
        return known

    def _reads(self, name: str) -> list[str]:
        """Return the nodes whose signals make the one of a node; a population needs none."""
        if name in self.recurrent_map:
            return [self.recurrent_map[name]]
        return [] if self.is_population(name) else self.sources_of(name)

    def _loop_beside(self, known: dict[str, Signal]) -> list[str]:
        """Return the nodes of one loop among those that wait for each other."""
        path: dict[str, int] = {}
        name = next(name for name in self.topo_order if name not in known)
        while name not in path:
            path[name] = len(path)
            name = next(read for read in self._reads(name) if read not in known)
        return [node for node in list(path)[path[name] :] if node not in self.recurrent_map]

    def _signal_of(self, name: str, known: dict[str, Signal], room: DenseRoom) -> Signal:
        """Return what a node sends from the signals of the nodes that it reads."""
        if name in self.recurrent_map:
            return looped(known[self.recurrent_map[name]], name, room)
        node = self.nodes[name]
        sources = self.sources_of(name)
        is_input = type(node).__name__ == "SCInputNode"
        if self.is_population(name) or (is_input and not sources):
            return source_signal(name, _node_logical_width(node))
        if not sources:
            raise NirRefusal(f"node {name!r} has no input, so a circuit cannot compute it")
        arriving = added([known[source] for source in sources], name, room)
        if is_input and self._is_its_own_input(arriving):
            return source_signal(name, arriving.width)
        if type(node).__name__ in _SC_WEIGHT_NODES:
            return weighted(arriving, *_weight_matrix_and_bias(node, name, self.room), name, room)
        return _signal_behind(name, node, arriving, room)

    def _is_its_own_input(self, arriving: Signal) -> bool:
        """Whether a nested input alone reads an input of the whole graph.

        It gives the lanes of the external bus its own name then, so that the weights
        behind it stay with the nested instance.
        """
        if len(arriving.terms) != 1 or not arriving.is_plain:
            return False
        source = arriving.terms[0].source
        return not self.is_population(source) and self._readers[source] == 1


def _signal_behind(name: str, node: Any, arriving: Signal, room: DenseRoom) -> Signal:
    """Return the signal that a node without weights and state makes from the one it reads."""
    class_name = type(node).__name__
    if class_name == _SCALE_NODE_NAME:
        return scaled(arriving, _scale_vector(node, name), name, room)
    if class_name == _THRESHOLD_NODE_NAME:
        return compared(arriving, _threshold_vector(node, name), name, room)
    if class_name == _DELAY_NODE_NAME:
        return delayed(arriving, _delay_steps(node, name), name, room)
    if class_name == _FLATTEN_NODE_NAME:
        return require_width(arriving, _flatten_widths(node, name)[0], f"Flatten node {name!r}")
    if class_name in {"SCInputNode", "SCOutputNode"}:
        return arriving
    raise NirRefusal(f"node {name!r} of the type {class_name} has no counterpart in a circuit")


def lower_connections(
    walk: SignalWalk, populations: list[NeuronSpec], outputs: set[str]
) -> list[ConnectionSpec]:
    """Return the connections of a circuit that computes the same as the graph.

    Parameters
    ----------
    walk : SignalWalk
        Flattened graph.
    populations : list[NeuronSpec]
        Populations of the circuit in their order.
    outputs : set[str]
        Names of the graph's own outputs.

    Returns
    -------
    list[ConnectionSpec]
        Connections in the order of the populations, those that only the edge of a loop
        makes last.
        The first population needs none when it reads the only input as it is: the
        circuits feed it directly then.

    Raises
    ------
    NirRefusal
        The graph computes something that no circuit of populations and weighted
        connections does, or needs more weights than the limit; the text names the node.
    """
    signals = walk.signals()
    room = walk.room.for_connections()
    for name in sorted(outputs):
        _require_spikes(name, signals[name], walk)
    forward: list[ConnectionSpec] = []
    closing: list[ConnectionSpec] = []
    for population in populations:
        sources = walk.sources_of(population.name)
        ahead = [signals[name] for name in sources if name not in walk.recurrent_map]
        around = [signals[name] for name in sources if name in walk.recurrent_map]
        forward += _connections_of(population, ahead, room)
        closing += _connections_of(population, around, room)
    return _with_first_input(_joined(forward, closing, room), populations, room)


def _require_spikes(name: str, signal: Signal, walk: SignalWalk) -> None:
    """Refuse an output that reads anything but unchanged values of populations."""
    sources = [term.source for term in signal.terms]
    if not signal.is_plain or not all(map(walk.is_population, sources)):
        raise NirRefusal(
            f"output {name!r} reads {', '.join(map(repr, sources))} through nodes that a "
            "circuit leaves out; it gives out what its populations send, so the last node in "
            "front of an output must be a population"
        )


def _connections_of(
    population: NeuronSpec, arriving: list[Signal], room: DenseRoom
) -> list[ConnectionSpec]:
    """Return the connections that bring the arriving signals to a population."""
    connections = [
        connection
        for signal in arriving
        if signal.gate is not None
        for connection in _connections_from(population, signal, room)
    ]
    plain = [signal for signal in arriving if signal.gate is None]
    if plain:
        connections[:0] = _connections_from(population, added(plain, population.name, room), room)
    return connections


def _joined(
    forward: list[ConnectionSpec], closing: list[ConnectionSpec], room: DenseRoom
) -> list[ConnectionSpec]:
    """Return all connections, one for all paths that read a source in the same way.

    The edge of a loop delays a source by one step, and so may a Delay node on a path beside it.
    """
    joined = list(forward)
    places = {_reading(connection): place for place, connection in enumerate(forward)}
    for connection in closing:
        place = places.get(_reading(connection))
        if place is None or connection.destination_threshold is not None:
            joined.append(connection)
            continue
        first = joined[place]
        room.take(f"connection {first.src!r}->{first.dst!r}", first.weights.shape)
        biases = [part.bias for part in (first, connection) if part.bias is not None]
        joined[place] = replace(
            first,
            weights=first.weights + connection.weights,
            bias=sum(biases[1:], biases[0]) if biases else None,
        )
    return joined


def _reading(connection: ConnectionSpec) -> Hashable:
    """Return what two connections share that one connection can stand for."""
    return (
        connection.src,
        connection.dst,
        connection.delay_steps,
        threshold_key(connection.source_threshold),
        threshold_key(connection.destination_threshold),
    )


def _connections_from(
    population: NeuronSpec, signal: Signal, room: DenseRoom
) -> list[ConnectionSpec]:
    """Return one connection for every source of a signal; the first one brings the bias."""
    neurons = population.n_neurons
    if signal.width not in (None, 1, neurons):
        sources = ", ".join(repr(term.source) for term in signal.terms)
        raise NirRefusal(
            f"population {population.name!r} needs a signal of width {neurons} and gets width "
            f"{signal.width} from {sources}"
        )
    for term in signal.terms:
        room.take(
            f"connection {term.source!r}->{population.name!r}",
            (neurons, term.columns(signal.width) or neurons),
        )
    return [
        ConnectionSpec(
            src=term.source,
            dst=population.name,
            weights=_weights_of(term, signal.width, neurons),
            bias=None if index or signal.bias is None else _single(signal.bias, neurons),
            delay_steps=term.delay_steps,
            source_threshold=None
            if term.threshold is None
            else _single(term.threshold, term.columns(signal.width) or neurons),
            destination_threshold=None if signal.gate is None else _single(signal.gate, neurons),
        )
        for index, term in enumerate(signal.terms)
    ]


def _weights_of(term: SignalTerm, width: int | None, neurons: int) -> Array:
    """Return the weight matrix of a term, one row for every neuron."""
    columns = term.columns(width) or neurons
    gain = np.ones(1) if term.gain is None else term.gain
    if not term.is_matrix:
        gain = np.diag(_single(gain, columns))
    return np.broadcast_to(gain, (neurons, columns)).astype(np.float32)


def _single(values: Array, size: int) -> Array:
    """Return a vector of the size in single precision, one value standing for all."""
    return np.broadcast_to(values, (size,)).astype(np.float32)


def _with_first_input(
    connections: list[ConnectionSpec], populations: list[NeuronSpec], room: DenseRoom
) -> list[ConnectionSpec]:
    """Return the connections as the circuits read the external input.

    A circuit feeds the external lanes directly to its first population when no
    connection leads there. That is the identity from the only input of the graph; every
    other first population needs a connection, if only one that brings nothing.
    """
    names = {population.name for population in populations}
    external = {c.src: c.weights.shape[1] for c in connections if c.src not in names}
    first = [connection for connection in connections if connection.dst == populations[0].name]
    if len(external) == 1 and len(first) == 1 and _is_identity(first[0]):
        return [connection for connection in connections if connection is not first[0]]
    if external and not first:
        name, width = next(iter(external.items()))
        room.take(
            f"connection {name!r}->{populations[0].name!r}", (populations[0].n_neurons, width)
        )
        silent = np.zeros((populations[0].n_neurons, width), dtype=np.float32)
        return [ConnectionSpec(src=name, dst=populations[0].name, weights=silent), *connections]
    return connections


def _is_identity(connection: ConnectionSpec) -> bool:
    """Whether a connection brings the values of its source to a population as they are."""
    rows, columns = connection.weights.shape
    return (
        rows == columns
        and np.array_equal(connection.weights, np.eye(rows))
        and connection.bias is None
        and not connection.delay_steps
        and connection.source_threshold is None
        and connection.destination_threshold is None
    )

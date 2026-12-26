# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Steps of a network circuit

"""Bring the paths of a circuit into step with one another.

A population of a circuit keeps its spikes in a register, so another population reads
them one clock later. The simulation of a graph hands them on within the step. A
population behind others therefore starts later in the circuit, by as many steps as the
longest path in front of it has connections, and the values on shorter paths wait.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from ..hdl_gen._ident import comment_text
from .fpga_compilation_result import CircuitTiming, LateConnection
from .fpga_connection_routing import (
    _MAX_SYNTHESISABLE_DELAY_STEPS,
    DelayVector,
    connection_delays,
)
from .neuron_graph import ConnectionSpec, NeuronSpec
from .quantise_params import QuantisedGraph
from .refusals import NirRefusal


class _Edge(NamedTuple):
    """A connection between two populations and its shortest delay."""

    src: str
    dst: str
    delay: int


def plan_circuit_timing(graph: QuantisedGraph, *, sequential: bool = False) -> CircuitTiming:
    """Choose the first step of every population, as early as the paths allow.

    Parameters
    ----------
    graph : QuantisedGraph
        Network of the circuit. A weight of zero joins nothing.
    sequential : bool, default=False
        Whether the circuit computes the populations one after another within a step, so
        that a population reads what those before it send in the same step.

    Returns
    -------
    CircuitTiming
        The first steps. A loop with fewer steps of delay than connections cannot keep up
        with the graph; its connection with the longest delay is late. A graph whose
        connections learn, or whose paths would wait longer than a circuit keeps values, is
        not aligned.

    Raises
    ------
    NirRefusal
        A population would read itself within the step, or, in a sequential circuit, a
        population that stands behind it.
    """
    names = [population.name for population in graph.populations]
    unaligned = CircuitTiming(first_steps=dict.fromkeys(names, 0))
    if graph.timing == "registered":
        return unaligned
    if any(connection.plasticity is not None for connection in graph.connections):
        return replace(unaligned, reason="STDP pairs the spikes of one clock")
    edges = _population_edges(set(names), graph.connections)
    if sequential:
        _refuse_reading_ahead(names, edges)
        return replace(unaligned, aligned=True)
    timing = _aligned(names, edges)
    longest = max(
        timing.latency_steps,
        *(max(_waits(connection, timing)) for connection in graph.connections),
        0,
    )
    if longest > _MAX_SYNTHESISABLE_DELAY_STEPS:
        return replace(
            unaligned,
            reason=f"a value would have to wait {longest} steps for the longest path, more than "
            f"the {_MAX_SYNTHESISABLE_DELAY_STEPS} that a circuit keeps",
        )
    return timing


def connections_in_circuit(graph: QuantisedGraph, timing: CircuitTiming) -> list[ConnectionSpec]:
    """Return the connections with the steps that their values spend in registers.

    Parameters
    ----------
    graph : QuantisedGraph
        Network of the circuit.
    timing : CircuitTiming
        Its first steps.

    Returns
    -------
    list[ConnectionSpec]
        The connections of the graph. In an aligned circuit ``delay_steps`` counts the
        registers behind the output of the source, or behind the input of the circuit.
    """
    if not timing.aligned:
        return list(graph.connections)
    return [
        replace(connection, delay_steps=_waits(connection, timing))
        for connection in graph.connections
    ]


def timing_comments(timing: CircuitTiming) -> list[str]:
    """Return what the header of a circuit says about its steps.

    Parameters
    ----------
    timing : CircuitTiming
        Timing of the circuit.

    Returns
    -------
    list[str]
        Verilog comments: the meaning of the output, then every departure from the graph.
    """
    texts = timing.departures if timing.reason else (str(timing), *timing.departures)
    return [f"// Timing: {comment_text(text)}" for text in texts]


def start_lines(timing: CircuitTiming) -> list[str]:
    """Return the register that lets the later populations start.

    Parameters
    ----------
    timing : CircuitTiming
        First steps of the populations.

    Returns
    -------
    list[str]
        Verilog lines, none if all populations start at once.
    """
    steps = timing.latency_steps
    lines: list[str] = []
    if steps:
        kept = f"{{started[{steps - 2}:0], 1'b1}}" if steps > 1 else "1'b1"
        lines += [
            "    // Steps done, one bit for each: a later population waits for its first input",
            f"    reg [{steps - 1}:0] started;",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) started <= 0;",
            f"        else if (en) started <= {kept};",
            "    end",
            "",
        ]
    return lines


def step_enable(timing: CircuitTiming, population: str) -> str:
    """Return the Verilog condition of a clock on which a population computes a step.

    Parameters
    ----------
    timing : CircuitTiming
        First steps of the populations.
    population : str
        Name of the population.

    Returns
    -------
    str
        ``en``, for a later population together with its bit of ``started``.
    """
    first = timing.first_steps[population]
    return f"en & started[{first - 1}]" if first else "en"


def spike_bus_lines(
    populations: Sequence[NeuronSpec],
    timing: CircuitTiming,
    spike: Callable[[NeuronSpec, int], str],
) -> list[str]:
    """Return the drivers of the output bus, on which all populations show the same step.

    Parameters
    ----------
    populations : Sequence[NeuronSpec]
        Populations in the order of the bus.
    timing : CircuitTiming
        Their first steps.
    spike : Callable[[NeuronSpec, int], str]
        Name of the spike of one neuron.

    Returns
    -------
    list[str]
        Verilog lines.
    """
    lines: list[str] = []
    offset = 0
    for index, population in enumerate(populations):
        width = population.n_neurons
        spikes = [spike(population, neuron) for neuron in range(width)]
        wait = timing.latency_steps - timing.first_steps[population.name]
        if wait:
            name = f"spikes_{index}_hist"
            now = f"{{{', '.join(reversed(spikes))}}}"
            kept = f"{{{name}[{(wait - 1) * width - 1}:0], {now}}}" if wait > 1 else now
            lines.extend(
                [
                    f"    reg [{wait * width - 1}:0] {name};",
                    "    always @(posedge clk or negedge rst_n) begin",
                    f"        if (!rst_n) {name} <= 0;",
                    f"        else if (en) {name} <= {kept};",
                    "    end",
                ]
            )
            spikes = [f"{name}[{(wait - 1) * width + neuron}]" for neuron in range(width)]
        lines.extend(
            f"    assign spike_bus[{offset + neuron}] = {bit};" for neuron, bit in enumerate(spikes)
        )
        offset += width
    return lines


def _read_columns(connection: ConnectionSpec) -> list[bool]:
    return [bool(read) for read in np.any(np.asarray(connection.weights) != 0, axis=0)]


def _waits(connection: ConnectionSpec, timing: CircuitTiming) -> DelayVector:
    """Return the registers for each column, none for a column that nobody reads."""
    behind = timing.first_steps[connection.dst]
    if connection.src in timing.first_steps:
        behind -= timing.first_steps[connection.src] + 1
    return tuple(
        max(0, behind + delay) if read else 0
        for delay, read in zip(connection_delays(connection), _read_columns(connection))
    )


def _population_edges(names: set[str], connections: Sequence[ConnectionSpec]) -> list[_Edge]:
    edges = []
    for connection in connections:
        delays = [
            d for d, read in zip(connection_delays(connection), _read_columns(connection)) if read
        ]
        if connection.src in names and delays:
            edges.append(_Edge(connection.src, connection.dst, min(delays)))
    return edges


def _refuse_reading_ahead(names: list[str], edges: list[_Edge]) -> None:
    order = {name: index for index, name in enumerate(names)}
    for edge in edges:
        if not edge.delay and order[edge.src] >= order[edge.dst]:
            raise NirRefusal(
                f"Population {edge.dst!r} reads {edge.src!r} within the step, so {edge.src!r} "
                f"must stand in front of it in the graph"
            )


def _aligned(names: list[str], edges: list[_Edge]) -> CircuitTiming:
    """Return the earliest first steps, leaving a connection behind in each impossible loop."""
    edges = list(edges)
    left: list[tuple[_Edge, tuple[str, ...]]] = []
    first, loop = _first_steps(names, edges)
    while loop:
        late = max(reversed(loop), key=lambda edge: edge.delay)
        turn = loop.index(late) + 1
        order = tuple(edge.src for edge in (*loop[turn:], *loop[:turn]))
        if not late.delay:
            raise NirRefusal(
                f"The loop {' -> '.join((*order, order[0]))} has no delay, so its values would "
                "have to be known before they are computed"
            )
        edges.remove(late)
        left.append((late, order))
        first, loop = _first_steps(names, edges)
    late_connections = [
        LateConnection(edge.src, edge.dst, first[edge.src] + 1 - edge.delay - first[edge.dst], way)
        for edge, way in left
    ]
    return CircuitTiming(
        True, first, tuple(late for late in late_connections if late.extra_steps > 0)
    )


def _first_steps(names: list[str], edges: list[_Edge]) -> tuple[dict[str, int], list[_Edge]]:
    """Return the earliest first steps, or the edges of a loop that would push itself later."""
    leaving: dict[str, list[_Edge]] = {name: [] for name in names}
    for edge in edges:
        leaving[edge.src].append(edge)
    first = dict.fromkeys(names, 0)
    pushes = dict.fromkeys(names, 0)
    reached: dict[str, _Edge] = {}
    waiting = deque(names)
    while waiting:
        name = waiting.popleft()
        for edge in leaving[name]:
            if first[name] + 1 - edge.delay <= first[edge.dst]:
                continue
            first[edge.dst] = first[name] + 1 - edge.delay
            pushes[edge.dst] = pushes[name] + 1
            reached[edge.dst] = edge
            waiting.append(edge.dst)
            # A way with as many connections as populations passes one of them twice.
            loop = _loop_behind(edge.dst, reached) if pushes[edge.dst] >= len(names) else []
            if loop:
                return first, loop
    return first, []


def _loop_behind(name: str, reached: dict[str, _Edge]) -> list[_Edge]:
    """Return the loop that the way back from a population runs into, in its order."""
    way: list[_Edge] = []
    passed: dict[str, int] = {}
    while name in reached and name not in passed:
        passed[name] = len(way)
        way.append(reached[name])
        name = reached[name].src
    return way[passed[name] :][::-1] if name in passed else []

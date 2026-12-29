# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — connections of a circuit against the graph they come from

"""Compare the connections of a circuit with the graph that they were made from.

A graph and its connections must give every population the same input in every step, or
the graph is refused. The connections are computed here on their own, step by step, with
the populations of the simulator.
"""

from __future__ import annotations

import shutil
import time
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

nir = pytest.importorskip("nir")

from sc_neurocore.nir_bridge import ConnectionSpec, from_nir, from_scnetwork
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests.nir_circuit_runs import circuit_spikes

Edges = list[tuple[str, str]]
_STEPS = 12


def _cells(threshold: float = 0.5, width: int = 2) -> Any:
    """Return leaky neurons that halve their distance to the input in every step."""
    one = np.ones(width)
    return nir.LIF(tau=2 * one, r=one, v_leak=0 * one, v_threshold=threshold * one)


def _graph(nodes: dict[str, Any], edges: Edges, **ends: Any) -> Any:
    """Return a graph with the input ``input`` and the output ``output`` of two values."""
    given_ends = {"input": nir.Input(np.array([2])), "output": nir.Output(np.array([2]))}
    return nir.NIRGraph(nodes={**given_ends, **ends, **nodes}, edges=edges, type_check=False)


def _drive(steps: int = _STEPS) -> np.ndarray[Any, Any]:
    """Return two input values for every step, all multiples of a quarter."""
    return np.random.default_rng(7).integers(0, 9, size=(steps, 2)) / 4.0


def _simulated(graph: Any, drive: dict[str, np.ndarray[Any, Any]]) -> dict[str, list[list[float]]]:
    """Return what every population of the simulated graph sends in every step."""
    network = from_nir(graph)
    populations = [population.name for population in from_scnetwork(network).populations]
    probes = {f"probe {name}": nir.Output(np.array([2])) for name in populations}
    nodes = {**graph.nodes, **probes}
    edges = [*graph.edges, *((name, f"probe {name}") for name in populations)]
    probed = from_nir(nir.NIRGraph(nodes=nodes, edges=edges, type_check=False))
    sent: dict[str, list[list[float]]] = {name: [] for name in populations}
    for step in range(len(next(iter(drive.values())))):
        values = probed.step({name: steps[step] for name, steps in drive.items()})
        for name in populations:
            sent[name].append(values[f"probe {name}"].tolist())
    return sent


def _brought(connection: ConnectionSpec, sent: list[Any], step: int) -> np.ndarray[Any, Any]:
    """Return what a connection brings in one step from the values its source has sent."""
    columns = connection.weights.shape[1]
    delays = np.broadcast_to(np.asarray(connection.delay_steps), (columns,))
    source = np.array(
        [sent[step - delay][index] if delay <= step else 0.0 for index, delay in enumerate(delays)]
    )
    if connection.source_threshold is not None:
        source = (source > connection.source_threshold).astype(float)
    total = np.asarray(connection.weights, dtype=float) @ source
    if connection.bias is not None:
        total = total + connection.bias
    if connection.destination_threshold is not None:
        total = (total > connection.destination_threshold).astype(float)
    return np.asarray(total)


def _computed(graph: Any, drive: dict[str, np.ndarray[Any, Any]]) -> dict[str, list[list[float]]]:
    """Return what every population sends when the connections alone feed it."""
    network = from_nir(graph)
    lowered = from_scnetwork(network)
    sent: dict[str, list[Any]] = {name: list(values) for name, values in drive.items()}
    sent.update({population.name: [] for population in lowered.populations})
    for step in range(len(next(iter(drive.values())))):
        for index, population in enumerate(lowered.populations):
            feeding = [c for c in lowered.connections if c.dst == population.name]
            arriving = np.zeros(population.n_neurons)
            if index == 0 and not feeding:
                arriving = drive[lowered.input_pop][step]
            for connection in feeding:
                arriving = arriving + _brought(connection, sent[connection.src], step)
            sent[population.name].append(network.nodes[population.name].forward(arriving).tolist())
    return {population.name: sent[population.name] for population in lowered.populations}


_DOUBLE = nir.Linear(np.array([[2.0, 0.5], [-0.5, 1.0]]))
_HALF = nir.Affine(np.array([[0.5, 0.0], [0.25, 0.5]]), np.array([0.25, -0.25]))
_BACK = nir.Linear(np.array([[0.0, -1.0], [0.75, 0.0]]))
_SCALE = nir.Scale(np.array([0.5, 3.0]))
_LEVEL = nir.Threshold(np.array([0.75, 0.5]))
_BEFORE_ZERO = nir.Threshold(np.array([-0.5, 0.5]))
_WAIT = nir.Delay(np.array([1.0, 3.0]))
_ALIKE = nir.Delay(np.array([2.0, 2.0]))
_ONE = nir.Delay(np.array([1.0, 1.0]))
_RAISED = nir.Affine(np.array([[0.0, 1.0], [0.75, 0.0]]), np.array([0.5, 0.25]))
#: Population ``a`` reaches ``b`` one step late twice: over the delay, and over ``x`` in the loop.
_BESIDE_A_LOOP: Edges = [("a", "d"), ("d", "v"), ("v", "b"), ("a", "x"), ("b", "x"), ("x", "b")]
_BESIDE_A_LOOP += [("input", "a"), ("b", "output")]

GRAPHS: dict[str, tuple[dict[str, Any], Edges]] = {
    "two weights into one population": (
        {"w": _DOUBLE, "v": _HALF, "a": _cells()},
        [("input", "w"), ("input", "v"), ("w", "a"), ("v", "a"), ("a", "output")],
    ),
    "a weight beside a direct edge": (
        {"w": _DOUBLE, "a": _cells()},
        [("input", "w"), ("w", "a"), ("input", "a"), ("a", "output")],
    ),
    "two weights in a row": (
        {"v": _HALF, "w": _DOUBLE, "a": _cells()},
        [("input", "v"), ("v", "w"), ("w", "a"), ("a", "output")],
    ),
    "a skip connection": (
        {"a": _cells(), "w": _DOUBLE, "v": _HALF, "b": _cells()},
        [("input", "a"), ("a", "w"), ("w", "b"), ("input", "v"), ("v", "b"), ("b", "output")],
    ),
    "two biases into one population": (
        {"w": _HALF, "v": nir.Affine(_DOUBLE.weight, np.array([-0.5, 1.0])), "a": _cells()},
        [("input", "w"), ("input", "v"), ("w", "a"), ("v", "a"), ("a", "output")],
    ),
    "two biases in a row": (
        {"w": _HALF, "v": nir.Affine(_DOUBLE.weight, np.array([-0.5, 1.0])), "a": _cells()},
        [("input", "w"), ("w", "v"), ("v", "a"), ("a", "output")],
    ),
    "one weight behind two populations": (
        {"a": _cells(), "b": _cells(1.0), "w": _DOUBLE, "c": _cells()},
        [
            ("input", "a"),
            ("input", "b"),
            ("a", "w"),
            ("b", "w"),
            ("w", "c"),
            ("c", "output"),
        ],
    ),
    "populations without weights between them": (
        {"a": _cells(), "s": _SCALE, "b": _cells(), "c": _cells(0.25)},
        [("input", "a"), ("a", "s"), ("s", "b"), ("b", "c"), ("c", "output")],
    ),
    "a loop with scale and delay": (
        {"w": _DOUBLE, "a": _cells(), "d": _WAIT, "r": _BACK, "s": _SCALE},
        [("input", "w"), ("w", "a"), ("a", "d"), ("d", "r"), ("r", "s"), ("s", "a")]
        + [("a", "output")],
    ),
    "a loop without weights": (
        {"w": _DOUBLE, "a": _cells()},
        [("input", "w"), ("w", "a"), ("a", "a"), ("a", "output")],
    ),
    "a loop into the population that reads the input": (
        {"a": _cells(), "r": _BACK},
        [("input", "a"), ("a", "r"), ("r", "a"), ("a", "output")],
    ),
    "a scale in front of a threshold": (
        {"s": _SCALE, "t": _LEVEL, "w": _DOUBLE, "a": _cells()},
        [("input", "s"), ("s", "t"), ("t", "w"), ("w", "a"), ("a", "output")],
    ),
    "a scale behind a threshold": (
        {"t": _LEVEL, "s": _SCALE, "w": _DOUBLE, "a": _cells()},
        [("input", "t"), ("t", "s"), ("s", "w"), ("w", "a"), ("a", "output")],
    ),
    "two weights behind one threshold": (
        {"t": _LEVEL, "w": _DOUBLE, "v": _HALF, "a": _cells()},
        [("input", "t"), ("t", "w"), ("t", "v"), ("w", "a"), ("v", "a"), ("a", "output")],
    ),
    "two thresholds of one source": (
        {"t": _LEVEL, "w": _DOUBLE, "u": _BEFORE_ZERO, "v": _HALF, "a": _cells()},
        [("input", "t"), ("t", "w"), ("w", "a")]
        + [("input", "u"), ("u", "v"), ("v", "a"), ("a", "output")],
    ),
    "a threshold behind weights beside other weights": (
        {"v": _HALF, "t": _LEVEL, "w": _BACK, "a": _cells()},
        [("input", "v"), ("v", "t"), ("t", "a"), ("input", "w"), ("w", "a"), ("a", "output")],
    ),
    "a threshold behind weights that change nothing": (
        {"w": nir.Linear(np.eye(2)), "t": _LEVEL, "a": _cells()},
        [("input", "w"), ("w", "t"), ("t", "a"), ("a", "output")],
    ),
    "a delay behind a threshold behind weights": (
        {"w": _HALF, "t": _LEVEL, "d": _ALIKE, "a": _cells()},
        [("input", "w"), ("w", "t"), ("t", "d"), ("d", "a"), ("a", "output")],
    ),
    "a delay behind a threshold below zero that a factor removes": (
        {"t": _BEFORE_ZERO, "s": nir.Scale(np.array([0.0, 3.0])), "d": _WAIT, "a": _cells()},
        [("input", "t"), ("t", "s"), ("s", "d"), ("d", "a"), ("a", "output")],
    ),
    "a factor of one behind a threshold behind weights": (
        {"w": _DOUBLE, "t": _LEVEL, "s": nir.Scale(np.ones(2)), "a": _cells()},
        [("input", "w"), ("w", "t"), ("t", "s"), ("s", "a"), ("a", "output")],
    ),
    "delays on both sides of the weights": (
        {"a": _cells(), "d": _WAIT, "w": _DOUBLE, "e": _ALIKE, "b": _cells()},
        [("input", "a"), ("a", "d"), ("d", "w"), ("w", "e"), ("e", "b"), ("b", "output")],
    ),
    "a delay of the input": (
        {"d": _WAIT, "w": _DOUBLE, "a": _cells(), "v": _HALF, "b": _cells()},
        [("input", "d"), ("d", "w"), ("w", "a"), ("input", "v"), ("v", "b"), ("a", "output")],
    ),
    "a delay and a threshold of the input": (
        {"t": _LEVEL, "d": nir.Delay(np.array([1.0, 0.0])), "w": _HALF, "a": _cells()},
        [("input", "t"), ("t", "d"), ("d", "w"), ("w", "a"), ("a", "output")],
    ),
    "a threshold and a delay of the spikes": (
        {"a": _cells(), "t": _LEVEL, "d": _WAIT, "w": _HALF, "b": _cells()},
        [("input", "a"), ("a", "t"), ("t", "d"), ("d", "w"), ("w", "b"), ("b", "output")],
    ),
    "a population that reads nothing in front of one that reads": (
        {"free": _cells(), "w": _DOUBLE, "a": _cells(), "v": _HALF},
        [("input", "w"), ("w", "a"), ("free", "v"), ("v", "a"), ("a", "output")],
    ),
    "a loop beside a delay of one step": (
        {"a": _cells(), "b": _cells(), "x": _DOUBLE, "d": _ONE, "v": _BACK},
        _BESIDE_A_LOOP,
    ),
    "a loop beside a delay of one step, both with a bias": (
        {"a": _cells(), "b": _cells(), "x": _HALF, "d": _ONE, "v": _RAISED},
        _BESIDE_A_LOOP,
    ),
    "one value for all neurons": (
        {"sum": nir.Affine(np.array([[1.0, 0.5]]), np.array([0.25])), "a": _cells()},
        [("input", "sum"), ("sum", "a"), ("a", "output")],
    ),
}


@pytest.mark.parametrize("name", GRAPHS)
def test_the_connections_compute_what_the_graph_computes(name: str) -> None:
    """No edge, bias, factor or threshold on the way between two populations is lost."""
    graph = _graph(*GRAPHS[name])
    drive = {"input": _drive()}

    simulated = _simulated(graph, drive)

    assert _computed(graph, drive) == simulated
    assert all(np.sum(sent) > 0 for population, sent in simulated.items() if population != "free")


def _two_inputs() -> tuple[Any, dict[str, np.ndarray[Any, Any]]]:
    """Return a graph whose populations read an input of their own each, with values for both."""
    nodes = {"a": _cells(), "d": _WAIT, "w": _DOUBLE, "b": _cells()}
    edges = [("input", "a"), ("other", "d"), ("d", "w"), ("w", "b"), ("b", "output")]
    graph = _graph(nodes, edges, other=nir.Input(np.array([2])))
    return graph, {"input": _drive(), "other": _drive()[::-1]}


def test_two_inputs_of_a_graph_keep_their_own_connections() -> None:
    """The first population reads its input over a connection as soon as there are two."""
    graph, drive = _two_inputs()

    connections = from_scnetwork(from_nir(graph)).connections

    assert sorted((c.src, c.dst) for c in connections) == [("input", "a"), ("other", "b")]
    assert _computed(graph, drive) == _simulated(graph, drive)


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog/vvp not installed")
@pytest.mark.parametrize("interconnect", ["direct", "folded"])
def test_two_inputs_of_a_graph_keep_their_own_lanes(tmp_path: Path, interconnect: Any) -> None:
    """The circuit reads the inputs side by side in the order of the connections."""
    graph, drive = _two_inputs()
    names = [connection.src for connection in from_scnetwork(from_nir(graph)).connections]
    lanes = np.hstack([drive[name] for name in names])

    spikes = circuit_spikes(graph, lanes, tmp_path / "circuit", interconnect)

    assert spikes == _simulated(graph, drive)


def test_connections_around_a_loop_follow_those_that_lead_forward() -> None:
    """The lanes of the external inputs and the order of the weights rest on this order."""
    nodes = {"a": _cells(), "r": _BACK, "w": _DOUBLE, "b": _cells(), "v": _HALF}
    edges = [("input", "a"), ("a", "r"), ("r", "a"), ("a", "w"), ("w", "b"), ("b", "v")]
    graph = _graph(nodes, [*edges, ("v", "a"), ("b", "output")])

    connections = from_scnetwork(from_nir(graph)).connections

    ends = [(c.src, c.dst, c.delay_steps) for c in connections]
    assert ends == [("input", "a", 0), ("a", "b", 0), ("a", "a", 1), ("b", "a", 1)]


def test_no_order_of_the_edges_leaves_two_connections_that_one_can_stand_for() -> None:
    """The order decides which edge closes the loop, and with it what arrives a step later."""
    nodes = GRAPHS["a loop beside a delay of one step"][0]
    drive = {"input": _drive()}
    ways = set()
    for edges in permutations(_BESIDE_A_LOOP[:6]):
        graph = _graph(nodes, [*edges, *_BESIDE_A_LOOP[6:]])
        ends = [(c.src, c.dst, c.delay_steps) for c in from_scnetwork(from_nir(graph)).connections]
        assert len(ends) == len(set(ends))
        if tuple(ends) not in ways:
            assert _computed(graph, drive) == _simulated(graph, drive)
        ways.add(tuple(ends))

    assert ways == {
        (("a", "b", 1), ("b", "b", 1)),
        (("a", "b", 1), ("a", "b", 0), ("b", "b", 1)),
        (("a", "b", 0), ("b", "b", 1), ("a", "b", 1)),
    }


@pytest.mark.parametrize(
    ("wait", "level", "ends"),
    [
        (_ONE, _LEVEL, [("a", "b", 1), ("b", "b", 1)]),
        (_ONE, _BEFORE_ZERO, [("a", "b", 1), ("a", "b", 1), ("b", "b", 1)]),
        (_ALIKE, _LEVEL, [("a", "b", 2), ("a", "b", 1), ("b", "b", 1)]),
    ],
    ids=["alike", "another threshold", "another delay"],
)
def test_a_loop_shares_a_connection_only_with_a_path_that_reads_alike(
    wait: Any, level: Any, ends: list[tuple[str, str, int]]
) -> None:
    """Paths with another threshold or delay keep connections of their own."""
    nodes = {"a": _cells(), "b": _cells(), "t": _LEVEL, "d": wait, "v": _BACK, "u": level}
    edges = [("a", "t"), ("t", "d"), ("d", "v"), ("v", "b"), ("a", "u"), ("u", "x")]
    edges += [("b", "x"), ("x", "b"), ("input", "a"), ("b", "output")]
    graph = _graph({**nodes, "x": _DOUBLE}, edges)
    drive = {"input": _drive()}

    connections = from_scnetwork(from_nir(graph)).connections

    assert [(c.src, c.dst, c.delay_steps) for c in connections] == ends
    assert _computed(graph, drive) == _simulated(graph, drive)


def test_the_results_of_two_thresholds_stay_two_connections() -> None:
    """Two sums that are compared one by one are not one sum that is compared once.

    The input does not reach the loop, so the loop is opened at ``v``, the first node of it,
    and at ``h``. Both paths from ``a`` to ``b`` arrive one step late then, one of them over
    the edge that closes the loop.
    """
    raised = nir.Affine(_BACK.weight, np.array([1.0, 1.0]))
    nodes = {"v": _DOUBLE, "h": _LEVEL, "b": _cells(), "g": _LEVEL, "a": _cells(), "x": _DOUBLE}
    edges = [("a", "x"), ("a", "v"), ("w", "a"), ("v", "g"), ("h", "b"), ("g", "b"), ("b", "w")]
    edges += [("x", "h"), ("input", "c"), ("c", "output")]
    graph = _graph({**nodes, "w": raised, "c": _cells()}, edges)
    drive = {"input": _drive()}

    network = from_nir(graph)
    connections = from_scnetwork(network).connections

    assert sorted(network._recurrent_map.values()) == ["a", "h"]
    both = [c for c in connections if (c.src, c.dst, c.delay_steps) == ("a", "b", 1)]
    level = _LEVEL.threshold.tolist()
    assert [np.asarray(c.destination_threshold).tolist() for c in both] == [level, level]
    assert _computed(graph, drive) == _simulated(graph, drive)


def test_the_time_for_the_connections_grows_with_the_graph_like_its_import() -> None:
    """A row of 16,000 factors takes less processor time to walk than four imports of it."""
    names = ["input", *(f"s{index}" for index in range(16_000)), "a", "output"]
    factors = [nir.Scale(np.full(2, value)) for value in (0.5, 2.0)]
    nodes = {name: factors[index % 2] for index, name in enumerate(names[1:-2])}
    graph = _graph({**nodes, "a": _cells()}, list(zip(names, names[1:])))

    start = time.process_time()
    network = from_nir(graph)
    imported = time.process_time()
    connections = from_scnetwork(network).connections
    lowered = time.process_time()

    assert connections == []
    assert lowered - imported < 4 * (imported - start)


def test_the_connections_follow_nested_graphs() -> None:
    """A nested graph in the middle of a network keeps the edges on both of its sides."""
    inner = _graph(
        {"w": _DOUBLE, "n": _cells(), "v": _HALF}, [("input", "w"), ("w", "n"), ("n", "v")]
    )
    inner = _graph(inner.nodes, [*inner.edges, ("v", "output")])
    nodes = {"a": _cells(), "in": inner, "b": _cells(), "again": inner, "c": _cells()}
    edges = [("input", "a"), ("a", "in"), ("in", "b"), ("b", "again"), ("again", "c")]
    graph = _graph(nodes, [*edges, ("c", "output")])
    lowered = from_scnetwork(from_nir(graph))

    ends = [(connection.src, connection.dst) for connection in lowered.connections]

    assert ends == [("a", "in__n"), ("in__n", "b"), ("b", "again__n"), ("again__n", "c")]
    flat = _graph(
        {"a": _cells(), "w": _DOUBLE, "n": _cells(), "v": _HALF, "b": _cells()},
        [("input", "a"), ("a", "w"), ("w", "n"), ("n", "v"), ("v", "b"), ("b", "output")],
    )
    for found, expected in zip(lowered.connections, from_scnetwork(from_nir(flat)).connections):
        assert found.weights.tolist() == expected.weights.tolist()


@pytest.mark.parametrize("readers", [1, 2])
def test_an_input_of_the_graph_keeps_its_name_when_several_nodes_read_it(readers: int) -> None:
    """Two nested graphs behind one input read the same lanes of the external bus."""
    inner = _graph({"w": _DOUBLE}, [("input", "w"), ("w", "output")])
    names = ["first", "second"][:readers]
    nodes = {name: inner for name in names}
    edges = [edge for name in names for edge in (("input", name), (name, "a"))]
    graph = _graph({**nodes, "a": _cells()}, [*edges, ("a", "output")])

    connections = from_scnetwork(from_nir(graph)).connections

    assert [connection.src for connection in connections] == [
        "first__input" if readers == 1 else "input"
    ]
    assert connections[0].weights.tolist() == (readers * _DOUBLE.weight).tolist()


def test_a_nested_graph_behind_other_nodes_reads_what_they_send() -> None:
    """The input of a nested graph stands for the scaled sum of two weights."""
    inner = _graph({"w": _DOUBLE}, [("input", "w"), ("w", "output")])
    nodes = {"v": _BACK, "u": _HALF, "s": _SCALE, "in": inner, "a": _cells()}
    edges = [("input", "v"), ("v", "s"), ("input", "u"), ("u", "s"), ("s", "in"), ("in", "a")]
    graph = _graph(nodes, [*edges, ("a", "output")])

    connections = from_scnetwork(from_nir(graph)).connections

    weights = _DOUBLE.weight @ np.diag(_SCALE.scale) @ (_BACK.weight + _HALF.weight)
    assert [(c.src, c.dst, c.weights.tolist()) for c in connections] == [
        ("input", "a", weights.tolist())
    ]


#: Two connections between the same nodes, which an SC-NIR document does not hold.
_TWICE = {"two thresholds of one source", "a threshold behind weights beside other weights"}


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog/vvp not installed")
@pytest.mark.parametrize("interconnect", ["direct", "folded"])
@pytest.mark.parametrize("name", sorted(GRAPHS.keys() - _TWICE))
def test_the_circuit_spikes_like_the_graph(name: str, interconnect: Any, tmp_path: Path) -> None:
    """In every step of the graph both circuits give out the spikes of the simulation."""
    graph = _graph(*GRAPHS[name])

    spikes = circuit_spikes(graph, _drive(), tmp_path / "circuit", interconnect)

    assert spikes == _simulated(graph, {"input": _drive()})


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog/vvp not installed")
@pytest.mark.parametrize("weight", [0.0, 2.0], ids=["bias alone", "bias beside spikes"])
def test_a_bias_drives_neurons_of_a_network_on_the_event_bus(tmp_path: Path, weight: float) -> None:
    """The sum of a neuron is computed also when no spike and no input belongs to it."""
    width = 33
    spread = weight * np.diag(np.arange(width) % 2.0)
    nodes = {
        "first": nir.Affine(weight * np.eye(width), np.ones(width)),
        "a": _cells(width=width),
        "second": nir.Affine(spread, np.full(width, 0.75)),
        "b": _cells(width=width),
    }
    ends = {"input": nir.Input(np.array([width])), "output": nir.Output(np.array([width]))}
    names = ["input", *nodes, "output"]
    graph = _graph(nodes, list(zip(names, names[1:])), **ends)
    drive = np.zeros((_STEPS, width))

    spikes = circuit_spikes(graph, drive, tmp_path / "circuit")

    assert spikes == _simulated(graph, {"input": drive})
    assert np.any(spikes["b"])


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog/vvp not installed")
def test_a_network_on_the_event_bus_keeps_every_edge(tmp_path: Path) -> None:
    """A network of 70 neurons reads its input over a weight and over a direct edge."""
    width = 35
    nodes = {
        "w": nir.Linear(np.eye(width)[::-1] / 2),
        "a": _cells(width=width),
        "v": nir.Linear(np.eye(width)),
        "s": nir.Scale(np.full(width, 0.5)),
        "b": _cells(0.25, width),
    }
    edges = [("input", "w"), ("w", "a"), ("input", "a"), ("a", "v"), ("a", "s")]
    edges += [("v", "b"), ("s", "b"), ("b", "output")]
    ends = {
        name: end(np.array([width])) for name, end in (("input", nir.Input), ("output", nir.Output))
    }
    graph = _graph(nodes, edges, **ends)
    drive = np.random.default_rng(3).integers(0, 5, size=(_STEPS, width)) / 4.0

    spikes = circuit_spikes(graph, drive, tmp_path / "circuit")

    assert spikes == _simulated(graph, {"input": drive})
    assert 0 < np.sum(spikes["b"]) < width * _STEPS


_NEGATIVE = nir.Scale(np.array([1.0, -2.0]))
_REFUSED: dict[str, tuple[dict[str, Any], Edges, str]] = {
    "weights in front of the output": (
        {"a": _cells(), "w": _DOUBLE},
        [("input", "a"), ("a", "w"), ("w", "output")],
        "output 'output' reads 'a' through nodes that a circuit leaves out; it gives out what its "
        "populations send, so the last node in front of an output must be a population",
    ),
    "a threshold in front of the output": (
        {"a": _cells(), "t": _LEVEL},
        [("input", "a"), ("a", "t"), ("t", "output")],
        "output 'output' reads 'a' through nodes that a circuit leaves out; it gives out what its "
        "populations send, so the last node in front of an output must be a population",
    ),
    "a delay in front of the output": (
        {"a": _cells(), "d": _ALIKE},
        [("input", "a"), ("a", "d"), ("d", "output")],
        "output 'output' reads 'a' through nodes that a circuit leaves out; it gives out what its "
        "populations send, so the last node in front of an output must be a population",
    ),
    "the input at the output": (
        {"a": _cells()},
        [("input", "a"), ("a", "output"), ("input", "output")],
        "output 'output' reads 'a', 'input' through nodes that a circuit leaves out; it gives out "
        "what its populations send, so the last node in front of an output must be a population",
    ),
    "a loop without a population": (
        {"s": _SCALE, "w": _DOUBLE, "v": _HALF, "a": _cells()},
        [("input", "s"), ("s", "w"), ("w", "s"), ("w", "v"), ("v", "a"), ("a", "output")],
        "the loop through 'w', 's' passes no neuron population; a circuit keeps values from step "
        "to step only there",
    ),
    "a threshold over two sources": (
        {"a": _cells(), "w": _DOUBLE, "t": _LEVEL, "b": _cells()},
        [("input", "a"), ("a", "w"), ("w", "t"), ("input", "t"), ("t", "b"), ("b", "output")],
        "Threshold node 't' compares the sum of 'a', 'input'; a circuit compares what one "
        "connection brings",
    ),
    "a threshold behind a negative factor": (
        {"s": _NEGATIVE, "t": _LEVEL, "a": _cells()},
        [("input", "s"), ("s", "t"), ("t", "a"), ("a", "output")],
        "Threshold node 't' compares a value that is scaled by -2; a circuit compares the source "
        "itself, so the factor in front of a Threshold must be greater than zero",
    ),
    "a threshold behind a factor of zero": (
        {"s": nir.Scale(np.array([1.0, 0.0])), "t": _LEVEL, "a": _cells()},
        [("input", "s"), ("s", "t"), ("t", "a"), ("a", "output")],
        "Threshold node 't' compares a value that is scaled by 0; a circuit compares the source "
        "itself, so the factor in front of a Threshold must be greater than zero",
    ),
    "weights behind a threshold behind weights": (
        {"w": _DOUBLE, "t": _LEVEL, "v": _HALF, "a": _cells()},
        [("input", "w"), ("w", "t"), ("t", "v"), ("v", "a"), ("a", "output")],
        "weight node 'v' reads the result of a Threshold that a circuit can only send to a "
        "population as it is",
    ),
    "a factor behind a threshold behind weights": (
        {"w": _DOUBLE, "t": _LEVEL, "s": _SCALE, "a": _cells()},
        [("input", "w"), ("w", "t"), ("t", "s"), ("s", "a"), ("a", "output")],
        "Scale node 's' reads the result of a Threshold that a circuit can only send to a "
        "population as it is",
    ),
    "a sum with a threshold behind weights": (
        {"w": _DOUBLE, "t": _LEVEL, "v": _HALF, "a": _cells()},
        [("input", "w"), ("w", "t"), ("t", "v"), ("input", "v"), ("v", "a"), ("a", "output")],
        "node 'v' adds the result of a Threshold to other values; a circuit can only send it to a "
        "population as it is",
    ),
    "a delay behind a bias": (
        {"a": _cells(), "w": _HALF, "d": _ALIKE, "b": _cells()},
        [("input", "a"), ("a", "w"), ("w", "d"), ("d", "b"), ("b", "output")],
        "Delay node 'd' holds back a bias or a threshold below zero, which a circuit applies from "
        "the first step; put the delay in front of the weights",
    ),
    "a delay behind a threshold below zero": (
        {"a": _cells(), "t": _BEFORE_ZERO, "d": _ALIKE, "b": _cells()},
        [("input", "a"), ("a", "t"), ("t", "d"), ("d", "b"), ("b", "output")],
        "Delay node 'd' holds back a bias or a threshold below zero, which a circuit applies from "
        "the first step; put the delay in front of the weights",
    ),
    "a delay behind weights and a threshold below zero": (
        {"a": _cells(), "w": _DOUBLE, "t": _BEFORE_ZERO, "d": _ALIKE, "b": _cells()},
        [("input", "a"), ("a", "w"), ("w", "t"), ("t", "d"), ("d", "b"), ("b", "output")],
        "Delay node 'd' holds back a bias or a threshold below zero, which a circuit applies from "
        "the first step; put the delay in front of the weights",
    ),
    "a delay behind a scaled threshold below zero": (
        {"a": _cells(), "t": _BEFORE_ZERO, "s": _SCALE, "d": _ALIKE, "b": _cells()},
        [("input", "a"), ("a", "t"), ("t", "s"), ("s", "d"), ("d", "b"), ("b", "output")],
        "Delay node 'd' holds back a bias or a threshold below zero, which a circuit applies from "
        "the first step; put the delay in front of the weights",
    ),
    "a delay behind weights of a threshold below zero": (
        {"a": _cells(), "t": _BEFORE_ZERO, "w": _DOUBLE, "d": _ALIKE, "b": _cells()},
        [("input", "a"), ("a", "t"), ("t", "w"), ("w", "d"), ("d", "b"), ("b", "output")],
        "Delay node 'd' holds back a bias or a threshold below zero, which a circuit applies from "
        "the first step; put the delay in front of the weights",
    ),
    "a sum of two widths": (
        {"a": _cells(), "b": _cells(width=3), "w": _DOUBLE, "c": _cells()},
        [("input", "a"), ("a", "w"), ("b", "w"), ("w", "c"), ("c", "output")],
        "node 'w' adds signals of the widths [2, 3]",
    ),
}


@pytest.mark.parametrize("name", _REFUSED)
def test_a_node_that_no_circuit_computes_is_named(name: str) -> None:
    """The refusal says which node it is and what a circuit does instead."""
    nodes, edges, reason = _REFUSED[name]

    with pytest.raises(NirRefusal) as refused:
        from_scnetwork(from_nir(_graph(nodes, edges)))

    assert str(refused.value) == reason


_QUARTERS = st.integers(-8, 8).map(lambda number: number / 4.0)
_PAIRS = st.tuples(_QUARTERS, _QUARTERS).map(np.array)
_MATRICES = st.tuples(_PAIRS, _PAIRS).map(np.array)
_MIDDLE = st.one_of(
    st.builds(nir.Linear, _MATRICES),
    st.builds(nir.Affine, _MATRICES, _PAIRS),
    st.builds(nir.Scale, _PAIRS),
    st.builds(nir.Threshold, _PAIRS),
    st.builds(
        lambda steps: nir.Delay(np.array(steps, dtype=float)), st.tuples(*[st.integers(0, 3)] * 2)
    ),
    st.builds(_cells),
)


@st.composite
def _any_graph(draw: st.DrawFn) -> Any:
    """Draw up to six nodes that read earlier ones, a population behind them and a loop."""
    middle = draw(st.lists(_MIDDLE, min_size=1, max_size=6))
    nodes = {f"n{index}": node for index, node in enumerate(middle)}
    names = ["input", *nodes]
    edges = []
    for index, name in enumerate(nodes, start=1):
        sources = draw(st.sets(st.sampled_from(names[:index]), min_size=1, max_size=2))
        edges += [(source, name) for source in sorted(sources)]
    edges += [(names[-1], "last"), ("last", "output")]
    if draw(st.booleans()):
        edges.append(("last", draw(st.sampled_from([*nodes, "last"]))))
    return _graph({**nodes, "last": _cells()}, edges)


@settings(max_examples=150, deadline=None)
@given(graph=_any_graph())
def test_any_graph_is_computed_exactly_or_refused(graph: Any) -> None:
    """Whatever the nodes and edges are, no population gets another input than in the graph."""
    drive = {"input": _drive(8)}
    try:
        from_scnetwork(from_nir(graph))
    except NirRefusal:
        return

    simulated = _simulated(graph, drive)

    assert _computed(graph, drive) == simulated

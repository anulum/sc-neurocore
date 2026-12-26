# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Names, cycles and widths of executed NIR graphs

"""Run and export NIR graphs whose names, length or widths are unusual."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep
from typing import Any

import nir
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.nir_bridge import from_nir, to_nir
from sc_neurocore.nir_bridge.node_map import (
    SCFlattenNode,
    SCInputNode,
    SCOutputNode,
    SCScaleNode,
)
from sc_neurocore.nir_bridge.parser import SCNetwork
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tools.host_limits import time_limit

Edges = list[tuple[str, str]]


def _graph(nodes: dict[str, Any], edges: Edges, width: int = 2) -> Any:
    """Return a graph between one input and one output of the same width."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([width])}),
            **nodes,
            "output": nir.Output({"output": np.array([width])}),
        },
        edges=edges,
    )


def _scale(factor: float, width: int = 2) -> Any:
    """Return a node that multiplies each lane by one factor."""
    return nir.Scale(np.full(width, factor))


def _values(network: Any, x: list[float], steps: int) -> list[list[float]]:
    """Return the output of a network in every step for a constant input."""
    return [step.tolist() for step in network.run({"input": np.array(x)}, steps)["output"]]


def _loop(third: str) -> Any:
    """Return a graph with one feedback loop whose third node has the given name."""
    return _graph(
        {"x": _scale(1.0), "y": nir.Linear(np.eye(2) * 0.5), third: _scale(3.0)},
        [("input", "x"), ("x", "y"), ("y", "x"), ("x", third), (third, "output")],
    )


@pytest.mark.parametrize("third", ["z", "_delay_y_to_x", "_delay_"])
def test_no_node_name_changes_what_a_loop_computes(third: str) -> None:
    """The state added for a loop takes a name that the graph does not use."""
    network = from_nir(_loop(third))
    assert _values(network, [1.0, 1.0], 3) == [[3.0, 3.0], [4.5, 4.5], [5.25, 5.25]]


@pytest.mark.parametrize("third", ["z", "_delay_y_to_x", "_delay_"])
def test_no_node_name_loses_an_exported_edge(third: str) -> None:
    """An exported loop has the edges of its source and computes the same again."""
    exported = to_nir(from_nir(_loop(third)))
    assert exported.edges == _loop(third).edges
    assert _values(from_nir(exported), [1.0, 1.0], 2) == [[3.0, 3.0], [4.5, 4.5]]


def test_a_delay_steps_aside_for_every_node_name_in_its_way() -> None:
    """The first two names for the state of the loop belong to nodes of the graph."""
    edges = [("input", "a"), ("a", "a"), ("a", "_delay_a_to_a")]
    edges += [("_delay_a_to_a", "_delay_a_to_a_"), ("_delay_a_to_a_", "output")]
    factors = {"a": 0.5, "_delay_a_to_a": 3.0, "_delay_a_to_a_": 2.0}
    network = from_nir(
        _graph({name: _scale(factor, 1) for name, factor in factors.items()}, edges, 1)
    )
    # The loop gives 0.5 and then 0.5 * (1 + 0.5); the two nodes behind it multiply by six.
    assert _values(network, [1.0], 2) == [[3.0], [4.5]]


def test_a_node_reached_twice_is_no_loop() -> None:
    """Only the edge that leads back is delayed, not one that meets a finished node."""
    edges = [("input", "a"), ("a", "b"), ("b", "a"), ("a", "c"), ("c", "b"), ("b", "output")]
    factors = {"a": 0.5, "b": 0.25, "c": 0.75}
    network = from_nir(
        _graph({name: _scale(factor, 1) for name, factor in factors.items()}, edges, 1)
    )
    # Within one step: a = x / 2, c = 3 a / 4 and b = (a + c) / 4, where x includes the last b.
    assert _values(network, [1.0], 2) == [[0.21875], [0.2666015625]]


def test_the_import_names_every_loop() -> None:
    """Each edge that gets a delay stands in the notes about the import."""
    edges = [("input", "a"), ("a", "a"), ("a", "b"), ("b", "b"), ("b", "output")]
    network = from_nir(_graph({"a": _scale(0.5), "b": _scale(0.5)}, edges))
    delayed = [note.subject for note in network.interchange_notes if "delay" in note.detail]
    assert delayed == ["a->a", "b->b"]


def test_two_loops_between_the_same_names_keep_two_states() -> None:
    """Names that join to the same text do not share one delayed value."""
    network = SCNetwork(
        nodes={
            "input": SCInputNode("input", (1,)),
            "a": SCScaleNode("a", np.array([0.5])),
            "b_to_c": SCScaleNode("b_to_c", np.array([1.0])),
            "a_to_b": SCScaleNode("a_to_b", np.array([0.25])),
            "c": SCScaleNode("c", np.array([1.0])),
            "output": SCOutputNode("output", (1,)),
        },
        edges=[
            ("input", "b_to_c"),
            ("b_to_c", "a"),
            ("a", "b_to_c"),
            ("input", "c"),
            ("c", "a_to_b"),
            ("a_to_b", "c"),
            ("b_to_c", "output"),
            ("c", "output"),
        ],
        input_nodes=["input"],
        output_nodes=["output"],
    )
    # First loop: 1, 1 + 1/2; second loop: 1, 1 + 1/4.
    assert _values(network, [1.0], 2) == [[2.0], [2.75]]
    assert sorted(to_nir(network).edges) == sorted(
        [
            ("input", "b_to_c"),
            ("b_to_c", "a"),
            ("a", "b_to_c"),
            ("input", "c"),
            ("c", "a_to_b"),
            ("a_to_b", "c"),
            ("b_to_c", "output"),
            ("c", "output"),
        ]
    )


def test_a_chain_may_be_longer_than_the_call_stack() -> None:
    """The order of a graph is found without one Python call for each node."""
    names = [f"n{place}" for place in range(1500)]
    edges = [("input", names[0]), *zip(names, names[1:], strict=False), (names[-1], "output")]
    network = from_nir(_graph(dict.fromkeys(names, _scale(1.0)), edges))
    assert _values(network, [1.0, 2.0], 1) == [[1.0, 2.0]]
    assert network.topo_order == ["input", *names, "output"]
    assert to_nir(network).edges == edges


# Equal for Python, but two keys of a dictionary: the float cannot hold the last digit.
ALIKE: list[Any] = [2.0**53, np.int64(2**53 + 1)]


@given(st.data())
def test_every_graph_gets_an_order_that_follows_its_edges(data: st.DataObject) -> None:
    """After the loops are opened each node stands behind all nodes that it reads.

    No graph is left without an order, whatever its nodes are called, so nothing reaches the
    refusal at the end of the sort.
    """
    name = st.one_of(st.text(max_size=2), st.none(), st.integers(0, 3), st.sampled_from(ALIKE))
    names: list[Any] = data.draw(st.lists(name, unique=True, min_size=1, max_size=7))
    pair = st.tuples(st.sampled_from(names), st.sampled_from(names))
    edges = data.draw(st.lists(pair, max_size=14))
    network = SCNetwork(
        nodes={name: SCScaleNode(str(name), np.array([1.0])) for name in names}, edges=list(edges)
    )
    place = {name: at for at, name in enumerate(network.topo_order)}
    assert place.keys() == network.nodes.keys()
    assert all(place[source] < place[target] for source, target in network.edges)
    assert set(names) <= place.keys()
    assert len(network.edges) == len(edges)


def test_a_loop_is_opened_at_its_own_edge_and_not_at_an_equal_one() -> None:
    """Two names that compare equal stay two nodes while the loops are opened."""
    first, second = ALIKE
    assert first == second and hash(first) != hash(second)
    network = SCNetwork(
        nodes={name: SCScaleNode(str(name), np.array([1.0])) for name in ALIKE},
        edges=[(first, second), (second, second)],
    )
    delay = "_delay_9007199254740993_to_9007199254740993"
    assert [str(name) for name in network.topo_order] == [str(first), delay, str(second)]
    assert [str(source) for source, _ in network.edges] == [str(first), delay]


def test_a_network_leaves_what_its_caller_made() -> None:
    """The state added for a loop stands in the network, not in the caller's nodes and edges."""
    nodes = {name: SCScaleNode(name, np.array([1.0])) for name in ("a", "b")}
    edges = [("a", "b"), ("b", "a")]
    first, second = SCNetwork(nodes=nodes, edges=edges), SCNetwork(nodes=nodes, edges=edges)
    assert first.summary() == first.summary() == second.summary()
    assert first.topo_order == second.topo_order == ["_delay_b_to_a", "a", "b"]
    assert (list(nodes), edges) == (["a", "b"], [("a", "b"), ("b", "a")])


def test_two_threads_may_use_a_new_network_at_the_same_time() -> None:
    """Both get the order of the whole graph and the same nodes, and each loop is opened once.

    Every node feeds itself and the next one of a ring, so that the first use takes long enough
    for the interpreter to change the thread within it.
    """
    names = [f"n{place}" for place in range(2000)]
    edges = [(name, name) for name in names] + [*zip(names, names[1:] + names[:1], strict=True)]
    nodes = {name: SCScaleNode(name, np.array([1.0])) for name in names}
    start = Barrier(2)

    def use(network: SCNetwork) -> tuple[list[str], dict[str, Any], Edges]:
        """Ask for the order together with the other thread, and then for what it orders."""
        start.wait(timeout=time_limit(60))
        return network.topo_order, network.nodes, network.edges

    with ThreadPoolExecutor(2) as threads:
        for _ in range(20):
            network = SCNetwork(nodes=nodes, edges=edges)
            for order, own_nodes, own_edges in threads.map(use, [network, network]):
                # A delay that only one thread knows would lose what the other one stored in it.
                assert own_nodes is network.nodes and own_edges is network.edges
                assert order is network.topo_order
            assert sorted(network.topo_order) == sorted(network.nodes)
            assert len(network.nodes) == 2 * len(names) + 1
            assert len(network.edges) == len(edges)


def test_an_edge_added_during_the_first_use_does_not_spoil_the_order() -> None:
    """The order fits the edges of one moment, whatever another thread adds meanwhile.

    The added edge closes the chain to a ring. The interpreter changes the thread as often as it
    can, and the edge comes a little later in each network, so that it meets every step.
    """
    names = [f"n{place}" for place in range(300)]
    chain = [*zip(names, names[1:], strict=False)]
    nodes = {name: SCScaleNode(name, np.array([1.0])) for name in names}
    start = Barrier(2)

    def order(network: SCNetwork) -> list[str]:
        """Ask for the order while the other thread adds its edge."""
        start.wait(timeout=time_limit(60))
        return network.topo_order

    def close(network: SCNetwork, wait: float) -> None:
        """Lead the last node of the chain back to its first one."""
        start.wait(timeout=time_limit(60))
        sleep(wait)
        network.edges.append((names[-1], names[0]))

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(2) as threads:
            for turn in range(600):
                network = SCNetwork(nodes=nodes, edges=list(chain))
                found = threads.submit(order, network)
                threads.submit(close, network, turn % 40 * 1e-5).result()
                assert [name for name in found.result() if name in nodes] == names
    finally:
        sys.setswitchinterval(interval)


@pytest.mark.parametrize("edge", [("input", "gone"), ("gone", "output")])
def test_an_edge_to_an_absent_node_is_named(edge: tuple[str, str]) -> None:
    """A network made by hand says which edge has no node."""
    network = SCNetwork(
        nodes={"input": SCInputNode("input", (1,)), "output": SCOutputNode("output", (1,))},
        edges=[("input", "output"), edge],
        input_nodes=["input"],
        output_nodes=["output"],
    )
    message = f"^edge '{edge[0]}'->'{edge[1]}' names a node that the network does not have$"
    with pytest.raises(NirRefusal, match=message):
        network.run({"input": np.ones(1)}, 1)


def _population(kind: str, neurons: int) -> Any:
    """Return a population of one NIR neuron type."""
    one = np.ones(neurons)
    parameters: dict[str, dict[str, Any]] = {
        "LIF": {"tau": one, "r": one, "v_leak": one * 0, "v_threshold": one},
        "IF": {"r": one, "v_threshold": one},
        "LI": {"tau": one, "r": one, "v_leak": one * 0},
        "CubaLIF": {
            "tau_syn": one,
            "tau_mem": one,
            "r": one,
            "v_leak": one * 0,
            "v_threshold": one,
        },
        "CubaLI": {"tau_syn": one, "tau_mem": one, "r": one, "v_leak": one * 0},
    }
    return getattr(nir, kind)(**parameters[kind])


KINDS = ["LIF", "IF", "LI", "CubaLIF", "CubaLI"]


@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("kind", KINDS)
def test_a_population_refuses_another_number_of_values(kind: str, width: int) -> None:
    """Neither a missing nor a surplus input value is dropped in silence."""
    network = from_nir(_graph({"cells": _population(kind, 3)}, [("input", "cells")], width=3))
    message = f"^node 'cells' has 3 neurons and got {width} input values$"
    with pytest.raises(NirRefusal, match=message):
        network.run({"input": np.ones(width)}, 1)


@pytest.mark.parametrize("kind", KINDS)
def test_one_value_reaches_every_neuron(kind: str) -> None:
    """A single value stands for all lanes, and one neuron takes the width of its input."""
    edges = [("input", "cells"), ("cells", "output")]
    wide = from_nir(_graph({"cells": _population(kind, 3)}, edges, width=3))
    single = SCNetwork(
        nodes={
            "input": SCInputNode("input", (3,)),
            "cells": from_nir(
                _graph({"cells": _population(kind, 1)}, [("input", "cells")], width=1)
            ).nodes["cells"],
            "output": SCOutputNode("output", (3,)),
        },
        edges=edges,
        input_nodes=["input"],
        output_nodes=["output"],
    )
    given_once = _values(wide, [2.0], 3)
    assert given_once == _values(single, [2.0, 2.0, 2.0], 3)
    assert all(len(step) == 3 and len(set(step)) == 1 for step in given_once)


def test_an_unknown_input_name_is_refused() -> None:
    """A wrong input name does not run the network on zeros."""
    network = from_nir(_graph({}, [("input", "output")]))
    with pytest.raises(
        NirRefusal, match=r"^the network has the inputs \['input'\], not \['signal'\]$"
    ):
        network.run({"signal": np.ones(2)}, 2)


def test_an_input_left_out_is_zero() -> None:
    """A network runs on without a value for each of its inputs."""
    graph = nir.NIRGraph(
        nodes={
            "left": nir.Input({"input": np.array([1])}),
            "right": nir.Input({"input": np.array([1])}),
            "output": nir.Output({"output": np.array([1])}),
        },
        edges=[("left", "output"), ("right", "output")],
    )
    network = from_nir(graph)
    assert network.step({"left": np.array([4.0])})["output"].tolist() == [4.0]
    assert network.step({})["output"].tolist() == [0.0]


def test_a_node_without_a_declared_output_shape_keeps_its_own() -> None:
    """An unchecked graph may leave the shape behind a pool open."""
    two, none = np.array([2, 2]), np.array([0, 0])
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([1, 2, 2])}),
            "pool": nir.SumPool2d(kernel_size=two, stride=two, padding=none),
            "output": nir.Output({"output": np.array([1, 1, 1])}),
        },
        edges=[("input", "pool"), ("pool", "output")],
        type_check=False,
    )
    assert graph.nodes["pool"].output_type == {"output": None}
    result = from_nir(graph).step({"input": np.arange(4.0).reshape(1, 2, 2)})["output"]
    assert result.tolist() == [[[6.0]]]


@pytest.mark.parametrize(
    ("ports", "expected"),
    [
        ({"output": np.array([2, 1])}, [[1.0], [2.0]]),
        ({"output": np.array([2, 1]), "second": np.array([1])}, [1.0, 2.0]),
    ],
)
def test_only_a_single_port_gives_a_value_its_shape(ports: Any, expected: Any) -> None:
    """The shape of the first of two ports is not that of the whole node."""
    graph = nir.NIRGraph(
        nodes={"input": nir.Input({"input": np.array([2])}), "output": nir.Output(ports)},
        edges=[("input", "output")],
        type_check=False,
    )
    assert from_nir(graph).step({"input": np.array([1.0, 2.0])})["output"].tolist() == expected


class Doubler:
    """A node of the caller's own that NIR has no word for."""

    def forward(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return twice the input."""
        return np.asarray(2 * x)


@pytest.mark.parametrize(
    ("node", "reason"),
    [
        (Doubler(), "^Cannot export node 'own' of type Doubler to NIR$"),
        (
            SCFlattenNode(name="own", start_dim=0, end_dim=-1),
            "^Cannot export Flatten node 'own' to NIR: input_shape is unknown ",
        ),
    ],
)
def test_a_node_that_nir_cannot_hold_is_named(node: Any, reason: str) -> None:
    """The network runs with the node, and only its export is refused."""
    network = SCNetwork(
        nodes={
            "input": SCInputNode("input", (2,)),
            "own": node,
            "output": SCOutputNode("output", (2,)),
        },
        edges=[("input", "own"), ("own", "output")],
        input_nodes=["input"],
        output_nodes=["output"],
    )
    assert len(_values(network, [1.0, 2.0], 1)[0]) == 2
    with pytest.raises(ValueError, match=reason):
        to_nir(network)

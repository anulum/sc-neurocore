# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusals at the boundary of the NIR importer

"""Give the NIR importer graphs, files and environments that it cannot use."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.node_map import SCScaleNode
from sc_neurocore.nir_bridge.parser import SCMultiPortSubgraphNode, SCNetwork
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

WITHOUT_NIR = """
import importlib, json
import sc_neurocore.nir_bridge as bridge

def reason(call, *arguments):
    try:
        call(*arguments)
    except ImportError as error:
        return str(error)
    return "accepted"

print(json.dumps({
    "parser": reason(importlib.import_module, "sc_neurocore.nir_bridge.parser"),
    "export": reason(importlib.import_module, "sc_neurocore.nir_bridge.export"),
    "node_map": reason(importlib.import_module, "sc_neurocore.nir_bridge.node_map"),
    "from_nir": reason(bridge.from_nir, "network.nir"),
    "to_nir": reason(bridge.to_nir, None),
}))
"""


def _graph() -> Any:
    """Return the shortest graph that the importer accepts."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([1])}),
            "output": nir.Output({"output": np.array([1])}),
        },
        edges=[("input", "output")],
    )


@pytest.mark.parametrize(
    ("nodes", "reason"),
    [
        ([1, 2], "^NIR graph nodes must be a mapping$"),
        ({"": None}, "^NIR graph node names must be non-empty strings$"),
        ({3: None}, "^NIR graph node names must be non-empty strings$"),
    ],
)
def test_nodes_need_a_mapping_with_names(nodes: Any, reason: str) -> None:
    """Nodes without a usable name are refused before any of them is read."""
    graph = _graph()
    graph.nodes = nodes
    with pytest.raises(ValueError, match=reason):
        from_nir(graph)


@pytest.mark.parametrize(
    ("edges", "reason"),
    [
        ("input", "^NIR graph edges must be a sequence$"),
        (None, "^NIR graph edges must be a sequence$"),
        (["ab"], "^NIR graph edge 0 must contain source and destination$"),
        ([("input", "output"), ("input",)], "^NIR graph edge 1 must contain source and dest"),
        ([("", "output")], "^NIR graph edge 0 source must be a non-empty string$"),
        ([("input", 7)], "^NIR graph edge 0 destination must be a non-empty string$"),
        ([("gone", "output")], "^NIR graph edge 0 source 'gone' not found$"),
        ([("input", "gone")], "^NIR graph edge 0 destination 'gone' not found$"),
    ],
)
def test_edges_need_two_known_names(edges: Any, reason: str) -> None:
    """The message says which edge is wrong and what is wrong with it."""
    graph = _graph()
    graph.edges = edges
    with pytest.raises(ValueError, match=reason):
        from_nir(graph)


def test_a_fault_in_a_nested_graph_names_its_place() -> None:
    """The boundary of each nested graph is read under the name of its node."""
    graph = _graph()
    inner = _graph()
    inner.edges = [("input", "gone")]
    graph.nodes = {**graph.nodes, "core": inner}
    with pytest.raises(ValueError, match="^NIR graph.core edge 0 destination 'gone' not found$"):
        from_nir(graph)


def test_a_file_without_a_graph_is_refused(tmp_path: Path) -> None:
    """A file of another kind is named, and the reader's own error stays the cause."""
    text = tmp_path / "text.nir"
    text.write_text("no HDF5 file", encoding="utf-8")
    with pytest.raises(ValueError, match="^Failed to read NIR file .*text.nir$") as refused:
        from_nir(text)
    assert isinstance(refused.value.__cause__, OSError)


def test_another_object_is_refused() -> None:
    """The source is a graph or a path and nothing else."""
    with pytest.raises(TypeError, match="^Expected NIRGraph or path, got <class 'dict'>$"):
        from_nir({"nodes": {}})


def test_a_subclass_is_not_promised_a_network_of_its_own() -> None:
    """The importer makes the bridge's own class, so a subclass cannot be returned."""

    class Narrower(SCNetwork):
        """A caller's class with nothing added."""

    assert type(SCNetwork.from_nir(_graph())) is SCNetwork
    with pytest.raises(TypeError, match="^Expected Narrower, got SCNetwork$"):
        Narrower.from_nir(_graph())


def test_a_nested_graph_names_its_ports_in_order() -> None:
    """A graph with two outputs is one node with both of them."""
    inner = nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([1])}),
            "same": nir.Output({"output": np.array([1])}),
            "twice": nir.Output({"output": np.array([1])}),
            "gain": nir.Scale(np.array([2.0])),
        },
        edges=[("input", "same"), ("input", "gain"), ("gain", "twice")],
    )
    graph = _graph()
    graph.nodes = {**graph.nodes, "core": inner}
    node = from_nir(graph).nodes["core"]
    assert isinstance(node, SCMultiPortSubgraphNode)
    assert (node.input_ports, node.output_ports) == (["input"], ["same", "twice"])
    both = node.forward_multi({"input": np.array([3.0])})
    assert {name: value.tolist() for name, value in both.items()} == {"same": [3.0], "twice": [6.0]}


def test_a_reset_reaches_a_nested_graph_with_two_outputs() -> None:
    """After a reset the nested state starts again from its first step."""
    cells = nir.LI(tau=np.array([2.0]), r=np.ones(1), v_leak=np.zeros(1))
    inner = nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array([1])}),
            "cells": cells,
            "same": nir.Output({"output": np.array([1])}),
            "level": nir.Output({"output": np.array([1])}),
        },
        edges=[("input", "same"), ("input", "cells"), ("cells", "level")],
    )
    graph = _graph()
    graph.nodes = {**graph.nodes, "core": inner}
    network = from_nir(graph)
    node = network.nodes["core"]

    def levels() -> list[float]:
        return [float(node.forward_multi({"input": np.ones(1)})["level"][0]) for _ in range(3)]

    assert levels() == [0.5, 0.75, 0.875]
    network.reset()
    assert levels() == [0.5, 0.75, 0.875]


def _scales(names: list[Any], edges: list[tuple[Any, Any]]) -> SCNetwork:
    """Return a network made by hand, without the checks of the importer."""
    nodes = {name: SCScaleNode(str(name), np.array([1.0])) for name in names}
    return SCNetwork(nodes=nodes, edges=edges)


def test_a_network_made_by_hand_needs_every_node_of_its_edges() -> None:
    """An edge to a node that is not there leaves the network without an order."""
    with pytest.raises(KeyError, match="gone"):
        _scales(["a"], [("a", "gone")]).topo_order


def test_a_loop_that_no_delay_can_open_is_refused() -> None:
    """Two names that are equal but not the same key hide the edge that closes the loop."""
    first, second = 2.0**53, np.int64(2**53 + 1)
    assert first == second and hash(first) != hash(second)
    with pytest.raises(ValueError, match="cycle that cannot be broken by delay insertion$"):
        _scales([first, second], [(first, second), (second, second)]).topo_order


def test_the_bridge_names_the_missing_package(tmp_path: Path) -> None:
    """Where NIR was never installed each entry says what to install."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["nir"])
    assert run_in_reduced_interpreter(python, WITHOUT_NIR) == dict.fromkeys(
        ("parser", "export", "node_map", "from_nir", "to_nir"), "pip install nir"
    )

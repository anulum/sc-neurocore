# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware neuron graph builder validation

"""Exercise builder fallbacks and malformed graph rejection through its public API."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_scnetwork
from sc_neurocore.nir_bridge.node_map import (
    SCAffineNode,
    SCCubaLIFNode,
    SCCubaLINode,
    SCIFNode,
    SCInputNode,
    SCLIFNode,
)
from sc_neurocore.nir_bridge.parser import SCNetwork, _UnitDelayNode
from sc_neurocore.nir_bridge.refusals import NirRefusal


def _lif(name: str = "lif", width: int = 2) -> SCLIFNode:
    """Build a deterministic parsed LIF node."""
    return SCLIFNode(
        name,
        width,
        tau=np.full(width, 20.0),
        r=np.ones(width),
        v_leak=np.zeros(width),
        v_threshold=np.ones(width),
        v_reset=np.zeros(width),
        dt=0.25,
    )


def _affine(name: str = "affine", rows: int = 2, columns: int = 2) -> SCAffineNode:
    """Build a deterministic parsed affine node."""
    return SCAffineNode(name, np.ones((rows, columns), dtype=np.float32), np.zeros(rows))


def test_hardware_lowering_refuses_subtract_reset_instead_of_changing_it() -> None:
    """Refuse an imported spiking reset unsupported by actual hardware templates."""
    import nir
    from sc_neurocore.nir_bridge import from_nir

    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(np.array([2])),
            "lif": nir.LIF(np.ones(2) * 5, np.ones(2), np.zeros(2), np.ones(2)),
            "output": nir.Output(np.array([2])),
        },
        edges=[("input", "lif"), ("lif", "output")],
    )
    network = from_nir(graph, dt=0.25, reset_mode="subtract")
    with pytest.raises(ValueError, match="cannot preserve subtract reset"):
        from_scnetwork(network)


@pytest.mark.parametrize(
    ("node", "neuron_type", "parameter_keys"),
    [
        (
            SCIFNode(
                "if",
                1,
                r=np.ones(1),
                v_threshold=np.ones(1),
                v_reset=np.zeros(1),
            ),
            "if",
            {"r", "v_threshold", "v_reset"},
        ),
        (
            SCCubaLIFNode(
                "cuba_lif",
                1,
                tau_syn=np.ones(1),
                tau_mem=np.ones(1),
                r=np.ones(1),
                v_leak=np.zeros(1),
                v_threshold=np.ones(1),
                v_reset=np.zeros(1),
                w_in=np.ones(1),
            ),
            "cuba_lif",
            {"r", "v_leak", "v_threshold", "v_reset", "tau_syn", "tau_mem", "w_in"},
        ),
        (
            SCCubaLINode(
                "cuba_li",
                1,
                tau_syn=np.ones(1),
                tau_mem=np.ones(1),
                r=np.ones(1),
                v_leak=np.zeros(1),
                w_in=np.ones(1),
            ),
            "cuba_li",
            {"r", "v_leak", "tau_syn", "tau_mem", "w_in"},
        ),
    ],
)
def test_unconnected_neuron_populations_keep_type_specific_parameters(
    node: Any,
    neuron_type: str,
    parameter_keys: set[str],
) -> None:
    """Build boundary-free populations and retain their canonical parameters."""
    graph = from_scnetwork(SCNetwork(nodes={node.name: node}), dt=None)
    population = graph.populations[0]

    assert graph.input_pop == node.name
    assert graph.output_pop == node.name
    assert graph.connections == []
    assert population.neuron_type == neuron_type
    assert set(population.params) == parameter_keys


class _ForeignNode:
    """Stand for a node type that a caller added to the parsed network."""


@pytest.mark.parametrize(
    ("nodes", "edges", "reason"),
    [
        (
            {"input": SCInputNode("input", (2,)), "foreign": _ForeignNode(), "lif": _lif()},
            [("input", "foreign"), ("foreign", "lif")],
            "node 'foreign' of the type _ForeignNode has no counterpart in a circuit",
        ),
        (
            {"affine": _affine(), "lif": _lif()},
            [("affine", "lif")],
            "node 'affine' has no input, so a circuit cannot compute it",
        ),
    ],
)
def test_nodes_that_a_circuit_cannot_compute_are_named(
    nodes: dict[str, Any], edges: list[tuple[str, str]], reason: str
) -> None:
    """Refuse a node instead of leaving it out or feeding it from an invented input."""
    with pytest.raises(NirRefusal) as refused:
        from_scnetwork(SCNetwork(nodes=nodes, edges=edges))
    assert str(refused.value) == reason


def test_recurrent_metadata_without_an_edge_is_ignored() -> None:
    """Ignore a stale recurrent-map entry that names no node of the network."""
    network = SCNetwork(nodes={"lif": _lif()}, _recurrent_map={"delay": "missing"})
    assert from_scnetwork(network).connections == []


def test_a_network_without_boundaries_starts_and_ends_at_its_populations() -> None:
    """Take the first and the last population for boundaries that the network does not name."""
    nodes = {"first": _lif("first"), "last": _lif("last")}
    graph = from_scnetwork(SCNetwork(nodes=nodes, edges=[("first", "last")]))
    assert (graph.input_pop, graph.output_pop) == ("first", "last")
    assert [(c.src, c.dst) for c in graph.connections] == [("first", "last")]


def test_an_edge_that_closes_a_loop_takes_one_step() -> None:
    """Give the connection behind such an edge the step that the network waits."""
    nodes = {
        "input": SCInputNode("input", (2,)),
        "affine": _affine(),
        "delay": _UnitDelayNode("delay"),
        "lif": _lif(),
    }
    network = SCNetwork(
        nodes=nodes,
        edges=[("input", "affine"), ("delay", "lif")],
        _recurrent_map={"delay": "affine"},
    )
    connections = from_scnetwork(network).connections
    assert [(c.src, c.dst, c.delay_steps) for c in connections] == [("input", "lif", 1)]

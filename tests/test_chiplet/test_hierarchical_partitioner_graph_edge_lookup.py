# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the edge lookup after a change of the graph

"""The weights of a pair always come from the present edges, and a question costs little."""

from __future__ import annotations

import copy
import tracemalloc
from collections.abc import Callable

import pytest

from sc_neurocore.chiplet import CorrelationAwareGraph, CorrelationEdge, HierarchicalPartitioner
from tests.test_chiplet.hierarchical_partitioner_support import build_graph


def _exchange(graph: CorrelationAwareGraph) -> None:
    """Put an edge of other vertices in the place of the first one."""
    graph.edges[0] = CorrelationEdge(3, 2, 5.0, 0.5)


def _exchange_weights(graph: CorrelationAwareGraph) -> None:
    """Put an edge of the same vertices in the place of the first one."""
    graph.edges[0] = CorrelationEdge(1, 0, 6.0, 0.6)


def _exchange_for_an_equal_edge(graph: CorrelationAwareGraph) -> None:
    """Put a copy in the place of the first edge, then change the weight of the copy."""
    graph.edges[0] = copy.copy(graph.edges[0])
    assert graph.edge_scc(0, 1) == 0.2
    graph.edges[0].scc_weight = 0.4


def _change_weight(graph: CorrelationAwareGraph) -> None:
    """Change the weight of an edge that stays in the list."""
    graph.edges[1].scc_weight = 0.9


def _append(graph: CorrelationAwareGraph) -> None:
    """Add an edge."""
    graph.edges.append(CorrelationEdge(0, 3, 7.0, 0.7))


def _remove(graph: CorrelationAwareGraph) -> None:
    """Remove the first edge, so that the other one moves to its place."""
    del graph.edges[0]


def _reverse(graph: CorrelationAwareGraph) -> None:
    """Turn the order of the edges round."""
    graph.edges.reverse()


def _other_list(graph: CorrelationAwareGraph) -> None:
    """Give the graph another list of as many edges."""
    graph.edges = [CorrelationEdge(0, 2, 8.0, 0.8), CorrelationEdge(1, 3, 9.0, 0.9)]


CHANGES = [
    _exchange,
    _exchange_weights,
    _exchange_for_an_equal_edge,
    _change_weight,
    _append,
    _remove,
    _reverse,
    _other_list,
]


def _weights(graph: CorrelationAwareGraph) -> dict[tuple[int, int], tuple[float, float]]:
    """Return both weights of every pair of the four vertices, asked in both directions."""
    return {
        (u, v): (graph.edge_weight(u, v), graph.edge_scc(u, v)) for u in range(4) for v in range(4)
    }


@pytest.mark.parametrize("change", CHANGES)
def test_every_pair_is_answered_from_the_present_edges(
    change: Callable[[CorrelationAwareGraph], None],
) -> None:
    """A question before the change leaves nothing behind that a later one could read."""
    graph = CorrelationAwareGraph(
        num_vertices=4, edges=[CorrelationEdge(0, 1, 2.0, 0.2), CorrelationEdge(1, 2, 3.0, 0.3)]
    )
    before = _weights(graph)
    assert (before[0, 1], before[2, 1], before[0, 3]) == ((2.0, 0.2), (3.0, 0.3), (0.0, 0.0))
    change(graph)
    listed = {}
    for edge in graph.edges:
        listed[edge.u, edge.v] = listed[edge.v, edge.u] = (edge.conn_weight, edge.scc_weight)
    absent = (0.0, 0.0)
    assert _weights(graph) == {pair: listed.get(pair, absent) for pair in before}


def test_a_changed_graph_is_partitioned_like_a_new_one() -> None:
    """The refinement weighs the edges that the graph has when it is called."""
    graph = build_graph(40, seed=5)
    partitioner = HierarchicalPartitioner(num_partitions=3, refine_backend="python")
    partitioner.partition(graph)
    graph.edges[:] = build_graph(60, seed=6).edges[: len(graph.edges)]
    graph.num_vertices = 60
    for number, edge in enumerate(graph.edges):
        graph.edges[number] = CorrelationEdge(edge.u, edge.v, 1.0, (number % 7) / 7)
    new = CorrelationAwareGraph(num_vertices=60, edges=copy.deepcopy(graph.edges))
    parts, _ = partitioner.partition(graph)
    assert parts == partitioner.partition(new)[0]
    moved = partitioner.repartition_incremental(graph, copy.deepcopy(parts))
    assert moved == partitioner.repartition_incremental(new, copy.deepcopy(parts))


@pytest.mark.parametrize("listed_twice", [False, True], ids=["once", "twice"])
def test_a_question_does_not_look_through_all_edges_again(listed_twice: bool) -> None:
    """The places of the pairs are kept, also when one pair is listed twice."""
    graph = build_graph(1000)
    first = graph.edges[0]
    if listed_twice:
        graph.edges.append(CorrelationEdge(first.v, first.u, 1.0, 0.7))
    tracemalloc.start()
    try:
        assert graph.edge_scc(first.u, first.v) == (0.7 if listed_twice else first.scc_weight)
        building = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        held = tracemalloc.get_traced_memory()[0]
        for edge in graph.edges[:100]:
            assert graph.edge_weight(edge.u, edge.v) == 1.0
        asking = tracemalloc.get_traced_memory()[1] - held
    finally:
        tracemalloc.stop()
    assert asking < building / 50

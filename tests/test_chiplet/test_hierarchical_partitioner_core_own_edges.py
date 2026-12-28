# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the partitioner on graphs whose vertices have edges to themselves

"""A neuron that feeds itself is partitioned as if it did not, because no cut crosses that edge."""

from __future__ import annotations

import pytest

from sc_neurocore.chiplet import CorrelationAwareGraph, CorrelationEdge, HierarchicalPartitioner
from tests.test_chiplet.hierarchical_partitioner_support import build_graph


def _with_own_edges(graph: CorrelationAwareGraph, vertices: list[int]) -> CorrelationAwareGraph:
    """Return the graph with one uncorrelated edge of each given vertex to itself."""
    own = [CorrelationEdge(vertex, vertex, 1.0, 0.0) for vertex in vertices]
    return CorrelationAwareGraph(graph.num_vertices, [*graph.edges, *own])


def _ring(size: int) -> CorrelationAwareGraph:
    """Return a ring whose edges are correlated, so that an uncorrelated edge is merged first."""
    edges = [CorrelationEdge(v, (v + 1) % size, 1.0, 0.3) for v in range(size)]
    return CorrelationAwareGraph(size, edges)


@pytest.mark.parametrize("backend", ["python", "auto"])
@pytest.mark.parametrize("graph", [_ring(60), build_graph(60)], ids=["ring", "random"])
@pytest.mark.parametrize("vertices", [[7], [7, 8, 40], list(range(60))], ids=["one", "few", "all"])
def test_an_edge_to_itself_does_not_change_the_parts(
    graph: CorrelationAwareGraph, vertices: list[int], backend: str
) -> None:
    """Every vertex stands in one part, the same as without the edges to itself."""
    for requested in (2, 3, 5):
        partitioner = HierarchicalPartitioner(num_partitions=requested, refine_backend=backend)
        parts, _ = partitioner.partition(_with_own_edges(graph, vertices))
        assert sorted(vertex for part in parts for vertex in part) == list(range(60))
        assert parts == partitioner.partition(graph)[0]


def test_an_edge_to_itself_does_not_hold_a_vertex_in_its_part() -> None:
    """A vertex moves to the part of all its neighbours although it also feeds itself."""
    pairs = [(0, 1), (0, 2), (1, 2), (3, 4), (4, 5), (3, 5), (6, 3), (6, 4)]
    graph = CorrelationAwareGraph(7, [CorrelationEdge(u, v) for u, v in pairs])
    partitioner = HierarchicalPartitioner(num_partitions=2)
    for asked in (graph, _with_own_edges(graph, [6])):
        parts, moves = partitioner.repartition_incremental(asked, [[0, 1, 2, 6], [3, 4, 5]])
        assert (parts, moves) == ([[0, 1, 2], [3, 4, 5, 6]], 1)

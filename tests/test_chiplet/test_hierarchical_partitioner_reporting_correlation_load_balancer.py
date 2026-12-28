# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCorrelationLoadBalancer from former test_hierarchical_partitioner_reporting.py

"""Focused suite: TestCorrelationLoadBalancer from former test_hierarchical_partitioner_reporting.py."""

from __future__ import annotations

from sc_neurocore.chiplet import (
    CorrelationAwareGraph,
    CorrelationEdge,
    CorrelationLoadBalancer,
    MigrationRecommendation,
)
from tests.test_chiplet.hierarchical_partitioner_support import (
    make_chain_graph as _make_chain_graph,
)


class TestCorrelationLoadBalancer:
    """Load metrics and migration planning of the load balancer."""

    def test_compute_load_metrics(self) -> None:
        """Load metrics hold one entry per partition with its vertex count."""
        g = _make_chain_graph(10)
        parts = [list(range(5)), list(range(5, 10))]
        lb = CorrelationLoadBalancer()
        metrics = lb.compute_load_metrics(g, parts)
        assert len(metrics) == 2
        assert metrics[0].vertex_count == 5

    def test_balanced_no_recommendations(self) -> None:
        """A balanced split gives no migration recommendation."""
        g = _make_chain_graph(10)
        parts = [list(range(5)), list(range(5, 10))]
        lb = CorrelationLoadBalancer()
        recs = lb.recommend_migrations(g, parts)
        assert recs == []  # balanced → no recommendations

    def test_imbalanced_generates_recommendations(self) -> None:
        """Of an eight-to-two split of a chain, the vertex at the cut is to move."""
        g = _make_chain_graph(10)
        parts = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9]]  # 8 vs 2
        lb = CorrelationLoadBalancer(imbalance_threshold=0.1)
        recs = lb.recommend_migrations(g, parts)
        assert recs == [MigrationRecommendation(vertex=7, from_partition=0, to_partition=1, gain=1)]

    def test_history_tracked(self) -> None:
        """The history holds what each plan recommended, and nothing for a balanced split."""
        g = _make_chain_graph(10)
        lb = CorrelationLoadBalancer()
        assert lb.recommend_migrations(g, [list(range(5)), list(range(5, 10))]) == []
        assert lb.history == []
        first = lb.recommend_migrations(g, [list(range(8)), [8, 9]])
        second = lb.recommend_migrations(g, [[0, 1], list(range(2, 10))])
        assert [[move.vertex for move in plan] for plan in (first, second)] == [[7], [2]]
        assert lb.history == [first, second]

    def test_the_moves_with_the_highest_gain_are_recommended(self) -> None:
        """All moves are weighed before the list is cut, those of a later partition too."""
        scc = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.1, 0.3, 0.2, 0.3, 0.0, 0.9]
        graph = CorrelationAwareGraph(
            num_vertices=14,
            edges=[CorrelationEdge(v, 12 + v % 2, scc_weight=scc[v]) for v in range(12)],
        )
        partitions = [list(range(6)), list(range(6, 12)), [12, 13]]
        balancer = CorrelationLoadBalancer()
        best = balancer.recommend_migrations(graph, partitions, max_recommendations=5)
        assert [(move.vertex, move.gain) for move in best] == [
            (10, 1.0),
            (6, 0.9),
            (8, 0.8),
            (7, 0.7),
            (9, 0.7),
        ]
        assert balancer.recommend_migrations(graph, partitions, max_recommendations=20)[:5] == best

    def test_a_neighbour_without_a_partition_is_left_out(self) -> None:
        """A vertex that no partition holds is no target and costs nothing, as in the halo."""
        edges = [CorrelationEdge(0, 14, scc_weight=0.9), CorrelationEdge(0, 12, scc_weight=0.25)]
        graph = CorrelationAwareGraph(num_vertices=15, edges=[*edges, CorrelationEdge(1, 14)])
        moves = CorrelationLoadBalancer().recommend_migrations(graph, [list(range(12)), [12, 13]])
        assert moves == [MigrationRecommendation(0, 0, 1, 0.75)]

    def test_boundary_target_may_not_be_underloaded(self) -> None:
        """No migration targets a boundary partition that is not underloaded."""
        edges = [CorrelationEdge(vertex, 8, scc_weight=0.1) for vertex in range(8)]
        graph = CorrelationAwareGraph(num_vertices=12, edges=edges)
        partitions = [list(range(8)), list(range(8, 12)), []]
        balancer = CorrelationLoadBalancer(imbalance_threshold=0.2)
        assert balancer.recommend_migrations(graph, partitions) == []
        assert balancer.history == [[]]

    def test_empty_metrics_fail_closed_after_forced_threshold(self) -> None:
        """An empty graph gives no migration even with a negative threshold."""
        graph = CorrelationAwareGraph(num_vertices=0)
        balancer = CorrelationLoadBalancer(imbalance_threshold=-0.1)
        assert balancer.recommend_migrations(graph, []) == []
